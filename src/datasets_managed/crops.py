"""Loader of the 224x224 crops of RAISE + Synthbuster (built by prepare_crops.py).

Layout on disk (see doc/markdown/data.md, section prepare_crops.py):
    data/crops224/real/raise/<ID>.png
    data/crops224/fake/<generator>/<ID>.png
    data/crops224/index.csv                  one row per crop

Conventions (same as cifake.py and src/common/metrics.py):
- images: float tensors in [0, 1], shape (3, 224, 224); NO normalisation and NO resize
  here (the attacks work on the 224x224 crop, resize/normalisation go inside the model);
- labels: REAL = 0, FAKE = 1.

The 9,999 crops (~1.5 GB as uint8) are decoded once and kept in memory. The decoded
tensors are cached in data/cache/ (not versioned): the first run decodes the PNGs
(~5 s), the next ones only read the cache.

Typical use:
    crops = Crops()                                        # load everything once
    ds = crops.dataset(sources=["raise", "glide"])         # real + one generator (AUC per generator)
    ds = crops.dataset(label=FAKE, exclude_jpeg_source=True)  # fakes for the JPEG test (no Firefly)
    loader = crops.loader(label=FAKE, batch_size=32)       # fakes to attack

Run as a script to build the cache and print the statistics:
    python -m src.datasets_managed.crops
"""
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets_managed.cifake import FAKE, REAL, ImageTensorDataset

DEFAULT_ROOT = "data/crops224"
DEFAULT_CACHE = "data/cache"
# columns of index.csv that hold integers (csv.DictReader reads everything as text)
INT_FIELDS = ("label", "src_width", "src_height", "crop_x", "crop_y", "jpeg_source", "alpha_opaque", "has_real_pair")


def read_index(root=DEFAULT_ROOT):
    """Rows of index.csv as dicts; integer columns converted to int ("" stays "" when not applicable)."""
    path = os.path.join(root, "index.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run src/datasets_managed/prepare_crops.py first")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in INT_FIELDS:
            if r.get(k, "") != "":  # empty = not applicable (e.g. has_real_pair of a real crop)
                r[k] = int(r[k])
    return rows


def _read_rgb(path):
    """Decode one image file into a (H, W, 3) uint8 numpy array."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_crops(root=DEFAULT_ROOT, cache_dir=DEFAULT_CACHE, workers=8):
    """Decode every crop listed in index.csv.

    Returns:
        images: uint8 tensor (N, 3, H, W)
        labels: int64 tensor (N,), REAL = 0, FAKE = 1
        meta:   list of N index rows (dicts), in the same order: meta[i]["path"], ["source"], ...
    The cache is rebuilt automatically if index.csv lists different files.
    """
    meta = read_index(root)
    paths = [r["path"] for r in meta]
    name = os.path.basename(os.path.normpath(root))  # e.g. crops224
    cache = os.path.join(cache_dir, f"{name}.pt") if cache_dir else None
    if cache and os.path.exists(cache):
        d = torch.load(cache)
        # the cache is valid only if it holds exactly the files of index.csv, in the same order
        if d["paths"] == paths:
            return d["images"], d["labels"], meta
        print(f"{cache} does not match {root}/index.csv: rebuilding it")

    # decode in parallel threads; map keeps the order of index.csv
    with ThreadPoolExecutor(workers) as ex:
        it = ex.map(_read_rgb, (os.path.join(root, p) for p in paths), chunksize=64)
        arrays = list(tqdm(it, total=len(paths), desc="decode crops", unit="img"))
    # all the crops must have the same size, otherwise they cannot be stacked into one tensor
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"crops have different sizes: {shapes}")
    # (N, H, W, 3) -> (N, 3, H, W), the PyTorch layout
    images = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor([r["label"] for r in meta], dtype=torch.int64)

    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        torch.save({"images": images, "labels": labels, "paths": paths}, cache)
    return images, labels, meta


class Crops:
    """All the crops in memory, with filters to pick the subsets used by the experiments.

    Every dataset returned by this class yields (image (3, H, W) float in [0, 1], label, index),
    where index points into self.meta: self.meta[index]["path"] is the file of the image.
    """

    def __init__(self, root=DEFAULT_ROOT, cache_dir=DEFAULT_CACHE, workers=8):
        self.root = root
        self.images, self.labels, self.meta = load_crops(root, cache_dir, workers)
        self.sources = sorted({r["source"] for r in self.meta})        # "raise" + the generators
        self.generators = [s for s in self.sources if s != "raise"]   # only the generators

    def indices(self, sources=None, label=None, exclude_jpeg_source=False, paired_only=False):
        """Indices of the crops that pass ALL the filters.

        Args:
            sources: a source name or a list of them ("raise" and/or generator names); None = all.
            label: REAL or FAKE; None = both.
            exclude_jpeg_source: drop crops whose source was already JPEG (Firefly), for the JPEG test.
            paired_only: drop fakes whose real RAISE photo is missing (r0bf7f938t).
        Returns:
            int64 tensor of indices, in index.csv order.
        """
        if isinstance(sources, str):
            sources = [sources]  # a single name is accepted too
        # a typo in a source name would silently select nothing: raise an error instead
        unknown = set(sources or []) - set(self.sources)
        if unknown:
            raise ValueError(f"unknown sources {sorted(unknown)}; available: {self.sources}")
        keep = []
        for i, r in enumerate(self.meta):  # a crop is kept only if no filter rejects it
            if sources is not None and r["source"] not in sources:
                continue
            if label is not None and r["label"] != label:
                continue
            if exclude_jpeg_source and r["jpeg_source"] == 1:
                continue
            if paired_only and r["label"] == FAKE and r["has_real_pair"] == 0:
                continue
            keep.append(i)
        return torch.tensor(keep, dtype=torch.int64)

    def generator_vs_real(self, generator, **filters):
        """Indices of all the real crops + the fakes of ONE generator (for the AUC per generator)."""
        if generator not in self.generators:
            raise ValueError(f"unknown generator {generator!r}; available: {self.generators}")
        return self.indices(sources=["raise", generator], **filters)

    def dataset(self, indices=None, **filters):
        """Dataset of the crops given by `indices`, or selected with the filters of indices()."""
        if indices is None:
            indices = self.indices(**filters)
        elif filters:
            raise ValueError("give either indices or filters, not both")
        return ImageTensorDataset(self.images, self.labels, indices)

    def loader(self, batch_size=64, indices=None, num_workers=0, **filters):
        """DataLoader in index.csv order (no shuffling: the crops are only evaluated and attacked)."""
        return DataLoader(self.dataset(indices, **filters), batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=torch.cuda.is_available())


if __name__ == "__main__":
    import time

    t0 = time.time()
    crops = Crops()
    print(f"loaded {len(crops.meta)} crops in {time.time() - t0:.1f} s "
          f"({crops.images.numel() / 1e9:.2f} GB as uint8)")
    print(f"{'source':22s} {'label':>5s} {'crops':>6s} {'no JPEG src':>12s} {'paired':>7s}")
    for s in crops.sources:
        n = len(crops.indices(sources=s))
        n_nojpeg = len(crops.indices(sources=s, exclude_jpeg_source=True))
        n_paired = len(crops.indices(sources=s, paired_only=True))
        lab = "REAL" if s == "raise" else "FAKE"
        print(f"{s:22s} {lab:>5s} {n:6d} {n_nojpeg:12d} {n_paired:7d}")
    print(f"JPEG test (no Firefly): {len(crops.indices(label=FAKE, exclude_jpeg_source=True))} fakes, "
          f"{len(crops.indices(label=REAL))} reals")
    ds = crops.dataset(indices=crops.generator_vs_real("glide"))
    x, y, j = ds[0]
    print(f"glide vs real: {len(ds)} crops; item: image {tuple(x.shape)} {x.dtype} "
          f"in [{x.min():.2f}, {x.max():.2f}], label {y}, file {crops.meta[j]['path']}")
