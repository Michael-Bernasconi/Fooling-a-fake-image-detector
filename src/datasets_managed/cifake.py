"""CIFAKE loader: train / validation / test splits as PyTorch datasets and data loaders.

Layout on disk (see doc/markdown/project/setup.md):
    data/archive/{train,test}/{REAL,FAKE}/*.jpg     32x32 RGB JPEG

Conventions (same as src/common/metrics.py):
- images: float tensors in [0, 1], shape (3, 32, 32); NO normalisation here
  (the attacks work in pixel space, any normalisation goes inside the model);
- labels: REAL = 0, FAKE = 1.

The 120,000 images are small (~370 MB as uint8), so every split is decoded once and
kept in memory. The decoded tensors are cached in data/cache/ (not versioned): the
first run takes ~1 min, the next ones ~1 s.

Run as a script to build the cache and print the statistics:
    python -m src.datasets_managed.cifake
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REAL, FAKE = 0, 1
CLASSES = {"REAL": REAL, "FAKE": FAKE}  # folder name -> label
DEFAULT_ROOT = "data/archive"
DEFAULT_CACHE = "data/cache"


def _read_rgb(path):
    """Decode one image file into a (H, W, 3) uint8 numpy array."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_split(split, root=DEFAULT_ROOT, cache_dir=DEFAULT_CACHE, workers=8):
    """Decode a whole split ("train" or "test").

    Returns:
        images: uint8 tensor (N, 3, 32, 32)
        labels: int64 tensor (N,), REAL = 0, FAKE = 1
        files:  list of N paths relative to `root` (e.g. "train/FAKE/1000 (10).jpg"),
                in the same order, to trace an image back to its file.
    """
    # fast path: the split was already decoded in a previous run
    cache = os.path.join(cache_dir, f"cifake_{split}.pt") if cache_dir else None
    if cache and os.path.exists(cache):
        d = torch.load(cache)
        return d["images"], d["labels"], d["files"]

    # list the files of each class; sorted() gives the same order on every machine
    files, labels = [], []
    for cls, label in CLASSES.items():
        names = sorted(os.listdir(os.path.join(root, split, cls)))
        files += [os.path.join(split, cls, n) for n in names]
        labels += [label] * len(names)
    if not files:
        raise FileNotFoundError(f"no images in {os.path.join(root, split)}: see doc/markdown/project/setup.md")

    # decode in parallel threads (PIL releases the GIL while decoding); map keeps the order
    with ThreadPoolExecutor(workers) as ex:
        arrays = list(ex.map(_read_rgb, (os.path.join(root, f) for f in files), chunksize=256))
    # (N, H, W, 3) -> (N, 3, H, W), the PyTorch layout; contiguous() makes the copy compact
    images = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor(labels, dtype=torch.int64)

    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        torch.save({"images": images, "labels": labels, "files": files}, cache)
    return images, labels, files


class ImageTensorDataset(Dataset):
    """Images kept in memory as uint8, returned as float in [0, 1].

    Each item is (image (3, H, W) float in [0, 1], label int, index into the split).
    The index lets you find the file of an image: files[index].
    """

    def __init__(self, images, labels, indices=None, transform=None):
        # images and labels are shared, not copied: several datasets (train, val) can use
        # the same tensors with different indices
        self.images, self.labels = images, labels
        self.indices = torch.arange(len(labels)) if indices is None else indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])  # position of the i-th image of this dataset in the whole split
        x = self.images[j].float().div(255)  # uint8 -> float in [0, 1], one image at a time
        if self.transform is not None:
            x = self.transform(x)
        return x, int(self.labels[j]), j


def stratified_split(labels, fraction, seed=0):
    """Split indices into (keep, held_out): `fraction` of EACH class goes to held_out."""
    g = torch.Generator().manual_seed(seed)  # same split for the same seed
    keep, held = [], []
    for c in labels.unique():  # one class at a time, so both parts keep the class balance
        idx = (labels == c).nonzero(as_tuple=True)[0]   # indices of the images of class c
        idx = idx[torch.randperm(len(idx), generator=g)]  # shuffle them
        n_held = int(round(fraction * len(idx)))
        held.append(idx[:n_held])
        keep.append(idx[n_held:])
    # sorted indices: the order of the images in the split is preserved
    return torch.cat(keep).sort().values, torch.cat(held).sort().values


def random_hflip(x):
    """Horizontal flip with probability 0.5 (the only augmentation: it does not change the generation traces)."""
    return x.flip(-1) if torch.rand(()) < 0.5 else x  # flip(-1) reverses the width axis


def cifake_datasets(root=DEFAULT_ROOT, val_fraction=0.1, seed=0, augment=True, cache_dir=DEFAULT_CACHE):
    """Train / validation / test datasets.

    - validation: `val_fraction` of the official train split, stratified by class, fixed by `seed`;
    - test: the official test split (10,000 REAL + 10,000 FAKE), never used for training or model selection;
    - augment: random horizontal flip on the training set only.
    Returns (train, val, test, files) where files = {"train": [...], "test": [...]}.
    """
    tr_img, tr_lab, tr_files = load_split("train", root, cache_dir)
    te_img, te_lab, te_files = load_split("test", root, cache_dir)
    train_idx, val_idx = stratified_split(tr_lab, val_fraction, seed)
    train = ImageTensorDataset(tr_img, tr_lab, train_idx, transform=random_hflip if augment else None)
    val = ImageTensorDataset(tr_img, tr_lab, val_idx)
    test = ImageTensorDataset(te_img, te_lab)
    return train, val, test, {"train": tr_files, "test": te_files}


def cifake_loaders(batch_size=128, root=DEFAULT_ROOT, val_fraction=0.1, seed=0, augment=True,
                   num_workers=2, cache_dir=DEFAULT_CACHE):
    """DataLoaders for train (shuffled), validation and test. Returns (train, val, test, files)."""
    train, val, test, files = cifake_datasets(root, val_fraction, seed, augment, cache_dir)
    g = torch.Generator().manual_seed(seed)  # the shuffling of the training set is reproducible
    # pin_memory: faster copies to the GPU, only useful when a GPU is present
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return (DataLoader(train, shuffle=True, generator=g, **kw),
            DataLoader(val, shuffle=False, **kw),
            DataLoader(test, shuffle=False, **kw),
            files)


if __name__ == "__main__":
    import time

    t0 = time.time()
    train, val, test, files = cifake_datasets()
    print(f"loaded in {time.time() - t0:.1f} s")
    for name, ds in (("train", train), ("val", val), ("test", test)):
        lab = ds.labels[ds.indices]
        print(f"{name:5s}: {len(ds):6d} images  REAL {int((lab == REAL).sum()):6d}  FAKE {int((lab == FAKE).sum()):6d}")
    x, y, j = test[0]
    print(f"item: image {tuple(x.shape)} {x.dtype} in [{x.min():.2f}, {x.max():.2f}], label {y}, file {files['test'][j]}")
