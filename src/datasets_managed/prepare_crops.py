#!/usr/bin/env python3
"""Build the common evaluation set: one 224x224 center crop of every RAISE and Synthbuster image.

Why (agreed with the professor, see doc/markdown/project/question.md):
- all three detectors are attacked and evaluated on the SAME images, at ONE input resolution;
- the images are CROPPED, never resized: resizing removes the high-frequency traces
  (camera noise, generator artifacts). The small CNN and ResNet-18 resize the crop
  INSIDE the model, so the perturbation is always computed on the same 224x224 image;
- every crop is converted to RGB (DALL-E 3 is RGBA) and saved as PNG (lossless),
  so real and fake images have the same format.

Output layout:
    data/crops224/
    ├── real/
    │   └── raise/<ID>.png                 999 crops (r0bf7f938t is corrupt, see convert_raise.py)
    ├── fake/
    │   ├── dalle2/<ID>.png                1,000 crops per generator
    │   ├── dalle3/<ID>.png
    │   ├── firefly/<ID>.png               source already JPEG (q=95): excluded from the JPEG test
    │   ├── glide/<ID>.png
    │   ├── midjourney-v5/<ID>.png
    │   ├── stable-diffusion-1-3/<ID>.png
    │   ├── stable-diffusion-1-4/<ID>.png
    │   ├── stable-diffusion-2/<ID>.png
    │   └── stable-diffusion-xl/<ID>.png
    └── index.csv                          one row per crop (see FIELDS)

Usage (from the root of the repository):
    python src/datasets_managed/prepare_crops.py [--raise-dir data/raise_png] [--synthbuster-dir data/synthbuster]
                                                 [--out data/crops224] [--size 224] [--workers 4] [--verify]

Resumable: crops that already exist are not recomputed (their row of index.csv is
rebuilt from the source header, which is fast). Each PNG is written to a temporary
file and renamed only when it is complete.
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None  # RAISE photos are ~16 Mpx: disable the decompression-bomb check

REAL, FAKE = 0, 1
# columns of index.csv, in this order
FIELDS = [
    "path",          # crop path, relative to the output folder (e.g. fake/glide/r000da54ft.png)
    "id",            # RAISE image ID, shared by a real photo and the fakes generated from it
    "label",         # REAL = 0, FAKE = 1
    "source",        # "raise" or the Synthbuster generator folder name
    "src_format",    # format detected from the CONTENT (Firefly: JPEG despite the .png extension)
    "src_mode",      # colour mode of the source (RGB, RGBA, ...)
    "src_width", "src_height",
    "crop_x", "crop_y",  # top-left corner of the crop in the source image
    "jpeg_source",   # 1 if the source was already JPEG-compressed: exclude from the JPEG test
    "alpha_opaque",  # RGBA only: 1 if the alpha channel was fully opaque (dropping it loses nothing)
    "has_real_pair", # fakes only: 1 if the real RAISE crop with the same ID exists
]


def center_box(w, h, size):
    """Box (left, top, right, bottom) of the size x size center crop."""
    left, top = (w - size) // 2, (h - size) // 2  # integer division: the crop starts on a whole pixel
    return left, top, left + size, top + size


def crop_one(src, dst, size, verify):
    """Crop one image. Returns (dst, status, info): status ok / skip / FAIL, info = dict of index fields."""
    try:
        with Image.open(src) as im:
            # Image.open reads only the header: format, mode and size are known before decoding
            fmt, mode, (w, h) = im.format, im.mode, im.size
            if w < size or h < size:
                raise ValueError(f"image {w}x{h} smaller than the crop {size}x{size}")
            box = center_box(w, h, size)
            info = {
                "src_format": fmt, "src_mode": mode, "src_width": w, "src_height": h,
                "crop_x": box[0], "crop_y": box[1],
                "jpeg_source": int(fmt == "JPEG"), "alpha_opaque": "",
            }
            # does the source have a transparency channel? (RGBA, grey + alpha, or palette with transparency)
            has_alpha = mode in ("RGBA", "LA") or (mode == "P" and "transparency" in im.info)
            done = os.path.exists(dst)  # crop already saved by a previous run
            if done and not has_alpha:  # already done: only the header was read
                return dst, "skip", info

            crop = im.crop(box)  # the pixels are decoded here
            if has_alpha:  # recomputed also when skipping, so index.csv is always complete
                alpha = crop.convert("RGBA").getchannel("A")
                # getextrema() = (min, max): min 255 means every pixel is fully opaque
                info["alpha_opaque"] = int(alpha.getextrema()[0] == 255)
            if done:
                return dst, "skip", info
            crop = crop.convert("RGB")  # drops the alpha channel (DALL-E 3)

        # write to a temporary file first: if the script stops here, no half-written PNG remains
        tmp = dst + ".tmp"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        crop.save(tmp, format="PNG")  # no metadata is copied
        if verify:  # optional: read the file back and compare it pixel by pixel
            with Image.open(tmp) as back:
                if back.size != (size, size) or not np.array_equal(np.asarray(back), np.asarray(crop)):
                    raise ValueError("saved PNG differs from the crop")
        os.replace(tmp, dst)  # atomic rename: the final file is either complete or absent
        return dst, "ok", info
    except Exception as e:  # noqa: BLE001 - report and continue with the other images
        if os.path.exists(dst + ".tmp"):
            os.remove(dst + ".tmp")
        return dst, "FAIL", {"error": str(e)}


def list_jobs(raise_dir, sb_dir, out):
    """All (src, dst, id, label, source) to process. Only *.png files are taken."""
    jobs = []
    for f in sorted(os.listdir(raise_dir)):
        if f.lower().endswith(".png"):
            # f[:-4] removes ".png": the file name is the RAISE image ID
            jobs.append((os.path.join(raise_dir, f), os.path.join(out, "real", "raise", f), f[:-4], REAL, "raise"))
    # every sub-folder of Synthbuster is one generator
    generators = sorted(d for d in os.listdir(sb_dir) if os.path.isdir(os.path.join(sb_dir, d)))
    for g in generators:
        for f in sorted(os.listdir(os.path.join(sb_dir, g))):
            if f.lower().endswith(".png"):  # skips generate.py, files.txt, prompts.txt in dalle2/
                jobs.append((os.path.join(sb_dir, g, f), os.path.join(out, "fake", g, f), f[:-4], FAKE, g))
    return jobs, generators


def main():
    # command line options (the module docstring is the help text)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raise-dir", default="data/raise_png", help="RAISE PNG files (from convert_raise.py)")
    p.add_argument("--synthbuster-dir", default="data/synthbuster", help="Synthbuster root, one folder per generator")
    p.add_argument("--out", default="data/crops224", help="output folder")
    p.add_argument("--size", type=int, default=224, help="side of the square center crop")
    p.add_argument("--workers", type=int, default=4, help="parallel processes")
    p.add_argument("--verify", action="store_true", help="re-open every saved PNG and compare it with the crop")
    a = p.parse_args()

    jobs, generators = list_jobs(a.raise_dir, a.synthbuster_dir, a.out)
    n_real = sum(1 for j in jobs if j[3] == REAL)  # j[3] is the label
    # stop early if one of the two input folders is empty (wrong path)
    if n_real == 0 or len(jobs) == n_real:
        sys.exit(f"Nothing to crop: {n_real} real images in {a.raise_dir}, "
                 f"{len(jobs) - n_real} fake images in {a.synthbuster_dir}")
    print(f"{n_real} real images, {len(jobs) - n_real} fake images from {len(generators)} generators: "
          f"{', '.join(generators)}")

    # the workers return only dst: this dict gives back the id, label and source of each job
    meta = {dst: (img_id, label, source) for _, dst, img_id, label, source in jobs}
    rows, failed, counts = [], [], {"ok": 0, "skip": 0, "FAIL": 0}
    # parallel processes (decoding ~16 Mpx photos is CPU-bound); results arrive in any order
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(crop_one, src, dst, a.size, a.verify) for src, dst, *_ in jobs]
        bar = tqdm(as_completed(futs), total=len(futs), unit="img", desc=f"crop {a.size}x{a.size}", dynamic_ncols=True)
        for fut in bar:
            dst, status, info = fut.result()
            counts[status] += 1
            img_id, label, source = meta[dst]
            if status == "FAIL":
                failed.append(os.path.relpath(dst, a.out))
                tqdm.write(f"FAIL {source}/{img_id}: {info['error']}")
            else:
                rows.append({"path": os.path.relpath(dst, a.out), "id": img_id, "label": label, "source": source, **info})
            bar.set_postfix(ok=counts["ok"], skip=counts["skip"], fail=counts["FAIL"])

    # pairing: does every fake have its real counterpart?
    real_ids = {r["id"] for r in rows if r["label"] == REAL}
    for r in rows:
        r["has_real_pair"] = int(r["id"] in real_ids) if r["label"] == FAKE else ""

    # fixed order of index.csv: real first, then the generators in alphabetical order, then by ID
    rows.sort(key=lambda r: (r["label"], r["source"], r["id"]))
    index = os.path.join(a.out, "index.csv")
    with open(index, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    # summary per folder
    print(f"\nCropped {counts['ok']}, skipped {counts['skip']} (already done), failed {counts['FAIL']}.")
    print(f"{'folder':32s} {'crops':>6s} {'JPEG src':>9s} {'RGBA src':>9s} {'no real pair':>13s}")
    for source in ["raise"] + generators:
        rs = [r for r in rows if r["source"] == source]
        folder = os.path.join("real" if source == "raise" else "fake", source)
        rgba = sum(r["src_mode"] == "RGBA" for r in rs)
        no_pair = sum(r["has_real_pair"] == 0 for r in rs)
        print(f"{folder:32s} {len(rs):6d} {sum(r['jpeg_source'] for r in rs):9d} {rgba:9d} {no_pair:13d}")
    # crops with real transparency would lose information when the alpha channel is dropped
    not_opaque = [r["path"] for r in rows if r["alpha_opaque"] == 0]
    if not_opaque:
        print(f"WARNING: {len(not_opaque)} crops had a non-opaque alpha channel, e.g. {not_opaque[0]}")
    print(f"Index written to {index}")

    if failed:
        print(f"Failed: {' '.join(failed)}  -> rerun the script to retry", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
