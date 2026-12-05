# `src/datasets_managed/cifake.py`

Loader of **CIFAKE**: train / validation / test splits as PyTorch datasets and data loaders.

Source: [src/datasets_managed/cifake.py](../../../src/datasets_managed/cifake.py) · dataset description: [datasets.md](datasets.md#1-cifake-real-and-ai-generated-synthetic-images) · download: [setup.md](../project/setup.md#31-cifake-470-mb)

## Goal

**Give the CIFAKE images to the detectors, ready to use, for training and for the attacks.**

- Two of the three detectors (small CNN and ResNet-18) must be **trained by us**, which needs thousands of real and fake images with the right label.
- This file reads the 120,000 images from the folders and splits them into three groups, each with its own job:

| Group | Images | Job |
|---|---|---|
| **Train** | 90,000 | the detector **learns** from these |
| **Validation** | 10,000 | checks during training that the detector is really learning, not just memorising |
| **Test** | 20,000 | measures how good the detector is on images it has **never seen**. These are also the images we **attack**. |

The test images are kept separate because a detector evaluated on the images it learned from looks better than it is, like a student who saw the exam questions in advance.

## Conventions

Same as the rest of the project:

- images are float tensors in **[0, 1]**, shape `(3, 32, 32)`. There is **no normalisation** here: the attacks work in pixel space, so any normalisation goes inside the model;
- labels: `REAL = 0`, `FAKE = 1`.

## Splits

| Split | Images | REAL | FAKE | Where it comes from |
|---|---|---|---|---|
| train | 90,000 | 45,000 | 45,000 | official train split, minus the validation set |
| val | 10,000 | 5,000 | 5,000 | 10% of the official train split, **stratified** by class, fixed by `seed` |
| test | 20,000 | 10,000 | 10,000 | official test split, never used for training or model selection |

Train and validation have no images in common (checked).

## In memory, with a cache

- The 120,000 images take ~370 MB as uint8, so every split is decoded once and kept in memory.
- The decoded tensors are saved in `data/cache/cifake_{train,test}.pt` (not versioned).
- The first run takes ~1 min, the next ones ~1 s. One epoch of loading (90,000 images) takes ~5 s.
- To rebuild the cache, delete `data/cache/`.

## Contents

| Name | What it does |
|---|---|
| `REAL`, `FAKE`, `CLASSES` | labels and folder name → label map |
| `load_split(split, root, cache_dir, workers=8)` | decodes `"train"` or `"test"` (with parallel threads) or reads it from the cache. Returns `images` (uint8 `(N, 3, 32, 32)`), `labels` (int64 `(N,)`) and `files` (paths relative to `data/archive/`, in the same order). |
| `ImageTensorDataset(images, labels, indices=None, transform=None)` | dataset over the in-memory images. Every item is `(image float [0,1], label, index)`; the index gives the file: `files[index]`. |
| `stratified_split(labels, fraction, seed=0)` | splits the indices into `(keep, held_out)`, with `fraction` of **each** class in `held_out` |
| `random_hflip(x)` | horizontal flip with probability 0.5. It is the only augmentation, because it does not change the generation traces. |
| `cifake_datasets(root, val_fraction=0.1, seed=0, augment=True, cache_dir)` | returns `(train, val, test, files)`. The flip is applied to the training set only. |
| `cifake_loaders(batch_size=128, ..., num_workers=2)` | the same, as `DataLoader`s. Train is shuffled with a seeded generator; val and test are not shuffled. |

## Usage

```python
from src.datasets_managed.cifake import cifake_loaders

train_loader, val_loader, test_loader, files = cifake_loaders(batch_size=128)
for x, y, idx in train_loader:   # x: (B, 3, 32, 32) in [0, 1], y: (B,) 0/1, idx: index in the split
    ...
```

To build the cache and print the statistics of the splits, run from the root of the repository:

```bash
python -m src.datasets_managed.cifake
```

## Check

- The sizes and class balance of the splits are those in the table above.
- Every label matches the folder of its file (`REAL/` → 0, `FAKE/` → 1).
- Batches have shape `(B, 3, 32, 32)`, values in [0, 1] and contain both classes.
