# `src/datasets_managed/crops.py`

Loader of the **224×224 crops of RAISE + Synthbuster**, with filters to pick the subsets used by the experiments.

Source: [src/datasets_managed/crops.py](../../../src/datasets_managed/crops.py) · crops built by: [prepare_crops.md](prepare_crops.md) · same style as: [cifake.md](cifake.md)

## Goal

**Give the crops to the detectors and to the attacks, ready to use, and make it easy to pick the right images for each experiment.**

- The crops built by `prepare_crops.py` are PNG files on disk. The detectors and the attacks need PyTorch tensors with values in [0, 1].
- Each experiment needs a different group of images:

| Experiment | Images |
|---|---|
| AUC per generator | the 999 real crops + the 1,000 fakes of **one** generator |
| Attacks (ε budget, transfer) | the **fake** crops only |
| JPEG test | the crops whose source was **not** already JPEG, so without Firefly |

- This file loads all the crops once and gives each of these groups with one line of code.

## Conventions

Same as the rest of the project:

- images are float tensors in **[0, 1]**, shape `(3, 224, 224)`. There is **no resize and no normalisation** here: the attacks work on the 224×224 crop, and the detectors resize and normalise inside the model;
- labels: `REAL = 0`, `FAKE = 1`.

## In memory, with a cache

- The 9,999 crops take ~1.5 GB as uint8, so they are decoded once and kept in memory.
- The decoded tensors are saved in `data/cache/crops224.pt` (not versioned). The first run decodes the PNGs with a progress bar. The next runs only read the cache.
- If `index.csv` lists different files from the cache, for example after running `prepare_crops.py` again, the cache is rebuilt automatically. To rebuild it by hand, delete `data/cache/crops224.pt`.

## Contents

| Name | What it does |
|---|---|
| `read_index(root)` | reads `index.csv`; the integer columns become `int`, and empty cells (columns that do not apply) stay `""` |
| `load_crops(root, cache_dir, workers=8)` | decodes every crop with parallel threads, or reads the cache. Returns `images` (uint8 `(N, 3, 224, 224)`), `labels` (int64 `(N,)`) and `meta` (the rows of `index.csv`, in the same order). |
| `Crops(root, cache_dir, workers=8)` | all the crops in memory, with the filters below. Attributes: `images`, `labels`, `meta`, `sources` (`raise` + the 9 generators), `generators`. |
| `Crops.indices(sources=None, label=None, exclude_jpeg_source=False, paired_only=False)` | indices of the crops that pass **all** the filters |
| `Crops.generator_vs_real(generator, **filters)` | indices of all the real crops + the fakes of one generator |
| `Crops.dataset(indices=None, **filters)` | dataset of the chosen crops. Every item is `(image float [0,1], label, index)`, and `meta[index]` gives its row of `index.csv`. It uses `ImageTensorDataset` from [cifake.py](cifake.md). |
| `Crops.loader(batch_size=64, indices=None, num_workers=0, **filters)` | the same, as a `DataLoader`, **not shuffled**: the crops are only evaluated and attacked, never used for training |

### Filters of `Crops.indices`

| Filter | Meaning |
|---|---|
| `sources` | one source name or a list of them, e.g. `"glide"` or `["raise", "glide"]`. An unknown name raises an error. |
| `label` | `REAL` or `FAKE` |
| `exclude_jpeg_source` | drops the crops whose source was already JPEG, which are the 1,000 Firefly images. Use it for the JPEG test. |
| `paired_only` | drops the fakes whose real RAISE photo is missing, which are the 9 fakes of `r0bf7f938t` |

## Usage

```python
from src.datasets_managed.crops import Crops, FAKE, REAL

crops = Crops()                                                   # load once (~1.5 GB)

# AUC per generator: 999 real + 1,000 glide
ds = crops.dataset(indices=crops.generator_vs_real("glide"))

# images to attack: all the fakes
for x, y, idx in crops.loader(label=FAKE, batch_size=32):        # x: (B, 3, 224, 224) in [0, 1]
    ...

# JPEG test: fakes without Firefly
loader = crops.loader(label=FAKE, exclude_jpeg_source=True)

# file and generator of an image
crops.meta[idx[0]]["path"], crops.meta[idx[0]]["source"]
```

To build the cache and print the statistics, run from the root of the repository:

```bash
python -m src.datasets_managed.crops
```

It prints, for every source, the number of crops, how many are left without JPEG sources, and how many have a real pair. Then it prints one item of the `glide` vs real dataset. Expected:

| Source | Crops | Without JPEG source | Paired |
|---|---|---|---|
| `raise` | 999 | 999 | 999 |
| each generator except Firefly | 1,000 | 1,000 | 999 |
| `firefly` | 1,000 | 0 | 999 |

For the JPEG test this gives 8,000 fakes and 999 reals.

## Check

On 2026-12-05 `python -m src.datasets_managed.crops` built the cache: 9,999 crops decoded in about 3 s and loaded in about 5 s, 1.51 GB as uint8. It was run again after the crops were rebuilt with the sRGB conversion, with the same counts.

- Every count matches the expected table above: 999 real crops and 1,000 per generator. The JPEG filter removes only Firefly, and `paired_only` removes only one fake per generator.
- JPEG test: 8,000 fakes and 999 reals.
- `glide` vs real: 1,999 crops (999 + 1,000).
- The first item has shape `(3, 224, 224)`, type `float32` and values in [0, 1]. Its label 0 matches its file, `real/raise/r000da54ft.png`.
