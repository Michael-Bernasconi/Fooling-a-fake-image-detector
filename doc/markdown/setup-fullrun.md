# Setup and full run

How to reproduce the whole project on a new machine, from an empty folder to the final tables and plots: Python environment, datasets, data preparation, training of the detectors, attacks, tables and plots. Every command is run from the root of the repository, with the virtual environment active.

Dataset contents and notes: [data.md: Datasets](data.md#datasets).

## Requirements

- Linux with Python 3.12
- an NVIDIA GPU with CUDA (optional, but training and attacks are much slower on the CPU). The times below are measured on an RTX 4050 Laptop GPU (6 GB).
- ~65 GB of free disk space: ~57 GB of data + ~6 GB for the Python environment + ~1 GB for the CLIP weights. The Synthbuster zip needs 12.4 GB more while it is extracted.
- a Kaggle account (only for CIFAKE)

## Overview

| Step | What it does |
|---|---|
| [1](#1-cloning-the-repository)–[2](#2-python-environment-venv) | repository and Python environment |
| [3](#3-datasets) | download of CIFAKE, Synthbuster, RAISE-1k |
| [4](#4-checking-the-downloads) | check of the downloaded files |
| [5](#5-data-preparation) | RAISE TIFF → sRGB PNG, 224×224 crops, caches |
| [6](#6-training-and-loading-the-detectors) | training of the small CNN and ResNet-18, download of UnivFD |
| [7](#7-checking-the-attack-code) | comparison of the FGSM / PGD of the project with torchattacks |
| [8](#8-evaluation-of-the-detectors-on-the-clean-crops) | clean accuracy and AUC of the three detectors |
| [9](#9-running-the-experiments) | attacks: ε budget, transfer, JPEG, noise control |
| [10](#10-tables-and-plots) | tables, plots and examples for the report |

---

## 1. Cloning the repository

```bash
git clone https://github.com/Michael-Bernasconi/Fooling-a-fake-image-detector.git
cd Fooling-a-fake-image-detector
```

## 2. Python environment (venv)

The virtual environment is created in `.venv/` (not versioned), then the libraries listed in [requirements.txt](../../requirements.txt) are installed:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`source .venv/bin/activate` must be run again in every new terminal. The prompt then starts with `(.venv)`. The command `deactivate` leaves the environment.

**VS Code:** the interpreter is selected with `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.

**GPU check:**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

It should print `True`. If it prints `False`, the code still runs on the CPU, but much more slowly.

| Library | Version tested | Used for |
|---|---|---|
| torch | 2.15.0 (CUDA 13.2) | detectors, training, FGSM/PGD |
| torchvision | 0.29.2 | ResNet-18, image transforms |
| pillow | 13.0.0 | reading PNG / JPEG / TIFF, JPEG compression, colour profiles |
| numpy | 2.5.5 | arrays, PSNR |
| scipy | 1.18.1 | WPSNR (FFT convolution) |
| scikit-learn | 1.9.1 | AUC |
| matplotlib | 3.11.2 | plots |
| tqdm | 4.70.1 | progress bars |
| torchattacks | 3.5.1 | only to check the FGSM / PGD of the project (step 7) |
| clip (OpenAI, from GitHub) | 1.0 | CLIP ViT-L/14, the backbone of UnivFD |

## 3. Datasets

The datasets are not in the repository (`data/` is in `.gitignore`). They are downloaded into `data/`.

### 3.1 CIFAKE (~470 MB)

1. After logging in at https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images, the *Download* button gives the file `archive.zip`.
2. The archive is extracted:
   ```bash
   unzip archive.zip -d data/archive
   rm archive.zip
   ```

### 3.2 Synthbuster (12.4 GB zip, no account needed)

```bash
wget -O synthbuster.zip "https://zenodo.org/api/records/10066460/files/synthbuster.zip/content"
md5sum synthbuster.zip            # must be 0695bd328e16ea21c5c9cc2ae1d994ff
unzip synthbuster.zip -d data     # creates data/synthbuster/
rm synthbuster.zip
```

### 3.3 RAISE-1k (~22 GB, real images for Synthbuster)

1. The CSV of the **RAISE-1k** subset is downloaded from http://loki.disi.unitn.it/RAISE/download.html and saved as `data/RAISE_1k.csv`.
2. The 1,000 TIFF images listed in the CSV are downloaded with [src/datasets_managed/download_raise.py](../../src/datasets_managed/download_raise.py):
   ```bash
   python src/datasets_managed/download_raise.py --csv data/RAISE_1k.csv --out data/raise --workers 10
   ```
   The download takes a few hours, because the server is slow (~0.4 MB/s per connection). If it stops, the same command can be run again: images already downloaded are skipped. Details: [data.md: RAISE download](data.md#srcdatasets_manageddownload_raisepy).

## 4. Checking the downloads

Expected layout:

```
data/
├── archive/                 # CIFAKE
│   ├── train/{REAL,FAKE}/   # 50,000 + 50,000 JPEG, 32×32
│   └── test/{REAL,FAKE}/    # 10,000 + 10,000 JPEG, 32×32
├── synthbuster/             # 9 folders × 1,000 fake PNG + prompts.csv
├── RAISE_1k.csv
└── raise/                   # 1,000 real TIFF
```

File count:

```bash
ls data/archive/train/FAKE | wc -l     # 50000
ls data/synthbuster/*/*.png | wc -l    # 9000
ls data/raise/*.TIF | wc -l            # 1000
```

## 5. Data preparation

### 5.1 RAISE: TIFF → sRGB PNG (~19 min)

The real photos become PNG, like the fakes, and the 256 Adobe RGB photos are converted to sRGB. One TIFF (`r0bf7f938t`) is corrupt on the RAISE server and is left out, so the real class has 999 images. Details: [data.md: RAISE conversion](data.md#srcdatasets_managedconvert_raisepy).

```bash
python src/datasets_managed/convert_raise.py --src data/raise --out data/raise_png --workers 4 --verify
```

### 5.2 224×224 center crops of RAISE + Synthbuster (~3 min)

One 224×224 center crop of every real and fake image, saved as PNG, with `data/crops224/index.csv`. This is the common evaluation set of the three detectors. Details: [data.md: crops preparation](data.md#srcdatasets_managedprepare_cropspy).

```bash
python src/datasets_managed/prepare_crops.py --raise-dir data/raise_png --synthbuster-dir data/synthbuster --out data/crops224 --workers 4 --verify
```

Expected at the end: 999 real crops, 1,000 crops per generator, no failures.

Both scripts can be stopped and run again: the files already written are skipped.

### 5.3 Caches (optional, ~1 min)

CIFAKE and the crops are decoded once and saved in `data/cache/`. The first script that needs them builds the cache by itself. These two commands only build it in advance and print the statistics. Details: [data.md: CIFAKE loader](data.md#srcdatasets_managedcifakepy), [data.md: crops loader](data.md#srcdatasets_managedcropspy).

```bash
python -m src.datasets_managed.cifake     # 90,000 train / 10,000 val / 20,000 test
python -m src.datasets_managed.crops      # 9,999 crops, counts per source
```

## 6. Training and loading the detectors

The weights are saved in `data/weights/` (not versioned). The training history is saved in `results/detectors/`.

```bash
python -m src.detectors.small_cnn                  # ~2.5 min -> data/weights/small_cnn/small_cnn.pt
python -m src.detectors.resnet18                   # ~5 min   -> data/weights/resnet18/resnet18.pt
python -m src.detectors.univfd --per-source 100    # no training: quick check on 1,000 crops
```

- Small CNN and ResNet-18 are trained on CIFAKE. Each command prints the best epoch on validation, then the result on the test set. ResNet-18 downloads the ImageNet weights (~45 MB) the first time. Details: [detectors.md: Small CNN](detectors.md#srcdetectorssmall_cnnpy), [detectors.md: ResNet-18](detectors.md#srcdetectorsresnet18py).
- UnivFD is not trained. The first run downloads CLIP ViT-L/14 (~900 MB, ~7 min, into `~/.cache/clip`) and the linear layer of the authors (`data/weights/univfd/fc_weights.pth`, 4 KB). The next runs load the model in ~20 s. Details: [detectors.md: UnivFD](detectors.md#srcdetectorsunivfdpy).
- Training on the GPU is not exactly reproducible, even with the same seed. A new training gives numbers very close to those of the report, but not identical.

## 7. Checking the attack code

Optional but recommended. It trains a throwaway CNN and checks that the FGSM and PGD of the project give the same result as the `torchattacks` library. Details: [attacks.md: comparison with torchattacks](attacks.md#srcattackscompare_torchattackspy).

```bash
python -m src.attacks.compare_torchattacks    # a few minutes -> results/attack_check/compare_torchattacks.csv
```

Every deterministic row must say `MATCH`, and the script must end with exit code 0.

## 8. Evaluation of the detectors on the clean crops

Accuracy and AUC per generator of each detector on the 9,999 clean crops, saved in `results/detectors/`. Details: [detectors.md: evaluation on the crops](detectors.md#srcdetectorseval_cropspy).

```bash
python -m src.detectors.eval_crops small_cnn    # a few seconds
python -m src.detectors.eval_crops resnet18     # a few seconds
python -m src.detectors.eval_crops univfd       # ~6-7 min
```

## 9. Running the experiments

Each run attacks one source detector (white-box) on one dataset, with FGSM and PGD at ε = 1, 2, 4, 8 /255. In the same pass it measures the transfer to the other detectors and the robustness to JPEG. The results go to `results/experiments/`. Details: [experiments.md: Running the attacks](experiments.md#srcexperimentsrun_attackspy).

```bash
python -m src.experiments.run_attacks small_cnn cifake   # ~5-10 min
python -m src.experiments.run_attacks resnet18 cifake    # ~5-10 min
python -m src.experiments.run_attacks small_cnn crops    # ~25 min (transfer CNN -> UnivFD)
python -m src.experiments.run_attacks resnet18 crops     # ~25 min (transfer ResNet-18 -> UnivFD)
python -m src.experiments.run_attacks univfd crops       # ~7 h (white-box UnivFD)
```

- The runs must follow this order. The first `crops` run also computes the clean scores of the three detectors on the crops (~6 min) and saves them for the other runs.
- The runs can be stopped (Ctrl+C, shutdown) and resumed. The same command starts again from the first part that is missing, and the result is the same as a run without interruptions. This matters mostly for the UnivFD run.
- For a quick test of the whole chain, the options `--limit 3 --out-dir results/test_run` are added: only the first 3 images of every source and label are used, and the results go to a separate folder. A separate folder must always be used for these tests: the saved parts of a test run would otherwise be reused by the full run. `summarize` accepts the same `--out-dir`. `noise_control` is skipped in this test: it has no `--limit` option and always uses all the images. `results/test_run/` is deleted afterwards.

Then the control experiment: random noise of the same size as the attacks, instead of the gradient. It reads the clean scores saved by the runs above, so it must come after them. Details: [experiments.md: Noise control](experiments.md#srcexperimentsnoise_controlpy).

```bash
python -m src.experiments.noise_control    # ~10 min (almost all for UnivFD)
```

## 10. Tables and plots

```bash
python -m src.experiments.summarize
```

It reads `results/experiments/`, rebuilds `results/experiments/summary/` from scratch and overwrites [results.md](results.md). Details: [experiments.md: Tables and plots](experiments.md#srcexperimentssummarizepy).

```
doc/markdown/results.md       # all the main tables, in Markdown

results/experiments/summary/
├── tables/         # the complete tables, as CSV
├── plots/          # the figures of the report, as PDF
└── examples/       # original and attacked images, as PDF (plus examples.png, for the presentation)
```

It also works while a run is still in progress: it uses the parts saved so far and says so at the top of `results.md`.
