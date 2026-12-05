# Setup

How to prepare the project on a new machine: the Python environment and the three datasets. Run every command from the root of the repository.

Dataset contents and notes: [datasets.md](../data/datasets.md).

## Requirements

- Linux with Python 3.12
- an NVIDIA GPU with CUDA (optional, but training and attacks are much slower on the CPU)
- ~45 GB of free disk space: ~36 GB of data + ~6 GB for the Python environment
- a Kaggle account (only for CIFAKE)

---

## 1. Clone the repository

```bash
git clone https://github.com/Michael-Bernasconi/Fooling-a-fake-image-detector.git
cd Fooling-a-fake-image-detector
```

## 2. Python environment (venv)

Create the virtual environment in `.venv/` (not versioned) and install the libraries listed in [requirements.txt](../../../requirements.txt):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run `source .venv/bin/activate` again in every new terminal. The prompt then starts with `(.venv)`. To leave the environment, run `deactivate`.

**VS Code:** `Ctrl+Shift+P` → *Python: Select Interpreter* → choose `.venv`.

**Check the GPU:**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

It should print `True`. If it prints `False`, the code still runs on the CPU, but much more slowly.

| Library | Version tested | Used for |
|---|---|---|
| torch | 2.15.0 (CUDA 13.2) | detectors, training, FGSM/PGD |
| torchvision | 0.29.2 | ResNet-18, image transforms |
| pillow | 13.0.0 | reading PNG / JPEG / TIFF, JPEG compression |
| numpy | 2.5.5 | arrays, PSNR |
| scikit-learn | 1.9.1 | AUC |
| matplotlib | 3.11.2 | plots |
| tqdm | 4.70.1 | progress bars |

## 3. Datasets

The datasets are not in the repository (`data/` is in `.gitignore`). Download them into `data/`.

### 3.1 CIFAKE (~470 MB)

1. Log in at https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images and click *Download*. You get `archive.zip`.
2. Extract it:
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

1. On http://loki.disi.unitn.it/RAISE/download.html, download the CSV of the **RAISE-1k** subset and save it as `data/RAISE_1k.csv`.
2. Download the 1,000 TIFF images listed in the CSV with [src/datasets_managed/download_raise.py](../../../src/datasets_managed/download_raise.py):
   ```bash
   python src/datasets_managed/download_raise.py --csv data/RAISE_1k.csv --out data/raise --workers 10
   ```
   The download takes a few hours, because the server is slow (~0.4 MB/s per connection). If it stops, run the same command again: images already downloaded are skipped.

## 4. Check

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

Count the files:

```bash
ls data/archive/train/FAKE | wc -l     # 50000
ls data/synthbuster/*/*.png | wc -l    # 9000
ls data/raise/*.TIF | wc -l            # 1000
```
