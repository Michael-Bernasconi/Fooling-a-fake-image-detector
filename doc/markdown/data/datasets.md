# Datasets

This project uses two datasets, both listed in the course project sheet. Synthbuster contains only fake images, so its real counterpart, **RAISE-1k**, is used as a third source (section 3).

How to download them: [setup.md](../project/setup.md#3-datasets).

| | CIFAKE | Synthbuster (fake) | RAISE-1k (real, for Synthbuster) |
|---|---|---|---|
| Content | 60k real + 60k fake | 9,000 fake (9 generators × 1,000) | 1,000 real photos |
| Source | CIFAR-10 / Stable Diffusion v1.4 | DALL·E 2/3, Firefly, Midjourney v5, SD 1.3/1.4/2/XL, GLIDE | Nikon D7000 / D90 / D40 |
| Resolution | 32×32 | 256×256 to 2688×1536, varies by generator | 4928×3264, 4288×2848, 3008×2000 |
| Size on disk | ~470 MB | ~13 GB | ~20 GB (TIFF) |
| Compression | JPEG | Lossless PNG, except Firefly (JPEG, quality 95) | Lossless (LZW TIFF, from RAW) |
| Local path | `data/archive/` | `data/synthbuster/` | `data/raise/` |
| Main use here | Train/attack the small CNN and ResNet-18 | Attack UnivFD; robustness tests (with RAISE) | Real class for Synthbuster |

---

## 1. CIFAKE: Real and AI-Generated Synthetic Images

- **Source:** https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
- **Paper:** J. J. Bird, A. Lotfi, *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*, arXiv:2303.14126 (2023). https://arxiv.org/abs/2303.14126

### How it was built
- **REAL:** the images come straight from **CIFAR-10** (Krizhevsky, 2009). It has 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
- **FAKE:** the images were generated with **Stable Diffusion v1.4** (`CompVis/stable-diffusion-v1-4`) for the same 10 classes:
  - Prompts have the form *"a photograph of a/an {class modifier}"*, for example "aircraft", "jet" or "fighter" for the airplane class.
  - Generation used 50 denoising steps and the Euler Ancestral scheduler.
  - Images were rendered at 512 px, then **downscaled to 32×32 with bilinear interpolation** to match CIFAR-10.

### Content (checked on the local copy)

| Split | REAL | FAKE |
|---|---|---|
| train | 50,000 | 50,000 |
| test | 10,000 | 10,000 |

All files are 32×32 RGB JPEG images. Local layout:

```
data/archive/
├── train/{REAL,FAKE}/*.jpg
└── test/{REAL,FAKE}/*.jpg
```

### Notes for this project
- **Low resolution.** The 32×32 size is set by CIFAR-10. It suits the small CNN and a CIFAR-style ResNet-18 (3×3 first conv, no max-pool), and it keeps PGD cheap. It is a poor fit for UnivFD: UnivFD uses CLIP ViT-L/14, which expects 224×224 input, so CIFAKE images would have to be upsampled 7×.
- **Generation traces are weakened.** Downscaling from 512 to 32 px removes much of the high-frequency signal that generators leave behind. The authors' Grad-CAM analysis shows that their CNN relies on small background imperfections rather than on the main subject.
- **Already JPEG.** Both classes are stored as JPEG, so in our JPEG robustness experiment the compression is a second compression. A 32×32 image holds only 16 blocks of 8×8 pixels, so JPEG can be expected to remove much of the adversarial perturbation.
- **Possible bias:** the two classes differ in where they come from (CIFAR-10 photos vs. Stable Diffusion images) as well as in being real or fake, so a detector may learn the source rather than generation artifacts.

---

## 2. Synthbuster: Towards Detection of Diffusion Model Generated Images

- **Source:** https://zenodo.org/records/10066460 (`synthbuster.zip`, 12.37 GB, md5 `0695bd328e16ea21c5c9cc2ae1d994ff`)
- **Paper:** Q. Bammey, *Synthbuster: Towards Detection of Diffusion Model Generated Images*, IEEE Open Journal of Signal Processing, 2023.
- **License:** CC BY-NC-SA 4.0 (non-commercial use only).
- **Published:** 2023-11-02

### How it was built
- The dataset contains **1,000 synthetic images for each of 9 generators**, 9,000 in total:
  - DALL·E 2
  - DALL·E 3
  - Adobe Firefly
  - Midjourney v5
  - Stable Diffusion 1.3
  - Stable Diffusion 1.4
  - Stable Diffusion 2
  - Stable Diffusion XL
  - GLIDE
- **The images are loosely based on RAISE-1k.**
  - For each RAISE-1k photo, a text description was produced with Midjourney `/describe` and the CLIP Interrogator.
  - The descriptions were edited by hand to make the results as photorealistic as possible and to remove names of living people and artists.
- Generation parameters were chosen at random within reasonable ranges for the generators that need them.
- The prompts and parameters for every image are listed in **`prompts.csv`**.
- According to the authors, **no degradation was applied** (no JPEG compression, no resampling), so we can add our own degradations, such as JPEG, in a controlled way. The Firefly images are an exception: see below.

### Content (checked on the local copy)

```
data/synthbuster/
├── readme.md, LICENCE.txt
├── prompts.csv                  # 1,000 rows: prompt + parameters for every generator
├── dalle2/                      # also contains generate.py, files.txt, prompts.txt (see notes)
├── dalle3/
├── firefly/
├── glide/
├── midjourney-v5/
├── stable-diffusion-1-3/
├── stable-diffusion-1-4/
├── stable-diffusion-2/
└── stable-diffusion-xl/
```

| Generator | Images | Resolution (W×H) | Format | Disk |
|---|---|---|---|---|
| DALL·E 2 | 1,000 | 1024×1024 | PNG RGB | 3.0 GB |
| DALL·E 3 | 1,000 | 1024×1024 (841), 1792×1024 (85), 1024×1792 (74) | PNG **RGBA** | 2.1 GB |
| Adobe Firefly | 1,000 | 2304×1792 (271), 1792×2304 (252), 2048×2048 (243), 2688×1536 (234) | **JPEG q=95 with a `.png` extension** | 1.5 GB |
| GLIDE | 1,000 | 256×256 | PNG RGB | 85 MB |
| Midjourney v5 | 1,000 | 1360×896, 1344×896, 896×1360, 896×1344, 1 image at 1024×1024 | PNG RGB | 1.9 GB |
| Stable Diffusion 1.3 | 1,000 | 512×512 | PNG RGB | 521 MB |
| Stable Diffusion 1.4 | 1,000 | 512×512 | PNG RGB | 518 MB |
| Stable Diffusion 2 | 1,000 | 26 aspect ratios (e.g. 1600×640, 1472×704, 768×1344) | PNG RGB | 1.9 GB |
| Stable Diffusion XL | 1,000 | same 26 aspect ratios as SD2 | PNG RGB | 1.6 GB |

- **File names are the RAISE-1k image IDs**, for example `r0b0e2ba5t.png`. All 9 folders contain the same 1,000 names, and these match the first column of `prompts.csv`. Each fake image can therefore be paired with the real RAISE photo it was based on.
- SD2 and SDXL images are different files, but each image ID has the same resolution in both folders.

### Real images
Synthbuster contains **only fake images**. The authors recommend comparing them with the real **RAISE-1k** photos the prompts were derived from. RAISE-1k is described in section 3.

### Notes for this project
- **Best fit for UnivFD:** the images are high resolution and uncompressed, close to the kind of data UnivFD was designed for.
- **Clean JPEG baseline:** 8 of the 9 generators provide lossless PNG images, so for them the JPEG robustness experiment is a first compression, unlike with CIFAKE.
- **Firefly is already JPEG.** The Firefly files have a `.png` extension but are JPEG images (quality 95), so the README's "no JPEG compression" does not hold for them. Load images by their content, not their extension (PIL does this automatically). For Firefly, our JPEG experiment is a second compression. Exclude Firefly from the JPEG analysis or report it separately.
- **DALL·E 3 is RGBA.** Convert to RGB (`img.convert("RGB")`) before giving it to a detector.
- **Resolution is a shortcut:** each generator has its own fixed set of sizes, for example GLIDE always 256×256 and SD 1.x always 512×512. A detector could learn image size instead of generation artifacts. Resize or crop all images, real and fake, the same way before feeding them to a detector.
- **Extra files in `dalle2/`:** `generate.py`, `files.txt` and `prompts.txt` are the author's generation script and its inputs. They are not images: load only `*.png`. Do not run the script. It contains a hard-coded API key belonging to the author, so never commit it (`data/` is already in `.gitignore`).
- **Transfer between detectors** (decided with the professor, see [question.md](../project/question.md)): all three detectors take the same 224×224 crops of Synthbuster and RAISE. The images are **not** resized before the attack: the small CNN and ResNet-18 resize them **inside** the model, so the perturbation is always computed on the same image.
- **Class imbalance:** there are 9,000 fake images and 999 usable real ones (see section 3). Evaluate one generator at a time (999 real vs 1,000 fake), or report metrics that do not depend on class balance (AUC).

---

## 3. RAISE-1k: real images for Synthbuster

- **Source:** http://loki.disi.unitn.it/RAISE/download.html (University of Trento)
- **Paper:** D.-T. Dang-Nguyen, C. Pasquini, V. Conotter, G. Boato, *RAISE: A Raw Images Dataset for Digital Image Forensics*, ACM Multimedia Systems Conference (MMSys) 2015.
- **Role in this project:** the real class paired with Synthbuster. RAISE-1k is the 1,000-image subset of the full RAISE dataset (8,156 images).

### How it is distributed
The download page does not provide the images directly. It provides **`RAISE_1k.csv`** (saved as `data/RAISE_1k.csv`), which has one row per photo with:

- `File`: the image ID, for example `r000da54ft`.
- `NEF`: a link to the original Nikon RAW file (~10–20 MB).
- `TIFF`: a link to the RGB TIFF developed from the RAW file (~14–23 MB). **We use these.**
- ~60 columns of EXIF metadata: camera, lens, exposure, ISO, white balance, colour space, GPS, etc.
- `Keywords`: the scene category.

### Download
The TIFFs are downloaded with [`src/datasets_managed/download_raise.py`](../../../src/datasets_managed/download_raise.py) (~22 GB). The command is in [setup.md](../project/setup.md#33-raise-1k-22-gb-real-images-for-synthbuster).

- The script can be interrupted and run again: complete files are skipped, and unfinished downloads are kept as `*.part` until they finish.
- The server allows only ~0.4 MB/s per connection, so the script downloads several files in parallel.

### Content (from the CSV and the local copy)

```
data/
├── RAISE_1k.csv
├── raise/<ID>.TIF      # 1,000 files, ~20 GB (one is corrupt, see below)
└── raise_png/<ID>.png  # 999 files, lossless PNG copies (src/datasets_managed/convert_raise.py)
```

| Camera | Images | Resolution (W×H) | RAW format |
|---|---|---|---|
| Nikon D7000 | 729 | 4928×3264 | Lossless compressed RAW, 14-bit |
| Nikon D90 | 263 | 4288×2848 | Compressed RAW, 12-bit |
| Nikon D40 | 8 | 3008×2000 | Compressed RAW, 12-bit |

- **TIFF format:** RGB, 8 bits per channel, LZW (lossless) compression. These images have never been JPEG-compressed.
- **Colour space** recorded by the camera, and embedded as an ICC profile in every TIFF: sRGB for 744 images, Adobe RGB for 256. The fake images are sRGB, so `convert_raise.py` converts the Adobe RGB photos to sRGB (see [convert_raise.md](convert_raise.md)).
- **Scene categories** (`Keywords`, an image can have several):

  | Category | Images |
  |---|---|
  | outdoor | 842 |
  | landscape | 300 |
  | buildings | 292 |
  | indoor | 158 |
  | people | 141 |
  | nature | 131 |
  | objects | 128 |

- **Pairing with Synthbuster:** all 1,000 IDs in `RAISE_1k.csv` match the 1,000 Synthbuster file names, so `data/raise/<ID>.TIF` is the real photo for `data/synthbuster/<generator>/<ID>.png`.

### Notes for this project
- **Much larger than the fake images.** RAISE photos are about 16 megapixels, while the fake images are mostly 0.25–4 megapixels. A detector can tell them apart by resolution or by scale-dependent statistics, such as noise level and sharpness. Before training or evaluating, bring real and fake images to the same size in the same way. Taking **center or random crops** (for example 224×224 for UnivFD) avoids resampling and keeps camera noise intact. Resizing both classes is the alternative, but resizing removes high-frequency traces. State in the report which option is used.
- **One corrupt file: `r0bf7f938t`.** Its TIFF is truncated on the RAISE server itself (the image data ends early), so it cannot be decoded and downloading it again does not help. It is left out: the real class has **999 images**. Details in [convert_raise.md](convert_raise.md#check).
- **Same format and colours as the fake images:** the TIFFs are converted to PNG in `data/raise_png/`, as the professor advised, so a detector cannot tell the classes apart by file format. The 256 Adobe RGB photos are also converted to sRGB, so a detector cannot tell them apart by their faded colours. All the experiments read the PNG copies.
- **Lossless input:** RAISE TIFFs and 8 of the 9 Synthbuster generators are lossless, so the JPEG robustness experiment can apply exactly one compression at a known quality to both classes. The exception is Firefly, see section 2.
- **Class imbalance:** there are 999 usable real images and 9,000 fake ones. Use one generator at a time (999 vs 1,000), sample the fake images to balance the classes, or report metrics that do not depend on balance (AUC).
- **Train/test split:** split by **image ID**, so a real photo and the fake images derived from it are always in the same split. Otherwise the test set contains images whose content the detector has already seen during training.
