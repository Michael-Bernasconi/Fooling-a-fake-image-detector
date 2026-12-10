# Data

Summary of the datasets and of the scripts that prepare them. The precise details are in the code comments and in the report.

Contents:

- [Datasets](#datasets)
- [RAISE download](#srcdatasets_manageddownload_raisepy)
- [RAISE conversion](#srcdatasets_managedconvert_raisepy)
- [Crops preparation](#srcdatasets_managedprepare_cropspy)
- [CIFAKE loader](#srcdatasets_managedcifakepy)
- [Crops loader](#srcdatasets_managedcropspy)

How to download everything: [setup-fullrun.md](setup-fullrun.md#3-datasets).

---

## Datasets

Three sources of images are used.

| | CIFAKE | Synthbuster | RAISE-1k |
|---|---|---|---|
| Content | 60,000 real + 60,000 fake | 9,000 fake (9 generators × 1,000) | 1,000 real photos |
| Where they come from | real from CIFAR-10, fake from Stable Diffusion 1.4 | DALL·E 2 and 3, Firefly, Midjourney v5, GLIDE, Stable Diffusion 1.3, 1.4, 2, XL | Nikon cameras |
| Size | 32×32 | from 256×256 (GLIDE) to 2688×1536 and 2048×2048 (Firefly) | 6 to 16 megapixels (up to 4928×3264) |
| Format | JPEG | PNG (Firefly is actually JPEG) | lossless TIFF |
| Used for | training and attacking the small CNN and ResNet-18 | fake images for UnivFD | real images for Synthbuster |

Things to know:

- CIFAKE has small images, already JPEG-compressed.
- Synthbuster contains only fake images. The real images are those of RAISE-1k, because the fakes were generated from descriptions of those photos. The file name is the same.
- Firefly has a `.png` extension but is a JPEG. This is why it is excluded from the JPEG test.
- DALL·E 3 is RGBA and must be converted to RGB.
- One RAISE photo (`r0bf7f938t`) is corrupt on the server. So there are 999 usable real photos.
- The real photos are much larger than the fake ones. To avoid giving the detector an easy clue, every image is cropped to 224×224 without resizing it.

---

## `src/datasets_managed/download_raise.py`

Downloads the 1,000 TIFF photos of RAISE-1k (about 22 GB), reading the links from the file `RAISE_1k.csv`.

- The server is slow, so it downloads several files in parallel.
- If it stops, it can simply be run again: it continues from where it stopped.
- It first writes to a `.part` file and renames it only when it is complete.

Code: [download_raise.py](../../src/datasets_managed/download_raise.py)

---

## `src/datasets_managed/convert_raise.py`

Converts the RAISE photos from TIFF to PNG, at full resolution (about 19 minutes).

- The fake images are PNG. If the real ones were in another format, the detector could learn the format instead of the content.
- 743 photos are sRGB and are copied unchanged. 256 are Adobe RGB and are converted to sRGB. Without the conversion their colours would look faded, and the detector could learn "faded colours = real photo".
- The corrupt photo is skipped. Result: 999 PNG files.

Code: [convert_raise.py](../../src/datasets_managed/convert_raise.py)

---

## `src/datasets_managed/prepare_crops.py`

Builds the set of images shared by the three detectors: a 224×224 center crop of every real and fake image, saved as PNG (about 3 minutes).

- The images are cropped, never resized. Resizing removes the fine traces that tell real from fake.
- The small CNN and ResNet-18 shrink the crop inside the model. So the attack always works on the same 224×224 pixels.
- Result in `data/crops224/`: 999 real crops, 1,000 for each generator, 9,999 in total.
- The file `index.csv` describes every crop: source, label, whether the source was already JPEG (Firefly), whether it has its matching real photo.
- A limitation: a crop of a RAISE photo shows a small detail of the scene, while a crop of a fake shows a larger part of it.

Code: [prepare_crops.py](../../src/datasets_managed/prepare_crops.py)

---

## `src/datasets_managed/cifake.py`

Loads CIFAKE and splits it into three parts.

| Part | Images | Used for |
|---|---|---|
| train | 90,000 | the detector learns from these |
| validation | 10,000 | used to choose the best epoch |
| test | 20,000 | measures the detector on images it has never seen. Its 10,000 fake images are the ones that are attacked. |

- The colours of each pixel, from 0 to 255 in the file, are divided by 255: the images become tensors with values from 0 to 1. There is no other change of scale here: the normalisation is inside the models.
- Labels: REAL = 0, FAKE = 1.
- The images are decoded once and saved in `data/cache/`. The next times, loading takes about 1 second.
- The only augmentation is the horizontal flip, because it does not change the generation traces.

Code: [cifake.py](../../src/datasets_managed/cifake.py)

---

## `src/datasets_managed/crops.py`

Loads the 9,999 crops into memory (about 1.5 GB) and makes it easy to pick the subset each experiment needs.

| Experiment | Images |
|---|---|
| AUC per generator | the 999 real crops + the 1,000 fakes of one generator |
| Attacks | the fakes only |
| JPEG test | the fakes without Firefly (8,000) |

- Same conventions as CIFAKE: values from 0 to 1 (divided by 255), REAL = 0, FAKE = 1.
- There is a cache in `data/cache/` here too, and it rebuilds itself if the crops change.

Code: [crops.py](../../src/datasets_managed/crops.py)
