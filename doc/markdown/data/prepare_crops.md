# `src/datasets_managed/prepare_crops.py`

Builds the **common evaluation set**: one **224×224 center crop** of every RAISE and Synthbuster image, saved as PNG and organised in folders, with an index CSV.

Source: [src/datasets_managed/prepare_crops.py](../../../src/datasets_managed/prepare_crops.py) · previous step: [convert_raise.md](convert_raise.md) · datasets: [datasets.md](datasets.md) · professor's answers: [question.md](../project/question.md)

## Goal

**Give all three detectors exactly the same images, at one resolution, without changing their pixels.**

- To compare the detectors and to test whether an attack transfers from one to another, every detector must see **the same images**.
- As agreed with the professor, the images are **cropped**, never resized. Resizing blurs the image and removes the fine traces that tell real from fake: camera noise in real photos, generation artifacts in fake ones.
- The small CNN and ResNet-18 need smaller images. They reduce the 224×224 crop **inside the model**, so the attack is always computed on the same 224×224 image.
- The crops are saved once. Every experiment reads the same files, so the results can be reproduced.

## Usage

Run it from the root of the repository, **after** [convert_raise.py](convert_raise.md):

```bash
python src/datasets_managed/prepare_crops.py --raise-dir data/raise_png --synthbuster-dir data/synthbuster --out data/crops224 --workers 4 --verify
```

A progress bar shows how many images are done, the speed and the estimated time left.

| Option | Default | Meaning |
|---|---|---|
| `--raise-dir` | `data/raise_png` | RAISE images in PNG, from `convert_raise.py` |
| `--synthbuster-dir` | `data/synthbuster` | Synthbuster root, one folder per generator |
| `--out` | `data/crops224` | output folder, created if missing |
| `--size` | `224` | side of the square crop |
| `--workers` | `4` | parallel processes. A RAISE photo takes ~50 MB in memory while it is cropped. |
| `--verify` | off | reopens every saved PNG and checks that it is identical to the crop |

## Output

```
data/crops224/
├── real/
│   └── raise/<ID>.png                 999 crops
├── fake/
│   ├── dalle2/<ID>.png                1,000 crops per generator
│   ├── dalle3/<ID>.png
│   ├── firefly/<ID>.png               source already JPEG: excluded from the JPEG test
│   ├── glide/<ID>.png
│   ├── midjourney-v5/<ID>.png
│   ├── stable-diffusion-1-3/<ID>.png
│   ├── stable-diffusion-1-4/<ID>.png
│   ├── stable-diffusion-2/<ID>.png
│   └── stable-diffusion-xl/<ID>.png
└── index.csv
```

- **`real/` and `fake/`** separate the two classes. Inside them there is one folder per source, with the same name as in Synthbuster.
- **Same file name = same RAISE ID.** `real/raise/r000da54ft.png` is the real photo, and `fake/<generator>/r000da54ft.png` are the fakes generated from its description.
- **999 real crops:** `r0bf7f938t` is corrupt on the RAISE server (see [convert_raise.md](convert_raise.md#check)). Its 9 fake images are kept, with `has_real_pair = 0`.

### `index.csv`

One row per crop, sorted by label, source and ID.

| Column | Meaning |
|---|---|
| `path` | crop path relative to the output folder, e.g. `fake/glide/r000da54ft.png` |
| `id` | RAISE image ID |
| `label` | `0` = REAL, `1` = FAKE |
| `source` | `raise` or the generator folder name |
| `src_format` | format detected from the **content** of the source, not from its extension: Firefly is `JPEG` |
| `src_mode` | colour mode of the source (`RGB`, or `RGBA` for DALL·E 3) |
| `src_width`, `src_height` | size of the source image |
| `crop_x`, `crop_y` | top-left corner of the crop in the source image |
| `jpeg_source` | `1` if the source was already JPEG-compressed. Use it to **exclude Firefly from the JPEG test**. |
| `alpha_opaque` | RGBA sources only: `1` if the alpha channel was fully opaque, so dropping it lost nothing |
| `has_real_pair` | fakes only: `1` if the real crop with the same ID exists |

Typical uses: `source` selects one generator at a time (999 real vs 1,000 fake), `jpeg_source == 0` gives the images for the JPEG test, and `label` gives the class.

## How a crop is made

1. Open the source and read its size and format.
2. Take the **center** 224×224 box: `left = (W − 224) // 2`, `top = (H − 224) // 2`. Center crop instead of random crop, so the result is the same at every run without saving a seed. Every source is at least 256×256 (GLIDE), so the crop always fits.
3. Convert to **RGB**. For DALL·E 3 this drops the alpha channel. The script records whether the alpha was fully opaque, and warns if it was not.
4. Save as **PNG** (lossless, no metadata), first to `*.tmp`, then rename it.

## Contents

| Name | What it does |
|---|---|
| `FIELDS` | columns of `index.csv` |
| `center_box(w, h, size)` | box of the center crop |
| `crop_one(src, dst, size, verify)` | crops one image and returns `(dst, status, info)`, where status is `ok`, `skip` or `FAIL` and `info` holds the index fields |
| `list_jobs(raise_dir, sb_dir, out)` | lists the images to crop. Only `*.png` files are taken, so `generate.py`, `files.txt` and `prompts.txt` in `dalle2/` are ignored. |
| `main()` | crops everything in a process pool with a `tqdm` progress bar, writes `index.csv` and prints a summary per folder |

## Behaviour

- **Resumable:** a crop that already exists is not recomputed. Its row of `index.csv` is rebuilt from the source header, which is fast, so the CSV is always complete. If the script stops, run the same command again.
- **No half-written files:** each PNG is written to `*.tmp` and renamed only when it is complete.
- **Summary:** at the end, one line per folder with the number of crops, how many sources were JPEG, how many were RGBA, and how many fakes have no real pair. Expected: 999 real crops, 1,000 per generator, 1,000 JPEG sources only in `firefly`, 1,000 RGBA sources only in `dalle3`, and 1 fake without a real pair in each generator.
- **Exit code:** 0 if every image was cropped, 1 if some failed. The failed paths are printed, and running the script again retries them.

## Check

On 2026-12-05 the script ran with `--workers 4 --verify` in about 3 minutes: **9,999 crops, no failures**, every saved PNG checked against its crop. It was run again the same day, with the same result, after `convert_raise.py` started converting the Adobe RGB photos to sRGB ([convert_raise.md](convert_raise.md#check)).

| Folder | Crops | JPEG source | RGBA source | No real pair |
|---|---|---|---|---|
| `real/raise` | 999 | 0 | 0 | 0 |
| `fake/dalle2` | 1,000 | 0 | 0 | 1 |
| `fake/dalle3` | 1,000 | 0 | 1,000 | 1 |
| `fake/firefly` | 1,000 | 1,000 | 0 | 1 |
| `fake/glide` | 1,000 | 0 | 0 | 1 |
| `fake/midjourney-v5` | 1,000 | 0 | 0 | 1 |
| `fake/stable-diffusion-1-3` | 1,000 | 0 | 0 | 1 |
| `fake/stable-diffusion-1-4` | 1,000 | 0 | 0 | 1 |
| `fake/stable-diffusion-2` | 1,000 | 0 | 0 | 1 |
| `fake/stable-diffusion-xl` | 1,000 | 0 | 0 | 1 |

- The JPEG sources are exactly the 1,000 Firefly images, as described in [datasets.md](datasets.md).
- The RGBA sources are exactly the 1,000 DALL·E 3 images, and no warning was printed: their alpha channel was **fully opaque**, so converting them to RGB lost nothing.
- The one fake per generator without a real pair is `r0bf7f938t`, whose RAISE photo is corrupt.

## Limitation to mention in the report

RAISE photos are about 16 megapixels, so a 224×224 crop shows a **small detail** of the scene. Most fake images are 512–1024 pixels wide, so their crop shows a **larger part** of the scene. This difference in scale comes from not resizing, which is the choice agreed with the professor, and it should be mentioned among the limitations.
