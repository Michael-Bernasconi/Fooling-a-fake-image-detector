# `src/datasets_managed/convert_raise.py`

Converts the **1,000 RAISE-1k TIFF images to PNG**, losslessly and at full resolution.

Source: [src/datasets_managed/convert_raise.py](../../../src/datasets_managed/convert_raise.py) · download step: [download_raise.md](download_raise.md) · dataset description: [datasets.md](datasets.md#3-raise-1k-real-images-for-synthbuster)

## Goal

**Save the real photos in the same format as the fake ones.**

- The fake images of Synthbuster are PNG. If the real images were in another format, a detector could learn to recognise the file format instead of the content.
- The conversion starts from the original uncompressed TIFF files, as the professor advised, and PNG is lossless. So every pixel stays the same.
- The images keep their full resolution. The 224×224 crop is a later, separate step.

## Usage

Run it from the root of the repository:

```bash
python src/datasets_managed/convert_raise.py --src data/raise --out data/raise_png --workers 4 --verify
```

A progress bar shows how many images are done, the speed and the estimated time left.

| Option | Default | Meaning |
|---|---|---|
| `--src` | `data/raise` | folder with the `.TIF` files |
| `--out` | `data/raise_png` | output folder, created if missing; files are saved as `<ID>.png` |
| `--workers` | `4` | parallel processes. Each one holds one image in memory (~100 MB). |
| `--compress-level` | `6` | PNG zlib level from 0 to 9. It changes only the speed and the file size, never the pixels. |
| `--verify` | off | reopens every PNG and checks that its pixels are identical to the TIFF ones. It is slower. |

## Contents

| Function | What it does |
|---|---|
| `KNOWN_CORRUPT` | IDs of the TIFFs that are corrupt on the RAISE server; they are skipped (see [Check](#check)) |
| `to_rgb8(img)` | returns the image as 8-bit RGB. 16-bit images are scaled to 8 bits. |
| `convert(src, dst, compress_level, verify)` | converts one TIFF to `<ID>.png.tmp`, optionally checks the pixels, then renames it to `<ID>.png`. Returns `(name, status, message)`, where status is `ok`, `skip` or `FAIL`. |
| `main()` | lists the TIFF files, converts them in a process pool with a `tqdm` progress bar, then prints a summary |

## Behaviour

- **Resumable:** a PNG that already exists is skipped. If the script stops, run the same command again.
- **No half-written files:** each PNG is written to `*.tmp` and renamed only when it is complete.
- **No metadata:** EXIF and the other TIFF tags are not copied. Only the pixels are saved.
- **Summary:** at the end the script prints how many images were converted, skipped or failed, and the colour modes of the source TIFFs. A mode other than `RGB` would mean the images needed a conversion.
- **Exit code:** 0 if every image was converted, 1 if some failed. The failed names are printed, and running the script again retries them.
- **Known corrupt files:** the IDs in `KNOWN_CORRUPT` are excluded before the conversion and listed at the start, so they do not count as failures.

## Check

On 2026-12-05 the conversion ran in about 18 minutes:

- **999 images converted**;
- all source TIFFs were **8-bit RGB**, so the conversion changed no pixel value;
- no leftover `.tmp` files in `data/raise_png/`.

**One image is excluded: `r0bf7f938t`.** Pillow fails with `TIFFFillStrip: Read error on strip 3962; got 313 bytes, expected 5025`: the image data ends before the end of the image. The local file has 18,481,152 bytes, exactly the `Content-Length` the RAISE server declares, so the file is truncated on the server itself and downloading it again does not help. Rebuilding it from the RAW (NEF) file was not done, because it would go through a different processing pipeline from the other 999 photos. The real class therefore has **999 images**.
