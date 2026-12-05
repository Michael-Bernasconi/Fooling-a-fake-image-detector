# `src/datasets_managed/convert_raise.py`

Converts the **1,000 RAISE-1k TIFF images to sRGB PNG**, at full resolution.

Source: [src/datasets_managed/convert_raise.py](../../../src/datasets_managed/convert_raise.py) · download step: [download_raise.md](download_raise.md) · dataset description: [datasets.md](datasets.md#3-raise-1k-real-images-for-synthbuster)

## Goal

**Save the real photos in the same format and with the same colours as the fake ones.**

- The fake images of Synthbuster are PNG. If the real images were in another format, a detector could learn to recognise the file format instead of the content.
- The conversion starts from the original TIFF files, as the professor advised, and PNG is lossless.
- **Same colour space.** An image is a grid of numbers, and its colour profile says which colour each number means. Every RAISE TIFF has an embedded profile: 744 are **sRGB**, like the fake images, and 256 are **Adobe RGB**, because the camera was set that way. Copying the Adobe RGB numbers as they are would read them on the wrong colour scale, and their colours would look faded. A detector could then learn "faded colours = real photo". So:
  - sRGB photos are copied **pixel for pixel**, unchanged;
  - Adobe RGB photos are **converted to sRGB** with the colour management of Pillow (LittleCMS).
- The PNG files carry no colour profile: images without a profile are read as sRGB, like the fake ones.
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
| `--verify` | off | reopens every PNG and checks that it is identical to the image that was saved. It is slower. |

## Contents

| Function | What it does |
|---|---|
| `KNOWN_CORRUPT` | IDs of the TIFFs that are corrupt on the RAISE server; they are skipped (see [Check](#check)) |
| `SRGB` | the standard sRGB profile, target of the colour conversion |
| `to_rgb8(img)` | returns the image as 8-bit RGB. 16-bit images are scaled to 8 bits. |
| `to_srgb(rgb, icc)` | brings the image to sRGB using the profile embedded in the TIFF. sRGB: returned unchanged (`kept`). Adobe RGB: converted with the relative colorimetric intent (`converted`): colours that exist in sRGB stay exact, the few that do not are moved to the closest one. No profile or any other profile: error, so nothing is converted silently. |
| `convert(src, dst, compress_level, verify)` | converts one TIFF to an sRGB `<ID>.png.tmp`, optionally checks it, then renames it to `<ID>.png`. Returns `(name, status, info)`, where status is `ok`, `skip` or `FAIL` and `info` holds the colour mode and the profile. |
| `main()` | lists the TIFF files, converts them in a process pool with a `tqdm` progress bar, then prints a summary |

## Behaviour

- **Resumable:** a PNG that already exists is skipped. If the script stops, run the same command again.
- **No half-written files:** each PNG is written to `*.tmp` and renamed only when it is complete.
- **No metadata:** EXIF, the colour profile and the other TIFF tags are not copied. Only the pixels are saved, in sRGB.
- **Summary:** at the end the script prints how many images were converted, skipped or failed, the colour modes of the source TIFFs, and how many images had each colour profile (`kept` or `converted`).
- **Exit code:** 0 if every image was converted, 1 if some failed. The failed names are printed, and running the script again retries them.
- **Known corrupt files:** the IDs in `KNOWN_CORRUPT` are excluded before the conversion and listed at the start, so they do not count as failures.

## Check

On 2026-12-05 the conversion ran with `--workers 4 --verify` in about 19 minutes:

- **999 images converted**, no failures, every PNG checked after saving;
- all source TIFFs were **8-bit RGB**;
- colour profiles: **743 Nikon sRGB** (kept, pixels unchanged) and **256 Nikon Adobe RGB** (converted to sRGB). The corrupt photo is an sRGB one, so the 1,000 TIFFs are 744 sRGB and 256 Adobe RGB, as recorded in `RAISE_1k.csv`.
- Test before the run, on two photos: the sRGB one was identical to its old PNG, the Adobe RGB one got more saturated colours (mean saturation from 17.0 to 21.0, about +20%), which confirms that the old copy had faded colours.

- The 9,000 Synthbuster PNGs carry no colour profile, so they are read as sRGB: after the conversion, real and fake images are in the same colour space.

A first version of the script (same day) copied all the pixels unchanged, also for the Adobe RGB photos. Its PNGs and the crops made from them were deleted and rebuilt with this version.

**One image is excluded: `r0bf7f938t`.** Pillow fails with `TIFFFillStrip: Read error on strip 3962; got 313 bytes, expected 5025`: the image data ends before the end of the image. The local file has 18,481,152 bytes, exactly the `Content-Length` the RAISE server declares, so the file is truncated on the server itself and downloading it again does not help. Rebuilding it from the RAW (NEF) file was not done, because it would go through a different processing pipeline from the other 999 photos. The real class therefore has **999 images**.
