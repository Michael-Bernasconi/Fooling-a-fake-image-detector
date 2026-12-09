#!/usr/bin/env python3
"""Convert the RAISE-1k TIFF images to sRGB PNG (full resolution).

Why PNG: the fake images of Synthbuster are PNG. If the real images were in another
format, a detector could learn the file format instead of the content.

Why sRGB: every TIFF carries a colour profile. 744 photos are sRGB, like the fake images,
and their pixels are copied unchanged. 256 photos were shot in Adobe RGB: copying their
numbers as they are would make their colours look faded (the numbers would be read on the
wrong colour scale), and a detector could learn "faded colours = real". So they are
converted to sRGB with the colour management of Pillow (LittleCMS).
The PNG files carry no profile: untagged images are read as sRGB, like the fake ones.

Usage:
    python src/datasets_managed/convert_raise.py [--src data/raise] [--out data/raise_png] [--workers 4] [--verify]

Resumable: PNG files that already exist are skipped; each PNG is written to a
temporary file and renamed only when it is complete.
"""
import argparse
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image, ImageCms
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None  # RAISE photos are large (~12 Mpx): disable the decompression-bomb check

# TIFF files that are truncated on the RAISE server itself (the local copy has the size
# the server declares, but the image data ends early): re-downloading does not help,
# so they are left out and the real class has 999 images.
#   r0bf7f938t: "TIFFFillStrip: Read error on strip 3962; got 313 bytes, expected 5025"
KNOWN_CORRUPT = {"r0bf7f938t"}

SRGB = ImageCms.createProfile("sRGB")  # target colour profile of every PNG


def to_rgb8(img):
    """Return the image as 8-bit RGB. 16-bit images are scaled to 8 bits."""
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):  # 16-bit (or 32-bit integer) single channel
        a = np.asarray(img, dtype=np.float64)
        # [0, 65535] -> [0, 255]; + 0.5 then astype (truncation) = rounding to the nearest integer
        a = np.clip(a / 65535.0 * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return Image.fromarray(a).convert("RGB")
    return img.convert("RGB")


def to_srgb(rgb, icc):
    """Bring an 8-bit RGB image to sRGB, given the ICC profile embedded in its TIFF.

    Returns (image, profile description, action), action = "kept" or "converted".
    - sRGB profile: pixels returned unchanged;
    - Adobe RGB profile: converted to sRGB (relative colorimetric intent: colours that
      do not exist in sRGB are clipped to the closest one, the others are kept exact);
    - no profile or any other profile: error, so that nothing is converted silently.
    """
    if not icc:
        raise ValueError("no ICC profile in the TIFF")
    src = ImageCms.ImageCmsProfile(io.BytesIO(icc))  # the embedded profile, read from its bytes
    desc = ImageCms.getProfileDescription(src).strip()  # e.g. "sRGB IEC61966-2.1" or "Adobe RGB (1998)"
    if "srgb" in desc.lower():
        return rgb, desc, "kept"
    if "adobe rgb" in desc.lower():
        out = ImageCms.profileToProfile(rgb, src, SRGB,
                                       renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                       outputMode="RGB")
        return out, desc, "converted"
    raise ValueError(f"unexpected colour profile: {desc!r}")


def convert(src, dst, compress_level, verify):
    """Convert one TIFF to an sRGB PNG. Returns (name, status, info)."""
    name = os.path.basename(src)
    if os.path.exists(dst):  # done in a previous run
        return name, "skip", {}
    tmp = dst + ".tmp"
    try:
        with Image.open(src) as im:
            mode, icc = im.mode, im.info.get("icc_profile")  # icc: raw bytes of the profile, or None
            rgb, profile, action = to_srgb(to_rgb8(im), icc)  # first 8-bit RGB, then sRGB
        rgb.save(tmp, format="PNG", compress_level=compress_level)  # no EXIF, no ICC profile
        if verify:  # optional: read the file back and compare it pixel by pixel
            with Image.open(tmp) as back:
                if not np.array_equal(np.asarray(back.convert("RGB")), np.asarray(rgb)):
                    raise ValueError("saved PNG differs from the converted image")
        os.replace(tmp, dst)  # atomic rename: the final file is either complete or absent
        return name, "ok", {"mode": mode, "profile": f"{profile} ({action})"}
    except Exception as e:  # noqa: BLE001 - report and continue with the other images
        if os.path.exists(tmp):
            os.remove(tmp)
        return name, "FAIL", {"error": str(e)}


def main():
    # command line options (the module docstring is the help text)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="data/raise", help="folder with the RAISE .TIF files")
    p.add_argument("--out", default="data/raise_png", help="output folder for the .png files")
    p.add_argument("--workers", type=int, default=4, help="parallel processes")
    p.add_argument("--compress-level", type=int, default=6, choices=range(10), metavar="0-9",
                   help="PNG zlib level: 0 = fastest/biggest, 9 = slowest/smallest (always lossless)")
    p.add_argument("--verify", action="store_true",
                   help="re-open every PNG and check that it equals the image that was saved (slower)")
    a = p.parse_args()

    # all the TIFF files, minus the ones known to be corrupt on the server
    files = sorted(f for f in os.listdir(a.src) if f.lower().endswith((".tif", ".tiff")))
    excluded = [f for f in files if os.path.splitext(f)[0] in KNOWN_CORRUPT]
    files = [f for f in files if f not in excluded]
    if excluded:
        print(f"Excluded (corrupt on the RAISE server): {' '.join(excluded)}")
    if not files:
        sys.exit(f"No .TIF files found in {a.src}")
    os.makedirs(a.out, exist_ok=True)

    # one job per file: (source TIFF, destination PNG with the same name)
    jobs = [(os.path.join(a.src, f), os.path.join(a.out, os.path.splitext(f)[0] + ".png")) for f in files]
    # counters for the final report: status, source modes and colour profiles
    counts, failed, modes, profiles = {"ok": 0, "skip": 0, "FAIL": 0}, [], {}, {}

    # parallel processes: decoding and colour conversion are CPU-bound
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(convert, s, d, a.compress_level, a.verify) for s, d in jobs]
        bar = tqdm(as_completed(futs), total=len(futs), unit="img", desc="TIFF -> sRGB PNG", dynamic_ncols=True)
        for fut in bar:
            name, status, info = fut.result()
            counts[status] += 1
            if status == "FAIL":
                failed.append(name)
                tqdm.write(f"FAIL {name}: {info['error']}")
            elif status == "ok":
                modes[info["mode"]] = modes.get(info["mode"], 0) + 1
                profiles[info["profile"]] = profiles.get(info["profile"], 0) + 1
            bar.set_postfix(ok=counts["ok"], skip=counts["skip"], fail=counts["FAIL"])

    print(f"Converted {counts['ok']}, skipped {counts['skip']} (already done), failed {counts['FAIL']}.")
    if modes:
        print("Source TIFF modes:", ", ".join(f"{m}: {n}" for m, n in sorted(modes.items())))
    if profiles:
        print("Colour profiles:")
        for prof, n in sorted(profiles.items()):
            print(f"  {prof}: {n}")
    if failed:
        print(f"Failed: {' '.join(failed)}  -> rerun the script to retry", file=sys.stderr)
        sys.exit(1)
    print(f"All PNG files are in {a.out}")


if __name__ == "__main__":
    main()
