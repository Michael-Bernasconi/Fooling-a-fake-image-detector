#!/usr/bin/env python3
"""Download the RAISE-1k TIFF images listed in RAISE_1k.csv.

Usage:
    python src/datasets_managed/download_raise.py [--csv data/RAISE_1k.csv] [--out data/raise] [--workers 4]

Resumable: files already downloaded with the expected size are skipped;
partial downloads are written to *.part and renamed only when complete.
"""
import argparse
import csv
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

CHUNK = 1 << 20  # 1 MiB


def remote_size(url, timeout):
    """Size in bytes declared by the server (HEAD request, no download); -1 if not declared."""
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.headers.get("Content-Length", -1))


def download(file_id, url, out_dir, timeout, retries):
    """Download one TIFF with retries. Returns (file_id, status, bytes): status ok / skip / FAIL: <error>."""
    dst = os.path.join(out_dir, file_id + ".TIF")
    part = dst + ".part"
    for attempt in range(1, retries + 1):
        try:
            size = remote_size(url, timeout)
            # already downloaded and complete (or the server does not say the size): skip
            if os.path.exists(dst) and (size < 0 or os.path.getsize(dst) == size):
                return file_id, "skip", size
            # stream to *.part in chunks of 1 MiB (the TIFF files are large)
            with urllib.request.urlopen(url, timeout=timeout) as r, open(part, "wb") as f:
                while chunk := r.read(CHUNK):
                    f.write(chunk)
            got = os.path.getsize(part)
            # a dropped connection can end the stream early without an error: check the size
            if size >= 0 and got != size:
                raise IOError(f"size mismatch {got} != {size}")
            os.replace(part, dst)  # rename only when the file is complete
            return file_id, "ok", got
        except Exception as e:  # noqa: BLE001 - retry on any network error
            if attempt == retries:
                return file_id, f"FAIL: {e}", 0
            time.sleep(5 * attempt)  # wait longer after every failure (5 s, 10 s, ...)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/RAISE_1k.csv")
    p.add_argument("--out", default="data/raise")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--retries", type=int, default=5)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    # RAISE_1k.csv: column "File" = image ID, column "TIFF" = download URL
    with open(a.csv, newline="", encoding="utf-8", errors="replace") as f:
        rows = [(r["File"].strip(), r["TIFF"].strip()) for r in csv.DictReader(f)]

    failed, total_bytes, t0 = [], 0, time.time()
    # threads are enough here: the work is waiting for the network, not computing
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(download, fid, url, a.out, a.timeout, a.retries) for fid, url in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            fid, status, size = fut.result()
            total_bytes += size if status == "ok" else 0
            if status.startswith("FAIL"):
                failed.append(fid)
            mbps = total_bytes / 1e6 / max(time.time() - t0, 1e-6)  # mean speed so far (max avoids / 0)
            print(f"[{i}/{len(rows)}] {fid} {status} ({mbps:.1f} MB/s)", flush=True)

    if failed:
        print(f"{len(failed)} failed: {' '.join(failed)}  -> rerun the script to retry", file=sys.stderr)
        sys.exit(1)
    print("All images downloaded.")


if __name__ == "__main__":
    main()
