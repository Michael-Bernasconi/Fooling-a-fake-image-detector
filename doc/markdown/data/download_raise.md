# `src/datasets_managed/download_raise.py`

Downloads the **1,000 TIFF images of RAISE-1k**, the real images paired with Synthbuster, from the list in `RAISE_1k.csv`.

Source: [src/datasets_managed/download_raise.py](../../../src/datasets_managed/download_raise.py) · dataset description: [datasets.md](datasets.md#3-raise-1k-real-images-for-synthbuster) · setup: [setup.md](../project/setup.md#33-raise-1k-22-gb-real-images-for-synthbuster)

## Goal

**Download the real photos needed to pair with the fake images of Synthbuster.**

- Synthbuster contains only fake images. To test a detector we also need real ones, and the right ones are the 1,000 photos of RAISE-1k: the fake images of Synthbuster were generated from descriptions of these same photos.
- The RAISE site does not give one archive to download. It gives a list (a CSV) with one link per photo, so this script reads the list and downloads all 1,000 photos (~22 GB).
- The server is slow. The script downloads 10 photos at a time, and if it stops it can be run again: it continues from where it stopped.

## Why a script

The RAISE download page does not give a single archive. It gives a CSV with one row per photo and the links to its NEF (RAW) and TIFF files. The script reads the `File` (image ID) and `TIFF` (URL) columns and downloads every TIFF. That is ~22 GB in total.

## Usage

Run it from the root of the repository:

```bash
python src/datasets_managed/download_raise.py --csv data/RAISE_1k.csv --out data/raise --workers 10
```

| Option | Default | Meaning |
|---|---|---|
| `--csv` | `data/RAISE_1k.csv` | CSV downloaded from the RAISE page |
| `--out` | `data/raise` | output folder, created if missing; files are saved as `<ID>.TIF` |
| `--workers` | `4` | parallel downloads. The server gives ~0.4 MB/s per connection, so 10 workers give ~2–3 MB/s. |
| `--timeout` | `120` | seconds before a connection is considered dead |
| `--retries` | `5` | attempts per file, with a growing pause (5 s, 10 s, ...) |

## Contents

| Function | What it does |
|---|---|
| `remote_size(url, timeout)` | `HEAD` request: size of the remote file (`Content-Length`) |
| `download(file_id, url, out_dir, timeout, retries)` | downloads one TIFF in 1 MiB chunks to `<ID>.TIF.part`, checks the size against the server, then renames it to `<ID>.TIF`. Returns `(id, status, bytes)`, where status is `ok`, `skip` or `FAIL: ...`. |
| `main()` | reads the CSV, starts the downloads in a thread pool, prints the progress and the average speed |

## Behaviour

- **Resumable:** a file that already exists with the same size as on the server is skipped. If the script stops, run the same command again.
- **No half-written files:** data is written to `*.part` and renamed only when the download is complete and the size matches.
- **Exit code:** 0 if every image was downloaded, 1 if some failed. The failed IDs are printed, and running the script again retries them.

## Check

On 2026-12-03 all 1,000 images were downloaded (22 GB), with no failures, no leftover `.part` files and no missing IDs compared with the CSV.

On 2026-12-05 the PNG conversion found that **`r0bf7f938t.TIF` is truncated on the RAISE server**: its size matches the server's `Content-Length`, but the image data ends early. The size check of this script cannot detect it. See [convert_raise.md](convert_raise.md#check).
