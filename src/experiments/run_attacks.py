"""Run the attacks of the experiments: epsilon budget, transfer and JPEG, in one pass.

One run = one SOURCE detector (the one that is attacked, white-box) on one dataset:

    python -m src.experiments.run_attacks small_cnn cifake   # white-box CNN + transfer CNN -> ResNet-18
    python -m src.experiments.run_attacks resnet18 cifake    # white-box ResNet-18 + transfer ResNet-18 -> CNN
    python -m src.experiments.run_attacks small_cnn crops    # transfer CNN -> UnivFD
    python -m src.experiments.run_attacks resnet18 crops     # transfer ResNet-18 -> UnivFD
    python -m src.experiments.run_attacks univfd crops       # white-box UnivFD (slow: hours)

For every batch of fake images it does everything at once:
1. attacks them with FGSM and PGD, for eps = 1, 2, 4, 8 /255 (targeted: FAKE -> REAL);
2. rounds the attacked images to 8 bits (as if saved to PNG) and checks the constraints again;
3. scores them with every detector of the run (white-box = source, transfer = the others);
4. compresses them to JPEG (quality 95, 75, 50) and scores them again with the source
   (only in the white-box runs: CIFAKE, and UnivFD on the crops without Firefly);
5. measures PSNR, WPSNR and L-infinity of the change.

Which fake images are attacked:
- CIFAKE: all the 10,000 test fakes. The ASR of each detector is computed later only on the
  fakes that detector recognised before the attack.
- crops: only the fakes that UnivFD recognises before the attack (3,721), for every source.
  So the transfer towards UnivFD counts exactly the images it detected, as required.

Settings (fixed for all the experiments): PGD with 10 steps, alpha = eps / 4, random start,
best iterate; seed 0; decision threshold 0.5 on P(fake).

Saved files (results/experiments/):
    clean_<data>_<detector>.csv          P(fake) of every clean image (computed once, shared by the runs)
    clean_jpeg_<data>_<detector>.csv     P(fake) of the clean images after JPEG (baseline of the JPEG test)
    <source>_<data>/parts/part_*.csv     results, saved chunk by chunk: the run can be stopped and resumed
    <source>_<data>/attacks.csv          all the parts merged at the end, one row per (image, attack, eps)
    <source>_<data>/examples/            a few original and attacked images (PNG)
    <source>_<data>/config.json          the settings of the run

The tables and the plots are made by src/experiments/summarize.py.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.attacks.fgsm import check_constraints, fgsm
from src.attacks.pgd import pgd
from src.common import metrics as M
from src.common import transforms as T
from src.datasets_managed.cifake import FAKE, REAL, load_split
from src.detectors.eval_crops import DETECTORS, load_detector

EPS_255 = (1, 2, 4, 8)          # L-infinity budgets, in units of 1/255
ATTACKS = ("fgsm", "pgd")
JPEG_QUALITIES = (95, 75, 50)   # JPEG quality factors of the robustness test
PGD_STEPS = 10
THRESHOLD = 0.5                 # decision threshold on P(fake)
OUT_DIR = "results/experiments"
N_EXAMPLES = 4                  # images saved as PNG examples per run

# Batch sizes for a 6 GB GPU: attack (with gradient) and scoring (no gradient).
ATTACK_BATCH = {"small_cnn": 256, "resnet18": 128, "univfd": 8}
SCORE_BATCH = {"small_cnn": 512, "resnet18": 256, "univfd": 32}
# Images per saved part: UnivFD is slow, so it saves often (about 10 minutes of work).
CHUNK = {"small_cnn": 2000, "resnet18": 2000, "univfd": 96}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(data, limit=None):
    """Images (uint8), labels, ids, source of each image and whether it can enter the JPEG test.

    limit: keep only the first `limit` images of every (source, label), for quick tests.
    """
    if data == "cifake":
        images, labels, ids = load_split("test")
        sources = ["cifake"] * len(ids)
        jpeg_ok = [True] * len(ids)  # CIFAKE is already JPEG: this compression is always the second one
    else:
        from src.datasets_managed.crops import Crops
        crops = Crops()
        images, labels = crops.images, crops.labels
        ids = [m["path"] for m in crops.meta]
        sources = [m["source"] for m in crops.meta]
        jpeg_ok = [m["jpeg_source"] != 1 for m in crops.meta]  # Firefly is excluded from the JPEG test
    keep = list(range(len(ids)))  # by default every image is kept
    if limit:
        # keep only the first `limit` images of each (source, label) group
        seen, keep = {}, []
        for i in range(len(ids)):
            key = (sources[i], int(labels[i]))
            if seen.get(key, 0) < limit:
                seen[key] = seen.get(key, 0) + 1
                keep.append(i)
    keep_t = torch.tensor(keep)
    return {"images": images[keep_t], "labels": labels[keep_t], "ids": [ids[i] for i in keep],
            "sources": [sources[i] for i in keep], "jpeg_ok": torch.tensor([jpeg_ok[i] for i in keep])}


def as_float(images_u8, idx, device):
    """Images `idx` of a uint8 tensor, moved to the device and converted to float in [0, 1]."""
    return images_u8[idx].to(device, non_blocking=True).float().div(255)


@torch.no_grad()
def score(model, x, batch_size):
    """P(fake) of a batch of images already on the device, in sub-batches. Returns a CPU tensor."""
    out = [torch.sigmoid(model(x[i:i + batch_size]).reshape(-1)).float().cpu()
           for i in range(0, len(x), batch_size)]
    return torch.cat(out) if out else torch.empty(0)


def write_csv(path, rows, fields=None):
    """Write a list of dicts as CSV (columns = `fields`, or the keys of the first row)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)  # never leave a half-written file behind


def read_csv(path):
    """Rows of a CSV file as a list of dicts (all values are strings)."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Clean images (computed once per dataset and detector, then read from disk)
# ---------------------------------------------------------------------------
def clean_scores(name, model, D, data, out_dir, device):
    """P(fake) of every clean image of the dataset."""
    path = os.path.join(out_dir, f"clean_{data}_{name}.csv")
    if os.path.exists(path):
        rows = read_csv(path)
        # reuse the file only if it lists exactly the same images (e.g. not a --limit run)
        if [r["id"] for r in rows] == D["ids"]:
            return torch.tensor([float(r["p_fake"]) for r in rows])
    bs = SCORE_BATCH[name]
    scores = []
    for i in tqdm(range(0, len(D["ids"]), bs), desc=f"clean {name}", unit="batch"):
        idx = torch.arange(i, min(i + bs, len(D["ids"])))
        scores.append(score(model, as_float(D["images"], idx, device), bs))
    scores = torch.cat(scores)
    write_csv(path, [{"id": D["ids"][i], "source": D["sources"][i], "label": int(D["labels"][i]),
                      "p_fake": round(scores[i].item(), 6)} for i in range(len(scores))])
    return scores


def clean_jpeg_scores(name, model, D, data, idx, out_dir, device):
    """P(fake) of the clean images `idx` after JPEG: how much JPEG alone changes the detector."""
    path = os.path.join(out_dir, f"clean_jpeg_{data}_{name}.csv")
    ids = [D["ids"][i] for i in idx.tolist()]
    if os.path.exists(path) and [r["id"] for r in read_csv(path)] == ids:
        return  # already computed for the same images
    bs = SCORE_BATCH[name]
    cols = {q: [] for q in JPEG_QUALITIES}  # one list of scores per JPEG quality
    for i in tqdm(range(0, len(idx), bs), desc=f"clean JPEG {name}", unit="batch"):
        x = as_float(D["images"], idx[i:i + bs], device)
        for q in JPEG_QUALITIES:
            cols[q].append(score(model, T.jpeg(x, q), bs))
    cols = {q: torch.cat(v) for q, v in cols.items()}
    # one row per image: id, source, label and one P(fake) column per quality
    write_csv(path, [{"id": ids[j], "source": D["sources"][k], "label": int(D["labels"][k]),
                      **{f"p_fake_jpeg{q}": round(cols[q][j].item(), 6) for q in JPEG_QUALITIES}}
                     for j, k in enumerate(idx.tolist())])


# ---------------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------------
def attack(name, model, x, eps, seed):
    """Run FGSM or PGD with the settings of the experiments (see the module docstring)."""
    if name == "fgsm":
        return fgsm(model, x, eps)
    return pgd(model, x, eps, steps=PGD_STEPS, alpha=eps / 4, random_start=True, seed=seed, keep_best=True)


def save_examples(run_dir, x, advs, ids):
    """Original and attacked images of the first few fakes, as PNG (exactly the 8-bit attacked images)."""
    ex_dir = os.path.join(run_dir, "examples")
    os.makedirs(ex_dir, exist_ok=True)
    # (3, H, W) float in [0, 1] -> 8-bit PIL image; the images are already quantized, so nothing is lost
    to_png = lambda t: Image.fromarray(t.mul(255).round().byte().permute(1, 2, 0).cpu().numpy())
    rows = []
    for n in range(min(N_EXAMPLES, len(x))):
        to_png(x[n]).save(os.path.join(ex_dir, f"{n}_original.png"))
        for (atk, k), adv in advs.items():
            to_png(adv[n]).save(os.path.join(ex_dir, f"{n}_{atk}_eps{k}.png"))
        rows.append({"n": n, "id": ids[n]})
    write_csv(os.path.join(ex_dir, "index.csv"), rows)


def run_part(source, models, D, part_idx, global_start, jpeg, seed, device, run_dir, examples, bar):
    """Attack the images `part_idx` with every attack and eps; one result row per (image, attack, eps)."""
    src_model = models[source]  # the white-box model: the attack uses its gradient
    bs = ATTACK_BATCH[source]
    rows = []
    for b0 in range(0, len(part_idx), bs):  # one batch of images at a time
        idx = part_idx[b0:b0 + bs]
        x = as_float(D["images"], idx, device)
        jmask = D["jpeg_ok"][idx]  # which images of the batch can enter the JPEG test
        advs = {}  # attacked images of the first batch, kept only to save the examples
        for atk in ATTACKS:
            for e, k in enumerate(EPS_255):
                eps = k / 255
                # the PGD seed depends only on the position of the batch: same result after a resume
                adv = attack(atk, src_model, x, eps, seed + 1_000_003 * e + global_start + b0)
                adv = T.quantize(adv)                 # 8 bits, as saved to PNG
                check_constraints(adv, x, eps)        # still inside the eps-ball and [0, 1]
                # P(fake) given by every detector: the source (white-box) and the others (transfer)
                p = {d: score(m, adv, SCORE_BATCH[d]) for d, m in models.items()}
                pj = {}  # quality -> P(fake) of the source after JPEG
                if jpeg and jmask.any():
                    for q in JPEG_QUALITIES:
                        # NaN for the images excluded from the JPEG test (written as "" in the CSV)
                        full = torch.full((len(idx),), float("nan"))
                        full[jmask] = score(src_model, T.jpeg(adv[jmask.to(adv.device)], q), SCORE_BATCH[source])
                        pj[q] = full
                # how much the image changed: PSNR, WPSNR and the largest pixel change (in 1/255 units)
                psnr = M.psnr(x, adv).cpu()
                wpsnr = M.wpsnr(x, adv)
                linf = (adv - x).abs().flatten(1).amax(1).cpu() * 255
                # one result row per image (j = position in the batch, i = index in the dataset)
                for j, i in enumerate(idx.tolist()):
                    r = {"id": D["ids"][i], "source": D["sources"][i], "attack": atk, "eps_255": k}
                    r.update({f"p_fake_{d}": round(p[d][j].item(), 6) for d in models})
                    for q in JPEG_QUALITIES:
                        v = pj[q][j].item() if q in pj else float("nan")
                        r[f"p_fake_{source}_jpeg{q}"] = "" if np.isnan(v) else round(v, 6)
                    r.update({"psnr": round(psnr[j].item(), 3), "wpsnr": round(wpsnr[j].item(), 3),
                              "linf_255": round(linf[j].item(), 3)})
                    rows.append(r)
                if examples and b0 == 0:
                    advs[(atk, k)] = adv
        if examples and b0 == 0:
            save_examples(run_dir, x, advs, [D["ids"][i] for i in idx.tolist()])
        bar.update(len(idx))  # progress bar of the whole run
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    # command line options
    p = argparse.ArgumentParser(description="Attacks of the experiments: eps budget, transfer, JPEG")
    p.add_argument("source", choices=DETECTORS, help="detector that is attacked (white-box)")
    p.add_argument("data", choices=("cifake", "crops"), help="dataset")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N images of every (source, label): for a quick test")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default=OUT_DIR)
    a = p.parse_args()
    if a.source == "univfd" and a.data == "cifake":
        p.error("UnivFD is attacked only on the crops (it analyses 224x224 images)")

    torch.manual_seed(a.seed)
    # every run has its own folder, e.g. results/experiments/small_cnn_cifake/
    run_dir = os.path.join(a.out_dir, f"{a.source}_{a.data}")
    os.makedirs(os.path.join(run_dir, "parts"), exist_ok=True)

    # detectors of the run: the source first, then the targets of the transfer
    targets = ["small_cnn", "resnet18"] + (["univfd"] if a.data == "crops" else [])
    names = [a.source] + [d for d in targets if d != a.source]
    jpeg = a.data == "cifake" or a.source == "univfd"   # JPEG test only for the white-box runs
    t0 = time.time()
    models = {d: load_detector(d, a.device) for d in names}
    print(f"detectors {names} loaded on {a.device} in {time.time() - t0:.1f} s")

    D = load_data(a.data, a.limit)
    # P(fake) of the clean images for every detector of the run (before any attack)
    clean = {d: clean_scores(d, models[d], D, a.data, a.out_dir, a.device) for d in names}

    # which fakes are attacked: all of CIFAKE; on the crops, only those UnivFD detects
    fake = D["labels"] == FAKE
    attacked = fake & (clean["univfd"] >= THRESHOLD) if a.data == "crops" else fake
    att_idx = torch.nonzero(attacked).flatten()
    print(f"{int(fake.sum())} fake images, {len(att_idx)} attacked "
          f"({'detected by UnivFD' if a.data == 'crops' else 'all'}); "
          f"{int((D['labels'] == REAL).sum())} real images (never attacked)")

    if jpeg:  # baseline: real images + the attacked fakes that can enter the JPEG test
        base = torch.nonzero((D["labels"] == REAL) | (attacked & D["jpeg_ok"])).flatten()
        clean_jpeg_scores(a.source, models[a.source], D, a.data, base, a.out_dir, a.device)

    config = {"source": a.source, "data": a.data, "detectors": names, "eps_255": EPS_255,
              "attacks": ATTACKS, "pgd_steps": PGD_STEPS, "pgd_alpha": "eps / 4", "pgd_random_start": True,
              "pgd_keep_best": True, "seed": a.seed, "threshold": THRESHOLD, "quantize_8bit": True,
              "jpeg_qualities": JPEG_QUALITIES if jpeg else [], "attacked_images": len(att_idx),
              "limit": a.limit}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # The attacked images are split into parts of `chunk` images; part n is saved as
    # parts/part_n.csv. The parts already on disk are skipped, so a stopped run can resume.
    chunk = CHUNK[a.source]
    starts = list(range(0, len(att_idx), chunk))  # first image of every part
    done = [s for n, s in enumerate(starts) if os.path.exists(os.path.join(run_dir, "parts", f"part_{n:05d}.csv"))]
    done_imgs = sum(min(chunk, len(att_idx) - s) for s in done)
    print(f"{len(starts)} parts of up to {chunk} images; {len(done)} already done")
    t0 = time.time()
    with tqdm(total=len(att_idx), initial=done_imgs, desc=f"attack {a.source} ({a.data})", unit="img") as bar:
        for n, s in enumerate(starts):
            path = os.path.join(run_dir, "parts", f"part_{n:05d}.csv")
            if os.path.exists(path):
                continue
            # s is passed as global_start, so the PGD seeds do not depend on where the run resumed;
            # the examples are saved only from the first part
            rows = run_part(a.source, models, D, att_idx[s:s + chunk], s, jpeg, a.seed, a.device,
                            run_dir, examples=(n == 0), bar=bar)
            write_csv(path, rows)
    print(f"attacks done in {(time.time() - t0) / 60:.1f} min")

    # merge the parts
    rows = []
    for n in range(len(starts)):
        rows += read_csv(os.path.join(run_dir, "parts", f"part_{n:05d}.csv"))
    out = os.path.join(run_dir, "attacks.csv")
    write_csv(out, rows)

    # quick look: white-box ASR on the fakes the source detected before the attack
    # ids of the attacked fakes that the source detected before the attack (the ASR counts only these)
    detected = {D["ids"][i] for i in att_idx.tolist() if clean[a.source][i] >= THRESHOLD}
    print(f"\nwhite-box ASR of {a.source} ({len(detected)} fakes detected before the attack):")
    for atk in ATTACKS:
        line = []
        for k in EPS_255:
            sel = [float(r[f"p_fake_{a.source}"]) for r in rows
                   if r["attack"] == atk and int(r["eps_255"]) == k and r["id"] in detected]
            # ASR = fraction of the counted fakes now classified REAL (max avoids / 0)
            line.append(f"eps {k}/255: {sum(v < THRESHOLD for v in sel) / max(len(sel), 1):.3f}")
        print(f"  {atk:4s}  " + "   ".join(line))
    print(f"\nresults saved to {out}\nnext: python -m src.experiments.summarize")


if __name__ == "__main__":
    main()
