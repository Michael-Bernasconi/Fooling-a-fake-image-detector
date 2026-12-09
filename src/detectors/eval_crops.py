"""Evaluate one detector on ALL the clean 224x224 crops of Synthbuster + RAISE.

The same evaluation for the three detectors, chosen by name on the command line:

    python -m src.detectors.eval_crops small_cnn
    python -m src.detectors.eval_crops resnet18
    python -m src.detectors.eval_crops univfd

For every source (raise + the 9 generators) it measures, with threshold 0.5 on P(fake):
- accuracy: for raise the fraction of real crops classified REAL, for a generator the
  fraction of its fakes classified FAKE;
- mean P(fake);
- AUC of the generator against the 999 real RAISE crops;
- correct: how many crops are classified correctly. For the fakes these are the only
  images that count in the ASR of the attacks (clean_scores).
Plus two summary rows: all the crops together, and the mean of the 9 AUCs per generator.

Saved files (results/detectors/):
    <detector>_crops.csv         one row per source + the summary rows (the table printed)
    <detector>_crops_scores.csv  one row per crop: path, source, label, P(fake)

Conventions: crops in [0, 1] (src/datasets_managed/crops.py), each detector does its own
resize/normalisation inside the model and returns one logit (> 0 = FAKE).
"""
import argparse
import csv
import os
import time

import torch
from tqdm import tqdm

from src.common.metrics import auc
from src.datasets_managed.crops import FAKE, REAL, Crops

DETECTORS = ("small_cnn", "resnet18", "univfd")
# Default batch sizes for evaluation (no gradient) on a 6 GB GPU.
BATCH_SIZE = {"small_cnn": 256, "resnet18": 256, "univfd": 32}
OUT_DIR = "results/detectors"


def load_detector(name, device="cpu"):
    """One of the three detectors, in eval mode, ready to evaluate or attack. Input [0, 1], output 1 logit."""
    # Imports inside the branches: only the chosen detector is loaded (UnivFD needs the clip package).
    if name == "small_cnn":
        from src.detectors.small_cnn import load_small_cnn
        return load_small_cnn(device=device)
    if name == "resnet18":
        from src.detectors.resnet18 import load_resnet18
        return load_resnet18(device=device)
    if name == "univfd":
        from src.detectors.univfd import UnivFD
        return UnivFD().to(device)
    raise ValueError(f"unknown detector {name!r}; available: {DETECTORS}")


@torch.no_grad()
def score_crops(model, crops, batch_size, device, desc="crops"):
    """P(fake) of every crop, in index.csv order. Returns a float tensor (N,)."""
    model.eval()
    scores = []
    # the loader is not shuffled, so scores[i] belongs to crops.meta[i]
    for x, _, _ in tqdm(crops.loader(batch_size=batch_size), desc=desc, unit="batch"):
        scores.append(torch.sigmoid(model(x.to(device, non_blocking=True))).float().cpu())
    return torch.cat(scores)


def summary_rows(name, crops, scores, threshold=0.5):
    """Table per source + summary rows, as a list of dicts (same columns as the CSV)."""
    labels = crops.labels
    real = scores[labels == REAL]  # P(fake) of the real crops: the negatives of every AUC
    sources = ["raise"] + crops.generators
    rows, aucs = [], []  # aucs: one AUC per generator, for the mean at the end
    for s in sources:
        idx = crops.indices(sources=s)
        sc = scores[idx]
        if s == "raise":
            correct = int((sc < threshold).sum())  # real crops: correct if classified REAL
            a = None                                # no AUC: real against real has no meaning
        else:
            correct = int((sc >= threshold).sum())  # fake crops: correct if classified FAKE
            a = auc(real, sc)                       # this generator against all the real crops
            aucs.append(a)
        rows.append({"detector": name, "source": s, "label": "REAL" if s == "raise" else "FAKE",
                     "crops": len(sc), "accuracy": round(correct / len(sc), 4),
                     "mean_p_fake": round(sc.mean().item(), 4),
                     "auc_vs_raise": "" if a is None else round(a, 4), "correct": correct})
    # summary row 1: all the crops together (all the real against all the fakes)
    pred = (scores >= threshold).long()
    correct_all = int((pred == labels).sum())
    rows.append({"detector": name, "source": "all", "label": "all", "crops": len(scores),
                 "accuracy": round(correct_all / len(scores), 4), "mean_p_fake": "",
                 "auc_vs_raise": round(auc(real, scores[labels == FAKE]), 4), "correct": correct_all})
    # summary row 2: mean of the AUCs per generator (each generator weighs the same)
    rows.append({"detector": name, "source": "mean over generators", "label": "FAKE", "crops": "",
                 "accuracy": "", "mean_p_fake": "", "auc_vs_raise": round(sum(aucs) / len(aucs), 4),
                 "correct": ""})
    return rows


def print_table(rows):
    """Print the rows of summary_rows() as an aligned text table."""
    print(f"\n{'source':22s} {'crops':>6s} {'accuracy':>9s} {'mean P(fake)':>13s} {'AUC vs raise':>13s} {'correct':>8s}")
    for r in rows:
        print(f"{r['source']:22s} {str(r['crops']):>6s} {str(r['accuracy']):>9s} {str(r['mean_p_fake']):>13s} "
              f"{str(r['auc_vs_raise']):>13s} {str(r['correct']):>8s}")


def write_csv(path, rows):
    """Write a list of dicts as CSV; the columns are the keys of the first row."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="Evaluate one detector on all the clean 224x224 crops")
    p.add_argument("detector", choices=DETECTORS, help="which detector to evaluate")
    p.add_argument("--batch-size", type=int, default=None, help="default: 256 (small_cnn, resnet18), 32 (univfd)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default=OUT_DIR)
    a = p.parse_args()
    batch_size = a.batch_size or BATCH_SIZE[a.detector]  # default batch size of the chosen detector

    t0 = time.time()
    model = load_detector(a.detector, a.device)
    print(f"{a.detector} loaded on {a.device} in {time.time() - t0:.1f} s")

    crops = Crops()
    t0 = time.time()
    scores = score_crops(model, crops, batch_size, a.device, desc=f"{a.detector} on the crops")
    print(f"{len(scores)} crops in {time.time() - t0:.1f} s (threshold 0.5 on P(fake))")

    rows = summary_rows(a.detector, crops, scores)
    print_table(rows)

    table = os.path.join(a.out_dir, f"{a.detector}_crops.csv")
    write_csv(table, rows)
    # one row per crop, in index.csv order (scores[i] is the score of crops.meta[i])
    per_crop = [{"path": m["path"], "source": m["source"], "label": int(crops.labels[i]),
                 "p_fake": round(scores[i].item(), 6)} for i, m in enumerate(crops.meta)]
    scores_file = os.path.join(a.out_dir, f"{a.detector}_crops_scores.csv")
    write_csv(scores_file, per_crop)
    print(f"\ntable saved to {table}\nscores of every crop saved to {scores_file}")


if __name__ == "__main__":
    main()
