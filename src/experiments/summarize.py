"""Tables and plots of the experiments, from the results of run_attacks.py.

    python -m src.experiments.summarize

It reads results/experiments/ and uses every run that exists (also a run that is still in
progress: then it uses the parts saved so far and says so). Threshold 0.5 on P(fake).

Rules (the same of the report, Sections Metrics and Experiments):
- ASR: only the fakes that the detector recognised BEFORE the attack count;
- AUC: the real images (never attacked) against the same fakes, before and after the attack;
  on the crops one generator at a time, then the mean over the generators;
- PSNR / WPSNR: mean over the counted fakes.

Saved files (results/experiments/summary/):
    eps_budget.csv                white-box: ASR, AUC before / after, PSNR, WPSNR, per detector, attack and eps
    eps_budget_per_generator.csv  the same for UnivFD, one generator at a time
    transfer.csv                  ASR of every source -> target pair
    jpeg.csv                      ASR after JPEG (95 / 75 / 50), and with JPEG alone (no attack)
    jpeg_clean.csv                clean images after JPEG: accuracy on real / detected fakes and AUC
    asr_vs_eps.png, auc_vs_eps.png, psnr_vs_eps.png, asr_vs_jpeg.png, examples_<run>.png
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from PIL import Image

from src.common.metrics import auc
from src.experiments.run_attacks import ATTACKS, EPS_255, JPEG_QUALITIES, OUT_DIR, THRESHOLD, read_csv, write_csv

WHITE_BOX = [("small_cnn", "cifake"), ("resnet18", "cifake"), ("univfd", "crops")]
NAMES = {"small_cnn": "Small CNN", "resnet18": "ResNet-18", "univfd": "UnivFD"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_clean(out_dir, data, det):
    """{id: (source, label, P(fake))} of the clean images, or None if missing."""
    path = os.path.join(out_dir, f"clean_{data}_{det}.csv")
    if not os.path.exists(path):
        return None
    return {r["id"]: (r["source"], int(r["label"]), float(r["p_fake"])) for r in read_csv(path)}


def load_run(out_dir, source, data):
    """Rows of a run (attacks.csv, or the parts saved so far) and its config; None if missing."""
    run_dir = os.path.join(out_dir, f"{source}_{data}")
    if not os.path.exists(os.path.join(run_dir, "config.json")):
        return None
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)
    path = os.path.join(run_dir, "attacks.csv")
    if os.path.exists(path):
        return read_csv(path), config, False
    parts = sorted(glob.glob(os.path.join(run_dir, "parts", "part_*.csv")))
    if not parts:
        return None
    rows = [r for p in parts for r in read_csv(p)]
    return rows, config, True


def detected(clean):
    """ids of the fakes that the detector recognised before the attack."""
    return {i for i, (_, label, p) in clean.items() if label == 1 and p >= THRESHOLD}


def fmt(v, nd=3):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else round(v, nd)


# ---------------------------------------------------------------------------
# Metrics on groups of rows
# ---------------------------------------------------------------------------
def asr(values):
    return float(np.mean([v < THRESHOLD for v in values])) if values else float("nan")


def auc_before_after(clean, rows, det, data):
    """AUC (real vs the fakes of `rows`) before and after the attack; on the crops, mean over generators."""
    real = [p for (_, label, p) in clean.values() if label == 0]
    groups = {}
    for r in rows:
        groups.setdefault(r["source"] if data == "crops" else "all", []).append(r)
    before, after = [], []
    for g in groups.values():
        before.append(auc(real, [clean[r["id"]][2] for r in g]))
        after.append(auc(real, [float(r[f"p_fake_{det}"]) for r in g]))
    if not before:
        return float("nan"), float("nan")
    return float(np.mean(before)), float(np.mean(after))


def select(rows, attack, k, ids=None):
    return [r for r in rows if r["attack"] == attack and int(r["eps_255"]) == k and (ids is None or r["id"] in ids)]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def eps_budget(out_dir, runs, cleans):
    table, per_gen = [], []
    for source, data in WHITE_BOX:
        if (source, data) not in runs or (data, source) not in cleans:
            continue
        rows, _, partial = runs[(source, data)]
        clean = cleans[(data, source)]
        det_ids = detected(clean)
        for atk in ATTACKS:
            for k in EPS_255:
                sel = select(rows, atk, k, det_ids)
                if not sel:
                    continue
                b, a = auc_before_after(clean, sel, source, data)
                table.append({"detector": source, "data": data, "attack": atk, "eps_255": k,
                              "fakes_counted": len(sel), "asr": fmt(asr([float(r[f"p_fake_{source}"]) for r in sel])),
                              "auc_before": fmt(b), "auc_after": fmt(a),
                              "psnr": fmt(np.mean([float(r["psnr"]) for r in sel]), 2),
                              "wpsnr": fmt(np.mean([float(r["wpsnr"]) for r in sel]), 2),
                              "partial_run": partial})
                if data == "crops":
                    real = [p for (_, label, p) in clean.values() if label == 0]
                    for g in sorted({r["source"] for r in sel}):
                        gs = [r for r in sel if r["source"] == g]
                        per_gen.append({"detector": source, "generator": g, "attack": atk, "eps_255": k,
                                        "fakes_counted": len(gs),
                                        "asr": fmt(asr([float(r[f"p_fake_{source}"]) for r in gs])),
                                        "auc_before": fmt(auc(real, [clean[r["id"]][2] for r in gs])),
                                        "auc_after": fmt(auc(real, [float(r[f"p_fake_{source}"]) for r in gs])),
                                        "psnr": fmt(np.mean([float(r["psnr"]) for r in gs]), 2)})
    return table, per_gen


def transfer(runs, cleans):
    table = []
    for (source, data), (rows, config, partial) in sorted(runs.items()):
        for target in config["detectors"]:
            if (data, target) not in cleans:
                continue
            det_ids = detected(cleans[(data, target)])
            for atk in ATTACKS:
                for k in EPS_255:
                    sel = select(rows, atk, k, det_ids)
                    if sel:
                        table.append({"data": data, "source": source, "target": target, "attack": atk,
                                      "eps_255": k, "white_box": source == target, "fakes_counted": len(sel),
                                      "asr": fmt(asr([float(r[f"p_fake_{target}"]) for r in sel])),
                                      "partial_run": partial})
    return table


def jpeg_tables(out_dir, runs, cleans):
    table, clean_table = [], []
    for source, data in WHITE_BOX:
        if (source, data) not in runs or (data, source) not in cleans:
            continue
        rows, _, partial = runs[(source, data)]
        clean = cleans[(data, source)]
        det_ids = detected(clean)
        # JPEG alone, on the clean images
        path = os.path.join(out_dir, f"clean_jpeg_{data}_{source}.csv")
        cj = {r["id"]: r for r in read_csv(path)} if os.path.exists(path) else {}
        jpeg_ids = {i for i in det_ids if i in cj}
        real_ids = [i for i, r in cj.items() if int(r["label"]) == 0]
        for q in (None,) + JPEG_QUALITIES:
            p = (lambda i: clean[i][2]) if q is None else (lambda i, q=q: float(cj[i][f"p_fake_jpeg{q}"]))
            if not jpeg_ids:
                break
            fooled = asr([p(i) for i in jpeg_ids])
            table.append({"detector": source, "data": data, "attack": "none (JPEG alone)", "eps_255": 0,
                          "quality": q or "no JPEG", "fakes_counted": len(jpeg_ids), "asr": fmt(fooled),
                          "partial_run": False})
            real_p = [p(i) for i in real_ids]
            fake_p = [p(i) for i in jpeg_ids]
            clean_table.append({"detector": source, "data": data, "quality": q or "no JPEG",
                                "real_images": len(real_p),
                                "accuracy_real": fmt(float(np.mean([v < THRESHOLD for v in real_p]))),
                                "detected_fakes": len(fake_p),
                                "still_detected": fmt(float(np.mean([v >= THRESHOLD for v in fake_p]))),
                                "auc": fmt(auc(real_p, fake_p))})
        # after the attack
        for atk in ATTACKS:
            for k in EPS_255:
                sel = [r for r in select(rows, atk, k, det_ids) if r[f"p_fake_{source}_jpeg95"] != ""]
                if not sel:
                    continue
                table.append({"detector": source, "data": data, "attack": atk, "eps_255": k, "quality": "no JPEG",
                              "fakes_counted": len(sel), "asr": fmt(asr([float(r[f"p_fake_{source}"]) for r in sel])),
                              "partial_run": partial})
                for q in JPEG_QUALITIES:
                    table.append({"detector": source, "data": data, "attack": atk, "eps_255": k, "quality": q,
                                  "fakes_counted": len(sel),
                                  "asr": fmt(asr([float(r[f"p_fake_{source}_jpeg{q}"]) for r in sel])),
                                  "partial_run": partial})
    return table, clean_table


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plots(out, table, jpeg_table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"small_cnn": "tab:blue", "resnet18": "tab:orange", "univfd": "tab:green"}
    styles = {"fgsm": "--", "pgd": "-"}
    for metric, ylabel, fname in [("asr", "ASR", "asr_vs_eps.png"), ("auc_after", "AUC after the attack", "auc_vs_eps.png"),
                                  ("psnr", "PSNR (dB)", "psnr_vs_eps.png")]:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for det in colors:
            for atk in ATTACKS:
                pts = [(r["eps_255"], r[metric]) for r in table if r["detector"] == det and r["attack"] == atk
                       and r[metric] != ""]
                if pts:
                    ax.plot(*zip(*pts), styles[atk], marker="o", color=colors[det], label=f"{NAMES[det]}, {atk.upper()}")
        ax.set_xlabel(r"$\varepsilon$ (/255)")
        ax.set_xticks(EPS_255)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, fname), dpi=200)
        plt.close(fig)

    dets = [d for d in colors if any(r["detector"] == d for r in jpeg_table)]
    if dets:
        fig, axes = plt.subplots(1, len(dets), figsize=(4.2 * len(dets), 3.6), squeeze=False)
        qs = ["no JPEG"] + list(JPEG_QUALITIES)
        for ax, det in zip(axes[0], dets):
            for k in EPS_255:
                pts = {r["quality"]: r["asr"] for r in jpeg_table
                       if r["detector"] == det and r["attack"] == "pgd" and r["eps_255"] == k}
                if pts:
                    ax.plot([str(q) for q in qs], [pts.get(q, np.nan) for q in qs], marker="o", label=f"PGD {k}/255")
            base = {r["quality"]: r["asr"] for r in jpeg_table if r["detector"] == det and r["eps_255"] == 0}
            if base:
                ax.plot([str(q) for q in qs], [base.get(q, np.nan) for q in qs], "k:", marker="x", label="JPEG alone")
            ax.set_title(NAMES[det])
            ax.set_xlabel("JPEG quality")
            ax.set_ylabel("ASR")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "asr_vs_jpeg.png"), dpi=200)
        plt.close(fig)


def example_figures(out_dir, out, runs):
    """For every run: original, PGD at the largest eps, and the change (amplified to be visible)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = max(EPS_255)
    for (source, data) in runs:
        ex = os.path.join(out_dir, f"{source}_{data}", "examples")
        files = sorted(glob.glob(os.path.join(ex, "*_original.png")))
        if not files:
            continue
        fig, axes = plt.subplots(len(files), 3, figsize=(7, 2.4 * len(files)), squeeze=False)
        for row, f in zip(axes, files):
            n = os.path.basename(f).split("_")[0]
            x = np.asarray(Image.open(f), dtype=np.float32) / 255
            adv = np.asarray(Image.open(os.path.join(ex, f"{n}_pgd_eps{k}.png")), dtype=np.float32) / 255
            diff = 0.5 + (adv - x) / (2 * k / 255)   # -eps -> 0, 0 -> grey, +eps -> 1
            for ax, img, title in zip(row, (x, adv, diff), ("original", f"PGD, eps = {k}/255", "change (amplified)")):
                ax.imshow(np.clip(img, 0, 1), interpolation="nearest")
                ax.set_title(title, fontsize=8)
                ax.axis("off")
        fig.suptitle(f"{NAMES[source]} ({data})", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"examples_{source}_{data}.png"), dpi=200)
        plt.close(fig)


def print_table(title, rows, cols):
    if not rows:
        return
    print(f"\n{title}")
    print("  ".join(f"{c:>14s}" for c in cols))
    for r in rows:
        print("  ".join(f"{str(r[c]):>14s}" for c in cols))


def main():
    p = argparse.ArgumentParser(description="Tables and plots of the experiments")
    p.add_argument("--out-dir", default=OUT_DIR, help="folder with the results of run_attacks.py")
    a = p.parse_args()
    out = os.path.join(a.out_dir, "summary")
    os.makedirs(out, exist_ok=True)

    runs = {}
    for source in NAMES:
        for data in ("cifake", "crops"):
            r = load_run(a.out_dir, source, data)
            if r:
                runs[(source, data)] = r
                print(f"run {source} on {data}: {len(r[0])} rows" + (" (still in progress)" if r[2] else ""))
    if not runs:
        print(f"no results in {a.out_dir}: run src/experiments/run_attacks.py first")
        return
    cleans = {}
    for data in ("cifake", "crops"):
        for det in NAMES:
            c = load_clean(a.out_dir, data, det)
            if c:
                cleans[(data, det)] = c

    table, per_gen = eps_budget(a.out_dir, runs, cleans)
    tr = transfer(runs, cleans)
    jp, jp_clean = jpeg_tables(a.out_dir, runs, cleans)
    for name, rows in [("eps_budget.csv", table), ("eps_budget_per_generator.csv", per_gen),
                       ("transfer.csv", tr), ("jpeg.csv", jp), ("jpeg_clean.csv", jp_clean)]:
        if rows:
            write_csv(os.path.join(out, name), rows)

    print_table("Epsilon budget (white-box)", table,
                ["detector", "attack", "eps_255", "fakes_counted", "asr", "auc_before", "auc_after", "psnr", "wpsnr"])
    print_table("Transfer", tr, ["data", "source", "target", "attack", "eps_255", "fakes_counted", "asr"])
    print_table("JPEG", jp, ["detector", "attack", "eps_255", "quality", "fakes_counted", "asr"])
    print_table("Clean images after JPEG", jp_clean,
                ["detector", "quality", "accuracy_real", "still_detected", "auc"])

    plots(out, table, jp)
    example_figures(a.out_dir, out, runs)
    print(f"\ntables and plots saved to {out}")


if __name__ == "__main__":
    main()
