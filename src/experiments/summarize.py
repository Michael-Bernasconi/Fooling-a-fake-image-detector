"""Tables and plots of the experiments, from the results of run_attacks.py (and noise_control.py).

    python -m src.experiments.summarize

It reads results/experiments/ and uses every run that exists (also a run that is still in
progress: then it uses the parts saved so far and says so). Threshold 0.5 on P(fake).

Rules (the same of the report, Sections Metrics and Experiments):
- ASR: only the fakes that the detector recognised BEFORE the attack count;
- AUC: the real images (never attacked) against the same fakes, before and after the attack;
  on the crops one generator at a time, then the mean over the generators;
- PSNR / WPSNR: mean over the counted fakes.

Output:
    doc/markdown/results.md   all the main tables, readable, ready to be copied into the report

Output (results/experiments/summary/):
    tables/           the complete tables as CSV
        eps_budget.csv, eps_budget_per_generator.csv, transfer.csv, jpeg.csv, jpeg_clean.csv
    plots/            the figures of the report, as PDF (vector, for LaTeX)
        eps_asr, eps_auc, eps_psnr, transfer, jpeg, univfd_per_generator
    examples/         examples.pdf (one image per detector) and one figure per run, as PDF;
                      examples.png also, as the input of doc/presentation/make_problem_figure.py
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
from PIL import Image

from src.common.metrics import auc
from src.experiments.run_attacks import ATTACKS, EPS_255, JPEG_QUALITIES, OUT_DIR, THRESHOLD, read_csv, write_csv

RESULTS_MD = "doc/markdown/results.md"  # the tables in Markdown, next to the other documentation

# (detector, dataset) of the white-box runs, in the order used in every table and plot
WHITE_BOX = [("small_cnn", "cifake"), ("resnet18", "cifake"), ("univfd", "crops")]
# names shown in the tables and plots
NAMES = {"small_cnn": "Small CNN", "resnet18": "ResNet-18", "univfd": "UnivFD"}
DATA_NAMES = {"cifake": "CIFAKE", "crops": "Synthbuster + RAISE crops"}
GEN_NAMES = {"dalle2": "DALL·E 2", "dalle3": "DALL·E 3", "firefly": "Firefly", "glide": "GLIDE",
             "midjourney-v5": "Midjourney v5", "stable-diffusion-1-3": "SD 1.3", "stable-diffusion-1-4": "SD 1.4",
             "stable-diffusion-2": "SD 2", "stable-diffusion-xl": "SD XL"}
# lowest PSNR allowed by the eps-ball: reached when EVERY value changes by exactly eps,
# then MSE = eps^2 and PSNR = 20 log10(1 / eps) = 20 log10(255 / k)
PSNR_MIN = {k: 20 * np.log10(255 / k) for k in EPS_255}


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
    """Rows of a run (attacks.csv, or the parts saved so far), its config, and whether it is partial."""
    run_dir = os.path.join(out_dir, f"{source}_{data}")
    if not os.path.exists(os.path.join(run_dir, "config.json")):
        return None
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)
    path = os.path.join(run_dir, "attacks.csv")
    if os.path.exists(path):  # finished run: attacks.csv is written only at the end
        return read_csv(path), config, False
    # run still in progress: use the parts saved so far
    parts = sorted(glob.glob(os.path.join(run_dir, "parts", "part_*.csv")))
    if not parts:
        return None
    return [r for p in parts for r in read_csv(p)], config, True


def detected(clean):
    """ids of the fakes that the detector recognised before the attack."""
    return {i for i, (_, label, p) in clean.items() if label == 1 and p >= THRESHOLD}


def fmt(v, nd=3):
    """Round to `nd` decimals for the tables; None and NaN become an empty cell."""
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd)


# ---------------------------------------------------------------------------
# Metrics on groups of rows
# ---------------------------------------------------------------------------
def asr(values):
    """Fraction of the P(fake) values below the threshold (fakes taken for real); NaN if empty."""
    return float(np.mean([v < THRESHOLD for v in values])) if values else float("nan")


def auc_before_after(clean, rows, det, data):
    """AUC (real vs the fakes of `rows`) before and after the attack; on the crops, mean over generators."""
    real = [p for (_, label, p) in clean.values() if label == 0]  # real images: never attacked
    # group the fakes: by generator on the crops, one single group on CIFAKE
    groups = {}
    for r in rows:
        groups.setdefault(r["source"] if data == "crops" else "all", []).append(r)
    # before: clean P(fake) of the same fakes; after: P(fake) of their attacked version
    before = [auc(real, [clean[r["id"]][2] for r in g]) for g in groups.values()]
    after = [auc(real, [float(r[f"p_fake_{det}"]) for r in g]) for g in groups.values()]
    return (float(np.mean(before)), float(np.mean(after))) if before else (float("nan"), float("nan"))


def select(rows, attack, k, ids=None):
    """Rows of one attack at eps = k/255, optionally only for the images in `ids`."""
    return [r for r in rows if r["attack"] == attack and int(r["eps_255"]) == k and (ids is None or r["id"] in ids)]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def eps_budget(runs, cleans):
    """Table of the white-box attacks: ASR, AUC, PSNR and WPSNR for every detector, attack and eps.

    Returns (table, per_gen); per_gen has the same metrics per generator (crops only).
    """
    table, per_gen = [], []
    for source, data in WHITE_BOX:
        if (source, data) not in runs or (data, source) not in cleans:
            continue  # this run has not been done yet
        rows, _, partial = runs[(source, data)]
        clean = cleans[(data, source)]
        det_ids = detected(clean)  # only these fakes count
        real = [p for (_, label, p) in clean.values() if label == 0]
        for atk in ATTACKS:
            for k in EPS_255:
                sel = select(rows, atk, k, det_ids)  # the counted fakes, for this attack and eps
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
    """ASR on every target detector of every run (source = target is the white-box case)."""
    table = []
    for (source, data), (rows, config, partial) in sorted(runs.items()):
        for target in config["detectors"]:  # every detector that scored the attacked images
            if (data, target) not in cleans:
                continue
            # the fakes counted are those the TARGET detected before the attack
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
    """ASR after JPEG (table) and the effect of JPEG alone on the clean images (clean_table)."""
    table, clean_table = [], []
    for source, data in WHITE_BOX:
        if (source, data) not in runs or (data, source) not in cleans:
            continue
        rows, _, partial = runs[(source, data)]
        clean = cleans[(data, source)]
        det_ids = detected(clean)
        path = os.path.join(out_dir, f"clean_jpeg_{data}_{source}.csv")
        cj = {r["id"]: r for r in read_csv(path)} if os.path.exists(path) else {}  # clean images after JPEG
        jpeg_ids = {i for i in det_ids if i in cj}  # detected fakes that can enter the JPEG test
        real_ids = [i for i, r in cj.items() if int(r["label"]) == 0]
        if jpeg_ids:  # JPEG alone, on the clean images
            for q in (None,) + JPEG_QUALITIES:  # None = no JPEG, the reference
                # p(i) = P(fake) of image i at this quality; q=q fixes the current q inside the lambda
                p = (lambda i: clean[i][2]) if q is None else (lambda i, q=q: float(cj[i][f"p_fake_jpeg{q}"]))
                real_p, fake_p = [p(i) for i in real_ids], [p(i) for i in jpeg_ids]
                table.append({"detector": source, "data": data, "attack": "none (JPEG alone)", "eps_255": 0,
                              "quality": q or "no JPEG", "fakes_counted": len(fake_p), "asr": fmt(asr(fake_p)),
                              "partial_run": False})
                clean_table.append({"detector": source, "data": data, "quality": q or "no JPEG",
                                    "real_images": len(real_p),
                                    "accuracy_real": fmt(float(np.mean([v < THRESHOLD for v in real_p]))),
                                    "detected_fakes": len(fake_p),
                                    "still_detected": fmt(float(np.mean([v >= THRESHOLD for v in fake_p]))),
                                    "auc": fmt(auc(real_p, fake_p))})
        for atk in ATTACKS:  # after the attack
            for k in EPS_255:
                # only the rows that went through JPEG (empty cell = excluded, e.g. Firefly)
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


def load_noise(out_dir):
    """{(detector, eps_255): ASR} of the random-noise control, or {} if noise_control.py was not run."""
    path = os.path.join(out_dir, "noise_control.csv")
    if not os.path.exists(path):
        return {}
    return {(r["detector"], int(r["eps_255"])): float(r["asr"]) for r in read_csv(path)}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
# one colour per detector, one line style per attack: the same in every figure
COLORS = {"small_cnn": "#1f77b4", "resnet18": "#ff7f0e", "univfd": "#2ca02c"}
ATK_STYLE = {"fgsm": dict(ls="--", marker="s"), "pgd": dict(ls="-", marker="o")}


def setup_matplotlib():
    """Import matplotlib without a display and set a common style (small fonts, light grid)."""
    import matplotlib
    matplotlib.use("Agg")  # draw to files only, no window
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                         "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
    return plt


def save(fig, plots_dir, name):
    """Save the figure as PDF (vector): LaTeX uses only the PDF files."""
    fig.savefig(os.path.join(plots_dir, f"{name}.pdf"), dpi=300)


def panel_title(det):
    """e.g. "Small CNN (CIFAKE)": UnivFD is evaluated on the crops, the others on CIFAKE."""
    data = "CIFAKE" if det != "univfd" else "crops"
    return f"{NAMES[det]} ({data})"


def eps_axis(ax):
    """Budgets evenly spaced (1, 2, 4, 8 are doublings), so the labels never overlap."""
    ax.set_xticks(range(len(EPS_255)))
    ax.set_xticklabels([f"{k}/255" for k in EPS_255])
    ax.set_xlabel(r"budget $\varepsilon$")


def eps_points(table, det, atk, metric):
    """Values of `metric` for one detector and attack, one per eps (NaN if missing)."""
    vals = {r["eps_255"]: r[metric] for r in table if r["detector"] == det and r["attack"] == atk}
    return [vals.get(k, np.nan) for k in EPS_255]


def finish(fig, plots_dir, name, title, handles=None, legend_fontsize=8):
    """Title on top, then the legend (if any), then the panels; saved as PDF (for the report) and PNG."""
    # heights of the title and legend bands, as fractions of the figure height (0.32 and 0.3 inches)
    h = fig.get_figheight()
    title_h = 0.32 / h
    leg_h = 0.3 / h if handles else 0
    fig.tight_layout(rect=(0, 0, 1, 1 - title_h - leg_h))   # first the panels, then title and legend above them
    fig.text(0.5, 1 - 0.04 / h, title, ha="center", va="top", fontsize=10)
    if handles:
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.5, 1 - title_h), fontsize=legend_fontsize)
    save(fig, plots_dir, name)


def plot_eps(plt, plots_dir, table, noise):
    """Three figures of the white-box attacks against eps: ASR, AUC after the attack, PSNR / WPSNR."""
    from matplotlib.lines import Line2D
    # detectors with results, in the order of WHITE_BOX
    dets = [d for d, _ in WHITE_BOX if any(r["detector"] == d for r in table)]
    if not dets:
        return
    x = range(len(EPS_255))  # eps on evenly spaced positions (see eps_axis)
    # legend entries for the line styles (grey: the colour already says the detector)
    style_handles = [Line2D([], [], color="dimgray", label="FGSM", **ATK_STYLE["fgsm"]),
                     Line2D([], [], color="dimgray", label="PGD", **ATK_STYLE["pgd"])]

    # ASR: one panel per detector
    fig, axes = plt.subplots(1, len(dets), figsize=(2.4 * len(dets), 2.6), sharey=True, squeeze=False)
    has_noise = False
    for ax, det in zip(axes[0], dets):
        for atk in ATTACKS:
            ax.plot(x, eps_points(table, det, atk, "asr"), color=COLORS[det], **ATK_STYLE[atk])
        if any((det, k) in noise for k in EPS_255):
            has_noise = True
            ax.plot(x, [noise.get((det, k), np.nan) for k in EPS_255], color="grey", ls=":", marker="x")
        ax.set_title(panel_title(det))
        ax.set_ylim(-0.03, 1.03)
        eps_axis(ax)
    axes[0][0].set_ylabel("ASR (fakes taken for real)")
    handles = style_handles + ([Line2D([], [], color="grey", ls=":", marker="x", label="random noise, same size")]
                               if has_noise else [])
    finish(fig, plots_dir, "eps_asr", r"White-box attacks: ASR against the budget $\varepsilon$", handles)
    plt.close(fig)

    # AUC after the attack: one panel per detector
    fig, axes = plt.subplots(1, len(dets), figsize=(2.4 * len(dets), 2.6), sharey=True, squeeze=False)
    for ax, det in zip(axes[0], dets):
        for atk in ATTACKS:
            ax.plot(x, eps_points(table, det, atk, "auc_after"), color=COLORS[det], **ATK_STYLE[atk])
        # the AUC before the attack does not depend on the attack or eps: take the first row
        before = next(r["auc_before"] for r in table if r["detector"] == det)
        ax.axhline(before, color="black", lw=0.8, ls="-.")
        ax.axhline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_title(f"{panel_title(det)}\nAUC before = {before:.3f}", fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        eps_axis(ax)
    axes[0][0].set_ylabel("AUC after the attack")
    handles = style_handles + [Line2D([], [], color="black", lw=0.8, ls="-.", label="AUC before the attack"),
                               Line2D([], [], color="grey", lw=0.8, ls=":", label="chance (0.5)")]
    finish(fig, plots_dir, "eps_auc", r"White-box attacks: AUC after the attack against the budget $\varepsilon$",
           handles)
    plt.close(fig)

    # PSNR and WPSNR: two panels, all detectors
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, metric, ylabel in zip(axes, ("psnr", "wpsnr"), ("PSNR (dB)", "WPSNR (dB)")):
        for det in dets:
            for atk in ATTACKS:
                ax.plot(x, eps_points(table, det, atk, metric), color=COLORS[det], **ATK_STYLE[atk])
        if metric == "psnr":
            ax.plot(x, [PSNR_MIN[k] for k in EPS_255], color="black", lw=1, ls=":")
        eps_axis(ax)
        ax.set_ylabel(ylabel)
    axes[0].set_title("PSNR")
    axes[1].set_title("WPSNR (weighted by the eye)")
    handles = ([Line2D([], [], color=COLORS[d], lw=2, label=NAMES[d]) for d in dets] + style_handles
               + [Line2D([], [], color="black", lw=1, ls=":", label="lowest possible PSNR")])
    finish(fig, plots_dir, "eps_psnr", r"White-box attacks: similarity to the original against the budget $\varepsilon$",
           handles, legend_fontsize=7)
    plt.close(fig)


def plot_transfer(plt, plots_dir, tr, k=8):
    """Source -> target ASR matrices at eps = k/255: CIFAKE and crops, FGSM and PGD."""
    datas = [d for d in ("cifake", "crops") if any(r["data"] == d for r in tr)]
    if not datas:
        return
    fig, axes = plt.subplots(len(ATTACKS), len(datas), figsize=(3.6 * len(datas), 3.0 * len(ATTACKS)), squeeze=False)
    for i, atk in enumerate(ATTACKS):
        for j, data in enumerate(datas):
            ax = axes[i][j]
            rows = [r for r in tr if r["data"] == data and r["attack"] == atk and r["eps_255"] == k]
            order = [d for d in NAMES if any(r["source"] == d for r in rows)]
            # matrix of ASR: row = source, column = target; NaN = pair not computed (left blank)
            M = np.full((len(order), len(order)), np.nan)
            for r in rows:
                if r["source"] in order and r["target"] in order:
                    M[order.index(r["source"]), order.index(r["target"])] = r["asr"]
            ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
            # write the value in every cell; white text on dark cells, bold on the diagonal (white-box)
            for s in range(len(order)):
                for t in range(len(order)):
                    if not np.isnan(M[s, t]):
                        ax.text(t, s, f"{M[s, t]:.2f}", ha="center", va="center", fontsize=9,
                                color="white" if M[s, t] > 0.6 else "black",
                                fontweight="bold" if s == t else "normal")
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([NAMES[d] for d in order])
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels([NAMES[d] for d in order])
            ax.set_xlabel("target (judges the image)")
            ax.set_ylabel("source (builds the attack)")
            ax.set_title(f"{atk.upper()}, {'CIFAKE' if data == 'cifake' else 'crops'}")
            ax.grid(False)
    finish(fig, plots_dir, "transfer",
           rf"Transfer: ASR on the target at $\varepsilon$ = {k}/255 (diagonal, in bold = white-box)")
    plt.close(fig)


# (dataset, source, target) pairs shown in plot_transfer_eps
TRANSFER_PAIRS = [("cifake", "small_cnn", "resnet18"), ("cifake", "resnet18", "small_cnn"),
                  ("crops", "small_cnn", "univfd"), ("crops", "resnet18", "univfd")]


def plot_transfer_eps(plt, plots_dir, tr, noise):
    """ASR on the target against eps for the main source -> target pairs, with the random noise on the target."""
    from matplotlib.lines import Line2D
    pairs = [p for p in TRANSFER_PAIRS if any((r["data"], r["source"], r["target"]) == p for r in tr)]
    if not pairs:
        return
    x = range(len(EPS_255))
    fig, axes = plt.subplots(1, len(pairs), figsize=(1.9 * len(pairs), 2.6), sharey=True, squeeze=False)
    top = 0  # highest value plotted, to fit the shared y axis to the data
    for ax, (data, s, t) in zip(axes[0], pairs):
        for atk in ATTACKS:
            v = {r["eps_255"]: r["asr"] for r in tr if (r["data"], r["source"], r["target"], r["attack"]) == (data, s, t, atk)}
            ys = [v.get(k, np.nan) for k in EPS_255]
            top = max(top, np.nanmax(ys))
            ax.plot(x, ys, color=COLORS[s], **ATK_STYLE[atk])
        if any((t, k) in noise for k in EPS_255):
            ys = [noise.get((t, k), np.nan) for k in EPS_255]
            top = max(top, np.nanmax(ys))
            ax.plot(x, ys, color="grey", ls=":", marker="x")
        ax.set_title(f"{NAMES[s]} → {NAMES[t]}\n({'CIFAKE' if data == 'cifake' else 'crops'})", fontsize=9)
        eps_axis(ax)
    axes[0][0].set_ylim(0, top * 1.1 + 0.01)
    axes[0][0].set_ylabel("ASR on the target")
    handles = [Line2D([], [], color="dimgray", label="FGSM", **ATK_STYLE["fgsm"]),
               Line2D([], [], color="dimgray", label="PGD", **ATK_STYLE["pgd"])]
    if noise:
        handles.append(Line2D([], [], color="grey", ls=":", marker="x", label="random noise on the target"))
    finish(fig, plots_dir, "transfer_eps", r"Transfer: ASR on the target against the budget $\varepsilon$", handles)
    plt.close(fig)


def plot_jpeg(plt, plots_dir, jp):
    """ASR against the JPEG quality: one panel per (attack, detector), one line per eps + JPEG alone."""
    dets = [d for d, _ in WHITE_BOX if any(r["detector"] == d for r in jp)]
    if not dets:
        return
    qs = ["no JPEG"] + list(JPEG_QUALITIES)  # x axis: from no compression to the strongest
    eps_colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(EPS_255)))  # one colour per eps
    fig, axes = plt.subplots(len(ATTACKS), len(dets), figsize=(2.7 * len(dets), 2.5 * len(ATTACKS)),
                             sharey=True, squeeze=False)
    for i, atk in enumerate(ATTACKS):
        for ax, det in zip(axes[i], dets):
            for k, c in zip(EPS_255, eps_colors):
                pts = {r["quality"]: r["asr"] for r in jp if r["detector"] == det and r["attack"] == atk
                       and r["eps_255"] == k}
                ax.plot(range(len(qs)), [pts.get(q, np.nan) for q in qs], marker="o", color=c, label=f"{k}/255")
            # eps_255 == 0 marks the rows of JPEG alone (clean fakes, no attack)
            base = {r["quality"]: r["asr"] for r in jp if r["detector"] == det and r["eps_255"] == 0}
            ax.plot(range(len(qs)), [base.get(q, np.nan) for q in qs], color="black", ls=":", marker="x",
                    label="JPEG alone")
            ax.set_xticks(range(len(qs)))
            ax.set_xticklabels(["none", "95", "75", "50"])
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{atk.upper()}, {panel_title(det)}")
            if i == len(ATTACKS) - 1:
                ax.set_xlabel("JPEG quality")
        axes[i][0].set_ylabel("ASR")
    # one legend for the whole figure, built from the first panel, with longer labels
    handles, labels = axes[0][0].get_legend_handles_labels()
    for hd, l in zip(handles, labels):
        hd.set_label(f"attack, $\\varepsilon$ = {l}" if "/" in l else "no attack, JPEG alone")
    finish(fig, plots_dir, "jpeg", "Robustness to JPEG: ASR after compressing the attacked images", handles,
           legend_fontsize=7)
    plt.close(fig)


def plot_per_generator(plt, plots_dir, per_gen):
    """Bar chart of the FGSM ASR on UnivFD per generator, one bar per eps."""
    rows = [r for r in per_gen if r["detector"] == "univfd"]
    if not rows:
        return
    # generators in the order of GEN_NAMES (unknown names at the end)
    gens = sorted({r["generator"] for r in rows}, key=lambda g: list(GEN_NAMES).index(g) if g in GEN_NAMES else 99)
    counts = {r["generator"]: r["fakes_counted"] for r in rows}
    eps_colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(EPS_255)))
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    w = 0.8 / len(EPS_255)  # width of one bar: the bars of a generator fill 80% of its slot
    for e, (k, c) in enumerate(zip(EPS_255, eps_colors)):
        vals = [next((r["asr"] for r in rows if r["generator"] == g and r["attack"] == "fgsm" and r["eps_255"] == k),
                     np.nan) for g in gens]
        # shift each eps bar left or right of the generator position, so the bars are side by side
        ax.bar(np.arange(len(gens)) + (e - (len(EPS_255) - 1) / 2) * w, vals, w, color=c,
               label=rf"$\varepsilon$ = {k}/255")
    ax.set_xticks(range(len(gens)))
    ax.set_xticklabels([f"{GEN_NAMES.get(g, g)}\n(n = {counts[g]})" for g in gens], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ASR of FGSM")
    # PGD is not plotted when it always reaches 1.0: the title says so instead
    pgd_all = all(r["asr"] == 1.0 for r in rows if r["attack"] == "pgd")
    handles, _ = ax.get_legend_handles_labels()
    finish(fig, plots_dir, "univfd_per_generator",
           "UnivFD: ASR of FGSM per generator" + (" (PGD reaches 1.00 on every generator)" if pgd_all else ""),
           handles, legend_fontsize=7)
    plt.close(fig)


def example_figures(plt, out_dir, ex_dir, runs, cleans):
    """Original, PGD at the smallest and largest budget, and the change (amplified), with P(fake) under each image."""
    k_lo, k_hi = min(EPS_255), max(EPS_255)
    # PNG -> float array in [0, 1], shape (H, W, 3)
    load = lambda p: np.asarray(Image.open(p), dtype=np.float32) / 255
    change = lambda adv, x: np.clip(0.5 + (adv - x) / (2 * k_hi / 255), 0, 1)   # -eps black, 0 grey, +eps white
    cols = ("original", f"PGD, $\\varepsilon$ = {k_lo}/255", f"PGD, $\\varepsilon$ = {k_hi}/255",
            f"change at {k_hi}/255 (amplified)")

    def draw_row(row, src, n, idx, p_of, clean):
        """Draw example n of a run on the 4 axes of `row`, with P(fake) written under each image."""
        x = load(os.path.join(src, f"{n}_original.png"))
        lo = load(os.path.join(src, f"{n}_pgd_eps{k_lo}.png"))
        hi = load(os.path.join(src, f"{n}_pgd_eps{k_hi}.png"))
        i = idx[n]  # id of the image
        notes = [f"P(fake) = {clean[i][2]:.2f}" if clean and i in clean else "",
                 f"P(fake) = {p_of[(i, k_lo)]:.2f}" if (i, k_lo) in p_of else "",
                 f"P(fake) = {p_of[(i, k_hi)]:.2f}" if (i, k_hi) in p_of else "",
                 "per colour: grey = 0, light = +ε, dark = −ε"]
        for ax, img, note in zip(row, (x, lo, hi, change(hi, x)), notes):
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_xlabel(note, fontsize=7)

    combined = []  # one example per white-box run, for the figure of the report
    for (source, data), (rows, _, _) in runs.items():  # one figure per run
        src = os.path.join(out_dir, f"{source}_{data}", "examples")
        if not os.path.exists(os.path.join(src, "index.csv")):
            continue
        idx = {r["n"]: r["id"] for r in read_csv(os.path.join(src, "index.csv"))}  # example number -> id
        ids = set(idx.values())
        # (id, eps) -> P(fake) after PGD, for the example images only
        p_of = {(r["id"], int(r["eps_255"])): float(r[f"p_fake_{source}"]) for r in rows
                if r["attack"] == "pgd" and r["id"] in ids}
        clean = cleans.get((data, source))
        ns = sorted(idx, key=int)
        fig, axes = plt.subplots(len(ns), 4, figsize=(7.2, 2.0 * len(ns)), squeeze=False)
        for r, n in enumerate(ns):
            draw_row(axes[r], src, n, idx, p_of, clean)
        for c, title in enumerate(cols):
            axes[0][c].set_title(title, fontsize=8)
        fig.suptitle(f"PGD attack built on {NAMES[source]} ({DATA_NAMES[data]})", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(ex_dir, f"examples_{source}_{data}.pdf"), dpi=200)
        plt.close(fig)
        if (source, data) in WHITE_BOX:
            ok = [n for n in ns if clean and clean[idx[n]][2] >= THRESHOLD]   # detected before the attack
            combined.append((source, data, src, (ok or ns)[0], idx, p_of, clean))

    if combined:  # one row per white-box detector, for the report
        combined.sort(key=lambda c: WHITE_BOX.index((c[0], c[1])))
        fig, axes = plt.subplots(len(combined), 4, figsize=(7.2, 2.0 * len(combined)), squeeze=False)
        for r, (source, data, src, n, idx, p_of, clean) in enumerate(combined):
            draw_row(axes[r], src, n, idx, p_of, clean)
            axes[r][0].set_ylabel(f"{NAMES[source]}\n({'CIFAKE' if data == 'cifake' else 'crop'})", fontsize=8)
        for c, title in enumerate(cols):
            axes[0][c].set_title(title, fontsize=8)
        fig.suptitle("Examples of white-box PGD attacks (one fake image per detector)", fontsize=10)
        fig.tight_layout()
        # PDF for LaTeX; the PNG is kept only as the input of doc/presentation/make_problem_figure.py
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(ex_dir, f"examples.{ext}"), dpi=300)
        plt.close(fig)


# ---------------------------------------------------------------------------
# results.md
# ---------------------------------------------------------------------------
def md_table(header, rows):
    """A Markdown table: header row, separator row, then one row per list of cells."""
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f3(v):
    """Number with 3 decimals; an empty cell stays empty."""
    return "" if v == "" else f"{v:.3f}"


def write_results_md(path, table, per_gen, tr, jp, jp_clean, noise, partial_runs):
    """Write results.md: all the main tables in Markdown, one section per experiment."""
    eps_h = [f"ε = {k}/255" for k in EPS_255]
    L = ["# Results of the experiments", "",  # L: the lines of the file
         "Made by `python -m src.experiments.summarize`. Threshold 0.5 on P(fake). The ASR counts only the fakes "
         "the detector recognised before the attack; the AUC compares the real images with the same fakes "
         "(on the crops: one generator at a time, then the mean).", "",
         "The complete tables as CSV, the figures and the examples are in "
         "[results/experiments/summary/](../../results/experiments/summary/): "
         "[tables/](../../results/experiments/summary/tables/), "
         "[plots/](../../results/experiments/summary/plots/), "
         "[examples/](../../results/experiments/summary/examples/).", ""]
    if partial_runs:
        L += [f"**Warning:** runs still in progress: {', '.join(partial_runs)}.", ""]

    L += ["## 1. Epsilon budget (white-box)", "", "### ASR", ""]
    rows = []
    for det, _ in WHITE_BOX:
        for atk in ATTACKS:
            vals = {r["eps_255"]: r for r in table if r["detector"] == det and r["attack"] == atk}
            if vals:
                rows.append([NAMES[det], atk.upper(), next(iter(vals.values()))["fakes_counted"]]
                            + [f3(vals[k]["asr"]) if k in vals else "" for k in EPS_255])
        if noise and any((det, k) in noise for k in EPS_255):
            rows.append([NAMES[det], "random noise", ""] + [f3(noise.get((det, k), "")) for k in EPS_255])
    L += [md_table(["Detector", "Attack", "Fakes counted"] + eps_h, rows), ""]

    L += ["### AUC (before → after the attack)", ""]
    rows = []
    for det, _ in WHITE_BOX:
        for atk in ATTACKS:
            vals = {r["eps_255"]: r for r in table if r["detector"] == det and r["attack"] == atk}
            if vals:
                rows.append([NAMES[det], atk.upper(), f3(next(iter(vals.values()))["auc_before"])]
                            + [f3(vals[k]["auc_after"]) if k in vals else "" for k in EPS_255])
    L += [md_table(["Detector", "Attack", "AUC before"] + eps_h, rows), ""]

    L += ["### PSNR / WPSNR (dB)", ""]
    rows = [["minimum possible PSNR", ""] + [f"{PSNR_MIN[k]:.2f}" for k in EPS_255]]
    for det, _ in WHITE_BOX:
        for atk in ATTACKS:
            vals = {r["eps_255"]: r for r in table if r["detector"] == det and r["attack"] == atk}
            if vals:
                rows.append([NAMES[det], atk.upper()] + [f"{vals[k]['psnr']:.2f} / {vals[k]['wpsnr']:.2f}"
                                                         if k in vals else "" for k in EPS_255])
    L += [md_table(["Detector", "Attack"] + eps_h, rows), ""]

    gens = [r for r in per_gen if r["detector"] == "univfd"]
    if gens:
        L += ["### UnivFD per generator", ""]
        names = sorted({r["generator"] for r in gens}, key=lambda g: list(GEN_NAMES).index(g) if g in GEN_NAMES else 99)
        rows = []
        for g in names:
            gr = {(r["attack"], r["eps_255"]): r for r in gens if r["generator"] == g}
            first = next(iter(gr.values()))
            rows.append([GEN_NAMES.get(g, g), first["fakes_counted"], f3(first["auc_before"])]
                        + [f3(gr[("fgsm", k)]["asr"]) if ("fgsm", k) in gr else "" for k in EPS_255]
                        + [f3(gr[("pgd", k)]["asr"]) if ("pgd", k) in gr else "" for k in EPS_255])
        L += [md_table(["Generator", "Fakes counted", "AUC before"] + [f"FGSM {k}" for k in EPS_255]
                       + [f"PGD {k}" for k in EPS_255], rows), ""]

    L += ["## 2. Transfer (ASR on the target)", "",
          "Only the attacked fakes that the **target** recognised before the attack count. "
          "Source = target is the white-box attack.", ""]
    for data in ("cifake", "crops"):
        for atk in ATTACKS:
            sel = [r for r in tr if r["data"] == data and r["attack"] == atk]
            if not sel:
                continue
            pairs = []
            for r in sel:
                if (r["source"], r["target"]) not in pairs:
                    pairs.append((r["source"], r["target"]))
            # order: by source; for each source the white-box row first, then the targets
            pairs.sort(key=lambda p: (list(NAMES).index(p[0]), p[0] != p[1], list(NAMES).index(p[1])))
            rows = []
            for s, t in pairs:
                v = {r["eps_255"]: r for r in sel if r["source"] == s and r["target"] == t}
                rows.append([NAMES[s], NAMES[t] + (" (white-box)" if s == t else ""), next(iter(v.values()))["fakes_counted"]]
                            + [f3(v[k]["asr"]) if k in v else "" for k in EPS_255])
            L += [f"### {DATA_NAMES[data]}, {atk.upper()}", "",
                  md_table(["Source", "Target", "Fakes counted"] + eps_h, rows), ""]

    if jp:
        L += ["## 3. JPEG (ASR after compression)", "",
              "The attacked images are compressed with JPEG and judged again by the attacked detector. "
              "`JPEG alone` = clean fakes compressed, no attack. On the crops Firefly is excluded. "
              "CIFAKE is already JPEG at quality 75.", ""]
        qs = ["no JPEG"] + list(JPEG_QUALITIES)
        for det, _ in WHITE_BOX:
            sel = [r for r in jp if r["detector"] == det]
            if not sel:
                continue
            rows = []
            base = {r["quality"]: r for r in sel if r["eps_255"] == 0}
            if base:
                rows.append(["JPEG alone", ""] + [f3(base[q]["asr"]) if q in base else "" for q in qs])
            for atk in ATTACKS:
                for k in EPS_255:
                    v = {r["quality"]: r for r in sel if r["attack"] == atk and r["eps_255"] == k}
                    if v:
                        rows.append([atk.upper(), f"{k}/255"] + [f3(v[q]["asr"]) if q in v else "" for q in qs])
            L += [f"### {panel_title(det)} ({sel[0]['fakes_counted']} fakes counted)", "",
                  md_table(["Attack", "ε", "no JPEG", "JPEG 95", "JPEG 75", "JPEG 50"], rows), ""]
        if jp_clean:
            L += ["### Clean images after JPEG", ""]
            rows = [[NAMES[r["detector"]], r["quality"], f3(r["accuracy_real"]), f3(r["still_detected"]), f3(r["auc"])]
                    for r in jp_clean]
            L += [md_table(["Detector", "JPEG", "Accuracy on real", "Detected fakes still detected", "AUC"], rows), ""]

    with open(path, "w") as f:
        f.write("\n".join(L))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    # command line options
    p = argparse.ArgumentParser(description="Tables and plots of the experiments")
    p.add_argument("--out-dir", default=OUT_DIR, help="folder with the results of run_attacks.py")
    p.add_argument("--results-md", default=RESULTS_MD, help="where to write the tables in Markdown")
    a = p.parse_args()
    out = os.path.join(a.out_dir, "summary")
    if os.path.isdir(out):
        shutil.rmtree(out)  # generated files only: rebuilt from scratch every time
    tables_dir, plots_dir, ex_dir = (os.path.join(out, d) for d in ("tables", "plots", "examples"))
    for d in (tables_dir, plots_dir, ex_dir):
        os.makedirs(d)

    # every run that exists: (source, data) -> (rows, config, partial)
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
    # clean scores of every (dataset, detector) that has them
    cleans = {(data, det): c for data in ("cifake", "crops") for det in NAMES
              if (c := load_clean(a.out_dir, data, det))}
    noise = load_noise(a.out_dir)
    if not noise:
        print("noise_control.csv not found: run src/experiments/noise_control.py to add the random-noise control")

    # 1. tables (CSV in summary/tables/, Markdown in doc/markdown/results.md)
    table, per_gen = eps_budget(runs, cleans)
    tr = transfer(runs, cleans)
    jp, jp_clean = jpeg_tables(a.out_dir, runs, cleans)
    for name, rows in [("eps_budget.csv", table), ("eps_budget_per_generator.csv", per_gen),
                       ("transfer.csv", tr), ("jpeg.csv", jp), ("jpeg_clean.csv", jp_clean)]:
        if rows:
            write_csv(os.path.join(tables_dir, name), rows)
    partial = [f"{s} on {d}" for (s, d), r in runs.items() if r[2]]
    write_results_md(a.results_md, table, per_gen, tr, jp, jp_clean, noise, partial)

    # 2. figures
    plt = setup_matplotlib()
    plot_eps(plt, plots_dir, table, noise)
    plot_transfer(plt, plots_dir, tr)
    plot_transfer_eps(plt, plots_dir, tr, noise)
    plot_jpeg(plt, plots_dir, jp)
    plot_per_generator(plt, plots_dir, per_gen)
    example_figures(plt, a.out_dir, ex_dir, runs, cleans)
    print(f"\ntables/, plots/ and examples/ saved in {out}; tables in Markdown in {a.results_md}")


if __name__ == "__main__":
    main()
