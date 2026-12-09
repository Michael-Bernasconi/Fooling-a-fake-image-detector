# `src/experiments/summarize.py`

Builds the **tables and plots of the experiments** from the results of [run_attacks.py](run_attacks.md).

Source: [src/experiments/summarize.py](../../../src/experiments/summarize.py) · metrics: [metrics.md](../evaluation/metrics.md)

## Goal

**Turn the CSV files of the attacks into the tables and plots of the report.**

It answers the three questions of the project (ε budget, transfer, JPEG) with tables, plots and a figure with a few attacked images, all in one folder ready for the report.

## Usage

```bash
python -m src.experiments.summarize
```

| Option | Default | Meaning |
|---|---|---|
| `--out-dir` | `results/experiments` | folder with the results of `run_attacks.py` |

It uses every run it finds. A run that is still in progress is used with the parts saved so far, and the tables mark it with `partial_run = True`. So it can be run at any moment, also while UnivFD is still running.

## Rules

The same as in the report (Sections Metrics and Experiments), with threshold 0.5 on P(fake):

- **ASR:** only the fakes that the detector recognised **before** the attack count. The ASR is the fraction of them that the detector believes are real after the attack.
- **AUC:** the real images (never attacked) against the **same counted fakes**, before and after the attack. On the crops it is computed one generator at a time (999 real against the fakes of that generator), then averaged over the generators.
- **PSNR, WPSNR:** mean over the counted fakes.
- **Transfer:** for each target, only the attacked fakes that **the target** recognised before the attack count.
- **JPEG:** only the counted fakes that can enter the JPEG test (no Firefly on the crops). The row `none (JPEG alone)` applies JPEG to the clean fakes, without any attack: it shows how many fakes JPEG alone turns into "real".

## Output

In `results/experiments/summary/`. The folder is **deleted and rebuilt** every time the script runs, so never put your own files in it.

```
summary/
├── results.md        all the main tables, readable: start here when writing the report
├── tables/           the complete tables as CSV
├── plots/            the figures of the report, PNG (300 dpi) and PDF (vector, for LaTeX)
└── examples/         attacked images
```

### `results.md`

All the main numbers in markdown tables, in the order of the report: ASR, AUC before / after, PSNR / WPSNR, UnivFD per generator, transfer (one table per dataset and attack), JPEG (one table per detector, with the "JPEG alone" row) and the clean images after JPEG. If `noise_control.csv` exists, the ASR table also has a "random noise" row per detector.

### `tables/`

| File | Content |
|---|---|
| `eps_budget.csv` | white-box: for each detector, attack and ε: fakes counted, ASR, AUC before / after, PSNR, WPSNR |
| `eps_budget_per_generator.csv` | the same for UnivFD, one generator at a time |
| `transfer.csv` | for each dataset, source, target, attack and ε: fakes counted and ASR. Rows with `white_box = True` are the diagonal of the source → target table. |
| `jpeg.csv` | ASR without JPEG and after JPEG 95 / 75 / 50, for each attack and ε, plus the rows `none (JPEG alone)` |
| `jpeg_clean.csv` | clean images after JPEG: accuracy on the real images, fraction of the detected fakes still detected, AUC |

### `plots/`

| Figure | What it shows | Report section |
|---|---|---|
| `eps_asr` | ASR against ε, one panel per detector, FGSM dashed and PGD solid; grey dotted line = random noise (if `noise_control.csv` exists) | ε budget |
| `eps_auc` | AUC after the attack against ε; dash-dot line = AUC before the attack, dotted line = 0.5 (chance) | ε budget |
| `eps_psnr` | PSNR and WPSNR against ε, all detectors; dotted line = lowest PSNR the ε-ball allows | ε budget |
| `univfd_per_generator` | ASR of FGSM on UnivFD, one group of bars per generator, with the number of fakes counted (PGD is 1.00 everywhere, written in the title) | ε budget |
| `transfer` | source → target ASR at ε = 8/255, one matrix per dataset and attack; the diagonal (bold) is the white-box attack | transfer |
| `transfer_eps` | ASR on the target against ε for the four main pairs (CNN ↔ ResNet-18 on CIFAKE, CNN / ResNet-18 → UnivFD on the crops), with the random noise on the target | transfer |
| `jpeg` | ASR against the JPEG quality, one panel per detector and attack, one line per ε; dotted line = JPEG alone | JPEG |

Every figure has a title on top and its legend under the title. The ε values are evenly spaced on the x axis (each one is twice the previous one). The report includes the PDF files directly: `doc/report/Michael-Bernasconi-267681-Report.tex` sets `\graphicspath` to `plots/` and `examples/`, so after running `summarize.py` again the report picks up the new figures.

### `examples/`

| File | Content |
|---|---|
| `examples.png` / `.pdf` | for the report: one row per white-box detector (an image it recognised before the attack); columns: original, PGD at 1/255, PGD at 8/255, change at 8/255 amplified (grey = 0, white = +ε, black = −ε); P(fake) under each image |
| `examples_<source>_<data>.png` / `.pdf` | the same for all the saved examples of each run |

## Notes

- On DALL·E 3 UnivFD recognises only 4 fakes: its ASR and AUC rest on 4 images and are not meaningful. They still enter the mean over the generators; the per-generator tables show the count of every generator.
- In the transfer on the crops, the attacked fakes are those UnivFD detected. The white-box rows of the CNN and ResNet-18 on the crops are therefore measured on that subset, on images very different from CIFAKE. They are not the main white-box result (that is on CIFAKE).
- In the JPEG test on the crops Firefly is excluded, so the "no JPEG" column of UnivFD (2,866 fakes) differs a little from the ASR table (3,721 fakes).
- The random-noise control comes from a separate script, [noise_control.py](noise_control.md). Without it, the summary works and simply leaves out the grey line and the "random noise" rows.

## Check

On the real results (2026-12-09, all five runs complete):

- the fakes counted match the clean results of the detectors: 9,741 for the CNN and 9,850 for ResNet-18 on CIFAKE, 3,721 for UnivFD on the crops; of these 3,721, the CNN detects 940 and ResNet-18 3,550;
- PSNR of FGSM: 48.17, 42.16, 36.15, 30.15 dB, just above the minimum possible (48.13, 42.11, 36.09, 30.07), as expected; PGD is always higher;
- PGD is always at least as strong as FGSM in the white-box case, and reaches ASR 1.000 at 8/255 on all three detectors;
- the "JPEG alone" row is 0 without JPEG, as it must be (only detected fakes count);
- all the tables, plots and example figures are created, and the numbers of `results.md` match the CSV files.
