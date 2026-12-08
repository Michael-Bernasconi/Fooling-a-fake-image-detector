# `src/experiments/summarize.py`

Builds the **tables and plots of the experiments** from the results of [run_attacks.py](run_attacks.md).

Source: [src/experiments/summarize.py](../../../src/experiments/summarize.py) · metrics: [metrics.md](../evaluation/metrics.md)

## Goal

**Turn the CSV files of the attacks into the tables and plots of the report.**

It answers the three questions of the project with one table each (ε budget, transfer, JPEG), plus the plots and a figure with a few attacked images.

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

In `results/experiments/summary/`:

| File | Content |
|---|---|
| `eps_budget.csv` | white-box: for each detector, attack and ε: fakes counted, ASR, AUC before / after, PSNR, WPSNR |
| `eps_budget_per_generator.csv` | the same for UnivFD, one generator at a time |
| `transfer.csv` | for each dataset, source, target, attack and ε: fakes counted and ASR. Rows with `white_box = True` are the diagonal of the source → target table. |
| `jpeg.csv` | ASR without JPEG and after JPEG 95 / 75 / 50, for each attack and ε, plus the rows `none (JPEG alone)` |
| `jpeg_clean.csv` | clean images after JPEG: accuracy on the real images, fraction of the detected fakes still detected, AUC |
| `asr_vs_eps.png`, `auc_vs_eps.png`, `psnr_vs_eps.png` | white-box metrics against ε, FGSM (dashed) and PGD (solid), one colour per detector |
| `asr_vs_jpeg.png` | ASR of PGD against the JPEG quality, one panel per detector, with the "JPEG alone" line |
| `examples_<source>_<data>.png` | original, PGD at ε = 8/255, and the change amplified (grey = no change) |

The same tables are also printed in the terminal.

## Notes

- On DALL·E 3 UnivFD recognises only 4 fakes: its ASR and AUC rest on 4 images and are not meaningful. They still enter the mean over the generators; `eps_budget_per_generator.csv` shows the count of every generator.
- In the transfer on the crops, the attacked fakes are those UnivFD detected. The white-box rows of the CNN and ResNet-18 on the crops are therefore measured on that subset, and they are not the main white-box result (that is on CIFAKE).

## Check

Tried on the results of the quick test (`run_attacks.py --limit 3` for the five runs): all the tables, the plots and the example figures are created, and the numbers match those printed at the end of each run.
