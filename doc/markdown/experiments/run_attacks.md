# `src/experiments/run_attacks.py`

Runs **all the attacks of the experiments**: ε budget, transfer and JPEG, in one pass.

Source: [src/experiments/run_attacks.py](../../../src/experiments/run_attacks.py) · attacks: [fgsm.md](../attacks/fgsm.md), [pgd.md](../attacks/pgd.md) · metrics: [metrics.md](../evaluation/metrics.md), [transforms.md](../evaluation/transforms.md) · tables and plots: [summarize.md](summarize.md)

## Goal

**Attack the fake images and save, for every attacked image, everything we need to answer the three questions of the project.**

- **ε budget:** how much must an image change to fool a detector? → the detector we attack (white-box).
- **Transfer:** does an attack built on one detector also fool the others? → the other detectors, on the same attacked images.
- **JPEG:** does the attack survive JPEG compression? → the attacked detector, after JPEG at quality 95, 75 and 50.

Everything is computed in one pass, so every attacked image is created only once. The script saves only numbers (one CSV row per image, attack and ε), not the attacked images, except a few examples.

## Usage

Run it from the root of the repository. One run = one detector that is attacked (the **source**) on one dataset:

```bash
python -m src.experiments.run_attacks small_cnn cifake   # ~5-10 min
python -m src.experiments.run_attacks resnet18 cifake    # ~5-10 min
python -m src.experiments.run_attacks small_cnn crops    # ~25 min (scores UnivFD on every attacked crop)
python -m src.experiments.run_attacks resnet18 crops     # ~25 min
python -m src.experiments.run_attacks univfd crops       # ~7 hours: can be stopped and resumed
```

The times are measured on an RTX 4050 Laptop GPU (6 GB). UnivFD takes about 6.6 s per image (8 attacks, JPEG and scores).

| Option | Default | Meaning |
|---|---|---|
| `source` | | detector that is attacked: `small_cnn`, `resnet18`, `univfd` |
| `data` | | `cifake` (32×32 test set) or `crops` (224×224 Synthbuster + RAISE). UnivFD only on `crops`. |
| `--seed` | `0` | seed of the PGD random start |
| `--limit` | none | keep only the first N images of every (source, label): for a quick test |
| `--device` | `cuda` if available | device |
| `--out-dir` | `results/experiments` | where to save the results |

**Stop and resume.** The attacked images are processed in parts (2,000 images for CNN and ResNet-18, 96 for UnivFD, about 10 minutes of work). Every part is saved as soon as it is done. If the run is stopped (Ctrl+C, shutdown), the same command starts again from the first missing part. The PGD seed depends only on the position of the image, so a resumed run gives the same result as a run without interruptions.

## Settings

The same for all the experiments (Section VI.B of the report):

| Setting | Value |
|---|---|
| ε | 1, 2, 4, 8 /255 |
| Attacks | FGSM, PGD |
| PGD | 10 steps, α = ε/4, random start, best iterate (lowest loss) |
| Seed | 0 |
| Decision threshold | 0.5 on P(fake) |
| 8-bit quantisation | yes: every attacked image is rounded to steps of 1/255 before it is measured, then `check_constraints` is run again |
| JPEG qualities | 95, 75, 50 |

They are also saved in `config.json` in the folder of every run.

## How it works

1. **Detectors.** It loads the source and the other detectors of the dataset: on CIFAKE the CNN and ResNet-18, on the crops all three.
2. **Clean images.** It computes P(fake) of every clean image (real and fake) for every detector. These scores are saved once in `clean_<data>_<detector>.csv` and reused by the other runs.
3. **Which fakes are attacked.**
   - CIFAKE: all the 10,000 test fakes. Attacking all of them is cheap, and each detector then counts only the fakes it recognised before the attack.
   - Crops: only the fakes that **UnivFD recognises before the attack** (3,721), for every source. So the transfer towards UnivFD counts exactly the images it detected, and the UnivFD white-box run attacks the same images.
   - The real images are never attacked.
4. **JPEG baseline.** In the white-box runs it also compresses the clean images (real + attacked fakes) and scores them with the source. This shows how much JPEG alone changes the detector, without any attack.
5. **Attacks.** For every batch of attacked fakes, for FGSM and PGD and for every ε:
   - attack with the source (targeted towards REAL);
   - round to 8 bits and check again that the image is inside the ε-ball and in [0, 1];
   - P(fake) of every detector of the run;
   - in the white-box runs, JPEG at 95 / 75 / 50 and P(fake) of the source again;
   - PSNR, WPSNR and L∞ of the change.
6. **Examples.** For the first 4 attacked fakes it saves the original and all the attacked versions as PNG.
7. **End.** It merges the parts into `attacks.csv` and prints the white-box ASR, as a first look.

**Where the JPEG test is done.** Only in the white-box runs: CNN and ResNet-18 on CIFAKE, UnivFD on the crops. On the crops the Firefly images are excluded, because they were already JPEG-compressed. CIFAKE is already JPEG too, so there our compression is always the second one (it is noted in the report).

## Output

In `results/experiments/`:

| File | Content |
|---|---|
| `clean_<data>_<detector>.csv` | `id`, `source`, `label`, `p_fake` of every clean image |
| `clean_jpeg_<data>_<detector>.csv` | `id`, `source`, `label`, `p_fake_jpeg95/75/50` of the clean images after JPEG |
| `<source>_<data>/attacks.csv` | one row per (attacked image, attack, ε), see below |
| `<source>_<data>/parts/part_*.csv` | the same rows, part by part (used to resume) |
| `<source>_<data>/examples/` | `<n>_original.png`, `<n>_<attack>_eps<k>.png`, `index.csv` (which image is `<n>`) |
| `<source>_<data>/config.json` | settings of the run |

Columns of `attacks.csv`:

| Column | Meaning |
|---|---|
| `id`, `source` | image (path) and its generator (`cifake` for CIFAKE) |
| `attack`, `eps_255` | `fgsm` or `pgd`, ε in units of 1/255 |
| `p_fake_<detector>` | P(fake) of each detector on the attacked image (8 bits) |
| `p_fake_<source>_jpeg95/75/50` | P(fake) of the source after JPEG (empty if the image is not in the JPEG test) |
| `psnr`, `wpsnr` | in dB, between the original and the attacked image |
| `linf_255` | largest change of a value, in units of 1/255 (always ≤ ε) |

## Check

Before the real runs, all five runs were tried with `--limit 3` (3 images per source and label) in a temporary folder:

- every run ends without errors, and `check_constraints` never fails after the 8-bit rounding;
- PSNR at ε = 1, 2, 4, 8 /255 with FGSM is 48.15, 42.13, 36.11, 30.10 dB: just above the minimum possible (48.13, 42.11, 36.09, 30.07), as expected, because FGSM moves almost every value by exactly ε;
- PGD has a higher PSNR than FGSM at the same ε, as expected;
- `summarize.py` builds all the tables, plots and example figures from these results.
