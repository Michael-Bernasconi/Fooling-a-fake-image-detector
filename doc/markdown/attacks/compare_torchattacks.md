# `src/attacks/compare_torchattacks.py`

Compares our **FGSM and PGD**, written from scratch, with the same attacks of the **`torchattacks`** library.

Source: [src/attacks/compare_torchattacks.py](../../../src/attacks/compare_torchattacks.py) · attacks: [fgsm.md](fgsm.md), [pgd.md](pgd.md) · ASR: [metrics.md](../evaluation/metrics.md)

## Goal

**Prove that our attacks are correct, by checking that they give the same result as a well-known library.**

- FGSM and PGD were written by hand. A small bug, such as a wrong sign or a wrong projection, would still produce images that look attacked, but the results would be wrong.
- `torchattacks` is a widely used library that already implements both attacks. If ours and theirs give the same ASR on the same model, the same images and the same ε, ours are correct.
- As the professor advised, the comparison comes **after** the constraint checks: every output, ours and theirs, is first checked to be inside the ε-ball and inside [0, 1].

## Usage

Run it from the root of the repository:

```bash
pip install torchattacks          # once
python -m src.attacks.compare_torchattacks
```

Progress bars show the training of the model and the ε values done so far.

| Option | Default | Meaning |
|---|---|---|
| `--n-train` | `10000` | CIFAKE train images (balanced) used to train the throwaway CNN |
| `--epochs` | `3` | training epochs |
| `--n-attack` | `500` | FAKE test images to attack |
| `--eps` | `1 2 4 8` | budgets, in units of 1/255 |
| `--steps` | `10` | PGD iterations |
| `--asr-tol` | `0.01` | largest accepted difference in ASR for the deterministic comparisons |
| `--seed` | `0` | seed of the subsets, of the training and of the PGD random start |
| `--device` | `cuda` if available | device |
| `--out` | `results/attack_check/compare_torchattacks.csv` | CSV with all the results |

## How it works

1. **Model.** It trains a small throwaway CNN on a balanced subset of CIFAKE, the same kind of model as the first sanity test. The model is used only here.
2. **Images.** It takes `--n-attack` FAKE test images and attacks them towards REAL with both implementations. As in every experiment, the ASR counts only the fake images that the model detected **before** the attack.
3. **Same loss.** Our model returns **one** logit $z$ and the attacks use binary cross-entropy. `torchattacks` wants **one logit per class** and uses cross-entropy. The adapter `TwoLogits` returns $[0, z]$, and then

   $$\mathrm{CE}([0, z], \text{REAL}) = \log(1 + e^{z}) = \mathrm{BCE}(z, \text{REAL})$$

   so both implementations minimise **the same loss** and follow the same gradient.
4. **Checks.** For every ε and every attack, `check_constraints` is run on both outputs, then the ASR and the pixels are compared.

## The three comparisons

| Attack | Settings | What to expect |
|---|---|---|
| `FGSM` | same ε | **identical** ASR; the same pixels, except a handful (see [Check](#check)) |
| `PGD no-start last` | no random start, return the **last** iterate (`keep_best=False`), same α and steps | **identical** ASR; the same pixels, except a few (see [Check](#check)) |
| `PGD random-start` | random start, our default settings | **close** ASR, ours ≥ theirs. The random noise is different, and ours returns the best iterate instead of the last. This row is shown for information only. |

The first two are deterministic, so they decide the result. If their ASR differs by more than `--asr-tol`, the script prints `MISMATCH` and exits with code 1. Otherwise it prints `MATCH` and exits with code 0.

## Output

A table in the terminal and the same rows in the CSV:

| Column | Meaning |
|---|---|
| `asr_ours`, `asr_torchattacks`, `asr_diff` | ASR of the two implementations and their difference |
| `linf_ours_255`, `linf_torchattacks_255` | largest perturbation, in units of 1/255: it must be ≤ ε |
| `pixels_different` | fraction of pixel values that differ between the two outputs: almost 0 for the deterministic rows (see [Check](#check)) |
| `max_pixel_diff_255` | largest pixel difference between the two outputs, in units of 1/255 |
| `verdict` | `MATCH`, `MISMATCH`, or `info` for the random-start row |

## Contents

| Name | What it does |
|---|---|
| `ThrowawayCNN` | 3 convolutional blocks + a linear layer, one logit per image. Only for this check. |
| `TwoLogits` | adapter for `torchattacks`: one logit $z$ → two logits $[0, z]$ |
| `train_throwaway(...)` | trains `ThrowawayCNN` with Adam and binary cross-entropy |
| `p_fake(model, x)` | P(fake) = sigmoid(logit), in batches |
| `compare(...)` | checks the constraints of both outputs and builds one result row |
| `main()` | the whole pipeline, then prints the table and saves the CSV |

## Check

On 2026-12-06 `python -m src.attacks.compare_torchattacks` was run with the default settings: throwaway CNN trained on 10,000 CIFAKE images for 3 epochs, 500 FAKE test images attacked, ε = 1, 2, 4, 8 /255, 10 PGD steps, seed 0. The results are in `results/attack_check/compare_torchattacks.csv`.

| Attack | ε (/255) | ASR ours | ASR torchattacks | Difference | L∞ ours / theirs (/255) | Pixel values different | Verdict |
|---|---|---|---|---|---|---|---|
| FGSM | 1 | 0.0454 | 0.0454 | 0 | 1 / 1 | 0.0002% | MATCH |
| PGD no-start last | 1 | 0.0518 | 0.0518 | 0 | 1 / 1 | 0.027% | MATCH |
| PGD random-start | 1 | 0.0497 | 0.0497 | 0 | 1 / 1 | 1.44% | info |
| FGSM | 2 | 0.0929 | 0.0929 | 0 | 2 / 2 | 0.0002% | MATCH |
| PGD no-start last | 2 | 0.1058 | 0.1058 | 0 | 2 / 2 | 0.063% | MATCH |
| PGD random-start | 2 | 0.1058 | 0.1058 | 0 | 2 / 2 | 0.77% | info |
| FGSM | 4 | 0.2052 | 0.2052 | 0 | 4 / 4 | 0.0002% | MATCH |
| PGD no-start last | 4 | 0.2613 | 0.2613 | 0 | 4 / 4 | 0.106% | MATCH |
| PGD random-start | 4 | 0.2592 | 0.2592 | 0 | 4 / 4 | 0.89% | info |
| FGSM | 8 | 0.4190 | 0.4190 | 0 | 8 / 8 | 0.0002% | MATCH |
| PGD no-start last | 8 | 0.5853 | 0.5853 | 0 | 8 / 8 | 0.248% | MATCH |
| PGD random-start | 8 | 0.5788 | 0.5788 | 0 | 8 / 8 | 0.60% | info |

What this shows:

- **Our FGSM and PGD are correct.** In all the deterministic rows the ASR of our implementation and of `torchattacks` is identical, at every ε. The script ended with exit code 0.
- **The constraints hold for both implementations.** The largest perturbation is exactly ε in every row, and `check_constraints` raised no error on any output. So every image stayed inside the ε-ball and inside [0, 1].
- **The ASR grows with ε**, for both attacks: FGSM from 0.045 to 0.419, PGD from 0.052 to 0.585. PGD is stronger than FGSM at every ε, as expected from an attack with many steps.
- **A few pixel values differ, and this is expected.**
  - For FGSM, 0.0002% of the pixel values differ: about 3 values out of 1.5 million (500 images × 3 × 32 × 32).
  - For PGD without random start, up to 0.25% differ.
  - The two implementations minimise the same loss, but they compute it with different floating-point operations: binary cross-entropy on $z$ for ours, cross-entropy on $[0, z]$ for `torchattacks`. So their gradients differ by tiny rounding errors.
  - Where the gradient of a pixel is almost exactly zero, this rounding can flip its sign. That pixel then moves by +ε in one output and by −ε in the other, which is why the largest difference is exactly 2ε (`max_pixel_diff_255` = 2, 4, 8, 16).
  - In PGD a flip at one step also changes the following steps, so the fraction grows a little with ε. It never changes the decision of the detector: the ASR is identical.
- **Random start.** Here the result was only expected to be close, with ours ≥ theirs. The ASR came out identical at every ε, with 0.6–1.4% of the pixel values different. The rest of the project uses our PGD with random start and best iterate (the default settings).

