# `src/experiments/noise_control.py`

A **control experiment**: random noise with the same size as the attacks.

Source: [src/experiments/noise_control.py](../../../src/experiments/noise_control.py) · attacks: [run_attacks.md](run_attacks.md) · summary: [summarize.md](summarize.md)

## Goal

**Check that the success of the attacks comes from the gradient, and not from the size of the change.**

FGSM moves every value of the image by +ε or −ε. The sign is chosen with the gradient. Here the sign is chosen at random. The size of the change is the same, and only the direction is different. If random noise fools the detector much less than FGSM and PGD, the attacks really work because of the gradient.

The control is also the reference for the transfer: a transfer attack that fools the target less than random noise does not transfer at all.

## Usage

```bash
python -m src.experiments.noise_control
```

Run it after `run_attacks.py`, because it reads the clean scores saved there. Time: a few seconds for the CNN and ResNet-18, about 10 minutes for UnivFD.

| Option | Default | Meaning |
|---|---|---|
| `--seed` | `0` | seed of the random signs (ε = k/255 uses seed + k) |
| `--device` | `cuda` if available | device |
| `--out-dir` | `results/experiments` | folder with the results of `run_attacks.py` |

## How it works

For each detector, on the same images as the white-box runs (CNN and ResNet-18 on the CIFAKE test fakes, UnivFD on the crop fakes):

1. Keep only the fakes the detector recognised before the attack (P(fake) ≥ 0.5), as for the ASR.
2. For each ε = 1, 2, 4, 8 /255, add +ε or −ε at random to every value, clip to [0, 1] and round to 8 bits.
3. Give the noisy image to the detector. The ASR is the fraction of fakes now taken for real.

## Output

`results/experiments/noise_control.csv`, one row per detector and ε: `detector`, `data`, `eps_255`, `fakes_counted`, `asr`.

[summarize.py](summarize.md) reads this file if it exists. It adds a grey dotted line to `plots/eps_asr` and a "random noise" row to the ASR table of `results.md`.
