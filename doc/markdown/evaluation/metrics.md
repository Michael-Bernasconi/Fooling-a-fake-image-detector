# `src/common/metrics.py`

Evaluation metrics: **PSNR**, **WPSNR**, **attack success rate (ASR)**, **AUC / ROC**.

Source: [src/common/metrics.py](../../../src/common/metrics.py)

## Goal

**Turn the results of the attacks into the numbers of the report.**

After an attack we need to answer three questions, and this file has one metric for each:

| Question | Metric |
|---|---|
| Did the attack work? How many fake images are now classified as real? | **ASR** (attack success rate): 0.77 = 77% of the fakes fooled the detector |
| Can the detector still tell real and fake images apart? | **AUC**: 1.0 = always, 0.5 = like flipping a coin |
| Can a person see that the image was changed? | **PSNR** and **WPSNR**, in dB: the higher, the less visible (above ~40 dB it is practically invisible) |

WPSNR is the PSNR weighted the way the human eye sees, from the DDMS watermarking lab.

## Conventions

Shared by the whole project:

- images are float tensors in **[0, 1]**, shape `(N, 3, H, W)` or `(3, H, W)`;
- labels: `REAL = 0`, `FAKE = 1`;
- a detector **score** is P(fake), the sigmoid of the logit. An image is classified as FAKE when `score >= threshold`, with a default threshold of 0.5.

## Contents

### Image quality: how visible the perturbation is

| Function | Returns | Notes |
|---|---|---|
| `psnr(x, y, data_range=1.0)` | tensor `(N,)`, dB | $10 \log_{10}(1 / \mathrm{MSE})$ per image; identical images give `+inf` |
| `wpsnr(x, y)` | tensor `(N,)`, dB | PSNR weighted by the Contrast Sensitivity Function (CSF) of the human eye; identical images give `+inf` |

**WPSNR** is adapted from `watermark-watchdogs/src/wpsnr.py` (DDMS labs, translation of `WPSNR.m`), with two changes:

1. **Colour images are compared on their luminance**, $Y = 0.299R + 0.587G + 0.114B$ (ITU-R BT.601), because the CSF filter is defined for a single channel.
2. **The convolution with the 41×41 CSF filter uses FFTs**: circular padding plus a *valid* FFT convolution, which equals `convolve2d(mode='same', boundary='wrap')`. The result is identical to the lab version (difference 0 on 512×512 and 300×450 images) and about 25× faster (0.05 s instead of 1.2 s on 512×512).

Private helpers: `_csffun`, `_csf_filter` (cached), `_luminance`, `_wpsnr_2d`.

### Attack success rate

| Function | Returns |
|---|---|
| `attack_success_rate(adv_scores, clean_scores=None, threshold=0.5)` | `float` in [0, 1]: fraction of attacked FAKE images classified as REAL (`score < threshold`) |

- If `clean_scores` is given, **only the images the detector got right before the attack** are counted (`clean_score >= threshold`). An image that was already misclassified is not a success of the attack.
- Returns `nan` if no image is counted.

### AUC and ROC: how well the detector still separates real and fake

| Function | Returns |
|---|---|
| `auc(real_scores, fake_scores)` | ROC AUC with FAKE as the positive class (`sklearn.metrics.roc_auc_score`) |
| `roc(real_scores, fake_scores)` | `(fpr, tpr, thresholds)` for plotting the ROC curve |
| `threshold_for_fpr(real_scores, fpr_target)` | smallest threshold with false-positive rate on REAL images ≤ `fpr_target` |

How to read the AUC: **1.0** means real and fake are perfectly separated, **0.5** is chance level, and **< 0.5** means the attacked fakes look "more real" than the real images.
`threshold_for_fpr` is adapted from `tau_for_fpr()` in `watermark-watchdogs/src/ROC.py`. It is an alternative to the fixed 0.5 threshold.

## Example

```python
import torch
from src.common import metrics as M

score = lambda x: torch.sigmoid(model(x).reshape(-1))

psnr_db  = M.psnr(fakes, fakes_adv).mean()
wpsnr_db = M.wpsnr(fakes, fakes_adv).mean()
asr      = M.attack_success_rate(score(fakes_adv), clean_scores=score(fakes))
auc      = M.auc(score(reals), score(fakes_adv))
```

## Check

- `psnr` with a uniform error of 1/255 gives 48.13 dB, the expected value.
- `wpsnr` gives exactly the same values as the lab implementation.
- `attack_success_rate` and `auc` match hand-computed examples.
