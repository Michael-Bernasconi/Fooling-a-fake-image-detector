# `src/common/transforms.py`

Transformations applied to the images **after** the attack, for the robustness tests.

Source: [src/common/transforms.py](../../../src/common/transforms.py)

## Goal

**Check whether the attack still works after what happens to an image in real life.**

- An attacked image is rarely left untouched. It is saved, uploaded to a social network, sent on a messaging app, and almost always **recompressed as JPEG**, sometimes resized.
- The perturbation of FGSM/PGD is tiny and fragile, and these operations can erase it.
- This file applies them to the attacked images, so that we can measure the attack again afterwards: *does the detector still say "real", or does it go back to "fake"?*

In the first test, JPEG at quality 75 lowered the success of PGD from 77% to 33%: the attack is fragile outside the lab.

## Role in the project

In this project **the attack is FGSM / PGD**. These transformations model what can happen to an attacked image afterwards: saving, sharing on social networks, re-encoding.

They usually remove part of the adversarial perturbation, so they **work against the attacker**. They are not attacks: JPEG compression has also been studied as a *defense* against adversarial examples. The question of the project is whether the attack **survives** them.

All the functions take and return float tensors in **[0, 1]**, shape `(N, 3, H, W)` or `(3, H, W)`, on the same device as the input (CPU or GPU).

## Contents

| Function | Parameter | What it does |
|---|---|---|
| `quantize(x)` | | rounds to 8 bits (steps of 1/255), as when an image is saved as PNG. Any part of the perturbation smaller than 1/255 is lost. |
| `jpeg(x, quality)` | quality factor 1–100 (lower = stronger) | JPEG compression **in memory**, without temporary files, with Pillow. Chroma subsampling is Pillow's default (4:2:0), as in most encoders and social networks. |
| `blur(x, sigma)` | σ in pixels | Gaussian blur, kernel size $2\lceil 3\sigma \rceil + 1$ |
| `resize(x, scale)` | 0 < scale ≤ 1 | downscale by `scale`, then back to the original size (bilinear, antialiased) |
| `gaussian_noise(x, std, seed=0)` | std in [0, 1] units, e.g. `2/255` | additive white Gaussian noise, reproducible with `seed` |
| `TRANSFORMS` | | dictionary `name -> function`: `"jpeg"`, `"blur"`, `"resize"`, `"noise"` |
| `apply(x, name, param)` | | `apply(x, "jpeg", 75)` is the same as `jpeg(x, 75)`. Useful to loop over a list of `(name, parameter)`. |

Private helpers: `_as_batch` (single image ↔ batch), `_to_uint8_hwc` and `_from_uint8_hwc` (tensor ↔ `H×W×3` uint8 array for Pillow).

`jpeg()` is adapted from `jpeg()` in `watermark-watchdogs/src/attacks.py` (DDMS labs), extended to colour images and to batches of tensors. The other transformations follow the same idea as the attacks of that lab.

## Example

```python
from src.common import transforms as T

for q in (95, 75, 50):
    x_jpeg = T.jpeg(x_adv, q)          # then measure the ASR again on x_jpeg

for name, p in [("jpeg", 75), ("blur", 1.0), ("resize", 0.5)]:
    x_t = T.apply(x_adv, name, p)
```

## Check

- `jpeg()` gives an output identical, pixel by pixel, to the lab function at quality 95, 75 and 50, on a crop of a RAISE image.
- All the functions work on single images and on batches, on CPU and GPU, and keep the values in [0, 1].
- In the sanity test of the attacks, JPEG at quality 75 lowered the ASR of PGD at ε = 8/255 from 0.77 to 0.33.
