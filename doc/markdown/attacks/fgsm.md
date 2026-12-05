# `src/attacks/fgsm.py`

**FGSM** (Fast Gradient Sign Method), implemented from scratch.
Reference: Goodfellow, Shlens, Szegedy, *Explaining and Harnessing Adversarial Examples*, ICLR 2015 ([arXiv:1412.6572](https://arxiv.org/abs/1412.6572)).

Source: [src/attacks/fgsm.py](../../../src/attacks/fgsm.py) · used by [pgd.py](pgd.md)

## Goal

**Make a fake image look real to a detector, by changing it so little that a person cannot see the difference.**

- The detector looks at an image and answers "real" or "fake".
- FGSM computes, for every pixel, in which direction to change it so that the detector leans towards "real". Then it changes every pixel by a tiny amount ε in that direction, all in **one single step**.
- ε is the budget of the attack. With ε = 4/255, no pixel changes by more than 4 levels out of 255, which is practically invisible.

It is the simplest and fastest attack of the project, and the starting point of PGD.

## Idea

The attack takes **one step** of size ε in the direction of the sign of the gradient of the loss with respect to the **input pixels**:

$$x_{adv} = \mathrm{clip}_{[0,1]}\big(x - \varepsilon \cdot \mathrm{sign}(\nabla_x L(f(x), y_{target}))\big)$$

- **L** is the binary cross-entropy between the detector output and the **target** label.
- **The attack is targeted:** a FAKE image must be classified as REAL, so the target is REAL. The minus sign moves x so that the loss towards REAL **decreases**.
- **sign()** moves every pixel by exactly ±ε, so the whole L∞ budget is used: $\|x_{adv} - x\|_\infty \le \varepsilon$.

## Conventions

Shared by the whole project:

- images are float tensors in **[0, 1]**, shape `(N, 3, H, W)`;
- the model takes images in [0, 1], with any normalisation done **inside** the model, and returns **one logit per image**, `(N,)` or `(N, 1)`; logit > 0 means FAKE;
- labels: `REAL = 0`, `FAKE = 1`.

## Contents

| Name | Signature | What it does |
|---|---|---|
| `REAL`, `FAKE` | constants `0`, `1` | class labels |
| `check_constraints` | `check_constraints(x_adv, x, eps, tol=1e-6) -> float` | raises `ValueError` if $\|x_{adv} - x\|_\infty > \varepsilon$ or a pixel is outside [0, 1]; returns the largest perturbation found. Also used by PGD. |
| `target_loss` | `target_loss(model, x, target) -> (N,)` | BCE between `model(x)` and the target label, one value per image (`reduction="none"`) |
| `input_gradient` | `input_gradient(model, x, target) -> (N, 3, H, W)` | gradient of the target loss with respect to the **input** (not the weights). The losses are summed, so every image gets the gradient of its own loss. |
| `fgsm` | `fgsm(model, x, eps, target=REAL, check=True) -> (N, 3, H, W)` | the attack: one signed-gradient step against the gradient, then `clamp(0, 1)`, then `check_constraints` |

### `fgsm(model, x, eps, target=REAL, check=True)`

| Argument | Meaning |
|---|---|
| `model` | detector, put in `eval()` mode during the attack; its previous mode is restored at the end |
| `x` | images to attack, `(N, 3, H, W)` in [0, 1] |
| `eps` | L∞ budget in [0, 1] units, e.g. `4/255` |
| `target` | label the attacker wants, default `REAL` |
| `check` | default `True`: after the step, verify the constraints with `check_constraints` |

**Returns** the attacked images, detached, in [0, 1], with $|x_{adv} - x| \le \varepsilon$ for every pixel.

## Constraint check

As the professor advised, the attack verifies its own output after the step:

- $\|x_{adv} - x\|_\infty \le \varepsilon$: no pixel moved by more than ε;
- $x_{adv} \in [0, 1]$: every pixel is a valid value.

If one of the two is violated, `check_constraints` raises a `ValueError` with the value found, so a wrong attack stops immediately instead of producing wrong results. The tolerance `tol = 1e-6` absorbs float32 rounding: $(x - \varepsilon) - x$ can give $\varepsilon + 10^{-8}$. The check uses an explicit `raise`, not `assert`, so `python -O` cannot disable it.

## Example

```python
from src.attacks.fgsm import fgsm

x_adv = fgsm(model, fake_images, eps=4/255)
```

## Check

The attack was checked on a throwaway CNN trained for 3 epochs on 10,000 CIFAKE images, attacking 500 fake test images:

- the maximum perturbation is exactly ε and every pixel stays in [0, 1];
- the ASR increases with ε: 0.09, 0.19, 0.40 and 0.66 for ε = 1, 2, 4 and 8 /255.

The comparison with the `torchattacks` library is done by [compare_torchattacks.py](compare_torchattacks.md).
