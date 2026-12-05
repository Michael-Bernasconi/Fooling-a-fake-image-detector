# `src/attacks/pgd.py`

**PGD** (Projected Gradient Descent, L∞), implemented from scratch.
Reference: Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018 ([arXiv:1706.06083](https://arxiv.org/abs/1706.06083)).

Source: [src/attacks/pgd.py](../../../src/attacks/pgd.py) · uses `target_loss` and `input_gradient` from [fgsm.py](fgsm.md)

## Goal

**The same goal as FGSM (a fake image classified as real, with an invisible change), but with a stronger attack.**

- FGSM takes one big step. PGD takes **many small steps** (10 by default).
- After every step, PGD looks again at what the detector does and recomputes the best direction, so it finds better changes than FGSM.
- After every step, the image is also brought back within ±ε of the original. However many steps PGD takes, the change stays as small as with FGSM.

It is the main attack of the project: when FGSM fails, PGD often succeeds.

## Idea

PGD repeats FGSM many times with a small step α, starting from a random point inside the ε-ball. After every step the image is **projected** back:

1. into the L∞ ball of radius ε around the original image (no pixel may differ from the original by more than ε);
2. into the valid pixel range [0, 1].

$$x_0 = x + \mathcal{U}(-\varepsilon, \varepsilon) \qquad x_{t+1} = \Pi_{B_\varepsilon(x) \cap [0,1]}\big(x_t - \alpha \cdot \mathrm{sign}(\nabla_x L(f(x_t), y_{target}))\big)$$

PGD is stronger than FGSM: one FGSM step follows the gradient at the starting point only, while PGD recomputes the gradient after every step.

The conventions (images in [0, 1], one logit per image, REAL = 0, FAKE = 1) are the same as in [fgsm.md](fgsm.md#conventions).

## Contents

| Name | Signature | What it does |
|---|---|---|
| `project` | `project(x_adv, x, eps) -> tensor` | projection onto $\{z : \|z - x\|_\infty \le \varepsilon\} \cap [0,1]^n$: first `min/max` with `x ± eps`, then `clamp(0, 1)` |
| `pgd` | `pgd(model, x, eps, steps=10, alpha=None, target=REAL, random_start=True, seed=None, keep_best=True, check=True)` | the attack |

### `pgd(...)`

| Argument | Default | Meaning |
|---|---|---|
| `model` | | detector, in `eval()` during the attack; its previous mode is restored at the end |
| `x` | | images to attack, `(N, 3, H, W)` in [0, 1] |
| `eps` | | L∞ budget in [0, 1] units, e.g. `4/255` |
| `steps` | `10` | number of iterations |
| `alpha` | `2.5 * eps / steps` | step size. Madry et al. use this value so that the iterates can cross the whole ball. |
| `target` | `REAL` | label the attacker wants |
| `random_start` | `True` | start from a uniform random point of the ball, as in Madry et al. |
| `seed` | `None` | seed of the random start, for reproducible results |
| `keep_best` | `True` | return, for every image, the iterate with the lowest loss. `False` returns the last iterate, as `torchattacks` does: it is used only to compare the two implementations. |
| `check` | `True` | after the random start and after **every** step, verify the constraints with `check_constraints` (see [fgsm.md](fgsm.md#constraint-check)) |

**Returns**, for every image, the iterate with the **lowest loss towards the target** seen during the attack (not necessarily the last one), or the last iterate if `keep_best=False`. The images are detached, in [0, 1], with $|x_{adv} - x| \le \varepsilon$.

## Constraint check

As the professor advised, the constraints are verified **after every step**, not only at the end:

- after the random start;
- after every one of the `steps` iterations, right after the projection.

At each of these points `check_constraints` (from [fgsm.py](fgsm.md#constraint-check)) checks that $\|x_t - x\|_\infty \le \varepsilon$ and $x_t \in [0, 1]$, and raises a `ValueError` if one is violated. So a bug in the projection is caught at the step where it happens.

## Example

```python
from src.attacks.pgd import pgd

x_adv = pgd(model, fake_images, eps=8/255, steps=10, seed=0)
```

## Check

The attack was checked on the same throwaway CNN as FGSM (500 fake CIFAKE test images):

| ε | ASR FGSM | ASR PGD (10 steps) |
|---|---|---|
| 1/255 | 0.09 | 0.09 |
| 2/255 | 0.19 | 0.20 |
| 4/255 | 0.40 | 0.43 |
| 8/255 | 0.66 | 0.77 |

- The constraint always holds: the maximum perturbation is exactly ε and every pixel stays in [0, 1].
- PGD is at least as strong as FGSM, and clearly stronger at large ε.
- With 50 and 100 steps the ASR at 8/255 stays at 0.78–0.80, so 10 steps are already enough on this model.

The comparison with the `torchattacks` library is done by [compare_torchattacks.py](compare_torchattacks.md).
