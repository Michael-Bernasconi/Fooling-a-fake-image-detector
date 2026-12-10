# Attacks

Summary of FGSM and PGD, written from scratch, and of the comparison with the torchattacks library. The precise details are in the code comments and in the report.

Contents:

- [FGSM](#srcattacksfgsmpy)
- [PGD](#srcattackspgdpy)
- [Comparison with torchattacks](#srcattackscompare_torchattackspy)

The goal of both attacks is to make a fake image be classified as real, changing it so little that a person cannot see the difference. The colours of each pixel, from 0 to 255 in the file, are divided by 255, so their values go from 0 to 1. The budget ε says how much each colour value can change at most: with ε = 4/255 no colour changes by more than 4 levels out of 255.

---

## `src/attacks/fgsm.py`

FGSM (Goodfellow et al., 2015): the simplest attack.

- It computes the gradient of the loss with respect to the pixels, that is, in which direction to change each pixel so that the detector leans towards REAL.
- It takes one single step: every colour value moves by exactly ε in that direction (the sign of the gradient is used).
- The attack is targeted: the target label is REAL.
- After the step, `check_constraints` checks that no colour value moved by more than ε and that all values are between 0 and 1. If a constraint is violated, the program stops with an error.

```python
x_adv = fgsm(model, fake_images, eps=4/255)
```

Code: [fgsm.py](../../src/attacks/fgsm.py)

---

## `src/attacks/pgd.py`

PGD (Madry et al., 2018): the main attack of the project, stronger than FGSM.

- It starts from a random point close to the original image.
- It takes many small FGSM steps (10, with step α = ε/4), and after each step it computes the best direction again.
- After each step it brings the image back within ±ε of the original and between 0 and 1. So, even with many steps, the change stays as small as with FGSM.
- The constraints are checked after every step, not only at the end.
- For every image it returns the best step (the one with the lowest loss), not necessarily the last one.

```python
x_adv = pgd(model, fake_images, eps=8/255, steps=10, seed=0)
```

Code: [pgd.py](../../src/attacks/pgd.py)

---

## `src/attacks/compare_torchattacks.py`

Checks that the FGSM and PGD of the project are correct, by comparing them with the torchattacks library.

- It trains a small throwaway CNN on CIFAKE and attacks 500 fake images with the two implementations.
- The detectors give one logit, torchattacks wants two. An adapter turns z into [0, z]: the loss is the same, so the two implementations follow the same gradient.
- It first checks the constraints of every output, then compares the ASR.
- It compares three cases. FGSM and PGD without random start (returning the last step) have no randomness, so they must match: at every ε they give exactly the same ASR as torchattacks (`MATCH`). Very few pixels differ, because of tiny rounding errors.
- The third case is PGD as used in the experiments (random start, best step). It is only for information (`info`), because torchattacks returns the last step. The ASR is the same here too.

```bash
python -m src.attacks.compare_torchattacks
```

Code: [compare_torchattacks.py](../../src/attacks/compare_torchattacks.py) · results in `results/attack_check/compare_torchattacks.csv`
