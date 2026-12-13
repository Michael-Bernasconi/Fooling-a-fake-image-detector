"""Compare the FGSM and PGD of this project (written from scratch) with the torchattacks library.

Same model, same images, same eps: the two implementations must give the same ASR.

1. Train a throwaway CNN on a CIFAKE subset (the same kind of model as the sanity test).
2. Take FAKE test images and attack them towards REAL with both implementations.
3. For every eps, and for every attack, check the constraints (eps-ball and [0, 1]) of
   BOTH outputs, then compare ASR and pixels.

Three comparisons per eps:
- FGSM                                   -> deterministic: must match (same pixels);
- PGD without random start, last iterate -> deterministic: must match (same pixels);
- PGD with random start                  -> same seed, so the same random start; this project's
  version returns the best iterate (torchattacks the last one): ASR close, project >= torchattacks.

The project model returns ONE logit (logit > 0 = FAKE) and uses binary cross-entropy.
torchattacks wants one logit PER CLASS and uses cross-entropy. The wrapper TwoLogits
returns [0, z]: then CE([0, z], REAL) = log(1 + e^z) = BCE(z, REAL), the SAME loss,
so the two attacks follow the same gradient.

Usage (from the root of the repository):
    python -m src.attacks.compare_torchattacks [--n-attack 500] [--eps 1 2 4 8] [--steps 10]

Exit code 0 if the deterministic comparisons match, 1 otherwise.
"""
import argparse
import csv
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.attacks.fgsm import FAKE, REAL, check_constraints, fgsm
from src.attacks.pgd import pgd
from src.common.metrics import attack_success_rate
from src.datasets_managed.cifake import load_split, stratified_split

try:
    import torchattacks
except ImportError:
    sys.exit("torchattacks is missing: pip install torchattacks")


class ThrowawayCNN(nn.Module):
    """Small CNN for 32x32 images, one logit per image (logit > 0 = FAKE). Only for this check."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16x16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        # (N, 128, 1, 1) -> (N, 128) -> (N, 1) -> (N,)
        return self.head(self.features(x).flatten(1)).squeeze(1)


class TwoLogits(nn.Module):
    """Adapter for torchattacks: one logit z -> two logits [0, z] (REAL, FAKE)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        z = self.model(x).reshape(-1, 1)  # (N, 1)
        # logit of REAL fixed to 0, logit of FAKE = z: softmax([0, z])[1] = sigmoid(z)
        return torch.cat([torch.zeros_like(z), z], dim=1)


def train_throwaway(images, labels, epochs, batch_size, device, seed):
    """Train ThrowawayCNN on uint8 images (N, 3, 32, 32) with binary cross-entropy."""
    torch.manual_seed(seed)
    model = ThrowawayCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n = len(labels)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)  # new random order of the images at every epoch
        bar = tqdm(range(0, n, batch_size), desc=f"train epoch {epoch}/{epochs}", unit="batch", leave=False)
        for i in bar:
            idx = perm[i:i + batch_size]
            x = images[idx].float().div(255).to(device)  # uint8 -> float in [0, 1]
            y = labels[idx].float().to(device)            # BCE wants float targets
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            bar.set_postfix(loss=f"{loss.item():.3f}")
    return model.eval()


@torch.no_grad()
def p_fake(model, x, batch_size=500):
    """P(fake) = sigmoid(logit) for every image."""
    # in sub-batches, to keep the GPU memory bounded
    return torch.cat([torch.sigmoid(model(x[i:i + batch_size])) for i in range(0, len(x), batch_size)]).cpu()


def compare(name, model, x, proj, ta_adv, eps, clean_scores):
    """Check the constraints of both outputs and compare them. Returns one result row."""
    linf_proj = check_constraints(proj, x, eps)      # raises if violated
    linf_ta = check_constraints(ta_adv, x, eps)  # torchattacks must respect them too
    asr_project = attack_success_rate(p_fake(model, proj), clean_scores)
    asr_ta = attack_success_rate(p_fake(model, ta_adv), clean_scores)
    diff = (proj - ta_adv).abs()  # pixel-by-pixel difference of the two attacked images
    # all the values in units of 1/255 where it makes them easier to read
    return {
        "attack": name,
        "eps_255": round(eps * 255, 4),
        "asr_project": round(asr_project, 4),
        "asr_torchattacks": round(asr_ta, 4),
        "asr_diff": round(asr_project - asr_ta, 4),
        "linf_project_255": round(linf_proj * 255, 4),
        "linf_torchattacks_255": round(linf_ta * 255, 4),
        "pixels_different": round((diff > 1e-6).float().mean().item(), 6),
        "max_pixel_diff_255": round(diff.max().item() * 255, 4),
    }


def main():
    # command line options (the module docstring is the help text)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-train", type=int, default=10000, help="CIFAKE train images for the throwaway CNN")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--n-attack", type=int, default=500, help="FAKE test images to attack")
    p.add_argument("--eps", type=float, nargs="+", default=[1, 2, 4, 8], help="budgets, in units of 1/255")
    p.add_argument("--steps", type=int, default=10, help="PGD iterations")
    p.add_argument("--asr-tol", type=float, default=0.01,
                   help="max |ASR project - ASR torchattacks| for the deterministic comparisons")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="results/attack_check/compare_torchattacks.csv")
    a = p.parse_args()
    dev = torch.device(a.device)

    # 1. data and throwaway model
    tr_img, tr_lab, _ = load_split("train")
    _, sub = stratified_split(tr_lab, a.n_train / len(tr_lab), seed=a.seed)  # balanced subset
    model = train_throwaway(tr_img[sub], tr_lab[sub], a.epochs, 128, dev, a.seed)

    te_img, te_lab, _ = load_split("test")
    g = torch.Generator().manual_seed(a.seed)
    # n_attack random FAKE test images (the images that are attacked)
    fake_idx = (te_lab == FAKE).nonzero(as_tuple=True)[0]
    fake_idx = fake_idx[torch.randperm(len(fake_idx), generator=g)[:a.n_attack]]
    # n_attack REAL test images, only to report the accuracy of the throwaway model
    real_idx = (te_lab == REAL).nonzero(as_tuple=True)[0][:a.n_attack]
    x = te_img[fake_idx].float().div(255).to(dev)
    clean = p_fake(model, x)  # P(fake) before the attack: the ASR counts only the detected fakes
    acc_real = (p_fake(model, te_img[real_idx].float().div(255).to(dev)) < 0.5).float().mean().item()
    print(f"throwaway CNN: accuracy on {len(fake_idx)} FAKE = {(clean >= 0.5).float().mean():.3f}, "
          f"on {len(real_idx)} REAL = {acc_real:.3f}")
    print(f"ASR counted on the {int((clean >= 0.5).sum())} FAKE images detected before the attack\n")

    # 2. torchattacks needs two logits and target labels
    wrapped = TwoLogits(model).eval()
    target = torch.full((len(x),), REAL, dtype=torch.long, device=dev)  # targeted attack: every image -> REAL

    rows = []
    for e in tqdm(a.eps, desc="eps", unit="eps"):
        eps = e / 255
        alpha = 2.5 * eps / a.steps  # project default, given explicitly to torchattacks

        # (a) FGSM: no randomness, the two outputs must be identical
        ta = torchattacks.FGSM(wrapped, eps=eps)
        ta.set_mode_targeted_by_label(quiet=True)  # the labels passed to ta(x, labels) are the targets
        rows.append(compare("FGSM", model, x, fgsm(model, x, eps), ta(x, target), eps, clean))

        # (b) PGD without random start and returning the last iterate: deterministic, must match
        ta = torchattacks.PGD(wrapped, eps=eps, alpha=alpha, steps=a.steps, random_start=False)
        ta.set_mode_targeted_by_label(quiet=True)
        proj = pgd(model, x, eps, steps=a.steps, alpha=alpha, random_start=False, keep_best=False)
        rows.append(compare("PGD no-start last", model, x, proj, ta(x, target), eps, clean))

        # (c) PGD as used in the experiments (random start, best iterate): only for information
        ta = torchattacks.PGD(wrapped, eps=eps, alpha=alpha, steps=a.steps, random_start=True)
        ta.set_mode_targeted_by_label(quiet=True)
        torch.manual_seed(a.seed)  # torchattacks draws its random start from the global RNG
        proj = pgd(model, x, eps, steps=a.steps, alpha=alpha, random_start=True, seed=a.seed)
        rows.append(compare("PGD random-start", model, x, proj, ta(x, target), eps, clean))

    # 3. report
    hdr = f"{'attack':20s} {'eps':>5s} {'ASR proj':>9s} {'ASR TA':>8s} {'diff':>7s} {'Linf':>5s} {'px diff':>8s}  verdict"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    ok = True
    for r in rows:
        # the random-start comparison is not a pass/fail test (best vs last iterate)
        if r["attack"] == "PGD random-start":
            verdict = "info (best vs last iterate)"
        elif abs(r["asr_diff"]) <= a.asr_tol:
            verdict = "MATCH"
        else:
            verdict, ok = "MISMATCH", False
        r["verdict"] = verdict
        print(f"{r['attack']:20s} {r['eps_255']:5g} {r['asr_project']:9.3f} {r['asr_torchattacks']:8.3f} "
              f"{r['asr_diff']:+7.3f} {r['linf_project_255']:5.2f} {r['pixels_different']:8.4f}  {verdict}")

    # save the table as CSV (one row per attack and eps)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nConstraints (eps-ball and [0, 1]) respected by every output. Results saved to {a.out}")
    if not ok:
        print("Deterministic comparisons do NOT match: check the implementation.", file=sys.stderr)
        sys.exit(1)
    print("FGSM and PGD match torchattacks.")


if __name__ == "__main__":
    main()
