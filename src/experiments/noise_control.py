"""Control experiment: random noise with the same budget as the attacks.

    python -m src.experiments.noise_control        # ~10 min (UnivFD), a few seconds for CNN and ResNet-18

Question: is the ASR of the attacks due to the attack, or would ANY change of size eps
fool the detector? To answer, every value of the image is moved by +eps or -eps at random
(the same size as FGSM, but a random direction instead of the gradient), rounded to 8 bits,
and given to the detector. If this "random attack" fools the detector much less than FGSM
and PGD, the success of the attacks really comes from the gradient.

Same images and rules as run_attacks.py: CNN and ResNet-18 on the CIFAKE test fakes, UnivFD
on the crop fakes it detects; only the fakes the detector recognised before count; seed 0.
It reads the clean scores saved by run_attacks.py, so run that first.

Saved file: results/experiments/noise_control.csv (detector, data, eps_255, fakes_counted, asr).
"""
import argparse
import os

import torch
from tqdm import tqdm

from src.common.transforms import quantize
from src.detectors.eval_crops import load_detector
from src.experiments.run_attacks import (EPS_255, OUT_DIR, SCORE_BATCH, THRESHOLD, as_float, load_data, read_csv,
                                         score, write_csv)

# (detector, dataset) pairs: the same as the white-box runs of run_attacks.py
RUNS = [("small_cnn", "cifake"), ("resnet18", "cifake"), ("univfd", "crops")]


def main():
    # command line options
    p = argparse.ArgumentParser(description="Random noise with the same budget as the attacks")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default=OUT_DIR)
    a = p.parse_args()

    rows = []
    for det, data in RUNS:
        path = os.path.join(a.out_dir, f"clean_{data}_{det}.csv")
        if not os.path.exists(path):
            print(f"skip {det} on {data}: {path} missing (run run_attacks.py first)")
            continue
        D = load_data(data)
        clean = {r["id"]: float(r["p_fake"]) for r in read_csv(path)}  # id -> P(fake) before any change
        # indices of the fakes (label 1) that the detector recognised: the same images counted in the ASR
        counted = torch.tensor([i for i, (pid, lab) in enumerate(zip(D["ids"], D["labels"].tolist()))
                                if lab == 1 and clean[pid] >= THRESHOLD])
        model = load_detector(det, a.device)
        bs = SCORE_BATCH[det]
        for k in EPS_255:
            # a different but fixed seed for every budget: reproducible noise
            g = torch.Generator(device=a.device).manual_seed(a.seed + k)
            fooled = 0  # number of fakes classified REAL after the noise
            for b in tqdm(range(0, len(counted), bs), desc=f"{det} random +-{k}/255", unit="batch"):
                x = as_float(D["images"], counted[b:b + bs], a.device)
                # random sign per value: randint gives 0 or 1, *2 - 1 gives -1 or +1
                sign = torch.randint(0, 2, x.shape, generator=g, device=a.device) * 2 - 1
                # same steps as the attacks: move by +-eps, clip to [0, 1], round to 8 bits
                x_noise = quantize((x + sign * k / 255).clamp(0, 1))
                fooled += int((score(model, x_noise, bs) < THRESHOLD).sum())
            rows.append({"detector": det, "data": data, "eps_255": k, "fakes_counted": len(counted),
                         "asr": round(fooled / len(counted), 4)})
            print(f"{det} on {data}, random +-{k}/255: ASR {rows[-1]['asr']:.3f} ({len(counted)} fakes)")
        # free the GPU memory before loading the next detector
        del model
        torch.cuda.empty_cache()
    if rows:
        out = os.path.join(a.out_dir, "noise_control.csv")
        write_csv(out, rows)
        print(f"saved to {out}")


if __name__ == "__main__":
    main()
