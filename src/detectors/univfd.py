"""UnivFD: Universal Fake Detector (Ojha, Li, Lee, CVPR 2023).

UnivFD is two blocks in a row:

    image in [0, 1] -> [resize to 224] -> CLIP normalisation
                    -> CLIP ViT-L/14 image encoder (frozen, OpenAI weights)  -> 768 features
                    -> Linear(768 -> 1)               (authors' weights)    -> 1 logit

- The CLIP encoder is NOT trained by the UnivFD authors: they use it as it is, to turn
  the image into a vector of 768 features. Its weights come from OpenAI (`clip` package,
  ~900 MB, downloaded once into ~/.cache/clip).
- The linear layer is the ONLY part the authors trained. Its weights are the file
  fc_weights.pth of their repository (768 weights + 1 bias, 4 KB).
- Nothing is trained here: both blocks are loaded and frozen.

Conventions (same as src/attacks and src/common/metrics.py):
- input: float tensor in [0, 1], shape (N, 3, H, W). Resize and normalisation are INSIDE
  the model, so the attacks work directly on the pixels in [0, 1];
- output: one logit per image, shape (N,): logit > 0 (P(fake) > 0.5) means FAKE;
- labels: REAL = 0, FAKE = 1 (same as the authors' code).

The parameters are frozen, but the gradient with respect to the INPUT still flows through
the whole model (CLIP included): this is what FGSM and PGD need.

Typical use:
    model = UnivFD().to("cuda")
    logits = model(x)                 # x: (N, 3, 224, 224) in [0, 1]
    p_fake = torch.sigmoid(logits)

Run as a script for a quick check on the 224x224 crops (N crops per source):
    python -m src.detectors.univfd --per-source 100
"""
import os

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F

FC_WEIGHTS_URL = ("https://github.com/WisconsinAIVision/UniversalFakeDetect/"
                  "raw/main/pretrained_weights/fc_weights.pth")
FC_WEIGHTS_PATH = "data/weights/univfd/fc_weights.pth"
CLIP_NAME = "ViT-L/14"  # the CLIP image encoder used by the UnivFD authors
INPUT_SIZE = 224        # input size of ViT-L/14: a grid of 16x16 patches of 14x14 pixels
FEATURE_DIM = 768       # size of the output vector of the encoder
# Mean and std of the CLIP training images (same values as clip's own preprocessing).
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def download_fc_weights(path=FC_WEIGHTS_PATH, url=FC_WEIGHTS_URL):
    """Download the authors' linear layer (fc_weights.pth) if it is not already on disk."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"downloading {url} -> {path}")
        torch.hub.download_url_to_file(url, path)
    return path


class UnivFD(nn.Module):
    """Frozen CLIP ViT-L/14 image encoder + the authors' linear layer. Input in [0, 1], output 1 logit."""

    def __init__(self, fc_weights=FC_WEIGHTS_PATH):
        super().__init__()
        # Load on CPU: there clip keeps the weights in float32 (on CUDA it would convert
        # them to float16, which gives less precise gradients for the attacks).
        clip_model, _ = clip.load(CLIP_NAME, device="cpu", jit=False)
        # Keep only the image encoder: the text encoder of CLIP is not used by UnivFD.
        self.encoder = clip_model.visual.float()
        # the linear classifier of the authors: 768 features -> 1 logit
        self.fc = nn.Linear(FEATURE_DIM, 1)
        self.fc.load_state_dict(torch.load(download_fc_weights(fc_weights), map_location="cpu"))

        # normalisation constants as buffers: they follow .to(device) but are not trained
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1))
        self.requires_grad_(False)  # nothing is trained
        self.eval()

    def train(self, mode=True):
        # Always stay in eval mode, even if someone calls model.train().
        return super().train(False)

    def preprocess(self, x):
        """[0, 1] image -> CLIP input: resize to 224x224 only if needed, then normalise."""
        if x.shape[-2:] != (INPUT_SIZE, INPUT_SIZE):
            # bicubic, as CLIP's own preprocessing; bicubic can overshoot, hence the clamp
            x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bicubic",
                              align_corners=False, antialias=True).clamp(0, 1)
        return (x - self.mean) / self.std  # per-channel CLIP normalisation

    def features(self, x):
        """768 CLIP features per image, shape (N, 768)."""
        return self.encoder(self.preprocess(x))

    def forward(self, x):
        """Logit of FAKE, shape (N,): > 0 means FAKE."""
        return self.fc(self.features(x)).squeeze(1)  # (N, 1) -> (N,)


if __name__ == "__main__":
    import argparse
    import time

    from tqdm import tqdm

    from src.common.metrics import auc
    from src.datasets_managed.crops import FAKE, REAL, Crops

    parser = argparse.ArgumentParser(description="Quick check of UnivFD on the 224x224 crops")
    parser.add_argument("--per-source", type=int, default=100,
                        help="crops per source (raise + each generator); 0 = all")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    model = UnivFD().to(device)
    print(f"UnivFD loaded on {device} in {time.time() - t0:.1f} s "
          f"({sum(p.numel() for p in model.parameters()) / 1e6:.0f} M parameters, all frozen)")

    # the first n crops of every source (or all of them if n = 0)
    crops = Crops()
    n = args.per_source
    idx = torch.cat([crops.indices(sources=s)[:n] if n else crops.indices(sources=s)
                     for s in crops.sources])
    scores, labels, sources = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for x, y, j in tqdm(crops.loader(indices=idx, batch_size=args.batch_size),
                            desc="UnivFD on the crops", unit="batch"):
            scores.append(torch.sigmoid(model(x.to(device))).cpu())
            labels.append(y)
            sources += [crops.meta[int(k)]["source"] for k in j]  # j = index of each crop in crops.meta
    scores, labels = torch.cat(scores), torch.cat(labels)
    print(f"{len(scores)} crops in {time.time() - t0:.1f} s")

    # table per source: for raise the correct answer is REAL, for a generator it is FAKE
    real = scores[labels == REAL]
    print(f"\n{'source':22s} {'crops':>6s} {'accuracy':>9s} {'mean P(fake)':>13s} {'AUC vs raise':>13s}")
    for s in crops.sources:
        sel = torch.tensor([src == s for src in sources])  # boolean mask of the crops of source s
        sc = scores[sel]
        if s == "raise":
            acc = (sc < 0.5).float().mean().item()
            print(f"{s:22s} {len(sc):6d} {acc:9.3f} {sc.mean():13.3f} {'':>13s}")
        else:
            acc = (sc >= 0.5).float().mean().item()
            print(f"{s:22s} {len(sc):6d} {acc:9.3f} {sc.mean():13.3f} {auc(real, sc):13.3f}")
    fake = scores[labels == FAKE]
    acc_all = ((scores >= 0.5).long() == labels).float().mean().item()
    print(f"{'all':22s} {len(scores):6d} {acc_all:9.3f} {'':>13s} {auc(real, fake):13.3f}")
