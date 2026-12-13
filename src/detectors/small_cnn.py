"""Small CNN detector, written and trained from scratch on CIFAKE (32x32 images).

    image in [0, 1], any size -> [resize to 32x32] -> 3 convolutional blocks -> 1 logit

- The network works at 32x32, the size of the CIFAKE images it is trained on.
- The FIRST layer resizes the input to 32x32 (only if it is not 32x32 already). So the
  same model takes the CIFAKE images (32x32, no resize) and the 224x224 crops of
  Synthbuster + RAISE (resized inside the model). The resize is differentiable, so an
  attack on a 224x224 crop gets the gradient on the 224x224 pixels.
- No normalisation: the network learns directly on pixels in [0, 1] (BatchNorm after
  every convolution takes care of the scale).

Conventions (same as src/attacks and src/common/metrics.py):
- input: float tensor in [0, 1], shape (N, 3, H, W);
- output: one logit per image, shape (N,): logit > 0 (P(fake) > 0.5) means FAKE;
- labels: REAL = 0, FAKE = 1.

Training (binary cross-entropy, AdamW, cosine learning rate, horizontal flip only):
the model with the best validation accuracy is kept, then evaluated ONCE on the test set.

Typical use:
    model = load_small_cnn().to("cuda")          # trained weights
    p_fake = torch.sigmoid(model(x))             # x: (N, 3, 32, 32) or (N, 3, 224, 224) in [0, 1]

Train (from the root of the repository):
    python -m src.detectors.small_cnn [--epochs 20] [--seed 0]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_SIZE = 32  # side of the images the network works on (CIFAKE size)
WEIGHTS_PATH = "data/weights/small_cnn/small_cnn.pt"
HISTORY_PATH = "results/detectors/small_cnn_training.csv"


def conv_block(c_in, c_out):
    """Two 3x3 convolutions (each followed by BatchNorm and ReLU), then halve the size."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Resize to 32x32 -> 3 conv blocks (32, 64, 128 channels) -> global average -> 1 logit."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),    # 32x32 -> 16x16
            conv_block(32, 64),   # 16x16 -> 8x8
            conv_block(64, 128),  # 8x8   -> 4x4
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),  # 128 numbers per image
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def resize(self, x):
        """First layer: bring the image to 32x32, only if needed (e.g. 224x224 crop -> 32x32).

        Bilinear with antialias: every output pixel is an average over the input pixels it
        covers, like a normal image downscaling (no aliasing). Differentiable.
        """
        if x.shape[-2:] != (INPUT_SIZE, INPUT_SIZE):
            x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear",
                              align_corners=False, antialias=True)
        return x

    def forward(self, x):
        """Logit of FAKE, shape (N,): > 0 means FAKE."""
        return self.head(self.features(self.resize(x))).squeeze(1)


def load_small_cnn(path=WEIGHTS_PATH, device="cpu"):
    """Trained SmallCNN in eval mode, parameters frozen (for evaluation and attacks)."""
    ckpt = torch.load(path, map_location=device)
    model = SmallCNN(**ckpt["config"]["model"])  # same architecture settings as in training
    model.load_state_dict(ckpt["state_dict"])
    # frozen weights: the attacks compute the gradient only with respect to the input
    model.requires_grad_(False)
    return model.to(device).eval()


@torch.no_grad()
def predict(model, loader, device):
    """P(fake) and labels of every image of the loader."""
    model.eval()
    scores, labels = [], []
    for x, y, _ in loader:  # the third item (index of the image) is not needed here
        # sigmoid(logit) = P(fake)
        scores.append(torch.sigmoid(model(x.to(device, non_blocking=True))).cpu())
        labels.append(y)
    return torch.cat(scores), torch.cat(labels)


def evaluate(model, loader, device):
    """Accuracy (threshold 0.5), AUC and mean BCE loss on a loader."""
    from src.common.metrics import auc
    from src.datasets_managed.cifake import FAKE, REAL

    p, y = predict(model, loader, device)
    # clamp avoids log(0) = -inf when a probability is exactly 0 or 1
    loss = F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), y.float()).item()
    acc = ((p >= 0.5).long() == y).float().mean().item()  # prediction FAKE (1) when P(fake) >= 0.5
    return {"loss": loss, "acc": acc, "auc": auc(p[y == REAL], p[y == FAKE])}


def train(epochs=20, batch_size=128, lr=1e-3, weight_decay=5e-4, dropout=0.3, seed=0,
          device="cuda", out=WEIGHTS_PATH, history=HISTORY_PATH):
    """Train SmallCNN on CIFAKE, keep the best epoch on validation, test it once, save it."""
    import csv
    import os
    import time

    from tqdm import tqdm

    from src.datasets_managed.cifake import cifake_loaders

    torch.manual_seed(seed)  # same initial weights and same augmentation at every run
    train_loader, val_loader, test_loader, _ = cifake_loaders(batch_size=batch_size, seed=seed)
    model = SmallCNN(dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SmallCNN: {n_params:,} parameters, training on {device}")

    # AdamW: Adam with decoupled weight decay (L2 regularisation of the weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # cosine schedule over all the training steps: the learning rate goes smoothly from lr to 0
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_loader))

    # rows: one line per epoch (history); best: row of the best epoch; best_state: its weights
    rows, best, best_state = [], None, None
    t0 = time.time()
    # Two progress bars: the whole training (epochs done, elapsed, time left) and the current epoch.
    overall = tqdm(range(1, epochs + 1), desc="training", unit="epoch", position=0)
    for epoch in overall:
        model.train()  # training mode: Dropout on, BatchNorm updates its statistics
        total, n = 0.0, 0  # sum of the losses and number of images, for the mean train loss
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", unit="batch", position=1, leave=False)
        for x, y, _ in bar:
            x, y = x.to(device, non_blocking=True), y.float().to(device, non_blocking=True)  # BCE wants float labels
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            opt.zero_grad(set_to_none=True)  # clear the gradients of the previous step
            loss.backward()                  # gradient of the loss with respect to the weights
            opt.step()                       # update the weights
            sched.step()                     # the schedule advances at every batch, not every epoch
            total, n = total + loss.item() * len(y), n + len(y)
            bar.set_postfix(loss=f"{loss.item():.3f}")

        # end of the epoch: measure the model on the validation set
        val = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": round(total / n, 5), "val_loss": round(val["loss"], 5),
               "val_acc": round(val["acc"], 5), "val_auc": round(val["auc"], 5)}
        rows.append(row)
        is_best = best is None or val["acc"] > best["val_acc"]
        if is_best:
            best = row
            # copy of the weights on the CPU: later epochs change the model in place
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        overall.set_postfix(val_acc=f"{val['acc']:.4f}", best=f"{best['val_acc']:.4f}")
        tqdm.write(f"epoch {epoch:2d}  train loss {row['train_loss']:.4f}  val loss {row['val_loss']:.4f}  "
                   f"val acc {row['val_acc']:.4f}  val AUC {row['val_auc']:.4f}{'  <- best' if is_best else ''}")
    overall.close()
    minutes = (time.time() - t0) / 60

    # Test ONCE, with the best epoch on validation.
    model.load_state_dict(best_state)
    test = evaluate(model, test_loader, device)
    print(f"\nbest epoch {best['epoch']} (val acc {best['val_acc']:.4f}); training took {minutes:.1f} min")
    print(f"TEST (20,000 images): accuracy {test['acc']:.4f}  AUC {test['auc']:.4f}  loss {test['loss']:.4f}")

    # checkpoint: the best weights + the settings needed to rebuild the model + the results
    os.makedirs(os.path.dirname(out), exist_ok=True)
    config = {"model": {"dropout": dropout},
              "train": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "weight_decay": weight_decay,
                        "seed": seed, "optimizer": "AdamW", "schedule": "cosine", "augment": "hflip",
                        "val_fraction": 0.1, "selection": "best val accuracy"}}
    torch.save({"state_dict": best_state, "config": config, "best_epoch": best["epoch"],
                "val": best, "test": test, "n_params": n_params}, out)
    print(f"weights saved to {out}")

    # training history (one row per epoch), used for the plots of the report
    os.makedirs(os.path.dirname(history), exist_ok=True)
    with open(history, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"training history saved to {history}")
    return model, test


if __name__ == "__main__":
    import argparse

    # command line options, passed to train()
    p = argparse.ArgumentParser(description="Train the small CNN on CIFAKE")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=WEIGHTS_PATH)
    a = p.parse_args()
    train(a.epochs, a.batch_size, a.lr, a.weight_decay, a.dropout, a.seed, a.device, a.out)
