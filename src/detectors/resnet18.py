"""ResNet-18 detector: ImageNet pre-trained weights, fine-tuned on CIFAKE in this project.

    image in [0, 1], any size -> [resize to 64x64] -> ImageNet normalisation
                              -> ResNet-18 (ImageNet weights, fine-tuned) -> Linear(512 -> 2)
                              -> 1 logit = z_fake - z_real

Instructions of the professor (doc/markdown/question.md):
- start from the ResNet-18 pre-trained on ImageNet and fine-tune it on CIFAKE;
- replace the last layer with a 2-class one;
- upscale the images to at least 64x64;
- put the ImageNet normalisation inside the model, so the attacks work on images in [0, 1].

Inside the model:
1. resize to SIZE x SIZE (default 64), only if needed. CIFAKE 32x32 images are upscaled,
   the 224x224 crops of Synthbuster + RAISE are downscaled. Bilinear, differentiable:
   the gradient of an attack reaches the original pixels;
2. ImageNet normalisation (x - mean) / std;
3. ResNet-18, whose last layer gives two logits [z_real, z_fake].

Output: the project uses ONE logit per image (src/attacks, src/common/metrics.py). The model
returns z = z_fake - z_real. This is the same classifier: sigmoid(z_fake - z_real) is exactly
the softmax probability of FAKE, and the cross-entropy on [z_real, z_fake] is exactly the
binary cross-entropy on z. logits2(x) gives the two logits if needed.

Conventions: input float in [0, 1], shape (N, 3, H, W); output (N,), > 0 means FAKE;
labels REAL = 0, FAKE = 1.

Training (cross-entropy on the two logits, AdamW with a smaller learning rate for the
pre-trained layers, cosine schedule, horizontal flip only): the epoch with the best
validation accuracy is kept, then evaluated ONCE on the test set.

Typical use:
    model = load_resnet18().to("cuda")
    p_fake = torch.sigmoid(model(x))      # x: (N, 3, 32, 32) or (N, 3, 224, 224) in [0, 1]

Train (from the root of the repository):
    python -m src.detectors.resnet18 [--epochs 10] [--size 64] [--seed 0]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

DEFAULT_SIZE = 64  # side of the image given to the ResNet (the professor asked for at least 64)
WEIGHTS_PATH = "data/weights/resnet18/resnet18.pt"
HISTORY_PATH = "results/detectors/resnet18_training.csv"
# Mean and std of the ImageNet training images (the ResNet-18 weights expect this normalisation).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResNet18Detector(nn.Module):
    """Resize -> ImageNet normalisation -> ResNet-18 with a 2-class last layer -> 1 logit."""

    def __init__(self, size=DEFAULT_SIZE, pretrained=True):
        super().__init__()
        if size < 64:
            raise ValueError(f"size must be at least 64 (instructions of the professor), got {size}")
        self.size = size
        # pretrained=False is used only when loading the fine-tuned weights of this project (no download).
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, 2)  # 512 -> [z_real, z_fake]
        # buffers: saved with the model and moved with .to(device), but not trained;
        # shape (1, 3, 1, 1) so they broadcast over the batch and the pixels
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def preprocess(self, x):
        """[0, 1] image -> ResNet input: resize to size x size only if needed, then normalise."""
        if x.shape[-2:] != (self.size, self.size):
            # bilinear; antialias matters when downscaling (224 -> 64), it has no effect when upscaling
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear",
                              align_corners=False, antialias=True)
        return (x - self.mean) / self.std  # per-channel ImageNet normalisation

    def logits2(self, x):
        """The two logits [z_real, z_fake], shape (N, 2)."""
        return self.net(self.preprocess(x))

    def forward(self, x):
        """Logit of FAKE, shape (N,): z_fake - z_real, > 0 means FAKE."""
        z = self.logits2(x)
        # column 0 = REAL, column 1 = FAKE
        return z[:, 1] - z[:, 0]

    def param_groups(self, lr_backbone, lr_head):
        """Pre-trained layers with a small learning rate, the new last layer with a larger one."""
        head = list(self.net.fc.parameters())  # weight and bias of the new last layer
        # every other parameter belongs to the pre-trained backbone (compared by identity)
        head_ids = {id(p) for p in head}
        backbone = [p for p in self.net.parameters() if id(p) not in head_ids]
        return [{"params": backbone, "lr": lr_backbone}, {"params": head, "lr": lr_head}]


def load_resnet18(path=WEIGHTS_PATH, device="cpu"):
    """Fine-tuned ResNet18Detector in eval mode, parameters frozen (for evaluation and attacks)."""
    ckpt = torch.load(path, map_location=device)
    # pretrained=False: the ImageNet weights are not needed, they are overwritten by the fine-tuned ones
    model = ResNet18Detector(size=ckpt["config"]["model"]["size"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    # frozen weights: the attacks compute the gradient only with respect to the input
    model.requires_grad_(False)
    return model.to(device).eval()


def train(epochs=10, size=DEFAULT_SIZE, batch_size=128, lr_backbone=1e-4, lr_head=1e-3,
          weight_decay=1e-4, seed=0, device="cuda", out=WEIGHTS_PATH, history=HISTORY_PATH):
    """Fine-tune ResNet18Detector on CIFAKE, keep the best epoch on validation, test it once, save it."""
    import csv
    import os
    import time

    from tqdm import tqdm

    from src.datasets_managed.cifake import cifake_loaders
    from src.detectors.small_cnn import evaluate  # same evaluation as the small CNN

    torch.manual_seed(seed)  # same data split and same initial weights of the new last layer
    train_loader, val_loader, test_loader, _ = cifake_loaders(batch_size=batch_size, seed=seed)
    model = ResNet18Detector(size=size, pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ResNet-18: {n_params:,} parameters, input resized to {size}x{size}, training on {device}")

    # AdamW: Adam with decoupled weight decay (L2 regularisation of the weights)
    opt = torch.optim.AdamW(model.param_groups(lr_backbone, lr_head), weight_decay=weight_decay)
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
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = F.cross_entropy(model.logits2(x), y)  # 2 classes: REAL = 0, FAKE = 1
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
    config = {"model": {"size": size},
              "train": {"epochs": epochs, "batch_size": batch_size, "lr_backbone": lr_backbone,
                        "lr_head": lr_head, "weight_decay": weight_decay, "seed": seed,
                        "optimizer": "AdamW", "schedule": "cosine", "augment": "hflip",
                        "val_fraction": 0.1, "selection": "best val accuracy",
                        "init": "torchvision ResNet18_Weights.IMAGENET1K_V1"}}
    torch.save({"state_dict": best_state, "config": config, "best_epoch": best["epoch"],
                "val": best, "test": test, "n_params": n_params, "minutes": minutes}, out)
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
    p = argparse.ArgumentParser(description="Fine-tune the ImageNet ResNet-18 on CIFAKE")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--size", type=int, default=DEFAULT_SIZE, help="input size inside the model (>= 64)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr-backbone", type=float, default=1e-4, help="learning rate of the pre-trained layers")
    p.add_argument("--lr-head", type=float, default=1e-3, help="learning rate of the new last layer")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=WEIGHTS_PATH)
    a = p.parse_args()
    train(a.epochs, a.size, a.batch_size, a.lr_backbone, a.lr_head, a.weight_decay, a.seed, a.device, a.out)
