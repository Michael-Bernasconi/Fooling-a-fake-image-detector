# `src/detectors/resnet18.py`

The **ResNet-18** detector: the ResNet-18 of torchvision, pre-trained on ImageNet, with a new 2-class last layer, fine-tuned by us on CIFAKE. Resize and ImageNet normalisation are inside the model.

Source: [src/detectors/resnet18.py](../../../src/detectors/resnet18.py) · training data: [cifake.md](../data/cifake.md) · other detectors: [small_cnn.md](small_cnn.md), [univfd.md](univfd.md)

## Goal

**Have a second detector, larger and deeper than the small CNN, to attack and to use as a source for the transfer attacks.**

- It is the second of the three detectors of the project: small CNN, ResNet-18 and UnivFD.
- It does not start from zero. It starts from a network that has already learned to recognise objects in 1.2 million ImageNet photos, and we adapt it to the real/fake task.
- Like the small CNN, its white-box ASR is measured on **CIFAKE**. On the Synthbuster + RAISE crops it is used as a **source** for the transfer attack towards UnivFD.

## What the professor asked

From the answer to question 2 in [question.md](../project/question.md):

| Instruction | How it is done |
|---|---|
| start from the ResNet-18 pre-trained on ImageNet | `resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` from torchvision |
| fine-tune on CIFAKE | all the layers are trained on CIFAKE, starting from the ImageNet weights |
| replace the last layer with a 2-class one | the ImageNet layer `Linear(512 → 1000)` becomes `Linear(512 → 2)` |
| upscale the images to at least 64×64 | the first step of the model resizes every input to 64×64 |
| ImageNet normalisation inside the model | the second step of the model; the attacks work on images in [0, 1] |

## How it is made

```
image in [0, 1]   (32×32 from CIFAKE, or 224×224 crop)
   │
   ▼
resize to 64×64                 32×32 is upscaled, 224×224 is downscaled
   │
   ▼
ImageNet normalisation          (x − mean) / std
   │
   ▼
ResNet-18                       17 convolutional layers + 1 linear layer, ImageNet weights
   │                            the last layer is replaced: Linear(512 → 2)
   ▼
two logits  [z_real, z_fake]
   │
   ▼
1 logit = z_fake − z_real       > 0 → FAKE,  < 0 → REAL
```

ResNet-18 is a standard network for image classification (He et al., 2016). It has 18 layers with weights: 17 convolutional layers and 1 final linear layer. Its main idea is the "residual connection": every pair of convolutions adds its input back to its output. This makes deep networks much easier to train.

With the new last layer the network has 11,177,538 parameters, about 39 times more than the small CNN (287,585).

## The resize inside the model

- **CIFAKE images (32×32) are upscaled to 64×64.** The ImageNet weights were learned on objects of a certain size, on 224×224 photos. On a 32×32 image the first layers of ResNet-18 shrink the image so much that almost nothing is left: after the first two steps of the network a 32×32 image is only 8×8. At 64×64 it is 16×16, which leaves the network more room. This is why the professor asked for at least 64×64. Upscaling does not add information: it only gives the pre-trained layers an image of a size they can work with.
- **Synthbuster + RAISE crops (224×224) are downscaled to 64×64**, so the network always sees images of the same size it was fine-tuned on.
- The resize is bilinear with antialias. When it shrinks the image, each output pixel is an average of the input pixels it covers.
- The resize is differentiable, so the gradient of an attack reaches the original pixels, 32×32 or 224×224.

The size is a parameter (`--size`, default 64). A larger size, such as 128 or 224, is closer to the ImageNet images, but every epoch takes longer. It must be at least 64. The value used is saved with the weights, and `load_resnet18()` reads it back.

## Two classes, one logit

The professor asked for a **2-class** last layer. The rest of the project (attacks, metrics, UnivFD, small CNN) uses **one logit** per image. The two do not conflict:

- the last layer gives two logits, `z_real` and `z_fake`;
- the training uses the cross-entropy on these two logits, the standard loss for a 2-class classifier;
- `forward` returns one number, `z = z_fake − z_real`.

This is the same classifier, written in two ways:

- the softmax probability of FAKE is `e^z_fake / (e^z_real + e^z_fake) = sigmoid(z_fake − z_real)`, so `sigmoid(z)` is exactly P(fake);
- the cross-entropy on `[z_real, z_fake]` is exactly the binary cross-entropy on `z`. So the attacks, which use the binary cross-entropy on one logit, follow the same gradient as a 2-class attack.

`logits2(x)` gives the two logits if they are needed.

## Conventions

Same as the rest of the project ([fgsm.md](../attacks/fgsm.md), [metrics.md](../evaluation/metrics.md)):

- input: float tensor in **[0, 1]**, shape `(N, 3, H, W)`, any H and W;
- output: **one logit per image**, shape `(N,)`. Logit > 0, that is P(fake) > 0.5, means FAKE;
- labels: `REAL = 0`, `FAKE = 1`. They are also the indices of the two logits: `[z_real, z_fake]`.

## Training (fine-tuning)

| Setting | Value | Why |
|---|---|---|
| Starting weights | torchvision `ResNet18_Weights.IMAGENET1K_V1`; the new last layer starts at random (seed 0) | instructions of the professor |
| Data | CIFAKE train split (90,000 images), validation 10,000, test 20,000 ([cifake.md](../data/cifake.md)) | same splits as the small CNN; test images are never used for training or for choosing the model |
| Trained layers | all of them | the real/fake traces are low-level details. The ImageNet layers were trained to recognise objects, so they must be adapted too. |
| Loss | cross-entropy on the two logits | standard loss for 2 classes |
| Optimiser | AdamW, weight decay 1e-4 | |
| Learning rate | 1e-4 for the pre-trained layers, 1e-3 for the new last layer | the pre-trained layers are already good: small steps, so they adapt without forgetting what they learned. The new layer starts at random: larger steps. |
| Learning rate schedule | cosine, from the values above down to 0 over the whole training | large steps at the start, small steps at the end |
| Epochs | 10 | a pre-trained network needs fewer epochs than a network trained from zero |
| Batch size | 128 | |
| Augmentation | random horizontal flip only | as for the small CNN: it does not change the generation traces |
| Model selection | the epoch with the best **validation** accuracy | the test set is used only once, at the end |
| Seed | 0 | same data split and same initial weights of the new layer at every run |

The training is run once, from the root of the repository:

```bash
python -m src.detectors.resnet18
```

The first run downloads the ImageNet weights of ResNet-18 (~45 MB) into `~/.cache/torch/hub/checkpoints/`. Then it shows two progress bars, as for the small CNN: one for the whole training (epochs done, elapsed time, time left, best validation accuracy) and one for the current epoch. It prints one line per epoch, then the test result. It saves:

| File | Contents | Versioned |
|---|---|---|
| `data/weights/resnet18/resnet18.pt` | weights of the best epoch, settings (including the input size), validation and test results, training time | no, `data/` is ignored by git |
| `results/detectors/resnet18_training.csv` | one row per epoch: train loss, validation loss, accuracy and AUC | yes |

## Contents

| Name | What it does |
|---|---|
| `ResNet18Detector(size=64, pretrained=True)` | the network described above. `pretrained=False` builds it without downloading the ImageNet weights; it is used when our fine-tuned weights are loaded. |
| `ResNet18Detector.preprocess(x)` | resize to `size × size` only if needed, then ImageNet normalisation |
| `ResNet18Detector.logits2(x)` | the two logits `[z_real, z_fake]`, shape `(N, 2)` |
| `ResNet18Detector.forward(x)` | `x` in [0, 1] → `z_fake − z_real`, shape `(N,)` |
| `ResNet18Detector.param_groups(lr_backbone, lr_head)` | the parameters split in two groups, with two learning rates |
| `load_resnet18(path, device)` | loads the fine-tuned weights. The model is returned in eval mode, with frozen parameters, ready to be evaluated or attacked. |
| `train(...)` | the whole fine-tuning described above. The evaluation (accuracy, AUC, loss) uses `evaluate` from [small_cnn.py](small_cnn.md), so the two detectors are measured in the same way. |

## Usage

```python
import torch
from src.detectors.resnet18 import load_resnet18

model = load_resnet18(device="cuda")

logits = model(x_cifake)          # x_cifake: (N, 3, 32, 32) in [0, 1], upscaled inside to 64×64
logits = model(x_crop)            # x_crop:   (N, 3, 224, 224) in [0, 1], downscaled inside to 64×64
p_fake = torch.sigmoid(logits)    # scores for src/common/metrics.py
```

The model can be passed directly to the attacks, for example `fgsm(model, x, eps)` or `pgd(model, x, eps, ...)`.

## Check

On 2026-12-06 the network was fine-tuned with `python -m src.detectors.resnet18`, with the default settings of the table above (input 64×64, 10 epochs, seed 0). The training took 4.8 minutes on the RTX 4050 Laptop GPU (about 29 s per epoch, validation included).

### Training

Validation results after every epoch, from `results/detectors/resnet18_training.csv`:

| Epoch | Train loss | Val loss | Val accuracy | Val AUC |
|---|---|---|---|---|
| 1 | 0.1180 | 0.0712 | 0.9738 | 0.9968 |
| 2 | 0.0525 | 0.0646 | 0.9766 | 0.9973 |
| 3 | 0.0340 | 0.0532 | 0.9827 | 0.9983 |
| 4 | 0.0228 | 0.0659 | 0.9795 | 0.9981 |
| 5 | 0.0176 | 0.0618 | 0.9801 | 0.9983 |
| 6 | 0.0090 | 0.0600 | 0.9837 | 0.9986 |
| 7 | 0.0046 | 0.0803 | 0.9803 | 0.9985 |
| 8 | 0.0032 | 0.0683 | 0.9836 | 0.9987 |
| 9 | 0.0016 | 0.0700 | 0.9841 | 0.9987 |
| 10 | 0.0012 | 0.0711 | 0.9837 | 0.9986 |

- The best epoch on validation is **epoch 9** (accuracy 0.9841). Its weights are the ones saved.
- Thanks to the ImageNet weights, the network is already good after one epoch: validation accuracy 0.974, higher than the best epoch of the small CNN (0.972).
- From epoch 3 the network **overfits**. The train loss goes almost to zero (0.0012): the network has learned the training images by heart. The validation loss is lowest at epoch 3 (0.053) and then grows again (0.07), because on the few images it gets wrong the network is more and more sure of the wrong answer. The validation accuracy and AUC, instead, keep growing a little until epoch 9.
- The model is chosen on validation accuracy, so this overfitting does not hurt the decisions of the detector. It is a known effect of fine-tuning a network with 11 million parameters on 90,000 small images.

### Test

The test set (20,000 images, never seen during training) was evaluated once, with the weights of epoch 9:

| Metric | ResNet-18 | Small CNN |
|---|---|---|
| Accuracy (threshold 0.5) | 0.9852 | 0.9708 |
| Accuracy on REAL (10,000) | 0.9854 | 0.9676 |
| Accuracy on FAKE (10,000) | 0.9850 | 0.9741 |
| AUC | 0.9989 | 0.9962 |
| Loss | 0.0607 | 0.0838 |

- The test results are very close to the validation results (0.9852 against 0.9841).
- The errors are balanced between the two classes.
- The ResNet-18 makes about half the errors of the small CNN (1.5% against 2.9%).
- The detector works well on CIFAKE, as required for the white-box attacks.

### Saved model, output and resize

Checked with `load_resnet18()` after the training:

1. **The saved weights give the same result.** The reloaded model gives the same test accuracy (0.9852) and AUC (0.9989). It is in eval mode, no parameter requires a gradient, and the input size read from the file is 64.
2. **Two classes, one logit.** On 64 CIFAKE test images, `forward` is equal to `z_fake − z_real`, and `sigmoid(forward)` is equal to the softmax probability of FAKE.
3. **Resize on CIFAKE.** On 32×32 images the output is equal to the output obtained by upscaling the images to 64×64 outside the model.
4. **Resize on the crops.** On 8 crops of 224×224 (4 RAISE, 4 GLIDE) the output has shape `(8,)`, and it is equal to the output obtained by downscaling the crops to 64×64 outside the model.
5. **The gradient reaches all the input pixels.** The gradient of the output has shape `(8, 3, 32, 32)` on CIFAKE images and `(8, 3, 224, 224)` on the crops, and it is not zero on any pixel.

### On the Synthbuster + RAISE crops (domain shift)

Measured on 2026-12-06 with `python -m src.detectors.eval_crops resnet18` on all the 9,999 crops (details and comparison with the other detectors: [eval_crops.md](eval_crops.md)):

| | CIFAKE test | Synthbuster + RAISE crops |
|---|---|---|
| AUC | 0.999 | 0.673 (mean over the 9 generators) |
| Real images classified REAL | 0.985 | 0.210 |
| Fakes classified FAKE | 0.985 | 0.966 (mean over the 9 generators) |

- Outside CIFAKE the ResNet-18 works poorly: it says FAKE to most crops, real photos included. Its accuracy on all the crops (0.890) looks high only because there are 9 fakes for every real crop. Its balanced accuracy is 0.588.
- It fails in the opposite direction from the small CNN, which says REAL to most crops.
- Like the small CNN, it is best on Stable Diffusion 1.3 and 1.4 (AUC 0.75), the generators closest to the fakes of CIFAKE.
- This is why its white-box ASR is measured on CIFAKE. On the crops it is used only as a source for the transfer attack towards UnivFD.
