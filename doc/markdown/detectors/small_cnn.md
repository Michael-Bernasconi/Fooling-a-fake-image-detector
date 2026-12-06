# `src/detectors/small_cnn.py`

The **small CNN** detector: a small convolutional network written and trained by us on CIFAKE. Its first layer resizes the input to 32×32, so it also takes the 224×224 crops of Synthbuster + RAISE.

Source: [src/detectors/small_cnn.py](../../../src/detectors/small_cnn.py) · training data: [cifake.md](../data/cifake.md) · other detectors: [univfd.md](univfd.md)

## Goal

**Have a simple detector, fully under our control, to attack and to use as a source for the transfer attacks.**

- It is the first of the three detectors of the project: small CNN, ResNet-18 and UnivFD.
- We write it and train it ourselves on CIFAKE, so we know exactly how it is made and what it has seen.
- Its white-box ASR is measured on **CIFAKE**, where it works well. On the Synthbuster + RAISE crops it is used as a **source** for the transfer attack towards UnivFD. These are the instructions of the professor ([question.md](../project/question.md)).

## How it is made

```
image in [0, 1]   (32×32 from CIFAKE, or 224×224 crop)
   │
   ▼
resize to 32×32               only if the image is not 32×32 already (first layer)
   │
   ▼
block 1: conv 3×3 → BN → ReLU → conv 3×3 → BN → ReLU → max-pool    32 channels, 32×32 → 16×16
block 2: same                                                     64 channels, 16×16 → 8×8
block 3: same                                                    128 channels,  8×8  → 4×4
   │
   ▼
global average pooling        128 numbers per image
   │
   ▼
dropout 0.3 → Linear(128 → 1)
   │
   ▼
1 logit:  > 0 → FAKE,  < 0 → REAL       P(fake) = sigmoid(logit)
```

- conv 3×3: a convolution with a 3×3 filter. It looks for small local patterns, such as edges and textures.
- BN (BatchNorm): rescales the output of each convolution. It makes training faster and more stable.
- ReLU: keeps positive values and sets negative values to zero.
- max-pool: halves the width and the height, keeping the largest value of each 2×2 square.
- global average pooling: averages each of the 128 channels over the 4×4 positions.
- dropout: during training it switches off 30% of the 128 numbers at random, so the network does not rely on a few of them. It does nothing at test time.

The network has 287,585 parameters. It is small on purpose: CIFAKE images are only 32×32, and a small network is fast to train and to attack.

## The resize inside the model

The professor asked for **one input resolution for all detectors**, the 224×224 crop, with the resize **inside** the model. The perturbation is then always computed on the same 224×224 image.

- The network itself works at 32×32, the size of CIFAKE.
- The first layer resizes the input to 32×32. A 224×224 crop becomes 32×32. A CIFAKE image is already 32×32, so nothing happens, and the training is not affected by the resize.
- The resize is bilinear with antialias. Each output pixel is an average of the input pixels it covers, as in a normal image downscaling. Without antialias, the resize would skip most input pixels and create aliasing.
- The resize is differentiable. When an attack works on a 224×224 crop, the gradient goes back through the resize and reaches all the 224×224 pixels.

There is **no normalisation**: the network learns directly on pixels in [0, 1]. BatchNorm after every convolution takes care of the scale of the values.

## Conventions

Same as the rest of the project ([fgsm.md](../attacks/fgsm.md), [metrics.md](../evaluation/metrics.md), [univfd.md](univfd.md)):

- input: float tensor in **[0, 1]**, shape `(N, 3, H, W)`, any H and W;
- output: **one logit per image**, shape `(N,)`. Logit > 0, that is P(fake) > 0.5, means FAKE;
- labels: `REAL = 0`, `FAKE = 1`.

## Training

| Setting | Value | Why |
|---|---|---|
| Data | CIFAKE train split (90,000 images), validation 10,000, test 20,000 ([cifake.md](../data/cifake.md)) | test images are never used for training or for choosing the model |
| Loss | binary cross-entropy on the logit | one output, two classes |
| Optimiser | AdamW, learning rate 1e-3, weight decay 5e-4 | standard choice, works without tuning |
| Learning rate schedule | cosine, from 1e-3 down to 0 over the whole training | large steps at the start, small steps at the end |
| Epochs | 20 | |
| Batch size | 128 | |
| Augmentation | random horizontal flip only | it does not change the generation traces. Crops, colour changes or blur could remove the traces the detector should learn. |
| Model selection | the epoch with the best **validation** accuracy | the test set is used only once, at the end |
| Seed | 0 | same data split and same initial weights at every run |

The training is run once with:

```bash
python -m src.detectors.small_cnn
```

It shows two progress bars: one for the whole training (epochs done, elapsed time, time left, best validation accuracy) and one for the current epoch (batches, loss, speed). It prints one line per epoch, then the test result. It saves:

| File | Contents | Versioned |
|---|---|---|
| `data/weights/small_cnn/small_cnn.pt` | weights of the best epoch, settings, validation and test results | no, `data/` is ignored by git |
| `results/detectors/small_cnn_training.csv` | one row per epoch: train loss, validation loss, accuracy and AUC | yes |

## Contents

| Name | What it does |
|---|---|
| `SmallCNN(dropout=0.3)` | the network described above |
| `SmallCNN.resize(x)` | first layer: resize to 32×32, only if needed |
| `SmallCNN.forward(x)` | `x` in [0, 1] → logit of FAKE, shape `(N,)` |
| `conv_block(c_in, c_out)` | two conv 3×3 + BN + ReLU, then max-pool |
| `load_small_cnn(path, device)` | loads the trained weights. The model is returned in eval mode, with frozen parameters, ready to be evaluated or attacked. |
| `predict(model, loader, device)` | P(fake) and labels of every image of a loader |
| `evaluate(model, loader, device)` | accuracy (threshold 0.5), AUC and loss on a loader |
| `train(...)` | the whole training described above |

## Usage

```python
import torch
from src.detectors.small_cnn import load_small_cnn

model = load_small_cnn(device="cuda")

logits = model(x_cifake)          # x_cifake: (N, 3, 32, 32) in [0, 1]
logits = model(x_crop)            # x_crop:   (N, 3, 224, 224) in [0, 1], resized inside
p_fake = torch.sigmoid(logits)    # scores for src/common/metrics.py
```

The model can be passed directly to the attacks, for example `fgsm(model, x, eps)` or `pgd(model, x, eps, ...)`.

## Check

On 2026-12-06 the network was trained with `python -m src.detectors.small_cnn`, with the default settings of the table above (20 epochs, seed 0). The training took 2.5 minutes on the RTX 4050 Laptop GPU (about 7.6 s per epoch, validation included).

### Training

Validation results after every epoch, from `results/detectors/small_cnn_training.csv`:

| Epoch | Train loss | Val loss | Val accuracy | Val AUC |
|---|---|---|---|---|
| 1 | 0.2239 | 0.2633 | 0.9054 | 0.9809 |
| 2 | 0.1620 | 0.2717 | 0.8947 | 0.9716 |
| 3 | 0.1441 | 0.2629 | 0.8930 | 0.9868 |
| 4 | 0.1296 | 0.1441 | 0.9441 | 0.9892 |
| 5 | 0.1182 | 0.1297 | 0.9489 | 0.9922 |
| 6 | 0.1095 | 0.1283 | 0.9512 | 0.9915 |
| 7 | 0.1029 | 0.1248 | 0.9510 | 0.9930 |
| 8 | 0.0927 | 0.1156 | 0.9562 | 0.9929 |
| 9 | 0.0870 | 0.0988 | 0.9630 | 0.9943 |
| 10 | 0.0786 | 0.1270 | 0.9532 | 0.9914 |
| 11 | 0.0735 | 0.1298 | 0.9536 | 0.9952 |
| 12 | 0.0648 | 0.0873 | 0.9680 | 0.9955 |
| 13 | 0.0583 | 0.0879 | 0.9680 | 0.9956 |
| 14 | 0.0514 | 0.0919 | 0.9672 | 0.9960 |
| 15 | 0.0460 | 0.0820 | 0.9710 | 0.9961 |
| 16 | 0.0417 | 0.0915 | 0.9682 | 0.9958 |
| 17 | 0.0368 | 0.0873 | 0.9700 | 0.9961 |
| 18 | 0.0353 | 0.0835 | 0.9706 | 0.9962 |
| 19 | 0.0333 | 0.0841 | 0.9717 | 0.9962 |
| 20 | 0.0319 | 0.0839 | 0.9710 | 0.9962 |

- The best epoch on validation is **epoch 19** (accuracy 0.9717). Its weights are the ones saved.
- The validation loss jumps up and down in the first 11 epochs, while the learning rate is still large. It settles down in the last epochs, when the cosine schedule makes the learning rate small.
- At the end the train loss (0.032) is lower than the validation loss (0.084): the network fits the training images a little better than new images. The validation accuracy does not drop in the last epochs, so this overfitting is mild.

### Test

The test set (20,000 images, never seen during training) was evaluated once, with the weights of epoch 19:

| Metric | Value |
|---|---|
| Accuracy (threshold 0.5) | 0.9708 |
| Accuracy on REAL (10,000) | 0.9676 |
| Accuracy on FAKE (10,000) | 0.9741 |
| AUC | 0.9962 |
| Loss | 0.0838 |

- The test results are very close to the validation results (0.9708 against 0.9717), so the model selection on validation did not overestimate the network.
- The errors are balanced between the two classes.
- The detector works well on CIFAKE, as required for the white-box attacks.

### Saved model and resize

Checked with `load_small_cnn()` after the training:

1. **The saved weights give the same result.** The reloaded model gives the same test accuracy (0.9708) and AUC (0.9962). It is in eval mode and no parameter requires a gradient.
2. **No resize on CIFAKE.** On 32×32 images the output is identical to the output of the network without the resize layer.
3. **Resize on the crops.** On 8 crops of 224×224 (4 RAISE, 4 GLIDE) the output has shape `(8,)`, and it is equal to the output obtained by resizing the crops to 32×32 outside the model.
4. **The gradient reaches the 224×224 pixels.** The gradient of the output with respect to the crops has shape `(8, 3, 224, 224)`, and it is not zero on any pixel. So an attack on a crop changes all its pixels.

### On the Synthbuster + RAISE crops (domain shift)

Measured on 2026-12-06 with `python -m src.detectors.eval_crops small_cnn` on all the 9,999 crops (details and comparison with the other detectors: [eval_crops.md](eval_crops.md)):

| | CIFAKE test | Synthbuster + RAISE crops |
|---|---|---|
| AUC | 0.996 | 0.689 (mean over the 9 generators) |
| Real images classified REAL | 0.968 | 0.869 |
| Fakes classified FAKE | 0.974 | 0.280 (mean over the 9 generators) |

- Outside CIFAKE the small CNN works poorly: it says REAL to most crops, fakes included.
- It is best on Stable Diffusion 1.3 and 1.4 (AUC 0.79 and 0.81), the generators closest to the fakes of CIFAKE (Stable Diffusion 1.4).
- This is why its white-box ASR is measured on CIFAKE. On the crops it is used only as a source for the transfer attack towards UnivFD.
