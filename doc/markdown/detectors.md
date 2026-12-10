# Detectors

Summary of the three detectors and of their evaluation on clean images (before any attack). The precise details are in the code comments and in the report.

Contents:

- [Small CNN](#srcdetectorssmall_cnnpy)
- [ResNet-18](#srcdetectorsresnet18py)
- [UnivFD](#srcdetectorsunivfdpy)
- [Evaluation on the crops](#srcdetectorseval_cropspy)

All three follow the same rules, so the same attack code works on all of them:

- the input is an image of any size, with values from 0 to 1 (the colours, from 0 to 255 in the file, divided by 255);
- resizing and normalisation are inside the model, so the attack changes the pixels directly;
- the output is one number (logit) per image: greater than 0 means FAKE. P(fake) = sigmoid(logit).

| Detector | Parameters | Training | Test on CIFAKE | Mean AUC on the crops |
|---|---|---|---|---|
| Small CNN | 0.29 M | from scratch, on CIFAKE | accuracy 0.971, AUC 0.996 | 0.689 |
| ResNet-18 | 11.2 M | ImageNet weights, fine-tuned on CIFAKE | accuracy 0.985, AUC 0.999 | 0.673 |
| UnivFD | 304 M | none: weights of the authors | not used | 0.539 |

---

## `src/detectors/small_cnn.py`

A small convolutional network, written for this project and trained on CIFAKE.

- Structure: resize to 32×32, then 3 convolutional blocks (32, 64, 128 channels), global average, one linear layer.
- The first step brings the image to 32×32. On CIFAKE it does nothing; on a 224×224 crop it shrinks it. The gradient still reaches all the 224×224 pixels.
- Training: 20 epochs, AdamW, about 2.5 minutes. The best epoch on validation is kept (epoch 19).
- It works well on CIFAKE. On the Synthbuster + RAISE crops it works poorly: it says REAL to almost everything.
- This is why its white-box attack is measured on CIFAKE. On the crops it is used only as a source for the transfer attack towards UnivFD.

Code: [small_cnn.py](../../src/detectors/small_cnn.py) · command: `python -m src.detectors.small_cnn`

---

## `src/detectors/resnet18.py`

The ResNet-18 of torchvision, already trained on ImageNet, with a new 2-class last layer, fine-tuned on CIFAKE. These are the instructions of the professor.

- Inside the model: resize to 64×64, ImageNet normalisation, ResNet-18.
- CIFAKE images (32×32) are enlarged to 64×64, because at 32×32 the network shrinks them too much. The 224×224 crops are shrunk to 64×64.
- The last layer gives two numbers, [z_real, z_fake]. The model returns z_fake − z_real: it is the same classifier, written with one logit like the others.
- Training: 10 epochs, about 5 minutes. The best epoch on validation is kept (epoch 9).
- On CIFAKE it makes about half the errors of the small CNN. On the crops it works poorly in the opposite direction: it says FAKE to almost everything.
- Like the small CNN, its white-box attack is measured on CIFAKE, and on the crops it is used only as a source for the transfer.

Code: [resnet18.py](../../src/detectors/resnet18.py) · command: `python -m src.detectors.resnet18`

---

## `src/detectors/univfd.py`

The detector published by Ojha, Li and Lee (CVPR 2023), used exactly as the authors released it. It is not trained in this project.

- It is made of two blocks: CLIP ViT-L/14 by OpenAI, which turns the image into 768 numbers, and a linear layer by the authors, which decides real or fake.
- The whole of CLIP is needed, not only the linear layer: the attack needs the gradient with respect to the pixels, and the gradient must go through CLIP.
- The first time it downloads CLIP (about 900 MB). For the attacks, on a 6 GB GPU, a batch of 8 images is used.
- Checked: it gives exactly the same result as the original pipeline of the authors.
- On the crops it is weak: it works well only on Firefly and DALL·E 2. On DALL·E 3, Midjourney and GLIDE it does worse than chance. The likely reason is that the linear layer was trained only on ProGAN images, a generator from 2018.
- Before any attack it recognises 3,721 fakes out of 9,000. The attacks on UnivFD count only these.

Code: [univfd.py](../../src/detectors/univfd.py) · quick check: `python -m src.detectors.univfd --per-source 100`

---

## `src/detectors/eval_crops.py`

Measures one detector, chosen by name, on all the 9,999 clean crops, and saves the results in `results/detectors/`.

```bash
python -m src.detectors.eval_crops small_cnn    # or resnet18, univfd
```

For every source it computes the accuracy, the mean P(fake) and the AUC of the generator against the real photos.

| | Small CNN | ResNet-18 | UnivFD |
|---|---|---|---|
| Mean AUC over the 9 generators | 0.689 | 0.673 | 0.539 |
| Real photos recognised as real | 0.869 | 0.210 | 0.687 |
| Fakes recognised as fake | 0.280 | 0.966 | 0.413 |
| Fakes recognised before the attack (out of 9,000) | 2,518 | 8,691 | 3,721 |

What this shows:

- Outside CIFAKE, the small CNN and ResNet-18 work poorly, as the professor expected.
- They fail in opposite directions: the small CNN almost always says REAL, the ResNet-18 almost always says FAKE.
- Both do best on Stable Diffusion 1.3 and 1.4, the generators closest to the fakes of CIFAKE.
- UnivFD is the weakest of the three on the mean AUC. In the report these clean results must be shown before the attack results.

Code: [eval_crops.py](../../src/detectors/eval_crops.py)
