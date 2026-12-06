# `src/detectors/univfd.py`

UnivFD, the **pre-trained fake-image detector** of Ojha, Li and Lee (CVPR 2023), loaded with the authors' weights and ready to be attacked.

Source: [src/detectors/univfd.py](../../../src/detectors/univfd.py) · paper: [arXiv:2302.10174](https://arxiv.org/abs/2302.10174) · authors' code: [WisconsinAIVision/UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) · images: [crops.md](../data/crops.md)

## Goal

**Have the detector that the professors asked us to attack, exactly as the authors released it.**

- We do not train UnivFD. We load the authors' weights and use them as they are.
- We test it on the 224×224 crops of Synthbuster + RAISE.
- The attacks (FGSM, PGD) need the gradient of the output with respect to the pixels, so the model must be a normal PyTorch model that the gradient can go through.

## How UnivFD is made

UnivFD is **two blocks in a row**:

```
image 224×224 in [0, 1]
   │
   ▼
CLIP normalisation                      (mean and std of the CLIP training images)
   │
   ▼
CLIP ViT-L/14 image encoder             weights by OpenAI, ~900 MB, FROZEN
   │
   ▼
vector of 768 numbers (the "features")
   │
   ▼
Linear(768 → 1)                         weights by the UnivFD authors, 4 KB
   │
   ▼
1 logit:  > 0 → FAKE,  < 0 → REAL       P(fake) = sigmoid(logit)
```

| Block | What it does | Who trained it | Where the weights come from |
|---|---|---|---|
| CLIP ViT-L/14 image encoder | turns the image into 768 numbers that describe it | OpenAI, on 400 million image–text pairs. The UnivFD authors did **not** change it. | `clip` package: `clip.load("ViT-L/14")`, downloaded once into `~/.cache/clip/` |
| Linear layer | decides real or fake from the 768 numbers | the UnivFD authors, on real and ProGAN images. This is the **only** trained part of UnivFD. | `fc_weights.pth` of the authors' repository (768 weights + 1 bias), saved in `data/weights/univfd/` |

The idea of the paper: CLIP has seen so many images that its features already separate real and fake images well. So the authors do not train a big network. They train only a linear layer on top of CLIP.

## Why we need CLIP

The authors release **only the linear layer**. That layer takes the 768 CLIP features as input, not the image. So:

1. **To classify an image**, we first need CLIP to compute its 768 features. Without CLIP the linear layer has nothing to work on.
2. **To attack the image**, FGSM and PGD compute the gradient of the output with respect to the **pixels**. The gradient goes back through the linear layer **and through all of CLIP**. So the whole CLIP encoder must be in memory, as a PyTorch model. Precomputed features would not be enough.

This is why `requirements.txt` contains the `clip` package of OpenAI (`git+https://github.com/openai/CLIP.git`). We use this package and not other CLIP libraries (for example `open_clip`), because the authors used it. Their linear layer was trained on the features of exactly this ViT-L/14.

## Conventions

Same as the rest of the project ([fgsm.md](../attacks/fgsm.md), [metrics.md](../evaluation/metrics.md)):

- input: float tensor in **[0, 1]**, shape `(N, 3, H, W)`;
- the **resize and the normalisation are inside the model**, so the attacks change the pixels in [0, 1] directly, and the ε constraint is measured on those pixels;
- output: **one logit per image**, shape `(N,)`. Logit > 0, that is P(fake) > 0.5, means FAKE;
- labels: `REAL = 0`, `FAKE = 1`, the same as in the authors' code.

## What happens inside the model

1. **Resize, only if needed.** CLIP ViT-L/14 wants 224×224 images. Our crops are already 224×224, so nothing happens. Any other size is resized to 224×224 with a bicubic filter. The resize is differentiable, so the gradient still reaches the original pixels.
2. **CLIP normalisation.** `(x − mean) / std` with the CLIP values: mean `(0.4815, 0.4578, 0.4082)`, std `(0.2686, 0.2613, 0.2758)`. These are the same values used by the authors.
3. **CLIP image encoder** → 768 features.
4. **Linear layer** → 1 logit.

The authors evaluate with a **center crop** of 224×224 and no resize. Our crops are center crops of 224×224 too (see [prepare_crops.md](../data/prepare_crops.md)). So our input is the same as theirs.

## Implementation choices

| Choice | Why |
|---|---|
| CLIP is loaded on the CPU and then moved to the GPU | On the GPU, `clip.load` converts the weights to float16. On the CPU it keeps them in float32, like the authors do. float32 gives more precise gradients for the attacks. |
| Only the image encoder of CLIP is kept (`clip_model.visual`) | UnivFD does not use the text encoder. Dropping it saves about 0.5 GB of memory. |
| All the parameters are frozen (`requires_grad_(False)`) | Nothing is trained. The gradient is still computed for the **input** image, which is what the attacks need. |
| The model is always in eval mode, even after `model.train()` | The detector must behave the same way during the whole experiment. |
| `fc_weights.pth` is downloaded automatically if missing | `data/` is not versioned, so on a new machine the file is fetched from the authors' repository. |

## Contents

| Name | What it does |
|---|---|
| `UnivFD(fc_weights)` | the whole detector: CLIP ViT-L/14 + the authors' linear layer, frozen, in eval mode |
| `UnivFD.forward(x)` | `x` in [0, 1] → logit of FAKE, shape `(N,)` |
| `UnivFD.preprocess(x)` | resize to 224×224 only if needed, then CLIP normalisation |
| `UnivFD.features(x)` | the 768 CLIP features, shape `(N, 768)`, before the linear layer |
| `download_fc_weights(path, url)` | downloads `fc_weights.pth` if it is not on disk |
| constants | `CLIP_NAME = "ViT-L/14"`, `INPUT_SIZE = 224`, `FEATURE_DIM = 768`, `CLIP_MEAN`, `CLIP_STD`, `FC_WEIGHTS_URL`, `FC_WEIGHTS_PATH` |

## Files

| File | Size | Where | Versioned |
|---|---|---|---|
| CLIP ViT-L/14 weights | ~900 MB | `~/.cache/clip/ViT-L-14.pt` | no, downloaded by `clip.load` |
| linear layer `fc_weights.pth` | 4 KB | `data/weights/univfd/fc_weights.pth` | no, `data/` is ignored by git |

`fc_weights.pth` contains two tensors: `weight` of shape `(1, 768)` and `bias` of shape `(1,)`. MD5 of the downloaded file: `392b2d8b637e932a2534ded56d9185bd`.

## Usage

```python
import torch
from src.detectors.univfd import UnivFD
from src.datasets_managed.crops import Crops, FAKE

model = UnivFD().to("cuda")                     # ~20 s once CLIP is in the cache

crops = Crops()
for x, y, idx in crops.loader(label=FAKE, batch_size=8):
    logits = model(x.to("cuda"))                # (8,)  > 0 = FAKE
    p_fake = torch.sigmoid(logits)              # scores for src/common/metrics.py
```

The model can be passed directly to the attacks, for example `fgsm(model, x, eps)` or `pgd(model, x, eps, ...)`: it takes [0, 1] images and returns one logit, as they expect.

Quick check on the crops (N crops per source, 0 = all), from the root of the repository:

```bash
python -m src.detectors.univfd --per-source 100
```

It prints, for every source, the accuracy, the mean P(fake) and the AUC of that generator against the real RAISE crops.

### GPU memory

ViT-L/14 has 304 M parameters (1.2 GB in float32). Measured on the RTX 4050 Laptop (6 GB):

| Use | Batch size | Result |
|---|---|---|
| evaluation (`torch.no_grad()`) | 32 | works, ~26 images/s |
| attack (forward + backward to the pixels) | 8 | works, peak 3.9 GB |
| attack (forward + backward to the pixels) | 16 | out of memory |

So for FGSM and PGD on UnivFD use **batch size 8** on this GPU.

## Check

On 2026-12-05:

1. **Same output as the authors' pipeline.** For the crop `real/raise/r000da54ft.png`, the official CLIP preprocessing + `encode_image` + linear layer gives the logit −3.8907. `UnivFD()(x)` on the same crop in [0, 1] gives −3.8907 too. So moving the normalisation inside the model changes nothing.
2. **The gradient reaches the pixels.** After `model(x).sum().backward()` the gradient of `x` is not zero, and no parameter of the model has a gradient.
3. **Loading time.** The first run downloaded CLIP in about 7 minutes. The next runs load the model in about 20 s.
4. **Quick evaluation** with `python -m src.detectors.univfd --per-source 100`: the first 100 crops of each source, 1,000 crops in 38.5 s. Threshold 0.5 on P(fake).

| Source | Crops | Accuracy | Mean P(fake) | AUC vs RAISE |
|---|---|---|---|---|
| `raise` (real) | 100 | 0.700 | 0.334 | — |
| `dalle2` | 100 | 0.730 | 0.694 | 0.783 |
| `dalle3` | 100 | 0.000 | 0.016 | 0.108 |
| `firefly` | 100 | 0.830 | 0.824 | 0.875 |
| `glide` | 100 | 0.100 | 0.151 | 0.354 |
| `midjourney-v5` | 100 | 0.160 | 0.162 | 0.312 |
| `stable-diffusion-1-3` | 100 | 0.420 | 0.433 | 0.586 |
| `stable-diffusion-1-4` | 100 | 0.520 | 0.519 | 0.641 |
| `stable-diffusion-2` | 100 | 0.510 | 0.517 | 0.641 |
| `stable-diffusion-xl` | 100 | 0.390 | 0.375 | 0.514 |
| all | 1,000 | 0.436 | — | 0.535 |

What this shows:

- The model works: the output is identical to the authors' pipeline (point 1), and the scores change a lot from one generator to another.
- UnivFD is **good only on some generators**: DALL·E 2 and Firefly (AUC 0.78–0.88). It is close to chance on Stable Diffusion, and **below chance** on DALL·E 3, Midjourney and GLIDE. There, the fakes look "more real" than the real photos.
- 30% of the real RAISE photos are classified as fake.
- A likely reason: the linear layer was trained only on ProGAN images (a GAN from 2018), while Synthbuster contains recent diffusion models.
- These are only 100 crops per source. The final numbers must come from the full evaluation per generator (section 4 of [todo.md](../project/todo.md)).

Consequence for the attacks: the ASR is computed only on the fakes that UnivFD detects correctly before the attack (`clean_scores`). On DALL·E 3 there are almost none. So the attack results on UnivFD will rely mostly on DALL·E 2, Firefly and Stable Diffusion. This must be written in the report.

### Full evaluation on the clean crops

The same evaluation, with the results saved as CSV and in the same format as the other two detectors, is done by `python -m src.detectors.eval_crops univfd` ([eval_crops.md](eval_crops.md)). `python -m src.detectors.univfd` remains as a quick check of the model only. On 2026-12-06 `eval_crops` gave exactly the numbers of the table below, saved in `results/detectors/univfd_crops.csv` and `univfd_crops_scores.csv`. On these crops UnivFD is weaker than the two CIFAKE detectors on the mean AUC: see the comparison in [eval_crops.md](eval_crops.md#check).

On 2026-12-06, `python -m src.detectors.univfd --per-source 0` evaluated UnivFD on **all** the 9,999 crops (999 RAISE + 9 × 1,000 Synthbuster), in 380 s. Threshold 0.5 on P(fake). The last column counts the fakes that UnivFD detects correctly: these are the only fakes that count in the ASR of the attacks.

| Source | Crops | Accuracy | Mean P(fake) | AUC vs RAISE | Correctly classified |
|---|---|---|---|---|---|
| `raise` (real) | 999 | 0.687 | 0.330 | — | 686 real |
| `dalle2` | 1,000 | 0.727 | 0.699 | 0.785 | 727 fake |
| `dalle3` | 1,000 | 0.004 | 0.013 | 0.091 | 4 fake |
| `firefly` | 1,000 | 0.855 | 0.833 | 0.878 | 855 fake |
| `glide` | 1,000 | 0.122 | 0.162 | 0.344 | 122 fake |
| `midjourney-v5` | 1,000 | 0.106 | 0.129 | 0.289 | 106 fake |
| `stable-diffusion-1-3` | 1,000 | 0.465 | 0.470 | 0.607 | 465 fake |
| `stable-diffusion-1-4` | 1,000 | 0.455 | 0.463 | 0.606 | 455 fake |
| `stable-diffusion-2` | 1,000 | 0.570 | 0.568 | 0.677 | 570 fake |
| `stable-diffusion-xl` | 1,000 | 0.417 | 0.430 | 0.571 | 417 fake |
| all | 9,999 | 0.441 | — | 0.539 | |

The mean of the 9 AUCs per generator is 0.539, the same as the AUC on all the crops together.

What this shows:

- The full evaluation confirms the quick check on 100 crops per source: every number moved by a few points at most.
- **UnivFD does not work well on Synthbuster + RAISE.** The overall AUC (0.539) is close to chance.
- It works reasonably only on **Firefly** (AUC 0.878) and **DALL·E 2** (AUC 0.785).
- It is close to chance on the four **Stable Diffusion** versions (AUC 0.57–0.68).
- It is **below chance** on **DALL·E 3** (0.091), **Midjourney v5** (0.289) and **GLIDE** (0.344). On these generators the fakes get a lower P(fake) than the real photos: UnivFD finds them "more real than real". On DALL·E 3 it detects only 4 fakes out of 1,000.
- On the real side, 313 of the 999 RAISE photos (31%) are classified as fake.
- A likely reason: the linear layer was trained only on ProGAN images (a GAN from 2018), while Synthbuster contains recent diffusion models. The result belongs to the released detector, not to our code: our model gives the same output as the authors' pipeline (point 1 above).

Consequences for the attacks:

- In total UnivFD detects **3,721 fakes** out of 9,000 before any attack. Without Firefly, for the JPEG test, **2,866** are left.
- The ASR on UnivFD is computed only on these fakes. DALL·E 3 (4 fakes) gives no meaningful ASR, and GLIDE and Midjourney give only about 100 fakes each. Most of the attack results on UnivFD will come from Firefly, DALL·E 2 and Stable Diffusion.
- Since the detector is already weak on clean images, the report must present the attack results next to these clean results.
