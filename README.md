# Fooling-a-fake-image-detector

### Report and presentation

[![Open the report](https://img.shields.io/badge/Open_the-Report_%28PDF%29-red?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](doc/report/Michael-Bernasconi-267681-Report.pdf)
[![Open the presentation](https://img.shields.io/badge/Open_the-Presentation_%28PDF%29-3949AB?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](doc/presentation/Michael-Bernasconi-267681-Presentation.pdf)

---

### Technologies

![Python](https://img.shields.io/badge/Python_3.12-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat&logo=nvidia&logoColor=white)
![CLIP](https://img.shields.io/badge/CLIP-ViT--L%2F14-412991?style=flat)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-image_I%2FO-lightgrey?style=flat)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat)
![Bash](https://img.shields.io/badge/Bash-4EAA25?style=flat&logo=gnubash&logoColor=white)

---

### About

Project for the course *Deepfake Detection and Multimedia Security* (University of Trento): adversarial attacks on fake-image detectors.

**Authors:**
- Michael Bernasconi

## AI statement

In this project I used an AI assistant (Claude, by Anthropic) for three purposes: (i) support in writing and debugging the code; (ii) writing the documentation; (iii) grammatical correction of the report. The design choices, the experiments and the analysis of the results are my own, and I reviewed the output of the assistant.

## Objective

The goal of the project is to **implement FGSM and PGD from scratch** and use them to attack three real-vs-fake image detectors, so that a **fake image is classified as real**. We measure:

- **how much budget ε is needed** to make a fake look real: attack success rate (ASR), AUC of the detector and PSNR of the attacked image, for ε ∈ {1, 2, 4, 8}/255;
- **whether the attack transfers**: an attack crafted on one detector is tested on the other two;
- **whether the attack survives JPEG compression** of the attacked image.

### Detectors

Three detectors with different roles: two are ours, trained on CIFAKE, and one is a published detector, used with the weights released by its authors.

| Detector | Architecture | Parameters | Training | Input inside the model | Clean results |
|---|---|---|---|---|---|
| Small CNN | written by us: 3 conv blocks + linear layer | 0.29 M | trained from scratch by us on CIFAKE | resize to 32×32 | CIFAKE test: accuracy 0.971, AUC 0.996; crops: mean AUC 0.689 |
| ResNet-18 | `torchvision`, last layer replaced by a 2-class one | 11.2 M | ImageNet weights, fine-tuned by us on CIFAKE | resize to 64×64 + ImageNet normalisation | CIFAKE test: accuracy 0.985, AUC 0.999; crops: mean AUC 0.673 |
| UnivFD | frozen CLIP ViT-L/14 + linear layer (Ojha et al.) | 304 M | **not trained**: weights of the authors | resize to 224×224 (only if needed) + CLIP normalisation | crops: mean AUC 0.539; good only on Firefly and DALL·E 2 |

- **Small CNN.** A small convolutional network, written and trained by us. It is fast to train and to attack.
- **ResNet-18.** A standard deep network that already learned to see on ImageNet photos. We adapt it to the real/fake task (fine-tuning). It is stronger than the small CNN.
- **UnivFD.** A published detector. It passes the image through CLIP, a large image model by OpenAI, which turns it into 768 numbers. A linear layer trained by the authors decides real or fake from these numbers. We use it exactly as released, because the goal is to fool a real detector.

All three detectors follow the same conventions, so the same attack code works on all of them:

- the input is an image with pixel values in **[0, 1]**, at any size. The 224×224 crops of Synthbuster + RAISE are the common input;
- **resize and normalisation are inside the model**, so the attack changes the pixels in [0, 1] directly and the gradient reaches every pixel;
- the output is **one logit** per image: logit > 0 means FAKE, and `sigmoid(logit)` is P(fake).

Train the two detectors of ours (once), from the root of the repository. Each command shows a progress bar with the time left, then the test result:

```bash
python -m src.detectors.small_cnn     # ~2.5 min on an RTX 4050 Laptop
python -m src.detectors.resnet18      # ~5 min; downloads the ImageNet weights (~45 MB) the first time
python -m src.detectors.univfd        # no training: downloads CLIP (~900 MB) the first time, quick check on the crops
```

Evaluate each detector on all the clean 224×224 crops of Synthbuster + RAISE (accuracy and AUC per generator, saved as CSV in `results/detectors/`):

```bash
python -m src.detectors.eval_crops small_cnn     # or resnet18, univfd
```

Load them for evaluation or attacks:

```python
import torch
from src.detectors.small_cnn import load_small_cnn
from src.detectors.resnet18 import load_resnet18
from src.detectors.univfd import UnivFD

cnn, resnet, univfd = load_small_cnn(device="cuda"), load_resnet18(device="cuda"), UnivFD().to("cuda")
p_fake = torch.sigmoid(univfd(x))     # x: (N, 3, 224, 224) in [0, 1]
```

### Attacks

- **FGSM** (Goodfellow et al.): one step of size ε in the direction of the sign of the gradient.
- **PGD** (Madry et al.): many small FGSM steps, each followed by a projection back into the L∞ ball of radius ε.

### Experiments

Run the attacks (ε budget, transfer and JPEG in one pass; results in `results/experiments/`), then build the tables and plots:

```bash
python -m src.experiments.run_attacks small_cnn cifake   # ~5-10 min
python -m src.experiments.run_attacks resnet18 cifake    # ~5-10 min
python -m src.experiments.run_attacks small_cnn crops    # ~25 min (transfer CNN -> UnivFD)
python -m src.experiments.run_attacks resnet18 crops     # ~25 min (transfer ResNet-18 -> UnivFD)
python -m src.experiments.run_attacks univfd crops       # ~7 h, can be stopped and resumed
python -m src.experiments.noise_control                  # ~10 min, control: random noise of the same size
python -m src.experiments.summarize                      # results.md, tables/, plots/, examples/ in results/experiments/summary/
```

## Repository structure

```
.
├── src/                        # Python code
│   ├── attacks/                #   FGSM and PGD (from scratch)
│   │   ├── fgsm.py
│   │   ├── pgd.py
│   │   └── compare_torchattacks.py  # check: our FGSM/PGD vs torchattacks
│   ├── experiments/            #   the experiments
│   │   ├── run_attacks.py      #     attacks + eps budget, transfer and JPEG measures, one source detector per run
│   │   ├── noise_control.py    #     control: random +-eps noise instead of the gradient
│   │   └── summarize.py        #     tables and plots from the results
│   ├── common/                 #   shared code used by all the experiments
│   │   ├── metrics.py          #     PSNR, WPSNR, ASR, AUC / ROC
│   │   └── transforms.py       #     post-attack transformations: JPEG, blur, resize, noise
│   ├── detectors/              #   the three detectors: input in [0, 1], 1 logit (> 0 = fake)
│   │   ├── small_cnn.py        #     small CNN: model, training on CIFAKE, load_small_cnn()
│   │   ├── resnet18.py         #     ResNet-18: ImageNet weights, fine-tuning on CIFAKE, load_resnet18()
│   │   ├── univfd.py           #     UnivFD: frozen CLIP ViT-L/14 + authors' linear layer
│   │   └── eval_crops.py       #     evaluates one detector (by name) on all the clean crops, saves CSV
│   └── datasets_managed/       #   dataset download and preparation
│       ├── cifake.py           #     CIFAKE loader: train / val / test
│       ├── download_raise.py   #     downloads the RAISE-1k TIFF images
│       ├── convert_raise.py    #     converts RAISE-1k TIFF -> sRGB PNG
│       ├── prepare_crops.py    #     224x224 center crops of RAISE + Synthbuster, with index.csv
│       └── crops.py            #     loader of the crops, with filters (generator, label, JPEG source)
├── data/                       # NOT versioned: datasets and model weights, filled locally (see doc/markdown/setup-fullrun.md)
│   └── weights/                #   small_cnn/, resnet18/ (our trained models), univfd/ (authors' linear layer)
├── results/                    # results saved by the code (CSV tables, plots)
│   ├── detectors/              #   training history (small CNN, ResNet-18) and clean results on the crops (all three)
│   └── experiments/            #   results of the attacks, one folder per run; summary/ with results.md, tables/, plots/, examples/
├── doc/
│   ├── markdown/               #   all the Markdown documentation, one file per topic, no sub-folders
│   │   ├── setup-fullrun.md    #     full procedure, from zero to the tables and plots
│   │   ├── data.md             #     datasets, download, conversion, crops, loaders
│   │   ├── detectors.md        #     small CNN, ResNet-18, UnivFD, evaluation on the crops
│   │   ├── attacks.md          #     FGSM, PGD, comparison with torchattacks
│   │   ├── evaluation.md       #     metrics, post-attack transformations
│   │   ├── experiments.md      #     run_attacks, noise control, tables and plots
│   │   ├── todo.md             #     task list
│   │   └── todo-report.md      #     final review
│   ├── report/                 #   report (LaTeX + PDF)
│   └── presentation/           #   slides (LaTeX + PDF)
├── requirements.txt            # Python dependencies
└── README.md
```

## Data

| Dataset | Content | Resolution | Size | Used for |
|---|---|---|---|---|
| [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | 60k real (CIFAR-10) + 60k fake (Stable Diffusion 1.4) | 32×32 | ~470 MB | small CNN, ResNet-18 |
| [Synthbuster](https://zenodo.org/records/10066460) | 9,000 fake, 9 generators | 256×256 to 2688×1536 and 2048×2048 | ~13 GB | UnivFD; transfer attacks (fake, 224×224 crops) |
| [RAISE-1k](http://loki.disi.unitn.it/RAISE/download.html) | 1,000 real camera photos | up to 4928×3264 | ~22 GB | UnivFD; transfer attacks (real, 224×224 crops) |

- **How to download:** [doc/markdown/setup-fullrun.md](doc/markdown/setup-fullrun.md#3-datasets)
- **Details and notes:** [doc/markdown/data.md](doc/markdown/data.md#datasets)

## Documentation

All the Markdown documentation is in [`doc/markdown/`](doc/markdown/): one file per topic, in the same groups as the code. Each file is a short summary, with one section per source file.

- [setup-fullrun.md](doc/markdown/setup-fullrun.md): full procedure, from zero to the tables and plots: environment, datasets, data preparation, training, experiments, tables and plots
- [data.md](doc/markdown/data.md):
  - [Datasets](doc/markdown/data.md#datasets): the three datasets and the things to know about them
  - [RAISE download](doc/markdown/data.md#srcdatasets_manageddownload_raisepy): RAISE-1k download
  - [RAISE conversion](doc/markdown/data.md#srcdatasets_managedconvert_raisepy): RAISE-1k conversion from TIFF to sRGB PNG
  - [crops preparation](doc/markdown/data.md#srcdatasets_managedprepare_cropspy): 224×224 center crops of RAISE + Synthbuster (common evaluation set)
  - [CIFAKE loader](doc/markdown/data.md#srcdatasets_managedcifakepy): CIFAKE loader (train / val / test)
  - [crops loader](doc/markdown/data.md#srcdatasets_managedcropspy): loader of the crops, with filters by generator, label and JPEG source
- [detectors.md](doc/markdown/detectors.md):
  - [Small CNN](doc/markdown/detectors.md#srcdetectorssmall_cnnpy): architecture, resize inside the model, training on CIFAKE, results
  - [ResNet-18](doc/markdown/detectors.md#srcdetectorsresnet18py): ImageNet weights, why 64×64, why 2 classes = 1 logit, fine-tuning, results
  - [UnivFD](doc/markdown/detectors.md#srcdetectorsunivfdpy): how it is made, why CLIP is needed, results on the crops
  - [evaluation on the crops](doc/markdown/detectors.md#srcdetectorseval_cropspy): evaluation of one detector on all the clean crops (accuracy, AUC per generator, CSV)
- [attacks.md](doc/markdown/attacks.md):
  - [FGSM](doc/markdown/attacks.md#srcattacksfgsmpy): FGSM
  - [PGD](doc/markdown/attacks.md#srcattackspgdpy): PGD
  - [comparison with torchattacks](doc/markdown/attacks.md#srcattackscompare_torchattackspy): comparison of our FGSM / PGD with torchattacks
- [evaluation.md](doc/markdown/evaluation.md):
  - [Metrics](doc/markdown/evaluation.md#srccommonmetricspy): PSNR, WPSNR, ASR, AUC / ROC
  - [Transforms](doc/markdown/evaluation.md#srccommontransformspy): post-attack transformations (JPEG, blur, resize, noise)
- [experiments.md](doc/markdown/experiments.md):
  - [Running the attacks](doc/markdown/experiments.md#srcexperimentsrun_attackspy): the attacks of the experiments (ε budget, transfer, JPEG), commands and settings
  - [Noise control](doc/markdown/experiments.md#srcexperimentsnoise_controlpy): control experiment, random noise with the same budget as the attacks
  - [Tables and plots](doc/markdown/experiments.md#srcexperimentssummarizepy): tables and plots of the experiments, main results
- [todo.md](doc/markdown/todo.md): task list
- [todo-report.md](doc/markdown/todo-report.md): final review, everything to read before submitting

## References

| # | Paper | Used for | Link |
|---|---|---|---|
| 1 | Goodfellow, Shlens, Szegedy, *Explaining and Harnessing Adversarial Examples*, ICLR 2015 | FGSM | [arXiv:1412.6572](https://arxiv.org/abs/1412.6572) |
| 2 | Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018 | PGD | [arXiv:1706.06083](https://arxiv.org/abs/1706.06083) |
| 3 | Carlini, Farid, *Evading Deepfake-Image Detectors with White- and Black-Box Attacks*, CVPRW 2020 | attacks on fake-image detectors | [arXiv:2004.00622](https://arxiv.org/abs/2004.00622) |
| 4 | Ojha, Li, Lee, *Towards Universal Fake Image Detectors that Generalize Across Generative Models*, CVPR 2023 | UnivFD | [arXiv:2302.10174](https://arxiv.org/abs/2302.10174) |
| 5 | He, Zhang, Ren, Sun, *Deep Residual Learning for Image Recognition*, CVPR 2016 | ResNet-18 | [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) |
| 6 | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021 | CLIP (backbone of UnivFD) | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) |
