# Fooling-a-fake-image-detector
Implement FGSM and PGD from scratch and attack three real-vs-fake detectors (small CNN, ResNet-18, UnivFD). Measure how much budget ε is needed to make a fake look real (ASR, AUC, PSNR), whether the attack transfers across detectors, and whether it survives JPEG compression


## Reference papers

| # | Paper | arXiv | PDF |
|---|-------|-------|-----|
| 1 | Goodfellow et al., *Explaining and Harnessing Adversarial Examples* (ICLR 2015) — FGSM | [1412.6572](https://arxiv.org/abs/1412.6572) | [pdf](doc/paper/Explaining_and_Harnessing_Adversarial_Examples.pdf) |
| 2 | Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks* (ICLR 2018) — PGD | [1706.06083](https://arxiv.org/abs/1706.06083) | [pdf](doc/paper/Towards_Deep_Learning_Models_Resistant_to_Adversarial_Attacks.pdf) |
| 3 | Carlini & Farid, *Evading Deepfake-Image Detectors with White- and Black-Box Attacks* (CVPRW 2020) | [2004.00622](https://arxiv.org/abs/2004.00622) | [pdf](doc/paper/Evading_Deepfake-Image_Detectors_with_White-_and_Black-Box_Attacks.pdf) |
| 4 | Ojha et al., *Towards Universal Fake Image Detectors that Generalize Across Generative Models* (CVPR 2023) — UnivFD | [2302.10174](https://arxiv.org/abs/2302.10174) | [pdf](doc/paper/Towards_Universal_Fake_Image_Detectors_that_Generalize_Across_Generative_Models.pdf) |

## Datasets

1. **CIFAKE** — Real and AI-Generated Synthetic Images: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
2. **Synthbuster** — Towards Detection of Diffusion Model Generated Images: https://zenodo.org/records/10066460
3. **RAISE-1k** — real images paired with Synthbuster: http://loki.disi.unitn.it/RAISE/download.html (download with `src/download_raise.py`)

Full description: [doc/datasets.md](doc/datasets.md)
