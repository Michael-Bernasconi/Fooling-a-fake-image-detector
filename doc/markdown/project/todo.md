# TODO — Fooling a fake-image detector

## 0. Preparation
- [x] Read the 4 papers (FGSM, PGD, Carlini & Farid, UnivFD)
- [x] Download CIFAKE
- [x] Download Synthbuster
- [x] Download RAISE-1k (original uncompressed TIFF files)
- [x] Write `doc/markdown/data/datasets.md`
- [x] Email the professors and get the answer to the 3 questions (`doc/markdown/project/question.md`)
- [x] Set up the Python environment (PyTorch, torchvision, Pillow, numpy, scikit-learn, matplotlib)

## 1. Data
- [x] Load CIFAKE in PyTorch (train / validation / test) (`src/datasets_managed/cifake.py`)
- [x] Convert RAISE to **PNG starting from the original TIFF files** (`src/datasets_managed/convert_raise.py` → `data/raise_png/`, 999 images: `r0bf7f938t` is truncated on the RAISE server and excluded), so that real and fake images have the same format (otherwise the detector could learn the file format instead of the content)
- [x] Synthbuster + RAISE: fix **one common input resolution** (224×224 center crop), convert to RGB (`src/datasets_managed/prepare_crops.py` → `data/crops224/`: 999 real + 9 × 1,000 fake). **Do not resize before the attack**: the perturbation must always be computed on the same 224×224 image
- [x] Mark the Firefly images (already JPEG-compressed even if saved as `.png`) — `jpeg_source` column of `data/crops224/index.csv`: keep them in the other experiments, exclude them from the JPEG test
- [x] Save the 224×224 crops once (PNG) so every experiment uses exactly the same images (done by `prepare_crops.py`)
- [x] PyTorch loader for the crops (images in [0, 1], filter by `source` / `jpeg_source`) — `src/datasets_managed/crops.py`, cache in `data/cache/crops224.pt`
- [x] Document the new data files (`convert_raise.md`, `prepare_crops.md`, `crops.md`)

## 2. Detectors
All models take images in **[0, 1]** as input: resizing and normalization live **inside** the model.
- [ ] Small CNN: write it and train it on CIFAKE; add an internal resize (224×224 → 32×32) as the first layer, so it can take the Synthbuster/RAISE crops
- [ ] ResNet-18: start from the **ImageNet pre-trained** weights, replace the last layer with a 2-class one, fine-tune on CIFAKE with images upscaled to **at least 64×64**; put the resize and the ImageNet normalization inside the model
- [ ] UnivFD: download the weights and load the model (resize/normalization inside the model too)
- [ ] Check that all 3 work well on clean images (accuracy, AUC): CNN and ResNet-18 on CIFAKE, UnivFD on Synthbuster + RAISE
- [ ] Measure how CNN and ResNet-18 do on Synthbuster + RAISE (they will probably be poor: domain shift — comment it in the report)
- [ ] Save the trained models
- [x] Add `torchattacks` to `requirements.txt`
- [ ] Add CLIP (for UnivFD) to `requirements.txt`
- [ ] Document the detector files (new folder `doc/markdown/detectors/`)

## 3. Attacks (from scratch) and evaluation tools
- [x] Implement FGSM (`src/attacks/fgsm.py`)
- [x] Implement PGD (`src/attacks/pgd.py`), with projection onto the ε-ball ∩ [0, 1] after every step
- [x] Check that they work (the ASR must increase with ε): sanity test on a throwaway CNN trained on a CIFAKE subset
- [x] Explicit check after every step: `|x_adv − x|∞ ≤ ε` and `x_adv ∈ [0, 1]` (FGSM and every PGD iteration) — `check_constraints` in `src/attacks/fgsm.py`, raises an error if violated
- [x] Write the comparison with `torchattacks` (`src/attacks/compare_torchattacks.py`, doc `compare_torchattacks.md`)
- [ ] **Only after that**, run the comparison: `python -m src.attacks.compare_torchattacks` (same model, same ε: FGSM and PGD must give `MATCH`), then write the result in the "Check" section of the docs
- [x] Metrics: PSNR, WPSNR, ASR, AUC / ROC (`src/common/metrics.py`)
- [x] ASR computed only on the fake images the detector classified correctly before the attack (`clean_scores` argument of `attack_success_rate`)
- [x] Post-attack transforms: JPEG, blur, resize, noise, 8-bit quantization (`src/common/transforms.py`)
- [x] Document every source file (`doc/markdown/`)

## 4. Experiments
Always pass `clean_scores` to the ASR: only fake images correctly detected before the attack count.
- [ ] AUC on Synthbuster + RAISE: evaluate **per generator** (999 RAISE vs the 1,000 fakes of each generator, `source` column of `data/crops224/index.csv`), plus the average over generators
- [ ] Fix and write down the attack settings: PGD steps and step size, decision threshold (0.5 on P(fake)), random seed
- [ ] Before measuring, quantize the attacked images to 8 bits (as if saved to PNG): a perturbation of 1/255 could disappear
- [ ] **ε budget (white-box):** for ε = 1, 2, 4, 8 /255, measure ASR, AUC and PSNR, **for both FGSM and PGD**
  - [ ] CNN and ResNet-18: on **CIFAKE**
  - [ ] UnivFD: on Synthbuster + RAISE
- [ ] **Transfer:** craft the attack on one detector and test it on the others
  - [ ] CNN → UnivFD and ResNet-18 → UnivFD: on Synthbuster + RAISE (224×224 crops); count only the fakes UnivFD detected correctly before the attack
  - [ ] CNN ↔ ResNet-18: on CIFAKE (both work well there)
  - [ ] Put everything in one source → target table (white-box on the diagonal)
  - [ ] If the transfer is weak, comment it in the report (it is a valid result)
- [ ] **JPEG:** compress the attacked images (quality 95 / 75 / 50) and measure the ASR again
  - [ ] CNN and ResNet-18: on CIFAKE (same images as their white-box test)
  - [ ] UnivFD: on Synthbuster + RAISE **without Firefly**
  - [ ] Baseline: JPEG on the clean images too, to see how much JPEG alone changes the detector (accuracy/AUC)
- [ ] Save the results (CSV tables + plots)
- [ ] Save a few example images: original / attacked / difference

## 5. Report (`doc/report/`)
- [ ] Front matter: abstract, index terms, AI-use statement (`chapters/00-front-matter`)
- [ ] Introduction and objective
- [ ] Datasets (mention: RAISE converted to PNG from TIFF; 999 real images, `r0bf7f938t` corrupt on the server; Firefly excluded only from the JPEG test)
- [ ] Detectors (resize + normalization inside the model, ResNet-18 fine-tuned from ImageNet)
- [ ] Attacks: FGSM and PGD (ε-ball + [0, 1] checks, comparison with torchattacks)
- [ ] Metrics: ASR (on correctly detected fakes only), AUC, PSNR
- [ ] Results: plots and tables
- [ ] Discussion: what works, what does not, and why (domain shift CIFAKE → Synthbuster, transfer strength)
- [ ] Conclusions and limitations
- [x] References

## 6. Presentation (`doc/presentation/`)
- [ ] Prepare the slides: problem → method → results → conclusions
- [ ] Add plots and example images
- [ ] Rehearse the talk and time it

## 7. Submission
- [ ] Clean up the code and update the README (how to run everything)
- [ ] Review the report and the slides
- [ ] Submit
