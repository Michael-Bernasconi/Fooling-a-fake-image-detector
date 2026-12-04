# TODO — Fooling a fake-image detector

## 0. Preparation
- [x] Read the 4 papers (FGSM, PGD, Carlini & Farid, UnivFD)
- [x] Download CIFAKE
- [x] Download Synthbuster
- [x] Download RAISE-1k
- [x] Write `doc/markdown/datasets.md`
- [x] Email the professors and wait for the answer to the 3 questions
- [x] Set up the Python environment (PyTorch, torchvision, Pillow, numpy, scikit-learn, matplotlib)

## 1. Data
- [x] Load CIFAKE in PyTorch (train / validation / test) (`src/datasets_managed/cifake.py`)
- [ ] Prepare Synthbuster + RAISE: crop or resize to the same size, convert to RGB
- [ ] Balance real and fake (1,000 RAISE vs 9,000 Synthbuster)
- [ ] Split train/test by image ID

## 2. Detectors
- [ ] Small CNN: write it and train it on CIFAKE
- [ ] ResNet-18: replace the last layer and train it on CIFAKE
- [ ] UnivFD: download the weights and load the model
- [ ] Check that all 3 work well on clean images (accuracy, AUC)
- [ ] Save the trained models

## 3. Attacks (from scratch) and evaluation tools
- [x] Implement FGSM (`src/attacks/fgsm.py`)
- [x] Implement PGD (`src/attacks/pgd.py`)
- [x] Check that they work (the ASR must increase with ε): sanity test on a throwaway CNN trained on a CIFAKE subset
- [x] Metrics: PSNR, WPSNR, ASR, AUC / ROC (`src/common/metrics.py`)
- [x] Post-attack transforms: JPEG, blur, resize, noise, 8-bit quantization (`src/common/transforms.py`)
- [x] Document every source file (`doc/markdown/`)

## 4. Experiments
- [ ] **ε budget:** for ε = 1, 2, 4, 8 /255, measure ASR, AUC and PSNR on each detector
- [ ] **Transfer:** craft the attack on one detector and test it on the other two (3×3 table)
- [ ] **JPEG:** compress the attacked images (quality 95 / 75 / 50) and measure the ASR again
- [ ] Save the results (CSV tables + plots)
- [ ] Save a few example images: original / attacked / difference

## 5. Report (`doc/report/`)
- [ ] Introduction and objective
- [ ] Datasets
- [ ] Detectors
- [ ] Attacks: FGSM and PGD
- [ ] Metrics: ASR, AUC, PSNR
- [ ] Results: plots and tables
- [ ] Discussion: what works, what does not, and why
- [ ] Conclusions and limitations
- [ ] References

## 6. Presentation (`doc/presentation/`)
- [ ] Prepare the slides: problem → method → results → conclusions
- [ ] Add plots and example images
- [ ] Rehearse the talk and time it

## 7. Submission
- [ ] Clean up the code and update the README (how to run everything)
- [ ] Review the report and the slides
- [ ] Submit
