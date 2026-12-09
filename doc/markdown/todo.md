# TODO — Fooling a fake-image detector

## 0. Preparation
- [x] Reading the 4 papers (FGSM, PGD, Carlini & Farid, UnivFD)
- [x] Downloading CIFAKE
- [x] Downloading Synthbuster
- [x] Downloading RAISE-1k (original uncompressed TIFF files)
- [x] Writing `doc/markdown/data/datasets.md` (now the Datasets section of `doc/markdown/data.md`)
- [x] Email to the professors, with the answer to the 3 questions (`doc/markdown/question.md`)
- [x] Python environment set up (PyTorch, torchvision, Pillow, numpy, scikit-learn, matplotlib)

## 1. Data
- [x] CIFAKE loaded in PyTorch (train / validation / test) (`src/datasets_managed/cifake.py`)
- [x] Converting RAISE to **PNG starting from the original TIFF files** (`src/datasets_managed/convert_raise.py` → `data/raise_png/`, 999 images: `r0bf7f938t` is truncated on the RAISE server and excluded; the 256 Adobe RGB photos are converted to sRGB, like the fake images), so that real and fake images have the same format (otherwise the detector could learn the file format instead of the content)
- [x] Synthbuster + RAISE: **one common input resolution** (224×224 center crop), conversion to RGB (`src/datasets_managed/prepare_crops.py` → `data/crops224/`: 999 real + 9 × 1,000 fake). **No resize before the attack**: the perturbation must always be computed on the same 224×224 image
- [x] Firefly images marked (already JPEG-compressed even if saved as `.png`) — `jpeg_source` column of `data/crops224/index.csv`: kept in the other experiments, excluded from the JPEG test
- [x] 224×224 crops saved once (PNG), so every experiment uses exactly the same images (done by `prepare_crops.py`)
- [x] PyTorch loader for the crops (images in [0, 1], filter by `source` / `jpeg_source`) — `src/datasets_managed/crops.py`, cache in `data/cache/crops224.pt`
- [x] New data files documented (`convert_raise.md`, `prepare_crops.md`, `crops.md`; now sections of `data.md`)

## 2. Detectors
All models take images in **[0, 1]** as input: resizing and normalization live **inside** the model.
- [x] Small CNN: written and trained on CIFAKE, with an internal resize (224×224 → 32×32) as the first layer, so it can take the Synthbuster/RAISE crops — `src/detectors/small_cnn.py`, test accuracy 0.971, AUC 0.996 (doc `detectors.md`)
- [x] ResNet-18: **ImageNet pre-trained** weights, last layer replaced with a 2-class one, fine-tuning on CIFAKE with images upscaled to **at least 64×64**; resize and ImageNet normalization inside the model — `src/detectors/resnet18.py`, test accuracy 0.985, AUC 0.999 (doc `detectors.md`)
- [x] UnivFD: weights downloaded and model loaded (resize/normalization inside the model too) — `src/detectors/univfd.py`, same output as the authors' pipeline; quick check on 100 crops per source (doc `detectors.md`). For the attacks the batch size is 8 (16 does not fit in 6 GB)
- [x] Checking that all 3 work well on clean images (accuracy, AUC): CNN and ResNet-18 on CIFAKE, UnivFD on Synthbuster + RAISE — CNN 0.971 / AUC 0.996, ResNet-18 0.985 / AUC 0.999 (CIFAKE test); UnivFD on all 9,999 crops: accuracy 0.441, AUC 0.539, good only on Firefly and DALL·E 2, below chance on DALL·E 3, Midjourney, GLIDE; 3,721 fakes detected before the attack (doc `detectors.md`) — commented in the report (III.F)
- [x] Measuring how CNN and ResNet-18 do on Synthbuster + RAISE (they will probably be poor: domain shift — commented in the report, III.F) — `src/detectors/eval_crops.py`, CSV in `results/detectors/` (doc `detectors.md`): mean AUC per generator CNN 0.689, ResNet-18 0.673, UnivFD 0.539; CNN says REAL to most crops, ResNet-18 says FAKE to most crops; both best on SD 1.3/1.4 (the CIFAKE generator)
- [x] Trained models saved: `data/weights/small_cnn/small_cnn.pt`, `data/weights/resnet18/resnet18.pt`
- [x] Adding `torchattacks` to `requirements.txt`
- [x] Adding CLIP (for UnivFD) to `requirements.txt`
- [x] Detector files documented (new folder `doc/markdown/detectors/`): `univfd.md`, `small_cnn.md`, `resnet18.md` (now merged into `doc/markdown/detectors.md`)

## 3. Attacks (from scratch) and evaluation tools
- [x] Implementing FGSM (`src/attacks/fgsm.py`)
- [x] Implementing PGD (`src/attacks/pgd.py`), with projection onto the ε-ball ∩ [0, 1] after every step
- [x] Checking that they work (the ASR must increase with ε): sanity test on a throwaway CNN trained on a CIFAKE subset
- [x] Explicit check after every step: `|x_adv − x|∞ ≤ ε` and `x_adv ∈ [0, 1]` (FGSM and every PGD iteration) — `check_constraints` in `src/attacks/fgsm.py`, raises an error if violated
- [x] Writing the comparison with `torchattacks` (`src/attacks/compare_torchattacks.py`, doc `attacks.md`)
- [x] **Only after that**, comparison run: `python -m src.attacks.compare_torchattacks` (same model, same ε: FGSM and PGD must give `MATCH`), then result written in the "Check" section of the docs — all deterministic rows `MATCH`, ASR identical at every ε (`results/attack_check/compare_torchattacks.csv`)
- [x] Metrics: PSNR, WPSNR, ASR, AUC / ROC (`src/common/metrics.py`)
- [x] ASR computed only on the fake images the detector classified correctly before the attack (`clean_scores` argument of `attack_success_rate`)
- [x] Post-attack transforms: JPEG, blur, resize, noise, 8-bit quantization (`src/common/transforms.py`)
- [x] Every source file documented (`doc/markdown/`)

## 4. Experiments
`clean_scores` is always passed to the ASR: only fake images correctly detected before the attack count.
Code: `src/experiments/run_attacks.py` (one run per source detector) and `src/experiments/summarize.py` (tables + plots), docs `doc/markdown/experiments.md`.
- [x] AUC on Synthbuster + RAISE on clean images: evaluated **per generator** (999 RAISE vs the 1,000 fakes of each generator, `source` column of `data/crops224/index.csv`), plus the average over generators — done by `eval_crops.py` (report Table `tab:clean-crops-auc`)
- [x] Fixing and writing down the attack settings: PGD 10 steps, α = ε/4, random start, best iterate; threshold 0.5 on P(fake); seed 0 (`config.json` of every run)
- [x] Deciding the scope: UnivFD attacked on all the 3,721 fakes it detects; AUC after the attack on the detected fakes only (before vs after, same images)
- [x] Before measuring, the attacked images are quantized to 8 bits (as if saved to PNG), then the constraints are checked again
- [x] Writing the scripts and testing them on 3 images per source (`--limit 3`): all five runs and the summary work
- [x] Running: `python -m src.experiments.run_attacks small_cnn cifake` (~5-10 min)
- [x] Running: `python -m src.experiments.run_attacks resnet18 cifake` (~5-10 min)
- [x] Running: `python -m src.experiments.run_attacks small_cnn crops` (~25 min)
- [x] Running: `python -m src.experiments.run_attacks resnet18 crops` (~25 min)
- [x] Running: `python -m src.experiments.run_attacks univfd crops` (~7 h, can be stopped and resumed)
- [x] Running: `python -m src.experiments.summarize` → `results/experiments/summary/`
- [x] Checking the results: counts match the clean results, PSNR above the minimum, PGD ≥ FGSM; "Check" section of `summarize.py` in `experiments.md` written with the real numbers
- [x] Summary reorganised: `summary/results.md` (all tables), `tables/`, `plots/` (PNG + PDF), `examples/`
- [x] Running: `python -m src.experiments.noise_control` (~10 min) → `results/experiments/noise_control.csv`, then `python -m src.experiments.summarize` again (adds the random-noise line and rows)
- [x] Figures for the report: every figure has a title and the legend on top, saved as PDF (also the examples); new figure `transfer_eps` (transfer vs ε, with the random noise on the target); "AUC before" in the panel titles of `eps_auc`
- [x] Checked on 400 CIFAKE test files (real and fake): all saved as JPEG quality 75
- Points to comment in the report (from the results) — all written in VII Results and VIII Discussion:
  - CIFAKE is JPEG at quality 75: recompression at q75 almost erases the perturbation (ASR drops near 0 for ε ≤ 4/255); q50 instead raises the ASR at small ε
  - UnivFD: PGD ASR 1.00 already at 1/255 and AUC after 0.000; FGSM ASR decreases with ε (0.953 → 0.784): one large step overshoots
  - ResNet-18 on the crops: FGSM stays at 0.12–0.23 while PGD reaches 0.97 (same single-step problem)
  - Transfer: CNN ↔ ResNet-18 weak (≤ 0.29 at 8/255), FGSM transfers better than PGD; → UnivFD negligible (≤ 0.05) and smaller as ε grows; compared with the random-noise control
  - Random noise ±ε: CNN and ResNet-18 ≤ 0.05, UnivFD 0.05–0.10 → the attacks work because of the gradient; CNN ↔ ResNet-18 transfer is above the noise (real but weak), the transfer to UnivFD is below the noise at every ε
  - JPEG alone already flips 29–37% of the UnivFD fakes: the ASR after JPEG is compared with this baseline
  - UnivFD AUC before (0.881) is on the detected fakes only; DALL·E 3 has only 4 detected fakes
- What the runs measure:
  - **ε budget (white-box):** ε = 1, 2, 4, 8 /255, ASR, AUC (per generator on the crops) and PSNR / WPSNR, FGSM and PGD — CNN and ResNet-18 on CIFAKE, UnivFD on the crops
  - **Transfer:** CNN ↔ ResNet-18 on CIFAKE; CNN → UnivFD, ResNet-18 → UnivFD (and UnivFD → CNN / ResNet-18) on the crops, counting only the fakes the target detected; one source → target table (white-box on the diagonal); if the transfer is weak, it is commented in the report
  - **JPEG:** quality 95 / 75 / 50 on the attacked images of the white-box runs (UnivFD without Firefly), plus JPEG alone on the clean images as baseline
  - **Outputs:** CSV tables, plots, example images (original / attacked / change)

## 5. Report (`doc/report/`)
In English, IEEE paper style: simple short sentences, no bold. One file per chapter in `doc/report/chapters/`.
Parts still to be written are red `\todo{...}` notes: all of them must be removed before submitting (a search for `\todo` finds them).

### 0. Front matter (`00-front-matter.tex`)
- [x] AI statement (re-read and adapted to how AI was really used)
- [x] Abstract: goal, method, detectors, datasets, the 3 questions
- [x] Abstract: main results
- [x] Index terms
- [x] Table of contents

### I. Introduction (`01-introduction.tex`)
- [x] A. Context
- [x] B. Goal (the 3 questions)
- [x] C. What the project does
- [x] C. What the project does: main results in one or two sentences
- [x] D. Structure of the report

### II. Datasets (`02-datasets.tex`)
- [x] A. What they are for (+ Table I: the three datasets)
- [x] B. CIFAKE: 1) content, 2) preparation (`cifake.py`), 3) limitations
- [x] C. Synthbuster and RAISE-1k: 1) Synthbuster, 2) RAISE-1k
- [x] D. Preparation of Synthbuster: 1) download of the ZIP from Zenodo (MD5 check), 2) no conversion (DALL·E 3 and Firefly handled in the crop step)
- [x] E. Preparation of RAISE-1k: 1) download of the photos (`download_raise.py`), 2) conversion to sRGB PNG (`convert_raise.py`, corrupt file, Adobe RGB → sRGB)
- [x] F. The common evaluation set (+ Table II: all the steps, with the dataset of each step): 1) cutting the crops, 2) loading the crops, 3) result (+ Table III), 4) limitations

### III. Detectors (`03-detectors.tex`)
- [x] A. The three detectors (+ Table: origin, parameters, starting weights, training, input size)
- [x] B. What they have in common: images received, first step = resize inside the model (bilinear + antialias for CNN / ResNet-18, bicubic for UnivFD but never applied), why it is inside the detector (attack on the 224×224 crop), normalization inside, one logit (> 0 = fake, P(fake) ≥ 0.5)
- [x] C. Small CNN: architecture (+ Table: image through the network), one logit + binary cross-entropy on the logit, training on CIFAKE, data augmentation (horizontal flip only)
- [x] D. ResNet-18: ImageNet weights, 2-class last layer (z = z_fake − z_real), why 64×64, two learning rates, overfitting explained (val loss up, accuracy up), training settings table
- [x] E. UnivFD: frozen CLIP ViT-L/14 + linear layer, trained on ProGAN images (Wang et al.), GAN vs diffusion, why CLIP is needed, why it is not trained, how it is used
- [x] F. Performance on clean images: CIFAKE, crops AUC per generator (AUC < 0.5 = inverted ranking, e.g. 0.091 on DALL·E 3), crops accuracy, limitations
- [x] G. From clean images to attacks: which data for which detector, what the attacks will measure
- [x] H. Python files used
- [x] Technical terms moved to `doc/markdown/glossary.md` (the chapter keeps only the detectors)
- [x] Chapter written in English; no figures

### IV. Attacks (`04-attacks.tex`)
- [x] A. The idea: targeted attack (fake → real), white-box, only fakes attacked; budget ε and the two rules (‖x_adv − x‖∞ ≤ ε, pixels in [0, 1]), ε-ball; loss log(1 + e^z) (label y = 0 vs logit sign) and gradient w.r.t. the pixels; detector in eval mode
- [x] B. FGSM: three steps, formula, strengths and weaknesses
- [x] C. PGD: random start, step, projection (order of the two cuts does not matter), 10 repetitions, best of the 11 images; settings table, why α = ε/4; FGSM vs PGD table
- [x] D. Checks: rules after every step (tolerance 1e-6); comparison with torchattacks ([0, z] adapter, three comparisons, side-by-side table, same random start, pixel differences, run-to-run variation of the test CNN)
- [x] E. Limitations: only L∞, white-box, best image chosen by the loss
- [x] F. Python files: `fgsm.py`, `pgd.py`, `compare_torchattacks.py`
- [x] Reference added: torchattacks (Kim, arXiv:2010.01950)
- [x] Comparison with torchattacks run again on 2026-12-08 (new CSV, label `info (best vs last iterate)`); report table and `attacks.md` updated
- [x] After the experiments, the PGD settings of the table checked against those of VI.B (steps, α, seed)

### V. Metrics (`05-metrics.tex`)
- [x] A. Three questions, three metrics (+ Table: question → metric → how to read it); score P(fake), threshold 0.5
- [x] B. ASR: definition and formula, only on fakes detected before the attack, how many remain per detector (DALL·E 3: only 4), transfer (count the fakes detected by the target)
- [x] C. AUC and ROC: why the ASR is not enough (threshold), ROC curve, AUC = Pr(s_fake > s_real), how to read it (< 0.5 = inverted), per generator on the crops + average
- [x] D. PSNR (+ Table: minimum PSNR per ε, 48.13 / 42.11 / 36.09 / 30.07 dB; FGSM close to the minimum) and WPSNR (CSF, luminance, code from the course lab)
- [x] E. After the attack: 8-bit quantization, JPEG (quality 95 / 75 / 50, Pillow, 4:2:0); blur / resize / noise only mentioned
- [x] F. Checks (PSNR 48.13 dB at 1/255, WPSNR and JPEG identical to the lab code, ASR / AUC on hand-computed examples)
- [x] G. Python files: `metrics.py`, `transforms.py`
- [ ] After the experiments, re-reading and alignment: threshold 0.5, quantization in every experiment, only JPEG as transformation, AUC after the attack on all fakes or only the detected ones, WPSNR kept or dropped
- [ ] "Above ~40 dB the change is invisible": rule of thumb without a citation (to keep, soften or cite)

### VI. Experiments (`06-experiments.tex`)
- [x] Intro: three experiments + control with random noise
- [x] A. Which data for which detector: short, refers to III.F (overlap removed); table with the transfer in both directions on the crops and the noise control
- [x] B. Common rules: threshold, counted fakes (+ table 9,741 / 9,850 / 3,721), 8-bit rounding, per-generator AUC with the right reason; settings table (ε, PGD, seed 0, JPEG qualities)
- [x] C. ε budget, D. Transfer (counted fakes per target: 940 / 3,550), E. JPEG (2,866 fakes without Firefly, CIFAKE checked: quality 75), F. Control with random noise
- [x] G. How the experiments are run (five runs) + Python files table

### VII. Results (`07-results.tex`)
- [x] Colour / line legend common to all figures
- [x] A. ASR (Fig. eps_asr + table with random noise)
- [x] B. AUC (Fig. eps_auc + table; why the AUC before of UnivFD is 0.881 and not 0.539)
- [x] C. PSNR / WPSNR (Fig. eps_psnr + PGD table)
- [x] D. UnivFD per generator (Fig. univfd_per_generator)
- [x] E. Transfer (Fig. transfer, Fig. transfer_eps + table with random noise)
- [x] F. JPEG (Fig. jpeg + PGD table with JPEG alone)
- [x] G. Examples (Fig. examples)
- [x] Figures included from `results/experiments/summary/` with `\graphicspath` (updated by running `summarize.py` again)

### VIII. Discussion (`08-discussion.tex`)
- [x] White-box works because of the gradient (noise control, linear explanation of Goodfellow et al.)
- [x] Why UnivFD is the easiest to fool (input size, linear layer on CLIP)
- [x] FGSM vs PGD (FGSM worse with larger ε on UnivFD and ResNet-18 on crops; per generator)
- [x] AUC below 0.5: PGD goes beyond the threshold
- [x] Transfer: weak CNN ↔ ResNet-18, FGSM > PGD (Kurakin et al.), none towards UnivFD (below noise: reason not sure)
- [x] JPEG: CIFAKE already at q75, q50 raises the ASR at small ε; UnivFD survives, JPEG alone damages UnivFD

### IX. Conclusions and limitations (`09-conclusions.tex`)
- [x] Short answer to the 3 questions + summary
- [x] Limitations (data, detectors, attacks and measures)
- [x] Future work

### References (`references.tex`)
- [x] The 4 papers given by the professor (FGSM, PGD, Carlini & Farid, UnivFD)
- [x] The datasets: CIFAKE, CIFAR-10, Synthbuster, RAISE
- [x] Detectors chapter: ResNet, CLIP, ImageNet, ProGAN, Wang et al.
- [x] Discussion: Kurakin et al. (one-step attacks transfer better)
- [ ] Deciding whether to keep CIFAR-10
- [ ] Checking the details of CIFAKE (IEEE Access, vol. 12, 2024) and Synthbuster (IEEE OJSP, 2023)

## 6. Presentation (`doc/presentation/`)
Same order as the report: problem → method → results → conclusions. In English.
- [x] Title slide (with the FAKE + δ = REAL figure, `make_title_figure.py`)
- [ ] Outline
- [ ] Problem: fake-image detectors and adversarial attacks
- [ ] Goal: the 3 questions (ε budget, transfer, JPEG)
- [ ] Datasets: what each one is for (CIFAKE / Synthbuster + RAISE)
- [ ] Data preparation: TIFF → PNG, 224×224 center crops, no resize (one diagram of the 4 steps)
- [ ] Detectors: small CNN, ResNet-18, UnivFD (resize and normalization inside the model)
- [ ] Attacks: FGSM and PGD (formulas, ε-ball), checks and comparison with torchattacks
- [ ] Metrics: ASR, AUC, PSNR
- [ ] Experiments: which data for which detector (table)
- [ ] Results: ε budget (plot)
- [ ] Results: transfer (source → target table)
- [ ] Results: JPEG (plot)
- [ ] Example images: original / attacked / difference
- [ ] Discussion
- [ ] Conclusions and limitations
- [x] References: the 4 papers given by the professor
- [ ] References: the datasets (CIFAKE, Synthbuster, RAISE), as in the report
- [ ] Rehearsing and timing the talk

## 7. Submission
- [ ] Cleaning up the code and updating the README
- [ ] Reviewing the report and the slides
- [ ] Submission
