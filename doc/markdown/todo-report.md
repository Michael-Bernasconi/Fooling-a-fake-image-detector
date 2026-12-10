# Final review: what to read before submitting

A checklist of everything to read once, from start to end, before the submission. A file is ticked once it has been read and what was wrong has been fixed. The task list of the project is in [todo.md](todo.md).

Order: first the report (it is what gets graded), then the results it uses, then the code it describes, then the markdown docs, then the slides.

## 1. Report (`doc/report/`)

The report is compiled first, then the PDF is read, not the `.tex`:

```bash
cd doc/report
pdflatex Michael-Bernasconi-267681-Report.tex   # twice, for the references
```

Checks for every chapter: English, simple short sentences, good punctuation, no bold, numbers equal to those of the results, every table and figure cited in the text.

- [ ] [Michael-Bernasconi-267681-Report.tex](../report/Michael-Bernasconi-267681-Report.tex): title, author, packages, `\graphicspath` (figures from `results/experiments/summary/`)
- [x] [00-front-matter.tex](../report/chapters/00-front-matter.tex): AI statement (true to how AI was used), abstract (main results match Section VII), index terms
- [x] [01-introduction.tex](../report/chapters/01-introduction.tex): context, the 3 questions, what the project does, main results in short, structure of the report
- [ ] [02-datasets.tex](../report/chapters/02-datasets.tex): CIFAKE, Synthbuster, RAISE-1k, the crops; counts (999 real, 9 × 1,000 fakes), Firefly = JPEG quality 95
- [ ] [03-detectors.tex](../report/chapters/03-detectors.tex): the three detectors, clean results (Tables of CIFAKE and of the crops), why each detector is attacked on its data
- [ ] [04-attacks.tex](../report/chapters/04-attacks.tex): FGSM, PGD, settings, checks with torchattacks
- [ ] [05-metrics.tex](../report/chapters/05-metrics.tex): ASR, AUC, PSNR / WPSNR, quantisation, JPEG; still open: the "40 dB" rule of thumb has no citation
- [ ] [06-experiments.tex](../report/chapters/06-experiments.tex): data per experiment, common rules, settings table, counted fakes (9,741 / 9,850 / 3,721), noise control, the five runs
- [ ] [07-results.tex](../report/chapters/07-results.tex): 7 figures and 6 tables; every number compared with [results.md](../../results/experiments/summary/results.md)
- [ ] [08-discussion.tex](../report/chapters/08-discussion.tex): the explanations marked "likely" are hypotheses: each one must be confirmed or removed
- [ ] [09-conclusions.tex](../report/chapters/09-conclusions.tex): answers to the 3 questions, limitations, future work
- [ ] [references.tex](../report/chapters/references.tex): every entry cited at least once; details of CIFAKE (IEEE Access 2024), Synthbuster (IEEE OJSP 2023), Kurakin et al. (ICLR 2017) verified; CIFAR-10 kept or dropped
- [ ] Whole PDF: table of contents, page numbers, no red `\todo`, no figure or table on the wrong page, links to the repository work
- [ ] README.md

## 2. Results used in the report (`results/`)

- [ ] [results/experiments/summary/results.md](../../results/experiments/summary/results.md): all the numbers of Section VII
- [ ] `results/experiments/summary/plots/`: the 7 figures (`eps_asr`, `eps_auc`, `eps_psnr`, `univfd_per_generator`, `transfer`, `transfer_eps`, `jpeg`): readable, titles and legends clear
- [ ] `results/experiments/summary/examples/examples.pdf`: the example figure of the report
- [ ] `results/experiments/noise_control.csv`: values of the random-noise control
- [ ] `results/detectors/`: clean results used in Section III
- [ ] `results/attack_check/compare_torchattacks.csv`: values of the torchattacks table in Section IV

## 3. Code (`src/`)

Checks for every file: the docstring at the top says what the file does and how to run it, the comments are in English and still true, no dead code, no paths that work only on one PC.

Datasets (`src/datasets_managed/`):
- [x] [cifake.py](../../src/datasets_managed/cifake.py)
- [x] [download_raise.py](../../src/datasets_managed/download_raise.py)
- [x] [convert_raise.py](../../src/datasets_managed/convert_raise.py)
- [x] [prepare_crops.py](../../src/datasets_managed/prepare_crops.py)
- [x] [crops.py](../../src/datasets_managed/crops.py)

Detectors (`src/detectors/`):
- [x] [small_cnn.py](../../src/detectors/small_cnn.py)
- [x] [resnet18.py](../../src/detectors/resnet18.py)
- [x] [univfd.py](../../src/detectors/univfd.py)
- [x] [eval_crops.py](../../src/detectors/eval_crops.py)

Attacks (`src/attacks/`):
- [x] [fgsm.py](../../src/attacks/fgsm.py)
- [x] [pgd.py](../../src/attacks/pgd.py)
- [x] [compare_torchattacks.py](../../src/attacks/compare_torchattacks.py)

Metrics and transformations (`src/common/`):
- [x] [metrics.py](../../src/common/metrics.py)
- [x] [transforms.py](../../src/common/transforms.py)

Experiments (`src/experiments/`):
- [x] [run_attacks.py](../../src/experiments/run_attacks.py)
- [x] [noise_control.py](../../src/experiments/noise_control.py)
- [x] [summarize.py](../../src/experiments/summarize.py)

Other:
- [x] [requirements.txt](../../requirements.txt): all the packages used, nothing extra
- [x] [.gitignore](../../.gitignore): data and weights not versioned
- [x] [make_title_figure.py](../presentation/make_title_figure.py): figure of the title slide

## 4. Markdown documentation (`doc/markdown/` and README)

Checks for every file: it matches the code and the report (same numbers, same settings), the commands work, the links open.

- [x] [README.md](../../README.md): short overview of the project: goal, what was done, main results, links to the report and to the docs

- [x] [setup-fullrun.md](setup-fullrun.md): full procedure, from zero to the tables and plots
- [x] [todo.md](todo.md): nothing important left open
- [x] [data.md](data.md)
- [x] [detectors.md](detectors.md)
- [x] [attacks.md](attacks.md)
- [x] [evaluation.md](evaluation.md)
- [x] [experiments.md](experiments.md)

## 5. Presentation (`doc/presentation/`)

Only the title slide is done: the rest is still to be written (listed in section 6 of [todo.md](todo.md)). When it is written:

- [ ] [Michael-Bernasconi-267681-Presentation.tex](../presentation/Michael-Bernasconi-267681-Presentation.tex): same order and same numbers as the report
- [ ] Figures of the slides: the PDFs of `results/experiments/summary/plots/` reused
- [ ] Compiled PDF: every slide readable from far away, not too much text
- [ ] Talk rehearsed and timed

## 6. Last checks before submitting

- [ ] Report PDF and presentation PDF compiled from the last version and committed
- [ ] Repository on GitHub up to date (`git status` clean, last commit pushed)
- [ ] The links in the report (repository, presentation) open the right files
