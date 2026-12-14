# Experiments

Summary of the scripts that run the experiments and build the tables and plots. The precise details are in the code comments and in the report.

Contents:

- [Running the attacks](#srcexperimentsrun_attackspy)
- [Random-noise control](#srcexperimentsnoise_controlpy)
- [Tables and plots](#srcexperimentssummarizepy)

The project answers three questions:

1. ε budget: how much must an image change to fool a detector?
2. Transfer: does an attack built on one detector also fool the others?
3. JPEG: does the attack survive JPEG compression?

---

## `src/experiments/run_attacks.py`

Attacks the fake images and saves, for every image, everything needed for the three questions, in a single pass.

```bash
python -m src.experiments.run_attacks small_cnn cifake   # ~5-10 min
python -m src.experiments.run_attacks resnet18 cifake    # ~5-10 min
python -m src.experiments.run_attacks small_cnn crops    # ~25 min
python -m src.experiments.run_attacks resnet18 crops     # ~25 min
python -m src.experiments.run_attacks univfd crops       # ~7 hours, can be stopped and resumed
```

| Command | Attack built on | Images attacked | What it measures |
|---|---|---|---|
| `small_cnn cifake` | small CNN | the 10,000 fakes of the CIFAKE test set | ε budget of the CNN, transfer to ResNet-18, JPEG |
| `resnet18 cifake` | ResNet-18 | the 10,000 fakes of the CIFAKE test set | ε budget of ResNet-18, transfer to the CNN, JPEG |
| `small_cnn crops` | small CNN | the 3,721 fake crops that UnivFD recognises | transfer CNN → UnivFD |
| `resnet18 crops` | ResNet-18 | the 3,721 fake crops that UnivFD recognises | transfer ResNet-18 → UnivFD |
| `univfd crops` | UnivFD | the 3,721 fake crops that UnivFD recognises | ε budget of UnivFD, JPEG (without Firefly) |

Settings, the same for all runs:

- ε = 1, 2, 4, 8 /255; FGSM and PGD attacks (10 steps, random start, best step); seed 0; threshold 0.5.
- Every attacked image is rounded to 8 bits (256 levels per colour) and the constraints are checked again.
- The real images are never attacked: they are used only as a reference for the AUC.
- The work is saved in parts in `results/experiments/<source>_<data>/`. If the command stops, running it again restarts from the first missing part, with the same result.

Code: [run_attacks.py](../../src/experiments/run_attacks.py)

---

## `src/experiments/noise_control.py`

Control experiment: instead of the attack, random noise of the same size is added.

- FGSM moves every pixel by +ε or −ε, choosing the sign with the gradient. Here the sign is chosen at random.
- If the random noise fools the detector much less than the attacks, the success of the attacks really comes from the gradient.
- It is also a reference for the transfer: an attack that fools the target less than random noise does not transfer.
- It must be run after `run_attacks.py`, because it reads its clean scores.

```bash
python -m src.experiments.noise_control    # ~10 min
```

Code: [noise_control.py](../../src/experiments/noise_control.py) · results in `results/experiments/noise_control.csv`

---

## `src/experiments/summarize.py`

Reads the results of the attacks and builds tables, plots and examples for the report. The tables in Markdown go to [results.md](results.md), everything else to `results/experiments/summary/`.

```bash
python -m src.experiments.summarize
```

- [results.md](results.md) (in this folder, `doc/markdown/`): all the main tables, the starting point for writing the report.
- `tables/`: the complete tables as CSV.
- `plots/`: the figures of the report, as PDF. The report and the presentation take them directly from here.
- `examples/`: a few original and attacked images, as PDF. `examples.png` is also kept: it is the input of `doc/presentation/make_problem_figure.py`.
- The folder `results/experiments/summary/` is deleted and rebuilt every time the script runs. `results.md` is overwritten.
- It also works while an experiment is still running: it uses the parts already saved.

Main results (ASR, fraction of fakes taken for real):

| | ε = 1/255 | ε = 8/255 | Random noise at 8/255 |
|---|---|---|---|
| Small CNN, PGD | 0.215 | 1.000 | 0.051 |
| ResNet-18, PGD | 0.284 | 1.000 | 0.047 |
| UnivFD, PGD | 1.000 | 1.000 | 0.083 |

- ε budget: in white-box, PGD fools all three detectors 100% of the time at ε = 8/255, and the change stays hard to see (PSNR above 30 dB). UnivFD already falls at ε = 1/255. Random noise almost never works, so the success comes from the gradient.
- Transfer: the attack transfers poorly. Between the CNN and ResNet-18 on CIFAKE the ASR stays below 0.30. Towards UnivFD it stays below 0.05, less than random noise: in practice it does not transfer.
- JPEG: on CIFAKE, quality 75 erases most of the attack (PGD at 8/255 drops from 1.00 to 0.30 on the CNN and to 0.17 on ResNet-18). On UnivFD the attack survives much better. But on UnivFD, JPEG alone, without any attack, already makes about 30% of the fakes be taken for real.

Code: [summarize.py](../../src/experiments/summarize.py)
