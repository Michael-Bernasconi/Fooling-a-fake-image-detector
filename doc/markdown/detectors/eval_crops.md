# `src/detectors/eval_crops.py`

Evaluates **one detector**, chosen by name, on **all the clean 224×224 crops** of Synthbuster + RAISE, and saves the results as CSV.

Source: [src/detectors/eval_crops.py](../../../src/detectors/eval_crops.py) · detectors: [small_cnn.md](small_cnn.md), [resnet18.md](resnet18.md), [univfd.md](univfd.md) · crops: [crops.md](../data/crops.md)

## Goal

**Measure the three detectors on the same images, in the same way, before any attack.**

It answers two points of [todo.md](../project/todo.md):

| Point | Detector | Question |
|---|---|---|
| Check the detectors on clean images | UnivFD | does it work on Synthbuster + RAISE, the data it is attacked on? |
| Measure CNN and ResNet-18 on Synthbuster + RAISE | small CNN, ResNet-18 | how much do they lose outside CIFAKE (domain shift)? |

The small CNN and the ResNet-18 were trained on CIFAKE: small 32×32 images, real CIFAR-10 photos against Stable Diffusion 1.4 fakes. The crops are very different: 224×224, real camera photos, 9 recent generators. The professor expected them to work poorly there. This is why their white-box ASR is measured on CIFAKE, while on the crops they are used only as sources for the transfer attack towards UnivFD.

The same results are also the starting point of the experiments:

- the AUC per generator of the clean images (section 4 of the todo);
- the P(fake) of every clean crop, which tells which fakes each detector detects before the attack. The ASR counts only these fakes (`clean_scores`).

## Usage

From the root of the repository, one command per detector:

```bash
python -m src.detectors.eval_crops small_cnn     # a few seconds
python -m src.detectors.eval_crops resnet18      # a few seconds
python -m src.detectors.eval_crops univfd        # ~6–7 min on an RTX 4050 Laptop
```

The name decides which detector is loaded. Only that detector is loaded: for example, `small_cnn` does not need the `clip` package.

| Option | Default | Meaning |
|---|---|---|
| `detector` | (required) | `small_cnn`, `resnet18` or `univfd` |
| `--batch-size` | 256 for `small_cnn` and `resnet18`, 32 for `univfd` | crops per batch. Only evaluation, no gradient, so larger batches fit in memory. |
| `--device` | `cuda` if available | |
| `--out-dir` | `results/detectors` | where the CSV files are saved |

The weights must already exist: `data/weights/small_cnn/small_cnn.pt` and `data/weights/resnet18/resnet18.pt` come from the training ([small_cnn.md](small_cnn.md), [resnet18.md](resnet18.md)). UnivFD downloads its weights by itself ([univfd.md](univfd.md)).

## What it measures

Every crop is given to the detector without changes: the detector does its own resize and normalisation inside the model. A crop is classified FAKE when P(fake) ≥ 0.5.

For every source (`raise` and the 9 generators):

| Column | Meaning |
|---|---|
| `crops` | number of crops of the source: 999 for `raise`, 1,000 for each generator |
| `accuracy` | for `raise`: fraction of real crops classified REAL. For a generator: fraction of its fakes classified FAKE. |
| `mean_p_fake` | mean P(fake) of the crops of the source |
| `auc_vs_raise` | AUC of the fakes of that generator against the 999 real RAISE crops. 1 = perfectly separated, 0.5 = chance, below 0.5 = the fakes look "more real" than the real photos. Empty for `raise`. |
| `correct` | number of crops classified correctly. For a generator, these are the fakes that count in the ASR of the attacks. |

Two summary rows at the end:

| Row | Meaning |
|---|---|
| `all` | all the 9,999 crops together: overall accuracy, AUC of all the fakes against the real crops, number of correct crops |
| `mean over generators` | mean of the 9 AUCs per generator. It gives the same weight to every generator. |

The table is printed at the end of the run, with a progress bar during the evaluation.

## Saved files

In `results/detectors/` (versioned):

| File | Contents |
|---|---|
| `<detector>_crops.csv` | the printed table: one row per source + the two summary rows. Columns: `detector, source, label, crops, accuracy, mean_p_fake, auc_vs_raise, correct`. |
| `<detector>_crops_scores.csv` | one row per crop: `path, source, label, p_fake`, in the order of `index.csv`. With these scores the ROC curves can be drawn and the clean scores reused in the experiments, without running the detector again. |

## Contents

| Name | What it does |
|---|---|
| `DETECTORS` | the names accepted on the command line |
| `load_detector(name, device)` | loads one of the three detectors in eval mode, ready to evaluate or attack. The experiments can use it too. |
| `score_crops(model, crops, batch_size, device)` | P(fake) of every crop, in `index.csv` order |
| `summary_rows(name, crops, scores)` | builds the table per source and the summary rows |
| `print_table(rows)`, `write_csv(path, rows)` | print and save |

## Check

On 2026-12-06 the three commands were run, with the default settings. The files are in `results/detectors/`: `small_cnn_crops.csv`, `resnet18_crops.csv`, `univfd_crops.csv`, and the three `*_crops_scores.csv` files with one row for each of the 9,999 crops.

- The UnivFD numbers are identical to the earlier full evaluation with `python -m src.detectors.univfd --per-source 0` ([univfd.md](univfd.md)). So the evaluation is reproducible, and the two scripts agree.

### AUC per generator (against the 999 RAISE crops)

| Generator | Small CNN | ResNet-18 | UnivFD |
|---|---|---|---|
| `dalle2` | 0.592 | 0.628 | 0.786 |
| `dalle3` | 0.669 | 0.699 | 0.091 |
| `firefly` | 0.651 | 0.554 | 0.878 |
| `glide` | 0.716 | 0.730 | 0.344 |
| `midjourney-v5` | 0.649 | 0.649 | 0.289 |
| `stable-diffusion-1-3` | 0.790 | 0.747 | 0.607 |
| `stable-diffusion-1-4` | 0.807 | 0.749 | 0.606 |
| `stable-diffusion-2` | 0.649 | 0.680 | 0.677 |
| `stable-diffusion-xl` | 0.680 | 0.624 | 0.571 |
| **mean over generators** | **0.689** | **0.673** | **0.539** |

### Accuracy (threshold 0.5)

| | Small CNN | ResNet-18 | UnivFD |
|---|---|---|---|
| Real crops classified REAL (999) | 0.869 | 0.210 | 0.687 |
| Fakes classified FAKE, mean over the 9 generators | 0.280 | 0.966 | 0.413 |
| Balanced accuracy (mean of the two lines above) | 0.574 | 0.588 | 0.550 |
| Accuracy on all the 9,999 crops | 0.339 | 0.890 | 0.441 |
| Fakes detected before any attack (out of 9,000) | 2,518 | 8,691 | 3,721 |

The balanced accuracy is computed from the rows of the CSV files. The accuracy on all the crops is misleading: there are 9 fakes for every real crop, so a detector that says FAKE to almost everything gets a high value. The ResNet-18 is exactly this case (0.890).

### What this shows

- **Domain shift for the small CNN and the ResNet-18.** On CIFAKE they reach an AUC of 0.996 and 0.999. On the crops they fall to 0.689 and 0.673. As the professor expected, they work poorly outside the data they were trained on. This confirms that their white-box ASR must be measured on CIFAKE.
- **The two CIFAKE detectors fail in opposite directions.**
  - The small CNN says REAL to most crops: it recognises 87% of the real photos, but only 28% of the fakes.
  - The ResNet-18 says FAKE to most crops: it recognises 97% of the fakes, but only 21% of the real photos.
  - Neither of them is usable at the 0.5 threshold on these images. The balanced accuracy is close to chance for both (0.57–0.59).
- **Both are best on Stable Diffusion 1.3 and 1.4.** The small CNN reaches AUC 0.79–0.81 there, the ResNet-18 0.75. A likely reason: the fakes of CIFAKE were made with Stable Diffusion 1.4, and version 1.3 is very close to it. So what they learned on CIFAKE transfers a little to the same generator.
- **On the mean AUC, UnivFD is the weakest of the three** on these crops (0.539, against 0.689 and 0.673). It is the best only on Firefly and DALL·E 2. It is far below chance on DALL·E 3, Midjourney and GLIDE, where the two CIFAKE detectors are above chance. All three detectors are weak on these images. None of them is reliable here.

### Consequences for the experiments

- White-box attacks on the small CNN and the ResNet-18: on **CIFAKE**, as planned.
- Transfer from the small CNN and the ResNet-18 towards UnivFD, on the crops: the ASR counts only the **3,721 fakes** that UnivFD detects before the attack (2,866 without Firefly, for the JPEG test). The P(fake) of every crop is in `univfd_crops_scores.csv`.
- In the report, the clean results of this page must be shown before the attack results. Without them, an attack on UnivFD could look stronger than it is.
