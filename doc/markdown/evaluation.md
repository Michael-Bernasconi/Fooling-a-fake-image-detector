# Evaluation

Summary of the metrics and of the transformations applied after the attack. The precise details are in the code comments and in the report.

Contents:

- [Metrics](#srccommonmetricspy)
- [Transforms](#srccommontransformspy)

---

## `src/common/metrics.py`

The metrics that turn the results of the attacks into the numbers of the report. Each one answers a question.

| Question | Metric | How to read it |
|---|---|---|
| Did the attack work? | ASR (attack success rate) | fraction of fake images that are taken for real after the attack. 0.77 = 77%. |
| Can the detector still tell real and fake apart? | AUC | 1 = always, 0.5 = like flipping a coin, below 0.5 = the fakes look more real than the real images |
| Is the change visible? | PSNR and WPSNR, in dB | higher = less visible. Above about 40 dB the change is practically invisible. |

- The ASR counts only the fake images that the detector recognised before the attack. An image that was already wrong before is not a success of the attack.
- WPSNR is the PSNR weighted the way the human eye sees. It comes from the watermarking lab of the course. Here it is computed on the luminance and with FFTs: same result, much faster (on the test PC about 8 times on a 32×32 image and about 50 times on a 224×224 crop).
- Conventions: labels REAL = 0, FAKE = 1. An image is FAKE when P(fake) ≥ 0.5.

Code: [metrics.py](../../src/common/metrics.py)

---

## `src/common/transforms.py`

The transformations that an attacked image can go through in real life: saving, sharing on social networks or chats, recompression.

- They are not attacks: they usually erase part of the perturbation, so they work against the attacker. The question is whether the attack survives them.
- `quantize`: rounds each colour value to the nearest of the 256 levels (8 bits), as when a PNG is saved. In the experiments it is applied to every attacked image.
- `jpeg`: JPEG compression in memory, with quality from 1 to 100. The experiments use 95, 75 and 50.
- There are also `blur`, `resize` and `gaussian_noise`, not used in the final experiments.

```python
x_jpeg = T.jpeg(x_adv, 75)     # then the ASR is measured again on x_jpeg
```

Code: [transforms.py](../../src/common/transforms.py)
