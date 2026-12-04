# Title-slide figure: a DALL-E 3 image from Synthbuster (CC BY-NC-SA 4.0, Q. Bammey), an FGSM-like
# sign perturbation delta (||delta||_inf = 8/255) and the attacked image x + delta.
# Illustrative only: delta is the sign of the image's high-pass detail plus random noise, not the
# gradient of a trained detector.
# Usage (from the repo root):
#   .venv/bin/python doc/presentation/make_title_figure.py data/synthbuster/dalle3/r00679daet.png doc/presentation/figures
import sys, numpy as np
from PIL import Image, ImageFilter
src, out = sys.argv[1], sys.argv[2]
N = 512
im = Image.open(src).convert('RGB').resize((N, N), Image.LANCZOS)
x = np.asarray(im, dtype=np.float32) / 255.0
rng = np.random.default_rng(3)
# "gradient": high-pass detail of the image modulated by a smooth random field + noise -> sign, like an FGSM step
blur = np.asarray(im.filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float32) / 255.0
hp = x - blur
field = rng.normal(size=(N // 16, N // 16, 3)).astype(np.float32)
field = np.asarray(Image.fromarray(((field - field.min()) / np.ptp(field) * 255).astype(np.uint8)).resize((N, N), Image.BICUBIC), dtype=np.float32) / 255 - 0.5
g = hp * 6 + 0.6 * field + 0.5 * rng.normal(size=x.shape).astype(np.float32)
delta = np.sign(g)
eps = 8 / 255
adv = np.clip(x + eps * delta, 0, 1)
Image.fromarray((x * 255).round().astype(np.uint8)).save(f'{out}/title_fake.png')
Image.fromarray((adv * 255).round().astype(np.uint8)).save(f'{out}/title_adv.png')
# perturbation shown amplified: -eps -> 0, +eps -> 255 per channel
Image.fromarray(((delta + 1) / 2 * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST).save(f'{out}/title_delta.png')
print('max |adv - x| =', np.abs(adv - x).max() * 255)
