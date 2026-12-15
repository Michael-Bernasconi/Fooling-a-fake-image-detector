# Problem-slide figure: the UnivFD row of results/experiments/summary/examples/examples.png, cut into
# single tiles (a real result, not an illustration): the original fake crop (P(fake) = 0.99), the crop
# attacked with PGD at eps = 1/255 (P(fake) = 0.00) and the change at 8/255 (amplified).
# Usage (from the repo root):
#   .venv/bin/python doc/presentation/make_problem_figure.py results/experiments/summary/examples/examples.png doc/presentation/figures
import sys
import numpy as np
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
im = Image.open(src).convert('RGB')
# tile boxes (left, top, right, bottom) of the UnivFD row, found from the non-white pixels of the figure
tiles = {'problem_fake': (127, 1247, 591, 1711),
         'problem_adv1': (632, 1247, 1096, 1711),
         'problem_delta8': (1641, 1247, 2105, 1711)}
for name, box in tiles.items():
    im.crop(box).save(f'{out}/{name}.png')
    print(name, box)

# Change at 1/255, amplified: per colour, black = -1 level, grey = no change, white = +1 level.
# Not in examples.png: computed from the saved PNG of the same crop. Averaged 2x2, so that it has no moire when it is shown small.
crop = 'results/experiments/univfd_crops/examples/0_'
x, adv = (np.asarray(Image.open(crop + f).convert('RGB'), int) for f in ('original.png', 'pgd_eps1.png'))
delta = Image.fromarray(((adv - x + 1) * 127.5).astype(np.uint8))
delta.resize((112, 112), Image.BOX).resize((448, 448), Image.NEAREST).save(f'{out}/problem_delta1.png')
print('problem_delta1', 'largest change:', abs(adv - x).max(), 'level(s)')
