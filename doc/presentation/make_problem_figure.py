# Problem-slide figure: the UnivFD row of results/experiments/summary/examples/examples.png, cut into
# single tiles (a real result, not an illustration): the original fake crop (P(fake) = 0.99), the crop
# attacked with PGD at eps = 1/255 (P(fake) = 0.00) and the change at 8/255 (amplified).
# Usage (from the repo root):
#   .venv/bin/python doc/presentation/make_problem_figure.py results/experiments/summary/examples/examples.png doc/presentation/figures
import sys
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
