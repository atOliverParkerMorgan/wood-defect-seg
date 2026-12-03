"""Voxel coordinates on a section crop of the render service (scripts/review_kit/serve.py, `view: section` with an
explicit `center` and `half_mm`), for placing exact edits (configs/edits.json): grid lines every STEP voxels on both
panels, labelled with the volume's x (axis 0, rows) and y (axis 1, columns).

python grid.py IMG.png CASE CX CY HALF_MM OUT.png [STEP]     (zooms from ~/wood-review/zooms.json)
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def main(img, case, cx, cy, half_mm, out, step=20):
    zooms = json.loads((Path.home() / "wood-review" / "zooms.json").read_text())[case][1]
    sp = zooms[:2]
    hy, hx = int(round(half_mm / sp[0])), int(round(half_mm / sp[1]))
    y0, x0 = int(round(cx)) - hy, int(round(cy)) - hx          # first row / column voxel of the crop
    im = Image.open(img).convert("RGB")
    W = im.size[0]
    side = im.size[0] > im.size[1] - 16                          # tall crops are side by side
    pw = W // 2 if side else W
    ph = (im.size[1] - 16) if side else (im.size[1] - 16) // 2
    d = ImageDraw.Draw(im)
    for panel in range(2):
        ox, oy = (panel * pw, 16) if side else (0, 16 + panel * ph)
        for r in range((y0 // step + 1) * step, y0 + 2 * hy, step):
            py = oy + (r - y0) / (2 * hy) * ph
            d.line([(ox, py), (ox + pw, py)], fill=(255, 255, 0) if r % (5 * step) == 0 else (150, 150, 0), width=1)
            d.text((ox + 2, py + 1), f"x{r}", fill=(255, 255, 0))
        for c in range((x0 // step + 1) * step, x0 + 2 * hx, step):
            px = ox + (c - x0) / (2 * hx) * pw
            d.line([(px, oy), (px, oy + ph)], fill=(255, 255, 0) if c % (5 * step) == 0 else (150, 150, 0), width=1)
            d.text((px + 2, oy + 2), f"y{c}", fill=(255, 255, 0))
    im.save(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], float(a[2]), float(a[3]), float(a[4]), a[5], int(a[6]) if len(a) > 6 else 20)
