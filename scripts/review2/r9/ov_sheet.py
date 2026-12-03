"""One review sheet per log from the overview renders (scripts/review2/r9: 6 sections + 2 planes along the log per log,
in request order): the outlined top panels only, sections 3 x 2, the two long planes below.
python ov_sheet.py REQ_DIR RQ_DIR OUT_DIR"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def top(p):
    im = Image.open(p).convert("RGB")
    h = (im.size[1] - 16) // 2
    return im.crop((0, 0, im.size[0], 16 + h))


def main(req_dir, rq_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for rf in sorted(Path(req_dir).glob("ov*.json")):
        req = json.loads(rf.read_text())
        d = Path(rq_dir) / req["id"]
        by = {}
        for i, it in enumerate(req["items"]):
            by.setdefault(it["case"], []).append(d / f"{i:03d}.png")
        for case, ps in by.items():
            if not all(p.exists() for p in ps):
                continue
            secs = [top(p) for p in ps[:6]]
            longs = [top(p) for p in ps[6:]]
            w = max(s.size[0] for s in secs)
            h = max(s.size[1] for s in secs)
            lw = sum(x.size[0] for x in longs)
            W = max(3 * w, lw)
            H = 2 * h + max(x.size[1] for x in longs)
            sheet = Image.new("RGB", (W, H), "white")
            for k, s in enumerate(secs):
                sheet.paste(s, ((k % 3) * w, (k // 3) * h))
            x = 0
            for L in longs:
                sheet.paste(L, (x, 2 * h))
                x += L.size[0]
            ImageDraw.Draw(sheet).text((W - 80, 2), case, fill="red")
            sheet.save(out / f"{case}.jpg", quality=88)
            print(case, sheet.size)


if __name__ == "__main__":
    main(*sys.argv[1:4])
