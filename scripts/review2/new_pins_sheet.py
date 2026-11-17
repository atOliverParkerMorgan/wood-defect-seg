"""A first look at a batch of the user's pins, on the review page's own images (no cluster, no volumes).

python scripts/review2/new_pins_sheet.py PINS_DIR PAGE_DIR OUT_DIR [--release 2026-10-29] [--case DUB_4]
  PINS_DIR: the page's db collection `pins` saved as one JSON per pin (ArtifactData list ... out_dir=...)/pins
  PAGE_DIR: the built page (data/annotation/review2: cases/<case>.js, img/<case>_ct.jpg)
Writes OUT_DIR/<case>_f<frame>.png per pinned frame: the CT tile | the labels shown on the page, both with the pins'
drawings in their class colour (wood light green) and their numbers, at 2x; prints per frame the pins as
"#n: label before > should be". Round 4 (2026-11-12): this showed in minutes that 111 pins on DUB_4 were one idea
drawn over 20 frames (a partly debarked log), which is what a round should start from.
"""
import argparse
import base64
import collections
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

RGB = [(0, 0, 0), (51, 204, 51), (242, 153, 25), (153, 51, 217), (153, 102, 51), (255, 0, 0), (0, 128, 255),
       (128, 128, 128)]
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore"]


def case_doc(js: Path) -> dict:
    t = js.read_text()
    return json.loads(t[t.index(",") + 1: t.rindex(")")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pins_dir")
    ap.add_argument("page_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--release", help="only pins made on the page showing this release")
    ap.add_argument("--case")
    a = ap.parse_args()
    page, out = Path(a.page_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pins = [json.loads(f.read_text()) for f in sorted(Path(a.pins_dir).glob("*.json"))]
    pins = [p for p in pins if p.get("view", "x") == "x" and (not a.release or p.get("release") == a.release)
            and (not a.case or p["case"] == a.case)]
    by_case = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in pins:
        by_case[p["case"]][p["frame"]].append(p)
    for case, frames in sorted(by_case.items()):
        C = case_doc(page / "cases" / f"{case}.js")
        ct = np.array(Image.open(page / "img" / f"{case}_ct.jpg").convert("L"))
        lab = np.array(Image.open(io.BytesIO(base64.b64decode(C["labels"]["new"].split(",")[1]))))
        lab = lab[..., 0] if lab.ndim == 3 else lab
        tw, th = C["tile"]
        x0, y1 = C["crop"]["x"][0], C["crop"]["y"][1]
        for f, ps in sorted(frames.items()):
            r, c = divmod(f - 1, C["cols"])   # the page counts frames from 1, its tiles from 0
            t = ct[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            lt = lab[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            left = Image.fromarray(t).convert("RGB")
            right = Image.fromarray((0.45 * np.stack([t] * 3, -1)
                                     + 0.55 * np.array(RGB, np.uint8)[np.clip(lt, 0, 7)]).astype(np.uint8))
            for im in (left, right):
                d = ImageDraw.Draw(im)
                for p in ps:
                    k = NAMES.index(p.get("should_be") or "Background")
                    col = (120, 255, 120) if k == 1 else RGB[k] if k else (255, 255, 255)
                    for part in p.get("parts") or []:
                        xy = [(x - x0, y1 - 1 - y) for x, y in part["pts"]]
                        if len(xy) > 1:
                            d.line(xy + ([xy[0]] if part.get("fill") else []), fill=col, width=1)
                        else:
                            d.point(xy, fill=col)
                    d.text((p["x"] - x0 + 3, y1 - 1 - p["y"] - 10), str(p["n"]), fill=(255, 255, 0))
            sheet = Image.new("RGB", (2 * tw, th))
            sheet.paste(left, (0, 0))
            sheet.paste(right, (tw, 0))
            sheet.resize((4 * tw, 2 * th), Image.NEAREST).save(out / f"{case}_f{f:02d}.png")
            print(case, f, " ".join(f"#{p['n']}:{p['label_before'][:5]}>{(p.get('should_be') or '?')[:6]}"
                                    for p in sorted(ps, key=lambda p: p["n"])))


if __name__ == "__main__":
    main()
