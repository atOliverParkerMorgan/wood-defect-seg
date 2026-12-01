"""Claude's changes of round 9 for the review page (scripts/review2/build.py --changes): one item per manual edit
(configs/edits.json) and per kind of rule change on a log (change_spots.py: before -> after class, where most of it is),
each with a crop CT | before | after rendered by the review service.

  python changes_page.py request SPOTS.json REQ.json          -> the render request (two sections per item)
  python changes_page.py compose SPOTS.json RQ_DIR PAGE_DIR   -> PAGE_DIR/img/changes/<id>.jpg and PAGE_DIR/changes.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
NAMES = ["Background", "Healthy wood", "Knot", "Rot", "Bark", "Crack", "Insect damage", "Ignore"]
MIN_CM3 = 0.05
SEAM = {"DUB_16", "DUB_17", "DUB_18", "DUB_21", "DUB_22", "DUB_30", "DUB_40"}


def rule_text(case, a, b):
    """(title, why) of a rule change on a log, or None for kinds not worth a review item."""
    if case == "DUB_18" and (a, b) == (1, 4):
        return ("Bark on the split-off half",
                "Where a crack through the pith splits the cross-section (z 1278-1521), the bark layer knew only the "
                "larger half; the other half's bark was Healthy wood. The layer now joins the split-off half and takes "
                "the bark line of the unsplit slices next to it (your note: missing half of the bark).")
    if case == "DUB_18" and (a, b) == (2, 1):
        return ("Knot band below the new bark is wood",
                "The models' knot band along the split-off half's surface: inside the new bark layer it is Bark, the "
                "part below the bark line is Healthy wood (README: bright bands under the bark are wood).")
    if case == "DUB_18" and (a, b) == (2, 4):
        return ("Knot band under the new bark is bark",
                "On the split-off half the models had called the bright bark Knot; inside the bark layer knots are "
                "Bark (README: knots inside the layer are Bark, except stubs that continue below it).")
    if case == "DUB_13" and (a, b) == (1, 4):
        return ("Bark ring on the split section kept",
                "DUB_13 is split by a crack on a few slices; the background step used to give the split half's layer "
                "bark back to wood. It now keeps a ring of bark (only a piece the layer made mostly bark is undone), "
                "under your bark drawing #16.")
    if case == "DUB_18" and (a, b) == (4, 1):
        return ("No bark down the split's face",
                "The bark layer had run down the face of the split as if it were the log's outside; with the whole "
                "section joined the split's faces are wood (and the bark_split ruling you approved on 30 Nov).")
    if case in SEAM and b == 0 and a in (5, 6):
        return ("Seam specks left as air",
                "The seam under attached bark is labelled in pieces of at least 5 mm3; single voxels of air where bark "
                "and wood touch (about 6,500 pieces per log) stay background.")
    if (a, b) == (5, 6):
        return ("Crack remnant beside a pinned gallery is insect",
                "An insect pin acts within its reach along the log; the part of the crack piece beyond it stayed "
                "Crack, touching the new Insect. Insect and crack never touch: the remnant (under 5 mm3) is Insect.")
    if (a, b) in ((2, 1), (3, 1), (2, 4)):
        return ("Knot or rot fragment is the tissue around it",
                "Fragments under 5 mm3 that the pins left are the tissue around them (a knot or rot is never that small).")
    return None


def items(spots):
    edits = json.loads((REPO / "configs" / "edits.json").read_text())
    out = []
    for e in edits["edits"]:
        if e.get("id") in set(edits.get("undone", [])):
            continue
        if e["op"] == "area":
            f = e["frames"][len(e["frames"]) // 2]
            xs = [p[0] for p in f["pts"]]
            ys = [p[1] for p in f["pts"]]
            x, y, z = sum(xs) // len(xs), sum(ys) // len(ys), int(f["z"])
        elif e["op"] == "component":
            x, y, z = (int(v) for v in e["point"])
        else:
            b = e["box"]
            x, y, z = ((lo + hi) // 2 for lo, hi in b)
        title = f"Claude's edit: {', '.join(str(c) for c in e.get('from', ['tissue']))} -> {e['to']}"
        out.append({"case": e["case"], "id": e["id"], "title": title, "why": e["why"], "x": x, "y": y, "z": z,
                    "cm3": None, "kind": "edit"})
    idx = {n: i for i, n in enumerate(NAMES)}
    idx["Insect"] = 6
    covered = {(e["case"], idx.get(str(f), f), idx.get(str(e["to"]), e["to"])) for e in edits["edits"]
               for f in e.get("from", [])}
    for case, kinds in sorted(spots.items()):
        for k in kinds:
            if (case, k["from"], k["to"]) in covered:
                continue                                   # the edit's own item shows it
            t = rule_text(case, k["from"], k["to"])
            if t is None or k["cm3"] < MIN_CM3:
                continue
            out.append({"case": case, "id": f"r9-{case}-{k['from']}to{k['to']}", "title": t[0],
                        "why": t[1] + f" {NAMES[k['from']]} -> {NAMES[k['to']]}: {k['cm3']} cm3 on {k['slices']} "
                                      f"slices (z {k['z_range'][0]}-{k['z_range'][1]}); shown where most of it is.",
                        "x": k["xy"][0], "y": k["xy"][1], "z": k["z"], "cm3": k["cm3"], "kind": "rule"})
    return out


def request(spots_path, req_path):
    its = items(json.loads(Path(spots_path).read_text()))
    req = []
    for it in its:
        for tag, extra in (("before", {}), ("after", {"labels_dir": f"data/annotation/cases/{it['case']}/final"})):
            req.append(dict({"case": it["case"], "view": "section", "z": it["z"], "center": [it["x"], it["y"]],
                             "half_mm": 25, "px_per_mm": 6, "title": f"{it['id']} {tag}"}, **extra))
    Path(req_path).write_text(json.dumps({"id": "r9changes", "items": req}))
    print(len(its), "items,", len(req), "renders")


def compose(spots_path, rq_dir, page_dir):
    from PIL import Image, ImageDraw

    its = items(json.loads(Path(spots_path).read_text()))
    page = Path(page_dir)
    (page / "img" / "changes").mkdir(parents=True, exist_ok=True)
    rec = json.loads((Path(rq_dir) / "done.json").read_text())
    ok = {x["i"]: x["ok"] for x in rec["items"]}
    out = []
    for n, it in enumerate(its):
        a, b = 2 * n, 2 * n + 1
        if not (ok.get(a) and ok.get(b)):
            print("no render for", it["id"])
            continue
        A = Image.open(Path(rq_dir) / f"{a:03d}.png").convert("RGB")
        B = Image.open(Path(rq_dir) / f"{b:03d}.png").convert("RGB")
        h = (A.size[1] - 16) // 2
        ct = A.crop((0, 16 + h, A.size[0], 16 + 2 * h))
        before = A.crop((0, 16, A.size[0], 16 + h))
        after = B.crop((0, 16, B.size[0], 16 + h))
        w = A.size[0]
        im = Image.new("RGB", (3 * w + 8, h + 18), "white")
        for k, (p, t) in enumerate(((ct, "CT"), (before, "before (26 Nov)"), (after, "after (round 9)"))):
            im.paste(p, (k * (w + 4), 18))
            ImageDraw.Draw(im).text((k * (w + 4) + 4, 3), t, fill="black")
        rel = f"img/changes/{it['id']}.jpg"
        im.save(page / rel, quality=88)
        out.append(dict({k: it[k] for k in ("case", "id", "title", "why", "x", "y", "z", "cm3")}, img=rel))
    (page / "changes.json").write_text(json.dumps({"changes": out}, indent=1))
    print(len(out), "changes ->", page / "changes.json")


if __name__ == "__main__":
    if sys.argv[1] == "request":
        request(sys.argv[2], sys.argv[3])
    else:
        compose(sys.argv[2], sys.argv[3], sys.argv[4])
