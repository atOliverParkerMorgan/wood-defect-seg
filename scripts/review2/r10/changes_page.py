"""Claude's changes of round 10 (against the release of 2026-12-01) for the review page (scripts/review2/build.py --changes): one item per manual edit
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
# rule changes shown although an edit has the same classes on the log: the edit covers a small part of them
# (DUB_36's cavity edit, 0.13 cm3, beside the 19 cm3 of air at the rotten core's edge that #140-#145 are about)
SHOWN_BESIDE_EDIT = {("DUB_36", 1, 3)}
SEAM = {"DUB_16", "DUB_17", "DUB_18", "DUB_21", "DUB_22", "DUB_30", "DUB_40"}


def rule_text(case, a, b):
    """(title, why) of a rule change on a log, or None for kinds not worth a review item."""
    if case == "DUB_36" and (a, b) == (1, 3):
        return ("Air at the edge of the rotten core is rot",
                "Your #140-#144 lie on clear air at the edge of the rotten core that the models had called healthy "
                "wood: the cavities of the decay. On DUB_36 the air within 4 mm of rot is Rot along the whole core, "
                "with its rim; your #145 is read as the decayed pocket where the star shakes meet (darkness judged on "
                "smoothed tissue, so the dark growth rings around it are not taken).")
    if case == "DUB_36" and (a, b) == (3, 5):
        return ("#116 deleted: the star shakes' junction is crack again",
                "You asked to delete #116 (Rot areas on the plane along the log through z1055). Its areas had made "
                "the junction of the star shakes near the second pith Rot; without it the junction is Crack, as your "
                "#139 drew it. This follows from the deletion: to keep part of it Rot, draw it again.")
    if case == "DUB_36" and (a, b) == (3, 1):
        return ("#116 deleted: the tissue its areas covered is wood",
                "The grey tissue that #116's areas had made Rot around the junction and the core is Healthy wood "
                "again, like the halo around the core rot elsewhere on this log; the clear air of the decay stays Rot. "
                "This follows from the deletion: to keep part of it Rot, draw it again.")
    if case == "DUB_36" and (a, b) == (5, 3):
        return ("Crack along the rot's edge is rot",
                "Your #142 traced the crack along the ring at the cavity's edge as Rot (a crack along the edge of rot is "
                "rot).")
    if (a, b) == (1, 6):
        return ("Hole or gallery the models called wood is insect",
                "Closed air that the models had called healthy wood now takes the same tests as any air in the log: a "
                "small closed hole or a gallery cut across (at the cambium) is Insect.")
    if (a, b) == (5, 6):
        return ("Crack remnant beside a pinned gallery is insect",
                "An insect pin acts within its reach along the log; the part of the crack piece beyond it stayed "
                "Crack, touching the new Insect. A touching pair of insect and crack is one object: the remnant (under 5 mm3) "
                "is Insect.")
    return None


def items(spots):
    edits = json.loads((REPO / "configs" / "edits.json").read_text())
    out = []
    idx0 = {n: i for i, n in enumerate(NAMES)}
    idx0["Insect"] = 6
    changed = {(c, k["from"], k["to"]) for c, ks in spots.items() for k in ks}
    for e in edits["edits"]:
        if e.get("id") in set(edits.get("undone", [])):
            continue
        to = idx0.get(str(e["to"]), e["to"])
        if not any((e["case"], idx0.get(str(f), f), to) in changed for f in e.get("from", [])):
            continue                                       # in the release of 2026-12-01 already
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
            if (case, k["from"], k["to"]) in covered and (case, k["from"], k["to"]) not in SHOWN_BESIDE_EDIT:
                continue                                   # the edit's own item shows it
            t = rule_text(case, k["from"], k["to"])
            if t is None or k["cm3"] < MIN_CM3:
                continue
            out.append({"case": case, "id": f"r10-{case}-{k['from']}to{k['to']}", "title": t[0],
                        "why": t[1] + f" {NAMES[k['from']]} -> {NAMES[k['to']]}: {k['cm3']} cm3 on {k['slices']} "
                                      f"slices (z {k['z_range'][0]}-{k['z_range'][1]}); shown where most of it is.",
                        "x": k["xy"][0], "y": k["xy"][1], "z": k["z"], "cm3": k["cm3"], "kind": "rule"})
    return out


def request(spots_path, req_path):
    its = items(json.loads(Path(spots_path).read_text()))
    req = []
    for it in its:
        # the render service caches volumes by the labels_dir string: a path not asked for before this rebuild
        for tag, extra in (("before", {"labels_dir": "data/release/final_labels_2026-12-01/logs"}),
                           ("after", {"labels_dir": f"data/annotation/cases/{it['case']}/final/../final/../final"})):
            req.append(dict({"case": it["case"], "view": "section", "z": it["z"], "center": [it["x"], it["y"]],
                             "half_mm": 25, "px_per_mm": 6, "title": f"{it['id']} {tag}"}, **extra))
    Path(req_path).write_text(json.dumps({"id": "r10changes", "items": req}))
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
        for k, (p, t) in enumerate(((ct, "CT"), (before, "before (1 Dec)"), (after, "after (round 10)"))):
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
