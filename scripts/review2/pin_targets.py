"""The class each of the user's pins asks for: its "should be", or Claude's reading of its comment.

python scripts/review2/pin_targets.py PINS_DIR OUT.json
  PINS_DIR: the review page's db collection `pins` saved as one JSON per pin (ArtifactData list ... out_dir)
Writes {"exported_at", "pins": [pin + target + target_from]} for `annotation.pins`. Pins whose comment Claude could not
read as a class (cut off by the page's save bug of 2026-10-26, or not about a class) get no target and are listed.
"""
import json
import sys
from pathlib import Path

# comment -> class, by the start of the comment (the page saved some comments cut off: those are matched by case,
# frame, pin and the crops Claude looked at, 2026-10-27)
BY_TEXT = [
    ("This should be a knot the outer white ring", "Healthy wood",
     "the stripe under the bark is wood (the user's ruling of 2026-10-13; DUB_29 pin: 'outside ring is not knot')"),
    ("Healthy wood bark issues with dark wood", "Healthy wood", "the comment"),
    ("Helathy wood", "Healthy wood", "the comment"),
    ("again there is bark here but this should be healty wood", "Healthy wood", "the comment"),
    ("Seems like insect damage or rot not exactly a crack", "Insect damage", "the comment; the crops show round holes"),
    ("This is rot", "Rot", "the comment"),
    ("this is rot", "Rot", "the comment"),
    ("should be rot", "Rot", "the comment"),
    ("this is all obviously rot", "Rot", "the comment"),
    ("Missing a bit of rot", "Rot", "the comment"),
    ("insect dmamage should be larger", "Insect damage", "the comment"),
    ("bark", "Bark", "the comment"),
    ("This should be b", "Bark", "the comment, cut off ('This should be b[ark]')"),
    ("THIS IS THE CORREC", "Bark", "the comment, cut off ('this is the correct [bark]'): a confirmation"),
    ("outside ring is not knot", "Healthy wood", "the comment"),
]
# cut-off comments read from the crops: (case, pin number) -> class
BY_PIN = {
    ("DUB_2", 1): ("Healthy wood", "cut off ('This shou[ld]'), the same stripe as the user's other DUB_2 knot pins"),
    ("DUB_2", 29): ("Bark", "the comment '4': the Bark key typed into the note (the page focused the note until 2026-10-28)"),
    ("DUB_4", 5): ("Healthy wood", "cut off ('again'), the same as the user's next pins on frame 24"),
    ("DUB_13", 5): ("Crack", "cut off ('Missing'): the mouth of the wide split at the surface is Background"),
    ("DUB_13", 6): ("Crack", "cut off ('Missing it u'): the same split, frame 36"),
    ("DUB_13", 7): ("Crack", "cut off ('This'): a radial crack through the bark, labelled Bark"),
    ("DUB_13", 8): ("Crack", "cut off ('Th'): the same crack, frame 29"),
    ("DUB_13", 10): ("Crack", "cut off ('crack ar'): a thin crack inside the knot"),
    ("DUB_13", 11): ("Crack", "cut off ('Crac'): the same crack"),
    ("DUB_14", 2): ("Insect damage", "cut off ('Not '): a round hole labelled crack"),
    ("DUB_14", 5): ("Insect damage", "cut off ('Seems like '), as the user's next pins"),
    ("DUB_17", 5): ("Rot", "cut off ('this sho'): crack in a rotten knot seam"),
    ("DUB_23", 23): ("Rot", "cut off ('this shou'): crack specks inside the hollow knot"),
    ("DUB_24", 3): ("Knot", "cut off ('this big part is a contin'): the bulge continues the knot"),
    ("DUB_24", 4): ("Knot", "cut off ('agao'): the same bulge"),
    ("DUB_36", 18): ("Rot", "cut off ('same a'), as the user's pin before it (crack -> rot)"),
    ("DUB_36", 89): ("Knot", "the comment 'this is knot review and fix in all other frames' (2026-11-14): the area is "
                            "a knot; `pins.grow_knot` follows it along the log"),
}

# a part of a drawn pin read as another class than the pin's (by its place and grey; the user can overturn it)
BY_PART = {
    ("DUB_13", 16): ({0: "Bark", 1: "Bark", 2: "Bark", 3: "Bark"},
                     "parts 0-3 run along the outer surface 0-4 mm deep and are darker than the wood (bark's grey), where "
                     "the user's areas #14/#15 on the two frames before ask for bark; a knot is not a band along the "
                     "surface. Part 4 (8 mm deep, bright, beside a knot) stays Knot"),
}

# how far along the log a pin's drawing reaches, where its note says more than its frame: (case, pin number) ->
# (the first slice, the reading); `pins.layer_hints` reads `z_from`
BY_REACH = {
    ("DUB_10", 16): (581, "'missed on the couple of last frames', on the last frame (36, z598): frame 35 (z581) too, "
                          "where the labels have no bark on the same stretch"),
}


# Claude's reading of a Rot click on diffuse decay (round 10, 2026-12-02): (case, pin number) -> (smoothing in mm of
# the CT the darkness is judged on, tissue only, the reading). The click's rule takes the tissue darker than wood within
# R_ROT_MM; around DUB_36 #145 that was every dark earlywood band within 10 mm (rot in rings, 3.4 cm3), and the star
# shake's arms near the junction, which the author drew as crack two frames before (#139). The author asked for #145 to
# be double-checked ("seems off"): the CT shows a decayed pocket at the shakes' junction (mottled, the rings broken
# beside the open junction, about 15 mm across over z1290-1350 in the plane along the log), so the click is read as
# that pocket: darkness on the CT smoothed over 1.5 mm (the rings average out, the pocket stays dark), tissue only.
BY_ROT = {
    ("DUB_36", 145): (1.5, True, "the decayed pocket at the star shake's junction, not the dark growth rings around "
                                 "it; the shakes stay crack as #139 drew them"),
}

# pins whose note asks for the fix elsewhere in the log, read as the page's "same problem elsewhere in this log"
# (`scope: "log"`; `pins.grow_knot` follows a knot drawn so along the log)
# DUB_36 #89 ('this is knot review and fix in all other frames') was read so in round 5 and taken back: beside the
# decay the tissue it marks is barely brighter than the wood, and the grow came out as speckled discs over 100 slices
BY_SCOPE = {}


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    pins, unread = [], []
    for f in sorted(src.glob("*.json")):
        d = json.loads(f.read_text())
        p = d.get("data", d)
        p = {k: p[k] for k in ("id", "case", "n", "frame", "view", "x", "y", "z", "row", "col", "label_new",
                               "label_before", "should_be", "comment", "created_at", "updated_at", "release", "stroke",
                               "parts", "scope", "plane") if k in p}
        tgt, why = None, None
        if p.get("should_be"):
            tgt, why = p["should_be"], "should be"
        elif (p["case"], p["n"]) in BY_PIN:
            tgt, why = BY_PIN[(p["case"], p["n"])]
        else:
            c = (p.get("comment") or "").strip()
            for start, cls, reason in BY_TEXT:
                if c and c.startswith(start):
                    tgt, why = cls, reason
                    break
        if tgt is None:
            unread.append(p)
        p["target"], p["target_from"] = tgt, why
        if (p["case"], p["n"]) in BY_PART and p.get("parts"):
            per, why_part = BY_PART[(p["case"], p["n"])]
            p["parts"] = [dict(q, target=per[i]) if i in per else q for i, q in enumerate(p["parts"])]
            p["part_target_from"] = why_part
        if (p["case"], p["n"]) in BY_SCOPE and not p.get("scope"):
            p["scope"], p["scope_from"] = "log", BY_SCOPE[(p["case"], p["n"])]
        if (p["case"], p["n"]) in BY_ROT:
            p["rot_smooth_mm"], p["rot_tissue_only"], p["rot_from"] = BY_ROT[(p["case"], p["n"])]
        if (p["case"], p["n"]) in BY_REACH:
            p["z_from"], p["reach_from"] = BY_REACH[(p["case"], p["n"])]
        pins.append(p)
    doc = {"exported_at": max(p.get("updated_at", "") for p in pins), "source": "review page db collection pins",
           "pins": pins}
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    print(len(pins), "pins,", sum(p["target"] is not None for p in pins), "with a target;", len(unread), "without:")
    for p in unread:
        print("  ", p["case"], p["frame"], p["n"], p["label_new"], repr(p.get("comment", "")))


if __name__ == "__main__":
    main()
