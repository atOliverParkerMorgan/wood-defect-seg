"""The user's pins as local corrections (review 2, 2026-10-27)."""
import json

import numpy as np

from wood_seg.annotation import pins as pm

SP = (0.8, 0.8, 0.5)
N, NZ = 120, 40
AIR, WOOD = -1000.0, -200.0


def _log(bark_mm=4.0):
    yy, xx = (np.mgrid[0:N, 0:N] - N / 2) * SP[0]
    r = np.hypot(yy, xx)
    inside = np.repeat((r < 40)[..., None], NZ, axis=2)
    ct = np.where(inside, WOOD, AIR).astype(np.float32)
    lab = np.where(inside, pm.WOOD, pm.BACKGROUND).astype(np.uint8)
    lab[np.repeat(((r >= 40 - bark_mm) & (r < 40))[..., None], NZ, axis=2)] = pm.BARK
    return ct, lab, inside, r


def _pin(x, y, z, target, n=1):
    return {"id": f"T-p{n}", "case": "T", "n": n, "x": x, "y": y, "z": z, "target": target, "created_at": str(n)}


def test_bark_and_wood_pins_move_the_line_locally():
    ct, lab, inside, r = _log()
    # a pin 6 mm deep at the top says bark; one 2 mm deep at the bottom says the bark there is wood
    top, bot = (60 - int(34 / 0.8), 60, 20), (60 + int(38 / 0.8), 60, 20)
    out, recs = pm.apply(lab, ct, inside, [_pin(*top, "Bark", 1), _pin(*bot, "Healthy wood", 2)], SP, 2, 6,
                         AIR, WOOD, -600.0)
    assert out[top] == pm.BARK and out[bot] == pm.WOOD and all(r["ok"] for r in recs)
    assert out[top[0], top[1], 20 + 10] == pm.WOOD                 # beyond half the frame spacing: unchanged
    assert out[60, 60 - int(34 / 0.8), 20] == pm.WOOD                # elsewhere around the log: unchanged


def test_hole_and_rot_pins_take_the_dark_piece():
    ct, lab, inside, r = _log()
    ct[50:53, 50:53, 18:23] = AIR                                    # a hole, labelled background
    lab[50:53, 50:53, 18:23] = pm.BACKGROUND
    lab[70:80, 70:80, 10:30] = pm.KNOT
    ct[72:78, 72:78, 10:30] = AIR + 0.6 * (WOOD - AIR)               # a dark, decayed centre in a knot
    out, recs = pm.apply(lab, ct, inside, [_pin(51, 51, 20, "Insect damage", 1), _pin(75, 75, 20, "Rot", 2)],
                         SP, 2, 6, AIR, WOOD, -600.0)
    assert (out[50:53, 50:53, 18:23] == pm.INSECT).all()
    assert (out[72:78, 72:78, 14:27] == pm.ROT).all() and out[71, 71, 20] == pm.KNOT


def test_a_pin_already_right_changes_nothing_and_targets_load(tmp_path):
    ct, lab, inside, r = _log()
    out, recs = pm.apply(lab, ct, inside, [_pin(60, 60, 20, "Healthy wood")], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out == lab).all() and recs[0]["rule"] == "already"
    (tmp_path / "pins_x.json").write_text(json.dumps({"pins": [_pin(1, 2, 3, "Rot"), dict(_pin(1, 2, 3, None), id="u")]}))
    assert [p["id"] for p in pm.load("T", tmp_path)] == ["T-p1"]
