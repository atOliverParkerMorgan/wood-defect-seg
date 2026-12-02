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


def test_a_pin_the_author_deleted_is_not_loaded_from_any_export(tmp_path):
    # 2026-12-02: the author asked to delete DUB_36 #116; every export since 2026-11-14 holds it
    for name in ("pins_a.json", "pins_b.json"):
        (tmp_path / name).write_text(json.dumps({"pins": [_pin(1, 2, 3, "Rot", 1), _pin(4, 5, 6, "Rot", 2)]}))
    gone = tmp_path / "deleted.json"
    gone.write_text(json.dumps({"deleted": [{"id": "T-p2", "case": "T", "n": 2}]}))
    assert [p["id"] for p in pm.load("T", tmp_path, deleted=gone)] == ["T-p1"]
    assert len(pm.load("T", tmp_path, deleted=tmp_path / "none.json")) == 2


def test_an_insect_pin_beside_a_crack_leaves_the_crack_and_a_crack_pin_in_a_knot_finds_its_thin_crack():
    ct, lab, inside, r = _log()
    lab[30:90, 58:61, 10:30] = pm.CRACK                              # a crack ...
    ct[30:90, 59, 10:30] = AIR
    out, recs = pm.apply(lab, ct, inside, [_pin(60, 64, 20, "Insect damage")], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out[30:90, 58:61, 10:30] == pm.CRACK).all()              # ... an insect pin next to it does not take it
    ct2, lab2, inside2, r2 = _log()
    lab2[40:80, 40:80, :] = pm.KNOT
    ct2[40:80, 40:80, :] = WOOD + 200                                # a bright knot ...
    ct2[45:75, 60, 10:30] = WOOD + 200 - 0.5 * (WOOD - AIR)          # ... with a thin crack only as dark as wood
    out2, recs2 = pm.apply(lab2, ct2, inside2, [_pin(60, 60, 20, "Crack")], SP, 2, 6, AIR, WOOD, -600.0)
    assert recs2[0]["ok"] and (out2[54:67, 60, 15:25] == pm.CRACK).all() and out2[60, 55, 20] == pm.KNOT


def test_a_bark_pin_on_a_loose_plate_takes_the_plate():
    ct, lab, inside, r = _log()
    rows, cols = np.mgrid[0:N, 0:N]
    plate = np.repeat(((r >= 42) & (r < 44) & (np.abs(cols - 60) < 6) & (rows < 60))[..., None], NZ, axis=2)
    ct[plate] = -350.0
    pts = np.argwhere(plate[..., 20])
    x, y = pts[np.argmin(((pts - pts.mean(0)) ** 2).sum(1))]
    out, recs = pm.apply(lab, ct, inside, [_pin(int(x), int(y), 20, "Bark")], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out[..., 20][plate[..., 20]] == pm.BARK).all() and recs[0]["ok"]


def test_a_crack_pin_on_a_faint_line_traces_it_to_the_crack():
    ct, lab, inside, r = _log()
    ct[30:55, 60, :] = AIR                                           # an open crack ...
    lab[30:55, 59:62, :] = pm.CRACK
    ct[55:66, 60, :] = WOOD - 0.15 * (WOOD - AIR)                    # ... going on 8 mm as a line barely darker than wood
    out, recs = pm.apply(lab, ct, inside, [_pin(64, 60, 20, "Crack")], SP, 2, 6, AIR, WOOD, -600.0)
    assert recs[0]["ok"] and not recs[0].get("patch") and (out[55:65, 60, 14:27] == pm.CRACK).all()
    assert (out[55:66, 56, 20] == pm.WOOD).all() and out[64, 60, 0] == pm.WOOD


def test_a_crack_pin_in_an_open_split_takes_the_air_of_its_mouth_only():
    ct, lab, inside, r = _log()
    notch = np.repeat(((np.abs(np.mgrid[0:N, 0:N][1] - 60) <= 2) & (np.mgrid[0:N, 0:N][0] < 14))[..., None], NZ, axis=2)
    ct[notch], lab[notch], inside[notch] = AIR, pm.BACKGROUND, False   # a split open to the outside at the top
    out, recs = pm.apply(lab, ct, inside, [_pin(12, 60, 20, "Crack")], SP, 2, 6, AIR, WOOD, -600.0)
    assert recs[0]["ok"] and out[12, 60, 20] == pm.CRACK
    assert out[12, 64, 20] == pm.BARK and out[8, 60, 20] == pm.BACKGROUND   # beyond its mouth: air


def test_a_pin_no_rule_can_satisfy_gets_a_small_patch():
    ct, lab, inside, r = _log()
    bark = (60 - int(38.5 / 0.8), 60, 20)
    out, recs = pm.apply(lab, ct, inside, [_pin(*bark, "Rot")], SP, 2, 6, AIR, WOOD, -600.0)
    assert recs[0]["ok"] and recs[0]["patch"] and (out != lab).sum() <= 27


def test_a_background_pin_on_a_faint_gap_takes_the_gap():
    ct, lab, inside, r = _log()
    gap = np.repeat(((r >= 37.6) & (r < 38.4))[..., None], NZ, axis=2)  # bark lifted off the wood: a faint gap
    ct[gap] = WOOD - 0.3 * (WOOD - AIR)
    x, y = 60 - int(38 / 0.8), 60
    out, recs = pm.apply(lab, ct, inside, [_pin(x, y, 20, "Background")], SP, 2, 6, AIR, WOOD, -600.0)
    assert recs[0]["ok"] and not recs[0].get("patch") and out[x, y, 20] == pm.BACKGROUND


def test_a_stroke_is_its_points():
    ct, lab, inside, r = _log()
    ct[40:80, 60, :] = AIR                                           # a crack labelled wood
    stroke = [[x, 60] for x in range(42, 79)]
    pin = dict(_pin(42, 60, 20, "Crack"), stroke=stroke)
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    assert len(recs) == 19 and all(r["ok"] and r["stroke_of"] == "T-p1" for r in recs)
    assert (out[42:79, 60, 20] == pm.CRACK).all()


def test_an_area_is_its_outline_and_inside():
    # a square drawn 30..40 x 50..60, left open by a few voxels: the closing run and the inside fill, nothing outside
    ring = [[x, 50] for x in range(30, 41)] + [[40, y] for y in range(51, 61)] + [[x, 60] for x in range(39, 29, -1)] \
        + [[30, y] for y in range(59, 54, -1)]
    xs, ys = pm.area(ring)
    got = set(zip(xs.tolist(), ys.tolist()))
    assert got == {(x, y) for x in range(30, 41) for y in range(50, 61)}


def test_a_pin_with_a_line_and_an_area_rules_the_line_and_paints_the_area():
    ct, lab, inside, r = _log()
    ct[40:80, 60, :] = AIR                                           # a crack labelled wood
    circle = [[int(round(70 + 8 * np.cos(a))), int(round(40 + 8 * np.sin(a)))] for a in np.linspace(0, 2 * np.pi, 60)]
    pin = dict(_pin(42, 60, 20, "Crack"), parts=[{"pts": [[x, 60] for x in range(42, 79)], "fill": False},
                                                {"pts": circle, "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    fill = [q for q in recs if q["rule"] == "fill"]
    assert len(fill) == 1 and fill[0]["ok"] and fill[0]["fill_of"] == "T-p1" and fill[0]["id"] == "T-p1#1"
    lines = [q for q in recs if q["rule"] != "fill"]
    assert len(lines) == 19 and all(q["ok"] and q["stroke_of"] == "T-p1" and "#0." in q["id"] for q in lines)
    assert (out[42:79, 60, 20] == pm.CRACK).all()
    gx, gy = np.mgrid[0:N, 0:N]
    d2 = (gx - 70) ** 2 + (gy - 40) ** 2
    # sound wood inside the circle: nothing in the CT to follow, so only the pin's slice takes the class
    assert (out[d2 <= 7 ** 2][:, 20] == pm.CRACK).all()
    assert (out[d2 <= 7 ** 2][:, [14, 26]] == pm.WOOD).all()
    ring = (d2 >= 10 ** 2) & (d2 <= 14 ** 2)
    assert (out[ring][:, 20] == lab[ring][:, 20]).all()              # nor outside the circle


def test_an_insect_area_drawn_loosely_takes_the_hole_and_its_rim_only():
    ct, lab, inside, r = _log()
    ct[69:72, 39:42, 17:24] = AIR                                    # a 3 x 3 voxel hole, 7 slices long
    lab[69:72, 39:42, 17:24] = pm.BACKGROUND
    circle = [[int(round(70 + 7 * np.cos(a))), int(round(40 + 7 * np.sin(a)))] for a in np.linspace(0, 2 * np.pi, 60)]
    pin = dict(_pin(70, 40, 20, "Insect damage"), parts=[{"pts": circle, "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    assert recs[0]["ok"] and recs[0]["rule"] == "fill"
    assert (out[69:72, 39:42, 17:24] == pm.INSECT).all()             # the hole
    assert (out[68:73, 38:43, 20] == pm.INSECT).all()               # its one-voxel rim
    assert out[70, 45, 20] == pm.WOOD and out[75, 40, 20] == pm.WOOD  # the rest of the circle stays wood
    assert (out[69:72, 39:42, [15, 25]] == pm.WOOD).all()            # beyond the hole along the log too


def test_a_wood_area_overshooting_into_air_and_bark_changes_neither():
    ct, lab, inside, r = _log()
    lab[106:109, 58:63, :] = pm.KNOT                                 # a knot speck under the bark (r about 47 voxels)
    box = [[100, 50], [115, 50], [115, 70], [100, 70]]                # over the speck, the bark and the air outside
    pin = dict(_pin(107, 60, 20, "Healthy wood"), parts=[{"pts": box, "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out[106:109, 58:63, 14:27] == pm.WOOD).all()             # the knot speck, its slice and 6 each way
    sel = (lab[100:116, 50:71, 20] == pm.BACKGROUND)
    assert (out[100:116, 50:71, 20][sel] == pm.BACKGROUND).all()     # the air stays air
    sel = (lab[100:116, 50:71, 20] == pm.BARK)
    assert (out[100:116, 50:71, 20][sel] == pm.BARK).all()           # the bark is the bark layer's


def test_a_drawn_bark_line_is_the_layers_and_its_points_in_the_air_get_no_patch():
    # DUB_4 #23/#24: bark lines drawn a little into the wood and out into the air; the bark layer takes the line
    # (bark.refine hints), the point rules made a speckle of bark in the wood and 3 x 3 x 3 patches in the air
    ct, lab, inside, r = _log()
    line = [[x, 60] for x in range(60 - int(46 / 0.8), 60 - int(33 / 0.8))]   # from the air (46 mm) to 33 mm deep
    pin = dict(_pin(line[0][0], 60, 20, "Bark"), parts=[{"pts": line, "fill": False}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out == lab).all()
    assert not any(q.get("patch") or q.get("fallback") for q in recs)


def test_a_drawn_knot_line_takes_the_bright_tissue_along_it_and_under_the_bark_too():
    # DUB_15 #11/#12: knot lines grew knot 12 mm round every point; DUB_13 #16: a knot line drawn on knots in the bark
    ct, lab, inside, r = _log()
    ct[40:80, 60, :] = WOOD + 150.0                                  # a thin knot, labelled wood
    ct[40:80, 66:70, :] = WOOD + 150.0                               # a bright band 5 mm beside it
    ct[60, 61:66, :] = WOOD + 150.0                                  # joined to the knot
    ct[60 - int(39 / 0.8), 58:63, :] = WOOD + 150.0                  # a knot in the bark
    knot = dict(_pin(42, 60, 20, "Knot", 1), parts=[{"pts": [[x, 60] for x in range(42, 79)], "fill": False}])
    bark = dict(_pin(60 - int(39 / 0.8), 58, 20, "Knot", 2),
                parts=[{"pts": [[60 - int(39 / 0.8), y] for y in range(58, 63)], "fill": False}])
    out, recs = pm.apply(lab, ct, inside, [knot, bark], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out[42:79, 60, 20] == pm.KNOT).all() and all(q["ok"] for q in recs)
    assert (out[40:80, 67:70, 20] == pm.WOOD).all()                  # the band beyond LINE_R_MM stays wood
    assert (out[60 - int(39 / 0.8), 58:63, 20] == pm.KNOT).all()
    click = _pin(42, 60, 20, "Knot")
    old, _ = pm.apply(lab, ct, inside, [click], SP, 2, 6, AIR, WOOD, -600.0)
    assert (old[40:80, 67:70, 20] == pm.KNOT).any()                  # a click keeps its 12 mm


def _wedge(ct, lab, inside, dim=-650.0):
    """A crack open to the top surface through a wedge of dim tissue the log's mask leaves out (DUB_16 #35/#46/#47):
    the wedge (8 mm each side of the crack, 12 voxels deep) Background, the crack's air in it Background, deeper Crack."""
    xx, yy = np.mgrid[0:N, 0:N]
    wedge = np.repeat(((np.abs(yy - 60) <= 10) & (xx < 22))[..., None], NZ, axis=2) & inside
    gap = np.repeat(((np.abs(yy - 60) <= 1) & (xx < 34))[..., None], NZ, axis=2) & inside
    ct[wedge], lab[wedge], inside[wedge] = dim, pm.BACKGROUND, False
    ct[gap] = AIR
    lab[gap & wedge] = pm.BACKGROUND
    lab[gap & ~wedge] = pm.CRACK
    return wedge, gap


def test_a_drawn_crack_line_to_the_surface_takes_the_air_of_its_mouth_but_not_the_dim_tissue_beside_it():
    ct, lab, inside, r = _log()
    wedge, gap = _wedge(ct, lab, inside)
    line = dict(_pin(30, 60, 20, "Crack"), parts=[{"pts": [[x, 60] for x in range(30, 10, -1)], "fill": False}])
    out, recs = pm.apply(lab, ct, inside, [line], SP, 2, 6, AIR, WOOD, -600.0)
    mouth = gap[..., 20] & wedge[..., 20] & (r < 39.0)
    assert (out[..., 20][mouth] == pm.CRACK).all()                   # the mouth's air, inside the outline
    assert (out[wedge & ~gap] == pm.BACKGROUND).all()                # the dim tissue beside it is not crack
    assert out[8, 60, 20] == pm.BACKGROUND                            # beyond the surface: air
    click = _pin(12, 60, 20, "Crack")                                 # a click keeps its 6 mm window
    _, rc = pm.apply(lab, ct, inside, [click], SP, 2, 6, AIR, WOOD, -600.0)
    assert rc[0]["voxels"] == 0


def test_a_drawn_crack_line_on_a_mouth_already_crack_still_takes_the_air_beside_it():
    # round 4 (2026-11-12): `background.crack_mouths` makes the middle of a mouth Crack before the pins, so a line drawn
    # on it found its point already Crack and left the rest of the mouth it drew Background (DUB_13 #5/#20, 0.8 cm3)
    ct, lab, inside, r = _log()
    xx, yy = np.mgrid[0:N, 0:N]
    vee = np.repeat(((np.abs(yy - 60) <= 5 - (xx - 10) // 3) & (xx >= 10) & (xx < 22))[..., None], NZ, axis=2)
    gap = np.repeat(((np.abs(yy - 60) <= 1) & (xx >= 10) & (xx < 34))[..., None], NZ, axis=2)
    ct[vee | gap], inside[vee] = AIR, False
    lab[vee] = pm.BACKGROUND
    lab[gap] = pm.CRACK                                              # the rule's mouth: the crack's width
    line = dict(_pin(30, 60, 20, "Crack"), parts=[{"pts": [[x, 60] for x in range(30, 10, -1)], "fill": False}])
    out, recs = pm.apply(lab, ct, inside, [line], SP, 2, 6, AIR, WOOD, -600.0)
    drawn = vee[..., 20] & (np.abs(yy - 60) <= 3) & (r < 40.0)       # the drawn mouth within LINE_R_MM, inside
    assert (out[..., 20][drawn] == pm.CRACK).all()
    assert (out[..., 20][~vee[..., 20] & ~gap[..., 20]] == lab[..., 20][~vee[..., 20] & ~gap[..., 20]]).all()
    assert out[8, 60, 20] == pm.BACKGROUND                            # beyond the surface: air
    assert all(q["ok"] for q in recs)


def test_a_wood_area_takes_the_dim_tissue_joined_to_the_log_that_the_mask_leaves_out():
    ct, lab, inside, r = _log()
    wedge, gap = _wedge(ct, lab, inside)
    box = [[8, 49], [22, 49], [22, 59], [8, 59]]                      # the wedge's left half, out into the air
    pin = dict(_pin(15, 54, 20, "Healthy wood"), parts=[{"pts": box, "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    sel = wedge[8:23, 49:59, 20] & ~gap[8:23, 49:59, 20]
    assert (out[8:23, 49:59, 20][sel] == pm.WOOD).all()              # the dim tissue
    air = lab[8:23, 49:59, 20] == pm.BACKGROUND
    assert (out[8:23, 49:59, 20][air & ~sel] == pm.BACKGROUND).all()  # the air outside stays air
    assert out[15, 66, 20] == pm.BACKGROUND                           # the wedge beyond the drawing


def test_the_drawings_read_the_labels_without_the_crack_mouths_and_the_mouths_come_back_where_they_left_air():
    # round 4: `background.crack_mouths` runs before the pins; on DUB_16 it made the dim wedge the user had painted
    # wood (#34) Crack, which a wood area does not take, and a wood line's points that slipped into the mouth's air
    # erased the crack around them. The pins now see the labels as before the mouths.
    ct, lab, inside, r = _log()
    wedge, gap = _wedge(ct, lab, inside)
    mouths = (wedge | gap) & (lab == pm.BACKGROUND) & (ct < -600.0)  # the mouth rule took the wedge's dim voxels and air
    with_mouths = lab.copy()
    with_mouths[mouths] = pm.CRACK
    box = [[8, 49], [22, 49], [22, 59], [8, 59]]
    area = dict(_pin(15, 54, 20, "Healthy wood", 1), parts=[{"pts": box, "fill": True}])
    line = dict(_pin(12, 61, 20, "Healthy wood", 2), parts=[{"pts": [[12, 61], [14, 61]], "fill": False}])
    out, recs = pm.apply(with_mouths, ct, inside, [area, line], SP, 2, 6, AIR, WOOD, -600.0, mouths=mouths)
    ref, ref_recs = pm.apply(lab, ct, inside, [area, line], SP, 2, 6, AIR, WOOD, -600.0)
    sel = wedge[8:23, 49:59, 20] & ~gap[8:23, 49:59, 20]
    assert (out[8:23, 49:59, 20][sel] == pm.WOOD).all()              # the painted wedge is wood, as without mouths
    assert (out[gap] == pm.CRACK).all()                               # the crack's air, the line's points included
    assert ((out == ref) | (mouths & (ref == pm.BACKGROUND))).all()  # the rest as without mouths
    assert [q["rule"] for q in recs] == [q["rule"] for q in ref_recs]
    assert recs[-1]["ok_by_rules"] == (with_mouths[12, 61, 20] == pm.WOOD)


def test_a_bark_area_takes_the_wood_the_layer_calls_bark_and_no_other():
    # DUB_13 #16: on a log split in two, `background` gave the split-off half's layer bark back to wood, under the
    # user's bark area; the layer (moved by the area, `bark.refine`) and the area agree there
    ct, lab, inside, r = _log()
    layer = np.where(inside, 1, 0).astype(np.uint8)
    layer[(r >= 40 - 8.0) & (r < 40)] = 2                            # the layer's bark, 8 mm (the area's bottom)
    box = [[10, 50], [24, 50], [24, 70], [10, 70]]                    # 8 mm and a little more under the top surface
    pin = dict(_pin(14, 60, 20, "Bark"), parts=[{"pts": box, "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0, layer=layer)
    sel = np.zeros((N, N), bool)
    sel[pm.area(box)] = True
    assert (out[..., 20][sel & (layer[..., 20] == 2)] == pm.BARK).all()   # the 4 mm the labels missed
    assert (out[..., 20][sel & (layer[..., 20] == 1)] == pm.WOOD).all()   # the overshoot below the layer stays wood
    assert (out[..., 20][~sel & (layer[..., 20] == 2) & (lab[..., 20] == pm.WOOD)] == pm.WOOD).all()   # off the area
    out2, _ = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out2 == lab).all()                                        # without a layer, wood is the layer's


def test_layer_hints_reach_half_each_way_and_down_to_z_from(tmp_path):
    # DUB_10 #16 "the outer bark here is missed on the couple of last frames": drawn on the last frame, read from the
    # frame before it too (`z_from`, scripts/review2/pin_targets.py BY_REACH)
    line = [{"pts": [[5, 5], [6, 5], [7, 5]], "fill": False}]
    one = dict(_pin(5, 5, 30, "Bark", 1), view="x", parts=line)
    two = dict(_pin(5, 5, 30, "Bark", 2), view="x", parts=line, z_from=20)
    (tmp_path / "pins_x.json").write_text(json.dumps({"pins": [one]}))
    assert sorted(pm.layer_hints("T", 3, 40, tmp_path)) == list(range(27, 34))
    (tmp_path / "pins_x.json").write_text(json.dumps({"pins": [two]}))
    assert sorted(pm.layer_hints("T", 3, 40, tmp_path)) == list(range(17, 34))


def _radial_pin(n, target, parts, theta=90.0, cx=60, cy=60):
    """A drawing on the page's plane along the log at *theta* through (cx, cy): points [s, z] on the plane."""
    z0 = parts[0]["pts"][0][1]
    return dict(_pin(cx, cy, z0, target, n), view="radial", plane={"a": int(theta / 11.25), "theta": theta,
                                                                    "cx": cx, "cy": cy}, parts=parts)


def test_a_line_on_a_plane_along_the_log_is_its_voxels_with_their_own_slices():
    pin = _radial_pin(1, "Crack", [{"pts": [[10, 5], [10, 6], [11, 7], [12, 8]], "fill": False}])
    pts = pm.points(pin)
    assert [(q["x"], q["y"], q["z"]) for q in pts] == [(60, 70, 5), (60, 71, 7), (60, 72, 8)]   # theta 90: x = cx, y = cy + s
    assert all(q["line"] and q["radial"] for q in pts)
    flat = _radial_pin(2, "Crack", [{"pts": [[-5, 3], [7, 3]], "fill": False}], theta=0.0)
    assert [(q["x"], q["y"]) for q in pm.points(flat)] == [(55, 60), (67, 60)]                  # theta 0: y = cy, x = cx + s


def test_an_area_on_a_plane_along_the_log_paints_a_slab_3_mm_across_it_over_its_own_slices():
    ct, lab, inside, r = _log()
    ct[45:75, 50:70, :] = WOOD + 150.0                                # a bright patch, labelled wood
    box = ([[s_, 12] for s_ in range(-8, 9)] + [[8, z] for z in range(13, 27)]          # the outline pixel by pixel,
           + [[s_, 26] for s_ in range(7, -9, -1)] + [[-8, z] for z in range(25, 12, -1)])   # as the page sends it
    pin = _radial_pin(1, "Knot", [{"pts": box, "fill": True}])            # s -8..8 (y 52..68), slices 12..26, x = 60
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    w = int(round(pm.RADIAL_W_MM / SP[0]))                            # 4 voxels each way
    assert recs[0]["ok"] and recs[0]["rule"] == "fill"
    assert (out[60 - w:60 + w + 1, 52:69, 12:27] == pm.KNOT).all()   # the slab
    assert (out[60 - w - 2, 52:69, 12:27] == pm.WOOD).all() and (out[60 + w + 2, 52:69, 12:27] == pm.WOOD).all()
    assert (out[55:66, 52:69, [10, 28]] == pm.WOOD).all()             # nothing beyond its slices


def test_a_knot_line_on_a_plane_reaches_only_a_little_along_the_log_from_its_ends():
    ct, lab, inside, r = _log()
    ct[58:63, 58:63, :] = WOOD + 150.0                                # a thin bright rod along the log
    pin = _radial_pin(1, "Knot", [{"pts": [[0, z] for z in range(15, 25)], "fill": False}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 20, AIR, WOOD, -600.0)   # a click would reach 20 slices
    assert (out[60, 60, 15:25] == pm.KNOT).all() and all(q["ok"] for q in recs)
    k = int(round(pm.LINE_R_MM / SP[2]))
    assert out[60, 60, 24 + k + 2] == pm.WOOD and out[60, 60, 15 - k - 2] == pm.WOOD


def test_bark_drawn_on_a_plane_along_the_log_hints_the_slices_it_crosses_beside_the_plane(tmp_path):
    line = {"pts": [[40, 10], [40, 20], [38, 30]], "fill": False}     # the bark line 40 voxels out, slices 10..30
    area = {"pts": [[44, 12], [50, 12], [50, 16], [44, 16]], "fill": True}
    pin = _radial_pin(1, "Bark", [line, area], theta=0.0)
    (tmp_path / "pins_x.json").write_text(json.dumps({"pins": [pin]}))
    h = pm.layer_hints("T", 9, 40, tmp_path, zooms=SP)
    assert sorted(h) == list(range(10, 31))                          # every slice between its ends, no frame reach
    T, fill, xs, ys = h[20][0]
    w = int(round(pm.RADIAL_W_MM / SP[0]))
    assert T == pm.BARK and not fill and set(xs) == {100} and set(ys) == set(range(60 - w, 61 + w))
    assert [f for _, f, _, _ in h[14]] == [False, True] and 30 in h and not h.get(31)


# ---- round 5 (2026-11-14): a drawn knot grows along the log (DUB_36 #89 "fix in all other frames") ---------------------
def _knot_log():
    """A log with a bright knot 4 mm across along slices 5-34 at (60, 75), all labelled Healthy wood."""
    ct, lab, inside, r = _log()
    yy, xx = np.mgrid[0:N, 0:N]
    disc = np.hypot(yy - 60, xx - 75) * SP[0] <= 4.0
    ct[..., 5:35][disc] = WOOD + 250
    return ct, lab, inside, r, disc


def _square(cx, cy, h):
    return [[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]]


def test_a_knot_area_grows_along_the_log():
    ct, lab, inside, r, disc = _knot_log()
    pin = dict(_pin(60, 75, 20, "Knot"), scope="log", parts=[{"pts": _square(60, 75, 4), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 3, AIR, WOOD, -600.0)
    assert (out[..., 5:35][disc] == pm.KNOT).all()                     # all 30 slices, far beyond the area's reach
    assert (out[..., :5][disc] == pm.WOOD).all() and (out[..., 35:][disc] == pm.WOOD).all()


def test_a_knot_area_grows_only_through_the_knot():
    ct, lab, inside, r, disc = _knot_log()
    ring = (np.abs(r - 12.0) <= 0.6)                                   # a bright latewood ring through the knot
    ct[ring] = WOOD + 250
    pin = dict(_pin(60, 75, 20, "Knot"), scope="log", parts=[{"pts": _square(60, 75, 4), "fill": True}])
    out, _ = pm.apply(lab, ct, inside, [pin], SP, 2, 3, AIR, WOOD, -600.0)
    yy, xx = np.mgrid[0:N, 0:N]
    far = ring[..., 0] & (np.hypot(yy - 60, xx - 75) * SP[0] > pm.KNOT_GROW_MM)
    assert (out[..., 5:35][far] == pm.WOOD).all()
    assert (out[..., 5:35][disc] == pm.KNOT).all()
    assert (out[..., :5][ring[..., 0]] == pm.WOOD).all() and (out[..., 35:][ring[..., 0]] == pm.WOOD).all()


def test_a_knot_pin_for_the_whole_log_grows_along_it():
    ct, lab, inside, r, disc = _knot_log()
    out, _ = pm.apply(lab, ct, inside, [dict(_pin(60, 75, 20, "Knot"), scope="log")], SP, 2, 3, AIR, WOOD, -600.0)
    assert (out[..., 5:35][disc] == pm.KNOT).all()
    out1, _ = pm.apply(lab, ct, inside, [_pin(60, 75, 20, "Knot")], SP, 2, 3, AIR, WOOD, -600.0)
    assert (out1[..., 5:10][disc] == pm.WOOD).all()                    # a plain click reaches its frame only


def test_a_knot_area_over_plain_wood_does_not_grow():
    ct, lab, inside, r = _log()                                         # no knot: the area is drawn on wood
    pin = dict(_pin(60, 75, 20, "Knot"), scope="log", parts=[{"pts": _square(60, 75, 4), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 3, AIR, WOOD, -600.0)
    assert recs[0].get("grown", 0) == 0
    assert (out[..., :16] != pm.KNOT).all() and (out[..., 25:] != pm.KNOT).all()


def test_a_knot_grow_stops_where_the_bright_tissue_widens():
    ct, lab, inside, r, disc = _knot_log()
    yy, xx = np.mgrid[0:N, 0:N]
    big = np.hypot(yy - 60, xx - 75) * SP[0] <= 12.0                  # from slice 30 a bright patch 24 mm across
    ct[..., 30:][big] = WOOD + 250
    pin = dict(_pin(60, 75, 20, "Knot"), scope="log", parts=[{"pts": _square(60, 75, 4), "fill": True}])
    out, _ = pm.apply(lab, ct, inside, [pin], SP, 2, 3, AIR, WOOD, -600.0)
    assert (out[..., 5:30][disc] == pm.KNOT).all()
    assert (out[..., 30:][big & ~disc] == pm.WOOD).all()


def test_a_knot_area_grows_only_when_asked_and_not_beyond_the_reach():
    ct, lab, inside, r, disc = _knot_log()
    pin = dict(_pin(60, 75, 20, "Knot"), parts=[{"pts": _square(60, 75, 4), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 3, AIR, WOOD, -600.0)
    assert "grown" not in recs[0] and (out[..., :17][disc] == pm.WOOD).all()     # a local fix stays local
    sp = (0.8, 0.8, 4.0)                                                 # slices 4 mm apart: 40 mm is 10 slices
    pin2 = dict(pin, scope="log")
    out2, _ = pm.apply(lab, ct, inside, [pin2], sp, 2, 3, AIR, WOOD, -600.0)
    k = int(pm.KNOT_GROW_ALONG_MM / sp[2])
    assert (out2[..., 23 + k + 1:35][disc] == pm.WOOD).all() and (out2[..., 23:23 + k][disc] == pm.KNOT).all()


def test_the_pins_read_the_labels_without_the_pockets():
    # the review of round 5: as with the crack mouths (round 4), pockets made before the pins are hidden from them;
    # they are a defect again where the pins leave air, except inside the user's Wood or Bark areas
    ct, lab, inside, r = _log()
    for sl in ((slice(30, 34), slice(56, 60), slice(18, 23)), (slice(80, 84), slice(56, 60), slice(18, 23))):
        ct[sl] = AIR
        lab[sl] = pm.INSECT                                             # pockets the voids step made Insect
    pockets = lab == pm.INSECT
    box = _square(32, 58, 6)
    pin = dict(_pin(32, 58, 20, "Healthy wood"), parts=[{"pts": box, "fill": True}])
    out, _ = pm.apply(lab, ct, inside, [pin], SP, 2, 3, AIR, WOOD, -600.0, pockets=pockets)
    assert (out[30:34, 56:60, 19:22] == pm.BACKGROUND).all()           # under the wood area: air, as drawn before
    assert (out[80:84, 56:60, 18:23] == pm.INSECT).all()               # elsewhere: the pocket's class again


def test_a_knot_grow_leaves_what_an_earlier_pin_set():
    # deferred minor of round 5: the grow made Knot of wood an earlier drawing had set
    ct, lab, inside, r, disc = _knot_log()
    lab[..., 8:12][disc] = pm.KNOT                                      # the models' knot on slices 8-11 ...
    wood = dict(_pin(60, 75, 10, "Healthy wood", 1), parts=[{"pts": _square(60, 75, 6), "fill": True}])
    knot = dict(_pin(60, 75, 25, "Knot", 2), scope="log", parts=[{"pts": _square(60, 75, 4), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [wood, knot], SP, 2, 3, AIR, WOOD, -600.0)
    assert (out[..., 8:12][disc] == pm.WOOD).all()                     # ... the user said wood there first
    assert (out[..., 20:30][disc] == pm.KNOT).all()


# ---- round 6 (2026-11-17): wood drawn on neighbouring planes along the log covers the sector between them ---------------
def test_wood_drawn_on_two_neighbouring_planes_covers_the_sector_between_them(tmp_path):
    # DUB_30 #16-#22: the user drew the bare surface as wood on seven planes 11.25 degrees apart ('this wasn't completely
    # selected due to the step ... fix it based on the other context'): the bark between the planes is bare too
    strip = lambda s0, s1: {"pts": [[s0, 10], [s1, 10], [s1, 30], [s0, 30]], "fill": True}
    a = _radial_pin(1, "Healthy wood", [strip(52, 58)], theta=90.0)
    b = _radial_pin(2, "Healthy wood", [strip(52, 58)], theta=101.25)
    far = _radial_pin(3, "Healthy wood", [strip(52, 58)], theta=135.0)        # not a neighbour of b: no fill to it
    (tmp_path / "pins_x.json").write_text(json.dumps({"pins": [a, b, far]}))
    h = pm.layer_hints("T", 9, 40, tmp_path, zooms=SP)
    got = set()
    for T, fill, xs, ys in h[20]:
        assert T == pm.WOOD and fill
        got |= set(zip(xs.tolist(), ys.tolist()))
    phi = np.radians(95.6)
    mid = (int(round(60 + 55 * np.cos(phi))), int(round(60 + 55 * np.sin(phi))))
    assert mid in got                                                          # between 90 and 101.25 degrees
    phi = np.radians(118.0)
    assert (int(round(60 + 55 * np.cos(phi))), int(round(60 + 55 * np.sin(phi)))) not in got
    assert not any(T for T, *_ in h.get(31, []))                               # no further along the log than drawn


def test_a_crack_pin_keeps_a_cavity_the_gallery_step_made_insect_crack():
    # round 6 pilot, DUB_24 #1 (a Crack pin of 2026-10-26): voids.galleries made the crack piece under it Insect; the
    # pins read it as the user saw it (Crack), and a piece with a Crack pin on it stays Crack
    ct, lab, inside, r = _log()
    gc = np.zeros(lab.shape, bool)
    for y0 in (40, 70):                                                   # two cavities the gallery step made Insect
        ct[50:54, y0:y0 + 6, 10:30] = AIR
        lab[50:54, y0:y0 + 6, 10:30] = pm.INSECT
        gc[50:54, y0:y0 + 6, 10:30] = True
    out, recs = pm.apply(lab, ct, inside, [_pin(52, 42, 20, "Crack")], SP, 2, 6, AIR, WOOD, -600.0,
                         gallery_crack=gc)
    assert (out[50:54, 40:46, 10:30] == pm.CRACK).all() and recs[0]["ok"]
    assert (out[50:54, 70:76, 10:30] == pm.INSECT).all()                 # no pin there: Insect stays


def test_an_insect_line_along_a_faint_tunnel_takes_it():
    # round 6 pilot, DUB_25 #3/#8/#9/#11: the radial tunnels the user drew as insect are grey (a quarter of the way from
    # the wood to the air), too faint for the dark-piece rule; the line takes the voxels beside it that are darker than
    # the tissue by DARK_CRACK, and no plain wood
    ct, lab, inside, r = _log()
    ct[44:56, 60, 15:25] = WOOD - 0.27 * (WOOD - AIR)                   # a faint radial tunnel, one voxel wide
    line = [dict(_pin(x, 60, 20, "Insect damage", n=1), stroke_of="T-p1", line=True) for x in range(44, 56, 2)]
    plain = [dict(_pin(x, 30, 20, "Insect damage", n=2), stroke_of="T-p2", line=True) for x in range(44, 56, 2)]
    pin = {"id": "T-p1", "case": "T", "n": 1, "x": 44, "y": 60, "z": 20, "target": "Insect damage", "created_at": "1",
           "parts": [{"pts": [[x, 60] for x in range(44, 56)], "fill": False}]}
    pin2 = dict(pin, id="T-p2", n=2, y=30, created_at="2", parts=[{"pts": [[x, 30] for x in range(44, 56)], "fill": False}])
    out, recs = pm.apply(lab, ct, inside, [pin, pin2], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out[44:56, 60, 20] == pm.INSECT).mean() > 0.8
    assert all(q["ok"] for q in recs if q["id"].startswith("T-p1"))
    assert (out[44:56, 28:33, 20] == pm.WOOD).all()                     # plain wood under a line stays wood


def test_claude_pins_apply_before_the_authors_whatever_their_time():
    ct, lab, inside, r = _log()
    p = (60 + int(38 / 0.8), 60, 20)                                 # in the bark at the bottom
    mine = dict(_pin(*p, "Healthy wood", 1), id="T-c1", author="claude", created_at="9")
    theirs = dict(_pin(*p, "Bark", 2), created_at="1")
    out, recs = pm.apply(lab, ct, inside, [mine, theirs], SP, 2, 6, AIR, WOOD, -600.0)
    assert out[p] == pm.BARK                                         # the author's pin wins
    assert [rc["id"] for rc in recs] == ["T-c1", "T-p2"]
    assert pm.order(mine) < pm.order(theirs)


def test_an_insect_line_over_open_air_takes_the_air_beside_the_line_only():
    # round 7 (DUB_16/17/22/40): the author's insect lines along the bark/wood seam, which opens to the outside
    ct, lab, inside, r = _log()
    notch = np.repeat(((np.abs(np.mgrid[0:N, 0:N][1] - 60) <= 2) & (np.mgrid[0:N, 0:N][0] < 14))[..., None], NZ, axis=2)
    ct[notch], lab[notch], inside[notch] = AIR, pm.BACKGROUND, False
    pin = dict(_pin(12, 60, 20, "Insect damage"), parts=[{"pts": [[13, 60], [12, 60], [11, 60]], "fill": False}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    assert all(rc["ok"] for rc in recs) and out[12, 60, 20] == pm.INSECT
    assert out[8, 60, 20] == pm.BACKGROUND and out[12, 64, 20] == pm.BARK


def test_an_insect_line_over_a_dim_gallery_inside_the_log_takes_its_air():
    # round 7 regression (review of 2026-11-20: DUB_25 #3, DUB_14 #58, DUB_23 #149 held on 11-18, not after): a gallery
    # whose air is dim (partial volume: below the air threshold, above the midpoint of air and threshold) labelled
    # Background inside the log; an insect line's points take it as they did before the seam rule of round 7
    ct, lab, inside, r = _log()
    ct[58:61, 40:52, 18:23] = -700.0
    lab[58:61, 40:52, 18:23] = pm.BACKGROUND
    pin = dict(_pin(59, 46, 20, "Insect damage"), parts=[{"pts": [[59, 44], [59, 46], [59, 48]], "fill": False}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    assert all(rc["ok"] for rc in recs)
    assert (out[58:61, 42:48, 20] == pm.INSECT).all()                 # within R_HOLE_MM of the line's first point


def test_a_background_area_over_a_crack_mouth_stays_background():
    # review of 2026-11-20 (DUB_23 #155): mouths are Background to the pins and Crack again after them where the pins
    # left Background; where the author drew Background, it stays
    ct, lab, inside, r = _log()
    mouth = np.zeros(lab.shape, bool)
    mouth[10:14, 58:63, 5:36] = True
    ct[mouth], lab[mouth] = AIR, pm.CRACK
    pin = dict(_pin(12, 60, 20, "Background"), parts=[{"pts": _square(12, 60, 4), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0, mouths=mouth)
    assert (out[10:14, 58:63, 14:27] == pm.BACKGROUND).all() and all(rc["ok"] for rc in recs)
    assert (out[10:14, 58:63, 10] == pm.CRACK).all() and (out[10:14, 58:63, 30] == pm.CRACK).all()  # beyond its reach


def test_a_background_click_on_a_crack_mouth_stays_background_around_it():
    ct, lab, inside, r = _log()
    mouth = np.zeros(lab.shape, bool)
    mouth[10:14, 58:63, 10:31] = True
    ct[mouth], lab[mouth] = AIR, pm.CRACK
    out, recs = pm.apply(lab, ct, inside, [_pin(12, 60, 20, "Background")], SP, 2, 6, AIR, WOOD, -600.0, mouths=mouth)
    assert recs[0]["ok"] and out[12, 60, 20] == pm.BACKGROUND
    assert out[12, 60, 10] == pm.CRACK and out[12, 60, 30] == pm.CRACK  # the rest of the mouth along the log


def test_a_crack_area_over_a_gallery_crack_piece_keeps_it_crack():
    # review of 2026-11-20: a Crack AREA over a piece `voids.galleries` made Insect kept it Crack only for point pins
    ct, lab, inside, r = _log()
    gc = np.zeros(lab.shape, bool)
    gc[30:34, 58:63, 15:26] = True
    ct[gc], lab[gc] = AIR, pm.INSECT
    pin = dict(_pin(32, 60, 20, "Crack"), parts=[{"pts": _square(32, 60, 4), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0, gallery_crack=gc)
    assert (out[30:34, 58:63, 20] == pm.CRACK).all() and all(rc["ok"] for rc in recs)


def test_knot_areas_on_neighbouring_frames_are_bridged_between_them():
    # round 8 (DUB_24 #34-37, DUB_27 #20-22): the author outlined a knot frame after frame; the slices between the
    # frames take the outline interpolated between the two, the knot rule's tissue inside it
    ct, lab, inside, r = _log()
    a = dict(_pin(50, 60, 8, "Knot", 1), parts=[{"pts": _square(50, 60, 4), "fill": True}])
    b = dict(_pin(56, 60, 32, "Knot", 2), parts=[{"pts": _square(56, 60, 4), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [a, b], SP, 2, 12, AIR, WOOD, -600.0)
    assert out[53, 60, 20] == pm.KNOT                       # half way: the outline moved half way
    assert out[46, 60, 20] == pm.WOOD and out[60, 60, 20] == pm.WOOD
    assert out[50, 60, 8] == pm.KNOT and out[56, 60, 32] == pm.KNOT
    assert any(rc.get("bridge") for rc in recs) and all(rc["ok"] for rc in recs)


def test_knot_areas_far_apart_or_on_distant_frames_are_not_bridged():
    ct, lab, inside, r = _log()
    a = dict(_pin(30, 60, 8, "Knot", 1), parts=[{"pts": _square(30, 60, 3), "fill": True}])
    b = dict(_pin(80, 60, 32, "Knot", 2), parts=[{"pts": _square(80, 60, 3), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [a, b], SP, 2, 12, AIR, WOOD, -600.0)
    assert (out[..., 20] != pm.KNOT).all() and not any(rc.get("bridge") for rc in recs)
    c = dict(_pin(30, 60, 2, "Knot", 3), parts=[{"pts": _square(30, 60, 3), "fill": True}])
    d = dict(_pin(30, 60, 38, "Knot", 4), parts=[{"pts": _square(30, 60, 3), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [c, d], SP, 2, 6, AIR, WOOD, -600.0)    # 36 slices apart, frames 12
    assert (out[..., 20] != pm.KNOT).all()


def test_a_crack_line_on_wood_leaves_no_specks_beside_the_crack():
    # round 8 (DUB_22 #49, DUB_36 #139): the dark voxels a crack line's points take are its crack, not the specks
    # of dark rays and pores a few millimetres off it
    ct, lab, inside, r = _log()
    ct[40:80, 60, :] = WOOD - 500                           # a faint crack along x on every slice
    for x in range(42, 80, 6):
        ct[x, 64, 20:25] = WOOD - 600                       # dark pores 3 mm off it on the pin's slice, joined to
        ct[x, 60:65, 24] = WOOD - 600                       # the crack four slices on (a ray): specks on slice 20
    pin = dict(_pin(40, 60, 20, "Crack"), parts=[{"pts": [[x, 60] for x in range(40, 80)]}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out[42:78, 60, 20] == pm.CRACK).all()
    assert all(out[x, 64, 20] == pm.WOOD for x in range(42, 80, 6))


def test_a_crack_speck_wholly_inside_a_wood_area_is_wood():
    # round 8 (DUB_40 #108-111): the author circled a dark speck labelled Crack as wood on four frames; a crack
    # that runs out of the area keeps its dark voxels (the area is approximate)
    ct, lab, inside, r = _log()
    ct[60:62, 60:62, 15:26], lab[60:62, 60:62, 15:26] = AIR, pm.CRACK
    ct[70:90, 75, :], lab[70:90, 75, :] = AIR, pm.CRACK
    pin = dict(_pin(60, 60, 20, "Healthy wood"), parts=[{"pts": _square(62, 66, 10), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out[60:62, 60:62, 20] == pm.WOOD).all()
    assert (out[70:90, 75, 20] == pm.CRACK).all()


def test_rot_air_reads_as_wood_to_the_pins_and_is_rot_again_after_them():
    # round 10 (DUB_36 #15): a Rot click on a voxel `rot_zone` had made Rot found it "already" and grew nothing
    ct, lab, inside, r = _log()
    ct[55:66, 55:66, 10:30] = AIR + 0.5 * (WOOD - AIR)              # dark decayed tissue labelled wood
    ct[59:62, 59:62, 10:30] = AIR                                    # an air pocket in it, made Rot by rot_zone
    lab[59:62, 59:62, 10:30] = pm.ROT
    rot_air = np.zeros(lab.shape, bool)
    rot_air[59:62, 59:62, 10:30] = True
    ct[20:23, 59:62, 10:30] = AIR                                    # another pocket, away from any pin
    lab[20:23, 59:62, 10:30] = pm.ROT
    rot_air[20:23, 59:62, 10:30] = True
    out, recs = pm.apply(lab, ct, inside, [_pin(60, 60, 20, "Rot", 1)], SP, 2, 6, AIR, WOOD, -600.0, seen_wood=rot_air)
    assert recs[0]["rule"] != "already" and recs[0]["voxels"] > 0
    assert (out[56:65, 56:65, 15:26] == pm.ROT).all()                # the dark tissue around it, as before the rule
    assert (out[20:23, 59:62, 10:30] == pm.ROT).all()                # the other pocket is Rot again


def test_rot_air_under_a_healthy_wood_click_stays_wood():
    ct, lab, inside, r = _log()
    ct[59:62, 59:62, 10:30] = AIR
    lab[59:62, 59:62, 10:30] = pm.ROT
    rot_air = np.zeros(lab.shape, bool)
    rot_air[59:62, 59:62, 10:30] = True
    out, recs = pm.apply(lab, ct, inside, [_pin(60, 60, 20, "Healthy wood", 1)], SP, 2, 6, AIR, WOOD, -600.0,
                         seen_wood=rot_air)
    assert recs[0]["ok"] and out[60, 60, 20] != pm.ROT


def test_new_insect_reads_as_wood_to_the_pins_insect_again_unless_an_area_covers_it():
    # round 10: `voids.wood_air` made insect of air the author saw as Healthy wood; read as Background, a Bark area at
    # the cambium left such a hole Background (DUB_23 z656-672); read as wood, it stays what the author saw under the
    # area (an area does not paint air) and other holes keep the new class
    ct, lab, inside, r = _log()
    seen = np.zeros(lab.shape, bool)
    for x in (40, 70):
        ct[x:x + 2, 59:61, 15:25] = AIR
        lab[x:x + 2, 59:61, 15:25] = pm.INSECT
        seen[x:x + 2, 59:61, 15:25] = True
    pin = dict(_pin(36, 56, 20, "Bark"), parts=[{"pts": _square(36, 56, 8), "fill": True}])
    out, recs = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0, seen_wood=seen)
    assert (out[40:42, 59:61, 20] == pm.WOOD).all()                  # under the author's Bark area: as they saw it
    assert (out[70:72, 59:61, 15:25] == pm.INSECT).all()             # elsewhere: insect again


def test_a_rot_click_read_on_smoothed_ct_takes_the_decay_not_the_dark_rings():
    # round 10 (DUB_36 #145): dark earlywood bands around a decayed pocket; the plain click took the bands too
    ct, lab, inside, r = _log()
    yy, xx = np.mgrid[0:N, 0:N]
    band = (np.hypot(yy - 60, xx - 60).astype(int) % 4) == 0          # 1-voxel dark rings every 4 voxels
    ct[band[..., None].repeat(NZ, axis=2) & inside] = AIR + 0.55 * (WOOD - AIR)
    ct[56:64, 56:64, 10:30] = AIR + 0.5 * (WOOD - AIR)              # the decayed pocket
    lab[59:61, 40:80, 10:30] = pm.CRACK                              # a crack through it
    ct[59:61, 40:80, 10:30] = AIR
    plain = _pin(57, 57, 20, "Rot", 1)                              # on the pocket, beside the crack
    read = dict(plain, rot_smooth_mm=1.5, rot_tissue_only=True)
    out0, _ = pm.apply(lab, ct, inside, [plain], SP, 2, 6, AIR, WOOD, -600.0)
    out1, rec = pm.apply(lab, ct, inside, [read], SP, 2, 6, AIR, WOOD, -600.0)
    far_band = band[..., None].repeat(NZ, axis=2) & (np.hypot(yy - 60, xx - 60) > 8)[..., None] & \
        (np.hypot(yy - 57, xx - 57) < 12)[..., None]
    far_band[..., :15] = far_band[..., 26:] = False
    assert (out0[far_band] == pm.ROT).mean() > 0.1                   # the plain click takes bands it reaches
    assert (out1[far_band] == pm.ROT).mean() < 0.02 and rec[0]["ok"]
    assert (out0[59:61, 40:80, 15:26] == pm.ROT).any()               # and the crack through the pocket
    assert (out1[57:59, 57:63, 15:26] == pm.ROT).all()               # the pocket on the click's side of the crack
    assert (out1[59:61, 40:80, 10:30] == pm.CRACK).all()             # the crack through it stays


def test_a_smoothed_rot_click_reaches_the_decay_through_rot_painted_before_it():
    # the round-10 run (DUB_36 #145): earlier Rot pins at the same pocket left the decayed tissue at the click in
    # pieces between their rot, and the click took a 21-voxel piece; the rot already there joins them (it stays rot)
    ct, lab, inside, r = _log()
    ct[50:66, 54:66, 10:30] = AIR + 0.5 * (WOOD - AIR)              # a decayed pocket labelled wood
    lab[57:59, 46:74, 2:38] = pm.ROT                                 # rot an earlier pin painted across it
    pin = dict(_pin(53, 60, 20, "Rot", 1), rot_smooth_mm=1.5, rot_tissue_only=True)
    out, rec = pm.apply(lab, ct, inside, [pin], SP, 2, 6, AIR, WOOD, -600.0)
    assert (out[51:56, 56:64, 15:26] == pm.ROT).all()                # the click's side
    assert (out[60:65, 56:64, 15:26] == pm.ROT).mean() > 0.9         # and beyond the earlier rot
