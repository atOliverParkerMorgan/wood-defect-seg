"""`wood-seg annotate crack …` on a tiny phantom tree."""
import nibabel as nib
import numpy as np
from typer.testing import CliRunner

from wood_seg.annotation.cli import app

AIR, WOOD = -1000.0, -200.0


def _phantom(tmp_path):
    yy, xx = np.mgrid[:100, :100]
    disc = (yy - 50) ** 2 + (xx - 50) ** 2 <= 40 ** 2
    ct = np.where(disc[..., None], WOOD, AIR).astype(np.float32) * np.ones((1, 1, 80), np.float32)
    ct[50, 55:85, :] = WOOD + 0.3 * (AIR - WOOD)                 # a thin crack
    labels = np.where(disc[..., None], 1, 0).astype(np.uint8) * np.ones((1, 1, 80), np.uint8)
    labels[48:54, 55:85, :] = 5                                  # CVAT's band, off-centre
    labels[20:24, 40:44, :] = 6                                  # insect damage elsewhere
    aff = np.diag([0.77, 0.77, 0.4, 1.0])
    for d in ("images", "labels_bark_v2", "labels", "gold_bark/P/bark"):
        (tmp_path / d).mkdir(parents=True)
    nib.save(nib.Nifti1Image(ct, aff), str(tmp_path / "images" / "P_0000.nii.gz"))
    nib.save(nib.Nifti1Image(labels, aff), str(tmp_path / "labels_bark_v2" / "P.nii.gz"))
    nib.save(nib.Nifti1Image(labels, aff), str(tmp_path / "labels" / "P.nii.gz"))
    nib.save(nib.Nifti1Image(disc[..., None].astype(np.uint8) * np.ones((1, 1, 80), np.uint8), aff),
             str(tmp_path / "gold_bark" / "P" / "bark" / "layer.nii.gz"))
    return labels


def test_crack_gold_writes_v2(tmp_path):
    labels = _phantom(tmp_path)
    raw_before = (tmp_path / "labels" / "P.nii.gz").read_bytes()
    res = CliRunner().invoke(app, ["crack", "--gold", "--only", "P", "--images", str(tmp_path / "images"),
                                   "--labels-v2", str(tmp_path / "labels_bark_v2"),
                                   "--gold-bark", str(tmp_path / "gold_bark"), "--out", str(tmp_path / "gold_crack"),
                                   "--v2-out", str(tmp_path / "labels_crack_v2")])
    assert res.exit_code == 0, res.output
    v2 = np.asarray(nib.load(str(tmp_path / "labels_crack_v2" / "P.nii.gz")).dataobj)
    assert (tmp_path / "gold_crack" / "P" / "crack" / "codes.nii.gz").exists()
    assert (tmp_path / "gold_crack" / "P" / "crack" / "stats.json").exists()
    assert (tmp_path / "labels" / "P.nii.gz").read_bytes() == raw_before
    keep = ~np.isin(labels, (5,)) & (v2 != 5)
    assert np.array_equal(v2[keep], labels[keep])
    assert np.flatnonzero(v2[:, 70, 40] == 5).tolist() == [49, 50, 51]
    assert (v2 == 6).sum() == (labels == 6).sum()


def test_crack_eval_report_pools_parts_per_log(tmp_path):
    import json

    from wood_seg.annotation.crack.commands import report

    for part, tp in (("L_part0", 10), ("L_part1", 30)):
        d = tmp_path / part / "crack"
        d.mkdir(parents=True)
        counts = {"dice": [tp, 0, 0], "nsd1": [1, 1], "cl": [1, 1, 1, 1]}
        (d / "eval.json").write_text(json.dumps({"case": part, "log": "L", "raw": counts, "v2": counts,
                                                 "mm3": {"cvat": 1.0, "gold_v2": 2.0, "model": 3.0, "model_v2": 4.0}}))
    table = report(tmp_path)
    assert table["L"]["parts"] == 2 and table["L"]["v2"]["dice"] == 1.0
    assert table["L"]["mm3"]["gold_v2"] == 4.0
    assert (tmp_path / "report.html").exists()


def test_crop_png_removes_a_stale_crop_when_nothing_is_left(tmp_path):
    from wood_seg.annotation.crack.commands import _crop_png

    path = tmp_path / "eval_crop.png"
    path.write_bytes(b"old")
    empty = np.zeros((20, 20, 10), bool)
    _crop_png(np.zeros((20, 20, 10), np.float32), empty, empty, empty, 2, (0.77, 0.77, 0.4), path, "P", "P")
    assert not path.exists()


def _case(tmp_path):
    """A tiny unannotated-log case folder: meta, CT, final labels, bark layer, no components."""
    import json

    yy, xx = np.mgrid[:100, :100]
    disc = (yy - 50) ** 2 + (xx - 50) ** 2 <= 40 ** 2
    ct = np.where(disc[..., None], WOOD, AIR).astype(np.float32) * np.ones((1, 1, 80), np.float32)
    r = np.hypot(yy - 50, xx - 50)
    ct[(np.round(r) % 4 < 2) & (r > 3) & (r < 38)] = WOOD + 0.3 * (AIR - WOOD)   # earlywood bands
    ct[50, 55:85, :] = WOOD + 0.9 * (AIR - WOOD)                 # a labelled thin crack
    ct[20:45, 49:51, 20:60] = AIR                                  # an unlabelled open radial crack
    from scipy import ndimage as ndi

    ct = ndi.gaussian_filter(ct, (0.7, 0.7, 0))                  # the scanner's blur
    final = np.where(disc[..., None], 1, 0).astype(np.uint8) * np.ones((1, 1, 80), np.uint8)
    final[48:54, 55:85, :] = 5
    final[:, :, :2] = 7
    aff = np.diag([0.77, 0.77, 0.4, 1.0])
    d = tmp_path / "cases" / "L"
    (d / "final").mkdir(parents=True)
    (d / "bark").mkdir()
    nib.save(nib.Nifti1Image(ct, aff), str(d / "ct.nii.gz"))
    nib.save(nib.Nifti1Image(final, aff), str(d / "final" / "L.nii.gz"))
    nib.save(nib.Nifti1Image(disc[..., None].astype(np.uint8) * np.ones((1, 1, 80), np.uint8), aff),
             str(d / "bark" / "layer.nii.gz"))
    (d / "meta.json").write_text(json.dumps({"case": "L", "ct": str(d / "ct.nii.gz"), "voters": [], "axis": 2,
                                             "zooms": [0.77, 0.77, 0.4], "window": [-1000, 0]}))
    (d / "components.json").write_text("[]")
    return d, final


def test_crack_on_a_log_writes_codes_candidates_and_images(tmp_path):
    import json

    d, final = _case(tmp_path)
    res = CliRunner().invoke(app, ["crack", "--only", "L", "--cases-root", str(tmp_path / "cases"),
                                   "--human", str(tmp_path / "human"), "--human-crack", str(tmp_path / "human_crack")])
    assert res.exit_code == 0, res.output
    c = d / "crack"
    for f in ("codes.nii.gz", "stats.json", "candidates.json", "candidates.nii.gz", "qa.png"):
        assert (c / f).exists(), f
    stats = json.loads((c / "stats.json").read_text())
    assert len(stats["rev"]) == 12
    cands = json.loads((c / "candidates.json").read_text())
    assert len(cands) == 1 and 20 <= cands[0]["c"][0] <= 45
    assert (c / "cand_1.png").exists()
    assert (np.asarray(nib.load(str(d / "final" / "L.nii.gz")).dataobj) == final).all()   # final untouched


def test_crack_report_lists_logs_candidates_and_reversals(tmp_path):
    import json

    d, _ = _case(tmp_path)
    CliRunner().invoke(app, ["crack", "--only", "L", "--cases-root", str(tmp_path / "cases"),
                             "--human", str(tmp_path / "human"), "--human-crack", str(tmp_path / "human_crack")])
    out = tmp_path / "review"
    res = CliRunner().invoke(app, ["crack-report", "--cases-root", str(tmp_path / "cases"), "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert (out / "index.html").exists()
    js = (out / "tasks.js").read_text()
    data = json.loads(js[js.index("=") + 1:].rstrip().rstrip(";"))
    log = data["logs"][0]
    assert log["case"] == "L" and len(log["rev"]) == 12 and log["qa"].startswith("img/")
    assert [c["id"] for c in log["candidates"]] == ["L:1"] and (out / log["candidates"][0]["image"]).exists()
    assert log["reversals"] == []


def _apply_ready(d, final):
    """What `_apply_case` needs besides the crack folder: two voters, the consensus, no components."""
    import json

    aff = np.diag([0.77, 0.77, 0.4, 1.0])
    voter = final.copy()
    voter[voter == 7] = 1
    for name in ("v0.nii.gz", "v1.nii.gz", "consensus.nii.gz"):
        nib.save(nib.Nifti1Image(voter, aff), str(d / name))
    meta = json.loads((d / "meta.json").read_text())
    meta.update(voters=[str(d / "v0.nii.gz"), str(d / "v1.nii.gz")], lo=0.15, hi=0.85)
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "defaults.json").write_text("{}")


def test_apply_case_writes_cracks_only_after_crack_apply(tmp_path, monkeypatch):
    import json

    from wood_seg.annotation import cli as acli

    monkeypatch.setattr(acli, "HUMAN_ROOT", tmp_path / "human")
    d, final = _case(tmp_path)
    _apply_ready(d, final)
    CliRunner().invoke(app, ["crack", "--only", "L", "--cases-root", str(tmp_path / "cases"),
                             "--human", str(tmp_path / "human"), "--human-crack", str(tmp_path / "hc")])
    acli._apply_case(d, [], [], 0.7)
    out = np.asarray(nib.load(str(d / "final" / "L.nii.gz")).dataobj)
    assert np.flatnonzero(out[:, 70, 40] == 5).tolist() == [48, 49, 50, 51, 52, 53]      # old band: not applied yet
    rev = json.loads((d / "crack" / "stats.json").read_text())["rev"]
    (tmp_path / "hc").mkdir()
    (tmp_path / "hc" / "x.json").write_text(json.dumps({"kind": "crack", "exported_at": "t", "revs": {"L": rev},
                                                        "logs": {"L": "approved"}}))
    res = CliRunner().invoke(app, ["crack-apply", "--only", "L", "--cases-root", str(tmp_path / "cases"),
                                   "--human", str(tmp_path / "human"), "--human-crack", str(tmp_path / "hc")])
    assert res.exit_code == 0, res.output
    out = np.asarray(nib.load(str(d / "final" / "L.nii.gz")).dataobj)
    assert np.flatnonzero(out[:, 70, 40] == 5).tolist() == [49, 50, 51]
    assert json.loads((d / "crack" / "status.json").read_text())["applied"] is True


def test_crack_apply_applies_unreviewed_logs_and_skips_flagged_ones(tmp_path, monkeypatch):
    import json

    from wood_seg.annotation import cli as acli

    monkeypatch.setattr(acli, "HUMAN_ROOT", tmp_path / "human")
    d, final = _case(tmp_path)
    _apply_ready(d, final)
    args = ["--cases-root", str(tmp_path / "cases"), "--human", str(tmp_path / "human"), "--human-crack", str(tmp_path / "hc")]
    CliRunner().invoke(app, ["crack", "--only", "L"] + args)
    res = CliRunner().invoke(app, ["crack-apply", "--only", "L", "--no-rebuild"] + args)      # not reviewed: the proposal
    assert res.exit_code == 0, res.output
    assert json.loads((d / "crack" / "status.json").read_text())["applied"] is True
    assert (np.asarray(nib.load(str(d / "final" / "L.nii.gz")).dataobj) == final).all()      # --no-rebuild
    (d / "crack" / "status.json").unlink()
    rev = json.loads((d / "crack" / "stats.json").read_text())["rev"]
    (tmp_path / "hc").mkdir()
    (tmp_path / "hc" / "x.json").write_text(json.dumps({"kind": "crack", "exported_at": "t", "revs": {"L": rev},
                                                        "logs": {"L": "flagged"}, "notes": {"L": "wrong"}}))
    res = CliRunner().invoke(app, ["crack-apply", "--only", "L"] + args)
    assert "flagged" in res.output and not (d / "crack" / "status.json").exists()


def test_candidates_only_keeps_codes_and_revision(tmp_path):
    import json

    d, _ = _case(tmp_path)
    args = ["--cases-root", str(tmp_path / "cases"), "--human", str(tmp_path / "human"), "--human-crack", str(tmp_path / "hc")]
    CliRunner().invoke(app, ["crack", "--only", "L"] + args)
    codes = (d / "crack" / "codes.nii.gz").read_bytes()
    rev = json.loads((d / "crack" / "stats.json").read_text())["rev"]
    (d / "crack" / "candidates.json").write_text("[]")
    res = CliRunner().invoke(app, ["crack", "--only", "L", "--candidates-only"] + args)
    assert res.exit_code == 0, res.output
    assert (d / "crack" / "codes.nii.gz").read_bytes() == codes
    assert json.loads((d / "crack" / "stats.json").read_text())["rev"] == rev
    assert len(json.loads((d / "crack" / "candidates.json").read_text())) == 1 and (d / "crack" / "cand_1.png").exists()


def test_crack_rerun_after_apply_starts_from_the_labels_before_the_redraw(tmp_path, monkeypatch):
    """A review after the apply (a kept candidate, a rejected reversal) reruns the log; final/ then holds the redraw,
    so the rerun must start from the labels the codes are applied to, or the old band comes back."""
    from wood_seg.annotation import cli as acli

    monkeypatch.setattr(acli, "HUMAN_ROOT", tmp_path / "human")
    d, final = _case(tmp_path)
    _apply_ready(d, final)
    args = ["--cases-root", str(tmp_path / "cases"), "--human", str(tmp_path / "human"), "--human-crack", str(tmp_path / "hc")]
    CliRunner().invoke(app, ["crack", "--only", "L"] + args)
    res = CliRunner().invoke(app, ["crack-apply", "--only", "L"] + args)
    assert res.exit_code == 0, res.output
    res = CliRunner().invoke(app, ["crack", "--only", "L"] + args)
    assert res.exit_code == 0, res.output
    acli._apply_case(d, [], [], 0.7)
    out = np.asarray(nib.load(str(d / "final" / "L.nii.gz")).dataobj)
    assert np.flatnonzero(out[:, 70, 40] == 5).tolist() == [49, 50, 51]


def test_crack_apply_undoes_an_earlier_apply_when_the_log_is_flagged(tmp_path, monkeypatch):
    import json

    from wood_seg.annotation import cli as acli

    monkeypatch.setattr(acli, "HUMAN_ROOT", tmp_path / "human")
    d, final = _case(tmp_path)
    _apply_ready(d, final)
    args = ["--cases-root", str(tmp_path / "cases"), "--human", str(tmp_path / "human"), "--human-crack", str(tmp_path / "hc")]
    CliRunner().invoke(app, ["crack", "--only", "L"] + args)
    CliRunner().invoke(app, ["crack-apply", "--only", "L"] + args)                    # not reviewed: the proposal
    rev = json.loads((d / "crack" / "stats.json").read_text())["rev"]
    (tmp_path / "hc").mkdir()
    (tmp_path / "hc" / "x.json").write_text(json.dumps({"kind": "crack", "exported_at": "t", "revs": {"L": rev},
                                                        "logs": {"L": "flagged"}, "notes": {"L": "wrong"}}))
    res = CliRunner().invoke(app, ["crack-apply", "--only", "L"] + args)
    assert res.exit_code == 0, res.output
    assert "flagged" in res.output and not (d / "crack" / "status.json").exists()
    out = np.asarray(nib.load(str(d / "final" / "L.nii.gz")).dataobj)
    assert np.flatnonzero(out[:, 70, 40] == 5).tolist() == [48, 49, 50, 51, 52, 53]      # the cracks before the redraw
