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
