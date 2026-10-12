"""Q5: removing dub_37's CVAT rot on surface stubs and the band under the bark."""
import numpy as np

from wood_seg.annotation import volumes
from wood_seg.annotation.bark.layer import BARK, WOOD
from wood_seg.annotation.rot import gold_fix


def test_band_and_stub_go_deep_rot_stays(tmp_path):
    shape = (60, 60, 20)
    gold = np.zeros(shape, np.uint8)
    gold[2:-2, 2:-2, :] = 1
    gold[2:5, 20:30, 5:15] = 3                    # band under the surface: the models say bark
    gold[20:24, 2:5, 5:15] = 3                    # stub at the surface: the models say knot
    gold[28:32, 28:32, 5:15] = 3                  # deep rot: the models say rot
    cons = gold.copy()
    cons[2:5, 20:30, 5:15] = 4
    cons[20:24, 2:5, 5:15] = 2
    cons[21:23, 3:4, 8:10] = 3                    # ... with a decayed core the models call rot: stays rot
    layer = np.full(shape, WOOD, np.uint8)
    layer[2:4, :, :] = BARK
    for name, v in dict(cvat=gold, v2=gold, layer=layer).items():
        volumes.save_labels(tmp_path / f"{name}.nii.gz", v, np.diag([0.8, 0.8, 0.4, 1]))
    doc = gold_fix.run_case("dub_37_part9", [cons, cons], tmp_path / "cvat.nii.gz", tmp_path / "v2.nii.gz",
                            tmp_path / "layer.nii.gz", out_root=tmp_path / "fix")
    assert sorted(r["kind"] for r in doc["removed"]) == ["band", "stub"]
    v2 = volumes.load(tmp_path / "v2.nii.gz", np.uint8).data
    assert (v2[28:32, 28:32, 5:15] == 3).all() and (v2 == 3).sum() == 4 * 4 * 10 + 2 * 1 * 2
    assert (v2[21:23, 3:4, 8:10] == 3).all()
    assert (v2[2:4, 20:30, 5:15] == 4).all() and (v2[4, 20:30, 5:15] == 1).all()   # bark in the layer, wood below
    stub = v2[20:24, 2:5, 5:15]
    assert (stub[stub != 3] == 2).all()
    again = gold_fix.run_case("dub_37_part9", [cons, cons], tmp_path / "cvat.nii.gz", tmp_path / "v2.nii.gz",
                              tmp_path / "layer.nii.gz", out_root=tmp_path / "fix")
    assert again["removed"] == doc["removed"]
