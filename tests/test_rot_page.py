"""annotate rot on a toy log, the review page data, and the calibration score."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from wood_seg.annotation import volumes
from wood_seg.annotation.rot import pipeline, report


def _toy(tmp_path):
    shape = (40, 40, 30)
    ct = np.full(shape, -1000, np.int16)
    ct[2:-2, 2:-2, :] = -200
    a = np.zeros(shape, np.uint8)
    a[2:-2, 2:-2, :] = 1
    b = a.copy()
    a[10:20, 10:20, 5:20] = 3
    b[12:18, 12:18, 5:20] = 3
    ct[10:20, 10:20, 5:20] = -400
    gold = a.copy()
    paths = {}
    for name, v in dict(ct=ct, a=a, b=b, gold=gold).items():
        paths[name] = tmp_path / f"{name}.nii.gz"
        import nibabel as nib
        nib.save(nib.Nifti1Image(v, np.diag([0.8, 0.8, 0.4, 1])), str(paths[name]))
    job = {"case": "dub_9_part0", "ct": str(paths["ct"]), "voters": [str(paths["a"]), str(paths["b"])],
           "convention": "stored", "probs": [], "label": str(paths["gold"]),
           "out": str(tmp_path / "gold" / "dub_9_part0"), "n_overview": 1, "max_spots": 2}
    return job


def test_rot_job_page_and_score(tmp_path):
    job = _toy(tmp_path)
    meta = pipeline.run_job(job)
    rot = tmp_path / "gold" / "dub_9_part0" / "rot"
    recs = json.loads((rot / "objects.json").read_text())
    assert meta["n_objects"] == 1 and recs[0]["page"] == "overview" and (rot / recs[0]["image"]).exists()
    assert meta["score"]["wide"] == 1.0 and meta["score"]["core"] < 1.0
    n = report.build([(tmp_path / "gold" / "dub_9_part0", True)], tmp_path / "human", tmp_path / "review")
    doc = json.loads((tmp_path / "review" / "tasks.js").read_text()[len("window.ROT = "):-2])
    (log,) = doc["logs"]
    assert n == 1 and log["log"] == "dub_9" and log["gold"] and log["proposed"] == "wide"
    assert set(log["items"][0]) >= {"id", "case", "image", "page", "kinds", "vol", "proposal", "choice"}
    assert (tmp_path / "review" / log["items"][0]["image"]).exists()
    human = tmp_path / "human"
    human.mkdir()
    (human / "h.json").write_text(json.dumps({"kind": "rot", "exported_at": "1", "levels": {"dub_9": "core"}}))
    table = report.score(tmp_path / "gold", human, tmp_path)
    assert "yours" in table.splitlines()[0]
    scores = json.loads((tmp_path / "gold" / "score.json").read_text())["dub_9"]
    assert scores["wide"] == 1.0 and scores["proposal"] == 1.0 and scores["yours"] == scores["core"]


def test_rerun_keeps_the_old_revision_for_carrying_choices(tmp_path):
    from wood_seg.annotation.rot.choose import rev_of

    job = _toy(tmp_path)
    pipeline.run_job(job, render_images=False)
    rot = tmp_path / "gold" / "dub_9_part0" / "rot"
    first = rev_of(rot)
    pipeline.run_job(job, render_images=False)
    assert (rot / "history" / f"{first}.json").exists()


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_script_parses(tmp_path):
    from pathlib import Path

    html = (Path(pipeline.__file__).with_name("rot_page.html")).read_text()
    script = html.split("<script>")[1].split("</script>")[0]
    (tmp_path / "page.js").write_text(script)
    subprocess.run(["node", "--check", str(tmp_path / "page.js")], check=True)


def test_component_decisions_use_the_stored_voters(tmp_path):
    """Stage 2's raw voters number the rot components differently; your decisions keep their meaning."""
    import nibabel as nib

    shape = (40, 40, 30)
    ct = np.full(shape, -1000, np.int16)
    ct[2:-2, 2:-2, :] = -200
    stored = np.zeros(shape, np.uint8)
    stored[2:-2, 2:-2, :] = 1
    stored[6:9, 6:9, 5:10] = 3                               # stored rot component 1
    stored[20:30, 20:30, 5:20] = 3                           # stored rot component 2
    raw = stored.copy()
    raw[3:5, 30:34, 5:10] = 3                                # stage 2 finds rot first in scan order
    paths = {}
    for name, v in dict(ct=ct, stored=stored, raw=raw).items():
        paths[name] = str(tmp_path / f"{name}.nii.gz")
        nib.save(nib.Nifti1Image(v, np.diag([0.8, 0.8, 0.4, 1])), paths[name])
    job = {"case": "DUB_9", "ct": paths["ct"], "voters": [paths["raw"]] * 2, "stored_voters": [paths["stored"]] * 2,
           "convention": "enclosed", "probs": [], "label": None, "out": str(tmp_path / "DUB_9"),
           "n_overview": 1, "max_spots": 2, "human": {"DUB_9|3|2": {"decision": "delete"}}, "decisions": {}}
    pipeline.run_job(job, render_images=False)
    recs = {tuple(r["bbox"][0]): r for r in json.loads((tmp_path / "DUB_9" / "rot" / "objects.json").read_text())}
    assert recs[(20, 30)].get("earlier") == "not rot"
    assert recs[(6, 9)].get("earlier") is None and recs[(3, 5)].get("earlier") is None
