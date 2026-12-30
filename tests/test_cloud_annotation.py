import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cloud_annotation.py"


@pytest.fixture()
def ca(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("cloud_annotation", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cloud_annotation"] = mod
    spec.loader.exec_module(mod)
    # the export commits; a CI runner has no git identity of its own
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "t")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "t@t")
    monkeypatch.setattr(mod, "ANN", tmp_path / "annotation")
    monkeypatch.setattr(mod, "DEFAULT_DIR", tmp_path / "annotation" / "cloud_batch")
    return mod


def _png(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 100), (90, 90, 90)).save(path)


def _tasks(tmp_path):
    ann = tmp_path / "annotation"
    queue = []
    for case, cls, n in (("DUB_1", 3, 5), ("DUB_2", 6, 3)):
        for k in range(1, n + 1):
            name = f"{case}_{cls}_{k}.png"
            _png(ann / "review" / "crops" / case / name)
            queue.append({"id": f"{case}|{cls}|{k}", "case": case, "cls": cls,
                          "cls_name": "Rot" if cls == 3 else "Insect damage", "vol_mm3": 5.0 + k,
                          "along_log_mm": 3.0, "cross_mm": 2.0, "r_norm": 0.5, "p_keep": 0.5,
                          "default": "keep", "why": "uncertain", "image": f"crops/{case}/{name}"})
    (ann / "review" / "tasks.js").write_text("window.REVIEW = " + json.dumps({"set_id": "t", "tasks": queue}) + ";\n")
    gold = []
    for k in range(1, 7):
        name = f"g_{k}.png"
        _png(ann / "gold_benchmark" / "crops" / name)
        gold.append({"id": f"dub_1_part0|3|{k}", "case": "dub_1_part0", "cls": 3, "cls_name": "Rot",
                     "vol_mm3": 9.0, "along_log_mm": 3.0, "cross_mm": 2.0, "r_norm": 0.4, "p_keep": 0.6,
                     "default": "keep", "target": "keep" if k % 2 else "delete", "why": "gold",
                     "image": f"crops/{name}"})
    (ann / "gold_benchmark" / "tasks.json").write_text(json.dumps({"set_id": "gold", "tasks": gold}))


def _git(d, *args):
    return subprocess.run(["git", "-C", str(d), *args], capture_output=True, text=True, check=True).stdout


class Args:
    def __init__(self, **kw):
        self.gold_insect = 0
        self.only = None
        self.__dict__.update(kw)


def test_export_hides_answers_then_import_round_trips(ca, tmp_path):
    _tasks(tmp_path)
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    batch = tmp_path / "annotation" / "cloud_batch"
    rc = ca.cmd_export(Args(repo=str(remote), dir=str(batch), shard_size=3, gold_sample=4, quality=70,
                            seed=0, push=True))
    assert rc == 0

    shards = sorted(p.name for p in (batch / "shards").iterdir())
    assert shards == ["DUB_1_01", "DUB_1_02", "DUB_2_01", "gold"]
    tj = json.loads((batch / "shards" / "gold" / "tasks.json").read_text())["tasks"]
    assert len(tj) == 4
    for t in tj:  # nothing but id, class, size and image may reach the cloud agent
        assert set(t) == {"id", "cls_name", "vol_mm3", "along_log_mm", "cross_mm", "image"}
        assert (batch / "shards" / "gold" / t["image"]).exists()
    assert "target" not in (batch / "shards" / "gold" / "tasks.json").read_text()
    assert "p_keep" not in "".join(p.read_text() for p in (batch / "shards").glob("*/tasks.json"))
    assert (batch / "ANNOTATION_TASK.md").exists() and (batch / "GUIDELINE.md").exists()
    assert _git(remote, "log", "--oneline", "main").strip()

    # a second export adds nothing and does not duplicate
    ca.cmd_export(Args(repo=None, dir=str(batch), shard_size=3, gold_sample=4, quality=70, seed=0, push=False))
    assert sorted(p.name for p in (batch / "shards").iterdir()) == shards

    # simulate two cloud sessions, each on its own branch
    for k, (shard, verdict, cls) in enumerate((("DUB_1_01", "keep", None), ("gold", "delete", None))):
        clone = tmp_path / f"cloud{k}"
        subprocess.run(["git", "clone", "-q", str(remote), str(clone)], check=True)
        _git(clone, "checkout", "-q", "-b", f"claude/session-{k}")
        ids = [t["id"] for t in json.loads((clone / "shards" / shard / "tasks.json").read_text())["tasks"]]
        (clone / "decisions").mkdir(exist_ok=True)
        (clone / "decisions" / f"{shard}.jsonl").write_text("".join(
            json.dumps({"id": i, "verdict": verdict, "new_class": cls, "confidence": 0.9, "reason": "x"}) + "\n"
            for i in ids))
        _git(clone, "add", "decisions")
        _git(clone, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "d")
        _git(clone, "push", "-q", "origin", f"claude/session-{k}")

    rows = ca.fetch_decisions(batch)
    assert len(rows) == 3 + 4
    ca.cmd_status(Args(dir=str(batch)))

    assert ca.cmd_import(Args(dir=str(batch), push=False)) == 0
    case_file = tmp_path / "annotation" / "cases" / "DUB_1" / "agent_cloud.jsonl"
    got = [json.loads(line) for line in case_file.read_text().splitlines()]
    assert len(got) == 3 and {g["verdict"] for g in got} == {"keep"} and got[0]["backend"] == "claude-cloud"
    gold_file = tmp_path / "annotation" / "gold_benchmark" / "agent_cloud.jsonl"
    assert len(gold_file.read_text().splitlines()) == 4


def test_export_adds_the_remote_to_an_existing_local_batch(ca, tmp_path):
    _tasks(tmp_path)
    batch = tmp_path / "annotation" / "cloud_batch"
    ca.cmd_export(Args(repo=None, dir=str(batch), shard_size=3, gold_sample=4, quality=70, seed=0, push=False))
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    ca.cmd_export(Args(repo=str(remote), dir=str(batch), shard_size=3, gold_sample=4, quality=70, seed=0,
                       push=True))
    assert _git(remote, "log", "--oneline", "main").strip()
    with pytest.raises(SystemExit):
        ca.cmd_export(Args(repo="git@github.com:x/other.git", dir=str(batch), shard_size=3, gold_sample=4,
                           quality=70, seed=0, push=False))


def test_status_and_prompt_run_on_an_empty_queue(ca, tmp_path, capsys):
    ca.cmd_prompt(Args(sessions=3, only="Insect damage", passes=2, calibration=["gold", "gold_insect"]))
    out = capsys.readouterr().out
    assert "SESSION 1/3. ONLY Insect damage." in out and "SESSION 3/3. ONLY Insect damage. PASS 2." in out
    assert "SHARD gold." in out and "SHARD gold_insect. PASS 2." in out


def test_combine_requires_every_pass_to_commit_to_the_same_verdict(ca):
    def row(v, c=0.9, cls=None):
        return {"id": "x", "verdict": v, "new_class": cls, "confidence": c, "reason": "r"}

    agree = ca.combine({1: {"x": row("keep", 0.9)}, 2: {"x": row("keep", 0.8)}})["x"]
    assert agree["verdict"] == "keep" and agree["confidence"] == 0.8
    for other in (row("delete"), row("keep", 0.5), row("unsure")):
        out = ca.combine({1: {"x": row("keep")}, 2: {"x": other}})["x"]
        assert out["verdict"] == "unsure" and out["confidence"] == 0.0
    assert ca.combine({1: {"x": row("relabel", cls="Rot")}, 2: {"x": row("relabel", cls="Crack")}})["x"][
        "verdict"] == "unsure"
    single = ca.combine({1: {"x": row("delete")}})["x"]
    assert single["verdict"] == "delete"          # one pass passes through unchanged


def test_gold_insect_shard_excludes_the_general_calibration_items(ca, tmp_path):
    _tasks(tmp_path)
    ann = tmp_path / "annotation"
    gold = json.loads((ann / "gold_benchmark" / "tasks.json").read_text())
    for k in range(10, 22):
        name = f"gi_{k}.png"
        _png(ann / "gold_benchmark" / "crops" / name)
        gold["tasks"].append({"id": f"dub_1_part0|6|{k}", "case": "dub_1_part0", "cls": 6, "cls_name": "Insect damage",
                              "vol_mm3": 9.0, "along_log_mm": 3.0, "cross_mm": 2.0, "r_norm": 0.4, "p_keep": 0.6,
                              "default": "keep", "target": "keep" if k % 2 else "delete", "why": "gold",
                              "image": f"crops/{name}"})
    (ann / "gold_benchmark" / "tasks.json").write_text(json.dumps(gold))
    shards = ca.build_shards(ca.load_local_tasks(), 3, 6, 0, gold_insect=8)
    ins = {t["id"] for t in shards["gold_insect"]}
    assert len(ins) == 8 and not ins & {t["id"] for t in shards["gold"]}
    assert all(t["cls_name"] == "Insect damage" for t in shards["gold_insect"])


def test_second_pass_files_are_read_as_pass_two_and_status_filters_by_class(ca, tmp_path, capsys):
    _tasks(tmp_path)
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    batch = tmp_path / "annotation" / "cloud_batch"
    ca.cmd_export(Args(repo=str(remote), dir=str(batch), shard_size=3, gold_sample=0, quality=70, seed=0,
                       push=True, gold_insect=0))
    clone = tmp_path / "c"
    subprocess.run(["git", "clone", "-q", str(remote), str(clone)], check=True)
    ids = [t["id"] for t in json.loads((clone / "shards" / "DUB_2_01" / "tasks.json").read_text())["tasks"]]
    (clone / "decisions").mkdir(exist_ok=True)
    for name, verdict in (("DUB_2_01.jsonl", "keep"), ("DUB_2_01.p2.jsonl", "delete")):
        (clone / "decisions" / name).write_text("".join(
            json.dumps({"id": i, "verdict": verdict, "new_class": None, "confidence": 0.9, "reason": "x"}) + "\n"
            for i in ids))
    _git(clone, "add", "decisions")
    _git(clone, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "d")
    _git(clone, "push", "-q", "origin", "HEAD:refs/heads/claude/s")
    passes = ca.fetch_passes(batch)
    assert sorted(passes) == [1, 2] and len(passes[2]) == 3
    assert {r["verdict"] for r in ca.combine(passes).values()} == {"unsure"}
    ca.cmd_status(Args(dir=str(batch), only="Insect damage"))
    assert "passes found: {1: 3, 2: 3}" in capsys.readouterr().out
