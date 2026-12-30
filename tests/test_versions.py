"""The version registry (configs/versions.json) is consistent, and docs/VERSIONS.md shows it."""
import re
import subprocess
from datetime import date
from pathlib import Path

import pytest

from wood_seg import __version__, versions

REPO = Path(__file__).resolve().parents[1]


def test_current_release_and_gold_are_registered():
    reg = versions.registry()
    ids = [r["id"] for r in reg["releases"]]
    assert versions.current_release() in ids
    assert versions.current_gold() in [g["version"] for g in reg["gold"]]


def test_releases_are_dated_in_order_and_name_a_known_gold():
    reg = versions.registry()
    ids = [r["id"] for r in reg["releases"]]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    golds = {g["version"] for g in reg["gold"]}
    for r in reg["releases"]:
        date.fromisoformat(r["id"])
        assert r["gold"] in golds, r["id"]
        assert re.fullmatch(r"[0-9a-f]{7,40}", r["commit"]), r["id"]


def test_gold_versions_count_up_from_one_with_their_folders():
    reg = versions.registry()
    assert [g["version"] for g in reg["gold"]] == list(range(1, len(reg["gold"]) + 1))
    for g in reg["gold"]:
        assert g["dir"] == str(versions.gold_dir(g["version"]))
        assert g["scores"] == str(versions.gold_scores_dir(g["version"]))
    assert versions.gold_dir(1) == Path("data/raw/labels_final")
    assert versions.gold_dir(8) == Path("data/raw/labels_final_v8")
    assert versions.release_dir("2026-11-18") == Path("data/release/final_labels_2026-11-18")


def test_finished_releases_have_their_readme_in_the_repo():
    for r in versions.registry()["releases"]:
        if r.get("status"):
            continue
        assert (REPO / r["readme"]).exists(), r["readme"]


def _shallow() -> bool:
    got = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-shallow-repository"], capture_output=True, text=True)
    return got.stdout.strip() == "true"


def test_release_commits_exist_in_git():
    try:
        ok = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--git-dir"], capture_output=True).returncode == 0
    except OSError:
        ok = False
    if not ok:
        pytest.skip("not a git checkout")
    for r in versions.registry()["releases"]:
        got = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", r["commit"] + "^{commit}"], capture_output=True)
        if got.returncode and ((REPO / ".git").is_file() or _shallow()):
            pytest.skip("a worktree or shallow clone without the full history")
        assert got.returncode == 0, r["id"]


def test_package_version_matches_pyproject():
    m = re.search(r'^version = "([^"]+)"', (REPO / "pyproject.toml").read_text(), re.M)
    assert m and m.group(1) == __version__


def test_citation_cff_names_the_package_version():
    m = re.search(r'^version: "([^"]+)"', (REPO / "CITATION.cff").read_text(), re.M)
    assert m and m.group(1) == __version__, "bump CITATION.cff with pyproject.toml"


def test_versions_md_shows_the_registry():
    """Regenerate with `wood-seg versions --markdown` when this fails."""
    doc = (REPO / "docs" / "VERSIONS.md").read_text()
    block = re.search(r"<!-- versions:begin -->\n(.*?)\n<!-- versions:end -->", doc, re.S)
    assert block, "docs/VERSIONS.md lost its generated block"
    assert block.group(1).strip() == versions.table().strip()


def test_shell_entry_points(capsys):
    assert versions.main(["gold-dir"]) == 0
    assert capsys.readouterr().out.strip() == str(versions.gold_dir())
    assert versions.main(["release-dir"]) == 0
    assert capsys.readouterr().out.strip() == str(versions.release_dir())
    assert versions.main(["nonsense"]) == 2


def test_code_version_names_something():
    assert versions.code_version()


def test_build_release_reads_the_gold_version_of_its_folder(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_release", REPO / "scripts" / "final_labels" / "build_release.py")
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)
    assert br.gold_version(Path("data/raw/labels_final")) == 1
    assert br.gold_version(Path("data/raw/labels_final_v9")) == 9
    assert br.gold_version(Path("data/raw/labels")) is None
    monkeypatch.setenv("PINS_FILE", "data/annotation/human_review2/pins_2026-11-17.json")
    doc = br.manifest(tmp_path / "final_labels_2026-11-18", "62b6e9e", Path("data/raw/labels_final_v8"), 31, 21)
    assert (doc["release"], doc["gold_version"], doc["code_commit"]) == ("2026-11-18", 8, "62b6e9e")
    assert doc["registry"]["commit"] == "62b6e9e" and doc["pins"].endswith("pins_2026-11-17.json")
