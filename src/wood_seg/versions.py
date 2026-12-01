"""The dataset's versions in one place: label releases, gold versions, models (configs/versions.json, docs/VERSIONS.md).

Three things carry a version here, each in its own scheme:
- a **label release** is dated, ``YYYY-MM-DD`` (the review page's ``release`` field, the folder
  ``data/release/final_labels_<id>``, the git tag ``labels/<id>`` on the commit that built it);
- the **gold parts** carry an integer, bumped whenever any of the 21 parts changes (``data/raw/labels_final`` for v1,
  ``labels_final_v<N>`` after, their scores in ``data/annotation/final_gold[_v<N>]``);
- the **code** is a git commit; ``code_version()`` names it relative to the newest release tag.

Scripts take their defaults from ``current`` in the registry instead of hard-coding a date or a gold version, so a new
release changes one line. ``python -m wood_seg.versions gold-dir`` prints the current gold folder for shell scripts.
"""
from __future__ import annotations

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
REGISTRY = REPO / "configs" / "versions.json"


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def registry(path: Path = REGISTRY) -> dict:
    """The registry (configs/versions.json)."""
    return _load(str(path))


def current_release(path: Path = REGISTRY) -> str:
    """The id (date) of the label release scripts default to."""
    return registry(path)["current"]["release"]


def current_gold(path: Path = REGISTRY) -> int:
    """The gold version scripts default to."""
    return int(registry(path)["current"]["gold"])


def gold_dir(version: Optional[int] = None, path: Path = REGISTRY) -> Path:
    """The folder of gold *version* (default: the current one), relative to the data repo."""
    v = current_gold(path) if version is None else int(version)
    return Path("data/raw/labels_final" if v == 1 else f"data/raw/labels_final_v{v}")


def gold_scores_dir(version: Optional[int] = None, path: Path = REGISTRY) -> Path:
    """Where `annotate final-gold` writes the scores of gold *version*."""
    v = current_gold(path) if version is None else int(version)
    return Path("data/annotation/final_gold" if v == 1 else f"data/annotation/final_gold_v{v}")


def release_dir(release: Optional[str] = None, path: Path = REGISTRY) -> Path:
    """The folder of label release *release* (default: the current one), relative to the data repo."""
    return Path(f"data/release/final_labels_{release or current_release(path)}")


def release(release_id: str, path: Path = REGISTRY) -> dict:
    """The registry entry of one release."""
    for r in registry(path)["releases"]:
        if r["id"] == release_id:
            return r
    raise KeyError(f"no release {release_id!r} in {path}")


def package_version() -> str:
    """The installed package's version (pyproject.toml), or the module constant when it is not installed."""
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            return version("wood-defect-seg")
        except PackageNotFoundError:
            pass
    except ImportError:                                      # pragma: no cover
        pass
    from wood_seg import __version__
    return __version__


def code_version(repo: Path = REPO) -> str:
    """The code that is running: ``git describe`` against the release tags (e.g. ``labels/2026-11-18-12-g1a2b3c4``,
    ``-dirty`` with uncommitted changes), else the commit stamped into a ``git archive`` tarball, else the package
    version. Cluster runs use tarballs without .git."""
    try:
        out = subprocess.run(["git", "-C", str(repo), "describe", "--tags", "--match", "labels/*", "--always",
                              "--dirty"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    stamp = repo / "src" / "wood_seg" / "_commit.txt"
    if stamp.exists():
        s = stamp.read_text().strip()
        if s and not s.startswith("$Format"):
            return s
    return f"wood-defect-seg {package_version()}"


def table(path: Path = REGISTRY) -> str:
    """The releases and gold versions as markdown (the generated block of docs/VERSIONS.md)."""
    reg = registry(path)
    gold: Dict[int, dict] = {g["version"]: g for g in reg["gold"]}
    rows: List[str] = [
        "| release | code | branch | gold | pipeline vs its gold: mean (insect) | drawings in | run home |",
        "|---|---|---|---:|---|---:|---|",
    ]
    for r in reg["releases"]:
        g = gold.get(r["gold"], {})
        score = f"{g['mean']:.3f} ({g['insect']:.3f})" if g.get("mean") is not None else "–"
        rid = r["id"] + (" (in progress)" if r.get("status") and not str(r["status"]).startswith("released") else "")
        drawn = "–" if r.get("new_drawings") is None else f"{r['new_drawings']:,}"
        rows.append(f"| {rid} | `{r['commit']}` | {r['branch']} | v{r['gold']} | {score} | {drawn} | `{r['run_home']}` |")
    rows += ["", "| gold | folder | date | what changed |", "|---:|---|---|---|"]
    for g in reg["gold"]:
        rows.append(f"| v{g['version']} | `{g['dir']}` | {g['date']} | {g['change']} |")
    cur = reg["current"]
    rows += ["", f"Scripts default to release **{cur['release']}** and gold **v{cur['gold']}** (`current`)."]
    return "\n".join(rows)


def main(argv: Optional[List[str]] = None) -> int:
    """``python -m wood_seg.versions [release-dir|gold-dir|release|gold|code|table]`` for shell scripts."""
    args = list(sys.argv[1:] if argv is None else argv)
    what = args[0] if args else "table"
    out = {"release-dir": lambda: str(release_dir()), "gold-dir": lambda: str(gold_dir()),
           "release": current_release, "gold": lambda: str(current_gold()), "code": code_version,
           "table": table}.get(what)
    if out is None:
        print(f"unknown: {what!r}", file=sys.stderr)
        return 2
    print(out())
    return 0


if __name__ == "__main__":                                   # pragma: no cover
    raise SystemExit(main())
