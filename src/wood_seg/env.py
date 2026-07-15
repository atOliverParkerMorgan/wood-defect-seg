"""Point nnU-Net at the standalone data tree by setting its three env vars.

``ensure_env()`` creates ``<root>/nnUNet_{raw,preprocessed,results}`` and exports the
paths into ``os.environ`` so that both in-process nnU-Net calls and any spawned
``nnUNetv2_*`` subprocesses (which inherit the environment) resolve them.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional


def data_root() -> Path:
    """Resolve the data root: WOODSEG_DATA_ROOT, else <repo>/data, else ./data."""
    env = os.environ.get("WOODSEG_DATA_ROOT")
    if env:
        return Path(env).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return (parent / "data").resolve()
    return (Path.cwd() / "data").resolve()


def nnunet_dirs(root: Optional[Path] = None) -> Dict[str, Path]:
    root = Path(root).resolve() if root is not None else data_root()
    return {
        "nnUNet_raw": root / "nnUNet_raw",
        "nnUNet_preprocessed": root / "nnUNet_preprocessed",
        "nnUNet_results": root / "nnUNet_results",
    }


def ensure_env(root: Optional[Path] = None) -> Dict[str, str]:
    """Create the nnU-Net data dirs and export their paths. Returns the mapping."""
    dirs = nnunet_dirs(root)
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    for key, path in dirs.items():
        os.environ[key] = str(path.resolve())
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    return {k: os.environ[k] for k in dirs}
