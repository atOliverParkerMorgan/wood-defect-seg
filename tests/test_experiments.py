"""Experiment machinery: config override + fallback, and every shipped experiment loads."""
from __future__ import annotations

import os

import pytest

from wood_seg import config
from wood_seg.config import load_settings


@pytest.fixture
def restore_env():
    prev = os.environ.get("WOODSEG_CONFIG_DIR")
    yield
    if prev is None:
        os.environ.pop("WOODSEG_CONFIG_DIR", None)
    else:
        os.environ["WOODSEG_CONFIG_DIR"] = prev


def _use(name: str):
    base = config.experiments_dir()
    assert base is not None, "experiments/ dir not found"
    os.environ["WOODSEG_CONFIG_DIR"] = str(base / name)
    return load_settings()


def test_override_replaces_named_file(restore_env):
    s = _use("e01_plain_dcce")
    assert s.loss.weighted_ce is False
    assert s.loss.skel_enabled is False
    assert s.train.num_epochs == 250


def test_missing_file_falls_back_to_base_configs(restore_env):
    # e07 ships only training.yaml, so loss settings must come from configs/loss.yaml.
    s = _use("e07_copy_paste")
    assert s.loss.skel_enabled is True          # inherited default
    assert s.train.aug.copy_paste_enabled is True  # its own override


def test_all_experiments_listed_are_loadable(restore_env):
    base = config.experiments_dir()
    listed = [
        line.strip()
        for line in (base / "experiments.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert listed, "experiments.txt is empty"
    for name in listed:
        assert (base / name).is_dir(), f"experiment dir missing: {name}"
        s = _use(name)
        assert s.train.num_epochs > 0
        assert s.loss.lambda_ce >= 0


def test_experiment_name_validation():
    from wood_seg.training.register import register_experiment

    with pytest.raises(ValueError):
        register_experiment("bad name; rm -rf")  # not an identifier
