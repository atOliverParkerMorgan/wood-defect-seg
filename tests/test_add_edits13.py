"""Round 13 edit registration: chains of voxel edits collapse to one consistent entry per log."""
import importlib.util, json
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("add_edits13", Path(__file__).parents[1] / "scripts/review2/r13/add_edits13.py")
ae = importlib.util.module_from_spec(spec); spec.loader.exec_module(ae)


def put(f, rows):
    f.parent.mkdir(parents=True, exist_ok=True); a = np.array(rows).reshape(-1, 5)
    np.savez(f, x=a[:, 0].astype(np.uint16), y=a[:, 1].astype(np.uint16), z=a[:, 2].astype(np.uint16), to=a[:, 3].astype(np.uint8), was=a[:, 4].astype(np.uint8))


def rows(k, t, w):
    return sorted(zip((k >> 32).tolist(), ((k >> 16) & 0xFFFF).tolist(), (k & 0xFFFF).tolist(), t.tolist(), w.tolist()))


def test_chain_keeps_first_was_and_last_to(tmp_path):
    put(tmp_path / "a.npz", [(511, 3, 1800, 4, 1), (0, 0, 0, 2, 1), (5, 5, 5, 6, 0)])
    put(tmp_path / "b.npz", [(0, 0, 0, 1, 2), (511, 3, 1800, 5, 4), (7, 8, 9, 3, 1)])      # the first voxel goes back to where it was
    assert rows(*ae.chain([tmp_path / "a.npz", tmp_path / "b.npz"])) == [(5, 5, 5, 6, 0), (7, 8, 9, 3, 1), (511, 3, 1800, 5, 1)]


def test_chain_refuses_what_does_not_follow(tmp_path):
    put(tmp_path / "a.npz", [(1, 1, 1, 4, 1)]); put(tmp_path / "b.npz", [(1, 1, 1, 5, 2)]); put(tmp_path / "c.npz", [(1, 1, 1, 5, 2), (1, 1, 1, 6, 2)])
    with pytest.raises(SystemExit):
        ae.chain([tmp_path / "a.npz", tmp_path / "b.npz"])
    with pytest.raises(SystemExit):
        ae.chain([tmp_path / "c.npz"])


def test_registry_entry_is_added_then_replaced(tmp_path, monkeypatch):
    (tmp_path / "configs/edits").mkdir(parents=True)
    (tmp_path / "configs/edits.json").write_text('{"about": "x", "edits": [\n {"id": "old", "case": "DUB_2"}\n]\n}\n')
    monkeypatch.setattr(ae, "ROOT", tmp_path)
    put(tmp_path / "s/DUB_2.npz", [(1, 1, 1, 4, 1)]); put(tmp_path / "s/DUB_10.npz", [(1, 1, 1, 4, 1), (2, 1, 1, 4, 1)])
    ae.main("k", "{n}: {by}", [tmp_path / "s"]); ae.main("k", "again {n}", [tmp_path / "s"])
    ed = json.loads((tmp_path / "configs/edits.json").read_text())["edits"]
    assert [e["id"] for e in ed] == ["old", "c13-DUB_2-k", "c13-DUB_10-k"] and ed[2]["why"] == "again 2"
    assert (tmp_path / "configs" / ed[1]["file"]).exists()
