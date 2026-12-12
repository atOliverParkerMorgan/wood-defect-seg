"""scripts/release_v1/zenodo.py against a fake Zenodo: metadata from the package, a reserved DOI kept in the state
file, resumable uploads by MD5, and no call that publishes."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("zenodo_v1", ROOT / "scripts" / "release_v1" / "zenodo.py")
zen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zen)

CFF = """cff-version: 1.2.0
type: dataset
title: "Oak log CT defect segmentation dataset"
version: "1.0.0"
authors:
  - family-names: Morgan
license: CC-BY-4.0
repository-code: "https://github.com/example/wood-defect-seg"
keywords:
  - computed tomography
  - oak
"""


class FakeZenodo:
    def __init__(self):
        self.calls, self.files = [], {}

    def __call__(self, method, url, token, body=None, headers=None, length=None):
        assert token == "tok"
        self.calls.append((method, url))
        assert "publish" not in url, "the script must never publish"
        if method == "POST" and url.endswith("/deposit/depositions"):
            self.created = body["metadata"]
            return 201, {"id": 42, "metadata": {"prereserve_doi": {"doi": "10.5072/zenodo.42"}},
                         "links": {"bucket": "https://z/api/files/b1", "html": "https://z/deposit/42"}}
        if method == "GET" and url.endswith("/files"):
            return 200, [{"filename": n, "checksum": m} for n, m in self.files.items()]
        if method == "PUT" and url.startswith("https://z/api/files/b1/"):
            data = body.read()
            assert length == len(data)
            m = hashlib.md5(data).hexdigest()
            self.files[url.rsplit("/", 1)[1]] = m
            return 201, {"checksum": f"md5:{m}"}
        raise AssertionError((method, url))


@pytest.fixture
def pkg(tmp_path):
    p = tmp_path / "oak-ct-defects-v1.0.0"
    p.mkdir()
    (p / "CITATION.cff").write_text(CFF)
    (p / "README.md").write_text("# Oak CT\n\n31 *Quercus* logs and **21** gold parts in `logs/`.\n\nSecond <para>.\n\n## Files\n\nx\n")
    z = tmp_path / "oak-ct-defects-v1.0.0.zenodo"
    z.mkdir()
    (z / "README.md").write_text("readme")
    (z / "logs_ct.tar").write_bytes(b"x" * 1000)
    return p, z


def test_metadata_comes_from_the_package(pkg):
    p, _ = pkg
    md = zen.metadata(p, reserve=True)
    assert md["title"] == "Oak log CT defect segmentation dataset (v1.0.0)"
    assert md["license"] == "cc-by-4.0" and md["upload_type"] == "dataset" and md["prereserve_doi"]
    assert md["keywords"] == ["computed tomography", "oak"]
    assert md["related_identifiers"][0]["identifier"] == "https://github.com/example/wood-defect-seg"
    assert "<strong>21</strong>" in md["description"] and "<em>Quercus</em>" in md["description"] and "&lt;para&gt;" in md["description"]
    assert "Files" not in md["description"]


def test_reserve_then_resumable_upload_never_publishes(pkg):
    p, z = pkg
    fake = FakeZenodo()
    cl = zen.Client("tok", http=fake)
    rec = zen.reserve(cl, p, False)
    assert rec["doi"] == "10.5072/zenodo.42"
    assert json.loads((p.parent / "zenodo_state.json").read_text())["oak-ct-defects-v1.0.0"]["id"] == 42
    with pytest.raises(SystemExit):              # a second reserve would make a second draft
        zen.reserve(cl, p, False)
    lines = []
    assert zen.upload(cl, z, False, out=lines.append) == ["README.md", "logs_ct.tar"]
    assert zen.upload(cl, z, False, out=lines.append) == []          # re-run: everything already there
    (z / "README.md").write_text("changed")
    assert zen.upload(cl, z, False, out=lines.append) == ["README.md"]
    assert any("NOT published" in x for x in lines)
    assert not any("publish" in url for _, url in fake.calls)


def test_sandbox_keeps_its_own_draft(pkg):
    p, _ = pkg
    zen.reserve(zen.Client("tok", http=FakeZenodo()), p, False)
    zen.reserve(zen.Client("tok", sandbox=True, http=FakeZenodo()), p, True)
    s = json.loads((p.parent / "zenodo_state.json").read_text())
    assert set(s) == {"oak-ct-defects-v1.0.0", "oak-ct-defects-v1.0.0@sandbox"}


def test_upload_refuses_folders(pkg):
    p, z = pkg
    zen.reserve(zen.Client("tok", http=FakeZenodo()), p, False)
    (z / "logs").mkdir()
    with pytest.raises(SystemExit):
        zen.upload(zen.Client("tok", http=FakeZenodo()), z, False)
