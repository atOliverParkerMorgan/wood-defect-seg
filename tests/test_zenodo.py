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
        self.calls, self.files, self.bucket = [], {}, "https://z/api/files/b1"

    def __call__(self, method, url, token, body=None, headers=None, length=None):
        assert token == "tok"
        self.calls.append((method, url))
        assert "publish" not in url, "the script must never publish"
        if method == "POST" and url.endswith("/deposit/depositions"):
            self.created = body["metadata"]
            return 201, {"id": 42, "metadata": {"prereserve_doi": {"doi": "10.5072/zenodo.42"}},
                         "links": {"bucket": self.bucket, "html": "https://z/deposit/42"}}
        if method == "GET" and url.rsplit("/", 2)[1] == "depositions":
            return 200, {"id": int(url.rsplit("/", 1)[1]), "links": {"bucket": self.bucket}}
        if method == "GET" and url.endswith("/files"):
            return 200, [{"filename": n, "checksum": m} for n, m in self.files.items()]
        if method == "PUT" and url.startswith(self.bucket + "/"):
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
    (p / "README.md").write_text("# Oak CT\n\n31 *Quercus* logs and **21** test parts in `test/`. DOI: [10.1/x](https://doi.org/10.1/x).\n\nSecond <para>.\n\n## Files\n\nx\n")
    z = tmp_path / "oak-ct-defects-v1.0.0.zenodo"
    z.mkdir()
    (z / "README.md").write_text("readme")
    (z / "3_test_set.zip").write_bytes(b"x" * 1000)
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
    assert '<a href="https://doi.org/10.1/x">10.1/x</a>' in md["description"] and "](" not in md["description"]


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
    assert zen.upload(cl, z, False, out=lines.append) == ["3_test_set.zip", "README.md"]
    assert zen.upload(cl, z, False, out=lines.append) == []          # re-run: everything already there
    (z / "README.md").write_text("changed")
    assert zen.upload(cl, z, False, out=lines.append) == ["README.md"]
    assert any("NOT published" in x for x in lines)
    assert not any("publish" in url for _, url in fake.calls)


def test_upload_uses_the_current_bucket_of_a_reopened_record(pkg):
    p, z = pkg
    fake = FakeZenodo()
    cl = zen.Client("tok", http=fake)
    zen.reserve(cl, p, False)
    fake.bucket = "https://z/api/files/b2"          # editing a published record can move its files
    assert zen.upload(cl, z, False, out=lambda *_: None) == ["3_test_set.zip", "README.md"]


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


CARD = """# oak-ct-defects-v1.0-baseline: baseline segmentation model for the oak CT defect dataset v1.0

nnU-Net fine-tuned on the 31 labelled logs.

- Dataset Dataset016_WoodFinal, trainer `PretrainedTrainer_300ep`,
  fold 5 (the official split).
- Patch 192^3.

## Scores

| a | b |
"""


@pytest.fixture
def model(pkg, tmp_path):
    p, _ = pkg
    (p / "CITATION.cff").write_text(CFF + 'doi: "10.5281/zenodo.7"\n')
    m = tmp_path / "model"
    m.mkdir()
    (m / "MODEL_CARD.md").write_text(CARD)
    (m / "oak-ct-defects-v1.0-baseline.zip").write_bytes(b"z" * 500)
    (m / "SHA256SUMS").write_text("x")
    return m, p


def test_model_record_is_cc_by_sa_software_linked_to_the_dataset(model):
    m, p = model
    md = zen.model_metadata(m, p)
    assert md["upload_type"] == "software" and md["license"] == "cc-by-sa-4.0"
    assert md["title"] == ("oak-ct-defects-v1.0-baseline: baseline segmentation model for the oak CT defect dataset "
                           "v1.0 (v1.0.0)")
    rel = {r["relation"]: r for r in md["related_identifiers"]}
    assert rel["isDerivedFrom"]["identifier"] == "10.5281/zenodo.7" and rel["isDerivedFrom"]["scheme"] == "doi"
    assert rel["isSupplementedBy"]["identifier"] == "https://github.com/example/wood-defect-seg"
    assert rel["references"]["identifier"].startswith("arXiv:")
    d = md["description"]
    assert "<p>nnU-Net fine-tuned on the 31 labelled logs.</p>" in d
    assert ("<ul><li>Dataset Dataset016_WoodFinal, trainer <code>PretrainedTrainer_300ep</code>, fold 5 (the official "
            "split).</li><li>Patch 192^3.</li></ul>") in d
    assert "Scores" not in d.split("</ul>")[0]


def test_model_record_needs_the_dataset_doi_first(pkg, tmp_path):
    p, _ = pkg                                   # CITATION.cff without a DOI: the dataset is not reserved yet
    m = tmp_path / "model"
    m.mkdir()
    (m / "MODEL_CARD.md").write_text(CARD)
    with pytest.raises(SystemExit, match="no DOI"):
        zen.model_metadata(m, p)


def test_model_draft_is_made_once_and_uploaded_without_publishing(model):
    m, p = model
    fake = FakeZenodo()
    cl = zen.Client("tok", http=fake)
    rec = zen.reserve_model(cl, m, p, False)
    assert fake.created["license"] == "cc-by-sa-4.0"
    assert zen.reserve_model(cl, m, p, False) == rec                 # a re-run finds the draft
    assert sum(1 for c in fake.calls if c[0] == "POST") == 1
    assert sorted(zen.upload(cl, m, False, out=lambda _: None)) == ["MODEL_CARD.md", "SHA256SUMS",
                                                                     "oak-ct-defects-v1.0-baseline.zip"]
    assert json.loads((m.parent / "zenodo_state.json").read_text())["model"]["id"] == 42
    assert not any("publish" in url for _, url in fake.calls)


def test_status_needs_a_draft_and_finds_it_from_inside_the_package(pkg, monkeypatch):
    p, z = pkg
    with pytest.raises(SystemExit, match="no draft for oak-ct-defects-v1.0.0"):
        zen.draft(p, False)
    zen.reserve(zen.Client("tok", http=FakeZenodo()), p, False)
    monkeypatch.chdir(p)
    assert zen.draft(Path(".").resolve(), False)["id"] == 42          # main() resolves "." to the package's name
    assert zen.draft(z, False)["id"] == 42                            # the .zenodo set shares the package's draft
    with pytest.raises(SystemExit, match="no draft"):
        zen.draft(p, True)                                            # the sandbox has none
