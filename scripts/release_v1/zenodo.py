"""Dataset v1.0: a Zenodo record for the package, as a DRAFT. This script never publishes: publishing makes the record
public and permanent, so it stays the author's click on the record's page.

    export ZENODO_TOKEN=...        (zenodo.org > Applications > Personal access tokens, scopes deposit:write)
    python zenodo.py reserve PACKAGE_DIR [--sandbox]          -> a draft with the package's metadata and a reserved DOI
    # rebuild the documents with that DOI (v1_docs.sh DOI=... DATE=... VERSION=1.0.0 ZENODO=1), check_package.py OK
    python zenodo.py upload PACKAGE_DIR.zenodo [--sandbox]    -> uploads the flat Zenodo set; skips files already there
                                                                 with the same MD5, so it can be re-run after a break
    python zenodo.py metadata PACKAGE_DIR [--sandbox]          -> refresh the draft's metadata from the rebuilt package
    python zenodo.py status PACKAGE_DIR [--sandbox]            -> the draft's files and links (PACKAGE_DIR defaults to
                                                                  the current folder)
    python zenodo.py model MODEL_DIR --package PACKAGE_DIR [--sandbox]
                                                               -> the baseline model's own draft (a record has one licence:
                                                                  the model is CC BY-SA 4.0, the data CC BY 4.0), linked
                                                                  to the dataset's DOI from the package's CITATION.cff, and
                                                                  MODEL_DIR's files uploaded (resumable like `upload`)

The draft's id is kept in zenodo_state.json next to the package (never the token). Standard library only, so it runs
on the cluster's login node too (uploading is network work, not compute; the Zenodo set is ~18 GB).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

HOSTS = {False: "https://zenodo.org", True: "https://sandbox.zenodo.org"}
AFFILIATION = "Faculty of Information Technology, Czech Technical University in Prague"


def _http(method: str, url: str, token: str, body=None, headers: Optional[dict] = None, length: Optional[int] = None):
    h = {"Authorization": f"Bearer {token}", **(headers or {})}
    if isinstance(body, (dict, list)):
        body = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    if length is not None:
        h["Content-Length"] = str(length)
    req = urllib.request.Request(url, data=body, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
            return r.status, (json.loads(data) if data else {})
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {url}: HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}")


class Client:
    def __init__(self, token: str, sandbox: bool = False, http: Callable = _http):
        self.base, self.token, self.http = HOSTS[sandbox] + "/api", token, http

    def call(self, method, path, body=None, **kw):
        url = path if path.startswith("http") else self.base + path
        return self.http(method, url, self.token, body, **kw)[1]


def cff(package: Path) -> dict:
    """The few CITATION.cff fields the record needs (a flat reader: the file is our own template)."""
    text = (package / "CITATION.cff").read_text()
    get = lambda k: (re.search(rf'^{k}:\s*"?([^"\n]*)"?\s*$', text, re.M) or [None, ""])[1]  # noqa: E731
    kw = re.search(r"^keywords:\n((?:\s+- .*\n?)+)", text, re.M)
    return {"title": get("title"), "version": get("version"), "repo": get("repository-code"), "doi": get("doi"),
            "keywords": [k.strip()[2:].strip() for k in kw.group(1).splitlines() if k.strip()] if kw else []}


def description(package: Path, doc: str = "README.md",
                tail: str = "Start with 0_README.md below: it says which file to download for which use. All zips unpack into "
                            "one folder, oak-ct-defects/.") -> str:
    """The document's opening (title to the first second-level heading) as simple HTML paragraphs."""
    text = (package / doc).read_text()
    head = text.split("\n## ", 1)[0]
    paras = [p.strip() for p in re.split(r"\n\s*\n", head) if p.strip() and not p.startswith("# ")]
    def inline(t: str) -> str:
        t = html.escape(t)
        t = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        t = re.sub(r"(?<!\*)\*([^*\s][^*]*?)\*(?!\*)", r"<em>\1</em>", t)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", t)

    out = []
    for p in paras:
        if p.startswith("- "):                     # a bullet list: items start with "- ", continuation lines do not
            items = [" ".join(x.split()) for x in re.split(r"(?m)^- ", p) if x.strip()]
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
        else:
            out.append(f"<p>{inline(' '.join(line.strip() for line in p.splitlines()))}</p>")
    out.append(f"<p>{tail}</p>")
    return "\n".join(out)


def metadata(package: Path, reserve: bool = False) -> dict:
    c = cff(package)
    title = c["title"] + (f" (v{c['version']})" if c["version"] else "")
    md = {"upload_type": "dataset", "title": title, "description": description(package),
          "creators": [{"name": "Morgan, Oliver Parker", "affiliation": AFFILIATION}],
          "access_right": "open", "license": "cc-by-4.0", "keywords": c["keywords"], "version": c["version"]}
    if c["repo"] and not c["repo"].startswith("{"):
        md["related_identifiers"] = [{"identifier": c["repo"], "relation": "isSupplementedBy",
                                      "resource_type": "software", "scheme": "url"}]
    if reserve:
        md["prereserve_doi"] = True
    elif c["doi"]:
        md["doi"] = c["doi"]
    return md


NNFOUNDATION = "arXiv:2609.26924"     # the nnFoundation paper; the model is fine-tuned from its CNN checkpoint


def model_metadata(model: Path, package: Path) -> dict:
    """The model record: title and opening from MODEL_CARD.md, version, keywords, repository and the dataset's DOI from
    the package's CITATION.cff (so the dataset's DOI must be reserved and the package rebuilt with it first)."""
    c = cff(package)
    if not c["doi"]:
        raise SystemExit(f"{package}/CITATION.cff has no DOI: reserve the dataset's record and rebuild the package "
                         "documents with its DOI first")
    card = (model / "MODEL_CARD.md").read_text()
    title = re.search(r"^# (.+)$", card, re.M).group(1).strip()
    rel = [{"identifier": c["doi"], "relation": "isDerivedFrom", "resource_type": "dataset", "scheme": "doi"},
           {"identifier": NNFOUNDATION, "relation": "references", "resource_type": "publication-preprint",
            "scheme": "arxiv"}]
    if c["repo"] and not c["repo"].startswith("{"):
        rel.append({"identifier": c["repo"], "relation": "isSupplementedBy", "resource_type": "software",
                    "scheme": "url"})
    return {"upload_type": "software", "title": title + (f" (v{c['version']})" if c["version"] else ""),
            "description": description(model, "MODEL_CARD.md", "Scores, use and limits: MODEL_CARD.md in the record. "
                                       "Data: the dataset record linked below."),
            "creators": [{"name": "Morgan, Oliver Parker", "affiliation": AFFILIATION}],
            "access_right": "open", "license": "cc-by-sa-4.0",
            "keywords": c["keywords"] + ["nnU-Net", "segmentation model"], "version": c["version"],
            "related_identifiers": rel}


def reserve_model(cl: Client, model: Path, package: Path, sandbox: bool) -> dict:
    """A draft for the model (once; a re-run finds it in zenodo_state.json next to MODEL_DIR)."""
    rec, where = load_state(model, sandbox)
    if rec.get("id"):
        return rec
    d = cl.call("POST", "/deposit/depositions", {"metadata": model_metadata(model, package)})
    rec = {"id": d["id"], "bucket": d["links"]["bucket"], "html": d["links"]["html"]}
    save_state(where, rec)
    print(f"model draft {rec['id']}\n  {rec['html']}")
    return rec


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def state_path(package: Path) -> tuple:
    name = package.name[: -len(".zenodo")] if package.name.endswith(".zenodo") else package.name
    return package.parent / "zenodo_state.json", name


def load_state(package: Path, sandbox: bool) -> dict:
    p, name = state_path(package)
    s = json.loads(p.read_text()) if p.exists() else {}
    key = f"{name}{'@sandbox' if sandbox else ''}"
    return s.get(key, {}), (p, s, key)


def draft(path: Path, sandbox: bool) -> dict:
    """The draft recorded for PATH (a package, its .zenodo set or a model folder), or a clear stop when there is none."""
    rec, (p, _, key) = load_state(path, sandbox)
    if not rec.get("id"):
        raise SystemExit(f"no draft for {key or path} in {p}: run `reserve` on the package (or `model`) first")
    return rec


def save_state(where, rec: dict):
    p, s, key = where
    s[key] = rec
    p.write_text(json.dumps(s, indent=1))


def reserve(cl: Client, package: Path, sandbox: bool) -> dict:
    rec, where = load_state(package, sandbox)
    if rec.get("id"):
        raise SystemExit(f"a draft exists already: {rec['html']} (id {rec['id']}, DOI {rec['doi']}); "
                         "delete zenodo_state.json's entry only if that draft was discarded on Zenodo")
    d = cl.call("POST", "/deposit/depositions", {"metadata": metadata(package, reserve=True)})
    rec = {"id": d["id"], "doi": d["metadata"]["prereserve_doi"]["doi"], "bucket": d["links"]["bucket"],
           "html": d["links"]["html"]}
    save_state(where, rec)
    print(f"draft {rec['id']} with reserved DOI {rec['doi']}\n  {rec['html']}\n"
          f"Next: rebuild the package documents with DOI={rec['doi']} (v1_docs.sh), check_package.py, then upload.")
    return rec


def upload(cl: Client, zdir: Path, sandbox: bool, out=print) -> list:
    rec = draft(zdir, sandbox)
    have = {f["filename"]: f.get("checksum", "").replace("md5:", "") for f in
            cl.call("GET", f"/deposit/depositions/{rec['id']}/files")}
    # a published record that was reopened for editing can have another bucket than the one stored at the first upload
    links = cl.call("GET", f"/deposit/depositions/{rec['id']}").get("links") or {}
    bucket = links.get("bucket") or rec["bucket"]
    files = sorted(p for p in zdir.iterdir() if p.is_file())
    if any(p.is_dir() for p in zdir.iterdir()):
        raise SystemExit(f"{zdir} has folders: Zenodo keeps flat file names (build it with package.py --zenodo)")
    done = []
    for p in files:
        m = md5(p)
        if have.get(p.name) == m:
            out(f"have {p.name}")
            continue
        out(f"upload {p.name} ({p.stat().st_size / 1e9:.2f} GB)")
        with open(p, "rb") as f:
            r = cl.call("PUT", f"{bucket}/{p.name}", f, headers={"Content-Type": "application/octet-stream"},
                        length=p.stat().st_size)
        got = str(r.get("checksum", "")).replace("md5:", "")
        if got and got != m:
            raise SystemExit(f"{p.name}: Zenodo's checksum {got} is not the file's {m}; upload it again")
        done.append(p.name)
    extra = sorted(set(have) - {p.name for p in files})
    if extra:
        out(f"on the draft but not in {zdir.name}: {extra} (delete them on the record's page if they are stale)")
    out(f"uploaded {len(done)}, kept {len(files) - len(done)}. NOT published: review and publish at {rec['html']}")
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["reserve", "upload", "metadata", "status", "model"])
    ap.add_argument("path", type=Path, nargs="?", default=Path("."))
    ap.add_argument("--package", type=Path, help="model: the dataset package (its CITATION.cff holds the dataset DOI)")
    ap.add_argument("--sandbox", action="store_true", help="sandbox.zenodo.org (its own token) for a dry run")
    a = ap.parse_args(argv)
    a.path = a.path.resolve()              # "." becomes the folder's own name, which keys its draft in the state file
    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        raise SystemExit("set ZENODO_TOKEN (a personal access token with deposit:write)")
    cl = Client(token, a.sandbox)
    if a.cmd == "model":
        if not a.package:
            raise SystemExit("model needs --package PACKAGE_DIR (the dataset package, rebuilt with its DOI)")
        model_metadata(a.path, a.package)          # fails before any call when the package has no DOI yet
        reserve_model(cl, a.path, a.package, a.sandbox)
        upload(cl, a.path, a.sandbox)
    elif a.cmd == "reserve":
        reserve(cl, a.path, a.sandbox)
    elif a.cmd == "upload":
        upload(cl, a.path, a.sandbox)
    elif a.cmd == "metadata":
        rec = draft(a.path, a.sandbox)
        md = metadata(a.path)
        md.pop("doi", None)          # the reserved DOI stays the draft's own
        md["prereserve_doi"] = True
        cl.call("PUT", f"/deposit/depositions/{rec['id']}", {"metadata": md})
        print(f"metadata of draft {rec['id']} refreshed from {a.path}")
    else:
        rec = draft(a.path, a.sandbox)
        d = cl.call("GET", f"/deposit/depositions/{rec['id']}")
        print(json.dumps({"state": d.get("state"), "submitted": d.get("submitted"), "doi": rec.get("doi"),
                          "html": d["links"].get("html"), "files": [f["filename"] for f in d.get("files", [])]},
                         indent=1))


if __name__ == "__main__":
    sys.exit(main())
