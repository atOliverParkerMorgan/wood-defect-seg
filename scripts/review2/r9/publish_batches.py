"""Which files of a built review page differ from the published artifact, in batches under the per-publish limit.

python publish_batches.py PAGE_DIR LISTING.txt OUT.json [MAX_MB]
LISTING.txt: the text of `Artifact list scope=files` for the page (lines with "path" ... sha256 <first 32 hex>).
OUT.json: [{"files": {published path: local path}, "mb": size}, ...]; index.html is the page itself, not in a batch.
"""
import hashlib
import json
import re
import sys
from pathlib import Path


def main(page, listing, out, max_mb=55.0):
    page = Path(page)
    pub = {}
    for line in Path(listing).read_text().splitlines():
        m = re.search(r'"([^"]+)"\s+\S+\s+\d+ bytes\s+sha256 ([0-9a-f]{16,64})', line)
        if m:
            pub[m.group(1)] = m.group(2)
    changed = []
    for f in sorted(p for p in page.rglob("*") if p.is_file()):
        rel = f.relative_to(page).as_posix()
        if rel in ("index.html", "artifact.html") or rel.endswith(".json") and rel != "review_index.js":
            continue
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        if rel not in pub or not h.startswith(pub[rel]):
            changed.append((rel, f, f.stat().st_size))
    batches, cur, size = [], {}, 0
    for rel, f, n in changed:
        if cur and size + n > max_mb * 1e6:
            batches.append({"files": cur, "mb": round(size / 1e6, 1)})
            cur, size = {}, 0
        cur[rel] = str(f.resolve())
        size += n
    if cur:
        batches.append({"files": cur, "mb": round(size / 1e6, 1)})
    gone = sorted(set(pub) - {f.relative_to(page).as_posix() for f in page.rglob("*") if f.is_file()} - {"index.html"})
    Path(out).write_text(json.dumps({"batches": batches, "removed": gone}, indent=1))
    print(len(changed), "changed files in", len(batches), "batches", [b["mb"] for b in batches], "; gone:", gone[:10])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], float(a[3]) if len(a) > 3 else 55.0)
