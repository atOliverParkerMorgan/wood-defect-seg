"""Assemble the final labelmap from the consensus and per-component decisions."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, Sequence

import numpy as np

from wood_seg.annotation.components import bbox_slices, label_class
from wood_seg.annotation.consensus import inside_votes
from wood_seg.annotation.volumes import LABEL_BACKGROUND, LABEL_WOOD

DECISIONS = ("keep", "delete", "relabel")


def merge(defaults: Dict[str, dict], agent_rows: Iterable[dict], human: Dict[str, dict],
          min_agent_conf: float = 0.7, lo: float = 0.15, hi: float = 0.85) -> Dict[str, dict]:
    """Human beats agent beats default.

    A confident agent verdict replaces an uncertain default. When the agent contradicts a
    default the filter was itself confident about, the default stands until a human decides;
    those conflicts are what the review queue is for.
    """
    final = {cid: dict(d) for cid, d in defaults.items()}
    for row in agent_rows:
        cid = row.get("id")
        verdict = row.get("verdict")
        if cid not in final or verdict not in DECISIONS:
            continue
        if float(row.get("confidence", 0.0)) < min_agent_conf:
            continue
        if verdict == "relabel" and not row.get("new_class"):
            continue
        d = final[cid]
        p = d.get("p_keep")
        confident_default = d.get("source") == "filter" and p is not None and (p <= lo or p >= hi)
        if confident_default and verdict != d["decision"]:
            d["conflict"] = verdict
            continue
        final[cid] = {"decision": verdict, "cls": row.get("new_class"),
                      "source": f"agent:{row.get('backend', '?')}",
                      "confidence": float(row.get("confidence", 0.0))}
    for cid, h in human.items():
        if cid in final and h.get("decision") in DECISIONS:
            final[cid] = {"decision": h["decision"], "cls": h.get("cls"), "source": "human"}
    return final


def _written(comp: np.ndarray, votes: np.ndarray, n: int) -> np.ndarray:
    """The voxels a kept component contributes: its majority core, or all of it if it has none."""
    core = comp & (votes.astype(np.uint16) * 2 > n)
    return core if core.any() else comp


def kept_mask(voters: Sequence[np.ndarray], records: Sequence[dict], decisions: Dict[str, dict], cls: int,
              sources: Sequence[str] = ("human",)) -> np.ndarray:
    """The voxels `build` writes for keep decisions of *cls* that came from *sources*."""
    votes, lab, _ = label_class(voters, cls)
    out = np.zeros(lab.shape, bool)
    for r in records:
        d = decisions.get(r["id"]) or {}
        if r["cls"] != cls or d.get("decision") != "keep" or d.get("source") not in sources:
            continue
        sl = bbox_slices(r)
        out[sl] |= _written(lab[sl] == r["k"], votes[sl], len(voters))
    return out


def written_as(voters: Sequence[np.ndarray], records: Sequence[dict], decisions: Dict[str, dict], target: int,
               sources: Sequence[str] = ("human",)) -> np.ndarray:
    """The voxels `build` writes as class *target* for decisions from *sources*: keeps of *target* components and
    relabels to *target* (round 6: the author's insect keeps and crack relabels outrank the insect/crack rule)."""
    out = None
    by_cls: Dict[int, list] = defaultdict(list)
    for r in records:
        d = decisions.get(r["id"]) or {}
        if d.get("source") not in sources:
            continue
        if (d.get("decision") == "keep" and r["cls"] == target) or \
                (d.get("decision") == "relabel" and int(d.get("cls", -1)) == target):
            by_cls[r["cls"]].append(r)
    for c, recs in by_cls.items():
        votes, lab, _ = label_class(voters, c)
        if out is None:
            out = np.zeros(lab.shape, bool)
        for r in recs:
            sl = bbox_slices(r)
            out[sl] |= _written(lab[sl] == r["k"], votes[sl], len(voters))
    if out is None:
        out = np.zeros(np.asarray(voters[0]).shape, bool)
    return out


def build(voters: Sequence[np.ndarray], consensus: np.ndarray, records: Sequence[dict],
          decisions: Dict[str, dict]) -> tuple:
    """Deletes (and the old voxels of relabels) first, then keeps and relabels.

    A kept component contributes its majority voxels, or its whole union if no voxel had a
    majority, which is how a defect only one model saw survives once a reviewer confirms it.
    Deleted voxels fall back to healthy wood when most voters put them inside the log.
    """
    final = consensus.copy()
    n = len(voters)
    by_cls = defaultdict(list)
    for r in records:
        by_cls[r["cls"]].append(r)
    labelled = {}
    for c, recs in by_cls.items():
        votes, lab, _ = label_class(voters, c)
        labelled[c] = (votes, lab)
        for r in recs:
            if decisions[r["id"]]["decision"] not in ("delete", "relabel"):
                continue
            sl = bbox_slices(r)
            comp = lab[sl] == r["k"]
            view = final[sl]
            inside = inside_votes([v[sl] for v in voters]).astype(np.uint16)
            fallback = np.where(inside * 2 >= n, LABEL_WOOD, LABEL_BACKGROUND).astype(np.uint8)
            m = comp & (view == c)
            view[m] = fallback[m]

    tally = Counter()
    for c, recs in by_cls.items():
        votes, lab = labelled[c]
        for r in recs:
            d = decisions[r["id"]]
            tally[(c, d["decision"], d.get("source", "?"))] += 1
            if d["decision"] == "delete":
                continue
            sl = bbox_slices(r)
            core = _written(lab[sl] == r["k"], votes[sl], n)
            final[sl][core] = c if d["decision"] == "keep" else int(d["cls"])
    provenance = [{"cls": c, "decision": dec, "source": src, "components": k}
                  for (c, dec, src), k in sorted(tally.items())]
    return final, provenance
