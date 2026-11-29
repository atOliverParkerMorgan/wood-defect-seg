"""The sawmill page (docs/specs/SAWMILL_LAYERS.md): prose plus tables built from the per-log results.

    python report_page.py RESULTS_DIR OUT_HTML

RESULTS_DIR holds copies of data/derived/{log_report,sawing,knots,knot_state,anatomy}/<release>/ (JSON and CSV only)
in subfolders of those names. Missing results leave their table out.
"""
from __future__ import annotations

import csv
import glob
import html
import json
import sys
from collections import Counter
from pathlib import Path


def _load(d: Path, sub: str, pat: str = "DUB_*.json"):
    return {Path(f).stem: json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(d / sub / pat)))}


def _num(c: str) -> int:
    return int(c.split("_")[1])


def fmt(v, nd=1):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return html.escape(str(v))


def tables(d: Path) -> dict:
    rep = _load(d, "log_report")
    saw = _load(d, "sawing")
    kn = _load(d, "knots")
    st = {}
    for f in sorted(glob.glob(str(d / "knot_state" / "*_state.csv"))):
        st[Path(f).stem.replace("_state", "")] = list(csv.DictReader(open(f)))
    out = {}
    if rep:
        rows = []
        for c in sorted(rep, key=_num):
            r = rep[c]
            k = r["knots"]
            ct = r["cracks"].get("types", {})
            states = Counter(x["state"] for x in st.get(c, []))
            rows.append(f"<tr><td>{c}</td><td>{fmt(r['length_m'], 2)}</td>"
                        f"<td>{fmt(r['diameter']['under_bark_mid_mm'], 0)}</td>"
                        f"<td>{fmt(r['diameter']['taper_mm_per_m'], 0)}</td>"
                        f"<td>{fmt(r['diameter']['ovality_median'], 2)}</td><td>{fmt(r['sweep_mm'], 0)}</td>"
                        f"<td>{fmt(r['pith']['eccentricity_median_mm'], 0)}</td>"
                        f"<td>{fmt(r['bark']['outer_mm'], 1)}/{fmt(r['bark']['inner_mm'], 1)}</td>"
                        f"<td>{fmt(k['knot_d10_per_m'])}</td><td>{fmt(k['knot_d_max_mm'], 0)}</td>"
                        f"<td>{states.get('dead', 0) + states.get('partly', 0)}/{sum(states.values())}</td>"
                        f"<td>{k['traces']}</td>"
                        f"<td>{fmt(r['cracks']['heart_check_share_of_length'], 2)}</td>"
                        f"<td>{fmt(ct.get('ring_shake', {}).get('share_of_length', 0), 2)}</td>"
                        f"<td>{fmt(100 * r['rot']['share_of_volume'], 1)}</td>"
                        f"<td>{r['insect'].get('galleries', 0)} / {fmt(r['insect'].get('crack_shaped_deep_cm3', 0), 0)}</td>"
                        f"<td>{html.escape(r['condition'].split(' (')[0])}</td></tr>")
        out["report"] = "\n".join(rows)
        cond = Counter(r["condition"] for r in rep.values())
        out["cond"] = cond
        vols = [(r["volume"]["huber_cm3"], r["volume"]["under_bark_cm3"], r["volume"]["inner_bark_share_of_ub_pct"],
                 r["condition"]) for r in rep.values() if "volume" in r]
        out["vols"] = vols
    if saw:
        rows = []
        gains = []
        for c in sorted(saw, key=_num):
            s = saw[c]
            gains.append(s["gain_best_vs_median"] or 0)
            g = s["best"]["grades"]
            w = s["worst"]["grades"]
            rows.append(f"<tr><td>{c}</td><td>{s['best']['theta']:.0f}°</td>"
                        f"<td>{''.join(f'{v}{k}' for k, v in g.items() if v)}</td>"
                        f"<td>{''.join(f'{v}{k}' for k, v in w.items() if v)}</td>"
                        f"<td>{100 * (s['gain_best_vs_median'] or 0):.0f} %</td>"
                        f"<td>{100 * s['gain_best_vs_worst']:.0f} %</td></tr>")
        out["saw"] = "\n".join(rows)
        ex = sorted(saw, key=lambda c: saw[c]["gain_best_vs_median"] or 0)[len(saw) * 3 // 4]
        out["saw_ex"] = (f"{ex}, gain {100 * (saw[ex]['gain_best_vs_median'] or 0):.0f} % over the median rotation "
                         f"(best {saw[ex]['best']['theta']:.0f}°, worst {saw[ex]['worst']['theta']:.0f}°)")
        out["saw_ex_case"] = ex
        gains.sort()
        out["saw_gain"] = (gains[len(gains) // 2], gains[0], gains[-1], len(gains))
    if kn:
        tot = Counter()
        n_split = n_merge = 0
        for c, j in kn.items():
            if c.startswith("DUB"):
                tot.update(j["kinds"])
                n_split += j.get("n_split", 0)
                n_merge += len(j.get("merged", []))
        out["kinds"] = (tot, n_split, n_merge)
    if st:
        tot = Counter()
        for c, rows in st.items():
            if c.startswith("DUB"):
                tot.update(x["state"] for x in rows if float(x["d_max_mm"]) >= 10)
        out["states"] = tot
    return out


if __name__ == "__main__":
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    T = tables(d)
    tpl = (Path(__file__).with_name("report_page.html")).read_text()
    rep_rows = T.get("report", "")
    kinds, n_split, n_merge = T.get("kinds", (Counter(), 0, 0))
    states = T.get("states", Counter())
    sg = T.get("saw_gain", (0, 0, 0, 0))
    cond = T.get("cond", Counter())
    vols = T.get("vols", [])
    fresh = [v for v in vols if v[3].startswith("fresh")]
    subs = {
        "{{REPORT_ROWS}}": rep_rows,
        "{{SAW_ROWS}}": T.get("saw", ""),
        "{{K_KNOT}}": f"{kinds.get('knot', 0):,}", "{{K_TRACE}}": f"{kinds.get('trace', 0):,}",
        "{{K_SPECK}}": f"{kinds.get('speck', 0):,}", "{{K_EDGE}}": f"{kinds.get('edge', 0):,}",
        "{{K_SPLIT}}": f"{n_split:,}", "{{K_MERGE}}": f"{n_merge:,}",
        "{{S_SOUND}}": f"{states.get('sound', 0):,}", "{{S_DEAD}}": f"{states.get('dead', 0):,}",
        "{{S_PARTLY}}": f"{states.get('partly', 0):,}", "{{S_UNSURE}}": f"{states.get('unsure', 0):,}",
        "{{SAW_MED}}": f"{100 * sg[0]:.0f}", "{{SAW_MIN}}": f"{100 * sg[1]:.0f}", "{{SAW_MAX}}": f"{100 * sg[2]:.0f}",
        "{{SAW_N}}": str(sg[3]),
        "{{SAW_EX}}": T.get("saw_ex", ""),
        "{{C_FRESH}}": str(sum(v for k, v in cond.items() if k.startswith("fresh"))),
        "{{C_STORED}}": str(sum(v for k, v in cond.items() if k.startswith("stored"))),
        "{{C_NEITHER}}": str(sum(v for k, v in cond.items() if k.startswith("neither"))),
        "{{IB_SHARE}}": f"{sum(v[2] for v in fresh) / max(len(fresh), 1):.1f}",
    }
    for k, v in subs.items():
        tpl = tpl.replace(k, v)
    out.write_text(tpl)
    if T.get("saw_ex_case"):
        from PIL import Image
        im = Image.open(d / "sawing" / f"{T['saw_ex_case']}.png").convert("RGB")
        im = im.resize((1400, int(im.height * 1400 / im.width)))
        im.save(out.parent / "img" / "sawing_example.jpg", quality=82)
    print("written", out, {k: v for k, v in subs.items() if "ROWS" not in k})
