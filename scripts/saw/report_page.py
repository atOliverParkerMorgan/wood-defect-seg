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
                        f"<td>{r['insect'].get('galleries', 0)} / {fmt(r['insect'].get('tunnels_deep_cm3', 0), 0)}</td>"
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
    # 10a: what survives at scanner grids (medians over the 31 logs)
    co = _load(d, "coarse")
    if co:
        import statistics as stt
        rows = []
        for cname, label in (("knot", "Knot"), ("knot10", "Knot ≥ 10 mm"), ("rot", "Rot"), ("bark", "Bark"),
                             ("crack", "Crack"), ("insect", "Insect")):
            cells = []
            for g in ("ctlog", "treetrace"):
                vk, ok = [], []
                for doc in co.values():
                    c = doc["grids"].get(g, {}).get("classes", {})
                    if cname == "knot10":
                        k = c.get("knot")
                        if k and k.get("knots_ge10"):
                            ok.append(k["knots_ge10_kept"] / k["knots_ge10"])
                            if k.get("knot_volume_ratio_median") is not None:
                                vk.append(k["knot_volume_ratio_median"])
                    elif cname in c:
                        vk.append(c[cname]["volume_kept"])
                        if c[cname]["objects"]:
                            ok.append(c[cname]["objects_kept_share"])
                cells.append(f"<td>{100 * stt.median(vk):.0f} %</td>" if vk else "<td>–</td>")
                cells.append(f"<td>{100 * stt.median(ok):.0f} %</td>" if ok else "<td>–</td>")
            rows.append(f"<tr><td class=\"l\">{label}</td>{''.join(cells)}</tr>")
        out["coarse"] = "\n".join(rows)
    # 7.5: a model against the labels, knot by knot, per source
    srcs = (("b01, gold parts held out (21)", "knot_match_b01", "dub_*.json"),
            ("b05, 5-fold CV on the logs (31), against the release", "knot_match_oof015", "DUB_*.json"))
    mrows = []
    # stems (configs/stems.json) and the CV folds: a log whose stem-mate was in another fold was predicted by a model
    # that trained on part of the same stem
    stems_p = Path(__file__).resolve().parents[2] / "configs" / "stems.json"
    folds_p = d / "oof015_folds.json"
    mate = {}
    if stems_p.exists() and folds_p.exists():
        fo = json.loads(folds_p.read_text())["folds"]
        for cs in json.loads(stems_p.read_text())["stems"].values():
            for c in cs:
                if c in fo:
                    mate[c] = any(o in fo and fo[o] != fo[c] for o in cs if o != c)
        out["leak_n"] = sum(mate.values())
        out["leak_of"] = len(fo)
    sets = []
    for label, sub, pat in srcs:
        km = _load(d, sub, pat)
        if not km:
            continue
        sets.append((label, sub, km))
        if sub == "knot_match_b01" and stems_p.exists():
            # fold 5 trained on all 31 logs: a gold log in a stem with any of them shares that stem with training
            gold_mates = {c for cs in json.loads(stems_p.read_text())["stems"].values()
                          if any(x.startswith("DUB_") for x in cs) for c in cs if c.startswith("dub_")}
            inn = {c: v for c, v in km.items() if c.split("_part")[0] in gold_mates}
            if inn:
                sets.append(("  … stem-mate in training", sub, inn))
                sets.append(("  … no stem-mate in training", sub, {c: v for c, v in km.items() if c not in inn}))
        if sub == "knot_match_oof015" and mate:
            sets.append(("  … stem-mate in training", sub, {c: v for c, v in km.items() if mate.get(c)}))
            sets.append(("  … no stem-mate in training", sub, {c: v for c, v in km.items() if not mate.get(c)}))
    for label, sub, km in sets:
        if not km:
            continue
        label = f"{label} ({len(km)})" if label.startswith("  …") else label
        for key, size in (("knot_all", "all"), ("knot_ge10", "≥ 10 mm")):
            ref = sum(v[key]["ref"] for v in km.values())
            mat = sum(v[key]["matched"] for v in km.values())

            def pooled(e, what="mae"):
                num = sum((v[key]["errors"][e][what] or 0) * v[key]["matched"] for v in km.values()
                          if v[key]["errors"][e].get(what) is not None)
                return num / max(mat, 1)
            mrows.append(f"<tr><td class=\"l\">{label}</td><td class=\"l\">{size}</td><td>{ref}</td><td>{mat}</td>"
                         f"<td>{100 * mat / max(ref, 1):.0f} %</td><td>{pooled('d_max_mm'):.1f} mm</td>"
                         f"<td>{pooled('d_max_mm', 'bias'):+.1f} mm</td><td>{pooled('minor_mm'):.1f} mm</td>"
                         f"<td>{pooled('inclination_deg'):.0f}°</td><td>{pooled('azimuth_deg'):.0f}°</td>"
                         f"<td>{pooled('z_insert_mm'):.1f} mm</td></tr>")
            if sub == "knot_match_b01" and key == "knot_ge10" and not label.startswith("  …"):
                out["m_g10"] = (100 * mat / max(ref, 1), pooled("d_max_mm"))
    out["match_rows"] = "\n".join(mrows)
    # indicative log grades (scripts/saw/log_grade.py): per log and group of features, the class it allows seen from
    # outside and with the scan
    gp = d / "log_grade" / "summary.csv"
    if gp.exists():
        g = {}
        for r in csv.DictReader(open(gp)):
            g.setdefault(r["case"], {})[r["view"]] = r
        order = ["A", "B", "C", "D", "reject"]
        groups = ("knots", "cracks", "rot", "insect", "shape")
        rows, worse, overall = [], Counter(), Counter()
        for c in sorted(g, key=_num):
            v, t = g[c].get("visible"), g[c].get("ct")
            if not v or not t:
                continue
            overall[(v["grade_defects_only"], t["grade_defects_only"])] += 1
            cells = []
            for k in groups:
                a_, b_ = v[f"class_{k}"], t[f"class_{k}"]
                drop = order.index(b_) > order.index(a_)
                worse[k] += drop
                cells.append(f"<td{' class=\"drop\"' if drop else ''}>{a_} → {b_}</td>" if drop else
                             f"<td>{a_}</td>")
            rows.append(f"<tr><td>{c}</td><td>{float(v['min_mid_diameter_mm']):.0f}</td>"
                        f"<td>{v['class_diameter']}</td><td><b>{v['grade_defects_only']}</b></td>"
                        f"<td><b>{t['grade_defects_only']}</b></td>{''.join(cells)}</tr>")
        out["grade_rows"] = "\n".join(rows)
        out["grade_worse"] = worse
        out["grade_overall"] = overall
        out["grade_n"] = len(rows)
    # proposed label fixes
    lp = _load(d, "label_proposals")
    if lp:
        out["prop"] = (sum(v["insect_to_crack"]["cm3"] for v in lp.values()),
                       sum(v["insect_to_crack"]["components"] for v in lp.values()),
                       sum(v["edge_knot_to_wood"]["cm3"] for v in lp.values()),
                       sum(v["edge_knot_to_bark"]["cm3"] for v in lp.values()),
                       sum(v["edge_knot_to_wood"]["pieces"] for v in lp.values()),
                       sum(1 for v in lp.values() if v["voxels_changed"]))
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
    subs["{{COARSE_ROWS}}"] = T.get("coarse", "")
    subs["{{GRADE_ROWS}}"] = T.get("grade_rows", "")
    subs["{{LEAK_N}}"] = str(T.get("leak_n", "–"))
    subs["{{LEAK_OF}}"] = str(T.get("leak_of", "–"))
    gw, go = T.get("grade_worse", Counter()), T.get("grade_overall", Counter())
    for k in ("knots", "cracks", "rot", "insect", "shape"):
        subs["{{GW_" + k.upper() + "}}"] = str(gw.get(k, 0))
    subs["{{G_N}}"] = str(T.get("grade_n", 0))
    vis = Counter(v for (v, _), n in go.items() for _ in range(n))
    cts = Counter(t for (_, t), n in go.items() for _ in range(n))
    subs["{{G_VIS}}"] = ", ".join(f"{k} {vis[k]}" for k in ("A", "B", "C", "D", "reject") if vis.get(k)) or "–"
    subs["{{G_CT}}"] = ", ".join(f"{k} {cts[k]}" for k in ("A", "B", "C", "D", "reject") if cts.get(k)) or "–"
    subs["{{MATCH_ROWS}}"] = T.get("match_rows", "")
    if T.get("m_g10"):
        subs["{{M_G10_REC}}"] = f"{T['m_g10'][0]:.0f}"
        subs["{{M_G10_D}}"] = f"{T['m_g10'][1]:.1f}"
    pr = T.get("prop")
    if pr:
        subs.update({"{{P_IC_CM3}}": f"{pr[0]:.0f}", "{{P_IC_N}}": f"{pr[1]:,}", "{{P_EW_CM3}}": f"{pr[2]:.0f}",
                     "{{P_EB_CM3}}": f"{pr[3]:.0f}", "{{P_EW_N}}": str(pr[4]), "{{P_LOGS}}": str(pr[5])})
    for k, v in subs.items():
        tpl = tpl.replace(k, v)
    out.write_text(tpl)
    if T.get("saw_ex_case"):
        from PIL import Image
        im = Image.open(d / "sawing" / f"{T['saw_ex_case']}.png").convert("RGB")
        im = im.resize((1400, int(im.height * 1400 / im.width)))
        im.save(out.parent / "img" / "sawing_example.jpg", quality=82)
    print("written", out, {k: v for k, v in subs.items() if "ROWS" not in k})
