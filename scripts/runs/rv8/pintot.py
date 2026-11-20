import json, glob, collections
rel = {p["id"]: p.get("release") for p in json.load(open("data/annotation/human_review2/pins_2026-11-17.json"))["pins"]}
tgt = {p["id"]: p.get("target") for p in json.load(open("data/annotation/human_review2/pins_2026-11-17.json"))["pins"]}
ok = n = 0; by = collections.defaultdict(lambda: [0, 0])
for f in glob.glob("data/annotation/cases/*/pins.json"):
    for r in json.load(open(f))["pins"]:
        pid = r.get("fill_of") or r.get("stroke_of") or r["id"].split("#")[0]
        ok += r["ok"]; n += 1
        if rel.get(pid) == "2026-11-14":
            k = (f.split("/")[-2], r["target"]); by[k][0] += r["ok"]; by[k][1] += 1
print("all records", ok, n)
for k in sorted(by): print(k, by[k])
print("new", sum(v[0] for v in by.values()), sum(v[1] for v in by.values()))
