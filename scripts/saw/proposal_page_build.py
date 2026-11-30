# Inline OUT_DIR/f/frames.json (scripts/saw/proposal_sprites.py) into scripts/saw/proposal_page.html copied to OUT_DIR/template.html:
#   python proposal_page_build.py OUT_DIR
import json, sys
S = sys.argv[1]
F = json.load(open(f"{S}/f/frames.json"))
tpl = open(f"{S}/template.html").read()
open(f"{S}/index.html", "w").write(tpl.replace("/*FRAMES*/null", json.dumps(F).replace("<", "\\u003c")))
print("ok", len(tpl))
