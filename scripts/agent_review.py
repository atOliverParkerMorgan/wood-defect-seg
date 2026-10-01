#!/usr/bin/env python3
"""Have a vision-capable agent review candidate components, and score it against the gold set.

Runs on the machine where Claude Code is logged in; standard library only.

    # review one log's queue with Claude (uses your Claude Code subscription)
    python3 scripts/agent_review.py review data/annotation/cases/DUB_10/tasks.json \
        --out data/annotation/cases/DUB_10/agent_claude.jsonl

    # same with GLM through Claude Code + the Z.ai vision MCP server (see docs/AGENTIC_ANNOTATION.md)
    python3 scripts/agent_review.py review ... --backend glm --env-file ~/.config/wood-seg/glm.env \
        --out .../agent_glm.jsonl

    # second Claude subscription on the other half of the tasks
    CLAUDE_CONFIG_DIR=~/.claude-second python3 scripts/agent_review.py review ... --shard 1/2

    # how good is it? (gold tasks carry the reference decision)
    python3 scripts/agent_review.py evaluate data/annotation/gold_benchmark/tasks.json \
        data/annotation/gold_benchmark/agent_claude.jsonl

Progress is appended line by line, so an interrupted or rate-limited run resumes where it
stopped when started again with the same --out.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLASSES = {2: "Knot", 3: "Rot", 4: "Bark", 5: "Crack", 6: "Insect damage"}
NAME_TO_CLASS = {v.lower(): k for k, v in CLASSES.items()}
NAME_TO_CLASS.update({"insect": 6, "insects": 6, "knots": 2, "cracks": 5})
LIMIT_RE = re.compile(r"(usage|rate|weekly|daily|session|5-hour) limit|limit reached|hit your .*limit|"
                      r"quota|overloaded", re.I)
GLM_TOOL = "mcp__zai-mcp-server__image_analysis"

PROMPT = """You are reviewing automatic segmentations of internal defects in X-ray CT scans of oak logs.
Read the annotation guideline carefully; it defines the classes and the decision rules.

<guideline>
{guideline}
</guideline>

Each image shows ONE candidate component. Top row: CT only. Bottom row: the same views with the
candidate outlined in YELLOW, other predicted defects outlined thinly in their class colours and the
log boundary in white. Panel A is the cross-section through the candidate, B and C run along the log
(horizontal = along the log). Top right: the whole cross-section with the crop marked. Scale bars are
5 mm. Brighter = denser.

{how_to_look}

Tasks:
{tasks}

Answer with ONLY a JSON array, one object per task, in the same order as the tasks:
[{{"id": "<task id>", "verdict": "keep" | "delete" | "relabel" | "unsure",
   "new_class": "<Knot|Rot|Bark|Crack|Insect damage, only for relabel>",
   "confidence": <0.0-1.0>, "reason": "<at most 20 words>"}}]
"""

HOW_READ = "Open every image with the Read tool before deciding. Do not guess from the task text."
HOW_GLM = ("Analyse every image with the image_analysis tool, passing its absolute path, and ask it to "
           "describe the yellow-outlined structure and its surroundings in detail. Decide yourself from "
           "that description and the guideline.")


def find_claude() -> str:
    env = os.environ.get("WOODSEG_CLAUDE_BIN")
    if env:
        return env
    found = shutil.which("claude")
    if found:
        return found
    pattern = str(Path.home() / ".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude")
    hits = sorted(glob.glob(pattern), key=lambda p: [int(x) for x in re.findall(r"\d+", p)])
    if hits:
        return hits[-1]
    sys.exit("claude CLI not found; set WOODSEG_CLAUDE_BIN")


def read_env_file(path: Path) -> dict:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = os.path.expanduser(v.strip().strip('"').strip("'"))
    return env


def load_tasks(path: Path) -> list:
    doc = json.loads(path.read_text())
    return doc["tasks"] if isinstance(doc, dict) else doc


def done_ids(out: Path) -> set:
    if not out.exists():
        return set()
    return {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()}


def task_line(i: int, t: dict, root: Path) -> str:
    img = (root / t["image"]).resolve()
    return (f"{i}. id={t['id']}  image={img}  candidate={t['cls_name']}  "
            f"size ~{t['vol_mm3']:.1f} mm3 ({t['along_log_mm']:.1f} mm along the log, "
            f"{t['cross_mm']:.1f} mm across)")


def extract_array(text: str):
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("no JSON array in the answer")
    return json.loads(text[start:end + 1])


def normalise(row: dict, task: dict, backend: str, model: str) -> dict:
    verdict = str(row.get("verdict", "unsure")).strip().lower()
    if verdict not in ("keep", "delete", "relabel", "unsure"):
        verdict = "unsure"
    new_class = None
    if verdict == "relabel":
        new_class = NAME_TO_CLASS.get(str(row.get("new_class", "")).strip().lower())
        if new_class is None or new_class == task["cls"]:
            verdict = "unsure"
            new_class = None
    try:
        conf = min(max(float(row.get("confidence", 0.0)), 0.0), 1.0)
    except (TypeError, ValueError):
        conf = 0.0
    return {"id": task["id"], "verdict": verdict, "new_class": new_class, "confidence": conf,
            "reason": str(row.get("reason", ""))[:300], "backend": backend, "model": model or "default",
            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def run_agent(prompt: str, args, root: Path, env: dict, mcp_path) -> str:
    cmd = [args.claude_bin, "-p", prompt, "--output-format", "json", "--add-dir", str(root)]
    if args.backend == "glm":
        cmd += ["--mcp-config", str(mcp_path), "--strict-mcp-config", "--allowedTools", GLM_TOOL]
    else:
        cmd += ["--allowedTools", "Read"]
    if args.model:
        cmd += ["--model", args.model]
    proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=args.timeout, env=env)
    out = proc.stdout.strip()
    try:
        obj = json.loads(out)
    except json.JSONDecodeError:
        obj = {"is_error": True, "result": out or proc.stderr}
    text = str(obj.get("result", ""))
    if proc.returncode != 0 or obj.get("is_error"):
        if LIMIT_RE.search(text + " " + proc.stderr):
            raise RuntimeError("LIMIT: " + text.strip()[:300])
        raise RuntimeError("agent error: " + (text or proc.stderr).strip()[:500])
    return text


def cmd_review(args) -> int:
    tasks_path = Path(args.tasks).resolve()
    root = tasks_path.parent
    tasks = [t for t in load_tasks(tasks_path) if t.get("image")]
    if args.second_opinion_of:
        first = {}
        for p in args.second_opinion_of:
            for line in Path(p).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    first[r["id"]] = r

        def needs_second(t):
            r = first.get(t["id"])
            return (r is None or r["verdict"] not in ("keep", "delete", "relabel")
                    or r["confidence"] < args.min_conf or r["verdict"] != t.get("default"))

        tasks = [t for t in tasks if needs_second(t)]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        tasks = [t for j, t in enumerate(tasks) if j % n == i]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(out)
    todo = [t for t in tasks if t["id"] not in skip]
    if args.limit:
        todo = todo[: args.limit]
    guideline = Path(args.guideline).read_text()
    env = os.environ.copy()
    mcp_path = None
    if args.backend == "glm":
        if not args.env_file:
            sys.exit("--backend glm needs --env-file (see docs/AGENTIC_ANNOTATION.md)")
        env.update(read_env_file(Path(args.env_file).expanduser()))
        key = env.get("Z_AI_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN")
        if not key:
            sys.exit("env file must set Z_AI_API_KEY (and ANTHROPIC_AUTH_TOKEN, ANTHROPIC_BASE_URL)")
        tmp = Path(tempfile.mkdtemp(prefix="woodseg-glm-"))
        mcp_path = tmp / "mcp.json"
        mcp_path.write_text(json.dumps({"mcpServers": {"zai-mcp-server": {
            "type": "stdio", "command": "npx", "args": ["-y", "@z_ai/mcp-server"],
            "env": {"Z_AI_API_KEY": key, "Z_AI_MODE": "ZAI"}}}}))
        os.chmod(mcp_path, 0o600)
    how = HOW_GLM if args.backend == "glm" else HOW_READ
    print(f"[agent] {len(todo)} to review ({len(skip)} already done) with {args.backend}", flush=True)

    batches = [todo[b: b + args.batch] for b in range(0, len(todo), args.batch)]
    lock = threading.Lock()
    stop = threading.Event()
    counts = {"written": 0, "done": 0}

    def work(batch):
        if stop.is_set():
            return
        prompt = PROMPT.format(guideline=guideline, how_to_look=how,
                               tasks="\n".join(task_line(i + 1, t, root) for i, t in enumerate(batch)))
        answer = None
        for attempt in (1, 2):
            try:
                answer = extract_array(run_agent(prompt, args, root, env, mcp_path))
                break
            except RuntimeError as e:
                if str(e).startswith("LIMIT"):
                    stop.set()
                    print(f"[agent] stopped: {e}. Progress is saved; rerun later.", flush=True)
                    return
                if attempt == 2:
                    print(f"[agent] batch failed: {e}", flush=True)
            except (ValueError, json.JSONDecodeError, subprocess.TimeoutExpired) as e:
                if attempt == 2:
                    print(f"[agent] batch unparseable: {e}", flush=True)
        if answer is None:
            return
        by_id = {str(r.get("id")): r for r in answer if isinstance(r, dict)}
        lines = []
        for i, t in enumerate(batch):
            row = by_id.get(t["id"]) or (answer[i] if i < len(answer) and isinstance(answer[i], dict) else {})
            lines.append(json.dumps(normalise(row, t, args.backend, args.model)) + "\n")
        with lock:
            with out.open("a") as f:
                f.writelines(lines)
            counts["written"] += len(lines)
            counts["done"] += len(batch)
            print(f"[agent] {counts['done']}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as ex:
        list(ex.map(work, batches))
    print(f"[agent] wrote {counts['written']} decisions to {out}")
    return 3 if stop.is_set() else 0


def _truth(t: dict):
    target = t.get("target")
    if not target:
        return None
    return target


def cmd_evaluate(args) -> int:
    tasks = {t["id"]: t for t in load_tasks(Path(args.tasks))}
    rows = {}
    for p in args.decisions:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    per = {}
    for tid, t in tasks.items():
        target = _truth(t)
        if target is None or tid not in rows:
            continue
        a = rows[tid]
        s = per.setdefault(t["cls_name"], {"n": 0, "decided": 0, "agent_ok": 0, "filter_n": 0, "filter_ok": 0,
                                           "both": 0, "agree": 0, "agree_ok": 0, "relabel_targets": 0,
                                           "relabel_ok": 0, "filter_ok_same": 0})
        s["n"] += 1
        real = target == "keep"
        decided = a["verdict"] in ("keep", "delete", "relabel") and a["confidence"] >= args.min_conf
        agent_keep = a["verdict"] == "keep"
        if decided:
            s["decided"] += 1
            s["agent_ok"] += int(agent_keep == real)
        if target.startswith("relabel:"):
            s["relabel_targets"] += 1
            s["relabel_ok"] += int(a["verdict"] == "relabel" and str(a.get("new_class")) == target.split(":")[1])
        p = t.get("p_keep")
        if p is not None:
            filt_keep = p >= 0.5
            s["filter_n"] += 1
            s["filter_ok"] += int(filt_keep == real)
            if decided:
                s["both"] += 1
                s["filter_ok_same"] += int(filt_keep == real)
                if filt_keep == agent_keep:
                    s["agree"] += 1
                    s["agree_ok"] += int(agent_keep == real)
    if not per:
        print("no overlap between tasks with a reference decision and agent decisions")
        return 1
    tot = {k: sum(s[k] for s in per.values()) for k in next(iter(per.values()))}
    per["ALL"] = tot

    def pct(a, b):
        return f"{100 * a / b:5.1f}%" if b else "   – "

    print(f"{'class':<15}{'n':>5}{'agent decides':>15}{'agent acc':>11}{'filter, same':>14}"
          f"{'filter, all':>13}{'agree':>9}{'acc if agree':>14}{'relabel ok':>12}")
    for name, s in per.items():
        print(f"{name:<15}{s['n']:>5}{pct(s['decided'], s['n']):>15}{pct(s['agent_ok'], s['decided']):>11}"
              f"{pct(s['filter_ok_same'], s['both']):>14}{pct(s['filter_ok'], s['filter_n']):>13}"
              f"{pct(s['agree'], s['both']):>9}{pct(s['agree_ok'], s['agree']):>14}"
              f"{pct(s['relabel_ok'], s['relabel_targets']):>12}")
    print("\nacc = agreement with the old CVAT annotation (keep vs not), which is itself imperfect.\n"
          "'filter, same' scores the filter on exactly the items the agent committed on.\n"
          "'acc if agree' is what auto-accepting agent+filter agreement would achieve.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review")
    r.add_argument("tasks")
    r.add_argument("--out", required=True)
    r.add_argument("--backend", choices=("claude", "glm"), default="claude")
    r.add_argument("--model", default=None, help="e.g. opus or sonnet; default: the CLI's default")
    r.add_argument("--batch", type=int, default=5)
    r.add_argument("--parallel", type=int, default=3, help="batches in flight at once")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--shard", default=None, help="i/n: review every n-th task starting at i")
    r.add_argument("--second-opinion-of", nargs="+", default=None, metavar="JSONL",
                   help="only review tasks these earlier decisions left unsure or in conflict with the filter")
    r.add_argument("--min-conf", type=float, default=0.7)
    r.add_argument("--guideline", default=str(REPO / "docs" / "ANNOTATION_GUIDELINE.md"))
    r.add_argument("--env-file", default=None)
    r.add_argument("--timeout", type=int, default=900)
    r.add_argument("--claude-bin", default=None)
    e = sub.add_parser("evaluate")
    e.add_argument("tasks")
    e.add_argument("decisions", nargs="+")
    e.add_argument("--min-conf", type=float, default=0.7)
    args = ap.parse_args()
    if args.cmd == "review":
        args.claude_bin = args.claude_bin or find_claude()
        return cmd_review(args)
    return cmd_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
