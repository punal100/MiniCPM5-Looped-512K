#!/usr/bin/env python3
"""Local evaluator for v4_if_logic_tool_dev32.jsonl against any OpenAI-compatible llama-server."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v4_verifiers import verify_if_constraints, verify_synlogic_rule, verify_tool_json_schema  # noqa: E402


def strip_think(text: str) -> str:
    t = text or ""
    if "</think>" in t:
        return t.split("</think>")[-1].strip()
    if "<think>" in t:
        return ""
    return t.strip()


def call_chat(url: str, model: str, prompt: str, max_tokens: int = 1024) -> tuple[str, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    t0 = time.monotonic()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                obj = json.loads(resp.read().decode("utf-8", errors="replace"))
            msg = obj["choices"][0]["message"]
            content = msg.get("content") or ""
            rc = msg.get("reasoning_content") or ""
            full = f"<think>\n{rc}\n</think>\n{content}" if rc and "<think>" not in content else content
            return full, time.monotonic() - t0
        except Exception as e:
            if attempt == 0:
                time.sleep(2.0)
                continue
            return f"__TIMEOUT_OR_ERR__:{e}", time.monotonic() - t0
    return "", time.monotonic() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18086")
    ap.add_argument("--model", default="MiniCPM5-15B-A2.5B")
    ap.add_argument("--jsonl", default="./datasets/v4_if_logic_tool_dev32.jsonl")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    cat_pass: Counter[str] = Counter()
    cat_tot: Counter[str] = Counter()
    passed = 0
    t_all = time.monotonic()
    details = []
    for i, r in enumerate(rows, 1):
        cat = str(r.get("category") or "unknown")
        cat_tot[cat] += 1
        full, wall = call_chat(args.url, args.model, str(r["prompt"]), max_tokens=args.max_tokens)
        ans = strip_think(full)
        if cat == "if_constraints":
            ok, msg, _ = verify_if_constraints(r, ans)
        elif cat == "synlogic_rule":
            ok, msg = verify_synlogic_rule(r, ans)
        elif cat == "tool_json_schema":
            ok, msg = verify_tool_json_schema(r, ans)
        else:
            ok, msg = False, f"unknown_cat:{cat}"
        passed += int(ok)
        cat_pass[cat] += int(ok)
        print(f"  [v4dev {i:2d}/{len(rows)}] {cat:16s} pass={str(ok):5s} wall={wall:5.1f}s | {msg[:70]}", flush=True)
        details.append({"id": r.get("id"), "category": cat, "pass": ok, "msg": msg, "wall_s": round(wall, 2)})

    summary = {
        "n": len(rows),
        "passed": passed,
        "pct": round(100.0 * passed / max(1, len(rows)), 2),
        "cat_pass": {k: f"{cat_pass[k]}/{cat_tot[k]}" for k in sorted(cat_tot)},
        "wall_s": round(time.monotonic() - t_all, 1),
    }
    print("V4_DEV32 SUMMARY:", json.dumps(summary), flush=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "details": details}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
