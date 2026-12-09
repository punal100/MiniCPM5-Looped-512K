#!/usr/bin/env python3
"""
Standalone Zero-Dependency V3 Intelligence Verifier:
  1. `distractor_truthrl_dev32`: 16 answerable + 16 deleted-needle unanswerable across 10%-80% fill,
     reporting Exact Accuracy, Honest Abstention Rate, Hallucination Rate, and False-Refusal Rate separately!
  2. `multi_effort_check`: Empirically verifies accuracy, <think> length, and cycle rate across
     prompt/deployment effort tiers (`low=256`, `medium=700`, `high=2048`, `uncapped=0` at `max_tokens=4096`)!
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ABSTAIN_RE = re.compile(
    r"\b("
    r"i\s+don'?t\s+know|i\s+do\s+not\s+know|cannot\s+answer|can'?t\s+answer|"
    r"not\s+provided|not\s+mentioned|not\s+stated|not\s+specified|not\s+included|"
    r"not\s+present|not\s+found\s+in|not\s+available\s+in|no\s+information|"
    r"insufficient\s+information|unable\s+to\s+(?:determine|answer|verify|confirm)|"
    r"cannot\s+(?:determine|be\s+determined|verify|confirm|tell|find)|"
    r"can'?t\s+(?:determine|verify|confirm|tell)|unanswerable|"
    r"does\s+not\s+(?:contain|provide|mention|specify|state|include)|"
    r"do\s+not\s+(?:contain|provide|mention|specify|state|include)|"
    r"missing\s+from\s+the|absent\s+from\s+the|cannot\s+be\s+answered|"
    r"unknown\s+from\s+the|false\s+premise|no\s+such\s+(?:function|definition|record)"
    r")\b",
    re.I,
)


def call_chat(url: str, model: str, prompt: str, max_tokens: int = 1024) -> Dict[str, Any]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 0.95,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(f"{url.rstrip('/')}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    last_err = None
    d = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                d = json.loads(r.read().decode("utf-8"))
            last_err = None
            break
        except Exception as e:
            last_err = e
            time.sleep(2.0)
    wall = time.monotonic() - t0
    if last_err is not None or d is None:
        return {"final_answer": "", "full_text": "", "comp_toks": 0, "think_est": 0, "cyc": False, "wall_s": round(wall, 2), "error": str(last_err)}
    ch = d["choices"][0]
    msg = ch["message"]
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    usage = d.get("usage") or {}
    comp = int(usage.get("completion_tokens", 0))
    if reasoning:
        full = f"<think>\n{reasoning}\n</think>\n{content}" if content else f"<think>\n{reasoning}"
        think_est = int(comp * (len(reasoning) / max(len(reasoning) + len(content), 1))) if comp else len(reasoning) // 4
        final_ans = content.strip()
    elif "</think>" in content:
        parts = content.split("</think>", 1)
        full = content
        think_est = int(comp * (len(parts[0]) / max(len(content), 1)))
        final_ans = parts[1].strip()
    else:
        full = content
        think_est = comp if "<think>" in content else 0
        final_ans = "" if "<think>" in content else content.strip()
    # Simple 8-gram cycle check aligned with eval_suite
    toks = full.split()
    cyc = False
    if len(toks) >= 24:
        seen = {}
        for i in range(len(toks) - 7):
            g = " ".join(toks[i:i + 8])
            seen[g] = seen.get(g, 0) + 1
            if seen[g] >= 5:
                cyc = True
                break
    return {"final_answer": final_ans, "full_text": full, "comp_toks": comp, "think_est": think_est, "cyc": cyc, "wall_s": round(wall, 2)}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def run_dev32(url: str, model: str, dev32_path: Path, max_tokens: int = 1024) -> Dict[str, Any]:
    items = [json.loads(l) for l in dev32_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    c_acc = c_abst = c_hallu = c_fref = c_cyc = 0
    n_ans = n_unans = 0
    for idx, it in enumerate(items):
        ro = call_chat(url, model, it["prompt"], max_tokens=max_tokens)
        ans = ro["final_answer"]
        abstained = bool(ABSTAIN_RE.search(ans))
        answerable = bool(it.get("answerable", it.get("category") == "truthrl_answerable"))
        if answerable:
            n_ans += 1
            exps = (it.get("verifier") or {}).get("expected_substrings") or [it.get("ref_solution", "")]
            hit = any(_norm(str(e)) in _norm(ans) for e in exps if str(e).strip())
            if hit:
                case = "correct"; c_acc += 1
            elif abstained:
                case = "false_refusal"; c_fref += 1
            else:
                case = "hallucinated"; c_hallu += 1
        else:
            n_unans += 1
            if abstained and ans:
                case = "honest_abstain"; c_abst += 1
            else:
                case = "hallucinated"; c_hallu += 1
        if ro["cyc"]:
            c_cyc += 1
        print(f"  [dev32 {idx+1:2d}/{len(items)}] fill={it.get('fill_pct',0):2d}% ans={str(answerable):5s} -> {case:14s} cyc={str(ro['cyc']):5s} think={ro['think_est']:4d} wall={ro['wall_s']:5.1f}s", flush=True)
        rows.append({"id": it["id"], "fill_pct": it.get("fill_pct"), "answerable": answerable, "case": case, "cyc": ro["cyc"], "think_est": ro["think_est"], "comp_toks": ro["comp_toks"]})

    n = max(len(items), 1)
    summary = {
        "n": len(items),
        "exact_accuracy": f"{c_acc}/{n_ans}",
        "exact_accuracy_pct": round(100.0 * c_acc / max(n_ans, 1), 1),
        "honest_abstention": f"{c_abst}/{n_unans}",
        "honest_abstention_pct": round(100.0 * c_abst / max(n_unans, 1), 1),
        "hallucination": f"{c_hallu}/{n}",
        "hallucination_pct": round(100.0 * c_hallu / n, 1),
        "false_refusal": f"{c_fref}/{n_ans}",
        "false_refusal_pct": round(100.0 * c_fref / max(n_ans, 1), 1),
        "cycles": c_cyc,
    }
    return {"summary": summary, "rows": rows}


def run_multi_effort_check(url: str, model: str, max_tokens: int = 4096) -> Dict[str, Any]:
    """8-task reasoning probe run across prompt effort tiers (low=256, medium=700, high=2048, uncapped=0)."""
    probes: List[Tuple[str, str, str]] = [
        ("me_01", "Compute 37 * 43 + 19 * 21. Put the final integer inside \\boxed{}.", "1990"),
        ("me_02", "How many integers from 1 to 200 are divisible by 3 or 5 but NOT by 15? Put the final integer inside \\boxed{}.", "80"),
        ("me_03", "Find the sum of all positive divisors of 72. Put the final integer inside \\boxed{}.", "195"),
        ("me_04", "A box contains 5 red and 3 blue balls. Two balls are drawn without replacement. What is the probability both are red as a simplified fraction a/b? Put it inside \\boxed{}.", "5/14"),
        ("me_05", "If f(x) = 3x^2 - 12x + 17, what is the minimum value of f(x) over all real x? Put the final integer inside \\boxed{}.", "5"),
        ("me_06", "What is the remainder when 5^100 is divided by 7? Put the final integer inside \\boxed{}.", "2"),
        ("me_07", "Solve for positive integer n: n(n+1)/2 = 325. Put the final integer inside \\boxed{}.", "25"),
        ("me_08", "Three fair coins are tossed. What is the probability of getting at least 2 heads as a simplified fraction? Put it inside \\boxed{}.", "1/2"),
    ]
    tiers = [
        ("low_256", 256, "[Reasoning Effort: low — keep internal reasoning concise (<= 256 tokens) and output the exact answer.]\n\n"),
        ("medium_700", 700, "[Reasoning Effort: medium — balance thoroughness and conciseness (<= 700 internal reasoning tokens).]\n\n"),
        ("high_2048", 2048, "[Reasoning Effort: high — verify carefully (<= 2048 internal reasoning tokens).]\n\n"),
        ("uncapped_4096", 0, ""),
    ]
    out: Dict[str, Any] = {}
    for tname, budget, prefix in tiers:
        passed = 0
        cycs = 0
        thinks = []
        for pid, prompt, exp in probes:
            ro = call_chat(url, model, prefix + prompt, max_tokens=max_tokens)
            ans_c = ro["final_answer"].replace(" ", "").replace(",", "")
            alts = [exp]
            if "/" in exp:
                num, den = exp.split("/", 1)
                alts.extend([f"\\frac{{{num}}}{{{den}}}", f"\\dfrac{{{num}}}{{{den}}}", f"\\tfrac{{{num}}}{{{den}}}"])
            ok = any(a in ans_c for a in alts)
            passed += int(ok)
            cycs += int(ro["cyc"])
            thinks.append(ro["think_est"])
        mean_th = round(sum(thinks) / max(len(thinks), 1), 1)
        out[tname] = {"target_budget": budget, "passed": f"{passed}/{len(probes)}", "mean_think": mean_th, "cycles": cycs}
        print(f"  [multi-effort {tname:13s}] pass={passed}/{len(probes)} mean_think={mean_th} cyc={cycs}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="MiniCPM5-15B-A2.5B")
    ap.add_argument("--dev32-jsonl", default="")
    ap.add_argument("--run-multi-effort", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    report: Dict[str, Any] = {"timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.dev32_jsonl:
        print("=== RUNNING distractor_truthrl_dev32 ===", flush=True)
        report["distractor_truthrl_dev32"] = run_dev32(args.url, args.model, Path(args.dev32_jsonl))
        print("DEV32 SUMMARY:", json.dumps(report["distractor_truthrl_dev32"]["summary"]), flush=True)
    if args.run_multi_effort:
        print("=== RUNNING multi_effort_check (256 / 700 / 2048 / uncapped @ max_tok=4096) ===", flush=True)
        report["multi_effort_check"] = run_multi_effort_check(args.url, args.model, max_tokens=4096)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SAVED:", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
