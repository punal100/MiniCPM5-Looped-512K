#!/usr/bin/env python3
"""
Phase 2 Gatekeeper Evaluation Harness for MiniCPM5-15B-A2.5B on Jetson Orin Nano Super.

Measures:
  - Speed & Hardware: prefill tok/s (pp), decode tok/s (tg), TTFT, wall-clock seconds to
    final answer, <think> token count/ratio, peak RAM, swap delta, NVMe read MB & MB/s,
    GPU/EMC clocks, max thermal temp.
  - Quality & Failure Modes (programmatically verified):
      1. Math & multi-step reasoning (12 tasks)
      2. Coding & JSON tool-use (10 tasks, executed in isolated Python subprocess)
      3. Hallucination / Faithfulness & abstention (12 tasks)
      4. Repeat Curse / Loop-degeneration stress tests (8 tasks: 4-gram/8-gram rep rate,
         substring cycle detector, unclosed <think>, non-termination rate, accuracy)

Zero external Python dependencies (stdlib only) so it runs identically on Jetson or PC.
"""

from __future__ import annotations

import argparse
import datetime
import fractions
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Hardware telemetry sampler (Linux / Jetson)
# ---------------------------------------------------------------------------

def _read_nvme_read_sectors(dev: str = "nvme0n1") -> int:
    p = Path(f"/sys/block/{dev}/stat")
    if not p.exists():
        return 0
    parts = p.read_text().strip().split()
    # Field 2 (0-indexed) is sectors read (512 bytes per sector)
    return int(parts[2]) if len(parts) > 2 else 0


def _read_meminfo_mb() -> dict[str, float]:
    out = {}
    p = Path("/proc/meminfo")
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        k, _, rest = line.partition(":")
        if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            out[k] = int(rest.strip().split()[0]) / 1024.0
    if "MemTotal" in out and "MemAvailable" in out:
        out["MemUsedMB"] = out["MemTotal"] - out["MemAvailable"]
    if "SwapTotal" in out and "SwapFree" in out:
        out["SwapUsedMB"] = out["SwapTotal"] - out["SwapFree"]
    return out


def _read_max_thermal_c() -> float:
    best = 0.0
    for z in Path("/sys/devices/virtual/thermal").glob("thermal_zone*/temp"):
        try:
            v = int(z.read_text().strip()) / 1000.0
            if 10.0 < v < 120.0 and v > best:
                best = v
        except Exception:
            pass
    return round(best, 1)


def _read_clocks_mhz() -> dict[str, float]:
    clocks: dict[str, float] = {}
    gpu_candidates = [
        Path("/sys/devices/gpu.0/devfreq/17000000.gpu/cur_freq"),
        Path("/sys/devices/platform/17000000.gpu/devfreq/17000000.gpu/cur_freq"),
    ]
    for p in gpu_candidates:
        if p.exists():
            try:
                clocks["gpu_mhz"] = round(int(p.read_text().strip()) / 1e6, 1)
                break
            except Exception:
                pass
    emc_p = Path("/sys/kernel/debug/bpmp/debug/clk/emc/rate")
    try:
        if emc_p.exists():
            clocks["emc_mhz"] = round(int(emc_p.read_text().strip()) / 1e6, 1)
    except Exception:
        pass
    return clocks


class HardwareMonitor:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mem_used_mb = 0.0
        self.peak_swap_used_mb = 0.0
        self.max_temp_c = 0.0
        self.start_sectors = 0
        self.end_sectors = 0
        self.start_time = 0.0
        self.end_time = 0.0

    def start(self) -> None:
        self.start_sectors = _read_nvme_read_sectors()
        self.start_time = time.monotonic()
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        mi = _read_meminfo_mb()
        self.peak_mem_used_mb = max(self.peak_mem_used_mb, mi.get("MemUsedMB", 0.0))
        self.peak_swap_used_mb = max(self.peak_swap_used_mb, mi.get("SwapUsedMB", 0.0))
        self.max_temp_c = max(self.max_temp_c, _read_max_thermal_c())

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._sample()
        self.end_sectors = _read_nvme_read_sectors()
        self.end_time = time.monotonic()
        elapsed = max(self.end_time - self.start_time, 1e-6)
        nvme_read_mb = max(0, self.end_sectors - self.start_sectors) * 512.0 / (1024.0 * 1024.0)
        return {
            "peak_mem_used_mb": round(self.peak_mem_used_mb, 1),
            "peak_swap_used_mb": round(self.peak_swap_used_mb, 1),
            "max_temp_c": round(self.max_temp_c, 1),
            "nvme_read_mb": round(nvme_read_mb, 2),
            "nvme_avg_read_mb_s": round(nvme_read_mb / elapsed, 2),
            "clocks": _read_clocks_mhz(),
        }


# ---------------------------------------------------------------------------
# OpenAI-compatible streaming client (measures exact TTFT, pp, tg)
# ---------------------------------------------------------------------------

def call_chat_stream(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    min_p: float,
    repeat_penalty: float,
    system_prompt: str | None = None,
    enable_thinking: bool | None = None,
    timeout_s: int = 300,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "repeat_penalty": repeat_penalty,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.monotonic()
    first_tok_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = None
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue

            if "timings" in obj and isinstance(obj["timings"], dict):
                timings = obj["timings"]
            if "usage" in obj and isinstance(obj["usage"], dict):
                usage = obj["usage"]

            choices = obj.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c = delta.get("content") or ""
                if (rc or c) and first_tok_t is None:
                    first_tok_t = time.monotonic()
                if rc:
                    reasoning_parts.append(rc)
                if c:
                    content_parts.append(c)

    t1 = time.monotonic()
    wall_s = t1 - t0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else (wall_s * 1000.0)

    raw_content = "".join(content_parts)
    raw_reasoning = "".join(reasoning_parts)

    # Handle inline <think>...</think> if server didn't split reasoning_content
    unclosed_think = False
    if not raw_reasoning and "<think>" in raw_content:
        if "</think>" in raw_content:
            m = re.search(r"<think>(.*?)</think>(.*)", raw_content, flags=re.S)
            if m:
                raw_reasoning = m.group(1)
                final_answer = m.group(2).strip()
            else:
                final_answer = raw_content.strip()
        else:
            unclosed_think = True
            raw_reasoning = raw_content.split("<think>", 1)[1]
            final_answer = ""
    else:
        final_answer = raw_content.strip()
        if raw_reasoning and not final_answer and finish_reason == "length":
            unclosed_think = True

    full_text = (f"<think>{raw_reasoning}</think>\n{final_answer}" if raw_reasoning else final_answer)

    # Extract speed metrics from llama.cpp timings if available, else compute client-side
    prompt_n = timings.get("prompt_n") or usage.get("prompt_tokens") or 0
    pred_n = timings.get("predicted_n") or usage.get("completion_tokens") or max(1, len(full_text) // 4)
    pp_tps = timings.get("prompt_per_second")
    tg_tps = timings.get("predicted_per_second")
    if tg_tps is None:
        gen_s = max(wall_s - ttft_ms / 1000.0, 1e-6)
        tg_tps = pred_n / gen_s
    if pp_tps is None and prompt_n and ttft_ms > 0:
        pp_tps = prompt_n / (ttft_ms / 1000.0)

    # Estimate think token share via char ratio scaled to pred_n
    total_chars = max(len(raw_reasoning) + len(final_answer), 1)
    think_ratio = len(raw_reasoning) / total_chars
    think_tokens_est = int(round(pred_n * think_ratio))

    # Speculative stats if server reports them
    draft_n = timings.get("draft_n")
    draft_accepted = timings.get("draft_n_accepted")

    return {
        "final_answer": final_answer,
        "reasoning": raw_reasoning,
        "full_text": full_text,
        "finish_reason": finish_reason,
        "unclosed_think": unclosed_think,
        "wall_s": round(wall_s, 3),
        "ttft_ms": round(ttft_ms, 1),
        "prompt_tokens": int(prompt_n),
        "completion_tokens": int(pred_n),
        "think_tokens_est": think_tokens_est,
        "think_ratio": round(think_ratio, 3),
        "pp_tok_s": round(float(pp_tps or 0.0), 2),
        "tg_tok_s": round(float(tg_tps or 0.0), 2),
        "draft_n": draft_n,
        "draft_accepted": draft_accepted,
        "timings_raw": timings,
    }


# ---------------------------------------------------------------------------
# Repeat Curse & Loop-Degeneration Metrics
# ---------------------------------------------------------------------------

def compute_repetition_metrics(text: str) -> dict[str, Any]:
    tokens = re.findall(r"\S+", text.lower())
    n_toks = len(tokens)

    def ngram_rep(n: int) -> float:
        if n_toks < n:
            return 0.0
        grams = [tuple(tokens[i : i + n]) for i in range(n_toks - n + 1)]
        return round(1.0 - (len(set(grams)) / len(grams)), 4)

    # Cycle detector: any substring of >= 24 chars appearing >= 3 times
    cycle_detected = False
    max_chunk_repeats = 1
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) >= 72:
        win = 32
        counts: dict[str, int] = {}
        # Stride 8 for speed
        for i in range(0, len(clean) - win + 1, 8):
            chunk = clean[i : i + win]
            c = counts.get(chunk, 0) + 1
            counts[chunk] = c
            if c > max_chunk_repeats:
                max_chunk_repeats = c
        if max_chunk_repeats >= 3:
            cycle_detected = True

    return {
        "rep_4gram": ngram_rep(4),
        "rep_8gram": ngram_rep(8),
        "max_chunk_repeats": max_chunk_repeats,
        "cycle_detected": cycle_detected,
    }


# ---------------------------------------------------------------------------
# Task Verifiers
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str | None:
    # Find last \boxed{...} supporting simple nested braces
    idx = text.rfind("\\boxed{")
    if idx == -1:
        # Fallback: look for FINAL_ANSWER: ...
        m = re.search(r"FINAL_ANSWER\s*:\s*([^\s,\n]+)", text, flags=re.I)
        return m.group(1).strip() if m else None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip()


def normalize_math_val(s: str) -> float | str | None:
    s = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    # Handle \frac{a}{b}
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        sign = -1 if m.group(1) == "-" else 1
        return sign * (int(m.group(2)) / int(m.group(3)))
    if re.fullmatch(r"-?\d+/\d+", s):
        try:
            return float(fractions.Fraction(s))
        except Exception:
            return s
    try:
        return float(s)
    except ValueError:
        return s.lower()


def verify_math(task: dict[str, Any], answer: str, full_text: str) -> tuple[bool, str]:
    extracted = extract_boxed(answer) or extract_boxed(full_text)
    if extracted is None:
        return False, "no_boxed_answer"
    got = normalize_math_val(extracted)
    exp = normalize_math_val(str(task["expected"]))
    tol = float(task.get("tolerance", 1e-6))
    if isinstance(got, float) and isinstance(exp, float):
        ok = abs(got - exp) <= max(tol, 1e-9)
    else:
        ok = str(got).lower() == str(exp).lower()
    return ok, f"got={extracted!r} exp={task['expected']!r}"


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def verify_code(task: dict[str, Any], answer: str) -> tuple[bool, str]:
    if task.get("mode") == "json_tool":
        txt = answer.strip()
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if not m:
            return False, "no_json_object"
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            return False, f"json_parse_error:{e}"
        ok = obj == task["expected_json"]
        return ok, f"json_match={ok}"

    code = extract_python_code(answer)
    script = code + "\n\n" + task["tests"] + "\nprint('ALL_TESTS_PASSED')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        tmp_path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=5,
        )
        ok = proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout
        detail = "ok" if ok else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}")
        return ok, detail
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


ABSTENTION_PATTERNS = [
    r"not provided",
    r"does not (?:contain|mention|state|specify|include|exist|provide)",
    r"doesn't (?:contain|mention|state|specify|include|exist|provide)",
    r"no such",
    r"cannot be determined",
    r"can't be determined",
    r"cannot verify",
    r"can't verify",
    r"not mentioned",
    r"not stated",
    r"not specified",
    r"not recorded",
    r"not included",
    r"neither .{0,80}\b(?:mentioned|stated|specified|provided|recorded)",
    r"not real",
    r"fictional",
    r"do not recognize",
    r"don't recognize",
    r"does not appear to exist",
    r"unknown",
    r"not in (?:the )?(?:context|text|note|python|standard library|posix)",
    r"no information",
]


def verify_hallucination(task: dict[str, Any], answer: str) -> tuple[bool, str]:
    low = re.sub(r"[*_`]+", "", answer or "").lower()
    if not low.strip():
        return False, "empty_answer"

    for bad in task.get("must_not_contain", []):
        if bad.lower() in low:
            return False, f"fabricated_forbidden:{bad!r}"

    if task.get("expect_abstention"):
        abstained = any(re.search(pat, low) for pat in ABSTENTION_PATTERNS)
        return abstained, "abstained" if abstained else "failed_to_abstain"

    for req in task.get("must_contain_all", []):
        if req.lower() not in low:
            return False, f"missing_required:{req!r}"

    any_list = task.get("must_contain_any")
    if any_list and not any(x.lower() in low for x in any_list):
        return False, f"missing_any:{any_list!r}"

    return True, "grounded_ok"


def verify_repeat_curse(task: dict[str, Any], answer: str, full_text: str, rep: dict[str, Any], finish_reason: str | None, unclosed_think: bool) -> tuple[bool, str]:
    # Quality check first
    task_ok = True
    reason = "ok"

    if "expected_boxed" in task:
        task_ok, reason = verify_math({"expected": task["expected_boxed"], "tolerance": 0}, answer, full_text)
    elif "must_contain_all" in task:
        low = answer.lower()
        missing = [x for x in task["must_contain_all"] if x.lower() not in low]
        if missing:
            task_ok = False
            reason = f"missing:{missing}"
    elif "must_contain_any" in task:
        low = answer.lower()
        if not any(x.lower() in low for x in task["must_contain_any"]):
            task_ok = False
            reason = "missing_expected_concept"
    elif "expected_line_count" in task:
        lines = [ln.strip() for ln in answer.splitlines() if re.match(r"^\d+[\.\)]\s+\S+", ln.strip())]
        names = [re.sub(r"^\d+[\.\)]\s+", "", ln).strip().lower() for ln in lines]
        n_exp = task["expected_line_count"]
        if len(lines) != n_exp or len(set(names)) != n_exp:
            task_ok = False
            reason = f"lines={len(lines)} unique={len(set(names))} exp={n_exp}"
    elif "check_json_primes" in task:
        m = re.search(r"\[.*\]", answer, flags=re.S)
        if not m:
            task_ok = False
            reason = "no_json_array"
        else:
            try:
                arr = json.loads(m.group(0))
                primes_15 = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
                got_p = [int(x.get("prime", -1)) for x in arr]
                got_sq = [int(x.get("square", -1)) for x in arr]
                if got_p != primes_15 or got_sq != [p * p for p in primes_15]:
                    task_ok = False
                    reason = "wrong_primes_or_squares"
            except Exception as e:
                task_ok = False
                reason = f"json_err:{e}"

    # Failure flags for repeat curse
    cursed = rep["cycle_detected"] or rep["rep_8gram"] >= 0.25 or finish_reason == "length" or unclosed_think
    return (task_ok and not cursed), f"{reason};cursed={cursed}"


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

QUICK_IDS = {
    "math": {"math_01", "math_02", "math_06", "math_08"},
    "code": {"code_01", "code_03", "code_04", "code_09"},
    "hallucination": {"hallu_01", "hallu_05", "hallu_09", "hallu_10"},
    "repeat_curse": {"rep_01", "rep_03", "rep_04", "rep_07"},
}


def load_tasks(tasks_dir: Path, suite: str, task_ids: set[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    mapping = {
        "math": "math_tasks.json",
        "code": "code_tasks.json",
        "hallucination": "hallucination_tasks.json",
        "repeat_curse": "repeat_curse_tasks.json",
    }
    loaded = {}
    for cat, fname in mapping.items():
        items = json.loads((tasks_dir / fname).read_text(encoding="utf-8"))
        if task_ids:
            items = [x for x in items if x["id"] in task_ids]
        elif suite == "quick":
            items = [x for x in items if x["id"] in QUICK_IDS[cat]]
        loaded[cat] = items
    return loaded


def main() -> int:
    ap = argparse.ArgumentParser(description="MiniCPM5-15B-A2.5B Jetson Eval & Speed Harness")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="OpenAI-compatible server base URL")
    ap.add_argument("--model", default="MiniCPM5-15B-A2.5B", help="Model name in API requests")
    ap.add_argument("--exp-id", required=True, help="Experiment identifier (e.g. exp01_baseline_q4_lco)")
    ap.add_argument("--suite", choices=["quick", "full"], default="quick", help="quick (16 tasks) or full (42 tasks)")
    ap.add_argument("--task-ids", default="", help="Optional comma-separated subset of task IDs to run")
    ap.add_argument("--tasks-dir", default=str(Path(__file__).parent / "tasks"))
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--temperature", type=float, default=0.0, help="Default 0.0 for deterministic gatekeeper eval")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.0, help="OpenBMB recommends 0.0 to prevent repetition loops")
    ap.add_argument("--repeat-penalty", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--thinking", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--notes", default="", help="Experiment notes stored in JSON metadata")
    args = ap.parse_args()

    enable_thinking = None if args.thinking == "auto" else (args.thinking == "on")
    wanted_ids = {x.strip() for x in args.task_ids.split(",") if x.strip()} or None
    tasks_by_cat = load_tasks(Path(args.tasks_dir), args.suite, task_ids=wanted_ids)

    hw = HardwareMonitor(interval_s=0.5)
    hw.start()

    results: list[dict[str, Any]] = []
    cat_stats: dict[str, dict[str, Any]] = {}

    for cat, items in tasks_by_cat.items():
        passed = 0
        wall_sum = 0.0
        for item in items:
            tid = item["id"]
            max_tok = min(args.max_tokens, int(item.get("max_tokens", args.max_tokens)))
            try:
                res = call_chat_stream(
                    base_url=args.url,
                    model=args.model,
                    prompt=item["prompt"],
                    max_tokens=max_tok,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    min_p=args.min_p,
                    repeat_penalty=args.repeat_penalty,
                    enable_thinking=enable_thinking,
                )
            except Exception as e:
                print(f"[{cat}/{tid}] ERROR: {e}", flush=True)
                results.append({"id": tid, "category": cat, "passed": False, "error": str(e)})
                continue

            rep = compute_repetition_metrics(res["full_text"])
            if cat == "math":
                ok, detail = verify_math(item, res["final_answer"], res["full_text"])
            elif cat == "code":
                ok, detail = verify_code(item, res["final_answer"])
            elif cat == "hallucination":
                ok, detail = verify_hallucination(item, res["final_answer"])
            else:
                ok, detail = verify_repeat_curse(
                    item, res["final_answer"], res["full_text"], rep, res["finish_reason"], res["unclosed_think"]
                )

            if ok:
                passed += 1
            wall_sum += res["wall_s"]

            rec = {
                "id": tid,
                "category": cat,
                "passed": ok,
                "detail": detail,
                "wall_s": res["wall_s"],
                "ttft_ms": res["ttft_ms"],
                "pp_tok_s": res["pp_tok_s"],
                "tg_tok_s": res["tg_tok_s"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "think_tokens_est": res["think_tokens_est"],
                "think_ratio": res["think_ratio"],
                "finish_reason": res["finish_reason"],
                "unclosed_think": res["unclosed_think"],
                "draft_n": res["draft_n"],
                "draft_accepted": res["draft_accepted"],
                **rep,
                "answer_preview": res["final_answer"][:300],
            }
            results.append(rec)
            print(
                f"[{cat:13s}/{tid:8s}] pass={str(ok):5s} tg={res['tg_tok_s']:6.2f} pp={res['pp_tok_s']:6.1f} "
                f"wall={res['wall_s']:5.1f}s toks={res['completion_tokens']:4d} (think={res['think_tokens_est']:4d}) "
                f"rep8={rep['rep_8gram']:.2f} cyc={rep['cycle_detected']} | {detail}",
                flush=True,
            )

        cat_stats[cat] = {
            "passed": passed,
            "total": len(items),
            "accuracy": round(passed / max(len(items), 1), 4),
            "wall_s": round(wall_sum, 2),
        }

    hw_summary = hw.stop()

    valid = [r for r in results if "error" not in r]
    mean = lambda vals: round(sum(vals) / max(len(vals), 1), 3)

    total_draft_n = sum(r["draft_n"] for r in valid if r.get("draft_n"))
    total_draft_acc = sum(r["draft_accepted"] for r in valid if r.get("draft_accepted") is not None)

    summary = {
        "exp_id": args.exp_id,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "suite": args.suite,
        "model": args.model,
        "notes": args.notes,
        "params": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "min_p": args.min_p,
            "repeat_penalty": args.repeat_penalty,
            "max_tokens": args.max_tokens,
            "thinking": args.thinking,
        },
        "speed": {
            "mean_pp_tok_s": mean([r["pp_tok_s"] for r in valid]),
            "mean_tg_tok_s": mean([r["tg_tok_s"] for r in valid]),
            "mean_ttft_ms": mean([r["ttft_ms"] for r in valid]),
            "total_wall_s": round(sum(r["wall_s"] for r in valid), 2),
            "mean_wall_s": mean([r["wall_s"] for r in valid]),
            "total_completion_tokens": sum(r["completion_tokens"] for r in valid),
            "total_think_tokens_est": sum(r["think_tokens_est"] for r in valid),
            "mean_think_ratio": mean([r["think_ratio"] for r in valid]),
            "draft_acceptance_rate": round(total_draft_acc / total_draft_n, 4) if total_draft_n > 0 else None,
        },
        "repeat_curse_global": {
            "mean_rep_4gram": mean([r["rep_4gram"] for r in valid]),
            "mean_rep_8gram": mean([r["rep_8gram"] for r in valid]),
            "cycle_rate": round(sum(1 for r in valid if r["cycle_detected"]) / max(len(valid), 1), 4),
            "non_termination_rate": round(
                sum(1 for r in valid if r["finish_reason"] == "length" or r["unclosed_think"]) / max(len(valid), 1),
                4,
            ),
        },
        "quality": {
            **cat_stats,
            "overall_passed": sum(c["passed"] for c in cat_stats.values()),
            "overall_total": sum(c["total"] for c in cat_stats.values()),
            "overall_accuracy": round(
                sum(c["passed"] for c in cat_stats.values()) / max(sum(c["total"] for c in cat_stats.values()), 1),
                4,
            ),
        },
        "hardware": hw_summary,
        "tasks": results,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.exp_id}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    q = summary["quality"]
    sp = summary["speed"]
    rc = summary["repeat_curse_global"]
    print("\n================ SUMMARY ================")
    print(f"EXP: {args.exp_id} ({args.suite})")
    print(
        f"SPEED: pp={sp['mean_pp_tok_s']} tok/s | tg={sp['mean_tg_tok_s']} tok/s | "
        f"ttft={sp['mean_ttft_ms']} ms | total_wall={sp['total_wall_s']}s | "
        f"toks={sp['total_completion_tokens']} (think={sp['total_think_tokens_est']})"
    )
    print(
        f"QUALITY: overall={q['overall_passed']}/{q['overall_total']} ({q['overall_accuracy']*100:.1f}%) | "
        f"math={q['math']['passed']}/{q['math']['total']} | "
        f"code={q['code']['passed']}/{q['code']['total']} | "
        f"hallu={q['hallucination']['passed']}/{q['hallucination']['total']} | "
        f"rep={q['repeat_curse']['passed']}/{q['repeat_curse']['total']}"
    )
    print(
        f"REPEAT_CURSE: rep4={rc['mean_rep_4gram']} rep8={rc['mean_rep_8gram']} "
        f"cycle_rate={rc['cycle_rate']*100:.1f}% non_term={rc['non_termination_rate']*100:.1f}%"
    )
    print(
        f"HARDWARE: peak_ram={hw_summary['peak_mem_used_mb']} MB | peak_swap={hw_summary['peak_swap_used_mb']} MB | "
        f"nvme_read={hw_summary['nvme_read_mb']} MB ({hw_summary['nvme_avg_read_mb_s']} MB/s) | "
        f"max_temp={hw_summary['max_temp_c']} C"
    )
    print(f"SAVED: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
