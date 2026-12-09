#!/usr/bin/env python3
"""
Phase 10B/Stage B: Target-Stack Pass-First Sep-CMA-ES RLVR Optimizer for MiniCPM5 `.loopbin`.

Key improvements over Round 1/2 (`train_loop_cmaes_pc.py`):
  1. Aligns repetition & cycle metrics 1:1 with `benchmarks/eval_suite.py` (`stride=8`, `win=32`,
     `rep_8gram`), eliminating the `stride=1` false-positive cycle penalty (`-2.5`) that drowned
     out verified pass-rate gains (`+1.2`) in Round 2.
  2. Pass-first + continuous anti-repetition reward:
       R = +2.5 * verified_pass
           - 0.8 * unclosed_timeout
           - 0.6 * cycle_detected
           - 1.5 * max(0.0, rep_8gram - 0.15)
           - 0.0006 * max(0, think_est - 320)
  3. Fixes math normalization (`\\leq` == `\\le`, strips trailing `\\text{...}` units).
  4. Designed to optimize `.loopbin` DIRECTLY on the real target deployment stack
     (`Q4_K_M` + Set 1 BF16 F16 overlay + `LLAMA_MINICPM5_THINK_BUDGET=700` or raw `tb=0`)
     strictly on decontaminated HuggingFace RLVR `train.jsonl` + disjoint `val.jsonl` holdout.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_format import load_loop_adapter, save_loop_adapter
from train_loop_cmaes_pc import StructuredLoopSubspace, build_stratified_pool
from train_loop_rlvr_jetson import (
    atomic_save_loopbin,
    extract_boxed,
    normalize_math_val,
    run_chat_rollout,
    verify_rlvr_item,
)


def compute_eval_aligned_rep(text: str) -> Tuple[float, bool]:
    """Exact match to benchmarks/eval_suite.py compute_repetition_metrics (rep_8gram + stride-8 win=32 cycle)."""
    tokens = re.findall(r"\S+", (text or "").lower())
    n_toks = len(tokens)
    if n_toks < 8:
        rep8 = 0.0
    else:
        grams = [tuple(tokens[i : i + 8]) for i in range(n_toks - 7)]
        rep8 = 1.0 - (len(set(grams)) / len(grams))

    cycle = False
    clean = re.sub(r"\s+", " ", text or "").strip()
    if len(clean) >= 72:
        win = 32
        counts: Dict[str, int] = {}
        for i in range(0, len(clean) - win + 1, 8):
            chunk = clean[i : i + win]
            c = counts.get(chunk, 0) + 1
            counts[chunk] = c
            if c >= 3:
                cycle = True
                break
    return round(rep8, 4), cycle


def _norm_math_clean(s: str) -> Any:
    s = (s or "").strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\leq", "\\le").replace("\\geq", "\\ge").replace("\\,", "")
    return normalize_math_val(s)


def verify_item_clean(item: Dict[str, Any], answer: str, full_text: str) -> Tuple[bool, str]:
    v = item.get("verifier") or {}
    if v.get("type") == "math_boxed":
        ext = extract_boxed(answer) or extract_boxed(full_text)
        if ext is None:
            return False, "no_boxed"
        got = _norm_math_clean(ext)
        exp = _norm_math_clean(str(v.get("expected", "")))
        if isinstance(got, float) and isinstance(exp, float):
            ok = abs(got - exp) <= 1e-5
        else:
            ok = str(got).lower() == str(exp).lower()
        return ok, f"got={ext!r} exp={v.get('expected')!r}"
    return verify_rlvr_item(item, answer, full_text)


def compute_target_reward(
    passed: bool,
    unclosed_timeout: bool,
    cycle_detected: bool,
    rep_8gram: float,
    think_est: int,
) -> float:
    return (
        (2.5 if passed else 0.0)
        - (0.8 if unclosed_timeout else 0.0)
        - (0.6 if cycle_detected else 0.0)
        - 1.5 * max(0.0, float(rep_8gram) - 0.15)
        - 0.0006 * max(0, int(think_est) - 320)
    )


def eval_pool(
    base_url: str,
    model: str,
    tasks: List[Dict[str, Any]],
    max_tokens: int = 1024,
    concurrency: int = 1,
) -> Dict[str, Any]:
    def _one(item: Dict[str, Any]) -> Dict[str, Any]:
        last_err = None
        for _ in range(2):
            try:
                ro = run_chat_rollout(base_url, model, item["prompt"], max_tokens=max_tokens)
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(1.0)
        if last_err is not None:
            return {
                "id": item["id"],
                "category": item["category"],
                "passed": False,
                "detail": f"err:{last_err}",
                "cycle": False,
                "rep8": 0.0,
                "unclosed_timeout": True,
                "toks": 0,
                "think_est": max_tokens,
                "reward": -1.5,
                "wall_s": 0.0,
            }
        rep8, cyc = compute_eval_aligned_rep(ro["full_text"])
        passed, msg = verify_item_clean(item, ro["final_answer"], ro["full_text"])
        unclosed = bool(ro["unclosed_think"] or (ro["finish_reason"] == "length" and not ro["final_answer"].strip()))
        rew = compute_target_reward(passed, unclosed, cyc, rep8, ro["think_tokens_est"])
        return {
            "id": item["id"],
            "category": item["category"],
            "passed": passed,
            "detail": msg,
            "cycle": cyc,
            "rep8": rep8,
            "unclosed_timeout": unclosed,
            "toks": ro["completion_tokens"],
            "think_est": ro["think_tokens_est"],
            "reward": round(rew, 4),
            "wall_s": ro["wall_s"],
        }

    t0 = time.monotonic()
    if concurrency <= 1:
        details = [_one(it) for it in tasks]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            details = list(ex.map(_one, tasks))
    wall = time.monotonic() - t0

    n = max(len(details), 1)
    n_pass = sum(int(d["passed"]) for d in details)
    n_cyc = sum(int(d["cycle"]) for d in details)
    n_to = sum(int(d["unclosed_timeout"]) for d in details)
    mean_rew = sum(float(d["reward"]) for d in details) / n
    mean_rep8 = sum(float(d["rep8"]) for d in details) / n
    mean_think = sum(int(d["think_est"]) for d in details) / n
    cat_pass: Dict[str, List[int]] = {}
    for d in details:
        cat_pass.setdefault(d["category"], []).append(int(d["passed"]))

    return {
        "n": len(details),
        "mean_reward": round(mean_rew, 4),
        "pass_count": n_pass,
        "pass_rate": round(n_pass / n, 4),
        "cycle_count": n_cyc,
        "cycle_rate": round(n_cyc / n, 4),
        "mean_rep8": round(mean_rep8, 4),
        "timeout_count": n_to,
        "mean_think": round(mean_think, 1),
        "wall_s": round(wall, 1),
        "cat_pass": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(cat_pass.items())},
        "details": details,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Target-Stack Pass-First Sep-CMA-ES RLVR Optimizer")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="MiniCPM5-15B-A2.5B")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--base-adapter", required=True)
    ap.add_argument("--live-adapter", required=True)
    ap.add_argument("--best-out", required=True)
    ap.add_argument("--log-out", required=True)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--pop-size", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=0.40)
    ap.add_argument("--screen-n", type=int, default=40)
    ap.add_argument("--train-eval-n", type=int, default=16)
    ap.add_argument("--holdout-n", type=int, default=24)
    ap.add_argument("--holdout-every", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--l2-reg", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=7777)
    ap.add_argument("--holdout-seed", type=int, default=2125, help="Disjoint val.jsonl seed (matches 2125)")
    args = ap.parse_args()

    train_items = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]

    n_code = max(16, int(args.screen_n * 0.58))
    n_math = max(6, int(args.screen_n * 0.22))
    n_abst = max(6, args.screen_n - n_code - n_math)
    screen_pool = build_stratified_pool(train_items, n_code=n_code, n_math=n_math, n_abst=n_abst, seed=args.seed)
    holdout_set = build_stratified_pool(val_items, n_code=14, n_math=5, n_abst=5, seed=args.holdout_seed)

    base_cfg, base_tensors = load_loop_adapter(Path(args.base_adapter))
    subspace = StructuredLoopSubspace(base_cfg, base_tensors, seed=args.seed)
    live_path = Path(args.live_adapter)
    best_path = Path(args.best_out)

    atomic_save_loopbin(live_path, base_cfg, base_tensors)
    save_loop_adapter(best_path, base_cfg, base_tensors)

    t0 = time.monotonic()
    print(f"[target-rlvr] screening {len(screen_pool)} unseen HF train tasks (seed={args.seed}, conc={args.concurrency})...", flush=True)
    scr = eval_pool(args.url, args.model, screen_pool, max_tokens=args.max_tokens, concurrency=args.concurrency)
    print(
        f"[target-rlvr] screen baseline: pass={scr['pass_count']}/{scr['n']} cyc={scr['cycle_count']} "
        f"rep8={scr['mean_rep8']:.3f} to={scr['timeout_count']} rew={scr['mean_reward']:+.4f} cats={scr['cat_pass']} ({scr['wall_s']}s)",
        flush=True,
    )

    by_id = {x["id"]: x for x in screen_pool}
    hard_fail = [by_id[d["id"]] for d in scr["details"] if not d["passed"]]
    high_rep = [by_id[d["id"]] for d in scr["details"] if d["passed"] and (d["cycle"] or d["rep8"] > 0.15)]
    clean_pass = [by_id[d["id"]] for d in scr["details"] if d["passed"] and (not d["cycle"]) and d["rep8"] <= 0.15]

    frontier: List[Dict[str, Any]] = []
    n_target = args.train_eval_n
    # Frontier: failing tasks + high-repetition/cyclic passing tasks + clean passing anchors!
    frontier.extend(hard_fail[: max(6, int(n_target * 0.50))])
    frontier.extend(high_rep[: max(2, int(n_target * 0.20))])
    frontier.extend(clean_pass[: max(4, int(n_target * 0.30))])
    seen = {x["id"] for x in frontier}
    for it in screen_pool:
        if len(frontier) >= n_target:
            break
        if it["id"] not in seen:
            frontier.append(it)
            seen.add(it["id"])
    frontier = frontier[:n_target]

    fr_ids = {x["id"] for x in frontier}
    base_fr_det = [d for d in scr["details"] if d["id"] in fr_ids]
    base_fr_rew = sum(float(d["reward"]) for d in base_fr_det) / max(len(base_fr_det), 1)
    base_fr_pass = sum(int(d["passed"]) for d in base_fr_det)
    base_fr_cyc = sum(int(d["cycle"]) for d in base_fr_det)
    base_fr_rep8 = sum(float(d["rep8"]) for d in base_fr_det) / max(len(base_fr_det), 1)
    print(
        f"[target-rlvr] frontier ({len(frontier)} tasks): base_pass={base_fr_pass}/{len(frontier)} "
        f"base_cyc={base_fr_cyc} base_rep8={base_fr_rep8:.3f} base_rew={base_fr_rew:+.4f}",
        flush=True,
    )

    base_hold = eval_pool(args.url, args.model, holdout_set, max_tokens=args.max_tokens, concurrency=args.concurrency)
    print(
        f"[target-rlvr] holdout ({len(holdout_set)} unseen val tasks) BASELINE: pass={base_hold['pass_count']}/{base_hold['n']} "
        f"cyc={base_hold['cycle_count']} rep8={base_hold['mean_rep8']:.3f} to={base_hold['timeout_count']} "
        f"rew={base_hold['mean_reward']:+.4f} cats={base_hold['cat_pass']}",
        flush=True,
    )

    D = subspace.DIM
    lam = max(4, args.pop_size + (args.pop_size % 2))
    mu = lam // 2
    weights = np.array([math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)], dtype=np.float64)
    weights /= weights.sum()
    mueff = 1.0 / float(np.sum(weights ** 2))

    cc = (4.0 + mueff / D) / (D + 4.0 + 2.0 * mueff / D)
    cs = (mueff + 2.0) / (D + mueff + 5.0)
    c1 = 2.0 / ((D + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((D + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (D + 1.0)) - 1.0) + cs
    chiN = math.sqrt(D) * (1.0 - 1.0 / (4.0 * D) + 1.0 / (21.0 * D * D))

    mean = np.zeros(D, dtype=np.float64)
    sigma = float(args.sigma)
    diagC = np.ones(D, dtype=np.float64)
    pc = np.zeros(D, dtype=np.float64)
    ps = np.zeros(D, dtype=np.float64)
    rng = np.random.default_rng(args.seed + 13)

    best_obj = base_fr_rew
    best_z = np.zeros(D, dtype=np.float64)
    best_fr_stats = {
        "pass_count": base_fr_pass,
        "cycle_count": base_fr_cyc,
        "mean_rep8": round(base_fr_rep8, 4),
        "mean_reward": round(base_fr_rew, 4),
    }
    best_hold_pass = base_hold["pass_count"]
    best_hold_rew = base_hold["mean_reward"]
    history: List[Dict[str, Any]] = []

    for gen in range(1, args.generations + 1):
        diagD = np.sqrt(diagC)
        half = lam // 2
        eps_half = rng.standard_normal((half, D))
        eps = np.concatenate([eps_half, -eps_half], axis=0)
        zs = mean[None, :] + sigma * (eps * diagD[None, :])

        evals = []
        for idx in range(lam):
            z_cand = np.clip(zs[idx], -3.0, 3.0)
            cfg_c, tens_c = subspace.decode(z_cand)
            atomic_save_loopbin(live_path, cfg_c, tens_c)
            st = eval_pool(args.url, args.model, frontier, max_tokens=args.max_tokens, concurrency=args.concurrency)
            l2_pen = args.l2_reg * float(np.sum(z_cand ** 2)) / D
            obj = float(st["mean_reward"]) - l2_pen
            evals.append((obj, idx, z_cand, st, cfg_c, tens_c))
            print(
                f"  [gen {gen:02d} cand {idx+1}/{lam}] obj={obj:+.4f} rew={st['mean_reward']:+.4f} "
                f"pass={st['pass_count']}/{st['n']} cyc={st['cycle_count']} rep8={st['mean_rep8']:.3f} "
                f"to={st['timeout_count']} think={st['mean_think']:.0f} gs={float(tens_c['ws.gs'].mean()):.4f} "
                f"om={cfg_c.loopcd_omega:.4f} ({st['wall_s']}s)",
                flush=True,
            )

        evals.sort(key=lambda x: x[0], reverse=True)
        top_obj, _, top_z, top_st, top_cfg, top_tens = evals[0]

        improved = ""
        if top_obj > best_obj + 1e-4 and top_st["pass_count"] >= base_fr_pass:
            best_obj = top_obj
            best_z = top_z.copy()
            best_fr_stats = {
                "pass_count": top_st["pass_count"],
                "cycle_count": top_st["cycle_count"],
                "mean_rep8": top_st["mean_rep8"],
                "timeout_count": top_st["timeout_count"],
                "mean_reward": top_st["mean_reward"],
                "cat_pass": top_st["cat_pass"],
            }
            save_loop_adapter(best_path, top_cfg, top_tens)
            improved = " *NEW_BEST*"

        old_mean = mean.copy()
        sel_z = np.stack([e[2] for e in evals[:mu]], axis=0)
        mean = np.sum(weights[:, None] * sel_z, axis=0)
        y_w = (mean - old_mean) / max(sigma, 1e-8)

        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mueff) * (y_w / diagD)
        hsig = 1.0 if (np.linalg.norm(ps) / math.sqrt(1.0 - (1.0 - cs) ** (2 * gen)) < (1.4 + 2.0 / (D + 1.0)) * chiN) else 0.0
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mueff) * y_w

        artmp = (sel_z - old_mean[None, :]) / max(sigma, 1e-8)
        diagC = (
            (1.0 - c1 - cmu) * diagC
            + c1 * (pc ** 2 + (1.0 - hsig) * cc * (2.0 - cc) * diagC)
            + cmu * np.sum(weights[:, None] * (artmp ** 2), axis=0)
        )
        diagC = np.clip(diagC, 0.05, 4.0)
        sigma = float(np.clip(sigma * math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1.0)), 0.12, 1.2))

        g_rec: Dict[str, Any] = {
            "gen": gen,
            "best_gen_obj": round(top_obj, 4),
            "best_gen_pass": top_st["pass_count"],
            "best_gen_cyc": top_st["cycle_count"],
            "best_gen_rep8": top_st["mean_rep8"],
            "best_overall_obj": round(best_obj, 4),
            "sigma": round(sigma, 4),
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        history.append(g_rec)
        print(
            f"[GEN {gen:02d}/{args.generations}] gen_best={top_obj:+.4f} (pass={top_st['pass_count']}/{top_st['n']}, "
            f"cyc={top_st['cycle_count']}, rep8={top_st['mean_rep8']:.3f}) | overall_best={best_obj:+.4f} "
            f"sigma={sigma:.3f} t={g_rec['elapsed_s']}s{improved}",
            flush=True,
        )

        if gen % args.holdout_every == 0 or gen == args.generations:
            bcfg, btens = load_loop_adapter(best_path)
            atomic_save_loopbin(live_path, bcfg, btens)
            h_st = eval_pool(args.url, args.model, holdout_set, max_tokens=args.max_tokens, concurrency=args.concurrency)
            g_rec["holdout"] = {
                "pass_count": h_st["pass_count"],
                "n": h_st["n"],
                "cycle_count": h_st["cycle_count"],
                "mean_rep8": h_st["mean_rep8"],
                "timeout_count": h_st["timeout_count"],
                "mean_reward": h_st["mean_reward"],
                "cat_pass": h_st["cat_pass"],
            }
            if h_st["pass_count"] > best_hold_pass or (h_st["pass_count"] == best_hold_pass and h_st["mean_reward"] > best_hold_rew):
                best_hold_pass = h_st["pass_count"]
                best_hold_rew = h_st["mean_reward"]
                save_loop_adapter(best_path.with_name(best_path.stem + "_best_holdout.loopbin"), bcfg, btens)
            print(
                f"  [HOLDOUT @ GEN {gen:02d}] pass={h_st['pass_count']}/{h_st['n']} (base={base_hold['pass_count']}) "
                f"cyc={h_st['cycle_count']} (base={base_hold['cycle_count']}) rep8={h_st['mean_rep8']:.3f} "
                f"rew={h_st['mean_reward']:+.4f} (base={base_hold['mean_reward']:+.4f}) cats={h_st['cat_pass']}",
                flush=True,
            )

        Path(args.log_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log_out).write_text(
            json.dumps(
                {
                    "baseline_frontier": {
                        "pass": base_fr_pass,
                        "cyc": base_fr_cyc,
                        "rep8": round(base_fr_rep8, 4),
                        "rew": round(base_fr_rew, 4),
                        "n": len(frontier),
                    },
                    "baseline_holdout": {k: v for k, v in base_hold.items() if k != "details"},
                    "best_frontier": best_fr_stats,
                    "best_z": [round(float(x), 5) for x in best_z],
                    "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"\n[target-rlvr] COMPLETE! Best frontier={best_fr_stats} | Saved -> {best_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
