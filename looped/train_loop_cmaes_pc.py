#!/usr/bin/env python3
"""
Phase 10B: PC-Accelerated Direct-Rollout Sep-CMA-ES RLVR Optimizer for MiniCPM5 `.loopbin`.

Designed to run on a workstation GPU (e.g. RTX 3060 Ti 8 GiB VRAM + 64 GB RAM pinning
Q4_K_M-LCO in RAM with concurrent `-np 4` rollouts) against a warm patched `llama-server`
(`LLAMA_MINICPM5_LOOP_HOT_RELOAD=1`, `HARD_EE_THINK_ONLY=0`).

Why Direct-Rollout Sep-CMA-ES beats 1-token NLL SPSA:
  - Eliminates the proxy mismatch between 1-token teacher-forced `</think>` NLL and
    real 500–1024 token multi-step coding/math/abstention generation.
  - Parameterizes `.loopbin` in a structured 32-D trust-region subspace centered at
    `minicpm5_loop_12_18_t2_spsa_v1.loopbin` (`z = 0` reproduces `spsa_v1` bit-for-bit):
      * z[0]     : global `ws.gs` shift
      * z[1]     : `loopcd_omega` shift
      * z[2..17] : per-rank gains on all 16 `ws.entry_b` low-rank workspace directions
      * z[18..23]: per-layer scales on Pass-2 MoE `router.bias_delta` (L12..L17)
      * z[24..31]: 8 fixed orthonormal basis directions in `ws.gs` & `ws.gm`
  - Optimizes exact sandboxed Python unit-test + math + abstention RLVR reward directly:
      R(tau) = +1.2 * verified_pass
               - 0.5 * unclosed_think_timeout
               - 2.5 * repeat_curse_cycle
               - 0.0005 * max(0, L_think - 280)
  - Trains STRICTLY on decontaminated HuggingFace RLVR JSONLs (NEVER touches the 42-task
    gatekeeper!), then evaluates the winning `.loopbin` on a disjoint HF holdout slice
    before deploying to the Jetson Orin Nano Super for authoritative 42-task gatekeeping.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_format import LoopAdapterConfig, load_loop_adapter, save_loop_adapter
from train_loop_rlvr_jetson import (
    atomic_save_loopbin,
    detect_repeat_cycle,
    run_chat_rollout,
    verify_rlvr_item,
)


def compute_cmaes_reward(
    passed: bool,
    unclosed_think_timeout: bool,
    cycle_detected: bool,
    think_tokens_est: int,
) -> float:
    return (
        (1.2 if passed else 0.0)
        - (0.5 if unclosed_think_timeout else 0.0)
        - (2.5 if cycle_detected else 0.0)
        - 0.0005 * max(0, int(think_tokens_est) - 280)
    )


class StructuredLoopSubspace:
    """32-D structured parameterization centered at base `.loopbin` (`z = 0` -> exact base)."""

    DIM = 32

    def __init__(self, base_cfg: LoopAdapterConfig, base_tensors: Dict[str, np.ndarray], seed: int = 1337):
        self.base_cfg = LoopAdapterConfig(**asdict(base_cfg))
        self.base_tensors = {k: v.copy().astype(np.float32) for k, v in base_tensors.items()}
        rng = np.random.default_rng(seed)

        H = int(self.base_cfg.hidden_size)
        # 8 orthonormal basis vectors in R^H for channel-level gs/gm steering
        raw_gs = rng.standard_normal((8, H)).astype(np.float32)
        q_gs, _ = np.linalg.qr(raw_gs.T)
        self.basis_gs = q_gs.T.astype(np.float32) * math.sqrt(H)  # unit-RMS per channel

        raw_gm = rng.standard_normal((8, H)).astype(np.float32)
        q_gm, _ = np.linalg.qr(raw_gm.T)
        self.basis_gm = q_gm.T.astype(np.float32) * math.sqrt(H)

        # Normalize per-rank direction norms in entry_b for additive steering when a rank is near zero
        if "ws.entry_b" in self.base_tensors:
            R = self.base_tensors["ws.entry_b"].shape[0]
            self.rank_dir = rng.standard_normal((R, H)).astype(np.float32)
            self.rank_dir /= (np.linalg.norm(self.rank_dir, axis=1, keepdims=True) + 1e-8)
            self.rank_dir *= math.sqrt(H)
        else:
            self.rank_dir = None

    def decode(self, z: np.ndarray) -> Tuple[LoopAdapterConfig, Dict[str, np.ndarray]]:
        z = np.asarray(z, dtype=np.float32).reshape(self.DIM)
        cfg = LoopAdapterConfig(**asdict(self.base_cfg))
        t = {k: v.copy() for k, v in self.base_tensors.items()}

        # z[0]: global ws.gs shift
        d_gs = float(z[0]) * 0.045
        # z[1]: loopcd_omega shift
        cfg.loopcd_omega = float(np.clip(self.base_cfg.loopcd_omega + float(z[1]) * 0.055, -0.05, 0.35))

        # z[24]: global ws.gm scale; z[25..31]: 7 orthonormal basis shifts on ws.gs & ws.gm
        ch_gs = (z[25:32] @ self.basis_gs[:7]) * 0.015
        t["ws.gs"] = np.clip(t["ws.gs"] + d_gs + ch_gs[None, :], -0.02, 0.42).astype(np.float32)

        if "ws.gm" in t:
            gm_scale = float(np.clip(1.0 + float(z[24]) * 0.30, 0.0, 2.2))
            ch_gm = (z[25:32] @ self.basis_gm[:7]) * 0.012
            t["ws.gm"] = np.clip(t["ws.gm"] * gm_scale + ch_gm[None, :], -0.22, 0.22).astype(np.float32)

        # z[2..17]: per-rank scaling + gentle directional nudge on ws.entry_b [R, H]
        if "ws.entry_b" in t:
            eb = t["ws.entry_b"]
            R = min(16, eb.shape[0])
            scales = np.clip(1.0 + z[2 : 2 + R] * 0.25, 0.2, 2.0)[:, None]
            eb[:R] = eb[:R] * scales
            if self.rank_dir is not None:
                eb[:R] = eb[:R] + (z[2 : 2 + R] * 0.004)[:, None] * self.rank_dir[:R]
            t["ws.entry_b"] = np.clip(eb, -0.15, 0.15).astype(np.float32)

        # z[18..23]: per-layer scaling on Pass-2 MoE router.bias_delta [1, C, 160]
        if "router.bias_delta" in t:
            rb = t["router.bias_delta"]
            C = min(6, rb.shape[1])
            lscales = np.clip(1.0 + z[18 : 18 + C] * 0.35, 0.0, 2.5)[None, :, None]
            rb[:, :C, :] = np.clip(rb[:, :C, :] * lscales, -0.08, 0.08)
            t["router.bias_delta"] = rb.astype(np.float32)

        return cfg, t


def eval_task_set_parallel(
    base_url: str,
    model: str,
    tasks: List[Dict[str, Any]],
    max_tokens: int = 1024,
    concurrency: int = 4,
) -> Dict[str, Any]:
    def _one(item: Dict[str, Any]) -> Dict[str, Any]:
        try:
            ro = run_chat_rollout(base_url, model, item["prompt"], max_tokens=max_tokens)
        except Exception as e:
            return {
                "id": item["id"],
                "category": item["category"],
                "passed": False,
                "detail": f"err:{e}",
                "cycle": False,
                "unclosed_timeout": True,
                "toks": 0,
                "think_est": max_tokens,
                "reward": -1.0,
                "wall_s": 0.0,
            }
        cyc = detect_repeat_cycle(ro["full_text"])
        passed, msg = verify_rlvr_item(item, ro["final_answer"], ro["full_text"])
        unclosed = bool(ro["unclosed_think"] or (ro["finish_reason"] == "length" and not ro["final_answer"].strip()))
        rew = compute_cmaes_reward(passed, unclosed, cyc, ro["think_tokens_est"])
        return {
            "id": item["id"],
            "category": item["category"],
            "passed": passed,
            "detail": msg,
            "cycle": cyc,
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
        "timeout_count": n_to,
        "mean_think": round(mean_think, 1),
        "wall_s": round(wall, 1),
        "cat_pass": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(cat_pass.items())},
        "details": details,
    }


def build_stratified_pool(items: List[Dict[str, Any]], n_code: int, n_math: int, n_abst: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    code_a = [x for x in items if x["category"] == "code_assert" and len(x["prompt"]) <= 1200]
    code_s = [x for x in items if x["category"] == "code_stdio" and len(x["prompt"]) <= 1400]
    math_i = [x for x in items if x["category"] == "math" and len(x["prompt"]) <= 900]
    abst_i = [x for x in items if x["category"] in ("abstention", "qa_grounded") and len(x["prompt"]) <= 1200]
    for lst in (code_a, code_s, math_i, abst_i):
        rng.shuffle(lst)
    n_cs = min(len(code_s), max(2, n_code // 4))
    n_ca = min(len(code_a), n_code - n_cs)
    return code_a[:n_ca] + code_s[:n_cs] + math_i[:n_math] + abst_i[:n_abst]


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 10B PC-Accelerated Direct-Rollout Sep-CMA-ES RLVR Optimizer")
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="MiniCPM5-15B-A2.5B")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--base-adapter", required=True)
    ap.add_argument("--live-adapter", required=True)
    ap.add_argument("--best-out", required=True)
    ap.add_argument("--log-out", required=True)
    ap.add_argument("--generations", type=int, default=16, help="Number of Sep-CMA-ES generations")
    ap.add_argument("--pop-size", type=int, default=8, help="Candidates per generation (antithetic pairs; even integer)")
    ap.add_argument("--sigma", type=float, default=0.75, help="Initial search radius in normalized 32-D subspace")
    ap.add_argument("--train-eval-n", type=int, default=20, help="Stratified frontier RLVR tasks per candidate eval")
    ap.add_argument("--holdout-n", type=int, default=24, help="Disjoint HF validation tasks for final confirmation")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--l2-reg", type=float, default=0.015, help="Gentle trust-region L2 regularization toward spsa_v1")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    train_items = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]

    # Build a 48-task screening pool from train.jsonl (frontier selection) + 24-task disjoint holdout from val.jsonl
    screen_pool = build_stratified_pool(train_items, n_code=28, n_math=10, n_abst=10, seed=args.seed)
    holdout_set = build_stratified_pool(val_items, n_code=14, n_math=5, n_abst=5, seed=args.seed + 99)

    base_cfg, base_tensors = load_loop_adapter(Path(args.base_adapter))
    subspace = StructuredLoopSubspace(base_cfg, base_tensors, seed=args.seed)
    live_path = Path(args.live_adapter)
    best_path = Path(args.best_out)

    # Write exact base checkpoint (z = 0) and screen the 48-task pool to construct the high-signal frontier set
    atomic_save_loopbin(live_path, base_cfg, base_tensors)
    save_loop_adapter(best_path, base_cfg, base_tensors)

    t0 = time.monotonic()
    print(f"[cmaes] screening {len(screen_pool)} unseen HF train tasks to build {args.train_eval_n}-task frontier set (conc={args.concurrency})...", flush=True)
    scr = eval_task_set_parallel(args.url, args.model, screen_pool, max_tokens=args.max_tokens, concurrency=args.concurrency)
    print(
        f"[cmaes] screen baseline: pass={scr['pass_count']}/{scr['n']} cyc={scr['cycle_count']} "
        f"to={scr['timeout_count']} rew={scr['mean_reward']:+.4f} cats={scr['cat_pass']} ({scr['wall_s']}s)",
        flush=True,
    )

    # Frontier mix: ~55% failing/timeout/cyclic coding+abstention tasks (max upside!) + ~45% passing anchors (anti-regression!)
    by_id = {x["id"]: x for x in screen_pool}
    hard_code = [by_id[d["id"]] for d in scr["details"] if (not d["passed"]) and d["category"] in ("code_assert", "code_stdio")]
    hard_other = [by_id[d["id"]] for d in scr["details"] if (not d["passed"]) and d["category"] not in ("code_assert", "code_stdio")]
    pass_code = [by_id[d["id"]] for d in scr["details"] if d["passed"] and d["category"] in ("code_assert", "code_stdio")]
    pass_math = [by_id[d["id"]] for d in scr["details"] if d["passed"] and d["category"] == "math"]
    pass_abst = [by_id[d["id"]] for d in scr["details"] if d["passed"] and d["category"] not in ("code_assert", "code_stdio", "math")]

    frontier: List[Dict[str, Any]] = []
    n_target = args.train_eval_n
    frontier.extend(hard_code[: max(6, int(n_target * 0.40))])
    frontier.extend(hard_other[: max(2, int(n_target * 0.15))])
    frontier.extend(pass_code[: max(3, int(n_target * 0.20))])
    frontier.extend(pass_math[: max(3, int(n_target * 0.15))])
    frontier.extend(pass_abst[: max(2, int(n_target * 0.10))])
    # Pad if short
    seen_ids = {x["id"] for x in frontier}
    for it in screen_pool:
        if len(frontier) >= n_target:
            break
        if it["id"] not in seen_ids:
            frontier.append(it)
            seen_ids.add(it["id"])
    frontier = frontier[:n_target]

    # Exact baseline score on frontier & holdout
    base_fr_details = [d for d in scr["details"] if d["id"] in {x["id"] for x in frontier}]
    base_fr_rew = sum(float(d["reward"]) for d in base_fr_details) / max(len(base_fr_details), 1)
    base_fr_pass = sum(int(d["passed"]) for d in base_fr_details)
    base_fr_cyc = sum(int(d["cycle"]) for d in base_fr_details)
    print(f"[cmaes] frontier ({len(frontier)} tasks): base_pass={base_fr_pass}/{len(frontier)} base_cyc={base_fr_cyc} base_rew={base_fr_rew:+.4f}", flush=True)

    base_hold = eval_task_set_parallel(args.url, args.model, holdout_set, max_tokens=args.max_tokens, concurrency=args.concurrency)
    print(
        f"[cmaes] holdout ({len(holdout_set)} unseen val tasks) BASELINE: pass={base_hold['pass_count']}/{base_hold['n']} "
        f"cyc={base_hold['cycle_count']} to={base_hold['timeout_count']} rew={base_hold['mean_reward']:+.4f} cats={base_hold['cat_pass']}",
        flush=True,
    )

    # Sep-CMA-ES state in R^DIM
    D = subspace.DIM
    lam = max(4, args.pop_size + (args.pop_size % 2))  # even for antithetic pairs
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
    rng = np.random.default_rng(args.seed + 7)

    best_obj = base_fr_rew
    best_z = np.zeros(D, dtype=np.float64)
    best_fr_stats = {"pass_count": base_fr_pass, "cycle_count": base_fr_cyc, "mean_reward": round(base_fr_rew, 4)}
    history: List[Dict[str, Any]] = []

    for gen in range(1, args.generations + 1):
        diagD = np.sqrt(diagC)
        # Antithetic sampling for lower variance
        half = lam // 2
        eps_half = rng.standard_normal((half, D))
        eps = np.concatenate([eps_half, -eps_half], axis=0)
        zs = mean[None, :] + sigma * (eps * diagD[None, :])

        evals = []
        for idx in range(lam):
            z_cand = np.clip(zs[idx], -3.0, 3.0)
            cfg_c, tens_c = subspace.decode(z_cand)
            atomic_save_loopbin(live_path, cfg_c, tens_c)
            st = eval_task_set_parallel(args.url, args.model, frontier, max_tokens=args.max_tokens, concurrency=args.concurrency)
            l2_pen = args.l2_reg * float(np.sum(z_cand ** 2)) / D
            obj = float(st["mean_reward"]) - l2_pen
            evals.append((obj, idx, z_cand, st, cfg_c, tens_c))
            print(
                f"  [gen {gen:02d} cand {idx+1}/{lam}] obj={obj:+.4f} rew={st['mean_reward']:+.4f} "
                f"pass={st['pass_count']}/{st['n']} cyc={st['cycle_count']} to={st['timeout_count']} "
                f"think={st['mean_think']:.0f} gs={float(tens_c['ws.gs'].mean()):.4f} om={cfg_c.loopcd_omega:.4f} ({st['wall_s']}s)",
                flush=True,
            )

        evals.sort(key=lambda x: x[0], reverse=True)
        top_obj, _, top_z, top_st, top_cfg, top_tens = evals[0]

        improved = ""
        # Strict anti-cycle improvement check: never allow more cycles than baseline!
        if top_obj > best_obj + 1e-4 and top_st["cycle_count"] <= base_fr_cyc:
            best_obj = top_obj
            best_z = top_z.copy()
            best_fr_stats = {
                "pass_count": top_st["pass_count"],
                "cycle_count": top_st["cycle_count"],
                "timeout_count": top_st["timeout_count"],
                "mean_reward": top_st["mean_reward"],
                "cat_pass": top_st["cat_pass"],
            }
            save_loop_adapter(best_path, top_cfg, top_tens)
            improved = " *NEW_BEST*"

        # Sep-CMA-ES distribution update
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
        sigma = float(np.clip(sigma * math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1.0)), 0.15, 1.5))

        g_rec = {
            "gen": gen,
            "best_gen_obj": round(top_obj, 4),
            "best_gen_pass": top_st["pass_count"],
            "best_gen_cyc": top_st["cycle_count"],
            "best_gen_to": top_st["timeout_count"],
            "best_overall_obj": round(best_obj, 4),
            "sigma": round(sigma, 4),
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        history.append(g_rec)
        print(
            f"[GEN {gen:02d}/{args.generations}] gen_best={top_obj:+.4f} (pass={top_st['pass_count']}/{top_st['n']}, cyc={top_st['cycle_count']}) "
            f"| overall_best={best_obj:+.4f} sigma={sigma:.3f} t={g_rec['elapsed_s']}s{improved}",
            flush=True,
        )

        # Periodically confirm best checkpoint on disjoint holdout every 4 generations
        if gen % 4 == 0 or gen == args.generations:
            bcfg, btens = load_loop_adapter(best_path)
            atomic_save_loopbin(live_path, bcfg, btens)
            h_st = eval_task_set_parallel(args.url, args.model, holdout_set, max_tokens=args.max_tokens, concurrency=args.concurrency)
            g_rec["holdout"] = {
                "pass_count": h_st["pass_count"],
                "n": h_st["n"],
                "cycle_count": h_st["cycle_count"],
                "timeout_count": h_st["timeout_count"],
                "mean_reward": h_st["mean_reward"],
                "cat_pass": h_st["cat_pass"],
            }
            print(
                f"  [HOLDOUT @ GEN {gen:02d}] pass={h_st['pass_count']}/{h_st['n']} (base={base_hold['pass_count']}) "
                f"cyc={h_st['cycle_count']} (base={base_hold['cycle_count']}) "
                f"rew={h_st['mean_reward']:+.4f} (base={base_hold['mean_reward']:+.4f}) cats={h_st['cat_pass']}",
                flush=True,
            )

        # Flush log after every generation for live monitoring
        Path(args.log_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log_out).write_text(
            json.dumps(
                {
                    "baseline_frontier": {"pass": base_fr_pass, "cyc": base_fr_cyc, "rew": round(base_fr_rew, 4), "n": len(frontier)},
                    "baseline_holdout": base_hold,
                    "best_frontier": best_fr_stats,
                    "best_z": [round(float(x), 5) for x in best_z],
                    "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"\n[cmaes] COMPLETE! Best frontier={best_fr_stats} | Saved -> {best_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
