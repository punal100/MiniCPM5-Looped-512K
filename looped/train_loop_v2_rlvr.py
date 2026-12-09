#!/usr/bin/env python3
"""
Phase 11: 64-D `.loopbin` v2 Sep-CMA-ES + Rotating Unseen Curriculum RLVR Trainer.

Targets all Phase 11 SOTA v2 mechanisms simultaneously from an exact Step-0 identity init:
  - Dims  0.. 3 ( 4): Workspace scalars (ws.gs shift/scale, ws.gm shift, loopcd_omega delta +-0.25)
  - Dims  4..11 ( 8): WorkspaceEntry low-rank refinement (ws.entry_b orthonormal basis)
  - Dims 12..19 ( 8): GLM-5.4 Per-Token Progressive Entry Gate (ws.gate_b + ws.gate_bias)
  - Dims 20..27 ( 8): GLM-5.4 Per-Token Progressive Exit Gate (exit.gate_b + exit.gate_bias)
  - Dims 28..39 (12): Strata Gated Residual-Diff CrossPassMixer (mix.b, mix.g, mix.dk across L12..17)
  - Dims 40..51 (12): Post-</think> Dual-Coda Adapter (coda.b, coda.g across L18..27)
  - Dims 52..63 (12): Unclamped MoE Pass-2 router.bias_delta (+-0.25, 2 ortho dirs x 6 core layers)

Features:
  - < 0.3 ms atomic in-place GPU hot-reload (`LLAMA_MINICPM5_LOOP_HOT_RELOAD=1`)
  - Exact eval_suite-aligned repetition & cycle penalty + anti-empty-answer penalty
  - Rotating hard-negative unseen train curriculum (prevents minibatch overfitting)
  - Strict disjoint holdout (`val.jsonl` / `hfval48`) promotion gate + checkpoint archiving
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_format import load_loop_adapter, save_loop_adapter
from train_loop_cmaes_pc import build_stratified_pool
from train_loop_rlvr_jetson import atomic_save_loopbin, run_chat_rollout
from train_loop_target_rlvr import compute_eval_aligned_rep, verify_item_clean


def _ortho_basis(rng: np.random.Generator, n_dirs: int, shape: Tuple[int, ...]) -> np.ndarray:
    """Return n_dirs unit-norm approximately orthogonal directions of given shape."""
    flat = int(np.prod(shape))
    mat = rng.standard_normal((n_dirs, flat)).astype(np.float64)
    # Gram-Schmidt orthogonalization
    for i in range(n_dirs):
        for j in range(i):
            mat[i] -= np.dot(mat[i], mat[j]) * mat[j]
        nrm = np.linalg.norm(mat[i])
        if nrm > 1e-12:
            mat[i] /= nrm
    return mat.reshape((n_dirs,) + shape).astype(np.float32)


class StructuredLoopV2Subspace:
    """64-D structured parameter subspace over all `.loopbin` v2 tensors."""

    DIM = 64

    def __init__(self, base_cfg: Dict[str, Any], base_tensors: Dict[str, np.ndarray], seed: int = 11001, v1_anchor_scale: float = 1.0, router_scale: float = 1.0):
        self.base_cfg = copy.deepcopy(base_cfg)
        self.base_tensors = {k: v.astype(np.float32).copy() for k, v in base_tensors.items()}
        self.v1_anchor_scale = float(v1_anchor_scale)
        self.router_scale = float(router_scale)
        rng = np.random.default_rng(seed)

        H = int(base_cfg.hidden_size)
        C = int(base_cfg.loop_end) - int(base_cfg.loop_start)
        CC = int(getattr(base_cfg, "model_layers", 28)) - int(base_cfg.loop_end)
        E = int(base_cfg.n_expert)
        G = max(1, int(getattr(base_cfg, "norm_groups", 16)))

        self.H, self.C, self.CC, self.E, self.G = H, C, CC, E, G

        # 4..11: ws.entry_b [R_e, H]
        self.entry_b_dirs = _ortho_basis(rng, 8, self.base_tensors["ws.entry_b"].shape)

        # 12..19: GLM-5.4 Entry Gate (6 dirs ws.gate_b, 2 dirs ws.gate_bias)
        self.ws_gate_b_dirs = _ortho_basis(rng, 6, self.base_tensors["ws.gate_b"].shape) if "ws.gate_b" in self.base_tensors else None
        self.ws_gate_bias_dirs = _ortho_basis(rng, 2, self.base_tensors["ws.gate_bias"].shape) if "ws.gate_bias" in self.base_tensors else None

        # 20..27: GLM-5.4 Exit Gate (6 dirs exit.gate_b, 2 dirs exit.gate_bias)
        self.ex_gate_b_dirs = _ortho_basis(rng, 6, self.base_tensors["exit.gate_b"].shape) if "exit.gate_b" in self.base_tensors else None
        self.ex_gate_bias_dirs = _ortho_basis(rng, 2, self.base_tensors["exit.gate_bias"].shape) if "exit.gate_bias" in self.base_tensors else None

        # 28..39: Strata Gated Residual-Diff CrossPassMixer (6 dirs mix.b, 3 dirs mix.g, 3 dirs mix.dk)
        self.mix_b_dirs = _ortho_basis(rng, 6, self.base_tensors["mix.b"].shape) if "mix.b" in self.base_tensors else None
        self.mix_g_dirs = _ortho_basis(rng, 3, self.base_tensors["mix.g"].shape) if "mix.g" in self.base_tensors else None
        self.mix_dk_dirs = _ortho_basis(rng, 3, self.base_tensors["mix.dk"].shape) if "mix.dk" in self.base_tensors else None

        # 40..51: Post-</think> Dual-Coda Adapter (8 dirs coda.b, 4 dirs coda.g)
        self.coda_b_dirs = _ortho_basis(rng, 8, self.base_tensors["coda.b"].shape) if "coda.b" in self.base_tensors else None
        self.coda_g_dirs = _ortho_basis(rng, 4, self.base_tensors["coda.g"].shape) if "coda.g" in self.base_tensors else None

        # 52..63: Unclamped router.bias_delta (2 ortho dirs per core layer -> 12 dirs for C=6)
        self.router_dirs = None
        if "router.bias_delta" in self.base_tensors:
            rshape = self.base_tensors["router.bias_delta"].shape  # [P, C, E]
            self.router_dirs = _ortho_basis(rng, 12, rshape)

    def decode(self, z: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        z = np.clip(np.asarray(z, dtype=np.float64), -3.5, 3.5)
        cfg = copy.deepcopy(self.base_cfg)
        t = {k: v.copy() for k, v in self.base_tensors.items()}

        # 0..3: Workspace scalars + omega (damped by v1_anchor_scale to protect converged v1 basin)
        v1s = self.v1_anchor_scale
        gs_shift = float(0.035 * v1s * z[0])
        gs_scale = float(1.0 + 0.12 * v1s * z[1])
        gm_shift = float(0.030 * v1s * z[2])
        omega_delta = float(0.10 * v1s * z[3])
        t["ws.gs"] = np.clip(t["ws.gs"] * gs_scale + gs_shift, 0.01, 0.65).astype(np.float32)
        t["ws.gm"] = np.clip(t["ws.gm"] + gm_shift, -0.45, 0.45).astype(np.float32)
        base_omega = float(getattr(self.base_cfg, "loopcd_omega", 0.35))
        cfg.loopcd_omega = round(float(np.clip(base_omega + omega_delta, 0.0, 0.70)), 5)

        # 4..11: ws.entry_b (damped by v1_anchor_scale)
        d_eb = np.tensordot(z[4:12].astype(np.float32), self.entry_b_dirs, axes=([0], [0]))
        t["ws.entry_b"] = np.clip(t["ws.entry_b"] + (0.28 * v1s) * d_eb, -0.35, 0.35).astype(np.float32)

        # 12..19: GLM-5.4 Entry Gate
        if self.ws_gate_b_dirs is not None:
            d_gb = np.tensordot(z[12:18].astype(np.float32), self.ws_gate_b_dirs, axes=([0], [0]))
            t["ws.gate_b"] = np.clip(t["ws.gate_b"] + 0.25 * d_gb, -0.35, 0.35).astype(np.float32)
        if self.ws_gate_bias_dirs is not None:
            d_gbias = np.tensordot(z[18:20].astype(np.float32), self.ws_gate_bias_dirs, axes=([0], [0]))
            t["ws.gate_bias"] = np.clip(t["ws.gate_bias"] + 0.40 * d_gbias, -1.2, 1.2).astype(np.float32)

        # 20..27: GLM-5.4 Exit Gate
        if self.ex_gate_b_dirs is not None:
            d_eb2 = np.tensordot(z[20:26].astype(np.float32), self.ex_gate_b_dirs, axes=([0], [0]))
            t["exit.gate_b"] = np.clip(t["exit.gate_b"] + 0.25 * d_eb2, -0.35, 0.35).astype(np.float32)
        if self.ex_gate_bias_dirs is not None:
            d_ebias = np.tensordot(z[26:28].astype(np.float32), self.ex_gate_bias_dirs, axes=([0], [0]))
            t["exit.gate_bias"] = np.clip(t["exit.gate_bias"] + 0.40 * d_ebias, -1.2, 1.2).astype(np.float32)

        # 28..39: Strata Gated Residual-Diff CrossPassMixer
        if self.mix_b_dirs is not None:
            d_mb = np.tensordot(z[28:34].astype(np.float32), self.mix_b_dirs, axes=([0], [0]))
            t["mix.b"] = np.clip(t["mix.b"] + 0.30 * d_mb, -0.35, 0.35).astype(np.float32)
        if self.mix_g_dirs is not None:
            d_mg = np.tensordot(z[34:37].astype(np.float32), self.mix_g_dirs, axes=([0], [0]))
            t["mix.g"] = np.clip(t["mix.g"] + 0.60 * d_mg, -2.5, 2.5).astype(np.float32)
        if self.mix_dk_dirs is not None:
            d_mdk = np.tensordot(z[37:40].astype(np.float32), self.mix_dk_dirs, axes=([0], [0]))
            t["mix.dk"] = np.clip(t["mix.dk"] + 0.08 * d_mdk, -0.25, 0.25).astype(np.float32)

        # 40..51: Post-</think> Dual-Coda Adapter (L18..27)
        if self.coda_b_dirs is not None:
            d_cb = np.tensordot(z[40:48].astype(np.float32), self.coda_b_dirs, axes=([0], [0]))
            t["coda.b"] = np.clip(t["coda.b"] + 0.25 * d_cb, -0.30, 0.30).astype(np.float32)
        if self.coda_g_dirs is not None:
            d_cg = np.tensordot(z[48:52].astype(np.float32), self.coda_g_dirs, axes=([0], [0]))
            t["coda.g"] = np.clip(t["coda.g"] + 0.60 * d_cg, -2.5, 2.5).astype(np.float32)

        # 52..63: Unclamped MoE router.bias_delta (+-0.25, damped by router_scale)
        if self.router_dirs is not None:
            d_rt = np.tensordot(z[52:64].astype(np.float32), self.router_dirs, axes=([0], [0]))
            t["router.bias_delta"] = np.clip(t["router.bias_delta"] + (0.45 * self.router_scale) * d_rt, -0.25, 0.25).astype(np.float32)

        return cfg, t


def compute_v2_reward(
    passed: bool,
    empty_after_think: bool,
    unclosed_timeout: bool,
    cycle_detected: bool,
    rep_8gram: float,
    think_est: int,
    cycle_penalty: float = 0.8,
) -> float:
    return (
        (3.0 if passed else 0.0)
        - (1.2 if empty_after_think else 0.0)
        - (0.8 if unclosed_timeout else 0.0)
        - (float(cycle_penalty) if cycle_detected else 0.0)
        - 1.5 * max(0.0, float(rep_8gram) - 0.12)
        - 0.0005 * max(0, int(think_est) - 320)
    )


def eval_pool_v2(
    base_url: str,
    model: str,
    tasks: List[Dict[str, Any]],
    max_tokens: int = 1024,
    concurrency: int = 4,
    cycle_penalty: float = 0.8,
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
                time.sleep(0.8)
        if last_err is not None:
            return {
                "id": item["id"],
                "category": item["category"],
                "passed": False,
                "detail": f"err:{last_err}",
                "cycle": False,
                "rep8": 0.0,
                "empty_after_think": False,
                "unclosed_timeout": True,
                "toks": 0,
                "think_est": max_tokens,
                "reward": -2.0,
                "wall_s": 0.0,
            }
        rep8, cyc = compute_eval_aligned_rep(ro["full_text"])
        passed, msg = verify_item_clean(item, ro["final_answer"], ro["full_text"])
        closed_but_empty = (not ro["unclosed_think"]) and (not (ro["final_answer"] or "").strip())
        unclosed = bool(ro["unclosed_think"] or (ro["finish_reason"] == "length" and not (ro["final_answer"] or "").strip()))
        rew = compute_v2_reward(passed, closed_but_empty, unclosed, cyc, rep8, ro["think_tokens_est"], cycle_penalty=cycle_penalty)
        return {
            "id": item["id"],
            "category": item["category"],
            "passed": passed,
            "detail": msg,
            "cycle": cyc,
            "rep8": rep8,
            "empty_after_think": closed_but_empty,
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
    n_emp = sum(int(d["empty_after_think"]) for d in details)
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
        "empty_count": n_emp,
        "mean_rep8": round(mean_rep8, 4),
        "timeout_count": n_to,
        "mean_think": round(mean_think, 1),
        "wall_s": round(wall, 1),
        "cat_pass": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(cat_pass.items())},
        "details": details,
    }


def select_frontier(screen_pool: List[Dict[str, Any]], scr: Dict[str, Any], n_target: int) -> List[Dict[str, Any]]:
    by_id = {x["id"]: x for x in screen_pool}
    hard_fail = [by_id[d["id"]] for d in scr["details"] if not d["passed"]]
    high_rep = [by_id[d["id"]] for d in scr["details"] if d["passed"] and (d["cycle"] or d["rep8"] > 0.12)]
    clean_pass = [by_id[d["id"]] for d in scr["details"] if d["passed"] and (not d["cycle"]) and d["rep8"] <= 0.12]

    frontier: List[Dict[str, Any]] = []
    frontier.extend(hard_fail[: max(8, int(n_target * 0.55))])
    frontier.extend(high_rep[: max(2, int(n_target * 0.15))])
    frontier.extend(clean_pass[: max(4, int(n_target * 0.30))])
    seen = {x["id"] for x in frontier}
    for it in screen_pool:
        if len(frontier) >= n_target:
            break
        if it["id"] not in seen:
            frontier.append(it)
            seen.add(it["id"])
    return frontier[:n_target]


def is_better_holdout(cand: Dict[str, Any], best: Dict[str, Any]) -> bool:
    if cand["pass_count"] != best["pass_count"]:
        return cand["pass_count"] > best["pass_count"]
    if cand["cycle_count"] != best["cycle_count"]:
        return cand["cycle_count"] < best["cycle_count"]
    if cand["empty_count"] != best["empty_count"]:
        return cand["empty_count"] < best["empty_count"]
    return cand["mean_reward"] > best["mean_reward"] + 0.005


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 11 64-D .loopbin v2 Sep-CMA-ES + Rotating Curriculum RLVR")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="MiniCPM5-15B-A2.5B")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--base-adapter", required=True)
    ap.add_argument("--live-adapter", required=True)
    ap.add_argument("--best-out", required=True)
    ap.add_argument("--archive-dir", default="", help="Optional directory to archive every holdout-improving checkpoint")
    ap.add_argument("--log-out", required=True)
    ap.add_argument("--generations", type=int, default=16)
    ap.add_argument("--pop-size", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=0.35)
    ap.add_argument("--screen-n", type=int, default=64)
    ap.add_argument("--train-eval-n", type=int, default=24)
    ap.add_argument("--holdout-n", type=int, default=48, help="48 matches exact Phase 10 hfval48 disjoint benchmark")
    ap.add_argument("--holdout-every", type=int, default=2)
    ap.add_argument("--rotate-every", type=int, default=6, help="Rotate unseen train curriculum every N gens")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--l2-reg", type=float, default=0.015)
    ap.add_argument("--v1-anchor-scale", type=float, default=1.0, help="Scale for converged v1 dims 0..11 (<1.0 anchors v1 basin)")
    ap.add_argument("--router-scale", type=float, default=1.0, help="Scale for router.bias_delta dims 52..63")
    ap.add_argument("--cycle-penalty", type=float, default=0.8, help="Penalty per cycle-detected rollout")
    ap.add_argument("--trust-reanchor", action="store_true", help="Pull mean 50% back to best_z when holdout regresses")
    ap.add_argument("--seed", type=int, default=11001)
    ap.add_argument("--holdout-seed", type=int, default=2125)
    args = ap.parse_args()

    train_items = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_items = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]

    # Exact stratified 48-task disjoint holdout matching Phase 10 hfval48 (28 code, 10 math, 10 abst) when holdout_n==48
    h_code = max(8, int(round(args.holdout_n * 28 / 48)))
    h_math = max(4, int(round(args.holdout_n * 10 / 48)))
    h_abst = max(4, args.holdout_n - h_code - h_math)
    holdout_set = build_stratified_pool(val_items, n_code=h_code, n_math=h_math, n_abst=h_abst, seed=args.holdout_seed)

    base_cfg, base_tensors = load_loop_adapter(Path(args.base_adapter))
    subspace = StructuredLoopV2Subspace(
        base_cfg, base_tensors, seed=args.seed,
        v1_anchor_scale=args.v1_anchor_scale, router_scale=args.router_scale,
    )
    live_path = Path(args.live_adapter)
    best_path = Path(args.best_out)
    archive_dir = Path(args.archive_dir) if args.archive_dir else None
    if archive_dir:
        archive_dir.mkdir(parents=True, exist_ok=True)

    atomic_save_loopbin(live_path, base_cfg, base_tensors)
    save_loop_adapter(best_path, base_cfg, base_tensors)

    t0 = time.monotonic()
    rng = np.random.default_rng(args.seed)

    # Initial disjoint holdout baseline
    print(f"[v2-rlvr] evaluating disjoint holdout ({len(holdout_set)} unseen val tasks, conc={args.concurrency})...", flush=True)
    best_hold = eval_pool_v2(args.url, args.model, holdout_set, max_tokens=args.max_tokens, concurrency=args.concurrency, cycle_penalty=args.cycle_penalty)
    print(
        f"[v2-rlvr] HOLDOUT BASELINE: pass={best_hold['pass_count']}/{best_hold['n']} "
        f"cyc={best_hold['cycle_count']} emp={best_hold['empty_count']} rep8={best_hold['mean_rep8']:.3f} "
        f"rew={best_hold['mean_reward']:+.4f} cats={best_hold['cat_pass']} ({best_hold['wall_s']}s)",
        flush=True,
    )

    def build_frontier_for_round(r_idx: int) -> List[Dict[str, Any]]:
        n_code = max(16, int(args.screen_n * 0.56))
        n_math = max(8, int(args.screen_n * 0.24))
        n_abst = max(6, args.screen_n - n_code - n_math)
        pool = build_stratified_pool(train_items, n_code=n_code, n_math=n_math, n_abst=n_abst, seed=args.seed + r_idx * 97)
        print(f"[v2-rlvr] screening unseen train round {r_idx} ({len(pool)} tasks)...", flush=True)
        scr = eval_pool_v2(args.url, args.model, pool, max_tokens=args.max_tokens, concurrency=args.concurrency, cycle_penalty=args.cycle_penalty)
        print(
            f"[v2-rlvr] round {r_idx} screen: pass={scr['pass_count']}/{scr['n']} cyc={scr['cycle_count']} "
            f"emp={scr['empty_count']} rew={scr['mean_reward']:+.4f} cats={scr['cat_pass']} ({scr['wall_s']}s)",
            flush=True,
        )
        return select_frontier(pool, scr, args.train_eval_n)

    frontier = build_frontier_for_round(0)
    best_z = np.zeros(subspace.DIM, dtype=np.float64)

    # Sep-CMA-ES hyperparameters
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

    history: List[Dict[str, Any]] = []
    round_idx = 0

    for gen in range(1, args.generations + 1):
        if args.rotate_every > 0 and gen > 1 and ((gen - 1) % args.rotate_every == 0):
            round_idx += 1
            cfg_b, ten_b = subspace.decode(best_z)
            atomic_save_loopbin(live_path, cfg_b, ten_b)
            frontier = build_frontier_for_round(round_idx)

        sqrtC = np.sqrt(np.maximum(diagC, 1e-6))
        # Antithetic sampling for lower variance
        half = lam // 2
        eps_half = rng.standard_normal((half, D))
        eps = np.concatenate([eps_half, -eps_half], axis=0)
        pop_z = [mean + sigma * sqrtC * eps[k] for k in range(lam)]

        pop_evals = []
        for k, zk in enumerate(pop_z):
            cfg_k, ten_k = subspace.decode(zk)
            atomic_save_loopbin(live_path, cfg_k, ten_k)
            ev = eval_pool_v2(args.url, args.model, frontier, max_tokens=args.max_tokens, concurrency=args.concurrency, cycle_penalty=args.cycle_penalty)
            reg = float(args.l2_reg * np.mean(zk ** 2))
            fit = float(ev["mean_reward"]) - reg
            pop_evals.append((fit, k, zk, ev))
            print(
                f"  [gen {gen:02d} cand {k+1}/{lam}] pass={ev['pass_count']}/{ev['n']} cyc={ev['cycle_count']} "
                f"emp={ev['empty_count']} rep8={ev['mean_rep8']:.3f} rew={ev['mean_reward']:+.4f} fit={fit:+.4f} "
                f"omega={cfg_k.loopcd_omega:.3f} ({ev['wall_s']}s)",
                flush=True,
            )

        pop_evals.sort(key=lambda x: x[0], reverse=True)
        top = pop_evals[:mu]
        old_mean = mean.copy()
        mean = sum(weights[i] * top[i][2] for i in range(mu))

        step = (mean - old_mean) / max(sigma, 1e-8)
        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mueff) * (step / sqrtC)
        hsig = 1.0 if (np.linalg.norm(ps) / math.sqrt(1.0 - (1.0 - cs) ** (2 * gen)) / chiN) < (1.4 + 2.0 / (D + 1.0)) else 0.0
        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mueff) * step

        c_rank_mu = np.zeros(D, dtype=np.float64)
        for i in range(mu):
            diff = (top[i][2] - old_mean) / max(sigma, 1e-8)
            c_rank_mu += weights[i] * (diff ** 2)
        diagC = (1.0 - c1 - cmu) * diagC + c1 * (pc ** 2 + (1.0 - hsig) * cc * (2.0 - cc) * diagC) + cmu * c_rank_mu
        diagC = np.clip(diagC, 0.08, 6.0)
        sigma = float(np.clip(sigma * math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1.0)), 0.06, 0.90))

        gen_rec: Dict[str, Any] = {
            "gen": gen,
            "round": round_idx,
            "sigma": round(sigma, 4),
            "top_fit": round(top[0][0], 4),
            "top_pass": top[0][3]["pass_count"],
            "top_n": top[0][3]["n"],
            "top_cyc": top[0][3]["cycle_count"],
            "elapsed_s": round(time.monotonic() - t0, 1),
        }

        if (gen % args.holdout_every == 0) or (gen == args.generations):
            # Test BOTH mean and best individual of this generation on disjoint holdout
            for label, z_cand in [("mean", mean), ("top1", top[0][2])]:
                cfg_c, ten_c = subspace.decode(z_cand)
                atomic_save_loopbin(live_path, cfg_c, ten_c)
                hev = eval_pool_v2(args.url, args.model, holdout_set, max_tokens=args.max_tokens, concurrency=args.concurrency, cycle_penalty=args.cycle_penalty)
                promoted = is_better_holdout(hev, best_hold)
                print(
                    f"[v2-rlvr] GEN {gen:02d} HOLDOUT({label}): pass={hev['pass_count']}/{hev['n']} "
                    f"cyc={hev['cycle_count']} emp={hev['empty_count']} rep8={hev['mean_rep8']:.3f} "
                    f"rew={hev['mean_reward']:+.4f} cats={hev['cat_pass']} ({hev['wall_s']}s) "
                    f"{'*** NEW BEST ***' if promoted else ''}",
                    flush=True,
                )
                gen_rec[f"holdout_{label}"] = {
                    "pass": hev["pass_count"],
                    "n": hev["n"],
                    "cyc": hev["cycle_count"],
                    "emp": hev["empty_count"],
                    "rew": hev["mean_reward"],
                    "cats": hev["cat_pass"],
                    "promoted": promoted,
                }
                if promoted:
                    best_hold = hev
                    best_z = z_cand.copy()
                    save_loop_adapter(best_path, cfg_c, ten_c)
                    if archive_dir:
                        snap = archive_dir / f"loopv2_gen{gen:02d}_{label}_p{hev['pass_count']}of{hev['n']}.loopbin"
                        shutil.copy2(best_path, snap)
                elif args.trust_reanchor and label == "mean" and hev["pass_count"] < best_hold["pass_count"]:
                    mean = 0.5 * mean + 0.5 * best_z
                    sigma = max(0.06, sigma * 0.85)
                    print(f"[v2-rlvr] trust-reanchor: pulled mean 50% toward best_z, sigma -> {sigma:.4f}", flush=True)

        history.append(gen_rec)
        Path(args.log_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log_out).write_text(
            json.dumps(
                {
                    "args": vars(args),
                    "best_holdout": {k: v for k, v in best_hold.items() if k != "details"},
                    "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Restore best checkpoint to live path on clean exit
    cfg_best, ten_best = subspace.decode(best_z)
    atomic_save_loopbin(live_path, cfg_best, ten_best)
    print(
        f"[v2-rlvr] DONE in {time.monotonic() - t0:.1f}s. Best disjoint holdout: "
        f"{best_hold['pass_count']}/{best_hold['n']} (cyc={best_hold['cycle_count']}, emp={best_hold['empty_count']}, "
        f"rew={best_hold['mean_reward']:+.4f}) -> {best_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
