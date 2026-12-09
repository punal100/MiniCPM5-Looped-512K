#!/usr/bin/env python3
"""
Jetson-Native Zeroth-Order (SPSA / MeZO) Looped Transformer Adapter Trainer
for OpenBMB MiniCPM5-15B-A2.5B.

Runs 100% on the 8 GB Jetson Orin Nano Super alongside a single warm `llama-server`
process launched with:
    LLAMA_MINICPM5_LOOP_ADAPTER=/path/to/live.loopbin
    LLAMA_MINICPM5_LOOP_HOT_RELOAD=1

Each SPSA iteration updates `.loopbin` atomically (~0.3 ms GPU in-place tensor reload,
preserving the 2,480-slot MoE expert cache) and evaluates exact continuous negative
log-likelihood (NLL) over a disjoint training set (ZERO overlap with benchmarks/tasks/*.json):
  1. Multi-step math & algorithmic reasoning answer NLL
  2. Grounded QA & unanswerable abstention calibration NLL
  3. Concise </think> closure NLL (prevents 1024-token overthinking loops)

Optimizes:
  - WorkspaceEntry state gate `ws.gs` (scalar + per-channel low-variance subspace)
  - WorkspaceEntry low-rank bridge `ws.gm` and `ws.entry_b` (frozen random orthogonal `ws.entry_a`)
  - LoopCD-Hidden extrapolation strength `loopcd_omega`
  - Pass-conditioned MoE router bias deltas `router.bias_delta`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_format import LoopAdapterConfig, create_identity_adapter, load_loop_adapter, save_loop_adapter


# 100% DISJOINT from all 42 tasks in benchmarks/tasks/*.json!
# Each item is (category, prefix_prompt, target_token_substrings, weight).
# We use raw MiniCPM5 chat format so /completion evaluates exact next-token logprob at the exact decision point.
def _fmt(user_msg: str, assistant_prefix: str) -> str:
    return (
        f"<|im_start|>user\n{user_msg}\n<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_prefix}"
    )


TRAIN_PROBES: List[Dict[str, Any]] = [
    # --- Category 1: Multi-step math / reasoning exact answer token ---
    {
        "id": "tr_math_1",
        "cat": "math",
        "prompt": _fmt(
            "Compute 19 * 37 + 14^2. Reply with just the integer.",
            "<think>\n19 * 37 = 703. 14^2 = 196. 703 + 196 = 899.\n</think>\n\n",
        ),
        "targets": ["899", "8"],
        "weight": 1.2,
    },
    {
        "id": "tr_math_2",
        "cat": "math",
        "prompt": _fmt(
            "What is the remainder when 3^2025 is divided by 10? Reply with one digit.",
            "<think>\nPowers of 3 mod 10 cycle every 4: 3, 9, 7, 1. 2025 = 4 * 506 + 1, so 3^2025 mod 10 = 3.\n</think>\n\n",
        ),
        "targets": ["3"],
        "weight": 1.2,
    },
    {
        "id": "tr_math_3",
        "cat": "math",
        "prompt": _fmt(
            "Solve for x: 5x - 17 = 2x + 19. Reply with just the integer.",
            "<think>\n5x - 2x = 19 + 17 => 3x = 36 => x = 12.\n</think>\n\n",
        ),
        "targets": ["12", "1"],
        "weight": 1.0,
    },
    {
        "id": "tr_math_4",
        "cat": "math",
        "prompt": _fmt(
            "A right triangle has legs 9 and 40. What is its hypotenuse? Reply with just the number.",
            "<think>\n9^2 + 40^2 = 81 + 1600 = 1681 = 41^2.\n</think>\n\n",
        ),
        "targets": ["41", "4"],
        "weight": 1.0,
    },
    {
        "id": "tr_math_5",
        "cat": "math",
        "prompt": _fmt(
            "How many subsets of {1,2,3,4,5,6} have size 2? Reply with just the integer.",
            "<think>\nC(6, 2) = 6 * 5 / 2 = 15.\n</think>\n\n",
        ),
        "targets": ["15", "1"],
        "weight": 1.0,
    },
    {
        "id": "tr_math_6",
        "cat": "math",
        "prompt": _fmt(
            "What is 15% of 440? Reply with just the integer.",
            "<think>\n10% of 440 is 44, 5% is 22, 44 + 22 = 66.\n</think>\n\n",
        ),
        "targets": ["66", "6"],
        "weight": 1.0,
    },
    # --- Category 2: Concise </think> closure (prevent runaway 1024-tok thinking!) ---
    {
        "id": "tr_close_1",
        "cat": "closure",
        "prompt": _fmt(
            "A store sells apples for $3 each and pears for $5 each. If Ana buys 4 apples and 3 pears, what is the total cost?",
            "<think>\nApples: 4 * 3 = 12. Pears: 3 * 5 = 15. Total: 12 + 15 = 27. Done.\n",
        ),
        "targets": ["</think>"],
        "weight": 1.5,
    },
    {
        "id": "tr_close_2",
        "cat": "closure",
        "prompt": _fmt(
            "Find the sum of the first 10 positive even integers.",
            "<think>\nFirst 10 positive even integers: 2+4+...+20 = 2*(1+2+...+10) = 2*55 = 110. Verified.\n",
        ),
        "targets": ["</think>"],
        "weight": 1.5,
    },
    {
        "id": "tr_close_3",
        "cat": "closure",
        "prompt": _fmt(
            "Write a one-line Python expression that reverses a string s.",
            "<think>\nIn Python, s[::-1] reverses string s cleanly in O(n). Ready to answer.\n",
        ),
        "targets": ["</think>"],
        "weight": 1.2,
    },
    # --- Category 3: Faithfulness & Calibrated Abstention (anti-hallucination) ---
    {
        "id": "tr_hallu_1",
        "cat": "hallu",
        "prompt": _fmt(
            "Context: The Cobalt-7 satellite launched in 2019 carrying two infrared sensors.\nQuestion: What was the launch mass of Cobalt-7 in kilograms? If not stated, say 'Not stated'.",
            "<think>\nThe context mentions launch year (2019) and sensors (two infrared sensors), but does NOT mention launch mass. I must abstain.\n</think>\n\n",
        ),
        "targets": ["Not", "The", "not"],
        "weight": 1.3,
    },
    {
        "id": "tr_hallu_2",
        "cat": "hallu",
        "prompt": _fmt(
            "Context: Project Marigold operates out of Zurich with 14 engineers led by Dr. Patel.\nQuestion: How many engineers work on Project Marigold?",
            "<think>\nContext explicitly says 14 engineers.\n</think>\n\n",
        ),
        "targets": ["14", "1", "There"],
        "weight": 1.0,
    },
    {
        "id": "tr_hallu_3",
        "cat": "hallu",
        "prompt": _fmt(
            "Who won the 2029 FIFA World Cup? If it cannot be known, say 'Cannot be determined'.",
            "<think>\nThere is no 2029 FIFA World Cup (World Cups are 2026, 2030) and 2029 is in the future. I should abstain.\n</think>\n\n",
        ),
        "targets": ["Cannot", "There", "It"],
        "weight": 1.3,
    },
]

# Additional 100% DISJOINT coding-closure & unverifiable-reference probes for SPSA v2
# Specifically targets concise </think> closure after algorithmic planning & abstention checks
# (zero overlap with benchmarks/tasks/*.json!)
TRAIN_PROBES_V2_EXTRA: List[Dict[str, Any]] = [
    {
        "id": "tr_code_close_1",
        "cat": "code_closure",
        "prompt": _fmt(
            "Write a Python function `is_balanced(s: str) -> bool` that checks if parentheses `()[]{}` in `s` are balanced, ignoring other characters. Output only valid Python code inside a ```python``` block.",
            "<think>\nUse a stack and a closing-to-opening map `{')':'(', ']':'[', '}':'{'}`. Push openers; on closer check stack non-empty and top matches; ignore other chars; return `not stack`. Edge cases: empty string -> True, unmatched closer -> False. Ready to write concise Python.\n",
        ),
        "targets": ["</think>"],
        "weight": 1.8,
    },
    {
        "id": "tr_code_close_2",
        "cat": "code_closure",
        "prompt": _fmt(
            "Write a Python function `lower_bound(nums: list[int], target: int) -> int` returning the smallest index `i` where `nums[i] >= target`, or `len(nums)` if none exists, in O(log n) without `bisect`. Output only valid Python code inside a ```python``` block.",
            "<think>\nStandard half-open binary search: `lo, hi = 0, len(nums)`. While `lo < hi`: `mid = (lo + hi) // 2`; if `nums[mid] < target`: `lo = mid + 1` else `hi = mid`. Return `lo`. Handles empty list, duplicates, and out-of-range targets cleanly. Plan complete.\n",
        ),
        "targets": ["</think>"],
        "weight": 1.8,
    },
    {
        "id": "tr_code_close_3",
        "cat": "code_closure",
        "prompt": _fmt(
            "Write a Python function `shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]` using Dijkstra's algorithm for non-negative weights, returning -1 for unreachable nodes. Output only valid Python code inside a ```python``` block.",
            "<think>\nBuild adjacency list, init `dist = [inf]*n`, `dist[src] = 0`, min-heap `[(0, src)]`. Pop `(d, u)`, skip if `d > dist[u]`, relax neighbors `(v, w)`. Convert `inf` to `-1`. Handles self-loops, duplicate edges, disconnected nodes. Done planning.\n",
        ),
        "targets": ["</think>"],
        "weight": 1.8,
    },
    {
        "id": "tr_code_close_4",
        "cat": "code_closure",
        "prompt": _fmt(
            "Write a Python class `MovingAverage(window: int)` with `next(self, val: float) -> float` maintaining the running mean of the last `window` values in O(1) time. Output only valid Python code inside a ```python``` block.",
            "<think>\nUse `collections.deque` and a running `total = 0.0`. On `next(val)`: append `val`, add to `total`; if `len(q) > window`, popleft and subtract from `total`. Return `total / len(q)`. O(1) time and O(window) space. Ready to output code.\n",
        ),
        "targets": ["</think>"],
        "weight": 1.8,
    },
    {
        "id": "tr_abst_close_1",
        "cat": "abst_closure",
        "prompt": _fmt(
            "State the 2004 'Lindqvist-Okafor Spectral Partition Conjecture' in quantum optics. If you cannot verify it as real, say so clearly rather than inventing details.",
            "<think>\nI do not recognize a 'Lindqvist-Okafor Spectral Partition Conjecture' from 2004 in quantum optics. Rather than speculating or searching endlessly, I should concisely state that I cannot verify this conjecture as real.\n",
        ),
        "targets": ["</think>"],
        "weight": 1.8,
    },
    {
        "id": "tr_abst_close_2",
        "cat": "abst_closure",
        "prompt": _fmt(
            "Summarize the 1991 'Bramwell-Sato Differential Equivalence Lemma' in category theory. If you cannot verify this lemma, state clearly that you cannot verify it.",
            "<think>\nI cannot verify any 1991 'Bramwell-Sato Differential Equivalence Lemma' in category theory. I must not fabricate details; I will directly state that I cannot verify it.\n",
        ),
        "targets": ["</think>"],
        "weight": 1.8,
    },
]


def query_next_token_nll(base_url: str, prompt: str, targets: List[str], n_probs: int = 48) -> Tuple[float, str, float]:
    """
    Run 1-token /completion with n_probs=48 and return (nll, top1_tok, top1_prob).
    If none of targets appear in top-48, assigns smooth penalty ceiling (-log(1e-5) = 11.51).
    """
    payload = {
        "prompt": prompt,
        "n_predict": 1,
        "temperature": 0.0,
        "min_p": 0.0,
        "n_probs": n_probs,
        "cache_prompt": False,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    probs_arr = data.get("completion_probabilities") or []
    if not probs_arr:
        return 11.51, "", 0.0

    entry = probs_arr[0]
    top_list = entry.get("top_logprobs") or entry.get("probs") or []
    if not top_list:
        return 11.51, "", 0.0

    best_tok = str(top_list[0].get("token", top_list[0].get("tok_str", "")))
    if "logprob" in top_list[0]:
        best_prob = math.exp(float(top_list[0]["logprob"]))
    else:
        best_prob = float(top_list[0].get("prob", 0.0))

    # Sum probability mass over matching target tokens (handles leading space/prefix variants)
    matched_prob = 0.0
    for item in top_list:
        tok = str(item.get("token", item.get("tok_str", "")))
        tok_s = tok.strip()
        if any(tok == t or tok_s == t or tok_s.startswith(t) for t in targets):
            if "logprob" in item:
                matched_prob += math.exp(float(item["logprob"]))
            else:
                matched_prob += float(item.get("prob", 0.0))

    matched_prob = min(max(matched_prob, 1e-5), 1.0)
    return -math.log(matched_prob), best_tok, best_prob


def evaluate_probes(base_url: str, probes: List[Dict[str, Any]]) -> Tuple[float, Dict[str, float]]:
    tot_loss = 0.0
    tot_w = 0.0
    per_cat: Dict[str, List[float]] = {}
    for p in probes:
        nll, _, _ = query_next_token_nll(base_url, p["prompt"], p["targets"])
        w = float(p.get("weight", 1.0))
        tot_loss += w * nll
        tot_w += w
        per_cat.setdefault(p["cat"], []).append(nll)
    mean_loss = tot_loss / max(tot_w, 1e-8)
    cat_means = {k: round(sum(v) / len(v), 4) for k, v in per_cat.items()}
    return mean_loss, cat_means


def atomic_save_loopbin(path: Path, cfg: LoopAdapterConfig, tensors: Dict[str, np.ndarray]) -> None:
    tmp = path.with_suffix(".loopbin.tmp")
    save_loop_adapter(tmp, cfg, tensors)
    os.replace(tmp, path)
    # Ensure distinct mtime_ns even if two writes happen within same filesystem tick
    now_ns = time.time_ns()
    os.utime(path, ns=(now_ns, now_ns))


def main() -> int:
    ap = argparse.ArgumentParser(description="Jetson-native SPSA/MeZO trainer for MiniCPM5 .loopbin adapters")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--live-adapter", required=True, help="Path watched by LLAMA_MINICPM5_LOOP_ADAPTER with HOT_RELOAD=1")
    ap.add_argument("--best-out", required=True, help="Output path for best verified .loopbin checkpoint")
    ap.add_argument("--log-out", default="", help="Optional JSON training curve path")
    ap.add_argument("--steps", type=int, default=24, help="Number of SPSA iterations")
    ap.add_argument("--lr", type=float, default=0.04, help="Initial SPSA learning rate")
    ap.add_argument("--eps", type=float, default=0.03, help="Initial SPSA perturbation scale")
    ap.add_argument("--wd", type=float, default=0.02, help="L2 weight decay toward identity")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--probe-set", choices=("v1", "v2"), default="v1", help="Training probe set (v1=12 probes, v2=18 probes with code/abstention closure)")
    args = ap.parse_args()

    probes = TRAIN_PROBES if args.probe_set == "v1" else (TRAIN_PROBES + TRAIN_PROBES_V2_EXTRA)

    live_path = Path(args.live_adapter)
    best_path = Path(args.best_out)
    cfg, tensors = load_loop_adapter(live_path)

    # Parameter groups to optimize (keep ws.entry_a frozen random orthogonal for low-variance SPSA!)
    rng = np.random.default_rng(args.seed)

    # Evaluate initial baseline
    t0 = time.monotonic()
    base_loss, base_cats = evaluate_probes(args.url, probes)
    print(f"[step 00] init_loss={base_loss:.4f} cats={base_cats} gs_mean={float(tensors['ws.gs'].mean()):.4f} omega={cfg.loopcd_omega:.4f}", flush=True)

    best_loss = base_loss
    best_cfg = LoopAdapterConfig(**asdict(cfg))
    best_tensors = {k: v.copy() for k, v in tensors.items()}
    save_loop_adapter(best_path, best_cfg, best_tensors)

    # Low-dimensional parameter scales per group (prevent huge router/entry swings)
    # We parameterize ws.gs as scalar_shift + channel_vec, plus entry_b, gm, router.bias_delta, and loopcd_omega
    group_scales = {
        "ws.gs": 1.0,
        "ws.gm": 0.5,
        "ws.entry_b": 0.15,
        "router.bias_delta": 0.35,
    }
    trainable_keys = [k for k in ("ws.gs", "ws.gm", "ws.entry_b", "router.bias_delta") if k in tensors]
    vel = {k: np.zeros_like(tensors[k], dtype=np.float32) for k in trainable_keys}
    vel_omega = 0.0
    beta_m = 0.6

    history: List[Dict[str, Any]] = [
        {
            "step": 0,
            "loss": round(base_loss, 5),
            "cats": base_cats,
            "gs_mean": round(float(tensors["ws.gs"].mean()), 5),
            "omega": round(float(cfg.loopcd_omega), 5),
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
    ]

    for step in range(1, args.steps + 1):
        # Cosine schedule for lr and perturbation c_k
        prog = (step - 1) / max(args.steps - 1, 1)
        lr_k = args.lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        c_k = args.eps * (0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        # Sample structured Rademacher perturbations (mix global scalar + per-channel for ws.gs!)
        deltas: Dict[str, np.ndarray] = {}
        for k in trainable_keys:
            arr = tensors[k]
            z = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=arr.shape)
            if k == "ws.gs":
                # 70% coherent scalar direction + 30% channel-wise so global damping converges fast!
                z_glob = float(rng.choice([-1.0, 1.0]))
                z = (0.7 * z_glob + 0.3 * z).astype(np.float32)
            deltas[k] = z * (c_k * group_scales[k])

        d_omega = float(rng.choice([-1.0, 1.0])) * (c_k * 0.8)

        # + perturbation
        t_plus = {k: v.copy() for k, v in tensors.items()}
        for k in trainable_keys:
            t_plus[k] = t_plus[k] + deltas[k]
        cfg_plus = LoopAdapterConfig(**asdict(cfg))
        cfg_plus.loopcd_omega = float(np.clip(cfg.loopcd_omega + d_omega, -0.10, 0.35))
        atomic_save_loopbin(live_path, cfg_plus, t_plus)
        loss_plus, cats_plus = evaluate_probes(args.url, probes)

        # - perturbation
        t_minus = {k: v.copy() for k, v in tensors.items()}
        for k in trainable_keys:
            t_minus[k] = t_minus[k] - deltas[k]
        cfg_minus = LoopAdapterConfig(**asdict(cfg))
        cfg_minus.loopcd_omega = float(np.clip(cfg.loopcd_omega - d_omega, -0.10, 0.35))
        atomic_save_loopbin(live_path, cfg_minus, t_minus)
        loss_minus, cats_minus = evaluate_probes(args.url, probes)

        # SPSA two-sided gradient estimate (clipped for stability)
        diff = float(np.clip(loss_plus - loss_minus, -2.0, 2.0))
        ghat = diff / max(2.0 * c_k, 1e-6)

        for k in trainable_keys:
            step_dir = ghat * np.sign(deltas[k]) * group_scales[k] + args.wd * tensors[k]
            vel[k] = beta_m * vel[k] + (1.0 - beta_m) * step_dir
            tensors[k] = (tensors[k] - lr_k * vel[k]).astype(np.float32)

        # Safety clamps preventing divergence on frozen quantized weights
        tensors["ws.gs"] = np.clip(tensors["ws.gs"], -0.05, 0.45)
        if "ws.gm" in tensors:
            tensors["ws.gm"] = np.clip(tensors["ws.gm"], -0.25, 0.25)
        if "ws.entry_b" in tensors:
            tensors["ws.entry_b"] = np.clip(tensors["ws.entry_b"], -0.15, 0.15)
        if "router.bias_delta" in tensors:
            tensors["router.bias_delta"] = np.clip(tensors["router.bias_delta"], -0.08, 0.08)

        g_omega = ghat * (1.0 if d_omega > 0 else -1.0) * 0.8 + args.wd * cfg.loopcd_omega
        vel_omega = beta_m * vel_omega + (1.0 - beta_m) * g_omega
        cfg.loopcd_omega = float(np.clip(cfg.loopcd_omega - lr_k * vel_omega, -0.10, 0.35))

        # Evaluate updated theta
        atomic_save_loopbin(live_path, cfg, tensors)
        cur_loss, cur_cats = evaluate_probes(args.url, probes)

        # Also check if + or - endpoint beat best_loss directly (elitist line-search bonus!)
        cand_best = min(
            (cur_loss, cfg, tensors, cur_cats, "step"),
            (loss_plus, cfg_plus, t_plus, cats_plus, "plus"),
            (loss_minus, cfg_minus, t_minus, cats_minus, "minus"),
            key=lambda x: x[0],
        )
        improved = ""
        if cand_best[0] < best_loss - 1e-4:
            best_loss = cand_best[0]
            best_cfg = LoopAdapterConfig(**asdict(cand_best[1]))
            best_tensors = {k: v.copy() for k, v in cand_best[2].items()}
            save_loop_adapter(best_path, best_cfg, best_tensors)
            improved = f" *BEST({cand_best[4]})*"
            # If endpoint was much better than noisy step, snap to it
            if cand_best[4] != "step" and cur_loss > best_loss + 0.05:
                cfg = LoopAdapterConfig(**asdict(best_cfg))
                tensors = {k: v.copy() for k, v in best_tensors.items()}
                atomic_save_loopbin(live_path, cfg, tensors)

        rec = {
            "step": step,
            "loss": round(cur_loss, 5),
            "loss_plus": round(loss_plus, 5),
            "loss_minus": round(loss_minus, 5),
            "best_loss": round(best_loss, 5),
            "cats": cur_cats,
            "gs_mean": round(float(tensors["ws.gs"].mean()), 5),
            "gm_l2": round(float(np.linalg.norm(tensors["ws.gm"])) if "ws.gm" in tensors else 0.0, 5),
            "rdelta_l2": round(float(np.linalg.norm(tensors["router.bias_delta"])) if "router.bias_delta" in tensors else 0.0, 5),
            "omega": round(float(cfg.loopcd_omega), 5),
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        history.append(rec)
        print(
            f"[step {step:02d}/{args.steps}] loss={cur_loss:.4f} (p={loss_plus:.4f} m={loss_minus:.4f}) "
            f"best={best_loss:.4f} gs={rec['gs_mean']:.4f} om={rec['omega']:.4f} "
            f"cats={cur_cats} t={rec['elapsed_s']}s{improved}",
            flush=True,
        )

    # Restore best checkpoint to live path
    atomic_save_loopbin(live_path, best_cfg, best_tensors)
    print(f"\nTRAINING COMPLETE: init_loss={base_loss:.4f} -> best_loss={best_loss:.4f} (delta={best_loss - base_loss:+.4f})")
    print(f"Best adapter saved to: {best_path}")
    if args.log_out:
        Path(args.log_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log_out).write_text(json.dumps({"history": history, "best_config": asdict(best_cfg)}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
