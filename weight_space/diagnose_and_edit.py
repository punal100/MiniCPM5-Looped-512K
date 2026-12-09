#!/usr/bin/env python3
"""
Phase 5 — MIT Weight-Space Programming (Takehi et al., Nov 2026) Diagnostics & Surgical Editor
for OpenBMB MiniCPM5-15B-A2.5B on Jetson Orin Nano Super.

Workflow:
  1. `analyze`: Compare streaming `LLAMA_WSP_DIAG` JSONL traces from failure modes
     (Repeat Curse / runaway <think> loops / hallucinations) vs clean normal traces,
     combined with structural weight audit (`weight_space_baseline_q4.json`), to rank
     the exact attention heads, shared-expert outlier columns, and MoE router layers
     driving failure.
  2. `build-delta`: Synthesize tiny, 100% reversible in-memory `.wspbin` patches
     (`scale_rows` on `attn_gate.weight`, `col_scale` on `ffn_down_shexp.weight`,
     `add_f32` bias de-collapse on `exp_probs_b.bias`) without ever mutating base GGUFs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from delta_format import WSPDeltaBuilder


def load_diag_trace(path: Path) -> Dict[str, Any]:
    """Stream-parse a LLAMA_WSP_DIAG JSONL file into per-layer summary statistics."""
    gate_heads: Dict[int, List[np.ndarray]] = defaultdict(list)
    shexp_l2: Dict[int, List[float]] = defaultdict(list)
    shexp_top_ch: Dict[int, Counter] = defaultdict(Counter)
    moe_l2: Dict[int, List[float]] = defaultdict(list)
    lout_l2: Dict[int, List[float]] = defaultdict(list)
    lout_cos: Dict[int, List[float]] = defaultdict(list)
    router_ent: Dict[int, List[float]] = defaultdict(list)
    router_wmax: Dict[int, List[float]] = defaultdict(list)
    max_step = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            step = int(rec.get("step", 0))
            if step > max_step:
                max_step = step
            layer = int(rec.get("layer", -1))
            kind = rec.get("kind")
            if kind == "attn_gate_sig" and "heads" in rec:
                gate_heads[layer].append(np.asarray(rec["heads"], dtype=np.float32))
            elif kind == "ffn_shexp":
                shexp_l2[layer].append(float(rec["l2"]))
                for idx, val in zip(rec.get("top_idx", []), rec.get("top_val", [])):
                    shexp_top_ch[layer][int(idx)] += abs(float(val))
            elif kind == "ffn_moe_out":
                moe_l2[layer].append(float(rec["l2"]))
            elif kind == "l_out":
                lout_l2[layer].append(float(rec["l2"]))
                if step >= 2:
                    lout_cos[layer].append(float(rec["cos_prev"]))
            elif kind == "router_w":
                router_ent[layer].append(float(rec["ent"]))
                router_wmax[layer].append(float(rec["wmax"]))

    summary: Dict[str, Any] = {"max_step": max_step, "layers": {}}
    all_layers = sorted(set(gate_heads) | set(shexp_l2) | set(lout_l2) | set(router_ent))
    for l in all_layers:
        entry: Dict[str, Any] = {}
        if gate_heads[l]:
            arr = np.stack(gate_heads[l], axis=0)  # [T, 32]
            entry["attn_gate_head_mean"] = arr.mean(axis=0).tolist()
            entry["attn_gate_head_std"] = arr.std(axis=0).tolist()
        if shexp_l2[l]:
            entry["shexp_l2_mean"] = float(np.mean(shexp_l2[l]))
            entry["shexp_top_ch"] = [[int(k), round(v, 3)] for k, v in shexp_top_ch[l].most_common(12)]
        if moe_l2[l]:
            entry["moe_l2_mean"] = float(np.mean(moe_l2[l]))
        if lout_l2[l]:
            entry["lout_l2_mean"] = float(np.mean(lout_l2[l]))
        if lout_cos[l]:
            entry["lout_cos_prev_mean"] = float(np.mean(lout_cos[l]))
            # Late-half stagnation metric (second half of generation!)
            half = len(lout_cos[l]) // 2
            entry["lout_cos_prev_late"] = float(np.mean(lout_cos[l][half:]))
        if router_ent[l]:
            entry["router_ent_mean"] = float(np.mean(router_ent[l]))
            entry["router_wmax_mean"] = float(np.mean(router_wmax[l]))
        summary["layers"][str(l)] = entry
    return summary


def cmd_analyze(args: argparse.Namespace) -> int:
    fail_sum = load_diag_trace(Path(args.failure_trace))
    norm_sum = load_diag_trace(Path(args.normal_trace))
    struct = json.loads(Path(args.weight_audit).read_text(encoding="utf-8")) if args.weight_audit else {}

    # 1. Rank contrastive attention heads: highest positive shift (fail - normal) in attn_gate_sig
    head_shifts: List[Dict[str, Any]] = []
    for l_str, f_l in fail_sum["layers"].items():
        n_l = norm_sum["layers"].get(l_str, {})
        if "attn_gate_head_mean" in f_l and "attn_gate_head_mean" in n_l:
            fh = np.asarray(f_l["attn_gate_head_mean"], dtype=np.float32)
            nh = np.asarray(n_l["attn_gate_head_mean"], dtype=np.float32)
            diff = fh - nh
            for h in range(len(diff)):
                head_shifts.append({
                    "layer": int(l_str),
                    "head": int(h),
                    "fail_gate": round(float(fh[h]), 4),
                    "norm_gate": round(float(nh[h]), 4),
                    "delta": round(float(diff[h]), 4),
                })
    head_shifts.sort(key=lambda x: x["delta"], reverse=True)

    # 2. Rank layer stagnation (l_out cos_prev shift) & shared-expert amplification
    layer_shifts: List[Dict[str, Any]] = []
    for l_str, f_l in fail_sum["layers"].items():
        n_l = norm_sum["layers"].get(l_str, {})
        rec: Dict[str, Any] = {"layer": int(l_str)}
        if "lout_cos_prev_late" in f_l and "lout_cos_prev_mean" in n_l:
            rec["cos_fail_late"] = round(f_l["lout_cos_prev_late"], 5)
            rec["cos_norm"] = round(n_l["lout_cos_prev_mean"], 5)
            rec["cos_delta"] = round(f_l["lout_cos_prev_late"] - n_l["lout_cos_prev_mean"], 5)
        if "shexp_l2_mean" in f_l and "shexp_l2_mean" in n_l:
            rec["shexp_ratio"] = round(f_l["shexp_l2_mean"] / max(n_l["shexp_l2_mean"], 1e-6), 4)
        if "moe_l2_mean" in f_l and "shexp_l2_mean" in f_l:
            rec["shexp_to_moe_fail"] = round(f_l["shexp_l2_mean"] / max(f_l["moe_l2_mean"], 1e-6), 4)
        if "router_ent_mean" in f_l and "router_ent_mean" in n_l:
            rec["router_ent_delta"] = round(f_l["router_ent_mean"] - n_l["router_ent_mean"], 4)
            rec["router_wmax_delta"] = round(f_l["router_wmax_mean"] - n_l["router_wmax_mean"], 4)
        layer_shifts.append(rec)

    layer_shifts.sort(key=lambda x: x["layer"])

    # 3. Extract structural shared-expert outlier columns from weight_space_baseline_q4.json
    shexp_outliers: List[Dict[str, Any]] = []
    layers_obj = struct.get("layers")
    if isinstance(layers_obj, dict):
        layer_items = [(int(k), v) for k, v in layers_obj.items()]
    elif isinstance(layers_obj, list):
        layer_items = [(int(e.get("layer", i)), e) for i, e in enumerate(layers_obj)]
    else:
        layer_items = []
    for l_idx, l_entry in layer_items:
        sh = l_entry.get("ffn_down_shexp") or {}
        ratio = float(sh.get("col_norm_max_over_mean", sh.get("col_ratio_max_mean", 0.0)))
        if ratio >= 1.8:
            top_cols = sh.get("top_col_indices") or [int(x[0]) if isinstance(x, list) else int(x) for x in sh.get("top_cols", [])]
            shexp_outliers.append({
                "layer": l_idx,
                "ratio": round(ratio, 3),
                "top_cols": top_cols[:12],
            })
    shexp_outliers.sort(key=lambda x: x["ratio"], reverse=True)

    report = {
        "failure_steps": fail_sum["max_step"],
        "normal_steps": norm_sum["max_step"],
        "top_positive_gate_heads": head_shifts[:24],
        "top_negative_gate_heads": list(reversed(head_shifts[-12:])),
        "layer_shifts": layer_shifts,
        "structural_shexp_outliers": shexp_outliers[:12],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== WSP CONTRASTIVE ANALYSIS ({fail_sum['max_step']} fail steps vs {norm_sum['max_step']} norm steps) ===")
    print("Top-12 over-active attn_gate heads in failure trace:")
    for item in head_shifts[:12]:
        print(f"  L{item['layer']:02d} H{item['head']:02d}: fail={item['fail_gate']:.4f} norm={item['norm_gate']:.4f} delta={item['delta']:+.4f}")
    print("\nTop-8 hidden stagnation layers (l_out late cos_prev delta):")
    by_cos = sorted([x for x in layer_shifts if "cos_delta" in x], key=lambda x: x["cos_delta"], reverse=True)
    for item in by_cos[:8]:
        print(f"  L{item['layer']:02d}: cos_fail_late={item['cos_fail_late']:.4f} cos_norm={item['cos_norm']:.4f} delta={item['cos_delta']:+.4f} shexp_ratio={item.get('shexp_ratio')}")
    print(f"\nSaved report -> {out_path}")
    return 0


def cmd_build_delta(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    b = WSPDeltaBuilder(notes=args.notes or f"mode={args.mode}")

    if args.mode in ("attn_heads", "combined"):
        # Damp top-K over-active attention gate heads (128 rows per head in blk.L.attn_gate.weight)
        heads_by_layer: Dict[int, List[int]] = defaultdict(list)
        selected = [
            h for h in report.get("top_positive_gate_heads", [])
            if h["layer"] >= args.min_layer and h["layer"] <= args.max_layer and h["delta"] >= args.min_head_delta
        ][: args.top_heads]
        for h in selected:
            heads_by_layer[int(h["layer"])].append(int(h["head"]))
        for layer, hlist in sorted(heads_by_layer.items()):
            row_idxs: List[int] = []
            scales: List[float] = []
            for h in sorted(set(hlist)):
                for d in range(128):
                    row_idxs.append(h * 128 + d)
                    scales.append(float(args.head_scale))
            b.scale_rows(f"blk.{layer}.attn_gate.weight", row_idxs, scales)
            print(f"  [attn_heads] blk.{layer}.attn_gate.weight heads={sorted(set(hlist))} scale={args.head_scale}")

    if args.mode in ("shexp_cols", "combined"):
        # MIT Takehi et al. surgical column damping on late-layer shared-expert down_proj outliers
        outliers = report.get("structural_shexp_outliers", [])[: args.top_shexp_layers]
        for entry in outliers:
            layer = int(entry["layer"])
            cols = [int(c) for c in entry.get("top_cols", [])[: args.cols_per_layer]]
            if not cols:
                continue
            b.col_scale(f"blk.{layer}.ffn_down_shexp.weight", cols, [float(args.col_scale)] * len(cols))
            print(f"  [shexp_cols] blk.{layer}.ffn_down_shexp.weight cols={cols} scale={args.col_scale}")

    if args.mode in ("router_decollapse", "combined") and args.gguf:
        # Gently dampen extreme exp_probs_b.bias values on router-collapse / high-maxcos layers
        sys.path.insert(0, "/home/nvidia/llm-workspace/engines/llama.cpp-omni/gguf-py")
        from gguf import GGUFReader  # type: ignore

        reader = GGUFReader(args.gguf)
        tmap = {t.name: t for t in reader.tensors}
        target_layers = [int(x) for x in args.router_layers.split(",") if x.strip()]
        for layer in target_layers:
            tname = f"blk.{layer}.exp_probs_b.bias"
            if tname not in tmap:
                continue
            bias = np.asarray(tmap[tname].data, dtype=np.float32).reshape(-1)
            # Shrink bias magnitude by gamma: delta = -gamma * bias
            delta = (-float(args.router_shrink) * bias).astype(np.float32)
            b.add_f32(tname, delta, alpha=1.0)
            print(f"  [router_decollapse] {tname} shrink={args.router_shrink} (max|delta|={float(np.abs(delta).max()):.5f})")

    out = b.save(args.out)
    print(f"Saved reversible .wspbin ({out.stat().st_size} bytes, {len(b.ops)} ops) -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="MiniCPM5 Weight-Space Programming Diagnostics & Editor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--failure-trace", required=True)
    p_an.add_argument("--normal-trace", required=True)
    p_an.add_argument("--weight-audit", default="")
    p_an.add_argument("--out", required=True)

    p_bd = sub.add_parser("build-delta")
    p_bd.add_argument("--report", required=True)
    p_bd.add_argument("--mode", choices=["attn_heads", "shexp_cols", "router_decollapse", "combined"], required=True)
    p_bd.add_argument("--out", required=True)
    p_bd.add_argument("--notes", default="")
    p_bd.add_argument("--top-heads", type=int, default=12)
    p_bd.add_argument("--min-layer", type=int, default=8)
    p_bd.add_argument("--max-layer", type=int, default=27)
    p_bd.add_argument("--min-head-delta", type=float, default=0.02)
    p_bd.add_argument("--head-scale", type=float, default=0.75)
    p_bd.add_argument("--top-shexp-layers", type=int, default=6)
    p_bd.add_argument("--cols-per-layer", type=int, default=4)
    p_bd.add_argument("--col-scale", type=float, default=0.70)
    p_bd.add_argument("--gguf", default="", help="Base GGUF path (read-only) for router bias de-collapse")
    p_bd.add_argument("--router-layers", default="17,21,25,27")
    p_bd.add_argument("--router-shrink", type=float, default=0.25)

    args = ap.parse_args()
    if args.cmd == "analyze":
        return cmd_analyze(args)
    return cmd_build_delta(args)


if __name__ == "__main__":
    raise SystemExit(main())
