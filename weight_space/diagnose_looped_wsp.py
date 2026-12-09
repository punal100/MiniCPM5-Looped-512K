#!/usr/bin/env python3
"""
Phase 8B / 8C: Looped-Specific Activation Diagnostics & Lossless F16/FP32 WSP Editor
for Mandatory-Looped OpenBMB MiniCPM5-15B-A2.5B on Jetson Orin Nano Super.

Compares live `LLAMA_WSP_DIAG` traces captured directly under `q4_looped` (+ F16 overlay)
on failing unclosed-<think> tasks (e.g. code_03/04/07/08, hallu_09) vs passing coding tasks
(e.g. code_01/02/05/06/10), then synthesizes 100% lossless `.wspbin` edits targeting ONLY:
  - F16-promoted resident tensors (blk.L.ffn_down_shexp.weight, blk.L.attn_gate.weight)
    where block size = 1 (zero super-block quantization noise!), and/or
  - Native F32 resident tensors (blk.L.ffn_norm.weight, blk.L.attn_norm.weight,
    output_norm.weight, blk.L.exp_probs_b.bias).

Base GGUFs on disk are NEVER mutated.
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
from build_f16_overlay import extract_gguf_tensor_f16, parse_gguf_tensors


def parse_trace(path: Path) -> Dict[str, Any]:
    gate_heads: Dict[int, List[np.ndarray]] = defaultdict(list)
    shexp_l2: Dict[int, List[float]] = defaultdict(list)
    shexp_ch_energy: Dict[int, Counter] = defaultdict(Counter)
    shexp_ch_signed: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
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
                    ci = int(idx)
                    fv = float(val)
                    shexp_ch_energy[layer][ci] += abs(fv)
                    shexp_ch_signed[layer][ci] += fv
            elif kind == "ffn_moe_out":
                moe_l2[layer].append(float(rec["l2"]))
            elif kind == "l_out":
                lout_l2[layer].append(float(rec["l2"]))
                if step >= 2:
                    lout_cos[layer].append(float(rec["cos_prev"]))
            elif kind == "router_w":
                router_ent[layer].append(float(rec["ent"]))
                router_wmax[layer].append(float(rec["wmax"]))

    return {
        "name": path.stem,
        "max_step": max_step,
        "gate_heads": gate_heads,
        "shexp_l2": shexp_l2,
        "shexp_ch_energy": shexp_ch_energy,
        "shexp_ch_signed": shexp_ch_signed,
        "moe_l2": moe_l2,
        "lout_l2": lout_l2,
        "lout_cos": lout_cos,
        "router_ent": router_ent,
        "router_wmax": router_wmax,
    }


def aggregate_group(traces: List[Dict[str, Any]]) -> Dict[str, Any]:
    out_layers: Dict[int, Dict[str, Any]] = {}
    all_layers = sorted({l for tr in traces for l in tr["lout_l2"].keys()})
    for l in all_layers:
        g_all = [arr for tr in traces for arr in tr["gate_heads"].get(l, [])]
        g_late = []
        for tr in traces:
            seq = tr["gate_heads"].get(l, [])
            if seq:
                g_late.extend(seq[len(seq) // 2:])

        s_l2 = [v for tr in traces for v in tr["shexp_l2"].get(l, [])]
        m_l2 = [v for tr in traces for v in tr["moe_l2"].get(l, [])]
        lo_l2 = [v for tr in traces for v in tr["lout_l2"].get(l, [])]
        lo_cos_all = [v for tr in traces for v in tr["lout_cos"].get(l, [])]
        lo_cos_late = []
        for tr in traces:
            seq = tr["lout_cos"].get(l, [])
            if seq:
                lo_cos_late.extend(seq[len(seq) // 2:])
        r_ent = [v for tr in traces for v in tr["router_ent"].get(l, [])]
        r_wmax = [v for tr in traces for v in tr["router_wmax"].get(l, [])]

        # Per-step normalized channel energy (so long failing traces don't just scale with step count!)
        ch_rate: Dict[int, float] = defaultdict(float)
        ch_sign: Dict[int, float] = defaultdict(float)
        n_shexp_steps = max(len(s_l2), 1)
        for tr in traces:
            for ci, e in tr["shexp_ch_energy"].get(l, {}).items():
                ch_rate[ci] += e / n_shexp_steps
            for ci, sv in tr["shexp_ch_signed"].get(l, {}).items():
                ch_sign[ci] += sv / n_shexp_steps

        entry: Dict[str, Any] = {
            "n_steps": len(lo_l2),
            "shexp_l2_mean": float(np.mean(s_l2)) if s_l2 else 0.0,
            "moe_l2_mean": float(np.mean(m_l2)) if m_l2 else 0.0,
            "shexp_to_moe": float(np.mean(s_l2) / max(np.mean(m_l2), 1e-6)) if (s_l2 and m_l2) else 0.0,
            "lout_l2_mean": float(np.mean(lo_l2)) if lo_l2 else 0.0,
            "lout_cos_mean": float(np.mean(lo_cos_all)) if lo_cos_all else 0.0,
            "lout_cos_late": float(np.mean(lo_cos_late)) if lo_cos_late else 0.0,
            "router_ent_mean": float(np.mean(r_ent)) if r_ent else 0.0,
            "router_wmax_mean": float(np.mean(r_wmax)) if r_wmax else 0.0,
            "shexp_ch_rate": {str(k): round(v, 5) for k, v in sorted(ch_rate.items(), key=lambda x: -x[1])[:24]},
            "shexp_ch_sign": {str(k): round(ch_sign[k], 5) for k, _ in sorted(ch_rate.items(), key=lambda x: -x[1])[:24]},
        }
        if g_all:
            arr = np.stack(g_all, axis=0)
            entry["attn_gate_mean"] = arr.mean(axis=0).tolist()
        if g_late:
            arr_l = np.stack(g_late, axis=0)
            entry["attn_gate_late"] = arr_l.mean(axis=0).tolist()
        out_layers[l] = entry
    return {
        "n_traces": len(traces),
        "trace_names": [t["name"] for t in traces],
        "total_steps": sum(t["max_step"] for t in traces),
        "layers": out_layers,
    }


def load_f16_overlay_tensors(ovl_path: Path) -> Dict[str, np.ndarray]:
    """Load tensors from .f16ovl into float32 numpy arrays [ne1, ne0]."""
    import struct

    with open(ovl_path, "rb") as f:
        magic = f.read(8)
        assert magic == b"MCPMF16O", f"Bad magic in {ovl_path}"
        ver, meta_len = struct.unpack("<II", f.read(8))
        assert ver == 1
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        pad = (64 - ((16 + meta_len) % 64)) % 64
        if pad:
            f.seek(pad, 1)
        payload = f.read()

    out: Dict[str, np.ndarray] = {}
    for entry in meta["tensors"]:
        name = entry["name"]
        ne = entry["ne"]  # [ne0, ne1]
        poff = entry["payload_offset"]
        pbytes = entry["payload_nbytes"]
        arr = np.frombuffer(payload[poff:poff + pbytes], dtype=np.float16).astype(np.float32)
        out[name] = arr.reshape(ne[1], ne[0])
    return out


def cmd_analyze(args: argparse.Namespace) -> int:
    fail_paths = [Path(p.strip()) for p in args.fail_traces.split(",") if p.strip()]
    pass_paths = [Path(p.strip()) for p in args.pass_traces.split(",") if p.strip()]
    fail_agg = aggregate_group([parse_trace(p) for p in fail_paths])
    pass_agg = aggregate_group([parse_trace(p) for p in pass_paths])

    ovl_tensors = load_f16_overlay_tensors(Path(args.f16_overlay)) if args.f16_overlay else {}

    # 1. Contrastive attention gate heads (fail_late - pass_mean AND fail_mean - pass_mean)
    head_shifts = []
    for l, fl in fail_agg["layers"].items():
        pl = pass_agg["layers"].get(l)
        if not pl or "attn_gate_late" not in fl or "attn_gate_mean" not in pl:
            continue
        f_late = np.asarray(fl["attn_gate_late"], dtype=np.float32)
        f_mean = np.asarray(fl["attn_gate_mean"], dtype=np.float32)
        p_mean = np.asarray(pl["attn_gate_mean"], dtype=np.float32)
        for h in range(len(f_late)):
            head_shifts.append({
                "layer": int(l),
                "head": int(h),
                "fail_late": round(float(f_late[h]), 4),
                "fail_mean": round(float(f_mean[h]), 4),
                "pass_mean": round(float(p_mean[h]), 4),
                "delta_late": round(float(f_late[h] - p_mean[h]), 4),
                "delta_mean": round(float(f_mean[h] - p_mean[h]), 4),
            })
    head_shifts.sort(key=lambda x: x["delta_late"], reverse=True)

    # 2. Layer-wise looped stagnation + shared-expert over-amplification + F16 weight column structure
    layer_rows = []
    for l, fl in sorted(fail_agg["layers"].items()):
        pl = pass_agg["layers"].get(l, {})
        # Excess output channel energy in ffn_shexp (fail - pass)
        f_ch = fl.get("shexp_ch_rate", {})
        p_ch = pl.get("shexp_ch_rate", {})
        f_sgn = fl.get("shexp_ch_sign", {})
        ch_excess = []
        for k_str, fv in f_ch.items():
            pv = float(p_ch.get(k_str, 0.0))
            ch_excess.append({
                "ch": int(k_str),
                "fail_rate": round(fv, 4),
                "pass_rate": round(pv, 4),
                "excess": round(fv - pv, 4),
                "signed": round(float(f_sgn.get(k_str, 0.0)), 4),
            })
        ch_excess.sort(key=lambda x: x["excess"], reverse=True)

        row: Dict[str, Any] = {
            "layer": int(l),
            "cos_fail_late": round(fl["lout_cos_late"], 5),
            "cos_pass_mean": round(pl.get("lout_cos_mean", 0.0), 5),
            "cos_delta": round(fl["lout_cos_late"] - pl.get("lout_cos_mean", 0.0), 5),
            "shexp_l2_fail": round(fl["shexp_l2_mean"], 4),
            "shexp_l2_pass": round(pl.get("shexp_l2_mean", 0.0), 4),
            "shexp_ratio": round(fl["shexp_l2_mean"] / max(pl.get("shexp_l2_mean", 1e-6), 1e-6), 4),
            "shexp_to_moe_fail": round(fl["shexp_to_moe"], 4),
            "router_ent_delta": round(fl["router_ent_mean"] - pl.get("router_ent_mean", 0.0), 4),
            "top_excess_out_ch": ch_excess[:8],
        }

        # Project excess output channels onto F16 ffn_down_shexp.weight columns [2048, 512]
        tname = f"blk.{l}.ffn_down_shexp.weight"
        if tname in ovl_tensors:
            W = ovl_tensors[tname]  # [2048, 512]
            col_norms = np.linalg.norm(W, axis=0)
            top_struct_cols = np.argsort(-col_norms)[:12].tolist()
            row["f16_col_max_over_mean"] = round(float(col_norms.max() / (col_norms.mean() + 1e-9)), 3)
            row["f16_top_norm_cols"] = [int(c) for c in top_struct_cols]

            # Build failure-excess output direction u in R^2048 and rank input columns by |u^T W|
            u = np.zeros(W.shape[0], dtype=np.float32)
            for item in ch_excess[:8]:
                if item["excess"] > 0 and item["ch"] < W.shape[0]:
                    u[item["ch"]] = item["signed"] if abs(item["signed"]) > 1e-6 else item["excess"]
            if np.linalg.norm(u) > 1e-6:
                u_unit = u / np.linalg.norm(u)
                col_scores = np.abs(u_unit @ W)  # [512]
                top_diag_cols = np.argsort(-col_scores)[:12].tolist()
                row["f16_top_diag_cols"] = [int(c) for c in top_diag_cols]
                row["f16_top_diag_scores"] = [round(float(col_scores[c]), 4) for c in top_diag_cols]

        layer_rows.append(row)

    report = {
        "fail_group": {k: fail_agg[k] for k in ("n_traces", "trace_names", "total_steps")},
        "pass_group": {k: pass_agg[k] for k in ("n_traces", "trace_names", "total_steps")},
        "top_overactive_heads": head_shifts[:32],
        "top_underactive_heads": list(reversed(head_shifts[-16:])),
        "layers": layer_rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== LOOPED WSP DIAGNOSTICS ({fail_agg['n_traces']} fail / {fail_agg['total_steps']} steps vs {pass_agg['n_traces']} pass / {pass_agg['total_steps']} steps) ===")
    print("Top-12 over-active attn_gate heads (fail_late - pass_mean):")
    for h in head_shifts[:12]:
        print(f"  L{h['layer']:02d} H{h['head']:02d}: fail_late={h['fail_late']:.4f} pass={h['pass_mean']:.4f} delta={h['delta_late']:+.4f}")
    print("\nTop-10 hidden stagnation & shexp amplification layers (L12..27):")
    late = [r for r in layer_rows if r["layer"] >= 12]
    for r in sorted(late, key=lambda x: x["cos_delta"], reverse=True)[:10]:
        print(
            f"  L{r['layer']:02d}: cos_fail_late={r['cos_fail_late']:.4f} pass={r['cos_pass_mean']:.4f} "
            f"delta={r['cos_delta']:+.4f} | shexp_ratio={r['shexp_ratio']:.3f} "
            f"col_max/mean={r.get('f16_col_max_over_mean')} diag_cols={r.get('f16_top_diag_cols', [])[:5]}"
        )
    print(f"\nSaved -> {out}")
    return 0


def cmd_build_candidates(args: argparse.Namespace) -> int:
    """Build a focused sweep of 100% lossless F16 / FP32-norm .wspbin candidates."""
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    ovl_tensors = load_f16_overlay_tensors(Path(args.f16_overlay))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    layers_by_id = {int(r["layer"]): r for r in report["layers"]}
    promoted_shexp = sorted(
        int(k.split(".")[1]) for k in ovl_tensors.keys() if k.endswith(".ffn_down_shexp.weight")
    )
    promoted_gates = sorted(
        int(k.split(".")[1]) for k in ovl_tensors.keys() if k.endswith(".attn_gate.weight")
    )

    # Identify top coda layers (L20..27) ranked by combined stagnation + shexp ratio
    coda_layers = [l for l in promoted_shexp if 20 <= l <= 27]
    coda_ranked = sorted(
        coda_layers,
        key=lambda l: (layers_by_id.get(l, {}).get("cos_delta", 0.0) + 0.25 * (layers_by_id.get(l, {}).get("shexp_ratio", 1.0) - 1.0)),
        reverse=True,
    )
    top_coda = coda_ranked[:6]

    manifest: List[Dict[str, Any]] = []

    def add_cand(name: str, builder: WSPDeltaBuilder, desc: str) -> None:
        p = builder.save(out_dir / f"{name}.wspbin")
        manifest.append({"name": name, "path": str(p), "n_ops": len(builder.ops), "bytes": p.stat().st_size, "desc": desc})
        print(f"  [cand] {name}: {len(builder.ops)} ops ({p.stat().st_size} B) — {desc}")

    # Candidate 1 & 2: Gentle lossless F16 col_scale on looped-diagnosed failure-excess columns (L20..27)
    for tag, scale, k_cols in [("f16_diagcols_88", 0.88, 6), ("f16_diagcols_78", 0.78, 8), ("f16_diagcols_70", 0.70, 10)]:
        b = WSPDeltaBuilder(notes=f"Stage8C lossless F16 diag-col scale={scale} top{k_cols} cols on {top_coda}")
        for l in top_coda:
            r = layers_by_id.get(l, {})
            cols = r.get("f16_top_diag_cols") or r.get("f16_top_norm_cols") or []
            cols = [int(c) for c in cols[:k_cols]]
            if cols:
                b.col_scale(f"blk.{l}.ffn_down_shexp.weight", cols, [scale] * len(cols))
        add_cand(tag, b, f"F16 diag cols top-{k_cols} x {scale} on L{top_coda}")

    # Candidate 4: Pure structural outlier F16 col_scale (0.80, top-8 max-norm cols across L20..27)
    b_struct = WSPDeltaBuilder(notes="Stage8C lossless F16 structural top-8 outlier cols x 0.80 on L20..27")
    for l in coda_layers:
        r = layers_by_id.get(l, {})
        cols = [int(c) for c in r.get("f16_top_norm_cols", [])[:8]]
        if cols:
            b_struct.col_scale(f"blk.{l}.ffn_down_shexp.weight", cols, [0.80] * len(cols))
    add_cand("f16_structcols_80", b_struct, "F16 structural top-8 cols x 0.80 on L20..27")

    # Candidate 5 & 6: Surgical rank1_sub along failure-excess output direction on F16 ffn_down_shexp (L20..27)
    for tag, alpha in [("f16_rank1_015", 0.15), ("f16_rank1_030", 0.30)]:
        b_r1 = WSPDeltaBuilder(notes=f"Stage8C lossless F16 rank1_sub alpha={alpha} on {top_coda}")
        for l in top_coda:
            tname = f"blk.{l}.ffn_down_shexp.weight"
            W = ovl_tensors[tname]  # [2048, 512]
            r = layers_by_id.get(l, {})
            u = np.zeros(W.shape[0], dtype=np.float32)
            for item in r.get("top_excess_out_ch", [])[:8]:
                if item["excess"] > 0 and item["ch"] < W.shape[0]:
                    u[item["ch"]] = item["signed"] if abs(item["signed"]) > 1e-6 else item["excess"]
            un = float(np.linalg.norm(u))
            if un < 1e-6:
                continue
            u = u / un
            v = (u @ W).astype(np.float32)  # projection of W onto u -> W - alpha * u (u^T W) damps u-component by (1-alpha)
            b_r1.rank1_sub(tname, u, v, alpha=alpha)
        add_cand(tag, b_r1, f"F16 rank1_sub alpha={alpha} along failure-excess out direction on L{top_coda}")

    # Candidate 7 (if attn_gate is promoted in F16): scale_rows on top over-active attn_gate heads
    if promoted_gates:
        for tag, hscale, topk in [("f16_attngate_85", 0.85, 8), ("f16_attngate_75", 0.75, 12)]:
            b_ag = WSPDeltaBuilder(notes=f"Stage8C lossless F16 attn_gate heads top-{topk} x {hscale}")
            by_l: Dict[int, List[int]] = defaultdict(list)
            sel = [
                h for h in report.get("top_overactive_heads", [])
                if h["layer"] in promoted_gates and h["delta_late"] > 0.01
            ][:topk]
            for h in sel:
                by_l[int(h["layer"])].append(int(h["head"]))
            for l, hlist in sorted(by_l.items()):
                ridx, sc = [], []
                for h in sorted(set(hlist)):
                    for d in range(128):
                        ridx.append(h * 128 + d)
                        sc.append(hscale)
                b_ag.scale_rows(f"blk.{l}.attn_gate.weight", ridx, sc)
            if b_ag.ops:
                add_cand(tag, b_ag, f"F16 attn_gate top-{topk} overactive heads x {hscale}")

    # Candidate 8: Native FP32 ffn_norm gentle channel damping on top failure-excess channels in L20..27 (zero quantization!)
    if args.src_gguf:
        doff, tmap = parse_gguf_tensors(Path(args.src_gguf))
        b_norm = WSPDeltaBuilder(notes="Stage8C native FP32 ffn_norm gentle damping (-4%) on failure-excess channels L20..27")
        with open(args.src_gguf, "rb") as f:
            for l in top_coda[:4]:
                tname = f"blk.{l}.ffn_norm.weight"
                if tname not in tmap:
                    continue
                dims, tt, rel_off = tmap[tname]
                if tt != 0:
                    continue
                f.seek(doff + rel_off)
                w = np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy()
                delta = np.zeros_like(w)
                for item in layers_by_id.get(l, {}).get("top_excess_out_ch", [])[:8]:
                    ci = int(item["ch"])
                    if item["excess"] > 0 and 0 <= ci < w.size:
                        delta[ci] = -0.04 * w[ci]
                if np.any(delta != 0):
                    b_norm.add_f32(tname, delta, alpha=1.0)
        if b_norm.ops:
            add_cand("fp32_ffnnorm_04", b_norm, f"Native FP32 ffn_norm -4% on top excess channels L{top_coda[:4]}")

        # Candidate 9: Combined lossless F16 diag_cols(0.85) + F16 rank1_sub(0.15)
        b_comb = WSPDeltaBuilder(notes=f"Stage8C combined F16 diag_cols(0.85) + rank1_sub(0.12) on {top_coda}")
        for l in top_coda:
            tname = f"blk.{l}.ffn_down_shexp.weight"
            r = layers_by_id.get(l, {})
            cols = [int(c) for c in (r.get("f16_top_diag_cols") or [])[:6]]
            if cols:
                b_comb.col_scale(tname, cols, [0.85] * len(cols))
            W = ovl_tensors[tname]
            u = np.zeros(W.shape[0], dtype=np.float32)
            for item in r.get("top_excess_out_ch", [])[:6]:
                if item["excess"] > 0 and item["ch"] < W.shape[0]:
                    u[item["ch"]] = item["signed"] if abs(item["signed"]) > 1e-6 else item["excess"]
            un = float(np.linalg.norm(u))
            if un > 1e-6:
                u = u / un
                b_comb.rank1_sub(tname, u, (u @ W).astype(np.float32), alpha=0.12)
        add_cand("f16_comb_cols85_r112", b_comb, f"Combined F16 diag_cols(0.85)+rank1_sub(0.12) on L{top_coda}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(manifest)} lossless WSP candidates -> {out_dir / 'manifest.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 8B/8C Looped WSP Diagnostics & Lossless F16/FP32 Candidate Builder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--fail-traces", required=True, help="Comma-separated failing task LLAMA_WSP_DIAG JSONL paths")
    p_an.add_argument("--pass-traces", required=True, help="Comma-separated passing task LLAMA_WSP_DIAG JSONL paths")
    p_an.add_argument("--f16-overlay", default="", help="Active .f16ovl file for weight column projection")
    p_an.add_argument("--out", required=True)

    p_bc = sub.add_parser("build-candidates")
    p_bc.add_argument("--report", required=True)
    p_bc.add_argument("--f16-overlay", required=True)
    p_bc.add_argument("--src-gguf", default="", help="Base Q4 GGUF (read-only) for native FP32 norm weights")
    p_bc.add_argument("--out-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "analyze":
        return cmd_analyze(args)
    return cmd_build_candidates(args)


if __name__ == "__main__":
    raise SystemExit(main())
