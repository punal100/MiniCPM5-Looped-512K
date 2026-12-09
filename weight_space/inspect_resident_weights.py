#!/usr/bin/env python3
"""
Phase 5 (Weight-Space Programming — inspired by Takehi et al., MIT Nov 2026)
Streaming 8GB-RAM-safe inspector for MiniCPM5-15B-A2.5B resident weights.

Reads ONLY the small resident tensors (< 1 GB total, processed one tensor at a time in < 50 MB RAM)
from pristine read-only GGUF files to surface structural diagnostics:
  - Per-layer router bias (`exp_probs_b.bias`) distribution & outlier experts
  - Per-layer router weight (`ffn_gate_inp.weight`) row norms & pairwise cosine redundancy
  - Per-layer attention/FFN RMSNorm outlier dimensions (`attn_norm`, `ffn_norm`, `output_norm`)
  - Shared-expert `ffn_down_shexp.weight` & Layer-0 `ffn_down.weight` high-norm columns
  - Gated-attention (`attn_gate.weight`) per-head (32 heads x 128 dim) statistics

Zero mutation of base weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Path to pristine MiniCPM5-15B-A2.5B GGUF/LCO")
    ap.add_argument("--llama-root", default="/home/nvidia/llm-workspace/engines/llama.cpp-omni")
    ap.add_argument("--out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.llama_root) / "gguf-py"))
    from gguf import GGMLQuantizationType, GGUFReader, dequantize

    def dequant_safe(tensor) -> np.ndarray:
        raw = np.ascontiguousarray(tensor.data)
        try:
            return dequantize(raw, tensor.tensor_type).astype(np.float32)
        except ValueError:
            # Numpy 1.21 view() bug on non-contiguous slice in Q6_K.dequantize_blocks:
            # decode Q6_K blocks directly in contiguous C-order
            if tensor.tensor_type == GGMLQuantizationType.Q6_K:
                # Q6_K block = 210 bytes -> 256 floats: ql[128], qh[64], scales[16] int8, d[2] fp16
                rows = raw.shape[0]
                blocks = raw.reshape(rows, -1, 210)
                ql = blocks[..., :128]
                qh = blocks[..., 128:192]
                sc = blocks[..., 192:208].view(np.int8).astype(np.float32)
                d = np.ascontiguousarray(blocks[..., 208:210]).view(np.float16).astype(np.float32)
                n_b = blocks.shape[1]
                # Vectorized Q6_K decode
                ql = ql.reshape(rows, n_b, 2, 64)
                qh = qh.reshape(rows, n_b, 2, 32)
                sc = sc.reshape(rows, n_b, 2, 8)
                q1 = (ql[..., :32] & 0xF) | (((qh >> 0) & 3) << 4)
                q2 = (ql[..., 32:] & 0xF) | (((qh >> 2) & 3) << 4)
                q3 = (ql[..., :32] >> 4)  | (((qh >> 4) & 3) << 4)
                q4 = (ql[..., 32:] >> 4)  | (((qh >> 6) & 3) << 4)
                qs = np.concatenate([q1, q2, q3, q4], axis=-1).astype(np.int16) - 32
                qs = qs.reshape(rows, n_b, 2, 8, 16)
                out = qs * sc[..., None] * d[..., None, None]
                return out.reshape(rows, n_b * 256).astype(np.float32)
            if tensor.tensor_type == GGMLQuantizationType.Q4_K:
                # Q4_K block = 144 bytes -> 256 floats: d(2), dmin(2), scales(12), qs(128)
                rows = raw.shape[0]
                blocks = raw.reshape(rows, -1, 144)
                n_b = blocks.shape[1]
                d = np.ascontiguousarray(blocks[..., 0:2]).view(np.float16).astype(np.float32)
                dmin = np.ascontiguousarray(blocks[..., 2:4]).view(np.float16).astype(np.float32)
                sc_b = blocks[..., 4:16]
                qs = blocks[..., 16:144]
                sc = np.zeros((rows, n_b, 8), dtype=np.float32)
                mn = np.zeros((rows, n_b, 8), dtype=np.float32)
                sc[..., :4] = sc_b[..., :4] & 63
                mn[..., :4] = sc_b[..., 4:8] & 63
                sc[..., 4:] = (sc_b[..., 8:12] & 0xF) | ((sc_b[..., :4] >> 6) << 4)
                mn[..., 4:] = (sc_b[..., 8:12] >> 4) | ((sc_b[..., 4:8] >> 6) << 4)
                sc = sc * d
                mn = mn * dmin
                qs = qs.reshape(rows, n_b, 4, 32)
                lo = (qs & 0xF).astype(np.float32)
                hi = (qs >> 4).astype(np.float32)
                out = np.empty((rows, n_b, 8, 32), dtype=np.float32)
                out[..., 0::2, :] = lo * sc[..., 0::2, None] - mn[..., 0::2, None]
                out[..., 1::2, :] = hi * sc[..., 1::2, None] - mn[..., 1::2, None]
                return out.reshape(rows, n_b * 256)
            raise

    r = GGUFReader(args.gguf)
    tmap = {t.name: t for t in r.tensors}

    report = {
        "gguf": args.gguf,
        "layers": {},
        "global_outliers": {},
    }

    # Output norm analysis
    if "output_norm.weight" in tmap:
        w = np.asarray(tmap["output_norm.weight"].data, dtype=np.float32)
        top_idx = np.argsort(np.abs(w))[-10:][::-1]
        report["global_outliers"]["output_norm"] = {
            "mean": float(w.mean()),
            "std": float(w.std()),
            "max": float(w.max()),
            "min": float(w.min()),
            "top_dims": [(int(i), round(float(w[i]), 4)) for i in top_idx],
        }

    for il in range(28):
        lrep = {}
        for nm in ("attn_norm.weight", "ffn_norm.weight"):
            key = f"blk.{il}.{nm}"
            if key in tmap:
                w = np.asarray(tmap[key].data, dtype=np.float32)
                lrep[nm] = {
                    "mean": round(float(w.mean()), 4),
                    "std": round(float(w.std()), 4),
                    "max": round(float(w.max()), 4),
                    "min": round(float(w.min()), 4),
                }

        bkey = f"blk.{il}.exp_probs_b.bias"
        if bkey in tmap:
            b = np.asarray(tmap[bkey].data, dtype=np.float32)
            top_hi = np.argsort(b)[-5:][::-1]
            top_lo = np.argsort(b)[:5]
            lrep["exp_probs_b"] = {
                "mean": round(float(b.mean()), 5),
                "std": round(float(b.std()), 5),
                "max": round(float(b.max()), 5),
                "min": round(float(b.min()), 5),
                "top_pos": [(int(i), round(float(b[i]), 5)) for i in top_hi],
                "top_neg": [(int(i), round(float(b[i]), 5)) for i in top_lo],
            }

        rkey = f"blk.{il}.ffn_gate_inp.weight"
        if rkey in tmap:
            t = tmap[rkey]
            # Shape in gguf is [2048, 160] -> numpy shape (160, 2048)
            W = np.asarray(t.data, dtype=np.float32)
            norms = np.linalg.norm(W, axis=1)
            Wn = W / (norms[:, None] + 1e-8)
            gram = Wn @ Wn.T
            np.fill_diagonal(gram, 0.0)
            lrep["router"] = {
                "shape": list(W.shape),
                "norm_mean": round(float(norms.mean()), 4),
                "norm_std": round(float(norms.std()), 4),
                "max_pair_cos": round(float(gram.max()), 4),
                "min_pair_cos": round(float(gram.min()), 4),
            }

        # Shared expert down_proj column norms (analog of Takehi et al. down_proj analysis)
        dkey = f"blk.{il}.ffn_down_shexp.weight" if il > 0 else "blk.0.ffn_down.weight"
        if dkey in tmap:
            t = tmap[dkey]
            W = dequant_safe(t)
            # In GGUF row-major: W has shape (out_dim=2048, in_dim=512 or 8192)
            col_norms = np.linalg.norm(W, axis=0)
            row_norms = np.linalg.norm(W, axis=1)
            top_cols = np.argsort(col_norms)[-8:][::-1]
            top_rows = np.argsort(row_norms)[-8:][::-1]
            lrep["down_proj"] = {
                "tensor": dkey,
                "dtype": t.tensor_type.name,
                "shape": list(W.shape),
                "col_norm_mean": round(float(col_norms.mean()), 4),
                "col_norm_max": round(float(col_norms.max()), 4),
                "col_norm_ratio_max_mean": round(float(col_norms.max() / (col_norms.mean() + 1e-8)), 3),
                "top_cols": [(int(i), round(float(col_norms[i]), 4)) for i in top_cols],
                "top_out_dims": [(int(i), round(float(row_norms[i]), 4)) for i in top_rows],
            }

        # Gated attention per-head norms (32 heads x 128 head_dim = 4096 rows)
        gkey = f"blk.{il}.attn_gate.weight"
        if gkey in tmap:
            t = tmap[gkey]
            W = dequant_safe(t)
            # Shape (4096, 2048) -> reshape (32, 128, 2048)
            if W.shape[0] == 4096:
                Wh = W.reshape(32, 128, -1)
                hnorms = np.linalg.norm(Wh.reshape(32, -1), axis=1)
                top_h = np.argsort(hnorms)[-5:][::-1]
                bot_h = np.argsort(hnorms)[:5]
                lrep["attn_gate_heads"] = {
                    "mean": round(float(hnorms.mean()), 4),
                    "std": round(float(hnorms.std()), 4),
                    "top_heads": [(int(i), round(float(hnorms[i]), 4)) for i in top_h],
                    "bot_heads": [(int(i), round(float(hnorms[i]), 4)) for i in bot_h],
                }

        report["layers"][str(il)] = lrep

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved weight report -> {out_p}")

    # Compact console summary
    print("=== Shared-Expert down_proj Outlier Ratios (max/mean col norm) ===")
    for il in range(28):
        dp = report["layers"][str(il)].get("down_proj")
        rb = report["layers"][str(il)].get("exp_probs_b")
        rt = report["layers"][str(il)].get("router")
        if dp:
            r_str = f"bias_std={rb['std']:.4f} router_maxcos={rt['max_pair_cos']:.3f}" if (rb and rt) else "dense"
            print(f"  L{il:02d} ({dp['dtype']:4s}): col_max/mean={dp['col_norm_ratio_max_mean']:5.2f} "
                  f"top_col={dp['top_cols'][0]} | {r_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
