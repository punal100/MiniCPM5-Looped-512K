#!/usr/bin/env python3
"""
Reversible standalone Weight-Space Programming delta format (.wspbin) for MiniCPM5-15B-A2.5B.

Inspired by MIT's Weight-Space Programming (Takehi et al., Nov 2026 — surgical edits to a tiny
fraction of columns/directions in down_proj, gated attention, and MoE routers to cure Repeat
Curse and hallucinations without gradient retraining).

Hard Safety Invariant:
  - Pristine downloaded GGUFs are NEVER mutated.
  - Every weight edit is stored as a tiny standalone `.wspbin` file loaded in-memory at
    engine startup (`LLAMA_WSP_DELTA=<path.wspbin>`), so applying or reverting any surgical
    edit takes 0 disk copies and 0 seconds.

Supported operation types inside a `.wspbin` file:
  1. `add_f32`       — Direct elementwise addition onto F32 tensors
                       (e.g., `blk.L.exp_probs_b.bias`, `blk.L.ffn_gate_inp.weight`, `blk.L.attn_norm.weight`, `blk.L.ffn_norm.weight`).
  2. `scale_rows`    — Row-wise multiplicative scaling `[ne1]` on ANY tensor (F32, Q4_K, Q6_K, Q8_0)
                       by dequantizing only targeted rows/blocks, scaling, and requantizing in-memory.
                       Ideal for suppressing specific gated-attention heads (`blk.L.attn_gate.weight`
                       or `blk.L.attn_output.weight`) or specific shared-expert channels!
  3. `rank1_sub`     — Surgical outer-product / direction ablation `W <- W - alpha * (u @ v^T)` on
                       targeted columns/rows of `blk.L.ffn_down_shexp.weight` or `blk.L.attn_output.weight`
                       (direct analog of MIT Takehi et al.'s 64-column `down_proj` repeat-curse edit!).
  4. `col_scale`     — Column-wise multiplicative damping `[ne0]` on targeted input channels of
                       `blk.L.ffn_down_shexp.weight` (zeroing or damping specific loop-inducing hidden neurons!).

File layout (.wspbin):
  - 8 bytes: magic b"MCPMWSPD"
  - uint32:  version (= 1)
  - uint32:  meta_json_len
  - bytes:   UTF-8 JSON metadata with `notes` and `ops`:
             [{ "op": str, "tensor": str, "alpha": float, "indices": [...], "payload_offset": int, "payload_nbytes": int, "shape": [...] }]
  - padding to 64-byte boundary
  - raw float32 payloads
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

MAGIC = b"MCPMWSPD"
VERSION = 1


class WSPDeltaBuilder:
    def __init__(self, notes: str = ""):
        self.notes = notes
        self.ops: List[Dict[str, Any]] = []
        self.blobs: List[bytes] = []
        self._offset = 0

    def _push_f32(self, arr: np.ndarray) -> tuple[int, int, list[int]]:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        off = self._offset
        self._offset += len(raw)
        self.blobs.append(raw)
        return off, len(raw), list(a.shape)

    def add_f32(self, tensor: str, delta: np.ndarray, alpha: float = 1.0) -> "WSPDeltaBuilder":
        off, nb, shape = self._push_f32(delta)
        self.ops.append({
            "op": "add_f32",
            "tensor": tensor,
            "alpha": float(alpha),
            "payload_offset": off,
            "payload_nbytes": nb,
            "shape": shape,
        })
        return self

    def scale_rows(self, tensor: str, row_indices: List[int], scales: List[float]) -> "WSPDeltaBuilder":
        assert len(row_indices) == len(scales)
        off, nb, shape = self._push_f32(np.asarray(scales, dtype=np.float32))
        self.ops.append({
            "op": "scale_rows",
            "tensor": tensor,
            "indices": [int(i) for i in row_indices],
            "payload_offset": off,
            "payload_nbytes": nb,
            "shape": shape,
        })
        return self

    def col_scale(self, tensor: str, col_indices: List[int], scales: List[float]) -> "WSPDeltaBuilder":
        assert len(col_indices) == len(scales)
        off, nb, shape = self._push_f32(np.asarray(scales, dtype=np.float32))
        self.ops.append({
            "op": "col_scale",
            "tensor": tensor,
            "indices": [int(i) for i in col_indices],
            "payload_offset": off,
            "payload_nbytes": nb,
            "shape": shape,
        })
        return self

    def rank1_sub(self, tensor: str, u_out: np.ndarray, v_in: np.ndarray, alpha: float = 1.0, col_indices: List[int] | None = None) -> "WSPDeltaBuilder":
        """Subtract alpha * outer(u_out, v_in) from tensor (optionally restricted to col_indices)."""
        u = np.ascontiguousarray(u_out, dtype=np.float32).reshape(-1)
        v = np.ascontiguousarray(v_in, dtype=np.float32).reshape(-1)
        packed = np.concatenate([u, v])
        off, nb, _ = self._push_f32(packed)
        self.ops.append({
            "op": "rank1_sub",
            "tensor": tensor,
            "alpha": float(alpha),
            "u_len": int(u.size),
            "v_len": int(v.size),
            "indices": [int(i) for i in col_indices] if col_indices is not None else [],
            "payload_offset": off,
            "payload_nbytes": nb,
            "shape": [int(u.size), int(v.size)],
        })
        return self

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"notes": self.notes, "ops": self.ops}
        meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        prefix_len = 16 + len(meta_bytes)
        pad = (64 - (prefix_len % 64)) % 64
        with open(path, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<II", VERSION, len(meta_bytes)))
            f.write(meta_bytes)
            if pad:
                f.write(b"\x00" * pad)
            for b in self.blobs:
                f.write(b)
        return path


def load_wsp_delta(path: str | Path) -> tuple[Dict[str, Any], bytes]:
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"Invalid WSP delta magic in {path}")
        ver, meta_len = struct.unpack("<II", f.read(8))
        if ver != VERSION:
            raise ValueError(f"Unsupported WSP delta version {ver}")
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        pad = (64 - ((16 + meta_len) % 64)) % 64
        if pad:
            f.seek(pad, 1)
        payload = f.read()
    return meta, payload


if __name__ == "__main__":
    import sys
    meta, _ = load_wsp_delta(sys.argv[1])
    print(json.dumps(meta, indent=2))
