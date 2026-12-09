#!/usr/bin/env python3
"""
Binary format & utilities for MiniCPM5-15B-A2.5B Looped Transformer Adapters (.loopbin v1 & v2).

v1 (Phase 6-10): WorkspaceEntry + optional linear CrossPassMixer + router.bias_delta + LoopCD-Hidden.
v2 (Phase 11, 100% backward compatible): adds optional:
  - Per-head GroupedRMSNorm (norm_groups=16 -> head_dim=128) + per-group RMS match
  - GLM-5.4 Per-Token Progressive Entry Gate (ws.gate_a, ws.gate_b, ws.gate_bias)
  - GLM-5.4 Per-Token Progressive Exit Gate  (exit.gate_a, exit.gate_b, exit.gate_bias)
  - Strata (q4_loop.hpp) Gated silu Residual-Diff Core Mixer (mix_gated_diff=True)
  - Post-</think> Dual-Coda Adaptation on L18..27 (coda.norm, coda.g, coda.a, coda.b)
  - 0xBakeer Prompt-Split flag (prompt_split)
All new v2 tensors initialize at exact mathematical identity so upgrading v1 -> v2 starts bit-exact.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Dict, Any
import numpy as np

MAGIC = b"MCPMLOOP"
VERSION_V1 = 1
VERSION_V2 = 2
VERSION = VERSION_V2


@dataclass
class LoopAdapterConfig:
    hidden_size: int = 2048
    n_expert: int = 160
    loop_start: int = 12
    loop_end: int = 18          # exclusive: loops layers [12..17] (6 MoE layers)
    num_passes: int = 2         # T = 2 (34L) or 3 (40L)
    rank_entry: int = 16        # WorkspaceEntry low-rank dim
    rank_mix: int = 0           # Per-layer CrossPassMixer rank (0 = disabled)
    loopcd_omega: float = 0.0   # LoopCD-Hidden extrapolation strength
    loopcd_ref: str = "prev"    # "prev" (T-2) or "first" (pass 0)
    early_exit_cos: float = 0.0
    think_only: bool = False
    use_router_delta: bool = False
    # v2 fields (default to exact v1 semantics)
    norm_groups: int = 1        # 1 = global RMSNorm (v1); 16 = per-head GroupedRMSNorm (head_dim=128)
    rank_gate_entry: int = 0    # GLM-5.4 per-token progressive entry gate rank (e.g. 16)
    rank_gate_exit: int = 0     # GLM-5.4 per-token progressive exit gate rank (e.g. 16)
    mix_gated_diff: bool = False# True = Strata q4_loop.hpp gated silu residual-diff mixer
    rank_coda: int = 0          # Post-</think> Dual-Coda LoRA rank on L18..27 (e.g. 8)
    prompt_split: bool = False  # 0xBakeer T_prompt=1 -> T_gen=T
    model_layers: int = 28
    notes: str = ""

    @property
    def core_len(self) -> int:
        return self.loop_end - self.loop_start

    @property
    def coda_len(self) -> int:
        return max(0, self.model_layers - self.loop_end)

    def needs_v2(self) -> bool:
        return (
            self.norm_groups > 1
            or self.rank_gate_entry > 0
            or self.rank_gate_exit > 0
            or self.mix_gated_diff
            or self.rank_coda > 0
            or self.prompt_split
        )


def create_identity_adapter(cfg: LoopAdapterConfig, gs_init: float = 0.0) -> tuple[LoopAdapterConfig, Dict[str, np.ndarray]]:
    """Create a Step-0 identity adapter (v1 or v2 depending on cfg)."""
    H = cfg.hidden_size
    P = max(cfg.num_passes - 1, 1)
    C = cfg.core_len
    CC = cfg.coda_len
    tensors: Dict[str, np.ndarray] = {
        "ws.norm_s": np.ones((H,), dtype=np.float32),
        "ws.norm_a": np.ones((H,), dtype=np.float32),
        "ws.gs": np.full((P, H), float(gs_init), dtype=np.float32),
        "ws.gm": np.zeros((P, H), dtype=np.float32),
    }
    if cfg.rank_entry > 0:
        rng = np.random.default_rng(42)
        tensors["ws.entry_a"] = (rng.standard_normal((2 * H, cfg.rank_entry)) * (1.0 / np.sqrt(2 * H))).astype(np.float32)
        tensors["ws.entry_b"] = np.zeros((cfg.rank_entry, H), dtype=np.float32)

    if cfg.rank_gate_entry > 0:
        rng = np.random.default_rng(101)
        tensors["ws.gate_a"] = (rng.standard_normal((2 * H, cfg.rank_gate_entry)) * (1.0 / np.sqrt(2 * H))).astype(np.float32)
        tensors["ws.gate_b"] = np.zeros((cfg.rank_gate_entry, H), dtype=np.float32)
        tensors["ws.gate_bias"] = np.zeros((P, H), dtype=np.float32)

    if cfg.rank_gate_exit > 0:
        rng = np.random.default_rng(202)
        tensors["exit.gate_a"] = (rng.standard_normal((2 * H, cfg.rank_gate_exit)) * (1.0 / np.sqrt(2 * H))).astype(np.float32)
        tensors["exit.gate_b"] = np.zeros((cfg.rank_gate_exit, H), dtype=np.float32)
        tensors["exit.gate_bias"] = np.zeros((H,), dtype=np.float32)

    if cfg.rank_mix > 0:
        rng = np.random.default_rng(137)
        tensors["mix.norm"] = np.ones((C, H), dtype=np.float32)
        tensors["mix.dk"] = np.zeros((P, C, H), dtype=np.float32)
        tensors["mix.g"] = np.zeros((P, C, H), dtype=np.float32)
        tensors["mix.a"] = (rng.standard_normal((C, H, cfg.rank_mix)) * (1.0 / np.sqrt(H))).astype(np.float32)
        tensors["mix.b"] = np.zeros((C, cfg.rank_mix, H), dtype=np.float32)

    if cfg.rank_coda > 0 and CC > 0:
        rng = np.random.default_rng(303)
        tensors["coda.norm"] = np.ones((CC, H), dtype=np.float32)
        tensors["coda.g"] = np.zeros((CC, H), dtype=np.float32)
        tensors["coda.a"] = (rng.standard_normal((CC, H, cfg.rank_coda)) * (1.0 / np.sqrt(H))).astype(np.float32)
        tensors["coda.b"] = np.zeros((CC, cfg.rank_coda, H), dtype=np.float32)

    if cfg.use_router_delta:
        tensors["router.bias_delta"] = np.zeros((P, C, cfg.n_expert), dtype=np.float32)

    return cfg, tensors


def upgrade_v1_to_v2(
    cfg: LoopAdapterConfig,
    tensors: Dict[str, np.ndarray],
    *,
    norm_groups: int = 16,
    rank_gate_entry: int = 16,
    rank_gate_exit: int = 16,
    rank_mix: int = 8,
    mix_gated_diff: bool = True,
    rank_coda: int = 8,
    prompt_split: bool = False,
) -> tuple[LoopAdapterConfig, Dict[str, np.ndarray]]:
    """
    Upgrade a trained v1 checkpoint (e.g. jetson_stageb_v1.loopbin) into a v2 checkpoint
    with all newly added v2 modules initialized at exact mathematical identity.
    """
    new_cfg = LoopAdapterConfig(**asdict(cfg))
    new_cfg.norm_groups = norm_groups
    new_cfg.rank_gate_entry = max(new_cfg.rank_gate_entry, rank_gate_entry)
    new_cfg.rank_gate_exit = max(new_cfg.rank_gate_exit, rank_gate_exit)
    new_cfg.rank_mix = max(new_cfg.rank_mix, rank_mix)
    new_cfg.mix_gated_diff = mix_gated_diff
    new_cfg.rank_coda = max(new_cfg.rank_coda, rank_coda)
    new_cfg.prompt_split = prompt_split
    _, id_tensors = create_identity_adapter(new_cfg, gs_init=0.0)
    merged = dict(id_tensors)
    for k, v in tensors.items():
        merged[k] = v.copy()
    return new_cfg, merged


def save_loop_adapter(path: str | Path, cfg: LoopAdapterConfig, tensors: Dict[str, np.ndarray], force_version: int | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ver = force_version if force_version is not None else (VERSION_V2 if cfg.needs_v2() else VERSION_V1)

    directory = []
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        directory.append({
            "name": name,
            "shape": list(a.shape),
            "offset": offset,
            "nbytes": len(raw),
        })
        blobs.append(raw)
        offset += len(raw)

    meta: Dict[str, Any] = {
        "config": asdict(cfg),
        "tensors": directory,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    prefix_len = 8 + 4 + 4 + len(meta_bytes)
    pad = (64 - (prefix_len % 64)) % 64

    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", ver, len(meta_bytes)))
        f.write(meta_bytes)
        if pad:
            f.write(b"\x00" * pad)
        for b in blobs:
            f.write(b)

    return path


def load_loop_adapter(path: str | Path) -> tuple[LoopAdapterConfig, Dict[str, np.ndarray]]:
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"Invalid magic {magic!r} in {path}")
        ver, meta_len = struct.unpack("<II", f.read(8))
        if ver not in (VERSION_V1, VERSION_V2):
            raise ValueError(f"Unsupported version {ver}")
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        prefix_len = 16 + meta_len
        pad = (64 - (prefix_len % 64)) % 64
        if pad:
            f.seek(pad, 1)
        payload = f.read()

    valid_keys = {fl.name for fl in fields(LoopAdapterConfig)}
    cfg_dict = {k: v for k, v in meta["config"].items() if k in valid_keys}
    cfg = LoopAdapterConfig(**cfg_dict)
    tensors: Dict[str, np.ndarray] = {}
    for entry in meta["tensors"]:
        s = entry["offset"]
        e = s + entry["nbytes"]
        arr = np.frombuffer(payload[s:e], dtype=np.float32).reshape(entry["shape"]).copy()
        tensors[entry["name"]] = arr
    return cfg, tensors


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Create, upgrade, or inspect a MiniCPM5 .loopbin v1/v2 adapter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--out", required=True)
    p_init.add_argument("--loop-start", type=int, default=12)
    p_init.add_argument("--loop-end", type=int, default=18)
    p_init.add_argument("--passes", type=int, default=2)
    p_init.add_argument("--gs", type=float, default=0.0)
    p_init.add_argument("--omega", type=float, default=0.0)
    p_init.add_argument("--ref", choices=["prev", "first"], default="prev")
    p_init.add_argument("--rank-entry", type=int, default=16)
    p_init.add_argument("--rank-mix", type=int, default=0)
    p_init.add_argument("--norm-groups", type=int, default=1)
    p_init.add_argument("--rank-gate-entry", type=int, default=0)
    p_init.add_argument("--rank-gate-exit", type=int, default=0)
    p_init.add_argument("--mix-gated-diff", action="store_true")
    p_init.add_argument("--rank-coda", type=int, default=0)
    p_init.add_argument("--router-delta", action="store_true")
    p_init.add_argument("--notes", default="")

    p_up = sub.add_parser("upgrade-v2")
    p_up.add_argument("src")
    p_up.add_argument("--out", required=True)
    p_up.add_argument("--norm-groups", type=int, default=16)
    p_up.add_argument("--rank-gate-entry", type=int, default=16)
    p_up.add_argument("--rank-gate-exit", type=int, default=16)
    p_up.add_argument("--rank-mix", type=int, default=8)
    p_up.add_argument("--rank-coda", type=int, default=8)

    p_info = sub.add_parser("info")
    p_info.add_argument("path")

    args = ap.parse_args()
    if args.cmd == "init":
        cfg = LoopAdapterConfig(
            loop_start=args.loop_start,
            loop_end=args.loop_end,
            num_passes=args.passes,
            rank_entry=args.rank_entry,
            rank_mix=args.rank_mix,
            norm_groups=args.norm_groups,
            rank_gate_entry=args.rank_gate_entry,
            rank_gate_exit=args.rank_gate_exit,
            mix_gated_diff=args.mix_gated_diff,
            rank_coda=args.rank_coda,
            loopcd_omega=args.omega,
            loopcd_ref=args.ref,
            use_router_delta=args.router_delta,
            notes=args.notes,
        )
        cfg, tensors = create_identity_adapter(cfg, gs_init=args.gs)
        out = save_loop_adapter(args.out, cfg, tensors)
        print(f"Saved {out} ({out.stat().st_size / 1e6:.3f} MB), tensors={list(tensors.keys())}")
    elif args.cmd == "upgrade-v2":
        cfg, tensors = load_loop_adapter(args.src)
        cfg2, t2 = upgrade_v1_to_v2(
            cfg, tensors,
            norm_groups=args.norm_groups,
            rank_gate_entry=args.rank_gate_entry,
            rank_gate_exit=args.rank_gate_exit,
            rank_mix=args.rank_mix,
            mix_gated_diff=True,
            rank_coda=args.rank_coda,
        )
        out = save_loop_adapter(args.out, cfg2, t2, force_version=VERSION_V2)
        print(f"Upgraded {args.src} -> {out} ({out.stat().st_size / 1e6:.3f} MB), tensors={list(t2.keys())}")
    else:
        cfg, tensors = load_loop_adapter(args.path)
        print(json.dumps(asdict(cfg), indent=2))
        for k, v in tensors.items():
            print(f"  {k:22s} shape={list(v.shape)} min={v.min():.5f} max={v.max():.5f} l2={np.linalg.norm(v):.5f}")
