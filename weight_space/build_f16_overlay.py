#!/usr/bin/env python3
"""
Phase 8A: Selective F16 Resident Tensor Overlay Builder (.f16ovl, magic MCPMF16O v1)
for OpenBMB MiniCPM5-15B-A2.5B on NVIDIA Jetson Orin Nano Super.

Extracts targeted resident tensors into lossless IEEE-754 float16 (GGML_TYPE_F16,
block size 1 — zero super-block quantization coupling for WSP edits) while leaving
pristine base Q4_K_M-LCO / Q8_0-LCO GGUFs 100% untouched on disk.

Supports two lossless/high-precision sources:
  1. Direct selective HTTP Range streaming from official OpenBMB BF16 safetensors
     (`--src-hf openbmb/MiniCPM5-15B-A2.5B`) — downloads ONLY targeted tensors
     (~16–182 MiB over HTTP Range, never the full 30 GB checkpoint).
  2. Offline fallback from local pristine 8-bit `MiniCPM5-15B-A2.5B-Q8_0-LCO.gguf`
     (`--src-gguf ...`, Q8_0 -> F32 -> F16).
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

MAGIC = b"MCPMF16O"
VERSION = 1

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

PRESETS: Dict[str, List[str]] = {
    "set1_shexp20_27": [f"blk.{l}.ffn_down_shexp.weight" for l in range(20, 28)],
    "set2_shexp1_27": [f"blk.{l}.ffn_down_shexp.weight" for l in range(1, 28)],
    "set3_shexp_gate20_23": (
        [f"blk.{l}.ffn_down_shexp.weight" for l in range(1, 28)]
        + [f"blk.{l}.attn_gate.weight" for l in range(20, 24)]
    ),
}


def parse_gguf_tensors(path: Path) -> Tuple[int, Dict[str, Tuple[List[int], int, int]]]:
    """Return (data_offset, {name: (dims, ggml_type, rel_offset)})."""
    with open(path, "rb") as f:
        magic, ver, n_t, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")

        def rstr() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        alignment = 32
        scalar_sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def rval(vt: int, keep: bool = False):
            if vt == 8:
                return rstr()
            if vt == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et in scalar_sz:
                    f.seek(n * scalar_sz[et], 1)
                else:
                    for _ in range(n):
                        rval(et)
                return None
            sz = scalar_sz[vt]
            raw = f.read(sz)
            if keep and vt == 4:
                return struct.unpack("<I", raw)[0]
            return None

        for _ in range(n_kv):
            k = rstr()
            (vt,) = struct.unpack("<I", f.read(4))
            v = rval(vt, keep=(k == "general.alignment"))
            if k == "general.alignment" and isinstance(v, int) and v > 0:
                alignment = v

        tensors: Dict[str, Tuple[List[int], int, int]] = {}
        for _ in range(n_t):
            name = rstr()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, tt, off)

        pos = f.tell()
        data_offset = (pos + alignment - 1) & ~(alignment - 1)
        return data_offset, tensors


def dequant_q8_0_to_f16(raw: bytes, n_elements: int) -> np.ndarray:
    """Exact vectorized GGML Q8_0 (34 bytes per 32 elements: fp16 d + 32x int8) -> float16."""
    assert n_elements % 32 == 0
    n_blocks = n_elements // 32
    assert len(raw) == n_blocks * 34
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)  # [n_blocks, 1]
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)          # [n_blocks, 32]
    vals = (qs * d).reshape(n_elements)
    return vals.astype(np.float16)


def extract_gguf_tensor_f16(f, data_offset: int, dims: List[int], tt: int, rel_off: int) -> np.ndarray:
    n_el = 1
    for d in dims:
        n_el *= d
    f.seek(data_offset + rel_off)
    if tt == GGML_TYPE_Q8_0:
        nbytes = (n_el // 32) * 34
        return dequant_q8_0_to_f16(f.read(nbytes), n_el)
    if tt == GGML_TYPE_F16:
        return np.frombuffer(f.read(n_el * 2), dtype=np.float16).copy()
    if tt == GGML_TYPE_F32:
        return np.frombuffer(f.read(n_el * 4), dtype=np.float32).astype(np.float16)
    if tt == GGML_TYPE_BF16:
        u16 = np.frombuffer(f.read(n_el * 2), dtype=np.uint16)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32.astype(np.float16)
    raise ValueError(f"Unsupported source GGML type {tt}")


def map_gguf_to_hf_minicpm5(gguf_name: str) -> Tuple[str, str]:
    """Return (hf_tensor_name, transform_mode) for MiniCPM5-15B-A2.5B."""
    m = re.match(r"^blk\.(\d+)\.(.+)$", gguf_name)
    if not m:
        raise ValueError(f"Unsupported GGUF tensor name for HF mapping: {gguf_name}")
    il = int(m.group(1))
    rest = m.group(2)
    if rest == "ffn_down_shexp.weight":
        return f"model.layers.{il}.mlp.shared_experts.down_proj.weight", "direct"
    if rest == "ffn_up_shexp.weight":
        return f"model.layers.{il}.mlp.shared_experts.up_proj.weight", "direct"
    if rest == "ffn_gate_shexp.weight":
        return f"model.layers.{il}.mlp.shared_experts.gate_proj.weight", "direct"
    if rest == "attn_gate.weight":
        # MiniCPM5 / Qwen3-gated attention interleaves [Q, gate] per head: [32, 2, 128, 2048][:, 1, :, :]
        return f"model.layers.{il}.self_attn.q_proj.weight", "q_proj_gate_interleaved"
    if rest == "attn_q.weight":
        return f"model.layers.{il}.self_attn.q_proj.weight", "q_proj_q_interleaved"
    if rest == "attn_output.weight":
        return f"model.layers.{il}.self_attn.o_proj.weight", "direct"
    raise ValueError(f"No HF mapping implemented for {gguf_name}")


class HFSafetensorsRangeReader:
    def __init__(self, repo_id: str, revision: str = "main"):
        self.repo_id = repo_id
        self.revision = revision
        idx_url = f"https://huggingface.co/{repo_id}/resolve/{revision}/model.safetensors.index.json"
        with urllib.request.urlopen(idx_url, timeout=30) as r:
            self.weight_map: Dict[str, str] = json.loads(r.read())["weight_map"]
        self._headers: Dict[str, Tuple[int, Dict[str, dict]]] = {}

    def _fetch_range(self, shard: str, start: int, end: int) -> bytes:
        url = f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/{shard}"
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()

    def _get_header(self, shard: str) -> Tuple[int, Dict[str, dict]]:
        if shard not in self._headers:
            h8 = self._fetch_range(shard, 0, 7)
            (hlen,) = struct.unpack("<Q", h8)
            hdr = json.loads(self._fetch_range(shard, 8, 8 + hlen - 1))
            self._headers[shard] = (8 + hlen, hdr)
        return self._headers[shard]

    def fetch_tensor_f16(self, gguf_name: str) -> Tuple[List[int], np.ndarray]:
        hf_name, mode = map_gguf_to_hf_minicpm5(gguf_name)
        if hf_name not in self.weight_map:
            raise KeyError(f"HF tensor '{hf_name}' not found in {self.repo_id}")
        shard = self.weight_map[hf_name]
        base, hdr = self._get_header(shard)
        info = hdr[hf_name]
        dtype = info["dtype"]
        shape = list(info["shape"])
        s0, s1 = info["data_offsets"]
        raw = self._fetch_range(shard, base + s0, base + s1 - 1)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            f32 = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        elif dtype == "F16":
            f32 = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        elif dtype == "F32":
            f32 = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        else:
            raise ValueError(f"Unsupported HF safetensors dtype {dtype} on {hf_name}")

        if mode == "direct":
            out_f32 = f32
            # GGML ne order is [ne0, ne1] == [cols, rows] == [shape[1], shape[0]]
            ggml_ne = [int(shape[1]), int(shape[0])]
        elif mode == "q_proj_gate_interleaved":
            assert len(shape) == 2 and shape[0] == 8192 and shape[1] == 2048, f"unexpected q_proj shape {shape}"
            out_f32 = f32.reshape(32, 2, 128, 2048)[:, 1, :, :].reshape(4096, 2048)
            ggml_ne = [2048, 4096]
        elif mode == "q_proj_q_interleaved":
            assert len(shape) == 2 and shape[0] == 8192 and shape[1] == 2048, f"unexpected q_proj shape {shape}"
            out_f32 = f32.reshape(32, 2, 128, 2048)[:, 0, :, :].reshape(4096, 2048)
            ggml_ne = [2048, 4096]
        else:
            raise ValueError(f"Unknown mode {mode}")

        return ggml_ne, np.ascontiguousarray(out_f32.astype(np.float16))


def write_overlay(
    items: List[Tuple[str, List[int], int, np.ndarray]],
    out_path: Path,
    source_label: str,
    notes: str,
) -> None:
    entries = []
    blobs: List[bytes] = []
    cur_off = 0
    for name, dims, src_type, arr_f16 in items:
        raw = np.ascontiguousarray(arr_f16, dtype=np.float16).tobytes()
        entries.append({
            "name": name,
            "ne": [int(d) for d in dims],
            "src_type": int(src_type),
            "payload_offset": cur_off,
            "payload_nbytes": len(raw),
        })
        blobs.append(raw)
        cur_off += len(raw)

    meta = {"source": source_label, "notes": notes, "tensors": entries}
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    prefix = 16 + len(meta_bytes)
    pad = (64 - (prefix % 64)) % 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as out:
        out.write(MAGIC)
        out.write(struct.pack("<II", VERSION, len(meta_bytes)))
        out.write(meta_bytes)
        if pad:
            out.write(b"\x00" * pad)
        for b in blobs:
            out.write(b)

    print(
        f"[f16-overlay] wrote {out_path} ({len(entries)} tensors, "
        f"{cur_off / 1048576.0:.2f} MiB F16 payload, source={source_label})"
    )


def build_from_gguf(src_gguf: Path, tensor_names: List[str], out_path: Path, source_label: str, notes: str) -> None:
    data_off, tmap = parse_gguf_tensors(src_gguf)
    items = []
    with open(src_gguf, "rb") as f:
        for name in tensor_names:
            if name not in tmap:
                raise KeyError(f"Tensor '{name}' not found in {src_gguf}")
            dims, tt, rel_off = tmap[name]
            arr_f16 = extract_gguf_tensor_f16(f, data_off, dims, tt, rel_off)
            items.append((name, dims, tt, arr_f16))
    write_overlay(items, out_path, source_label, notes)


def build_from_hf(
    repo_id: str,
    tensor_names: List[str],
    out_path: Path,
    source_label: str,
    notes: str,
    verify_gguf: Optional[Path] = None,
) -> None:
    reader = HFSafetensorsRangeReader(repo_id)
    v_doff, v_tmap = (parse_gguf_tensors(verify_gguf) if verify_gguf else (0, {}))
    vf = open(verify_gguf, "rb") if verify_gguf else None
    items = []
    min_cos = 1.0
    try:
        for name in tensor_names:
            dims, arr_f16 = reader.fetch_tensor_f16(name)
            if vf is not None and name in v_tmap:
                v_dims, v_tt, v_off = v_tmap[name]
                assert dims == v_dims, f"Shape mismatch on {name}: HF {dims} vs GGUF {v_dims}"
                ref = extract_gguf_tensor_f16(vf, v_doff, v_dims, v_tt, v_off).astype(np.float32).ravel()
                got = arr_f16.astype(np.float32).ravel()
                cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
                min_cos = min(min_cos, cos)
                if cos < 0.999:
                    raise RuntimeError(f"Parity check FAILED on {name}: cos={cos:.6f} < 0.999")
            items.append((name, dims, GGML_TYPE_BF16, arr_f16))
    finally:
        if vf is not None:
            vf.close()
    if verify_gguf is not None:
        print(f"[f16-overlay] verified {len(items)} HF BF16 tensors vs {verify_gguf.name}: min_cos={min_cos:.6f}")
    write_overlay(items, out_path, source_label, notes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-gguf", default="", help="Source high-precision GGUF (e.g. MiniCPM5-15B-A2.5B-Q8_0-LCO.gguf)")
    ap.add_argument("--src-hf", default="", help="Official HF repo for HTTP Range BF16 extraction (e.g. openbmb/MiniCPM5-15B-A2.5B)")
    ap.add_argument("--verify-gguf", default="", help="Optional GGUF to cross-check HF BF16 extraction parity (cos >= 0.999)")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="")
    ap.add_argument("--tensors", default="", help="Comma-separated explicit tensor names")
    ap.add_argument("--source-label", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    names = PRESETS[args.preset] if args.preset else [x.strip() for x in args.tensors.split(",") if x.strip()]
    if not names:
        raise SystemExit("Specify --preset or --tensors")

    if args.src_hf:
        label = args.source_label or f"hf_{args.src_hf}_BF16_to_F16"
        verify = Path(args.verify_gguf) if args.verify_gguf else None
        build_from_hf(args.src_hf, names, Path(args.out), label, args.notes or args.preset, verify_gguf=verify)
    elif args.src_gguf:
        label = args.source_label or "local_Q8_0-LCO_to_F16"
        build_from_gguf(Path(args.src_gguf), names, Path(args.out), label, args.notes or args.preset)
    else:
        raise SystemExit("Specify --src-hf or --src-gguf")


if __name__ == "__main__":
    main()
