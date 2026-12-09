#!/usr/bin/env python3
"""
Extract the 54 official F32 expert-prefetch predictor tensors
(blk.{L}.ffn_gate_inp_pred.weight and blk.{L}.ffn_gate_inp_pred_prev.weight)
from OpenBMB's official MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf into a standalone
predictor GGUF suitable for `tools/moe/convert_les_gguf.py pack --predictor`.

Never modifies the source GGUF.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lco-gguf", required=True, help="Source official LCO GGUF containing predictor tensors")
    ap.add_argument("--out", required=True, help="Output predictor GGUF path")
    ap.add_argument("--llama-root", default="/home/nvidia/llm-workspace/engines/llama.cpp-omni")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.llama_root) / "gguf-py"))
    from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter

    reader = GGUFReader(args.lco_gguf)
    arch = str(reader.fields["general.architecture"].contents())
    pred_tensors = [
        t for t in reader.tensors
        if t.name.endswith("ffn_gate_inp_pred.weight") or t.name.endswith("ffn_gate_inp_pred_prev.weight")
    ]
    if not pred_tensors:
        raise SystemExit(f"No predictor tensors found in {args.lco_gguf}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out_path), arch=f"{arch}_predictor")
    for t in pred_tensors:
        assert t.tensor_type == GGMLQuantizationType.F32, f"Unexpected type {t.tensor_type} for {t.name}"
        arr = np.array(t.data, copy=True)
        writer.add_tensor(t.name, arr, raw_shape=tuple(reversed(t.shape)), raw_dtype=GGMLQuantizationType.F32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"Extracted {len(pred_tensors)} predictor tensors -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
