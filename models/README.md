# Models Directory

All model weights, GGUF/LCO checkpoints, compiled engines, and adapter binaries under `models/` are **gitignored** (see [`.gitignore`](../.gitignore)).

Download the official unmodified base weights from OpenBMB and our `Apache-2.0` looped adapters & FP16 overlay from [**`punalmanalan/MiniCPM5-Looped-15B-A2.5B`**](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B):

```text
models/minicpm5-15b-a2.5b/
├── gguf/
│   ├── MiniCPM5-15B-A2.5B-Q4_K_M.gguf           # 8.56 GiB — Official standard Q4_K_M GGUF (≥16 GB GPU/RAM hosts)
│   └── MiniCPM5-15B-A2.5B-Q8_0.gguf             # 14.87 GiB — Official standard Q8_0 GGUF
├── lco/
│   └── MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf       # 8.56 GiB — Official LCO direct-I/O repacked + LES predictor (≤8–12 GB edge)
├── overlays/
│   └── ovl_set1_shexp20_27_bf16.f16ovl          # 16 MiB — Apache-2.0 FP16 shared-expert precision overlay (L20..27)
├── deltas/
│   └── wsp_03_shexp65.wspbin                    # 1.5 KB — Apache-2.0 anti-repetition delta for Q8_0 checkpoints
└── looped_adapters/
    ├── minicpm5_loop_a2_c1_s0240.loopbin        # 5.47 MiB — Apache-2.0 Stage 4 Cycle-1 34L Looped adapter
    └── minicpm5_loop_12_18_t2_spsa_v1.loopbin   # 421 KB — Apache-2.0 Step-0 34L Looped anchor adapter
```

## Precision Policy
- **Flagship Quality Floor:** 4-bit (`Q4_K_M` / `Q4_K_M-LCO`) + `16 MiB` FP16 shared-expert overlay + 34-layer Looped adapter (pristine base weights are never mutated on disk).
- **Speed Tiers (Optional):** `Q3_gud` (`6.37 GiB`) and `IQ2_M + DSpark` (`5.65 GiB`, 0%-NVMe) are supported for latency-critical edge deployments.
