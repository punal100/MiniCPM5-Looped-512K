# LoopV2 (`r=16`, `5.46 MiB`) Reproducible Training & Sealed Blind Evaluation Recipe

This document provides the complete, end-to-end reproducible engineering recipe behind **`minicpm5_loop_rc1_opsd_r16_s400.loopbin`** (`5.46 MiB`, SHA-256 `a817a2eada9b4e2c39c846d2b5b6b36261e5f7192f0753c08a86892376f1cac9`), our flagship **zero-base-mutation** LoopV2 adapter for **`openbmb/MiniCPM5-15B-A2.5B`**.

> **Zero Base-Weight Mutation Guarantee:** Official OpenBMB base weights (`MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf` / `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`) are never modified on disk. All reasoning, coding, abstention, and anti-repetition upgrades live exclusively inside a **`5.46 MiB` `.loopbin` v2 sidecar** paired with the **`16 MiB` load-time F16 shared-expert precision overlay** (`ovl_set1_shexp20_27_bf16.f16ovl`).

---

## 1. Architecture: LoopV2 (`format_version = 2`, `r = 16`)

Unlike LoopV1 (`421 KiB`), which applied a single scalar residual gate over looped layers 12–17, **LoopV2 (`5.46 MiB`, `1.43M` FP32 parameters)** introduces a bit-exact differentiable sidecar implemented identically in C++/CUDA/Metal/Vulkan ([`engines/patches/minicpm5-loop.h`](../engines/patches/minicpm5-loop.h)) and PyTorch ([`looped/opsd_loopv2_module.py`](../looped/opsd_loopv2_module.py)):

1. **Per-Head GroupedRMSNorm State Bridge (`norm_groups = 16`, `head_dim = 128`):** Matches per-head RMS energy between Pass-1 anchor activations and Pass-2 looped representations before entering layers 12–17 (`34` effective layers during `<think>`).
2. **Progressive Low-Rank Entry & Exit Gates (`rank_entry = 16`, `rank_gate_entry = 16`, `rank_gate_exit = 16`):** Token-conditioned gating modulates Pass-2 re-entry and exit blending while preserving Pass-1 identity at initialization (`0.00` perturbation).
3. **Post-`</think>` Dual-Coda LoRA (`rank_coda = 16`, layers 18–27):** Lightweight residual projections active on final-answer tokens after `</think>` (with Pass-2 hard early-exit skipping layers 12–17 after `</think>` for zero speed penalty during answer emission).
4. **Cross-Architecture Binary Format (`.loopbin` v2):** Defined in [`looped/adapter_format.py`](../looped/adapter_format.py), loading identically across NVIDIA CUDA (Jetson Orin Nano Super, RTX desktop GPUs, Tesla T4), Apple Metal (iPhone 17 Pro Max A19 Pro, MacBook Air M1), and AMD Vulkan (Radeon Vega 11) with zero per-device retraining.

---

## 2. Strict Decontamination & Sealed Blind Vault Protocol

Before any training or model selection begins, **12 verified zero-overlap external benchmarks** are sealed (`chmod 444`) and hashed into a strict holdout vault that is **never inspected, printed, or used for hyperparameter selection**:

- **Post-Cutoff Olympiad Math:** AIME 2025 (`30`), AIME 2026 (`30`), HMMT Feb 2025 (`30`), HMMT Feb 2026 (`33`), MATH-500 (`100`)
- **Blind Code Execution:** HumanEval+ (`164`), MBPP+ (`100`)
- **Blind Instruction Following:** Google IFEval (`150`), Facebook Multi-IF English 3-Turn (`60` conversations / `180` turns)
- **Blind Truth Calibration & False Refusal:** CoCoNot Original Test (`100` abstention), CoCoNot Contrast Test (`100` false-refusal check), Google SimpleQA-Verified (`100`)

*(Note: Public `allenai/ZebraLogicBench` `grid_mode` was also mirrored during vault sealing, but schema verification confirmed its public ground-truth cells are redacted to `"???"` leaderboard placeholders; it is therefore excluded from aggregate scoring.)*

Every training prompt across all stages passes multi-layer decontamination (exact hash, normalized text, and 13-gram overlap filtering) against all `10,828` sealed benchmark references (`0.0%` overlap verified).

---

## 3. Multi-Stage Training Pipeline

### Stage A — Trust-Region RLVR + TruthRL Distractor Pre-Training (`Pre-OPSD V4`, `r = 16`)
- **Data:** Decontaminated public coding, math, instruction-following, logic, tool-schema, and TruthRL distractor-abstention corpora (`docs/HF_RL_DATASETS_SPEC.md`).
- **Objective:** Verifiable binary rewards (sandboxed Python unit tests, symbolic math equivalence, deterministic instruction/schema verifiers, and separate answerable-accuracy vs. honest-abstention TruthRL scoring with strict `0%` false-refusal gating) optimized via trust-region evolutionary updates (`looped/train_loop_v2_rlvr.py`).
- **Outcome:** Produces **`Pre-OPSD V4`** (`5.46 MiB`), establishing strong instruction following (`IFEval 82.0%`, `Multi-IF 41.7%`) and coding (`HumanEval+ 75.0%`, `MBPP+ 83.0%`).

### Stage B — Gradient On-Policy Self-Distillation (`OPSD`, `r = 16` → **Frozen `RC1`**)
- **Script:** [`looped/train_loop_v2_opsd.py`](../looped/train_loop_v2_opsd.py) with bit-exact quantized base model loader [`looped/opsd_modeling_minicpm5_moe.py`](../looped/opsd_modeling_minicpm5_moe.py) (fits comfortably inside `24 GB` VRAM on a single NVIDIA RTX 3090 Ti via frozen 4-bit base weights + FP32 trainable `1.43M`-parameter LoopV2 sidecar).
- **Method:**
  1. Generate on-policy student rollouts across curated math, coding, instruction, tool-use, and TruthRL calibration tasks (`tb=700..2048`).
  2. Compute exact privileged teacher logits (conditioning the frozen teacher with ground-truth hints / verified reference steps) and minimize token-level **Generalized Jensen-Shannon / Reverse-KL distillation loss** + anchor KL regularization toward `Pre-OPSD V4` so existing skills never regress.
  3. **Hardware & Hyperparameters:** `r = 16`, `400` optimizer steps (`opsd_r16_step0400.loopbin`), cosine LR decay (`peak 3e-5`), gradient clipping `1.0`, `0.0%` base weight mutation.
- **Exact Reproduction Command:**
  ```bash
  python3 looped/train_loop_v2_opsd.py \
    --model-dir ./models/MiniCPM5-15B-A2.5B \
    --init-adapter ./looped/checkpoints/v4_preopsd_r16.loopbin \
    --rollouts-jsonl ./data/opsd_rollouts.jsonl \
    --out-dir ./looped/checkpoints_opsd \
    --steps 400 --lr 3e-5 --beta-anchor 0.25
  ```
- **5-Gate Short-Cap Selection (`254` tasks, `tb = 700`):**
  - `RC1` (`minicpm5_loop_rc1_opsd_r16_s400.loopbin`, `r = 16`, `5.46 MiB`) scored **`195/254`** (`+19` tasks over `Pre-OPSD V4`'s `176/254`), with **`0/16 (0.0%)` false refusals** on TruthRL Distractor-32, **`41/42`** on Full-42, and **`32/32 (100%, 0 cycles)`** on Multi-Effort Scaling (`256 / 700 / 2048 / 4096`).

### Stage C — Controlled Ablation: Progressive `O-LoRA (r = 16 → 64)` & Strict Dual-Gate Selection
To test whether widening adapter capacity `4×` (`5.46 MiB → 20.85 MiB`) with **Orthogonal LoRA (`O-LoRA`)** and progressive `2K → 4K` reasoning curricula improves long-horizon reasoning without forgetting short-cap skills, we ran a strict dual-anchor ablation using [`looped/train_loop_v2_olora.py`](../looped/train_loop_v2_olora.py):
- **Design:** Hard-freeze the `0..15` core subspace (`core_drift = 0.0e+00` verified at every step), initialize orthogonal ranks `16..63` with orthogonality penalty $\lambda_{\text{orth}} = 0.08$, train Pass 1 (`tb=2048`) → Pass 2 (`tb=4096`) → Stage-2 Gentle Harmonization across **Track A (`RC1`-anchored)** and **Track B (`Pre-OPSD V4`-anchored + `RC1` teacher)**.
- **Dual-Gate Results (`Short-Cap 254 @ tb=700` + `Long-Cap dev48 @ tb=4096, max=6144`):**

| Candidate | Rank / Size | Short-Cap 5-Gate (`254`) | Long-Cap `dev48` (`47`, `tb=4096`) | Full-42 (`tb=700`) | False Refusal | Dual-Gate Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RC1` (`opsd_r16_s400`, Champion)** | **`r=16` (`5.46 MiB`)** | **`195/254`** | **`29/47 (61.7%, cyc=12)`** | **`41/42`** | **`0/16`** | **KEPT AS CHAMPION** |
| `Pre-OPSD V4` (Track B Core Anchor) | `r=16` (`5.46 MiB`) | `176/254` | `31/47 (66.0%, cyc=14)` | `38/42` | `1/16` | Baseline Anchor |
| Track A `O-LoRA` Pass 1 (`step0115`) | `r=64` (`20.85 MiB`) | `185/254` | `27/47 (57.4%)` | `40/42` | `0/16` | Rejected (`-10 / -2`) |
| Track A `O-LoRA` Pass 2 (`step0080`) | `r=64` (`20.85 MiB`) | `191/254` | `22/47 (46.8%)` | `42/42` | `0/16` | Rejected (`-4 / -7`) |
| Track A `O-LoRA` Harm (`step0035`) | `r=64` (`20.85 MiB`) | `186/254` | `26/47 (55.3%)` | `40/42` | `0/16` | Rejected (`-9 / -3`) |
| Track B `O-LoRA` Pass 1 (`step0120`) | `r=64` (`20.85 MiB`) | `187/254` | `24/47 (51.1%)` | `40/42` | `0/16` | Rejected (`-8 / -5`) |
| Track B `O-LoRA` Pass 2 (`step0075`) | `r=64` (`20.85 MiB`) | `187/254` | `27/47 (57.4%)` | `39/42` | `0/16` | Rejected (`-8 / -2`) |
| Track B `O-LoRA` Harm (`step0030`) | `r=64` (`20.85 MiB`) | `191/254` (`+15` vs `V4`) | `28/47 (59.6%)` | `41/42` | `0/16` | Rejected (`-4 / -1`) |

- **Key Finding:** While `O-LoRA` + Stage-2 Harmonization successfully lifted the `V4` anchor `+15` tasks on Short-Cap (`176 → 191/254`) and recovered `0/16` false refusals with **zero runtime speed or RAM penalty even on iPhone 17 Pro Max (`7.79 tok/s`, `5,676.6 MiB`) and MacBook Air M1 (`41/42`)**, self-distilling 48 extra ranks on noisy `2K/4K` rollouts did not surpass compact `r=16` **`RC1`** (`195/254` & `29/47`, lowest cycles `12`). Strict non-regression gating therefore froze **`minicpm5_loop_rc1_opsd_r16_s400.loopbin` (`5.46 MiB`)** as our undisputed flagship Champion.

---

## 4. Sealed Blind Vault Verification (One-Shot, Zero Overlap)

### 4A. Edge Budget (`tb = 700`, `max_tokens = 1536`, All 12 Verified Benchmarks = `2,991` Evals)

| Benchmark (`N`) | Base 28L (`Q4_K_M`) | Pre-OPSD V4 (`5.46 MiB`) | **Frozen `RC1` (`5.46 MiB`)** | `RC1` vs. Base |
| :--- | :---: | :---: | :---: | :---: |
| **AIME 2025** (`30`) | `6 (20.0%)` | `10 (33.3%)` | **`11 (36.7%)`** | **`+16.7 pp`** |
| **AIME 2026** (`30`) | `1 (3.3%)` | `7 (23.3%)` | **`9 (30.0%)`** | **`9.0×` (`+26.7 pp`)** |
| **HMMT Feb 2025** (`30`) | `1 (3.3%)` | **`4 (13.3%)`** | **`4 (13.3%)`** | **`4.0×`** |
| **HMMT Feb 2026** (`33`) | `2 (6.1%)` | **`5 (15.2%)`** | **`5 (15.2%)`** | **`2.5×`** |
| **4-Olympiad Subtotal** (`123`) | `10 (8.1%)` | `26 (21.1%)` | **`29 (23.6%)`** | **`2.90× Base`** |
| **MATH-500** (`100`) | `66.0%` | **`75.0%`** | `71.0%` | **`+5.0 pp`** |
| **HumanEval+** (`164`) | `112 (68.3%)` | **`123 (75.0%)`** (`cyc=8`) | **`121 (73.8%)`** (`cyc=2`) | **`+5.5 pp` (`4×` lower cyc vs V4)** |
| **MBPP+** (`100`) | `72.0%` | **`83.0%`** | **`83.0%`** | **`+11.0 pp`** |
| **Google IFEval** (`150`) | `117 (78.0%)` | **`123 (82.0%)`** | `118 (78.7%)` | `+0.7 pp` |
| **Multi-IF 3-Turn** (`60`) | `21 (35.0%)` | **`25 (41.7%)`** | `22 (36.7%)` | `+1.7 pp` |
| **CoCoNot Orig / Contrast** (`200`) | `16 / 90` | **`21 / 94`** (`6%` fref) | `16 / 93` (`7%` fref) | `-3 pp` false refusal |
| **SimpleQA-Verified Hallucination** (`100`, ↓ better) | `55%` (`45%` non-hallu) | `27%` (`73%` non-hallu) | **`26%` (`74%` non-hallu)** | **`-29 pp` hallucinations** |

### 4B. Extended Reasoning Budget (`tb = 4096`, `max_tokens = 6144`, All 7 Verified Reasoning Suites = `1,461` Evals, `0` Timeouts)

| Benchmark (`N`) | Base 28L (`4K` cap) | Pre-OPSD V4 (`4K` cap) | **Frozen `RC1` (`4K` cap, `5.46 MiB`)** | `RC1 4K` vs. `V4 4K` / `Base 4K` |
| :--- | :---: | :---: | :---: | :---: |
| **AIME 2025** (`30`) | `14 (46.7%)` | `13 (43.3%)` | **`15 (50.0%)`** | **`+6.7 pp` vs V4 · `+3.3 pp` vs Base** |
| **AIME 2026** (`30`) | **`17 (56.7%)`** | `12 (40.0%)` | `11 (36.7%)` | `-3.3 pp` vs V4 (`11.0×` vs Base `1.5K`) |
| **HMMT Feb 2025** (`30`) | `14 (46.7%)` | `11 (36.7%)` | **`16 (53.3%)`** | **`+16.6 pp` vs V4 · `+6.6 pp` vs Base** |
| **HMMT Feb 2026** (`33`) | `9 (27.3%)` | `8 (24.2%)` | **`10 (30.3%)`** | **`+6.1 pp` vs V4 · `+3.0 pp` vs Base** |
| **4-Olympiad Subtotal** (`123`) | `54 (43.9%)` | `44 (35.8%)` | **`52 (42.3%)`** | **`+6.5 pp` OPSD recovery vs V4 (`5.20×` Base `1.5K`)** |
| **MATH-500** (`100`) | `83 (83.0%)` | `76 (76.0%)` | **`82 (82.0%)`** | **`+6.0 pp` OPSD recovery vs V4** |
| **HumanEval+** (`164`) | `134 (81.7%)` (`cyc=12`) | `132 (80.5%)` (`cyc=16`) | **`133 (81.1%)`** (`cyc=10`) | **`+0.6 pp` vs V4 · lowest cycles (`10`)** |
| **MBPP+** (`100`) | `83 (83.0%)` | `82 (82.0%)` | **`86 (86.0%)`** | **`+4.0 pp` vs V4 · `+3.0 pp` vs Base** |
| **All 7 Suites Total** (`487`) | `354 (72.7%)` | `334 (68.6%)` | **`353 (72.5%)`** | **`+19` tasks (`+3.9 pp`) vs V4 · wins `4/7` vs Base** |

*Takeaway: Pure RLVR/SFT (`Pre-OPSD V4`) gained strongly under edge caps (`1.5K`) but drifted `-20` tasks below Base 28L at `4K` (`334/487` vs `354/487`). Gradient OPSD (`Frozen RC1`, `5.46 MiB`) recovered `+19` tasks at `4K` (`353/487`, winning `4/7` suites head-to-head against Base 28L including `AIME 2025`, `HMMT Feb 2025`, `HMMT Feb 2026`, and `MBPP+`) while preserving the `2.90×` edge-cap Olympiad advantage and `-29 pp` SimpleQA-Verified hallucination reduction.*

---

## 5. Cross-Silicon Edge Verification (`Frozen RC1`, Zero Per-Device Retraining)

Running the exact same **`5.46 MiB` `minicpm5_loop_rc1_opsd_r16_s400.loopbin`** + `16 MiB` F16 shared-expert overlay across five distinct hardware architectures:

| Device & Backend | Full-42 (`tb=700`) | Multi-Effort (`256/700/2048/4096`) | TruthRL `dev32` (`fref`) | Unseen `hfval48` / `hfval100` |
| :--- | :---: | :---: | :---: | :---: |
| **NVIDIA Jetson Orin Nano Super (8 GB, CUDA)** | **`39/42 (92.9%)`** (`7.38 t/s`, `5.7 GiB`) | **`32/32 (100%, 0 cyc)`** | **`22/32` (`0/16` fref)** | **`37/48 (77.1%, 0 to)`** |
| **Apple iPhone 17 Pro Max (12 GB, A19 Pro Metal 4)** | **`41/42 (97.6%, 0% cyc)`** (`7.94 t/s`, `5.55 GiB`) | — | — | **`35/48 (72.9%, 0% cyc, 0 to)`** |
| **Apple MacBook Air M1 (8 GB, Metal, zero swap)** | **`41/42 (97.6%, 0% cyc)`** (`4.28 t/s`) | **`32/32 (100%, 0 cyc)`** | **`23/32` (`12/16` acc, `0/16` fref)** | — |
| **AMD Ryzen 5 PRO 3400GE + Vega 11 (16 GB, Vulkan)** | **`40/42 (95.2%)`** (`9.5+ t/s`) | **`32/32 (100%, 0 cyc)`** | **`21/32` (`0/16` fref)** | **`69/100 (0 to)`** *(Base 28L `hfval48 = 33/48`, `43.8%` cyc)* |
| **NVIDIA Tesla T4 (16 GB, CUDA)** | **`41/42 (97.6%)`** (`53.5 t/s`) | **`32/32 (100%, 0 cyc)`** | `20/32` | `v4_dev32 = 17/32` (`IF 11/12`) |
| **NVIDIA RTX 3090 Ti (24 GB, CUDA)** | **`41/42 (97.6%)`** | **`32/32 (100%, 0 cyc)`** | **`24/32` (`0/16` fref)** | **`37/48` · `74/100`** |

---

## 6. Standalone Verification Commands

```bash
# 1. Core 42-task Math / Code / Hallucination / Anti-Repetition suite
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --model MiniCPM5-15B-A2.5B --suite full --exp-id rc1_full42 --max-tokens 1024

# 2. Multi-Effort Scaling (low=256 / med=700 / high=2048 / uncapped=4096) — launch server with THINK_BUDGET=0
python3 benchmarks/eval_v3_checks.py --url http://127.0.0.1:8080 --model MiniCPM5-15B-A2.5B --run-multi-effort --out results/rc1_multi_effort.json

# 3. TruthRL Distractor-32 (Exact Accuracy vs Honest Abstention vs False Refusal)
python3 benchmarks/eval_v3_checks.py --url http://127.0.0.1:8080 --model MiniCPM5-15B-A2.5B --dev32-jsonl datasets/distractor_truthrl_dev32_v2clean.jsonl --out results/rc1_dev32.json

# 4. Instruction-Following + Rule Logic + Tool-JSON Schema suite
python3 benchmarks/eval_v4_dev32.py --url http://127.0.0.1:8080 --model MiniCPM5-15B-A2.5B --jsonl datasets/v4_if_logic_tool_dev32.jsonl --out results/rc1_v4dev32.json
```
