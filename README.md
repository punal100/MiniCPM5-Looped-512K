# MiniCPM5-Looped-512K: Custom 34-Layer Looped `MiniCPM5-15B-A2.5B` + `512K` Context

[![Hugging Face Model Hub](https://img.shields.io/badge/Hugging%20Face-MiniCPM5--Looped--15B--A2.5B-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-openbmb%2FMiniCPM5--15B--A2.5B-blue)](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)
[![Context](https://img.shields.io/badge/Context-512K%20Tiered%20KV-purple)](#5-512k-tiered-kv-cache--memory-scaling)

**Canonical hardware-agnostic core repository** for our custom **34-effective-layer Looped Transformer** architecture, load-time FP16 precision overlays, `512K` compressed/tiered KV-cache engine (`llama.cpp` C++ patches), decontaminated `Terminal-RSI` / `OPSD` training stack, and cross-silicon benchmark suite built on **OpenBMB `MiniCPM5-15B-A2.5B`** (`15B` total / `2.5B` active MoE).

Without modifying a single byte of official 4-bit `.gguf` base weights on disk (`8.56 GiB`), our lightweight load-time sidecar stack (`~22 MiB`: `5.47 MiB` `.loopbin` v2 + `16 MiB` `.f16ovl`) upgrades `MiniCPM5-15B-A2.5B` into a **34-layer looped reasoning model** verified with zero per-device retraining across **NVIDIA CUDA GPUs (`RTX 3090/3090 Ti`, `RTX 3060 Ti`, `RTX 2080 Ti`, `A100`, `T4`, `Quadro P600`, `Jetson Orin Nano Super`)**, **Apple Silicon (`MacBook Air M1 8 GB`, `iPhone 17 Pro Max 12 GB`)**, **AMD `Vulkan` (`Ryzen 3400GE + Vega 11`)**, and **Pure `AVX2` CPUs (`Xeon`, `Ryzen`)**.

- **Main `100% Apache-2.0` Model Hub (Hugging Face):** [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B)
- **Official Unmodified Base Weights:** [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (`Apache-2.0`) · [Q4_K_M-LCO-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF)
- **Hardware-Specific Deployment Repos:** [Jetson Orin 8 GB](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K) · [MacBook Air M1 8 GB](https://github.com/punal100/MiniCPM5-Mac-M1-8GB) · [iPhone 17 Pro Max 12 GB](https://github.com/punal100/MiniCPM5-iPhone17PM-12GB) · [iOS SwiftUI App](https://github.com/punal100/MiniCPM5-iOS-App) · [AMD Vega 11 Vulkan](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) · [Quadro P600 2 GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB) · [3-Way Hybrid Multi-GPU](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600)
- **Reproducible Training & Dataset Audits:** [`docs/PHASE11_TRAINING_RECIPE.md`](docs/PHASE11_TRAINING_RECIPE.md) · [`docs/HF_RL_DATASETS_SPEC.md`](docs/HF_RL_DATASETS_SPEC.md) · [`benchmarks/EXPERIMENT_LOG.md`](benchmarks/EXPERIMENT_LOG.md)

---

## 1. Model Landscape: Why `MiniCPM5-15B-A2.5B`?

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/model_landscape_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/model_landscape_comparison_light.png">
    <img src="assets/model_landscape_comparison_light.png" alt="Model Landscape: Base Intelligence Density vs Memory Footprint" width="100%">
  </picture>
</p>

### Full-Precision (BF16) Published Benchmarks vs. Peer & 2× Larger Models

*All scores below are official published BF16 evaluations with unconstrained thinking budgets, cited directly from each model's Hugging Face model card (for apples-to-apples 4-bit edge-budget results, see Section 3).*

| Model | Total / Active Params | BF16 Size *(4-Bit Est.)* | Fits `8 GB` RAM? | AIME 2025 | AIME 2026 | HMMT Feb '26 | LiveCodeBench v6 | GPQA Diamond | MMLU-Pro | SWE-Bench Verified | 36-Bench Avg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MiniCPM5-15B-A2.5B`** *(our base)* | **`15B` / `2.5B`** MoE | `28.0 GiB` (**`8.5 GiB`**) | **Yes** (`6.7 GiB` peak) | **`97.3`** | **`95.8`** | **`90.0`** | `82.1` | `84.4` | `83.5` | `68.4` | **`64.4`** |
| *Same / Similar-Size Models (`4B–12B`)* | | | | | | | | | | | |
| `Qwen3.5-9B` | `9B` / `9B` Dense | `~18 GiB` (`~5.5 GiB`) | Yes | `86.3` | `87.9` | `71.6` | `65.1` | `80.6` | `81.6` | `59.8` | `53.7` |
| `Gemma 4 12B` | `12B` / `12B` Dense | `~24 GiB` (`~7.5 GiB`) | Tight | `81.9` | `82.1` *(77.5†)* | `63.8` | `72.0` | `75.3` *(78.8†)* | `77.2` | `44.2` | `51.9` |
| `Gemma 4 E4B` | Edge Multimodal | `~16 GiB` (`~5 GiB`) | Yes | — | `42.5`† | — | `52.0`† | `58.6`† | `69.4`† | — | — |
| *~2× Larger MoE Models (`26B–35B`)* | | | | | | | | | | | |
| `Gemma 4 26B-A4B` | `26B` / `3.8B` MoE | `48.1 GiB` (`~15 GiB`) | No (`16+ GB`) | `88.3` | `87.5` *(88.3†)* | `76.0` | `76.0` *(77.1†)* | `79.2` *(82.3†)* | `83.9` *(82.6†)* | `58.4` | `55.1` |
| `Qwen3-30B-A3B` *(Thinking-2507)* | `30B` / `3B` MoE | `~60 GiB` (`~18 GiB`) | No (`24+ GB`) | `85.0`§ | — | — | `66.0`§ | `73.4`§ | `80.9`§ | — | — |
| `Qwen3.5-35B-A3B` | `35B` / `3B` MoE | `~70 GiB` (`~20 GiB`) | No (`24+ GB`) | `91.9` | `91.7` | `78.0` | `74.5` | `84.5` | `85.0` | `66.4` | `58.7` |
| `Qwen3.6-35B-A3B` | `35B` / `3B` MoE | `~70 GiB` (`~20 GiB`) | No (`24+ GB`) | `92.3` | `89.2` | `80.9` | `73.0` | `84.1` | `84.7` | `67.8` | `59.9` |
| `Qwen4-35B-A3B` *(Dec 2026)* | `35B` / `3B` MoE *(+20B n-gram)* | `105.8 GiB` *(split `~16–20 GiB`)* | No (`24+ GB`) | — | — | — | — | `86.9`‡ | — | *DeepSWE `61.8`*‡ | *NL2Repo `51.7`*‡ |
| *~2× Larger Dense Models (`27B–31B`)* | | | | | | | | | | | |
| `Gemma 3 27B` *(no think)* | `27B` / `27B` Dense | `~54 GiB` (`~16 GiB`) | No (`24+ GB`) | — | `20.8`† | — | `29.1`† | `42.4`† | `67.6`† | — | — |
| `Gemma 4 31B` | `31B` / `31B` Dense | `58.3 GiB` (`~18 GiB`) | No (`24+ GB`) | — | `89.2`† | — | `80.0`† | `84.3`† | `85.2`† | — | — |
| `Qwen3.5-27B` | `27B` / `27B` Dense | `~54 GiB` (`~16 GiB`) | No (`24+ GB`) | `92.3` | `93.1` | `81.4` | `81.9` | `85.8` | **`85.8`** | `70.2` | `63.2` |
| `Qwen3.6-27B` | `27B` / `27B` Dense | `~54 GiB` (`~16 GiB`) | No (`24+ GB`) | `92.9` | `94.4` | `84.5` | `79.4` | `84.2` | `85.7` | **`70.7`** | `63.0` |
| `Qwen3.8-27B` *(Dec 2026)* | `27B` / `27B` Dense | `~54 GiB` (`~16 GiB`) | No (`24+ GB`) | — | — | — | **`90.3`**§ | **`89.2`**§ | — | *SWE-Pro `61.7`*§ | *NL2Repo `42.3`*‡ |

*Sources: Primary 36-benchmark columns from OpenBMB's official `MiniCPM5-15B-A2.5B` model card; `†` Google DeepMind `Gemma 4` model cards; `‡` Alibaba `Qwen4-35B-A3B` model card; `§` Alibaba `Qwen3-30B-A3B-Thinking-2507` and `Qwen3.8-27B` model cards.*

---

## 2. Precision Ladder: BF16 vs. 8-Bit vs. 4-Bit Looped 34L vs. 3-Bit / 2-Bit

Compressing `MiniCPM5-15B-A2.5B` from `28.0 GiB` BF16 to `4-bit` unlocks `8 GB` edge boards, laptops, phones, and pure CPUs — but **stock 4-bit suffers sharp reasoning collapse and overthinking loops under practical token budgets**. Our reversible `5.47 MiB` Looped 34-Layer adapter + `16 MiB` FP16 shared-expert overlay closes that gap without mutating base `.gguf` weights.

| Precision & Stack | Disk Size | Min RAM / Hardware | Verified Speed (8 GB Jetson / Vega 11 / RTX 3090 Ti) | Quality Summary (Verified Measurements) |
| :--- | :---: | :---: | :---: | :--- |
| **Original BF16** *(unquantized)* | `27.95 GiB` | `32+ GB` GPU | Datacenter multi-GPU | Official unconstrained ceiling (`97.3` AIME '25, `82.1` LCB v6, `64.4` 36-bench avg). |
| **8-Bit (`Q8_0` / INT8)** *(stock 28L)* | `14.87 GiB` | `16–24 GB` *(or slow NVMe)* | `3.64` Jetson | `3.7×` slower than 4-bit on `8 GB` Jetson; `12/16 (75.0%, 6.3% loops)`. Looped 8-bit eliminates loops (`0%`). |
| **Stock 4-Bit (`Q4_K_M`, 28 layers)** | `8.56 GiB` | **`8 GB`** | `13.4` / `10.85` / `175+` tok/s | `34/42` local; **`8.1%`** 4-Olympiad avg & **`55%` SimpleQA hallu** at `700`-tok cap; **`54%` loops** on AMD `hfval100`. |
| **Ours: 4-Bit Looped 34L `Apache-2.0` (`s0240` / `spsa_v1`)** *(Commercial Default)* | **`8.58 GiB`** *(+`22 MiB`)* | **`8 GB`** *(CUDA / Metal / Vulkan / CPU)* | **`9.78`** / **`9.76`** / **`155+`** tok/s | **100% Commercial-Clean `Apache-2.0`:** **`41/42` (`12/12M, 10/10C, 12/12H, 0% cyc`) + `37/48` + `17/32 v4_dev32`** on AMD Vega 11; **`40/42`** (`10/10C, 8/8R`) on Mac M1; **`40/42`** on Jetson; beats `v1.1` head-to-head on both `700`-tok (`185–190` vs `181/254`) and `4K` (`29–30` vs `27/47`) gates! |
| **Ours: 4-Bit Looped 34L `v1.1`** *(Research Preview, `CC-BY-NC-4.0`)* | **`8.58 GiB`** *(+`22 MiB`)* | **`8 GB`** | **`9.78`** / **`9.63`** / **`155+`** tok/s | Sweeps stock 4-bit **`11–0–1`** on 12 public zero-overlap benchmarks at `700`-tok cap (**`2.90×`** Olympiads, **`-29.0 pp`** hallu); **wins `4/7` at `4K` cap**. *(Non-Commercial Research Only; see [Licenses](#licenses--attribution).)* |
| **Ours: 3-Bit Looped (`Q3_gud` + FP16 overlay)** | `6.37 GiB` | **`8 GB`** | `10.78` / `10.63` / — tok/s | `39/42 (92.9%)` across Jetson, Mac M1 & AMD; `66/100` unseen on Jetson; `0%` loops. |
| **Ours: 2-Bit Speed Tier (`IQ2_M` + DSpark draft)** | `5.65 GiB` | **`8 GB`** *(0% NVMe)* | **`23.75` (`36.85` pk)** Jetson | Speed-prioritized tier (`36/42 = 85.7%`, `61/100` unseen, `0%` loops). |

---

## 3. Controlled Benchmarks — Commercial-Clean `Apache-2.0` (Stage 4) & Zero-Overlap Blind Vault

### A. Stage 4 — 100% Commercial-Clean `Apache-2.0` Lineage (`Terminal-RSI`, Zero NC Data)

All Stage 4 adapters initialize strictly from `Apache-2.0` `spsa_v1.loopbin` + unmodified `openbmb/MiniCPM5-15B-A2.5B` and train exclusively on verified commercial-permissive datasets (`Apache-2.0` / `MIT` / `CC-BY-4.0` / `ODC-BY` + in-house synthetic, `0.0%` Blind Vault overlap).

**Head-to-Head Dual-Budget Evaluation (`NVIDIA RTX 3090 Ti`, greedy `T=0.0`, identical servers):**

| Adapter (`5.47 MiB` `.loopbin` v2) | License | `Short-Cap 254` (`tb=700`) | `hfval100` | `v4_dev32` (`IF / Syn / Tool`) | `hfval48` | `Full-42` | `Long-Cap dev48` (`tb=4096`) |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `v1.1` (`rc1_opsd_r16_s400`) *(NC Research Ref)* | `CC-BY-NC-4.0` | `181/254` | `67/100` | `16/32` (`11/12, 1/10, 4/10`) | `33/48` | `41/42` | `27/47 (57.4%, cyc=14)` |
| **`spsa_v1_loopv2` (Clean Step-0)** | **`Apache-2.0`** | **`190/254` (`+9`)** | **`75/100`** | `14/32` (`9/12, 1/10, 4/10`) | `37/48` | `41/42` | **`30/47 (63.8%, cyc=9)`** |
| **`minicpm5_loop_a2_c1_s0240`** *(Cycle-1)* | **`Apache-2.0`** | **`185/254` (`+4`)** | `69/100` | **`16/32`** (`10/12, 1/10,` **`5/10`**) | **`39/48` (`+6`)** | `41/42` | **`29/47 (61.7%, +2)`** |

**Live Cross-Silicon Edge Verification of Commercial-Clean `Apache-2.0` (`s0240` & `Step-0`):**
- **AMD Ryzen 3400GE + Vega 11 (`Vulkan`):** `s0240` hits **`41/42 (97.6%: 12/12M, 10/10C, 12/12H, 0% cyc, 9.76 tok/s)`** · **`37/48 (77.1%, 24/28 coding, 0 timeouts)`** · **`17/32 (53.1% v4_dev32: 9/12 IF, 7/10 Tool-JSON!)`** · **`32/32 (100%, 0 cyc)`** budget scaling!
- **Apple MacBook Air M1 (`8 GB Metal`):** `s0240` hits **`40/42 (95.2%: 10/10C, 12/12H, 8/8R, 0% cyc, 3.38 tok/s)`**; `Step-0` hits `40/42`, `23/32` honesty (`0%` false refusals), `14/32` `v4_dev32`, `32/32` budget scaling.
- **NVIDIA Jetson Orin Nano Super (`8 GB CUDA`):** `Step-0` hits **`40/42 (95.2%: 10/10C, 12/12H, 8/8R, 0% cyc, 3.02 GiB peak RAM, 58.0 °C)`**.
- *(Stage 4 Cycle-3 `Terminal-RSI` trained on `1,014` clean signals across all 10 families is currently completing strict Dual-Gate & One-Shot Sealed Blind Vault — the promoted `v2.0` winner will publish directly to [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B).)*

### B. One-Shot Sealed Blind Vault (`12` Zero-Overlap External Benchmarks, `1.5K` & `4K` Caps)

*Evaluated post-freeze (`4,452` total evals, `0` timeouts, greedy `T=0.0`, `0.0%` training overlap; public `ZebraLogicBench` excluded due to redacted `"???"` ground-truth cells; `v1.1` is our Stage 3 `CC-BY-NC-4.0` research baseline establishing the looped architecture ceiling prior to Stage 4 `Apache-2.0` Cycle-3 promotion):*

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/blind_vault_rc1_1k5_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/blind_vault_rc1_1k5_light.png">
    <img src="assets/blind_vault_rc1_1k5_light.png" alt="Zero-Overlap Public Benchmarks at 700-Token Edge Budget" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/blind_vault_rc1_4k_fleet_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/blind_vault_rc1_4k_fleet_light.png">
    <img src="assets/blind_vault_rc1_4k_fleet_light.png" alt="Extended 4K Reasoning Scaling and Cross-Silicon Portability" width="100%">
  </picture>
</p>

| Zero-Overlap Benchmark (`N`) | Stock 28L (`700` / `4K` cap) | Looped 34L RL-Only (`700` / `4K`) | **Looped 34L `v1.1` (`700` / `4K`)** |
| :--- | :---: | :---: | :---: |
| **`AIME 2025`** (`30`) | `20.0%` / `46.7%` | `33.3%` / `43.3%` | **`36.7%`** / **`50.0%`** |
| **`AIME 2026*`** (`30`, post-cutoff) | `3.3%` / **`56.7%`** | `23.3%` / `40.0%` | **`30.0%`** / `36.7%` |
| **`HMMT Feb 2025`** (`30`) | `3.3%` / `46.7%` | **`13.3%`** / `36.7%` | **`13.3%`** / **`53.3%`** |
| **`HMMT Feb 2026*`** (`33`, post-cutoff) | `6.1%` / `27.3%` | **`15.2%`** / `24.2%` | **`15.2%`** / **`30.3%`** |
| **`MATH-500`** (`100`) | `66.0%` / **`83.0%`** | **`75.0%`** / `76.0%` | `71.0%` / `82.0%` |
| **`HumanEval+`** (`164`) | `68.3%` / **`81.7%`** | **`75.0%`** / `80.5%` | `73.8%` / `81.1%` (`-2` loops) |
| **`MBPP+`** (`100`) | `72.0%` / `83.0%` | **`83.0%`** / `82.0%` | **`83.0%`** / **`86.0%`** |
| **`Google IFEval`** / **`Multi-IF`** (`150` / `60`, `700` cap) | `78.0%` / `35.0%` | **`82.0%`** / **`41.7%`** | `78.7%` / `36.7%` |
| **`CoCoNot Orig`** / **`Contrast`** (`100` / `100`, `700` cap) | `16.0%` / `90.0%` | **`21.0%`** / **`94.0%`** | `16.0%` / `93.0%` |
| **`SimpleQA-Verified`** Non-Hallucination (`100`, `700` cap) | `45.0%` (`55%` hallu) | `73.0%` (`27%` hallu) | **`74.0%` (`-29.0 pp` hallu)** |

---

## 4. Hardware Deployment Repositories & Verified Speed Matrix (`tok/s`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fleet_cross_device_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/fleet_cross_device_light.png">
    <img src="assets/fleet_cross_device_light.png" alt="Cross-Architecture Edge Fleet Verification" width="100%">
  </picture>
</p>

Each hardware target lives in its own dedicated companion repository and shares the **exact same mathematical model stack** from this main repository and [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B):

| Hardware Target & Backend | 4-Bit Looped Decode (`tg`) | Peak / Multi-Slot | Verified Accuracy Highlights | Dedicated Hardware Repo |
| :--- | :---: | :---: | :--- | :--- |
| **NVIDIA RTX 3090 / 3090 Ti (24 GB CUDA)** | **`155.7–157.9 tok/s`** | **`~600+ agg`** (12 slots) | `42/42`, `39/48`, `75/100`, `23/32` honesty, full Blind Vault | *(this repo — standard `-ngl 99`)* |
| **NVIDIA A100 (40 GB CUDA)** | **`69.0 tok/s`** *(light slot)* | **`~180 agg`** (12 slots) | Full-VRAM `34L` Looped rollout & eval engine | *(this repo — standard `-ngl 99`)* |
| **NVIDIA Tesla T4 (16 GB CUDA)** | **`53.57 tok/s`** | **`~119 agg`** (6 slots) | `42/42`, `39/48`, `74/100`, `24/32` honesty (`9.5 GiB` VRAM) | *(this repo — standard `-ngl 99`)* |
| **NVIDIA RTX 3060 Ti (8 GB CUDA + RAM)** | **`38.9–47.6 tok/s`** | `~71 agg` (`-np 6`) | `41–42/42`, `38/48`, `74/100`, `23/32` honesty (`6.5 GiB` VRAM) | *(this repo — `--n-cpu-moe 12`)* |
| **NVIDIA Jetson Orin Nano Super (8 GB CUDA)** | **`9.78 tok/s`** *(IQ2+DSpark: **`23.75`**)* | **`36.85 tok/s`** (IQ2) | **`40–42/42`**, **`37/48`**, `22–23/32` honesty, **`512K` ctx** (`7.09 GiB`) | [MiniCPM5-Jetson-Orin-Looped-512K](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K) |
| **Apple iPhone 17 Pro Max (12 GB Metal 4)** | **`7.46–8.13 tok/s`** *(IQ2: `15.3`)* | **`25.77 tok/s`** (IQ2) | **`41/42 (0% loops)`**, `39/48`, `69/100` (`5.68 GiB` peak) | [MiniCPM5-iPhone17PM-12GB](https://github.com/punal100/MiniCPM5-iPhone17PM-12GB) · [iOS App](https://github.com/punal100/MiniCPM5-iOS-App) |
| **Apple MacBook Air M1 (8 GB Metal)** | **`3.38–5.26 tok/s`** *(Q3: `7.10`, IQ2: `7.96`)* | **`12.81 tok/s`** (IQ2) | **`40–41/42`**, `39/48`, **`72/100`**, **`23/32`** honesty, `0` swap | [MiniCPM5-Mac-M1-8GB](https://github.com/punal100/MiniCPM5-Mac-M1-8GB) |
| **AMD Ryzen 3400GE + Vega 11 (16 GB Vulkan)** | **`9.57–9.77 tok/s`** *(Q3: `10.63`)* | `10.81 tok/s` | **`41–42/42`**, **`37–38/48`**, `71–74/100`, **`17/32 v4_dev32`** | [MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) |
| **AMD Ryzen 3400GE + Quadro P600 (2 GB CUDA)** | **`10.46 tok/s`** *(28L hybrid)* | `11.05 tok/s` | **`41/42`**, **`37/48`**, **`70/100`** in only **`727 MiB`** VRAM | [MiniCPM5-QuadroP600-2GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB) |
| **3-Way Hybrid (CPU + Vega 11 + P600)** | **`9.35 tok/s`** | `11.16 tok/s` | `38/42`, `34/48`, `0%` loops (`966 MiB` P600 VRAM) | [MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600) |
| **Pure Server CPU (`Intel Xeon E5-2697A v4`, `-t 4`)** | **`11.70 tok/s`** (`0 MiB` VRAM!) | `18.65` pp | Zero-VRAM `AVX2+FMA` MoE sidecar (`~9.8 GiB` RAM) | *(this repo — `-ngl 0 -t 4`)* |
| **Pure Desktop CPU (`AMD Ryzen 3400GE`, `-t 8`)** | **`7.76 tok/s`** (`0 MiB` VRAM!) | `15.60` pp | `14/16` Quick-16, `0%` loops, pure DDR4-2133 AVX2 | *(this repo — `-ngl 0 -t 8`)* |

---

## 5. `512K` Tiered KV Cache & Memory Scaling

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/context_512k_scaling_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/context_512k_scaling_light.png">
    <img src="assets/context_512k_scaling_light.png" alt="512K Context Scaling with Two-Tier Compressed KV Cache" width="100%">
  </picture>
</p>

| Context Length | Prefill Speed (`8 GB` CUDA Edge) | Cold Snapshot Reload | Peak RAM | NVMe KV File | Needle-in-a-Haystack Recall |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`10K`** (`10,240`) | `90.2–144.6 tok/s` | **`75.8 ms`** | `6.66 GiB` | `184 MiB` | **`6/6` (100%)** live & cold reload |
| **`32K`** (`32,837`) | **`124.6–126.6 tok/s`** | — | `6.55 GiB` | `577 MiB` | **`3/3` (100%)** |
| **`128K`** (`131,109`) | `81.7 tok/s` | — | `6.71 GiB` | `2.25 GiB` | **`3/3` (100%)** core recall |
| **`256K`** (`262,107`) | `55.6 tok/s` | — | `6.88 GiB` | `4.50 GiB` | `1/3` exact (`90%` depth) |
| **`512K`** (`512,006`) | `34.2 tok/s` | **`2.81 s`** | **`7.09 GiB`** | `8.77 GiB` | **0 OOM** (`310 ms` snapshot save) |

---

## 6. Unified 6-Layer Architecture & Engineering Roadmap

| Layer | Component | Cross-Platform Details |
| :---: | :--- | :--- |
| **1** | **Unmodified 4-Bit Base (`Q4_K_M` / `Q4_K_M-LCO`)** | Bit-exact identical quantized weights (`8.49–8.56 GiB`). `Q4_K_M-LCO` adds 4 KB direct-I/O packing + `LES 1.0` prefetch heads for `≤8–12 GB` edge devices; `≥16 GB` hosts load standard `Q4_K_M`. |
| **2** | **16-Bit Shared-Expert Overlay (`+16 MiB`, `L20..27`)** | Identical `.f16ovl` binary across CUDA, Metal, Vulkan, and CPU (`engines/patches/minicpm5-wsp.h`). |
| **3** | **34-Layer Looped Core (`L12..L17` × 2)** | Repeats middle MoE layers twice with zero extra KV RAM, per-token entry/exit gates, grouped RMSNorm, unclamped Pass-2 routing deltas, post-`</think>` dual-coda LoRA, think-only early exit, empty-answer guard, and per-sequence `seq_states[64]` (`engines/patches/minicpm5-loop.h`). |
| **4** | **Adaptive Sidecar Capacity (`r=16` `5.47 MiB` → Conditional `O-LoRA r=64`)** | Both `r=16` and `r=64` (`20.85 MiB`) are cross-silicon verified; higher-rank expansion promotes strictly on dual-budget (`700` + `4K`) gate wins. |
| **5** | **Commercial-Clean `Apache-2.0` Post-Training (`Terminal-RSI`)** | Decontaminated (`0.0%` Blind Vault overlap) multi-budget `700` + `4K` RL & on-policy self-distillation (`looped/`, `docs/PHASE11_TRAINING_RECIPE.md`). |
| **6** | **Compressed & Tiered `512K` KV (`--kvq`)** | `K2V1` compressed KV + `0 MiB`-RAM NVMe Tier-2 backing store with sub-second snapshots (`CUDA`-verified; Metal/Vulkan use standard `Q8_0` KV). |

### Stage-by-Stage Engineering Roadmap

| Stage | Milestone | Status |
| :---: | :--- | :---: |
| **Stage 1–2** | Zero-copy edge runtime, NVMe streaming, 34-Layer Looped Core (`seq_states[64]`), `+16 MiB` FP16 overlay, CUDA `512K` `--kvq` | **Completed** |
| **Stage 3** | Rank-16 Looped `v1.1` (`5.46 MiB`, `CC-BY-NC-4.0` Research Preview) — `11–0–1` vs. stock 4-bit at `700` cap, `4/7` wins at `4K` cap | **Completed** |
| **Stage 4** | **100% Commercial-Safe `Apache-2.0` Multi-Budget `4K` Recursive Self-Improvement (`Terminal-RSI`, Cycle-1 `s0240` verified + Cycle-3 `v2.0` in Dual-Gate)** | **Active** |
| **Stage 5** | Lossless speculative decoding (`FlashHead + LoopD`, GPU-side `DSpark` Markov + argmax) & per-expert VRAM caching *(secondary speed track)* | **Planned** |
| **Stage 6** | Metal/Vulkan `--kvq` port, Pass-2 sparse KV reuse at `128K–512K`, and multi-turn agentic training | **Planned** |

---

## 7. Quick Start (Cross-Platform Build & Serve)

```bash
# 1. Clone this core repo & pinned llama.cpp-omni engine commit
git clone https://github.com/punal100/MiniCPM5-Looped-512K.git
git clone https://github.com/tc-mb/llama.cpp-omni.git
cd llama.cpp-omni && git checkout 7bee43349f06c1ba979b1e36fb2a3e914ae24ab0

# 2. Apply our Looped 34L + FP16 Overlay + Tiered 512K KV engine patches
git apply ../MiniCPM5-Looped-512K/engines/patches/minicpm5-jetson-full.patch
cp ../MiniCPM5-Looped-512K/engines/patches/minicpm5-loop.h src/models/
cp ../MiniCPM5-Looped-512K/engines/patches/minicpm5-wsp.h  src/models/
cp ../MiniCPM5-Looped-512K/engines/patches/minicpm5-moe.cpp src/models/
cp ../MiniCPM5-Looped-512K/engines/patches/llama-context.cpp src/

# 3. Build (CUDA example; see companion hardware repos for Metal / Vulkan / iOS)
cmake -B build-cuda -G Ninja -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target llama-server -j

# 4. Download unmodified Apache-2.0 base GGUF + Apache-2.0 looped adapter & FP16 overlay
#    Base:     https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF
#    Adapters: https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B

# 5. Serve 34-Layer Looped MiniCPM5-15B-A2.5B on :8080 (add -ngl 0 -t 4 for pure CPU!)
LLAMA_MINICPM5_LOOP_ADAPTER=/path/to/minicpm5_loop_a2_c1_s0240.loopbin \
LLAMA_MINICPM5_F16_OVERLAY=/path/to/ovl_set1_shexp20_27_bf16.f16ovl \
LLAMA_MINICPM5_THINK_BUDGET=700 \
LLAMA_MINICPM5_ANTI_EMPTY_ANS=1 \
./build-cuda/bin/llama-server \
  -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 8192 --min-p 0 --jinja --port 8080

# 6. Run the deterministic 42-task verification suite
python3 ../MiniCPM5-Looped-512K/benchmarks/eval_suite.py --suite full --exp-id verify --max-tokens 1024
```

For turnkey hardware-specific scripts (`8 GB` Jetson, `8 GB` Mac M1, `12 GB` iPhone 17 Pro Max, `AMD Vega 11`, `2 GB` Quadro P600, or `3-Way Hybrid`), see the dedicated companion repositories in [Section 4](#4-hardware-deployment-repositories--verified-speed-matrix-toks).

---

## Licenses & Attribution

- **This Repository & Main Hugging Face Hub ([`punalmanalan/MiniCPM5-Looped-15B-A2.5B`](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B)):** **[Apache License 2.0](LICENSE)** (100% commercial-safe code, engine patches, FP16 overlays, `spsa_v1.loopbin`, and Stage 4 `minicpm5_loop_a2_c1_s0240.loopbin` / upcoming Cycle-3 `v2.0`).
- **Base Model:** [OpenBMB `MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0).
- **Inference Engine & Two-Tier KV Cache:** [`tc-mb/llama.cpp-omni`](https://github.com/tc-mb/llama.cpp-omni) / [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT) and [`JetBrains-Hardware/llama.cpp`](https://github.com/JetBrains-Hardware/llama.cpp) (`--kvq`, MIT, Stanislav Erokhin & Vladimir Sotnikov).
- **Legacy Research-Only Artifacts (`CC-BY-NC-4.0`, Non-Commercial Research Only):** Earlier Stage 3 checkpoints (`v1.1` `minicpm5_loop_rc1_opsd_r16_s400.loopbin`, `jetson_stageb_v1.loopbin`, `rlvr_v1.loopbin`) remain archived strictly in [`punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters`](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters) for research reproducibility only and are **not** included in the new `Apache-2.0` hub.
