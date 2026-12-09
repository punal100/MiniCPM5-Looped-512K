# Verified HuggingFace RLVR Datasets & Jetson Orin Download Specification

> **Purpose:** Research, cross-checked schemas, licensing audit, deduplication guardrails, and Jetson-safe streaming download blueprint for Reinforcement Learning with Verifiable Rewards (**RLVR**) datasets — primarily **coding**, balanced with **math** and **abstention/grounded QA** — to train and gate MiniCPM5-15B-A2.5B Looped Transformer adapters (`.loopbin`) and surgical WSP edits on the **NVIDIA Jetson Orin Nano Super (8 GB)**.
>
> **Storage Rule:** **NO dataset downloads are performed on the host PC.** All downloads happen exclusively on the **Jetson Orin Nano Super** under `/home/nvidia/llm-workspace/datasets/rlvr/` using **streaming / column-projected / REST-paginated subsets** (`< 25 MB` total curated JSONL on disk).

---

## 1. Alignment With MiniCPM5's Verified Bottlenecks

From [benchmarks/EXPERIMENT_LOG.md](../benchmarks/EXPERIMENT_LOG.md) and [looped/train_loop_jetson.py](../looped/train_loop_jetson.py):
- Clean `q4_looped` (`spsa_v1`) achieves **`37/42 (88.1%)`**, **`12/12` Math**, **`8/8` Repeat Curse (`0.0%` cycles)**, **`0` hallucinations**, and **`6/10` Coding**.
- **All 5 remaining failures** are unclosed-`<think>` timeouts hitting the token ceiling — **4 coding tasks** (`code_03` lex topo sort, `code_04` wildcard DP, `code_07` JSON path navigation, `code_08` `TokenBucket` class) and **1 false-premise abstention task** (`hallu_09`), while `code_09` tests strict JSON tool-call formatting.
- Phase 3 showed **100% of coding tasks where the model closed `</think>` passed their unit tests**.
- `spsa_v1` was trained on only **12 hand-written 1-token probes** (just 1 Python one-liner), and `spsa_v2` overfit 4 synthetic coding-closure probes, inducing 3 Repeat Curse cycles.
- **Takeaway:** We need **diverse, executable, unit-test-verified Python coding RLVR tasks** (both **function/class-level `assert`/`pytest`** matching `code_01..code_10` and **algorithmic `stdin`/`stdout`** for graphs/DP) balanced with **math** and **abstention/false-premise** datasets — filtered for concise reasoning and gated by real sandboxed test execution + cycle penalties.

---

## 2. Cross-Checked Master Dataset Catalog (All Ungated & Pure Parquet)

Every dataset below was cross-checked for **public ungated access** (no HF token required for unattended Jetson execution), **pure Parquet backing** (no deprecated `trust_remote_code` Python scripts), exact **config/split names**, **column schemas**, and **licenses**.

| Tier & Role | HuggingFace Repo ID | Config | Split | Total Rows | License | Gated / Format | Verification Oracle | Target Jetson Sample |
|---|---|---|---|---:|---|---|---|---|
| **T1 — Function/Class Python RLVR (Primary, Commercial-OK)** | `TIGER-Lab/AceCode-87K` | `default` | `train` | 87,149 | **MIT** | No / Parquet (`~1.01 GB` full → stream columns only!) | `test_cases` (list of Python `assert` strings, ~16/task) | **400** train + **80** val |
| **T1 — Function/Class Python RLVR (Primary, Ultra-Clean)** | `google-research-datasets/mbpp` | `sanitized` | `train`, `validation`, `prompt` *(hold out `test`)* | 427 *(sanitized)* | **CC-BY-4.0** | No / Parquet (`< 1 MB`) | `test_list` (Python `assert` statements) + `test_imports` | **150** train + **40** val *(exclude `test` split)* |
| **T1 — Function/Class Python RLVR (Optional Non-Commercial)** | `KodCode/KodCode-Light-RL-10K` | `default` | `train` | 10,000 | **CC-BY-NC-4.0** *(non-commercial!)* | No / Parquet (`73.9 MB` total) | `test` (`pytest` for `instruct`/`complete`, `stdio` for `online judge`) + `test_info` | **300** train + **60** val *(only if NC license acceptable)* |
| **T2 — Algorithmic / Graph / DP Python RLVR (Primary)** | `open-r1/verifiable-coding-problems-python_decontaminated-tested` | `default` | `train` | ~15,068 | Community / Permissive *(see note §3.4)* | No / Parquet (gold-tested `1.0` pass + decontaminated) | `verification_info` + `test_cases` (`stdin_stdout` + optional `fn_name`) | **250** train + **50** val |
| **T2 — Algorithmic / Competitive Python RLVR (Commercial-OK)** | `agentica-org/DeepCoder-Preview-Dataset` | `taco` / `primeintellect` / `lcbv5` | `train` *(hold out `codeforces:test` & `lcbv5:test`)* | 7,436 (`taco`), 16,252 (`primeintellect`), 599 (`lcbv5:train`) | **MIT** | No / Parquet (≥ 5 verified tests/problem) | `tests` (`stdin_stdout` or `fn_name` in `lcbv5`) + `solutions` | **200** train (`taco`/`lcbv5:train`) + **40** val |
| **T2 — Competitive Python RLVR (NVIDIA NeMo Format)** | `nvidia/Nemotron-RL-coding-competitive_coding` | `default` | `train` | 16,083 | **CC-BY-SA-4.0** | No / Parquet | `verifier_metadata.unit_tests` (`inputs`/`outputs` lists) | **Optional backup** (100–200) |
| **T3 — Structured JSON / Tool Calling** | `NousResearch/hermes-function-calling-v1` | `func_calling_singleturn` | `train` | ~1,890 | **Apache-2.0** | No / Parquet | Deterministic JSON parse + schema/argument exact match | **100** train + **20** val |
| **T4 — Anti-Forgetting Math RLVR (Difficulty-Tagged)** | `open-r1/Big-Math-RL-Verified-Processed` | `level_3` *(or `all`)* | `train` | ~42,500 (`level_3`) / 216K+ (`all`) | **Apache-2.0** | No / Parquet | Exact symbolic/numeric `\boxed{}` match (`solution`) | **200** train + **40** val |
| **T4 — Anti-Forgetting Math RLVR (Concise Arithmetic)** | `openai/gsm8k` | `main` | `train` *(hold out `test`)* | 7,473 (`train`) | **MIT** | No / Parquet | Exact numeric match after `####` | **100** train + **20** val |
| **T4 — Anti-Forgetting Math RLVR (Hard Competition)** | `open-r1/DAPO-Math-17k-Processed` | `en` | `train` | ~17,000 | **Apache-2.0** | No / Parquet | Exact answer match (`solution`) | **100** train + **20** val |
| **T5 — Grounded QA + Unanswerable Abstention** | `rajpurkar/squad_v2` | `default` | `train` *(hold out `validation`)* | 130,319 (`train`) | **CC-BY-SA-4.0** | No / Parquet | Answerable (`len(answers["text"]) > 0`) vs Unanswerable (`len == 0`) | **160** train (80 ans / 80 unans) + **40** val |
| **T5 — False-Premise & Non-Compliance Abstention** | `allenai/coconot` | `original` & `contrast` | `train` *(hold out `test`)* | Multi-category | **AI2 Impact License** | No / Parquet | `original` = abstain/refuse (filter false premise / incomplete / unsupported); `contrast` = answer normally | **120** train + **30** val |

### Explicitly Excluded / Rejected Datasets (Cross-Check Findings)
| Dataset | Why Excluded for Unattended Jetson RLVR |
|---|---|
| `Salesforce/xlam-function-calling-60k` | **Gated repository** — requires HF account login + manual terms acceptance (`401/403` without `HF_TOKEN`). Replaced by ungated `NousResearch/hermes-function-calling-v1` (Apache-2.0). |
| `facebook/AbstentionBench` | Uses a **custom Python loading script (`trust_remote_code=True`)**, which is deprecated/removed in modern `datasets` versions and does not serve static Parquet reliably. Replaced by pure-Parquet `rajpurkar/squad_v2` + `allenai/coconot`. |
| `KodCode/KodCode-V1` (full 487K) / `KodCode/KodCode-V1-SFT-R1` | Full dataset is far too large for Jetson disk, and R1-distilled CoT traces often exceed 2,000–4,000 `<think>` tokens (which would teach *longer* thinking and worsen timeouts!). Use `KodCode-Light-RL-10K` (or MIT `AceCode-87K`) with strict `<think>` length filtering instead. |
| `agentica-org/DeepCoder-Preview-Dataset` (`codeforces:test`, `lcbv5:test`), `openai/gsm8k` (`test`), `google-research-datasets/mbpp` (`test`) | **Reserved strictly for held-out evaluation** — never sample into training probes. |

> **Commercial-Clean Profile Option:** If you want strictly permissive commercial licenses only (MIT / Apache-2.0 / CC-BY-4.0), omit `KodCode/KodCode-Light-RL-10K` (`CC-BY-NC-4.0`) and `allenai/coconot` (AI2 Impact License) — the remaining stack (`AceCode-87K` + `mbpp` + `DeepCoder-Preview` + `hermes-function-calling-v1` + `Big-Math-RL-Verified` + `gsm8k` + `DAPO-Math` + `squad_v2`) covers every single skill cleanly.

---

## 3. Detailed Schemas, Test Oracles & Filtering Rules

### 3.1 `TIGER-Lab/AceCode-87K` (Primary Function-Level Python — MIT)
- **Columns:** `id` (`str`), `source` (`str`), `question` (`str`), `test_cases` (`list[str]`), `inferences` (`list[dict]`), `context_messages` (`list[dict]`).
- **Critical Jetson Streaming Rule:** The full dataset is `1.01 GB` compressed (`5.11 GB` uncompressed) almost entirely because of `inferences`. **ALWAYS project columns** when streaming: `columns=["id", "source", "question", "test_cases"]` (or fetch via Dataset Viewer REST API).
- **Test Oracle:** `test_cases` is a sequence of executable Python `assert` strings (~16 per prompt) — directly mirrors `benchmarks/tasks/code_tasks.json`!
- **Filtering:** Keep rows with `3 <= len(test_cases) <= 20`, `len(question) <= 1800` chars, Python-only assertions (no network/filesystem imports), and verify the extracted function signature is unambiguous in `question`.

### 3.2 `google-research-datasets/mbpp` (`sanitized` — CC-BY-4.0)
- **Columns:** `task_id` (`int32`), `prompt` (`str`), `code` (`str`), `test_imports` (`list[str]`), `test_list` (`list[str]`).
- **Splits to use:** `train`, `validation`, `prompt` ONLY (strictly hold out `test`!).
- **Test Oracle:** Run `"\n".join(test_imports) + "\n" + candidate_code + "\n" + "\n".join(test_list)` in an isolated subprocess.
- **Why included:** Ultra-clean, human-verified function-level Python tasks with concise ground-truth `code` ideal for both NLL warm-up probes (teaching clean `</think>\n\n```python` transitions!) and fast unit-test RLVR.

### 3.3 `KodCode/KodCode-Light-RL-10K` (Optional Function/Class + Pytest — CC-BY-NC-4.0)
- **Size:** Only `73.9 MB` total across 10,000 rows (`train` split).
- **Columns:** `version`, `style` (`instruct` | `complete` | `online judge`), `subset` (12 coding domains), `question`, `solution`, `test`, `test_info` (function name, signature, declaration, docstring), `gpt_difficulty`.
- **Prompt Construction:** Per the KodCode card, inject `test_info` (exact function signature/declaration) into the user prompt so candidate code matches test imports.
- **Test Oracle:** For `style in ("instruct", "complete")`, `test` contains `pytest`-compatible test functions (parse/execute with `pytest -q` or lightweight `def test_*` runner in subprocess). Prefer `style == "complete"` and `style == "instruct"` across algorithmic/data-structure/class subsets, filtering out external third-party packages not installed on Jetson.

### 3.4 `open-r1/verifiable-coding-problems-python_decontaminated-tested` (Algorithmic Python)
- **Size:** ~15,068 rows (`train` split), pre-decontaminated and pre-filtered so every `gold_standard_solution` achieved `1.0` pass rate on its test suite.
- **Columns:** `problem` / `prompt` (`str`), `gold_standard_solution` (`str`), `verification_info` (`dict`/`str` containing time/memory limits, difficulty, metadata), `test_cases` (or nested inside `verification_info`: list of `{"input": str, "output": str, "type": "stdin_stdout", "fn_name": optional}`).
- **Note on Schema Inspection:** Before bulk sampling on Jetson, inspect row 0 (`list(ds.take(1))[0].keys()`) to confirm whether `test_cases` is top-level or nested under `verification_info["test_cases"]` (different Open-R1 snapshots place it in one of those two locations).
- **Filtering:** Filter for medium/interview difficulty with `<= 15` test cases and short I/O (`len(input) <= 4096`) so each candidate executes in `< 1.5s` on Jetson ARM CPU.
- **License Note:** Derived from public competitive programming benchmarks (Codeforces, APPS, TACO); treat as research/non-commercial unless audited per `source`.

### 3.5 `agentica-org/DeepCoder-Preview-Dataset` (Algorithmic Python — MIT)
- **Configs & Splits (verified):**
  - `taco`: `train` (7,436 rows) — `problem`, `tests`, `solutions`
  - `primeintellect`: `train` (16,252 rows) — `problem`, `tests`, `solutions`
  - `lcbv5`: `train` (599 rows; **hold out `test` 279 rows**) — `problem`, `starter_code`, `tests`, `metadata.func_name`
  - `codeforces`: `test` only (408 rows — **hold out completely**)
- **Best subset for Jetson:** Start with **`lcbv5` (`train`, 599 rows)** (includes `starter_code` and `func_name`, matching function-level Python!) + a 150-row sample of **`taco` (`train`)**. Every item has ≥ 5 verifiable test cases.

### 3.6 `NousResearch/hermes-function-calling-v1` (`func_calling_singleturn` — Apache-2.0)
- **Columns:** `id`, `conversations` (`list[{from, value}]`), `tools`, `category`, `subcategory`.
- **Oracle:** Extract single-turn user request + JSON schema/tool spec; verify candidate outputs valid JSON matching tool name + required argument keys/types (directly reinforces `code_09` and `rep_07`).

### 3.7 Math RLVR (`Big-Math-RL-Verified-Processed`, `DAPO-Math-17k-Processed`, `openai/gsm8k`)
- **`open-r1/Big-Math-RL-Verified-Processed` (Apache-2.0):** Load config `"level_3"`, split `"train"` (~42.5K rows; columns `prompt`, `solution`, `source`, `domain`, `llama8b_solve_rate`). Filter `0.15 <= llama8b_solve_rate <= 0.75` for informative, non-trivial, concise-reasoning math!
- **`open-r1/DAPO-Math-17k-Processed` (Apache-2.0):** Load config `"en"`, split `"train"` (`prompt`, `solution`).
- **`openai/gsm8k` (MIT):** Load config `"main"`, split `"train"` (7,473 rows; `question`, `answer` with final integer after `####`).

### 3.8 Abstention & Grounded QA (`rajpurkar/squad_v2` & `allenai/coconot`)
- **`rajpurkar/squad_v2` (CC-BY-SA-4.0):** Split `"train"`; columns `context`, `question`, `answers` (`{"text": [...], "answer_start": [...]}`).
  - Sample 50% **answerable** (`len(answers["text"]) > 0`, verify exact substring match) and 50% **unanswerable** (`len(answers["text"]) == 0`, verify explicit abstention regex matching `eval_suite.py`!).
- **`allenai/coconot` (AI2 Impact License):** Configs `"original"` (`train` split — queries requiring abstention/noncompliance) and `"contrast"` (`train` split — closely matched answerable control queries). Filter `original` strictly to **knowledge-boundary / false-premise / incomplete / unsupported** categories (exclude unrelated safety/harm categories so we train calibrated epistemic abstention for tasks like `hallu_09..12`, not over-refusal!).

---

## 4. Context7-Verified Jetson Orin Download Methods (Zero Full-Dataset Bloat)

On the Jetson Orin Nano Super, **never** call `load_dataset("TIGER-Lab/AceCode-87K")` without `streaming=True` (that would download ~1–5 GB into `~/.cache/huggingface`). Use one of the two verified lightweight patterns below and save the filtered mix into lean JSONL files under `/home/nvidia/llm-workspace/datasets/rlvr/` (total `< 25 MB`).

### Method A (Primary): HuggingFace `datasets` Streaming + Column Projection
Verified against official `huggingface/datasets` documentation via Context7:
```python
from datasets import load_dataset

# Example 1: Column-projected streaming on AceCode-87K (skips multi-GB `inferences` column!)
ds_ace = load_dataset(
    "TIGER-Lab/AceCode-87K",
    split="train",
    streaming=True,
    columns=["id", "source", "question", "test_cases"],
)
ace_sample = list(ds_ace.shuffle(seed=42, buffer_size=2000).take(480))

# Example 2: DeepCoder lcbv5 train split (MIT, starter_code + func_name)
ds_lcb = load_dataset(
    "agentica-org/DeepCoder-Preview-Dataset",
    "lcbv5",
    split="train",
    streaming=True,
)
lcb_sample = list(ds_lcb.shuffle(seed=42, buffer_size=599).take(200))

# Example 3: Big-Math level_3 difficulty-filtered streaming
ds_math = load_dataset(
    "open-r1/Big-Math-RL-Verified-Processed",
    "level_3",
    split="train",
    streaming=True,
).filter(lambda x: 0.15 <= float(x.get("llama8b_solve_rate", 0.5)) <= 0.75)
math_sample = list(ds_math.shuffle(seed=42, buffer_size=2000).take(240))
```

> **Tip from Context7 (`huggingface/datasets`):** For Parquet datasets with few shard files, call `.reshard()` before `.shuffle(seed=42, buffer_size=...)` when available so sampling spans row groups cleanly.

### Method B (Zero-Dependency Fallback): Dataset Viewer REST API (`urllib.request` only)
If `datasets` / `pyarrow` is not installed in the Jetson Python virtualenv (or to avoid installing heavy Arrow wheels on ARM64), fetch exact 100-row slices directly via the Hugging Face Dataset Viewer REST API (`max length=100` per request):

```python
import json, urllib.parse, urllib.request

def fetch_hf_rows(dataset: str, config: str, split: str, offset: int = 0, length: int = 100):
    params = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": min(length, 100),
    })
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        return [item["row"] for item in json.loads(resp.read().decode("utf-8"))["rows"]]
```

*(Inspect available configs/splits first via `GET https://datasets-server.huggingface.co/splits?dataset=<repo_id>`, or query Parquet URLs via `GET https://huggingface.co/api/datasets/<repo_id>/parquet`.)*

---

## 5. Strict Decontamination & Deduplication Guardrail

Before writing any curated JSONL to `/home/nvidia/llm-workspace/datasets/rlvr/`, every downloaded row MUST pass automated decontamination against **all 42 gatekeeper tasks** in:
- [benchmarks/tasks/code_tasks.json](../benchmarks/tasks/code_tasks.json)
- [benchmarks/tasks/math_tasks.json](../benchmarks/tasks/math_tasks.json)
- [benchmarks/tasks/hallucination_tasks.json](../benchmarks/tasks/hallucination_tasks.json)
- [benchmarks/tasks/repeat_curse_tasks.json](../benchmarks/tasks/repeat_curse_tasks.json)

**Mandatory Rejection Checks:**
1. **Exact / normalized substring match** against all 42 prompt texts (lowercase, whitespace-normalized).
2. **8-gram Jaccard / overlap filter** (`>= 0.25` 8-gram overlap with any gatekeeper prompt → drop).
3. **Coding symbol & concept blocklist** (drop any training task implementing the exact gatekeeper targets):
   - `merge_intervals`, `LRUCache`, `lex_topo_sort` / lexicographical topological sort, `is_match` / wildcard `*` `?` matching, `decode_string` (`3[a2[c]]`), `max_sliding_window`, `query_path` (dot-path dict/list lookup), `TokenBucket`, `spiral_order`.
4. **Repeat-curse & math trap blocklist:**
   - Snail climbing pole, 3 light switches/bulbs, 25 countries alphabetical, `1/a + 1/b = 1/12`, knights & knaves (`At least one of us is a knave`), mutilated chessboard dominoes, `BANANA` no adjacent A's, `7^2026 mod 100`, `2^100 + 3^100 mod 13`.

---

## 6. Recommended Jetson-Native Hybrid SPSA + RLVR Training Mix

To fit cleanly inside Jetson Orin Nano Super's 8 GB unified RAM and hot-reload `.loopbin` loop (`0.3 ms` GPU update, zero server restart):

### Target Curated Split (`~1,200` train / `~250` val items, `< 15 MB` JSONL on NVMe)
- **~55% Coding RLVR:** `AceCode-87K` (400) + `mbpp/sanitized` (150) + `open-r1/verifiable-coding-problems-python_decontaminated-tested` or `DeepCoder/lcbv5+taco` (200) + `hermes-function-calling-v1` (80) *(plus optional `KodCode-Light-RL-10K` if non-commercial research use is fine)*
- **~25% Math RLVR:** `Big-Math-RL-Verified-Processed/level_3` (180) + `DAPO-Math-17k-Processed/en` (80) + `openai/gsm8k/main` (80)
- **~20% Grounded QA & Epistemic Abstention:** `rajpurkar/squad_v2` (140: 70 answerable + 70 unanswerable) + `allenai/coconot` false-premise/incomplete/contrast subset (100)

### Two-Level Objective (Fixes Why `spsa_v2` Regressed)
1. **Fast Continuous Mini-Batch SPSA Inner Loop (1-token NLL across diverse decision points):**
   - Instead of 12 static hand-crafted prompts, sample mini-batches of 24–32 diverse probes per step from the curated HF JSONL:
     - **Concise `</think>` closure probes** (generated with varied brief reasoning summaries `< 250` tokens → target `</think>`),
     - **First code-block / solution-start probes** (`</think>\n\n` → target fenced Python code block, `def ` / `class `, exact math answer, or exact abstention opener),
     - **Anti-repetition continuation probes** (ensuring coherent forward progress without stalling).
   - Keep `ws.gs`, `ws.gm`, `ws.entry_b`, `loopcd_omega`, and `router.bias_delta` inside tight L2-regularized bounds around `spsa_v1`.
2. **True Verifiable-Reward Outer Gate (Sandboxed Execution RLVR):**
   - Every K SPSA steps (and for final checkpoint selection), run **real multi-token rollouts** on a stratified 24–40 task HF validation slice (never touching the 42-task gatekeeper during training!) and execute Python unit tests in an isolated subprocess (`timeout=3s`, `RLIMIT_AS=512MB`, temp working dir, no network):
     $$R(\tau) = +1.0 \cdot \mathbb{I}[\text{verified\_pass}] - 0.5 \cdot \mathbb{I}[\text{unclosed\_think\_timeout}] - 2.0 \cdot \mathbb{I}[\text{repeat\_curse\_cycle}] - 0.0004 \cdot \max(0, L_{\text{think}} - 250)$$
   - Reject any checkpoint with `cycle_rate > 0%` on the HF validation slice *before* running the final 42-task gatekeeper (`>= 38/42`, `12/12` Math, `0` hallucinations, `0.0%` cycles).
