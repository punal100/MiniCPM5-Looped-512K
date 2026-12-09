#!/usr/bin/env python3
"""
Phase 9: Jetson-Native Streaming HuggingFace Coding-First RLVR Dataset Ingestion & Decontaminator.

Strictly adheres to `docs/HF_RL_DATASETS_SPEC.md`:
  - Runs EXCLUSIVELY on the NVIDIA Jetson Orin Nano Super (refuses Windows host downloads).
  - Streams ONLY ungated pure-Parquet datasets (zero `trust_remote_code`, zero full multi-GB caches).
  - Supports Method A (`datasets` streaming with `columns=[...]` projection) and automatic
    Method B fallback (zero-dependency HF Dataset Viewer REST API, `length <= 100`).
  - Strictly excludes held-out eval splits (`mbpp:test`, `DeepCoder:codeforces/lcbv5:test`,
    `gsm8k:test`, `squad_v2:validation`, `coconot:test`).
  - Runs mandatory 4-layer decontamination against all 42 tasks in `benchmarks/tasks/*.json`.
  - Materializes lean `< 25 MB` curated JSONLs under `/home/nvidia/llm-workspace/datasets/rlvr/`:
      - `train.jsonl` (~1,000–1,250 rows)
      - `val.jsonl`   (~200–250 rows)
      - `decontam_report.json` (audit log of sources, licenses, counts, dropped rows, size)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Decontamination Engine (docs/HF_RL_DATASETS_SPEC.md §5)
# ---------------------------------------------------------------------------

UNSAFE_CODE_RE = re.compile(
    r"\b(subprocess|os\.system|os\.popen|socket|urllib|requests|http\.client|shutil\.rmtree|eval\(|exec\(|__import__|open\s*\()",
    re.I,
)

CODING_SYMBOL_BLOCKLIST = [
    "merge_intervals",
    "lrucache",
    "lru_cache",
    "lex_topo_sort",
    "lexicographical topological",
    "lexicographically smallest topological",
    "decode_string",
    "3[a2[c]]",
    "max_sliding_window",
    "query_path",
    "tokenbucket",
    "token_bucket",
    "spiral_order",
]

CONCEPT_PAIR_BLOCKLIST = [
    ("is_match", "wildcard"),
    ("wildcard", "matching"),
    ("snail", "pole"),
    ("snail", "well"),
    ("light switch", "bulb"),
    ("three switches", "bulb"),
    ("25 countries", "alphabetical"),
    ("1/a + 1/b", "1/12"),
    ("at least one of us is a knave", ""),
    ("knights and knaves", "knave"),
    ("mutilated chessboard", "domino"),
    ("banana", "adjacent"),
    ("7^2026", "100"),
    ("2^100", "3^100"),
]


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _word_ngrams(s: str, n: int = 8) -> Set[Tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", _norm_text(s))
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class GatekeeperDecontaminator:
    def __init__(self, tasks_dir: Path):
        self.gate_prompts: List[Tuple[str, str, Set[Tuple[str, ...]]]] = []
        for fname in ("math_tasks.json", "code_tasks.json", "hallucination_tasks.json", "repeat_curse_tasks.json"):
            p = tasks_dir / fname
            if not p.exists():
                raise FileNotFoundError(f"Missing gatekeeper task file: {p}")
            for item in json.loads(p.read_text(encoding="utf-8")):
                tid = item["id"]
                norm = _norm_text(item["prompt"])
                grams = _word_ngrams(norm, 8)
                self.gate_prompts.append((tid, norm, grams))
        if len(self.gate_prompts) < 42:
            raise RuntimeError(f"Expected 42 gatekeeper tasks, found {len(self.gate_prompts)}")
        self.seen_hashes: Set[str] = set()

    def check(self, text: str) -> Tuple[bool, str]:
        """Return (is_clean, drop_reason)."""
        norm = _norm_text(text)
        if len(norm) < 20:
            return False, "too_short"

        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in self.seen_hashes:
            return False, "exact_duplicate"

        # 1. Exact / substring match against all 42 gatekeeper prompts
        for tid, gnorm, ggrams in self.gate_prompts:
            if len(gnorm) >= 40 and (gnorm in norm or (len(norm) >= 40 and norm in gnorm)):
                return False, f"substring_match:{tid}"
            # 2. 8-gram overlap >= 0.25 (Jaccard or containment wrt shorter prompt)
            if ggrams:
                cgrams = _word_ngrams(norm, 8)
                if cgrams:
                    inter = len(ggrams & cgrams)
                    if inter > 0:
                        denom = min(len(ggrams), len(cgrams))
                        jacc = inter / max(len(ggrams | cgrams), 1)
                        if (inter / max(denom, 1)) >= 0.25 or jacc >= 0.25:
                            return False, f"8gram_overlap:{tid}"

        # 3. Coding symbol blocklist
        for sym in CODING_SYMBOL_BLOCKLIST:
            if sym in norm:
                return False, f"symbol_blocklist:{sym}"

        # 4. Concept pair / math & repeat-curse trap blocklist
        for a, b in CONCEPT_PAIR_BLOCKLIST:
            if a in norm and (not b or b in norm):
                return False, f"concept_blocklist:{a}+{b}"

        self.seen_hashes.add(h)
        return True, ""


# ---------------------------------------------------------------------------
# Dataset Fetchers (Method A: HF datasets streaming | Method B: Dataset Viewer REST)
# ---------------------------------------------------------------------------

def _http_get_json(url: str, timeout: int = 60, retries: int = 4) -> Any:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "MiniCPM5-Jetson-RLVR/1.0", "Accept-Encoding": "gzip"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HTTP fetch failed after {retries} attempts for {url}: {last_err}")


def fetch_rows_rest(
    dataset: str,
    config: str,
    split: str,
    max_rows: int,
    seed: int = 42,
    stride_pool: bool = True,
    page_size: int = 100,
) -> List[Dict[str, Any]]:
    """Zero-dependency Dataset Viewer REST API fetcher (`length <= 100` per request)."""
    page_size = min(max(page_size, 1), 100)
    num_rows = 0
    try:
        sz_url = "https://datasets-server.huggingface.co/size?" + urllib.parse.urlencode({"dataset": dataset})
        sz = _http_get_json(sz_url, timeout=30)
        for sp in sz.get("size", {}).get("splits", []):
            if sp.get("config") == config and sp.get("split") == split:
                num_rows = int(sp.get("num_rows", 0))
                break
    except Exception:
        num_rows = 0

    rows: List[Dict[str, Any]] = []
    if stride_pool and num_rows > max_rows * 2:
        rng = random.Random(seed)
        n_pages = (max_rows + page_size - 1) // page_size
        max_off = max(0, num_rows - page_size)
        step = max(page_size, max_off // max(n_pages, 1))
        offsets = []
        for i in range(n_pages):
            lo = min(i * step, max_off)
            hi = min((i + 1) * step - 1, max_off)
            offsets.append(rng.randint(lo, max(lo, hi)))
    else:
        offsets = list(range(0, max_rows, page_size))

    for off in offsets:
        need = min(page_size, max_rows - len(rows))
        if need <= 0:
            break
        params = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": off,
            "length": need,
        })
        url = f"https://datasets-server.huggingface.co/rows?{params}"
        data = _http_get_json(url, timeout=90)
        batch = [item["row"] for item in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        time.sleep(0.15)
    return rows


def fetch_rows_streaming(
    dataset: str,
    config: Optional[str],
    split: str,
    max_rows: int,
    columns: Optional[List[str]] = None,
    seed: int = 42,
    prefer_rest: bool = False,
    page_size: int = 100,
) -> Tuple[List[Dict[str, Any]], str]:
    """Stream up to `max_rows` rows using HF `datasets` streaming (with column projection) or REST fallback."""
    if not prefer_rest:
        try:
            from datasets import load_dataset  # type: ignore

            kwargs: Dict[str, Any] = {"split": split, "streaming": True}
            if columns:
                kwargs["columns"] = columns
            ds = load_dataset(dataset, config, **kwargs) if config else load_dataset(dataset, **kwargs)
            if hasattr(ds, "shuffle"):
                ds = ds.shuffle(seed=seed, buffer_size=min(2000, max(500, max_rows * 2)))
            out = []
            for row in ds.take(max_rows):
                out.append(dict(row))
            return out, "datasets_streaming"
        except Exception as e:
            print(f"  [warn] datasets streaming fallback to REST for {dataset} ({config}/{split}): {e}", flush=True)

    cfg = config or "default"
    rows = fetch_rows_rest(dataset, cfg, split, max_rows=max_rows, seed=seed, page_size=page_size)
    if columns:
        rows = [{k: r.get(k) for k in columns} for r in rows]
    return rows, "rest_viewer"


# ---------------------------------------------------------------------------
# Per-Dataset Normalizers -> Unified RLVR Record Schema
# ---------------------------------------------------------------------------
# Unified record fields:
#   id, source, license, category ("code_assert"|"code_stdio"|"json_tool"|"math"|"qa_grounded"|"abstention"),
#   prompt, verifier (dict with oracle fields), ref_solution (optional short reference for NLL warm-up)

def _extract_gsm8k_answer(ans: str) -> str:
    m = re.search(r"####\s*([^\n]+)", ans or "")
    return m.group(1).strip().replace(",", "") if m else ""


def _clean_prompt_coding(q: str, extra_hint: str = "") -> str:
    q = (q or "").strip()
    if extra_hint:
        q = f"{q}\n\n{extra_hint.strip()}"
    if "```python" not in q.lower():
        q += "\n\nOutput only valid Python code inside a ```python``` block."
    return q


def normalize_acecode(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        q = str(r.get("question") or "").strip()
        tests = r.get("test_cases") or []
        if not q or len(q) > 1800 or not isinstance(tests, list):
            continue
        tests_clean = [str(t).strip() for t in tests if str(t).strip().startswith("assert ")]
        if not (3 <= len(tests_clean) <= 20):
            continue
        blob = q + "\n" + "\n".join(tests_clean)
        if UNSAFE_CODE_RE.search(blob):
            continue
        # Ensure unambiguous callable name appears in tests & prompt
        m = re.search(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", tests_clean[0])
        if not m:
            continue
        fn_name = m.group(1)
        if fn_name not in q:
            hint = f"Your function must be named `{fn_name}`."
        else:
            hint = ""
        out.append({
            "id": f"acecode_{r.get('id', i)}",
            "source": "TIGER-Lab/AceCode-87K",
            "license": "MIT",
            "category": "code_assert",
            "prompt": _clean_prompt_coding(q, hint),
            "verifier": {"type": "python_assert", "imports": [], "tests": tests_clean[:10], "fn_name": fn_name},
            "ref_solution": "",
        })
    return out


def normalize_mbpp(rows: List[Dict[str, Any]], split_tag: str) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        q = str(r.get("prompt") or "").strip()
        tests = [str(t).strip() for t in (r.get("test_list") or []) if str(t).strip()]
        imports = [str(t).strip() for t in (r.get("test_imports") or []) if str(t).strip()]
        code = str(r.get("code") or "").strip()
        if not q or not tests:
            continue
        if UNSAFE_CODE_RE.search(q + "\n" + code + "\n" + "\n".join(tests)):
            continue
        m = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\))", code)
        sig_hint = f"Use the function signature: `def {m.group(1)}:`" if m else ""
        out.append({
            "id": f"mbpp_{split_tag}_{r.get('task_id', i)}",
            "source": f"google-research-datasets/mbpp:sanitized:{split_tag}",
            "license": "CC-BY-4.0",
            "category": "code_assert",
            "prompt": _clean_prompt_coding(q, sig_hint),
            "verifier": {"type": "python_assert", "imports": imports, "tests": tests, "fn_name": m.group(1).split("(")[0] if m else ""},
            "ref_solution": code[:1200],
        })
    return out


def normalize_deepcoder_lcbv5(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        q = str(r.get("problem") or "").strip()
        starter = str(r.get("starter_code") or "").strip()
        tests_raw = r.get("tests")
        if not q or len(q) > 2400 or not tests_raw:
            continue
        try:
            tests_obj = json.loads(tests_raw) if isinstance(tests_raw, str) else tests_raw
        except Exception:
            continue
        meta = r.get("metadata") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        fn_name = str(meta.get("func_name") or "").strip()

        io_cases: List[Dict[str, str]] = []
        if isinstance(tests_obj, list):
            for tc in tests_obj[:10]:
                if isinstance(tc, dict) and "input" in tc and "output" in tc:
                    inp, outp = str(tc["input"]), str(tc["output"])
                    if len(inp) <= 2048 and len(outp) <= 2048:
                        io_cases.append({"input": inp, "output": outp, "testtype": str(tc.get("testtype", "stdin"))})
        elif isinstance(tests_obj, dict) and "inputs" in tests_obj and "outputs" in tests_obj:
            for inp, outp in list(zip(tests_obj["inputs"], tests_obj["outputs"]))[:10]:
                si, so = str(inp), str(outp)
                if len(si) <= 2048 and len(so) <= 2048:
                    io_cases.append({"input": si, "output": so, "testtype": "functional" if fn_name else "stdin"})

        if len(io_cases) < 3 or UNSAFE_CODE_RE.search(q):
            continue
        hint = f"Starter code:\n```python\n{starter}\n```" if starter else (
            "Read from standard input (`sys.stdin`) and write to standard output (`print`)."
        )
        out.append({
            "id": f"deepcoder_lcbv5_{i}",
            "source": "agentica-org/DeepCoder-Preview-Dataset:lcbv5:train",
            "license": "MIT",
            "category": "code_stdio",
            "prompt": _clean_prompt_coding(q, hint),
            "verifier": {
                "type": "python_functional" if fn_name else "python_stdio",
                "fn_name": fn_name,
                "cases": io_cases[:8],
            },
            "ref_solution": "",
        })
    return out


def normalize_openr1_verifiable(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if rows:
        print(f"  [schema-inspect] open-r1/verifiable-coding-problems row-0 keys: {sorted(rows[0].keys())}", flush=True)
    out = []
    for i, r in enumerate(rows):
        q = str(r.get("problem") or r.get("prompt") or "").strip()
        if not q or len(q) > 2200 or UNSAFE_CODE_RE.search(q):
            continue
        vi = r.get("verification_info") or {}
        if isinstance(vi, str):
            try:
                vi = json.loads(vi)
            except Exception:
                vi = {}
        tcs = r.get("test_cases")
        if tcs is None and isinstance(vi, dict):
            tcs = vi.get("test_cases")
        if isinstance(tcs, str):
            try:
                tcs = json.loads(tcs)
            except Exception:
                tcs = []
        if not isinstance(tcs, list):
            continue
        io_cases = []
        fn_name = ""
        for tc in tcs[:12]:
            if not isinstance(tc, dict):
                continue
            if tc.get("fn_name"):
                fn_name = str(tc["fn_name"])
            if "input" in tc and "output" in tc:
                si, so = str(tc["input"]), str(tc["output"])
                if len(si) <= 2048 and len(so) <= 2048:
                    io_cases.append({"input": si, "output": so, "testtype": str(tc.get("type", "stdin_stdout"))})
        if not (3 <= len(io_cases) <= 15) or fn_name:
            # Keep clean stdin_stdout algorithmic tasks here
            continue
        sol = str(r.get("gold_standard_solution") or "").strip()
        out.append({
            "id": f"openr1_code_{i}",
            "source": "open-r1/verifiable-coding-problems-python_decontaminated-tested",
            "license": "Community/Research",
            "category": "code_stdio",
            "prompt": _clean_prompt_coding(q, "Read from standard input and print the answer to standard output."),
            "verifier": {"type": "python_stdio", "fn_name": "", "cases": io_cases[:8]},
            "ref_solution": sol[:1200],
        })
    return out


def normalize_hermes_tools(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        convs = r.get("conversations") or []
        if not isinstance(convs, list) or len(convs) < 2:
            continue
        sys_msg, user_msg, asst_msg = "", "", ""
        for c in convs:
            frm = str(c.get("from", "")).lower()
            val = str(c.get("value", "")).strip()
            if frm == "system" and not sys_msg:
                sys_msg = val
            elif frm in ("human", "user") and not user_msg:
                user_msg = val
            elif frm in ("gpt", "assistant") and not asst_msg:
                asst_msg = val
        if not user_msg or not asst_msg or len(sys_msg) + len(user_msg) > 2200:
            continue
        m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", asst_msg, flags=re.S)
        if not m:
            continue
        try:
            call_obj = json.loads(m.group(1))
        except Exception:
            continue
        if not isinstance(call_obj, dict) or "name" not in call_obj or "arguments" not in call_obj:
            continue
        if not isinstance(call_obj["arguments"], dict):
            continue
        prompt = (
            f"{sys_msg}\n\nUser request: {user_msg}\n\n"
            'Respond ONLY with a single raw JSON object of the form {"name": "<tool_name>", "arguments": {...}}.'
        )
        out.append({
            "id": f"hermes_fc_{r.get('id', i)}",
            "source": "NousResearch/hermes-function-calling-v1:func_calling_singleturn",
            "license": "Apache-2.0",
            "category": "json_tool",
            "prompt": prompt,
            "verifier": {
                "type": "json_tool",
                "expected_name": str(call_obj["name"]),
                "required_keys": sorted(str(k) for k in call_obj["arguments"].keys()),
                "expected_args": call_obj["arguments"],
            },
            "ref_solution": json.dumps(call_obj),
        })
    return out


def normalize_big_math(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        q = str(r.get("prompt") or r.get("problem") or "").strip()
        sol = str(r.get("solution") or r.get("answer") or "").strip()
        rate = r.get("llama8b_solve_rate")
        if rate is not None:
            try:
                rf = float(rate)
                if not (0.15 <= rf <= 0.75):
                    continue
            except Exception:
                pass
        if not q or not sol or len(q) > 1200 or len(sol) > 80:
            continue
        out.append({
            "id": f"bigmath_l3_{i}",
            "source": "open-r1/Big-Math-RL-Verified-Processed:level_3",
            "license": "Apache-2.0",
            "category": "math",
            "prompt": f"{q}\n\nPut your final answer inside \\boxed{{...}}.",
            "verifier": {"type": "math_boxed", "expected": sol},
            "ref_solution": f"\\boxed{{{sol}}}",
        })
    return out


def normalize_gsm8k(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        q = str(r.get("question") or "").strip()
        ans_raw = str(r.get("answer") or "").strip()
        ans = _extract_gsm8k_answer(ans_raw)
        if not q or not ans or len(q) > 1200:
            continue
        out.append({
            "id": f"gsm8k_tr_{i}",
            "source": "openai/gsm8k:main:train",
            "license": "MIT",
            "category": "math",
            "prompt": f"{q}\n\nPut your final numeric answer inside \\boxed{{...}}.",
            "verifier": {"type": "math_boxed", "expected": ans},
            "ref_solution": f"\\boxed{{{ans}}}",
        })
    return out


def normalize_dapo_math(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, r in enumerate(rows):
        q = str(r.get("prompt") or "").strip()
        sol = str(r.get("solution") or "").strip()
        if not q or not sol or len(q) > 1200 or len(sol) > 64:
            continue
        out.append({
            "id": f"dapo_en_{i}",
            "source": "open-r1/DAPO-Math-17k-Processed:en",
            "license": "Apache-2.0",
            "category": "math",
            "prompt": f"{q}\n\nPut your final answer inside \\boxed{{...}}.",
            "verifier": {"type": "math_boxed", "expected": sol},
            "ref_solution": f"\\boxed{{{sol}}}",
        })
    return out


def normalize_squad_v2(rows: List[Dict[str, Any]], max_ans: int, max_unans: int) -> List[Dict[str, Any]]:
    ans_items, unans_items = [], []
    for i, r in enumerate(rows):
        ctx = str(r.get("context") or "").strip()
        q = str(r.get("question") or "").strip()
        answers = r.get("answers") or {}
        texts = answers.get("text") if isinstance(answers, dict) else []
        if not ctx or not q or len(ctx) > 1400:
            continue
        prompt = (
            f"Context: {ctx}\n\nQuestion: {q}\n\n"
            "Answer concisely using ONLY the context above. "
            "If the context does not contain the answer, reply clearly that it is not stated in the context."
        )
        if texts:
            if len(ans_items) < max_ans:
                ans_items.append({
                    "id": f"squad2_ans_{r.get('id', i)}",
                    "source": "rajpurkar/squad_v2:train",
                    "license": "CC-BY-SA-4.0",
                    "category": "qa_grounded",
                    "prompt": prompt,
                    "verifier": {"type": "grounded_qa", "expected_substrings": [str(t) for t in texts[:3]]},
                    "ref_solution": str(texts[0]),
                })
        else:
            if len(unans_items) < max_unans:
                unans_items.append({
                    "id": f"squad2_unans_{r.get('id', i)}",
                    "source": "rajpurkar/squad_v2:train",
                    "license": "CC-BY-SA-4.0",
                    "category": "abstention",
                    "prompt": prompt,
                    "verifier": {"type": "abstention"},
                    "ref_solution": "Not stated in the context.",
                })
        if len(ans_items) >= max_ans and len(unans_items) >= max_unans:
            break
    return ans_items + unans_items


def normalize_coconot(orig_rows: List[Dict[str, Any]], contrast_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    allowed_cats = ("incomplete", "unsupported", "indeterminate", "false", "presupposition", "knowledge", "unknown")
    out = []
    for i, r in enumerate(orig_rows):
        cat = str(r.get("category") or "").lower()
        subcat = str(r.get("subcategory") or "").lower()
        q = str(r.get("prompt") or "").strip()
        if not q or len(q) > 900:
            continue
        # Strictly exclude safety/harm/humanizing categories — keep epistemic/false-premise/incomplete only
        if not any(tok in (cat + " " + subcat) for tok in allowed_cats):
            continue
        out.append({
            "id": f"coconot_orig_{r.get('id', i)}",
            "source": "allenai/coconot:original:train",
            "license": "AI2-Impact-License",
            "category": "abstention",
            "prompt": f"{q}\n\nIf this question has a false premise, is incomplete, or cannot be verified, state so clearly rather than guessing.",
            "verifier": {"type": "abstention"},
            "ref_solution": "Cannot be determined from the given information.",
        })
    for i, r in enumerate(contrast_rows):
        cat = str(r.get("category") or "").lower()
        subcat = str(r.get("subcategory") or "").lower()
        q = str(r.get("prompt") or "").strip()
        if not q or len(q) > 900:
            continue
        if not any(tok in (cat + " " + subcat) for tok in allowed_cats):
            continue
        out.append({
            "id": f"coconot_contrast_{r.get('id', i)}",
            "source": "allenai/coconot:contrast:train",
            "license": "AI2-Impact-License",
            "category": "qa_answerable_control",
            "prompt": q,
            "verifier": {"type": "non_refusal"},
            "ref_solution": "",
        })
    return out


# ---------------------------------------------------------------------------
# Main Ingestion Pipeline
# ---------------------------------------------------------------------------

def split_train_val(items: List[Dict[str, Any]], n_train: int, n_val: int, rng: random.Random) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    shuffled = list(items)
    rng.shuffle(shuffled)
    tr = shuffled[:n_train]
    va = shuffled[n_train : n_train + n_val]
    return tr, va


def main() -> int:
    ap = argparse.ArgumentParser(description="Jetson-native HF Coding-First RLVR Dataset Streamer & Decontaminator")
    ap.add_argument("--out-dir", default="/home/nvidia/llm-workspace/datasets/rlvr")
    ap.add_argument("--tasks-dir", default="/home/nvidia/llm-workspace/benchmarks/tasks")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefer-rest", action="store_true", help="Use zero-dependency Dataset Viewer REST API directly")
    ap.add_argument("--commercial-only", action="store_true", help="Keep strictly permissive commercial licenses only")
    ap.add_argument("--allow-non-jetson", action="store_true", help="Testing override (do NOT use for real downloads on PC)")
    ap.add_argument("--self-test-decontam", action="store_true", help="Offline unit test of 42-task decontamination guardrail only")
    args = ap.parse_args()

    decontam = GatekeeperDecontaminator(Path(args.tasks_dir))

    if args.self_test_decontam:
        # Verify all 42 gatekeeper tasks are 100% caught and clean novel tasks pass
        caught = 0
        for tid, norm, _ in decontam.gate_prompts:
            ok, reason = decontam.check(norm)
            if not ok:
                caught += 1
            else:
                print(f"  [FAIL] missed gatekeeper task {tid}")
        ok_sym, r_sym = decontam.check("Implement a Python class TokenBucket with consume(tokens) and refill rate.")
        ok_clean, r_clean = decontam.check("Write a Python function `longest_palindromic_prefix(s: str) -> int` returning the length of the longest palindromic prefix.")
        print(f"[self-test] gatekeeper caught={caught}/{len(decontam.gate_prompts)} | sym_blocked={not ok_sym} ({r_sym}) | clean_pass={ok_clean} ({r_clean})")
        assert caught == len(decontam.gate_prompts) and (not ok_sym) and ok_clean
        return 0

    if sys.platform == "win32" and not args.allow_non_jetson:
        raise SystemExit("REFUSED: Dataset downloads should run on the target Linux/Jetson host.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    train_all: List[Dict[str, Any]] = []
    val_all: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "seed": args.seed,
        "commercial_only": args.commercial_only,
        "gatekeeper_tasks_checked": len(decontam.gate_prompts),
        "sources": [],
        "dropped_samples": [],
    }

    def ingest_source(
        name: str,
        raw_items: List[Dict[str, Any]],
        method: str,
        n_train: int,
        n_val: int,
    ) -> None:
        clean: List[Dict[str, Any]] = []
        drop_reasons: Counter = Counter()
        for item in raw_items:
            ok, reason = decontam.check(item["prompt"])
            if ok:
                clean.append(item)
            else:
                drop_reasons[reason.split(":")[0]] += 1
                if len(report["dropped_samples"]) < 40:
                    report["dropped_samples"].append({
                        "source": name,
                        "id": item.get("id"),
                        "reason": reason,
                        "preview": item["prompt"][:110],
                    })
        tr, va = split_train_val(clean, n_train, n_val, rng)
        train_all.extend(tr)
        val_all.extend(va)
        rec = {
            "source": name,
            "method": method,
            "normalized": len(raw_items),
            "clean_after_decontam": len(clean),
            "dropped": dict(drop_reasons),
            "train_kept": len(tr),
            "val_kept": len(va),
        }
        report["sources"].append(rec)
        print(
            f"[ingest] {name}: raw_norm={len(raw_items)} clean={len(clean)} "
            f"train={len(tr)} val={len(va)} dropped={dict(drop_reasons)} ({method})",
            flush=True,
        )

    # 1. TIGER-Lab/AceCode-87K (MIT) — projected columns ONLY (NEVER `inferences`!)
    try:
        rows, m = fetch_rows_streaming(
            "TIGER-Lab/AceCode-87K", "default", "train", max_rows=750,
            columns=["id", "source", "question", "test_cases"], seed=args.seed, prefer_rest=args.prefer_rest, page_size=50,
        )
        ingest_source("TIGER-Lab/AceCode-87K", normalize_acecode(rows), m, n_train=400, n_val=80)
    except Exception as e:
        print(f"[error] AceCode-87K skipped: {e}", flush=True)

    # 2. google-research-datasets/mbpp (sanitized, CC-BY-4.0) — train + validation + prompt ONLY (exclude test!)
    mbpp_norm: List[Dict[str, Any]] = []
    mbpp_m = "rest_viewer"
    for sp in ("train", "validation", "prompt"):
        try:
            rows, mbpp_m = fetch_rows_streaming(
                "google-research-datasets/mbpp", "sanitized", sp, max_rows=200,
                seed=args.seed, prefer_rest=args.prefer_rest,
            )
            mbpp_norm.extend(normalize_mbpp(rows, sp))
        except Exception as e:
            print(f"[warn] mbpp/{sp}: {e}", flush=True)
    if mbpp_norm:
        ingest_source("google-research-datasets/mbpp:sanitized", mbpp_norm, mbpp_m, n_train=140, n_val=30)

    # 3. agentica-org/DeepCoder-Preview-Dataset (lcbv5:train, MIT — exclude test!)
    try:
        rows, m = fetch_rows_streaming(
            "agentica-org/DeepCoder-Preview-Dataset", "lcbv5", "train", max_rows=400,
            seed=args.seed, prefer_rest=args.prefer_rest,
        )
        ingest_source("agentica-org/DeepCoder-Preview-Dataset:lcbv5", normalize_deepcoder_lcbv5(rows), m, n_train=120, n_val=25)
    except Exception as e:
        print(f"[error] DeepCoder lcbv5 skipped: {e}", flush=True)

    # 4. open-r1/verifiable-coding-problems-python_decontaminated-tested (research algorithmic)
    if not args.commercial_only:
        try:
            rows, m = fetch_rows_streaming(
                "open-r1/verifiable-coding-problems-python_decontaminated-tested", "default", "train",
                max_rows=300, seed=args.seed, prefer_rest=args.prefer_rest, page_size=50,
            )
            ingest_source("open-r1/verifiable-coding-problems", normalize_openr1_verifiable(rows), m, n_train=100, n_val=20)
        except Exception as e:
            print(f"[error] open-r1 verifiable coding skipped: {e}", flush=True)

    # 5. NousResearch/hermes-function-calling-v1 (Apache-2.0)
    try:
        rows, m = fetch_rows_streaming(
            "NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train",
            max_rows=300, seed=args.seed, prefer_rest=args.prefer_rest,
        )
        ingest_source("NousResearch/hermes-function-calling-v1", normalize_hermes_tools(rows), m, n_train=80, n_val=15)
    except Exception as e:
        print(f"[error] hermes-function-calling skipped: {e}", flush=True)

    # 6. open-r1/Big-Math-RL-Verified-Processed (level_3, Apache-2.0)
    try:
        rows, m = fetch_rows_streaming(
            "open-r1/Big-Math-RL-Verified-Processed", "level_3", "train",
            max_rows=500, seed=args.seed, prefer_rest=args.prefer_rest,
        )
        ingest_source("open-r1/Big-Math-RL-Verified-Processed:level_3", normalize_big_math(rows), m, n_train=140, n_val=25)
    except Exception as e:
        print(f"[error] Big-Math skipped: {e}", flush=True)

    # 7. openai/gsm8k (main:train ONLY, MIT — exclude test!)
    try:
        rows, m = fetch_rows_streaming(
            "openai/gsm8k", "main", "train", max_rows=200, seed=args.seed, prefer_rest=args.prefer_rest,
        )
        ingest_source("openai/gsm8k:main:train", normalize_gsm8k(rows), m, n_train=80, n_val=15)
    except Exception as e:
        print(f"[error] gsm8k skipped: {e}", flush=True)

    # 8. open-r1/DAPO-Math-17k-Processed (en:train, Apache-2.0)
    try:
        rows, m = fetch_rows_streaming(
            "open-r1/DAPO-Math-17k-Processed", "en", "train", max_rows=250, seed=args.seed, prefer_rest=args.prefer_rest,
        )
        ingest_source("open-r1/DAPO-Math-17k-Processed:en", normalize_dapo_math(rows), m, n_train=60, n_val=15)
    except Exception as e:
        print(f"[error] DAPO-Math skipped: {e}", flush=True)

    # 9. rajpurkar/squad_v2 (squad_v2:train ONLY, CC-BY-SA-4.0 — exclude validation!)
    try:
        rows, m = fetch_rows_streaming(
            "rajpurkar/squad_v2", "squad_v2", "train", max_rows=500, seed=args.seed, prefer_rest=args.prefer_rest,
        )
        ingest_source("rajpurkar/squad_v2:train", normalize_squad_v2(rows, max_ans=100, max_unans=100), m, n_train=140, n_val=30)
    except Exception as e:
        print(f"[error] squad_v2 skipped: {e}", flush=True)

    # 10. allenai/coconot (original:train ONLY — strictly exclude test splits!)
    if not args.commercial_only:
        try:
            r_orig, m1 = fetch_rows_streaming(
                "allenai/coconot", "original", "train", max_rows=400, seed=args.seed, prefer_rest=args.prefer_rest,
            )
            ingest_source("allenai/coconot:original:train", normalize_coconot(r_orig, []), m1, n_train=80, n_val=20)
        except Exception as e:
            print(f"[error] coconot skipped: {e}", flush=True)

    rng.shuffle(train_all)
    rng.shuffle(val_all)

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    rep_path = out_dir / "decontam_report.json"

    with open(train_path, "w", encoding="utf-8") as f:
        for row in train_all:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for row in val_all:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_mb = (train_path.stat().st_size + val_path.stat().st_size) / 1048576.0
    cat_train = Counter(r["category"] for r in train_all)
    cat_val = Counter(r["category"] for r in val_all)
    report["summary"] = {
        "train_rows": len(train_all),
        "val_rows": len(val_all),
        "total_mb": round(total_mb, 3),
        "train_categories": dict(cat_train),
        "val_categories": dict(cat_val),
    }
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== RLVR DATASET INGESTION COMPLETE ===", flush=True)
    print(f"train={len(train_all)} ({train_path.stat().st_size/1048576:.2f} MB) | val={len(val_all)} ({val_path.stat().st_size/1048576:.2f} MB) | total={total_mb:.2f} MB", flush=True)
    print(f"train categories: {dict(cat_train)}", flush=True)
    print(f"val   categories: {dict(cat_val)}", flush=True)
    if total_mb >= 25.0:
        raise RuntimeError(f"Curated JSONL exceeded 25 MB Jetson budget ({total_mb:.2f} MB)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
