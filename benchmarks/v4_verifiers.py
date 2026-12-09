#!/usr/bin/env python3
"""
Deterministic Zero-Dependency Python Verifiers for V4 Verifiable RLVR:
  1. `verify_if_constraints(item, answer_text)` -> IFEval / multi-constraint strict rule checker
  2. `verify_synlogic_rule(item, answer_text)`  -> SynLogic exact/numeric/list/boolean checker
  3. `verify_tool_json_schema(item, answer_text)` -> Function-calling JSON schema & negative-tool checker
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple


def _words(text: str) -> List[str]:
    return re.findall(r"\b[\w'-]+\b", text or "")


def _sentences(text: str) -> List[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip()) if s.strip()]
    return parts


def _paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n|\*\*\*", (text or "").strip()) if p.strip()]


def _check_relation(val: int, target: int, rel: str) -> bool:
    r = (rel or "at least").strip().lower()
    if r in ("at least", ">=", "gte", "min", "minimum", "more than or equal to"):
        return val >= target
    if r in ("less than", "<", "lt", "fewer than"):
        return val < target
    if r in ("at most", "<=", "lte", "max", "maximum", "no more than"):
        return val <= target
    if r in ("more than", ">", "gt", "greater than"):
        return val > target
    if r in ("exact", "exactly", "==", "equal", "equal to"):
        return val == target
    return val >= target


def _check_one_if_rule(rule: Dict[str, Any], text: str) -> Tuple[bool, str]:
    rid = str(rule.get("id") or rule.get("func_name") or "").strip().lower()
    kw = rule.get("kwargs") or {}
    t = (text or "").strip()
    tl = t.lower()

    if not t:
        return False, "empty"

    # Case constraints
    if rid in ("change_case:english_lowercase", "validate_lowercase", "lowercase"):
        alpha = [c for c in t if c.isalpha()]
        ok = bool(alpha) and all(c.islower() for c in alpha)
        return ok, f"lower:{ok}"
    if rid in ("change_case:english_capital", "validate_uppercase", "uppercase"):
        alpha = [c for c in t if c.isalpha()]
        ok = bool(alpha) and all(c.isupper() for c in alpha)
        return ok, f"upper:{ok}"
    if rid in ("change_case:capital_word_frequency", "validate_capital_word_frequency"):
        n = int(kw.get("capital_frequency") or kw.get("N") or 1)
        rel = str(kw.get("capital_relation") or kw.get("quantifier") or "at least")
        caps = [w for w in re.findall(r"\b[A-Za-z]{2,}\b", t) if w.isupper()]
        ok = _check_relation(len(caps), n, rel)
        return ok, f"cap_words:{len(caps)}/{rel}/{n}"

    # Length constraints
    if rid in ("length_constraints:number_words", "validate_word_constraint", "word_count"):
        n = int(kw.get("num_words") or kw.get("N") or 50)
        rel = str(kw.get("relation") or kw.get("quantifier") or "at least")
        wc = len(_words(t))
        ok = _check_relation(wc, n, rel)
        return ok, f"words:{wc}/{rel}/{n}"
    if rid in ("length_constraints:number_sentences", "validate_sentence_constraint", "sentence_count"):
        n = int(kw.get("num_sentences") or kw.get("N") or 3)
        rel = str(kw.get("relation") or kw.get("quantifier") or "at least")
        sc = len(_sentences(t))
        ok = _check_relation(sc, n, rel)
        return ok, f"sents:{sc}/{rel}/{n}"
    if rid in ("length_constraints:number_paragraphs", "validate_paragraphs", "paragraph_count"):
        n = int(kw.get("num_paragraphs") or kw.get("N") or 2)
        rel = str(kw.get("relation") or kw.get("quantifier") or "exact")
        pc = len(_paragraphs(t))
        ok = _check_relation(pc, n, rel)
        return ok, f"paras:{pc}/{rel}/{n}"
    if rid in ("length_constraints:nth_paragraph_first_word", "validate_nth_paragraph_first_word"):
        nth = int(kw.get("nth_paragraph") or 1)
        fw = str(kw.get("first_word") or "").strip().lower()
        paras = _paragraphs(t)
        if len(paras) < nth or not fw:
            return False, "nth_para_short"
        ws = _words(paras[nth - 1])
        ok = bool(ws) and ws[0].lower() == fw
        return ok, f"nth_fw:{ok}"

    # Keywords / forbidden words / letter frequency
    if rid in ("keywords:existence", "validate_keywords", "keywords_exist"):
        kws = kw.get("keywords") or kw.get("keyword_list") or []
        missing = [str(k) for k in kws if str(k).strip() and str(k).lower() not in tl]
        return len(missing) == 0, f"kw_miss:{len(missing)}"
    if rid in ("keywords:forbidden_words", "validate_forbidden_words", "forbidden_words"):
        fws = kw.get("forbidden_words") or []
        found = [str(w) for w in fws if str(w).strip() and re.search(rf"\b{re.escape(str(w).lower())}\b", tl)]
        return len(found) == 0, f"forbid_hit:{len(found)}"
    if rid in ("keywords:frequency", "validate_keyword_frequency"):
        w = str(kw.get("keyword") or kw.get("word") or "").strip().lower()
        n = int(kw.get("frequency") or kw.get("N") or 1)
        rel = str(kw.get("relation") or kw.get("quantifier") or "at least")
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", tl)) if w else 0
        ok = bool(w) and _check_relation(cnt, n, rel)
        return ok, f"kw_freq:{cnt}/{rel}/{n}"
    if rid in ("keywords:letter_frequency", "validate_letter_frequency"):
        ch = str(kw.get("letter") or kw.get("let") or "").strip().lower()
        n = int(kw.get("let_frequency") or kw.get("N") or 1)
        rel = str(kw.get("let_relation") or kw.get("quantifier") or "at least")
        cnt = tl.count(ch) if ch else 0
        ok = bool(ch) and _check_relation(cnt, n, rel)
        return ok, f"let_freq:{cnt}/{rel}/{n}"

    # Punctuation & start/end
    if rid in ("punctuation:no_comma", "validate_no_commas", "no_comma"):
        ok = "," not in t
        return ok, f"no_comma:{ok}"
    if rid in ("startend:end_checker", "validate_end", "end_phrase"):
        ep = str(kw.get("end_phrase") or "").strip().lower()
        ok = bool(ep) and tl.rstrip("\"' ").endswith(ep.rstrip("\"' "))
        return ok, f"end:{ok}"
    if rid in ("startend:quotation", "validate_quotation", "wrap_quotes"):
        ok = (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'"))
        return ok, f"quotes:{ok}"
    if rid in ("last_word:last_word_answer", "last_word"):
        lw = str(kw.get("last_word") or "").strip().lower()
        ws = _words(t)
        ok = bool(ws and lw) and ws[-1].lower() == lw
        return ok, f"last_word:{ok}"
    if rid in ("first_word:first_word_answer", "first_word"):
        fw = str(kw.get("first_word") or "").strip().lower()
        ws = _words(t)
        ok = bool(ws and fw) and ws[0].lower() == fw
        return ok, f"first_word:{ok}"

    # Detectable formats
    if rid in ("detectable_format:json_format", "validate_json_format", "json_format"):
        s = t
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.I)
        if m:
            s = m.group(1).strip()
        try:
            obj = json.loads(s)
            return isinstance(obj, (dict, list)), "json_ok"
        except Exception:
            return False, "json_invalid"
    if rid in ("detectable_format:title", "validate_title", "title_brackets"):
        ok = bool(re.search(r"<<[^<>\n]{2,160}>>", t))
        return ok, f"title:{ok}"
    if rid in ("detectable_format:number_bullet_lists", "validate_bullets", "bullet_list"):
        n = int(kw.get("num_bullets") or kw.get("N") or 3)
        bullets = re.findall(r"(?m)^\s*(?:[-*]|\u2022)\s+\S+", t)
        ok = len(bullets) == n
        return ok, f"bullets:{len(bullets)}/{n}"
    if rid in ("detectable_format:number_highlighted_sections", "validate_highlighted_sections"):
        n = int(kw.get("num_highlights") or kw.get("N") or 1)
        hs = re.findall(r"\*[^*\n]{1,120}\*", t)
        ok = len(hs) >= n
        return ok, f"highlights:{len(hs)}>={n}"
    if rid in ("detectable_format:multiple_sections", "validate_sections"):
        n = int(kw.get("num_sections") or kw.get("N") or 2)
        spl = str(kw.get("section_spliter") or kw.get("section_splitter") or "Section").strip()
        hits = re.findall(rf"(?i)\b{re.escape(spl)}\s*\d+", t)
        ok = len(hits) >= n
        return ok, f"sections:{len(hits)}>={n}"
    if rid in ("detectable_content:number_placeholders", "validate_placeholders"):
        n = int(kw.get("num_placeholders") or kw.get("N") or 1)
        phs = re.findall(r"\[[^\[\]\n]{1,60}\]", t)
        ok = len(phs) >= n
        return ok, f"placeholders:{len(phs)}>={n}"
    if rid in ("detectable_content:postscript", "validate_postscript"):
        marker = str(kw.get("postscript_marker") or "P.S.").strip().lower()
        ok = marker in tl
        return ok, f"ps:{ok}"
    if rid in ("detectable_format:constrained_response", "validate_constrained_response"):
        ok = any(p in tl for p in ("my answer is yes.", "my answer is no.", "my answer is maybe."))
        return ok, f"constrained:{ok}"
    if rid in ("combination:two_responses", "validate_two_responses"):
        parts = [p.strip() for p in t.split("******") if p.strip()]
        ok = len(parts) == 2 and parts[0].lower() != parts[1].lower()
        return ok, f"two_resp:{len(parts)}"
    if rid in ("detectable_format:sentence_hyphens",):
        sents = [s for s in re.split(r"(?<=[.!?])-", t) if s.strip()]
        ok = "-" in t and len(sents) >= 2
        return ok, f"hyphens:{ok}"

    return False, f"unsupported_rule:{rid}"


SUPPORTED_IF_RULES = {
    "change_case:english_lowercase", "validate_lowercase", "lowercase",
    "change_case:english_capital", "validate_uppercase", "uppercase",
    "change_case:capital_word_frequency", "validate_capital_word_frequency",
    "length_constraints:number_words", "validate_word_constraint", "word_count",
    "length_constraints:number_sentences", "validate_sentence_constraint", "sentence_count",
    "length_constraints:number_paragraphs", "validate_paragraphs", "paragraph_count",
    "length_constraints:nth_paragraph_first_word", "validate_nth_paragraph_first_word",
    "keywords:existence", "validate_keywords", "keywords_exist",
    "keywords:forbidden_words", "validate_forbidden_words", "forbidden_words",
    "keywords:frequency", "validate_keyword_frequency",
    "keywords:letter_frequency", "validate_letter_frequency",
    "punctuation:no_comma", "validate_no_commas", "no_comma",
    "startend:end_checker", "validate_end", "end_phrase",
    "startend:quotation", "validate_quotation", "wrap_quotes",
    "last_word:last_word_answer", "last_word",
    "first_word:first_word_answer", "first_word",
    "detectable_format:json_format", "validate_json_format", "json_format",
    "detectable_format:title", "validate_title", "title_brackets",
    "detectable_format:number_bullet_lists", "validate_bullets", "bullet_list",
    "detectable_format:number_highlighted_sections", "validate_highlighted_sections",
    "detectable_format:multiple_sections", "validate_sections",
    "detectable_content:number_placeholders", "validate_placeholders",
    "detectable_content:postscript", "validate_postscript",
    "detectable_format:constrained_response", "validate_constrained_response",
    "combination:two_responses", "validate_two_responses",
    "detectable_format:sentence_hyphens",
}


def verify_if_constraints(item: Dict[str, Any], ans: str) -> Tuple[bool, str, float]:
    """Returns (all_passed, detail, frac_passed)."""
    rules = (item.get("verifier") or {}).get("rules") or []
    if not rules:
        return False, "no_rules", 0.0
    n_ok = 0
    msgs = []
    for r in rules:
        ok, m = _check_one_if_rule(r, ans)
        n_ok += int(ok)
        if not ok:
            msgs.append(m)
    frac = n_ok / len(rules)
    return n_ok == len(rules), ("if_ok" if n_ok == len(rules) else f"if_fail({n_ok}/{len(rules)}):" + ",".join(msgs[:3])), frac


def _extract_last_answer_candidate(text: str) -> str:
    t = (text or "").strip()
    m_ans = list(re.finditer(r"<answer>([\s\S]*?)</answer>", t, re.I))
    if m_ans:
        return m_ans[-1].group(1).strip()
    # Balanced \boxed{...}
    idx = t.rfind("\\boxed{")
    if idx != -1:
        depth, start = 0, idx + 7
        for i in range(start, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                if depth == 0:
                    return t[start:i].strip()
                depth -= 1
    m_fin = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:)\s*([^\n]+)", t, re.I)
    if m_fin:
        return m_fin[-1].strip().rstrip(".")
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _norm_logic_val(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.strip("`\"'$. ")
    s = re.sub(r"\s+", " ", s)
    return s


def verify_synlogic_rule(item: Dict[str, Any], ans: str) -> Tuple[bool, str]:
    v = item.get("verifier") or {}
    expected = str(v.get("expected_answer") or item.get("ref_solution") or "").strip()
    if not expected or not (ans or "").strip():
        return False, "empty_or_no_ref"
    cand = _extract_last_answer_candidate(ans)
    nc, ne = _norm_logic_val(cand), _norm_logic_val(expected)
    if nc == ne:
        return True, "synlogic_exact"
    # Numeric equivalence
    try:
        if abs(float(nc.replace(",", "")) - float(ne.replace(",", ""))) <= 1e-6:
            return True, "synlogic_num"
    except Exception:
        pass
    # Clean token containment for short canonical answers (e.g. boolean, label, exact list)
    if len(ne) >= 2 and re.search(rf"(?<!\w){re.escape(ne)}(?!\w)", _norm_logic_val(ans)):
        if len(ans) <= 220 or ne in nc:
            return True, "synlogic_match"
    return False, f"synlogic_miss:got={nc[:32]} exp={ne[:32]}"


def _extract_json_objects(text: str) -> List[Dict[str, Any]]:
    objs: List[Dict[str, Any]] = []
    # Check <tool_call>...</tool_call>, <functioncall>...</functioncall>, fenced json, or raw {...}
    for pat in [
        r"<tool_call>\s*([\s\S]*?)\s*</tool_call>",
        r"<functioncall>\s*([\s\S]*?)\s*</functioncall>",
        r"```(?:json)?\s*([\s\S]*?)```",
    ]:
        for m in re.finditer(pat, text or "", re.I):
            try:
                o = json.loads(m.group(1).strip())
                if isinstance(o, dict):
                    objs.append(o)
                elif isinstance(o, list):
                    objs.extend(x for x in o if isinstance(x, dict))
            except Exception:
                pass
    if not objs:
        # Fallback: scan balanced braces
        s = text or ""
        i = s.find("{")
        while i != -1:
            depth = 0
            for j in range(i, len(s)):
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            o = json.loads(s[i:j + 1])
                            if isinstance(o, dict):
                                objs.append(o)
                        except Exception:
                            pass
                        i = j
                        break
            i = s.find("{", i + 1)
    return objs


def verify_tool_json_schema(item: Dict[str, Any], ans: str) -> Tuple[bool, str]:
    v = item.get("verifier") or {}
    expect_call = bool(v.get("expect_call", True))
    objs = _extract_json_objects(ans)
    has_call = any("name" in o for o in objs)
    if not expect_call:
        if has_call:
            return False, "spurious_tool_call"
        if not (ans or "").strip():
            return False, "empty_no_tool"
        return True, "no_tool_ok"

    exp_name = str(v.get("tool_name") or "").strip()
    req_keys = [str(k) for k in (v.get("required_arg_keys") or [])]
    exp_args = v.get("expected_args") or {}
    if not objs:
        return False, "no_json_tool_call"

    for o in objs:
        name = str(o.get("name") or o.get("function") or "").strip()
        if exp_name and name != exp_name:
            continue
        args = o.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return False, "bad_args_json_str"
        if args is None:
            args = o.get("parameters") or {}
        if not isinstance(args, dict):
            return False, "args_not_dict"
        missing = [k for k in req_keys if k not in args]
        if missing:
            return False, f"missing_keys:{','.join(missing[:3])}"
        # Soft value check for exact scalar expected args
        for k, ev in exp_args.items():
            if k in args and isinstance(ev, (int, float)):
                try:
                    if abs(float(args[k]) - float(ev)) > 1e-4:
                        return False, f"arg_num_mismatch:{k}"
                except Exception:
                    return False, f"arg_type_mismatch:{k}"
        return True, "tool_call_ok"
    return False, f"wrong_tool_name:exp={exp_name}"
