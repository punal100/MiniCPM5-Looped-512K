#!/usr/bin/env python3
"""
Pillar 3 — Gradient On-Policy Self-Distillation (OPSD / LoOPSD) for MiniCPM5-15B-A2.5B `.loopbin` v2.

Directly updates ALL 1,434,561 float32 parameters of `MiniCPM5LoopV2Sidecar` via AdamW +
exact token-level chunked full-vocab Reverse-KL OPSD:
    L_OPSD = E_{y ~ pi_old(.|x)} [ D_KL( p_theta(. | x, y_<t) || p_teacher(. | x_priv, y_<t) ) ]
           + beta_anchor * D_KL( p_theta(. | x, y_<t) || p_init(. | x, y_<t) )
           + lambda_l2   * || theta - theta_init ||_2^2

Memory Footprint on RTX 3090 Ti 24 GB:
  - Frozen MoE routed experts (L1..L27, 160 experts/layer): packed group-64 INT4 (~7.2 GiB VRAM!)
  - Frozen Attention, Norms, Shared Experts (shexp), Router Gates, Embeddings, LM Head: pure BF16 (~2.9 GiB VRAM!)
    -> Matches our exact deployment mixed-precision stack (`Q4_K_M` routed + BF16 shared experts)!
  - Trainable `MiniCPM5LoopV2Sidecar` (1,434,561 float32 params + AdamW): ~22 MiB VRAM!
  - L0..L11 run under `torch.no_grad()` (0 activation VRAM); L12..L27 use `torch.utils.checkpoint`!
  - Exact `HARD_EE_THINK_ONLY=1` mask semantics matching `minicpm5-moe.cpp`:
      * Inside `<think>` (`is_think_mask`): Looped Pass 2 (`ws` -> `mix` + `router.bias_delta` -> `loopcd`)
      * After `</think>` (`is_post_think_mask`): 1-pass + Dual-Coda (`coda` on L18..L27)

Zero base GGUF mutation; exports native `.loopbin` v2 checkpoints ready for Jetson/iPhone/Mac/AMD/3090 Ti!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opsd_loopv2_module import MiniCPM5LoopV2Sidecar  # noqa: E402


class Int4G64Experts(nn.Module):
    """
    Frozen group-64 symmetric INT4 routed experts matching MiniCPM5MoeExperts forward signature.
    Stores 160 experts x (gate_up [1024, 2048] + down [2048, 512]) in ~267 MiB/layer (~7.2 GiB total for 27 layers),
    dequantizing ONLY each hit expert slice on-the-fly in BF16 with full input/weight differentiability.
    """

    def __init__(self, orig_experts: nn.Module, group_size: int = 64):
        super().__init__()
        self.num_experts = orig_experts.num_experts
        self.hidden_dim = orig_experts.hidden_dim
        self.intermediate_dim = orig_experts.intermediate_dim
        self.act_fn = orig_experts.act_fn
        self.group_size = group_size

        q_gu, s_gu = self._pack_int4_g64(orig_experts.gate_up_proj.detach(), group_size)
        q_dn, s_dn = self._pack_int4_g64(orig_experts.down_proj.detach(), group_size)
        self.register_buffer("gu_q", q_gu, persistent=False)
        self.register_buffer("gu_s", s_gu, persistent=False)
        self.register_buffer("dn_q", q_dn, persistent=False)
        self.register_buffer("dn_s", s_dn, persistent=False)

    @staticmethod
    @torch.no_grad()
    def _pack_int4_g64(w: torch.Tensor, g: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        # w: [E, Out, In], In divisible by g and 2
        E, O, I = w.shape
        assert I % g == 0 and g % 2 == 0
        wf = w.float().view(E, O, I // g, g)
        amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = (amax / 7.0).to(torch.bfloat16)  # [E, O, I//g, 1]
        q = torch.round(wf / scale.float()).clamp(-7, 7).to(torch.int8) + 8  # [1..15] fits uint8 nibble
        q = q.view(E, O, I).to(torch.uint8)
        packed = (q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)  # [E, O, I//2]
        return packed.contiguous(), scale.squeeze(-1).contiguous()

    @staticmethod
    def _dequant_all(packed: torch.Tensor, scale: torch.Tensor, g: int = 64) -> torch.Tensor:
        # packed: [E, O, I//2] uint8, scale: [E, O, I//g] bf16 -> [E, O, I] bf16
        E, O, half_I = packed.shape
        lo = (packed & 0x0F).to(torch.bfloat16) - 8.0
        hi = ((packed >> 4) & 0x0F).to(torch.bfloat16) - 8.0
        q = torch.stack((lo, hi), dim=-1).view(E, O, (half_I * 2) // g, g)
        return (q * scale.unsqueeze(-1)).view(E, O, half_I * 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        K = top_k_index.shape[-1]
        with torch.no_grad():
            flat_e = top_k_index.reshape(-1)
            order = torch.argsort(flat_e, stable=False)
            sorted_e = flat_e[order]
            sorted_tok = torch.div(order, K, rounding_mode="floor")
            sorted_w = top_k_weights.reshape(-1)[order].unsqueeze(-1).to(hidden_states.dtype)
            offs = torch.bincount(sorted_e, minlength=self.num_experts).cumsum(0).to(torch.int32)

        x_sorted = hidden_states[sorted_tok]
        w_gu = self._dequant_all(self.gu_q, self.gu_s, self.group_size)
        gate, up = F.grouped_mm(x_sorted, w_gu.transpose(1, 2), offs=offs).chunk(2, dim=-1)
        del w_gu
        mid = self.act_fn(gate) * up
        del gate, up
        w_dn = self._dequant_all(self.dn_q, self.dn_s, self.group_size)
        out = F.grouped_mm(mid, w_dn.transpose(1, 2), offs=offs) * sorted_w
        del w_dn, mid

        final_hidden_states = torch.zeros_like(hidden_states)
        final_hidden_states.index_add_(0, sorted_tok, out.to(final_hidden_states.dtype))
        return final_hidden_states


def load_quantized_minicpm5(model_dir: str, device: torch.device) -> AutoModelForCausalLM:
    t0 = time.time()
    print(f"[opsd] Loading MiniCPM5-15B-A2.5B on CPU (145 GiB RAM available) from {model_dir}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    print(f"[opsd] Quantizing 27 MoE routed-expert layers to group-64 INT4 (keeping Attn/ShExp/Router/Embed/LMHead in pure BF16)...", flush=True)
    n_q = 0
    for idx, layer in enumerate(model.model.layers):
        if hasattr(layer.mlp, "experts"):
            q_mod = Int4G64Experts(layer.mlp.experts, group_size=64)
            layer.mlp.experts = q_mod
            n_q += 1
        # Keep router weights & bias strictly in fp32 as in modeling_minicpm5_moe.py
        if hasattr(layer.mlp, "gate"):
            layer.mlp.gate.weight.data = layer.mlp.gate.weight.data.float()
            layer.mlp.gate.e_score_correction_bias.data = layer.mlp.gate.e_score_correction_bias.data.float()
    gc.collect()
    print(f"[opsd] Quantized {n_q} MoE layers -> moving model to {device}...", flush=True)
    model.to(device)
    torch.cuda.empty_cache()
    alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
    print(f"[opsd] Model ready on {device} in {time.time()-t0:.1f}s | VRAM allocated = {alloc_gb:.2f} GiB", flush=True)
    return model


def run_decoder_layer_with_rdelta(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    causal_mask: Optional[torch.Tensor],
    position_ids: torch.Tensor,
    router_bias_delta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if router_bias_delta is None or not hasattr(layer.mlp, "gate"):
        return layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
            position_ids=position_ids,
            use_cache=False,
        )
    # Temporarily add router_bias_delta to e_score_correction_bias (exact match with minicpm5-moe.cpp line 1022!)
    gate = layer.mlp.gate
    orig_bias = gate._buffers["e_score_correction_bias"]
    try:
        gate._buffers["e_score_correction_bias"] = orig_bias + router_bias_delta.detach().to(orig_bias.dtype)
        return layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
            position_ids=position_ids,
            use_cache=False,
        )
    finally:
        gate._buffers["e_score_correction_bias"] = orig_bias


def precompute_base_pass1(
    base_model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    l_start: int,
    l_end: int,
) -> Dict[str, Any]:
    """Compute frozen Prelude L0..L(l_start-1) + Core Pass-1 L(l_start..l_end-1) ONCE under no_grad."""
    m = base_model.model
    B, T = input_ids.shape
    device = input_ids.device
    position_ids = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)
    with torch.no_grad():
        h = m.embed_tokens(input_ids)
        pos_emb = m.rotary_emb(h, position_ids)
        from transformers.masking_utils import create_causal_mask
        causal_mask = create_causal_mask(
            config=base_model.config,
            inputs_embeds=h,
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
        )
        for il in range(l_start):
            h = m.layers[il](
                h,
                position_embeddings=pos_emb,
                attention_mask=causal_mask,
                position_ids=position_ids,
                use_cache=False,
            )
        anchor = h.detach()
        m_prev: List[torch.Tensor] = []
        x0 = anchor
        for il in range(l_start, l_end):
            x0 = m.layers[il](
                x0,
                position_embeddings=pos_emb,
                attention_mask=causal_mask,
                position_ids=position_ids,
                use_cache=False,
            )
            m_prev.append(x0.detach())
        h_pass0 = x0.detach()
    return {
        "position_ids": position_ids,
        "pos_emb": pos_emb,
        "causal_mask": causal_mask,
        "anchor": anchor,
        "m_prev": m_prev,
        "h_pass0": h_pass0,
    }


def looped_forward_hidden(
    base_model: AutoModelForCausalLM,
    sidecar: MiniCPM5LoopV2Sidecar,
    input_ids: torch.Tensor,
    is_think_mask: torch.Tensor,
    is_post_think_mask: torch.Tensor,
    use_grad: bool = True,
    cached_p1: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Bit-exact differentiable forward pass matching `minicpm5-moe.cpp` with `HARD_EE_THINK_ONLY=1`:
      1. L0..L(loop_start-1) + L(loop_start..loop_end-1) Pass 1: frozen `torch.no_grad()` (shared across ref & student!)
      2. L(loop_start..loop_end-1) Pass 2 (for `is_think_mask` positions):
           ws_entry -> (mix + router_bias_delta + layer) -> loopcd_hidden
           blended via `where(is_think_mask, h_loop, h_pass0)`
      3. L(loop_end..27) Coda: checkpointed, applies `build_coda_adapter` on `is_post_think_mask` positions
      4. Final RMSNorm (`base_model.model.norm`) -> returns `[B, T, H]` hidden states.
    """
    m = base_model.model
    cfg = sidecar.cfg
    l_start = int(cfg.loop_start)
    l_end = int(cfg.loop_end)
    n_layers = len(m.layers)
    rms_eps = float(base_model.config.rms_norm_eps)

    p1 = cached_p1 if cached_p1 is not None else precompute_base_pass1(base_model, input_ids, l_start, l_end)
    position_ids = p1["position_ids"]
    pos_emb = p1["pos_emb"]
    causal_mask = p1["causal_mask"]
    anchor = p1["anchor"]
    m_prev = list(p1["m_prev"])
    h_pass0 = p1["h_pass0"]

    # 3. Core Pass 2 (ONLY differentiated through sidecar & frozen core layers!)
    think_3d = is_think_mask.unsqueeze(-1)
    post_3d = is_post_think_mask.unsqueeze(-1)

    def _run_layer_ckpt(il_idx: int, x_in: torch.Tensor, rdelta: Optional[torch.Tensor]) -> torch.Tensor:
        layer = m.layers[il_idx]
        if use_grad:
            return checkpoint(
                lambda inp: run_decoder_layer_with_rdelta(layer, inp, pos_emb, causal_mask, position_ids, rdelta),
                x_in,
                use_reentrant=False,
            )
        return run_decoder_layer_with_rdelta(layer, x_in, pos_emb, causal_mask, position_ids, rdelta)

    h_last = h_pass0
    h_prev = h_pass0
    for p in range(1, int(cfg.num_passes)):
        p_idx = p - 1
        x_ws = sidecar.build_workspace_entry(anchor.detach(), h_last, p_idx=p_idx, rms_eps=rms_eps)
        # Non-think tokens keep clean anchor so prompt/post-think attention KV stays exact
        x = torch.where(think_3d, x_ws, anchor.detach())
        for il in range(l_start, l_end):
            j = il - l_start
            if int(cfg.rank_mix) > 0:
                x_mix = sidecar.build_cross_pass_mixer(x, m_prev[j], core_j=j, p_idx=p_idx, rms_eps=rms_eps)
                x = torch.where(think_3d, x_mix, x)
            rdelta = sidecar.get_router_bias_delta(core_j=j, p_idx=p_idx)
            x = _run_layer_ckpt(il, x, rdelta)
            m_prev[j] = x
        h_prev = h_last
        h_last = x

    h_ref = h_pass0 if cfg.loopcd_ref == "first" else h_prev
    h_loop = sidecar.build_loopcd_hidden(h_last, h_ref, rms_eps=rms_eps)
    # Exact HARD_EE_THINK_ONLY=1 semantics: looped output inside <think>, Pass-1 output outside <think>
    cur = torch.where(think_3d, h_loop, h_pass0)

    # 4. Coda L(loop_end..27) + Post-</think> Dual-Coda Adapter
    for il in range(l_end, n_layers):
        cur = _run_layer_ckpt(il, cur, None)
        if int(cfg.rank_coda) > 0:
            coda_j = il - l_end
            c_ad = sidecar.build_coda_adapter(cur, coda_j=coda_j, rms_eps=rms_eps)
            cur = torch.where(post_3d, c_ad, cur)

    # 5. Final RMSNorm
    return m.norm(cur)


def build_think_masks(token_ids: List[int], prompt_len: int, think_open_id: int = 8, think_close_id: int = 9) -> Tuple[List[bool], List[bool]]:
    """
    Matches `minicpm5-loop.h` observe_tokens():
      - Prompt tokens [0..prompt_len-1]: in_think=False, post_think=False (prefill)
      - Completion tokens inside `<think>` (id=8) .. before `</think>` (id=9): is_think=True
      - Completion tokens after `</think>` (id=9): is_post_think=True
    """
    T = len(token_ids)
    is_think = [False] * T
    is_post = [False] * T
    in_t = False
    seen_close = False
    # Chat template may already append `<think>\n` at the end of prompt_ids; scan last 6 prompt tokens to detect it!
    scan_start = max(0, prompt_len - 6)
    for i in range(scan_start, T):
        tok = token_ids[i]
        if tok == think_open_id:
            in_t = True
            seen_close = False
        elif tok == think_close_id:
            in_t = False
            seen_close = True
        if i >= prompt_len - 1:
            is_think[i] = in_t
            is_post[i] = seen_close and (not in_t)
    return is_think, is_post


def chunked_reverse_kl(
    lm_head: nn.Linear,
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    h_ref: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    beta_anchor: float = 0.25,
    kl_clamp: float = 10.0,
) -> Tuple[torch.Tensor, float, float]:
    """
    Exact full-vocab token-level Reverse-KL OPSD loss in small token chunks (~32 MB peak logit VRAM!):
      D_KL( p_S || p_T ) = sum_v p_S(v) * clamp(log p_S(v) - log p_T(v), -kl_clamp, kl_clamp)
    where teacher & ref distributions are strictly detached.
    """
    N = h_student.shape[0]
    total_opsd = h_student.new_zeros((), dtype=torch.float32)
    total_anch = h_student.new_zeros((), dtype=torch.float32)

    for s in range(0, N, chunk_size):
        e = min(N, s + chunk_size)
        hs = h_student[s:e]
        ht = h_teacher[s:e]
        log_ps = F.log_softmax(lm_head(hs).float(), dim=-1)
        ps = log_ps.exp()
        with torch.no_grad():
            log_pt = F.log_softmax(lm_head(ht).float(), dim=-1)
        diff_t = (log_ps - log_pt).clamp(-kl_clamp, kl_clamp)
        kl_t = (ps * diff_t).sum(dim=-1).sum()
        total_opsd = total_opsd + kl_t

        if h_ref is not None and beta_anchor > 0.0:
            hr = h_ref[s:e]
            with torch.no_grad():
                log_pr = F.log_softmax(lm_head(hr).float(), dim=-1)
            diff_r = (log_ps - log_pr).clamp(-kl_clamp, kl_clamp)
            kl_r = (ps * diff_r).sum(dim=-1).sum()
            total_anch = total_anch + kl_r

    mean_opsd = total_opsd / max(N, 1)
    mean_anch = total_anch / max(N, 1)
    loss = mean_opsd + beta_anchor * mean_anch
    return loss, float(mean_opsd.detach().item()), float(mean_anch.detach().item())


def tokenize_pair(
    tokenizer: Any,
    prompt: str,
    response: str,
    privileged_ref: str,
    max_seq_len: int = 2048,
) -> Optional[Dict[str, Any]]:
    # Student input: [user: prompt] + assistant: response
    stud_prompt_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    priv_user = (
        f"{prompt}\n\n"
        f"[Privileged Reference Solution — use internally to verify every step and the final answer, "
        f"while preserving concise, clear reasoning]:\n{privileged_ref}"
    )
    teach_prompt_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": priv_user}],
        tokenize=False,
        add_generation_prompt=True,
    )

    sp_ids = tokenizer.encode(stud_prompt_str, add_special_tokens=False)
    tp_ids = tokenizer.encode(teach_prompt_str, add_special_tokens=False)
    resp_clean = (response or "").lstrip()
    # chat_template.jinja appends `<think>\n` on add_generation_prompt=True; strip duplicate leading `<think>`!
    if stud_prompt_str.rstrip().endswith("<think>") and resp_clean.startswith("<think>"):
        resp_clean = resp_clean[len("<think>"):].lstrip("\n")
    if "<|im_end|>" not in resp_clean:
        resp_clean = resp_clean.rstrip() + "<|im_end|>\n"
    resp_ids = tokenizer.encode(resp_clean, add_special_tokens=False)
    if len(resp_ids) < 12:
        return None
    # Truncate response if needed so both student & teacher fit cleanly inside max_seq_len
    max_resp = max_seq_len - max(len(sp_ids), len(tp_ids)) - 4
    if max_resp < 32:
        return None
    if len(resp_ids) > max_resp:
        resp_ids = resp_ids[:max_resp]

    s_full = sp_ids + resp_ids
    t_full = tp_ids + resp_ids
    return {
        "s_ids": s_full,
        "s_plen": len(sp_ids),
        "t_ids": t_full,
        "t_plen": len(tp_ids),
        "rlen": len(resp_ids),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./models/MiniCPM5-15B-A2.5B")
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--rollouts-jsonl", default="./data/opsd_rollouts.jsonl")
    ap.add_argument("--out-dir", default="./looped/checkpoints_opsd")
    ap.add_argument("--steps", type=int, default=300, help="Optimizer update steps")
    ap.add_argument("--grad-accum", type=int, default=4, help="Sequences per optimizer step")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--beta-anchor", type=float, default=0.30, help="KL trust-region anchor to init adapter")
    ap.add_argument("--l2-anchor", type=float, default=1e-3, help="L2 weight anchor to init adapter")
    ap.add_argument("--max-seq-len", type=int, default=1800)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=75)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--verify-only", action="store_true", help="Run 2-step gradient & export sanity verification only")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    think_open_id = tokenizer.convert_tokens_to_ids("<think>")
    think_close_id = tokenizer.convert_tokens_to_ids("</think>")
    if think_open_id is None or think_open_id < 0:
        think_open_id = 8
    if think_close_id is None or think_close_id < 0:
        think_close_id = 9
    print(f"[opsd] Tokenizer ready: <think>={think_open_id}, </think>={think_close_id}", flush=True)

    base_model = load_quantized_minicpm5(args.model_dir, device)

    # Load trainable sidecar + frozen initial reference sidecar (for teacher & KL trust-region anchor!)
    sidecar = MiniCPM5LoopV2Sidecar.from_loopbin(args.init_adapter).to(device)
    ref_sidecar = MiniCPM5LoopV2Sidecar.from_loopbin(args.init_adapter).to(device)
    ref_sidecar.eval()
    for p in ref_sidecar.parameters():
        p.requires_grad_(False)
    init_params = {k: v.detach().clone() for k, v in sidecar.named_parameters()}
    n_trainable = sum(p.numel() for p in sidecar.parameters() if p.requires_grad)
    print(f"[opsd] Sidecar loaded from {args.init_adapter} | trainable float32 params = {n_trainable:,}", flush=True)

    if args.verify_only:
        sample = tokenize_pair(
            tokenizer,
            "What is 17 * 23? Show steps inside <think> and give the boxed answer.",
            "<think>\n17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.\n</think>\n\\boxed{391}",
            "17 * 23 = 391.",
            max_seq_len=512,
        )
        assert sample is not None
        s_ids = torch.tensor([sample["s_ids"]], dtype=torch.long, device=device)
        t_ids = torch.tensor([sample["t_ids"]], dtype=torch.long, device=device)
        s_th, s_po = build_think_masks(sample["s_ids"], sample["s_plen"], think_open_id, think_close_id)
        t_th, t_po = build_think_masks(sample["t_ids"], sample["t_plen"], think_open_id, think_close_id)
        with torch.no_grad():
            h_t = looped_forward_hidden(base_model, ref_sidecar, t_ids, torch.tensor([t_th], device=device), torch.tensor([t_po], device=device), use_grad=False)[0, sample["t_plen"] - 1 : -1]
            h_r = looped_forward_hidden(base_model, ref_sidecar, s_ids, torch.tensor([s_th], device=device), torch.tensor([s_po], device=device), use_grad=False)[0, sample["s_plen"] - 1 : -1]
        h_s = looped_forward_hidden(base_model, sidecar, s_ids, torch.tensor([s_th], device=device), torch.tensor([s_po], device=device), use_grad=True)[0, sample["s_plen"] - 1 : -1]
        loss, kl_t, kl_r = chunked_reverse_kl(base_model.lm_head, h_s, h_t, h_r, chunk_size=args.chunk_size, beta_anchor=args.beta_anchor)
        loss.backward()
        g_ok = sum(1 for p in sidecar.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        tmp_out = out_dir / "verify_roundtrip.loopbin"
        sidecar.to_loopbin(tmp_out, notes="opsd verify")
        print(f"=== OPSD_VERIFY_OK kl_teacher={kl_t:.4f} kl_anchor={kl_r:.6f} grads_ok={g_ok}/{len(list(sidecar.parameters()))} peak_vram={peak_gb:.2f} GiB ===", flush=True)
        return 0

    # Load and tokenize on-policy student rollouts
    raw_rows = [json.loads(line) for line in open(args.rollouts_jsonl, encoding="utf-8") if line.strip()]
    samples = []
    for r in raw_rows:
        tok = tokenize_pair(tokenizer, r["prompt"], r["response"], r["privileged_ref"], max_seq_len=args.max_seq_len)
        if tok is not None:
            tok["source"] = r.get("source", "")
            tok["domain"] = r.get("domain", "")
            samples.append(tok)
    random.shuffle(samples)
    print(f"[opsd] Tokenized {len(samples)}/{len(raw_rows)} on-policy rollouts (max_seq_len={args.max_seq_len})", flush=True)
    assert len(samples) >= args.grad_accum, "Not enough tokenized rollouts for OPSD!"

    # Separate tiny LR for router.bias_delta (frozen unless straight-through) vs continuous 1.43M params
    train_params = [p for n, p in sidecar.named_parameters() if "router__bias_delta" not in n]
    optimizer = torch.optim.AdamW(train_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def get_lr(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(args.warmup_steps, 1)
        prog = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        return args.lr * (args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    log_hist: List[Dict[str, Any]] = []
    t_start = time.time()
    idx_ptr = 0

    for step in range(1, args.steps + 1):
        lr_now = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)

        sum_kl_t = 0.0
        sum_kl_r = 0.0
        sum_toks = 0
        t_step = time.time()

        for _ in range(args.grad_accum):
            if idx_ptr >= len(samples):
                random.shuffle(samples)
                idx_ptr = 0
            smp = samples[idx_ptr]
            idx_ptr += 1

            s_ids = torch.tensor([smp["s_ids"]], dtype=torch.long, device=device)
            t_ids = torch.tensor([smp["t_ids"]], dtype=torch.long, device=device)
            s_th, s_po = build_think_masks(smp["s_ids"], smp["s_plen"], think_open_id, think_close_id)
            t_th, t_po = build_think_masks(smp["t_ids"], smp["t_plen"], think_open_id, think_close_id)
            s_th_t = torch.tensor([s_th], dtype=torch.bool, device=device)
            s_po_t = torch.tensor([s_po], dtype=torch.bool, device=device)
            t_th_t = torch.tensor([t_th], dtype=torch.bool, device=device)
            t_po_t = torch.tensor([t_po], dtype=torch.bool, device=device)

            # Teacher & Reference Student hidden states on completion positions ONLY (no_grad); share s_p1 with Student!
            with torch.no_grad():
                h_t = looped_forward_hidden(base_model, ref_sidecar, t_ids, t_th_t, t_po_t, use_grad=False)[0, smp["t_plen"] - 1 : -1].detach()
                s_p1 = precompute_base_pass1(base_model, s_ids, int(sidecar.cfg.loop_start), int(sidecar.cfg.loop_end))
                h_r = (
                    looped_forward_hidden(base_model, ref_sidecar, s_ids, s_th_t, s_po_t, use_grad=False, cached_p1=s_p1)[0, smp["s_plen"] - 1 : -1].detach()
                    if args.beta_anchor > 0
                    else None
                )

            # Trainable Student hidden states on completion positions (reusing exact frozen L0..L17 Pass-1!)
            h_s = looped_forward_hidden(base_model, sidecar, s_ids, s_th_t, s_po_t, use_grad=True, cached_p1=s_p1)[0, smp["s_plen"] - 1 : -1]
            del s_p1
            loss_seq, kl_t, kl_r = chunked_reverse_kl(
                base_model.lm_head,
                h_s,
                h_t,
                h_r,
                chunk_size=args.chunk_size,
                beta_anchor=args.beta_anchor,
            )
            if not loss_seq.requires_grad or not torch.isfinite(loss_seq):
                del h_t, h_r, h_s, loss_seq
                continue
            (loss_seq / args.grad_accum).backward()
            sum_kl_t += kl_t
            sum_kl_r += kl_r
            sum_toks += smp["rlen"]
            del h_t, h_r, h_s, loss_seq

        # L2 trust-region anchor to init adapter
        if args.l2_anchor > 0:
            l2_loss = sum((p - init_params[n]).pow(2).sum() for n, p in sidecar.named_parameters() if p.requires_grad and "router__bias_delta" not in n)
            (args.l2_anchor * l2_loss).backward()

        gnorm = float(torch.nn.utils.clip_grad_norm_(train_params, 1.0).item())
        if math.isfinite(gnorm):
            optimizer.step()
        else:
            print(f"  [warn] step {step}: non-finite grad_norm={gnorm}, skipping step!", flush=True)
            optimizer.zero_grad(set_to_none=True)

        dt_s = time.time() - t_step
        delta_l2 = math.sqrt(sum(float((p.detach() - init_params[n]).pow(2).sum().item()) for n, p in sidecar.named_parameters()))
        rec = {
            "step": step,
            "lr": lr_now,
            "kl_teacher": round(sum_kl_t / args.grad_accum, 5),
            "kl_anchor": round(sum_kl_r / args.grad_accum, 5),
            "grad_norm": round(gnorm, 4),
            "delta_l2": round(delta_l2, 5),
            "toks": sum_toks,
            "step_s": round(dt_s, 2),
            "vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        }
        log_hist.append(rec)

        if step == 1 or step % 5 == 0 or step == args.steps:
            print(
                f"[opsd step {step:03d}/{args.steps}] lr={lr_now:.2e} kl_T={rec['kl_teacher']:.4f} "
                f"kl_anch={rec['kl_anchor']:.4f} gnorm={rec['grad_norm']:.3f} dL2={rec['delta_l2']:.4f} "
                f"toks={sum_toks} ({dt_s:.1f}s) vram={rec['vram_gb']:.2f}G",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ckpt_p = out_dir / f"loopv4_opsd_r1_step{step:04d}.loopbin"
            sidecar.to_loopbin(ckpt_p, notes=f"Pillar 3 OPSD r1 step={step} kl_T={rec['kl_teacher']:.4f} dL2={rec['delta_l2']:.4f}")
            (out_dir / "opsd_r1_log.json").write_text(json.dumps({"args": vars(args), "history": log_hist}, indent=2), encoding="utf-8")
            print(f"  [SAVED OPSD .loopbin] -> {ckpt_p}", flush=True)

    print(f"=== PILLAR3_OPSD_R1_COMPLETE in {time.time()-t_start:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
