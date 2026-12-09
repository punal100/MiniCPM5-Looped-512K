#!/usr/bin/env python3
"""
Pillar 5 — O-LoRA Progressive Rank-Widening (`r=16 -> r=64`, 5.47M params = 20.85 MiB)
+ DeepScaleR Progressive Thinking-Cap Curriculum (`tb=2048 -> tb=4096`) for MiniCPM5-15B-A2.5B `.loopbin` v2.

Key Architectural Guarantees vs Naive Joint `r=64`:
  1. HARD-FREEZE CORE RANKS `0..15` (`--freeze-core-ranks 16`):
     - Registers PyTorch backward gradient masks on ALL widened `A` and `B` adapter tensors so slots `0..15`
       receive EXACT `0.0` gradients (and freezes all core norms/scalars/biases during Stage 1).
     - Enforces & verifies `max_core_drift == 0.0` after EVERY optimizer step -> 100.0% preservation of Frozen `RC1`!
  2. EXPLICIT `O-LoRA` SUBSPACE ORTHOGONALITY LOSS (`--lambda-orth 0.08`):
     - Penalizes cosine overlap between frozen core subspace `A[:, :16]` and trainable new columns `A[:, 16:64]`
       across ALL 19 adapter `A` slices (entry, gate_entry, gate_exit, 6 mix layers, 10 coda layers):
           L_orth = mean_m [ (1 / (r - r0)) * || A_old_hat^T A_new_hat ||_F^2 ]
     - Forces the 48 new ranks (+4.04M params) to learn strictly complementary long-reasoning directions!
  3. PROGRESSIVE THINKING-CAP CURRICULUM + ANTI-FORGETTING REPLAY (`--replay-jsonl`, `--replay-frac 0.30`):
     - Mixes fresh long-cap on-policy rollouts (`tb=2048` Pass 1 / `tb=4096` Pass 2) with >= 30% short-cap
       (`tb=700`) + TruthRL distractor replay in every training batch, anchored to immutable `RC1` (`--anchor-adapter`).
  4. OPTIONAL STAGE-2 GENTLE HARMONIZATION (`--harmonize-steps 40 --harmonize-core-lr-mult 0.1`):
     - Runs inside the SAME process (zero 3.3-min model reload!) after saving pure hard-frozen O-LoRA checkpoint,
       unfreezing `0..15` at 10x lower LR (`core_lr = 0.1 * lr`) with tightened KL/L2 trust region so Dual-Gate
       eval cleanly A/B tests BOTH pure hard-frozen O-LoRA and gently harmonized O-LoRA against `RC1`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opsd_loopv2_module import MiniCPM5LoopV2Sidecar  # noqa: E402
from train_loop_v2_opsd import (  # noqa: E402
    build_think_masks,
    chunked_reverse_kl,
    load_quantized_minicpm5,
    looped_forward_hidden,
    precompute_base_pass1,
    tokenize_pair,
)

# Exact parameter names of widened low-rank A and B matrices in MiniCPM5LoopV2Sidecar
WIDENED_A_2D = {"ws__entry_a", "ws__gate_a", "exit__gate_a"}  # [in_dim, rank]
WIDENED_B_2D = {"ws__entry_b", "ws__gate_b", "exit__gate_b"}  # [rank, out_dim]
WIDENED_A_3D = {"mix__a", "coda__a"}                          # [L, in_dim, rank]
WIDENED_B_3D = {"mix__b", "coda__b"}                          # [L, rank, out_dim]
ALL_WIDENED = WIDENED_A_2D | WIDENED_B_2D | WIDENED_A_3D | WIDENED_B_3D


def compute_olora_orth_loss(
    sidecar: MiniCPM5LoopV2Sidecar,
    core_basis_hat: Dict[str, torch.Tensor],
    r0: int,
) -> torch.Tensor:
    """
    O-LoRA orthogonality penalty across all 19 adapter `A` slices:
        L_orth = mean_slices [ (1 / (r - r0)) * || A_old_hat^T A_new_hat ||_F^2 ]
    where columns are unit-normalized along the feature dimension.
    """
    if r0 <= 0 or not core_basis_hat:
        return next(sidecar.parameters()).new_zeros(())
    terms: List[torch.Tensor] = []
    for name, a_old_hat in core_basis_hat.items():
        p = getattr(sidecar, name, None)
        if p is None:
            continue
        if p.ndim == 2:
            # p: [D, R], a_old_hat: [D, r0]
            a_new = p[:, r0:].float()
            r_new = a_new.shape[-1]
            if r_new <= 0:
                continue
            a_new_hat = a_new / (a_new.norm(dim=0, keepdim=True).clamp(min=1e-8))
            gram = a_old_hat.transpose(0, 1) @ a_new_hat  # [r0, r_new]
            terms.append(gram.pow(2).sum() / float(r_new))
        elif p.ndim == 3:
            # p: [L, D, R], a_old_hat: [L, D, r0]
            a_new = p[:, :, r0:].float()
            r_new = a_new.shape[-1]
            if r_new <= 0:
                continue
            a_new_hat = a_new / (a_new.norm(dim=1, keepdim=True).clamp(min=1e-8))
            gram = torch.matmul(a_old_hat.transpose(1, 2), a_new_hat)  # [L, r0, r_new]
            # Average across layers L and new columns r_new
            for li in range(gram.shape[0]):
                terms.append(gram[li].pow(2).sum() / float(r_new))
    if not terms:
        return next(sidecar.parameters()).new_zeros(())
    return torch.stack(terms).mean()


def build_core_basis_hat(anchor_sidecar: MiniCPM5LoopV2Sidecar, r0: int) -> Dict[str, torch.Tensor]:
    """Precompute unit-normalized frozen RC1 core column subspaces A_old_hat for O-LoRA."""
    basis: Dict[str, torch.Tensor] = {}
    if r0 <= 0:
        return basis
    with torch.no_grad():
        for name, p in anchor_sidecar.named_parameters():
            if name in WIDENED_A_2D and p.shape[1] >= r0:
                a_old = p[:, :r0].detach().float()
                basis[name] = (a_old / a_old.norm(dim=0, keepdim=True).clamp(min=1e-8)).detach()
            elif name in WIDENED_A_3D and p.shape[2] >= r0:
                a_old = p[:, :, :r0].detach().float()
                basis[name] = (a_old / a_old.norm(dim=1, keepdim=True).clamp(min=1e-8)).detach()
    return basis


def apply_core_freeze(
    sidecar: MiniCPM5LoopV2Sidecar,
    r0: int,
) -> Tuple[List[Any], List[nn.Parameter]]:
    """
    Freeze core ranks `0..r0-1` of all widened A/B matrices via gradient masks
    AND freeze all non-widened scalar/norm/bias parameters so ONLY the new `(r - r0)` ranks train.
    Returns (hook_handles, trainable_params).
    """
    handles: List[Any] = []
    trainable: List[nn.Parameter] = []

    for name, p in sidecar.named_parameters():
        if "router__bias_delta" in name:
            p.requires_grad_(False)
            continue
        if r0 > 0:
            if name in ALL_WIDENED:
                p.requires_grad_(True)
                trainable.append(p)
                if name in WIDENED_A_2D:
                    def _mk_h_a2(cut: int):
                        def _h(g: torch.Tensor) -> torch.Tensor:
                            g2 = g.clone()
                            g2[:, :cut] = 0.0
                            return g2
                        return _h
                    handles.append(p.register_hook(_mk_h_a2(r0)))
                elif name in WIDENED_B_2D:
                    def _mk_h_b2(cut: int):
                        def _h(g: torch.Tensor) -> torch.Tensor:
                            g2 = g.clone()
                            g2[:cut, :] = 0.0
                            return g2
                        return _h
                    handles.append(p.register_hook(_mk_h_b2(r0)))
                elif name in WIDENED_A_3D:
                    def _mk_h_a3(cut: int):
                        def _h(g: torch.Tensor) -> torch.Tensor:
                            g2 = g.clone()
                            g2[:, :, :cut] = 0.0
                            return g2
                        return _h
                    handles.append(p.register_hook(_mk_h_a3(r0)))
                elif name in WIDENED_B_3D:
                    def _mk_h_b3(cut: int):
                        def _h(g: torch.Tensor) -> torch.Tensor:
                            g2 = g.clone()
                            g2[:, :cut, :] = 0.0
                            return g2
                        return _h
                    handles.append(p.register_hook(_mk_h_b3(r0)))
            else:
                # Freeze all core norms/scalars/biases in Stage 1!
                p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            trainable.append(p)

    return handles, trainable


@torch.no_grad()
def enforce_and_check_core_freeze(
    sidecar: MiniCPM5LoopV2Sidecar,
    core_ref: Dict[str, torch.Tensor],
    r0: int,
) -> float:
    """Measure max absolute drift in core ranks `0..r0-1` & core scalars, then clamp bit-exact."""
    if r0 <= 0:
        return 0.0
    max_drift = 0.0
    for name, p in sidecar.named_parameters():
        ref = core_ref[name]
        if name in WIDENED_A_2D:
            d = float((p.data[:, :r0] - ref[:, :r0]).abs().max().item())
            p.data[:, :r0].copy_(ref[:, :r0])
        elif name in WIDENED_B_2D:
            d = float((p.data[:r0, :] - ref[:r0, :]).abs().max().item())
            p.data[:r0, :].copy_(ref[:r0, :])
        elif name in WIDENED_A_3D:
            d = float((p.data[:, :, :r0] - ref[:, :, :r0]).abs().max().item())
            p.data[:, :, :r0].copy_(ref[:, :, :r0])
        elif name in WIDENED_B_3D:
            d = float((p.data[:, :r0, :] - ref[:, :r0, :]).abs().max().item())
            p.data[:, :r0, :].copy_(ref[:, :r0, :])
        else:
            d = float((p.data - ref).abs().max().item())
            p.data.copy_(ref)
        if d > max_drift:
            max_drift = d
    return max_drift


def apply_harmonization_grad_scaling(
    sidecar: MiniCPM5LoopV2Sidecar,
    r0: int,
    core_mult: float,
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """
    Stage 2 Gentle Harmonization:
      - Unfreezes core ranks `0..r0-1` AND core scalars/norms (still excluding router__bias_delta)
      - Scales core slice gradients by `core_mult` (e.g. 0.1 = 10x smaller updates on `0..15`)
        and puts non-widened core scalars in a dedicated `core_mult * lr` param group!
    """
    handles: List[Any] = []
    widened_params: List[nn.Parameter] = []
    core_scalar_params: List[nn.Parameter] = []

    for name, p in sidecar.named_parameters():
        if "router__bias_delta" in name:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if name in ALL_WIDENED:
            widened_params.append(p)
            if r0 > 0:
                if name in WIDENED_A_2D:
                    def _mk(cut: int, m: float):
                        def _h(g: torch.Tensor) -> torch.Tensor:
                            g2 = g.clone()
                            g2[:, :cut].mul_(m)
                            return g2
                        return _h
                    handles.append(p.register_hook(_mk(r0, core_mult)))
                elif name in WIDENED_B_2D:
                    def _mk(cut: int, m: float):
                        def _h(g: torch.Tensor) -> torch.Tensor:
                            g2 = g.clone()
                            g2[:cut, :].mul_(m)
                            return g2
                        return _h
                    handles.append(p.register_hook(_mk(r0, core_mult)))
                elif name in WIDENED_A_3D:
                    def _mk(cut: int, m: float):
                        def _h(g: torch.Tensor) -> torch.Tensor:
                            g2 = g.clone()
                            g2[:, :, :cut].mul_(m)
                            return g2
                        return _h
                    handles.append(p.register_hook(_mk(r0, core_mult)))
                elif name in WIDENED_B_3D:
                    def _mk(cut: int, m: float):
                        def _h(g: torch.Tensor) -> torch.Tensor:
                            g2 = g.clone()
                            g2[:, :cut, :].mul_(m)
                            return g2
                        return _h
                    handles.append(p.register_hook(_mk(r0, core_mult)))
        else:
            core_scalar_params.append(p)

    param_groups = [
        {"params": widened_params, "lr_scale": 1.0},
        {"params": core_scalar_params, "lr_scale": core_mult},
    ]
    return handles, param_groups


def load_tokenized_jsonl(
    path: Path,
    tokenizer: Any,
    max_seq_len: int,
    tag: str,
) -> List[Dict[str, Any]]:
    raw_rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    out: List[Dict[str, Any]] = []
    for r in raw_rows:
        tok = tokenize_pair(tokenizer, r["prompt"], r["response"], r["privileged_ref"], max_seq_len=max_seq_len)
        if tok is not None:
            tok["source"] = r.get("source", "")
            tok["domain"] = r.get("domain", "")
            tok["stream"] = tag
            out.append(tok)
    return out


def run_training_phase(
    phase_name: str,
    base_model: Any,
    sidecar: MiniCPM5LoopV2Sidecar,
    teacher_sidecar: MiniCPM5LoopV2Sidecar,
    anchor_sidecar: MiniCPM5LoopV2Sidecar,
    core_ref_params: Dict[str, torch.Tensor],
    init_params: Dict[str, torch.Tensor],
    core_basis_hat: Dict[str, torch.Tensor],
    primary_samples: List[Dict[str, Any]],
    replay_samples: List[Dict[str, Any]],
    replay_frac: float,
    think_open_id: int,
    think_close_id: int,
    device: torch.device,
    out_dir: Path,
    ckpt_prefix: str,
    steps: int,
    grad_accum: int,
    lr: float,
    min_lr_ratio: float,
    warmup_steps: int,
    beta_anchor: float,
    l2_anchor: float,
    lambda_orth: float,
    chunk_size: int,
    save_every: int,
    freeze_core_ranks: int,
    harmonize_core_lr_mult: float = 0.0,
) -> Tuple[Path, List[Dict[str, Any]]]:
    """Run either Stage-1 Hard-Frozen O-LoRA or Stage-2 Gentle Harmonization."""
    if harmonize_core_lr_mult > 0.0:
        handles, param_groups = apply_harmonization_grad_scaling(sidecar, freeze_core_ranks, harmonize_core_lr_mult)
        all_train_params = [p for pg in param_groups for p in pg["params"]]
        optimizer = torch.optim.AdamW(
            [{"params": pg["params"], "lr": lr * pg["lr_scale"]} for pg in param_groups],
            betas=(0.9, 0.95),
            weight_decay=0.0,
        )
        enforce_freeze = False
        print(
            f"[olora:{phase_name}] STAGE-2 GENTLE HARMONIZATION: steps={steps} lr_new={lr:.2e} "
            f"lr_core={lr*harmonize_core_lr_mult:.2e} beta_anch={beta_anchor} l2={l2_anchor} orth={lambda_orth}",
            flush=True,
        )
    else:
        handles, all_train_params = apply_core_freeze(sidecar, freeze_core_ranks)
        param_groups = [{"params": all_train_params, "lr_scale": 1.0}]
        optimizer = torch.optim.AdamW(all_train_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        enforce_freeze = freeze_core_ranks > 0
        n_eff = sum(p.numel() for p in all_train_params)
        print(
            f"[olora:{phase_name}] STAGE-1 HARD-FREEZE O-LoRA (core 0..{freeze_core_ranks-1} LOCKED): "
            f"steps={steps} lr={lr:.2e} beta_anch={beta_anchor} l2={l2_anchor} orth={lambda_orth} tensor_params={n_eff:,}",
            flush=True,
        )

    def get_lr(step_0: int) -> float:
        if step_0 < warmup_steps:
            return lr * (step_0 + 1) / max(warmup_steps, 1)
        prog = (step_0 - warmup_steps) / max(steps - warmup_steps, 1)
        return lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    p_idx = 0
    r_idx = 0
    random.shuffle(primary_samples)
    if replay_samples:
        random.shuffle(replay_samples)

    log_hist: List[Dict[str, Any]] = []
    last_ckpt = out_dir / f"{ckpt_prefix}_step{steps:04d}.loopbin"
    t_phase = time.time()

    try:
        for step in range(1, steps + 1):
            lr_now = get_lr(step - 1)
            for pg, meta in zip(optimizer.param_groups, param_groups):
                pg["lr"] = lr_now * meta["lr_scale"]
            optimizer.zero_grad(set_to_none=True)

            sum_kl_t = 0.0
            sum_kl_r = 0.0
            sum_toks = 0
            n_ok = 0
            n_rep_step = 0
            t_step = time.time()

            # Guarantee balanced curriculum + short-cap/TruthRL replay on EVERY optimizer step!
            n_replay_target = 0
            if replay_samples and replay_frac > 0.0:
                exact_r = grad_accum * replay_frac
                n_replay_target = int(exact_r) + (1 if random.random() < (exact_r - int(exact_r)) else 0)
                n_replay_target = max(1, min(grad_accum - 1, n_replay_target)) if grad_accum >= 2 else n_replay_target

            step_batch: List[Dict[str, Any]] = []
            for _ in range(n_replay_target):
                if r_idx >= len(replay_samples):
                    random.shuffle(replay_samples)
                    r_idx = 0
                step_batch.append(replay_samples[r_idx])
                r_idx += 1
            for _ in range(grad_accum - len(step_batch)):
                if p_idx >= len(primary_samples):
                    random.shuffle(primary_samples)
                    p_idx = 0
                step_batch.append(primary_samples[p_idx])
                p_idx += 1

            for smp in step_batch:
                is_rep = smp.get("stream") == "replay"
                if is_rep:
                    n_rep_step += 1
                try:
                    s_ids = torch.tensor([smp["s_ids"]], dtype=torch.long, device=device)
                    t_ids = torch.tensor([smp["t_ids"]], dtype=torch.long, device=device)
                    s_th, s_po = build_think_masks(smp["s_ids"], smp["s_plen"], think_open_id, think_close_id)
                    t_th, t_po = build_think_masks(smp["t_ids"], smp["t_plen"], think_open_id, think_close_id)
                    s_th_t = torch.tensor([s_th], dtype=torch.bool, device=device)
                    s_po_t = torch.tensor([s_po], dtype=torch.bool, device=device)
                    t_th_t = torch.tensor([t_th], dtype=torch.bool, device=device)
                    t_po_t = torch.tensor([t_po], dtype=torch.bool, device=device)

                    # On short-cap replay sequences, anchor strictly to immutable RC1 (extra protection!)
                    seq_beta = beta_anchor * (1.35 if is_rep else 1.0)
                    t_mod = anchor_sidecar if is_rep else teacher_sidecar

                    with torch.no_grad():
                        h_t = looped_forward_hidden(base_model, t_mod, t_ids, t_th_t, t_po_t, use_grad=False)[0, smp["t_plen"] - 1 : -1].detach()
                        s_p1 = precompute_base_pass1(base_model, s_ids, int(sidecar.cfg.loop_start), int(sidecar.cfg.loop_end))
                        h_r = (
                            looped_forward_hidden(base_model, anchor_sidecar, s_ids, s_th_t, s_po_t, use_grad=False, cached_p1=s_p1)[0, smp["s_plen"] - 1 : -1].detach()
                            if seq_beta > 0
                            else None
                        )

                    h_s = looped_forward_hidden(base_model, sidecar, s_ids, s_th_t, s_po_t, use_grad=True, cached_p1=s_p1)[0, smp["s_plen"] - 1 : -1]
                    del s_p1
                    loss_seq, kl_t, kl_r = chunked_reverse_kl(
                        base_model.lm_head,
                        h_s,
                        h_t,
                        h_r,
                        chunk_size=chunk_size,
                        beta_anchor=seq_beta,
                    )
                    if not loss_seq.requires_grad or not torch.isfinite(loss_seq):
                        del h_t, h_r, h_s, loss_seq
                        continue
                    (loss_seq / grad_accum).backward()
                    sum_kl_t += kl_t
                    sum_kl_r += kl_r
                    sum_toks += smp["rlen"]
                    n_ok += 1
                    del h_t, h_r, h_s, loss_seq
                    if len(smp["s_ids"]) > 2200 or len(smp["t_ids"]) > 2200:
                        torch.cuda.empty_cache()
                except torch.cuda.OutOfMemoryError:
                    print(f"  [warn] step {step}: OOM on seq len={len(smp['s_ids'])}/{len(smp['t_ids'])}, clearing cache & skipping seq", flush=True)
                    torch.cuda.empty_cache()
                    continue

            if n_ok == 0:
                optimizer.zero_grad(set_to_none=True)
                continue

            # Explicit O-LoRA Subspace Orthogonality Loss (A_old^T A_new -> 0)
            orth_val = 0.0
            if lambda_orth > 0.0 and core_basis_hat:
                orth_loss = compute_olora_orth_loss(sidecar, core_basis_hat, freeze_core_ranks)
                orth_val = float(orth_loss.detach().item())
                (lambda_orth * orth_loss).backward()

            # L2 trust-region anchor to init adapter
            if l2_anchor > 0.0:
                l2_terms = [
                    (p - init_params[n]).pow(2).sum()
                    for n, p in sidecar.named_parameters()
                    if p.requires_grad and "router__bias_delta" not in n
                ]
                if l2_terms:
                    (l2_anchor * sum(l2_terms)).backward()

            gnorm = float(torch.nn.utils.clip_grad_norm_(all_train_params, 1.0).item())
            if math.isfinite(gnorm):
                optimizer.step()
            else:
                print(f"  [warn] step {step}: non-finite grad_norm={gnorm}, skipping step!", flush=True)
                optimizer.zero_grad(set_to_none=True)

            core_drift = enforce_and_check_core_freeze(sidecar, core_ref_params, freeze_core_ranks) if enforce_freeze else 0.0
            if enforce_freeze and core_drift > 1e-7:
                print(f"  [warn] core_drift={core_drift:.2e} clamped back to 0.0!", flush=True)

            dt_s = time.time() - t_step
            delta_l2 = math.sqrt(sum(float((p.detach() - init_params[n]).pow(2).sum().item()) for n, p in sidecar.named_parameters()))
            rec = {
                "phase": phase_name,
                "step": step,
                "lr": lr_now,
                "kl_teacher": round(sum_kl_t / max(n_ok, 1), 5),
                "kl_anchor": round(sum_kl_r / max(n_ok, 1), 5),
                "orth_loss": round(orth_val, 6),
                "core_drift": float(core_drift),
                "grad_norm": round(gnorm, 4),
                "delta_l2": round(delta_l2, 5),
                "toks": sum_toks,
                "n_rep": n_rep_step,
                "step_s": round(dt_s, 2),
                "vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
            }
            log_hist.append(rec)

            if step == 1 or step % 5 == 0 or step == steps:
                print(
                    f"[olora:{phase_name} {step:03d}/{steps}] lr={lr_now:.2e} kl_T={rec['kl_teacher']:.4f} "
                    f"kl_a={rec['kl_anchor']:.4f} orth={rec['orth_loss']:.5f} core_drift={core_drift:.1e} "
                    f"gn={rec['grad_norm']:.3f} dL2={rec['delta_l2']:.4f} toks={sum_toks} rep={n_rep_step}/{grad_accum} "
                    f"({dt_s:.1f}s) vram={rec['vram_gb']:.2f}G",
                    flush=True,
                )

            if step % save_every == 0 or step == steps:
                ckpt_p = out_dir / f"{ckpt_prefix}_step{step:04d}.loopbin"
                sidecar.to_loopbin(
                    ckpt_p,
                    notes=f"Pillar 5 O-LoRA {phase_name} step={step} kl_T={rec['kl_teacher']:.4f} orth={rec['orth_loss']:.5f} dL2={rec['delta_l2']:.4f}",
                )
                last_ckpt = ckpt_p
                (out_dir / f"{ckpt_prefix}_log.json").write_text(
                    json.dumps({"phase": phase_name, "history": log_hist}, indent=2),
                    encoding="utf-8",
                )
                print(f"  [SAVED O-LoRA .loopbin] -> {ckpt_p}", flush=True)
    finally:
        for h in handles:
            h.remove()

    print(f"=== OLORA_{phase_name.upper()}_COMPLETE in {time.time()-t_phase:.1f}s -> {last_ckpt.name} ===", flush=True)
    return last_ckpt, log_hist


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./models/MiniCPM5-15B-A2.5B")
    ap.add_argument("--init-adapter", required=True, help="Starting widened r=64 .loopbin")
    ap.add_argument("--anchor-adapter", default="", help="Immutable RC1 widened r=64 .loopbin (defaults to init-adapter)")
    ap.add_argument("--teacher-adapter", default="", help="Privileged teacher .loopbin (defaults to init-adapter)")
    ap.add_argument("--rollouts-jsonl", required=True, help="Primary long-cap on-policy rollouts JSONL")
    ap.add_argument("--replay-jsonl", default="", help="Short-cap + TruthRL replay rollouts JSONL")
    ap.add_argument("--replay-frac", type=float, default=0.30, help="Fraction of replay sequences per batch")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt-prefix", default="rc2_olora")
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=15)
    ap.add_argument("--beta-anchor", type=float, default=0.30)
    ap.add_argument("--l2-anchor", type=float, default=1.5e-3)
    ap.add_argument("--lambda-orth", type=float, default=0.08, help="O-LoRA orthogonality loss weight")
    ap.add_argument("--freeze-core-ranks", type=int, default=16, help="Hard-freeze core ranks 0..r0-1")
    ap.add_argument("--max-seq-len", type=int, default=2800)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=70)
    ap.add_argument("--harmonize-steps", type=int, default=0, help="Optional Stage-2 Gentle Harmonization steps in same process")
    ap.add_argument("--harmonize-lr", type=float, default=1.5e-5)
    ap.add_argument("--harmonize-core-lr-mult", type=float, default=0.1)
    ap.add_argument("--harmonize-beta-anchor", type=float, default=0.40)
    ap.add_argument("--harmonize-l2-anchor", type=float, default=5e-3)
    ap.add_argument("--seed", type=int, default=202612085)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    anchor_path = args.anchor_adapter or args.init_adapter
    teacher_path = args.teacher_adapter or args.init_adapter

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    think_open_id = tokenizer.convert_tokens_to_ids("<think>")
    think_close_id = tokenizer.convert_tokens_to_ids("</think>")
    if think_open_id is None or think_open_id < 0:
        think_open_id = 8
    if think_close_id is None or think_close_id < 0:
        think_close_id = 9

    base_model = load_quantized_minicpm5(args.model_dir, device)

    sidecar = MiniCPM5LoopV2Sidecar.from_loopbin(args.init_adapter).to(device)
    anchor_sidecar = MiniCPM5LoopV2Sidecar.from_loopbin(anchor_path).to(device)
    anchor_sidecar.eval()
    for p in anchor_sidecar.parameters():
        p.requires_grad_(False)

    if teacher_path == anchor_path:
        teacher_sidecar = anchor_sidecar
    else:
        teacher_sidecar = MiniCPM5LoopV2Sidecar.from_loopbin(teacher_path).to(device)
        teacher_sidecar.eval()
        for p in teacher_sidecar.parameters():
            p.requires_grad_(False)

    core_ref_params = {k: v.detach().clone() for k, v in anchor_sidecar.named_parameters()}
    init_params = {k: v.detach().clone() for k, v in sidecar.named_parameters()}
    core_basis_hat = build_core_basis_hat(anchor_sidecar, args.freeze_core_ranks)
    print(
        f"[olora] Init={Path(args.init_adapter).name} Anchor={Path(anchor_path).name} "
        f"Teacher={Path(teacher_path).name} | O-LoRA basis tensors={len(core_basis_hat)} (r0={args.freeze_core_ranks})",
        flush=True,
    )

    if args.verify_only:
        handles, tr_params = apply_core_freeze(sidecar, args.freeze_core_ranks)
        opt = torch.optim.AdamW(tr_params, lr=1e-4, weight_decay=0.0)
        smp = tokenize_pair(
            tokenizer,
            "What is 17 * 23? Show steps inside <think> and give the boxed answer.",
            "<think>\n17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.\n</think>\n\\boxed{391}",
            "17 * 23 = 391.",
            max_seq_len=512,
        )
        assert smp is not None
        s_ids = torch.tensor([smp["s_ids"]], dtype=torch.long, device=device)
        t_ids = torch.tensor([smp["t_ids"]], dtype=torch.long, device=device)
        s_th, s_po = build_think_masks(smp["s_ids"], smp["s_plen"], think_open_id, think_close_id)
        t_th, t_po = build_think_masks(smp["t_ids"], smp["t_plen"], think_open_id, think_close_id)
        with torch.no_grad():
            h_t = looped_forward_hidden(base_model, teacher_sidecar, t_ids, torch.tensor([t_th], device=device), torch.tensor([t_po], device=device), use_grad=False)[0, smp["t_plen"] - 1 : -1]
            h_r = looped_forward_hidden(base_model, anchor_sidecar, s_ids, torch.tensor([s_th], device=device), torch.tensor([s_po], device=device), use_grad=False)[0, smp["s_plen"] - 1 : -1]
        h_s = looped_forward_hidden(base_model, sidecar, s_ids, torch.tensor([s_th], device=device), torch.tensor([s_po], device=device), use_grad=True)[0, smp["s_plen"] - 1 : -1]
        loss, kl_t, kl_r = chunked_reverse_kl(base_model.lm_head, h_s, h_t, h_r, chunk_size=args.chunk_size, beta_anchor=args.beta_anchor)
        orth = compute_olora_orth_loss(sidecar, core_basis_hat, args.freeze_core_ranks)
        (loss + args.lambda_orth * orth).backward()
        opt.step()
        drift = enforce_and_check_core_freeze(sidecar, core_ref_params, args.freeze_core_ranks)
        new_delta = math.sqrt(sum(float((p.detach() - init_params[n]).pow(2).sum().item()) for n, p in sidecar.named_parameters()))
        for h in handles:
            h.remove()
        assert drift == 0.0, f"FATAL: core_drift={drift} != 0.0"
        assert new_delta > 0.0, "FATAL: new ranks did not update!"
        print(f"=== OLORA_VERIFY_OK kl_T={kl_t:.4f} orth={orth.item():.6f} core_drift={drift:.1e} new_delta={new_delta:.5f} ===", flush=True)
        return 0

    primary_samples = load_tokenized_jsonl(Path(args.rollouts_jsonl), tokenizer, args.max_seq_len, "primary")
    replay_samples = (
        load_tokenized_jsonl(Path(args.replay_jsonl), tokenizer, min(args.max_seq_len, 1800), "replay")
        if args.replay_jsonl and Path(args.replay_jsonl).exists()
        else []
    )
    print(
        f"[olora] Tokenized primary={len(primary_samples)} (max_seq={args.max_seq_len}) | "
        f"replay={len(replay_samples)} (replay_frac={args.replay_frac:.2f})",
        flush=True,
    )
    assert len(primary_samples) >= args.grad_accum, "Not enough primary rollouts!"

    # Stage 1: Hard-Frozen O-LoRA (0..15 BIT-EXACT RC1, 16..63 orthogonal new capacity)
    s1_ckpt, _ = run_training_phase(
        phase_name="stage1_frozen",
        base_model=base_model,
        sidecar=sidecar,
        teacher_sidecar=teacher_sidecar,
        anchor_sidecar=anchor_sidecar,
        core_ref_params=core_ref_params,
        init_params=init_params,
        core_basis_hat=core_basis_hat,
        primary_samples=primary_samples,
        replay_samples=replay_samples,
        replay_frac=args.replay_frac,
        think_open_id=think_open_id,
        think_close_id=think_close_id,
        device=device,
        out_dir=out_dir,
        ckpt_prefix=args.ckpt_prefix,
        steps=args.steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        beta_anchor=args.beta_anchor,
        l2_anchor=args.l2_anchor,
        lambda_orth=args.lambda_orth,
        chunk_size=args.chunk_size,
        save_every=args.save_every,
        freeze_core_ranks=args.freeze_core_ranks,
        harmonize_core_lr_mult=0.0,
    )

    # Optional Stage 2: Gentle Harmonization in the SAME process (0 model reload!)
    if args.harmonize_steps > 0:
        harm_init = {k: v.detach().clone() for k, v in sidecar.named_parameters()}
        run_training_phase(
            phase_name="stage2_harmonize",
            base_model=base_model,
            sidecar=sidecar,
            teacher_sidecar=teacher_sidecar,
            anchor_sidecar=anchor_sidecar,
            core_ref_params=core_ref_params,
            init_params=harm_init,
            core_basis_hat=core_basis_hat,
            primary_samples=primary_samples,
            replay_samples=replay_samples,
            replay_frac=max(args.replay_frac, 0.35),
            think_open_id=think_open_id,
            think_close_id=think_close_id,
            device=device,
            out_dir=out_dir,
            ckpt_prefix=f"{args.ckpt_prefix}_harm",
            steps=args.harmonize_steps,
            grad_accum=args.grad_accum,
            lr=args.harmonize_lr,
            min_lr_ratio=0.1,
            warmup_steps=min(8, args.harmonize_steps // 4),
            beta_anchor=args.harmonize_beta_anchor,
            l2_anchor=args.harmonize_l2_anchor,
            lambda_orth=args.lambda_orth * 0.65,
            chunk_size=args.chunk_size,
            save_every=args.harmonize_steps,
            freeze_core_ranks=args.freeze_core_ranks,
            harmonize_core_lr_mult=args.harmonize_core_lr_mult,
        )

    gc.collect()
    torch.cuda.empty_cache()
    print(f"=== PILLAR5_OLORA_RUN_ALL_DONE ({s1_ckpt.name}) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
