#pragma once

// Native C++/CUDA/Metal/Vulkan Looped Transformer Runtime for OpenBMB MiniCPM5-15B-A2.5B
// Supports BOTH .loopbin v1 (Phase 6-10) AND .loopbin v2 (Phase 11, 100% v1 backward-compatible):
//   1. Training-free / ODE-damped + LoopCD-Hidden looping via env:
//        LLAMA_MINICPM5_LOOP_SPEC="start:end:passes:gs:omega[:ref[:ee_cos]]"
//   2. Trained Gated Workspace Looped Adapter (.loopbin v1/v2, magic "MCPMLOOP"):
//        LLAMA_MINICPM5_LOOP_ADAPTER="/path/to/adapter.loopbin"
//      - WorkspaceEntry (Global or GroupedRMSNorm + RMS-matched state bridge + low-rank [2H->R->H])
//      - [v2] GLM-5.4 Per-Token Progressive Entry Gate: 2*sigmoid(silu([ns,na]@Ga)@Gb + bg) (exact 1.0 @ zero-init)
//      - [v2] GLM-5.4 Per-Token Progressive Exit Gate: omega_base + 0.35*tanh(silu([nl,nr]@Goa)@Gob + bo)
//      - [v2] Per-head GroupedRMSNorm (norm_groups=16 -> head_dim=128) + per-group RMS match
//      - [v2] Strata (q4_loop.hpp) Gated silu Residual-Diff Core Mixer: x*(1+dk) + sigmoid(g)*up(silu(down(grms(m_prev-x)*mn)))
//      - [v2] Post-</think> Dual-Coda Adaptation (L18..27, active ONLY when !in_think, exact 0 @ zero-init)
//      - [v2] Pass-conditioned MoE router bias delta (unclamped +-0.25 in RLVR)
//      - [v2] GLM-5.4 LLAMA_MINICPM5_REASONING_EFFORT=low|medium|high|max
//      - [v2] 0xBakeer Prompt-Split (T_prompt=1 -> T_gen=T, LLAMA_MINICPM5_LOOP_PROMPT_SPLIT=1)
//      - [v2] Anti-Empty-Answer Guard (suppresses <|im_end|> token 130073 by -30.0 while ans_tok_count <= 1 after </think>)
//      - True token-level HARD dynamic early-exit + < 0.3 ms GPU hot-reload + DSpark compatibility.
//
// Memory cost on 8 GB edge GPUs: ~0.4-3.5 MiB GPU RAM, 0 extra KV cache RAM (shared/final-pass KV).

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifndef _WIN32
#include <sys/stat.h>
#endif

struct minicpm5_loop_runtime {
    bool        enabled          = false;
    uint32_t    format_version   = 1;
    int32_t     model_layers     = 28;
    int32_t     hidden_size      = 2048;
    int32_t     n_expert         = 160;
    int32_t     loop_start       = 10;
    int32_t     loop_end         = 20;   // exclusive: loops layers [loop_start .. loop_end - 1]
    int32_t     num_passes       = 1;    // 1 = disabled, 2..3 = looped
    int32_t     rank_entry       = 0;
    int32_t     rank_mix         = 0;
    int32_t     norm_groups      = 1;    // v1=1 (global RMSNorm); v2=16 (per-head GroupedRMSNorm, D=128)
    int32_t     rank_gate_entry  = 0;    // v2 GLM-5.4 per-token progressive entry gate rank
    int32_t     rank_gate_exit   = 0;    // v2 GLM-5.4 per-token progressive exit gate rank
    bool        mix_gated_diff   = false;// v2 Strata q4_loop.hpp gated silu residual-diff core mixer
    int32_t     rank_coda        = 0;    // v2 post-</think> Dual-Coda LoRA rank (L18..27)
    bool        prompt_split     = false;// v2 0xBakeer Prompt-Split (T_prompt=1 -> T_gen=T)
    float       loopcd_omega     = 0.0f;
    bool        loopcd_ref_first = false; // false = "prev" (T-2), true = "first" (pass 0)
    float       early_exit_cos   = 0.0f;  // soft gate: if > 0, smoothly damp pass >= 1 when cos(anchor, h0) >= thresh
    bool        use_router_delta = false;
    float       scalar_gs        = 0.0f;  // used in zero-file env mode when ws_gs == nullptr

    // True token-level HARD dynamic early-exit controls (decode n_tokens == 1)
    float       hard_ee_cos        = 0.0f;  // >0: skip Pass 2 when cos >= thresh; <0: force skip; 0: off
    bool        hard_ee_think_only = false; // true: skip Pass 2 whenever !in_think
    bool        hard_ee_log        = false;
    mutable int exec_stage         = 0;     // 0=full, 1=stage1(0..loop_end-1), 2=stage2_fast(loop_end..end), 3=stage2_loop(pass2+coda), 4=28L fast
    mutable bool in_think          = false;

    // Phase 10C & Phase 11 controls: opt-in <think> budget + Anti-Empty-Answer Guard + Reasoning Effort + DSpark tap
    int32_t     think_budget             = 0;  // >0: smoothly ramp </think> logit and cap at budget tokens
    int32_t     think_budget_ramp        = 48; // smooth quadratic ramp window before think_budget
    bool        anti_empty_ans           = true; // Phase 11: suppress <|im_end|> (130073) while ans_tok_count <= 1 after </think>
    bool        dspark_tap_pass0         = true; // Phase 11: tap Pass-0 hidden at L13 for DSpark by default (0 = tap final pass)
    std::string reasoning_effort;                // "", "low", "medium", "high", "max"
    struct seq_think_state {
        bool    in_think          = false;
        int32_t think_tok_count   = 0;
        bool    just_closed_think = false;
        int32_t ans_tok_count     = 0;
    };
    mutable std::array<seq_think_state, 64> seq_states;
    mutable std::vector<int32_t>            out_row_seq_id;
    mutable std::vector<uint8_t>            out_row_applied;

    mutable int32_t think_tok_count      = 0;
    mutable bool just_closed_think       = false;
    mutable int32_t ans_tok_count        = 0;
    mutable bool budget_applied_this_step = false;
    mutable uint64_t budget_triggers     = 0;
    mutable uint64_t anti_empty_triggers = 0;

    // Phase 10D: Optional 28L non-looped prefill on long contexts (while keeping 34L looped decode)
    int32_t     skip_long_prefill_n      = 0;  // >0: skip Pass 2 during multi-token prefill when max_pos >= N
    mutable uint64_t long_prefill_skips  = 0;

    // Hard early-exit telemetry
    mutable uint64_t ee_total          = 0;
    mutable uint64_t ee_skipped        = 0;
    mutable uint64_t ee_skipped_cos    = 0;
    mutable uint64_t ee_skipped_ans    = 0;
    mutable double   ee_cos_sum        = 0.0;
    mutable float    ee_cos_min        =  2.0f;
    mutable float    ee_cos_max        = -2.0f;
    mutable std::vector<float> ee_cos_recent;

    // Resident GPU (or fallback CPU) adapter tensors allocated once at model load
    ggml_context *          ctx    = nullptr;
    ggml_backend_buffer_t   buf    = nullptr;
    ggml_context *          ee_ctx = nullptr;
    ggml_backend_buffer_t   ee_buf = nullptr;

    // v1 WorkspaceEntry tensors
    ggml_tensor * ws_norm_s    = nullptr; // [H]
    ggml_tensor * ws_norm_a    = nullptr; // [H]
    ggml_tensor * ws_gs        = nullptr; // [H, P]  (P = num_passes - 1)
    ggml_tensor * ws_gm        = nullptr; // [H, P]
    ggml_tensor * ws_entry_a   = nullptr; // [2H, R]
    ggml_tensor * ws_entry_b   = nullptr; // [R, H]

    // v2 GLM-5.4 Per-Token Progressive Entry Gate
    ggml_tensor * ws_gate_a    = nullptr; // [2H, Rg]
    ggml_tensor * ws_gate_b    = nullptr; // [Rg, H]
    ggml_tensor * ws_gate_bias = nullptr; // [H, P]

    // v2 GLM-5.4 Per-Token Progressive Exit Gate
    ggml_tensor * exit_gate_a    = nullptr; // [2H, Ro]
    ggml_tensor * exit_gate_b    = nullptr; // [Ro, H]
    ggml_tensor * exit_gate_bias = nullptr; // [H]

    // Per-core-layer CrossPassMixer (v1 linear or v2 Strata gated silu residual-diff)
    ggml_tensor * mix_norm     = nullptr; // [H, C]
    ggml_tensor * mix_dk       = nullptr; // [H, C, P]
    ggml_tensor * mix_g        = nullptr; // [H, C, P]
    ggml_tensor * mix_a        = nullptr; // [H, R_mix, C]
    ggml_tensor * mix_b        = nullptr; // [R_mix, H, C]

    // v2 Post-</think> Dual-Coda Adaptation (L_end .. model_layers - 1, active only when !in_think)
    ggml_tensor * coda_norm    = nullptr; // [H, C_coda]
    ggml_tensor * coda_g       = nullptr; // [H, C_coda]
    ggml_tensor * coda_a       = nullptr; // [H, R_coda, C_coda]
    ggml_tensor * coda_b       = nullptr; // [R_coda, H, C_coda]

    ggml_tensor * router_delta = nullptr; // [n_expert, C, P]
    ggml_tensor * ws_omega     = nullptr; // [1] (GPU scalar for zero-rebuild hot-reload of LoopCD omega)

    // Tiny resident GPU scratch tensors for 2-stage hard early-exit (~16 KiB)
    ggml_tensor * ee_anchor    = nullptr; // [H, 1] F32
    ggml_tensor * ee_h0        = nullptr; // [H, 1] F32
    ggml_tensor * ee_cos       = nullptr; // [1, 1] F32
    ggml_tensor * ee_mprev     = nullptr; // [H, C] F32 (only if rank_mix > 0)

    std::string   adapter_file;
    bool          hot_reload   = false;
    int64_t       last_mtime_ns = 0;
    mutable std::mutex reload_mtx;

    ~minicpm5_loop_runtime() {
        if (ee_total > 0) {
            log_ee_stats(true);
        }
        reset();
    }

    int32_t core_len() const {
        return std::max(0, loop_end - loop_start);
    }

    int32_t coda_len() const {
        return std::max(0, model_layers - loop_end);
    }

    bool hard_ee_enabled() const {
        return enabled && num_passes >= 2 && loop_end < model_layers &&
               ee_anchor != nullptr && ee_h0 != nullptr && ee_cos != nullptr &&
               (hard_ee_cos != 0.0f || hard_ee_think_only);
    }

    void prepare_output_rows(int32_t n_outputs, const int32_t * out_ids, int32_t * const * batch_seq_id) const {
        if (n_outputs <= 0) {
            out_row_seq_id.clear();
            out_row_applied.clear();
            return;
        }
        out_row_seq_id.assign((size_t) n_outputs, 0);
        out_row_applied.assign((size_t) n_outputs, 0);
        if (out_ids && batch_seq_id) {
            for (int32_t j = 0; j < n_outputs; ++j) {
                const int32_t bid = out_ids[j];
                if (bid >= 0 && batch_seq_id[bid]) {
                    const int32_t sid = batch_seq_id[bid][0];
                    out_row_seq_id[j] = (sid >= 0 && sid < 64) ? sid : 0;
                }
            }
        }
        budget_applied_this_step = false;
    }

    void observe_tokens(const int32_t * tokens, int32_t n_tokens) const {
        observe_tokens(tokens, nullptr, nullptr, n_tokens);
    }

    void observe_tokens(const int32_t * tokens, const int32_t * pos, int32_t * const * seq_id, int32_t n_tokens) const {
        budget_applied_this_step = false;
        if (!tokens || n_tokens <= 0) {
            return;
        }
        // Count tokens per seq_id in this ubatch so prompt prefills (cnt > 16 or pos == 0) only reset THAT seq_id!
        int32_t seq_cnt[64] = {};
        uint8_t seq_has_pos0[64] = {};
        for (int32_t i = 0; i < n_tokens; ++i) {
            int32_t sid = (seq_id && seq_id[i]) ? seq_id[i][0] : 0;
            if (sid < 0 || sid >= 64) sid = 0;
            seq_cnt[sid]++;
            if (pos && pos[i] == 0) seq_has_pos0[sid] = 1;
        }
        for (int32_t s = 0; s < 64; ++s) {
            if (seq_cnt[s] > 16 || seq_has_pos0[s]) {
                seq_states[s] = seq_think_state{};
            }
        }
        // MiniCPM5-15B-A2.5B special token IDs: <think>=8, </think>=9, <|im_start|>=130072, <|im_end|>=130073
        bool any_in_think = false;
        int32_t last_sid = 0;
        for (int32_t i = 0; i < n_tokens; ++i) {
            int32_t sid = (seq_id && seq_id[i]) ? seq_id[i][0] : 0;
            if (sid < 0 || sid >= 64) sid = 0;
            last_sid = sid;
            auto & st = seq_states[sid];
            const int32_t t = tokens[i];
            if (t == 8) {
                st.in_think = true;
                st.think_tok_count = 0;
                st.just_closed_think = false;
                st.ans_tok_count = 0;
            } else if (t == 9) {
                st.in_think = false;
                st.think_tok_count = 0;
                st.just_closed_think = true;
                st.ans_tok_count = 0;
            } else if (t == 130072 || t == 130073) {
                st.in_think = false;
                st.think_tok_count = 0;
                st.just_closed_think = false;
                st.ans_tok_count = 0;
            } else if (seq_cnt[sid] <= 16) {
                if (st.in_think) {
                    st.think_tok_count++;
                } else if (st.just_closed_think) {
                    st.ans_tok_count++;
                }
            }
            if (st.in_think) any_in_think = true;
        }
        // Keep legacy scalar fields synced for single-slot (-np 1) & graph-level flags
        in_think          = any_in_think;
        think_tok_count   = seq_states[last_sid].think_tok_count;
        just_closed_think = seq_states[last_sid].just_closed_think;
        ans_tok_count     = seq_states[last_sid].ans_tok_count;
    }

    // Opt-in soft <think> budget controller + Phase 11 Anti-Empty-Answer Guard (per-seq_id safe for -np > 1!)
    void apply_think_budget(float * row_logits, int32_t n_vocab, int32_t row_idx = -1) const {
        if (!row_logits || n_vocab <= 9) {
            return;
        }
        int32_t sid = 0;
        if (row_idx >= 0 && (size_t) row_idx < out_row_seq_id.size()) {
            if (out_row_applied[row_idx]) {
                return;
            }
            out_row_applied[row_idx] = 1;
            sid = out_row_seq_id[row_idx];
        } else {
            if (budget_applied_this_step) {
                return;
            }
            budget_applied_this_step = true;
        }
        if (sid < 0 || sid >= 64) sid = 0;
        const auto & st = seq_states[sid];

        // Phase 11 Anti-Empty-Answer Guard: prevent emitting <|im_end|> (130073) immediately after </think>
        // before at least 2 post-</think> tokens (e.g. "\n\n" + first content token) have been emitted.
        if (anti_empty_ans && !st.in_think && st.just_closed_think && st.ans_tok_count <= 1 && n_vocab > 130073) {
            row_logits[130073] -= 30.0f;
            anti_empty_triggers++;
        }

        if (think_budget <= 0 || !st.in_think) {
            return;
        }
        if (st.think_tok_count >= think_budget) {
            row_logits[9] += 50.0f;
            budget_triggers++;
        } else if (st.think_tok_count >= think_budget - think_budget_ramp) {
            const float denom = (float) std::max<int32_t>(1, think_budget_ramp);
            const float frac  = (float) (st.think_tok_count - (think_budget - think_budget_ramp)) / denom;
            row_logits[9] += 10.0f * frac * frac;
        }
    }

    bool should_skip_long_prefill(int32_t n_tokens, int32_t max_pos) const {
        if (!enabled || num_passes < 2 || n_tokens <= 1) {
            return false;
        }
        if (prompt_split && n_tokens > 16) {
            long_prefill_skips++;
            return true;
        }
        if (skip_long_prefill_n > 0 && (max_pos >= skip_long_prefill_n || n_tokens >= skip_long_prefill_n)) {
            long_prefill_skips++;
            return true;
        }
        return false;
    }

    void record_preskip(bool is_force) const {
        ee_total++;
        ee_skipped++;
        if (is_force) {
            ee_skipped_cos++;
        } else {
            ee_skipped_ans++;
        }
        if (hard_ee_log && (ee_total % 200 == 0)) {
            log_ee_stats(false);
        }
    }

    void record_preloop() const {
        ee_total++;
        if (hard_ee_log && (ee_total % 200 == 0)) {
            log_ee_stats(false);
        }
    }

    bool decide_skip_pass2(float cos_val) const {
        ee_total++;
        ee_cos_sum += (double) cos_val;
        if (cos_val < ee_cos_min) ee_cos_min = cos_val;
        if (cos_val > ee_cos_max) ee_cos_max = cos_val;
        if (hard_ee_log && ee_cos_recent.size() < 4096) {
            ee_cos_recent.push_back(cos_val);
        }

        bool skip = false;
        if (hard_ee_cos < 0.0f) {
            skip = true;
            ee_skipped_cos++;
        } else if (hard_ee_think_only && !in_think) {
            skip = true;
            ee_skipped_ans++;
        } else if (hard_ee_cos > 0.0f && cos_val >= hard_ee_cos) {
            skip = true;
            ee_skipped_cos++;
        }
        if (skip) {
            ee_skipped++;
        }
        if (hard_ee_log && (ee_total % 200 == 0)) {
            log_ee_stats(false);
        }
        return skip;
    }

    void log_ee_stats(bool final_summary) const {
        if (ee_total == 0) return;
        const double pct = 100.0 * (double) ee_skipped / (double) ee_total;
        const uint64_t n_cos = ee_total - ee_skipped_ans;
        const double mean_c = n_cos > 0 ? (ee_cos_sum / (double) n_cos) : 0.0;
        if (!ee_cos_recent.empty()) {
            std::vector<float> tmp = ee_cos_recent;
            std::sort(tmp.begin(), tmp.end());
            auto pct_at = [&](double q) -> float {
                size_t idx = (size_t) std::min<double>((double) (tmp.size() - 1), std::max<double>(0.0, q * (double) (tmp.size() - 1)));
                return tmp[idx];
            };
            fprintf(stderr, "[loop-ee]%s total=%llu skipped=%llu (%.1f%%: cos=%llu ans=%llu) cos mean=%.4f min=%.4f p25=%.4f p50=%.4f p75=%.4f p90=%.4f max=%.4f anti_empty=%llu\n",
                    final_summary ? " [FINAL]" : "",
                    (unsigned long long) ee_total,
                    (unsigned long long) ee_skipped,
                    pct,
                    (unsigned long long) ee_skipped_cos,
                    (unsigned long long) ee_skipped_ans,
                    mean_c, ee_cos_min,
                    pct_at(0.25), pct_at(0.50), pct_at(0.75), pct_at(0.90),
                    ee_cos_max,
                    (unsigned long long) anti_empty_triggers);
        } else {
            fprintf(stderr, "[loop-ee]%s total=%llu skipped=%llu (%.1f%%: cos=%llu ans=%llu) cos mean=%.4f min=%.4f max=%.4f anti_empty=%llu\n",
                    final_summary ? " [FINAL]" : "",
                    (unsigned long long) ee_total,
                    (unsigned long long) ee_skipped,
                    pct,
                    (unsigned long long) ee_skipped_cos,
                    (unsigned long long) ee_skipped_ans,
                    mean_c, ee_cos_min, ee_cos_max,
                    (unsigned long long) anti_empty_triggers);
        }
        fflush(stderr);
    }

    void reset() {
        if (ee_buf) {
            ggml_backend_buffer_free(ee_buf);
            ee_buf = nullptr;
        }
        if (ee_ctx) {
            ggml_free(ee_ctx);
            ee_ctx = nullptr;
        }
        if (buf) {
            ggml_backend_buffer_free(buf);
            buf = nullptr;
        }
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        ws_norm_s = ws_norm_a = ws_gs = ws_gm = ws_entry_a = ws_entry_b = nullptr;
        ws_gate_a = ws_gate_b = ws_gate_bias = nullptr;
        exit_gate_a = exit_gate_b = exit_gate_bias = nullptr;
        mix_norm = mix_dk = mix_g = mix_a = mix_b = nullptr;
        coda_norm = coda_g = coda_a = coda_b = nullptr;
        router_delta = nullptr;
        ws_omega = nullptr;
        ee_anchor = ee_h0 = ee_cos = ee_mprev = nullptr;
        adapter_file.clear();
        hot_reload = false;
        last_mtime_ns = 0;
        format_version = 1;
        norm_groups = 1;
        rank_gate_entry = 0;
        rank_gate_exit = 0;
        mix_gated_diff = false;
        rank_coda = 0;
        prompt_split = false;
        hard_ee_cos = 0.0f;
        hard_ee_think_only = false;
        hard_ee_log = false;
        exec_stage = 0;
        in_think = false;
        think_budget = 0;
        think_budget_ramp = 48;
        anti_empty_ans = true;
        dspark_tap_pass0 = true;
        reasoning_effort.clear();
        think_tok_count = 0;
        just_closed_think = false;
        ans_tok_count = 0;
        budget_applied_this_step = false;
        for (auto & s : seq_states) s = seq_think_state{};
        out_row_seq_id.clear();
        out_row_applied.clear();
        budget_triggers = 0;
        anti_empty_triggers = 0;
        skip_long_prefill_n = 0;
        long_prefill_skips = 0;
        ee_total = ee_skipped = ee_skipped_cos = ee_skipped_ans = 0;
        ee_cos_sum = 0.0;
        ee_cos_min = 2.0f;
        ee_cos_max = -2.0f;
        ee_cos_recent.clear();
        enabled = false;
        num_passes = 1;
    }

    void init_hard_ee(ggml_backend_buffer_type_t buft) {
        if (const char * v = std::getenv("LLAMA_MINICPM5_LOOP_HARD_EE_COS")) {
            if (*v) hard_ee_cos = std::strtof(v, nullptr);
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY")) {
            hard_ee_think_only = (*v && v[0] != '0');
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_LOOP_HARD_EE_LOG")) {
            hard_ee_log = (*v && v[0] != '0');
        }
        // Apply GLM-5.4 reasoning_effort defaults if env didn't explicitly override hard_ee_cos
        if (!reasoning_effort.empty()) {
            const bool has_explicit_cos = (std::getenv("LLAMA_MINICPM5_LOOP_HARD_EE_COS") != nullptr);
            if (reasoning_effort == "low" && !has_explicit_cos) {
                hard_ee_cos = -1.0f;
            } else if ((reasoning_effort == "medium" || reasoning_effort == "high" || reasoning_effort == "max") && !has_explicit_cos) {
                hard_ee_think_only = true;
            }
        }
        if (!(hard_ee_cos != 0.0f || hard_ee_think_only)) {
            return;
        }
        if (loop_end >= model_layers) {
            LLAMA_LOG_WARN("[loop] hard early-exit disabled because loop_end (%d) >= model_layers (%d)\n",
                           loop_end, model_layers);
            hard_ee_cos = 0.0f;
            hard_ee_think_only = false;
            return;
        }
        const size_t ee_ctx_mem = ggml_tensor_overhead() * 8;
        struct ggml_init_params ip = { ee_ctx_mem, nullptr, true };
        ee_ctx = ggml_init(ip);
        if (!ee_ctx) {
            throw std::runtime_error("ggml_init failed for hard early-exit scratch");
        }
        ee_anchor = ggml_new_tensor_2d(ee_ctx, GGML_TYPE_F32, hidden_size, 1);
        ee_h0     = ggml_new_tensor_2d(ee_ctx, GGML_TYPE_F32, hidden_size, 1);
        ee_cos    = ggml_new_tensor_2d(ee_ctx, GGML_TYPE_F32, 1, 1);
        if (rank_mix > 0) {
            ee_mprev = ggml_new_tensor_2d(ee_ctx, GGML_TYPE_F32, hidden_size, core_len());
        }
        if (!buft) {
            buft = ggml_backend_cpu_buffer_type();
        }
        ee_buf = ggml_backend_alloc_ctx_tensors_from_buft(ee_ctx, buft);
        if (!ee_buf) {
            throw std::runtime_error("failed to allocate backend buffer for hard early-exit scratch");
        }
        ggml_backend_buffer_set_usage(ee_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        fprintf(stderr, "[loop] hard early-exit enabled: hard_ee_cos=%.4f, think_only=%s, log=%s (%.1f KiB on %s)\n",
                hard_ee_cos,
                hard_ee_think_only ? "on" : "off",
                hard_ee_log ? "on" : "off",
                (double) ggml_backend_buffer_get_size(ee_buf) / 1024.0,
                ggml_backend_buffer_name(ee_buf));
        fflush(stderr);
    }

    static int64_t file_mtime_ns(const std::string & path) {
#ifdef _WIN32
        struct _stat64 st {};
        if (_stat64(path.c_str(), &st) == 0) {
            return (int64_t) st.st_mtime * 1000000000LL;
        }
#else
        struct stat st {};
        if (stat(path.c_str(), &st) == 0) {
#ifdef __APPLE__
            return (int64_t) st.st_mtimespec.tv_sec * 1000000000LL + (int64_t) st.st_mtimespec.tv_nsec;
#else
            return (int64_t) st.st_mtim.tv_sec * 1000000000LL + (int64_t) st.st_mtim.tv_nsec;
#endif
        }
#endif
        return 0;
    }

    static std::vector<float> transpose_2d(const float * src, int64_t rows, int64_t cols) {
        std::vector<float> out((size_t) rows * (size_t) cols);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                out[(size_t) c * (size_t) rows + (size_t) r] = src[(size_t) r * (size_t) cols + (size_t) c];
            }
        }
        return out;
    }

    void init_phase10_controls() {
        // Phase 11: GLM-5.4 unified reasoning effort knob (low|medium|high|max)
        if (const char * v = std::getenv("LLAMA_MINICPM5_REASONING_EFFORT")) {
            if (*v) {
                reasoning_effort = v;
                for (auto & ch : reasoning_effort) ch = (char) std::tolower((unsigned char) ch);
                if (reasoning_effort == "low")         think_budget = 256;
                else if (reasoning_effort == "medium") think_budget = 700;
                else if (reasoning_effort == "high")   think_budget = 1100;
                else if (reasoning_effort == "max")    think_budget = 1500;
            }
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_THINK_BUDGET")) {
            if (*v) think_budget = std::max(0, std::atoi(v));
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_THINK_BUDGET_RAMP")) {
            if (*v) think_budget_ramp = std::max(1, std::atoi(v));
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_ANTI_EMPTY_ANS")) {
            anti_empty_ans = (*v && v[0] != '0');
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_LOOP_PROMPT_SPLIT")) {
            prompt_split = (*v && v[0] != '0');
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_DSPARK_TAP_PASS0")) {
            dspark_tap_pass0 = (*v && v[0] != '0');
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_LOOP_SKIP_LONG_PREFILL")) {
            if (*v) skip_long_prefill_n = std::max(0, std::atoi(v));
        }
        if (think_budget > 0 || !reasoning_effort.empty()) {
            fprintf(stderr, "[loop] controls: effort='%s' think_budget=%d ramp=%d anti_empty=%s prompt_split=%s dspark_tap_p0=%s\n",
                    reasoning_effort.c_str(), think_budget, think_budget_ramp,
                    anti_empty_ans ? "on" : "off",
                    prompt_split ? "on" : "off",
                    dspark_tap_pass0 ? "on" : "off");
            fflush(stderr);
        }
        if (skip_long_prefill_n > 0) {
            fprintf(stderr, "[loop] long-context 28L prefill enabled: skip_long_prefill_n=%d (34L looped decode preserved)\n",
                    skip_long_prefill_n);
            fflush(stderr);
        }
    }

    bool init_from_env(int32_t model_n_layer, int32_t model_n_embd, int32_t model_n_expert, ggml_backend_buffer_type_t buft) {
        reset();
        model_layers = model_n_layer;
        hidden_size  = model_n_embd;
        n_expert     = model_n_expert;

        init_phase10_controls();

        const char * adapter_path = std::getenv("LLAMA_MINICPM5_LOOP_ADAPTER");
        const char * spec_env     = std::getenv("LLAMA_MINICPM5_LOOP_SPEC");

        if (adapter_path && *adapter_path) {
            return load_loopbin(adapter_path, model_n_layer, buft);
        }
        if (spec_env && *spec_env) {
            return load_env_spec(spec_env, model_n_layer, buft);
        }
        return false;
    }

    bool load_env_spec(const std::string & spec, int32_t model_n_layer, ggml_backend_buffer_type_t buft) {
        // Format: start:end:passes:gs:omega[:ref[:ee_cos]]
        std::vector<std::string> parts;
        std::stringstream ss(spec);
        std::string item;
        while (std::getline(ss, item, ':')) {
            parts.push_back(item);
        }
        if (parts.size() < 5) {
            LLAMA_LOG_WARN("[loop] invalid LLAMA_MINICPM5_LOOP_SPEC='%s' (need start:end:passes:gs:omega[:ref[:ee_cos]])\n",
                           spec.c_str());
            return false;
        }
        loop_start       = std::atoi(parts[0].c_str());
        loop_end         = std::atoi(parts[1].c_str());
        num_passes       = std::atoi(parts[2].c_str());
        scalar_gs        = std::strtof(parts[3].c_str(), nullptr);
        loopcd_omega     = std::strtof(parts[4].c_str(), nullptr);
        loopcd_ref_first = (parts.size() >= 6 && parts[5] == "first");
        early_exit_cos   = (parts.size() >= 7) ? std::strtof(parts[6].c_str(), nullptr) : 0.0f;

        if (num_passes < 2 || loop_start < 1 || loop_end <= loop_start || loop_end > model_n_layer) {
            LLAMA_LOG_WARN("[loop] invalid loop span [%d,%d) passes=%d for n_layer=%d\n",
                           loop_start, loop_end, num_passes, model_n_layer);
            return false;
        }
        enabled = true;
        LLAMA_LOG_INFO("[loop] training-free mode enabled: core=[%d,%d) (%d layers), T=%d, gs=%.4f, omega=%.4f (%s), ee_cos=%.4f\n",
                       loop_start, loop_end, core_len(), num_passes, scalar_gs, loopcd_omega,
                       loopcd_ref_first ? "first" : "prev", early_exit_cos);
        init_hard_ee(buft);
        return true;
    }

    bool load_loopbin(const std::string & path, int32_t model_n_layer, ggml_backend_buffer_type_t buft) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("failed to open .loopbin adapter: " + path);
        }
        char magic[8] = {};
        f.read(magic, 8);
        if (std::memcmp(magic, "MCPMLOOP", 8) != 0) {
            throw std::runtime_error("invalid .loopbin magic in " + path);
        }
        uint32_t ver = 0, meta_len = 0;
        f.read(reinterpret_cast<char *>(&ver), 4);
        f.read(reinterpret_cast<char *>(&meta_len), 4);
        if ((ver != 1 && ver != 2) || meta_len == 0 || meta_len > (16u << 20)) {
            throw std::runtime_error("unsupported .loopbin version or header size in " + path);
        }
        format_version = ver;
        std::string meta_str(meta_len, '\0');
        f.read(meta_str.data(), meta_len);
        const size_t prefix = 16 + meta_len;
        const size_t pad = (64 - (prefix % 64)) % 64;
        if (pad > 0) {
            f.seekg((std::streamoff) pad, std::ios::cur);
        }

        const auto meta = nlohmann::json::parse(meta_str);
        const auto & cfg = meta.at("config");
        hidden_size      = cfg.value("hidden_size", hidden_size);
        n_expert         = cfg.value("n_expert", n_expert);
        loop_start       = cfg.at("loop_start").get<int32_t>();
        loop_end         = cfg.at("loop_end").get<int32_t>();
        num_passes       = cfg.at("num_passes").get<int32_t>();
        rank_entry       = cfg.value("rank_entry", 0);
        rank_mix         = cfg.value("rank_mix", 0);
        norm_groups      = cfg.value("norm_groups", 1);
        rank_gate_entry  = cfg.value("rank_gate_entry", 0);
        rank_gate_exit   = cfg.value("rank_gate_exit", 0);
        mix_gated_diff   = cfg.value("mix_gated_diff", false);
        rank_coda        = cfg.value("rank_coda", 0);
        if (!prompt_split) {
            prompt_split = cfg.value("prompt_split", false);
        }
        loopcd_omega     = cfg.value("loopcd_omega", 0.0f);
        loopcd_ref_first = (cfg.value("loopcd_ref", std::string("prev")) == "first");
        early_exit_cos   = cfg.value("early_exit_cos", 0.0f);
        use_router_delta = cfg.value("use_router_delta", false);

        if (norm_groups < 1 || (hidden_size % norm_groups) != 0) {
            throw std::runtime_error("invalid norm_groups in " + path);
        }
        if (num_passes < 2 || loop_start < 1 || loop_end <= loop_start || loop_end > model_n_layer) {
            throw std::runtime_error("invalid .loopbin span or num_passes in " + path);
        }

        // Read payload
        const std::streampos payload_start = f.tellg();
        f.seekg(0, std::ios::end);
        const size_t payload_size = (size_t) (f.tellg() - payload_start);
        f.seekg(payload_start, std::ios::beg);
        std::vector<uint8_t> payload(payload_size);
        if (payload_size > 0) {
            f.read(reinterpret_cast<char *>(payload.data()), (std::streamsize) payload_size);
        }

        struct t_entry {
            size_t offset;
            size_t nbytes;
            std::vector<int64_t> shape;
        };
        std::unordered_map<std::string, t_entry> dir;
        for (const auto & e : meta.at("tensors")) {
            dir[e.at("name").get<std::string>()] = {
                e.at("offset").get<size_t>(),
                e.at("nbytes").get<size_t>(),
                e.at("shape").get<std::vector<int64_t>>()
            };
        }

        const int64_t H  = hidden_size;
        const int64_t P  = std::max<int64_t>(1, num_passes - 1);
        const int64_t C  = core_len();
        const int64_t CC = coda_len();

        const size_t ctx_mem = ggml_tensor_overhead() * 64;
        struct ggml_init_params ip = { ctx_mem, nullptr, true };
        ctx = ggml_init(ip);
        if (!ctx) {
            throw std::runtime_error("ggml_init failed for .loopbin adapter");
        }

        if (dir.count("ws.norm_s"))  ws_norm_s  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        if (dir.count("ws.norm_a"))  ws_norm_a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        if (dir.count("ws.gs"))      ws_gs      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, P);
        if (dir.count("ws.gm"))      ws_gm      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, P);
        if (rank_entry > 0 && dir.count("ws.entry_a") && dir.count("ws.entry_b")) {
            ws_entry_a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * H, rank_entry);
            ws_entry_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank_entry, H);
        }
        // v2 GLM-5.4 Per-Token Progressive Entry Gate
        if (rank_gate_entry > 0 && dir.count("ws.gate_a") && dir.count("ws.gate_b") && dir.count("ws.gate_bias")) {
            ws_gate_a    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * H, rank_gate_entry);
            ws_gate_b    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank_gate_entry, H);
            ws_gate_bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, P);
        }
        // v2 GLM-5.4 Per-Token Progressive Exit Gate
        if (rank_gate_exit > 0 && dir.count("exit.gate_a") && dir.count("exit.gate_b") && dir.count("exit.gate_bias")) {
            exit_gate_a    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * H, rank_gate_exit);
            exit_gate_b    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank_gate_exit, H);
            exit_gate_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        }
        if (rank_mix > 0 && dir.count("mix.a") && dir.count("mix.b")) {
            mix_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, C);
            mix_dk   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, C, P);
            mix_g    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, C, P);
            mix_a    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, rank_mix, C);
            mix_b    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rank_mix, H, C);
        }
        // v2 Post-</think> Dual-Coda Adaptation (L18..27)
        if (rank_coda > 0 && CC > 0 && dir.count("coda.a") && dir.count("coda.b") && dir.count("coda.norm") && dir.count("coda.g")) {
            coda_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, CC);
            coda_g    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, CC);
            coda_a    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, rank_coda, CC);
            coda_b    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rank_coda, H, CC);
        }
        if (use_router_delta && dir.count("router.bias_delta")) {
            router_delta = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_expert, C, P);
        }
        ws_omega = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

        if (!buft) {
            buft = ggml_backend_cpu_buffer_type();
        }
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            throw std::runtime_error("failed to allocate backend buffer for .loopbin adapter");
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        auto upload_raw = [&](ggml_tensor * t, const std::string & name) {
            if (!t) return;
            const auto & e = dir.at(name);
            GGML_ASSERT(e.nbytes == ggml_nbytes(t));
            ggml_backend_tensor_set(t, payload.data() + e.offset, 0, e.nbytes);
        };
        auto upload_transposed_2d = [&](ggml_tensor * t, const std::string & name, int64_t py_rows, int64_t py_cols) {
            if (!t) return;
            const auto & e = dir.at(name);
            GGML_ASSERT(e.nbytes == (size_t) (py_rows * py_cols) * sizeof(float));
            const float * src = reinterpret_cast<const float *>(payload.data() + e.offset);
            auto tr = transpose_2d(src, py_rows, py_cols);
            ggml_backend_tensor_set(t, tr.data(), 0, tr.size() * sizeof(float));
        };
        auto upload_transposed_3d = [&](ggml_tensor * t, const std::string & name, int64_t layers, int64_t py_rows, int64_t py_cols) {
            if (!t) return;
            const auto & e = dir.at(name);
            GGML_ASSERT(e.nbytes == (size_t) (layers * py_rows * py_cols) * sizeof(float));
            const float * src = reinterpret_cast<const float *>(payload.data() + e.offset);
            std::vector<float> tr_all((size_t) (layers * py_rows * py_cols));
            for (int64_t j = 0; j < layers; ++j) {
                auto tj = transpose_2d(src + j * py_rows * py_cols, py_rows, py_cols);
                std::memcpy(tr_all.data() + j * py_rows * py_cols, tj.data(), tj.size() * sizeof(float));
            }
            ggml_backend_tensor_set(t, tr_all.data(), 0, tr_all.size() * sizeof(float));
        };

        upload_raw(ws_norm_s, "ws.norm_s");
        upload_raw(ws_norm_a, "ws.norm_a");
        upload_raw(ws_gs, "ws.gs");
        upload_raw(ws_gm, "ws.gm");
        upload_transposed_2d(ws_entry_a, "ws.entry_a", 2 * H, rank_entry);
        upload_transposed_2d(ws_entry_b, "ws.entry_b", rank_entry, H);

        upload_transposed_2d(ws_gate_a, "ws.gate_a", 2 * H, rank_gate_entry);
        upload_transposed_2d(ws_gate_b, "ws.gate_b", rank_gate_entry, H);
        upload_raw(ws_gate_bias, "ws.gate_bias");

        upload_transposed_2d(exit_gate_a, "exit.gate_a", 2 * H, rank_gate_exit);
        upload_transposed_2d(exit_gate_b, "exit.gate_b", rank_gate_exit, H);
        upload_raw(exit_gate_bias, "exit.gate_bias");

        if (mix_a && mix_b) {
            upload_raw(mix_norm, "mix.norm");
            upload_raw(mix_dk, "mix.dk");
            upload_raw(mix_g, "mix.g");
            upload_transposed_3d(mix_a, "mix.a", C, H, rank_mix);
            upload_transposed_3d(mix_b, "mix.b", C, rank_mix, H);
        }
        if (coda_a && coda_b) {
            upload_raw(coda_norm, "coda.norm");
            upload_raw(coda_g, "coda.g");
            upload_transposed_3d(coda_a, "coda.a", CC, H, rank_coda);
            upload_transposed_3d(coda_b, "coda.b", CC, rank_coda, H);
        }

        upload_raw(router_delta, "router.bias_delta");

        // Optional env overrides for fast inference-time sweeps without rewriting files
        if (const char * ov_omega = std::getenv("LLAMA_MINICPM5_LOOP_OMEGA")) {
            if (*ov_omega) loopcd_omega = std::strtof(ov_omega, nullptr);
        }
        if (const char * ov_ee = std::getenv("LLAMA_MINICPM5_LOOP_EE_COS")) {
            if (*ov_ee) early_exit_cos = std::strtof(ov_ee, nullptr);
        }
        if (ws_omega) {
            ggml_backend_tensor_set(ws_omega, &loopcd_omega, 0, sizeof(float));
        }
        adapter_file = path;
        last_mtime_ns = file_mtime_ns(path);
        const char * hr = std::getenv("LLAMA_MINICPM5_LOOP_HOT_RELOAD");
        hot_reload = (hr && *hr && hr[0] != '0');

        enabled = true;
        fprintf(stderr, "[loop] loaded .loopbin v%u '%s' (%.3f MiB on %s, hot_reload=%s): core=[%d,%d) (%dL), T=%d, G=%d, rank_entry=%d, rank_mix=%d(%s), gate_in=%d, gate_out=%d, coda=%d, router_delta=%s, omega=%.4f (%s), ee_cos=%.4f, anti_empty=%s\n",
                format_version,
                path.c_str(),
                (double) ggml_backend_buffer_get_size(buf) / (1024.0 * 1024.0),
                ggml_backend_buffer_name(buf),
                hot_reload ? "on" : "off",
                loop_start, loop_end, core_len(), num_passes,
                norm_groups, rank_entry, rank_mix, mix_gated_diff ? "gated_diff" : "linear",
                rank_gate_entry, rank_gate_exit, rank_coda,
                router_delta ? "on" : "off",
                loopcd_omega, loopcd_ref_first ? "first" : "prev", early_exit_cos,
                anti_empty_ans ? "on" : "off");
        fflush(stderr);
        LLAMA_LOG_INFO("[loop] loaded .loopbin v%u '%s' (%.3f MiB on %s, hot_reload=%s): core=[%d,%d) (%dL), T=%d, G=%d, rank_entry=%d, rank_mix=%d(%s), gate_in=%d, gate_out=%d, coda=%d, router_delta=%s, omega=%.4f (%s), ee_cos=%.4f, anti_empty=%s\n",
                       format_version,
                       path.c_str(),
                       (double) ggml_backend_buffer_get_size(buf) / (1024.0 * 1024.0),
                       ggml_backend_buffer_name(buf),
                       hot_reload ? "on" : "off",
                       loop_start, loop_end, core_len(), num_passes,
                       norm_groups, rank_entry, rank_mix, mix_gated_diff ? "gated_diff" : "linear",
                       rank_gate_entry, rank_gate_exit, rank_coda,
                       router_delta ? "on" : "off",
                       loopcd_omega, loopcd_ref_first ? "first" : "prev", early_exit_cos,
                       anti_empty_ans ? "on" : "off");
        init_hard_ee(buft);
        return true;
    }

    // Zero-restart in-place GPU tensor reload when LLAMA_MINICPM5_LOOP_HOT_RELOAD=1
    // Preserves warm MoE expert caches and CUDA graph addresses during RLVR training!
    void maybe_reload() const {
        if (!hot_reload || adapter_file.empty() || !buf) {
            return;
        }
        const int64_t mt = file_mtime_ns(adapter_file);
        if (mt == 0 || mt == last_mtime_ns) {
            return;
        }
        std::lock_guard<std::mutex> lk(reload_mtx);
        if (mt == last_mtime_ns) {
            return;
        }
        try {
            std::ifstream f(adapter_file, std::ios::binary);
            if (!f) return;
            char magic[8] = {};
            f.read(magic, 8);
            if (std::memcmp(magic, "MCPMLOOP", 8) != 0) return;
            uint32_t ver = 0, meta_len = 0;
            f.read(reinterpret_cast<char *>(&ver), 4);
            f.read(reinterpret_cast<char *>(&meta_len), 4);
            if ((ver != 1 && ver != 2) || meta_len == 0 || meta_len > (16u << 20)) return;
            std::string meta_str(meta_len, '\0');
            f.read(meta_str.data(), meta_len);
            const size_t pad = (64 - ((16 + meta_len) % 64)) % 64;
            if (pad > 0) f.seekg((std::streamoff) pad, std::ios::cur);
            const std::streampos p0 = f.tellg();
            f.seekg(0, std::ios::end);
            const size_t psize = (size_t) (f.tellg() - p0);
            f.seekg(p0, std::ios::beg);
            std::vector<uint8_t> payload(psize);
            if (psize > 0) f.read(reinterpret_cast<char *>(payload.data()), (std::streamsize) psize);

            const auto meta = nlohmann::json::parse(meta_str);
            const float new_omega = meta.at("config").value("loopcd_omega", loopcd_omega);
            std::unordered_map<std::string, std::pair<size_t, size_t>> dir;
            for (const auto & e : meta.at("tensors")) {
                dir[e.at("name").get<std::string>()] = { e.at("offset").get<size_t>(), e.at("nbytes").get<size_t>() };
            }
            const int64_t H  = hidden_size;
            const int64_t C  = core_len();
            const int64_t CC = coda_len();
            auto up_raw = [&](ggml_tensor * t, const std::string & name) {
                if (!t || !dir.count(name)) return;
                auto [off, nb] = dir.at(name);
                if (nb == ggml_nbytes(t)) ggml_backend_tensor_set(t, payload.data() + off, 0, nb);
            };
            auto up_tr = [&](ggml_tensor * t, const std::string & name, int64_t pr, int64_t pc) {
                if (!t || !dir.count(name)) return;
                auto [off, nb] = dir.at(name);
                if (nb == (size_t) (pr * pc) * sizeof(float)) {
                    auto tr = transpose_2d(reinterpret_cast<const float *>(payload.data() + off), pr, pc);
                    ggml_backend_tensor_set(t, tr.data(), 0, tr.size() * sizeof(float));
                }
            };
            auto up_tr3 = [&](ggml_tensor * t, const std::string & name, int64_t layers, int64_t pr, int64_t pc) {
                if (!t || !dir.count(name)) return;
                auto [off, nb] = dir.at(name);
                if (nb == (size_t) (layers * pr * pc) * sizeof(float)) {
                    const float * src = reinterpret_cast<const float *>(payload.data() + off);
                    std::vector<float> tr_all((size_t) (layers * pr * pc));
                    for (int64_t j = 0; j < layers; ++j) {
                        auto tj = transpose_2d(src + j * pr * pc, pr, pc);
                        std::memcpy(tr_all.data() + j * pr * pc, tj.data(), tj.size() * sizeof(float));
                    }
                    ggml_backend_tensor_set(t, tr_all.data(), 0, tr_all.size() * sizeof(float));
                }
            };
            up_raw(ws_norm_s, "ws.norm_s");
            up_raw(ws_norm_a, "ws.norm_a");
            up_raw(ws_gs, "ws.gs");
            up_raw(ws_gm, "ws.gm");
            up_tr(ws_entry_a, "ws.entry_a", 2 * H, rank_entry);
            up_tr(ws_entry_b, "ws.entry_b", rank_entry, H);
            up_tr(ws_gate_a, "ws.gate_a", 2 * H, rank_gate_entry);
            up_tr(ws_gate_b, "ws.gate_b", rank_gate_entry, H);
            up_raw(ws_gate_bias, "ws.gate_bias");
            up_tr(exit_gate_a, "exit.gate_a", 2 * H, rank_gate_exit);
            up_tr(exit_gate_b, "exit.gate_b", rank_gate_exit, H);
            up_raw(exit_gate_bias, "exit.gate_bias");
            if (mix_a && mix_b) {
                up_raw(mix_norm, "mix.norm");
                up_raw(mix_dk, "mix.dk");
                up_raw(mix_g, "mix.g");
                up_tr3(mix_a, "mix.a", C, H, rank_mix);
                up_tr3(mix_b, "mix.b", C, rank_mix, H);
            }
            if (coda_a && coda_b) {
                up_raw(coda_norm, "coda.norm");
                up_raw(coda_g, "coda.g");
                up_tr3(coda_a, "coda.a", CC, H, rank_coda);
                up_tr3(coda_b, "coda.b", CC, rank_coda, H);
            }
            up_raw(router_delta, "router.bias_delta");
            if (ws_omega) {
                ggml_backend_tensor_set(ws_omega, &new_omega, 0, sizeof(float));
            }
            const_cast<minicpm5_loop_runtime *>(this)->loopcd_omega = new_omega;
            const_cast<minicpm5_loop_runtime *>(this)->last_mtime_ns = mt;
        } catch (...) {
            // Ignore partial atomic write race; next call will pick it up
        }
    }

    // RMS along ne[0] for x of shape [H, n_tokens] -> returns [1, n_tokens]
    static ggml_tensor * row_rms(ggml_context * ctx0, ggml_tensor * x) {
        ggml_tensor * sq = ggml_sqr(ctx0, x);
        ggml_tensor * ms = ggml_mean(ctx0, sq);
        ms = ggml_clamp(ctx0, ms, 1e-12f, 1e30f);
        return ggml_sqrt(ctx0, ms);
    }

    // LoopV2 per-head GroupedRMSNorm: when G == 1, exact global ggml_rms_norm; when G > 1, per-group [D, G, N]
    static ggml_tensor * grouped_rms_norm(ggml_context * ctx0, ggml_tensor * x, int32_t G, float rms_eps) {
        if (G <= 1) {
            return ggml_rms_norm(ctx0, x, rms_eps);
        }
        const int64_t H = x->ne[0];
        const int64_t N = x->ne[1];
        const int64_t D = H / G;
        ggml_tensor * x3 = ggml_reshape_3d(ctx0, x, D, G, N);
        ggml_tensor * n3 = ggml_rms_norm(ctx0, x3, rms_eps);
        return ggml_reshape_2d(ctx0, n3, H, N);
    }

    // Phase 11 Per-Group RMS-Match: scale src so each D-wide group matches target's RMS
    static ggml_tensor * grouped_rms_match(ggml_context * ctx0, ggml_tensor * src, ggml_tensor * target, int32_t G) {
        if (G <= 1) {
            return ggml_mul(ctx0, src, ggml_div(ctx0, row_rms(ctx0, target), row_rms(ctx0, src)));
        }
        const int64_t H = src->ne[0];
        const int64_t N = src->ne[1];
        const int64_t D = H / G;
        ggml_tensor * s3 = ggml_reshape_3d(ctx0, src,    D, G, N);
        ggml_tensor * t3 = ggml_reshape_3d(ctx0, target, D, G, N);
        ggml_tensor * rs = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, s3)), 1e-12f, 1e30f));
        ggml_tensor * rt = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_mean(ctx0, ggml_sqr(ctx0, t3)), 1e-12f, 1e30f));
        ggml_tensor * m3 = ggml_mul(ctx0, s3, ggml_div(ctx0, rt, rs));
        return ggml_reshape_2d(ctx0, m3, H, N);
    }

    // Cosine similarity per token between a and b ([H, n_tokens]) -> [1, n_tokens]
    static ggml_tensor * row_cosine(ggml_context * ctx0, ggml_tensor * a, ggml_tensor * b) {
        ggml_tensor * dot = ggml_sum_rows(ctx0, ggml_mul(ctx0, a, b));
        ggml_tensor * na  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, a)), 1e-12f, 1e30f));
        ggml_tensor * nb  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, b)), 1e-12f, 1e30f));
        return ggml_div(ctx0, dot, ggml_mul(ctx0, na, nb));
    }

    // WorkspaceEntry for pass p >= 1 (p_idx = p - 1)
    ggml_tensor * build_workspace_entry(
            ggml_context * ctx0,
            ggml_tensor * anchor,
            ggml_tensor * s_prev,
            ggml_tensor * h_pass0,
            int32_t p_idx,
            float rms_eps) const {
        ggml_tensor * ns = grouped_rms_norm(ctx0, s_prev, norm_groups, rms_eps);
        if (ws_norm_s) {
            ns = ggml_mul(ctx0, ns, ws_norm_s);
        }
        ggml_tensor * na = grouped_rms_norm(ctx0, anchor, norm_groups, rms_eps);
        if (ws_norm_a) {
            na = ggml_mul(ctx0, na, ws_norm_a);
        }

        // RMS-match ns to anchor (global for v1, per-group for v2)
        ggml_tensor * s_hat = grouped_rms_match(ctx0, ns, anchor, norm_groups);

        // diff = s_hat - anchor
        ggml_tensor * diff = ggml_sub(ctx0, s_hat, anchor);
        ggml_tensor * term_s = nullptr;
        if (ws_gs) {
            ggml_tensor * gs_p = ggml_view_1d(ctx0, ws_gs, hidden_size, (size_t) p_idx * ws_gs->nb[1]);
            term_s = ggml_mul(ctx0, diff, gs_p);
        } else {
            term_s = ggml_scale(ctx0, diff, scalar_gs);
        }

        ggml_tensor * total_delta = term_s;
        ggml_tensor * cat = nullptr;
        if ((ws_entry_a && ws_entry_b && ws_gm) || (ws_gate_a && ws_gate_b && ws_gate_bias)) {
            cat = ggml_concat(ctx0, ns, na, 0); // [2H, n_tokens]
        }
        if (ws_entry_a && ws_entry_b && ws_gm) {
            ggml_tensor * mid   = ggml_mul_mat(ctx0, ws_entry_a, cat); // [R, n_tokens]
            ggml_tensor * delta = ggml_mul_mat(ctx0, ws_entry_b, mid); // [H, n_tokens]
            ggml_tensor * gm_p  = ggml_view_1d(ctx0, ws_gm, hidden_size, (size_t) p_idx * ws_gm->nb[1]);
            total_delta = ggml_add(ctx0, total_delta, ggml_mul(ctx0, delta, gm_p));
        }

        // Phase 11 GLM-5.4 Per-Token Progressive Entry Gate: 2 * sigmoid(silu([ns,na]@Ga)@Gb + bg[p]) in (0, 2)^H
        if (ws_gate_a && ws_gate_b && ws_gate_bias) {
            ggml_tensor * g_mid = ggml_silu(ctx0, ggml_mul_mat(ctx0, ws_gate_a, cat));
            ggml_tensor * g_raw = ggml_mul_mat(ctx0, ws_gate_b, g_mid);
            ggml_tensor * bg_p  = ggml_view_1d(ctx0, ws_gate_bias, hidden_size, (size_t) p_idx * ws_gate_bias->nb[1]);
            ggml_tensor * g_tok = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_add(ctx0, g_raw, bg_p)), 2.0f);
            total_delta = ggml_mul(ctx0, total_delta, g_tok);
        }

        // Adaptive cosine early-exit soft gate
        if (early_exit_cos > 0.0f && h_pass0 != nullptr) {
            ggml_tensor * cos_sim = row_cosine(ctx0, anchor, h_pass0); // [1, n_tokens]
            ggml_tensor * ee_gate = ggml_sigmoid(ctx0, ggml_scale_bias(ctx0, cos_sim, -20.0f, 20.0f * early_exit_cos));
            total_delta = ggml_mul(ctx0, total_delta, ee_gate);
        }

        return ggml_add(ctx0, anchor, total_delta);
    }

    // Optional per-core-layer CrossPassMixer on pass >= 1 (v1 linear or v2 Strata q4_loop.hpp gated silu residual-diff)
    ggml_tensor * build_cross_pass_mixer(
            ggml_context * ctx0,
            ggml_tensor * x,
            ggml_tensor * m_prev,
            int32_t p_idx,
            int32_t core_j,
            float rms_eps) const {
        if (!mix_a || !mix_b || !m_prev) {
            return x;
        }
        ggml_tensor * mn = ggml_view_1d(ctx0, mix_norm, hidden_size, (size_t) core_j * mix_norm->nb[1]);
        ggml_tensor * ma = ggml_view_2d(ctx0, mix_a, hidden_size, rank_mix, mix_a->nb[1], (size_t) core_j * mix_a->nb[2]);
        ggml_tensor * mb = ggml_view_2d(ctx0, mix_b, rank_mix, hidden_size, mix_b->nb[1], (size_t) core_j * mix_b->nb[2]);

        const size_t off_jp = (size_t) p_idx * mix_dk->nb[2] + (size_t) core_j * mix_dk->nb[1];
        ggml_tensor * dk = ggml_view_1d(ctx0, mix_dk, hidden_size, off_jp);
        ggml_tensor * g  = ggml_view_1d(ctx0, mix_g,  hidden_size, off_jp);

        if (mix_gated_diff) {
            // Phase 11 Strata q4_loop.hpp form: x*(1+dk) + sigmoid(g) * up(silu(down(grms(m_prev - x) * mn)))
            ggml_tensor * diff_m = ggml_sub(ctx0, m_prev, x);
            ggml_tensor * u      = ggml_mul(ctx0, grouped_rms_norm(ctx0, diff_m, norm_groups, rms_eps), mn);
            ggml_tensor * delta  = ggml_mul_mat(ctx0, mb, ggml_silu(ctx0, ggml_mul_mat(ctx0, ma, u)));
            ggml_tensor * out    = ggml_add(ctx0, x, ggml_mul(ctx0, x, dk));
            return ggml_add(ctx0, out, ggml_mul(ctx0, delta, ggml_sigmoid(ctx0, g)));
        }

        // Exact v1 backward-compatible form
        ggml_tensor * u     = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_prev, rms_eps), mn);
        ggml_tensor * delta = ggml_mul_mat(ctx0, mb, ggml_mul_mat(ctx0, ma, u));
        ggml_tensor * out   = ggml_add(ctx0, x, ggml_mul(ctx0, x, dk));
        return ggml_add(ctx0, out, ggml_mul(ctx0, delta, g));
    }

    // Phase 11 Post-</think> Dual-Coda Adaptation (L_end .. model_layers - 1, active ONLY when !in_think)
    ggml_tensor * build_coda_adapter(
            ggml_context * ctx0,
            ggml_tensor * x,
            int32_t coda_j,
            float rms_eps) const {
        if (!coda_a || !coda_b || !coda_norm || !coda_g || coda_j < 0 || coda_j >= coda_len()) {
            return x;
        }
        ggml_tensor * cn    = ggml_view_1d(ctx0, coda_norm, hidden_size, (size_t) coda_j * coda_norm->nb[1]);
        ggml_tensor * cg    = ggml_view_1d(ctx0, coda_g,    hidden_size, (size_t) coda_j * coda_g->nb[1]);
        ggml_tensor * ca    = ggml_view_2d(ctx0, coda_a, hidden_size, rank_coda, coda_a->nb[1], (size_t) coda_j * coda_a->nb[2]);
        ggml_tensor * cb    = ggml_view_2d(ctx0, coda_b, rank_coda, hidden_size, coda_b->nb[1], (size_t) coda_j * coda_b->nb[2]);
        ggml_tensor * u     = ggml_mul(ctx0, grouped_rms_norm(ctx0, x, norm_groups, rms_eps), cn);
        ggml_tensor * delta = ggml_mul_mat(ctx0, cb, ggml_silu(ctx0, ggml_mul_mat(ctx0, ca, u)));
        return ggml_add(ctx0, x, ggml_mul(ctx0, delta, ggml_sigmoid(ctx0, cg)));
    }

    // Optional pass-conditioned MoE router bias delta for core layer core_j on pass >= 1
    ggml_tensor * get_router_bias_delta(ggml_context * ctx0, int32_t p_idx, int32_t core_j) const {
        if (!router_delta || p_idx < 0) {
            return nullptr;
        }
        const size_t off = (size_t) p_idx * router_delta->nb[2] + (size_t) core_j * router_delta->nb[1];
        return ggml_view_1d(ctx0, router_delta, n_expert, off);
    }

    // LoopCD-Hidden core-exit extrapolation + Phase 11 GLM-5.4 Per-Token Progressive Exit Gate
    ggml_tensor * build_loopcd_hidden(ggml_context * ctx0, ggml_tensor * h_last, ggml_tensor * h_ref, float rms_eps = 1e-6f) const {
        if (!h_ref) {
            return h_last;
        }
        const bool has_exit_gate = (exit_gate_a != nullptr && exit_gate_b != nullptr && exit_gate_bias != nullptr);
        if (!has_exit_gate && !ws_omega && std::fabs(loopcd_omega) < 1e-6f) {
            return h_last;
        }
        ggml_tensor * diff = ggml_sub(ctx0, h_last, h_ref);
        ggml_tensor * scaled = nullptr;
        if (has_exit_gate) {
            ggml_tensor * nl    = grouped_rms_norm(ctx0, h_last, norm_groups, rms_eps);
            ggml_tensor * nr    = grouped_rms_norm(ctx0, h_ref,  norm_groups, rms_eps);
            ggml_tensor * cat_o = ggml_concat(ctx0, nl, nr, 0);
            ggml_tensor * o_mid = ggml_silu(ctx0, ggml_mul_mat(ctx0, exit_gate_a, cat_o));
            ggml_tensor * o_raw = ggml_add(ctx0, ggml_mul_mat(ctx0, exit_gate_b, o_mid), exit_gate_bias);
            ggml_tensor * o_mod = ggml_scale(ctx0, ggml_tanh(ctx0, o_raw), 0.35f); // in (-0.35, +0.35)
            ggml_tensor * omega_tok = ws_omega
                ? ggml_add(ctx0, o_mod, ws_omega)
                : ggml_scale_bias(ctx0, ggml_tanh(ctx0, o_raw), 0.35f, loopcd_omega);
            scaled = ggml_mul(ctx0, diff, omega_tok);
        } else {
            scaled = ws_omega ? ggml_mul(ctx0, diff, ws_omega) : ggml_scale(ctx0, diff, loopcd_omega);
        }
        ggml_tensor * h_ext = ggml_add(ctx0, h_last, scaled);
        return grouped_rms_match(ctx0, h_ext, h_last, norm_groups);
    }
};
