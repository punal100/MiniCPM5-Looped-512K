#include "models.h"
#include "llama-memory-hybrid-kvq.h"
#include "llama-moe-experts.h"
#include "llama-moe-slot.h"
#include <climits>
#include <cmath>

void llama_model_minicpm5_moe::load_arch_hparams(llama_model_loader & ml) {
    if (hparams.n_embd_head_k_full != hparams.n_embd_head_v_full) {
        throw std::runtime_error("MiniCPM5 MoE requires equal key and value head sizes");
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead);
    // the routed expert FFN size may be a single value or one value per layer
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer);
    hparams.n_ff_exp = hparams.n_ff_exp_arr[0];
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func, false);

    // the reference routing is sigmoid + renormalized top-k + fixed scale; see modeling_minicpm.py
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
    }

    // modeling_minicpm.py casts the router inputs and weights to F32 before the matmul
    hparams.expert_router_f32 = true;

    hparams.n_ff_shexp = hparams.n_ff_exp * hparams.n_expert_shared;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_minicpm5_moe::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int     n_dense    = (int) hparams.n_layer_dense_lead;

    // ── LES：路由专家内联在模型文件里，decode 阶段按层窗口按需读入 ──
    //
    // decode 窗口物理布局（与 qwen35moe 一致）：每个 (family, 量化档位) 组一个 base，
    //   base: ne[2] = prefill 容量 + Σ(组内各层窗口宽度)
    //     ├─ prefill view（组内共享）: offset 0
    //     └─ decode view（每层一份） : offset prefill 容量 + 前面各层宽度之和
    // 组内所有层必须同档位，否则视图按自己的步长寻址、跨层静默互相覆盖。
    const int64_t dec_c = moe_decode_window();
    const int64_t k_pf  = moe_prefetch_slots();
    const std::vector<int32_t> layer_c = moe_layer_windows();
    const bool dec_enabled = dec_c > 0 && !layer_c.empty();
    const int64_t prefill_cap = moe_slot_bank_size();

    auto moe_idx_of = [&](int il) { return il - n_dense; };

    auto width_of = [&](int il) -> int64_t {
        const int mi = moe_idx_of(il);
        if (!dec_enabled || mi < 0 || mi >= (int) layer_c.size()) {
            return 0;
        }
        return (int64_t) layer_c[(size_t) mi] + k_pf;
    };

    const llm_tensor fam_ids[4] = {
        LLM_TENSOR_FFN_GATE_UP_EXPS, LLM_TENSOR_FFN_GATE_EXPS,
        LLM_TENSOR_FFN_UP_EXPS,      LLM_TENSOR_FFN_DOWN_EXPS,
    };

    // family -> (bytes_per_expert -> 层号升序)
    std::map<size_t, std::vector<int>> groups[4];
    if (moe_slot_bank_enabled()) {
        for (int il = n_dense; il < n_layer; ++il) {
            for (int fi = 0; fi < 4; ++fi) {
                const auto * e = moe_experts_entry(tn(fam_ids[fi], "weight", il).str().c_str());
                if (e) {
                    groups[fi][e->bytes_per_expert].push_back(il);
                }
            }
        }
    }

    std::map<std::string, int64_t> group_slots;
    for (int fi = 0; fi < 4; ++fi) {
        for (const auto & kv : groups[fi]) {
            int64_t total = 0;
            for (int il : kv.second) {
                total += width_of(il);
            }
            group_slots[tn(fam_ids[fi], "weight", kv.second.front()).str()] =
                dec_enabled ? (prefill_cap + total) : prefill_cap;
        }
    }
    auto slots_for = [&](const LLM_TN_IMPL & name) -> int64_t {
        const auto it = group_slots.find(name.str());
        return it == group_slots.end() ? prefill_cap : it->second;
    };

    auto create_routed_tensor = [&](const LLM_TN_IMPL & tensor_name,
                                    const std::initializer_list<int64_t> & dims,
                                    int flags) -> ggml_tensor * {
        // slot bank 关闭时专家就是普通权重，走常规加载（能进 mmap 映射区）。
        // 走 own-alloc 会让同一份专家权重再单独映射一遍，常驻内存翻倍。
        if (!moe_slot_bank_enabled()) {
            // an LES file without a slot bank: a strided view into the mapped carrier
            if (const auto * packed = moe_packed_entry(tensor_name.str().c_str())) {
                return create_packed_expert_view(ml, tensor_name, dims, *packed);
            }
            return create_tensor(tensor_name, dims, flags);
        }

        // 专家内容来自模型文件里的专家区，运行时 preadv 写入。所以按「非必需」创建，
        // 由后续的布局绑定决定它的位置。
        const bool required = !(flags & TENSOR_NOT_REQUIRED);
        ggml_tensor * tensor = create_tensor_own_alloc(ml, tensor_name, dims, flags | TENSOR_NOT_REQUIRED);

        const auto * entry = moe_experts_entry(tensor_name.str().c_str());

        if (!tensor && entry) {
            tensor = create_expert_tensor_from_manifest(ml, tensor_name, dims, entry->type);
        }
        if (!tensor) {
            if (required) {
                throw std::runtime_error(format(
                    "routed tensor '%s' is in neither the GGUF nor the MoE experts",
                    tensor_name.str().c_str()));
            }
            return tensor;
        }
        if (!entry) {
            throw std::runtime_error(format(
                "MoE experts is missing routed tensor '%s'", tensor_name.str().c_str()));
        }
        if (ggml_nbytes(tensor) != entry->bytes_per_expert * (size_t) n_expert) {
            throw std::runtime_error(format(
                "expert tensor '%s' byte size mismatch: tensor=%zu experts=%zu",
                tensor_name.str().c_str(), ggml_nbytes(tensor),
                entry->bytes_per_expert * (size_t) n_expert));
        }
        ml.virtualize_expert_tensor(tensor, n_expert, slots_for(tensor_name),
                                    entry->type, entry->bytes_per_expert);
        return tensor;
    };

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (!output) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        // attention projections
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // attention gating
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        if (i < n_dense) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        } else {
            if (n_expert == 0) {
                throw std::runtime_error("n_expert must be > 0 for minicpm5_moe");
            }
            if (n_expert_used == 0) {
                throw std::runtime_error("n_expert_used must be > 0 for minicpm5_moe");
            }

            const int64_t n_ff_exp_layer   = hparams.n_ff_exp_arr[i];
            const int64_t n_ff_shexp_layer = n_ff_exp_layer * hparams.n_expert_shared;

            layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);

            // Trained expert predictor (optional): an approximate router for the *next* block,
            // used only to prefetch. Kept f32; it is a small file next to the experts.
            layer.ffn_gate_inp_pred = create_tensor(
                    tn(LLM_TENSOR_FFN_GATE_INP_PRED, "weight", i), {n_embd, n_expert}, TENSOR_NOT_REQUIRED);
            layer.ffn_gate_inp_pred_prev = create_tensor(
                    tn(LLM_TENSOR_FFN_GATE_INP_PRED_PREV, "weight", i), {n_embd, n_expert}, TENSOR_NOT_REQUIRED);

            layer.ffn_down_exps = create_routed_tensor(
                tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp_layer, n_embd, n_expert}, 0);

            layer.ffn_gate_up_exps = create_routed_tensor(
                tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, n_ff_exp_layer * 2, n_expert}, TENSOR_NOT_REQUIRED);
            if (!layer.ffn_gate_up_exps) {
                layer.ffn_gate_exps = create_routed_tensor(
                    tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp_layer, n_expert}, 0);
                layer.ffn_up_exps = create_routed_tensor(
                    tn(LLM_TENSOR_FFN_UP_EXPS, "weight", i), {n_embd, n_ff_exp_layer, n_expert}, 0);
            }

            if (n_ff_shexp_layer > 0) {
                layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp_layer}, 0);
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp_layer, n_embd}, 0);
                layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp_layer}, 0);
            }
        }
    }

    // 每组一个物理 base，组内其它层是它的 view。prefill 视图沿用原名，
    // decode 视图加 `.dec` 后缀（moe_experts_entry() 会剥掉再查表）。
    if (!moe_slot_bank_enabled()) {
        return;
    }

    struct fam_t {
        ggml_tensor * llama_layer::* pf;
        ggml_tensor * llama_layer::* pf_dec;
    };
    const fam_t fams[4] = {
        { &llama_layer::ffn_gate_up_exps, &llama_layer::ffn_gate_up_exps_dec },
        { &llama_layer::ffn_gate_exps,    &llama_layer::ffn_gate_exps_dec    },
        { &llama_layer::ffn_up_exps,      &llama_layer::ffn_up_exps_dec      },
        { &llama_layer::ffn_down_exps,    &llama_layer::ffn_down_exps_dec    },
    };

    for (int fi = 0; fi < 4; ++fi) {
        for (const auto & kv : groups[fi]) {
            const std::vector<int> & members = kv.second;
            if (members.empty()) {
                continue;
            }
            // 组长必须是真正分配内存的那一层，其余层先别名过去
            ggml_tensor * base = layers[members.front()].*fams[fi].pf;
            if (!base) {
                continue;
            }
            const auto * e = moe_experts_entry(ggml_get_name(base));
            if (!e || e->bytes_per_expert == 0) {
                throw std::runtime_error(format(
                    "MoE base '%s' has no usable experts entry", ggml_get_name(base)));
            }

            for (size_t j = 1; j < members.size(); ++j) {
                ggml_tensor * t = layers[members[j]].*fams[fi].pf;
                if (t) {
                    ml.alias_expert_slot_tensor(t, base);
                }
            }

            // base 的 ne[2] 可能超过 Metal mul_mat_id 的上限，必须换成 view 才能进图
            for (size_t j = 0; j < members.size(); ++j) {
                auto & L = layers[members[j]];
                if (j == 0) {
                    const std::string orig = ggml_get_name(base);
                    ggml_set_name(base, (orig + ".base").c_str());
                    L.*fams[fi].pf = ml.window_expert_slot_tensor(
                        orig.c_str(), base, 0, prefill_cap, e->bytes_per_expert);
                }
                if (dec_enabled) {
                    const std::string n2 = format("%s.dec", ggml_get_name(L.*fams[fi].pf));
                    int64_t off = prefill_cap;
                    for (size_t k = 0; k < j; ++k) {
                        off += width_of(members[k]);
                    }
                    L.*fams[fi].pf_dec = ml.window_expert_slot_tensor(
                        n2.c_str(), base, off, width_of(members[j]), e->bytes_per_expert);
                }
            }
        }
    }

    bool file_has_pred = false;
    for (uint32_t il = hparams.n_layer_dense_lead; il < hparams.n_layer; ++il) {
        file_has_pred = file_has_pred || layers[il].ffn_gate_inp_pred != nullptr;
    }
    if (params.moe_expert_predictor) {
        for (uint32_t il = hparams.n_layer_dense_lead; il < hparams.n_layer; ++il) {
            if (!layers[il].ffn_gate_inp_pred) {
                throw std::runtime_error(format(
                        "moe_expert_predictor is on but the model file has no %s",
                        tn(LLM_TENSOR_FFN_GATE_INP_PRED, "weight", il).str().c_str()));
            }
        }
        LLAMA_LOG_INFO("%s: lookahead uses the trained expert predictor\n", __func__);
    } else if (file_has_pred && moe_slot_bank_enabled()) {
        LLAMA_LOG_INFO("%s: the file carries a trained expert predictor; pass --moe-predictor to use it, "
                "otherwise each block's own router predicts what to prefetch\n", __func__);
    }
}

std::unique_ptr<llm_graph_context> llama_model_minicpm5_moe::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// Picks the predictor state bank for this ubatch: read the one the previous ubatch wrote,
// write the other. The row lists are graph inputs, so the choice costs no graph rebuild.
class minicpm5_moe_pred_state_input : public llm_graph_input_i {
public:
    minicpm5_moe_pred_state_input(uint64_t & step, int n_layer, bool advance_step = true)
        : step(step), n_layer(n_layer), advance_step(advance_step) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        const int64_t wr_bank = (int64_t) (step & 1);
        const int64_t rd_bank = 1 - wr_bank;
        std::vector<int32_t> rd(n_layer);
        std::vector<int64_t> wr(n_layer);
        for (int il = 0; il < n_layer; ++il) {
            rd[il] = (int32_t) (rd_bank * n_layer + il);
            wr[il] = wr_bank * n_layer + il;
        }
        // A prefill graph makes no prediction, so rd_rows is not in it and has no buffer.
        if (rd_rows->buffer) {
            ggml_backend_tensor_set(rd_rows, rd.data(), 0, rd.size() * sizeof(int32_t));
        }
        if (wr_rows->buffer) {
            ggml_backend_tensor_set(wr_rows, wr.data(), 0, wr.size() * sizeof(int64_t));
        }
        if (advance_step) {
            step++;
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        GGML_UNUSED(params);
        return true;   // fixed shape [n_layer]; the values are set every step
    }

    ggml_tensor * rd_rows = nullptr;   // I32 [n_layer], for ggml_get_rows
    ggml_tensor * wr_rows = nullptr;   // I64 [n_layer], for ggml_set_rows

private:
    uint64_t & step;   // the context's slot runtime counter (predictor_step)
    const int n_layer;
    const bool advance_step;
};


// =========================================================================
// Two-Tier KV Cache (--kvq) + Pure-RoPE posmask integration for MiniCPM5-MoE
// Adapted from JetBrains-Hardware/llama.cpp (MIT License; Stanislav Erokhin & Vladimir Sotnikov @ JetBrains)
// Extended for Mandatory Looped Transformer (L12..L17, T=2) + Cached Hard Early-Exit.
// =========================================================================

static bool mc5_kvq_use_scratch(const llama_kvq_params & p, const llama_kvq_store * store, bool packed_small) {
    return p.enabled && store != nullptr && store->scratch_ok() && !packed_small;
}

static int64_t mc5_kvq_scr_rows(const llama_kvq_store * store, int32_t n_host, const llama_ubatch & ubatch) {
    llama_pos p_max = n_host - 1;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        p_max = std::max(p_max, ubatch.pos[i]);
    }
    return std::min<int64_t>((int64_t) n_host + store->n_ring(), GGML_PAD((int64_t) p_max + 1, 256));
}

static int64_t mc5_kvq_scr_r0(const llama_kvq_params & p, int32_t n_host) {
    return p.scr_block >= 256 ? (n_host / 256) * 256 : 0;
}

class llama_model_minicpm5_moe::llm_graph_input_kvq : public llm_graph_input_i {
public:
    llm_graph_input_kvq(const llama_memory_hybrid_kvq_context * mctx, bool call_begin_ubatch) :
        mctx(mctx), params(mctx->get_params()), call_begin_ubatch(call_begin_ubatch) {}
    virtual ~llm_graph_input_kvq() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (!params.enabled) {
            return;
        }
        if (packed_small) {
            mctx->set_input_kvq_ring(mask_attn, mask_early, ubatch, n_coarse_s);
            if (bias_s && bias_s->buffer) {
                const int64_t nc = bias_s->ne[0];
                std::vector<float> b((size_t) nc * seqs.size(), 0.0f);
                for (size_t s = 0; s < seqs.size(); ++s) {
                    const int64_t c = n_coarse_s[s];
                    for (int64_t i = 0; i < std::min<int64_t>(params.n_sink, nc); ++i) {
                        b[s * nc + i] = -INFINITY;
                    }
                    for (int64_t i = c; i < nc; ++i) {
                        b[s * nc + i] = -INFINITY;
                    }
                }
                ggml_backend_tensor_set(bias_s, b.data(), 0, ggml_nbytes(bias_s));
            }
            if (pt_s && pt_s->buffer) {
                const int64_t nc = pt_s->ne[0];
                std::vector<int32_t> pt((size_t) nc * seqs.size(), 0);
                for (size_t s = 0; s < seqs.size(); ++s) {
                    for (int64_t c = 0; c < nc; ++c) {
                        pt[s * nc + c] = store->page_of_chunk(seqs[s], (int32_t) c);
                    }
                }
                ggml_backend_tensor_set(pt_s, pt.data(), 0, ggml_nbytes(pt_s));
            }
            if (call_begin_ubatch) {
                mctx->get_store()->begin_ubatch(*ubatch);
            }
        } else if (scratch) {
            if (!scr_cells && mask_scr && mask_scr->buffer) {
                mctx->set_input_kvq_scr(mask_scr, ubatch, n_host, scr_r0);
            }
            if (scr_set_pos && scr_set_pos->buffer) {
                const int64_t off = store->scr_tiled() ? store->scr_tail_off() - scr_r0 : 0;
                std::vector<int32_t> pos(ubatch->n_tokens);
                for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
                    pos[i] = (int32_t) (ubatch->pos[i] + off);
                }
                ggml_backend_tensor_set(scr_set_pos, pos.data(), 0, ggml_nbytes(scr_set_pos));
            }
            if (call_begin_ubatch) {
                mctx->get_store()->begin_scr(*ubatch, scr_r0);
            }
        }
    }

    bool can_reuse(const llm_graph_params & gparams) override {
        mctx = dynamic_cast<const llama_memory_hybrid_kvq_context *>(gparams.mctx);
        if (mctx == nullptr) {
            return false;
        }
        const llama_kvq_params & p = mctx->get_params();
        bool res = p.enabled == params.enabled;
        res &= p.max_batch == params.max_batch && p.prefetch_n == params.prefetch_n &&
               p.lead == params.lead && p.scr_block == params.scr_block;
        if (p.enabled) {
            res &= store != nullptr && gparams.ubatch.n_seqs_unq == seqs.size() &&
                   gparams.ubatch.n_tokens % gparams.ubatch.n_seqs_unq == 0;
            bool all_packed = res;
            for (size_t s = 0; res && s < seqs.size(); ++s) {
                res &= seqs[s] == gparams.ubatch.seq_id_unq[s];
                res &= n_coarse_s[s] == store->n_coarse(seqs[s]) && n_host_s[s] == store->n_host(seqs[s]);
                all_packed &= llama_kvq_use_packed(p, gparams.ubatch.n_tokens / seqs.size(), n_coarse_s[s], n_host_s[s]);
            }
            const bool scr = mc5_kvq_use_scratch(p, store, all_packed);
            res &= packed_small == all_packed && scratch == scr;
            res &= codes_gen == store->codes_gen();
            if (res && scratch) {
                res &= scr_cells == (n_host == 0);
                if (scr_set_pos) {
                    res &= scr_set_pos->ne[0] == gparams.ubatch.n_tokens;
                }
                if (!scr_cells) {
                    res &= scr_rows == mc5_kvq_scr_rows(store, n_host, gparams.ubatch);
                    res &= scr_r0   == mc5_kvq_scr_r0(p, n_host);
                    res &= mask_scr != nullptr && mask_scr->ne[0] == scr_rows - scr_r0 && mask_scr->ne[1] == gparams.ubatch.n_tokens;
                }
            }
            if (res && packed_small && mask_attn) {
                const int64_t n_kv = mctx->get_attn()->get_n_kv();
                res &= mask_attn->ne[0] == n_coarse + n_kv;
            }
        }
        return res;
    }

    const llama_memory_hybrid_kvq_context * mctx = nullptr;
    const llama_kvq_params params;
    bool call_begin_ubatch = true;

    llama_kvq_store *    store      = nullptr;
    int32_t              seq        = 0;
    std::vector<int32_t> seqs;
    std::vector<int32_t> n_coarse_s;
    std::vector<int32_t> n_host_s;
    int32_t              n_coarse   = 0;
    int32_t              n_host     = 0;
    uint32_t             codes_gen  = 0;
    bool                 fit        = false;
    bool                 packed_small = false;
    bool                 scratch    = false;
    bool                 scr_cells  = false;
    int64_t              scr_rows   = 0;
    int64_t              scr_r0     = 0;

    ggml_tensor * mask_attn   = nullptr;
    ggml_tensor * mask_early  = nullptr;
    ggml_tensor * bias_s      = nullptr;
    ggml_tensor * pt_s        = nullptr;
    ggml_tensor * mask_scr    = nullptr;
    ggml_tensor * scr_set_pos = nullptr;
};

llama_model_minicpm5_moe::llm_graph_input_kvq * llama_model_minicpm5_moe::graph::build_inp_kvq(bool call_begin_ubatch) const {
    const auto * mctx_kvq = dynamic_cast<const llama_memory_hybrid_kvq_context *>(mctx);
    if (mctx_kvq == nullptr) {
        return nullptr;
    }
    auto inp = std::make_unique<llm_graph_input_kvq>(mctx_kvq, call_begin_ubatch);
    if (inp->params.enabled) {
        GGML_ASSERT(mctx_kvq->get_store() != nullptr);
        const int64_t n_kv = mctx_kvq->get_attn()->get_n_kv();
        const int64_t S    = ubatch.n_seqs_unq;
        GGML_ASSERT(S >= 1 && n_tokens % S == 0);

        inp->store     = mctx_kvq->get_store();
        inp->seq       = ubatch.seq_id_unq[0];
        inp->fit       = true;
        inp->codes_gen = inp->store->codes_gen();

        bool all_packed = true;
        const bool pk_reserve = mctx_kvq->packed_reserve();
        for (int64_t s = 0; s < S; ++s) {
            inp->seqs.push_back(ubatch.seq_id_unq[s]);
            inp->n_coarse_s.push_back(pk_reserve ? inp->store->n_rows() : inp->store->n_coarse(inp->seqs[s]));
            inp->n_host_s.push_back(pk_reserve ? inp->store->n_rows() : inp->store->n_host(inp->seqs[s]));
            all_packed &= llama_kvq_use_packed(inp->params, n_tokens / S, inp->n_coarse_s[s], inp->n_host_s[s]);
        }
        inp->n_coarse     = *std::max_element(inp->n_coarse_s.begin(), inp->n_coarse_s.end());
        inp->n_host       = inp->n_host_s[0];
        inp->packed_small = all_packed;
        inp->scratch      = mc5_kvq_use_scratch(inp->params, inp->store, inp->packed_small);
        inp->scr_cells    = inp->scratch && inp->n_host == 0;

        if (inp->packed_small) {
            const int64_t n_mask = inp->n_coarse + n_kv;
            if (S == 1) {
                inp->mask_attn  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_mask, n_tokens);
                inp->mask_early = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_mask, n_tokens);
            } else {
                inp->mask_attn  = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, n_mask, n_tokens / S, 1, S);
                inp->mask_early = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, n_mask, n_tokens / S, 1, S);
                inp->bias_s     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, inp->n_coarse, S);
                inp->pt_s       = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp->store->n_chunks(), S);
                ggml_set_input(inp->bias_s);
                ggml_set_input(inp->pt_s);
            }
            ggml_set_input(inp->mask_attn);
            ggml_set_input(inp->mask_early);
            ggml_set_name(inp->mask_attn,  "kvq_mask_attn");
            ggml_set_name(inp->mask_early, "kvq_mask_early");
        } else if (inp->scratch) {
            if (!inp->scr_cells) {
                inp->scr_rows = mc5_kvq_scr_rows(inp->store, inp->n_host, ubatch);
                inp->scr_r0   = mc5_kvq_scr_r0(inp->params, inp->n_host);
                inp->mask_scr = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, inp->scr_rows - inp->scr_r0, n_tokens);
                ggml_set_input(inp->mask_scr);
                ggml_set_name(inp->mask_scr, "kvq_mask_scr");
            }
            if (inp->store->scr_tiled()) {
                inp->scr_set_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
                ggml_set_input(inp->scr_set_pos);
                ggml_set_name(inp->scr_set_pos, "kvq_scr_set_pos");
            }
        }
    } else if (mctx_kvq->get_store() != nullptr) {
        inp->store = mctx_kvq->get_store();
        inp->fit   = true;
        if (inp->store->scratch_ok()) {
            inp->scratch  = true;
            inp->n_coarse = inp->store->n_rows();
            inp->n_host   = inp->store->n_rows();
            inp->scr_rows = inp->store->n_rows() + inp->store->n_ring();
            inp->scr_r0   = mc5_kvq_scr_r0(inp->params, inp->n_host);
            inp->mask_scr = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, inp->scr_rows - inp->scr_r0, n_tokens);
            ggml_set_input(inp->mask_scr);
            ggml_set_name(inp->mask_scr, "kvq_mask_scr");
            inp->scr_set_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
            ggml_set_input(inp->scr_set_pos);
            ggml_set_name(inp->scr_set_pos, "kvq_scr_set_pos");
        }
    }
    return (llm_graph_input_kvq *) res->add_input(std::move(inp));
}

void llama_model_minicpm5_moe::graph::build_kvq_qstat(llm_graph_input_kvq * inp_kvq, ggml_tensor * q_all, int il) {
    const int64_t S = (int64_t) inp_kvq->seqs.size();
    for (int64_t s = 0; s < S; ++s) {
        ggml_tensor * acc = inp_kvq->store->get_qacc(inp_kvq->seqs[s], il);
        ggml_tensor * q   = S == 1 ? q_all : ggml_view_3d(ctx0, q_all, q_all->ne[0], q_all->ne[1], q_all->ne[2] / S,
                q_all->nb[1], q_all->nb[2], s * (q_all->ne[2] / S) * q_all->nb[2]);
        const int64_t D = q->ne[0];
        const int64_t G = acc->ne[2];
        const int64_t R = q->ne[1] / G;

        ggml_tensor * x = ggml_reshape_4d(ctx0, q, D, R, G, q->ne[2]);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 2, 0, 3, 1));
        x = ggml_reshape_3d(ctx0, x, R * q->ne[2], D, G);

        ggml_tensor * gram = ggml_mul_mat(ctx0, x, x);
        ggml_build_forward_expand(gf, ggml_add_inplace(ctx0, acc, gram));
    }
}

void llama_model_minicpm5_moe::graph::build_kvq_gstat(llm_graph_input_kvq * inp_kvq, ggml_tensor * gate_all, int il) {
    const int64_t S = (int64_t) inp_kvq->seqs.size();
    for (int64_t s = 0; s < S; ++s) {
        ggml_tensor * acc = inp_kvq->store->get_gacc(inp_kvq->seqs[s], il);
        if (!acc) {
            continue;
        }
        ggml_tensor * gs = S == 1 ? gate_all : ggml_view_2d(ctx0, gate_all, gate_all->ne[0], gate_all->ne[1] / S,
                gate_all->nb[1], s * (gate_all->ne[1] / S) * gate_all->nb[1]);
        ggml_tensor * sum = gs;
        if (gs->ne[1] > 1) {
            sum = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, gs)));
        }
        ggml_build_forward_expand(gf, ggml_add_inplace(ctx0, acc, ggml_reshape_1d(ctx0, sum, acc->ne[0])));
    }
}

ggml_tensor * llama_model_minicpm5_moe::graph::build_attn_kvq_packed(
        llm_graph_input_attn_kv * inp,
        llm_graph_input_kvq *     inp_kvq,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        float                     kq_scale,
        int                       il,
        bool                      is_loop_repass) {
    const auto * mctx_attn = inp->mctx;
    const auto * store     = inp_kvq->store;
    const auto & t         = store->get_layer(il);
    const auto & params    = inp_kvq->params;

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    ggml_build_forward_expand(gf, store->build_ring_cpy(ctx0, il, false, k_cur, inp->get_k_idxs()));
    ggml_build_forward_expand(gf, store->build_ring_cpy(ctx0, il, true,  v_cur, inp->get_v_idxs()));

    const int64_t n_coarse = inp_kvq->n_coarse;
    const int64_t n_crow   = store->n_chunk_rows();
    const int64_t S        = (int64_t) inp_kvq->seqs.size();

    ggml_tensor * k    = store->get_ring(ctx0, il, false, mctx_attn->get_n_kv(), S);
    ggml_tensor * v    = store->get_ring(ctx0, il, true,  mctx_attn->get_n_kv(), S);
    ggml_tensor * kc   = store->get_kc(ctx0, il);
    ggml_tensor * vc   = store->get_vc(ctx0, il);
    ggml_tensor * ridx = store->get_ridx(ctx0, il, S);
    ggml_tensor * mask = inp_kvq->mask_attn;

    if (!is_loop_repass) {
        if (params.lead > 0) {
            store->build_join(ctx0, gf, sched, il, params.prefetch_n, n_tokens / S, S);
        }
    } else {
        // Looped Pass-2: rkv & dedicated tbuf[il] are already hot on GPU from Pass 1; sync updated tail cell back to host ring
        store->build_ring_rb(ctx0, gf, sched, il);
    }

    ggml_tensor * out = nullptr;
    if (S == 1) {
        out = ggml_kvq_attn(ctx0, q_cur, kc, vc, t.tab, store->get_pt(inp_kvq->seq), k, v,
                store->n_streams() == 1 ? t.rkv : store->get_rkv(ctx0, il, 1),
                ridx, mask, kq_scale, (int) n_coarse, (int) n_crow, GGML_KVQ_ATTN);
    } else {
        ggml_tensor * q4 = ggml_reshape_4d(ctx0, q_cur, q_cur->ne[0], q_cur->ne[1], n_tokens / S, S);
        out = ggml_kvq_attn_streams(ctx0, q4, kc, vc, t.tab, inp_kvq->pt_s, k, v,
                store->get_rkv(ctx0, il, S), ridx, mask, kq_scale, inp_kvq->n_coarse_s.data(), (int) n_crow, GGML_KVQ_ATTN);
    }
    ggml_tensor * cur = ggml_reshape_2d(ctx0, out, out->ne[0] * out->ne[1], out->ne[2] * out->ne[3]);
    return cur;
}

ggml_tensor * llama_model_minicpm5_moe::graph::build_attn_kvq_scratch(
        llm_graph_input_attn_kv * inp,
        llm_graph_input_kvq *     inp_kvq,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             inp_pos,
        float                     kq_scale,
        int                       il_enc,
        int                       next_scr_enc) {
    const int cur_pass      = il_enc >= 1000 ? 1 : 0;
    const int il            = il_enc >= 1000 ? (il_enc - 1000) : il_enc;
    const int next_scr_pass = next_scr_enc >= 1000 ? 1 : 0;
    const int next_scr_il   = next_scr_enc >= 1000 ? (next_scr_enc - 1000) : next_scr_enc;

    const auto * mctx_attn = inp->mctx;
    const auto * store     = inp_kvq->store;

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const int64_t n_host = inp_kvq->n_host;
    const int64_t n_rows = !inp_kvq->scr_cells ? inp_kvq->scr_rows : mctx_attn->get_n_kv();
    GGML_ASSERT(n_rows > n_host);

    store->build_scr_join(ctx0, gf, sched, il, cur_pass);
    const bool tiled = store->scr_tiled();
    ggml_tensor * pos = inp_kvq->scr_set_pos ? inp_kvq->scr_set_pos : ggml_view_1d(ctx0, inp_pos, n_tokens, 0);
    ggml_build_forward_expand(gf, store->build_scr_set(ctx0, false, k_cur, pos));
    ggml_build_forward_expand(gf, store->build_scr_set(ctx0, true,  v_cur, pos));

    GGML_ASSERT(cparams.flash_attn);
    ggml_tensor * q = ggml_permute(ctx0, q_cur, 0, 2, 1, 3);

    const int64_t r0 = !inp_kvq->scr_cells ? inp_kvq->scr_r0 : 0;
    const int64_t nb = tiled ? store->scr_tile_rows() : (inp_kvq->params.scr_block / 256) * 256;

    ggml_tensor * cur = nullptr;
    ggml_tensor * lse = nullptr;
    int32_t tile = 0;
    for (int64_t b0 = 0; b0 < n_rows; ) {
        const bool    last = b0 >= r0;
        const int64_t n    = last ? n_rows - b0 : std::min(nb, r0 - b0);
        if (tiled && !last && tile > 0) {
            ggml_build_forward_expand(gf, cur);
            ggml_build_forward_expand(gf, lse);
            store->build_scr_tile(ctx0, gf, sched, il, tile, cur_pass);
        }
        const int64_t scr_off = !tiled ? b0 : (last ? store->scr_tail_off() : (int64_t) (tile & 1) * nb);

        ggml_tensor * k = ggml_permute(ctx0, store->get_scr(ctx0, false, n, scr_off), 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(ctx0, store->get_scr(ctx0, true,  n, scr_off), 0, 2, 1, 3);

        ggml_tensor * mask = !inp_kvq->scr_cells ? inp_kvq->mask_scr : inp->self_kq_mask;

        if (r0 == 0) {
            cur = ggml_flash_attn_ext(ctx0, q, k, v, mask, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);
            break;
        }

        ggml_tensor * fa = ggml_flash_attn_ext_lse(ctx0, q, k, v, last ? mask : nullptr, kq_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);

        ggml_tensor * o_b = ggml_view_3d(ctx0, fa, fa->ne[0], fa->ne[1], n_tokens, fa->nb[1], fa->nb[2], 0);
        ggml_tensor * l_b = ggml_view_3d(ctx0, fa, 1, fa->ne[1], n_tokens, sizeof(float), fa->ne[1] * sizeof(float), n_tokens * fa->nb[2]);
        if (cur == nullptr) {
            cur = o_b;
            lse = l_b;
        } else {
            ggml_tensor * d = ggml_sub(ctx0, l_b, lse);
            cur = ggml_add(ctx0, cur, ggml_mul(ctx0, ggml_sub(ctx0, o_b, cur), ggml_sigmoid(ctx0, d)));
            if (!last) {
                lse = ggml_add(ctx0, lse, ggml_softplus(ctx0, d));
            }
        }
        b0 += n;
        tile++;
    }
    cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    ggml_build_forward_expand(gf, cur);

    if (next_scr_il >= 0) {
        store->build_scr_up(ctx0, gf, sched, next_scr_il, next_scr_pass);
    } else {
        store->build_scr_rb(ctx0, gf, sched, il);
    }
    return cur;
}

llama_model_minicpm5_moe::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    const auto & mc5_model = static_cast<const llama_model_minicpm5_moe &>(model);
    mc5_model.ensure_loop_init();
    const auto & lrt = mc5_model.loop_rt;
    const int exec_stage = lrt.exec_stage;
    if (lrt.enabled && exec_stage == 0) {
        lrt.maybe_reload();
    }

    ggml_tensor * cur = nullptr;
    ggml_tensor * inpL = (exec_stage == 2 || exec_stage == 3)
        ? nullptr
        : build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    const bool is_kvq_mem = dynamic_cast<const llama_memory_hybrid_kvq_context *>(mctx) != nullptr;
    llm_graph_input_attn_kv * inp_attn = is_kvq_mem ? build_inp_mem_hybrid()->get_attn() : build_attn_inp_kv();
    auto * inp_kvq = build_inp_kvq(/*call_begin_ubatch=*/(exec_stage != 2 && exec_stage != 3));
    const int kvq_lead = (inp_kvq && inp_kvq->packed_small) ? inp_kvq->params.lead : 0;
    if (inp_kvq && inp_kvq->scratch) {
        if (exec_stage == 2) {
            inp_kvq->store->build_scr_up(ctx0, gf, sched, lrt.loop_end);
        } else if (exec_stage == 3) {
            inp_kvq->store->build_scr_up(ctx0, gf, sched, lrt.loop_start, 1);
        } else {
            inp_kvq->store->build_scr_up(ctx0, gf, sched, 0);
        }
    }

    ggml_tensor * inp_out_ids = (exec_stage == 1) ? nullptr : build_inp_out_ids();

    // Trained expert predictor: an approximate router for the *next* block's experts.
    // It only decides what to prefetch; the real router still picks the experts, so the
    // output does not depend on whether it is on. Without the trained weights the next
    // block's own router answers the same question, which is the plain LES behaviour.
    const bool lookahead   = moe_slots && moe_slots->lookahead_prefetch_enabled();
    const bool trained     = model.moe_expert_predictor_enabled();
    // `_prev` state is only read by the trained head; keep it for every ubatch (prefill
    // included) so the first decode step already has the last prefill token.
    const bool keep_prev   = lookahead && trained && !cparams.warmup;
    const bool predict     = lookahead && ubatch.n_tokens == 1;

    // current_prev: the previous token's ffn_norm per block. Two banks, one per ubatch parity:
    // each ubatch reads the bank the previous ubatch wrote and writes the other, so no row is
    // read and written by the same graph regardless of the order the backend runs the nodes.
    ggml_tensor * prev_state   = nullptr;
    ggml_tensor * prev_rd_rows = nullptr;
    ggml_tensor * prev_wr_rows = nullptr;
    if (keep_prev) {
        ggml_backend_buffer_type_t buft = model.moe_expert_predictor_buft();
        if (buft) {
            prev_state = moe_slots->predictor_state(n_embd, 2 * n_layer, buft);
            auto inp = std::make_unique<minicpm5_moe_pred_state_input>(moe_slots->predictor_step(), n_layer, exec_stage != 1);
            inp->rd_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_layer);
            inp->wr_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_layer);
            ggml_set_input(inp->rd_rows);
            ggml_set_input(inp->wr_rows);
            prev_rd_rows = inp->rd_rows;
            prev_wr_rows = inp->wr_rows;
            res->add_input(std::move(inp));
        }
    }

    // Predict block `target`'s experts from the ffn_norm of block target-1 (`x`).
    // With the trained head:
    //   sigmoid(W_pred[target] * x [+ W_prev[target] * ffn_norm_target(t-1)]) + exp_probs_b[target]
    // Without it, block `target`'s own router scores `x`, which is what the plain LES
    // does. Both mirror build_moe_ffn: the transform matches `gating_op` and the bias is
    // added after it, because the real router ranks on the biased scores.
    auto build_prediction = [&](ggml_tensor * x, int target) -> ggml_tensor * {
        const auto & tgt = model.layers[target];
        ggml_tensor * logits;
        if (trained) {
            logits = ggml_mul_mat(ctx0, tgt.ffn_gate_inp_pred, x);
            if (prev_state && tgt.ffn_gate_inp_pred_prev) {
                ggml_tensor * xprev = ggml_get_rows(ctx0, prev_state,
                        ggml_view_1d(ctx0, prev_rd_rows, 1, (size_t) target * prev_rd_rows->nb[0]));
                logits = ggml_add(ctx0, logits, ggml_mul_mat(ctx0, tgt.ffn_gate_inp_pred_prev, xprev));
            }
        } else {
            logits = build_lora_mm(tgt.ffn_gate_inp, x);
            if (hparams.expert_router_f32) {
                ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
            }
        }
        ggml_tensor * scores;
        switch ((llama_expert_gating_func_type) hparams.expert_gating_func) {
            case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
                scores = ggml_soft_max(ctx0, logits);
                break;
            case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
                scores = logits;
                break;
            default:
                scores = ggml_sigmoid(ctx0, logits);
                break;
        }
        if (tgt.ffn_exp_probs_b) {
            scores = ggml_add(ctx0, scores, tgt.ffn_exp_probs_b);
        }
        return ggml_cont(ctx0, ggml_argsort_top_k(ctx0, scores, moe_slots->lookahead_prefetch_depth()));
    };



    auto do_kvq_prefetch = [&](int il_pf, ggml_tensor * x_pf) {
        const auto &  layer_pf = model.layers[il_pf];
        const auto *  store_pf = inp_kvq->store;
        const auto &  t_pf     = store_pf->get_layer(il_pf);

        ggml_tensor * cur_pf = build_norm(x_pf, layer_pf.attn_norm, nullptr, LLM_NORM_RMS, il_pf);
        ggml_tensor * q_pf = nullptr;
        if (layer_pf.wq) {
            q_pf = build_lora_mm(layer_pf.wq, cur_pf, layer_pf.wq_s);
        } else {
            GGML_ASSERT(layer_pf.wqkv != nullptr);
            ggml_tensor * qkv_pf = build_lora_mm(layer_pf.wqkv, cur_pf, layer_pf.wqkv_s);
            q_pf = ggml_view_2d(ctx0, qkv_pf, n_embd_head * n_head, n_tokens, qkv_pf->nb[1], 0);
        }
        q_pf = ggml_reshape_3d(ctx0, q_pf, n_embd_head, n_head, n_tokens);
        q_pf = ggml_rope_ext(ctx0, q_pf, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
        cb(q_pf, "kvq_eq", il_pf);

        const int64_t S_pf = (int64_t) inp_kvq->seqs.size();
        ggml_tensor * k_pf = store_pf->get_ring(ctx0, il_pf, false, inp_attn->mctx->get_n_kv(), S_pf);

        ggml_tensor * score_pf = nullptr;
        if (S_pf == 1) {
            score_pf = ggml_kvq_score_topk(ctx0, q_pf, store_pf->get_kc(ctx0, il_pf), t_pf.tab, store_pf->get_pt(inp_kvq->seq), k_pf,
                    inp_kvq->mask_early, kq_scale, inp_kvq->n_coarse, store_pf->n_chunk_rows(), inp_kvq->params.prefetch_n, inp_kvq->params.n_sink);
        } else {
            ggml_tensor * q4_pf = ggml_reshape_4d(ctx0, q_pf, q_pf->ne[0], q_pf->ne[1], n_tokens / S_pf, S_pf);
            score_pf = ggml_kvq_score_topk_streams(ctx0, q4_pf, store_pf->get_kc(ctx0, il_pf), t_pf.tab, inp_kvq->pt_s, k_pf,
                    inp_kvq->mask_early, kq_scale, inp_kvq->n_coarse_s.data(), store_pf->n_chunk_rows(), inp_kvq->params.prefetch_n, inp_kvq->params.n_sink);
        }
        cb(score_pf, "kvq_eq_score", il_pf);

        store_pf->build_fetch(ctx0, gf, sched, *std::min_element(inp_kvq->n_coarse_s.begin(), inp_kvq->n_coarse_s.end()), il_pf, score_pf,
                inp_kvq->params.prefetch_n, inp_kvq->bias_s);
    };

    auto run_layer = [&](int il, ggml_tensor * x_in, int pass_idx, int next_pred_target, int next_scr_il, ggml_tensor * router_bias_delta) -> ggml_tensor * {
        if (pass_idx == 0 || (!lrt.dspark_tap_pass0 && pass_idx == lrt.num_passes - 1)) {
            res->t_layer_inp[il] = x_in;
        }
        if (pass_idx == 0) {
            if (kvq_lead > 0) {
                for (int ila = il; ila <= il + kvq_lead && ila < n_layer; ++ila) {
                    if (std::max(0, ila - kvq_lead) == il) {
                        do_kvq_prefetch(ila, x_in);
                    }
                }
            }
        }

        ggml_tensor * inpSA = x_in;

        ggml_tensor * c = build_norm(x_in, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        if (pass_idx == 0) cb(c, "attn_norm", il);

        // self_attention
        {
            ggml_tensor * attn_inp = c;

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], c,
                    n_embd_head, n_head, n_head_kv, il);

            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp, model.layers[il].wqkv_gate_s);
            if (pass_idx == 0) cb(gate, "attn_gate_proj", il);

            Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            if (pass_idx == 0) {
                cb(Qcur, "Qcur_rope", il);
                cb(Kcur, "Kcur_rope", il);
                if (inp_kvq && inp_kvq->fit) {
                    build_kvq_qstat(inp_kvq, Qcur, il);
                }
            }

            if (inp_kvq && inp_kvq->packed_small) {
                c = build_attn_kvq_packed(inp_attn, inp_kvq, Qcur, Kcur, Vcur, kq_scale, il, pass_idx > 0);
            } else if (inp_kvq && inp_kvq->scratch) {
                const int il_enc = il + (pass_idx > 0 ? 1000 : 0);
                c = build_attn_kvq_scratch(inp_attn, inp_kvq, Qcur, Kcur, Vcur, inp_pos, kq_scale, il_enc, next_scr_il);
            } else {
                c = build_attn(inp_attn,
                        nullptr, nullptr, nullptr,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            }
            if (pass_idx == 0) cb(c, "attn_out", il);

            gate = ggml_sigmoid(ctx0, gate);
            if (pass_idx == 0) {
                cb(gate, "attn_gate_sig", il);
                if (inp_kvq && inp_kvq->fit && inp_kvq->store->get_gacc(inp_kvq->seq, il)) {
                    build_kvq_gstat(inp_kvq, gate, il);
                }
            }
            c = ggml_mul(ctx0, c, gate);
            if (pass_idx == 0) cb(c, "attn_out_gated", il);

            c = build_lora_mm(model.layers[il].wo, c, model.layers[il].wo_s);
            if (pass_idx == 0) cb(c, "attn_o_proj", il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            c     = ggml_get_rows(ctx0,     c, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, c, inpSA);
        if (pass_idx == 0) cb(ffn_inp, "ffn_inp", il);

        c = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        if (pass_idx == 0) cb(c, "ffn_norm", il);

        if (pass_idx == 0 && prev_state && model.layers[il].ffn_gate_inp_pred_prev && c->ne[1] > 0) {
            ggml_tensor * last = ggml_view_2d(ctx0, c, c->ne[0], 1, c->nb[1], (c->ne[1] - 1) * c->nb[1]);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, prev_state, last,
                ggml_view_1d(ctx0, prev_wr_rows, 1, (size_t) il * prev_wr_rows->nb[0])));
        }

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            if (predict && next_pred_target > 0 && next_pred_target < n_layer && model.layers[next_pred_target].ffn_gate_inp) {
                ggml_tensor * hand_off = moe_slots->build_lookahead_only(ctx0, build_prediction(c, next_pred_target), next_pred_target);
                if (hand_off) {
                    ggml_build_forward_expand(gf, hand_off);
                }
            }
            c = build_ffn(c,
                    model.layers[il].ffn_up,   NULL, NULL,
                    model.layers[il].ffn_gate, NULL, NULL,
                    model.layers[il].ffn_down, NULL, NULL,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
            if (pass_idx == 0) cb(c, "ffn_out", il);
        } else {
            ggml_tensor * prediction = nullptr;
            if (predict && next_pred_target == il + 1 && next_pred_target < n_layer && model.layers[next_pred_target].ffn_gate_inp) {
                prediction = build_prediction(c, next_pred_target);
                ggml_build_forward_expand(gf, prediction);
            } else if (predict && next_pred_target > 0 && next_pred_target < n_layer && next_pred_target != il + 1 && model.layers[next_pred_target].ffn_gate_inp) {
                ggml_tensor * hand_off = moe_slots->build_lookahead_only(ctx0, build_prediction(c, next_pred_target), next_pred_target);
                if (hand_off) {
                    ggml_build_forward_expand(gf, hand_off);
                }
            }
            if (moe_slots) {
                moe_slots->set_lookahead_pred(prediction);
            }

            const auto & L = model.layers[il];
            ggml_tensor * p_up   = moe_decode_phase && L.ffn_up_exps_dec      ? L.ffn_up_exps_dec      : L.ffn_up_exps;
            ggml_tensor * p_gate = moe_decode_phase && L.ffn_gate_exps_dec    ? L.ffn_gate_exps_dec    : L.ffn_gate_exps;
            ggml_tensor * p_down = moe_decode_phase && L.ffn_down_exps_dec    ? L.ffn_down_exps_dec    : L.ffn_down_exps;
            ggml_tensor * p_gu   = moe_decode_phase && L.ffn_gate_up_exps_dec ? L.ffn_gate_up_exps_dec : L.ffn_gate_up_exps;

            ggml_tensor * router_bias = L.ffn_exp_probs_b;
            if (router_bias_delta) {
                router_bias = router_bias ? ggml_add(ctx0, router_bias, router_bias_delta) : router_bias_delta;
            }

            ggml_tensor * moe_out = build_moe_ffn(c,
                    model.layers[il].ffn_gate_inp,
                    p_up,
                    p_gate,
                    p_down,
                    router_bias,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il,
                    nullptr,
                    p_gu);
            if (pass_idx == 0) cb(moe_out, "ffn_moe_out", il);

            if (model.layers[il].ffn_gate_shexp) {
                ggml_tensor * ffn_shexp = build_ffn(c,
                        model.layers[il].ffn_up_shexp,   NULL, NULL,
                        model.layers[il].ffn_gate_shexp, NULL, NULL,
                        model.layers[il].ffn_down_shexp, NULL, NULL,
                        NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                if (pass_idx == 0) cb(ffn_shexp, "ffn_shexp", il);

                moe_out = ggml_add(ctx0, moe_out, ffn_shexp);
                if (pass_idx == 0) cb(moe_out, "ffn_out", il);
            }

            c = moe_out;
        }

        c = ggml_add(ctx0, c, ffn_inp);
        c = build_cvec(c, il);
        if (lrt.enabled && lrt.rank_coda > 0 && il >= lrt.loop_end && exec_stage == 4 && n_tokens <= 16 && !lrt.in_think) {
            c = lrt.build_coda_adapter(ctx0, c, il - lrt.loop_end, hparams.f_norm_rms_eps);
        }
        if (pass_idx == 0) cb(c, "l_out", il);
        return c;
    };

    if (!lrt.enabled || lrt.num_passes < 2 || exec_stage == 4) {
        for (int il = 0; il < n_layer; ++il) {
            inpL = run_layer(il, inpL, 0, il + 1, (il + 1 < n_layer) ? (il + 1) : -1, nullptr);
        }
        cur = inpL;
    } else if (exec_stage == 1) {
        for (int il = 0; il < lrt.loop_start; ++il) {
            inpL = run_layer(il, inpL, 0, il + 1, il + 1, nullptr);
        }
        ggml_tensor * anchor = inpL;
        ggml_tensor * x = anchor;
        for (int il = lrt.loop_start; il < lrt.loop_end; ++il) {
            const int next_tgt = (il + 1 < lrt.loop_end) ? (il + 1) : lrt.loop_end;
            const int next_scr = (il + 1 < lrt.loop_end) ? (il + 1) : -1;
            x = run_layer(il, x, 0, next_tgt, next_scr, nullptr);
            if (lrt.rank_mix > 0 && lrt.ee_mprev) {
                const int j = il - lrt.loop_start;
                ggml_tensor * dst_j = ggml_view_2d(ctx0, lrt.ee_mprev, lrt.hidden_size, 1,
                                                   lrt.ee_mprev->nb[1], (size_t) j * lrt.ee_mprev->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, x, dst_j));
            }
        }
        ggml_tensor * h_pass0 = x;
        ggml_tensor * cos_sim = lrt.row_cosine(ctx0, anchor, h_pass0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, anchor,  lrt.ee_anchor));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, h_pass0, lrt.ee_h0));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, cos_sim, lrt.ee_cos));
        return;
    } else if (exec_stage == 2) {
        inpL = lrt.ee_h0;
        for (int il = lrt.loop_end; il < n_layer; ++il) {
            inpL = run_layer(il, inpL, 0, il + 1, (il + 1 < n_layer) ? (il + 1) : -1, nullptr);
        }
        cur = inpL;
    } else if (exec_stage == 3) {
        ggml_tensor * anchor  = lrt.ee_anchor;
        ggml_tensor * h_pass0 = lrt.ee_h0;
        ggml_tensor * h_prev  = nullptr;
        ggml_tensor * h_last  = h_pass0;
        std::vector<ggml_tensor *> m_prev((size_t) lrt.core_len(), nullptr);
        if (lrt.rank_mix > 0 && lrt.ee_mprev) {
            for (int j = 0; j < lrt.core_len(); ++j) {
                m_prev[(size_t) j] = ggml_view_2d(ctx0, lrt.ee_mprev, lrt.hidden_size, 1,
                                                  lrt.ee_mprev->nb[1], (size_t) j * lrt.ee_mprev->nb[1]);
            }
        }
        for (int p = 1; p < lrt.num_passes; ++p) {
            ggml_tensor * x = lrt.build_workspace_entry(ctx0, anchor, h_last, h_pass0, p - 1, hparams.f_norm_rms_eps);
            for (int il = lrt.loop_start; il < lrt.loop_end; ++il) {
                const int j = il - lrt.loop_start;
                if (lrt.rank_mix > 0) {
                    x = lrt.build_cross_pass_mixer(ctx0, x, m_prev[(size_t) j], p - 1, j, hparams.f_norm_rms_eps);
                }
                const int next_tgt = (il + 1 < lrt.loop_end)
                    ? (il + 1)
                    : ((p + 1 < lrt.num_passes) ? lrt.loop_start : lrt.loop_end);
                const int next_pass = (il + 1 < lrt.loop_end) ? p : ((p + 1 < lrt.num_passes) ? (p + 1) : 0);
                const int next_scr  = next_tgt + (next_pass > 0 ? 1000 : 0);
                ggml_tensor * rdelta = lrt.get_router_bias_delta(ctx0, p - 1, j);
                x = run_layer(il, x, p, next_tgt, next_scr, rdelta);
                m_prev[(size_t) j] = x;
            }
            h_prev = h_last;
            h_last = x;
        }
        ggml_tensor * h_ref = lrt.loopcd_ref_first ? h_pass0 : h_prev;
        inpL = lrt.build_loopcd_hidden(ctx0, h_last, h_ref, hparams.f_norm_rms_eps);
        for (int il = lrt.loop_end; il < n_layer; ++il) {
            inpL = run_layer(il, inpL, 0, il + 1, (il + 1 < n_layer) ? (il + 1) : -1, nullptr);
        }
        cur = inpL;
    } else {
        for (int il = 0; il < lrt.loop_start; ++il) {
            inpL = run_layer(il, inpL, 0, il + 1, il + 1, nullptr);
        }

        ggml_tensor * anchor  = inpL;
        ggml_tensor * h_pass0 = nullptr;
        ggml_tensor * h_prev  = nullptr;
        ggml_tensor * h_last  = nullptr;
        std::vector<ggml_tensor *> m_prev((size_t) lrt.core_len(), nullptr);

        for (int p = 0; p < lrt.num_passes; ++p) {
            ggml_tensor * x = (p == 0)
                ? anchor
                : lrt.build_workspace_entry(ctx0, anchor, h_last, h_pass0, p - 1, hparams.f_norm_rms_eps);

            for (int il = lrt.loop_start; il < lrt.loop_end; ++il) {
                const int j = il - lrt.loop_start;
                if (p > 0 && lrt.rank_mix > 0) {
                    x = lrt.build_cross_pass_mixer(ctx0, x, m_prev[(size_t) j], p - 1, j, hparams.f_norm_rms_eps);
                }
                const int next_tgt = (il + 1 < lrt.loop_end)
                    ? (il + 1)
                    : ((p + 1 < lrt.num_passes) ? lrt.loop_start : lrt.loop_end);
                const int next_pass = (il + 1 < lrt.loop_end) ? p : ((p + 1 < lrt.num_passes) ? (p + 1) : 0);
                const int next_scr  = next_tgt + (next_pass > 0 ? 1000 : 0);
                ggml_tensor * rdelta = (p > 0) ? lrt.get_router_bias_delta(ctx0, p - 1, j) : nullptr;
                x = run_layer(il, x, p, next_tgt, next_scr, rdelta);
                m_prev[(size_t) j] = x;
            }
            if (p == 0) {
                h_pass0 = x;
            }
            h_prev = h_last;
            h_last = x;
        }

        ggml_tensor * h_ref = lrt.loopcd_ref_first ? h_pass0 : h_prev;
        inpL = lrt.build_loopcd_hidden(ctx0, h_last, h_ref, hparams.f_norm_rms_eps);

        for (int il = lrt.loop_end; il < n_layer; ++il) {
            inpL = run_layer(il, inpL, 0, il + 1, (il + 1 < n_layer) ? (il + 1) : -1, nullptr);
        }
        cur = inpL;
    }

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
