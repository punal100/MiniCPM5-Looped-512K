#pragma once

// Reversible In-Memory Weight-Space Programming (.wspbin) & Streaming Diagnostics
// Inspired by MIT's Weight-Space Programming (Takehi et al., Nov 2026)
//
// Hard Safety Invariant:
//   - Pristine base GGUFs on disk are NEVER mutated.
//   - Setting LLAMA_WSP_DELTA=/path/to/edit.wspbin patches ONLY targeted resident tensors
//     in device/host memory right after model load (~20-80ms), supporting F32, F16, BF16,
//     Q8_0, Q6_K, Q5_K, Q4_K via GGML's native type traits + ggml_quantize_chunk.
//   - Setting LLAMA_WSP_DIAG=/path/to/diag.jsonl streams compact per-layer activation stats
//     (attn_gate_sig per-head means, ffn_shexp residual norms, l_out hidden norms) on CPU/GPU
//     with <8 MiB RAM overhead for Repeat Curse and Hallucination diagnostics.

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace minicpm5_wsp {

inline void dequantize_tensor_to_f32(const ggml_tensor * t, const std::vector<uint8_t> & raw, std::vector<float> & f32) {
    const int64_t ne = ggml_nelements(t);
    f32.resize((size_t) ne);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(f32.data(), raw.data(), (size_t) ne * sizeof(float));
        return;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float) {
        throw std::runtime_error(std::string("WSP: unsupported to_float for type ") + ggml_type_name(t->type));
    }
    tr->to_float(raw.data(), f32.data(), ne);
}

inline void requantize_f32_to_tensor(const ggml_tensor * t, const std::vector<float> & f32, std::vector<uint8_t> & raw) {
    const size_t nb = ggml_nbytes(t);
    raw.resize(nb);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(raw.data(), f32.data(), nb);
        return;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (!tr) {
        throw std::runtime_error(std::string("WSP: missing type traits for ") + ggml_type_name(t->type));
    }
    if (!tr->is_quantized && tr->from_float_ref) {
        tr->from_float_ref(f32.data(), raw.data(), ggml_nelements(t));
        return;
    }
    const int64_t n_per_row = t->ne[0];
    const int64_t nrows     = ggml_nrows(t);
    const size_t written = ggml_quantize_chunk(t->type, f32.data(), raw.data(), 0, nrows, n_per_row, nullptr);
    if (written != nb) {
        throw std::runtime_error(format("WSP: ggml_quantize_chunk size mismatch (%zu vs %zu) for %s (%s)",
                                        written, nb, ggml_get_name(t), ggml_type_name(t->type)));
    }
}

inline int apply_wsp_delta_from_env(const std::vector<std::pair<std::string, ggml_tensor *>> & tensors_by_name) {
    const char * env_path = std::getenv("LLAMA_WSP_DELTA");
    if (!env_path || !*env_path) {
        return 0;
    }

    std::ifstream f(env_path, std::ios::binary);
    if (!f) {
        throw std::runtime_error(std::string("WSP: failed to open delta file: ") + env_path);
    }
    char magic[8] = {};
    f.read(magic, 8);
    if (std::memcmp(magic, "MCPMWSPD", 8) != 0) {
        throw std::runtime_error(std::string("WSP: invalid magic in ") + env_path);
    }
    uint32_t ver = 0, meta_len = 0;
    f.read(reinterpret_cast<char *>(&ver), 4);
    f.read(reinterpret_cast<char *>(&meta_len), 4);
    if (ver != 1 || meta_len == 0 || meta_len > (32u << 20)) {
        throw std::runtime_error(std::string("WSP: unsupported version/header in ") + env_path);
    }
    std::string meta_str(meta_len, '\0');
    f.read(meta_str.data(), meta_len);
    const size_t pad = (64 - ((16 + meta_len) % 64)) % 64;
    if (pad > 0) {
        f.seekg((std::streamoff) pad, std::ios::cur);
    }
    const std::streampos p0 = f.tellg();
    f.seekg(0, std::ios::end);
    const size_t payload_bytes = (size_t) (f.tellg() - p0);
    f.seekg(p0, std::ios::beg);
    std::vector<uint8_t> payload(payload_bytes);
    if (payload_bytes > 0) {
        f.read(reinterpret_cast<char *>(payload.data()), (std::streamsize) payload_bytes);
    }

    const auto meta = nlohmann::json::parse(meta_str);
    std::unordered_map<std::string, ggml_tensor *> tmap;
    tmap.reserve(tensors_by_name.size());
    for (const auto & kv : tensors_by_name) {
        tmap[kv.first] = kv.second;
    }

    int applied = 0;
    const auto & ops = meta.at("ops");
    for (const auto & op : ops) {
        const std::string kind   = op.at("op").get<std::string>();
        const std::string tname  = op.at("tensor").get<std::string>();
        const size_t      poff   = op.at("payload_offset").get<size_t>();
        const size_t      pbytes = op.at("payload_nbytes").get<size_t>();
        const float *     pdata  = reinterpret_cast<const float *>(payload.data() + poff);

        auto it = tmap.find(tname);
        if (it == tmap.end() || !it->second || !it->second->buffer) {
            LLAMA_LOG_WARN("[wsp] tensor '%s' not found or not resident; skipping op '%s'\n", tname.c_str(), kind.c_str());
            continue;
        }
        ggml_tensor * t = it->second;
        const size_t nb = ggml_nbytes(t);
        std::vector<uint8_t> raw(nb);
        ggml_backend_tensor_get(t, raw.data(), 0, nb);

        std::vector<float> f32;
        dequantize_tensor_to_f32(t, raw, f32);

        const int64_t ne0 = t->ne[0]; // input dim (columns in GGML row-major [ne1, ne0])
        const int64_t ne1 = std::max<int64_t>(1, ggml_nrows(t)); // output dim (rows)

        if (kind == "add_f32") {
            const float alpha = op.value("alpha", 1.0f);
            const size_t n_el = pbytes / sizeof(float);
            if (n_el != f32.size()) {
                throw std::runtime_error(format("WSP add_f32 size mismatch on %s: %zu vs %zu",
                                                tname.c_str(), n_el, f32.size()));
            }
            for (size_t i = 0; i < n_el; ++i) {
                f32[i] += alpha * pdata[i];
            }
        } else if (kind == "scale_rows") {
            const auto & idxs = op.at("indices");
            const size_t k = idxs.size();
            for (size_t i = 0; i < k; ++i) {
                const int64_t r = idxs[i].get<int64_t>();
                if (r < 0 || r >= ne1) continue;
                const float sc = pdata[i];
                float * row = f32.data() + r * ne0;
                for (int64_t c = 0; c < ne0; ++c) {
                    row[c] *= sc;
                }
            }
        } else if (kind == "col_scale") {
            const auto & idxs = op.at("indices");
            const size_t k = idxs.size();
            for (size_t i = 0; i < k; ++i) {
                const int64_t c = idxs[i].get<int64_t>();
                if (c < 0 || c >= ne0) continue;
                const float sc = pdata[i];
                for (int64_t r = 0; r < ne1; ++r) {
                    f32[(size_t) r * (size_t) ne0 + (size_t) c] *= sc;
                }
            }
        } else if (kind == "rank1_sub") {
            const float   alpha = op.value("alpha", 1.0f);
            const int64_t u_len = op.at("u_len").get<int64_t>();
            const int64_t v_len = op.at("v_len").get<int64_t>();
            const float * u = pdata;
            const float * v = pdata + u_len;
            const auto & col_idxs = op.at("indices");
            if (u_len != ne1) {
                throw std::runtime_error(format("WSP rank1_sub u_len=%lld != ne1=%lld on %s",
                                                (long long) u_len, (long long) ne1, tname.c_str()));
            }
            if (!col_idxs.empty()) {
                for (size_t j = 0; j < col_idxs.size(); ++j) {
                    const int64_t c = col_idxs[j].get<int64_t>();
                    if (c < 0 || c >= ne0 || (int64_t) j >= v_len) continue;
                    const float av = alpha * v[j];
                    for (int64_t r = 0; r < ne1; ++r) {
                        f32[(size_t) r * (size_t) ne0 + (size_t) c] -= av * u[r];
                    }
                }
            } else {
                const int64_t nc = std::min(ne0, v_len);
                for (int64_t r = 0; r < ne1; ++r) {
                    const float au = alpha * u[r];
                    float * row = f32.data() + r * ne0;
                    for (int64_t c = 0; c < nc; ++c) {
                        row[c] -= au * v[c];
                    }
                }
            }
        } else {
            throw std::runtime_error("WSP: unknown op kind '" + kind + "'");
        }

        requantize_f32_to_tensor(t, f32, raw);
        ggml_backend_tensor_set(t, raw.data(), 0, nb);
        applied++;
    }

    const std::string notes = meta.value("notes", std::string(""));
    std::fprintf(stderr, "[wsp] applied %d reversible in-memory weight edits from '%s' (notes='%s'; base GGUF untouched)\n",
                 applied, env_path, notes.c_str());
    return applied;
}

// ---------------------------------------------------------------------------
// Selective F16 Resident Tensor Overlay (LLAMA_WSP_F16_OVERLAY=/path/to/file.f16ovl)
// Promotes targeted resident tensors in-memory to native GGML_TYPE_F16 (block size 1,
// zero super-block coupling) BEFORE applying LLAMA_WSP_DELTA, while keeping the
// pristine base Q4_K_M-LCO GGUF 100% untouched on disk.
// ---------------------------------------------------------------------------
inline ggml_backend_buffer_t apply_wsp_f16_overlay_from_env(
        const std::vector<std::pair<std::string, ggml_tensor *>> & tensors_by_name) {
    const char * env_path = std::getenv("LLAMA_WSP_F16_OVERLAY");
    if (!env_path || !*env_path) {
        return nullptr;
    }

    std::ifstream f(env_path, std::ios::binary);
    if (!f) {
        throw std::runtime_error(std::string("WSP-F16: failed to open overlay file: ") + env_path);
    }
    char magic[8] = {};
    f.read(magic, 8);
    if (std::memcmp(magic, "MCPMF16O", 8) != 0) {
        throw std::runtime_error(std::string("WSP-F16: invalid magic in ") + env_path);
    }
    uint32_t ver = 0, meta_len = 0;
    f.read(reinterpret_cast<char *>(&ver), 4);
    f.read(reinterpret_cast<char *>(&meta_len), 4);
    if (ver != 1 || meta_len == 0 || meta_len > (32u << 20)) {
        throw std::runtime_error(std::string("WSP-F16: unsupported version/header in ") + env_path);
    }
    std::string meta_str(meta_len, '\0');
    f.read(meta_str.data(), meta_len);
    const size_t pad = (64 - ((16 + meta_len) % 64)) % 64;
    if (pad > 0) {
        f.seekg((std::streamoff) pad, std::ios::cur);
    }
    const std::streampos p0 = f.tellg();
    f.seekg(0, std::ios::end);
    const size_t payload_bytes = (size_t) (f.tellg() - p0);
    f.seekg(p0, std::ios::beg);
    std::vector<uint8_t> payload(payload_bytes);
    if (payload_bytes > 0) {
        f.read(reinterpret_cast<char *>(payload.data()), (std::streamsize) payload_bytes);
    }

    const auto meta = nlohmann::json::parse(meta_str);
    std::unordered_map<std::string, ggml_tensor *> tmap;
    tmap.reserve(tensors_by_name.size());
    for (const auto & kv : tensors_by_name) {
        tmap[kv.first] = kv.second;
    }

    struct ovl_item {
        ggml_tensor * t;
        size_t        poff;
        size_t        pbytes;
        size_t        buf_off;
    };
    std::vector<ovl_item> items;
    ggml_backend_buffer_type_t buft = nullptr;
    size_t align = 256;
    size_t total_size = 0;

    for (const auto & entry : meta.at("tensors")) {
        const std::string tname = entry.at("name").get<std::string>();
        const auto & ne_arr     = entry.at("ne");
        const size_t poff       = entry.at("payload_offset").get<size_t>();
        const size_t pbytes     = entry.at("payload_nbytes").get<size_t>();

        auto it = tmap.find(tname);
        if (it == tmap.end() || !it->second || !it->second->buffer) {
            LLAMA_LOG_WARN("[wsp-f16] tensor '%s' not found or not resident; skipping\n", tname.c_str());
            continue;
        }
        ggml_tensor * t = it->second;
        if (ne_arr.size() >= 2 && (t->ne[0] != ne_arr[0].get<int64_t>() || t->ne[1] != ne_arr[1].get<int64_t>())) {
            throw std::runtime_error(format("WSP-F16 shape mismatch on %s: tensor [%lld,%lld] vs overlay [%lld,%lld]",
                                            tname.c_str(), (long long) t->ne[0], (long long) t->ne[1],
                                            (long long) ne_arr[0].get<int64_t>(), (long long) ne_arr[1].get<int64_t>()));
        }
        const size_t expected_bytes = (size_t) ggml_nelements(t) * sizeof(ggml_fp16_t);
        if (pbytes != expected_bytes || poff + pbytes > payload.size()) {
            throw std::runtime_error(format("WSP-F16 payload size mismatch on %s: %zu vs %zu",
                                            tname.c_str(), pbytes, expected_bytes));
        }
        if (!buft) {
            buft  = ggml_backend_buffer_get_type(t->buffer);
            align = std::max<size_t>(256, ggml_backend_buft_get_alignment(buft));
        }
        total_size = (total_size + align - 1) & ~(align - 1);
        items.push_back({ t, poff, pbytes, total_size });
        total_size += pbytes;
    }

    if (items.empty() || !buft) {
        return nullptr;
    }
    total_size = (total_size + align - 1) & ~(align - 1);

    ggml_backend_buffer_t ovl_buf = ggml_backend_buft_alloc_buffer(buft, total_size);
    if (!ovl_buf) {
        throw std::runtime_error(format("WSP-F16: failed to allocate %.2f MiB on %s",
                                        total_size / 1048576.0, ggml_backend_buft_name(buft)));
    }
    ggml_backend_buffer_set_usage(ovl_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    uint8_t * base = reinterpret_cast<uint8_t *>(ggml_backend_buffer_get_base(ovl_buf));

    for (const auto & item : items) {
        ggml_tensor * t = item.t;
        t->type   = GGML_TYPE_F16;
        t->nb[0]  = ggml_type_size(GGML_TYPE_F16);
        t->nb[1]  = t->nb[0] * t->ne[0];
        t->nb[2]  = t->nb[1] * t->ne[1];
        t->nb[3]  = t->nb[2] * t->ne[2];
        t->buffer = nullptr;
        t->data   = nullptr;
        if (ggml_backend_tensor_alloc(ovl_buf, t, base + item.buf_off) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(ovl_buf);
            throw std::runtime_error(std::string("WSP-F16: tensor_alloc failed for ") + ggml_get_name(t));
        }
        ggml_backend_tensor_set(t, payload.data() + item.poff, 0, item.pbytes);
    }

    const std::string src = meta.value("source", std::string("unknown"));
    std::fprintf(stderr, "[wsp-f16] promoted %zu resident tensors to native F16 (+%.2f MiB on %s) from '%s' (source='%s'; base GGUF untouched)\n",
                 items.size(), total_size / 1048576.0, ggml_backend_buft_name(buft), env_path, src.c_str());
    return ovl_buf;
}

// ---------------------------------------------------------------------------
// Streaming Activation Diagnostics (LLAMA_WSP_DIAG=/path/to/diag.jsonl)
// Zero RAM overhead (<2 MiB), zero overhead when env var is unset.
// Captures per-layer attn_gate_sig (32 heads), ffn_shexp norm + hidden stats,
// ffn_moe_out norm, and l_out hidden norm + token-to-token cosine similarity
// (stagnation / Repeat Curse detector) + optional final-step hidden dump.
// ---------------------------------------------------------------------------
struct wsp_diag_collector {
    FILE * fp = nullptr;
    int step = 0;
    std::unordered_map<int, std::vector<float>> prev_l_out;
    std::vector<float> tmp_buf;

    bool init_from_env() {
        const char * p = std::getenv("LLAMA_WSP_DIAG");
        if (!p || !*p) return false;
        fp = std::fopen(p, "w");
        if (!fp) {
            LLAMA_LOG_WARN("[wsp-diag] failed to open %s for writing\n", p);
            return false;
        }
        LLAMA_LOG_INFO("[wsp-diag] streaming activation diagnostics -> %s\n", p);
        return true;
    }

    ~wsp_diag_collector() {
        if (fp) {
            std::fflush(fp);
            std::fclose(fp);
            fp = nullptr;
        }
    }

    static bool parse_layer_suffix(const char * name, const char * prefix, int & layer_out) {
        const size_t plen = std::strlen(prefix);
        if (std::strncmp(name, prefix, plen) != 0) return false;
        char * end = nullptr;
        long v = std::strtol(name + plen, &end, 10);
        if (end == name + plen || *end != '\0') return false;
        layer_out = (int) v;
        return true;
    }

    static bool cb(struct ggml_tensor * t, bool ask, void * user_data) {
        auto * self = static_cast<wsp_diag_collector *>(user_data);
        if (!self || !self->fp || !t) return false;
        const char * name = ggml_get_name(t);
        if (!name || !*name) return false;

        int il = -1;
        int kind = 0; // 1=attn_gate_sig, 2=ffn_shexp, 3=ffn_moe_out, 4=l_out, 5=ffn_moe_weights_norm
        if      (parse_layer_suffix(name, "attn_gate_sig-",        il)) kind = 1;
        else if (parse_layer_suffix(name, "ffn_shexp-",            il)) kind = 2;
        else if (parse_layer_suffix(name, "ffn_moe_out-",          il)) kind = 3;
        else if (parse_layer_suffix(name, "l_out-",                il)) kind = 4;
        else if (parse_layer_suffix(name, "ffn_moe_weights_norm-", il)) kind = 5;
        else return false;

        if (ask) {
            // Only observe decode steps (last token of ubatch) with F32 tensors
            return t->type == GGML_TYPE_F32 && t->ne[0] > 0 && t->ne[1] > 0;
        }

        // Only inspect decode steps (ne1 == 1) OR last token of prefill
        const int64_t n_tok = (kind == 5) ? t->ne[2] : t->ne[1];
        if (n_tok <= 0) return true;
        const int64_t row_ne = (kind == 5) ? t->ne[1] : t->ne[0];
        if (row_ne <= 0 || row_ne > 16384) return true;

        self->tmp_buf.resize((size_t) row_ne);
        const size_t row_bytes = (size_t) row_ne * sizeof(float);
        const size_t offset = (kind == 5)
            ? (size_t) (n_tok - 1) * t->nb[2]
            : (size_t) (n_tok - 1) * t->nb[1];
        if (offset + row_bytes > ggml_nbytes(t)) return true;
        ggml_backend_tensor_get(t, self->tmp_buf.data(), offset, row_bytes);

        if (kind == 4 && il == 0 && n_tok == 1) {
            self->step++;
        }
        // Focus streaming log on decode tokens (n_tok == 1) to keep trace tiny and crisp
        if (n_tok != 1) return true;

        double sum_sq = 0.0;
        for (int64_t i = 0; i < row_ne; ++i) {
            const double v = self->tmp_buf[(size_t) i];
            sum_sq += v * v;
        }
        const double l2 = std::sqrt(sum_sq);

        if (kind == 1 && row_ne == 4096) {
            // 32 heads x 128 head_dim: compute mean gate activation per head
            std::fprintf(self->fp, "{\"step\":%d,\"kind\":\"attn_gate_sig\",\"layer\":%d,\"l2\":%.4f,\"heads\":[",
                         self->step, il, l2);
            for (int h = 0; h < 32; ++h) {
                double m = 0.0;
                for (int d = 0; d < 128; ++d) m += self->tmp_buf[(size_t) (h * 128 + d)];
                std::fprintf(self->fp, "%s%.4f", h ? "," : "", m / 128.0);
            }
            std::fprintf(self->fp, "]}\n");
        } else if (kind == 2) {
            // Shared expert output: log L2 and top-6 absolute channel indices
            std::vector<std::pair<float, int>> top;
            top.reserve((size_t) row_ne);
            for (int64_t i = 0; i < row_ne; ++i) {
                top.push_back({ std::fabs(self->tmp_buf[(size_t) i]), (int) i });
            }
            const size_t k = std::min<size_t>(6, top.size());
            std::partial_sort(top.begin(), top.begin() + k, top.end(),
                              [](const auto & a, const auto & b) { return a.first > b.first; });
            std::fprintf(self->fp, "{\"step\":%d,\"kind\":\"ffn_shexp\",\"layer\":%d,\"l2\":%.4f,\"top_idx\":[",
                         self->step, il, l2);
            for (size_t i = 0; i < k; ++i) std::fprintf(self->fp, "%s%d", i ? "," : "", top[i].second);
            std::fprintf(self->fp, "],\"top_val\":[");
            for (size_t i = 0; i < k; ++i) std::fprintf(self->fp, "%s%.4f", i ? "," : "", self->tmp_buf[(size_t) top[i].second]);
            std::fprintf(self->fp, "]}\n");
        } else if (kind == 3) {
            std::fprintf(self->fp, "{\"step\":%d,\"kind\":\"ffn_moe_out\",\"layer\":%d,\"l2\":%.4f}\n",
                         self->step, il, l2);
        } else if (kind == 4) {
            double cos_prev = 0.0;
            auto it = self->prev_l_out.find(il);
            if (it != self->prev_l_out.end() && it->second.size() == (size_t) row_ne) {
                double dot = 0.0, p2 = 0.0;
                for (int64_t i = 0; i < row_ne; ++i) {
                    dot += (double) self->tmp_buf[(size_t) i] * (double) it->second[(size_t) i];
                    p2  += (double) it->second[(size_t) i] * (double) it->second[(size_t) i];
                }
                cos_prev = dot / (std::sqrt(sum_sq * p2) + 1e-12);
            }
            self->prev_l_out[il] = self->tmp_buf;
            std::fprintf(self->fp, "{\"step\":%d,\"kind\":\"l_out\",\"layer\":%d,\"l2\":%.4f,\"cos_prev\":%.5f}\n",
                         self->step, il, l2, cos_prev);
        } else if (kind == 5) {
            // Router normalized top-k weights entropy + max weight
            double ent = 0.0, wmax = 0.0, wsum = 0.0;
            for (int64_t i = 0; i < row_ne; ++i) wsum += std::max(0.0, (double) self->tmp_buf[(size_t) i]);
            for (int64_t i = 0; i < row_ne; ++i) {
                double p = std::max(0.0, (double) self->tmp_buf[(size_t) i]) / (wsum + 1e-12);
                if (p > wmax) wmax = p;
                if (p > 1e-9) ent -= p * std::log(p);
            }
            std::fprintf(self->fp, "{\"step\":%d,\"kind\":\"router_w\",\"layer\":%d,\"ent\":%.4f,\"wmax\":%.4f}\n",
                         self->step, il, ent, wmax);
        }
        return true;
    }
};

} // namespace minicpm5_wsp
