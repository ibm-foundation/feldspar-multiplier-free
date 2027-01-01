// Stage 2 parity test suite for twindragon.cpp:
// 1. Activation quantization width (twindragon.activation_qmax = 63 vs 127)
// 2. GGUF writer / reader metadata enforcement + legacy warning
// 3. Cross-engine helper modes (--eval-logprobs, --tokenize)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-common.h"
#include "ggml-quants.h"
#include "gguf.h"
#include "llama.h"
#include "quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<std::string> g_warn_logs;

static void capture_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_WARN && text != nullptr) {
        g_warn_logs.emplace_back(text);
    }
}

static bool has_warning_containing(const char * needle) {
    for (const auto & s : g_warn_logs) {
        if (s.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

static uint32_t xorshift32(uint32_t & state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

static float rand_sym(uint32_t & state, float scale) {
    return scale * (2.0f * (float) (xorshift32(state) & 0xFFFFu) / 65535.0f - 1.0f);
}

// Build a minimal valid F32 Qwen2 GGUF with dim=256 (multiple of QK_TD=256) for quantize/load tests.
static bool write_tiny_f32_gguf(const std::string & path) {
    const uint32_t n_vocab = 64;
    const uint32_t n_embd = 256;
    const uint32_t n_ff = 256;
    const uint32_t n_head = 4;
    const uint32_t n_head_kv = 2;
    const uint32_t n_layer = 2;
    const uint32_t head_dim = n_embd / n_head;

    struct gguf_context * ctx = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", "qwen2");
    gguf_set_val_str(ctx, "general.name", "tiny-td-stage2");
    gguf_set_val_u32(ctx, "general.file_type", LLAMA_FTYPE_ALL_F32);
    gguf_set_val_u32(ctx, "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(ctx, "qwen2.context_length", 4096);
    gguf_set_val_u32(ctx, "qwen2.embedding_length", n_embd);
    gguf_set_val_u32(ctx, "qwen2.block_count", n_layer);
    gguf_set_val_u32(ctx, "qwen2.feed_forward_length", n_ff);
    gguf_set_val_u32(ctx, "qwen2.attention.head_count", n_head);
    gguf_set_val_u32(ctx, "qwen2.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(ctx, "qwen2.attention.key_length", head_dim);
    gguf_set_val_u32(ctx, "qwen2.attention.value_length", head_dim);
    gguf_set_val_f32(ctx, "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(ctx, "qwen2.rope.freq_base", 10000.0f);
    gguf_set_val_u32(ctx, "qwen2.rope.dimension_count", head_dim);
    gguf_set_val_u32(ctx, "qwen2.vocab_size", n_vocab);

    std::vector<std::string> toks;
    std::vector<const char *> tok_ptrs;
    std::vector<int32_t> tok_types;
    toks.reserve(n_vocab);
    tok_ptrs.reserve(n_vocab);
    tok_types.reserve(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        toks.push_back(i == 0 ? "<|endoftext|>" : ("t" + std::to_string(i)));
        tok_ptrs.push_back(toks.back().c_str());
        tok_types.push_back(i == 0 ? 3 : 1);
    }
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", "qwen2");
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    const char * merges_arr[1] = { "t 1" };
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", merges_arr, 1);
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", 0);
    gguf_set_val_u32(ctx, "tokenizer.ggml.bos_token_id", 0);

    struct ggml_init_params gparams = {
        /* .mem_size   = */ 64 * 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);

    uint32_t rng = 0x13579BDFu;
    auto add_2d = [&](const std::string & name, int64_t ne0, int64_t ne1, float scale) {
        struct ggml_tensor * t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        float * data = (float *) t->data;
        for (int64_t i = 0; i < ne0 * ne1; ++i) {
            data[i] = rand_sym(rng, scale);
        }
        gguf_add_tensor(ctx, t);
    };
    auto add_1d = [&](const std::string & name, int64_t ne0, float val) {
        struct ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        float * data = (float *) t->data;
        for (int64_t i = 0; i < ne0; ++i) {
            data[i] = val;
        }
        gguf_add_tensor(ctx, t);
    };

    add_2d("token_embd.weight", n_embd, n_vocab, 0.25f);
    add_2d("output.weight", n_embd, n_vocab, 0.15f);
    add_1d("output_norm.weight", n_embd, 1.0f);

    const uint32_t kv_dim = n_head_kv * head_dim;
    for (uint32_t l = 0; l < n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_1d(p + "attn_norm.weight", n_embd, 1.0f);
        add_1d(p + "ffn_norm.weight", n_embd, 1.0f);
        add_2d(p + "attn_q.weight", n_embd, n_embd, 0.12f);
        add_2d(p + "attn_k.weight", n_embd, kv_dim, 0.12f);
        add_2d(p + "attn_v.weight", n_embd, kv_dim, 0.12f);
        add_2d(p + "attn_output.weight", n_embd, n_embd, 0.12f);
        add_2d(p + "ffn_gate.weight", n_embd, n_ff, 0.12f);
        add_2d(p + "ffn_up.weight", n_embd, n_ff, 0.12f);
        add_2d(p + "ffn_down.weight", n_ff, n_embd, 0.12f);
    }

    const bool ok = gguf_write_to_file(ctx, path.c_str(), false);
    gguf_free(ctx);
    ggml_free(gctx);
    return ok;
}

// Copy a GGUF file while optionally removing or replacing twindragon.activation_qmax.
static bool rewrite_gguf_qmax(
        const std::string & src_path,
        const std::string & dst_path,
        bool remove_key,
        uint32_t override_val) {
    struct ggml_context * gctx = nullptr;
    struct gguf_init_params params = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &gctx,
    };
    struct gguf_context * ctx_in = gguf_init_from_file(src_path.c_str(), params);
    if (!ctx_in || !gctx) {
        if (ctx_in) gguf_free(ctx_in);
        if (gctx) ggml_free(gctx);
        return false;
    }
    struct gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, ctx_in);
    if (remove_key) {
        gguf_remove_key(ctx_out, "twindragon.activation_qmax");
    } else {
        gguf_set_val_u32(ctx_out, "twindragon.activation_qmax", override_val);
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx_in);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_in, i);
        struct ggml_tensor * t = ggml_get_tensor(gctx, name);
        if (t) {
            gguf_add_tensor(ctx_out, t);
        }
    }
    const bool ok = gguf_write_to_file(ctx_out, dst_path.c_str(), false);
    gguf_free(ctx_out);
    gguf_free(ctx_in);
    ggml_free(gctx);
    return ok;
}

static std::vector<float> eval_logits_last(const std::string & gguf_path, const std::vector<llama_token> & toks) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(gguf_path.c_str(), mparams);
    if (!model) {
        return {};
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 128;
    cparams.n_batch = 128;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        return {};
    }
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    batch.n_tokens = (int32_t) toks.size();
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == toks.size()) ? 1 : 0;
    }
    std::vector<float> out;
    if (llama_decode(ctx, batch) == 0) {
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        const float * logits = llama_get_logits_ith(ctx, (int32_t) toks.size() - 1);
        out.assign(logits, logits + n_vocab);
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

static int run_eval_logprobs(const std::string & gguf_path, const std::string & toks_csv) {
    std::vector<llama_token> toks;
    std::stringstream ss(toks_csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            toks.push_back((llama_token) std::stoi(item));
        }
    }
    if (toks.size() < 2) {
        fprintf(stderr, "need at least 2 tokens\n");
        return 1;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(gguf_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "failed to load model: %s\n", gguf_path.c_str());
        return 2;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) std::max<size_t>(256, toks.size() + 16);
    cparams.n_batch = (uint32_t) toks.size();
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        return 3;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    batch.n_tokens = (int32_t) toks.size();
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "llama_decode failed\n");
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return 4;
    }

    // Print log-probability of toks[i+1] under logits[i] for every position i = 0..n-2
    for (size_t i = 0; i + 1 < toks.size(); ++i) {
        const float * logits = llama_get_logits_ith(ctx, (int32_t) i);
        float max_l = logits[0];
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (logits[v] > max_l) {
                max_l = logits[v];
            }
        }
        double sum_exp = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            sum_exp += std::exp((double) logits[v] - (double) max_l);
        }
        const double log_z = (double) max_l + std::log(sum_exp);
        const double lp = (double) logits[toks[i + 1]] - log_z;
        printf("%.9f\n", lp);
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static int run_tokenize(const std::string & gguf_path, const std::string & text_path) {
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(gguf_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "failed to load vocab from %s\n", gguf_path.c_str());
        return 2;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ifstream in(text_path, std::ios::binary);
    if (!in) {
        fprintf(stderr, "failed to open text file: %s\n", text_path.c_str());
        llama_model_free(model);
        return 3;
    }
    // Each test case is stored as "<byte_len>\n<raw_bytes>\n" so newlines/tabs/emoji are preserved verbatim.
    std::string len_line;
    while (std::getline(in, len_line)) {
        if (len_line.empty()) {
            continue;
        }
        const size_t nbytes = (size_t) std::stoull(len_line);
        std::string text(nbytes, '\0');
        if (nbytes > 0) {
            in.read(&text[0], (std::streamsize) nbytes);
        }
        char trailing = 0;
        in.get(trailing);

        std::vector<llama_token> buf(std::max<size_t>(64, nbytes * 4 + 16));
        int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), buf.data(), (int32_t) buf.size(), false, true);
        if (n < 0) {
            buf.resize((size_t) (-n));
            n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), buf.data(), (int32_t) buf.size(), false, true);
        }
        for (int32_t i = 0; i < n; ++i) {
            if (i > 0) {
                putchar(',');
            }
            printf("%d", buf[i]);
        }
        putchar('\n');
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static bool test_activation_qmax_kernels() {
    if (ggml_td_get_activation_qmax() != 127u) {
        fprintf(stderr, "FAIL: default ggml_td_get_activation_qmax() = %u, expected 127\n", ggml_td_get_activation_qmax());
        return false;
    }

    const int64_t k = 1024;
    const int64_t nb = k / QK_TD;
    std::vector<float> x(k);
    uint32_t rng = 0xCAFEBABEu;
    for (int64_t i = 0; i < k; ++i) {
        x[i] = rand_sym(rng, 3.0f);
    }

    for (uint32_t qmax : { 63u, 127u }) {
        ggml_td_set_activation_qmax(qmax);
        if (ggml_td_get_activation_qmax() != qmax) {
            fprintf(stderr, "FAIL: ggml_td_get_activation_qmax() = %u, expected %u\n", ggml_td_get_activation_qmax(), qmax);
            return false;
        }
        std::vector<block_q8_rht64> ref_blk(nb);
        std::vector<block_q8_rht64> cpu_blk(nb);
        quantize_row_q8_rht64_ref(x.data(), ref_blk.data(), k);
        quantize_row_q8_rht64(x.data(), cpu_blk.data(), k);

        int max_abs_q = 0;
        for (int64_t ib = 0; ib < nb; ++ib) {
            for (int grp = 0; grp < 2; ++grp) {
                if (fabsf(ref_blk[ib].d[grp] - cpu_blk[ib].d[grp]) > 1e-6f) {
                    fprintf(stderr, "FAIL: qmax=%u d mismatch at ib=%lld grp=%d\n", qmax, (long long) ib, grp);
                    return false;
                }
            }
            for (int j = 0; j < QK_TD; ++j) {
                if (ref_blk[ib].qs[j] != cpu_blk[ib].qs[j] || ref_blk[ib].qt[j] != cpu_blk[ib].qt[j]) {
                    fprintf(stderr, "FAIL: qmax=%u qs/qt mismatch at ib=%lld j=%d\n", qmax, (long long) ib, j);
                    return false;
                }
                max_abs_q = std::max(max_abs_q, std::abs((int) cpu_blk[ib].qs[j]));
                max_abs_q = std::max(max_abs_q, std::abs((int) cpu_blk[ib].qt[j]));
            }
        }
        if (max_abs_q != (int) qmax) {
            fprintf(stderr, "FAIL: qmax=%u expected max |q| == %u, got %d\n", qmax, qmax, max_abs_q);
            return false;
        }
    }

    ggml_td_set_activation_qmax(127u);
    printf("  [PASS] quantize_row_q8_rht64 ref vs cpu exact match for qmax=63 and qmax=127\n");
    return true;
}

static bool test_activation_qmax_gguf_metadata() {
    const std::string base_path = "/tmp/test_td_stage2_f32.gguf";
    const std::string td127_path = "/tmp/test_td_stage2_h4_127.gguf";
    const std::string td63_path = "/tmp/test_td_stage2_h4_63.gguf";
    const std::string td_legacy_path = "/tmp/test_td_stage2_h4_legacy.gguf";
    const std::string td_bad_path = "/tmp/test_td_stage2_h4_bad.gguf";

    if (!write_tiny_f32_gguf(base_path)) {
        fprintf(stderr, "FAIL: write_tiny_f32_gguf failed\n");
        return false;
    }

    // 1. Default quantize to TD_H4 must write twindragon.activation_qmax = 127 (u32)
    {
        llama_model_quantize_params qparams = llama_model_quantize_default_params();
        qparams.ftype = LLAMA_FTYPE_MOSTLY_TD_H4;
        qparams.nthread = 1;
        if (llama_model_quantize(base_path.c_str(), td127_path.c_str(), &qparams) != 0) {
            fprintf(stderr, "FAIL: llama_model_quantize default TD_H4 failed\n");
            return false;
        }
        struct gguf_init_params gp = { true, nullptr };
        struct gguf_context * ctx = gguf_init_from_file(td127_path.c_str(), gp);
        if (!ctx) {
            fprintf(stderr, "FAIL: open %s\n", td127_path.c_str());
            return false;
        }
        const int64_t kid = gguf_find_key(ctx, "twindragon.activation_qmax");
        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_UINT32 || gguf_get_val_u32(ctx, kid) != 127u) {
            fprintf(stderr, "FAIL: default TD_H4 GGUF missing or wrong twindragon.activation_qmax\n");
            gguf_free(ctx);
            return false;
        }
        gguf_free(ctx);
    }

    // 2. Quantize with kv_override twindragon.activation_qmax = 63
    {
        llama_model_kv_override kvos[2];
        memset(kvos, 0, sizeof(kvos));
        kvos[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        snprintf(kvos[0].key, sizeof(kvos[0].key), "%s", "twindragon.activation_qmax");
        kvos[0].val_i64 = 63;
        kvos[1].key[0] = '\0';

        llama_model_quantize_params qparams = llama_model_quantize_default_params();
        qparams.ftype = LLAMA_FTYPE_MOSTLY_TD_H4;
        qparams.nthread = 1;
        qparams.kv_overrides = kvos;
        if (llama_model_quantize(base_path.c_str(), td63_path.c_str(), &qparams) != 0) {
            fprintf(stderr, "FAIL: llama_model_quantize TD_H4 qmax=63 failed\n");
            return false;
        }
        struct gguf_init_params gp = { true, nullptr };
        struct gguf_context * ctx = gguf_init_from_file(td63_path.c_str(), gp);
        const int64_t kid = ctx ? gguf_find_key(ctx, "twindragon.activation_qmax") : -1;
        if (kid < 0 || gguf_get_val_u32(ctx, kid) != 63u) {
            fprintf(stderr, "FAIL: override TD_H4 GGUF missing or wrong twindragon.activation_qmax=63\n");
            if (ctx) gguf_free(ctx);
            return false;
        }
        gguf_free(ctx);
    }

    // 3. Loading and evaluating 127 vs 63 must obey declared width and yield distinct logits
    const std::vector<llama_token> prompt = { 1, 5, 9, 13, 21 };
    const std::vector<float> logits_127 = eval_logits_last(td127_path, prompt);
    const std::vector<float> logits_63 = eval_logits_last(td63_path, prompt);
    if (logits_127.empty() || logits_63.empty() || logits_127.size() != logits_63.size()) {
        fprintf(stderr, "FAIL: eval_logits_last returned empty\n");
        return false;
    }
    float max_diff_63_127 = 0.0f;
    for (size_t i = 0; i < logits_127.size(); ++i) {
        max_diff_63_127 = std::max(max_diff_63_127, fabsf(logits_127[i] - logits_63[i]));
    }
    if (!(max_diff_63_127 > 1e-5f)) {
        fprintf(stderr, "FAIL: expected qmax=63 and qmax=127 logits to differ, got max_diff=%g\n", max_diff_63_127);
        return false;
    }

    // 4. Legacy file lacking twindragon.activation_qmax keeps backward-compatible 127 AND warns
    if (!rewrite_gguf_qmax(td127_path, td_legacy_path, true, 0)) {
        fprintf(stderr, "FAIL: rewrite_gguf_qmax legacy failed\n");
        return false;
    }
    g_warn_logs.clear();
    llama_log_set(capture_log_cb, nullptr);
    const std::vector<float> logits_legacy = eval_logits_last(td_legacy_path, prompt);
    llama_log_set(nullptr, nullptr);
    if (logits_legacy.empty()) {
        fprintf(stderr, "FAIL: legacy TD GGUF failed to load\n");
        return false;
    }
    if (!has_warning_containing("twindragon.activation_qmax")) {
        fprintf(stderr, "FAIL: legacy TD GGUF without twindragon.activation_qmax did not emit warning\n");
        return false;
    }
    float max_diff_legacy = 0.0f;
    for (size_t i = 0; i < logits_127.size(); ++i) {
        max_diff_legacy = std::max(max_diff_legacy, fabsf(logits_127[i] - logits_legacy[i]));
    }
    if (max_diff_legacy > 1e-6f) {
        fprintf(stderr, "FAIL: legacy TD GGUF did not match qmax=127 (max_diff=%g)\n", max_diff_legacy);
        return false;
    }

    // 5. Invalid twindragon.activation_qmax = 42 must be rejected
    if (!rewrite_gguf_qmax(td127_path, td_bad_path, false, 42u)) {
        fprintf(stderr, "FAIL: rewrite_gguf_qmax bad failed\n");
        return false;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * bad_model = llama_model_load_from_file(td_bad_path.c_str(), mparams);
    if (bad_model != nullptr) {
        fprintf(stderr, "FAIL: invalid twindragon.activation_qmax=42 was accepted\n");
        llama_model_free(bad_model);
        return false;
    }

    std::remove(base_path.c_str());
    std::remove(td127_path.c_str());
    std::remove(td63_path.c_str());
    std::remove(td_legacy_path.c_str());
    std::remove(td_bad_path.c_str());

    printf("  [PASS] GGUF twindragon.activation_qmax write/read/override/legacy-warn/reject (63 vs 127 max_diff=%.5f)\n",
           max_diff_63_127);
    return true;
}

int main(int argc, char ** argv) {
    if (argc >= 4 && std::string(argv[1]) == "--eval-logprobs") {
        return run_eval_logprobs(argv[2], argv[3]);
    }
    if (argc >= 4 && std::string(argv[1]) == "--tokenize") {
        return run_tokenize(argv[2], argv[3]);
    }

    llama_backend_init();
    bool ok = true;
    ok = test_activation_qmax_kernels() && ok;
    ok = test_activation_qmax_gguf_metadata() && ok;
    llama_backend_free();
    return ok ? 0 : 1;
}
