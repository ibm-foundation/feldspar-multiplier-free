// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// Exact-protocol `llama.cpp` CUDA eval-worker implementing the identical
// READY / EVAL_PROBE / LOGLIK / GEN / QUIT stdin-stdout protocol as
// `twindragon-runtime eval-worker` so GGUF / MXFP4_MOE competitors run through
// the exact same `twindragon_eval_driver.py` rt_v1 benchmark harness.

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

static void log_to_stderr(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level >= GGML_LOG_LEVEL_WARN) {
        std::fputs(text, stderr);
    }
}

static inline uint32_t argmax_f32(const float * row, int32_t n) {
    float mx = -std::numeric_limits<float>::infinity();
    uint32_t am = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (row[i] > mx) {
            mx = row[i];
            am = static_cast<uint32_t>(i);
        }
    }
    return am;
}

static inline std::pair<double, bool> score_one(const float * logits, int32_t vocab, uint32_t tgt) {
    float mx = -std::numeric_limits<float>::infinity();
    uint32_t am = 0;
    for (int32_t i = 0; i < vocab; ++i) {
        if (logits[i] > mx) {
            mx = logits[i];
            am = static_cast<uint32_t>(i);
        }
    }
    double se = 0.0;
    for (int32_t i = 0; i < vocab; ++i) {
        se += std::exp(static_cast<double>(logits[i] - mx));
    }
    double lp = static_cast<double>(logits[tgt] - mx) - std::log(se);
    return {lp, am == tgt};
}

struct RefEntry {
    uint32_t argmax;
    float tail;
    std::vector<std::pair<uint32_t, float>> pairs;
};

static bool read_ref_probe(const std::string & path, std::vector<RefEntry> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t ref_count = 0, ref_topk = 0;
    f.read(reinterpret_cast<char *>(&ref_count), 4);
    f.read(reinterpret_cast<char *>(&ref_topk), 4);
    if (!f) return false;
    out.clear();
    out.resize(ref_count);
    for (uint32_t i = 0; i < ref_count; ++i) {
        f.read(reinterpret_cast<char *>(&out[i].argmax), 4);
        f.read(reinterpret_cast<char *>(&out[i].tail), 4);
        out[i].pairs.resize(ref_topk);
        for (uint32_t k = 0; k < ref_topk; ++k) {
            f.read(reinterpret_cast<char *>(&out[i].pairs[k].first), 4);
            f.read(reinterpret_cast<char *>(&out[i].pairs[k].second), 4);
        }
    }
    return static_cast<bool>(f);
}

int main(int argc, char ** argv) {
    // Accepts the same CLI shape as `twindragon-runtime eval-worker <model> [--max-seq N] [--threads T] [--gpu] [--profile ...] [--kv ...]`
    std::string model_path;
    int32_t max_seq = 2048;
    int32_t threads = 8;
    int32_t n_gpu_layers = 999;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "eval-worker") {
            continue;
        } else if (a == "--max-seq" && i + 1 < argc) {
            max_seq = std::stoi(argv[++i]);
        } else if (a == "--threads" && i + 1 < argc) {
            threads = std::stoi(argv[++i]);
        } else if (a == "--profile" && i + 1 < argc) {
            ++i;
        } else if (a == "--kv" && i + 1 < argc) {
            ++i;
        } else if (a == "--gpu") {
            n_gpu_layers = 999;
        } else if (a == "--cpu") {
            n_gpu_layers = 0;
        } else if (a[0] != '-' && model_path.empty()) {
            model_path = a;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: llama-eval-worker eval-worker <model.gguf> [--max-seq 2048] [--threads 8] [--gpu]\n");
        return 2;
    }

    llama_log_set(log_to_stderr, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    auto t0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load GGUF model: %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int32_t n_vocab = llama_vocab_n_tokens(vocab);
    uint64_t n_params = llama_model_n_params(model);
    uint64_t model_bytes = llama_model_size(model);
    double body_mb = static_cast<double>(model_bytes) / (1024.0 * 1024.0);
    double body_bpw = n_params > 0 ? (static_cast<double>(model_bytes) * 8.0 / static_cast<double>(n_params)) : 0.0;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(max_seq);
    cparams.n_batch = static_cast<uint32_t>(max_seq);
    cparams.n_ubatch = 512;
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create llama_context\n");
        llama_model_free(model);
        return 1;
    }
    llama_memory_t mem = llama_get_memory(ctx);

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "llama-eval-worker: loaded %s (%.1f MB, %.3f bpw, vocab=%d, params=%llu) in %.2fs\n",
                 model_path.c_str(), body_mb, body_bpw, n_vocab, (unsigned long long)n_params, load_s);

    std::printf("READY %.4f %.2f %d\n", body_bpw, body_mb, n_vocab);
    std::fflush(stdout);

    llama_batch batch = llama_batch_init(max_seq, 0, 1);

    std::vector<uint32_t> cached_ctx;
    std::vector<float> cached_ctx_logits;

    auto decode_tokens = [&](const std::vector<uint32_t> & toks, int32_t start_pos, int32_t logit_from_idx) -> bool {
        int32_t n = static_cast<int32_t>(toks.size());
        batch.n_tokens = n;
        for (int32_t i = 0; i < n; ++i) {
            batch.token[i] = static_cast<llama_token>(toks[i]);
            batch.pos[i] = start_pos + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i >= logit_from_idx) ? 1 : 0;
        }
        return llama_decode(ctx, batch) == 0;
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "QUIT") {
            break;
        } else if (cmd == "LOGLIK") {
            size_t ctx_len = 0;
            iss >> ctx_len;
            std::vector<uint32_t> toks;
            uint32_t tid;
            while (iss >> tid) toks.push_back(tid);
            if (ctx_len == 0 || ctx_len >= toks.size()) {
                std::printf("ERR invalid ctx_len\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<uint32_t> ctx_toks(toks.begin(), toks.begin() + ctx_len);
            std::vector<uint32_t> cont_toks(toks.begin() + ctx_len, toks.end());

            if (cached_ctx != ctx_toks) {
                llama_memory_clear(mem, true);
                if (!decode_tokens(ctx_toks, 0, static_cast<int32_t>(ctx_len) - 1)) {
                    std::printf("ERR decode ctx failed\n");
                    std::fflush(stdout);
                    cached_ctx.clear();
                    continue;
                }
                const float * lg = llama_get_logits_ith(ctx, static_cast<int32_t>(ctx_len) - 1);
                cached_ctx_logits.assign(lg, lg + n_vocab);
                cached_ctx = ctx_toks;
            } else {
                // Remove any prior continuation tokens beyond ctx_len
                llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(ctx_len), -1);
            }

            auto [tot_lp, all_g] = score_one(cached_ctx_logits.data(), n_vocab, cont_toks[0]);
            if (cont_toks.size() > 1) {
                std::vector<uint32_t> step_toks(cont_toks.begin(), cont_toks.end() - 1);
                if (!decode_tokens(step_toks, static_cast<int32_t>(ctx_len), 0)) {
                    std::printf("ERR decode cont failed\n");
                    std::fflush(stdout);
                    cached_ctx.clear();
                    continue;
                }
                for (size_t idx = 1; idx < cont_toks.size(); ++idx) {
                    const float * lg = llama_get_logits_ith(ctx, static_cast<int32_t>(idx) - 1);
                    auto [lpi, gi] = score_one(lg, n_vocab, cont_toks[idx]);
                    tot_lp += lpi;
                    all_g = all_g && gi;
                }
            }
            std::printf("OK %.8f %d\n", tot_lp, all_g ? 1 : 0);
            std::fflush(stdout);
        } else if (cmd == "GEN") {
            size_t max_toks = 0, eos_n = 0;
            iss >> max_toks >> eos_n;
            std::vector<uint32_t> eos_ids(eos_n);
            for (size_t i = 0; i < eos_n; ++i) iss >> eos_ids[i];
            std::string sep;
            iss >> sep;
            if (sep != "--") {
                std::printf("ERR expected --\n");
                std::fflush(stdout);
                continue;
            }
            std::vector<uint32_t> prompt_ids;
            uint32_t tid;
            while (iss >> tid) prompt_ids.push_back(tid);
            if (prompt_ids.empty()) {
                std::printf("ERR empty prompt\n");
                std::fflush(stdout);
                continue;
            }

            cached_ctx.clear();
            llama_memory_clear(mem, true);

            auto t_pf0 = std::chrono::steady_clock::now();
            if (!decode_tokens(prompt_ids, 0, static_cast<int32_t>(prompt_ids.size()) - 1)) {
                std::printf("ERR prefill failed\n");
                std::fflush(stdout);
                continue;
            }
            double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

            const float * lg = llama_get_logits_ith(ctx, static_cast<int32_t>(prompt_ids.size()) - 1);
            uint32_t next_tok = argmax_f32(lg, n_vocab);

            std::vector<uint32_t> gen_ids;
            gen_ids.reserve(max_toks);
            double dec_ms = 0.0;
            int32_t pos = static_cast<int32_t>(prompt_ids.size());

            for (size_t step = 0; step < max_toks; ++step) {
                if (std::find(eos_ids.begin(), eos_ids.end(), next_tok) != eos_ids.end() || pos >= max_seq) {
                    break;
                }
                gen_ids.push_back(next_tok);
                auto t_d0 = std::chrono::steady_clock::now();
                batch.n_tokens = 1;
                batch.token[0] = static_cast<llama_token>(next_tok);
                batch.pos[0] = pos;
                batch.n_seq_id[0] = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0] = 1;
                if (llama_decode(ctx, batch) != 0) {
                    break;
                }
                dec_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_d0).count();
                next_tok = argmax_f32(llama_get_logits_ith(ctx, 0), n_vocab);
                pos += 1;
            }

            std::printf("OK %.2f %.2f", pf_ms, dec_ms);
            for (uint32_t g : gen_ids) std::printf(" %u", g);
            std::printf("\n");
            std::fflush(stdout);
        } else if (cmd == "EVAL_PROBE") {
            std::string ref_path, kl_out_path;
            size_t score_start = 0;
            iss >> ref_path >> kl_out_path >> score_start;
            std::vector<uint32_t> toks;
            uint32_t tid;
            while (iss >> tid) toks.push_back(tid);

            std::vector<RefEntry> ref_entries;
            if (!read_ref_probe(ref_path, ref_entries)) {
                std::printf("ERR failed reading ref probe %s\n", ref_path.c_str());
                std::fflush(stdout);
                continue;
            }

            cached_ctx.clear();
            llama_memory_clear(mem, true);

            size_t n = toks.size();
            if (score_start >= n - 1) {
                std::printf("OK 0.0 0 0.0 0.0 0.0\n");
                std::fflush(stdout);
                continue;
            }

            std::vector<uint32_t> inp(toks.begin(), toks.end() - 1);
            if (!decode_tokens(inp, 0, static_cast<int32_t>(score_start))) {
                std::printf("ERR eval_probe decode failed\n");
                std::fflush(stdout);
                continue;
            }

            double nll = 0.0;
            std::vector<float> kl_vals;
            kl_vals.reserve(ref_entries.size());
            size_t top1_ok = 0, top5_ok = 0;
            size_t idx_ref = 0;

            for (size_t pos = score_start; pos < n - 1; ++pos) {
                const float * row = llama_get_logits_ith(ctx, static_cast<int32_t>(pos));
                uint32_t target = toks[pos + 1];

                float max_l = -std::numeric_limits<float>::infinity();
                uint32_t argmax = 0;
                for (int32_t vid = 0; vid < n_vocab; ++vid) {
                    if (row[vid] > max_l) {
                        max_l = row[vid];
                        argmax = static_cast<uint32_t>(vid);
                    }
                }
                double sum_exp = 0.0;
                for (int32_t vid = 0; vid < n_vocab; ++vid) {
                    sum_exp += std::exp(static_cast<double>(row[vid] - max_l));
                }
                double lse = static_cast<double>(max_l) + std::log(sum_exp);
                nll -= static_cast<double>(row[target]) - lse;

                const RefEntry & re = ref_entries[idx_ref++];
                if (argmax == re.argmax) top1_ok += 1;
                for (size_t k = 0; k < std::min<size_t>(5, re.pairs.size()); ++k) {
                    if (re.pairs[k].first == argmax) {
                        top5_ok += 1;
                        break;
                    }
                }
                double kl = 0.0;
                double q_top_sum = 0.0;
                for (const auto & pr : re.pairs) {
                    double lp_q = static_cast<double>(row[pr.first]) - lse;
                    double q_p = std::exp(lp_q);
                    q_top_sum += q_p;
                    double p = static_cast<double>(pr.second);
                    if (p > 1e-12) {
                        kl += p * (std::log(p) - lp_q);
                    }
                }
                double q_tail = std::max(1.0 - q_top_sum, 1e-12);
                double pt = std::max(static_cast<double>(re.tail), 1e-12);
                kl += pt * (std::log(pt) - std::log(q_tail));
                kl_vals.push_back(static_cast<float>(std::max(kl, 0.0)));
            }

            if (kl_out_path != "-") {
                std::ofstream kf(kl_out_path, std::ios::binary);
                kf.write(reinterpret_cast<const char *>(kl_vals.data()),
                         static_cast<std::streamsize>(kl_vals.size() * sizeof(float)));
            }
            size_t cnt = std::max<size_t>(kl_vals.size(), 1);
            double kl_sum = 0.0;
            for (float v : kl_vals) kl_sum += static_cast<double>(v);
            double kl_mean = kl_sum / static_cast<double>(cnt);
            double t1 = static_cast<double>(top1_ok) / static_cast<double>(cnt);
            double t5 = static_cast<double>(top5_ok) / static_cast<double>(cnt);

            std::printf("OK %.8f %zu %.8f %.6f %.6f\n", nll, cnt, kl_mean, t1, t5);
            std::fflush(stdout);
        } else {
            std::printf("ERR unknown command %s\n", cmd.c_str());
            std::fflush(stdout);
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
