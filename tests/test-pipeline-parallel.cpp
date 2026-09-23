// Regression test for LLAMA_PIPELINE_PARALLEL_DISABLE, the switch of this fork that turns off pipeline parallelism.
//
// A tiny llama model is written to a file and split by layer over every GPU. Without the variable the context must
// enable pipeline parallelism (if it does not, upstream changed when it is enabled and the switch may be dead code);
// with LLAMA_PIPELINE_PARALLEL_DISABLE=1 it must not. Both contexts decode several ubatches and must give the same
// logits. Needs two GPUs; with fewer it reports a skip and passes.

#include "llama.h"
#include "llama-cpp.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "common.h"

#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const uint32_t N_TOKENS = 100; // more than one ubatch of 32
static const size_t   SEED     = 1234;

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata ^ std::hash<std::string>{}(tensor->name);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, 0.05f);

    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    std::vector<float> tmp(ggml_nelements(tensor));
    for (auto & x : tmp) {
        x = dis(gen);
    }
    ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
}

static bool write_model(const std::string & path) {
    gguf_context_ptr gguf_ctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf_ctx.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   uint32_t(128));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               uint32_t(256));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             uint32_t(128));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  uint32_t(4));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          uint32_t(256));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         uint32_t(64));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t no_devs[] = { nullptr };
    mp.devices = no_devs;

    size_t seed = SEED;
    llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), set_tensor_data, &seed, mp));
    if (!model) {
        fprintf(stderr, "failed to create the test model\n");
        return false;
    }
    llama_model_save_to_file(model.get(), path.c_str());
    return true;
}

static bool g_pp_enabled  = false;
static bool g_pp_disabled = false;

// decode N_TOKENS tokens in a new context and return their logits; empty on failure
static std::vector<float> run(llama_model * model) {
    g_pp_enabled  = false;
    g_pp_disabled = false;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = 256;
    cp.n_batch    = 256;
    cp.n_ubatch   = 32;
    cp.no_perf    = true;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        return {};
    }

    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::mt19937 gen(SEED);
    llama_batch batch = llama_batch_init(N_TOKENS, 0, 1);
    for (uint32_t i = 0; i < N_TOKENS; ++i) {
        common_batch_add(batch, gen() % n_vocab, i, {0}, true);
    }
    const int rc = llama_decode(ctx.get(), batch);
    llama_batch_free(batch);
    if (rc != 0) {
        fprintf(stderr, "decode failed: %d\n", rc);
        return {};
    }

    std::vector<float> logits;
    for (uint32_t i = 0; i < N_TOKENS; ++i) {
        const float * l = llama_get_logits_ith(ctx.get(), i);
        logits.insert(logits.end(), l, l + n_vocab);
    }
    return logits;
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    const std::string path = dir + "/test-pipeline-parallel.gguf";

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (strstr(text, "pipeline parallelism enabled")) {
            g_pp_enabled = true;
        }
        if (strstr(text, "disabled by LLAMA_PIPELINE_PARALLEL_DISABLE")) {
            g_pp_disabled = true;
        }
        if (level >= GGML_LOG_LEVEL_WARN) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();

    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            devs.push_back(dev);
        }
    }
    if (devs.size() < 2) {
        printf("SKIP: pipeline parallelism needs two GPUs, found %zu\n", devs.size());
        return 0;
    }
    devs.push_back(nullptr);

    if (!write_model(path)) {
        return 1;
    }

    llama_model_params mp = llama_model_default_params();
    mp.devices      = devs.data();
    mp.n_gpu_layers = 99;
    mp.split_mode   = LLAMA_SPLIT_MODE_LAYER;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mp));
    remove(path.c_str());
    if (!model) {
        fprintf(stderr, "FAIL: could not load the test model\n");
        return 1;
    }

    unsetenv("LLAMA_PIPELINE_PARALLEL_DISABLE");
    const std::vector<float> ref = run(model.get());
    if (ref.empty()) {
        fprintf(stderr, "FAIL: decode with pipeline parallelism\n");
        return 1;
    }
    if (!g_pp_enabled) {
        fprintf(stderr, "FAIL: pipeline parallelism was not enabled without the variable; "
                        "upstream changed when it is enabled, check that LLAMA_PIPELINE_PARALLEL_DISABLE still applies\n");
        return 1;
    }

    setenv("LLAMA_PIPELINE_PARALLEL_DISABLE", "1", 1);
    const std::vector<float> off = run(model.get());
    unsetenv("LLAMA_PIPELINE_PARALLEL_DISABLE");
    if (off.empty()) {
        fprintf(stderr, "FAIL: decode without pipeline parallelism\n");
        return 1;
    }
    if (g_pp_enabled || !g_pp_disabled) {
        fprintf(stderr, "FAIL: LLAMA_PIPELINE_PARALLEL_DISABLE=1 did not disable pipeline parallelism\n");
        return 1;
    }

    double err = 0.0, sum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        err += (ref[i] - off[i]) * (ref[i] - off[i]);
        sum += ref[i] * ref[i];
    }
    const double nmse = err / sum;
    if (off.size() != ref.size() || !(nmse < 1e-6)) {
        fprintf(stderr, "FAIL: logits differ with and without pipeline parallelism, NMSE %g\n", nmse);
        return 1;
    }

    printf("OK: pipeline parallelism on by default, off with LLAMA_PIPELINE_PARALLEL_DISABLE=1, logits NMSE %g\n", nmse);
    llama_backend_free();
    return 0;
}
