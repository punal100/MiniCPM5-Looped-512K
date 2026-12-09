// Standalone OpenAI + Anthropic compatible HTTP server for tc-mb/llama.cpp-omni
// Wires server_context + server_routes + server_http_context with full LES/LCO/DSpark support.

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "server-context.h"
#include "server-http.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <functional>

static std::function<void(int)> g_shutdown_handler;
static std::atomic_flag g_is_terminating = ATOMIC_FLAG_INIT;

static void signal_handler(int sig) {
    if (g_is_terminating.test_and_set()) {
        fprintf(stderr, "Received second signal, exiting immediately.\n");
        std::_Exit(1);
    }
    if (g_shutdown_handler) {
        g_shutdown_handler(sig);
    }
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    if (params.n_parallel < 0) {
        params.n_parallel = 1;
    }

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    LOG_INF("system info: n_threads = %d, n_threads_batch = %d, total_threads = %d\n",
            params.cpuparams.n_threads, params.cpuparams_batch.n_threads,
            (int) std::thread::hardware_concurrency());

    server_context ctx_server;
    server_http_context ctx_http;

    if (!ctx_http.init(params)) {
        LOG_ERR("failed to initialize HTTP server\n");
        return 1;
    }

    server_routes routes(params, ctx_server);
    routes.init_routes();

    ctx_http.get ("/health",              routes.get_health);
    ctx_http.get ("/v1/health",           routes.get_health);
    ctx_http.get ("/metrics",             routes.get_metrics);
    ctx_http.get ("/props",               routes.get_props);
    ctx_http.post("/props",               routes.post_props);
    ctx_http.get ("/slots",               routes.get_slots);
    ctx_http.post("/slots/:id_slot",      routes.post_slots);
    ctx_http.get ("/models",              routes.get_models);
    ctx_http.get ("/v1/models",           routes.get_models);
    ctx_http.post("/completion",          routes.post_completions);
    ctx_http.post("/completions",         routes.post_completions);
    ctx_http.post("/v1/completions",      routes.post_completions_oai);
    ctx_http.post("/chat/completions",    routes.post_chat_completions);
    ctx_http.post("/v1/chat/completions", routes.post_chat_completions);
    ctx_http.post("/v1/responses",        routes.post_responses_oai);
    ctx_http.post("/v1/messages",         routes.post_anthropic_messages);
    ctx_http.post("/v1/messages/count_tokens", routes.post_anthropic_count_tokens);
    ctx_http.post("/apply-template",      routes.post_apply_template);
    ctx_http.post("/tokenize",            routes.post_tokenize);
    ctx_http.post("/detokenize",          routes.post_detokenize);
    ctx_http.post("/infill",              routes.post_infill);
    ctx_http.post("/embeddings",          routes.post_embeddings);
    ctx_http.post("/v1/embeddings",       routes.post_embeddings_oai);
    ctx_http.get ("/lora-adapters",       routes.get_lora_adapters);
    ctx_http.post("/lora-adapters",       routes.post_lora_adapters);

    g_shutdown_handler = [&](int) {
        ctx_server.terminate();
    };
    std::signal(SIGINT,  signal_handler);
    std::signal(SIGTERM, signal_handler);

    if (!ctx_http.start()) {
        LOG_ERR("failed to start HTTP server on %s:%d\n", params.hostname.c_str(), params.port);
        return 1;
    }

    LOG_INF("loading model: %s\n", params.model.path.c_str());
    if (!ctx_server.load_model(params)) {
        LOG_ERR("failed to load model\n");
        ctx_http.stop();
        return 1;
    }

    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);
    LOG_INF("llama-server (omni) ready on %s\n", ctx_http.listening_address.c_str());

    ctx_server.start_loop();
    ctx_http.stop();
    if (ctx_http.thread.joinable()) {
        ctx_http.thread.join();
    }
    llama_backend_free();
    return 0;
}
