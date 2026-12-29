// SPDX-License-Identifier: MIT
// Adapt our -r4 engines to stock FLM's versioned C extension ABI.
#include "extension.hpp"
#include "engines.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <span>

namespace nemotron {
namespace {
static_assert(maximum_context == flm::nemotron::nano_limit);
static_assert(maximum_context == flm::nemotron::lightning_limit);

class Backend {
    bool nano;
    uint32_t limit;
    std::shared_ptr<History> history;
    std::unique_ptr<flm_rt::device> device;
    std::unique_ptr<causal_lm> model;
    buffer<bf16> scores;

    int position() const {
        auto n = model->get_current_context_length();
        check(n >= 0 && size_t(n) == history->live.size(), "Nemotron context drift");
        return n;
    }

  public:
    Backend(Provider &provider, const flm_backend_create_context_v1 &ctx)
        : nano(provider.nano), limit(ctx.context_length) {
        const auto root = directory(ctx.model_path);
        const auto programs = directory(ctx.asset_root) / (nano ? "nano" : "lightning");
        check(ctx.context_length > 0 && ctx.context_length <= provider.limit,
              "Invalid Nemotron context length");
        history = provider.start(root, ctx.runtime_device_handle);
        verify_inputs(nano, root, programs);
        // Keep this wrapper alive until the engine is gone. XRT borrows
        // the host's C handle. Never call xclClose or open another device.
        device = std::make_unique<flm_rt::device>(
            reinterpret_cast<xclDeviceHandle>(ctx.runtime_device_handle));
        flm::nemotron::Options options{*device, root, programs, ctx.context_length};
        model = nano ? flm::nemotron::open_nano(options) : flm::nemotron::open_lightning(options);
        check(model && position() == 0, "Invalid Nemotron engine");
        std::fprintf(stderr, "FLM extension Nemotron %s, XDNA 2, context %u\n",
                     nano ? "3 Nano 4B" : "3.5 Lightning 30B-A3B", ctx.context_length);
    }
    ~Backend() {
        if (nano && std::getenv("FLM_NEMOTRON_TRACE"))
            flm::nemotron::report_nano(*model);
    }
    flm_bf16_view_v1 predict(const int32_t *tokens, size_t count, bool decode) {
        std::lock_guard lock(history->guard);
        check_count(count, history->live.size(), limit);
        check(tokens && (!decode || count == 1), "Invalid Nemotron text input");
        std::span<const int32_t> ids(tokens, count);
        check(
            std::all_of(ids.begin(), ids.end(), [](int id) { return id >= 0 && id < vocabulary; }),
            "Invalid Nemotron text tokens");
        if (decode)
            scores = model->forward(ids.front());
        else {
            std::vector<int> input(ids.begin(), ids.end());
            scores = model->prefill(input);
        }
        history->live.insert(history->live.end(), ids.begin(), ids.end());
        position();
        static_assert(sizeof(bf16) == sizeof(uint16_t));
        check(scores.data() && scores.size() == vocabulary, "Invalid Nemotron logits");
        return {reinterpret_cast<const uint16_t *>(scores.data()), scores.size()};
    }
    void set(int n) {
        std::lock_guard lock(history->guard);
        check(n >= 0, "Negative context length");
        const int before = position();
        model->set_context_length(n);
        if (!n) {
            history->live.clear();
            history->saved.clear();
        } else if (before != n)
            history->live = history->saved;
        check(position() == n, "Nemotron position change failed");
    }
    void resize(uint32_t n) {
        std::lock_guard lock(history->guard);
        model->update_max_length(n);
        limit = n;
    }
    int length() {
        std::lock_guard lock(history->guard);
        return position();
    }
    int checkpoint() {
        std::lock_guard lock(history->guard);
        int n = model->checkpoint();
        check(n == position(), "Incomplete Nemotron checkpoint");
        history->saved = history->live;
        return n;
    }
    int restore() {
        std::lock_guard lock(history->guard);
        int n = model->restore();
        if (n >= 0) {
            history->live = history->saved;
            check(n == position(), "Incomplete Nemotron restore");
        }
        return n;
    }
};

Backend &engine(void *p) {
    check(p != nullptr, "No Nemotron instance");
    return *static_cast<Backend *>(p);
}

template <auto method> int position(void *p, int32_t *n, Error log) {
    return protect(log, [&] {
        check(n, "Missing Nemotron position");
        *n = (engine(p).*method)();
    });
}

const flm_causal_lm_v1 operations{
    sizeof(flm_causal_lm_v1),
    [](void *p, int32_t token, flm_bf16_view_v1 *out, Error log) {
        return protect(log, [&] {
            check(out, "Missing Nemotron logits");
            *out = engine(p).predict(&token, 1, true);
        });
    },
    [](void *p, const int32_t *tokens, size_t count, const flm_prefill_payload_v1 *payload,
       flm_bf16_view_v1 *out, Error log) {
        return protect(log, [&] {
            check(out && !payload, "Expected Nemotron text tokens");
            *out = engine(p).predict(tokens, count, false);
        });
    },
    [](void *p, int32_t length, Error log) { return protect(log, [&] { engine(p).set(length); }); },
    [](void *p, uint32_t length, Error log) {
        return protect(log, [&] { engine(p).resize(length); });
    },
    [](void *p, Error log) { return protect(log, [&] { engine(p).set(0); }); },
    position<&Backend::length>};
const flm_backend_state_v1 snapshots{sizeof(flm_backend_state_v1), position<&Backend::checkpoint>,
                                     position<&Backend::restore>};
} // namespace

int create_backend(void *slot, const flm_backend_create_context_v1 *ctx,
                   flm_backend_instance_v1 *out, Error log) {
    return protect(log, [&] {
        check(slot && ctx && ctx->struct_size >= FLM_BACKEND_CREATE_CONTEXT_V1_MIN_SIZE &&
                  ctx->npu_runtime == FLM_MODEL_EXTENSION_NPU_RUNTIME_XRT &&
                  ctx->runtime_device_handle && out &&
                  out->struct_size >= FLM_BACKEND_INSTANCE_V1_QUERY_CAPABILITY_SIZE,
              "Need FastFlowLM 1.0.17 XRT backend ABI v1");
        auto &provider = *static_cast<Provider *>(slot);
        auto model = std::make_unique<Backend>(provider, *ctx);
        *out = {sizeof(*out),
                model.get(),
                [](void *p) { delete static_cast<Backend *>(p); },
                &operations,
                {provider.id, std::strlen(provider.id)},
                [](void *, uint32_t id, uint32_t abi) -> const void * {
                    return id == FLM_BACKEND_CAPABILITY_STATE && abi == FLM_BACKEND_STATE_ABI_V1
                               ? &snapshots
                               : nullptr;
                }};
        model.release();
    });
}
} // namespace nemotron
