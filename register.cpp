// SPDX-License-Identifier: MIT
#define FLM_MODEL_EXTENSION_IMPLEMENTATION
#include "extension.hpp"

namespace nemotron {
namespace {
struct Registry {
    Provider nano{"nemotron-nano-xdna2", maximum_context, true};
    Provider lightning{"nemotron-lightning-xdna2", maximum_context, false};
};

int install(const flm_model_extension_registrar_v1 *host, Error log) {
    return protect(log, [&] {
        check(host && host->struct_size >= FLM_MODEL_EXTENSION_REGISTRAR_V1_FRONTEND_SIZE &&
                  host->set_extension_context && host->register_backend_provider &&
                  host->register_frontend_provider,
              "Need FastFlowLM 1.0.17 model extension ABI v1");
        check(__builtin_cpu_supports("x86-64-v4") && __builtin_cpu_supports("avx512bf16"),
              "The XDNA 2 engines require x86-64-v4 and AVX-512 BF16");
        auto object = std::make_unique<Registry>();
        check(!host->set_extension_context(host->host_context, object.get(),
                                           [](void *p) { delete static_cast<Registry *>(p); }),
              "Cannot install Nemotron context");
        auto &registry = *object.release();
        for (auto *slot : {&registry.nano, &registry.lightning}) {
            const flm_backend_traits_v1 traits{sizeof(flm_backend_traits_v1),
                                               FLM_BACKEND_TRAIT_REQUIRES_NPU_DEVICE |
                                                   FLM_BACKEND_TRAIT_FORWARDS_PAST_EOS,
                                               slot->limit,
                                               slot->limit,
                                               1,
                                               1,
                                               stops,
                                               2};
            check(!host->register_backend_provider(host->host_context, family, "flm", slot->id,
                                                   &traits, create_backend, slot),
                  "Nemotron backend registration failed");
            check(!host->register_frontend_provider(host->host_context, family, slot->id,
                                                    create_frontend, slot),
                  "Nemotron frontend registration failed");
        }
    });
}
const flm_model_extension_v1 descriptor{sizeof(flm_model_extension_v1),
                                        FLM_MODEL_EXTENSION_ABI_V1,
                                        FLM_MODEL_EXTENSION_NPU_RUNTIME_XRT,
                                        "nemotron-xdna2",
                                        "0.1.1",
                                        install};
} // namespace
} // namespace nemotron

extern "C" FLM_MODEL_EXTENSION_EXPORT const flm_model_extension_v1 *flm_model_extension_query_v1() {
    return &nemotron::descriptor;
}
