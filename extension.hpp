// SPDX-License-Identifier: MIT
#pragma once
#include <AutoModel/model_extension.h>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nemotron {
namespace fs = std::filesystem;
using Error = const flm_error_sink_v1 *;
using Tokens = std::vector<std::int32_t>;
// The stock 1.0.17 benchmark loads at least 8K for every chat model,
// even when its only requested stage has 1K tokens. The catalog keeps
// the normal default at 4K. Both engines have dynamically sized state.
inline constexpr unsigned maximum_context = 8192;
inline constexpr int vocabulary = 131072;
inline constexpr std::int32_t stops[] = {11, 2};
inline constexpr char family[] = "nemotron-h";

inline void check(bool valid, const char *why) {
    if (!valid)
        throw std::invalid_argument(why);
}

// In FLM 1.0.17 a max_prefill_len below 512 sends the entire prompt
// in one call. The engines perform their own internal tiling.
inline void check_count(size_t count, size_t used, size_t limit) {
    check(count && used <= limit && count <= limit - used, "Nemotron context limit");
}

template <class F> int protect(Error log, F fn) noexcept {
    try {
        fn();
        return FLM_MODEL_EXTENSION_STATUS_OK;
    } catch (const std::exception &e) {
        if (log && log->set_error)
            log->set_error(log->context, e.what(), std::strlen(e.what()));
    } catch (...) {
        constexpr char message[] = "Unknown Nemotron model extension failure";
        if (log && log->set_error)
            log->set_error(log->context, message, sizeof(message) - 1);
    }
    return FLM_MODEL_EXTENSION_STATUS_ERROR;
}

inline std::string_view view(flm_span_v1 input) {
    check(input.size <= 1048576 && (!input.size || input.data), "Invalid string span");
    return input.size ? std::string_view(static_cast<const char *>(input.data), input.size)
                      : std::string_view();
}
inline fs::path directory(flm_span_v1 input) {
    auto text = view(input);
    check(!text.empty() && text.find('\0') == text.npos, "Invalid Nemotron directory");
    return fs::canonical(fs::path(text));
}

// FLM constructs the backend before calling frontend.load. Only the engine
// knows which sampled tokens actually entered the recurrence. Transfer a
// weak reference to its token ledger exactly once, never a global history.
struct History {
    const fs::path model;
    void *const device;
    std::mutex guard;
    Tokens live, saved;
    bool bound = false;
    History(fs::path root, void *handle, unsigned limit) : model(std::move(root)), device(handle) {
        live.reserve(limit);
        saved.reserve(limit);
    }
};

struct Provider {
    const char *id;
    const unsigned limit;
    const bool nano;
    std::mutex guard;
    std::weak_ptr<History> session;
    Provider(const char *id, unsigned limit, bool nano) : id(id), limit(limit), nano(nano) {}
    std::shared_ptr<History> start(const fs::path &root, void *handle) {
        std::lock_guard lock(guard);
        check(session.expired(), "One active instance per Nemotron model");
        auto fresh = std::make_shared<History>(root, handle, limit);
        session = fresh;
        return fresh;
    }
    std::weak_ptr<History> attach(const fs::path &root, void *handle) {
        std::lock_guard lock(guard);
        auto current = session.lock();
        check(current && !current->bound && current->model == root && current->device == handle,
              "Nemotron frontend and backend must refer to the same instance");
        current->bound = true;
        return current;
    }
};

std::string read_text_file(bool nano, const fs::path &root, std::string_view name);
void verify_inputs(bool nano, const fs::path &model, const fs::path &programs);
int create_frontend(void *, const flm_frontend_create_context_v1 *, flm_model_frontend_v1 *, Error);
int create_backend(void *, const flm_backend_create_context_v1 *, flm_backend_instance_v1 *, Error);
} // namespace nemotron
