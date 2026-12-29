// SPDX-License-Identifier: MIT
// Stock FLM owns sampling, cache reuse and the HTTP server.
#include "extension.hpp"
#include <algorithm>
#include <array>
#include <minja/chat-template.hpp>

namespace nemotron {
namespace {
extern "C" {
struct Text;
Text *nemotron_text_new(const char *, size_t);
void nemotron_text_free(Text *);
ptrdiff_t nemotron_text_encode(const Text *, const char *, size_t, int32_t *, size_t);
const char *nemotron_text_piece(const Text *, uint32_t, size_t *);
}

using Json = nlohmann::ordered_json;
bool present(const Json &object, const char *name) {
    return object.contains(name) && !object.at(name).empty();
}

class Frontend {
    Provider &provider;
    void *device;
    std::weak_ptr<History> session;
    std::unique_ptr<Text, decltype(&nemotron_text_free)> text{nullptr, nemotron_text_free};
    std::unique_ptr<minja::chat_template> format;
    std::string tokenizer;
    Tokens encoded;
    std::string rendered;

    Tokens ids(std::string_view input) const {
        check(text && input.size() <= 1048576, "Invalid Nemotron tokenizer input");
        if (input.empty())
            return {};
        Tokens result(input.size());
        const auto n = nemotron_text_encode(text.get(), input.data(), input.size(), result.data(),
                                            result.size());
        check(n >= 0 && size_t(n) <= input.size(), "Invalid Nemotron text or UTF-8");
        result.resize(size_t(n));
        return result;
    }

    std::string render(const Json &messages) const {
        check(format && messages.is_array() && !messages.empty(), "Expected text messages");
        for (const auto &message : messages) {
            const auto role = message.at("role").get<std::string>();
            check((role == "system" || role == "user" || role == "assistant") &&
                      message.at("content").is_string() && !present(message, "tool_calls") &&
                      !present(message, "images") && !present(message, "audios"),
                  "Nemotron accepts text messages only");
        }
        minja::chat_template_inputs input;
        input.messages = messages;
        input.add_generation_prompt = true;
        input.extra_context["enable_thinking"] = false;
        minja::chat_template_options options;
        options.apply_polyfills = false;
        return format->apply(input, options);
    }

    Tokens prompt(const Json &input) const {
        // tools_enabled() is false. Stock FLM rejects a forced tool_choice
        // before prepare, but still includes optional schemas in request_json.
        // Leave those out of the model input just as FLM does for constraints.
        check(input.is_object() && !present(input, "images") && !present(input, "audios") &&
                  (!present(input, "tools") || input.at("tools").is_array()) &&
                  !input.value("continue_final_message", false),
              "Nemotron supports text chat and raw text completions only");
        if (input.value("text_completion", false))
            return ids(input.at("prompt").get_ref<const std::string &>());
        if (present(input, "messages"))
            return ids(render(input.at("messages")));
        // The terminal sends only the newest turn. HTTP messages and raw
        // completions above supply a complete prompt and never inherit it.
        const auto &user = input.at("prompt").get_ref<const std::string &>();
        check(user.find_first_not_of(" \t\r\n") != user.npos, "Empty Nemotron prompt");
        const auto raw = ids(user);
        for (int id : raw)
            check(id != 1 && id != 2 && id != 10 && id != 11, "Reserved turn delimiter");
        Tokens tokens = ids(render(Json::array({{{"role", "user"}, {"content", user}}})));
        constexpr std::array system{10, 25708, 1010, 11};
        check(tokens.size() > system.size() &&
                  std::equal(system.begin(), system.end(), tokens.begin()) &&
                  tokens[tokens.size() - 2] == 12 && tokens.back() == 13,
              "Unexpected Nemotron turn template");
        auto state = session.lock();
        check(bool(state), "Missing Nemotron engine");
        std::lock_guard lock(state->guard);
        if (state->live.empty())
            return tokens;
        // API v1 cannot report a sampled token held outside the engine.
        // Never reconstruct an incomplete reply from decoded display text.
        check(state->live.back() == 11 || state->live.back() == 2,
              "Unfinished previous Nemotron answer. Use /clear before continuing");
        Tokens result = state->live;
        result.insert(result.end(), tokens.begin() + system.size(), tokens.end());
        return result;
    }

  public:
    Frontend(Provider &p, void *handle) : provider(p), device(handle) {}
    void load(const flm_frontend_load_context_v1 &ctx, flm_frontend_traits_v1 &traits) {
        const auto path = directory(ctx.model_path);
        check(view(ctx.backend) == "flm" && view(ctx.backend_provider) == provider.id &&
                  ctx.context_length && ctx.context_length <= provider.limit,
              "Mismatched Nemotron frontend");
        session = provider.attach(path, device);
        tokenizer = (path / "tokenizer.json").string();
        auto blob = read_text_file(provider.nano, path, "tokenizer.json");
        text.reset(nemotron_text_new(blob.data(), blob.size()));
        check(bool(text), "Cannot load Nemotron tokenizer");
        format = std::make_unique<minja::chat_template>(
            read_text_file(provider.nano, path, "chat_template.jinja"), "<s>", "<|im_end|>");
        static constexpr char output[] = "qwen_xml";
        traits = {sizeof(traits),
                  0,
                  vocabulary,
                  1,
                  1,
                  stops,
                  2,
                  {output, sizeof(output) - 1},
                  {tokenizer.data(), tokenizer.size()}};
    }
    void prepare(flm_span_v1 input, flm_prepared_request_v1 &out) const {
        auto prepared = std::make_unique<Tokens>(prompt(Json::parse(view(input))));
        check(!prepared->empty(), "Empty Nemotron token sequence");
        out = {};
        out.struct_size = sizeof(out);
        out.tokens = {prepared->data(), prepared->size()};
        out.release = [](void *p) { delete static_cast<Tokens *>(p); };
        out.release_context = prepared.release();
    }
    flm_i32_view_v1 encode(flm_span_v1 input) {
        encoded = ids(view(input));
        return {encoded.data(), encoded.size()};
    }
    flm_span_v1 decode(int id) const {
        size_t length = 0;
        auto piece = nemotron_text_piece(text.get(), uint32_t(id), &length);
        check(piece && length, "Invalid Nemotron token");
        return {piece, length};
    }
    void apply(flm_span_v1 messages, flm_span_v1 tools, uint32_t cont,
               flm_chat_template_result_v1 &out) {
        auto extra = view(tools);
        check(!cont && (extra.empty() || Json::parse(extra).empty()), "Text messages only");
        rendered = render(Json::parse(view(messages)));
        out = {sizeof(out), {rendered.data(), rendered.size()}, {}};
    }
};

int load(void *p, const flm_frontend_load_context_v1 *ctx, flm_frontend_traits_v1 *out, Error e) {
    return protect(e, [&] {
        check(p && ctx && ctx->struct_size >= FLM_FRONTEND_LOAD_CONTEXT_V1_MIN_SIZE && out &&
                  out->struct_size >= sizeof(*out),
              "Invalid frontend load");
        static_cast<Frontend *>(p)->load(*ctx, *out);
    });
}
int prepare(void *p, flm_span_v1 input, const flm_cancellation_v1 *cancel,
            flm_prepared_request_v1 *out, Error e) {
    if (cancel && cancel->is_cancelled && cancel->is_cancelled(cancel->context))
        return FLM_MODEL_EXTENSION_STATUS_CANCELLED;
    return protect(e, [&] {
        check(p && out && out->struct_size >= sizeof(*out), "Invalid prepared request");
        static_cast<Frontend *>(p)->prepare(input, *out);
    });
}
int encode(void *p, flm_span_v1 input, flm_i32_view_v1 *out, Error e) {
    return protect(e, [&] {
        check(p && out, "Missing token output");
        *out = static_cast<Frontend *>(p)->encode(input);
    });
}
int decode(void *p, int32_t id, flm_span_v1 *out, Error e) {
    return protect(e, [&] {
        check(p && out, "Missing text output");
        *out = static_cast<Frontend *>(p)->decode(id);
    });
}
int apply(void *p, flm_span_v1 messages, flm_span_v1 tools, uint32_t cont,
          flm_chat_template_result_v1 *out, Error e) {
    return protect(e, [&] {
        check(p && out && out->struct_size >= sizeof(*out), "Invalid chat result");
        static_cast<Frontend *>(p)->apply(messages, tools, cont, *out);
    });
}
} // namespace

int create_frontend(void *slot, const flm_frontend_create_context_v1 *ctx,
                    flm_model_frontend_v1 *out, Error e) {
    return protect(e, [&] {
        check(slot && ctx && ctx->struct_size >= FLM_FRONTEND_CREATE_CONTEXT_V1_MIN_SIZE &&
                  ctx->npu_runtime == FLM_MODEL_EXTENSION_NPU_RUNTIME_XRT && out &&
                  out->struct_size >= sizeof(*out),
              "Need FLM frontend ABI v1 for XRT");
        auto front =
            std::make_unique<Frontend>(*static_cast<Provider *>(slot), ctx->runtime_device_handle);
        *out = {sizeof(*out), front.get(), [](void *p) {delete static_cast<Frontend *>(p); },
                load,         prepare,     encode,
                decode,       apply,       nullptr,
                nullptr};
        front.release();
    });
}
} // namespace nemotron
