// SPDX-License-Identifier: MIT
// Test the stock C callbacks against a tokenizer directory without using XRT.
#include "extension.hpp"
#include <iostream>
#include <nlohmann/json.hpp>

namespace {
using namespace nemotron;
using Json = nlohmann::json;

flm_span_v1 span(std::string_view s) { return {s.data(), s.size()}; }

void test(bool nano, const fs::path &root) {
    Provider provider{nano ? "nemotron-nano-xdna2" : "nemotron-lightning-xdna2",
                      maximum_context, nano};
    for (size_t count : {1u, 255u, 256u, 257u, 984u, 1024u, 1025u, 4095u, 4096u,
                         4097u, 8191u, provider.limit})
        check_count(count, provider.limit - count, provider.limit);
    auto reject = [](size_t count, size_t used, size_t limit) {
        try {
            check_count(count, used, limit);
        } catch (const std::invalid_argument &) {
            return;
        }
        throw std::runtime_error("Invalid token count accepted");
    };
    reject(0, 0, provider.limit);
    reject(2, provider.limit - 1, provider.limit);
    reject(1, provider.limit + 1, provider.limit);
    reject(SIZE_MAX, 5, provider.limit);
    auto session = provider.start(root, nullptr);
    flm_frontend_create_context_v1 context{
        sizeof(context), {}, {}, nullptr, FLM_MODEL_EXTENSION_NPU_RUNTIME_XRT};
    flm_model_frontend_v1 api{};
    api.struct_size = sizeof(api);
    const flm_error_sink_v1 errors{nullptr, [](void *, const char *s, size_t n) {
                                       std::cerr << std::string_view(s, n) << '\n';
                                   }};
    check(!create_frontend(&provider, &context, &api, &errors), "Create");
    std::unique_ptr<void, decltype(api.destroy)> owner(api.object, api.destroy);
    const auto path = root.string();
    const flm_frontend_load_context_v1 load{sizeof(load),      span(path), {}, span("flm"),
                                            span(provider.id), maximum_context, 0};
    flm_frontend_traits_v1 traits{};
    traits.struct_size = sizeof(traits);
    auto oversized = load;
    oversized.context_length = maximum_context + 1;
    check(api.load(api.object, &oversized, &traits, nullptr) != FLM_MODEL_EXTENSION_STATUS_OK,
          "Oversized context accepted");
    traits.struct_size = sizeof(traits);
    check(!api.load(api.object, &load, &traits, &errors), "Load");
    check(traits.vocabulary_size == vocabulary && traits.eos_token_ids_size == 2 &&
              traits.eos_token_ids[0] == 11 && traits.eos_token_ids[1] == 2 && !traits.flags,
          "Traits");
    // All single-token byte strings in one binary stream. Lengths use
    // the same little-endian uint32 format as the x86-64 target.
    for (int id = 0; id < vocabulary; ++id) {
        flm_span_v1 value{};
        check(!api.decode_token(api.object, id, &value, &errors) && value.size > 0 &&
                  value.size <= 1048576,
              "Decode");
        uint32_t length = uint32_t(value.size);
        std::cout.write(reinterpret_cast<const char *>(&length), sizeof(length));
        std::cout.write(static_cast<const char *>(value.data), length);
    }
    flm_span_v1 value{};
    check(api.decode_token(api.object, -1, &value, nullptr) &&
              api.decode_token(api.object, vocabulary, &value, nullptr),
          "Invalid token accepted");
    flm_cancellation_v1 cancelled{nullptr, [](void *) { return 1; }};
    flm_prepared_request_v1 empty{};
    empty.struct_size = sizeof(empty);
    check(api.prepare(api.object, span("{}"), &cancelled, &empty, nullptr) ==
                  FLM_MODEL_EXTENSION_STATUS_CANCELLED &&
              !empty.release,
          "Cancellation");
    for (std::string line; std::getline(std::cin, line);) {
        auto record = Json::parse(line);
        auto input = record.at("input").dump();
        session->live = record.at("held").get<Tokens>();
        flm_prepared_request_v1 request{};
        request.struct_size = sizeof(request);
        int status = api.prepare(api.object, span(input), nullptr, &request, nullptr);
        if (status) {
            check(!request.release, "Failed request owns data");
            std::cout << "null\n";
            continue;
        }
        check(request.release && request.tokens.size && request.tokens.data, "Token view");
        std::unique_ptr<void, decltype(request.release)> release(request.release_context,
                                                                 request.release);
        if (record.contains("template")) {
            flm_chat_template_result_v1 result{};
            result.struct_size = sizeof(result);
            const auto messages = record.at("input").at("messages").dump();
            check(!api.apply_chat_template(api.object, span(messages), span("[]"), 0, &result,
                                           &errors),
                  "Apply template");
            check(view(result.text) == record.at("template").get<std::string>(),
                  "Template mismatch");
        }
        flm_i32_view_v1 encoded{};
        check(!api.encode(api.object, span("Paris"), &encoded, &errors) && encoded.size == 1 &&
                  encoded.data[0] == 42572,
              "Encode");
        std::cout
            << Json(Tokens(request.tokens.data, request.tokens.data + request.tokens.size)).dump()
            << '\n';
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 3 ||
            (std::string_view(argv[1]) != "nano" && std::string_view(argv[1]) != "lightning"))
            throw std::invalid_argument("Expected nano|lightning and a tokenizer directory");
        test(std::string_view(argv[1]) == "nano", std::filesystem::canonical(argv[2]));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
