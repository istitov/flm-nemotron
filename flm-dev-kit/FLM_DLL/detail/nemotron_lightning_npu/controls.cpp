// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Build the XRT programs with AIEBU before FLM starts. The installed ELF
// writer prints its UID to stdout on every call, including at the first
// decode following a batched prompt. Generate one image per fixed shape.
#include "gemv.hpp"
#include "pair_input.hpp"
#include "streams.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>

namespace {
void literal(std::ostream &o, const void *payload, size_t size) {
    auto p = static_cast<const unsigned char *>(payload);
    constexpr const char *hex = "0123456789abcdef";
    for (size_t i = 0; i < size; ++i) {
        if (i % 64 == 0)
            o << "\n    \"";
        o << "\\x" << hex[p[i] >> 4] << hex[p[i] & 15];
        if (i % 64 == 63 || i + 1 == size)
            o << "\"";
    }
}
template <class F> void emit(std::ostream &out, F generate) {
    npu_sequence seq(npu_device::device_npu2, false);
    generate(&seq);
    auto [data, words] = seq.dump();
    if (!data || !words || words > 1024 * 1024)
        throw std::runtime_error("invalid control stream");
    size_t bytes = words * sizeof(uint32_t);
    std::vector<char> copy(bytes);
    std::memcpy(copy.data(), data, bytes);
    void *result = nullptr;
    auto length =
        aiebu_assembler_get_elf(aiebu_assembler_buffer_type_blob_instr_transaction, copy.data(),
                                bytes, nullptr, 0, &result, nullptr, 0, "", "", nullptr, 0);
    std::unique_ptr<void, decltype(&std::free)> image(result, &std::free);
    if (!image || length < 16 || length > 8 * 1024 * 1024 || std::memcmp(result, "\177ELF", 4) != 0)
        throw std::runtime_error("failed to build XRT control image");
    out << "if (words == " << words << " && std::memcmp(data, ";
    literal(out, data, bytes);
    out << ", " << bytes << ")==0) {\n  static constexpr char elf[] = ";
    literal(out, result, length);
    out << ";\n  static_assert(sizeof(elf)==" << (size_t(length) + 1)
        << ");\n  return {elf, elf+sizeof(elf)-1};\n}\n";
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 2)
        throw std::invalid_argument("specify an output include file");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(argv[1]);
    using namespace nano;
    emit(out, [](auto *seq) { gemv::generate_q41(seq, 1024, 2816); });
    emit(out, [](auto *seq) { gemv::generate_q41(seq, 2048, 2816); });
    emit(out, [](auto *seq) { gemv::generate_q41(seq, 3072, 2048); });
    emit(out, [](auto *seq) { gemv::generate_q41(seq, 3072, 3840); });
    emit(out, [](auto *seq) { gemv::generate_q41(seq, 3072, 4096); });
    emit(out, [](auto *seq) { gemv::generate_q41(seq, 4096, 2816); });
    emit(out, [](auto *seq) { gemv::generate_q41(seq, 11264, 2816); });
    emit(out, [](auto *seq) { gemv::generate_q41(seq, 16384, 2816); });
    emit(out, [](auto *seq) { flm::nemotron::lt::lightning_stream(seq, true); });
    emit(out, [](auto *seq) { flm::nemotron::lt::lightning_stream(seq, false); });
    for (auto shape : flm::nemotron::pair_input::shapes)
        emit(out, [shape](auto *seq) { flm::nemotron::pair_input::program(seq, shape); });
    size_t count = 10 + flm::nemotron::pair_input::shapes.size();
    out.close();
    std::cout << "Assembled " << count << " XRT control programs offline\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
