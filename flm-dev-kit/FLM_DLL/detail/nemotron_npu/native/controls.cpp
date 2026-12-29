// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Build the XRT programs with AIEBU before FLM starts. The installed ELF
// writer prints its UID to stdout on every call, including at the first
// decode following a batched prompt. Generate one image per fixed shape.
#include "head.hpp"
#include "rows.hpp"
#ifdef NANO_SHARED
#include "shared.hpp"
#include <set>
#endif
#ifdef NANO_PREVIEW
#include "prefill.hpp"
#endif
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
    constexpr std::array<std::pair<int, int>, 7> shapes = {
        {{P, D}, {D, I}, {F, D}, {D, F}, {Q, D}, {KV, D}, {D, Q}}};
    emit(out, [](auto *s) { head::generate_seq(s, V, head::Output::Pad); });
    for (auto [m, k] : shapes) {
        emit(out, [=](auto *s) {
            gemv::generate_q41(s, (m + 1023) / 1024 * 1024, (k + 255) / 256 * 256);
        });
#ifdef NANO_PREVIEW
        emit(out, [=](auto *s) {
            gen_dequant_mm(s, mm::Batch, mm::padded(m), mm::padded(k), 0, 0, flm_q41);
        });
#endif
    }
    size_t count = Preview ? 15 : 8;
    for (auto [m,k] : shapes) {
        const int rows = tail::npu_rows(m, 3);
        if (rows == m)
            continue;
        emit(out, [=](auto *s) {
            gemv::generate_q41(s, rows, (k + 255) / 256 * 256);
        });
        ++count;
    }
#ifdef NANO_SHARED
    std::set<shared::Shape> variants;
    for (int width : {1, 8})
        variants.insert(shared::shape(0, Jobs, width));
    for (int op : {1, 2, 3, 4, 5, 6, 8})
        for (int slots : {32, 128})
            variants.insert(shared::shape(op, slots, 0));
    variants.insert(shared::shape(9, 64, 0));
    for (auto q : variants)
        emit(out, [=](auto *s) { shared::program(s, q); });
    count += variants.size();
    emit(out, shared::keep::program);
    ++count;
#endif
    out.close();
    std::cout << "Assembled " << count << " XRT control programs offline\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
