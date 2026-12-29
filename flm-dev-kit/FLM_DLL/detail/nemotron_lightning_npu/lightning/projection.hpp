// SPDX-License-Identifier: MIT
// XDNA 2 Q4_1 projections. Keep one fixed BO per always-used matrix
// and one reusable pair per routed shape, irrespective of context length.
#pragma once
#include "checkpoint.hpp"
#include "gemv.hpp"
#ifdef FLM_LIGHTNING_PAIR
#include "pair_input.hpp"
#include <fstream>
#endif
#include <openssl/sha.h>

extern "C" int lightning_pack(const uint16_t *, int, int, uint8_t *, size_t);
extern "C" int lightning_expand(const uint8_t *, size_t, int, int, float *);
extern "C" int cpu_project(const uint8_t *, size_t, int, int, int, const float *, float *);

namespace flm::nemotron::lt {
inline std::string digest(const void *p, size_t n) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> sum{};
    require(SHA256(static_cast<const unsigned char *>(p), n, sum.data()), "SHA-256 failed");
    std::string hex;
    for (auto v : sum) {
        hex += "0123456789abcdef"[v >> 4];
        hex += "0123456789abcdef"[v & 15];
    }
    return hex;
}

#ifdef FLM_LIGHTNING_PAIR
// S2MM expects an exact number of result planes. Reject older programs
// before opening the device, including the two-row Lightning image.
inline std::filesystem::path paired_image(const Options &o) {
    constexpr std::string_view pin =
#include "pair_image.inc"
        ;
    static_assert(pin.size() == 64);
    auto path = o.assets / "shared.xclbin";
    const auto size = std::filesystem::file_size(path);
    require(size > 0 && size <= (4U << 20), "Invalid Lightning batched program extent");
    std::ifstream input(path, std::ios::binary);
    std::vector<char> image(size);
    require(input.read(image.data(), size) && input.peek() == std::char_traits<char>::eof() &&
                digest(image.data(), size) == pin, "Wrong Lightning batched program");
    return path;
}
#endif

// Factor 1024 rows at a time as in head_lt.py. Round only the input to
// each fit. Keep the error from the previous terms in FP32.
template <typename Store>
void fit_head(Checkpoint &weights, Store store) {
    constexpr int batch = 1024;
    constexpr int parts = 3;
    std::vector<uint16_t> bf(batch * width);
    Vec residual(bf.size()), expanded(bf.size());
    std::array<Bytes, parts> packed;
    for (auto &p : packed)
        p.resize(packed_bytes(tile, width));
    nlohmann::ordered_json manifest = {
        {"format", "lightning-head-residual-v1"},
        {"revision", "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"},
        {"bf16_sha256", "6f343b02a89e4228d587f86a7b606eceb42707d0d04f2f9b2970bdcd62233dc8"},
        {"rows", vocab}, {"cols", width}, {"tile", tile}, {"parts", parts},
        {"sha256", nlohmann::ordered_json::array()}};
    for (int base = 0; base < vocab; base += tile) {
        for (int j = 0; j < tile; j += batch) {
            weights.rows("lm_head.weight", base + j, batch, bf.data());
            std::transform(bf.begin(), bf.end(), residual.begin(), widen);
            for (int term = 0; term < parts; ++term) {
                size_t block = packed_bytes(batch, width);
                auto *out = packed[term].data() + (j / batch) * block;
                require(lightning_pack(bf.data(), batch, width, out, block) == 0,
                        "Lightning vocabulary packing failed");
                if (term + 1 == parts)
                    break;
                require(lightning_expand(out, block, batch, width, expanded.data()) == 0,
                        "Lightning vocabulary expansion failed");
                for (size_t i = 0; i < bf.size(); ++i) {
                    residual[i] -= expanded[i];
                    bf[i] = narrow(residual[i]);
                }
            }
        }
        for (int term = 0; term < parts; ++term) {
            auto &raw = packed[term];
            manifest["sha256"].push_back(digest(raw.data(), raw.size()));
            store(base / tile, term, raw);
        }
    }
    const auto text = manifest.dump(2) + "\n";
    require(digest(text.data(), text.size()) ==
            "92e453f088acf3f6b9ac0c42e13260ef5522d3ca4e7a2e5daa9a93660769425b",
            "Wrong three-term Lightning vocabulary projection");
}

class Projections {
    using Slot = std::unique_ptr<nano::gemv::Projection>;
    Checkpoint &weights_;
    const bool npu_experts_;
    nano::gemv::Device array_;
    std::map<std::string, Slot> fixed_;
#ifdef FLM_LIGHTNING_PAIR
    // Destroy the command bindings before their fixed weights and device.
    std::map<const pair_input::Shape *, std::unique_ptr<pair_input::Plan>> batches_;
#endif
    std::map<std::pair<int, int>, Slot> routed_;
    std::array<std::array<Slot, 3>, vocab / tile> head_;
    size_t resident_ = 0;
    void upload(Slot &slot, std::span<uint8_t> raw, int m, int k, bool keep) {
        Profile::Scope timer(weights_.profile, Profile::transfer);
        require(raw.size() == packed_bytes(m, k), "Wrong Lightning Q4_1 extent");
        buffer<u8> packed(raw.data(), raw.size());
        if (!slot) {
            const size_t padded = packed_bytes((m + 1023) / 1024 * 1024, k);
            require(!keep || resident_ + padded <= (1728UL << 20), "Lightning BO limit");
            slot = std::make_unique<nano::gemv::Projection>(array_, packed, m, k);
            require(slot->w.size() == padded, "Wrong padded Lightning extent");
            if (keep)
                resident_ += padded;
        } else {
            require(!keep && slot->rows == m && slot->cols == k, "Cannot change fixed matrix");
            nano::gemv::reorder_q41(slot->w.data(), packed, slot->plan.k, 4);
            slot->w.sync_to_device();
        }
    }

  public:
    uint64_t host_rows = 0, expert_rows = 0, head_rows = 0;
    explicit Projections(Checkpoint &weights, const Options &o, bool npu_experts)
        : weights_(weights), npu_experts_(npu_experts),
#ifdef FLM_LIGHTNING_PAIR
          array_(paired_image(o), &o.device) {
#else
          array_(o.assets / "shared.xclbin", &o.device) {
#endif
        fit_head(weights_, [&](int i, int term, Bytes &packed) {
            upload(head_[i][term], packed, tile, width, true);
        });
    }
    uint64_t calls() const { return array_.calls; }
    size_t resident() const { return resident_; }

    bool cpu_experts() const { return !npu_experts_; }

    void prepare_fixed(const std::string &key, int m, int k) {
        auto &slot = fixed_[key];
        if (!slot) {
            auto raw = weights_.matrix(key, m, k);
            upload(slot, raw, m, k, true);
        }
    }

    Vec project(const std::string &key, View x, int m, int k, std::span<uint8_t> expert = {}) {
        const bool routed = !expert.empty();
        const auto n = x.size() / k;
        require(n > 0 && n <= 256 && x.size() == n * k, "Invalid Lightning batch");
        finite(x);
        Vec out(n * m);
        if (routed)
            expert_rows += n;
        auto &profile = weights_.profile;
        if (profile.enabled) {
            (routed ? profile.expert_rows : profile.dense_rows) += n;
            if (routed) ++profile.groups;
        }
        if (routed && !npu_experts_) {
            Profile::Scope timer(profile, Profile::expert_cpu);
            Vec input(x.size());
            std::transform(x.begin(), x.end(), input.begin(), rounded);
            require(!cpu_project(expert.data(), expert.size(), m, k, int(n), input.data(), out.data()),
                    "Lightning CPU expert projection failed");
            host_rows += n;
        } else {
            auto &slot = routed ? routed_[{m, k}] : fixed_[key];
            if (routed)
                upload(slot, expert, m, k, false);
            else if (!slot)
                prepare_fixed(key, m, k);
            Profile::Scope timer(profile, routed ? Profile::expert_npu : Profile::dense_npu);
            require(slot->rows == m && slot->cols == k, "Invalid fixed matrix shape");
            size_t i = 0;
#ifdef FLM_LIGHTNING_PAIR
            if (!routed && n >= 2) {
                if (auto *shape = pair_input::select(m, k)) {
                    auto &plan = batches_[shape];
                    if (!plan)
                        plan = std::make_unique<pair_input::Plan>(array_, *shape);
                    while (i + 1 < n) {
                        size_t count = std::min<size_t>(shape->batch, n - i);
                        plan->run(*slot, x.data() + k * i, out.data() + m * i, count);
                        i += count;
                    }
                }
            }
#endif
            for (; i < n; ++i)
                slot->run(x.data() + k * i, out.data() + m * i);
        }
        finite(out);
        return out;
    }

    Vec scores(View x) {
        Profile::Scope timer(weights_.profile, Profile::head);
        require(x.size() == width, "Lightning head input size");
        Vec hi(width), lo(width), a(tile), b(tile), y(vocab);
        for (int i = 0; i < width; ++i) {
            hi[i] = rounded(x[i]);
            lo[i] = x[i] - hi[i];
        }
        for (int t = 0; t < vocab / tile; ++t)
            for (auto &slot : head_[t]) {
                slot->run(hi.data(), a.data());
                slot->run(lo.data(), b.data());
                head_rows += 2;
                for (int j = 0; j < tile; ++j)
                    y[t * tile + j] += a[j] + b[j];
            }
        finite(y);
        return y;
    }
};
} // namespace flm::nemotron::lt
