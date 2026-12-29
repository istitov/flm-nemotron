// SPDX-License-Identifier: MIT
// Native FLM engine for Nemotron 3.5 Lightning 30B-A3B base.
#include "lightning/blocks.hpp"
#include "ranking.hpp"
#include <cstdio>
#include <cstdlib>

namespace flm::nemotron {
namespace lt {
enum class Placement { xdna, hybrid, cpu_experts };
Placement placement() {
    const char *env = std::getenv("FLM_LIGHTNING_PLACEMENT");
    std::string_view mode = env ? env : "xdna";
    if (mode == "xdna")
        return Placement::xdna;
    if (mode == "hybrid")
        return Placement::hybrid;
    if (mode == "cpu-experts")
        return Placement::cpu_experts;
    throw std::invalid_argument("FLM_LIGHTNING_PLACEMENT must be xdna, hybrid or cpu-experts");
}

class Engine final : public causal_lm {
    uint32_t limit_;
    const Placement mode_ = placement();
    const bool trace_ = std::getenv("FLM_NEMOTRON_TRACE") != nullptr;
    Checkpoint weights_;
    Projections ops_;
    Graph graph_;
    Context live_;
    std::unique_ptr<Context> saved_;

    buffer<bf16> evaluate(std::span<const int> ids) {
        require(!ids.empty() && ids.size() <= limit_ - live_.seen, "Lightning context exhausted");
        for (auto id : ids)
            require(id >= 0 && id < vocab, "Token outside Lightning vocabulary");
        weights_.unchanged();
        // A failed read or kernel must never leave half a prefix in the
        // live recurrence. Commit after the final logits have been checked.
        weights_.profile.begin();
        Context candidate = live_;
        Vec raw;
        for (size_t first = 0; first < ids.size(); first += expert_window) {
            auto n = std::min(expert_window, ids.size() - first);
            raw = graph_.run(candidate, ids.subspan(first, n), first + n == ids.size());
        }
        weights_.unchanged();
        require(raw.size() == vocab && candidate.seen == live_.seen + int(ids.size()),
                "Lightning graph position drift");
        buffer<bf16> result(vocab);
        for (int i = 0; i < vocab; ++i)
            result[i] = bf16(raw[i]);
        nano::preserve_max(raw, result);
        if (trace_) {
            static_assert(sizeof(int) == 4 && sizeof(bf16) == 2);
            std::fprintf(stderr,
                         "Lightning start=%d n=%zu top=%td input=%s fp32=%s bf16=%s\n",
                         live_.seen, ids.size(), std::max_element(raw.begin(), raw.end()) - raw.begin(),
                         digest(ids.data(), ids.size_bytes()).c_str(),
                         digest(raw.data(), vocab * sizeof(float)).c_str(),
                         digest(result.data(), vocab * sizeof(bf16)).c_str());
        }
        weights_.profile.report(live_.seen, ids.size());
        live_ = std::move(candidate);
        return result;
    }

    buffer<bf16> kv(int layer, int index, bool value) const {
        require(layer >= 0 && size_t(layer) < layers.size() && layers[layer] == 'A' &&
                index >= 0 && index < live_.seen, "Invalid Lightning KV row");
        const auto &s = live_.layer[layer];
        auto &data = value ? s.values : s.keys;
        buffer<bf16> out(256);
        for (int j = 0; j < 256; ++j)
            out[j] = bf16(data.at(index * 256 + j));
        return out;
    }

  public:
    explicit Engine(const Options &o)
        : limit_(o.context), weights_(o.model), ops_(weights_, o, mode_ == Placement::xdna),
          graph_(weights_, ops_, o, mode_ != Placement::cpu_experts) {
        std::fprintf(stderr, "Lightning routing and scan on %s, routed experts on %s, "
                             "dense projections and vocabulary on XDNA 2\n",
                             mode_ == Placement::cpu_experts ? "CPU" : "XDNA 2",
                             mode_ == Placement::xdna ? "XDNA 2" : "CPU");
    }
    ~Engine() override {
        if (trace_)
            std::fprintf(stderr,
                "Lightning projections=%llu head_rows=%llu expert_rows=%llu host_rows=%llu "
                "scans=%llu gates=%llu resident=%zu reads=%llu hits=%llu misses=%llu\n",
                (unsigned long long)ops_.calls(), (unsigned long long)ops_.head_rows,
                (unsigned long long)ops_.expert_rows, (unsigned long long)ops_.host_rows,
                (unsigned long long)graph_.scans(), (unsigned long long)graph_.gates(),
                ops_.resident(), (unsigned long long)weights_.bytes_read,
                (unsigned long long)weights_.hits, (unsigned long long)weights_.misses);
    }
    buffer<bf16> forward(int token) override { return evaluate({&token, 1}); }
    buffer<bf16> prefill(std::vector<int> &ids, void *payload = nullptr) override {
        require(!payload, "Lightning accepts text only");
        return evaluate(ids);
    }
    void load_weights(Q4NX &) override {
        throw std::logic_error("Lightning loads its Q4NX during construction");
    }
    void update_max_length(uint32_t n) override {
        require(n > 0 && n <= lightning_limit && n >= uint32_t(live_.seen) &&
                (!saved_ || n >= uint32_t(saved_->seen)), "Invalid Lightning context capacity");
        limit_ = n;
    }
    void clear_context() override {
        live_ = Context{};
        saved_.reset();
    }
    void set_context_length(int n) override {
        if (!n)
            clear_context();
        else if (n != live_.seen) {
            require(saved_ && n == saved_->seen, "Lightning recurrence requires a saved prefix");
            restore();
        }
    }
    int get_current_context_length() override { return live_.seen; }
    int checkpoint() override {
        saved_ = std::make_unique<Context>(live_);
        return live_.seen;
    }
    int restore() override {
        if (!saved_)
            return -1;
        auto copy = *saved_;
        live_ = std::move(copy);
        return live_.seen;
    }
    buffer<bf16> get_k_cache(int layer, int index) override { return kv(layer, index, false); }
    buffer<bf16> get_v_cache(int layer, int index) override { return kv(layer, index, true); }
};
} // namespace lt

std::unique_ptr<causal_lm> open_lightning(const Options &o) {
    if (!o.context || o.context > lightning_limit)
        throw std::invalid_argument("Lightning requires 1..8192 context tokens");
    return std::make_unique<lt::Engine>(o);
}
} // namespace flm::nemotron
