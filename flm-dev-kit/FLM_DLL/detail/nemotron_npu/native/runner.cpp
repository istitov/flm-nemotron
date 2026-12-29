// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
#include "nemotron.hpp"
#include "engines.hpp"
#include "blocks.hpp"
#include "head.hpp"
#include "rows.hpp"
#ifdef NANO_SHARED
#include "shared.hpp"
#endif
#ifdef NANO_PREVIEW
#include "prefill.hpp"
#endif
#include "ranking.hpp"

namespace nano {
namespace {
buffer<bf16> to_buffer(const float *x, int n) {
    buffer<bf16> result(n);
    for (int i = 0; i < n; ++i)
        result[i] = bf16(x[i]);
    return result;
}
} // namespace

struct Nemo::Impl {
    uint32_t limit = 0;
    flm_rt::device *borrowed = nullptr;
    bytes embeddings;
    Vec final_norm, logits;
    std::unique_ptr<gemv::Device> array;
#ifdef NANO_SHARED
    std::unique_ptr<shared::Array> packets;
#endif
#ifdef NANO_PREVIEW
    std::unique_ptr<mm::Device> batched;
    int threshold = 257;
#endif
    bool rank = false;
    bool decode_only = false, rounded = false;
    std::array<Block, pattern.size()> blocks;
    std::unique_ptr<Xdna> scan;
    std::unique_ptr<Aux> aux;
    fs::path head_path;
    std::unique_ptr<head::Output> npu_head;
    Cache live;
    std::unique_ptr<Cache> saved;
    Trace trace;
    bool ready = false;
    void load(Q4NX &file) {
        check(!ready && array && !decode_only && !rounded, "Nano requires a new NPU model");
        Reader r(file);
        check(r.packed, "expected Q4NX");
#ifdef NANO_PREVIEW
        if (batched)
            r.threshold = threshold;
#endif
        r.round_input = rounded;
        r.decode_only = decode_only;
        const int partition = flm::nemotron::split_projections() ? 3 : 0;
        r.attach = [this, partition](Linear &map, buffer<u8> &w) {
            auto a = std::make_shared<tail::Split>(*array, w, map.rows, map.cols, partition);
            map.dot = [a](const float *input, float *output) { a->run(input, output); };
#ifdef NANO_PREVIEW
            if (batched) {
                buffer<u8> *shared = nullptr;
#ifdef NANO_ONE_LAYOUT
                shared = &a->dev.w;
#endif
                auto p =
                    std::make_shared<mm::Projection>(*batched, w, map.rows, map.cols, shared);
                // XRT buffer copies are shallow. Keep the owner in both closures.
                map.batch = [a, p](int n, const float *input, float *output) {
                    p->run(n, input, output);
                };
            }
#endif
        };
        embeddings = r.read(r.packed ? "model.embed_tokens.weight" : "backbone.embeddings.weight",
                            "BF16", {V, D});
        for (size_t i = 0; i < blocks.size(); ++i)
            blocks[i].load(r, i);
        final_norm = r.plain(r.stem + "norm_f.weight", {D});
        check(!head_path.empty(), "missing Nano head program");
        {
            check(r.packed, "Q8 head requires the community Q4NX checkpoint");
            buffer<u8> q;
            check(file.load_weights(q, "lm_head.weight") == "I8", "Q8 head dtype");
            npu_head = std::make_unique<head::Output>(head_path, q, final_norm, borrowed);
        }
        ready = true;
    }
    void emit(int layer, const Vec &x) {
        if (!trace)
            return;
        auto &state = live.layers.at(layer);
        trace(layer, "hidden", x);
        if (pattern[layer] == 'M') {
            state.materialize(scan.get());
            trace(layer, "conv", state.conv);
            trace(layer, "ssm", state.ssm);
        } else if (pattern[layer] == '*') {
            trace(layer, "keys", state.keys);
            trace(layer, "values", state.values);
        }
    }
    buffer<bf16> evaluate(const std::vector<int> &ids) {
        check(ready, "weights required");
        check(!ids.empty() && ids.size() <= limit - live.seen, "context limit or empty input");
        for (int id : ids)
            check(id >= 0 && id < V, "token outside vocabulary");
        try {
            Vec last(D);
            for (size_t start = 0; start < ids.size(); start += 256) {
                size_t n = std::min<size_t>(256, ids.size() - start);
                Vec x(n * D);
                for (size_t t = 0; t < n; ++t) {
                    const auto *row = embeddings.data() + size_t(ids[start + t]) * D * 2;
                    for (int i = 0; i < D; ++i)
                        x[t * D + i] = bf(row + 2 * i);
                }
                Vec prepared;
                for (size_t i = 0; i < blocks.size(); ++i) {
#ifdef NANO_TIMING
                    timing::layer = int(i);
#endif
                    const Vec *next = n == 1 && aux && aux->packets && i + 1 < blocks.size()
                                          ? &blocks[i + 1].norm
                                          : nullptr;
                    nano::apply(scan.get(), i, blocks[i], live, x, aux.get(), &prepared, next);
                    emit(i, x);
#ifdef NANO_TIMING
                    timing::layer = -1;
#endif
                }
                std::copy(x.end() - D, x.end(), last.begin());
                live.seen += int(n);
            }
            logits =
                npu_head->execute(last);
            finite(logits);
            auto result = to_buffer(logits.data(), V);
            if (rank)
                preserve_max(logits, result);
            return result;
        } catch (...) {
            // A partially updated recurrence must never be reused as a prefix.
            live = Cache{};
            saved.reset();
            logits.clear();
            throw;
        }
    }
    buffer<bf16> kv(int layer, int idx, bool values) const {
        check(layer >= 0 && size_t(layer) < pattern.size() && pattern[layer] == '*',
              "not an attention layer");
        check(idx >= 0 && idx < live.seen, "invalid attention cache row");
        const auto &state = live.layers[layer];
        auto &arr = values ? state.values : state.keys;
        return to_buffer(arr.data() + size_t(idx) * KV, KV);
    }
};
Nemo::Nemo(uint32_t capacity, const fs::path &scan, const fs::path &head, const fs::path &gemv_path,
           bool decode_only, bool rounded, bool compensate, const fs::path &aux,
           flm_rt::device *borrowed)
    : p(std::make_unique<Impl>()) {
    p->borrowed = borrowed;
    update_max_length(capacity);
    if (!gemv_path.empty()) {
        p->array = std::make_unique<gemv::Device>(gemv_path, borrowed);
        p->array->compensate = compensate;
    }
#ifdef NANO_SHARED
    if (p->array && (scan == gemv_path || aux == gemv_path)) {
        check(gemv_path.filename() == "shared.xclbin" && Preview,
              "combined transactions require the matching image");
        p->packets = std::make_unique<shared::Array>(*p->array);
#ifdef NANO_RESIDENT
        p->packets->keep = true;
#endif
    }
#endif
    check(aux.empty(), "This package has no standalone auxiliary kernel");
    p->head_path = head;
    p->decode_only = decode_only;
    p->rounded = rounded;
    check(scan.empty(), "This package uses CPU recurrence");
}
Nemo::~Nemo() = default;
void Nemo::enable_mm(const fs::path &asset, int threshold) {
#ifdef NANO_PREVIEW
    check(p->array && !p->array->compensate && !p->decode_only && !p->rounded && !p->ready &&
              !p->batched && threshold >= 2 && threshold <= mm::Batch,
          "bad prefill policy");
    p->batched = std::make_unique<mm::Device>(asset, p->borrowed);
    p->threshold = threshold;
#else
    throw std::runtime_error("batching requires a preview build");
#endif
}
void Nemo::rank_output(bool enabled) {
    check(Preview && !p->ready && !p->head_path.empty(), "missing FP32 head");
    p->rank = enabled;
}
void Nemo::load_weights(Q4NX &file) { p->load(file); }
buffer<bf16> Nemo::forward(int token) { return p->evaluate({token}); }
buffer<bf16> Nemo::prefill(std::vector<int> &tokens, void *payload) {
    check(!payload, "text only");
    return p->evaluate(tokens);
}
void Nemo::update_max_length(uint32_t n) {
    check(n > 0 && n <= 8192 && n >= uint32_t(p->live.seen) &&
              (!p->saved || n >= uint32_t(p->saved->seen)),
          "invalid context capacity");
    p->limit = n;
}
void Nemo::clear_context() {
    p->live = Cache{};
    p->saved.reset();
    p->logits.clear();
}
void Nemo::set_context_length(int n) {
    if (n == 0)
        clear_context();
    else if (n != p->live.seen) {
        check(p->saved && n == p->saved->seen, "recurrent state requires saved prefix");
        restore();
    }
}
buffer<bf16> Nemo::get_k_cache(int i, int idx) { return p->kv(i, idx, false); }
buffer<bf16> Nemo::get_v_cache(int i, int idx) { return p->kv(i, idx, true); }
int Nemo::get_current_context_length() { return p->live.seen; }
int Nemo::checkpoint() {
    for (auto &layer : p->live.layers)
        layer.materialize(p->scan.get());
    p->saved = std::make_unique<Cache>(p->live);
    return p->live.seen;
}
int Nemo::restore() {
    if (!p->saved)
        return -1;
    p->live = *p->saved;
    p->logits.clear();
    return p->live.seen;
}
void Nemo::set_trace(Trace trace) { p->trace = std::move(trace); }
const Vec &Nemo::raw_logits() const { return p->logits; }
Counters Nemo::counters() const {
    Counters totals{};
    if (p->scan) {
        auto &d = *p->scan;
        totals = {d.calls, d.input_bytes, d.output_bytes, d.device_seconds};
    }
    if (p->npu_head) {
        auto &h = *p->npu_head;
        totals.head_calls = h.calls;
        totals.head_seconds = h.elapsed;
        totals.input_bytes += h.calls * h.x.size() * sizeof(bf16);
        totals.output_bytes += h.calls * h.y.size() * sizeof(head::Output::Score);
    }
    if (p->array) {
        auto &a = *p->array;
        totals.projection_calls = a.calls;
        totals.projection_seconds = a.elapsed;
        totals.input_bytes += a.input_bytes;
        totals.output_bytes += a.output_bytes;
        totals.weight_bytes = a.weight_bytes;
    }
#ifdef NANO_PREVIEW
    if (p->batched) {
        auto &m = *p->batched;
        totals.mm_calls = m.calls;
        totals.mm_seconds = m.elapsed;
        totals.input_bytes += m.input_bytes;
        totals.output_bytes += m.output_bytes;
        totals.weight_bytes += m.weight_bytes;
    }
#endif
    if (p->aux) {
        auto &a = *p->aux;
        totals.vector_calls = a.calls;
        totals.attention_calls = a.attention_calls;
        totals.vector_seconds = a.device_seconds;
        totals.input_bytes += a.input_bytes;
        totals.output_bytes += a.output_bytes;
        if (a.stream) {
            totals.stream_calls = a.stream->calls;
            totals.vector_calls += a.stream->calls;
            totals.vector_seconds += a.stream->device_seconds;
            totals.input_bytes += a.stream->input_bytes;
            totals.output_bytes += a.stream->output_bytes;
        }
    }
    return totals;
}
} // namespace nano
