// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Optional, host-side per-call trace for the synchronous batch-one probe.
// Record to memory only. Flush after the case, outside every measurement.
#pragma once
#include <chrono>
#include <cstdint>
#ifdef NANO_TIMING
#include <array>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
#endif

namespace nano::timing {
using Timer = std::chrono::steady_clock;
#ifdef NANO_TIMING
struct Event {
    const char *name;
    int step, layer, rows, cols;
    std::array<int64_t, 8> t{};
};
inline thread_local std::vector<Event> events;
inline thread_local int step = -1, layer = -1;
inline int64_t ns(Timer::time_point stamp) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(stamp.time_since_epoch()).count();
}
struct Span {
    Event e;
    Span(Timer::time_point start, const char *kind, int m = 0, int k = 0)
        : e{kind, step, layer, m, k} {
        e.t[0] = ns(start);
    }
    void at(int i) { e.t[i] = ns(Timer::now()); }
    void skip(int i) { e.t[i] = e.t[i - 1]; }
    void finish() {
        at(7);
        if (events.size() == 2000000)
            throw std::runtime_error("profile trace limit");
        events.push_back(e);
    }
};
inline void begin_case() {
    events.clear();
    events.reserve(65536);
    layer = step = -1;
}
inline void save(const std::filesystem::path &path) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out << "step\tlayer\tkind\trows\tcols\tbegin\tpack\tto\tcreate\tsubmit\twait\tfrom\tfinish\n";
    for (auto &e : events) {
        out << e.step << '\t' << e.layer << '\t' << e.name << '\t' << e.rows << '\t' << e.cols;
        for (auto v : e.t)
            out << '\t' << v;
        out << '\n';
    }
    out.close();
}
#else
struct Span {
    Span(Timer::time_point, const char *, int = 0, int = 0) {}
    void at(int) {}
    void skip(int) {}
    void finish() {}
};
#endif
} // namespace nano::timing
