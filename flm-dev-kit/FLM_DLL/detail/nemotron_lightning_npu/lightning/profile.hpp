// SPDX-License-Identifier: MIT
// Optional process-local accounting. The model executes one sequence at a time.
#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <sys/resource.h>
#include <utility>

namespace flm::nemotron::lt {
struct Profile {
    enum Stage : unsigned {
        read, wait_pair, pack_dense, transfer, expert_npu, dense_npu,
        expert_cpu, dense_cpu, scan, router, head, count
    };
    static constexpr std::array<const char *, count> names{
        "read", "wait_pair", "pack_dense", "transfer", "expert_npu", "dense_npu",
        "expert_cpu", "dense_cpu", "scan", "router", "head"
    };
    using Clock = std::chrono::steady_clock;
    struct Sample {
        uint64_t ns = 0, calls = 0;
        long faults = 0;
    };
    struct Stamp {
        Clock::time_point time;
        long faults;
        static Stamp now() {
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            return {Clock::now(), usage.ru_majflt};
        }
    };
    bool enabled = [] {
        auto *s = std::getenv("FLM_LIGHTNING_PROFILE");
        return s && std::string_view(s) == "1";
    }();
    std::array<Sample, count> stages{};
    uint64_t expert_rows = 0, dense_rows = 0, groups = 0;
    Stamp start{};
    void begin() {
        if (!enabled) return;
        stages = {};
        expert_rows = dense_rows = groups = 0;
        start = Stamp::now();
    }
    struct Scope {
        Sample *sample;
        Stamp before;
        Scope(Profile &p, Stage s)
            : sample(p.enabled ? &p.stages[s] : nullptr), before(sample ? Stamp::now() : Stamp{}) {}
        ~Scope() {
            if (!sample) return;
            const auto after = Stamp::now();
            sample->ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                            after.time - before.time).count();
            sample->faults += after.faults - before.faults;
            ++sample->calls;
        }
    };
    template <class F> decltype(auto) time(Stage s, F &&fn) {
        Scope timer(*this, s);
        return std::forward<F>(fn)();
    }
    void report(int position, size_t n) const {
        if (!enabled) return;
        auto last = Stamp::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           last.time - start.time).count();
        std::fprintf(stderr,
            "LightningProfile start=%d n=%zu elapsed_ns=%llu faults=%ld "
            "expert_rows=%llu dense_rows=%llu groups=%llu",
            position, n, (unsigned long long)elapsed, last.faults - start.faults,
            (unsigned long long)expert_rows, (unsigned long long)dense_rows,
            (unsigned long long)groups);
        for (size_t i = 0; i < count; ++i) {
            const auto &s = stages[i];
            std::fprintf(stderr, " %s_ns=%llu %s_calls=%llu %s_faults=%ld",
                         names[i], (unsigned long long)s.ns,
                         names[i], (unsigned long long)s.calls, names[i], s.faults);
        }
        std::fputc('\n', stderr);
    }
};
} // namespace flm::nemotron::lt
