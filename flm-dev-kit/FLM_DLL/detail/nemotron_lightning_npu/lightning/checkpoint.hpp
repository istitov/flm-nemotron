// SPDX-License-Identifier: MIT
// Use FLM's Q4NX tensor index. Read just the requested rows and experts.
// The host verifies the entire fixed checkpoint before constructing this class.
#pragma once
#include "engines.hpp"
#include "profile.hpp"
#include <algorithm>
#include <array>
#include <functional>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <fcntl.h>
#include <list>
#include <memory>
#include <sys/mman.h>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>
#include <map>
#include <numeric>
#include <span>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <unordered_map>
#include <unistd.h>

namespace flm::nemotron::lt {
using Vec = std::vector<float>;
using Bytes = std::vector<uint8_t>;
using View = std::span<const float>;
constexpr size_t expert_window = 1024;
constexpr int width = 2688, vocab = 131072, tile = 16384, inner = 4096, experts = 128, top = 6;
constexpr std::string_view layers = "M-M-MA-M-M-MA-M-M-MA-M-M-MA-M-M-MA-M-M-M-MA-M-M-M-M-";
static_assert(layers.size() == 52 && sizeof(float) == 4 && std::endian::native == std::endian::little);
inline void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
inline size_t packed_bytes(int rows, int cols) {
    require(rows >= 32 && rows <= tile && rows % 32 == 0 &&
            cols >= 32 && cols <= inner && cols % 32 == 0, "Invalid Lightning projection");
    return size_t(rows / 32) * ((cols + 255) / 256) * 5120;
}
inline uint16_t narrow(float x) {
    const auto bits = std::bit_cast<uint32_t>(x);
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
inline float widen(uint16_t x) {
    return std::bit_cast<float>(uint32_t(x) << 16);
}
inline float rounded(float x) { return widen(narrow(x)); }
inline void finite(View values) {
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("Nonfinite Lightning activation");
}
inline std::string stem(size_t i) { return "backbone.layers." + std::to_string(i) + "."; }

class Checkpoint : private Q4NX {
    struct File {
        int fd;
        ~File() { if (fd >= 0) ::close(fd); }
    } file_, direct_{-1};
    struct stat identity_{};
    std::unordered_map<std::string, const tensor_metadata *> records_;
    std::map<std::string, Vec> small_;
    // Each cache entry owns both projections. Preserve the six-pair
    // budget unless the operator explicitly opts into a larger pool.
    static constexpr size_t max_pairs = 48;
    static size_t pairs_per_layer() {
        const char *env = std::getenv("FLM_LIGHTNING_CACHE_PAIRS");
        if (!env)
            return top;
        const std::string_view s = env;
        const auto end = s.data() + s.size();
        size_t count = 0;
        auto [p, ec] = std::from_chars(s.data(), end, count);
        if (ec != std::errc{} || p != end || count < top || count > max_pairs)
            throw std::invalid_argument("FLM_LIGHTNING_CACHE_PAIRS must be an integer from 6 to 48");
        return count;
    }
    const size_t pair_limit_ = pairs_per_layer();
    // Expert transfers are always the same length for this checkpoint.
    // On Linux the optional direct reader needs an aligned destination.
    // Anonymous shared mappings also allow the host to fork during I/O.
    static constexpr size_t alignment = 4096;
    static constexpr size_t round_up(size_t n) {
        return (n + alignment - 1) / alignment * alignment;
    }
    size_t pair_capacity(size_t n) const {
        return direct_.fd < 0 ? n : round_up(n + alignment - 1);
    }
    struct PairBytes {
        struct Release {
            size_t bytes;
            void operator()(uint8_t *p) const noexcept { ::munmap(p, bytes); }
        };
        std::unique_ptr<uint8_t, Release> mapping{nullptr, Release{0}};
        Bytes buffered;
        std::span<uint8_t> view;
        void reserve(size_t capacity, size_t count) {
            if (capacity == count) {
                buffered.resize(count);
                view = buffered;
                return;
            }
            if (!mapping) {
                auto p = ::mmap(nullptr, capacity, PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_ANONYMOUS, -1, 0);
                if (p == MAP_FAILED)
                    throw std::system_error(errno, std::generic_category(), "Lightning expert allocation");
                mapping.get_deleter().bytes = capacity;
                mapping.reset(static_cast<uint8_t *>(p));
            }
            require(mapping.get_deleter().bytes == capacity, "Lightning expert capacity changed");
            view = {mapping.get(), count};
        }
    };
    struct Pair { int id; PairBytes data; };
    struct Request { int id; size_t down, up; };
    static constexpr size_t routed_layers = std::count(lt::layers.begin(), lt::layers.end(), '-');
    std::map<std::string, std::list<Pair>> pools_;
    PairBytes spare_;
    void open_experts(const std::filesystem::path &root) {
        const auto *mode = std::getenv("FLM_LIGHTNING_EXPERT_IO");
        if (!mode || std::string_view(mode) == "buffered")
            return;
        if (std::string_view(mode) != "direct")
            throw std::invalid_argument("FLM_LIGHTNING_EXPERT_IO must be buffered or direct");
#if defined(__linux__) && defined(O_DIRECT)
        direct_.fd = ::open((root / "model.q4nx").c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        struct stat st{};
        if (direct_.fd < 0 || fstat(direct_.fd, &st))
            throw std::system_error(errno, std::generic_category(), "Cannot open Lightning direct reader");
        require(S_ISREG(st.st_mode) && st.st_dev == identity_.st_dev && st.st_ino == identity_.st_ino,
                "Lightning direct reader opened another file");
#else
        (void)root;
        throw std::runtime_error("Lightning direct reads require Linux O_DIRECT");
#endif
    }
    void read_pair(PairBytes &raw, Request r, size_t down, size_t up) const {
        const size_t count = down + up;
        raw.reserve(pair_capacity(count), count);
        // Keep the four disjoint pairs on the checked two-range path.
        if (r.down + down != r.up) {
            read_bytes(r.down, raw.view.data(), down);
            read_bytes(r.up, raw.view.data() + down, up);
            return;
        }
        if (direct_.fd < 0) {
            read_bytes(r.down, raw.view.data(), count);
            return;
        }
        // Round both ends outwards and expose only the requested bytes.
        const size_t skip = r.down % alignment, offset = r.down - skip;
        const size_t extent = round_up(skip + count);
        require(extent <= raw.mapping.get_deleter().bytes &&
                offset + extent <= size_t(identity_.st_size), "Invalid Lightning direct read range");
        auto *base = raw.mapping.get();
        ssize_t got;
        do {
            got = ::pread(direct_.fd, base, extent, off_t(offset));
        } while (got < 0 && errno == EINTR);
        if (got < 0)
            throw std::system_error(errno, std::generic_category(), "Lightning direct read failed");
        require(size_t(got) == extent, "Short Lightning direct read");
        raw.view = {base + skip, count};
    }
    // One outstanding job. Only this worker performs background reads.
    // It never touches device buffers, timing counters or the cache.
    std::mutex mutex_;
    std::condition_variable_any available_;
    std::packaged_task<PairBytes()> job_;
    std::jthread reader_;
    void serve(std::stop_token stop) {
        while (!stop.stop_requested()) {
            std::unique_lock lock(mutex_);
            if (!available_.wait(lock, stop, [&]{ return job_.valid(); })) break;
            auto current = std::exchange(job_, std::packaged_task<PairBytes()>{});
            lock.unlock();
            available_.notify_all();
            current(); // The future propagates read errors to this layer.
        }
    }
    template<class F>
    std::future<PairBytes> submit(F work) {
        if (!reader_.joinable())
            reader_ = std::jthread([this](std::stop_token stop){ serve(stop); });
        std::unique_lock lock(mutex_);
        available_.wait(lock, [&]{ return !job_.valid(); });
        job_ = std::packaged_task<PairBytes()>(std::move(work));
        auto answer = job_.get_future();
        lock.unlock();
        available_.notify_all();
        return answer;
    }
    const tensor_metadata &expect(const std::string &key, const char *dtype,
                                  std::vector<size_t> shape, size_t size) const {
        const auto &m = *records_.at(key);
        if (m.dtype != dtype || m.shape != shape || m.byte_size != size)
            throw std::runtime_error("Lightning tensor shape or type mismatch for " + key);
        return m;
    }
    void read(const tensor_metadata &m, void *target, size_t count, size_t start = 0) {
        require(start <= m.byte_size && count <= m.byte_size - start, "Invalid Lightning range");
        Profile::Scope timer(profile, Profile::read);
        read_bytes(m.offsets[0] + start, target, count);
        bytes_read += count;
    }
    void read_bytes(size_t offset, void *target, size_t count) const {
        auto *p = static_cast<uint8_t *>(target);
        for (size_t done = 0; done < count;) {
            ssize_t n = ::pread(file_.fd, p + done, count - done, off_t(offset + done));
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::runtime_error("Short Lightning Q4NX read");
            done += n;
        }
        // Do not fill the machine's page cache with 19 GB of expert weights.
        if (count >= (1u << 20))
            ::posix_fadvise(file_.fd, off_t(offset), off_t(count), POSIX_FADV_DONTNEED);
    }

  public:
    Profile profile;
    uint64_t bytes_read = 0, hits = 0, misses = 0;
    explicit Checkpoint(const std::filesystem::path &root)
        : Q4NX(root.string()), file_{::open((root / "model.q4nx").c_str(), O_RDONLY | O_CLOEXEC)} {
        if (file_.fd < 0 || fstat(file_.fd, &identity_))
            throw std::system_error(errno, std::generic_category(), "Cannot open Lightning Q4NX");
        require(identity_.st_size == 22138638720LL && tensors_data.size() == 6243,
                "Invalid Lightning file size or tensor count");
        std::sort(tensors_data.begin(), tensors_data.end(),
                  [](const auto &a, const auto &b) { return a.offsets.at(0) < b.offsets.at(0); });
        size_t end = 1658880;
        for (const auto &m : tensors_data) {
            require(m.offsets.size() == 2 && m.offsets[0] == end && m.offsets[1] > end &&
                    m.offsets[1] - end == m.byte_size && records_.emplace(m.name, &m).second,
                    "Invalid Lightning tensor index");
            end = m.offsets[1];
        }
        require(end == size_t(identity_.st_size), "Incomplete Lightning Q4NX");
        // Each miss reads several contiguous MiB even when the expert
        // IDs are far apart. Ask Linux for longer per-file readahead.
        // Buffered reads continue to release large ranges.
        ::posix_fadvise(file_.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        open_experts(root);
    }
    Checkpoint(const Checkpoint &) = delete;
    Checkpoint &operator=(const Checkpoint &) = delete;
    void unchanged() const {
        struct stat now{};
        require(fstat(file_.fd, &now) == 0 && now.st_size == identity_.st_size &&
                now.st_mtim.tv_sec == identity_.st_mtim.tv_sec &&
                now.st_mtim.tv_nsec == identity_.st_mtim.tv_nsec &&
                now.st_ctim.tv_sec == identity_.st_ctim.tv_sec &&
                now.st_ctim.tv_nsec == identity_.st_ctim.tv_nsec, "Lightning Q4NX changed while loaded");
    }
    const Vec &tensor(const std::string &key, std::vector<size_t> shape, bool fp32 = false) {
        const size_t n = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>());
        const auto &m = expect(key, fp32 ? "F32" : "BF16", std::move(shape), n * (fp32 ? 4 : 2));
        if (auto it = small_.find(key); it != small_.end())
            return it->second;
        Vec values(n);
        if (fp32)
            read(m, values.data(), n * 4);
        else {
            std::vector<uint16_t> raw(n);
            read(m, raw.data(), n * 2);
            std::transform(raw.begin(), raw.end(), values.begin(), widen);
        }
        finite(values);
        return small_.emplace(key, std::move(values)).first->second;
    }
    void rows(const std::string &name, int first, int n, uint16_t *out) {
        require(n > 0 && first >= 0 && n <= vocab - first, "Invalid Lightning vocabulary range");
        const auto &m = expect(name, "BF16", {vocab, width}, size_t(vocab) * width * 2);
        read(m, out, size_t(n) * width * 2, size_t(first) * width * 2);
    }
    Vec embeddings(std::span<const int> ids) {
        std::vector<uint16_t> row(width);
        Vec x(ids.size() * width);
        for (size_t i = 0; i < ids.size(); ++i) {
            rows("backbone.embeddings.weight", ids[i], 1, row.data());
            std::transform(row.begin(), row.end(), x.begin() + i * width, widen);
        }
        return x;
    }
    Bytes matrix(const std::string &name, int m, int k) {
        size_t n = packed_bytes(m, k);
        Bytes raw(n);
        read(expect(name, "I8", {n / 5120, 5120}, n), raw.data(), n);
        return raw;
    }
    // The pinned file stores 2940 of 2944 pairs contiguously, down
    // before up. Four cross source shard boundaries. Always validate
    // both ranges and use their actual offsets, even for one read.
    template<class Use>
    void visit(const std::string &prefix, const std::vector<int> &active, Use use) {
        const size_t down = packed_bytes(width, 1856), up = packed_bytes(1856, width);
        auto &pool = pools_[prefix];
        require(pools_.size() <= routed_layers &&
                    pair_limit_ * pair_capacity(down + up) * routed_layers <= (7168UL << 20),
                "Invalid Lightning expert cache size");
        auto apply = [&](Pair &v) {
            require(v.data.view.size() == down + up, "Invalid Lightning expert pair");
            auto data = v.data.view;
            use(v.id, data.subspan(down), data.first(down));
        };
        // Active IDs run from oldest to newest token. Retain the tail
        // of this ordering even though misses are read in file order.
        std::array<bool, experts> keep{};
        const size_t count = std::min(active.size(), pair_limit_);
        for (size_t j = active.size() - count; j < active.size(); ++j)
            keep.at(active[j]) = true;
        // Read one pair ahead and process hits whenever the reader is
        // still busy. Addresses survive list splices. Consume a pending
        // hit before its storage is reused, even on a full layer.
        std::array<Pair *, experts> pending{};
        std::vector<int> ready;
        auto consume = [&](int id) {
            if (auto *hit = std::exchange(pending[id], nullptr))
                apply(*hit);
        };
        std::vector<Request> cold;
        for (auto e : active) {
            auto found = std::find_if(pool.begin(), pool.end(), [e](const Pair &v){ return v.id == e; });
            if (found != pool.end()) {
                hits += 2;
                pool.splice(pool.begin(), pool, found);
                pending.at(e) = &pool.front();
                ready.push_back(e);
            } else {
                const std::string key = prefix + std::to_string(e) + ".";
                auto offset = [&](const char *name, size_t n) {
                    return expect(key + name, "I8", {n / 5120, 5120}, n).offsets[0];
                };
                cold.push_back({e, offset("down_proj.weight", down), offset("up_proj.weight", up)});
            }
        }
        if (cold.empty()) {
            for (auto e : ready)
                consume(e);
            return;
        }
        std::sort(cold.begin(), cold.end(), [](const Request &a, const Request &b){ return a.down < b.down; });
        auto enqueue = [&](Request r) {
            return submit([this, down, up, r, raw = std::move(spare_)]() mutable {
                read_pair(raw, r, down, up);
                return std::move(raw);
            });
        };
        auto next = enqueue(cold.front());
        size_t cursor = 0;
        for (size_t i = 0; i < cold.size(); ++i) {
            while (cursor < ready.size() &&
                   next.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                consume(ready[cursor++]);
            // Account for exposed stalls, not overlapped work.
            PairBytes raw = profile.time(Profile::wait_pair, [&]{ return next.get(); });
            const auto id = cold[i].id;
            if (keep[id] && pool.size() == pair_limit_) {
                consume(pool.back().id);
                spare_ = std::move(pool.back().data);
                pool.pop_back();
            }
            if (i + 1 < cold.size()) next = enqueue(cold[i+1]);
            bytes_read += raw.view.size();
            misses += 2;
            if (keep[id]) {
                pool.push_front({id, std::move(raw)});
                apply(pool.front());
            } else {
                Pair temporary{id, std::move(raw)};
                apply(temporary);
                spare_ = std::move(temporary.data);
            }
        }
        while (cursor < ready.size())
            consume(ready[cursor++]);
        // Give the latest hits and newly loaded entries their correct
        // position for the next token, regardless of physical layout.
        if (active.size() > top) {
            for (int id : active) {
                if (!keep[id]) continue;
                auto it = std::find_if(pool.begin(), pool.end(), [id](const Pair &v){ return v.id == id; });
                require(it != pool.end(), "Missing retained Lightning pair");
                pool.splice(pool.begin(), pool, it);
            }
        }
    }
};
} // namespace flm::nemotron::lt
