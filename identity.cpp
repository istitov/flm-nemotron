// SPDX-License-Identifier: MIT
// Use the pinned -r4 Linux checksum path, including cold-page release.
#include "extension.hpp"
#include <array>
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <openssl/evp.h>
#include <semaphore>
#include <span>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>

namespace nemotron {
namespace {
struct Pin {
    const char *name;
    std::int64_t size;
    const char *sha256;
};
#include "pins.inc"

std::string checksum(const fs::path &path) {
    // Release cold pages after hashing the Q4NX file on a shared machine.
    struct File {
        int fd;
        ~File() {
            if (fd >= 0)
                ::close(fd);
        }
    } file{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    struct stat status{};
    if (file.fd < 0 || fstat(file.fd, &status) < 0)
        throw std::system_error(errno, std::generic_category(), path.string());
    if (!S_ISREG(status.st_mode))
        throw std::invalid_argument("Expected regular file " + path.string());
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!hash || EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("Cannot initialize SHA-256");
    std::vector<char> block(4 << 20);
    const bool large = status.st_size > (128 << 20);
    off_t offset = 0, released = 0;
    // Double-buffer only the large Lightning checkpoint. The same
    // OpenSSL context still sees every byte, in the same order, before
    // any inference code can consume the model.
    const bool pipeline = status.st_size == 22138638720LL;
    std::vector<char> pending(pipeline ? block.size() : 0);
    std::binary_semaphore next{0}, finished{1};
    size_t count = 0;
    bool ok = true;
    std::jthread worker;
    if (pipeline)
        worker = std::jthread([&] {
            for (;;) {
                next.acquire();
                if (!count)
                    return;
                ok = EVP_DigestUpdate(hash.get(), pending.data(), count) == 1;
                finished.release();
            }
        });
    for (;;) {
        auto n = ::read(file.fd, block.data(), block.size());
        if (n < 0 && errno == EINTR)
            continue;
        const int error = n < 0 ? errno : 0;
        if (pipeline) {
            // Wait before touching the previous block or its status.
            // A zero length wakes and stops the worker on every exit.
            finished.acquire();
            count = n > 0 && ok ? size_t(n) : 0;
            pending.swap(block);
            next.release();
            if (!count) {
                worker.join();
                if (!ok)
                    throw std::runtime_error("SHA-256 update failed");
            }
        }
        if (error)
            throw std::system_error(error, std::generic_category(), path.string());
        if (!n)
            break;
        if (!pipeline && EVP_DigestUpdate(hash.get(), block.data(), n) != 1)
            throw std::runtime_error("SHA-256 update failed");
        offset += n;
        if (large && offset - released >= (128 << 20)) {
            ::posix_fadvise(file.fd, released, offset - released, POSIX_FADV_DONTNEED);
            released = offset;
        }
    }
    std::array<unsigned char, 32> bytes{};
    unsigned size = 0;
    if (offset != status.st_size || EVP_DigestFinal_ex(hash.get(), bytes.data(), &size) != 1 ||
        size != bytes.size())
        throw std::runtime_error("Cannot verify " + path.string());
    std::string hex;
    for (auto v : bytes) {
        hex += "0123456789abcdef"[v >> 4];
        hex += "0123456789abcdef"[v & 15];
    }
    return hex;
}

void verify(const fs::path &root, std::span<const Pin> pins) {
    for (const auto &pin : pins) {
        const auto path = root / pin.name;
        if (!fs::is_regular_file(path) || fs::file_size(path) != std::uintmax_t(pin.size) ||
            checksum(path) != pin.sha256)
            throw std::invalid_argument("Wrong Nemotron file or SHA-256 for " + path.string());
    }
}

std::span<const Pin> model_files(bool nano) {
    return nano ? std::span<const Pin>(nano_model) : std::span<const Pin>(lightning_model);
}
} // namespace

void verify_inputs(bool nano, const fs::path &model, const fs::path &programs) {
    if (nano)
        verify(programs, nano_programs);
    else
        verify(programs, lightning_programs);
    verify(model, model_files(nano));
}

// The frontend parses only these checked bytes, even if a file was replaced
// between backend creation and frontend.load.
std::string read_text_file(bool nano, const fs::path &root, std::string_view name) {
    check(name == "tokenizer.json" || name == "chat_template.jinja", "Unexpected tokenizer input");
    for (const auto &pin : model_files(nano)) {
        if (pin.name != name)
            continue;
        std::string blob(pin.size, '\0');
        std::ifstream input(root / pin.name, std::ios::binary);
        check(input.read(blob.data(), pin.size) && input.peek() == EOF,
              "Wrong tokenizer file size");
        unsigned char bytes[EVP_MAX_MD_SIZE];
        unsigned count = 0;
        check(EVP_Digest(blob.data(), blob.size(), bytes, &count, EVP_sha256(), nullptr) == 1 &&
                  count == 32,
              "Tokenizer SHA-256 failure");
        std::string hex;
        for (unsigned i = 0; i < count; ++i) {
            hex += "0123456789abcdef"[bytes[i] >> 4];
            hex += "0123456789abcdef"[bytes[i] & 15];
        }
        check(hex == pin.sha256, "Wrong Nemotron tokenizer or template");
        return blob;
    }
    throw std::invalid_argument("Missing tokenizer input");
}
} // namespace nemotron
