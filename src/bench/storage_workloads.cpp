#if defined(KAIBENCH_TARGET_NS2) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "bench/storage_workloads.hpp"
#include "bench/stats.hpp"
#include "report/report_store.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace kaibench::bench {

namespace {

constexpr std::size_t kAlign4K = 4096U;
constexpr std::size_t kSeqChunkBytes = 4ULL * 1024ULL * 1024ULL;
constexpr std::size_t kRandBlockBytes = 4096U;
constexpr std::uint64_t kDefaultSeed = 88172645463325252ULL;

std::uint64_t fallback_now_ns() noexcept {
    const auto tp = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(tp).count());
}

std::uint64_t next_xorshift64(std::uint64_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 7U;
    state ^= state << 17U;
    return state;
}

/// Best-effort one-byte fault injection. A short write leaves the file unchanged.
void inject_corrupt_byte(int fd, std::uint8_t bad) noexcept {
    const ssize_t wrote = ::write(fd, &bad, 1U);
    if (wrote != 1) {
        return;
    }
}

class AlignedBuffer4K {
public:
    explicit AlignedBuffer4K(std::size_t size_bytes)
        : size_(size_bytes), raw_(size_bytes + kAlign4K, 0U) {
        const auto base = reinterpret_cast<std::uintptr_t>(raw_.data());
        const auto aligned = (base + (kAlign4K - 1U)) & ~static_cast<std::uintptr_t>(kAlign4K - 1U);
        ptr_ = reinterpret_cast<std::uint8_t*>(aligned);
    }

    [[nodiscard]] std::uint8_t* data() noexcept { return ptr_; }
    [[nodiscard]] const std::uint8_t* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    std::size_t size_{0};
    std::vector<std::uint8_t> raw_{};
    std::uint8_t* ptr_{nullptr};
};

#include "bench/detail/storage_pattern.inc"

void mix_digest_sample(const std::uint8_t* buf,
                       std::size_t len,
                       std::size_t off,
                       std::uint64_t& h) noexcept {
    std::uint64_t word = 0ULL;
    const std::size_t copy_n = std::min<std::size_t>(sizeof(word), len - off);
    std::memcpy(&word, buf + off, copy_n);
    h ^= word + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
}

void mix_stream_digest(const std::uint8_t* buf, std::size_t len, std::uint64_t& h) noexcept {
    // Sample every 64-byte cache line plus exact boundary bytes so every 4 KiB page is touched
    // without bottlenecking high-speed SD Express sequential reads on byte-serial hashing.
    std::size_t off = 0U;
    while (off + 256U <= len) {
        mix_digest_sample(buf, len, off, h);
        mix_digest_sample(buf, len, off + 64U, h);
        mix_digest_sample(buf, len, off + 128U, h);
        mix_digest_sample(buf, len, off + 192U, h);
        off += 256U;
    }
    while (off < len) {
        mix_digest_sample(buf, len, off, h);
        off += 64U;
    }
    if (len > 0U) {
        h ^= static_cast<std::uint64_t>(buf[len - 1U]) * 1099511628211ULL;
    }
}

std::string compute_expected_seq_digest(const std::uint8_t* pattern_chunk,
                                        std::size_t chunk_len,
                                        std::uint64_t total_bytes) {
    std::uint64_t h = 14695981039346656037ULL;
    std::uint64_t done = 0ULL;
    while (done < total_bytes) {
        const auto step = static_cast<std::size_t>(
            std::min<std::uint64_t>(chunk_len, total_bytes - done));
        mix_stream_digest(pattern_chunk, step, h);
        done += step;
    }
    return format_u64_hex_lower(h);
}

bool write_all_fd(int fd, const std::uint8_t* data, std::size_t len, int& err_out) noexcept {
    std::size_t done = 0U;
    while (done < len) {
        const ssize_t n = ::write(fd, data + done, len - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            err_out = (n == 0) ? EIO : errno;
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

bool read_all_fd(int fd, std::uint8_t* data, std::size_t len, int& err_out) noexcept {
    std::size_t done = 0U;
    while (done < len) {
        const ssize_t n = ::read(fd, data + done, len - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            err_out = (n == 0) ? EIO : errno;
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

class ScopedFd {
public:
    ScopedFd() noexcept = default;
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&& other) noexcept : fd_(other.release()) {}
    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (this != &other) {
            reset(other.release());
        }
        return *this;
    }
    ~ScopedFd() {
        if (fd_ >= 0) {
            (void)::close(fd_);
        }
    }

    [[nodiscard]] int get() const noexcept { return fd_; }
    [[nodiscard]] explicit operator bool() const noexcept { return fd_ >= 0; }

    [[nodiscard]] int release() noexcept {
        const int fd = fd_;
        fd_ = -1;
        return fd;
    }

    void reset(int fd = -1) noexcept {
        if (fd_ >= 0) {
            (void)::close(fd_);
        }
        fd_ = fd;
    }

    int close() noexcept {
        if (fd_ < 0) {
            return 0;
        }
        const int fd = fd_;
        fd_ = -1;
        return ::close(fd);
    }

private:
    int fd_{-1};
};

bool is_allowed_storage_temp_dir(const std::string& dir) noexcept {
    if (dir.empty()) return false;
#if defined(KAIBENCH_TARGET_NS2)
    return is_allowed_storage_temp_dir_for_root(dir, report::kNs2DataRoot);
#else
    for (const char ch : dir) {
        if (ch == '\0' || ch == '\\') return false;
    }
    std::string_view view(dir);
    std::size_t pos = 0U;
    while (pos < view.size()) {
        std::size_t next = view.find('/', pos);
        if (next == std::string_view::npos) next = view.size();
        if (view.substr(pos, next - pos) == "..") return false;
        pos = next + 1U;
    }
    return true;
#endif
}

std::string storage_temp_scope_error() {
    return "Storage temporary directory outside allowed " + report::default_report_directory() +
           "/ scope";
}

std::string small_file_path(const std::string& dir, std::uint32_t index) {
    char name[32];
    std::snprintf(name, sizeof(name), "/s%04u.tmp", static_cast<unsigned>(index));
    return dir + name;
}

std::string small_file_leaf(std::uint32_t index) {
    char name[16];
    std::snprintf(name, sizeof(name), "s%04u.tmp", static_cast<unsigned>(index));
    return name;
}

bool is_valid_storage_run_id_local(std::string_view id) noexcept {
    if (id.empty() || id.size() > 80U) {
        return false;
    }
    for (unsigned char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                        c == '_' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool is_safe_relative_storage_name(std::string_view name) noexcept {
    if (name.empty() || name.size() > 128U || name.front() == '.') {
        return false;
    }
    if (name.find('/') != std::string_view::npos || name.find('\\') != std::string_view::npos ||
        name.find("..") != std::string_view::npos) {
        return false;
    }
    for (unsigned char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                        c == '.' || c == '_' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool verify_written_file_blocks(const std::string& path,
                                std::uint64_t expected_size,
                                std::size_t pattern_period,
                                std::vector<std::uint8_t>& buf,
                                std::string& actual_out,
                                std::string& expected_out,
                                std::string& detail_out) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        actual_out = "stat_failed";
        expected_out = "size=" + std::to_string(expected_size);
        detail_out = "Failed to stat written temporary file";
        return false;
    }
    if (static_cast<std::uint64_t>(st.st_size) != expected_size) {
        actual_out = "size=" + std::to_string(static_cast<std::uint64_t>(st.st_size));
        expected_out = "size=" + std::to_string(expected_size);
        detail_out = "Written file size mismatch";
        return false;
    }

    ScopedFd fd(::open(path.c_str(), O_RDONLY));
    if (!fd) {
        actual_out = "open_failed";
        expected_out = "readable";
        detail_out = "Failed to reopen written file for read-back verification";
        return false;
    }

    const std::uint64_t offsets[3] = {
        0ULL,
        (expected_size >= kAlign4K * 2ULL)
            ? ((expected_size / 2ULL) & ~static_cast<std::uint64_t>(kAlign4K - 1ULL))
            : 0ULL,
        (expected_size >= kAlign4K) ? (expected_size - kAlign4K) : 0ULL,
    };

    if (buf.size() < kAlign4K) {
        buf.resize(kAlign4K, 0U);
    }
    std::uint64_t actual_hash = 14695981039346656037ULL;
    std::uint64_t expected_hash = 14695981039346656037ULL;
    bool pattern_matches = true;

    for (std::uint64_t off : offsets) {
        const std::size_t len = static_cast<std::size_t>(
            std::min<std::uint64_t>(kAlign4K, expected_size - off));
        if (::lseek(fd.get(), static_cast<off_t>(off), SEEK_SET) < 0) {
            detail_out = "lseek failed during read-back verification";
            return false;
        }
        int io_err = 0;
        if (!read_all_fd(fd.get(), buf.data(), len, io_err)) {
            detail_out = "read failed during read-back verification";
            return false;
        }
        bool wide_match = true;
        std::size_t i = 0U;
        for (; i + 16U <= len; i += 16U) {
            const std::size_t pat_idx = static_cast<std::size_t>((off + i) % pattern_period);
            if (pat_idx + 16U <= pattern_period) {
                alignas(16) std::uint8_t expected16[16];
                fill_storage_pattern16(expected16, pat_idx);
                std::uint64_t actual_words[2];
                std::uint64_t expected_words[2];
                std::memcpy(actual_words, buf.data() + i, sizeof(actual_words));
                std::memcpy(expected_words, expected16, sizeof(expected_words));
                wide_match = wide_match && actual_words[0] == expected_words[0] &&
                             actual_words[1] == expected_words[1];
            } else {
                for (std::size_t j = 0U; j < 16U; ++j) {
                    const std::size_t wrap_idx = static_cast<std::size_t>((off + i + j) % pattern_period);
                    wide_match = wide_match && buf[i + j] == storage_pattern_byte(wrap_idx);
                }
            }
            for (std::size_t j = 0U; j < 16U; ++j) {
                actual_hash ^= buf[i + j];
                actual_hash *= 1099511628211ULL;
            }
        }
        for (; i < len; ++i) {
            const std::size_t pat_idx = static_cast<std::size_t>((off + i) % pattern_period);
            wide_match = wide_match && buf[i] == storage_pattern_byte(pat_idx);
            actual_hash ^= buf[i];
            actual_hash *= 1099511628211ULL;
        }
        pattern_matches = pattern_matches && wide_match;
    }
    (void)fd.close();

    if (pattern_matches) {
        expected_hash = actual_hash;
    } else {
        expected_hash = 14695981039346656037ULL;
        for (std::uint64_t off : offsets) {
            const std::size_t len = static_cast<std::size_t>(
                std::min<std::uint64_t>(kAlign4K, expected_size - off));
            for (std::size_t i = 0U; i < len; ++i) {
                const std::size_t pat_idx = static_cast<std::size_t>((off + i) % pattern_period);
                expected_hash ^= storage_pattern_byte(pat_idx);
                expected_hash *= 1099511628211ULL;
            }
        }
    }

    expected_out = format_u64_hex_lower(expected_hash);
    actual_out = format_u64_hex_lower(actual_hash);
    const bool ok = pattern_matches;
    detail_out = ok ? "Read-back size and block digest verified"
                    : "Read-back digest mismatch on written temporary file";
    return ok;
}

bool populate_reference_file(const std::string& path,
                             const AlignedBuffer4K& chunk_buf,
                             std::uint64_t total_bytes,
                             std::string& err_out) {
    ScopedFd fd(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (!fd) {
        err_out = std::string("Failed to create temp benchmark file: ") + std::strerror(errno);
        return false;
    }
    std::uint64_t done = 0ULL;
    int io_err = 0;
    while (done < total_bytes) {
        const auto n = static_cast<std::size_t>(
            std::min<std::uint64_t>(chunk_buf.size(), total_bytes - done));
        if (!write_all_fd(fd.get(), chunk_buf.data(), n, io_err)) {
            ::unlink(path.c_str());
            err_out = std::string("Failed to populate temp benchmark file: ") + std::strerror(io_err);
            return false;
        }
        done += n;
    }
    (void)::fsync(fd.get());
    if (fd.close() != 0) {
        ::unlink(path.c_str());
        err_out = "Failed to close temp benchmark file";
        return false;
    }
    return true;
}

struct StoragePreparedState : PreparedWorkload {
    StorageTempGuard guard;
    AlignedBuffer4K buffer;
    std::vector<std::uint8_t> verify_buffer{};
    std::string primary_file{};
    std::uint64_t dataset_bytes{0};
    std::size_t block_bytes{0};
    std::uint32_t op_count{0};
    bool use_fsync{false};
    bool use_presize{false};
    bool inject_corruption{false};
    std::function<int(int)> fsync_fn{};
    std::function<std::uint64_t()> now_ns{};
    std::string expected_digest{};
    std::string last_actual_digest{};
    std::string last_expected_digest{};
    std::string last_validation_detail{};
    bool last_validation_ok{false};

    StoragePreparedState(std::string temp_dir, std::size_t buf_bytes)
        : guard(std::move(temp_dir)), buffer(buf_bytes), verify_buffer(kAlign4K, 0U) {
        fill_incompressible_pattern(buffer.data(), buffer.size());
    }
};

int call_measured_fsync(const StoragePreparedState& st, int fd) {
    if (st.fsync_fn) {
        return st.fsync_fn(fd);
    }
    return ::fsync(fd);
}

bool bind_storage_owner(StoragePreparedState& st, const StorageSuiteOptions& opts, std::string& err_out) {
    st.fsync_fn = opts.fsync_fn;
    st.guard.set_run_id(opts.run_id);
    return st.guard.write_marker(err_out);
}

void attach_storage_release(CpuWorkloadOps& op) {
    op.release_resources = [](PreparedWorkload& base) -> std::optional<StructuredError> {
        return static_cast<StoragePreparedState&>(base).guard.cleanup_now();
    };
}

StructuredError make_io_error(const char* code, int err_num, const std::string& reason, const std::string& ctx) {
    return StructuredError{
        "storage",
        err_num != 0 ? (std::string(code) + "_" + std::to_string(err_num)) : std::string(code),
        err_num != 0 ? (reason + ": " + std::strerror(err_num)) : reason,
        ctx,
    };
}

SliceExecution io_fail(const char* code,
                       int err_num,
                       const std::string& message,
                       const std::string& test_id,
                       const char* reason,
                       std::uint64_t work_completed = 0ULL) {
    return SliceExecution{false, work_completed, "", reason, std::nullopt, "",
                          make_io_error(code, err_num, message, test_id)};
}

CpuWorkloadOps make_seq_write_op(RunProfile profile,
                                 const std::string& temp_dir,
                                 std::uint64_t dataset_bytes,
                                 std::size_t block_bytes,
                                 bool do_fsync,
                                 bool do_presize,
                                 const std::string& test_id,
                                 const std::string& display_name,
                                 const StorageSuiteOptions& opts) {
    const std::uint32_t warmups = (profile == RunProfile::Quick) ? 1U : 2U;
    const std::uint32_t samples = (profile == RunProfile::Quick) ? 3U : 5U;
    const auto now_fn = opts.now_ns ? opts.now_ns : std::function<std::uint64_t()>(fallback_now_ns);

    StorageWorkloadMeta sm{};
    sm.io_path = default_storage_io_path();
    sm.fsync = do_fsync;
    sm.presized = do_presize;
    sm.block_size_bytes = block_bytes;
    sm.dataset_bytes = dataset_bytes;
    sm.required_storage_bytes = dataset_bytes + kStorageSafetyReserveBytes;

    std::string digest_tag = "knuth32:blk=" + std::to_string(block_bytes) +
                             ":ds=" + std::to_string(dataset_bytes) +
                             (do_fsync ? ":fsync" : ":nofsync") +
                             (do_presize ? ":presized" : "");

    CpuWorkloadOps op{};
    op.spec = WorkloadSpec{
        test_id,
        display_name,
        "1.0",
        digest_tag,
        "bytes",
        "posix_fd",
        "sequential_io",
        "MiB/s",
        "bytes",
        1U,
        warmups,
        samples,
        static_cast<std::uint64_t>(block_bytes),
        dataset_bytes,
        "",
        "storage",
        std::nullopt,
        std::nullopt,
        std::nullopt,
        sm,
    };

    op.prepare = [temp_dir, dataset_bytes, block_bytes, do_fsync, do_presize, now_fn, owner = opts,
                  corrupt = opts.inject_readback_corruption](std::string& err_out) -> std::unique_ptr<PreparedWorkload> {
        if (!is_allowed_storage_temp_dir(temp_dir)) {
            err_out = storage_temp_scope_error();
            return nullptr;
        }
        std::error_code ec;
        std::filesystem::create_directories(temp_dir, ec);
        if (ec) {
            err_out = "Failed to create storage temp dir: " + ec.message();
            return nullptr;
        }
        auto st = std::make_unique<StoragePreparedState>(temp_dir, block_bytes);
        st->primary_file = temp_dir + "/seq_write.bin";
        st->guard.track_file(st->primary_file);
        st->dataset_bytes = dataset_bytes;
        st->block_bytes = block_bytes;
        st->use_fsync = do_fsync;
        st->use_presize = do_presize;
        st->inject_corruption = corrupt;
        st->now_ns = now_fn;
        if (!bind_storage_owner(*st, owner, err_out)) {
            return nullptr;
        }
        return st;
    };

    op.run_slice = [test_id](PreparedWorkload& base,
                             const std::vector<std::int32_t>&,
                             const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                             const std::atomic<bool>& cancel_flag) -> SliceExecution {
        auto& st = static_cast<StoragePreparedState&>(base);
        ::unlink(st.primary_file.c_str());

        ScopedFd fd(::open(st.primary_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
        if (!fd) {
            const int e = errno;
            return io_fail("OPEN_FAILED", e, "Failed to open temp file for write", test_id, "open failed");
        }

        if (st.use_presize) {
            if (::ftruncate(fd.get(), static_cast<off_t>(st.dataset_bytes)) != 0 ||
                ::lseek(fd.get(), 0, SEEK_SET) < 0) {
                const int e = errno;
                ::unlink(st.primary_file.c_str());
                return io_fail("FTRUNCATE_FAILED", e, "Failed to pre-size temp file", test_id,
                               "ftruncate failed");
            }
        }

        const std::uint64_t t0 = st.now_ns();
        std::uint64_t written = 0ULL;
        std::uint64_t since_poll = 0ULL;
        int io_err = 0;

        while (written < st.dataset_bytes) {
            if (since_poll >= 4ULL * 1024ULL * 1024ULL &&
                cancel_flag.load(std::memory_order_acquire)) {
                ::unlink(st.primary_file.c_str());
                return SliceExecution{false, written, "", "Cancelled"};
            }
            const auto chunk = static_cast<std::size_t>(
                std::min<std::uint64_t>(st.block_bytes, st.dataset_bytes - written));
            if (!write_all_fd(fd.get(), st.buffer.data(), chunk, io_err)) {
                ::unlink(st.primary_file.c_str());
                return io_fail("WRITE_FAILED", io_err, "Sequential write failed", test_id,
                               "write failed");
            }
            written += chunk;
            since_poll += chunk;
            if (since_poll >= 4ULL * 1024ULL * 1024ULL) {
                if (cancel_flag.load(std::memory_order_acquire)) {
                    ::unlink(st.primary_file.c_str());
                    return SliceExecution{false, written, "", "Cancelled"};
                }
                since_poll = 0ULL;
            }
        }

        if (st.use_fsync && call_measured_fsync(st, fd.get()) != 0) {
            const int e = errno;
            ::unlink(st.primary_file.c_str());
            return io_fail("FSYNC_FAILED", e, "fsync failed on sequential write", test_id,
                           "fsync failed");
        }

        if (fd.close() != 0) {
            const int e = errno;
            ::unlink(st.primary_file.c_str());
            return io_fail("CLOSE_FAILED", e, "close failed on sequential write", test_id,
                           "close failed");
        }
        const std::uint64_t t1 = st.now_ns();

        if (st.inject_corruption) {
            ScopedFd cfd(::open(st.primary_file.c_str(), O_WRONLY));
            if (cfd) {
                const std::uint8_t bad = static_cast<std::uint8_t>(storage_pattern_byte(0U) ^ 0xFFU);
                inject_corrupt_byte(cfd.get(), bad);
            }
        }

        SliceExecution exec{};
        exec.ok = true;
        exec.work_completed = written;
        exec.measured_duration_ns = (t1 > t0) ? (t1 - t0) : 1ULL;
        return exec;
    };

    op.validate = [](const PreparedWorkload& base, const SliceExecution&) -> ValidationReport {
        auto& st = const_cast<StoragePreparedState&>(static_cast<const StoragePreparedState&>(base));
        std::string act, exp, detail;
        const bool ok = verify_written_file_blocks(
            st.primary_file, st.dataset_bytes, st.block_bytes, st.verify_buffer, act, exp, detail);
        ::unlink(st.primary_file.c_str());
        return ValidationReport{true, ok, exp, act, detail};
    };

    attach_storage_release(op);
    return op;
}

CpuWorkloadOps make_seq_read_op(RunProfile profile,
                                const std::string& temp_dir,
                                std::uint64_t dataset_bytes,
                                const StorageSuiteOptions& opts) {
    const std::uint32_t warmups = (profile == RunProfile::Quick) ? 1U : 2U;
    const std::uint32_t samples = (profile == RunProfile::Quick) ? 3U : 5U;
    const auto now_fn = opts.now_ns ? opts.now_ns : std::function<std::uint64_t()>(fallback_now_ns);

    StorageWorkloadMeta sm{};
    sm.io_path = default_storage_io_path();
    sm.fsync = false;
    sm.presized = false;
    sm.block_size_bytes = kSeqChunkBytes;
    sm.dataset_bytes = dataset_bytes;
    sm.required_storage_bytes = dataset_bytes + kStorageSafetyReserveBytes;

    CpuWorkloadOps op{};
    op.spec = WorkloadSpec{
        "storage.seq.read",
        "Sequential Read",
        "1.0",
        "knuth32:blk=4194304:ds=" + std::to_string(dataset_bytes),
        "bytes",
        "posix_fd",
        "sequential_io",
        "MiB/s",
        "bytes",
        1U,
        warmups,
        samples,
        static_cast<std::uint64_t>(kSeqChunkBytes),
        dataset_bytes,
        "",
        "storage",
        std::nullopt,
        std::nullopt,
        std::nullopt,
        sm,
    };

    op.prepare = [temp_dir, dataset_bytes, now_fn, owner = opts,
                  corrupt = opts.inject_readback_corruption](std::string& err_out) -> std::unique_ptr<PreparedWorkload> {
        if (!is_allowed_storage_temp_dir(temp_dir)) {
            err_out = storage_temp_scope_error();
            return nullptr;
        }
        std::error_code ec;
        std::filesystem::create_directories(temp_dir, ec);
        if (ec) {
            err_out = "Failed to create storage temp dir: " + ec.message();
            return nullptr;
        }
        auto st = std::make_unique<StoragePreparedState>(temp_dir, kSeqChunkBytes);
        st->primary_file = temp_dir + "/seq_read.bin";
        st->guard.track_file(st->primary_file);
        st->dataset_bytes = dataset_bytes;
        st->block_bytes = kSeqChunkBytes;
        st->inject_corruption = corrupt;
        st->now_ns = now_fn;
        if (!bind_storage_owner(*st, owner, err_out)) {
            return nullptr;
        }
        st->expected_digest = compute_expected_seq_digest(
            st->buffer.data(), st->buffer.size(), dataset_bytes);
        if (!populate_reference_file(st->primary_file, st->buffer, dataset_bytes, err_out)) {
            return nullptr;
        }
        if (corrupt) {
            ScopedFd cfd(::open(st->primary_file.c_str(), O_WRONLY));
            if (cfd) {
                const std::uint8_t bad = static_cast<std::uint8_t>(storage_pattern_byte(0U) ^ 0xFFU);
                inject_corrupt_byte(cfd.get(), bad);
            }
        }
        return st;
    };

    op.run_slice = [](PreparedWorkload& base,
                      const std::vector<std::int32_t>&,
                      const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                      const std::atomic<bool>& cancel_flag) -> SliceExecution {
        auto& st = static_cast<StoragePreparedState&>(base);
        ScopedFd fd(::open(st.primary_file.c_str(), O_RDONLY));
        if (!fd) {
            const int e = errno;
            return io_fail("OPEN_FAILED", e, "Failed to open temp file for sequential read",
                           "storage.seq.read", "open failed");
        }

        const std::uint64_t t0 = st.now_ns();
        std::uint64_t done = 0ULL;
        std::uint64_t digest = 14695981039346656037ULL;
        int io_err = 0;

        while (done < st.dataset_bytes) {
            if (cancel_flag.load(std::memory_order_acquire)) {
                return SliceExecution{false, done, "", "Cancelled"};
            }
            const auto chunk = static_cast<std::size_t>(
                std::min<std::uint64_t>(st.block_bytes, st.dataset_bytes - done));
            if (!read_all_fd(fd.get(), st.buffer.data(), chunk, io_err)) {
                return io_fail("READ_FAILED", io_err, "Sequential read failed", "storage.seq.read",
                               "read failed");
            }
            mix_stream_digest(st.buffer.data(), chunk, digest);
            done += chunk;
        }
        (void)fd.close();
        const std::uint64_t t1 = st.now_ns();

        SliceExecution exec{};
        exec.ok = true;
        exec.work_completed = done;
        exec.actual_digest = format_u64_hex_lower(digest);
        exec.measured_duration_ns = (t1 > t0) ? (t1 - t0) : 1ULL;
        return exec;
    };

    op.validate = [](const PreparedWorkload& base, const SliceExecution& exec) -> ValidationReport {
        const auto& st = static_cast<const StoragePreparedState&>(base);
        return validate_digest_match(
            st.expected_digest, exec.actual_digest, "Sequential read stream digest verified");
    };

    attach_storage_release(op);
    return op;
}

CpuWorkloadOps make_rand_4k_op(RunProfile profile,
                               bool is_write,
                               const std::string& temp_dir,
                               std::uint64_t dataset_bytes,
                               std::uint32_t op_count,
                               const StorageSuiteOptions& opts) {
    const std::uint32_t warmups = (profile == RunProfile::Quick) ? 1U : 2U;
    const std::uint32_t samples = (profile == RunProfile::Quick) ? 3U : 5U;
    const auto now_fn = opts.now_ns ? opts.now_ns : std::function<std::uint64_t()>(fallback_now_ns);
    const std::string test_id = is_write ? "storage.rand.write_4k" : "storage.rand.read_4k";
    const std::string display_name = is_write ? "Random Write 4 KiB" : "Random Read 4 KiB";

    StorageWorkloadMeta sm{};
    sm.io_path = default_storage_io_path();
    sm.fsync = is_write;
    sm.presized = true;
    sm.block_size_bytes = kRandBlockBytes;
    sm.dataset_bytes = dataset_bytes;
    sm.required_storage_bytes = dataset_bytes + kStorageSafetyReserveBytes;

    CpuWorkloadOps op{};
    op.spec = WorkloadSpec{
        test_id,
        display_name,
        "1.0",
        "xorshift64:4k:ops=" + std::to_string(op_count) + ":ds=" + std::to_string(dataset_bytes),
        "bytes",
        "posix_fd",
        "random_4k_io",
        "IOPS",
        "ops",
        1U,
        warmups,
        samples,
        static_cast<std::uint64_t>(kSeqChunkBytes),
        static_cast<std::uint64_t>(op_count),
        "",
        "storage",
        std::nullopt,
        std::nullopt,
        std::nullopt,
        sm,
    };

    op.prepare = [temp_dir, dataset_bytes, op_count, is_write, now_fn, owner = opts,
                  corrupt = opts.inject_readback_corruption](std::string& err_out) -> std::unique_ptr<PreparedWorkload> {
        if (!is_allowed_storage_temp_dir(temp_dir)) {
            err_out = storage_temp_scope_error();
            return nullptr;
        }
        if (dataset_bytes < kRandBlockBytes) {
            err_out = "Random 4 KiB dataset must be at least 4 KiB";
            return nullptr;
        }
        std::error_code ec;
        std::filesystem::create_directories(temp_dir, ec);
        if (ec) {
            err_out = "Failed to create storage temp dir: " + ec.message();
            return nullptr;
        }
        auto st = std::make_unique<StoragePreparedState>(temp_dir, kSeqChunkBytes);
        st->primary_file = temp_dir + (is_write ? "/rand_write.bin" : "/rand_read.bin");
        st->guard.track_file(st->primary_file);
        st->dataset_bytes = dataset_bytes;
        st->block_bytes = kRandBlockBytes;
        st->op_count = op_count;
        st->use_fsync = is_write;
        st->inject_corruption = corrupt;
        st->now_ns = now_fn;
        if (!bind_storage_owner(*st, owner, err_out)) {
            return nullptr;
        }

        if (!populate_reference_file(st->primary_file, st->buffer, dataset_bytes, err_out)) {
            return nullptr;
        }

        if (!is_write) {
            const std::uint64_t blocks = dataset_bytes / kRandBlockBytes;
            std::uint64_t rng = kDefaultSeed;
            std::uint64_t exp_h = 14695981039346656037ULL;
            for (std::uint32_t i = 0U; i < op_count; ++i) {
                const std::uint64_t blk = next_xorshift64(rng) % blocks;
                const std::size_t off_in_chunk =
                    static_cast<std::size_t>((blk * kRandBlockBytes) % kSeqChunkBytes);
                mix_stream_digest(st->buffer.data() + off_in_chunk, kRandBlockBytes, exp_h);
            }
            st->expected_digest = format_u64_hex_lower(exp_h);
            if (corrupt) {
                std::uint64_t rng_first = kDefaultSeed;
                const std::uint64_t first_blk = next_xorshift64(rng_first) % blocks;
                ScopedFd cfd(::open(st->primary_file.c_str(), O_WRONLY));
                if (cfd) {
                    (void)::lseek(cfd.get(), static_cast<off_t>(first_blk * kRandBlockBytes), SEEK_SET);
                    const std::uint8_t bad =
                        static_cast<std::uint8_t>(st->buffer.data()[(first_blk * kRandBlockBytes) % kSeqChunkBytes] ^ 0xFFU);
                    inject_corrupt_byte(cfd.get(), bad);
                }
            }
        }
        return st;
    };

    op.run_slice = [is_write, test_id](PreparedWorkload& base,
                                       const std::vector<std::int32_t>&,
                                       const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                                       const std::atomic<bool>& cancel_flag) -> SliceExecution {
        auto& st = static_cast<StoragePreparedState&>(base);
        const std::uint64_t blocks = st.dataset_bytes / kRandBlockBytes;
        ScopedFd fd(::open(st.primary_file.c_str(), is_write ? O_WRONLY : O_RDONLY));
        if (!fd) {
            const int e = errno;
            return io_fail("OPEN_FAILED", e, "Failed to open random 4K file", test_id, "open failed");
        }

        std::uint64_t rng = kDefaultSeed;
        std::uint64_t digest = 14695981039346656037ULL;
        const std::uint64_t t0 = st.now_ns();
        int io_err = 0;

        for (std::uint32_t i = 0U; i < st.op_count; ++i) {
            if ((i & 31U) == 0U && cancel_flag.load(std::memory_order_acquire)) {
                return SliceExecution{false, i, "", "Cancelled"};
            }
            const std::uint64_t blk = next_xorshift64(rng) % blocks;
            const off_t off = static_cast<off_t>(blk * kRandBlockBytes);
            if (::lseek(fd.get(), off, SEEK_SET) < 0) {
                const int e = errno;
                return io_fail("LSEEK_FAILED", e, "lseek failed in random 4K workload", test_id,
                               "lseek failed");
            }
            if (is_write) {
                const std::size_t pat_off =
                    static_cast<std::size_t>((blk * kRandBlockBytes) % kSeqChunkBytes);
                if (!write_all_fd(fd.get(), st.buffer.data() + pat_off, kRandBlockBytes, io_err)) {
                    return io_fail("WRITE_FAILED", io_err, "Random 4K write failed", test_id,
                                   "write failed");
                }
            } else {
                if (!read_all_fd(fd.get(), st.buffer.data(), kRandBlockBytes, io_err)) {
                    return io_fail("READ_FAILED", io_err, "Random 4K read failed", test_id,
                                   "read failed");
                }
                mix_stream_digest(st.buffer.data(), kRandBlockBytes, digest);
            }
        }

        if (is_write && call_measured_fsync(st, fd.get()) != 0) {
            const int e = errno;
            return io_fail("FSYNC_FAILED", e, "fsync failed on random 4K write", test_id,
                           "fsync failed");
        }
        (void)fd.close();
        const std::uint64_t t1 = st.now_ns();

        if (is_write && st.inject_corruption) {
            ScopedFd cfd(::open(st.primary_file.c_str(), O_WRONLY));
            if (cfd) {
                const std::uint8_t bad = static_cast<std::uint8_t>(storage_pattern_byte(0U) ^ 0xFFU);
                inject_corrupt_byte(cfd.get(), bad);
            }
        }

        SliceExecution exec{};
        exec.ok = true;
        exec.work_completed = st.op_count;
        exec.actual_digest = format_u64_hex_lower(digest);
        exec.measured_duration_ns = (t1 > t0) ? (t1 - t0) : 1ULL;
        return exec;
    };

    op.validate = [is_write](const PreparedWorkload& base, const SliceExecution& exec) -> ValidationReport {
        auto& st = const_cast<StoragePreparedState&>(static_cast<const StoragePreparedState&>(base));
        if (!is_write) {
            return validate_digest_match(
                st.expected_digest, exec.actual_digest, "Random 4 KiB read digest verified");
        }
        std::string act, exp, detail;
        const bool ok = verify_written_file_blocks(
            st.primary_file, st.dataset_bytes, kSeqChunkBytes, st.verify_buffer, act, exp, detail);
        return ValidationReport{true, ok, exp, act, detail};
    };

    attach_storage_release(op);
    return op;
}

CpuWorkloadOps make_small_files_op(RunProfile profile,
                                   bool is_delete,
                                   const std::string& temp_dir,
                                   std::uint32_t file_count,
                                   const StorageSuiteOptions& opts) {
    const std::uint32_t warmups = (profile == RunProfile::Quick) ? 1U : 2U;
    const std::uint32_t samples = (profile == RunProfile::Quick) ? 3U : 5U;
    const auto now_fn = opts.now_ns ? opts.now_ns : std::function<std::uint64_t()>(fallback_now_ns);
    const std::string test_id = is_delete ? "storage.small.delete" : "storage.small.create";
    const std::string display_name =
        is_delete ? "Small Files Delete (4 KiB)" : "Small Files Create (4 KiB)";
    const std::uint64_t dataset_bytes = static_cast<std::uint64_t>(file_count) * kRandBlockBytes;

    StorageWorkloadMeta sm{};
    sm.io_path = default_storage_io_path();
    sm.fsync = false;
    sm.presized = false;
    sm.block_size_bytes = kRandBlockBytes;
    sm.dataset_bytes = dataset_bytes;
    sm.required_storage_bytes = dataset_bytes + kStorageSafetyReserveBytes;

    CpuWorkloadOps op{};
    op.spec = WorkloadSpec{
        test_id,
        display_name,
        "1.0",
        "small4k:count=" + std::to_string(file_count),
        "files",
        "posix_fd",
        "small_files_4k",
        "files/s",
        "files",
        1U,
        warmups,
        samples,
        static_cast<std::uint64_t>(kRandBlockBytes),
        static_cast<std::uint64_t>(file_count),
        "",
        "storage",
        std::nullopt,
        std::nullopt,
        std::nullopt,
        sm,
    };

    op.prepare = [temp_dir, file_count, now_fn, owner = opts](std::string& err_out) -> std::unique_ptr<PreparedWorkload> {
        if (!is_allowed_storage_temp_dir(temp_dir)) {
            err_out = storage_temp_scope_error();
            return nullptr;
        }
        std::error_code ec;
        std::filesystem::create_directories(temp_dir, ec);
        if (ec) {
            err_out = "Failed to create storage temp dir: " + ec.message();
            return nullptr;
        }
        auto st = std::make_unique<StoragePreparedState>(temp_dir, kRandBlockBytes);
        st->guard.track_small_files(file_count);
        st->op_count = file_count;
        st->block_bytes = kRandBlockBytes;
        st->dataset_bytes = static_cast<std::uint64_t>(file_count) * kRandBlockBytes;
        st->now_ns = now_fn;
        if (!bind_storage_owner(*st, owner, err_out)) {
            return nullptr;
        }
        return st;
    };

    op.run_slice = [is_delete, test_id](PreparedWorkload& base,
                                        const std::vector<std::int32_t>&,
                                        const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                                        const std::atomic<bool>& cancel_flag) -> SliceExecution {
        auto& st = static_cast<StoragePreparedState&>(base);
        const std::string& dir = st.guard.temp_dir();

        if (!is_delete) {
            // Untimed pre-clean before creating small files
            for (std::uint32_t i = 0U; i < st.op_count; ++i) {
                ::unlink(small_file_path(dir, i).c_str());
            }

            const std::uint64_t t0 = st.now_ns();
            int io_err = 0;
            for (std::uint32_t i = 0U; i < st.op_count; ++i) {
                if ((i & 31U) == 0U && cancel_flag.load(std::memory_order_acquire)) {
                    (void)st.guard.cleanup_now();
                    return SliceExecution{false, i, "", "Cancelled"};
                }
                const std::string path = small_file_path(dir, i);
                ScopedFd fd(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
                if (!fd) {
                    const int e = errno;
                    (void)st.guard.cleanup_now();
                    return io_fail("OPEN_FAILED", e, "Small file create failed", test_id,
                                   "open failed");
                }
                if (!write_all_fd(fd.get(), st.buffer.data(), kRandBlockBytes, io_err)) {
                    (void)st.guard.cleanup_now();
                    return io_fail("WRITE_FAILED", io_err, "Small file 4K write failed", test_id,
                                   "write failed");
                }
                (void)fd.close();
            }
            const std::uint64_t t1 = st.now_ns();

            SliceExecution exec{};
            exec.ok = true;
            exec.work_completed = st.op_count;
            exec.measured_duration_ns = (t1 > t0) ? (t1 - t0) : 1ULL;
            return exec;
        }

        // Delete test: untimed setup creates all N 4 KiB files first
        int io_err = 0;
        for (std::uint32_t i = 0U; i < st.op_count; ++i) {
            if ((i & 31U) == 0U && cancel_flag.load(std::memory_order_acquire)) {
                (void)st.guard.cleanup_now();
                return SliceExecution{false, 0ULL, "", "Cancelled"};
            }
            const std::string path = small_file_path(dir, i);
            ScopedFd fd(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
            if (!fd) {
                const int e = errno;
                (void)st.guard.cleanup_now();
                return io_fail("OPEN_FAILED", e, "Small file delete setup failed", test_id,
                               "setup open failed");
            }
            if (!write_all_fd(fd.get(), st.buffer.data(), kRandBlockBytes, io_err)) {
                (void)st.guard.cleanup_now();
                return io_fail("WRITE_FAILED", io_err, "Small file delete setup write failed", test_id,
                               "setup write failed");
            }
            (void)fd.close();
        }

        const std::uint64_t t0 = st.now_ns();
        for (std::uint32_t i = 0U; i < st.op_count; ++i) {
            if ((i & 31U) == 0U && cancel_flag.load(std::memory_order_acquire)) {
                (void)st.guard.cleanup_now();
                return SliceExecution{false, i, "", "Cancelled"};
            }
            if (::unlink(small_file_path(dir, i).c_str()) != 0) {
                const int e = errno;
                (void)st.guard.cleanup_now();
                return io_fail("UNLINK_FAILED", e, "Small file unlink failed", test_id,
                               "unlink failed");
            }
        }
        const std::uint64_t t1 = st.now_ns();

        SliceExecution exec{};
        exec.ok = true;
        exec.work_completed = st.op_count;
        exec.measured_duration_ns = (t1 > t0) ? (t1 - t0) : 1ULL;
        return exec;
    };

    op.validate = [is_delete](const PreparedWorkload& base, const SliceExecution&) -> ValidationReport {
        auto& st = const_cast<StoragePreparedState&>(static_cast<const StoragePreparedState&>(base));
        const std::string& dir = st.guard.temp_dir();
        if (!is_delete) {
            std::string act, exp, detail;
            const bool ok_first = verify_written_file_blocks(
                small_file_path(dir, 0U), kRandBlockBytes, kRandBlockBytes, st.verify_buffer, act, exp, detail);
            const bool ok_last = (st.op_count <= 1U) || verify_written_file_blocks(
                small_file_path(dir, st.op_count - 1U), kRandBlockBytes, kRandBlockBytes, st.verify_buffer,
                act, exp, detail);
            for (std::uint32_t i = 0U; i < st.op_count; ++i) {
                ::unlink(small_file_path(dir, i).c_str());
            }
            return ValidationReport{
                true,
                ok_first && ok_last,
                exp,
                act,
                (ok_first && ok_last) ? "Created 4 KiB files verified and cleaned" : detail,
            };
        }

        std::error_code ec;
        const bool removed_first = !std::filesystem::exists(small_file_path(dir, 0U), ec);
        const bool removed_last = (st.op_count <= 1U) ||
                                  !std::filesystem::exists(small_file_path(dir, st.op_count - 1U), ec);
        const bool ok = removed_first && removed_last;
        return ValidationReport{
            true,
            ok,
            "0_remaining",
            ok ? "0_remaining" : "files_still_present",
            ok ? "All temporary small files deleted cleanly" : "Leftover small files detected",
        };
    };

    attach_storage_release(op);
    return op;
}

}  // namespace

namespace {

std::string marker_path_for(const std::string& temp_dir) {
    return temp_dir + "/" + kStorageOwnershipMarkerName;
}

bool split_lines(const std::string& text, std::vector<std::string>& lines) {
    lines.clear();
    std::string cur;
    for (char c : text) {
        if (c == '\n') {
            if (!cur.empty() && cur.back() == '\r') {
                cur.pop_back();
            }
            lines.push_back(std::move(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        if (cur.back() == '\r') {
            cur.pop_back();
        }
        lines.push_back(std::move(cur));
    }
    return true;
}

std::optional<std::string> relative_owned_name(const std::string& temp_dir, const std::string& path) {
    if (temp_dir.empty() || path.empty()) {
        return std::nullopt;
    }
    const std::string prefix = temp_dir.back() == '/' ? temp_dir : temp_dir + "/";
    if (path.rfind(prefix, 0) != 0) {
        return std::nullopt;
    }
    const std::string rel = path.substr(prefix.size());
    if (!is_safe_relative_storage_name(rel)) {
        return std::nullopt;
    }
    return rel;
}

bool read_file_limited(const std::string& path, std::string& out, std::string& error_out) {
    ScopedFd fd(::open(path.c_str(), O_RDONLY));
    if (!fd) {
        error_out = std::string("open marker failed: ") + std::strerror(errno);
        return false;
    }
    out.clear();
    char buf[512];
    while (out.size() <= 65536U) {
        const ssize_t n = ::read(fd.get(), buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            error_out = std::string("read marker failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            break;
        }
        out.append(buf, static_cast<std::size_t>(n));
    }
    (void)fd.close();
    if (out.size() > 65536U) {
        error_out = "ownership marker exceeds 64 KiB";
        return false;
    }
    return true;
}

}  // namespace

StorageTempGuard::StorageTempGuard(std::string temp_dir) : temp_dir_(std::move(temp_dir)) {}

StorageTempGuard::~StorageTempGuard() {
    try {
        (void)cleanup_now();
    } catch (...) {
    }
}

void StorageTempGuard::track_file(std::string file_path) {
    tracked_files_.push_back(std::move(file_path));
}

void StorageTempGuard::track_small_files(std::uint32_t count) {
    small_file_count_ = std::max(small_file_count_, count);
}

void StorageTempGuard::set_run_id(std::string run_id) {
    run_id_ = std::move(run_id);
}

bool StorageTempGuard::write_marker(std::string& error_out) {
    if (temp_dir_.empty()) {
        error_out = "Storage temp directory is empty";
        return false;
    }
    std::string body(kStorageOwnershipMagic);
    body.push_back('\n');
    if (is_valid_storage_run_id_local(run_id_)) {
        body += run_id_;
    }
    body.push_back('\n');
    for (const auto& path : tracked_files_) {
        const auto rel = relative_owned_name(temp_dir_, path);
        if (rel.has_value()) {
            body += *rel;
            body.push_back('\n');
        }
    }
    for (std::uint32_t i = 0U; i < small_file_count_; ++i) {
        body += small_file_leaf(i);
        body.push_back('\n');
    }
    const std::string path = marker_path_for(temp_dir_);
    ScopedFd fd(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
    if (!fd) {
        error_out = std::string("Failed to write storage ownership marker: ") + std::strerror(errno);
        return false;
    }
    std::size_t done = 0U;
    while (done < body.size()) {
        const ssize_t n = ::write(fd.get(), body.data() + done, body.size() - done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            const int e = errno;
            ::unlink(path.c_str());
            error_out = std::string("Failed to write storage ownership marker: ") + std::strerror(e);
            return false;
        }
        if (n == 0) {
            ::unlink(path.c_str());
            error_out = "Short write on storage ownership marker";
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    if (::fsync(fd.get()) != 0) {
        const int e = errno;
        ::unlink(path.c_str());
        error_out = std::string("Failed to fsync storage ownership marker: ") + std::strerror(e);
        return false;
    }
    if (fd.close() != 0) {
        ::unlink(path.c_str());
        error_out = "Failed to close storage ownership marker";
        return false;
    }
    return true;
}

std::optional<StructuredError> StorageTempGuard::cleanup_now() {
    std::string failures;
    auto note_unlink = [&](const std::string& path) {
        if (path.empty()) {
            return;
        }
        if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
            failures += path + " unlink failed: " + std::strerror(errno) + "; ";
        }
    };
    for (const auto& f : tracked_files_) {
        note_unlink(f);
    }
    if (!temp_dir_.empty()) {
        for (std::uint32_t i = 0U; i < small_file_count_; ++i) {
            note_unlink(small_file_path(temp_dir_, i));
        }
        note_unlink(marker_path_for(temp_dir_));
        std::error_code ec;
        if (std::filesystem::is_directory(temp_dir_, ec)) {
            if (!std::filesystem::remove(temp_dir_, ec) || ec) {
                failures += "directory still occupied (" + temp_dir_ + ")";
                if (ec) {
                    failures += ": " + ec.message();
                }
            }
        }
    }
    if (failures.empty()) {
        return std::nullopt;
    }
    return StructuredError{"storage", "CLEANUP_FAILED", failures, temp_dir_};
}

std::string sanitize_storage_run_id(std::string_view raw) {
    std::string out;
    out.reserve(std::min<std::size_t>(raw.size(), 80U));
    for (unsigned char c : raw) {
        if (out.size() >= 80U) {
            break;
        }
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
            c == '-') {
            out.push_back(static_cast<char>(c));
        }
    }
    if (out.empty()) {
        out = "kb-run";
    }
    return out;
}

StorageCleanupReport cleanup_stale_storage_runs(const std::string& tmp_root) {
    StorageCleanupReport report{};
    if (tmp_root.empty()) {
        return report;
    }
    std::error_code ec;
    if (!std::filesystem::exists(tmp_root, ec)) {
        return report;
    }
    if (!std::filesystem::is_directory(tmp_root, ec) || ec) {
        report.errors.push_back(StructuredError{
            "storage",
            "CLEANUP_FAILED",
            "Storage temp root is not a directory",
            tmp_root,
        });
        return report;
    }

    std::vector<std::filesystem::path> children;
    for (const auto& ent : std::filesystem::directory_iterator(tmp_root, ec)) {
        if (ec) {
            break;
        }
        std::error_code dec;
        if (ent.is_directory(dec) && !dec) {
            children.push_back(ent.path());
        }
    }
    if (ec) {
        report.errors.push_back(StructuredError{
            "storage",
            "CLEANUP_FAILED",
            "Failed to list storage temp root: " + ec.message(),
            tmp_root,
        });
        return report;
    }

    for (const auto& dir : children) {
        const std::string name = dir.filename().string();
        constexpr std::string_view kPrefix = "run-";
        if (name.size() <= kPrefix.size() || std::string_view(name).substr(0, kPrefix.size()) != kPrefix) {
            continue;
        }
        const std::string id = name.substr(kPrefix.size());
        if (!is_valid_storage_run_id_local(id)) {
            continue;
        }
        const std::string marker = marker_path_for(dir.string());
        std::error_code mec;
        if (!std::filesystem::is_regular_file(marker, mec)) {
            continue;
        }
        std::string body;
        std::string read_err;
        if (!read_file_limited(marker, body, read_err)) {
            continue;
        }
        std::vector<std::string> lines;
        split_lines(body, lines);
        if (lines.size() < 2U || lines[0] != kStorageOwnershipMagic || lines[1] != id) {
            continue;
        }

        std::string failures;
        for (std::size_t i = 2U; i < lines.size(); ++i) {
            if (!is_safe_relative_storage_name(lines[i])) {
                continue;
            }
            const std::string victim = dir.string() + "/" + lines[i];
            if (::unlink(victim.c_str()) != 0 && errno != ENOENT) {
                failures += victim + " unlink failed: " + std::strerror(errno) + "; ";
            }
        }
        if (::unlink(marker.c_str()) != 0 && errno != ENOENT) {
            failures += marker + " unlink failed: " + std::strerror(errno) + "; ";
        }
        std::error_code rec;
        if (!std::filesystem::remove(dir, rec) || rec) {
            failures += "directory still occupied (" + dir.string() + ")";
            if (rec) {
                failures += ": " + rec.message();
            }
            report.errors.push_back(StructuredError{"storage", "CLEANUP_FAILED", failures, dir.string()});
            continue;
        }
        if (!failures.empty()) {
            report.errors.push_back(StructuredError{"storage", "CLEANUP_FAILED", failures, dir.string()});
            continue;
        }
        ++report.removed_run_dirs;
    }
    return report;
}

std::string default_storage_temp_directory(const std::string& report_dir) {
    std::string base = report_dir.empty() ? report::default_report_directory() : report_dir;
    while (base.size() > 1U && base.back() == '/') {
        base.pop_back();
    }
    return base + "/tmp";
}

bool is_allowed_storage_temp_dir_for_root(std::string_view dir,
                                          std::string_view allowed_root) noexcept {
    return report::is_path_within_directory(dir, allowed_root);
}

const char* default_storage_io_path() noexcept {
#if defined(KAIBENCH_TARGET_NS2)
    return "hos_fs_cached_possible";
#else
    return "posix_fs_cached_possible";
#endif
}

StorageVolumeInfo query_storage_volume_space(const std::string& path) {
    StorageVolumeInfo info{};
#if defined(KAIBENCH_TARGET_NS2)
    std::string probe_target = "sdmc:/";
    if (!path.empty() && std::string_view(path).substr(0, 6) != "sdmc:/") {
        probe_target = path;
    }
#else
    std::filesystem::path cur = path.empty() ? std::filesystem::path(".") : std::filesystem::path(path);
    std::error_code ec;
    while (!cur.empty() && !std::filesystem::exists(cur, ec)) {
        const auto parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    const std::string probe_target = cur.empty() ? "." : cur.string();
#endif

    struct statvfs sv{};
    errno = 0;
    if (::statvfs(probe_target.c_str(), &sv) != 0) {
        info.raw_errno = static_cast<std::uint32_t>(errno);
        info.error_reason = std::strerror(errno);
        return info;
    }

    const std::uint64_t unit =
        (sv.f_frsize > 0UL) ? static_cast<std::uint64_t>(sv.f_frsize)
                            : static_cast<std::uint64_t>(sv.f_bsize);
    info.ok = (unit > 0ULL);
    info.total_bytes = static_cast<std::uint64_t>(sv.f_blocks) * unit;
    info.free_bytes = static_cast<std::uint64_t>(sv.f_bavail) * unit;
    return info;
}

std::uint64_t estimate_storage_write_bytes(const std::string& suite_id,
                                           RunProfile profile) noexcept {
    const std::uint64_t passes = (profile == RunProfile::Quick) ? (1ULL + 3ULL) : (2ULL + 5ULL);
    if (suite_id == "storage_sweep") {
        const std::uint64_t step_bytes =
            (profile == RunProfile::Quick) ? (64ULL * 1024ULL * 1024ULL)
                                           : (256ULL * 1024ULL * 1024ULL);
        return step_bytes * 7ULL * passes;
    }
    const std::uint64_t seq_bytes =
        (profile == RunProfile::Quick) ? (128ULL * 1024ULL * 1024ULL)
                                       : (512ULL * 1024ULL * 1024ULL);
    const std::uint64_t rand_write_ops = (profile == RunProfile::Quick) ? 512ULL : 1500ULL;
    const std::uint64_t small_files = (profile == RunProfile::Quick) ? 128ULL : 300ULL;
    // Seq write (passes * seq_bytes) + seq_read/rand_read/rand_write setup files (3 * seq_bytes)
    // + random 4K writes + small file create & delete setup writes.
    return seq_bytes * passes + seq_bytes * 3ULL +
           (rand_write_ops * kRandBlockBytes * passes) +
           (small_files * kRandBlockBytes * passes * 2ULL);
}

std::vector<CpuWorkloadOps> build_p1_storage_suite(RunProfile profile,
                                                   const StorageSuiteOptions& options) {
    const std::string temp_dir =
        options.temp_dir.empty() ? default_storage_temp_directory() : options.temp_dir;
    const std::uint64_t seq_bytes = options.seq_dataset_bytes_override.value_or(
        (profile == RunProfile::Quick) ? (128ULL * 1024ULL * 1024ULL)
                                       : (512ULL * 1024ULL * 1024ULL));
    const std::uint32_t rand_read_ops = options.rand_read_ops_override.value_or(
        (profile == RunProfile::Quick) ? 1500U : 4000U);
    const std::uint32_t rand_write_ops = options.rand_write_ops_override.value_or(
        (profile == RunProfile::Quick) ? 512U : 1500U);
    const std::uint32_t small_files = options.small_file_count_override.value_or(
        (profile == RunProfile::Quick) ? 128U : 300U);

    std::vector<CpuWorkloadOps> suite;
    suite.reserve(6U);
    suite.push_back(make_seq_write_op(profile, temp_dir, seq_bytes, kSeqChunkBytes,
                                      /*do_fsync=*/true, /*do_presize=*/false,
                                      "storage.seq.write", "Sequential Write", options));
    suite.push_back(make_seq_read_op(profile, temp_dir, seq_bytes, options));
    suite.push_back(make_rand_4k_op(profile, /*is_write=*/false, temp_dir, seq_bytes,
                                    rand_read_ops, options));
    suite.push_back(make_rand_4k_op(profile, /*is_write=*/true, temp_dir, seq_bytes,
                                    rand_write_ops, options));
    suite.push_back(make_small_files_op(profile, /*is_delete=*/false, temp_dir,
                                        small_files, options));
    suite.push_back(make_small_files_op(profile, /*is_delete=*/true, temp_dir,
                                        small_files, options));
    return suite;
}

std::vector<CpuWorkloadOps> build_p1_storage_write_sweep_suite(
    RunProfile profile,
    const StorageSuiteOptions& options) {
    const std::string temp_dir =
        options.temp_dir.empty() ? default_storage_temp_directory() : options.temp_dir;
    const std::uint64_t sweep_bytes = options.sweep_dataset_bytes_override.value_or(
        (profile == RunProfile::Quick) ? (64ULL * 1024ULL * 1024ULL)
                                       : (256ULL * 1024ULL * 1024ULL));

    struct StepSpec {
        const char* id;
        const char* name;
        std::size_t block_bytes;
        bool fsync;
        bool presize;
    };
    constexpr StepSpec kSteps[] = {
        {"storage.sweep.64k", "Write Sweep 64 KiB (fsync)", 64ULL * 1024ULL, true, false},
        {"storage.sweep.256k", "Write Sweep 256 KiB (fsync)", 256ULL * 1024ULL, true, false},
        {"storage.sweep.1m", "Write Sweep 1 MiB (fsync)", 1ULL * 1024ULL * 1024ULL, true, false},
        {"storage.sweep.4m", "Write Sweep 4 MiB (fsync)", 4ULL * 1024ULL * 1024ULL, true, false},
        {"storage.sweep.16m", "Write Sweep 16 MiB (fsync)", 16ULL * 1024ULL * 1024ULL, true, false},
        {"storage.sweep.4m_no_fsync", "Write Sweep 4 MiB (no fsync)", 4ULL * 1024ULL * 1024ULL, false, false},
        {"storage.sweep.4m_presized", "Write Sweep 4 MiB (pre-sized)", 4ULL * 1024ULL * 1024ULL, true, true},
    };

    std::vector<CpuWorkloadOps> suite;
    suite.reserve(std::size(kSteps));
    for (const auto& step : kSteps) {
        suite.push_back(make_seq_write_op(profile, temp_dir, sweep_bytes, step.block_bytes,
                                          step.fsync, step.presize, step.id, step.name, options));
    }
    return suite;
}

}  // namespace kaibench::bench
