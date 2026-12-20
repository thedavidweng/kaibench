#include "bench/memory_workloads.hpp"
#include "bench/stats.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace kaibench::bench {

namespace {

constexpr std::uint32_t kCacheLineBytes = 64U;
constexpr std::uint32_t kChasePollIntervalIters = 4096U;
constexpr std::size_t kSeqBufferBytes = 32ULL * 1024ULL * 1024ULL;
constexpr std::size_t kSeqWordCount = kSeqBufferBytes / sizeof(std::uint64_t);
constexpr std::uint64_t kPreflightOverheadBytes = 64ULL * 1024ULL;

struct alignas(64) ChaseNode {
    const ChaseNode* next{nullptr};
    std::uint64_t pad[7]{};
};
static_assert(sizeof(ChaseNode) == 64U, "ChaseNode must match 64-byte cache line stride");

template <typename T>
struct AlignedDeleter {
    void operator()(T* ptr) const noexcept {
        if (ptr != nullptr) {
            ::operator delete(ptr, std::align_val_t{kCacheLineBytes});
        }
    }
};

template <typename T>
using AlignedPtr = std::unique_ptr<T[], AlignedDeleter<T>>;

template <typename T>
AlignedPtr<T> alloc_aligned_64(std::size_t count) {
    if (count == 0U) {
        return nullptr;
    }
    const std::size_t bytes = count * sizeof(T);
    void* raw = ::operator new(bytes, std::align_val_t{kCacheLineBytes}, std::nothrow);
    if (raw == nullptr) {
        return nullptr;
    }
    if ((reinterpret_cast<std::uintptr_t>(raw) % kCacheLineBytes) != 0U) {
        ::operator delete(raw, std::align_val_t{kCacheLineBytes});
        return nullptr;
    }
    return AlignedPtr<T>(static_cast<T*>(raw));
}

std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

std::string format_ws_size(std::uint64_t bytes) {
    char buf[32];
    if (bytes >= 1024ULL * 1024ULL) {
        std::snprintf(buf, sizeof(buf), "%llu MiB",
                      static_cast<unsigned long long>(bytes / (1024ULL * 1024ULL)));
    } else if (bytes >= 1024ULL) {
        std::snprintf(buf, sizeof(buf), "%llu KiB",
                      static_cast<unsigned long long>(bytes / 1024ULL));
    } else {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    }
    return std::string(buf);
}

std::string format_ws_id_suffix(std::uint64_t bytes) {
    char buf[24];
    if (bytes >= 1024ULL * 1024ULL) {
        std::snprintf(buf, sizeof(buf), "%llum",
                      static_cast<unsigned long long>(bytes / (1024ULL * 1024ULL)));
    } else {
        std::snprintf(buf, sizeof(buf), "%lluk",
                      static_cast<unsigned long long>(bytes / 1024ULL));
    }
    return std::string(buf);
}

// --- Sequential bandwidth kernels (noinline to preserve loop structure & prevent hoisting) ---

[[gnu::noinline]] std::uint64_t kernel_seq_read_pass(const std::uint64_t* ptr,
                                                     std::size_t word_count) noexcept {
    std::uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::uint64_t s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    std::size_t i = 0;
    for (; i + 8U <= word_count; i += 8U) {
        s0 += ptr[i + 0U];
        s1 += ptr[i + 1U];
        s2 += ptr[i + 2U];
        s3 += ptr[i + 3U];
        s4 += ptr[i + 4U];
        s5 += ptr[i + 5U];
        s6 += ptr[i + 6U];
        s7 += ptr[i + 7U];
    }
    std::uint64_t total = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for (; i < word_count; ++i) {
        total += ptr[i];
    }
    return total;
}

[[gnu::noinline]] void kernel_seq_write_pass(std::uint64_t* ptr,
                                             std::size_t word_count,
                                             std::uint64_t pattern) noexcept {
    std::size_t i = 0;
    for (; i + 8U <= word_count; i += 8U) {
        ptr[i + 0U] = pattern;
        ptr[i + 1U] = pattern;
        ptr[i + 2U] = pattern;
        ptr[i + 3U] = pattern;
        ptr[i + 4U] = pattern;
        ptr[i + 5U] = pattern;
        ptr[i + 6U] = pattern;
        ptr[i + 7U] = pattern;
    }
    for (; i < word_count; ++i) {
        ptr[i] = pattern;
    }
}

[[gnu::noinline]] void kernel_seq_copy_pass(std::uint64_t* dst,
                                            const std::uint64_t* src,
                                            std::size_t word_count) noexcept {
    std::memcpy(dst, src, word_count * sizeof(std::uint64_t));
}

// --- Pointer-chase kernels (16x unrolled dependent loads vs matching control loop) ---

[[gnu::noinline]] const ChaseNode* kernel_chase_batch(const ChaseNode* p,
                                                        std::uint32_t outer_iters) noexcept {
    for (std::uint32_t i = 0; i < outer_iters; ++i) {
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
        p = p->next;
    }
    return p;
}

[[gnu::noinline]] std::uintptr_t kernel_chase_control(std::uintptr_t v,
                                                      std::uint32_t outer_iters) noexcept {
    for (std::uint32_t i = 0; i < outer_iters; ++i) {
        asm volatile("" : "+r"(v));
    }
    return v;
}

// --- Prepared states ---

struct SeqReadPrepared : PreparedWorkload {
    AlignedPtr<std::uint64_t> buf{};
    std::size_t word_count{0};
    std::uint32_t passes{0};
    std::uint64_t expected_sum{0};
};

struct SeqWritePrepared : PreparedWorkload {
    AlignedPtr<std::uint64_t> buf{};
    std::size_t word_count{0};
    std::uint32_t passes{0};
    std::uint64_t expected_probe_acc{0};
    std::uint64_t final_pattern{0};
};

struct SeqCopyPrepared : PreparedWorkload {
    AlignedPtr<std::uint64_t> src{};
    AlignedPtr<std::uint64_t> dst{};
    std::size_t word_count{0};
    std::uint32_t passes{0};
    std::uint64_t expected_src_sum{0};
    std::uint64_t expected_probe_acc{0};
};

struct ChasePrepared : PreparedWorkload {
    AlignedPtr<ChaseNode> nodes{};
    std::size_t node_count{0};
    std::uint32_t sub_batches{1};
    std::uint32_t outer_iters{1};
    std::uint64_t total_steps{0};
    std::uint32_t expected_final_idx{0};
    volatile std::uintptr_t control_sink{0};
};

using PinFn = std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>;

}  // namespace

std::vector<std::uint32_t> build_sattolo_cycle_indices(std::size_t count, std::uint64_t seed) {
    std::vector<std::uint32_t> perm(count);
    for (std::size_t i = 0; i < count; ++i) {
        perm[i] = static_cast<std::uint32_t>(i);
    }
    if (count <= 1U) {
        return perm;
    }
    std::uint64_t rng = seed;
    for (std::size_t i = count - 1U; i > 0U; --i) {
        const std::size_t j = static_cast<std::size_t>(splitmix64(rng) % i);
        std::swap(perm[i], perm[j]);
    }
    return perm;
}

std::optional<double> compute_latency_ns_per_step(std::uint64_t raw_batch_ns,
                                                  std::uint64_t control_loop_ns,
                                                  std::uint64_t total_steps) noexcept {
    if (total_steps == 0ULL || raw_batch_ns == 0ULL || raw_batch_ns <= control_loop_ns) {
        return std::nullopt;
    }
    const std::uint64_t net_ns = raw_batch_ns - control_loop_ns;
    const double val = static_cast<double>(net_ns) / static_cast<double>(total_steps);
    if (!std::isfinite(val) || val <= 0.0) {
        return std::nullopt;
    }
    return val;
}

std::vector<CacheTransitionInference> infer_cache_transitions(
    const std::vector<LatencySweepPoint>& points) {
    std::vector<LatencySweepPoint> valid;
    valid.reserve(points.size());
    for (const auto& pt : points) {
        if (pt.status == SubtestStatus::Completed && pt.working_set_bytes > 0ULL &&
            std::isfinite(pt.latency_ns) && pt.latency_ns > 0.0) {
            valid.push_back(pt);
        }
    }
    std::sort(valid.begin(), valid.end(), [](const LatencySweepPoint& a, const LatencySweepPoint& b) {
        return a.working_set_bytes < b.working_set_bytes;
    });

    std::vector<CacheTransitionInference> inferences;
    for (std::size_t i = 1U; i < valid.size(); ++i) {
        const auto& prev = valid[i - 1U];
        const auto& cur = valid[i];
        if (prev.working_set_bytes == cur.working_set_bytes) {
            continue;
        }
        const double ratio = cur.latency_ns / prev.latency_ns;
        const double delta_ns = cur.latency_ns - prev.latency_ns;
        if (ratio >= 1.6 && delta_ns >= 0.8) {
            CacheTransitionInference inf{};
            inf.label = "cache_regime_transition_" + std::to_string(inferences.size() + 1U);
            inf.from_working_set_bytes = prev.working_set_bytes;
            inf.to_working_set_bytes = cur.working_set_bytes;
            inf.from_latency_ns = prev.latency_ns;
            inf.to_latency_ns = cur.latency_ns;
            inf.jump_ratio = ratio;

            char buf[160];
            std::snprintf(buf,
                          sizeof(buf),
                          "Inferred transition %s (%.2f ns) -> %s (%.2f ns, %.2fx)",
                          format_ws_size(prev.working_set_bytes).c_str(),
                          prev.latency_ns,
                          format_ws_size(cur.working_set_bytes).c_str(),
                          cur.latency_ns,
                          ratio);
            inf.summary = buf;
            inferences.push_back(std::move(inf));
        }
    }
    return inferences;
}

std::vector<CpuWorkloadOps> build_p0_memory_suite(RunProfile profile,
                                                  const std::vector<std::int32_t>&) {
    const std::uint32_t warmups = (profile == RunProfile::Quick) ? 1U : 2U;
    const std::uint32_t samples = (profile == RunProfile::Quick) ? 3U : 5U;
    const std::uint32_t rw_passes = (profile == RunProfile::Quick) ? 4U : 8U;
    const std::uint32_t copy_passes = (profile == RunProfile::Quick) ? 2U : 4U;

    std::vector<CpuWorkloadOps> suite;

    // 1. Sequential Read Bandwidth (32 MiB, 64B aligned)
    {
        const std::uint64_t bytes_per_sample = static_cast<std::uint64_t>(kSeqBufferBytes) * rw_passes;

        MemoryWorkloadMeta meta{};
        meta.working_set_bytes = kSeqBufferBytes;
        meta.alignment_bytes = kCacheLineBytes;
        meta.access_pattern = "sequential_read";
        meta.regime_hint = "stream_logical_rw_excl_rfo";
        meta.payload_bytes_per_sample = bytes_per_sample;
        meta.bus_traffic_bytes_per_sample = bytes_per_sample;

        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "mem.seq.read",
            "Sequential Read (32 MiB)",
            "1.0",
            "seq-read-32m-v1",
            "uint64",
            "aligned64_stream",
            "single_core",
            "MiB/s",
            "logical_rw_bytes",
            1U,
            warmups,
            samples,
            kSeqBufferBytes + kPreflightOverheadBytes,
            bytes_per_sample,
            "",
            "memory",
            meta,
        };
        w.prepare = [rw_passes](std::string& err) -> std::unique_ptr<PreparedWorkload> {
            auto p = std::make_unique<SeqReadPrepared>();
            p->buf = alloc_aligned_64<std::uint64_t>(kSeqWordCount);
            if (!p->buf) {
                err = "Failed to allocate 32 MiB 64B-aligned read buffer";
                return nullptr;
            }
            p->word_count = kSeqWordCount;
            p->passes = rw_passes;
            std::uint64_t rng = 0x4B41494252454144ULL;
            std::uint64_t single_sum = 0ULL;
            for (std::size_t i = 0; i < kSeqWordCount; ++i) {
                const std::uint64_t v = splitmix64(rng);
                p->buf[i] = v;
                single_sum += v;
            }
            p->expected_sum = single_sum * static_cast<std::uint64_t>(rw_passes);
            return p;
        };
        w.run_slice = [](PreparedWorkload& base,
                         const std::vector<std::int32_t>&,
                         const PinFn&,
                         const std::atomic<bool>& cancel) -> SliceExecution {
            auto& p = static_cast<SeqReadPrepared&>(base);
            SliceExecution ex{};
            std::uint64_t acc = 0ULL;
            const std::uint64_t* ptr = p.buf.get();
            for (std::uint32_t pass = 0; pass < p.passes; ++pass) {
                if (cancel.load(std::memory_order_relaxed)) {
                    ex.error_reason = "Cancelled";
                    return ex;
                }
                acc += kernel_seq_read_pass(ptr, p.word_count);
                asm volatile("" : "+r"(ptr) : : "memory");
            }
            ex.ok = true;
            ex.work_completed = static_cast<std::uint64_t>(p.word_count) * sizeof(std::uint64_t) * p.passes;
            ex.actual_digest = format_u64_hex_lower(acc);
            return ex;
        };
        w.validate = [](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
            const auto& p = static_cast<const SeqReadPrepared&>(base);
            return validate_digest_match(
                format_u64_hex_lower(p.expected_sum), ex.actual_digest, "Sequential read 64-bit checksum");
        };
        suite.push_back(std::move(w));
    }

    // 2. Sequential Write Bandwidth (32 MiB, 64B aligned)
    {
        const std::uint64_t bytes_per_sample = static_cast<std::uint64_t>(kSeqBufferBytes) * rw_passes;

        MemoryWorkloadMeta meta{};
        meta.working_set_bytes = kSeqBufferBytes;
        meta.alignment_bytes = kCacheLineBytes;
        meta.access_pattern = "sequential_write";
        meta.regime_hint = "stream_logical_rw_excl_rfo";
        meta.payload_bytes_per_sample = bytes_per_sample;
        meta.bus_traffic_bytes_per_sample = bytes_per_sample;

        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "mem.seq.write",
            "Sequential Write (32 MiB)",
            "1.0",
            "seq-write-32m-v1",
            "uint64",
            "aligned64_stream",
            "single_core",
            "MiB/s",
            "logical_rw_bytes",
            1U,
            warmups,
            samples,
            kSeqBufferBytes + kPreflightOverheadBytes,
            bytes_per_sample,
            "",
            "memory",
            meta,
        };
        w.prepare = [rw_passes](std::string& err) -> std::unique_ptr<PreparedWorkload> {
            auto p = std::make_unique<SeqWritePrepared>();
            p->buf = alloc_aligned_64<std::uint64_t>(kSeqWordCount);
            if (!p->buf) {
                err = "Failed to allocate 32 MiB 64B-aligned write buffer";
                return nullptr;
            }
            p->word_count = kSeqWordCount;
            p->passes = rw_passes;
            // Pre-fault pages outside timed window
            std::memset(p->buf.get(), 0, kSeqWordCount * sizeof(std::uint64_t));
            std::uint64_t probe_acc = 0ULL;
            std::uint64_t pat = 0ULL;
            for (std::uint32_t pass = 0; pass < rw_passes; ++pass) {
                pat = 0xA5A5000000000000ULL + static_cast<std::uint64_t>(pass + 1U) * 0x0101010101010101ULL;
                probe_acc += pat;
            }
            p->expected_probe_acc = probe_acc;
            p->final_pattern = pat;
            return p;
        };
        w.run_slice = [](PreparedWorkload& base,
                         const std::vector<std::int32_t>&,
                         const PinFn&,
                         const std::atomic<bool>& cancel) -> SliceExecution {
            auto& p = static_cast<SeqWritePrepared&>(base);
            SliceExecution ex{};
            std::uint64_t* ptr = p.buf.get();
            std::uint64_t probe_acc = 0ULL;
            for (std::uint32_t pass = 0; pass < p.passes; ++pass) {
                if (cancel.load(std::memory_order_relaxed)) {
                    ex.error_reason = "Cancelled";
                    return ex;
                }
                const std::uint64_t pat =
                    0xA5A5000000000000ULL + static_cast<std::uint64_t>(pass + 1U) * 0x0101010101010101ULL;
                kernel_seq_write_pass(ptr, p.word_count, pat);
                asm volatile("" : : "r"(ptr) : "memory");
                probe_acc += ptr[(static_cast<std::size_t>(pass) * 4099U) % p.word_count];
            }
            ex.ok = true;
            ex.work_completed = static_cast<std::uint64_t>(p.word_count) * sizeof(std::uint64_t) * p.passes;
            ex.actual_digest = format_u64_hex_lower(probe_acc);
            return ex;
        };
        w.validate = [](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
            const auto& p = static_cast<const SeqWritePrepared&>(base);
            ValidationReport rep = validate_digest_match(
                format_u64_hex_lower(p.expected_probe_acc), ex.actual_digest, "Sequential write pattern check");
            if (!rep.passed) {
                return rep;
            }
            for (std::size_t i = 0; i < p.word_count; ++i) {
                if (p.buf[i] != p.final_pattern) {
                    rep.passed = false;
                    rep.detail = "Sequential write buffer verification mismatch at word " + std::to_string(i);
                    return rep;
                }
            }
            return rep;
        };
        suite.push_back(std::move(w));
    }

    // 3. Sequential Copy Bandwidth (2 x 32 MiB = 64 MiB, 64B aligned; payload 1x, bus traffic 2x)
    {
        const std::uint64_t payload_bytes = static_cast<std::uint64_t>(kSeqBufferBytes) * copy_passes;
        const std::uint64_t bus_bytes = payload_bytes * 2ULL;

        MemoryWorkloadMeta meta{};
        meta.working_set_bytes = kSeqBufferBytes * 2ULL;
        meta.alignment_bytes = kCacheLineBytes;
        meta.access_pattern = "sequential_copy";
        meta.regime_hint = "stream_logical_rw_excl_rfo";
        meta.payload_bytes_per_sample = payload_bytes;
        meta.bus_traffic_bytes_per_sample = bus_bytes;

        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "mem.seq.copy",
            "Sequential Copy (32 MiB)",
            "1.0",
            "seq-copy-32m-v1",
            "uint64",
            "aligned64_memcpy",
            "single_core",
            "MiB/s",
            "logical_rw_bytes",
            1U,
            warmups,
            samples,
            (kSeqBufferBytes * 2ULL) + kPreflightOverheadBytes,
            bus_bytes,
            "",
            "memory",
            meta,
        };
        w.prepare = [copy_passes](std::string& err) -> std::unique_ptr<PreparedWorkload> {
            auto p = std::make_unique<SeqCopyPrepared>();
            p->src = alloc_aligned_64<std::uint64_t>(kSeqWordCount);
            p->dst = alloc_aligned_64<std::uint64_t>(kSeqWordCount);
            if (!p->src || !p->dst) {
                err = "Failed to allocate 2x32 MiB 64B-aligned copy buffers";
                return nullptr;
            }
            p->word_count = kSeqWordCount;
            p->passes = copy_passes;
            std::uint64_t rng = 0x4B414942434F5059ULL;
            std::uint64_t sum = 0ULL;
            for (std::size_t i = 0; i < kSeqWordCount; ++i) {
                const std::uint64_t v = splitmix64(rng);
                p->src[i] = v;
                p->dst[i] = 0ULL;  // pre-fault dst outside timed window
                sum += v;
            }
            p->expected_src_sum = sum;
            std::uint64_t probe_acc = 0ULL;
            for (std::uint32_t pass = 0; pass < copy_passes; ++pass) {
                probe_acc += p->src[(static_cast<std::size_t>(pass) * 4099U) % kSeqWordCount];
            }
            p->expected_probe_acc = probe_acc;
            return p;
        };
        w.run_slice = [](PreparedWorkload& base,
                         const std::vector<std::int32_t>&,
                         const PinFn&,
                         const std::atomic<bool>& cancel) -> SliceExecution {
            auto& p = static_cast<SeqCopyPrepared&>(base);
            SliceExecution ex{};
            std::uint64_t* dst = p.dst.get();
            const std::uint64_t* src = p.src.get();
            std::uint64_t probe_acc = 0ULL;
            for (std::uint32_t pass = 0; pass < p.passes; ++pass) {
                if (cancel.load(std::memory_order_relaxed)) {
                    ex.error_reason = "Cancelled";
                    return ex;
                }
                kernel_seq_copy_pass(dst, src, p.word_count);
                asm volatile("" : : "r"(dst) : "memory");
                probe_acc += dst[(static_cast<std::size_t>(pass) * 4099U) % p.word_count];
            }
            ex.ok = true;
            ex.work_completed =
                static_cast<std::uint64_t>(p.word_count) * sizeof(std::uint64_t) * p.passes * 2ULL;
            ex.actual_digest = format_u64_hex_lower(probe_acc);
            return ex;
        };
        w.validate = [](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
            const auto& p = static_cast<const SeqCopyPrepared&>(base);
            ValidationReport rep = validate_digest_match(
                format_u64_hex_lower(p.expected_probe_acc), ex.actual_digest, "Sequential copy probe check");
            if (!rep.passed) {
                return rep;
            }
            if (std::memcmp(p.dst.get(), p.src.get(), p.word_count * sizeof(std::uint64_t)) != 0) {
                rep.passed = false;
                rep.detail = "Sequential copy dst != src outside timed window";
                return rep;
            }
            return rep;
        };
        suite.push_back(std::move(w));
    }

    // 4. Dependent Randomized Pointer-Chasing Latency Sweep (L1 / L2 / LLC / DRAM)
    static constexpr std::array<std::uint64_t, 7> kQuickWorkingSets = {
        16ULL * 1024ULL,
        64ULL * 1024ULL,
        256ULL * 1024ULL,
        1024ULL * 1024ULL,
        4ULL * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
    };
    static constexpr std::array<std::uint64_t, 11> kStandardWorkingSets = {
        16ULL * 1024ULL,
        32ULL * 1024ULL,
        64ULL * 1024ULL,
        128ULL * 1024ULL,
        256ULL * 1024ULL,
        512ULL * 1024ULL,
        1024ULL * 1024ULL,
        4ULL * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL,
        32ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL,
    };

    const std::uint64_t* ws_begin =
        (profile == RunProfile::Quick) ? kQuickWorkingSets.data() : kStandardWorkingSets.data();
    const std::size_t ws_count =
        (profile == RunProfile::Quick) ? kQuickWorkingSets.size() : kStandardWorkingSets.size();

    for (std::size_t idx = 0; idx < ws_count; ++idx) {
        const std::uint64_t ws_bytes = ws_begin[idx];
        const std::size_t node_count = static_cast<std::size_t>(ws_bytes / kCacheLineBytes);

        // Keep every slice bounded well below 500 ms (including unoptimized host builds)
        // while exceeding the 32 ns armGetSystemTick resolution by >= 100x and avoiding node 0.
        const std::uint32_t outer_iters =
            (ws_bytes > 1024ULL * 1024ULL) ? 8193U : 16385U;
        const std::uint32_t sub_batches =
            (ws_bytes <= 256ULL * 1024ULL) ? 4U : ((ws_bytes <= 1024ULL * 1024ULL) ? 2U : 1U);
        const std::uint64_t total_steps =
            static_cast<std::uint64_t>(sub_batches) * outer_iters * 16ULL;

        const std::uint64_t req_bytes =
            ws_bytes + static_cast<std::uint64_t>(node_count) * sizeof(std::uint32_t) +
            kPreflightOverheadBytes;

        MemoryWorkloadMeta meta{};
        meta.working_set_bytes = ws_bytes;
        meta.alignment_bytes = kCacheLineBytes;
        meta.access_pattern = "dependent_random_chase";
        meta.regime_hint = "sweep_point";
        meta.steps_per_sample = total_steps;

        const std::string suffix = format_ws_id_suffix(ws_bytes);
        const std::string ws_label = format_ws_size(ws_bytes);

        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "mem.latency." + suffix,
            "Pointer Chase " + ws_label,
            "1.1",
            "sattolo-64b-" + suffix + "-v1",
            "latency_ns",
            "pointer_chase_batched",
            "single_core",
            "ns",
            "steps",
            1U,
            warmups,
            samples,
            req_bytes,
            total_steps,
            "",
            "memory",
            meta,
        };
        w.prepare = [node_count, sub_batches, outer_iters, total_steps, idx](
                        std::string& err) -> std::unique_ptr<PreparedWorkload> {
            auto p = std::make_unique<ChasePrepared>();
            p->nodes = alloc_aligned_64<ChaseNode>(node_count);
            if (!p->nodes) {
                err = "Failed to allocate 64B-aligned pointer-chase working set";
                return nullptr;
            }
            p->node_count = node_count;
            p->sub_batches = sub_batches;
            p->outer_iters = outer_iters;
            p->total_steps = total_steps;

            const std::uint64_t seed = 0x534154544F4C4F30ULL + static_cast<std::uint64_t>(idx) * 0x9e3779b9ULL;
            const std::vector<std::uint32_t> perm = build_sattolo_cycle_indices(node_count, seed);
            for (std::size_t i = 0; i < node_count; ++i) {
                p->nodes[i].next = &p->nodes[perm[i]];
                p->nodes[i].pad[0] = static_cast<std::uint64_t>(i);
            }

            // Compute cycle order once to derive exact O(1) expected final index after total_steps hops
            const std::size_t target_offset = static_cast<std::size_t>(total_steps % node_count);
            std::uint32_t cur = 0U;
            for (std::size_t step = 0; step < target_offset; ++step) {
                cur = perm[cur];
            }
            p->expected_final_idx = cur;
            return p;
        };
        w.run_slice = [](PreparedWorkload& base,
                         const std::vector<std::int32_t>&,
                         const PinFn&,
                         const std::atomic<bool>& cancel) -> SliceExecution {
            auto& p = static_cast<ChasePrepared&>(base);
            SliceExecution ex{};
            const ChaseNode* cur = &p.nodes[0];
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(495);
            for (std::uint32_t b = 0; b < p.sub_batches; ++b) {
                for (std::uint32_t left = p.outer_iters; left > 0U;) {
                    if (cancel.load(std::memory_order_relaxed)) {
                        ex.error_reason = "Cancelled";
                        return ex;
                    }
                    if (std::chrono::steady_clock::now() >= deadline) {
                        ex.error_reason = "Pointer chase exceeded the slice time budget";
                        return ex;
                    }
                    const auto chunk = std::min(left, kChasePollIntervalIters);
                    cur = kernel_chase_batch(cur, chunk);
                    left -= chunk;
                }
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                ex.error_reason = "Pointer chase exceeded the slice time budget";
                return ex;
            }
            const std::ptrdiff_t idx_diff = cur - p.nodes.get();
            ex.ok = (idx_diff >= 0 && static_cast<std::size_t>(idx_diff) < p.node_count);
            ex.work_completed = p.total_steps;
            ex.actual_digest = std::to_string(static_cast<std::uint64_t>(idx_diff));
            return ex;
        };
#include "bench/detail/memory_control.inc"
        w.validate = [](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
            const auto& p = static_cast<const ChasePrepared&>(base);
            return validate_digest_match(std::to_string(p.expected_final_idx),
                                         ex.actual_digest,
                                         "Sattolo pointer-chase final node index");
        };
        suite.push_back(std::move(w));
    }

    return suite;
}

}  // namespace kaibench::bench
