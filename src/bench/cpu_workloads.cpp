#include "bench/cpu_workloads.hpp"
#include "bench/detail/persistent_worker_pool.hpp"
#include "bench/stats.hpp"

#include <zstd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace kaibench::bench {

namespace {

using PinFn = std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>;
using ObserveCpuFn = std::function<std::optional<std::uint32_t>()>;

constexpr std::uint64_t kCpuSingleOverheadBytes = 64ULL * 1024ULL;
constexpr std::uint64_t kCpuWorkerStackOverheadBytes = 256ULL * 1024ULL;

struct alignas(64) WorkerSlot {
    std::optional<std::int32_t> target_core{};
    std::optional<std::uint32_t> pin_before_cpu{};
    std::optional<std::uint32_t> pin_after_cpu{};
    bool pin_requested{false};
    bool pin_attempted{false};
    bool pin_succeeded{false};
    std::optional<StructuredError> pin_error{};

    std::uint64_t int_result{0ULL};
    double fp_result{0.0};
    WorkerCoreSample observation{};
};

using detail::PersistentWorkerPool;

void record_single_core_observation(SliceExecution& ex,
                                    const std::vector<std::int32_t>& target_cores,
                                    const std::optional<std::uint32_t>& before_cpu,
                                    const std::optional<std::uint32_t>& after_cpu) {
    if (!before_cpu.has_value() && !after_cpu.has_value()) {
        return;
    }
    WorkerCoreSample obs{};
    obs.worker_index = 0U;
    if (!target_cores.empty()) {
        obs.target_core = target_cores[0];
        obs.pin_requested = true;
    }
    obs.observed_core_before = before_cpu;
    obs.observed_core_after = after_cpu;
    obs.migrated = (before_cpu.has_value() && after_cpu.has_value() && *before_cpu != *after_cpu);
    ex.worker_observations.push_back(std::move(obs));
}

// --- FIPS 180-4 SHA-256 implementation ---
constexpr std::array<std::uint32_t, 64> kSha256K = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U,
};

inline std::uint32_t rotr32(std::uint32_t x, unsigned n) noexcept {
    const unsigned r = n & 31U;
    return (x >> r) | (x << ((-r) & 31U));
}

inline std::uint64_t rotl64(std::uint64_t x, unsigned n) noexcept {
    const unsigned r = n & 63U;
    return (x << r) | (x >> ((-r) & 63U));
}

[[gnu::noinline]] std::array<std::uint8_t, 32> sha256_raw(const std::uint8_t* data, std::size_t len) {
    std::array<std::uint32_t, 8> h = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };

    auto process_block = [&](const std::uint8_t* block) {
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4U]) << 24U) |
                   (static_cast<std::uint32_t>(block[i * 4U + 1U]) << 16U) |
                   (static_cast<std::uint32_t>(block[i * 4U + 2U]) << 8U) |
                   static_cast<std::uint32_t>(block[i * 4U + 3U]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr32(w[i - 15U], 7U) ^ rotr32(w[i - 15U], 18U) ^ (w[i - 15U] >> 3U);
            const std::uint32_t s1 = rotr32(w[i - 2U], 17U) ^ rotr32(w[i - 2U], 19U) ^ (w[i - 2U] >> 10U);
            w[i] = w[i - 16U] + s0 + w[i - 7U] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr32(e, 6U) ^ rotr32(e, 11U) ^ rotr32(e, 25U);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
            const std::uint32_t S0 = rotr32(a, 2U) ^ rotr32(a, 13U) ^ rotr32(a, 22U);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    };

    const std::size_t full_blocks = len / 64U;
    for (std::size_t b = 0; b < full_blocks; ++b) {
        process_block(data + b * 64U);
    }

    std::array<std::uint8_t, 128> tail{};
    const std::size_t rem = len % 64U;
    if (rem > 0U && data != nullptr) {
        std::memcpy(tail.data(), data + full_blocks * 64U, rem);
    }
    tail[rem] = 0x80U;
    const std::size_t padded_len = (rem < 56U) ? 64U : 128U;
    const std::uint64_t bit_len = static_cast<std::uint64_t>(len) * 8ULL;
    for (std::size_t i = 0; i < 8; ++i) {
        tail[padded_len - 8U + i] = static_cast<std::uint8_t>((bit_len >> ((7U - i) * 8U)) & 0xFFU);
    }
    process_block(tail.data());
    if (padded_len == 128U) {
        process_block(tail.data() + 64U);
    }

    std::array<std::uint8_t, 32> digest{};
    for (std::size_t i = 0; i < 8; ++i) {
        digest[i * 4U] = static_cast<std::uint8_t>((h[i] >> 24U) & 0xFFU);
        digest[i * 4U + 1U] = static_cast<std::uint8_t>((h[i] >> 16U) & 0xFFU);
        digest[i * 4U + 2U] = static_cast<std::uint8_t>((h[i] >> 8U) & 0xFFU);
        digest[i * 4U + 3U] = static_cast<std::uint8_t>(h[i] & 0xFFU);
    }
    return digest;
}

std::string bytes_to_hex(const std::uint8_t* data, std::size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2U);
    for (std::size_t i = 0; i < len; ++i) {
        out[i * 2U] = kHex[(data[i] >> 4U) & 0x0FU];
        out[i * 2U + 1U] = kHex[data[i] & 0x0FU];
    }
    return out;
}

constexpr std::uint64_t kIntegerOpsPerIteration = 14ULL;

// --- Workload kernels (noinline to preserve loop structure & defeat DCE) ---

[[gnu::noinline]] std::uint64_t kernel_integer_alu(std::uint64_t seed,
                                                   std::uint32_t iterations) noexcept {
    std::uint64_t a = seed ^ 0x9e3779b97f4a7c15ULL;
    std::uint64_t b = seed ^ 0xbf58476d1ce4e5b9ULL;
    std::uint64_t c = seed ^ 0x94d049bb133111ebULL;
    std::uint64_t d = seed ^ 0x2545f4914f6cdd1dULL;

    for (std::uint32_t i = 0; i < iterations; ++i) {
        a = rotl64(a + 0x9e3779b97f4a7c15ULL, 13U) * 0xbf58476d1ce4e5b9ULL;
        b = rotl64(b ^ a, 27U) + 0x94d049bb133111ebULL;
        c = (c * 0x2545f4914f6cdd1dULL) ^ rotl64(b, 19U);
        d = rotl64(d + c, 31U) ^ (a >> 7U);
        a ^= d;
    }
    return a ^ b ^ c ^ d;
}

constexpr float kFp32Mul = 0.9999950f;
constexpr std::array<float, 8> kFp32Init = {
    1.01f, 1.03f, 1.05f, 1.07f, 1.09f, 1.11f, 1.13f, 1.15f,
};
constexpr std::array<float, 8> kFp32Add = {
    0.000011f, 0.000013f, 0.000017f, 0.000019f,
    0.000023f, 0.000029f, 0.000031f, 0.000037f,
};

constexpr double kFp64Mul = 0.9999950;
constexpr std::array<double, 8> kFp64Init = {
    1.01, 1.03, 1.05, 1.07, 1.09, 1.11, 1.13, 1.15,
};
constexpr std::array<double, 8> kFp64Add = {
    0.000011, 0.000013, 0.000017, 0.000019,
    0.000023, 0.000029, 0.000031, 0.000037,
};

constexpr std::array<float, 16> kNeonInit = {
    1.01f, 1.02f, 1.03f, 1.04f, 1.05f, 1.06f, 1.07f, 1.08f,
    1.09f, 1.10f, 1.11f, 1.12f, 1.13f, 1.14f, 1.15f, 1.16f,
};
constexpr std::array<float, 16> kNeonAdd = {
    0.000011f, 0.000012f, 0.000013f, 0.000014f,
    0.000015f, 0.000016f, 0.000017f, 0.000018f,
    0.000019f, 0.000020f, 0.000021f, 0.000022f,
    0.000023f, 0.000024f, 0.000025f, 0.000026f,
};

double geo_series_sum(double x0, double r, double a, std::uint32_t n) noexcept {
    const double rn = std::pow(r, static_cast<double>(n));
    return x0 * rn + a * ((1.0 - rn) / (1.0 - r));
}

#if defined(__GNUC__) && !defined(__clang__)
[[gnu::noinline, gnu::optimize("no-tree-vectorize")]]
#else
[[gnu::noinline]]
#endif
double kernel_fp32_scalar(std::uint32_t iterations, float seed_offset) noexcept {
    float s0 = kFp32Init[0] + seed_offset;
    float s1 = kFp32Init[1];
    float s2 = kFp32Init[2];
    float s3 = kFp32Init[3];
    float s4 = kFp32Init[4];
    float s5 = kFp32Init[5];
    float s6 = kFp32Init[6];
    float s7 = kFp32Init[7];

#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (std::uint32_t i = 0; i < iterations; ++i) {
        s0 = std::fmaf(s0, kFp32Mul, kFp32Add[0]);
        s1 = std::fmaf(s1, kFp32Mul, kFp32Add[1]);
        s2 = std::fmaf(s2, kFp32Mul, kFp32Add[2]);
        s3 = std::fmaf(s3, kFp32Mul, kFp32Add[3]);
        s4 = std::fmaf(s4, kFp32Mul, kFp32Add[4]);
        s5 = std::fmaf(s5, kFp32Mul, kFp32Add[5]);
        s6 = std::fmaf(s6, kFp32Mul, kFp32Add[6]);
        s7 = std::fmaf(s7, kFp32Mul, kFp32Add[7]);
    }
    return static_cast<double>(s0) + static_cast<double>(s1) +
           static_cast<double>(s2) + static_cast<double>(s3) +
           static_cast<double>(s4) + static_cast<double>(s5) +
           static_cast<double>(s6) + static_cast<double>(s7);
}

#if defined(__GNUC__) && !defined(__clang__)
[[gnu::noinline, gnu::optimize("no-tree-vectorize")]]
#else
[[gnu::noinline]]
#endif
double kernel_fp64_scalar(std::uint32_t iterations, double seed_offset) noexcept {
    double s0 = kFp64Init[0] + seed_offset;
    double s1 = kFp64Init[1];
    double s2 = kFp64Init[2];
    double s3 = kFp64Init[3];
    double s4 = kFp64Init[4];
    double s5 = kFp64Init[5];
    double s6 = kFp64Init[6];
    double s7 = kFp64Init[7];

#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (std::uint32_t i = 0; i < iterations; ++i) {
        s0 = std::fma(s0, kFp64Mul, kFp64Add[0]);
        s1 = std::fma(s1, kFp64Mul, kFp64Add[1]);
        s2 = std::fma(s2, kFp64Mul, kFp64Add[2]);
        s3 = std::fma(s3, kFp64Mul, kFp64Add[3]);
        s4 = std::fma(s4, kFp64Mul, kFp64Add[4]);
        s5 = std::fma(s5, kFp64Mul, kFp64Add[5]);
        s6 = std::fma(s6, kFp64Mul, kFp64Add[6]);
        s7 = std::fma(s7, kFp64Mul, kFp64Add[7]);
    }
    return s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
}

[[gnu::noinline]] double kernel_neon_fp32(std::uint32_t iterations, float seed_offset) noexcept {
#if defined(__aarch64__)
    float32x4_t v0 = {kNeonInit[0] + seed_offset, kNeonInit[1], kNeonInit[2], kNeonInit[3]};
    float32x4_t v1 = {kNeonInit[4], kNeonInit[5], kNeonInit[6], kNeonInit[7]};
    float32x4_t v2 = {kNeonInit[8], kNeonInit[9], kNeonInit[10], kNeonInit[11]};
    float32x4_t v3 = {kNeonInit[12], kNeonInit[13], kNeonInit[14], kNeonInit[15]};
    const float32x4_t mul = vdupq_n_f32(kFp32Mul);
    const float32x4_t a0 = {kNeonAdd[0], kNeonAdd[1], kNeonAdd[2], kNeonAdd[3]};
    const float32x4_t a1 = {kNeonAdd[4], kNeonAdd[5], kNeonAdd[6], kNeonAdd[7]};
    const float32x4_t a2 = {kNeonAdd[8], kNeonAdd[9], kNeonAdd[10], kNeonAdd[11]};
    const float32x4_t a3 = {kNeonAdd[12], kNeonAdd[13], kNeonAdd[14], kNeonAdd[15]};

    for (std::uint32_t i = 0; i < iterations; ++i) {
        v0 = vfmaq_f32(a0, v0, mul);
        v1 = vfmaq_f32(a1, v1, mul);
        v2 = vfmaq_f32(a2, v2, mul);
        v3 = vfmaq_f32(a3, v3, mul);
    }
    const float32x4_t sum01 = vaddq_f32(v0, v1);
    const float32x4_t sum23 = vaddq_f32(v2, v3);
    const float32x4_t tot = vaddq_f32(sum01, sum23);
    float lanes[4]{};
    vst1q_f32(lanes, tot);
    return static_cast<double>(lanes[0]) + static_cast<double>(lanes[1]) +
           static_cast<double>(lanes[2]) + static_cast<double>(lanes[3]);
#else
    std::array<float, 16> v = kNeonInit;
    v[0] += seed_offset;
    for (std::uint32_t i = 0; i < iterations; ++i) {
        for (std::size_t k = 0; k < 16; ++k) {
            v[k] = std::fmaf(v[k], kFp32Mul, kNeonAdd[k]);
        }
    }
    double sum = 0.0;
    for (float x : v) sum += static_cast<double>(x);
    return sum;
#endif
}

[[gnu::noinline]] void kernel_matmul_fp32(const float* a,
                                          const float* b,
                                          float* c,
                                          std::size_t n) noexcept {
    constexpr std::size_t kBlock = 16U;
    std::fill(c, c + n * n, 0.0f);
    for (std::size_t ii = 0; ii < n; ii += kBlock) {
        for (std::size_t kk = 0; kk < n; kk += kBlock) {
            for (std::size_t jj = 0; jj < n; jj += kBlock) {
                const std::size_t i_end = std::min(ii + kBlock, n);
                const std::size_t k_end = std::min(kk + kBlock, n);
                const std::size_t j_end = std::min(jj + kBlock, n);
                for (std::size_t i = ii; i < i_end; ++i) {
                    for (std::size_t k = kk; k < k_end; ++k) {
                        const float aik = a[i * n + k];
                        for (std::size_t j = jj; j < j_end; ++j) {
                            c[i * n + j] += aik * b[k * n + j];
                        }
                    }
                }
            }
        }
    }
}

// --- Prepared state types ---

struct CpuPreparedBase : PreparedWorkload {
    ObserveCpuFn observe_cpu_fn{};
};

struct IntegerPrepared : CpuPreparedBase {
    std::uint32_t rounds{0};
    std::uint32_t inner_iters{0};
    std::uint64_t expected_xor{0};
};

struct FpPrepared : CpuPreparedBase {
    std::uint32_t rounds{0};
    std::uint32_t inner_iters{0};
    double expected_sum{0.0};
    double tolerance{1e-4};
};

struct Sha256Prepared : CpuPreparedBase {
    std::vector<std::uint8_t> payload{};
    std::uint32_t rounds{0};
    std::string expected_digest{};
};

struct ZstdPrepared : CpuPreparedBase {
    std::shared_ptr<const std::vector<std::uint8_t>> raw_payload{};
    std::vector<std::uint8_t> ref_compressed{};
    std::vector<std::uint8_t> scratch_out{};
    mutable std::vector<std::uint8_t> verify_buf{};
    std::string expected_sha256{};
    std::uint32_t rounds{0};
    std::size_t last_compressed_size{0};
    std::size_t last_decompressed_size{0};
    ZSTD_CCtx* cctx{nullptr};
    ZSTD_DCtx* dctx{nullptr};

    ~ZstdPrepared() override {
        if (cctx != nullptr) ZSTD_freeCCtx(cctx);
        if (dctx != nullptr) ZSTD_freeDCtx(dctx);
    }
};

struct MatmulPrepared : CpuPreparedBase {
    std::size_t n{96};
    std::uint32_t rounds{0};
    std::vector<float> a{};
    std::vector<float> b{};
    std::vector<float> c{};
    std::vector<float> c_ref{};
    double expected_sum{0.0};
};

struct MultiCorePrepared : CpuPreparedBase {
    std::uint32_t threads{1};
    std::uint32_t rounds{0};
    std::uint32_t inner_iters{0};
    std::vector<double> expected_worker_sums{};
    double expected_total{0.0};
    std::vector<std::uint64_t> expected_worker_int{};
    PersistentWorkerPool pool;
    std::vector<WorkerSlot> slots;
    bool workers_pinned{false};

    explicit MultiCorePrepared(std::uint32_t tc) : pool(tc), slots(tc) {}

    ~MultiCorePrepared() override {
        pool.stop();
    }
};

bool setup_single_core_workers(PreparedWorkload& base,
                               const std::vector<std::int32_t>&,
                               const PinFn&,
                               const ObserveCpuFn& observe_cpu_fn,
                               std::vector<WorkerCoreSample>*,
                               std::string&) {
    auto& p = static_cast<CpuPreparedBase&>(base);
    p.observe_cpu_fn = observe_cpu_fn;
    return true;
}

WorkerCoreSample finalize_worker_sample(std::uint32_t index,
                                        const WorkerSlot& slot,
                                        const std::optional<std::uint32_t>& before_cpu,
                                        const std::optional<std::uint32_t>& after_cpu) {
    WorkerCoreSample obs{};
    obs.worker_index = index;
    obs.target_core = slot.target_core;
    obs.observed_core_before = before_cpu;
    obs.observed_core_after = after_cpu;
    obs.pin_requested = slot.pin_requested;
    obs.pin_attempted = slot.pin_attempted;
    obs.pin_succeeded = slot.pin_succeeded;
    obs.error = slot.pin_error;
    bool migrated = false;
    if (before_cpu.has_value() && after_cpu.has_value() && *before_cpu != *after_cpu) {
        migrated = true;
    }
    if (slot.pin_succeeded && slot.target_core.has_value()) {
        if (before_cpu.has_value() && static_cast<std::int32_t>(*before_cpu) != *slot.target_core) {
            migrated = true;
        }
        if (after_cpu.has_value() && static_cast<std::int32_t>(*after_cpu) != *slot.target_core) {
            migrated = true;
        }
    }
    obs.migrated = migrated;
    return obs;
}

bool pin_multicore_workers(MultiCorePrepared& p,
                           const std::vector<std::int32_t>& target_cores,
                           const PinFn& pin_fn,
                           const ObserveCpuFn& observe_cpu_fn,
                           std::vector<WorkerCoreSample>* setup_observations_out,
                           std::string& error_out) {
    if (observe_cpu_fn) {
        p.observe_cpu_fn = observe_cpu_fn;
    }
    const bool ok = p.pool.dispatch([&](std::uint32_t index) {
        WorkerSlot& slot = p.slots[index];
        slot.target_core.reset();
        slot.pin_before_cpu.reset();
        slot.pin_after_cpu.reset();
        slot.pin_requested = false;
        slot.pin_attempted = false;
        slot.pin_succeeded = false;
        slot.pin_error.reset();

        if (target_cores.empty()) {
            slot.pin_error = StructuredError{
                "runner",
                "NO_TARGET_CORES",
                "No permitted target cores available for worker affinity",
                "",
            };
            if (p.observe_cpu_fn) {
                const auto cur = p.observe_cpu_fn();
                slot.pin_before_cpu = cur;
                slot.pin_after_cpu = cur;
            }
            slot.observation = finalize_worker_sample(index, slot, slot.pin_before_cpu, slot.pin_after_cpu);
            return;
        }

        const std::int32_t core = target_cores[index % target_cores.size()];
        slot.target_core = core;
        slot.pin_requested = true;
        if (pin_fn) {
            std::uint32_t before = 0U;
            std::uint32_t after = 0U;
            bool pinned = false;
            StructuredError err{};
            pin_fn(core, before, after, pinned, err);
            slot.pin_attempted = true;
            slot.pin_succeeded = pinned;
            slot.pin_before_cpu = before;
            slot.pin_after_cpu = after;
            if (!pinned || !err.reason.empty() || !err.code.empty()) {
                slot.pin_error = err;
            }
        } else if (p.observe_cpu_fn) {
            const auto cur = p.observe_cpu_fn();
            slot.pin_before_cpu = cur;
            slot.pin_after_cpu = cur;
        }
        slot.observation = finalize_worker_sample(index, slot, slot.pin_before_cpu, slot.pin_after_cpu);
    });
    if (!ok) {
        error_out = "Persistent worker pool failed during worker setup";
        return false;
    }
    p.workers_pinned = true;
    if (setup_observations_out != nullptr) {
        setup_observations_out->clear();
        setup_observations_out->reserve(p.threads);
        for (std::uint32_t index = 0U; index < p.threads; ++index) {
            setup_observations_out->push_back(p.slots[index].observation);
        }
    }
    return true;
}

bool setup_multicore_worker_pool(PreparedWorkload& base,
                                 const std::vector<std::int32_t>& target_cores,
                                 const PinFn& pin_fn,
                                 const ObserveCpuFn& observe_cpu_fn,
                                 std::vector<WorkerCoreSample>* setup_observations_out,
                                 std::string& error_out) {
    auto& p = static_cast<MultiCorePrepared&>(base);
    return pin_multicore_workers(
        p, target_cores, pin_fn, observe_cpu_fn, setup_observations_out, error_out);
}

template <typename WorkerFn, typename FinishFn>
SliceExecution run_multicore_persistent(PreparedWorkload& base,
                                        const std::vector<std::int32_t>& target_cores,
                                        const PinFn& pin_fn,
                                        const std::atomic<bool>& cancel,
                                        WorkerFn&& worker_fn,
                                        FinishFn&& finish_fn) {
    auto& p = static_cast<MultiCorePrepared&>(base);
    SliceExecution ex{};
    if (cancel.load(std::memory_order_relaxed)) {
        ex.error_reason = "Cancelled";
        return ex;
    }
    if (!p.workers_pinned) {
        std::string pin_err;
        if (!pin_multicore_workers(p, target_cores, pin_fn, p.observe_cpu_fn, nullptr, pin_err)) {
            ex.error_reason = pin_err.empty() ? "Failed to pin persistent workers" : pin_err;
            return ex;
        }
        if (cancel.load(std::memory_order_relaxed)) {
            ex.error_reason = "Cancelled";
            return ex;
        }
    }
    const bool ran = p.pool.dispatch([&](std::uint32_t index) {
        WorkerSlot& slot = p.slots[index];
        const auto before_cpu = p.observe_cpu_fn ? p.observe_cpu_fn() : slot.pin_before_cpu;
        worker_fn(p, slot, index, cancel);
        const auto after_cpu = p.observe_cpu_fn ? p.observe_cpu_fn() : slot.pin_after_cpu;
        slot.observation = finalize_worker_sample(index, slot, before_cpu, after_cpu);
    });
    if (!ran) {
        ex.error_reason = "Failed to run benchmark workers";
        return ex;
    }
    if (cancel.load(std::memory_order_relaxed)) {
        ex.error_reason = "Cancelled";
        return ex;
    }
    ex.worker_observations.reserve(p.threads);
    for (std::uint32_t t = 0U; t < p.threads; ++t) {
        ex.worker_observations.push_back(p.slots[t].observation);
    }
    finish_fn(p, ex);
    return ex;
}

std::vector<std::uint8_t> build_deterministic_compressible_payload(std::size_t bytes) {
    std::vector<std::uint8_t> buf(bytes);
    static constexpr const char kPattern[] =
        "{\"kaibench\":\"cpu.zstd\",\"node\":0,\"status\":\"OK\",\"sample\":";
    constexpr std::size_t kPatLen = sizeof(kPattern) - 1U;
    std::uint64_t rng = 0x123456789abcdef0ULL;
    std::size_t pos = 0;
    while (pos < bytes) {
        const std::size_t chunk = std::min(kPatLen, bytes - pos);
        std::memcpy(buf.data() + pos, kPattern, chunk);
        pos += chunk;
        for (int k = 0; k < 8 && pos < bytes; ++k) {
            rng ^= rng >> 12U;
            rng ^= rng << 25U;
            rng ^= rng >> 27U;
            buf[pos++] = static_cast<std::uint8_t>('0' + ((rng * 0x2545f4914f6cdd1dULL) % 10ULL));
        }
        if (pos < bytes) buf[pos++] = '}';
        if (pos < bytes) buf[pos++] = '\n';
    }
    return buf;
}

std::vector<std::uint32_t> build_scaling_thread_counts(std::size_t max_cores) {
    std::vector<std::uint32_t> counts;
    if (max_cores == 0U) {
        counts.push_back(1U);
        return counts;
    }
    if (max_cores <= 8U) {
        for (std::size_t c = 1; c <= max_cores; ++c) {
            counts.push_back(static_cast<std::uint32_t>(c));
        }
    } else {
        for (std::size_t c = 1; c < max_cores; c *= 2U) {
            counts.push_back(static_cast<std::uint32_t>(c));
        }
        counts.push_back(static_cast<std::uint32_t>(max_cores));
    }
    return counts;
}

std::string neon_backend_id() {
#if defined(__aarch64__)
    return "neon_aarch64";
#else
    return "portable_simd_fallback";
#endif
}

std::string format_fp_digest(double v) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.9f", v);
    return std::string(buf);
}

ValidationReport validate_fp_tolerance(double expected_sum,
                                       double tolerance,
                                       const std::string& actual_digest,
                                       const char* pass_detail,
                                       const char* fail_detail) {
    ValidationReport rep{};
    rep.checked = true;
    rep.expected_digest = format_fp_digest(expected_sum);
    rep.actual_digest = actual_digest;
    char* endp = nullptr;
    const double actual = std::strtod(actual_digest.c_str(), &endp);
    const bool parsed = (endp == actual_digest.c_str() + actual_digest.size()) &&
                        std::isfinite(actual);
    rep.passed = parsed && std::abs(actual - expected_sum) <= tolerance;
    rep.detail = rep.passed ? pass_detail : fail_detail;
    return rep;
}

// Interleaving independent seed chains exposes ILP while preserving each chain's exact recurrence.
template <std::size_t LaneCount>
std::vector<std::uint64_t> compute_integer_reference_lanes(
    const std::vector<std::uint64_t>& seeds,
    std::uint32_t inner) {
    std::array<std::uint64_t, LaneCount> a{};
    std::array<std::uint64_t, LaneCount> b{};
    std::array<std::uint64_t, LaneCount> c{};
    std::array<std::uint64_t, LaneCount> d{};
    for (std::size_t i = 0U; i < LaneCount; ++i) {
        a[i] = seeds[i] ^ 0x9e3779b97f4a7c15ULL;
        b[i] = seeds[i] ^ 0xbf58476d1ce4e5b9ULL;
        c[i] = seeds[i] ^ 0x94d049bb133111ebULL;
        d[i] = seeds[i] ^ 0x2545f4914f6cdd1dULL;
    }
    for (std::uint32_t iteration = 0U; iteration < inner; ++iteration) {
        for (std::size_t i = 0U; i < LaneCount; ++i) {
            a[i] = rotl64(a[i] + 0x9e3779b97f4a7c15ULL, 13U) * 0xbf58476d1ce4e5b9ULL;
            b[i] = rotl64(b[i] ^ a[i], 27U) + 0x94d049bb133111ebULL;
            c[i] = (c[i] * 0x2545f4914f6cdd1dULL) ^ rotl64(b[i], 19U);
            d[i] = rotl64(d[i] + c[i], 31U) ^ (a[i] >> 7U);
            a[i] ^= d[i];
        }
    }
    std::vector<std::uint64_t> results(LaneCount, 0ULL);
    for (std::size_t i = 0U; i < LaneCount; ++i) {
        results[i] = a[i] ^ b[i] ^ c[i] ^ d[i];
    }
    return results;
}

std::vector<std::uint64_t> compute_integer_reference_interleaved(
    const std::vector<std::uint64_t>& seeds,
    std::uint32_t inner) {
    switch (seeds.size()) {
    case 1U: return compute_integer_reference_lanes<1U>(seeds, inner);
    case 2U: return compute_integer_reference_lanes<2U>(seeds, inner);
    case 3U: return compute_integer_reference_lanes<3U>(seeds, inner);
    case 4U: return compute_integer_reference_lanes<4U>(seeds, inner);
    case 5U: return compute_integer_reference_lanes<5U>(seeds, inner);
    case 6U: return compute_integer_reference_lanes<6U>(seeds, inner);
    case 7U: return compute_integer_reference_lanes<7U>(seeds, inner);
    case 8U: return compute_integer_reference_lanes<8U>(seeds, inner);
    default: break;
    }
    std::vector<std::uint64_t> results;
    results.reserve(seeds.size());
    for (std::size_t offset = 0U; offset < seeds.size(); offset += 8U) {
        const std::size_t count = std::min<std::size_t>(8U, seeds.size() - offset);
        const std::vector<std::uint64_t> chunk(seeds.begin() + static_cast<std::ptrdiff_t>(offset),
                                               seeds.begin() + static_cast<std::ptrdiff_t>(offset + count));
        const auto chunk_results = compute_integer_reference_interleaved(chunk, inner);
        results.insert(results.end(), chunk_results.begin(), chunk_results.end());
    }
    return results;
}

std::uint64_t compute_integer_single_reference(std::uint32_t rounds,
                                               std::uint32_t inner) {
    std::vector<std::uint64_t> seeds(rounds, 0ULL);
    for (std::uint32_t round = 0U; round < rounds; ++round) {
        seeds[round] = 0x10203040ULL + round;
    }
    const auto round_results = compute_integer_reference_interleaved(seeds, inner);
    std::uint64_t acc = 0ULL;
    for (const std::uint64_t result : round_results) {
        acc ^= result;
    }
    return acc;
}

template <typename T, std::size_t N>
double compute_geo_series_reference(const std::array<T, N>& init,
                                    const std::array<T, N>& add,
                                    T mul,
                                    std::uint32_t rounds,
                                    std::uint32_t inner,
                                    std::uint32_t first_round_index = 0U) {
    double sum = 0.0;
    for (std::uint32_t r = 0U; r < rounds; ++r) {
        const T offset = static_cast<T>(first_round_index + r) * static_cast<T>(0.01);
        for (std::size_t k = 0U; k < N; ++k) {
            const double x0 = static_cast<double>(init[k] + (k == 0U ? offset : static_cast<T>(0)));
            sum += geo_series_sum(x0, static_cast<double>(mul), static_cast<double>(add[k]), inner);
        }
    }
    return sum;
}

template <typename State, typename RoundFn, typename FinishFn>
SliceExecution run_single_core_rounds(PreparedWorkload& base,
                                      const std::vector<std::int32_t>& target_cores,
                                      const std::atomic<bool>& cancel,
                                      RoundFn&& round_fn,
                                      FinishFn&& finish_fn) {
    auto& p = static_cast<State&>(base);
    SliceExecution ex{};
    const auto before_cpu = p.observe_cpu_fn ? p.observe_cpu_fn() : std::nullopt;
    for (std::uint32_t r = 0U; r < p.rounds; ++r) {
        if (cancel.load(std::memory_order_relaxed)) {
            ex.error_reason = "Cancelled";
            return ex;
        }
        if constexpr (std::is_same_v<std::invoke_result_t<RoundFn, State&, std::uint32_t>, bool>) {
            if (!round_fn(p, r)) {
                finish_fn(p, ex);
                return ex;
            }
        } else {
            round_fn(p, r);
        }
    }
    const auto after_cpu = p.observe_cpu_fn ? p.observe_cpu_fn() : std::nullopt;
    record_single_core_observation(ex, target_cores, before_cpu, after_cpu);
    finish_fn(p, ex);
    return ex;
}

struct ScalarFpParams {
    const char* test_id{};
    const char* display_name{};
    const char* dataset_digest{};
    const char* precision{};
    std::string backend{};
    std::uint64_t ops_per_iteration{0ULL};
    double tolerance_per_round{0.0};
    const char* pass_detail{};
    const char* fail_detail{};
};

template <typename T, std::size_t N, typename Kernel>
CpuWorkloadOps make_scalar_fp_workload(const ScalarFpParams& params,
                                       const std::array<T, N>& init,
                                       const std::array<T, N>& add,
                                       T mul,
                                       Kernel kernel,
                                       std::uint32_t warmups,
                                       std::uint32_t samples,
                                       std::uint32_t scale) {
    constexpr std::uint32_t kRounds = 4U;
    const std::uint32_t inner = 250000U * scale;
    const std::uint64_t flops = static_cast<std::uint64_t>(kRounds) * inner * params.ops_per_iteration;

    CpuWorkloadOps w{};
    w.spec = WorkloadSpec{
        params.test_id,
        params.display_name,
        "1.1",
        params.dataset_digest,
        params.precision,
        params.backend,
        "single_core",
        "GFLOP/s",
        "flops",
        1U,
        warmups,
        samples,
        kCpuSingleOverheadBytes,
        flops,
        "",
    };
    w.prepare = [inner, init, add, mul, params](std::string&) -> std::unique_ptr<PreparedWorkload> {
        auto p = std::make_unique<FpPrepared>();
        p->rounds = kRounds;
        p->inner_iters = inner;
        p->tolerance = params.tolerance_per_round * static_cast<double>(kRounds);
        p->expected_sum = compute_geo_series_reference(init, add, mul, kRounds, inner);
        return p;
    };
    w.setup_workers = setup_single_core_workers;
    w.run_slice = [kernel, ops_per_iteration = params.ops_per_iteration](
                      PreparedWorkload& base,
                      const std::vector<std::int32_t>& target_cores,
                      const PinFn&,
                      const std::atomic<bool>& cancel) -> SliceExecution {
        double sum = 0.0;
        return run_single_core_rounds<FpPrepared>(
            base,
            target_cores,
            cancel,
            [kernel, &sum](FpPrepared& p, std::uint32_t round) {
                sum += kernel(p.inner_iters, static_cast<T>(round) * static_cast<T>(0.01));
            },
            [&sum, ops_per_iteration](FpPrepared& p, SliceExecution& ex) {
                ex.ok = true;
                ex.work_completed =
                    static_cast<std::uint64_t>(p.rounds) * p.inner_iters * ops_per_iteration;
                ex.actual_digest = format_fp_digest(sum);
            });
    };
    w.validate = [params](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
        const auto& p = static_cast<const FpPrepared&>(base);
        return validate_fp_tolerance(
            p.expected_sum, p.tolerance, ex.actual_digest, params.pass_detail, params.fail_detail);
    };
    return w;
}

class SharedZstdPayload {
public:
    using PayloadPtr = std::shared_ptr<const std::vector<std::uint8_t>>;

    std::pair<PayloadPtr, std::string> materialize() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!initialized_) {
            auto payload = std::make_shared<std::vector<std::uint8_t>>(
                build_deterministic_compressible_payload(kZstdPayloadBytes));
            digest_ = sha256_hex(payload->data(), payload->size());
            payload_ = std::move(payload);
            initialized_ = true;
        }
        return {payload_, digest_};
    }

    static constexpr std::size_t kZstdPayloadBytes = 512U * 1024U;

private:
    std::mutex mutex_{};
    PayloadPtr payload_{};
    std::string digest_{};
    bool initialized_{false};
};

std::unique_ptr<ZstdPrepared> make_zstd_prepared(
    std::uint32_t rounds,
    bool with_reference_compressed,
    const std::shared_ptr<SharedZstdPayload>& shared_payload,
    std::string& err) {
    auto p = std::make_unique<ZstdPrepared>();
    p->rounds = rounds;
    auto materialized = shared_payload->materialize();
    p->raw_payload = std::move(materialized.first);
    p->expected_sha256 = std::move(materialized.second);
    const std::size_t payload_bytes = p->raw_payload->size();
    p->cctx = ZSTD_createCCtx();
    p->dctx = ZSTD_createDCtx();
    if (p->cctx == nullptr || p->dctx == nullptr) {
        err = "Failed to allocate ZSTD context";
        return nullptr;
    }
    if (with_reference_compressed) {
        p->ref_compressed.resize(ZSTD_compressBound(payload_bytes));
        const std::size_t csz = ZSTD_compressCCtx(p->cctx,
                                                  p->ref_compressed.data(),
                                                  p->ref_compressed.size(),
                                                  p->raw_payload->data(),
                                                  p->raw_payload->size(),
                                                  3);
        if (ZSTD_isError(csz)) {
            err = ZSTD_getErrorName(csz);
            return nullptr;
        }
        p->ref_compressed.resize(csz);
        p->scratch_out.resize(payload_bytes);
    } else {
        p->scratch_out.resize(ZSTD_compressBound(payload_bytes));
        p->verify_buf.resize(payload_bytes);
    }
    return p;
}

template <bool Compress>
CpuWorkloadOps make_zstd_single_workload(const std::shared_ptr<SharedZstdPayload>& shared_payload,
                                         std::uint32_t warmups,
                                         std::uint32_t samples,
                                         std::uint32_t scale) {
    constexpr std::size_t kPayloadBytes = SharedZstdPayload::kZstdPayloadBytes;
    const std::uint32_t rounds = (Compress ? 2U : 6U) * scale;
    const std::size_t comp_bound = ZSTD_compressBound(kPayloadBytes);
    constexpr std::size_t kZstdL3CtxEstimateBytes = 2ULL * 1024ULL * 1024ULL;
    const std::uint64_t req_bytes = static_cast<std::uint64_t>(
        kPayloadBytes * 2U + comp_bound + kZstdL3CtxEstimateBytes + kCpuSingleOverheadBytes);

    CpuWorkloadOps w{};
    w.spec = WorkloadSpec{
        Compress ? "cpu.zstd.compress.single" : "cpu.zstd.decompress.single",
        Compress ? "Zstd Compress L3 (1T)" : "Zstd Decompress (1T)",
        "1.0",
        "zstd-512k-l3-v1",
        "bytes",
        "libzstd",
        "single_core",
        "MiB/s",
        "bytes",
        1U,
        warmups,
        samples,
        req_bytes,
        static_cast<std::uint64_t>(kPayloadBytes) * rounds,
        "",
    };
    w.prepare = [rounds, shared_payload](std::string& err) -> std::unique_ptr<PreparedWorkload> {
        return make_zstd_prepared(rounds, !Compress, shared_payload, err);
    };
    w.setup_workers = setup_single_core_workers;
    w.run_slice = [](PreparedWorkload& base,
                     const std::vector<std::int32_t>& target_cores,
                     const PinFn&,
                     const std::atomic<bool>& cancel) -> SliceExecution {
        std::size_t last_size = 0U;
        std::string zstd_error;
        return run_single_core_rounds<ZstdPrepared>(
            base,
            target_cores,
            cancel,
            [&last_size, &zstd_error](ZstdPrepared& p, std::uint32_t) {
                if constexpr (Compress) {
                    const std::size_t csz = ZSTD_compressCCtx(p.cctx,
                                                              p.scratch_out.data(),
                                                              p.scratch_out.size(),
                                                              p.raw_payload->data(),
                                                              p.raw_payload->size(),
                                                              3);
                    if (ZSTD_isError(csz)) {
                        zstd_error = ZSTD_getErrorName(csz);
                        return false;
                    }
                    last_size = csz;
                } else {
                    const std::size_t dsz = ZSTD_decompressDCtx(p.dctx,
                                                                p.scratch_out.data(),
                                                                p.scratch_out.size(),
                                                                p.ref_compressed.data(),
                                                                p.ref_compressed.size());
                    if (ZSTD_isError(dsz) || dsz != p.raw_payload->size()) {
                        zstd_error = ZSTD_isError(dsz) ? ZSTD_getErrorName(dsz)
                                                       : "Unexpected decompressed size";
                        return false;
                    }
                    last_size = dsz;
                }
                return true;
            },
            [&last_size, &zstd_error](ZstdPrepared& p, SliceExecution& ex) {
                if (!zstd_error.empty()) {
                    ex.error_reason = zstd_error;
                    return;
                }
                if constexpr (Compress) {
                    p.last_compressed_size = last_size;
                    ex.actual_digest = "compressed_bytes:" + std::to_string(last_size);
                } else {
                    p.last_decompressed_size = last_size;
                    ex.actual_digest = "decompressed_bytes:" + std::to_string(last_size);
                }
                ex.ok = true;
                ex.work_completed = static_cast<std::uint64_t>(p.raw_payload->size()) * p.rounds;
            });
    };
    w.validate = [](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
        const auto& p = static_cast<const ZstdPrepared&>(base);
        if constexpr (Compress) {
            const std::string expected_tag =
                "compressed_bytes:" + std::to_string(p.last_compressed_size);
            if (ex.actual_digest != expected_tag || p.last_compressed_size == 0U) {
                return validate_digest_match(
                    p.expected_sha256, ex.actual_digest, "Zstd lossless round-trip SHA-256");
            }
            const std::size_t dsz = ZSTD_decompressDCtx(p.dctx,
                                                        p.verify_buf.data(),
                                                        p.verify_buf.size(),
                                                        p.scratch_out.data(),
                                                        p.last_compressed_size);
            if (ZSTD_isError(dsz) || dsz != p.raw_payload->size() ||
                std::memcmp(p.verify_buf.data(), p.raw_payload->data(), p.raw_payload->size()) != 0) {
                return validate_digest_match(
                    p.expected_sha256, "roundtrip_mismatch", "Zstd lossless round-trip mismatch");
            }
            return validate_digest_match(
                p.expected_sha256, p.expected_sha256, "Zstd lossless round-trip SHA-256");
        } else {
            const std::string expected_tag =
                "decompressed_bytes:" + std::to_string(p.raw_payload->size());
            if (ex.actual_digest != expected_tag || p.last_decompressed_size != p.raw_payload->size()) {
                return validate_digest_match(
                    p.expected_sha256, ex.actual_digest, "Zstd decompress lossless SHA-256");
            }
            if (std::memcmp(p.scratch_out.data(), p.raw_payload->data(), p.raw_payload->size()) != 0) {
                return validate_digest_match(
                    p.expected_sha256, "byte_mismatch", "Zstd decompressed bytes differ from source");
            }
            return validate_digest_match(
                p.expected_sha256, p.expected_sha256, "Zstd decompress lossless SHA-256");
        }
    };
    return w;
}

}  // namespace

std::string compiled_zstd_version() {
    return ZSTD_versionString();
}

std::string sha256_hex(const std::uint8_t* data, std::size_t len) {
    const auto d = sha256_raw(data, len);
    return bytes_to_hex(d.data(), d.size());
}

ValidationReport validate_digest_match(const std::string& expected,
                                       const std::string& actual,
                                       const std::string& detail) {
    ValidationReport rep{};
    rep.checked = true;
    rep.expected_digest = expected;
    rep.actual_digest = actual;
    rep.passed = (!expected.empty() && expected == actual);
    rep.detail = rep.passed ? detail : ("Mismatch: " + detail);
    return rep;
}

std::vector<CpuWorkloadOps> build_p0_cpu_suite(RunProfile profile,
                                               const std::vector<std::int32_t>& permitted_cores) {
    const std::uint32_t warmups = (profile == RunProfile::Quick) ? 1U : 2U;
    const std::uint32_t samples = (profile == RunProfile::Quick) ? 3U : 5U;
    const std::uint32_t scale = (profile == RunProfile::Quick) ? 1U : 2U;

    const std::size_t max_cores = permitted_cores.empty() ? 1U : permitted_cores.size();
    std::vector<CpuWorkloadOps> suite;

    {
        constexpr std::uint32_t kRounds = 4U;
        const std::uint32_t inner = 250000U * scale;
        const std::uint64_t ops = static_cast<std::uint64_t>(kRounds) * inner * kIntegerOpsPerIteration;
        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "cpu.int.single", "Integer ALU (1T)", "1.1", "seed:0x10203040", "int64", "scalar",
            "single_core", "GOPS", "iops", 1U, warmups, samples, kCpuSingleOverheadBytes, ops, "",
        };
        w.prepare = [inner](std::string&) -> std::unique_ptr<PreparedWorkload> {
            auto p = std::make_unique<IntegerPrepared>();
            p->rounds = kRounds;
            p->inner_iters = inner;
            p->expected_xor = compute_integer_single_reference(kRounds, inner);
            return p;
        };
        w.setup_workers = setup_single_core_workers;
        w.run_slice = [](PreparedWorkload& base,
                         const std::vector<std::int32_t>& target_cores,
                         const PinFn&,
                         const std::atomic<bool>& cancel) -> SliceExecution {
            std::uint64_t acc = 0ULL;
            return run_single_core_rounds<IntegerPrepared>(
                base,
                target_cores,
                cancel,
                [&acc](IntegerPrepared& p, std::uint32_t round) {
                    acc ^= kernel_integer_alu(0x10203040ULL + round, p.inner_iters);
                },
                [&acc](IntegerPrepared& p, SliceExecution& ex) {
                    ex.ok = true;
                    ex.work_completed =
                        static_cast<std::uint64_t>(p.rounds) * p.inner_iters * kIntegerOpsPerIteration;
                    ex.actual_digest = format_u64_hex_lower(acc);
                });
        };
        w.validate = [](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
            const auto& p = static_cast<const IntegerPrepared&>(base);
            return validate_digest_match(
                format_u64_hex_lower(p.expected_xor), ex.actual_digest, "64-bit integer checksum");
        };
        suite.push_back(std::move(w));
    }

    suite.push_back(make_scalar_fp_workload(
        ScalarFpParams{
            "cpu.fp32.single", "Scalar FP32 FMA (1T)", "fp32-fma-v2", "fp32", "scalar",
            16ULL, 0.05, "FP32 within tolerance", "FP32 validation mismatch",
        },
        kFp32Init,
        kFp32Add,
        kFp32Mul,
        [](std::uint32_t iterations, float seed_offset) {
            return kernel_fp32_scalar(iterations, seed_offset);
        },
        warmups,
        samples,
        scale));
    suite.push_back(make_scalar_fp_workload(
        ScalarFpParams{
            "cpu.fp64.single", "Scalar FP64 FMA (1T)", "fp64-fma-v2", "fp64", "scalar",
            16ULL, 1e-7, "FP64 within tolerance", "FP64 validation mismatch",
        },
        kFp64Init,
        kFp64Add,
        kFp64Mul,
        [](std::uint32_t iterations, double seed_offset) {
            return kernel_fp64_scalar(iterations, seed_offset);
        },
        warmups,
        samples,
        scale));
    suite.push_back(make_scalar_fp_workload(
        ScalarFpParams{
            "cpu.neon.single", "NEON SIMD FP32 (1T)", "neon-fp32-v2", "fp32", neon_backend_id(),
            32ULL, 0.1, "NEON FP32 within tolerance", "NEON FP32 validation mismatch",
        },
        kNeonInit,
        kNeonAdd,
        kFp32Mul,
        [](std::uint32_t iterations, float seed_offset) {
            return kernel_neon_fp32(iterations, seed_offset);
        },
        warmups,
        samples,
        scale));

    {
        constexpr std::size_t kPayloadBytes = 256U * 1024U;
        const std::uint32_t rounds = 4U * scale;
        const std::uint64_t total_bytes = static_cast<std::uint64_t>(kPayloadBytes) * rounds;
        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "cpu.sha256.single", "SHA-256 Hash (1T)", "1.0", "sha256-256k-v1", "bytes",
            "scalar_fips180_4", "single_core", "MiB/s", "bytes", 1U, warmups, samples,
            kPayloadBytes + 4096ULL, total_bytes, "",
        };
        w.prepare = [rounds](std::string&) -> std::unique_ptr<PreparedWorkload> {
            auto p = std::make_unique<Sha256Prepared>();
            p->rounds = rounds;
            p->payload = build_deterministic_compressible_payload(256U * 1024U);
            p->expected_digest = sha256_hex(p->payload.data(), p->payload.size());
            return p;
        };
        w.setup_workers = setup_single_core_workers;
        w.run_slice = [](PreparedWorkload& base,
                         const std::vector<std::int32_t>& target_cores,
                         const PinFn&,
                         const std::atomic<bool>& cancel) -> SliceExecution {
            std::string last;
            bool all_same = true;
            return run_single_core_rounds<Sha256Prepared>(
                base,
                target_cores,
                cancel,
                [&last, &all_same](Sha256Prepared& p, std::uint32_t round) {
                    asm volatile("" : : "r"(p.payload.data()) : "memory");
                    const std::string d = sha256_hex(p.payload.data(), p.payload.size());
                    if (round == 0U) {
                        last = d;
                    } else if (d != last) {
                        all_same = false;
                    }
                },
                [&last, &all_same](Sha256Prepared& p, SliceExecution& ex) {
                    ex.ok = all_same;
                    ex.work_completed = static_cast<std::uint64_t>(p.payload.size()) * p.rounds;
                    ex.actual_digest = all_same ? last : "round_mismatch";
                });
        };
        w.validate = [](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
            const auto& p = static_cast<const Sha256Prepared&>(base);
            return validate_digest_match(
                p.expected_digest, ex.actual_digest, "SHA-256 reference digest");
        };
        suite.push_back(std::move(w));
    }

    const auto zstd_payload = std::make_shared<SharedZstdPayload>();
    suite.push_back(make_zstd_single_workload<true>(zstd_payload, warmups, samples, scale));
    suite.push_back(make_zstd_single_workload<false>(zstd_payload, warmups, samples, scale));

    {
        constexpr std::size_t kN = 96U;
        const std::uint32_t rounds = 4U * scale;
        const std::uint64_t flops_per_mul = 2ULL * kN * kN * kN;
        const std::uint64_t total_flops = flops_per_mul * rounds;
        const std::uint64_t req_bytes = static_cast<std::uint64_t>(
            kN * kN * sizeof(float) * 4U + kCpuSingleOverheadBytes);
        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "cpu.matmul.single", "Blocked Matmul FP32 (1T)", "1.1", "matmul-96x96-v1", "fp32",
            "blocked_fp32", "single_core", "GFLOP/s", "flops", 1U, warmups, samples,
            req_bytes, total_flops, "",
        };
        w.prepare = [rounds](std::string&) -> std::unique_ptr<PreparedWorkload> {
            auto p = std::make_unique<MatmulPrepared>();
            p->n = kN;
            p->rounds = rounds;
            p->a.resize(kN * kN);
            p->b.resize(kN * kN);
            p->c.resize(kN * kN, 0.0f);
            p->c_ref.resize(kN * kN, 0.0f);
            for (std::size_t i = 0U; i < kN * kN; ++i) {
                p->a[i] = static_cast<float>((i % 17U) + 1U) * 0.01f;
                p->b[i] = static_cast<float>((i % 13U) + 1U) * 0.01f;
            }
            for (std::size_t k = 0U; k < kN; ++k) {
                for (std::size_t j = 0U; j < kN; ++j) {
                    p->c[j * kN + k] = p->b[k * kN + j];
                }
            }
            double s = 0.0;
            for (std::size_t i = 0U; i < kN; ++i) {
                for (std::size_t j = 0U; j < kN; ++j) {
                    double acc = 0.0;
                    for (std::size_t k = 0U; k < kN; ++k) {
                        acc += static_cast<double>(p->a[i * kN + k]) *
                               static_cast<double>(p->c[j * kN + k]);
                    }
                    p->c_ref[i * kN + j] = static_cast<float>(acc);
                    s += static_cast<double>(p->c_ref[i * kN + j]);
                }
            }
            p->expected_sum = s;
            return p;
        };
        w.setup_workers = setup_single_core_workers;
        w.run_slice = [](PreparedWorkload& base,
                         const std::vector<std::int32_t>& target_cores,
                         const PinFn&,
                         const std::atomic<bool>& cancel) -> SliceExecution {
            return run_single_core_rounds<MatmulPrepared>(
                base,
                target_cores,
                cancel,
                [](MatmulPrepared& p, std::uint32_t) {
                    asm volatile("" : : "r"(p.a.data()), "r"(p.b.data()), "r"(p.c.data()) : "memory");
                    kernel_matmul_fp32(p.a.data(), p.b.data(), p.c.data(), p.n);
                },
                [](MatmulPrepared& p, SliceExecution& ex) {
                    ex.ok = true;
                    ex.work_completed = 2ULL * p.n * p.n * p.n * p.rounds;
                    ex.actual_digest = "matmul_ready:" + std::to_string(p.n);
                });
        };
        w.validate = [](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
            const auto& p = static_cast<const MatmulPrepared&>(base);
            ValidationReport rep{};
            rep.checked = true;
            rep.expected_digest = format_fp_digest(p.expected_sum);
            if (ex.actual_digest != "matmul_ready:" + std::to_string(p.n)) {
                rep.actual_digest = ex.actual_digest;
                rep.passed = false;
                rep.detail = "Matmul execution digest mismatch";
                return rep;
            }
            double max_err = 0.0;
            double sum = 0.0;
            for (std::size_t i = 0U; i < p.c.size(); ++i) {
                sum += static_cast<double>(p.c[i]);
                max_err = std::max(max_err, static_cast<double>(std::abs(p.c[i] - p.c_ref[i])));
            }
            rep.actual_digest = format_fp_digest(sum);
            rep.passed = (max_err <= 1e-2) && std::isfinite(sum) &&
                         (std::abs(sum - p.expected_sum) <= 1.0);
            rep.detail = rep.passed ? "Matmul checksum within tolerance" : "Matmul validation mismatch";
            return rep;
        };
        suite.push_back(std::move(w));
    }

    const auto scaling_counts = build_scaling_thread_counts(max_cores);
    for (std::uint32_t tc : scaling_counts) {
        constexpr std::uint32_t kRounds = 2U;
        const std::uint32_t inner = 200000U * scale;
        const std::uint64_t flops_per_worker = static_cast<std::uint64_t>(kRounds) * inner * 32ULL;
        const std::uint64_t total_flops = flops_per_worker * tc;
        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "cpu.neon.mt." + std::to_string(tc) + "t",
            "NEON SIMD Scaling (" + std::to_string(tc) + "T)",
            "1.1",
            "neon-fp32-mt-v2",
            "fp32",
            neon_backend_id(),
            "fixed_per_worker",
            "GFLOP/s",
            "flops",
            tc,
            warmups,
            samples,
            static_cast<std::uint64_t>(tc) * kCpuWorkerStackOverheadBytes,
            total_flops,
            "cpu.neon.mt.fixed_per_worker",
        };
        w.prepare = [tc, inner](std::string& err) -> std::unique_ptr<PreparedWorkload> {
            auto p = std::make_unique<MultiCorePrepared>(tc);
            p->threads = tc;
            p->rounds = kRounds;
            p->inner_iters = inner;
            p->expected_worker_sums.resize(tc);
            double tot = 0.0;
            for (std::uint32_t t = 0U; t < tc; ++t) {
                const double ws = compute_geo_series_reference(
                    kNeonInit, kNeonAdd, kFp32Mul, kRounds, inner, t * kRounds);
                p->expected_worker_sums[t] = ws;
                tot += ws;
            }
            p->expected_total = tot;
            if (!p->pool.start(err)) {
                return nullptr;
            }
            return p;
        };
        w.setup_workers = setup_multicore_worker_pool;
        w.run_slice = [](PreparedWorkload& base,
                         const std::vector<std::int32_t>& target_cores,
                         const PinFn& pin_fn,
                         const std::atomic<bool>& cancel) -> SliceExecution {
            return run_multicore_persistent(
                base,
                target_cores,
                pin_fn,
                cancel,
                [](MultiCorePrepared& p,
                   WorkerSlot& slot,
                   std::uint32_t index,
                   const std::atomic<bool>& cancel_flag) {
                    double sum = 0.0;
                    for (std::uint32_t round = 0U; round < p.rounds; ++round) {
                        if (cancel_flag.load(std::memory_order_relaxed)) break;
                        sum += kernel_neon_fp32(p.inner_iters,
                                                static_cast<float>(index * p.rounds + round) * 0.01f);
                    }
                    slot.fp_result = sum;
                },
                [](MultiCorePrepared& p, SliceExecution& ex) {
                    double total = 0.0;
                    for (std::uint32_t t = 0U; t < p.threads; ++t) {
                        total += p.slots[t].fp_result;
                    }
                    ex.ok = true;
                    ex.work_completed =
                        static_cast<std::uint64_t>(p.threads) * p.rounds * p.inner_iters * 32ULL;
                    ex.actual_digest = format_fp_digest(total);
                });
        };
        w.validate = [](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
            const auto& p = static_cast<const MultiCorePrepared&>(base);
            return validate_fp_tolerance(
                p.expected_total, 0.1 * static_cast<double>(kRounds * p.threads), ex.actual_digest,
                "Multi-core reduction within tolerance", "Multi-core reduction mismatch");
        };
        suite.push_back(std::move(w));
    }

    {
        const std::uint32_t tc = static_cast<std::uint32_t>(max_cores);
        constexpr std::uint32_t kRounds = 2U;
        const std::uint32_t inner = 200000U * scale;
        const std::uint64_t ops = static_cast<std::uint64_t>(tc) * kRounds * inner * kIntegerOpsPerIteration;
        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "cpu.int.mt.max", "Integer ALU (" + std::to_string(tc) + "T Max)", "1.1", "int-mt-v1",
            "int64", "scalar", "max_permitted_cores", "GOPS", "iops", tc, warmups, samples,
            static_cast<std::uint64_t>(tc) * kCpuWorkerStackOverheadBytes, ops, "",
        };
        w.prepare = [tc, inner](std::string& err) -> std::unique_ptr<PreparedWorkload> {
            auto p = std::make_unique<MultiCorePrepared>(tc);
            p->threads = tc;
            p->rounds = kRounds;
            p->inner_iters = inner;
            std::vector<std::uint64_t> seeds(tc * kRounds, 0ULL);
            for (std::uint32_t t = 0U; t < tc; ++t) {
                for (std::uint32_t r = 0U; r < kRounds; ++r) {
                    seeds[t * kRounds + r] = 0x55AA0000ULL + t * 100ULL + r;
                }
            }
            const auto chain_results = compute_integer_reference_interleaved(seeds, inner);
            std::uint64_t red = 0ULL;
            for (std::uint32_t t = 0U; t < tc; ++t) {
                std::uint64_t worker_acc = 0ULL;
                for (std::uint32_t r = 0U; r < kRounds; ++r) {
                    worker_acc ^= chain_results[t * kRounds + r];
                }
                red ^= rotl64(worker_acc, static_cast<unsigned>(t & 63U));
            }
            p->expected_worker_int.push_back(red);
            if (!p->pool.start(err)) {
                return nullptr;
            }
            return p;
        };
        w.setup_workers = setup_multicore_worker_pool;
        w.run_slice = [](PreparedWorkload& base,
                         const std::vector<std::int32_t>& target_cores,
                         const PinFn& pin_fn,
                         const std::atomic<bool>& cancel) -> SliceExecution {
            return run_multicore_persistent(
                base,
                target_cores,
                pin_fn,
                cancel,
                [](MultiCorePrepared& p,
                   WorkerSlot& slot,
                   std::uint32_t index,
                   const std::atomic<bool>& cancel_flag) {
                    std::uint64_t sum = 0ULL;
                    for (std::uint32_t round = 0U; round < p.rounds; ++round) {
                        if (cancel_flag.load(std::memory_order_relaxed)) break;
                        sum ^= kernel_integer_alu(0x55AA0000ULL + index * 100ULL + round,
                                                  p.inner_iters);
                    }
                    slot.int_result = sum;
                },
                [](MultiCorePrepared& p, SliceExecution& ex) {
                    std::uint64_t red = 0ULL;
                    for (std::uint32_t t = 0U; t < p.threads; ++t) {
                        red ^= rotl64(p.slots[t].int_result, static_cast<unsigned>(t & 63U));
                    }
                    ex.ok = true;
                    ex.work_completed = static_cast<std::uint64_t>(p.threads) * p.rounds *
                                        p.inner_iters * kIntegerOpsPerIteration;
                    ex.actual_digest = format_u64_hex_lower(red);
                });
        };
        w.validate = [](const PreparedWorkload& base, const SliceExecution& ex) -> ValidationReport {
            const auto& p = static_cast<const MultiCorePrepared&>(base);
            return validate_digest_match(format_u64_hex_lower(p.expected_worker_int[0]),
                                         ex.actual_digest,
                                         "Multi-core integer reduction");
        };
        suite.push_back(std::move(w));
    }

    return suite;
}

}  // namespace kaibench::bench
