// Vectorized GPU output validation helpers (included from bench/gpu_workloads.cpp).
// The FP16->FP32 LUT is generated at compile time with the same bit manipulation as
// fp16_bits_to_float32, so lookups are bit-exact for normals, subnormals, inf and NaN.

namespace gpu_validation {

constexpr std::uint32_t fp16_to_fp32_bits_scalar(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    const std::uint32_t exp = (h >> 10U) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t out = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            out = sign;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 127U - 14U;
            while ((m & 0x0400U) == 0U) {
                m <<= 1U;
                --e;
            }
            m &= 0x03FFU;
            out = sign | (e << 23U) | (m << 13U);
        }
    } else if (exp == 0x1FU) {
        out = sign | 0x7F800000U | (mant << 13U);
    } else {
        out = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
    }
    return out;
}

struct Fp16Lut {
    std::array<std::uint32_t, 65536U> table{};

    constexpr Fp16Lut() {
        for (std::uint32_t i = 0U; i < 65536U; ++i) {
            table[i] = fp16_to_fp32_bits_scalar(static_cast<std::uint16_t>(i));
        }
    }
};

inline constexpr Fp16Lut kFp16ToFp32Lut{};

inline float fp16_lookup(std::uint16_t h) noexcept {
    return std::bit_cast<float>(kFp16ToFp32Lut.table[h]);
}

// Vectorizable scan: returns mismatch count of periodic input vs reference pattern.
template <typename T>
inline std::size_t count_pattern_mismatches(const T* in, const T* ref_in, std::size_t elements, std::uint32_t period) noexcept {
    std::size_t mismatches = 0U;
    for (std::size_t i = 0U; i < elements; ++i) {
        mismatches += (in[i] != ref_in[i % period]) ? 1U : 0U;
    }
    return mismatches;
}

// Rare-path scalar search for the first nonfinite element, only run when the hot loop flagged one.
inline std::size_t find_first_nonfinite(const float* out_f, std::size_t elements) noexcept {
    for (std::size_t i = 0U; i < elements; ++i) {
        if (!std::isfinite(out_f[i])) {
            return i;
        }
    }
    return static_cast<std::size_t>(-1);
}

inline std::size_t find_first_nonfinite_fp16(const std::uint16_t* out_h, std::size_t elements) noexcept {
    for (std::size_t i = 0U; i < elements; ++i) {
        if (!std::isfinite(fp16_lookup(out_h[i]))) {
            return i;
        }
    }
    return static_cast<std::size_t>(-1);
}

// Vectorizable max-|out - ref[slot]| scan over 100% of elements.
// Only valid once inputs are confirmed periodic (see count_pattern_mismatches).
inline double scan_max_abs_error_fp32(const float* out_f,
                                      const float* ref_out,
                                      std::size_t elements,
                                      std::uint32_t period,
                                      std::size_t& out_worst_idx,
                                      std::size_t& out_nonfinite_idx) noexcept {
    double max_err = 0.0;
    std::size_t worst = 0U;
    bool nonfinite_seen = false;
    std::uint32_t slot = 0U;
    for (std::size_t i = 0U; i < elements; ++i) {
        const float out_v = out_f[i];
        const float exp_v = ref_out[slot];
        slot = (slot + 1U == period) ? 0U : slot + 1U;
        if (!std::isfinite(out_v)) {
            nonfinite_seen = true;
            continue;
        }
        const double err = std::abs(static_cast<double>(out_v) - static_cast<double>(exp_v));
        if (err > max_err) {
            max_err = err;
            worst = i;
        }
    }
    out_worst_idx = worst;
    out_nonfinite_idx = nonfinite_seen ? find_first_nonfinite(out_f, elements) : static_cast<std::size_t>(-1);
    return max_err;
}

// FP16 variant: LUT conversion replaces per-element bit manipulation.
inline double scan_max_abs_error_fp16(const std::uint16_t* out_h,
                                      const float* ref_out,
                                      std::size_t elements,
                                      std::uint32_t period,
                                      std::size_t& out_worst_idx,
                                      std::size_t& out_nonfinite_idx) noexcept {
    double max_err = 0.0;
    std::size_t worst = 0U;
    bool nonfinite_seen = false;
    std::uint32_t slot = 0U;
    for (std::size_t i = 0U; i < elements; ++i) {
        const float out_v = fp16_lookup(out_h[i]);
        const float exp_v = ref_out[slot];
        slot = (slot + 1U == period) ? 0U : slot + 1U;
        if (!std::isfinite(out_v)) {
            nonfinite_seen = true;
            continue;
        }
        const double err = std::abs(static_cast<double>(out_v) - static_cast<double>(exp_v));
        if (err > max_err) {
            max_err = err;
            worst = i;
        }
    }
    out_worst_idx = worst;
    out_nonfinite_idx =
        nonfinite_seen ? find_first_nonfinite_fp16(out_h, elements) : static_cast<std::size_t>(-1);
    return max_err;
}

// Bandwidth scan: expected value is affine in the input, vectorizes to a streaming loop.
inline double scan_max_abs_error_affine(const float* in_f,
                                        const float* out_f,
                                        std::size_t float_count,
                                        float delta,
                                        std::size_t& out_worst_idx,
                                        std::size_t& out_nonfinite_idx) noexcept {
    double max_err = 0.0;
    std::size_t worst = 0U;
    bool nonfinite_seen = false;
    for (std::size_t i = 0U; i < float_count; ++i) {
        const float out_v = out_f[i];
        if (!std::isfinite(out_v)) {
            nonfinite_seen = true;
            continue;
        }
        const double err =
            std::abs(static_cast<double>(out_v) - static_cast<double>(in_f[i] + delta));
        if (err > max_err) {
            max_err = err;
            worst = i;
        }
    }
    out_worst_idx = worst;
    out_nonfinite_idx = nonfinite_seen ? find_first_nonfinite(out_f, float_count) : static_cast<std::size_t>(-1);
    return max_err;
}

}  // namespace gpu_validation
