#pragma once

// Span rasterization helpers shared by the Canvas shape fillers: paired-pixel
// word fills for opaque interior spans and exact integer floor-division /
// integer-square-root utilities used to classify circle scanline spans
// without per-pixel 64-bit distance bounds.

#include <cstdint>
#include <cstring>

namespace kaibench::ui::detail {

// Paired stores through a may-alias type keep the fill a single instruction per
// pair even in unoptimized builds, where a fixed-size memcpy still emits a call.
using WordPair = std::uint64_t __attribute__((may_alias));

/// Writes packed to row[x0, x1) using paired 64-bit stores where alignment permits.
inline void fill_span_words(std::uint32_t* row,
                            std::int32_t x0,
                            std::int32_t x1,
                            std::uint32_t packed) noexcept {
    std::uint32_t* p = row + x0;
    std::uint32_t* const end = row + x1;
    if (p >= end) {
        return;
    }
    const std::uint64_t pair = (static_cast<std::uint64_t>(packed) << 32U) |
                               static_cast<std::uint64_t>(packed);
    if ((reinterpret_cast<std::uintptr_t>(p) & 7U) != 0U && p + 1 < end) {
        // Align to 8 bytes with a single head pixel when the span is long enough
        // to benefit; short misaligned spans stay scalar.
        *p++ = packed;
    }
    if ((reinterpret_cast<std::uintptr_t>(p) & 7U) == 0U) {
        while (p + 2 <= end) {
            *reinterpret_cast<WordPair*>(p) = pair;
            p += 2;
        }
    }
    while (p < end) {
        *p++ = packed;
    }
}


inline std::uint32_t div255_round(std::uint32_t t) noexcept {
    return ((t + 128U) + ((t + 127U) >> 8U)) >> 8U;
}

inline std::uint32_t blend_uncovered_word(std::uint32_t dst_px,
                                          std::uint32_t src_rb,
                                          std::uint32_t src_g,
                                          std::uint32_t eff_alpha) noexcept {
    const std::uint32_t inv = 255U - eff_alpha;
    std::uint32_t rb = (dst_px & 0x00FF00FFU) * inv + src_rb * eff_alpha;
    rb = (rb + 0x00800080U) + (((rb + 0x007F007FU) >> 8U) & 0x00FF00FFU);
    rb = (rb >> 8U) & 0x00FF00FFU;
    const std::uint32_t g = div255_round(((dst_px >> 8U) & 0xFFU) * inv + src_g * eff_alpha);
    return 0xFF000000U | rb | (g << 8U);
}

/// floor(a / 8) for any sign of a.
inline std::int64_t floor_div8(std::int64_t a) noexcept {
    const std::int64_t q = a / 8;
    return (a % 8 != 0 && a < 0) ? q - 1 : q;
}

/// ceil(a / 8) for any sign of a.
inline std::int64_t ceil_div8(std::int64_t a) noexcept {
    return floor_div8(a + 7);
}

/// Exact integer floor square root for non-negative v (values here are exact in double).
inline std::int64_t isqrt_floor(std::int64_t v) noexcept {
    if (v <= 0) {
        return 0;
    }
    std::int64_t rest = v;
    std::int64_t root = 0;
    std::int64_t bit = 1LL << 30;
    while (bit > rest) {
        bit >>= 2;
    }
    while (bit != 0) {
        if (rest >= root + bit) {
            rest -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    return root;
}

}  // namespace kaibench::ui::detail
