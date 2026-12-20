#if defined(__x86_64__) && defined(__GNUC__)
#define KAIBENCH_STORAGE_PATTERN_SSE41 1
#endif

#if defined(KAIBENCH_STORAGE_PATTERN_SSE41)
[[gnu::target("sse4.1")]] inline void fill_storage_pattern16_sse41(std::uint8_t* out,
                                                                   std::uint32_t base) noexcept {
    const __m128i mult = _mm_set1_epi32(static_cast<int>(2654435761U));
    const __m128i pack = _mm_setr_epi8(
        0, 4, 8, 12, static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80));
    __m128i lanes[4];
    for (int k = 0; k < 4; ++k) {
        const __m128i idx = _mm_add_epi32(
            _mm_set1_epi32(static_cast<int>(base)),
            _mm_setr_epi32(k * 4, k * 4 + 1, k * 4 + 2, k * 4 + 3));
        const __m128i words = _mm_srli_epi32(_mm_mullo_epi32(idx, mult), 24);
        lanes[k] = _mm_shuffle_epi8(words, pack);
    }
    const __m128i lo = _mm_unpacklo_epi32(lanes[0], lanes[1]);
    const __m128i hi = _mm_unpacklo_epi32(lanes[2], lanes[3]);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_unpacklo_epi64(lo, hi));
}
[[gnu::target("sse4.1")]] inline std::size_t fill_storage_pattern_sse41(std::uint8_t* out,
                                                                            std::size_t len) noexcept {
    const __m128i mult = _mm_set1_epi32(static_cast<int>(2654435761U));
    const __m128i step = _mm_set1_epi32(static_cast<int>(2654435761U * 16U));
    const __m128i pack = _mm_setr_epi8(
        0, 4, 8, 12, static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80),
        static_cast<char>(0x80), static_cast<char>(0x80), static_cast<char>(0x80));
    __m128i products[4];
    for (int k = 0; k < 4; ++k) {
        products[k] = _mm_mullo_epi32(_mm_setr_epi32(k * 4, k * 4 + 1, k * 4 + 2, k * 4 + 3), mult);
    }
    std::size_t i = 0U;
    for (; i + 16U <= len; i += 16U) {
        __m128i lanes[4];
        for (int k = 0; k < 4; ++k) {
            lanes[k] = _mm_shuffle_epi8(_mm_srli_epi32(products[k], 24), pack);
            products[k] = _mm_add_epi32(products[k], step);
        }
        const __m128i lo = _mm_unpacklo_epi32(lanes[0], lanes[1]);
        const __m128i hi = _mm_unpacklo_epi32(lanes[2], lanes[3]);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), _mm_unpacklo_epi64(lo, hi));
    }
    return i;
}

#endif

#if defined(__aarch64__)
inline void fill_storage_pattern16_neon(std::uint8_t* out, std::uint32_t base) noexcept {
    const uint32x4_t mult = vdupq_n_u32(2654435761U);
    uint16x4_t narrow[4];
    for (int k = 0; k < 4; ++k) {
        const uint32x4_t idx = {
            base + static_cast<std::uint32_t>(k * 4),
            base + static_cast<std::uint32_t>(k * 4 + 1),
            base + static_cast<std::uint32_t>(k * 4 + 2),
            base + static_cast<std::uint32_t>(k * 4 + 3),
        };
        narrow[k] = vmovn_u32(vshrq_n_u32(vmulq_u32(idx, mult), 24));
    }
    const uint16x8_t lo16 = vcombine_u16(narrow[0], narrow[1]);
    const uint16x8_t hi16 = vcombine_u16(narrow[2], narrow[3]);
    const uint8x8_t lo8 = vmovn_u16(lo16);
    const uint8x8_t hi8 = vmovn_u16(hi16);
    vst1q_u8(out, vcombine_u8(lo8, hi8));
}
inline std::size_t fill_storage_pattern_neon(std::uint8_t* out, std::size_t len) noexcept {
    const uint32x4_t mult = vdupq_n_u32(2654435761U);
    const uint32x4_t step = vdupq_n_u32(2654435761U * 16U);
    uint32x4_t products[4];
    for (int k = 0; k < 4; ++k) {
        const uint32x4_t idx = {
            static_cast<std::uint32_t>(k * 4),
            static_cast<std::uint32_t>(k * 4 + 1),
            static_cast<std::uint32_t>(k * 4 + 2),
            static_cast<std::uint32_t>(k * 4 + 3),
        };
        products[k] = vmulq_u32(idx, mult);
    }
    std::size_t i = 0U;
    for (; i + 16U <= len; i += 16U) {
        uint16x4_t narrow[4];
        for (int k = 0; k < 4; ++k) {
            narrow[k] = vmovn_u32(vshrq_n_u32(products[k], 24));
            products[k] = vaddq_u32(products[k], step);
        }
        const uint16x8_t lo16 = vcombine_u16(narrow[0], narrow[1]);
        const uint16x8_t hi16 = vcombine_u16(narrow[2], narrow[3]);
        vst1q_u8(out + i, vcombine_u8(vmovn_u16(lo16), vmovn_u16(hi16)));
    }
    return i;
}
#endif

inline void fill_storage_pattern16(std::uint8_t* out, std::size_t base) noexcept {
    const auto base32 = static_cast<std::uint32_t>(base);
#if defined(KAIBENCH_STORAGE_PATTERN_SSE41)
    if (__builtin_cpu_supports("sse4.1")) {
        fill_storage_pattern16_sse41(out, base32);
        return;
    }
#elif defined(__aarch64__)
    fill_storage_pattern16_neon(out, base32);
    return;
#endif
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    std::uint64_t words[2] = {0ULL, 0ULL};
    for (std::size_t j = 0; j < 16U; ++j) {
        words[j >> 3U] |= static_cast<std::uint64_t>(storage_pattern_byte(base32 + j))
                          << ((j & 7U) * 8U);
    }
    std::memcpy(out, words, sizeof(words));
#else
    for (std::size_t j = 0; j < 16U; ++j) {
        out[j] = storage_pattern_byte(base32 + j);
    }
#endif
}

void fill_incompressible_pattern(std::uint8_t* buf, std::size_t len) noexcept {
    std::size_t i = 0U;
#if defined(KAIBENCH_STORAGE_PATTERN_SSE41)
    if (__builtin_cpu_supports("sse4.1")) {
        i = fill_storage_pattern_sse41(buf, len);
    }
#elif defined(__aarch64__)
    i = fill_storage_pattern_neon(buf, len);
#endif
    for (; i + 16U <= len; i += 16U) {
        fill_storage_pattern16(buf + i, i);
    }
    for (; i < len; ++i) {
        buf[i] = storage_pattern_byte(i);
    }
}
