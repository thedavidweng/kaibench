#pragma once

#include "report/json_v1.hpp"
#include "platform/host_profile.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>
#include <deque>

namespace kaibench::report::detail {

inline constexpr std::uint64_t fnv1a_hash(std::string_view key) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (const char ch : key) {
        h ^= static_cast<unsigned char>(ch);
        h *= 1099511628211ULL;
    }
    return h;
}

inline constexpr auto json_ws_lut = [] {
    std::array<bool, 256> lut{};
    lut[static_cast<unsigned char>(' ')] = true;
    lut[static_cast<unsigned char>('\t')] = true;
    lut[static_cast<unsigned char>('\n')] = true;
    lut[static_cast<unsigned char>('\r')] = true;
    return lut;
}();

inline constexpr auto json_control_lut = [] {
    std::array<bool, 256> lut{};
    for (std::size_t i = 0; i < 0x20U; ++i) {
        lut[i] = true;
    }
    return lut;
}();

// SWAR string scanner: finds the first byte in [p, end) that ends or escapes a JSON
// string token ('"', '\\', or a control byte < 0x20), eight bytes per step. The
// zero-byte probe can over-report on bytes >= 0x80 after a borrow, so hits are
// confirmed scalar before use; it never misses a true match.
inline const char* json_scan_string_special(const char* p, const char* end) noexcept {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    constexpr std::uint64_t ones = 0x0101010101010101ULL;
    constexpr std::uint64_t highs = 0x8080808080808080ULL;
    constexpr std::uint64_t quote_bits = 0x2222222222222222ULL;   // '"'
    constexpr std::uint64_t slash_bits = 0x5C5C5C5C5C5C5C5CULL;   // '\\'
    constexpr std::uint64_t top3 = 0xE0E0E0E0E0E0E0E0ULL;
    while (p + 8 <= end) {
        std::uint64_t x = 0;
        std::memcpy(&x, p, 8);
        const std::uint64_t quotes = x ^ quote_bits;
        const std::uint64_t slashes = x ^ slash_bits;
        const std::uint64_t ctrl = x & top3;
        const std::uint64_t zq = (quotes - ones) & ~quotes & highs;
        const std::uint64_t zs = (slashes - ones) & ~slashes & highs;
        const std::uint64_t zc = (ctrl - ones) & ~ctrl & highs;
        if ((zq | zs | zc) != 0ULL) {
            for (std::size_t i = 0; i < 8; ++i) {
                const unsigned char c = static_cast<unsigned char>(p[i]);
                if (c == '"' || c == '\\' || c < 0x20U) {
                    return p + i;
                }
            }
        }
        p += 8;
    }
#endif
    while (p < end) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (c == '"' || c == '\\' || c < 0x20U) {
            return p;
        }
        ++p;
    }
    return end;
}

using namespace kaibench::bench;
using namespace kaibench::platform;

inline const char* probe_status_str(ProbeStatus s) noexcept {
    switch (s) {
        case ProbeStatus::Ok:
            return "OK";
        case ProbeStatus::Unavailable:
            return "UNAVAILABLE";
        case ProbeStatus::Unsupported:
            return "UNSUPPORTED";
        case ProbeStatus::Failed:
            return "FAILED";
    }
    return "UNAVAILABLE";
}

inline bool parse_probe_status_strict(std::string_view s, ProbeStatus& out) noexcept {
    if (s == "OK") { out = ProbeStatus::Ok; return true; }
    if (s == "UNAVAILABLE") { out = ProbeStatus::Unavailable; return true; }
    if (s == "UNSUPPORTED") { out = ProbeStatus::Unsupported; return true; }
    if (s == "FAILED") { out = ProbeStatus::Failed; return true; }
    return false;
}

inline bool parse_profile_strict(std::string_view s, RunProfile& out) noexcept {
    if (s == "quick") { out = RunProfile::Quick; return true; }
    if (s == "standard") { out = RunProfile::Standard; return true; }
    return false;
}

inline bool parse_run_status_strict(std::string_view s, RunStatus& out) noexcept {
    if (s == "completed") { out = RunStatus::Completed; return true; }
    if (s == "partial") { out = RunStatus::Partial; return true; }
    if (s == "cancelled") { out = RunStatus::Cancelled; return true; }
    if (s == "failed") { out = RunStatus::Failed; return true; }
    return false;
}

inline bool parse_subtest_status_strict(std::string_view s, SubtestStatus& out) noexcept {
    if (s == "COMPLETED") { out = SubtestStatus::Completed; return true; }
    if (s == "SKIPPED_INSUFFICIENT_MEMORY") { out = SubtestStatus::SkippedInsufficientMemory; return true; }
    if (s == "SKIPPED_INSUFFICIENT_STORAGE") { out = SubtestStatus::SkippedInsufficientStorage; return true; }
    if (s == "SKIPPED_THERMAL_SENSOR_UNAVAILABLE") { out = SubtestStatus::SkippedThermalSensorUnavailable; return true; }
    if (s == "UNSUPPORTED") { out = SubtestStatus::Unsupported; return true; }
    if (s == "FAILED") { out = SubtestStatus::Failed; return true; }
    if (s == "CANCELLED") { out = SubtestStatus::Cancelled; return true; }
    if (s == "THERMAL_ABORT") { out = SubtestStatus::ThermalAbort; return true; }
    if (s == "disabled_pending_live_display_lifecycle") {
        out = SubtestStatus::DisabledPendingLiveDisplayLifecycle;
        return true;
    }
    return false;
}

inline const char* op_mode_id(OperationMode m) noexcept {
    switch (m) {
        case OperationMode::Handheld:
            return "handheld";
        case OperationMode::Docked:
            return "docked";
        case OperationMode::Unknown:
            return "unknown";
    }
    return "unknown";
}

inline bool parse_op_mode_strict(std::string_view s, OperationMode& out) noexcept {
    if (s == "handheld") { out = OperationMode::Handheld; return true; }
    if (s == "docked") { out = OperationMode::Docked; return true; }
    if (s == "unknown") { out = OperationMode::Unknown; return true; }
    return false;
}

inline const char* perf_mode_id(PerformanceMode m) noexcept {
    switch (m) {
        case PerformanceMode::Normal:
            return "normal";
        case PerformanceMode::Boost:
            return "boost";
        case PerformanceMode::Unknown:
            return "unknown";
    }
    return "unknown";
}

inline bool parse_perf_mode_strict(std::string_view s, PerformanceMode& out) noexcept {
    if (s == "normal") { out = PerformanceMode::Normal; return true; }
    if (s == "boost") { out = PerformanceMode::Boost; return true; }
    if (s == "unknown") { out = PerformanceMode::Unknown; return true; }
    return false;
}

inline bool parse_launch_context_kind_strict(std::string_view s, LaunchContextKind& out) noexcept {
    if (s == "ns2_native") { out = LaunchContextKind::Ns2Native; return true; }
    if (s == "ns1_compat") { out = LaunchContextKind::Ns1Compat; return true; }
    if (s == "unknown") { out = LaunchContextKind::Unknown; return true; }
    return false;
}

inline bool is_valid_iso_utc(std::string_view iso) noexcept {
    if (iso.size() != 20U || iso[4] != '-' || iso[7] != '-' || iso[10] != 'T' ||
        iso[13] != ':' || iso[16] != ':' || iso[19] != 'Z') {
        return false;
    }
    for (std::size_t idx : {0U, 1U, 2U, 3U, 5U, 6U, 8U, 9U, 11U, 12U, 14U, 15U, 17U, 18U}) {
        if (iso[idx] < '0' || iso[idx] > '9') {
            return false;
        }
    }
    const auto d2 = [&](std::size_t off) -> int {
        return (iso[off] - '0') * 10 + (iso[off + 1U] - '0');
    };
    const int mo = d2(5U);
    const int day = d2(8U);
    const int hr = d2(11U);
    const int mi = d2(14U);
    const int sec = d2(17U);
    return mo >= 1 && mo <= 12 && day >= 1 && day <= 31 &&
           hr >= 0 && hr <= 23 && mi >= 0 && mi <= 59 && sec >= 0 && sec <= 60;
}

inline bool is_valid_hex64(std::string_view s) noexcept {
    if (s.size() != 18U || s[0] != '0' || (s[1] != 'x' && s[1] != 'X')) {
        return false;
    }
    for (std::size_t i = 2U; i < s.size(); ++i) {
        const char c = s[i];
        const bool is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!is_hex) return false;
    }
    return true;
}

inline bool is_canonical_result_unit(std::string_view u) noexcept {
    return u == "ns" || u == "MiB/s" || u == "IOPS" || u == "files/s" || u == "GFLOP/s" || u == "GOPS" ||
           u == "MTris/s" || u == "MPix/s" || u == "MTex/s" || u == "FPS" || u == "KDraws/s";
}

inline bool is_valid_report_suite(std::string_view s) noexcept {
    return s == "cpu" || s == "memory" || s == "gpu" || s == "storage" || s == "storage_sweep" ||
           s == "stress" || s == "host_profile" || s == "full";
}

inline bool is_valid_subtest_suite(std::string_view s) noexcept {
    return s == "cpu" || s == "memory" || s == "gpu" || s == "storage" || s == "stress";
}

inline bool is_valid_timing_method_vk(std::string_view s) noexcept {
    return s == "vk_timestamp" || s == "wall_clock_fence";
}

inline const char* display_scaling_mode_id(DisplayScalingMode m) noexcept {
    switch (m) {
        case DisplayScalingMode::Native720p: return "native_720p";
        case DisplayScalingMode::Native1080p: return "native_1080p";
        case DisplayScalingMode::Upscaled720pTo1080p: return "upscaled_720p_to_1080p";
        case DisplayScalingMode::Custom: return "custom";
        case DisplayScalingMode::Unknown: return "unknown";
    }
    return "unknown";
}

inline DisplayScalingMode parse_display_scaling_mode(std::string_view s) noexcept {
    if (s == "native_720p") return DisplayScalingMode::Native720p;
    if (s == "native_1080p") return DisplayScalingMode::Native1080p;
    if (s == "upscaled_720p_to_1080p") return DisplayScalingMode::Upscaled720pTo1080p;
    if (s == "custom") return DisplayScalingMode::Custom;
    return DisplayScalingMode::Unknown;
}

inline const char* vk_device_type_id(gpu::VulkanDeviceType t) noexcept {
    switch (t) {
        case gpu::VulkanDeviceType::Other: return "other";
        case gpu::VulkanDeviceType::IntegratedGpu: return "integrated_gpu";
        case gpu::VulkanDeviceType::DiscreteGpu: return "discrete_gpu";
        case gpu::VulkanDeviceType::VirtualGpu: return "virtual_gpu";
        case gpu::VulkanDeviceType::Cpu: return "cpu";
        case gpu::VulkanDeviceType::Unknown: return "unknown";
    }
    return "unknown";
}

inline bool parse_vk_device_type_strict(std::string_view s, gpu::VulkanDeviceType& out) noexcept {
    if (s == "other") { out = gpu::VulkanDeviceType::Other; return true; }
    if (s == "integrated_gpu") { out = gpu::VulkanDeviceType::IntegratedGpu; return true; }
    if (s == "discrete_gpu") { out = gpu::VulkanDeviceType::DiscreteGpu; return true; }
    if (s == "virtual_gpu") { out = gpu::VulkanDeviceType::VirtualGpu; return true; }
    if (s == "cpu") { out = gpu::VulkanDeviceType::Cpu; return true; }
    if (s == "unknown") { out = gpu::VulkanDeviceType::Unknown; return true; }
    return false;
}

template <typename T>
inline void append_number(std::string& out, T value) {
    thread_local char buf[64];
    if constexpr (std::is_floating_point_v<T>) {
        const auto result = std::to_chars(buf, buf + sizeof(buf), value, std::chars_format::general, 12);
        out.append(buf, result.ptr);
    } else {
        const auto result = std::to_chars(buf, buf + sizeof(buf), value);
        out.append(buf, result.ptr);
    }
}

struct IntegerOutOfRange {
    const char* field;
};

template <class Target, class Source>
Target checked_integer(Source value, const char* field) {
    if (!std::in_range<Target>(value)) throw IntegerOutOfRange{field};
    return static_cast<Target>(value);
}

inline bool valid_program_id_text(std::string_view text) noexcept {
    if (text.size() != 18U || text[0] != '0' || text[1] != 'x') {
        return false;
    }
    for (std::size_t i = 2U; i < text.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(text[i]);
        const bool hex = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') ||
                         (ch >= 'A' && ch <= 'F');
        if (!hex) {
            return false;
        }
    }
    return true;
}


template <typename T>
inline bool validate_probe_value_invariant(const ProbeValue<T>& probe,
                                    const char* name,
                                    bool disallow_fixture_source,
                                    std::string& err) {
    if (probe.status == ProbeStatus::Ok) {
        if (!probe.value.has_value()) {
            err = std::string("OK probe missing value: ") + name;
            return false;
        }
    } else {
        if (probe.value.has_value()) {
            err = std::string("Non-OK probe must not carry a value: ") + name;
            return false;
        }
    }
    if (disallow_fixture_source && probe.source == "fixture") {
        err = std::string("Real report cannot use synthetic fixture probe source on ") + name;
        return false;
    }
    return true;
}

inline bool validate_structured_error_value(const StructuredError& se,
                                     const char* where,
                                     std::string& err) {
    if (se.domain.empty() || se.code.empty() || se.reason.empty()) {
        err = std::string("Structured error missing domain/code/reason in ") + where;
        return false;
    }
    return true;
}

// A parsed JSON number token, classified exactly like the legacy DOM parser:
// integers without a fraction/exponent are u64 (or i64 when negative), anything
// with a fraction or exponent is a finite double.
struct JsonNumber {
    bool is_float{false};
    double d{0.0};
    std::uint64_t u{0};
    std::int64_t i{0};

    [[nodiscard]] std::optional<double> as_double() const noexcept {
        if (is_float) return d;
        if (!neg_used) return static_cast<double>(u);
        return static_cast<double>(i);
    }
    [[nodiscard]] std::optional<std::uint64_t> as_u64() const noexcept {
        if (is_float) return std::nullopt;
        if (!neg_used) return u;
        return i >= 0 ? std::optional<std::uint64_t>(static_cast<std::uint64_t>(i)) : std::nullopt;
    }
    [[nodiscard]] std::optional<std::int64_t> as_i64() const noexcept {
        if (is_float) return std::nullopt;
        if (!neg_used) {
            return u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
                       ? std::optional<std::int64_t>(static_cast<std::int64_t>(u))
                       : std::nullopt;
        }
        return i;
    }
    bool neg_used{false};
};

// Zero-DOM streaming JSON cursor. Validates the full JSON grammar (duplicate
// keys, 64-deep nesting limit, string escapes with surrogate pairs, strict
// number grammar) while materializing nothing but the scalar the caller asks
// for; unknown subtrees are validated and skipped in place.
class JsonCursor {
public:
    explicit JsonCursor(std::string_view src) noexcept : s_(src) {}

    [[nodiscard]] const std::string& error() const noexcept { return err_; }
    [[nodiscard]] bool failed() const noexcept { return !err_.empty(); }

    bool fail(std::string msg) {
        if (err_.empty()) err_ = std::move(msg);
        return false;
    }

    void skip_ws() noexcept {
        const char* base = s_.data();
        while (pos_ < s_.size() && json_ws_lut[static_cast<unsigned char>(base[pos_])]) {
            ++pos_;
        }
    }

    // Peeks the next significant character, '\0' at end of input.
    [[nodiscard]] char peek() {
        skip_ws();
        return pos_ < s_.size() ? s_[pos_] : '\0';
    }

    [[nodiscard]] bool at_end() {
        skip_ws();
        return pos_ >= s_.size();
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    // Reads an object key. Keys without escapes or control characters are returned as
    // zero-copy views into the source; escaped keys are decoded into stable storage.
    static inline std::uint64_t load_u64_unaligned(const char* p) noexcept {
        std::uint64_t v = 0;
        std::memcpy(&v, p, 8);
        return v;
    }

    // Schema keys repeat across repeated objects, so FNV-1a results are memoized by
    // content: a parallel-multiplication fingerprint selects a direct-mapped slot and
    // an exact string comparison guards reuse, keeping reuse semantically transparent.
    std::uint64_t memoized_key_hash(std::string_view key) {
        const std::size_t len = key.size();
        std::uint64_t fp = 0;
        if (len >= 8U) {
            const std::uint64_t first = load_u64_unaligned(key.data());
            const std::uint64_t last = load_u64_unaligned(key.data() + len - 8U);
            fp = (first * 0x9E3779B97F4A7C15ULL) ^ (last * 0xC2B2AE3D27D4EB4FULL) ^
                 (len * 0x165667B19E3779F9ULL);
        } else {
            std::uint64_t packed = 0;
            for (std::size_t i = 0; i < len; ++i) {
                packed |= static_cast<std::uint64_t>(static_cast<unsigned char>(key[i])) << (i * 8U);
            }
            fp = (packed * 0x9E3779B97F4A7C15ULL) ^ (len * 0x165667B19E3779F9ULL);
        }
        const std::size_t slot =
            static_cast<std::size_t>(fp ^ (fp >> 32U)) & (kKeyMemoSize - 1U);
        KeyMemoSlot& sl = key_memo_[slot];
        if (sl.fp == fp && sl.key.size() == len && sl.key.data() != nullptr && sl.key == key) {
            return sl.fnv;
        }
        const std::uint64_t h = fnv1a_hash(key);
        sl.key = key;
        sl.fp = fp;
        sl.fnv = h;
        return h;
    }

    bool read_key(std::string_view& key) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            return fail("Expected '\"'");
        }
        ++pos_;
        const char* base = s_.data();
        const std::size_t start = pos_;
        const char* stop = json_scan_string_special(base + pos_, base + s_.size());
        if (stop != base + s_.size() && *stop == '"') {
            key = std::string_view(base + start, static_cast<std::size_t>(stop - base) - start);
            pos_ = static_cast<std::size_t>(stop - base) + 1U;
            pending_key_hash_ = memoized_key_hash(key);
            key_hash_pending_ = true;
            return true;
        }
        key_buf_.clear();
        pos_ = start - 1U;
        key_hash_pending_ = false;
        if (!read_string(key_buf_)) {
            return false;
        }
        escaped_keys_.emplace_back(key_buf_);
        key = escaped_keys_.back();
        return true;
    }

    bool read_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            return fail("Expected '\"'");
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char* base = s_.data();
            const char* hit = json_scan_string_special(base + pos_, base + s_.size());
            out.append(base + pos_, static_cast<std::size_t>(hit - base) - pos_);
            pos_ = static_cast<std::size_t>(hit - base);
            if (pos_ >= s_.size()) {
                break;
            }
            const char c = s_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c != '\\') {
                return fail("Unescaped control character in JSON string");
            }
            if (pos_ >= s_.size()) {
                return fail("Unterminated escape");
            }
            const char esc = s_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    auto code = parse_hex_quad();
                    if (code && *code >= 0xD800U && *code <= 0xDBFFU &&
                        s_.substr(pos_, 2) == "\\u") {
                        pos_ += 2;
                        const auto low = parse_hex_quad();
                        if (low && *low >= 0xDC00U && *low <= 0xDFFFU) {
                            *code = 0x10000U + ((*code - 0xD800U) << 10U) + (*low - 0xDC00U);
                        }
                    }
                    if (!code || (*code >= 0xD800U && *code <= 0xDFFFU)) {
                        return fail("Invalid JSON Unicode escape");
                    }
                    if (*code <= 0x7FU) {
                        out.push_back(static_cast<char>(*code));
                    } else {
                        const unsigned tail = *code <= 0x7FFU ? 1U : (*code <= 0xFFFFU ? 2U : 3U);
                        const unsigned lead = tail == 1U ? 0xC0U : (tail == 2U ? 0xE0U : 0xF0U);
                        out.push_back(static_cast<char>(lead | (*code >> (6U * tail))));
                        for (unsigned i = tail; i > 0U; --i) {
                            out.push_back(static_cast<char>(0x80U | ((*code >> (6U * (i - 1U))) & 0x3FU)));
                        }
                    }
                    break;
                }
                default:
                    return fail("Unknown escape sequence");
            }
        }
        return fail("Unterminated string");
    }

    bool read_number(JsonNumber& out) {
        skip_ws();
        const auto digit = [&] { return pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9'; };
        const auto digits = [&] {
            const auto start = pos_;
            while (digit()) ++pos_;
            return pos_ != start;
        };
        const auto invalid_number = [&] { return fail("Invalid JSON number"); };
        const std::size_t start = pos_;
        if (pos_ >= s_.size() || (s_[pos_] != '-' && !digit())) {
            return invalid_number();
        }
        const bool is_neg = s_[pos_] == '-';
        if (is_neg) ++pos_;
        if (!digit()) return invalid_number();
        if (s_[pos_] == '0') {
            ++pos_;
            if (digit()) return invalid_number();
        } else {
            digits();
        }

        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (!digits()) return invalid_number();
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (!digits()) return invalid_number();
        }
        const char* first = s_.data() + start;
        const char* last = s_.data() + pos_;
        out.is_float = is_float;
        out.neg_used = is_neg;
        if (is_float) {
            double val = 0.0;
            const auto result = std::from_chars(first, last, val, std::chars_format::general);
            if (result.ec == std::errc::result_out_of_range && result.ptr == last) {
                const char* exponent_pos = nullptr;
                const char* decimal_pos = nullptr;
                for (const char* p = first; p != last; ++p) {
                    if (*p == 'e' || *p == 'E') exponent_pos = p;
                    if (*p == '.') decimal_pos = p;
                }
                long long decimal_exponent = 0;
                const char* mantissa_end = exponent_pos == nullptr ? last : exponent_pos;
                const char* digitp = first + (is_neg ? 1 : 0);
                while (digitp != mantissa_end && (*digitp == '0' || *digitp == '.')) ++digitp;
                if (digitp != mantissa_end) {
                    if (decimal_pos != nullptr && digitp < decimal_pos) {
                        decimal_exponent = decimal_pos - digitp - 1;
                    } else if (decimal_pos != nullptr && digitp > decimal_pos) {
                        decimal_exponent = -(digitp - decimal_pos);
                    } else {
                        decimal_exponent = mantissa_end - digitp - 1;
                    }
                }
                if (exponent_pos != nullptr) {
                    const char* exp_digit = exponent_pos + 1;
                    bool exponent_negative = false;
                    if (exp_digit != last && (*exp_digit == '+' || *exp_digit == '-')) {
                        exponent_negative = *exp_digit == '-';
                        ++exp_digit;
                    }
                    long long explicit_exponent = 0;
                    for (; exp_digit != last; ++exp_digit) {
                        if (explicit_exponent < 1000000) {
                            explicit_exponent = explicit_exponent * 10 + (*exp_digit - '0');
                        }
                    }
                    decimal_exponent += exponent_negative ? -explicit_exponent : explicit_exponent;
                }
                if (decimal_exponent < 0) {
                    out.d = is_neg ? -0.0 : 0.0;
                    return true;
                }
            }
            if (result.ec != std::errc{} || result.ptr != last || !std::isfinite(val)) {
                return fail("Invalid floating point JSON number");
            }
            out.d = val;
        } else if (is_neg) {
            std::int64_t val = 0;
            const auto result = std::from_chars(first, last, val, 10);
            if (result.ec != std::errc{} || result.ptr != last) {
                return fail("Invalid signed integer JSON number");
            }
            out.i = val;
        } else {
            std::uint64_t val = 0;
            const auto result = std::from_chars(first, last, val, 10);
            if (result.ec != std::errc{} || result.ptr != last) {
                return fail("Invalid unsigned integer JSON number");
            }
            out.u = val;
        }
        return true;
    }

    // Consumes the literal `null`; returns true when the next token was null.
    bool try_null() {
        skip_ws();
        if (pos_ + 4 <= s_.size() && s_[pos_] == 'n' && s_[pos_ + 1] == 'u' &&
            s_[pos_ + 2] == 'l' && s_[pos_ + 3] == 'l') {
            pos_ += 4;
            return true;
        }
        return false;
    }

    bool read_bool(bool& out) {
        skip_ws();
        if (s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out = true;
            return true;
        }
        if (s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out = false;
            return true;
        }
        return fail(std::string("Unexpected character in JSON: ") + (pos_ < s_.size() ? s_[pos_] : '?'));
    }

    // Hash of the key most recently yielded by next_key(); used for schema dispatch.
    [[nodiscard]] std::uint64_t last_key_hash() const noexcept {
        return last_key_hash_;
    }

    // Object iteration: begin_object() consumes '{'; next_key() yields each
    // decoded key with the cursor positioned at its value, returning false
    // after '}'. Duplicate keys are rejected here.
    bool begin_object() {
        if (!consume('{')) {
            return fail("Expected '{'");
        }
        if (depth_ >= 64) {
            return fail("JSON exceeds the nesting limit");
        }
        ++depth_;
        object_frames_.emplace_back(seen_keys_.size());
        empty_check_ = true;
        return true;
    }

    bool next_key(std::string_view& key) {
        skip_ws();
        if (empty_check_) {
            empty_check_ = false;
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                end_container();
                return false;
            }
        } else {
            if (consume('}')) {
                end_container();
                return false;
            }
            if (!consume(',')) {
                return fail("Expected ',' or '}' in object");
            }
        }
        empty_check_ = false;
        skip_ws();
        if (!read_key(key)) {
            return false;
        }
        if (!consume(':')) {
            return fail("Expected ':' after object key");
        }
        const std::uint64_t h = key_hash_pending_ ? pending_key_hash_ : hash_key(key);
        last_key_hash_ = h;
        key_hash_pending_ = false;
        if (key_seen_or_insert(key, h)) {
            return fail("Duplicate key in JSON object");
        }
        return true;
    }

    bool begin_array() {
        if (!consume('[')) {
            return fail("Expected '['");
        }
        if (depth_ >= 64) {
            return fail("JSON exceeds the nesting limit");
        }
        ++depth_;
        empty_check_ = true;
        array_stack_.push_back(true);
        return true;
    }

    bool next_elem(bool& more) {
        skip_ws();
        if (empty_check_) {
            empty_check_ = false;
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                end_array();
                more = false;
                return true;
            }
        } else {
            if (consume(']')) {
                end_array();
                more = false;
                return true;
            }
            if (!consume(',')) {
                return fail("Expected ',' or ']' in array");
            }
        }
        empty_check_ = false;
        more = true;
        return true;
    }

    // Validates a string token without materializing it (scan only).
    bool skip_string() {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            return fail("Expected '\"'");
        }
        ++pos_;
        while (pos_ < s_.size()) {
            const char* base = s_.data();
            const char* hit = json_scan_string_special(base + pos_, base + s_.size());
            pos_ = static_cast<std::size_t>(hit - base);
            if (pos_ >= s_.size()) {
                break;
            }
            const char ch = s_[pos_];
            if (ch == '"') {
                ++pos_;
                return true;
            }
            if (ch != '\\') {
                return fail("Unescaped control character in JSON string");
            }
            ++pos_;
            if (pos_ >= s_.size()) {
                return fail("Unterminated escape");
            }
            const char esc = s_[pos_++];
            switch (esc) {
                case '"':
                case '\\':
                case '/':
                case 'b':
                case 'f':
                case 'n':
                case 'r':
                case 't':
                    break;
                case 'u': {
                    auto code = parse_hex_quad();
                    if (code && *code >= 0xD800U && *code <= 0xDBFFU &&
                        s_.substr(pos_, 2) == "\\u") {
                        pos_ += 2;
                        const auto low = parse_hex_quad();
                        if (low && *low >= 0xDC00U && *low <= 0xDFFFU) {
                            *code = 0x10000U + ((*code - 0xD800U) << 10U) + (*low - 0xDC00U);
                        }
                    }
                    if (!code || (*code >= 0xD800U && *code <= 0xDFFFU)) {
                        return fail("Invalid JSON Unicode escape");
                    }
                    break;
                }
                default:
                    return fail("Unknown escape sequence");
            }
        }
        return fail("Unterminated string");
    }

    // Validates and skips any JSON value in place; used for unknown keys.
    bool skip_value() {
        skip_ws();
        if (pos_ >= s_.size()) {
            return fail("Unexpected end of JSON");
        }
        const char ch = s_[pos_];
        if ((depth_ >= 64) && (ch == '{' || ch == '[')) {
            return fail("JSON exceeds the nesting limit");
        }
        if (ch == '{') {
            if (!begin_object()) return false;
            std::string_view key;
            while (true) {
                const bool has_key = next_key(key);
                if (failed()) return false;
                if (!has_key) break;
                if (!skip_value()) return false;
            }
            return true;
        }
        if (ch == '[') {
            if (!begin_array()) return false;
            while (true) {
                bool more = false;
                if (!next_elem(more)) return false;
                if (!more) break;
                if (!skip_value()) return false;
            }
            return true;
        }
        if (ch == '"') {
            return skip_string();
        }
        if (ch == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return true;
        }
        if (ch == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return true;
        }
        if (ch == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return true;
        }
        if (ch == '-' || (ch >= '0' && ch <= '9')) {
            JsonNumber num{};
            return read_number(num);
        }
        return fail(std::string("Unexpected character in JSON: ") + ch);
    }

private:
    bool fail2() { return false; }

    void end_container() noexcept {
        --depth_;
        if (!object_frames_.empty()) {
            const std::size_t frame_start = object_frames_.back().start;
            seen_keys_.resize(frame_start);
            object_frames_.pop_back();
        }
        empty_check_ = false;
    }

    void end_array() noexcept {
        --depth_;
        if (!array_stack_.empty()) array_stack_.pop_back();
        empty_check_ = false;
    }

    [[nodiscard]] static std::uint64_t hash_key(std::string_view key) noexcept {
        return fnv1a_hash(key);
    }

    struct ObjectKeyFrame {
        explicit ObjectKeyFrame(std::size_t frame_start) : start(frame_start) {}

        std::size_t start{0};
        std::size_t count{0};
        bool use_table{false};
        std::uint64_t bloom{0};
        std::array<std::uint32_t, 64> slots;
    };

    static constexpr std::uint32_t kEmptyKeySlot = 0xFFFFFFFFU;
    static constexpr std::size_t kKeyTableLinearMax = 8U;
    static constexpr std::size_t kKeyTableLoadMax = 44U;

    struct SeenKey {
        std::uint64_t hash;
        std::string_view key;
    };

    void insert_key_slot(ObjectKeyFrame& frame, std::size_t index) {
        constexpr std::size_t mask = 63U;
        std::size_t slot = static_cast<std::size_t>(seen_keys_[index].hash) & mask;
        while (frame.slots[slot] != kEmptyKeySlot) {
            slot = (slot + 1U) & mask;
        }
        frame.slots[slot] = static_cast<std::uint32_t>(index - frame.start);
    }

    bool key_seen_linear(const ObjectKeyFrame& frame, std::string_view key, std::uint64_t h) const {
        for (std::size_t i = frame.start; i < frame.start + frame.count; ++i) {
            if (seen_keys_[i].hash == h && seen_keys_[i].key == key) {
                return true;
            }
        }
        return false;
    }

    // Per-frame bloom filter short-circuits duplicate detection: a clear bit proves
    // absence without scanning, while a set bit falls through to the exact check.
    bool key_seen_or_insert(std::string_view key, std::uint64_t h) {
        ObjectKeyFrame& frame = object_frames_.back();
        const std::uint64_t bit = 1ULL << ((h >> 26U) & 63U);
        const bool bloom_hit = (frame.bloom & bit) != 0ULL;
        frame.bloom |= bit;
        if (!frame.use_table) {
            if (bloom_hit && key_seen_linear(frame, key, h)) {
                return true;
            }
            if (frame.count < kKeyTableLinearMax) {
                seen_keys_.push_back(SeenKey{h, key});
                ++frame.count;
                return false;
            }
            frame.slots.fill(kEmptyKeySlot);
            for (std::size_t i = frame.start; i < frame.start + frame.count; ++i) {
                insert_key_slot(frame, i);
            }
            frame.use_table = true;
        }
        if (frame.count >= kKeyTableLoadMax) {
            if (bloom_hit && key_seen_linear(frame, key, h)) {
                return true;
            }
            seen_keys_.push_back(SeenKey{h, key});
            ++frame.count;
            return false;
        }
        constexpr std::size_t mask = 63U;
        std::size_t slot = static_cast<std::size_t>(h) & mask;
        while (true) {
            const std::uint32_t slot_index = frame.slots[slot];
            if (slot_index == kEmptyKeySlot) {
                break;
            }
            const std::size_t existing = frame.start + slot_index;
            if (seen_keys_[existing].hash == h && seen_keys_[existing].key == key) {
                return true;
            }
            slot = (slot + 1U) & mask;
        }
        const std::size_t index = seen_keys_.size();
        seen_keys_.push_back(SeenKey{h, key});
        frame.slots[slot] = static_cast<std::uint32_t>(index - frame.start);
        ++frame.count;
        return false;
    }

    std::optional<unsigned> parse_hex_quad() {
        if (s_.size() - pos_ < 4U) return std::nullopt;
        unsigned code = 0;
        for (int i = 0; i < 4; ++i) {
            const char digit = s_[pos_++];
            code <<= 4U;
            if (digit >= '0' && digit <= '9') code |= static_cast<unsigned>(digit - '0');
            else if (digit >= 'a' && digit <= 'f') code |= static_cast<unsigned>(digit - 'a' + 10);
            else if (digit >= 'A' && digit <= 'F') code |= static_cast<unsigned>(digit - 'A' + 10);
            else return std::nullopt;
        }
        return code;
    }

    std::string_view s_;
    std::size_t pos_{0};
    unsigned depth_{0};
    std::string err_{};
    std::string key_buf_{};
    std::string scratch_{};
    struct KeyMemoSlot {
        std::string_view key{};
        std::uint64_t fp{0};
        std::uint64_t fnv{0};
    };
    static constexpr std::size_t kKeyMemoSize = 128U;

    std::vector<SeenKey> seen_keys_{};
    std::deque<std::string> escaped_keys_{};
    std::vector<ObjectKeyFrame> object_frames_{};
    std::array<KeyMemoSlot, 128U> key_memo_{};
    std::vector<bool> array_stack_{};
    bool empty_check_{false};
    std::uint64_t last_key_hash_{0};
    std::uint64_t pending_key_hash_{0};
    bool key_hash_pending_{false};
};

}  // namespace kaibench::report::detail
