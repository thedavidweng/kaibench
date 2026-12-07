#pragma once

#include "report/json_v1.hpp"
#include "platform/host_profile.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace kaibench::report::detail {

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
    char buf[64];
    if constexpr (std::is_floating_point_v<T>) {
        const auto result = std::to_chars(buf, buf + sizeof(buf), value, std::chars_format::general, 12);
        out.append(buf, result.ptr);
    } else {
        const auto result = std::to_chars(buf, buf + sizeof(buf), value);
        out.append(buf, result.ptr);
    }
}

struct JsonValue;
struct JsonObjectEntry;
using JsonArray = std::vector<JsonValue>;

class JsonObject {
public:
    using container_type = std::vector<JsonObjectEntry>;
    using iterator = container_type::iterator;
    using const_iterator = container_type::const_iterator;

    [[nodiscard]] iterator begin() noexcept;
    [[nodiscard]] const_iterator begin() const noexcept;
    [[nodiscard]] iterator end() noexcept;
    [[nodiscard]] const_iterator end() const noexcept;
    [[nodiscard]] iterator find(std::string_view key) noexcept;
    [[nodiscard]] const_iterator find(std::string_view key) const noexcept;
    std::pair<iterator, bool> emplace(std::string key, JsonValue value);

private:
    container_type entries_;
};

struct JsonValue {
    std::variant<std::nullptr_t, bool, double, std::uint64_t, std::int64_t, std::string, JsonArray, JsonObject>
        data{nullptr};

    [[nodiscard]] bool is_null() const noexcept {
        return std::holds_alternative<std::nullptr_t>(data);
    }
    [[nodiscard]] const JsonObject* as_obj() const noexcept {
        return std::get_if<JsonObject>(&data);
    }
    [[nodiscard]] const JsonArray* as_arr() const noexcept {
        return std::get_if<JsonArray>(&data);
    }
    [[nodiscard]] const std::string* as_str() const noexcept {
        return std::get_if<std::string>(&data);
    }
    [[nodiscard]] std::optional<bool> as_bool() const noexcept {
        if (const auto* b = std::get_if<bool>(&data)) return *b;
        return std::nullopt;
    }
    [[nodiscard]] std::optional<double> as_double() const noexcept {
        if (const auto* d = std::get_if<double>(&data)) return *d;
        if (const auto* u = std::get_if<std::uint64_t>(&data)) return static_cast<double>(*u);
        if (const auto* i = std::get_if<std::int64_t>(&data)) return static_cast<double>(*i);
        return std::nullopt;
    }
    [[nodiscard]] std::optional<std::uint64_t> as_u64() const noexcept {
        if (const auto* u = std::get_if<std::uint64_t>(&data)) return *u;
        if (const auto* i = std::get_if<std::int64_t>(&data)) {
            return *i >= 0 ? std::optional<std::uint64_t>(static_cast<std::uint64_t>(*i))
                           : std::nullopt;
        }
        return std::nullopt;
    }
    [[nodiscard]] std::optional<std::int64_t> as_i64() const noexcept {
        if (const auto* i = std::get_if<std::int64_t>(&data)) return *i;
        if (const auto* u = std::get_if<std::uint64_t>(&data);
            u && *u <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            return static_cast<std::int64_t>(*u);
        }
        return std::nullopt;
    }
};

struct JsonObjectEntry {
    std::string first;
    JsonValue second;
};

inline JsonObject::iterator JsonObject::begin() noexcept { return entries_.begin(); }
inline JsonObject::const_iterator JsonObject::begin() const noexcept { return entries_.begin(); }
inline JsonObject::iterator JsonObject::end() noexcept { return entries_.end(); }
inline JsonObject::const_iterator JsonObject::end() const noexcept { return entries_.end(); }
inline JsonObject::iterator JsonObject::find(std::string_view key) noexcept {
    return std::find_if(entries_.begin(), entries_.end(),
                        [&](const JsonObjectEntry& entry) { return entry.first == key; });
}
inline JsonObject::const_iterator JsonObject::find(std::string_view key) const noexcept {
    return std::find_if(entries_.begin(), entries_.end(),
                        [&](const JsonObjectEntry& entry) { return entry.first == key; });
}
inline std::pair<JsonObject::iterator, bool> JsonObject::emplace(std::string key, JsonValue value) {
    if (const auto existing = find(key); existing != end()) {
        return {existing, false};
    }
    entries_.emplace_back(std::move(key), std::move(value));
    return {std::prev(entries_.end()), true};
}


class JsonParser {
public:
    explicit JsonParser(std::string_view src) noexcept : s_(src) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err)) {
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            err = "Unexpected trailing content in JSON";
            return false;
        }
        return true;
    }

private:
    std::string_view s_;
    std::size_t pos_{0};

    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_value(JsonValue& out, std::string& err, unsigned depth = 0) {
        skip_ws();
        if (pos_ >= s_.size()) {
            err = "Unexpected end of JSON";
            return false;
        }
        const char ch = s_[pos_];
        if (depth >= 64 && (ch == '{' || ch == '[')) {
            err = "JSON exceeds the nesting limit";
            return false;
        }
        if (ch == '{') return parse_object(out, err, depth + 1);
        if (ch == '[') return parse_array(out, err, depth + 1);
        if (ch == '"') {
            std::string str;
            if (!parse_string(str, err)) return false;
            out.data = std::move(str);
            return true;
        }
        if (ch == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.data = true;
            return true;
        }
        if (ch == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.data = false;
            return true;
        }
        if (ch == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.data = nullptr;
            return true;
        }
        if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch))) {
            return parse_number(out, err);
        }
        err = std::string("Unexpected character in JSON: ") + ch;
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            err = "Expected '\"'";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const std::size_t chunk_start = pos_;
            while (pos_ < s_.size() && s_[pos_] != '"' && s_[pos_] != '\\' &&
                   static_cast<unsigned char>(s_[pos_]) >= 0x20U) {
                ++pos_;
            }
            out.append(s_.substr(chunk_start, pos_ - chunk_start));
            if (pos_ >= s_.size()) {
                break;
            }
            const char c = s_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c != '\\') {
                err = "Unescaped control character in JSON string";
                return false;
            }
            if (pos_ >= s_.size()) {
                err = "Unterminated escape";
                return false;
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
                        err = "Invalid JSON Unicode escape";
                        return false;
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
                    err = "Unknown escape sequence";
                    return false;
            }
        }
        err = "Unterminated string";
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

    bool parse_number(JsonValue& out, std::string& err) {
        const auto digit = [&] { return pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9'; };
        const auto digits = [&] {
            const auto start = pos_;
            while (digit()) ++pos_;
            return pos_ != start;
        };
        const auto invalid_number = [&] { err = "Invalid JSON number"; return false; };
        const std::size_t start = pos_;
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
                const char* digit = first + (is_neg ? 1 : 0);
                while (digit != mantissa_end && (*digit == '0' || *digit == '.')) ++digit;
                if (digit != mantissa_end) {
                    if (decimal_pos != nullptr && digit < decimal_pos) {
                        decimal_exponent = decimal_pos - digit - 1;
                    } else if (decimal_pos != nullptr && digit > decimal_pos) {
                        decimal_exponent = -(digit - decimal_pos);
                    } else {
                        decimal_exponent = mantissa_end - digit - 1;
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
                    out.data = is_neg ? -0.0 : 0.0;
                    return true;
                }
            }
            if (result.ec != std::errc{} || result.ptr != last || !std::isfinite(val)) {
                err = "Invalid floating point JSON number";
                return false;
            }
            out.data = val;
        } else if (is_neg) {
            std::int64_t val = 0;
            const auto result = std::from_chars(first, last, val, 10);
            if (result.ec != std::errc{} || result.ptr != last) {
                err = "Invalid signed integer JSON number";
                return false;
            }
            out.data = val;
        } else {
            std::uint64_t val = 0;
            const auto result = std::from_chars(first, last, val, 10);
            if (result.ec != std::errc{} || result.ptr != last) {
                err = "Invalid unsigned integer JSON number";
                return false;
            }
            out.data = val;
        }
        return true;
    }

    bool parse_array(JsonValue& out, std::string& err, unsigned depth) {
        if (!consume('[')) {
            err = "Expected '['";
            return false;
        }
        JsonArray arr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            out.data = std::move(arr);
            return true;
        }
        while (true) {
            JsonValue elem;
            if (!parse_value(elem, err, depth)) return false;
            arr.push_back(std::move(elem));
            if (consume(']')) {
                out.data = std::move(arr);
                return true;
            }
            if (!consume(',')) {
                err = "Expected ',' or ']' in array";
                return false;
            }
        }
    }

    bool parse_object(JsonValue& out, std::string& err, unsigned depth) {
        if (!consume('{')) {
            err = "Expected '{'";
            return false;
        }
        JsonObject obj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            out.data = std::move(obj);
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            if (!consume(':')) {
                err = "Expected ':' after object key";
                return false;
            }
            JsonValue val;
            if (!parse_value(val, err, depth)) return false;
            if (!obj.emplace(std::move(key), std::move(val)).second) {
                err = "Duplicate key in JSON object";
                return false;
            }
            if (consume('}')) {
                out.data = std::move(obj);
                return true;
            }
            if (!consume(',')) {
                err = "Expected ',' or '}' in object";
                return false;
            }
        }
    }
};

inline const JsonValue* find_key(const JsonObject& obj, std::string_view key) {
    const auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
}

struct IntegerOutOfRange {
    const char* field;
};

template <class Target, class Source>
Target checked_integer(Source value, const char* field) {
    if (!std::in_range<Target>(value)) throw IntegerOutOfRange{field};
    return static_cast<Target>(value);
}

inline bool require_str_field(const JsonObject& obj, const char* key, std::string& out, std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr) {
        err = std::string("Missing required string field: ") + key;
        return false;
    }
    const auto* s = v->as_str();
    if (s == nullptr) {
        err = std::string("Field must be a string: ") + key;
        return false;
    }
    out = *s;
    return true;
}

inline bool require_nonempty_str_field(const JsonObject& obj,
                                const char* key,
                                std::string& out,
                                std::string& err) {
    if (!require_str_field(obj, key, out, err)) return false;
    if (out.empty()) {
        err = std::string("Field must be non-empty: ") + key;
        return false;
    }
    return true;
}

inline bool require_bool_field(const JsonObject& obj, const char* key, bool& out, std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr) {
        err = std::string("Missing required boolean field: ") + key;
        return false;
    }
    const auto b = v->as_bool();
    if (!b.has_value()) {
        err = std::string("Field must be a boolean: ") + key;
        return false;
    }
    out = *b;
    return true;
}

inline bool require_u64_field(const JsonObject& obj,
                       const char* key,
                       std::uint64_t& out,
                       std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr) {
        err = std::string("Missing required uint64 field: ") + key;
        return false;
    }
    const auto u = v->as_u64();
    if (!u.has_value()) {
        err = std::string("Field must be a non-negative integer: ") + key;
        return false;
    }
    out = *u;
    return true;
}

inline bool require_u32_field(const JsonObject& obj,
                       const char* key,
                       std::uint32_t& out,
                       std::string& err) {
    std::uint64_t tmp = 0ULL;
    if (!require_u64_field(obj, key, tmp, err)) return false;
    out = checked_integer<std::uint32_t>(tmp, key);
    return true;
}

inline bool require_i32_field(const JsonObject& obj,
                       const char* key,
                       std::int32_t& out,
                       std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr) {
        err = std::string("Missing required int32 field: ") + key;
        return false;
    }
    const auto i = v->as_i64();
    if (!i.has_value()) {
        err = std::string("Field must be an integer: ") + key;
        return false;
    }
    out = checked_integer<std::int32_t>(*i, key);
    return true;
}

inline bool require_obj_field(const JsonObject& obj,
                       const char* key,
                       const JsonObject*& out,
                       std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr) {
        err = std::string("Missing required object field: ") + key;
        return false;
    }
    out = v->as_obj();
    if (out == nullptr) {
        err = std::string("Field must be an object: ") + key;
        return false;
    }
    return true;
}

inline bool require_arr_field(const JsonObject& obj,
                       const char* key,
                       const JsonArray*& out,
                       std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr) {
        err = std::string("Missing required array field: ") + key;
        return false;
    }
    out = v->as_arr();
    if (out == nullptr) {
        err = std::string("Field must be an array: ") + key;
        return false;
    }
    return true;
}

inline bool parse_opt_str_strict(const JsonObject& obj,
                          const char* key,
                          std::optional<std::string>& out,
                          std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr || v->is_null()) {
        out = std::nullopt;
        return true;
    }
    const auto* s = v->as_str();
    if (s == nullptr) {
        err = std::string("Field must be string or null: ") + key;
        return false;
    }
    out = *s;
    return true;
}

inline bool parse_opt_u64_strict(const JsonObject& obj,
                          const char* key,
                          std::optional<std::uint64_t>& out,
                          std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr || v->is_null()) {
        out = std::nullopt;
        return true;
    }
    const auto u = v->as_u64();
    if (!u.has_value()) {
        err = std::string("Field must be non-negative integer or null: ") + key;
        return false;
    }
    out = *u;
    return true;
}

inline bool parse_opt_u32_strict(const JsonObject& obj,
                          const char* key,
                          std::optional<std::uint32_t>& out,
                          std::string& err) {
    std::optional<std::uint64_t> tmp;
    if (!parse_opt_u64_strict(obj, key, tmp, err)) return false;
    if (tmp.has_value()) {
        out = checked_integer<std::uint32_t>(*tmp, key);
    } else {
        out = std::nullopt;
    }
    return true;
}

inline bool parse_opt_i32_strict(const JsonObject& obj,
                          const char* key,
                          std::optional<std::int32_t>& out,
                          std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr || v->is_null()) {
        out = std::nullopt;
        return true;
    }
    const auto i = v->as_i64();
    if (!i.has_value()) {
        err = std::string("Field must be integer or null: ") + key;
        return false;
    }
    out = checked_integer<std::int32_t>(*i, key);
    return true;
}

inline bool parse_opt_double_strict(const JsonObject& obj,
                             const char* key,
                             std::optional<double>& out,
                             std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr || v->is_null()) {
        out = std::nullopt;
        return true;
    }
    const auto d = v->as_double();
    if (!d.has_value() || !std::isfinite(*d)) {
        err = std::string("Field must be finite number or null: ") + key;
        return false;
    }
    out = *d;
    return true;
}

inline bool parse_opt_bool_strict(const JsonObject& obj,
                           const char* key,
                           std::optional<bool>& out,
                           std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr || v->is_null()) {
        out = std::nullopt;
        return true;
    }
    const auto b = v->as_bool();
    if (!b.has_value()) {
        err = std::string("Field must be boolean or null: ") + key;
        return false;
    }
    out = *b;
    return true;
}

inline bool parse_optional_str_field_strict(const JsonObject& obj,
                                     const char* key,
                                     std::string& out,
                                     std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr) return true;
    const auto* s = v->as_str();
    if (s == nullptr) {
        err = std::string("Field must be a string: ") + key;
        return false;
    }
    out = *s;
    return true;
}

inline bool parse_optional_bool_field_strict(const JsonObject& obj,
                                      const char* key,
                                      bool& out,
                                      std::string& err) {
    const auto* v = find_key(obj, key);
    if (v == nullptr) return true;
    const auto b = v->as_bool();
    if (!b.has_value()) {
        err = std::string("Field must be a boolean: ") + key;
        return false;
    }
    out = *b;
    return true;
}

inline bool parse_error_obj_strict(const JsonObject& obj, StructuredError& out, std::string& err) {
    if (!require_nonempty_str_field(obj, "domain", out.domain, err)) return false;
    if (!require_nonempty_str_field(obj, "code", out.code, err)) return false;
    if (!require_nonempty_str_field(obj, "reason", out.reason, err)) return false;
    if (const auto* cv = find_key(obj, "context")) {
        const auto* cs = cv->as_str();
        if (cs == nullptr) {
            err = "Error context must be a string";
            return false;
        }
        out.context = *cs;
    }
    return true;
}

inline bool parse_worker_observations_strict(const JsonObject& obj,
                                      const char* key,
                                      std::vector<WorkerAffinityObservation>& out,
                                      std::string& err) {
    const auto* wov = find_key(obj, key);
    if (wov == nullptr) return true;
    const auto* arr = wov->as_arr();
    if (arr == nullptr) {
        err = std::string("Field must be an array: ") + key;
        return false;
    }
    for (const auto& elem : *arr) {
        const auto* wo = elem.as_obj();
        if (wo == nullptr) {
            err = std::string(key) + " entries must be objects";
            return false;
        }
        WorkerAffinityObservation obs{};
        if (!require_u32_field(*wo, "worker_index", obs.worker_index, err)) return false;
        if (!parse_opt_i32_strict(*wo, "target_core", obs.target_core, err)) return false;
        if (!parse_opt_u32_strict(*wo, "observed_core_before", obs.observed_core_before, err)) return false;
        if (!parse_opt_u32_strict(*wo, "observed_core_after", obs.observed_core_after, err)) return false;
        if (!require_bool_field(*wo, "pin_requested", obs.pin_requested, err)) return false;
        if (!require_bool_field(*wo, "pin_attempted", obs.pin_attempted, err)) return false;
        if (!require_bool_field(*wo, "pin_succeeded", obs.pin_succeeded, err)) return false;
        if (!require_bool_field(*wo, "migrated", obs.migrated, err)) return false;
        const auto* ev = find_key(*wo, "error");
        if (ev != nullptr && !ev->is_null()) {
            const auto* eo = ev->as_obj();
            if (eo == nullptr) {
                err = "worker_observations[].error must be object or null";
                return false;
            }
            StructuredError se{};
            if (!parse_error_obj_strict(*eo, se, err)) return false;
            obs.error = std::move(se);
        }
        out.push_back(std::move(obs));
    }
    return true;
}

inline bool parse_vk_error_strict(const JsonObject& obj, gpu::VulkanErrorRecord& out, std::string& err) {
    if (!require_nonempty_str_field(obj, "domain", out.domain, err)) return false;
    if (!require_i32_field(obj, "vk_result", out.vk_result, err)) return false;
    if (!require_nonempty_str_field(obj, "code", out.code, err)) return false;
    if (!require_nonempty_str_field(obj, "reason", out.reason, err)) return false;
    if (const auto* cv = find_key(obj, "context")) {
        const auto* cs = cv->as_str();
        if (cs == nullptr) {
            err = "Vulkan error context must be a string";
            return false;
        }
        out.context = *cs;
    }
    return true;
}

template <typename T>
inline bool parse_probe_field_strict(const JsonObject& probes_obj,
                              const char* key,
                              ProbeValue<T>& out,
                              std::string& err) {
    const auto* pv = find_key(probes_obj, key);
    if (pv == nullptr) return true;
    const auto* po = pv->as_obj();
    if (po == nullptr) {
        err = std::string("Probe entry must be an object: ") + key;
        return false;
    }

    std::string status_str;
    if (!require_nonempty_str_field(*po, "status", status_str, err)) return false;
    if (!parse_probe_status_strict(status_str, out.status)) {
        err = std::string("Invalid probe status for ") + key + ": " + status_str;
        return false;
    }
    std::string unit_str;
    if (!require_nonempty_str_field(*po, "unit", unit_str, err)) return false;
    if (!require_str_field(*po, "source", out.source, err)) return false;
    if (!require_u32_field(*po, "raw_result", out.raw_result, err)) return false;

    const auto* err_v = find_key(*po, "error");
    if (err_v == nullptr) {
        err = std::string("Missing probe error field for ") + key;
        return false;
    }
    if (!err_v->is_null()) {
        const auto* err_o = err_v->as_obj();
        if (err_o == nullptr) {
            err = std::string("Probe error must be object or null for ") + key;
            return false;
        }
        if (out.status == ProbeStatus::Ok) {
            err = std::string("OK probe must have null error for ") + key;
            return false;
        }
        StructuredError se{};
        if (!parse_error_obj_strict(*err_o, se, err)) return false;
        out.error_reason = se.reason;
    }

    const auto* val_v = find_key(*po, "value");
    if (val_v == nullptr) {
        err = std::string("Missing probe value field for ") + key;
        return false;
    }
    if (out.status == ProbeStatus::Ok) {
        if (val_v->is_null()) {
            err = std::string("OK probe cannot have null value for ") + key;
            return false;
        }
        if constexpr (std::is_same_v<T, std::string>) {
            const auto* s = val_v->as_str();
            if (s == nullptr) {
                err = std::string("Probe value must be string for ") + key;
                return false;
            }
            out.value = *s;
        } else if constexpr (std::is_same_v<T, bool>) {
            const auto b = val_v->as_bool();
            if (!b.has_value()) {
                err = std::string("Probe value must be boolean for ") + key;
                return false;
            }
            out.value = *b;
        } else if constexpr (std::is_signed_v<T>) {
            const auto i = val_v->as_i64();
            if (!i.has_value()) {
                err = std::string("Probe value must be signed integer for ") + key;
                return false;
            }
            out.value = checked_integer<T>(*i, key);
        } else {
            const auto u = val_v->as_u64();
            if (!u.has_value()) {
                err = std::string("Probe value must be unsigned integer for ") + key;
                return false;
            }
            out.value = checked_integer<T>(*u, key);
        }
    } else {
        if (!val_v->is_null()) {
            err = std::string("Non-OK probe must have null value for ") + key;
            return false;
        }
        out.value = std::nullopt;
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

inline bool parse_optional_u32_field(const JsonObject& obj,
                              const char* key,
                              std::optional<std::uint32_t>& out,
                              std::string& err) {
    const auto* value = find_key(obj, key);
    if (value == nullptr || value->is_null()) {
        out.reset();
        return true;
    }
    const auto parsed = value->as_u64();
    if (!parsed.has_value() || *parsed > 0xFFFFFFFFULL) {
        err = std::string(key) + " must be a uint32 or null";
        return false;
    }
    out = static_cast<std::uint32_t>(*parsed);
    return true;
}

inline bool parse_optional_bool_field(const JsonObject& obj, const char* key, bool& present, bool& out, std::string& err) {
    const auto* value = find_key(obj, key);
    if (value == nullptr) {
        present = false;
        return true;
    }
    if (!value->as_bool().has_value()) {
        err = std::string(key) + " must be a boolean";
        return false;
    }
    present = true;
    out = *value->as_bool();
    return true;
}

inline bool parse_nullable_u64_field(const JsonObject& obj,
                              const char* key,
                              std::optional<std::uint64_t>& out,
                              std::string& err) {
    const auto* value = find_key(obj, key);
    if (value == nullptr) {
        err = std::string("Missing ") + key;
        return false;
    }
    if (value->is_null()) {
        out.reset();
        return true;
    }
    const auto parsed = value->as_u64();
    if (!parsed.has_value()) {
        err = std::string(key) + " must be an unsigned integer or null";
        return false;
    }
    out = *parsed;
    return true;
}

inline bool require_probe_field(const JsonObject& obj,
                         const char* key,
                         auto& probe,
                         std::string& err) {
    if (find_key(obj, key) == nullptr) {
        err = std::string("Missing host probe ") + key;
        return false;
    }
    return parse_probe_field_strict(obj, key, probe, err);
}

inline bool parse_host_region(const JsonObject& obj, const char* key, HostVirtualRegion& out, std::string& err) {
    const auto* value = find_key(obj, key);
    if (value == nullptr || value->as_obj() == nullptr) {
        err = std::string("Missing host region ") + key;
        return false;
    }
    const JsonObject& region = *value->as_obj();
    std::string status;
    if (!require_nonempty_str_field(region, "status", status, err) ||
        !parse_probe_status_strict(status, out.status)) {
        err = std::string("Invalid host region status for ") + key;
        return false;
    }
    if (!require_u32_field(region, "raw_result", out.raw_result, err)) {
        return false;
    }
    if (!parse_nullable_u64_field(region, "base", out.base, err) ||
        !parse_nullable_u64_field(region, "size", out.size, err)) {
        return false;
    }
    if (find_key(region, "mapped_bytes") != nullptr &&
        !parse_nullable_u64_field(region, "mapped_bytes", out.mapped_bytes, err)) {
        return false;
    }
    if (find_key(region, "unmapped_bytes") != nullptr &&
        !parse_nullable_u64_field(region, "unmapped_bytes", out.unmapped_bytes, err)) {
        return false;
    }
    if (find_key(region, "largest_contiguous_unmapped_bytes") != nullptr &&
        !parse_nullable_u64_field(region, "largest_contiguous_unmapped_bytes",
                                  out.largest_contiguous_unmapped_bytes, err)) {
        return false;
    }
    if (find_key(region, "aligned_free_span_bytes") != nullptr &&
        !parse_nullable_u64_field(region, "aligned_free_span_bytes", out.aligned_free_span_bytes, err)) {
        return false;
    }
    if (find_key(region, "unmapped_span_count") != nullptr &&
        !parse_optional_u32_field(region, "unmapped_span_count", out.unmapped_span_count, err)) {
        return false;
    }
    out.alignment_parameters_known = find_key(region, "alignment_bytes") != nullptr &&
                                     find_key(region, "margin_bytes") != nullptr;
    if (find_key(region, "alignment_bytes") != nullptr) {
        if (!require_u64_field(region, "alignment_bytes", out.alignment_bytes, err) ||
            out.alignment_bytes == 0ULL) {
            err = std::string(key) + " alignment_bytes must be >= 1";
            return false;
        }
    }
    if (find_key(region, "margin_bytes") != nullptr &&
        !require_u64_field(region, "margin_bytes", out.margin_bytes, err)) {
        return false;
    }
    bool saw_complete = false;
    bool complete = false;
    if (!parse_optional_bool_field(region, "probe_complete", saw_complete, complete, err)) {
        return false;
    }
    out.probe_complete = saw_complete ? complete : (out.status == ProbeStatus::Ok);
    return true;
}

inline bool parse_optional_probe(const JsonObject& obj, const char* key, auto& probe, std::string& err) {
    if (find_key(obj, key) == nullptr) {
        return true;
    }
    return parse_probe_field_strict(obj, key, probe, err);
}

inline bool parse_host_limit(const JsonObject& obj, const char* key, HostKernelLimit& out, std::string& err) {
    const auto* value = find_key(obj, key);
    if (value == nullptr) {
        return true;
    }
    const auto* limit = value->as_obj();
    if (limit == nullptr) {
        err = std::string(key) + " must be an object";
        return false;
    }
    return parse_probe_field_strict(*limit, "limit", out.limit, err) &&
           parse_probe_field_strict(*limit, "current", out.current, err);
}

inline bool parse_host_snapshot(const JsonObject& obj, HostSnapshot& out, std::string& err) {
    if (!require_probe_field(obj, "physical_memory_bytes", out.physical_memory_bytes, err) ||
        !require_probe_field(obj, "allocator_free_bytes", out.allocator_free_bytes, err) ||
        !require_probe_field(obj, "allocator_largest_free_block_bytes",
                             out.allocator_largest_free_block_bytes, err) ||
        !parse_host_region(obj, "stack", out.stack, err) ||
        !parse_host_region(obj, "alias", out.alias, err) ||
        !parse_host_region(obj, "heap", out.heap, err) ||
        !parse_host_region(obj, "aslr", out.aslr, err)) {
        return false;
    }
    if (find_key(obj, "physical_memory_used_bytes") != nullptr &&
        !parse_probe_field_strict(obj, "physical_memory_used_bytes", out.physical_memory_used_bytes, err)) {
        return false;
    }
    if (find_key(obj, "kernel_resource_limit") != nullptr &&
        !parse_probe_field_strict(obj, "kernel_resource_limit", out.kernel_resource_limit, err)) {
        return false;
    }
    if (find_key(obj, "kernel_resource_used") != nullptr &&
        !parse_probe_field_strict(obj, "kernel_resource_used", out.kernel_resource_used, err)) {
        return false;
    }
    if (find_key(obj, "available_thread_count") != nullptr &&
        !parse_probe_field_strict(obj, "available_thread_count", out.available_thread_count, err)) {
        return false;
    }
    if (find_key(obj, "core_mask") != nullptr &&
        !parse_probe_field_strict(obj, "core_mask", out.core_mask, err)) {
        return false;
    }
    if (find_key(obj, "priority_mask") != nullptr &&
        !parse_probe_field_strict(obj, "priority_mask", out.priority_mask, err)) {
        return false;
    }
    if (!parse_optional_probe(obj, "physical_memory_remaining_bytes", out.physical_memory_remaining_bytes, err) ||
        !parse_optional_probe(obj, "non_system_memory_bytes", out.non_system_memory_bytes, err) ||
        !parse_optional_probe(obj, "non_system_memory_used_bytes", out.non_system_memory_used_bytes, err) ||
        !parse_optional_probe(obj, "heap_override_bytes", out.heap_override_bytes, err) ||
        !parse_optional_probe(obj, "allocator_total_bytes", out.allocator_total_bytes, err) ||
        !parse_optional_probe(obj, "core_count", out.core_count, err) ||
        !parse_optional_probe(obj, "preferred_core", out.preferred_core, err) ||
        !parse_optional_probe(obj, "affinity_mask", out.affinity_mask, err) ||
        !parse_host_limit(obj, "thread_limit", out.thread_limit, err) ||
        !parse_host_limit(obj, "event_limit", out.event_limit, err) ||
        !parse_host_limit(obj, "transfer_memory_limit", out.transfer_memory_limit, err) ||
        !parse_host_limit(obj, "session_limit", out.session_limit, err) ||
        !parse_host_limit(obj, "memory_limit", out.memory_limit, err)) {
        return false;
    }
    const auto* space_value = find_key(obj, "address_space");
    if (space_value == nullptr || space_value->as_obj() == nullptr) {
        err = "Missing host address_space";
        return false;
    }
    const JsonObject& space = *space_value->as_obj();
    if (!parse_nullable_u64_field(space, "total_bytes", out.address_space.total_bytes, err) ||
        !parse_nullable_u64_field(space, "mapped_bytes", out.address_space.mapped_bytes, err) ||
        !parse_nullable_u64_field(space, "unmapped_bytes", out.address_space.unmapped_bytes, err) ||
        !parse_nullable_u64_field(space, "largest_contiguous_unmapped_bytes",
                                  out.address_space.largest_contiguous_unmapped_bytes, err) ||
        !parse_nullable_u64_field(space, "aligned_free_span_bytes",
                                  out.address_space.aligned_free_span_bytes, err)) {
        return false;
    }
    if (!require_u64_field(space, "alignment_bytes", out.address_space.alignment_bytes, err) ||
        out.address_space.alignment_bytes == 0ULL) {
        err = "address_space.alignment_bytes must be >= 1";
        return false;
    }
    if (!require_u64_field(space, "margin_bytes", out.address_space.margin_bytes, err)) {
        return false;
    }
    if (find_key(space, "unmapped_span_count") != nullptr &&
        !parse_optional_u32_field(space, "unmapped_span_count", out.address_space.unmapped_span_count, err)) {
        return false;
    }
    std::string status;
    if (!require_nonempty_str_field(space, "status", status, err) ||
        !parse_probe_status_strict(status, out.address_space.status)) {
        err = "Invalid address_space status";
        return false;
    }
    if (!require_u32_field(space, "raw_result", out.address_space.raw_result, err)) {
        return false;
    }
    bool saw_complete = false;
    bool complete = false;
    if (!parse_optional_bool_field(space, "probe_complete", saw_complete, complete, err)) {
        return false;
    }
    out.address_space.probe_complete = saw_complete ? complete : (out.address_space.status == ProbeStatus::Ok);
    return true;
}

inline bool parse_observation_array(const JsonObject& obj,
                             const char* key,
                             std::vector<StructuredError>& out,
                             std::string& err) {
    const auto* value = find_key(obj, key);
    if (value == nullptr) {
        return true;
    }
    const auto* rows = value->as_arr();
    if (rows == nullptr) {
        err = std::string(key) + " must be an array";
        return false;
    }
    for (const auto& row : *rows) {
        const auto* error_obj = row.as_obj();
        if (error_obj == nullptr) {
            err = std::string(key) + " entries must be objects";
            return false;
        }
        StructuredError error{};
        if (!parse_error_obj_strict(*error_obj, error, err)) {
            return false;
        }
        out.push_back(std::move(error));
    }
    return true;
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

inline bool parse_host_profile_obj(const JsonObject& obj, HostProfile& out, std::string& err) {
    if (!require_nonempty_str_field(obj, "profile_version", out.profile_version, err) ||
        (out.profile_version != "1" && out.profile_version != "2")) {
        err = "host_profile.profile_version must be \"1\" or \"2\"";
        return false;
    }
    const auto* program = find_key(obj, "program_id");
    if (program == nullptr) {
        err = "Missing host_profile.program_id";
        return false;
    }
    if (!program->is_null()) {
        const auto* text = program->as_str();
        if (text == nullptr || !valid_program_id_text(*text)) {
            err = "host_profile.program_id must match 0x and 16 hex digits";
            return false;
        }
        out.program_id = *text;
    }
    if (!require_str_field(obj, "title_name", out.title_name, err)) {
        return false;
    }
    if (!require_nonempty_str_field(obj, "title_identity_status", out.title_identity_status, err) ||
        (out.title_identity_status != "ok" && out.title_identity_status != "unknown" &&
         out.title_identity_status != "unavailable")) {
        err = "Invalid host_profile.title_identity_status";
        return false;
    }
    if (!require_nonempty_str_field(obj, "console_generation", out.console_generation, err) ||
        !is_known_console_generation(out.console_generation)) {
        err = "Invalid host_profile.console_generation";
        return false;
    }
    if (!require_bool_field(obj, "is_real_hardware", out.is_real_hardware, err)) {
        return false;
    }
    const auto* startup = find_key(obj, "startup");
    const auto* post = find_key(obj, "post_init");
    if (startup == nullptr || startup->as_obj() == nullptr || post == nullptr ||
        post->as_obj() == nullptr) {
        err = "host_profile startup and post_init must be objects";
        return false;
    }
    if (!parse_host_snapshot(*startup->as_obj(), out.startup, err) ||
        !parse_host_snapshot(*post->as_obj(), out.post_init, err) ||
        !parse_observation_array(obj, "syscall_observations", out.syscall_observations, err) ||
        !parse_observation_array(obj, "service_observations", out.service_observations, err)) {
        return false;
    }
    const auto* cap_value = find_key(obj, "allocation_capability");
    if (cap_value == nullptr || cap_value->is_null()) {
        out.allocation_capability.reset();
    } else {
        const auto* cap_obj = cap_value->as_obj();
        if (cap_obj == nullptr) {
            err = "host_profile.allocation_capability must be an object or null";
            return false;
        }
        HostAllocationCapability cap{};
        if (!require_bool_field(*cap_obj, "tested", cap.tested, err)) {
            return false;
        }
        std::string status;
        if (!require_nonempty_str_field(*cap_obj, "status", status, err) ||
            !parse_allocation_capability_status(status, cap.status)) {
            err = "Invalid allocation_capability.status";
            return false;
        }
        if (!parse_nullable_u64_field(*cap_obj, "requested_bytes", cap.requested_bytes, err) ||
            !parse_nullable_u64_field(*cap_obj, "mapped_bytes", cap.mapped_bytes, err) ||
            !require_u32_field(*cap_obj, "raw_result", cap.raw_result, err)) {
            return false;
        }
        if (find_key(*cap_obj, "last_attempted_bytes") != nullptr &&
            !parse_nullable_u64_field(*cap_obj, "last_attempted_bytes", cap.last_attempted_bytes, err)) {
            return false;
        }
        if (find_key(*cap_obj, "largest_reserved_bytes") != nullptr &&
            !parse_nullable_u64_field(*cap_obj, "largest_reserved_bytes", cap.largest_reserved_bytes, err)) {
            return false;
        }
        if (find_key(*cap_obj, "alignment_pool_safety_reserve_bytes") != nullptr &&
            !parse_nullable_u64_field(*cap_obj, "alignment_pool_safety_reserve_bytes", cap.alignment_pool_safety_reserve_bytes, err)) {
            return false;
        }
        if (find_key(*cap_obj, "largest_verified_bytes") != nullptr &&
            !parse_nullable_u64_field(*cap_obj, "largest_verified_bytes", cap.largest_verified_bytes, err)) {
            return false;
        }
        if (find_key(*cap_obj, "safety_reserve_bytes") != nullptr &&
            !parse_nullable_u64_field(*cap_obj, "safety_reserve_bytes", cap.safety_reserve_bytes, err)) {
            return false;
        }
        if (find_key(*cap_obj, "preflight_ceiling_bytes") != nullptr &&
            !parse_nullable_u64_field(*cap_obj, "preflight_ceiling_bytes", cap.preflight_ceiling_bytes, err)) {
            return false;
        }
        if (find_key(*cap_obj, "alignment_bytes") != nullptr &&
            !require_u64_field(*cap_obj, "alignment_bytes", cap.alignment_bytes, err)) {
            return false;
        }
        if (find_key(*cap_obj, "stop_reason") != nullptr) {
            if (!require_str_field(*cap_obj, "stop_reason", cap.stop_reason, err)) {
                return false;
            }
        } else if (cap.tested) {
            cap.stop_reason = "unknown";
        }
        if (find_key(*cap_obj, "detail") != nullptr &&
            !require_str_field(*cap_obj, "detail", cap.detail, err)) {
            return false;
        }
        out.allocation_capability = cap;
    }
    const auto assign_optional_text = [&](const char* key, std::string& dest) {
        if (find_key(obj, key) == nullptr) {
            return true;
        }
        return require_str_field(obj, key, dest, err);
    };
    const auto assign_optional_identity = [&](const char* key, std::string& dest) {
        if (find_key(obj, key) == nullptr) {
            return true;
        }
        if (!require_nonempty_str_field(obj, key, dest, err)) {
            return false;
        }
        if (dest != "ok" && dest != "unknown" && dest != "unavailable" && dest != "unsupported" &&
            dest != "not_tested" && dest != "failed") {
            err = std::string("Invalid ") + key;
            return false;
        }
        return true;
    };
    if (!assign_optional_text("application_version", out.application_version) ||
        !assign_optional_identity("application_version_status", out.application_version_status) ||
        !assign_optional_text("launch_context", out.launch_context) ||
        !assign_optional_identity("launch_context_status", out.launch_context_status) ||
        !assign_optional_text("hos_version", out.hos_version) ||
        !assign_optional_identity("hos_version_status", out.hos_version_status) ||
        !assign_optional_text("hen_identity", out.hen_identity) ||
        !assign_optional_identity("hen_identity_status", out.hen_identity_status) ||
        !assign_optional_text("loader_identity", out.loader_identity) ||
        !assign_optional_identity("loader_identity_status", out.loader_identity_status) ||
        !assign_optional_text("kaibench_build_version", out.kaibench_build_version) ||
        !assign_optional_identity("kaibench_build_status", out.kaibench_build_status) ||
        !assign_optional_identity("donor_modules_status", out.donor_modules_status) ||
        !assign_optional_identity("bootstrap_entrypoint_status", out.bootstrap_entrypoint_status) ||
        !parse_optional_probe(obj, "kaibench_footprint_bytes", out.kaibench_footprint_bytes, err)) {
        return false;
    }
    if (const auto* later = find_key(obj, "later_snapshots")) {
        const auto* rows = later->as_arr();
        if (rows == nullptr) {
            err = "host_profile.later_snapshots must be an array";
            return false;
        }
        for (const auto& row : *rows) {
            const auto* snap = row.as_obj();
            if (snap == nullptr) {
                err = "host_profile.later_snapshots entries must be objects";
                return false;
            }
            HostSnapshot parsed{};
            if (!parse_host_snapshot(*snap, parsed, err)) {
                return false;
            }
            out.later_snapshots.push_back(std::move(parsed));
        }
    }
    if (const auto* graphics_value = find_key(obj, "graphics")) {
        const auto* graphics = graphics_value->as_obj();
        if (graphics == nullptr) {
            err = "host_profile.graphics must be an object";
            return false;
        }
        const auto assign_capability = [&](const char* key, std::string& dest) {
            if (!require_nonempty_str_field(*graphics, key, dest, err)) {
                return false;
            }
            if (dest != "ok" && dest != "not_tested" && dest != "unsupported" && dest != "unavailable" &&
                dest != "failed" && dest != "cancelled" && dest != "integrity_failed" && dest != "unknown") {
                err = std::string("Invalid graphics.") + key;
                return false;
            }
            return true;
        };
        if (!assign_capability("vulkan_status", out.graphics.vulkan_status) ||
            !assign_capability("egl_gles_status", out.graphics.egl_gles_status) ||
            !assign_capability("jit_status", out.graphics.jit_status) ||
            !assign_capability("video_decoder_status", out.graphics.video_decoder_status)) {
            return false;
        }
        if (find_key(*graphics, "device_name") != nullptr &&
            !require_str_field(*graphics, "device_name", out.graphics.device_name, err)) {
            return false;
        }
        if (find_key(*graphics, "driver_name") != nullptr &&
            !require_str_field(*graphics, "driver_name", out.graphics.driver_name, err)) {
            return false;
        }
        if (find_key(*graphics, "driver_info") != nullptr &&
            !require_str_field(*graphics, "driver_info", out.graphics.driver_info, err)) {
            return false;
        }
        if (find_key(*graphics, "features") != nullptr &&
            !require_str_field(*graphics, "features", out.graphics.features, err)) {
            return false;
        }
        if (find_key(*graphics, "memory_budget_status") != nullptr &&
            !assign_capability("memory_budget_status", out.graphics.memory_budget_status)) {
            return false;
        }
        if ((find_key(*graphics, "queue_family_count") != nullptr &&
             !parse_optional_u32_field(*graphics, "queue_family_count", out.graphics.queue_family_count, err)) ||
            (find_key(*graphics, "api_version") != nullptr &&
             !parse_optional_u32_field(*graphics, "api_version", out.graphics.api_version, err)) ||
            (find_key(*graphics, "extension_count") != nullptr &&
             !parse_optional_u32_field(*graphics, "extension_count", out.graphics.extension_count, err)) ||
            (find_key(*graphics, "device_local_bytes") != nullptr &&
             !parse_nullable_u64_field(*graphics, "device_local_bytes", out.graphics.device_local_bytes, err)) ||
            (find_key(*graphics, "device_local_budget_bytes") != nullptr &&
             !parse_nullable_u64_field(*graphics, "device_local_budget_bytes",
                                       out.graphics.device_local_budget_bytes, err))) {
            return false;
        }
    }
    // Older reports may carry an application-specific evaluation. It is not
    // interpreted and is not written back.
    (void)find_key(obj, "chromium_nx");
    return true;
}

}  // namespace kaibench::report::detail
