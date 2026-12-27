// Streaming (zero-DOM) extraction of JSON Schema v1.0 reports. Included by json_v1.cpp.
// Cursor-driven recursive descent: objects are consumed key-by-key in document order and
// unknown subtrees are validated and skipped in place; nothing is materialized besides the
// scalar values copied into the report.

namespace {

using namespace detail;

inline bool cur_err(JsonCursor& c, std::string& err) {
    err = c.error();
    return false;
}

inline bool val_str(JsonCursor& c, const char* key, std::string& out, std::string& err) {
    if (c.peek() != '"') {
        err = std::string("Field must be a string: ") + key;
        return false;
    }
    if (!c.read_string(out)) return cur_err(c, err);
    return true;
}

inline bool val_bool(JsonCursor& c, const char* key, bool& out, std::string& err) {
    const char ch = c.peek();
    if (ch != 't' && ch != 'f') {
        err = std::string("Field must be a boolean: ") + key;
        return false;
    }
    if (!c.read_bool(out)) return cur_err(c, err);
    return true;
}

inline bool read_num_tok(JsonCursor& c, JsonNumber& n, std::string& err) {
    if (!c.read_number(n)) return cur_err(c, err);
    return true;
}

inline bool val_u64(JsonCursor& c, const char* key, std::uint64_t& out, std::string& err) {
    const char ch = c.peek();
    if (ch != '-' && (ch < '0' || ch > '9')) {
        err = std::string("Field must be a non-negative integer: ") + key;
        return false;
    }
    JsonNumber n{};
    if (!read_num_tok(c, n, err)) return false;
    const auto u = n.as_u64();
    if (!u.has_value()) {
        err = std::string("Field must be a non-negative integer: ") + key;
        return false;
    }
    out = *u;
    return true;
}

inline bool val_u32(JsonCursor& c, const char* key, std::uint32_t& out, std::string& err) {
    std::uint64_t tmp = 0ULL;
    if (!val_u64(c, key, tmp, err)) return false;
    out = checked_integer<std::uint32_t>(tmp, key);
    return true;
}

inline bool val_i64(JsonCursor& c, const char* key, std::int64_t& out, std::string& err) {
    const char ch = c.peek();
    if (ch != '-' && (ch < '0' || ch > '9')) {
        err = std::string("Field must be an integer: ") + key;
        return false;
    }
    JsonNumber n{};
    if (!read_num_tok(c, n, err)) return false;
    const auto i = n.as_i64();
    if (!i.has_value()) {
        err = std::string("Field must be an integer: ") + key;
        return false;
    }
    out = *i;
    return true;
}

inline bool val_i32(JsonCursor& c, const char* key, std::int32_t& out, std::string& err) {
    std::int64_t tmp = 0;
    if (!val_i64(c, key, tmp, err)) return false;
    out = checked_integer<std::int32_t>(tmp, key);
    return true;
}

inline bool opt_str(JsonCursor& c, const char* key, std::optional<std::string>& out, std::string& err) {
    if (c.try_null()) {
        out = std::nullopt;
        return true;
    }
    if (c.peek() != '"') {
        err = std::string("Field must be string or null: ") + key;
        return false;
    }
    std::string s;
    if (!c.read_string(s)) return cur_err(c, err);
    out = std::move(s);
    return true;
}

inline bool opt_u64(JsonCursor& c, const char* key, std::optional<std::uint64_t>& out, std::string& err) {
    if (c.try_null()) {
        out = std::nullopt;
        return true;
    }
    const char ch = c.peek();
    if (ch != '-' && (ch < '0' || ch > '9')) {
        err = std::string("Field must be non-negative integer or null: ") + key;
        return false;
    }
    JsonNumber n{};
    if (!read_num_tok(c, n, err)) return false;
    const auto u = n.as_u64();
    if (!u.has_value()) {
        err = std::string("Field must be non-negative integer or null: ") + key;
        return false;
    }
    out = *u;
    return true;
}

inline bool opt_u32(JsonCursor& c, const char* key, std::optional<std::uint32_t>& out, std::string& err) {
    std::optional<std::uint64_t> tmp;
    if (!opt_u64(c, key, tmp, err)) return false;
    if (tmp.has_value()) {
        out = checked_integer<std::uint32_t>(*tmp, key);
    } else {
        out = std::nullopt;
    }
    return true;
}

inline bool opt_i32(JsonCursor& c, const char* key, std::optional<std::int32_t>& out, std::string& err) {
    if (c.try_null()) {
        out = std::nullopt;
        return true;
    }
    const char ch = c.peek();
    if (ch != '-' && (ch < '0' || ch > '9')) {
        err = std::string("Field must be integer or null: ") + key;
        return false;
    }
    JsonNumber n{};
    if (!read_num_tok(c, n, err)) return false;
    const auto i = n.as_i64();
    if (!i.has_value()) {
        err = std::string("Field must be integer or null: ") + key;
        return false;
    }
    out = checked_integer<std::int32_t>(*i, key);
    return true;
}

inline bool opt_double(JsonCursor& c, const char* key, std::optional<double>& out, std::string& err) {
    if (c.try_null()) {
        out = std::nullopt;
        return true;
    }
    const char ch = c.peek();
    if (ch != '-' && (ch < '0' || ch > '9')) {
        err = std::string("Field must be finite number or null: ") + key;
        return false;
    }
    JsonNumber n{};
    if (!read_num_tok(c, n, err)) return false;
    const auto d = n.as_double();
    if (!d.has_value() || !std::isfinite(*d)) {
        err = std::string("Field must be finite number or null: ") + key;
        return false;
    }
    out = *d;
    return true;
}

inline bool opt_bool(JsonCursor& c, const char* key, std::optional<bool>& out, std::string& err) {
    if (c.try_null()) {
        out = std::nullopt;
        return true;
    }
    const char ch = c.peek();
    if (ch != 't' && ch != 'f') {
        err = std::string("Field must be boolean or null: ") + key;
        return false;
    }
    bool b = false;
    if (!c.read_bool(b)) return cur_err(c, err);
    out = b;
    return true;
}

inline bool opt_double_value(JsonCursor& c, double& out, std::string& err) {
    std::optional<double> tmp;
    if (!opt_double(c, "value", tmp, err)) return false;
    if (!tmp.has_value()) {
        err = "OK probe cannot have null value";
        return false;
    }
    out = *tmp;
    return true;
}

inline bool expect_obj(JsonCursor& c, std::string& err, const char* msg) {
    if (c.peek() != '{') {
        err = msg;
        return false;
    }
    if (!c.begin_object()) return cur_err(c, err);
    return true;
}

inline bool expect_arr(JsonCursor& c, std::string& err, const char* msg) {
    if (c.peek() != '[') {
        err = msg;
        return false;
    }
    if (!c.begin_array()) return cur_err(c, err);
    return true;
}

inline bool skip_or_fail(JsonCursor& c, std::string& err) {
    if (!c.skip_value()) return cur_err(c, err);
    return true;
}

bool parse_error_obj_cur(JsonCursor& c, StructuredError& out, std::string& err) {
    if (c.peek() != '{' || !c.begin_object()) {
        if (!c.failed()) err = "Error entries must be objects";
        else cur_err(c, err);
        return false;
    }
    bool has_domain = false;
    bool has_code = false;
    bool has_reason = false;
    std::string_view key;
    while (true) {
        const bool has = c.next_key(key);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("domain"): {
                if (key == "domain") {
                    if (!val_str(c, "domain", out.domain, err)) return false;
                    has_domain = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("code"): {
                if (key == "code") {
                    if (!val_str(c, "code", out.code, err)) return false;
                    has_code = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("reason"): {
                if (key == "reason") {
                    if (!val_str(c, "reason", out.reason, err)) return false;
                    has_reason = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("context"): {
                if (key == "context") {
                    if (c.peek() != '"') {
                        err = "Error context must be a string";
                        return false;
                    }
                    if (!c.read_string(out.context)) return cur_err(c, err);
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_domain) { err = "Missing required string field: domain"; return false; }
    if (!has_code) { err = "Missing required string field: code"; return false; }
    if (!has_reason) { err = "Missing required string field: reason"; return false; }
    if (out.domain.empty()) { err = "Field must be non-empty: domain"; return false; }
    if (out.code.empty()) { err = "Field must be non-empty: code"; return false; }
    if (out.reason.empty()) { err = "Field must be non-empty: reason"; return false; }
    return true;
}

bool parse_vk_error_cur(JsonCursor& c, gpu::VulkanErrorRecord& out, std::string& err) {
    if (c.peek() != '{' || !c.begin_object()) {
        if (!c.failed()) err = "Vulkan error entries must be objects";
        else cur_err(c, err);
        return false;
    }
    bool has_domain = false;
    bool has_vk_result = false;
    bool has_code = false;
    bool has_reason = false;
    std::string_view key;
    while (true) {
        const bool has = c.next_key(key);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("domain"): {
                if (key == "domain") {
                    if (!val_str(c, "domain", out.domain, err)) return false;
                    has_domain = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("vk_result"): {
                if (key == "vk_result") {
                    if (!val_i32(c, "vk_result", out.vk_result, err)) return false;
                    has_vk_result = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("code"): {
                if (key == "code") {
                    if (!val_str(c, "code", out.code, err)) return false;
                    has_code = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("reason"): {
                if (key == "reason") {
                    if (!val_str(c, "reason", out.reason, err)) return false;
                    has_reason = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("context"): {
                if (key == "context") {
                    if (c.peek() != '"') {
                        err = "Vulkan error context must be a string";
                        return false;
                    }
                    if (!c.read_string(out.context)) return cur_err(c, err);
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_domain) { err = "Missing required string field: domain"; return false; }
    if (!has_vk_result) { err = "Missing required int32 field: vk_result"; return false; }
    if (!has_code) { err = "Missing required string field: code"; return false; }
    if (!has_reason) { err = "Missing required string field: reason"; return false; }
    if (out.domain.empty()) { err = "Field must be non-empty: domain"; return false; }
    if (out.code.empty()) { err = "Field must be non-empty: code"; return false; }
    if (out.reason.empty()) { err = "Field must be non-empty: reason"; return false; }
    return true;
}

bool parse_worker_observations_arr(JsonCursor& c,
                                   std::vector<WorkerAffinityObservation>& out,
                                   std::string& err) {
    if (!expect_arr(c, err, "Field must be an array: worker_observations")) return false;
    while (true) {
        bool more = false;
        if (!c.next_elem(more)) return cur_err(c, err);
        if (!more) break;
        if (c.peek() != '{') {
            err = "worker_observations entries must be objects";
            return false;
        }
        if (!c.begin_object()) return cur_err(c, err);
        WorkerAffinityObservation obs{};
        bool has_worker_index = false;
        bool has_pin_requested = false;
        bool has_pin_attempted = false;
        bool has_pin_succeeded = false;
        bool has_migrated = false;
        bool has_error = false;
        bool error_null = false;
        StructuredError werr{};
        std::string_view key;
        while (true) {
            const bool has = c.next_key(key);
            if (c.failed()) return cur_err(c, err);
            if (!has) break;
            bool unknown_field = false;
            switch (c.last_key_hash()) {
                case fnv1a_hash("worker_index"): {
                    if (key == "worker_index") {
                        if (!val_u32(c, "worker_index", obs.worker_index, err)) return false;
                        has_worker_index = true;
                    } else {
                        unknown_field = true;
                    }
                    break;
                }
                case fnv1a_hash("target_core"): {
                    if (key == "target_core") {
                        if (!opt_i32(c, "target_core", obs.target_core, err)) return false;
                    } else {
                        unknown_field = true;
                    }
                    break;
                }
                case fnv1a_hash("observed_core_before"): {
                    if (key == "observed_core_before") {
                        if (!opt_u32(c, "observed_core_before", obs.observed_core_before, err)) return false;
                    } else {
                        unknown_field = true;
                    }
                    break;
                }
                case fnv1a_hash("observed_core_after"): {
                    if (key == "observed_core_after") {
                        if (!opt_u32(c, "observed_core_after", obs.observed_core_after, err)) return false;
                    } else {
                        unknown_field = true;
                    }
                    break;
                }
                case fnv1a_hash("pin_requested"): {
                    if (key == "pin_requested") {
                        if (!val_bool(c, "pin_requested", obs.pin_requested, err)) return false;
                        has_pin_requested = true;
                    } else {
                        unknown_field = true;
                    }
                    break;
                }
                case fnv1a_hash("pin_attempted"): {
                    if (key == "pin_attempted") {
                        if (!val_bool(c, "pin_attempted", obs.pin_attempted, err)) return false;
                        has_pin_attempted = true;
                    } else {
                        unknown_field = true;
                    }
                    break;
                }
                case fnv1a_hash("pin_succeeded"): {
                    if (key == "pin_succeeded") {
                        if (!val_bool(c, "pin_succeeded", obs.pin_succeeded, err)) return false;
                        has_pin_succeeded = true;
                    } else {
                        unknown_field = true;
                    }
                    break;
                }
                case fnv1a_hash("migrated"): {
                    if (key == "migrated") {
                        if (!val_bool(c, "migrated", obs.migrated, err)) return false;
                        has_migrated = true;
                    } else {
                        unknown_field = true;
                    }
                    break;
                }
                case fnv1a_hash("error"): {
                    if (key == "error") {
                        has_error = true;
                        if (c.try_null()) {
                            error_null = true;
                        } else {
                            if (!parse_error_obj_cur(c, werr, err)) return false;
                        }
                    } else {
                        unknown_field = true;
                    }
                    break;
                }
                default:
                    unknown_field = true;
                    break;
            }
            if (unknown_field && !skip_or_fail(c, err)) return false;
        }
        if (!has_worker_index) { err = "Missing required uint64 field: worker_index"; return false; }
        if (!has_pin_requested) { err = "Missing required boolean field: pin_requested"; return false; }
        if (!has_pin_attempted) { err = "Missing required boolean field: pin_attempted"; return false; }
        if (!has_pin_succeeded) { err = "Missing required boolean field: pin_succeeded"; return false; }
        if (!has_migrated) { err = "Missing required boolean field: migrated"; return false; }
        if (has_error && !error_null) {
            obs.error = std::move(werr);
        }
        out.push_back(std::move(obs));
    }
    return true;
}

// Parses one probe entry object into ProbeValue<T>; cursor at the entry's '{'.
template <typename T>
bool parse_probe_entry_cur(JsonCursor& c, const char* probe_key, ProbeValue<T>& out, std::string& err) {
    if (c.peek() != '{') {
        err = std::string("Probe entry must be an object: ") + probe_key;
        return false;
    }
    if (!c.begin_object()) return cur_err(c, err);
    bool has_status = false;
    bool has_unit = false;
    bool has_source = false;
    bool has_raw_result = false;
    bool has_error = false;
    bool error_is_null = false;
    bool has_value = false;
    bool value_is_null = false;
    bool value_parsed = false;
    std::string status_str;
    std::string error_reason;
    T typed_value{};
    std::string_view key;
    while (true) {
        const bool has = c.next_key(key);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("status"): {
                if (key == "status") {
                    if (!val_str(c, "status", status_str, err)) return false;
                    has_status = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("unit"): {
                if (key == "unit") {
                    std::string unit_str;
                    if (!val_str(c, "unit", unit_str, err)) return false;
                    if (unit_str.empty()) {
                        err = "Field must be non-empty: unit";
                        return false;
                    }
                    has_unit = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("source"): {
                if (key == "source") {
                    if (!val_str(c, "source", out.source, err)) return false;
                    has_source = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("raw_result"): {
                if (key == "raw_result") {
                    if (!val_u32(c, "raw_result", out.raw_result, err)) return false;
                    has_raw_result = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("error"): {
                if (key == "error") {
                    has_error = true;
                    if (c.try_null()) {
                        error_is_null = true;
                    } else {
                        if (c.peek() != '{') {
                            err = std::string("Probe error must be object or null for ") + probe_key;
                            return false;
                        }
                        StructuredError se{};
                        if (!parse_error_obj_cur(c, se, err)) return false;
                        error_reason = se.reason;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("value"): {
                if (key == "value") {
                    has_value = true;
                    if (c.try_null()) {
                        value_is_null = true;
                    } else {
                        if constexpr (std::is_same_v<T, std::string>) {
                            if (c.peek() != '"') {
                                err = std::string("Probe value must be string for ") + probe_key;
                                return false;
                            }
                            if (!c.read_string(typed_value)) return cur_err(c, err);
                        } else if constexpr (std::is_same_v<T, bool>) {
                            const char ch = c.peek();
                            if (ch != 't' && ch != 'f') {
                                err = std::string("Probe value must be boolean for ") + probe_key;
                                return false;
                            }
                            if (!c.read_bool(typed_value)) return cur_err(c, err);
                        } else if constexpr (std::is_signed_v<T>) {
                            const char ch = c.peek();
                            if (ch != '-' && (ch < '0' || ch > '9')) {
                                err = std::string("Probe value must be signed integer for ") + probe_key;
                                return false;
                            }
                            JsonNumber n{};
                            if (!read_num_tok(c, n, err)) return false;
                            const auto iv = n.as_i64();
                            if (!iv.has_value()) {
                                err = std::string("Probe value must be signed integer for ") + probe_key;
                                return false;
                            }
                            typed_value = checked_integer<T>(*iv, probe_key);
                        } else {
                            const char ch = c.peek();
                            if (ch != '-' && (ch < '0' || ch > '9')) {
                                err = std::string("Probe value must be unsigned integer for ") + probe_key;
                                return false;
                            }
                            JsonNumber n{};
                            if (!read_num_tok(c, n, err)) return false;
                            const auto uv = n.as_u64();
                            if (!uv.has_value()) {
                                err = std::string("Probe value must be unsigned integer for ") + probe_key;
                                return false;
                            }
                            typed_value = checked_integer<T>(*uv, probe_key);
                        }
                        value_parsed = true;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_status) { err = "Missing required string field: status"; return false; }
    if (status_str.empty()) { err = "Field must be non-empty: status"; return false; }
    if (!parse_probe_status_strict(status_str, out.status)) {
        err = std::string("Invalid probe status for ") + probe_key + ": " + status_str;
        return false;
    }
    if (!has_unit) { err = "Missing required string field: unit"; return false; }
    if (!has_source) { err = "Missing required string field: source"; return false; }
    if (!has_raw_result) { err = "Missing required uint64 field: raw_result"; return false; }
    if (!has_error) {
        err = std::string("Missing probe error field for ") + probe_key;
        return false;
    }
    if (!error_is_null && out.status == ProbeStatus::Ok) {
        err = std::string("OK probe must have null error for ") + probe_key;
        return false;
    }
    if (!error_is_null) {
        out.error_reason = error_reason;
    }
    if (!has_value) {
        err = std::string("Missing probe value field for ") + probe_key;
        return false;
    }
    if (out.status == ProbeStatus::Ok) {
        if (value_is_null || !value_parsed) {
            err = std::string("OK probe cannot have null value for ") + probe_key;
            return false;
        }
        out.value = std::move(typed_value);
    } else {
        if (!value_is_null) {
            err = std::string("Non-OK probe must have null value for ") + probe_key;
            return false;
        }
        out.value = std::nullopt;
    }
    return true;
}

}  // namespace

namespace {

using namespace detail;

inline bool nullable_u64(JsonCursor& c,
                         const char* key,
                         std::optional<std::uint64_t>& out,
                         std::string& err) {
    if (c.try_null()) {
        out.reset();
        return true;
    }
    const char ch = c.peek();
    if (ch != '-' && (ch < '0' || ch > '9')) {
        err = std::string(key) + " must be an unsigned integer or null";
        return false;
    }
    JsonNumber n{};
    if (!read_num_tok(c, n, err)) return false;
    const auto u = n.as_u64();
    if (!u.has_value()) {
        err = std::string(key) + " must be an unsigned integer or null";
        return false;
    }
    out = *u;
    return true;
}

inline bool optional_u32_or_null(JsonCursor& c,
                                 const char* key,
                                 std::optional<std::uint32_t>& out,
                                 std::string& err) {
    if (c.try_null()) {
        out.reset();
        return true;
    }
    const char ch = c.peek();
    if (ch != '-' && (ch < '0' || ch > '9')) {
        err = std::string(key) + " must be a uint32 or null";
        return false;
    }
    JsonNumber n{};
    if (!read_num_tok(c, n, err)) return false;
    const auto u = n.as_u64();
    if (!u.has_value() || *u > 0xFFFFFFFFULL) {
        err = std::string(key) + " must be a uint32 or null";
        return false;
    }
    out = static_cast<std::uint32_t>(*u);
    return true;
}

bool parse_host_region_cur(JsonCursor& c, const char* key, HostVirtualRegion& out, std::string& err) {
    if (c.peek() != '{') {
        err = std::string("Missing host region ") + key;
        return false;
    }
    if (!c.begin_object()) return cur_err(c, err);
    bool has_status = false;
    bool has_raw_result = false;
    bool has_base = false;
    bool has_size = false;
    bool has_alignment = false;
    bool has_margin = false;
    bool saw_complete = false;
    bool complete = false;
    std::string status;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("status"): {
                if (k == "status") {
                    if (!val_str(c, "status", status, err)) return false;
                    has_status = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("raw_result"): {
                if (k == "raw_result") {
                    if (!val_u32(c, "raw_result", out.raw_result, err)) return false;
                    has_raw_result = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("base"): {
                if (k == "base") {
                    if (!nullable_u64(c, "base", out.base, err)) return false;
                    has_base = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("size"): {
                if (k == "size") {
                    if (!nullable_u64(c, "size", out.size, err)) return false;
                    has_size = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("mapped_bytes"): {
                if (k == "mapped_bytes") {
                    if (!nullable_u64(c, "mapped_bytes", out.mapped_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("unmapped_bytes"): {
                if (k == "unmapped_bytes") {
                    if (!nullable_u64(c, "unmapped_bytes", out.unmapped_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("largest_contiguous_unmapped_bytes"): {
                if (k == "largest_contiguous_unmapped_bytes") {
                    if (!nullable_u64(c, "largest_contiguous_unmapped_bytes", out.largest_contiguous_unmapped_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("aligned_free_span_bytes"): {
                if (k == "aligned_free_span_bytes") {
                    if (!nullable_u64(c, "aligned_free_span_bytes", out.aligned_free_span_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("unmapped_span_count"): {
                if (k == "unmapped_span_count") {
                    if (!optional_u32_or_null(c, "unmapped_span_count", out.unmapped_span_count, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("alignment_bytes"): {
                if (k == "alignment_bytes") {
                    if (!val_u64(c, "alignment_bytes", out.alignment_bytes, err)) return false;
                    has_alignment = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("margin_bytes"): {
                if (k == "margin_bytes") {
                    if (!val_u64(c, "margin_bytes", out.margin_bytes, err)) return false;
                    has_margin = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("probe_complete"): {
                if (k == "probe_complete") {
                    if (c.peek() != 't' && c.peek() != 'f') {
                        err = "probe_complete must be a boolean";
                        return false;
                    }
                    if (!c.read_bool(complete)) return cur_err(c, err);
                    saw_complete = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_status || status.empty() || !parse_probe_status_strict(status, out.status)) {
        err = std::string("Invalid host region status for ") + key;
        return false;
    }
    if (!has_raw_result) { err = "Missing required uint64 field: raw_result"; return false; }
    if (!has_base) { err = "Missing base"; return false; }
    if (!has_size) { err = "Missing size"; return false; }
    out.alignment_parameters_known = has_alignment && has_margin;
    if (has_alignment && out.alignment_bytes == 0ULL) {
        err = std::string(key) + " alignment_bytes must be >= 1";
        return false;
    }
    out.probe_complete = saw_complete ? complete : (out.status == ProbeStatus::Ok);
    return true;
}

bool parse_host_limit_cur(JsonCursor& c, HostKernelLimit& out, std::string& err) {
    if (c.peek() != '{') {
        err = "host limit must be an object";
        return false;
    }
    if (!c.begin_object()) return cur_err(c, err);
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("limit"): {
                if (k == "limit") {
                    if (!parse_probe_entry_cur(c, "limit", out.limit, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("current"): {
                if (k == "current") {
                    if (!parse_probe_entry_cur(c, "current", out.current, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    return true;
}

bool parse_host_address_space_cur(JsonCursor& c, HostAddressSpace& out, std::string& err);

bool parse_host_snapshot_cur(JsonCursor& c, HostSnapshot& out, std::string& err) {
    if (c.peek() != '{') {
        err = "host snapshot must be an object";
        return false;
    }
    if (!c.begin_object()) return cur_err(c, err);
    bool has_physical_memory_bytes = false;
    bool has_allocator_free_bytes = false;
    bool has_allocator_largest = false;
    bool has_stack = false;
    bool has_alias = false;
    bool has_heap = false;
    bool has_aslr = false;
    bool has_address_space = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("physical_memory_bytes"): {
                if (k == "physical_memory_bytes") {
                    if (!parse_probe_entry_cur(c, "physical_memory_bytes", out.physical_memory_bytes, err)) return false;
                    has_physical_memory_bytes = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("physical_memory_used_bytes"): {
                if (k == "physical_memory_used_bytes") {
                    if (!parse_probe_entry_cur(c, "physical_memory_used_bytes", out.physical_memory_used_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("physical_memory_remaining_bytes"): {
                if (k == "physical_memory_remaining_bytes") {
                    if (!parse_probe_entry_cur(c, "physical_memory_remaining_bytes", out.physical_memory_remaining_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("non_system_memory_bytes"): {
                if (k == "non_system_memory_bytes") {
                    if (!parse_probe_entry_cur(c, "non_system_memory_bytes", out.non_system_memory_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("non_system_memory_used_bytes"): {
                if (k == "non_system_memory_used_bytes") {
                    if (!parse_probe_entry_cur(c, "non_system_memory_used_bytes", out.non_system_memory_used_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("heap_override_bytes"): {
                if (k == "heap_override_bytes") {
                    if (!parse_probe_entry_cur(c, "heap_override_bytes", out.heap_override_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allocator_total_bytes"): {
                if (k == "allocator_total_bytes") {
                    if (!parse_probe_entry_cur(c, "allocator_total_bytes", out.allocator_total_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allocator_free_bytes"): {
                if (k == "allocator_free_bytes") {
                    if (!parse_probe_entry_cur(c, "allocator_free_bytes", out.allocator_free_bytes, err)) return false;
                    has_allocator_free_bytes = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allocator_largest_free_block_bytes"): {
                if (k == "allocator_largest_free_block_bytes") {
                    if (!parse_probe_entry_cur(c, "allocator_largest_free_block_bytes", out.allocator_largest_free_block_bytes, err)) return false;
                    has_allocator_largest = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("kernel_resource_limit"): {
                if (k == "kernel_resource_limit") {
                    if (!parse_probe_entry_cur(c, "kernel_resource_limit", out.kernel_resource_limit, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("kernel_resource_used"): {
                if (k == "kernel_resource_used") {
                    if (!parse_probe_entry_cur(c, "kernel_resource_used", out.kernel_resource_used, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("available_thread_count"): {
                if (k == "available_thread_count") {
                    if (!parse_probe_entry_cur(c, "available_thread_count", out.available_thread_count, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("core_mask"): {
                if (k == "core_mask") {
                    if (!parse_probe_entry_cur(c, "core_mask", out.core_mask, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("core_count"): {
                if (k == "core_count") {
                    if (!parse_probe_entry_cur(c, "core_count", out.core_count, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("preferred_core"): {
                if (k == "preferred_core") {
                    if (!parse_probe_entry_cur(c, "preferred_core", out.preferred_core, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("affinity_mask"): {
                if (k == "affinity_mask") {
                    if (!parse_probe_entry_cur(c, "affinity_mask", out.affinity_mask, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("priority_mask"): {
                if (k == "priority_mask") {
                    if (!parse_probe_entry_cur(c, "priority_mask", out.priority_mask, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("stack"): {
                if (k == "stack") {
                    if (!parse_host_region_cur(c, "stack", out.stack, err)) return false;
                    has_stack = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("alias"): {
                if (k == "alias") {
                    if (!parse_host_region_cur(c, "alias", out.alias, err)) return false;
                    has_alias = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("heap"): {
                if (k == "heap") {
                    if (!parse_host_region_cur(c, "heap", out.heap, err)) return false;
                    has_heap = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("aslr"): {
                if (k == "aslr") {
                    if (!parse_host_region_cur(c, "aslr", out.aslr, err)) return false;
                    has_aslr = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("thread_limit"): {
                if (k == "thread_limit") {
                    if (!parse_host_limit_cur(c, out.thread_limit, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("event_limit"): {
                if (k == "event_limit") {
                    if (!parse_host_limit_cur(c, out.event_limit, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("transfer_memory_limit"): {
                if (k == "transfer_memory_limit") {
                    if (!parse_host_limit_cur(c, out.transfer_memory_limit, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("session_limit"): {
                if (k == "session_limit") {
                    if (!parse_host_limit_cur(c, out.session_limit, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("memory_limit"): {
                if (k == "memory_limit") {
                    if (!parse_host_limit_cur(c, out.memory_limit, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("address_space"): {
                if (k == "address_space") {
                    if (!parse_host_address_space_cur(c, out.address_space, err)) return false;
                    has_address_space = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_physical_memory_bytes) { err = "Missing host probe physical_memory_bytes"; return false; }
    if (!has_allocator_free_bytes) { err = "Missing host probe allocator_free_bytes"; return false; }
    if (!has_allocator_largest) { err = "Missing host probe allocator_largest_free_block_bytes"; return false; }
    if (!has_stack) { err = "Missing host region stack"; return false; }
    if (!has_alias) { err = "Missing host region alias"; return false; }
    if (!has_heap) { err = "Missing host region heap"; return false; }
    if (!has_aslr) { err = "Missing host region aslr"; return false; }
    if (!has_address_space) { err = "Missing host address_space"; return false; }
    return true;
}

}  // namespace

namespace {

using namespace detail;

bool parse_host_address_space_cur(JsonCursor& c, HostAddressSpace& out, std::string& err) {
    if (c.peek() != '{') {
        err = "Missing host address_space";
        return false;
    }
    if (!c.begin_object()) return cur_err(c, err);
    bool has_total = false;
    bool has_mapped = false;
    bool has_unmapped = false;
    bool has_largest = false;
    bool has_aligned = false;
    bool has_alignment = false;
    bool has_margin = false;
    bool has_status = false;
    bool has_raw_result = false;
    bool saw_complete = false;
    bool complete = false;
    std::string status;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("total_bytes"): {
                if (k == "total_bytes") {
                    if (!nullable_u64(c, "total_bytes", out.total_bytes, err)) return false;
                    has_total = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("mapped_bytes"): {
                if (k == "mapped_bytes") {
                    if (!nullable_u64(c, "mapped_bytes", out.mapped_bytes, err)) return false;
                    has_mapped = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("unmapped_bytes"): {
                if (k == "unmapped_bytes") {
                    if (!nullable_u64(c, "unmapped_bytes", out.unmapped_bytes, err)) return false;
                    has_unmapped = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("largest_contiguous_unmapped_bytes"): {
                if (k == "largest_contiguous_unmapped_bytes") {
                    if (!nullable_u64(c, "largest_contiguous_unmapped_bytes", out.largest_contiguous_unmapped_bytes, err)) return false;
                    has_largest = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("aligned_free_span_bytes"): {
                if (k == "aligned_free_span_bytes") {
                    if (!nullable_u64(c, "aligned_free_span_bytes", out.aligned_free_span_bytes, err)) return false;
                    has_aligned = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("alignment_bytes"): {
                if (k == "alignment_bytes") {
                    if (!val_u64(c, "alignment_bytes", out.alignment_bytes, err)) return false;
                    has_alignment = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("margin_bytes"): {
                if (k == "margin_bytes") {
                    if (!val_u64(c, "margin_bytes", out.margin_bytes, err)) return false;
                    has_margin = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("unmapped_span_count"): {
                if (k == "unmapped_span_count") {
                    if (!optional_u32_or_null(c, "unmapped_span_count", out.unmapped_span_count, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("status"): {
                if (k == "status") {
                    if (!val_str(c, "status", status, err)) return false;
                    has_status = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("raw_result"): {
                if (k == "raw_result") {
                    if (!val_u32(c, "raw_result", out.raw_result, err)) return false;
                    has_raw_result = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("probe_complete"): {
                if (k == "probe_complete") {
                    if (c.peek() != 't' && c.peek() != 'f') {
                        err = "probe_complete must be a boolean";
                        return false;
                    }
                    if (!c.read_bool(complete)) return cur_err(c, err);
                    saw_complete = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_total) { err = "Missing total_bytes"; return false; }
    if (!has_mapped) { err = "Missing mapped_bytes"; return false; }
    if (!has_unmapped) { err = "Missing unmapped_bytes"; return false; }
    if (!has_largest) { err = "Missing largest_contiguous_unmapped_bytes"; return false; }
    if (!has_aligned) { err = "Missing aligned_free_span_bytes"; return false; }
    if (!has_alignment) { err = "Missing required uint64 field: alignment_bytes"; return false; }
    if (out.alignment_bytes == 0ULL) {
        err = "address_space.alignment_bytes must be >= 1";
        return false;
    }
    if (!has_margin) { err = "Missing required uint64 field: margin_bytes"; return false; }
    if (!has_status || status.empty() || !parse_probe_status_strict(status, out.status)) {
        err = "Invalid address_space status";
        return false;
    }
    if (!has_raw_result) { err = "Missing required uint64 field: raw_result"; return false; }
    out.probe_complete = saw_complete ? complete : (out.status == ProbeStatus::Ok);
    return true;
}

bool parse_observation_array_cur(JsonCursor& c, std::vector<StructuredError>& out, std::string& err) {
    if (!expect_arr(c, err, "observations must be an array")) return false;
    while (true) {
        bool more = false;
        if (!c.next_elem(more)) return cur_err(c, err);
        if (!more) break;
        if (c.peek() != '{') {
            err = "observation entries must be objects";
            return false;
        }
        StructuredError error{};
        if (!parse_error_obj_cur(c, error, err)) return false;
        out.push_back(std::move(error));
    }
    return true;
}

inline bool valid_identity_status(const std::string& s) noexcept {
    return s == "ok" || s == "unknown" || s == "unavailable" || s == "unsupported" ||
           s == "not_tested" || s == "failed";
}

bool parse_allocation_capability_cur(JsonCursor& c, HostAllocationCapability& cap, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_tested = false;
    bool has_status = false;
    bool has_requested = false;
    bool has_mapped = false;
    bool has_raw_result = false;
    bool has_stop_reason = false;
    std::string status;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("tested"): {
                if (k == "tested") {
                    if (!val_bool(c, "tested", cap.tested, err)) return false;
                    has_tested = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("status"): {
                if (k == "status") {
                    if (!val_str(c, "status", status, err)) return false;
                    has_status = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("requested_bytes"): {
                if (k == "requested_bytes") {
                    if (!nullable_u64(c, "requested_bytes", cap.requested_bytes, err)) return false;
                    has_requested = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("mapped_bytes"): {
                if (k == "mapped_bytes") {
                    if (!nullable_u64(c, "mapped_bytes", cap.mapped_bytes, err)) return false;
                    has_mapped = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("raw_result"): {
                if (k == "raw_result") {
                    if (!val_u32(c, "raw_result", cap.raw_result, err)) return false;
                    has_raw_result = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("last_attempted_bytes"): {
                if (k == "last_attempted_bytes") {
                    if (!nullable_u64(c, "last_attempted_bytes", cap.last_attempted_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("largest_reserved_bytes"): {
                if (k == "largest_reserved_bytes") {
                    if (!nullable_u64(c, "largest_reserved_bytes", cap.largest_reserved_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("alignment_pool_safety_reserve_bytes"): {
                if (k == "alignment_pool_safety_reserve_bytes") {
                    if (!nullable_u64(c, "alignment_pool_safety_reserve_bytes", cap.alignment_pool_safety_reserve_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("largest_verified_bytes"): {
                if (k == "largest_verified_bytes") {
                    if (!nullable_u64(c, "largest_verified_bytes", cap.largest_verified_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("safety_reserve_bytes"): {
                if (k == "safety_reserve_bytes") {
                    if (!nullable_u64(c, "safety_reserve_bytes", cap.safety_reserve_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("preflight_ceiling_bytes"): {
                if (k == "preflight_ceiling_bytes") {
                    if (!nullable_u64(c, "preflight_ceiling_bytes", cap.preflight_ceiling_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("alignment_bytes"): {
                if (k == "alignment_bytes") {
                    if (!val_u64(c, "alignment_bytes", cap.alignment_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("stop_reason"): {
                if (k == "stop_reason") {
                    if (!val_str(c, "stop_reason", cap.stop_reason, err)) return false;
                    has_stop_reason = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("detail"): {
                if (k == "detail") {
                    if (!val_str(c, "detail", cap.detail, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_tested) { err = "Missing required boolean field: tested"; return false; }
    if (!has_status || status.empty() || !parse_allocation_capability_status(status, cap.status)) {
        err = "Invalid allocation_capability.status";
        return false;
    }
    if (!has_requested) { err = "Missing requested_bytes"; return false; }
    if (!has_mapped) { err = "Missing mapped_bytes"; return false; }
    if (!has_raw_result) { err = "Missing required uint64 field: raw_result"; return false; }
    if (!has_stop_reason && cap.tested) {
        cap.stop_reason = "unknown";
    }
    return true;
}

bool parse_host_graphics_cur(JsonCursor& c, HostGraphicsObservation& out, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    auto valid_cap = [](const std::string& s) noexcept {
        return s == "ok" || s == "not_tested" || s == "unsupported" || s == "unavailable" ||
               s == "failed" || s == "cancelled" || s == "integrity_failed" || s == "unknown";
    };
    bool has_vulkan = false;
    bool has_egl = false;
    bool has_jit = false;
    bool has_video = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        const auto cap_field = [&](const char* name, std::string& dest, bool& seen) {
            if (!val_str(c, name, dest, err)) return false;
            if (dest.empty() || !valid_cap(dest)) {
                err = std::string("Invalid graphics.") + name;
                return false;
            }
            seen = true;
            return true;
        };
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("vulkan_status"): {
                if (k == "vulkan_status") {
                    if (!cap_field("vulkan_status", out.vulkan_status, has_vulkan)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("egl_gles_status"): {
                if (k == "egl_gles_status") {
                    if (!cap_field("egl_gles_status", out.egl_gles_status, has_egl)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("jit_status"): {
                if (k == "jit_status") {
                    if (!cap_field("jit_status", out.jit_status, has_jit)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("video_decoder_status"): {
                if (k == "video_decoder_status") {
                    if (!cap_field("video_decoder_status", out.video_decoder_status, has_video)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("memory_budget_status"): {
                if (k == "memory_budget_status") {
                    bool seen = false;
                    if (!cap_field("memory_budget_status", out.memory_budget_status, seen)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("device_name"): {
                if (k == "device_name") {
                    if (!val_str(c, "device_name", out.device_name, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("driver_name"): {
                if (k == "driver_name") {
                    if (!val_str(c, "driver_name", out.driver_name, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("driver_info"): {
                if (k == "driver_info") {
                    if (!val_str(c, "driver_info", out.driver_info, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("features"): {
                if (k == "features") {
                    if (!val_str(c, "features", out.features, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("queue_family_count"): {
                if (k == "queue_family_count") {
                    if (!optional_u32_or_null(c, "queue_family_count", out.queue_family_count, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("api_version"): {
                if (k == "api_version") {
                    if (!optional_u32_or_null(c, "api_version", out.api_version, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("extension_count"): {
                if (k == "extension_count") {
                    if (!optional_u32_or_null(c, "extension_count", out.extension_count, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("device_local_bytes"): {
                if (k == "device_local_bytes") {
                    if (!nullable_u64(c, "device_local_bytes", out.device_local_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("device_local_budget_bytes"): {
                if (k == "device_local_budget_bytes") {
                    if (!nullable_u64(c, "device_local_budget_bytes", out.device_local_budget_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_vulkan) { err = "Missing required string field: vulkan_status"; return false; }
    if (!has_egl) { err = "Missing required string field: egl_gles_status"; return false; }
    if (!has_jit) { err = "Missing required string field: jit_status"; return false; }
    if (!has_video) { err = "Missing required string field: video_decoder_status"; return false; }
    return true;
}

bool parse_host_profile_cur(JsonCursor& c, HostProfile& out, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_profile_version = false;
    bool has_program_id = false;
    bool has_title_name = false;
    bool has_title_identity_status = false;
    bool has_console_generation = false;
    bool is_real_hardware = false;
    bool has_startup = false;
    bool has_post_init = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("profile_version"): {
                if (k == "profile_version") {
                    if (!val_str(c, "profile_version", out.profile_version, err)) return false;
                    has_profile_version = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("program_id"): {
                if (k == "program_id") {
                    has_program_id = true;
                    if (c.try_null()) {
                        out.program_id.reset();
                    } else {
                        if (c.peek() != '"') {
                            err = "host_profile.program_id must match 0x and 16 hex digits";
                            return false;
                        }
                        std::string text;
                        if (!c.read_string(text)) return cur_err(c, err);
                        if (!valid_program_id_text(text)) {
                            err = "host_profile.program_id must match 0x and 16 hex digits";
                            return false;
                        }
                        out.program_id = std::move(text);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("title_name"): {
                if (k == "title_name") {
                    if (!val_str(c, "title_name", out.title_name, err)) return false;
                    has_title_name = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("title_identity_status"): {
                if (k == "title_identity_status") {
                    if (!val_str(c, "title_identity_status", out.title_identity_status, err)) return false;
                    has_title_identity_status = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("console_generation"): {
                if (k == "console_generation") {
                    if (!val_str(c, "console_generation", out.console_generation, err)) return false;
                    has_console_generation = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("is_real_hardware"): {
                if (k == "is_real_hardware") {
                    if (!val_bool(c, "is_real_hardware", out.is_real_hardware, err)) return false;
                    is_real_hardware = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("startup"): {
                if (k == "startup") {
                    if (!parse_host_snapshot_cur(c, out.startup, err)) return false;
                    has_startup = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("post_init"): {
                if (k == "post_init") {
                    if (!parse_host_snapshot_cur(c, out.post_init, err)) return false;
                    has_post_init = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("syscall_observations"): {
                if (k == "syscall_observations") {
                    if (!parse_observation_array_cur(c, out.syscall_observations, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("service_observations"): {
                if (k == "service_observations") {
                    if (!parse_observation_array_cur(c, out.service_observations, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allocation_capability"): {
                if (k == "allocation_capability") {
                    if (c.try_null()) {
                        out.allocation_capability.reset();
                    } else {
                        if (c.peek() != '{') {
                            err = "host_profile.allocation_capability must be an object or null";
                            return false;
                        }
                        HostAllocationCapability cap{};
                        if (!parse_allocation_capability_cur(c, cap, err)) return false;
                        out.allocation_capability = std::move(cap);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("application_version"): {
                if (k == "application_version") {
                    if (!val_str(c, "application_version", out.application_version, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("application_version_status"): {
                if (k == "application_version_status") {
                    if (!val_str(c, "application_version_status", out.application_version_status, err)) return false;
                    if (!valid_identity_status(out.application_version_status)) {
                        err = "Invalid application_version_status";
                        return false;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("launch_context"): {
                if (k == "launch_context") {
                    if (!val_str(c, "launch_context", out.launch_context, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("launch_context_status"): {
                if (k == "launch_context_status") {
                    if (!val_str(c, "launch_context_status", out.launch_context_status, err)) return false;
                    if (!valid_identity_status(out.launch_context_status)) {
                        err = "Invalid launch_context_status";
                        return false;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("hos_version"): {
                if (k == "hos_version") {
                    if (!val_str(c, "hos_version", out.hos_version, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("hos_version_status"): {
                if (k == "hos_version_status") {
                    if (!val_str(c, "hos_version_status", out.hos_version_status, err)) return false;
                    if (!valid_identity_status(out.hos_version_status)) {
                        err = "Invalid hos_version_status";
                        return false;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("hen_identity"): {
                if (k == "hen_identity") {
                    if (!val_str(c, "hen_identity", out.hen_identity, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("hen_identity_status"): {
                if (k == "hen_identity_status") {
                    if (!val_str(c, "hen_identity_status", out.hen_identity_status, err)) return false;
                    if (!valid_identity_status(out.hen_identity_status)) {
                        err = "Invalid hen_identity_status";
                        return false;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("loader_identity"): {
                if (k == "loader_identity") {
                    if (!val_str(c, "loader_identity", out.loader_identity, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("loader_identity_status"): {
                if (k == "loader_identity_status") {
                    if (!val_str(c, "loader_identity_status", out.loader_identity_status, err)) return false;
                    if (!valid_identity_status(out.loader_identity_status)) {
                        err = "Invalid loader_identity_status";
                        return false;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("kaibench_build_version"): {
                if (k == "kaibench_build_version") {
                    if (!val_str(c, "kaibench_build_version", out.kaibench_build_version, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("kaibench_build_status"): {
                if (k == "kaibench_build_status") {
                    if (!val_str(c, "kaibench_build_status", out.kaibench_build_status, err)) return false;
                    if (!valid_identity_status(out.kaibench_build_status)) {
                        err = "Invalid kaibench_build_status";
                        return false;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("donor_modules_status"): {
                if (k == "donor_modules_status") {
                    if (!val_str(c, "donor_modules_status", out.donor_modules_status, err)) return false;
                    if (!valid_identity_status(out.donor_modules_status)) {
                        err = "Invalid donor_modules_status";
                        return false;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("bootstrap_entrypoint_status"): {
                if (k == "bootstrap_entrypoint_status") {
                    if (!val_str(c, "bootstrap_entrypoint_status", out.bootstrap_entrypoint_status, err)) return false;
                    if (!valid_identity_status(out.bootstrap_entrypoint_status)) {
                        err = "Invalid bootstrap_entrypoint_status";
                        return false;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("kaibench_footprint_bytes"): {
                if (k == "kaibench_footprint_bytes") {
                    if (!parse_probe_entry_cur(c, "kaibench_footprint_bytes", out.kaibench_footprint_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("later_snapshots"): {
                if (k == "later_snapshots") {
                    if (!expect_arr(c, err, "host_profile.later_snapshots must be an array")) return false;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        if (c.peek() != '{') {
                            err = "host_profile.later_snapshots entries must be objects";
                            return false;
                        }
                        HostSnapshot parsed{};
                        if (!parse_host_snapshot_cur(c, parsed, err)) return false;
                        out.later_snapshots.push_back(std::move(parsed));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("graphics"): {
                if (k == "graphics") {
                    if (c.peek() != '{') {
                        err = "host_profile.graphics must be an object";
                        return false;
                    }
                    if (!parse_host_graphics_cur(c, out.graphics, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_profile_version || (out.profile_version != "1" && out.profile_version != "2")) {
        err = "host_profile.profile_version must be \"1\" or \"2\"";
        return false;
    }
    if (!has_program_id) { err = "Missing host_profile.program_id"; return false; }
    if (!has_title_name) { err = "Missing required string field: title_name"; return false; }
    if (!has_title_identity_status || out.title_identity_status.empty() ||
        (out.title_identity_status != "ok" && out.title_identity_status != "unknown" &&
         out.title_identity_status != "unavailable")) {
        err = "Invalid host_profile.title_identity_status";
        return false;
    }
    if (!has_console_generation || out.console_generation.empty() ||
        !is_known_console_generation(out.console_generation)) {
        err = "Invalid host_profile.console_generation";
        return false;
    }
    if (!is_real_hardware) { err = "Missing required boolean field: is_real_hardware"; return false; }
    if (!has_startup || !has_post_init) {
        err = "host_profile startup and post_init must be objects";
        return false;
    }
    return true;
}

}  // namespace

namespace {

using namespace detail;

bool parse_metrics_cur(JsonCursor& c, WorkloadResult& r, std::string& err) {
    if (!expect_obj(c, err, "Field must be an object: metrics")) return false;
    bool has_unit = false;
    bool has_work_unit = false;
    bool has_warmup = false;
    bool has_sample = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("unit"): {
                if (k == "unit") {
                    if (!val_str(c, "unit", r.metrics.unit, err)) return false;
                    has_unit = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("median_value"): {
                if (k == "median_value") {
                    if (!opt_double(c, "median_value", r.metrics.median_value, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("mean_value"): {
                if (k == "mean_value") {
                    if (!opt_double(c, "mean_value", r.metrics.mean_value, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("stddev_value"): {
                if (k == "stddev_value") {
                    if (!opt_double(c, "stddev_value", r.metrics.stddev_value, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("cv_percent"): {
                if (k == "cv_percent") {
                    if (!opt_double(c, "cv_percent", r.metrics.cv_percent, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("min_value"): {
                if (k == "min_value") {
                    if (!opt_double(c, "min_value", r.metrics.min_value, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("max_value"): {
                if (k == "max_value") {
                    if (!opt_double(c, "max_value", r.metrics.max_value, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("median_duration_ns"): {
                if (k == "median_duration_ns") {
                    if (!opt_u64(c, "median_duration_ns", r.metrics.median_duration_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("total_duration_ns"): {
                if (k == "total_duration_ns") {
                    if (!opt_u64(c, "total_duration_ns", r.metrics.total_duration_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("work_count"): {
                if (k == "work_count") {
                    if (!opt_u64(c, "work_count", r.metrics.work_count, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("work_unit"): {
                if (k == "work_unit") {
                    if (!val_str(c, "work_unit", r.metrics.work_unit, err)) return false;
                    has_work_unit = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("warmup_count"): {
                if (k == "warmup_count") {
                    if (!val_u32(c, "warmup_count", r.metrics.warmup_count, err)) return false;
                    has_warmup = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("sample_count"): {
                if (k == "sample_count") {
                    if (!val_u32(c, "sample_count", r.metrics.sample_count, err)) return false;
                    has_sample = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_unit) { err = "Missing required string field: unit"; return false; }
    if (r.metrics.unit.empty()) { err = "Field must be non-empty: unit"; return false; }
    if (!is_canonical_result_unit(r.metrics.unit)) {
        err = "Non-canonical result unit: " + r.metrics.unit;
        return false;
    }
    if (!has_work_unit) { err = "Missing required string field: work_unit"; return false; }
    if (!has_warmup) { err = "Missing required uint64 field: warmup_count"; return false; }
    if (!has_sample) { err = "Missing required uint64 field: sample_count"; return false; }
    return true;
}

bool parse_raw_sample_cur(JsonCursor& c, SampleRecord& sr, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_duration = false;
    bool has_frame_durations = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("duration_ns"): {
                if (k == "duration_ns") {
                    if (!val_u64(c, "duration_ns", sr.duration_ns, err)) return false;
                    has_duration = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("value"): {
                if (k == "value") {
                    if (!opt_double(c, "value", sr.value, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("observed_core_before"): {
                if (k == "observed_core_before") {
                    if (!opt_u32(c, "observed_core_before", sr.observed_core_before, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("observed_core_after"): {
                if (k == "observed_core_after") {
                    if (!opt_u32(c, "observed_core_after", sr.observed_core_after, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("raw_duration_ns"): {
                if (k == "raw_duration_ns") {
                    if (!opt_u64(c, "raw_duration_ns", sr.raw_duration_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("control_loop_ns"): {
                if (k == "control_loop_ns") {
                    if (!opt_u64(c, "control_loop_ns", sr.control_loop_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("cpu_submit_ns"): {
                if (k == "cpu_submit_ns") {
                    if (!opt_u64(c, "cpu_submit_ns", sr.cpu_submit_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("cpu_record_ns"): {
                if (k == "cpu_record_ns") {
                    if (!opt_u64(c, "cpu_record_ns", sr.cpu_record_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("cpu_queue_submit_ns"): {
                if (k == "cpu_queue_submit_ns") {
                    if (!opt_u64(c, "cpu_queue_submit_ns", sr.cpu_queue_submit_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("worker_observations"): {
                if (k == "worker_observations") {
                    if (!parse_worker_observations_arr(c, sr.worker_observations, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("frame_durations_ns"): {
                if (k == "frame_durations_ns") {
                    if (!expect_arr(c, err, "Field must be an array: frame_durations_ns")) return false;
                    has_frame_durations = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        const char ch = c.peek();
                        if (ch != '-' && (ch < '0' || ch > '9')) {
                            err = "frame_durations_ns entries must be non-negative integers";
                            return false;
                        }
                        JsonNumber n{};
                        if (!read_num_tok(c, n, err)) return false;
                        const auto uv = n.as_u64();
                        if (!uv.has_value()) {
                            err = "frame_durations_ns entries must be non-negative integers";
                            return false;
                        }
                        sr.frame_durations_ns.push_back(*uv);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_duration) { err = "Missing required uint64 field: duration_ns"; return false; }
    if (!has_frame_durations) { err = "Missing required array field: frame_durations_ns"; return false; }
    return true;
}

bool parse_validation_cur(JsonCursor& c, ValidationReport& v, std::string& err) {
    if (!expect_obj(c, err, "Field must be an object: validation")) return false;
    bool has_checked = false;
    bool has_passed = false;
    bool has_expected = false;
    bool has_actual = false;
    bool has_detail = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("checked"): {
                if (k == "checked") {
                    if (!val_bool(c, "checked", v.checked, err)) return false;
                    has_checked = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("passed"): {
                if (k == "passed") {
                    if (!val_bool(c, "passed", v.passed, err)) return false;
                    has_passed = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("expected_digest"): {
                if (k == "expected_digest") {
                    if (!val_str(c, "expected_digest", v.expected_digest, err)) return false;
                    has_expected = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("actual_digest"): {
                if (k == "actual_digest") {
                    if (!val_str(c, "actual_digest", v.actual_digest, err)) return false;
                    has_actual = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("detail"): {
                if (k == "detail") {
                    if (!val_str(c, "detail", v.detail, err)) return false;
                    has_detail = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_checked) { err = "Missing required boolean field: checked"; return false; }
    if (!has_passed) { err = "Missing required boolean field: passed"; return false; }
    if (!has_expected) { err = "Missing required string field: expected_digest"; return false; }
    if (!has_actual) { err = "Missing required string field: actual_digest"; return false; }
    if (!has_detail) { err = "Missing required string field: detail"; return false; }
    return true;
}

bool parse_optional_bool_strict_cur(JsonCursor& c, const char* key, bool& out, std::string& err) {
    const char ch = c.peek();
    if (ch != 't' && ch != 'f') {
        err = std::string("Field must be a boolean: ") + key;
        return false;
    }
    if (!c.read_bool(out)) return cur_err(c, err);
    return true;
}

bool parse_affinity_cur(JsonCursor& c, AffinityReport& a, std::string& err) {
    if (!expect_obj(c, err, "Field must be an object: affinity")) return false;
    bool has_pin_requested = false;
    bool has_pin_succeeded = false;
    bool has_migrated = false;
    bool has_target_cores = false;
    bool has_observed_cores = false;
    bool has_error = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("pin_requested"): {
                if (k == "pin_requested") {
                    if (!val_bool(c, "pin_requested", a.pin_requested, err)) return false;
                    has_pin_requested = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("pin_supported"): {
                if (k == "pin_supported") {
                    if (!parse_optional_bool_strict_cur(c, "pin_supported", a.pin_supported, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("pin_succeeded"): {
                if (k == "pin_succeeded") {
                    if (!val_bool(c, "pin_succeeded", a.pin_succeeded, err)) return false;
                    has_pin_succeeded = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("verified"): {
                if (k == "verified") {
                    if (!parse_optional_bool_strict_cur(c, "verified", a.verified, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("migrated"): {
                if (k == "migrated") {
                    if (!val_bool(c, "migrated", a.migrated, err)) return false;
                    has_migrated = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("worker_observations"): {
                if (k == "worker_observations") {
                    if (!parse_worker_observations_arr(c, a.worker_observations, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("target_cores"): {
                if (k == "target_cores") {
                    if (!expect_arr(c, err, "Field must be an array: target_cores")) return false;
                    has_target_cores = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        const char ch = c.peek();
                        if (ch != '-' && (ch < '0' || ch > '9')) {
                            err = "affinity.target_cores entries must be non-negative integers";
                            return false;
                        }
                        JsonNumber n{};
                        if (!read_num_tok(c, n, err)) return false;
                        const auto iv = n.as_i64();
                        if (!iv.has_value() || *iv < 0) {
                            err = "affinity.target_cores entries must be non-negative integers";
                            return false;
                        }
                        a.target_cores.push_back(checked_integer<std::int32_t>(*iv, "target_cores"));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("observed_cores"): {
                if (k == "observed_cores") {
                    if (!expect_arr(c, err, "Field must be an array: observed_cores")) return false;
                    has_observed_cores = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        const char ch = c.peek();
                        if (ch != '-' && (ch < '0' || ch > '9')) {
                            err = "affinity.observed_cores entries must be non-negative integers";
                            return false;
                        }
                        JsonNumber n{};
                        if (!read_num_tok(c, n, err)) return false;
                        const auto uv = n.as_u64();
                        if (!uv.has_value()) {
                            err = "affinity.observed_cores entries must be non-negative integers";
                            return false;
                        }
                        a.observed_cores.push_back(checked_integer<std::uint32_t>(*uv, "observed_cores"));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("error"): {
                if (k == "error") {
                    has_error = true;
                    if (!c.try_null()) {
                        if (c.peek() != '{') {
                            err = "affinity.error must be object or null";
                            return false;
                        }
                        StructuredError se{};
                        if (!parse_error_obj_cur(c, se, err)) return false;
                        a.error = std::move(se);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_pin_requested) { err = "Missing required boolean field: pin_requested"; return false; }
    if (!has_pin_succeeded) { err = "Missing required boolean field: pin_succeeded"; return false; }
    if (!has_migrated) { err = "Missing required boolean field: migrated"; return false; }
    if (!has_target_cores) { err = "Missing required array field: target_cores"; return false; }
    if (!has_observed_cores) { err = "Missing required array field: observed_cores"; return false; }
    if (!has_error) { err = "Missing affinity.error field"; return false; }
    return true;
}

bool parse_memory_meta_cur(JsonCursor& c, MemoryWorkloadMeta& mm, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_working_set = false;
    bool has_alignment = false;
    bool has_access_pattern = false;
    bool has_regime_hint = false;
    bool has_payload = false;
    bool has_bus = false;
    bool has_steps = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("working_set_bytes"): {
                if (k == "working_set_bytes") {
                    if (!val_u64(c, "working_set_bytes", mm.working_set_bytes, err)) return false;
                    has_working_set = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("alignment_bytes"): {
                if (k == "alignment_bytes") {
                    if (!val_u32(c, "alignment_bytes", mm.alignment_bytes, err)) return false;
                    has_alignment = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("access_pattern"): {
                if (k == "access_pattern") {
                    if (!val_str(c, "access_pattern", mm.access_pattern, err)) return false;
                    has_access_pattern = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("regime_hint"): {
                if (k == "regime_hint") {
                    if (!val_str(c, "regime_hint", mm.regime_hint, err)) return false;
                    has_regime_hint = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("payload_bytes_per_sample"): {
                if (k == "payload_bytes_per_sample") {
                    if (!val_u64(c, "payload_bytes_per_sample", mm.payload_bytes_per_sample, err)) return false;
                    has_payload = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("bus_traffic_bytes_per_sample"): {
                if (k == "bus_traffic_bytes_per_sample") {
                    if (!val_u64(c, "bus_traffic_bytes_per_sample", mm.bus_traffic_bytes_per_sample, err)) return false;
                    has_bus = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("logical_rw_bytes_per_sample"): {
                if (k == "logical_rw_bytes_per_sample") {
                    if (!opt_u64(c, "logical_rw_bytes_per_sample", mm.logical_rw_bytes_per_sample, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("traffic_accounting_model"): {
                if (k == "traffic_accounting_model") {
                    if (!val_str(c, "traffic_accounting_model", mm.traffic_accounting_model, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("steps_per_sample"): {
                if (k == "steps_per_sample") {
                    if (!val_u64(c, "steps_per_sample", mm.steps_per_sample, err)) return false;
                    has_steps = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("control_loop_ns"): {
                if (k == "control_loop_ns") {
                    if (!opt_u64(c, "control_loop_ns", mm.control_loop_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("raw_median_batch_ns"): {
                if (k == "raw_median_batch_ns") {
                    if (!opt_u64(c, "raw_median_batch_ns", mm.raw_median_batch_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("net_median_batch_ns"): {
                if (k == "net_median_batch_ns") {
                    if (!opt_u64(c, "net_median_batch_ns", mm.net_median_batch_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("min_timer_resolution_ns"): {
                if (k == "min_timer_resolution_ns") {
                    if (!opt_u64(c, "min_timer_resolution_ns", mm.min_timer_resolution_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_working_set || mm.working_set_bytes == 0ULL) {
        err = "memory_meta.working_set_bytes must be >= 1";
        return false;
    }
    if (!has_alignment || mm.alignment_bytes == 0U) {
        err = "memory_meta.alignment_bytes must be >= 1";
        return false;
    }
    if (!has_access_pattern) { err = "Missing required string field: access_pattern"; return false; }
    if (mm.access_pattern.empty()) { err = "Field must be non-empty: access_pattern"; return false; }
    if (!has_regime_hint) { err = "Missing required string field: regime_hint"; return false; }
    if (!has_payload) { err = "Missing required uint64 field: payload_bytes_per_sample"; return false; }
    if (!has_bus) { err = "Missing required uint64 field: bus_traffic_bytes_per_sample"; return false; }
    if (!has_steps) { err = "Missing required uint64 field: steps_per_sample"; return false; }
    return true;
}

bool parse_graphics_meta_cur(JsonCursor& c, GraphicsWorkloadMeta& gm, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_width = false;
    bool has_height = false;
    bool has_msaa = false;
    bool has_color = false;
    bool has_depth = false;
    bool has_tris = false;
    bool has_draws = false;
    bool has_frames = false;
    bool has_present_mode = false;
    bool has_vs_sha = false;
    bool has_fs_sha = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("width"): {
                if (k == "width") {
                    if (!val_u32(c, "width", gm.width, err)) return false;
                    has_width = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("height"): {
                if (k == "height") {
                    if (!val_u32(c, "height", gm.height, err)) return false;
                    has_height = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("sample_count_msaa"): {
                if (k == "sample_count_msaa") {
                    if (!val_u32(c, "sample_count_msaa", gm.sample_count_msaa, err)) return false;
                    has_msaa = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("color_format"): {
                if (k == "color_format") {
                    if (!val_str(c, "color_format", gm.color_format, err)) return false;
                    has_color = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("depth_format"): {
                if (k == "depth_format") {
                    if (!val_str(c, "depth_format", gm.depth_format, err)) return false;
                    has_depth = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("triangles_per_frame"): {
                if (k == "triangles_per_frame") {
                    if (!val_u64(c, "triangles_per_frame", gm.triangles_per_frame, err)) return false;
                    has_tris = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("draw_calls_per_frame"): {
                if (k == "draw_calls_per_frame") {
                    if (!val_u64(c, "draw_calls_per_frame", gm.draw_calls_per_frame, err)) return false;
                    has_draws = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("completed_frames"): {
                if (k == "completed_frames") {
                    if (!val_u64(c, "completed_frames", gm.completed_frames, err)) return false;
                    has_frames = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("mean_fps"): {
                if (k == "mean_fps") {
                    if (!opt_double(c, "mean_fps", gm.mean_fps, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("median_frame_ms"): {
                if (k == "median_frame_ms") {
                    if (!opt_double(c, "median_frame_ms", gm.median_frame_ms, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("median_frame_ns"): {
                if (k == "median_frame_ns") {
                    if (!opt_u64(c, "median_frame_ns", gm.median_frame_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("p95_frame_ns"): {
                if (k == "p95_frame_ns") {
                    if (!opt_u64(c, "p95_frame_ns", gm.p95_frame_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("p99_frame_ns"): {
                if (k == "p99_frame_ns") {
                    if (!opt_u64(c, "p99_frame_ns", gm.p99_frame_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("cpu_submit_median_ns"): {
                if (k == "cpu_submit_median_ns") {
                    if (!opt_u64(c, "cpu_submit_median_ns", gm.cpu_submit_median_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("gpu_exec_median_ns"): {
                if (k == "gpu_exec_median_ns") {
                    if (!opt_u64(c, "gpu_exec_median_ns", gm.gpu_exec_median_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("fps_basis"): {
                if (k == "fps_basis") {
                    if (!val_str(c, "fps_basis", gm.fps_basis, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("presented_fps"): {
                if (k == "presented_fps") {
                    if (!opt_double(c, "presented_fps", gm.presented_fps, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("cpu_record_median_ns"): {
                if (k == "cpu_record_median_ns") {
                    if (!opt_u64(c, "cpu_record_median_ns", gm.cpu_record_median_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("cpu_queue_submit_median_ns"): {
                if (k == "cpu_queue_submit_median_ns") {
                    if (!opt_u64(c, "cpu_queue_submit_median_ns", gm.cpu_queue_submit_median_ns, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("presentation_mode"): {
                if (k == "presentation_mode") {
                    if (!val_str(c, "presentation_mode", gm.presentation_mode, err)) return false;
                    has_present_mode = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("vertex_shader_sha256"): {
                if (k == "vertex_shader_sha256") {
                    if (!val_str(c, "vertex_shader_sha256", gm.vertex_shader_sha256, err)) return false;
                    has_vs_sha = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("fragment_shader_sha256"): {
                if (k == "fragment_shader_sha256") {
                    if (!val_str(c, "fragment_shader_sha256", gm.fragment_shader_sha256, err)) return false;
                    has_fs_sha = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_width || gm.width == 0U) { err = "graphics_meta.width must be >= 1"; return false; }
    if (!has_height || gm.height == 0U) { err = "graphics_meta.height must be >= 1"; return false; }
    if (!has_msaa || gm.sample_count_msaa == 0U) {
        err = "graphics_meta.sample_count_msaa must be >= 1";
        return false;
    }
    if (!has_color) { err = "Missing required string field: color_format"; return false; }
    if (gm.color_format.empty()) { err = "Field must be non-empty: color_format"; return false; }
    if (!has_depth) { err = "Missing required string field: depth_format"; return false; }
    if (gm.depth_format.empty()) { err = "Field must be non-empty: depth_format"; return false; }
    if (!has_tris) { err = "Missing required uint64 field: triangles_per_frame"; return false; }
    if (!has_draws) { err = "Missing required uint64 field: draw_calls_per_frame"; return false; }
    if (!has_frames) { err = "Missing required uint64 field: completed_frames"; return false; }
    if (!has_present_mode) { err = "Missing required string field: presentation_mode"; return false; }
    if (gm.presentation_mode.empty()) { err = "Field must be non-empty: presentation_mode"; return false; }
    if (!has_vs_sha) { err = "Missing required string field: vertex_shader_sha256"; return false; }
    if (!has_fs_sha) { err = "Missing required string field: fragment_shader_sha256"; return false; }
    return true;
}

bool parse_storage_meta_cur(JsonCursor& c, StorageWorkloadMeta& sm, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_io_path = false;
    bool has_fsync = false;
    bool has_presized = false;
    bool has_block = false;
    bool has_dataset = false;
    bool has_required = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("io_path"): {
                if (k == "io_path") {
                    if (!val_str(c, "io_path", sm.io_path, err)) return false;
                    has_io_path = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("fsync"): {
                if (k == "fsync") {
                    if (!val_bool(c, "fsync", sm.fsync, err)) return false;
                    has_fsync = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("presized"): {
                if (k == "presized") {
                    if (!val_bool(c, "presized", sm.presized, err)) return false;
                    has_presized = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("block_size_bytes"): {
                if (k == "block_size_bytes") {
                    if (!val_u64(c, "block_size_bytes", sm.block_size_bytes, err)) return false;
                    has_block = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("dataset_bytes"): {
                if (k == "dataset_bytes") {
                    if (!val_u64(c, "dataset_bytes", sm.dataset_bytes, err)) return false;
                    has_dataset = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("required_storage_bytes"): {
                if (k == "required_storage_bytes") {
                    if (!val_u64(c, "required_storage_bytes", sm.required_storage_bytes, err)) return false;
                    has_required = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("available_storage_bytes"): {
                if (k == "available_storage_bytes") {
                    if (!opt_u64(c, "available_storage_bytes", sm.available_storage_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("throughput_mib_s"): {
                if (k == "throughput_mib_s") {
                    if (!opt_double(c, "throughput_mib_s", sm.throughput_mib_s, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_io_path) { err = "Missing required string field: io_path"; return false; }
    if (!has_fsync) { err = "Missing required boolean field: fsync"; return false; }
    if (!has_presized) { err = "Missing required boolean field: presized"; return false; }
    if (!has_block) { err = "Missing required uint64 field: block_size_bytes"; return false; }
    if (!has_dataset) { err = "Missing required uint64 field: dataset_bytes"; return false; }
    if (!has_required) { err = "Missing required uint64 field: required_storage_bytes"; return false; }
    return true;
}

bool parse_stress_meta_cur(JsonCursor& c, StressWorkloadMeta& stm, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_preset = false;
    bool has_interval = false;
    bool has_thermal = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("preset_seconds"): {
                if (k == "preset_seconds") {
                    if (!val_u32(c, "preset_seconds", stm.preset_seconds, err)) return false;
                    has_preset = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("sample_interval_ms"): {
                if (k == "sample_interval_ms") {
                    if (!val_u32(c, "sample_interval_ms", stm.sample_interval_ms, err)) return false;
                    has_interval = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("thermal_sensor_monitored"): {
                if (k == "thermal_sensor_monitored") {
                    if (!val_bool(c, "thermal_sensor_monitored", stm.thermal_sensor_monitored, err)) return false;
                    has_thermal = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("initial_throughput"): {
                if (k == "initial_throughput") {
                    if (!opt_double(c, "initial_throughput", stm.initial_throughput, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("final_throughput"): {
                if (k == "final_throughput") {
                    if (!opt_double(c, "final_throughput", stm.final_throughput, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("sustained_ratio"): {
                if (k == "sustained_ratio") {
                    if (!opt_double(c, "sustained_ratio", stm.sustained_ratio, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("peak_soc_temp_mc"): {
                if (k == "peak_soc_temp_mc") {
                    if (!opt_i32(c, "peak_soc_temp_mc", stm.peak_soc_temp_mc, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("peak_pcb_temp_mc"): {
                if (k == "peak_pcb_temp_mc") {
                    if (!opt_i32(c, "peak_pcb_temp_mc", stm.peak_pcb_temp_mc, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("min_cpu_clock_hz"): {
                if (k == "min_cpu_clock_hz") {
                    if (!opt_u32(c, "min_cpu_clock_hz", stm.min_cpu_clock_hz, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("max_cpu_clock_hz"): {
                if (k == "max_cpu_clock_hz") {
                    if (!opt_u32(c, "max_cpu_clock_hz", stm.max_cpu_clock_hz, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("min_gpu_clock_hz"): {
                if (k == "min_gpu_clock_hz") {
                    if (!opt_u32(c, "min_gpu_clock_hz", stm.min_gpu_clock_hz, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("max_gpu_clock_hz"): {
                if (k == "max_gpu_clock_hz") {
                    if (!opt_u32(c, "max_gpu_clock_hz", stm.max_gpu_clock_hz, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("time_series"): {
                if (k == "time_series") {
                    if (!c.try_null()) {
                        if (!expect_arr(c, err, "stress_meta.time_series must be an array")) return false;
                        while (true) {
                            bool more = false;
                            if (!c.next_elem(more)) return cur_err(c, err);
                            if (!more) break;
                            if (c.peek() != '{') {
                                err = "stress_meta.time_series entries must be objects";
                                return false;
                            }
                            if (!c.begin_object()) return cur_err(c, err);
                            StressTelemetryPoint pt{};
                            bool has_elapsed = false;
                            std::string_view tk;
                            while (true) {
                                const bool thas = c.next_key(tk);
                                if (c.failed()) return cur_err(c, err);
                                if (!thas) break;
                                bool unknown_field = false;
                                switch (c.last_key_hash()) {
                                    case fnv1a_hash("elapsed_ms"): {
                                        if (tk == "elapsed_ms") {
                                            if (!val_u64(c, "elapsed_ms", pt.elapsed_ms, err)) return false;
                                            has_elapsed = true;
                                        } else {
                                            unknown_field = true;
                                        }
                                        break;
                                    }
                                    case fnv1a_hash("throughput_value"): {
                                        if (tk == "throughput_value") {
                                            std::optional<double> throughput;
                                            if (!opt_double(c, "throughput_value", throughput, err)) return false;
                                            pt.throughput_value = throughput.value_or(0.0);
                                        } else {
                                            unknown_field = true;
                                        }
                                        break;
                                    }
                                    case fnv1a_hash("soc_temp_mc"): {
                                        if (tk == "soc_temp_mc") {
                                            if (!opt_i32(c, "soc_temp_mc", pt.soc_temp_mc, err)) return false;
                                        } else {
                                            unknown_field = true;
                                        }
                                        break;
                                    }
                                    case fnv1a_hash("pcb_temp_mc"): {
                                        if (tk == "pcb_temp_mc") {
                                            if (!opt_i32(c, "pcb_temp_mc", pt.pcb_temp_mc, err)) return false;
                                        } else {
                                            unknown_field = true;
                                        }
                                        break;
                                    }
                                    case fnv1a_hash("cpu_clock_hz"): {
                                        if (tk == "cpu_clock_hz") {
                                            if (!opt_u32(c, "cpu_clock_hz", pt.cpu_clock_hz, err)) return false;
                                        } else {
                                            unknown_field = true;
                                        }
                                        break;
                                    }
                                    case fnv1a_hash("gpu_clock_hz"): {
                                        if (tk == "gpu_clock_hz") {
                                            if (!opt_u32(c, "gpu_clock_hz", pt.gpu_clock_hz, err)) return false;
                                        } else {
                                            unknown_field = true;
                                        }
                                        break;
                                    }
                                    case fnv1a_hash("emc_clock_hz"): {
                                        if (tk == "emc_clock_hz") {
                                            if (!opt_u32(c, "emc_clock_hz", pt.emc_clock_hz, err)) return false;
                                        } else {
                                            unknown_field = true;
                                        }
                                        break;
                                    }
                                    default:
                                        unknown_field = true;
                                        break;
                                }
                                if (unknown_field && !skip_or_fail(c, err)) return false;
                            }
                            if (!has_elapsed) { err = "Missing required uint64 field: elapsed_ms"; return false; }
                            stm.time_series.push_back(pt);
                        }
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_preset || stm.preset_seconds == 0U) {
        err = "stress_meta.preset_seconds must be >= 1";
        return false;
    }
    if (!has_interval) { err = "Missing required uint64 field: sample_interval_ms"; return false; }
    if (!has_thermal) { err = "Missing required boolean field: thermal_sensor_monitored"; return false; }
    return true;
}

}  // namespace

namespace {

using namespace detail;

bool parse_result_item_cur(JsonCursor& c, WorkloadResult& r, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_test_id = false;
    bool has_display_name = false;
    bool has_suite = false;
    bool has_workload_version = false;
    bool has_dataset_digest = false;
    bool has_precision = false;
    bool has_backend = false;
    bool has_timing_method = false;
    bool has_profile = false;
    bool has_workload_mode = false;
    bool has_thread_count = false;
    bool has_comparable = false;
    bool has_status = false;
    bool has_required_bytes = false;
    bool has_metrics = false;
    bool has_raw_samples = false;
    bool has_validation = false;
    bool has_affinity = false;
    bool has_error = false;
    bool has_memory_meta = false;
    bool has_graphics_meta = false;
    std::string profile_str;
    std::string status_str;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("test_id"): {
                if (k == "test_id") {
                    if (!val_str(c, "test_id", r.test_id, err)) return false;
                    has_test_id = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("display_name"): {
                if (k == "display_name") {
                    if (!val_str(c, "display_name", r.display_name, err)) return false;
                    has_display_name = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("suite"): {
                if (k == "suite") {
                    if (!val_str(c, "suite", r.suite, err)) return false;
                    has_suite = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("workload_version"): {
                if (k == "workload_version") {
                    if (!val_str(c, "workload_version", r.workload_version, err)) return false;
                    has_workload_version = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("dataset_digest"): {
                if (k == "dataset_digest") {
                    if (!val_str(c, "dataset_digest", r.dataset_digest, err)) return false;
                    has_dataset_digest = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("resolution"): {
                if (k == "resolution") {
                    if (!opt_str(c, "resolution", r.resolution, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("precision"): {
                if (k == "precision") {
                    if (!val_str(c, "precision", r.precision, err)) return false;
                    has_precision = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("backend"): {
                if (k == "backend") {
                    if (!val_str(c, "backend", r.backend, err)) return false;
                    has_backend = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("timing_method"): {
                if (k == "timing_method") {
                    if (!val_str(c, "timing_method", r.timing_method, err)) return false;
                    has_timing_method = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("profile"): {
                if (k == "profile") {
                    if (!val_str(c, "profile", profile_str, err)) return false;
                    has_profile = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("workload_mode"): {
                if (k == "workload_mode") {
                    if (!val_str(c, "workload_mode", r.workload_mode, err)) return false;
                    has_workload_mode = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("thread_count"): {
                if (k == "thread_count") {
                    if (!val_u32(c, "thread_count", r.thread_count, err)) return false;
                    has_thread_count = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("target_core"): {
                if (k == "target_core") {
                    if (!opt_i32(c, "target_core", r.target_core, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("comparable"): {
                if (k == "comparable") {
                    if (!val_bool(c, "comparable", r.comparable, err)) return false;
                    has_comparable = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("status"): {
                if (k == "status") {
                    if (!val_str(c, "status", status_str, err)) return false;
                    has_status = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("required_bytes"): {
                if (k == "required_bytes") {
                    if (!val_u64(c, "required_bytes", r.required_bytes, err)) return false;
                    has_required_bytes = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("available_bytes"): {
                if (k == "available_bytes") {
                    if (!opt_u64(c, "available_bytes", r.available_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("scaling_ratio"): {
                if (k == "scaling_ratio") {
                    if (!opt_double(c, "scaling_ratio", r.scaling_ratio, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("metrics"): {
                if (k == "metrics") {
                    if (!parse_metrics_cur(c, r, err)) return false;
                    has_metrics = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("raw_samples"): {
                if (k == "raw_samples") {
                    if (!expect_arr(c, err, "Missing required array field: raw_samples")) return false;
                    has_raw_samples = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        if (c.peek() != '{') {
                            err = "raw_samples[] entries must be objects";
                            return false;
                        }
                        SampleRecord sr{};
                        if (!parse_raw_sample_cur(c, sr, err)) return false;
                        r.raw_samples.push_back(std::move(sr));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("validation"): {
                if (k == "validation") {
                    if (!parse_validation_cur(c, r.validation, err)) return false;
                    has_validation = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("affinity"): {
                if (k == "affinity") {
                    if (!parse_affinity_cur(c, r.affinity, err)) return false;
                    has_affinity = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("error"): {
                if (k == "error") {
                    has_error = true;
                    if (!c.try_null()) {
                        if (c.peek() != '{') {
                            err = "result.error must be object or null";
                            return false;
                        }
                        StructuredError se{};
                        if (!parse_error_obj_cur(c, se, err)) return false;
                        r.error = std::move(se);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("memory_meta"): {
                if (k == "memory_meta") {
                    has_memory_meta = true;
                    if (!c.try_null()) {
                        if (c.peek() != '{') {
                            err = "result.memory_meta must be object or null";
                            return false;
                        }
                        MemoryWorkloadMeta mm{};
                        if (!parse_memory_meta_cur(c, mm, err)) return false;
                        r.memory_meta = std::move(mm);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("graphics_meta"): {
                if (k == "graphics_meta") {
                    has_graphics_meta = true;
                    if (!c.try_null()) {
                        if (c.peek() != '{') {
                            err = "result.graphics_meta must be object or null";
                            return false;
                        }
                        GraphicsWorkloadMeta gm{};
                        if (!parse_graphics_meta_cur(c, gm, err)) return false;
                        r.graphics_meta = std::move(gm);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("storage_meta"): {
                if (k == "storage_meta") {
                    if (!c.try_null()) {
                        if (c.peek() != '{') {
                            err = "result.storage_meta must be object or null";
                            return false;
                        }
                        StorageWorkloadMeta sm{};
                        if (!parse_storage_meta_cur(c, sm, err)) return false;
                        r.storage_meta = std::move(sm);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("stress_meta"): {
                if (k == "stress_meta") {
                    if (!c.try_null()) {
                        if (c.peek() != '{') {
                            err = "result.stress_meta must be object or null";
                            return false;
                        }
                        StressWorkloadMeta stm{};
                        if (!parse_stress_meta_cur(c, stm, err)) return false;
                        r.stress_meta = std::move(stm);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_test_id) { err = "Missing required string field: test_id"; return false; }
    if (r.test_id.empty()) { err = "Field must be non-empty: test_id"; return false; }
    if (!has_display_name) { err = "Missing required string field: display_name"; return false; }
    if (!has_suite) { err = "Missing required string field: suite"; return false; }
    if (r.suite.empty() || !is_valid_subtest_suite(r.suite)) {
        err = "Invalid result suite: " + r.suite;
        return false;
    }
    if (!has_workload_version) { err = "Missing required string field: workload_version"; return false; }
    if (r.workload_version.empty()) { err = "Field must be non-empty: workload_version"; return false; }
    if (!has_dataset_digest) { err = "Missing required string field: dataset_digest"; return false; }
    if (!has_precision) { err = "Missing required string field: precision"; return false; }
    if (!has_backend) { err = "Missing required string field: backend"; return false; }
    if (!has_timing_method) { err = "Missing required string field: timing_method"; return false; }
    if (!has_profile) { err = "Missing required string field: profile"; return false; }
    if (profile_str.empty() || !parse_profile_strict(profile_str, r.profile)) {
        err = "Invalid result profile: " + profile_str;
        return false;
    }
    if (!has_workload_mode) { err = "Missing required string field: workload_mode"; return false; }
    if (!has_thread_count) { err = "Missing required uint64 field: thread_count"; return false; }
    if (r.thread_count == 0U) {
        err = "Result thread_count must be >= 1";
        return false;
    }
    if (r.target_core.has_value() && *r.target_core < 0) {
        err = "Result target_core cannot be negative";
        return false;
    }
    if (!has_comparable) { err = "Missing required boolean field: comparable"; return false; }
    if (!has_status) { err = "Missing required string field: status"; return false; }
    if (status_str.empty() || !parse_subtest_status_strict(status_str, r.status)) {
        err = "Invalid result status: " + status_str;
        return false;
    }
    if (!has_required_bytes) { err = "Missing required uint64 field: required_bytes"; return false; }
    if (r.scaling_ratio.has_value() && *r.scaling_ratio <= 0.0) {
        err = "Result scaling_ratio must be > 0 when present";
        return false;
    }
    if (!has_metrics) { err = "Missing required object field: metrics"; return false; }
    if (!has_raw_samples) { err = "Missing required array field: raw_samples"; return false; }
    if (!has_validation) { err = "Missing required object field: validation"; return false; }
    if (!has_affinity) { err = "Missing required object field: affinity"; return false; }
    if (!has_error) { err = "Missing result.error field"; return false; }
    if (!has_memory_meta) { err = "Missing result.memory_meta field"; return false; }
    if (!has_graphics_meta) { err = "Missing result.graphics_meta field"; return false; }
    return true;
}

bool parse_inference_cur(JsonCursor& c, CacheTransitionInference& inf, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_label = false;
    bool has_from_ws = false;
    bool has_to_ws = false;
    bool has_summary = false;
    std::optional<double> from, to, jump;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("label"): {
                if (k == "label") {
                    if (!val_str(c, "label", inf.label, err)) return false;
                    has_label = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("from_working_set_bytes"): {
                if (k == "from_working_set_bytes") {
                    if (!val_u64(c, "from_working_set_bytes", inf.from_working_set_bytes, err)) return false;
                    has_from_ws = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("to_working_set_bytes"): {
                if (k == "to_working_set_bytes") {
                    if (!val_u64(c, "to_working_set_bytes", inf.to_working_set_bytes, err)) return false;
                    has_to_ws = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("from_latency_ns"): {
                if (k == "from_latency_ns") {
                    if (!opt_double(c, "from_latency_ns", from, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("to_latency_ns"): {
                if (k == "to_latency_ns") {
                    if (!opt_double(c, "to_latency_ns", to, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("jump_ratio"): {
                if (k == "jump_ratio") {
                    if (!opt_double(c, "jump_ratio", jump, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("summary"): {
                if (k == "summary") {
                    if (!val_str(c, "summary", inf.summary, err)) return false;
                    has_summary = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_label) { err = "Missing required string field: label"; return false; }
    if (inf.label.empty()) { err = "Field must be non-empty: label"; return false; }
    if (!has_from_ws || inf.from_working_set_bytes == 0ULL) {
        err = "inference from_working_set_bytes must be >= 1";
        return false;
    }
    if (!has_to_ws || inf.to_working_set_bytes == 0ULL) {
        err = "inference to_working_set_bytes must be >= 1";
        return false;
    }
    if (!from.has_value() || *from <= 0.0 || !to.has_value() || *to <= 0.0 ||
        !jump.has_value() || *jump <= 0.0) {
        err = "inference latencies and jump_ratio must be finite positive numbers";
        return false;
    }
    inf.from_latency_ns = *from;
    inf.to_latency_ns = *to;
    inf.jump_ratio = *jump;
    if (!has_summary) { err = "Missing required string field: summary"; return false; }
    if (inf.summary.empty()) { err = "Field must be non-empty: summary"; return false; }
    return true;
}

}  // namespace

namespace {

using namespace detail;

bool parse_vulkan_caps_cur(JsonCursor& c, gpu::VulkanCapabilityReport& caps, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_available = false;
    bool has_ext_count = false;
    bool has_init_result = false;
    bool has_fatal_error = false;
    bool has_instance_api = false;
    bool has_device_count = false;
    bool has_device_api = false;
    bool has_driver_version = false;
    bool has_vendor_id = false;
    bool has_device_id = false;
    bool has_device_type = false;
    bool has_device_name = false;
    bool has_driver_id = false;
    bool has_driver_name = false;
    bool has_driver_info = false;
    bool has_conformance = false;
    bool has_unified = false;
    bool has_budget_ext = false;
    bool has_timestamp_bits = false;
    bool has_timestamp_period = false;
    bool has_timestamps_supported = false;
    bool has_recommended = false;
    bool has_gfx_bits = false;
    bool has_gfx_supported = false;
    bool has_gfx_recommended = false;
    bool has_features = false;
    bool has_ray_tracing = false;
    bool has_memory_heaps = false;
    bool has_queue_families = false;
    bool has_sub_errors = false;
    std::string device_type_str;
    std::optional<double> timestamp_period;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("available"): {
                if (k == "available") {
                    if (!val_bool(c, "available", caps.available, err)) return false;
                    has_available = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("extensions_count"): {
                if (k == "extensions_count") {
                    if (!val_u64(c, "extensions_count", caps.recorded_extension_count, err)) return false;
                    has_ext_count = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("init_result"): {
                if (k == "init_result") {
                    if (!val_i32(c, "init_result", caps.init_result, err)) return false;
                    has_init_result = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("fatal_error"): {
                if (k == "fatal_error") {
                    has_fatal_error = true;
                    if (!c.try_null()) {
                        if (c.peek() != '{') {
                            err = "vulkan_capabilities.fatal_error must be object or null";
                            return false;
                        }
                        gpu::VulkanErrorRecord vk_err{};
                        if (!parse_vk_error_cur(c, vk_err, err)) return false;
                        caps.fatal_error = std::move(vk_err);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("instance_api_version"): {
                if (k == "instance_api_version") {
                    if (!val_u32(c, "instance_api_version", caps.instance_api_version, err)) return false;
                    has_instance_api = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("device_count"): {
                if (k == "device_count") {
                    if (!val_u32(c, "device_count", caps.device_count, err)) return false;
                    has_device_count = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("device_api_version"): {
                if (k == "device_api_version") {
                    if (!val_u32(c, "device_api_version", caps.device_api_version, err)) return false;
                    has_device_api = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("driver_version"): {
                if (k == "driver_version") {
                    if (!val_u32(c, "driver_version", caps.driver_version, err)) return false;
                    has_driver_version = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("vendor_id"): {
                if (k == "vendor_id") {
                    if (!val_u32(c, "vendor_id", caps.vendor_id, err)) return false;
                    has_vendor_id = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("device_id"): {
                if (k == "device_id") {
                    if (!val_u32(c, "device_id", caps.device_id, err)) return false;
                    has_device_id = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("device_type"): {
                if (k == "device_type") {
                    if (!val_str(c, "device_type", device_type_str, err)) return false;
                    has_device_type = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("device_name"): {
                if (k == "device_name") {
                    if (!val_str(c, "device_name", caps.device_name, err)) return false;
                    has_device_name = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("driver_id"): {
                if (k == "driver_id") {
                    if (!val_u32(c, "driver_id", caps.driver_id, err)) return false;
                    has_driver_id = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("driver_name"): {
                if (k == "driver_name") {
                    if (!val_str(c, "driver_name", caps.driver_name, err)) return false;
                    has_driver_name = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("driver_info"): {
                if (k == "driver_info") {
                    if (!val_str(c, "driver_info", caps.driver_info, err)) return false;
                    has_driver_info = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("conformance_version"): {
                if (k == "conformance_version") {
                    if (!val_str(c, "conformance_version", caps.conformance_version, err)) return false;
                    has_conformance = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("is_unified_memory"): {
                if (k == "is_unified_memory") {
                    if (!val_bool(c, "is_unified_memory", caps.is_unified_memory, err)) return false;
                    has_unified = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("memory_budget_ext_supported"): {
                if (k == "memory_budget_ext_supported") {
                    if (!val_bool(c, "memory_budget_ext_supported", caps.memory_budget_ext_supported, err)) return false;
                    has_budget_ext = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("selected_compute_queue_family"): {
                if (k == "selected_compute_queue_family") {
                    if (!opt_u32(c, "selected_compute_queue_family", caps.selected_compute_queue_family, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("timestamp_valid_bits"): {
                if (k == "timestamp_valid_bits") {
                    if (!val_u32(c, "timestamp_valid_bits", caps.timestamp_valid_bits, err)) return false;
                    has_timestamp_bits = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("timestamp_period_ns"): {
                if (k == "timestamp_period_ns") {
                    if (!opt_double(c, "timestamp_period_ns", timestamp_period, err)) return false;
                    has_timestamp_period = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("timestamps_supported"): {
                if (k == "timestamps_supported") {
                    if (!val_bool(c, "timestamps_supported", caps.timestamps_supported, err)) return false;
                    has_timestamps_supported = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("recommended_timing_method"): {
                if (k == "recommended_timing_method") {
                    if (!val_str(c, "recommended_timing_method", caps.recommended_timing_method, err)) return false;
                    has_recommended = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("selected_graphics_queue_family"): {
                if (k == "selected_graphics_queue_family") {
                    if (!opt_u32(c, "selected_graphics_queue_family", caps.selected_graphics_queue_family, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("graphics_timestamp_valid_bits"): {
                if (k == "graphics_timestamp_valid_bits") {
                    if (!val_u32(c, "graphics_timestamp_valid_bits", caps.graphics_timestamp_valid_bits, err)) return false;
                    has_gfx_bits = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("graphics_timestamps_supported"): {
                if (k == "graphics_timestamps_supported") {
                    if (!val_bool(c, "graphics_timestamps_supported", caps.graphics_timestamps_supported, err)) return false;
                    has_gfx_supported = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("graphics_recommended_timing_method"): {
                if (k == "graphics_recommended_timing_method") {
                    if (!val_str(c, "graphics_recommended_timing_method", caps.graphics_recommended_timing_method, err)) return false;
                    has_gfx_recommended = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("features"): {
                if (k == "features") {
                    if (!expect_obj(c, err, "Missing required object field: features")) return false;
                    has_features = true;
                    bool f64 = false, i64f = false, i16 = false, f16 = false, sb16 = false, usb16 = false, ssc = false;
                    std::string_view fk;
                    while (true) {
                        const bool fh = c.next_key(fk);
                        if (c.failed()) return cur_err(c, err);
                        if (!fh) break;
                        bool unknown_field = false;
                        switch (c.last_key_hash()) {
                            case fnv1a_hash("shader_float64"): {
                                if (fk == "shader_float64") {
                                    if (!val_bool(c, "shader_float64", caps.features.shader_float64, err)) return false;
                                    f64 = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("shader_int64"): {
                                if (fk == "shader_int64") {
                                    if (!val_bool(c, "shader_int64", caps.features.shader_int64, err)) return false;
                                    i64f = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("shader_int16"): {
                                if (fk == "shader_int16") {
                                    if (!val_bool(c, "shader_int16", caps.features.shader_int16, err)) return false;
                                    i16 = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("shader_float16"): {
                                if (fk == "shader_float16") {
                                    if (!val_bool(c, "shader_float16", caps.features.shader_float16, err)) return false;
                                    f16 = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("storage_buffer_16bit_access"): {
                                if (fk == "storage_buffer_16bit_access") {
                                    if (!val_bool(c, "storage_buffer_16bit_access", caps.features.storage_buffer_16bit_access, err)) return false;
                                    sb16 = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("uniform_and_storage_buffer_16bit_access"): {
                                if (fk == "uniform_and_storage_buffer_16bit_access") {
                                    if (!val_bool(c, "uniform_and_storage_buffer_16bit_access", caps.features.uniform_and_storage_buffer_16bit_access, err)) return false;
                                    usb16 = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("subgroup_size_control"): {
                                if (fk == "subgroup_size_control") {
                                    if (!val_bool(c, "subgroup_size_control", caps.features.subgroup_size_control, err)) return false;
                                    ssc = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            default:
                                unknown_field = true;
                                break;
                        }
                        if (unknown_field && !skip_or_fail(c, err)) return false;
                    }
                    if (!f64) { err = "Missing required boolean field: shader_float64"; return false; }
                    if (!i64f) { err = "Missing required boolean field: shader_int64"; return false; }
                    if (!i16) { err = "Missing required boolean field: shader_int16"; return false; }
                    if (!f16) { err = "Missing required boolean field: shader_float16"; return false; }
                    if (!sb16) { err = "Missing required boolean field: storage_buffer_16bit_access"; return false; }
                    if (!usb16) { err = "Missing required boolean field: uniform_and_storage_buffer_16bit_access"; return false; }
                    if (!ssc) { err = "Missing required boolean field: subgroup_size_control"; return false; }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("ray_tracing"): {
                if (k == "ray_tracing") {
                    if (!expect_obj(c, err, "Missing required object field: ray_tracing")) return false;
                    has_ray_tracing = true;
                    bool ase = false, rtp = false, rqe = false, ass = false, rtps = false, rqs = false;
                    std::string_view rk;
                    while (true) {
                        const bool rh = c.next_key(rk);
                        if (c.failed()) return cur_err(c, err);
                        if (!rh) break;
                        bool unknown_field = false;
                        switch (c.last_key_hash()) {
                            case fnv1a_hash("acceleration_structure_ext"): {
                                if (rk == "acceleration_structure_ext") {
                                    if (!val_bool(c, "acceleration_structure_ext", caps.ray_tracing.acceleration_structure_ext, err)) return false;
                                    ase = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("ray_tracing_pipeline_ext"): {
                                if (rk == "ray_tracing_pipeline_ext") {
                                    if (!val_bool(c, "ray_tracing_pipeline_ext", caps.ray_tracing.ray_tracing_pipeline_ext, err)) return false;
                                    rtp = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("ray_query_ext"): {
                                if (rk == "ray_query_ext") {
                                    if (!val_bool(c, "ray_query_ext", caps.ray_tracing.ray_query_ext, err)) return false;
                                    rqe = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("acceleration_structure_supported"): {
                                if (rk == "acceleration_structure_supported") {
                                    if (!val_bool(c, "acceleration_structure_supported", caps.ray_tracing.acceleration_structure_supported, err)) return false;
                                    ass = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("ray_tracing_pipeline_supported"): {
                                if (rk == "ray_tracing_pipeline_supported") {
                                    if (!val_bool(c, "ray_tracing_pipeline_supported", caps.ray_tracing.ray_tracing_pipeline_supported, err)) return false;
                                    rtps = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            case fnv1a_hash("ray_query_supported"): {
                                if (rk == "ray_query_supported") {
                                    if (!val_bool(c, "ray_query_supported", caps.ray_tracing.ray_query_supported, err)) return false;
                                    rqs = true;
                                } else {
                                    unknown_field = true;
                                }
                                break;
                            }
                            default:
                                unknown_field = true;
                                break;
                        }
                        if (unknown_field && !skip_or_fail(c, err)) return false;
                    }
                    if (!ase) { err = "Missing required boolean field: acceleration_structure_ext"; return false; }
                    if (!rtp) { err = "Missing required boolean field: ray_tracing_pipeline_ext"; return false; }
                    if (!rqe) { err = "Missing required boolean field: ray_query_ext"; return false; }
                    if (!ass) { err = "Missing required boolean field: acceleration_structure_supported"; return false; }
                    if (!rtps) { err = "Missing required boolean field: ray_tracing_pipeline_supported"; return false; }
                    if (!rqs) { err = "Missing required boolean field: ray_query_supported"; return false; }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("memory_heaps"): {
                if (k == "memory_heaps") {
                    if (!expect_arr(c, err, "Missing required array field: memory_heaps")) return false;
                    has_memory_heaps = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        if (c.peek() != '{') {
                            err = "memory_heaps entries must be objects";
                            return false;
                        }
                        if (!c.begin_object()) return cur_err(c, err);
                        gpu::VulkanMemoryHeapInfo hi{};
                        bool h_index = false, h_flags = false, h_local = false, h_cap = false;
                        std::string_view hk;
                        while (true) {
                            const bool hh = c.next_key(hk);
                            if (c.failed()) return cur_err(c, err);
                            if (!hh) break;
                            bool unknown_field = false;
                            switch (c.last_key_hash()) {
                                case fnv1a_hash("heap_index"): {
                                    if (hk == "heap_index") {
                                        if (!val_u32(c, "heap_index", hi.heap_index, err)) return false;
                                        h_index = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("flags"): {
                                    if (hk == "flags") {
                                        if (!val_u32(c, "flags", hi.flags, err)) return false;
                                        h_flags = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("is_device_local"): {
                                    if (hk == "is_device_local") {
                                        if (!val_bool(c, "is_device_local", hi.is_device_local, err)) return false;
                                        h_local = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("capacity_bytes"): {
                                    if (hk == "capacity_bytes") {
                                        if (!val_u64(c, "capacity_bytes", hi.capacity_bytes, err)) return false;
                                        h_cap = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("budget_bytes"): {
                                    if (hk == "budget_bytes") {
                                        if (!opt_u64(c, "budget_bytes", hi.budget_bytes, err)) return false;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("usage_bytes"): {
                                    if (hk == "usage_bytes") {
                                        if (!opt_u64(c, "usage_bytes", hi.usage_bytes, err)) return false;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                default:
                                    unknown_field = true;
                                    break;
                            }
                            if (unknown_field && !skip_or_fail(c, err)) return false;
                        }
                        if (!h_index) { err = "Missing required uint64 field: heap_index"; return false; }
                        if (!h_flags) { err = "Missing required uint64 field: flags"; return false; }
                        if (!h_local) { err = "Missing required boolean field: is_device_local"; return false; }
                        if (!h_cap) { err = "Missing required uint64 field: capacity_bytes"; return false; }
                        caps.memory_heaps.push_back(hi);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("queue_families"): {
                if (k == "queue_families") {
                    if (!expect_arr(c, err, "Missing required array field: queue_families")) return false;
                    has_queue_families = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        if (c.peek() != '{') {
                            err = "queue_families entries must be objects";
                            return false;
                        }
                        if (!c.begin_object()) return cur_err(c, err);
                        gpu::VulkanQueueFamilyInfo qi{};
                        bool q_family = false, q_flags = false, q_count = false, q_bits = false;
                        bool q_compute = false, q_graphics = false, q_transfer = false;
                        std::string_view qk;
                        while (true) {
                            const bool qh = c.next_key(qk);
                            if (c.failed()) return cur_err(c, err);
                            if (!qh) break;
                            bool unknown_field = false;
                            switch (c.last_key_hash()) {
                                case fnv1a_hash("family_index"): {
                                    if (qk == "family_index") {
                                        if (!val_u32(c, "family_index", qi.family_index, err)) return false;
                                        q_family = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("queue_flags"): {
                                    if (qk == "queue_flags") {
                                        if (!val_u32(c, "queue_flags", qi.queue_flags, err)) return false;
                                        q_flags = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("queue_count"): {
                                    if (qk == "queue_count") {
                                        if (!val_u32(c, "queue_count", qi.queue_count, err)) return false;
                                        q_count = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("timestamp_valid_bits"): {
                                    if (qk == "timestamp_valid_bits") {
                                        if (!val_u32(c, "timestamp_valid_bits", qi.timestamp_valid_bits, err)) return false;
                                        q_bits = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("supports_compute"): {
                                    if (qk == "supports_compute") {
                                        if (!val_bool(c, "supports_compute", qi.supports_compute, err)) return false;
                                        q_compute = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("supports_graphics"): {
                                    if (qk == "supports_graphics") {
                                        if (!val_bool(c, "supports_graphics", qi.supports_graphics, err)) return false;
                                        q_graphics = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                case fnv1a_hash("supports_transfer"): {
                                    if (qk == "supports_transfer") {
                                        if (!val_bool(c, "supports_transfer", qi.supports_transfer, err)) return false;
                                        q_transfer = true;
                                    } else {
                                        unknown_field = true;
                                    }
                                    break;
                                }
                                default:
                                    unknown_field = true;
                                    break;
                            }
                            if (unknown_field && !skip_or_fail(c, err)) return false;
                        }
                        if (!q_family) { err = "Missing required uint64 field: family_index"; return false; }
                        if (!q_flags) { err = "Missing required uint64 field: queue_flags"; return false; }
                        if (!q_count) { err = "Missing required uint64 field: queue_count"; return false; }
                        if (!q_bits) { err = "Missing required uint64 field: timestamp_valid_bits"; return false; }
                        if (!q_compute) { err = "Missing required boolean field: supports_compute"; return false; }
                        if (!q_graphics) { err = "Missing required boolean field: supports_graphics"; return false; }
                        if (!q_transfer) { err = "Missing required boolean field: supports_transfer"; return false; }
                        caps.queue_families.push_back(qi);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("sub_errors"): {
                if (k == "sub_errors") {
                    if (!expect_arr(c, err, "Missing required array field: sub_errors")) return false;
                    has_sub_errors = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        if (c.peek() != '{') {
                            err = "sub_errors entries must be objects";
                            return false;
                        }
                        gpu::VulkanErrorRecord se{};
                        if (!parse_vk_error_cur(c, se, err)) return false;
                        caps.sub_errors.push_back(std::move(se));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_available) { err = "Missing required boolean field: available"; return false; }
    if (!has_ext_count) { err = "Missing required uint64 field: extensions_count"; return false; }
    if (!has_init_result) { err = "Missing required int32 field: init_result"; return false; }
    if (!has_fatal_error) { err = "Missing vulkan_capabilities.fatal_error"; return false; }
    if (!has_instance_api) { err = "Missing required uint64 field: instance_api_version"; return false; }
    if (!has_device_count) { err = "Missing required uint64 field: device_count"; return false; }
    if (!has_device_api) { err = "Missing required uint64 field: device_api_version"; return false; }
    if (!has_driver_version) { err = "Missing required uint64 field: driver_version"; return false; }
    if (!has_vendor_id) { err = "Missing required uint64 field: vendor_id"; return false; }
    if (!has_device_id) { err = "Missing required uint64 field: device_id"; return false; }
    if (!has_device_type || device_type_str.empty() ||
        !parse_vk_device_type_strict(device_type_str, caps.device_type)) {
        err = "Invalid vulkan_capabilities.device_type: " + device_type_str;
        return false;
    }
    if (!has_device_name) { err = "Missing required string field: device_name"; return false; }
    if (!has_driver_id) { err = "Missing required uint64 field: driver_id"; return false; }
    if (!has_driver_name) { err = "Missing required string field: driver_name"; return false; }
    if (!has_driver_info) { err = "Missing required string field: driver_info"; return false; }
    if (!has_conformance) { err = "Missing required string field: conformance_version"; return false; }
    if (!has_unified) { err = "Missing required boolean field: is_unified_memory"; return false; }
    if (!has_budget_ext) { err = "Missing required boolean field: memory_budget_ext_supported"; return false; }
    if (!has_timestamp_bits) { err = "Missing required uint64 field: timestamp_valid_bits"; return false; }
    if (!has_timestamp_period || !timestamp_period.has_value() || *timestamp_period < 0.0) {
        err = "Invalid vulkan_capabilities.timestamp_period_ns";
        return false;
    }
    caps.timestamp_period_ns = static_cast<float>(*timestamp_period);
    if (!has_timestamps_supported) { err = "Missing required boolean field: timestamps_supported"; return false; }
    if (!has_recommended || caps.recommended_timing_method.empty() ||
        !is_valid_timing_method_vk(caps.recommended_timing_method)) {
        err = "Invalid vulkan_capabilities.recommended_timing_method";
        return false;
    }
    if (!has_gfx_bits) { err = "Missing required uint64 field: graphics_timestamp_valid_bits"; return false; }
    if (!has_gfx_supported) { err = "Missing required boolean field: graphics_timestamps_supported"; return false; }
    if (!has_gfx_recommended || caps.graphics_recommended_timing_method.empty() ||
        !is_valid_timing_method_vk(caps.graphics_recommended_timing_method)) {
        err = "Invalid vulkan_capabilities.graphics_recommended_timing_method";
        return false;
    }
    if (!has_features) { err = "Missing required object field: features"; return false; }
    if (!has_ray_tracing) { err = "Missing required object field: ray_tracing"; return false; }
    if (!has_memory_heaps) { err = "Missing required array field: memory_heaps"; return false; }
    if (!has_queue_families) { err = "Missing required array field: queue_families"; return false; }
    if (!has_sub_errors) { err = "Missing required array field: sub_errors"; return false; }
    return true;
}

}  // namespace

namespace {

using namespace detail;

bool parse_environment_cur(JsonCursor& c, BenchmarkReport& rep, std::string& err) {
    if (!expect_obj(c, err, "Field must be an object: environment")) return false;
    bool has_op = false;
    bool has_perf = false;
    bool has_changed = false;
    bool has_cores = false;
    bool has_notes = false;
    std::string op_str, perf_str;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("operation_mode"): {
                if (k == "operation_mode") {
                    if (!val_str(c, "operation_mode", op_str, err)) return false;
                    has_op = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("performance_mode"): {
                if (k == "performance_mode") {
                    if (!val_str(c, "performance_mode", perf_str, err)) return false;
                    has_perf = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("hos_version"): {
                if (k == "hos_version") {
                    if (!opt_str(c, "hos_version", rep.environment.hos_version, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("firmware_version"): {
                if (k == "firmware_version") {
                    if (!opt_str(c, "firmware_version", rep.environment.firmware_version, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allowed_core_mask"): {
                if (k == "allowed_core_mask") {
                    if (!opt_str(c, "allowed_core_mask", rep.environment.allowed_core_mask, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("performance_config"): {
                if (k == "performance_config") {
                    if (!opt_u32(c, "performance_config", rep.environment.performance_config, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("environment_changed"): {
                if (k == "environment_changed") {
                    if (!val_bool(c, "environment_changed", rep.environment.environment_changed, err)) return false;
                    has_changed = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("permitted_cores"): {
                if (k == "permitted_cores") {
                    if (!expect_arr(c, err, "Field must be an array: permitted_cores")) return false;
                    has_cores = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        const char ch = c.peek();
                        if (ch != '-' && (ch < '0' || ch > '9')) {
                            err = "permitted_cores entries must be non-negative integers";
                            return false;
                        }
                        JsonNumber n{};
                        if (!read_num_tok(c, n, err)) return false;
                        const auto iv = n.as_i64();
                        if (!iv.has_value() || *iv < 0) {
                            err = "permitted_cores entries must be non-negative integers";
                            return false;
                        }
                        rep.environment.permitted_cores.push_back(checked_integer<std::int32_t>(*iv, "permitted_cores"));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("environment_change_notes"): {
                if (k == "environment_change_notes") {
                    if (!expect_arr(c, err, "Field must be an array: environment_change_notes")) return false;
                    has_notes = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        if (c.peek() != '"') {
                            err = "environment_change_notes entries must be strings";
                            return false;
                        }
                        std::string note;
                        if (!c.read_string(note)) return cur_err(c, err);
                        rep.environment.environment_change_notes.push_back(std::move(note));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_op) { err = "Missing required string field: operation_mode"; return false; }
    if (op_str.empty() || !parse_op_mode_strict(op_str, rep.environment.operation_mode)) {
        err = "Invalid environment operation_mode: " + op_str;
        return false;
    }
    if (!has_perf) { err = "Missing required string field: performance_mode"; return false; }
    if (perf_str.empty() || !parse_perf_mode_strict(perf_str, rep.environment.performance_mode)) {
        err = "Invalid environment performance_mode: " + perf_str;
        return false;
    }
    if (!has_changed) { err = "Missing required boolean field: environment_changed"; return false; }
    if (!has_cores) { err = "Missing required array field: permitted_cores"; return false; }
    if (!has_notes) { err = "Missing required array field: environment_change_notes"; return false; }
    return true;
}

bool parse_build_info_cur(JsonCursor& c, BuildInfo& bi, std::string& err) {
    if (!expect_obj(c, err, "Field must be an object: build_info")) return false;
    bool has_app_name = false;
    bool has_app_version = false;
    bool has_target = false;
    bool has_compiler = false;
    bool has_cxx = false;
    bool has_isa = false;
    bool has_opt = false;
    bool has_catalog = false;
    bool has_zstd = false;
    bool has_shader_compiler = false;
    bool has_shader_flags = false;
    bool has_shader_digest = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("app_name"): {
                if (k == "app_name") {
                    if (!val_str(c, "app_name", bi.app_name, err)) return false;
                    has_app_name = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("app_version"): {
                if (k == "app_version") {
                    if (!val_str(c, "app_version", bi.app_version, err)) return false;
                    has_app_version = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("target"): {
                if (k == "target") {
                    if (!val_str(c, "target", bi.target, err)) return false;
                    has_target = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("compiler"): {
                if (k == "compiler") {
                    if (!val_str(c, "compiler", bi.compiler, err)) return false;
                    has_compiler = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("cxx_standard"): {
                if (k == "cxx_standard") {
                    if (!val_str(c, "cxx_standard", bi.cxx_standard, err)) return false;
                    has_cxx = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("isa_flags"): {
                if (k == "isa_flags") {
                    if (!val_str(c, "isa_flags", bi.isa_flags, err)) return false;
                    has_isa = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("optimization_flags"): {
                if (k == "optimization_flags") {
                    if (!val_str(c, "optimization_flags", bi.optimization_flags, err)) return false;
                    has_opt = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("workload_catalog_version"): {
                if (k == "workload_catalog_version") {
                    if (!val_str(c, "workload_catalog_version", bi.workload_catalog_version, err)) return false;
                    has_catalog = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("zstd_version"): {
                if (k == "zstd_version") {
                    if (!val_str(c, "zstd_version", bi.zstd_version, err)) return false;
                    has_zstd = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("shader_compiler"): {
                if (k == "shader_compiler") {
                    if (!val_str(c, "shader_compiler", bi.shader_compiler, err)) return false;
                    has_shader_compiler = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("shader_flags"): {
                if (k == "shader_flags") {
                    if (!val_str(c, "shader_flags", bi.shader_flags, err)) return false;
                    has_shader_flags = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("shader_catalog_digest"): {
                if (k == "shader_catalog_digest") {
                    if (!val_str(c, "shader_catalog_digest", bi.shader_catalog_digest, err)) return false;
                    has_shader_digest = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("libounce_version"): {
                if (k == "libounce_version") {
                    if (!val_str(c, "libounce_version", bi.libounce_version, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("ouncevk_version"): {
                if (k == "ouncevk_version") {
                    if (!val_str(c, "ouncevk_version", bi.ouncevk_version, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_app_name) { err = "Missing required string field: app_name"; return false; }
    if (!has_app_version) { err = "Missing required string field: app_version"; return false; }
    if (!has_target) { err = "Missing required string field: target"; return false; }
    if (!has_compiler) { err = "Missing required string field: compiler"; return false; }
    if (!has_cxx) { err = "Missing required string field: cxx_standard"; return false; }
    if (!has_isa) { err = "Missing required string field: isa_flags"; return false; }
    if (!has_opt) { err = "Missing required string field: optimization_flags"; return false; }
    if (!has_catalog) { err = "Missing required string field: workload_catalog_version"; return false; }
    if (!has_zstd) { err = "Missing required string field: zstd_version"; return false; }
    if (!has_shader_compiler) { err = "Missing required string field: shader_compiler"; return false; }
    if (!has_shader_flags) { err = "Missing required string field: shader_flags"; return false; }
    if (!has_shader_digest) { err = "Missing required string field: shader_catalog_digest"; return false; }
    return true;
}

bool parse_display_scaling_cur(JsonCursor& c, DisplayScalingInfo& ds, std::string& err) {
    if (!expect_obj(c, err, "probes.display_scaling must be an object")) return false;
    bool has_dw = false;
    bool has_dh = false;
    bool has_fw = false;
    bool has_fh = false;
    bool has_avail = false;
    bool has_mode = false;
    bool has_source = false;
    std::string mode_str;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("display_width_px"): {
                if (k == "display_width_px") {
                    if (!val_u32(c, "display_width_px", ds.display_width_px, err)) return false;
                    has_dw = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("display_height_px"): {
                if (k == "display_height_px") {
                    if (!val_u32(c, "display_height_px", ds.display_height_px, err)) return false;
                    has_dh = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("framebuffer_width_px"): {
                if (k == "framebuffer_width_px") {
                    if (!val_u32(c, "framebuffer_width_px", ds.framebuffer_width_px, err)) return false;
                    has_fw = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("framebuffer_height_px"): {
                if (k == "framebuffer_height_px") {
                    if (!val_u32(c, "framebuffer_height_px", ds.framebuffer_height_px, err)) return false;
                    has_fh = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("display_resolution_available"): {
                if (k == "display_resolution_available") {
                    if (!val_bool(c, "display_resolution_available", ds.display_resolution_available, err)) return false;
                    has_avail = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("mode"): {
                if (k == "mode") {
                    if (!val_str(c, "mode", mode_str, err)) return false;
                    has_mode = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("source"): {
                if (k == "source") {
                    if (!val_str(c, "source", ds.source, err)) return false;
                    has_source = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_dw) { err = "Missing required uint64 field: display_width_px"; return false; }
    if (!has_dh) { err = "Missing required uint64 field: display_height_px"; return false; }
    if (!has_fw) { err = "Missing required uint64 field: framebuffer_width_px"; return false; }
    if (!has_fh) { err = "Missing required uint64 field: framebuffer_height_px"; return false; }
    if (!has_avail) { err = "Missing required boolean field: display_resolution_available"; return false; }
    if (!has_mode) { err = "Missing required string field: mode"; return false; }
    if (mode_str.empty()) { err = "Field must be non-empty: mode"; return false; }
    ds.mode = parse_display_scaling_mode(mode_str);
    if (!has_source) { err = "Missing required string field: source"; return false; }
    return true;
}

bool parse_probes_cur(JsonCursor& c, BenchmarkReport& rep, std::string& err) {
    if (!expect_obj(c, err, "Field must be an object: probes")) return false;
    bool has_hos_raw = false;
    bool has_vk_avail = false;
    bool has_vk_init = false;
    bool has_vk_count = false;
    bool has_vk_name = false;
    bool has_vk_caps = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("program_id"): {
                if (k == "program_id") {
                    if (!parse_probe_entry_cur(c, "program_id", rep.probes.program_id, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("is_application"): {
                if (k == "is_application") {
                    if (!parse_probe_entry_cur(c, "is_application", rep.probes.is_application, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("firmware_version"): {
                if (k == "firmware_version") {
                    if (!parse_probe_entry_cur(c, "firmware_version", rep.probes.firmware_version, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("total_memory_bytes"): {
                if (k == "total_memory_bytes") {
                    if (!parse_probe_entry_cur(c, "total_memory_bytes", rep.probes.total_memory_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("used_memory_bytes"): {
                if (k == "used_memory_bytes") {
                    if (!parse_probe_entry_cur(c, "used_memory_bytes", rep.probes.used_memory_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("remaining_memory_bytes"): {
                if (k == "remaining_memory_bytes") {
                    if (!parse_probe_entry_cur(c, "remaining_memory_bytes", rep.probes.remaining_memory_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("total_non_system_memory_bytes"): {
                if (k == "total_non_system_memory_bytes") {
                    if (!parse_probe_entry_cur(c, "total_non_system_memory_bytes", rep.probes.total_non_system_memory_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("used_non_system_memory_bytes"): {
                if (k == "used_non_system_memory_bytes") {
                    if (!parse_probe_entry_cur(c, "used_non_system_memory_bytes", rep.probes.used_non_system_memory_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("address_space_size_bytes"): {
                if (k == "address_space_size_bytes") {
                    if (!parse_probe_entry_cur(c, "address_space_size_bytes", rep.probes.address_space_size_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("heap_region_size_bytes"): {
                if (k == "heap_region_size_bytes") {
                    if (!parse_probe_entry_cur(c, "heap_region_size_bytes", rep.probes.heap_region_size_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("heap_override_size_bytes"): {
                if (k == "heap_override_size_bytes") {
                    if (!parse_probe_entry_cur(c, "heap_override_size_bytes", rep.probes.heap_override_size_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allocator_total_bytes"): {
                if (k == "allocator_total_bytes") {
                    if (!parse_probe_entry_cur(c, "allocator_total_bytes", rep.probes.allocator_total_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allocator_used_bytes"): {
                if (k == "allocator_used_bytes") {
                    if (!parse_probe_entry_cur(c, "allocator_used_bytes", rep.probes.allocator_used_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allocator_free_bytes"): {
                if (k == "allocator_free_bytes") {
                    if (!parse_probe_entry_cur(c, "allocator_free_bytes", rep.probes.allocator_free_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allocator_largest_free_block_bytes"): {
                if (k == "allocator_largest_free_block_bytes") {
                    if (!parse_probe_entry_cur(c, "allocator_largest_free_block_bytes", rep.probes.allocator_largest_free_block_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("resource_limit_memory_bytes"): {
                if (k == "resource_limit_memory_bytes") {
                    if (!parse_probe_entry_cur(c, "resource_limit_memory_bytes", rep.probes.resource_limit_memory_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allowed_core_mask"): {
                if (k == "allowed_core_mask") {
                    if (!parse_probe_entry_cur(c, "allowed_core_mask", rep.probes.allowed_core_mask, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("observed_processor_id"): {
                if (k == "observed_processor_id") {
                    if (!parse_probe_entry_cur(c, "observed_processor_id", rep.probes.observed_processor_id, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("tick_freq_hz"): {
                if (k == "tick_freq_hz") {
                    if (!parse_probe_entry_cur(c, "tick_freq_hz", rep.probes.tick_freq_hz, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("cpu_clock_hz"): {
                if (k == "cpu_clock_hz") {
                    if (!parse_probe_entry_cur(c, "cpu_clock_hz", rep.probes.cpu_clock_hz, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("gpu_clock_hz"): {
                if (k == "gpu_clock_hz") {
                    if (!parse_probe_entry_cur(c, "gpu_clock_hz", rep.probes.gpu_clock_hz, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("emc_clock_hz"): {
                if (k == "emc_clock_hz") {
                    if (!parse_probe_entry_cur(c, "emc_clock_hz", rep.probes.emc_clock_hz, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("soc_temp_mc"): {
                if (k == "soc_temp_mc") {
                    if (!parse_probe_entry_cur(c, "soc_temp_mc", rep.probes.soc_temp_mc, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("pcb_temp_mc"): {
                if (k == "pcb_temp_mc") {
                    if (!parse_probe_entry_cur(c, "pcb_temp_mc", rep.probes.pcb_temp_mc, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("sd_total_bytes"): {
                if (k == "sd_total_bytes") {
                    if (!parse_probe_entry_cur(c, "sd_total_bytes", rep.probes.sd_total_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("sd_free_bytes"): {
                if (k == "sd_free_bytes") {
                    if (!parse_probe_entry_cur(c, "sd_free_bytes", rep.probes.sd_free_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("hos_version_raw"): {
                if (k == "hos_version_raw") {
                    if (!val_u32(c, "hos_version_raw", rep.probes.hos_version_raw, err)) return false;
                    has_hos_raw = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("vulkan_available"): {
                if (k == "vulkan_available") {
                    if (!val_bool(c, "vulkan_available", rep.probes.vulkan_available, err)) return false;
                    has_vk_avail = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("vk_init_result"): {
                if (k == "vk_init_result") {
                    if (!val_i32(c, "vk_init_result", rep.probes.vk_init_result, err)) return false;
                    has_vk_init = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("vk_device_count"): {
                if (k == "vk_device_count") {
                    if (!val_u32(c, "vk_device_count", rep.probes.vk_device_count, err)) return false;
                    has_vk_count = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("vk_device_name"): {
                if (k == "vk_device_name") {
                    if (!val_str(c, "vk_device_name", rep.probes.vk_device_name, err)) return false;
                    has_vk_name = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("vulkan_capabilities"): {
                if (k == "vulkan_capabilities") {
                    has_vk_caps = true;
                    if (!c.try_null()) {
                        if (c.peek() != '{') {
                            err = "probes.vulkan_capabilities must be object or null";
                            return false;
                        }
                        gpu::VulkanCapabilityReport caps{};
                        if (!parse_vulkan_caps_cur(c, caps, err)) return false;
                        rep.probes.gpu_capabilities = std::move(caps);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("display_scaling"): {
                if (k == "display_scaling") {
                    if (!parse_display_scaling_cur(c, rep.probes.display_scaling, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_hos_raw) { err = "Missing required uint64 field: hos_version_raw"; return false; }
    if (!has_vk_avail) { err = "Missing required boolean field: vulkan_available"; return false; }
    if (!has_vk_init) { err = "Missing required int32 field: vk_init_result"; return false; }
    if (!has_vk_count) { err = "Missing required uint64 field: vk_device_count"; return false; }
    if (!has_vk_name) { err = "Missing required string field: vk_device_name"; return false; }
    if (!has_vk_caps) { err = "Missing probes.vulkan_capabilities field"; return false; }
    return true;
}

bool parse_kaihen_hen_cur(JsonCursor& c, KaihenHenInfo& info, std::string& err) {
    if (!c.begin_object()) return cur_err(c, err);
    bool has_pid = false;
    bool has_proto = false;
    bool has_init = false;
    bool has_identifies = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("hen_process_id"): {
                if (k == "hen_process_id") {
                    if (!val_u64(c, "hen_process_id", info.hen_process_id, err)) return false;
                    has_pid = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("protocol_version"): {
                if (k == "protocol_version") {
                    if (!val_u32(c, "protocol_version", info.protocol_version, err)) return false;
                    has_proto = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("initialization_result"): {
                if (k == "initialization_result") {
                    if (!val_u32(c, "initialization_result", info.initialization_result, err)) return false;
                    has_init = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("build_identity"): {
                if (k == "build_identity") {
                    if (!opt_str(c, "build_identity", info.build_identity, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("protocol_identifies_build"): {
                if (k == "protocol_identifies_build") {
                    if (!val_bool(c, "protocol_identifies_build", info.protocol_identifies_build, err)) return false;
                    has_identifies = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_pid) { err = "Missing required uint64 field: hen_process_id"; return false; }
    if (!has_proto) { err = "Missing required uint64 field: protocol_version"; return false; }
    if (!has_init) { err = "Missing required uint64 field: initialization_result"; return false; }
    if (!has_identifies) { err = "Missing required boolean field: protocol_identifies_build"; return false; }
    return true;
}

bool parse_runtime_policy_cur(JsonCursor& c, RuntimePolicyObservation& out_rp, std::string& err) {
    if (!expect_obj(c, err, "launch_context.runtime_policy must be an object")) return false;
    bool has_count = false;
    bool has_vk = false;
    bool has_vk_init = false;
    bool has_summary = false;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("is_application"): {
                if (k == "is_application") {
                    if (!opt_bool(c, "is_application", out_rp.is_application, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("allowed_core_mask"): {
                if (k == "allowed_core_mask") {
                    if (!opt_u64(c, "allowed_core_mask", out_rp.allowed_core_mask, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("permitted_core_count"): {
                if (k == "permitted_core_count") {
                    if (!val_u32(c, "permitted_core_count", out_rp.permitted_core_count, err)) return false;
                    has_count = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("process_memory_limit_bytes"): {
                if (k == "process_memory_limit_bytes") {
                    if (!opt_u64(c, "process_memory_limit_bytes", out_rp.process_memory_limit_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("process_memory_used_bytes"): {
                if (k == "process_memory_used_bytes") {
                    if (!opt_u64(c, "process_memory_used_bytes", out_rp.process_memory_used_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("process_memory_remaining_bytes"): {
                if (k == "process_memory_remaining_bytes") {
                    if (!opt_u64(c, "process_memory_remaining_bytes", out_rp.process_memory_remaining_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("heap_override_bytes"): {
                if (k == "heap_override_bytes") {
                    if (!opt_u64(c, "heap_override_bytes", out_rp.heap_override_bytes, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("vulkan_available"): {
                if (k == "vulkan_available") {
                    if (!val_bool(c, "vulkan_available", out_rp.vulkan_available, err)) return false;
                    has_vk = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("vk_init_result"): {
                if (k == "vk_init_result") {
                    if (!val_i32(c, "vk_init_result", out_rp.vk_init_result, err)) return false;
                    has_vk_init = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("summary"): {
                if (k == "summary") {
                    if (!val_str(c, "summary", out_rp.summary, err)) return false;
                    has_summary = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_count) { err = "Missing required uint64 field: permitted_core_count"; return false; }
    if (!has_vk) { err = "Missing required boolean field: vulkan_available"; return false; }
    if (!has_vk_init) { err = "Missing required int32 field: vk_init_result"; return false; }
    if (!has_summary) { err = "Missing required string field: summary"; return false; }
    return true;
}

bool parse_launch_context_cur(JsonCursor& c, BenchmarkReport& rep, std::string& err) {
    if (!expect_obj(c, err, "Field must be an object: launch_context")) return false;
    bool has_kind = false;
    bool has_kaihen = false;
    bool has_atmo = false;
    bool has_loader = false;
    bool has_evidence = false;
    std::string kind_str;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, err);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("kind"): {
                if (k == "kind") {
                    if (!val_str(c, "kind", kind_str, err)) return false;
                    has_kind = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("program_id"): {
                if (k == "program_id") {
                    std::optional<std::string> lc_pid;
                    if (!opt_str(c, "program_id", lc_pid, err)) return false;
                    if (lc_pid.has_value() && !is_valid_hex64(*lc_pid)) {
                        err = "Invalid launch_context.program_id hex64 format: " + *lc_pid;
                        return false;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("hos_is_kaihen"): {
                if (k == "hos_is_kaihen") {
                    if (!val_bool(c, "hos_is_kaihen", rep.probes.hos_is_kaihen, err)) return false;
                    has_kaihen = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("hos_is_atmosphere"): {
                if (k == "hos_is_atmosphere") {
                    if (!val_bool(c, "hos_is_atmosphere", rep.probes.hos_is_atmosphere, err)) return false;
                    has_atmo = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("loader_info"): {
                if (k == "loader_info") {
                    if (!val_str(c, "loader_info", rep.probes.loader_info, err)) return false;
                    has_loader = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("program_id_classification"): {
                if (k == "program_id_classification") {
                    if (!val_str(c, "program_id_classification", rep.probes.launch_context.program_id_classification, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("hardware_limits_inferred_from_program_id"): {
                if (k == "hardware_limits_inferred_from_program_id") {
                    if (!parse_optional_bool_strict_cur(c, "hardware_limits_inferred_from_program_id",
                                                        rep.probes.launch_context.hardware_limits_inferred_from_program_id, err)) {
                        return false;
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("kaihen_hen"): {
                if (k == "kaihen_hen") {
                    if (!c.try_null()) {
                        if (c.peek() != '{') {
                            err = "launch_context.kaihen_hen must be object or null";
                            return false;
                        }
                        KaihenHenInfo info{};
                        if (!parse_kaihen_hen_cur(c, info, err)) return false;
                        rep.probes.kaihen_status = ProbeValue<KaihenHenInfo>::ok(std::move(info), "json");
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("runtime_policy"): {
                if (k == "runtime_policy") {
                    if (!parse_runtime_policy_cur(c, rep.probes.launch_context.runtime_policy, err)) return false;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("evidence"): {
                if (k == "evidence") {
                    if (!expect_arr(c, err, "Field must be an array: evidence")) return false;
                    has_evidence = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, err);
                        if (!more) break;
                        if (c.peek() != '"') {
                            err = "launch_context.evidence entries must be strings";
                            return false;
                        }
                        std::string item;
                        if (!c.read_string(item)) return cur_err(c, err);
                        rep.probes.launch_context.evidence.push_back(std::move(item));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }
    if (!has_kind) { err = "Missing required string field: kind"; return false; }
    if (kind_str.empty() || !parse_launch_context_kind_strict(kind_str, rep.probes.launch_context.kind)) {
        err = "Invalid launch_context.kind: " + kind_str;
        return false;
    }
    if (!has_kaihen) { err = "Missing required boolean field: hos_is_kaihen"; return false; }
    if (!has_atmo) { err = "Missing required boolean field: hos_is_atmosphere"; return false; }
    if (!has_loader) { err = "Missing required string field: loader_info"; return false; }
    if (!has_evidence) { err = "Missing required array field: evidence"; return false; }
    return true;
}

}  // namespace

bool deserialize_report_json_v1_streaming(std::string_view json_text,
                                          BenchmarkReport& out,
                                          std::string& error_out) try {
    JsonCursor c(json_text);
    if (c.peek() == '\0') {
        error_out = "Unexpected end of JSON";
        return false;
    }
    if (c.peek() != '{') {
        error_out = "Top-level JSON value must be an object";
        return false;
    }
    if (!c.begin_object()) return cur_err(c, error_out);

    BenchmarkReport rep{};
    bool has_schema = false;
    bool has_run_id = false;
    bool has_suite = false;
    bool has_profile = false;
    bool has_status = false;
    bool has_created_utc = false;
    bool has_created_epoch = false;
    bool has_started = false;
    bool has_finished = false;
    bool has_build_info = false;
    bool has_environment = false;
    bool has_probes = false;
    bool has_launch_context = false;
    bool has_results = false;
    bool has_inferences = false;
    bool has_errors = false;
    std::string profile_str;
    std::string status_str;
    std::string ver;
    std::string err;
    std::string_view k;
    while (true) {
        const bool has = c.next_key(k);
        if (c.failed()) return cur_err(c, error_out);
        if (!has) break;
        bool unknown_field = false;
        switch (c.last_key_hash()) {
            case fnv1a_hash("schema_version"): {
                if (k == "schema_version") {
                    if (!val_str(c, "schema_version", ver, err)) { error_out = err; return false; }
                    if (ver != "1.0") {
                        error_out = "Unsupported or missing schema_version: " + ver;
                        return false;
                    }
                    rep.schema_version = ver;
                    has_schema = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("run_id"): {
                if (k == "run_id") {
                    if (!val_str(c, "run_id", rep.run_id, err)) { error_out = err; return false; }
                    has_run_id = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("suite"): {
                if (k == "suite") {
                    if (!val_str(c, "suite", rep.suite, err)) { error_out = err; return false; }
                    has_suite = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("profile"): {
                if (k == "profile") {
                    if (!val_str(c, "profile", profile_str, err)) { error_out = err; return false; }
                    has_profile = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("status"): {
                if (k == "status") {
                    if (!val_str(c, "status", status_str, err)) { error_out = err; return false; }
                    has_status = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("created_at_utc"): {
                if (k == "created_at_utc") {
                    if (!val_str(c, "created_at_utc", rep.created_at_utc, err)) { error_out = err; return false; }
                    has_created_utc = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("created_at_epoch_s"): {
                if (k == "created_at_epoch_s") {
                    if (!val_u64(c, "created_at_epoch_s", rep.created_at_epoch_s, err)) { error_out = err; return false; }
                    has_created_epoch = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("started_at_ns"): {
                if (k == "started_at_ns") {
                    if (!val_u64(c, "started_at_ns", rep.started_at_ns, err)) { error_out = err; return false; }
                    has_started = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("finished_at_ns"): {
                if (k == "finished_at_ns") {
                    if (!val_u64(c, "finished_at_ns", rep.finished_at_ns, err)) { error_out = err; return false; }
                    has_finished = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("build_info"): {
                if (k == "build_info") {
                    if (!parse_build_info_cur(c, rep.build_info, err)) { error_out = err; return false; }
                    has_build_info = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("environment"): {
                if (k == "environment") {
                    if (!parse_environment_cur(c, rep, err)) { error_out = err; return false; }
                    has_environment = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("probes"): {
                if (k == "probes") {
                    if (!parse_probes_cur(c, rep, err)) { error_out = err; return false; }
                    has_probes = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("launch_context"): {
                if (k == "launch_context") {
                    if (!parse_launch_context_cur(c, rep, err)) { error_out = err; return false; }
                    has_launch_context = true;
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("results"): {
                if (k == "results") {
                    if (!expect_arr(c, err, "Field must be an array: results")) { error_out = err; return false; }
                    has_results = true;
                    std::set<std::string> seen_test_ids;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, error_out);
                        if (!more) break;
                        if (c.peek() != '{') {
                            error_out = "results[] entries must be objects";
                            return false;
                        }
                        WorkloadResult r{};
                        if (!parse_result_item_cur(c, r, err)) { error_out = err; return false; }
                        if (!seen_test_ids.insert(r.test_id).second) {
                            error_out = "Duplicate test_id in results[]: " + r.test_id;
                            return false;
                        }
                        rep.results.push_back(std::move(r));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("inferences"): {
                if (k == "inferences") {
                    if (!expect_arr(c, err, "Field must be an array: inferences")) { error_out = err; return false; }
                    has_inferences = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, error_out);
                        if (!more) break;
                        if (c.peek() != '{') {
                            error_out = "inferences[] entries must be objects";
                            return false;
                        }
                        CacheTransitionInference inf{};
                        if (!parse_inference_cur(c, inf, err)) { error_out = err; return false; }
                        rep.inferences.push_back(std::move(inf));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("errors"): {
                if (k == "errors") {
                    if (!expect_arr(c, err, "Field must be an array: errors")) { error_out = err; return false; }
                    has_errors = true;
                    while (true) {
                        bool more = false;
                        if (!c.next_elem(more)) return cur_err(c, error_out);
                        if (!more) break;
                        if (c.peek() != '{') {
                            error_out = "errors[] entries must be objects";
                            return false;
                        }
                        StructuredError se{};
                        if (!parse_error_obj_cur(c, se, err)) { error_out = err; return false; }
                        rep.errors.push_back(std::move(se));
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            case fnv1a_hash("host_profile"): {
                if (k == "host_profile") {
                    if (!c.try_null()) {
                        if (c.peek() != '{') {
                            error_out = "host_profile must be an object or null";
                            return false;
                        }
                        HostProfile profile{};
                        if (!parse_host_profile_cur(c, profile, err)) { error_out = err; return false; }
                        rep.host_profile = std::move(profile);
                    }
                } else {
                    unknown_field = true;
                }
                break;
            }
            default:
                unknown_field = true;
                break;
        }
        if (unknown_field && !skip_or_fail(c, err)) return false;
    }

    if (!has_schema) {
        error_out = "Unsupported or missing schema_version: ";
        return false;
    }
    if (!has_run_id) { error_out = "Missing required string field: run_id"; return false; }
    if (rep.run_id.empty()) { error_out = "Field must be non-empty: run_id"; return false; }
    if (!has_suite) { error_out = "Missing required string field: suite"; return false; }
    if (rep.suite.empty()) { error_out = "Field must be non-empty: suite"; return false; }
    if (!is_valid_report_suite(rep.suite)) {
        error_out = "Invalid report suite: " + rep.suite;
        return false;
    }
    if (!has_profile) { error_out = "Missing required string field: profile"; return false; }
    if (profile_str.empty() || !parse_profile_strict(profile_str, rep.profile)) {
        error_out = "Invalid report profile: " + profile_str;
        return false;
    }
    if (!has_status) { error_out = "Missing required string field: status"; return false; }
    if (status_str.empty() || !parse_run_status_strict(status_str, rep.status)) {
        error_out = "Invalid report status: " + status_str;
        return false;
    }
    if (!has_created_utc) { error_out = "Missing required string field: created_at_utc"; return false; }
    if (!rep.created_at_utc.empty() && !is_valid_iso_utc(rep.created_at_utc)) {
        error_out = "Invalid created_at_utc ISO-8601 UTC timestamp: " + rep.created_at_utc;
        return false;
    }
    if (!has_created_epoch) { error_out = "Missing required uint64 field: created_at_epoch_s"; return false; }
    if (!has_started) { error_out = "Missing required uint64 field: started_at_ns"; return false; }
    if (!has_finished) { error_out = "Missing required uint64 field: finished_at_ns"; return false; }
    if (rep.finished_at_ns < rep.started_at_ns) {
        error_out = "Report finished_at_ns cannot precede started_at_ns";
        return false;
    }
    if (!has_build_info) { error_out = "Missing required object field: build_info"; return false; }
    if (!has_environment) { error_out = "Missing required object field: environment"; return false; }
    if (!has_probes) { error_out = "Missing required object field: probes"; return false; }
    if (!has_launch_context) { error_out = "Missing required object field: launch_context"; return false; }
    if (!has_results) { error_out = "Missing required array field: results"; return false; }
    if (!has_inferences) { error_out = "Missing required array field: inferences"; return false; }
    if (!has_errors) { error_out = "Missing required array field: errors"; return false; }

    if (!c.at_end()) {
        error_out = "Unexpected trailing content in JSON";
        return false;
    }

    if (rep.environment.operation_mode == OperationMode::Unknown) {
        rep.probes.operation_mode = ProbeValue<OperationMode>::failed(
            ProbeStatus::Unavailable, 0U, "json", "Unknown operation mode");
    } else {
        rep.probes.operation_mode = ProbeValue<OperationMode>::ok(rep.environment.operation_mode, "json");
    }
    if (rep.environment.performance_mode == PerformanceMode::Unknown) {
        rep.probes.performance_mode = ProbeValue<PerformanceMode>::failed(
            ProbeStatus::Unavailable, 0U, "json", "Unknown performance mode");
    } else {
        rep.probes.performance_mode = ProbeValue<PerformanceMode>::ok(rep.environment.performance_mode, "json");
    }

    out = std::move(rep);
    return true;
} catch (const IntegerOutOfRange& error) {
    error_out = std::string("Report integer out of range: ") + error.field;
    return false;
}
