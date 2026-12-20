// Typed summary reader: extracts only the fields needed for validation and
// dedup decisions without materializing a full BenchmarkReport.

struct ReportSummary {
    bool wellformed{false};
    std::string schema_version{};
    std::string run_id{};
};

inline bool read_report_summary_v1(std::string_view json_text, ReportSummary& out) {
    detail::JsonCursor c(json_text);
    if (!c.begin_object()) {
        return false;
    }
    std::string_view key;
    while (c.next_key(key)) {
        if (key == "schema_version") {
            if (c.peek() != '"' || !c.read_string(out.schema_version)) {
                return false;
            }
        } else if (key == "run_id") {
            if (c.peek() != '"' || !c.read_string(out.run_id)) {
                return false;
            }
        } else if (!c.skip_value()) {
            return false;
        }
    }
    if (c.failed() || !c.at_end()) {
        return false;
    }
    out.wellformed = true;
    return true;
}
