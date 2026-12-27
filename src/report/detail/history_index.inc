// Private (path, mtime, size) history index: caches per-file parse verdicts so
// repeated list_saved_reports calls skip deserialization of unchanged reports.
// Cached rows also carry the precomputed listing metadata (sort epoch and
// display datetime) so cache hits neither reparse the report nor reformat its
// timestamp.

struct HistoryIndexEntry {
    std::uintmax_t size{0};
    std::int64_t mtime_ns{0};
    bool valid{false};
    std::uint64_t sort_epoch_s{0};
    std::string display_datetime{};
    bench::BenchmarkReport report{};
};

class HistoryIndex {
public:
    static HistoryIndex& instance() {
        static HistoryIndex idx;
        return idx;
    }

    // Returns true on a cache hit; on hit, the out parameters mirror the cached verdict.
    bool lookup(const std::string& path,
                std::uintmax_t size,
                std::int64_t mtime_ns,
                bool& valid,
                bench::BenchmarkReport& report,
                std::uint64_t& sort_epoch_s,
                std::string& display_datetime) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = entries_.find(path);
        if (it == entries_.end() || it->second.size != size || it->second.mtime_ns != mtime_ns) {
            return false;
        }
        valid = it->second.valid;
        if (valid) {
            report = it->second.report;
            sort_epoch_s = it->second.sort_epoch_s;
            display_datetime = it->second.display_datetime;
        }
        return true;
    }

    void store(const std::string& path,
               std::uintmax_t size,
               std::int64_t mtime_ns,
               bool valid,
               const bench::BenchmarkReport& report,
               std::uint64_t sort_epoch_s,
               const std::string& display_datetime) {
        std::lock_guard<std::mutex> lock(mutex_);
        HistoryIndexEntry entry{};
        entry.size = size;
        entry.mtime_ns = mtime_ns;
        entry.valid = valid;
        if (valid) {
            entry.sort_epoch_s = sort_epoch_s;
            entry.display_datetime = display_datetime;
            entry.report = report;
        }
        entries_[path] = std::move(entry);
    }

    // Drops cached entries under `dir_prefix` whose path is not in `seen`.
    void prune(const std::string& dir_prefix, const std::vector<std::string>& seen) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::unordered_set<std::string_view> present;
        present.reserve(seen.size() * 2U + 1U);
        for (const std::string& path : seen) {
            present.insert(std::string_view(path));
        }
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->first.rfind(dir_prefix, 0) == 0 &&
                present.find(std::string_view(it->first)) == present.end()) {
                it = entries_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
    }

private:
    std::mutex mutex_;
    std::unordered_map<std::string, HistoryIndexEntry> entries_;
};

inline std::int64_t file_mtime_ns(const std::filesystem::path& p, std::error_code& ec) {
    const auto ft = std::filesystem::last_write_time(p, ec);
    if (ec) {
        return 0;
    }
    return static_cast<std::int64_t>(ft.time_since_epoch().count());
}
