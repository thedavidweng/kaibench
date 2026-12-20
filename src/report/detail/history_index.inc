// Private (path, mtime, size) history index: caches per-file parse verdicts so
// repeated list_saved_reports calls skip deserialization of unchanged reports.

struct HistoryIndexEntry {
    std::uintmax_t size{0};
    std::int64_t mtime_ns{0};
    bool valid{false};
    bench::BenchmarkReport report{};
};

class HistoryIndex {
public:
    static HistoryIndex& instance() {
        static HistoryIndex idx;
        return idx;
    }

    // Returns true on a cache hit; on hit, `valid`/`report` mirror the cached verdict.
    bool lookup(const std::string& path,
                std::uintmax_t size,
                std::int64_t mtime_ns,
                bool& valid,
                bench::BenchmarkReport& report) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = entries_.find(path);
        if (it == entries_.end() || it->second.size != size || it->second.mtime_ns != mtime_ns) {
            return false;
        }
        valid = it->second.valid;
        if (valid) {
            report = it->second.report;
        }
        return true;
    }

    void store(const std::string& path,
               std::uintmax_t size,
               std::int64_t mtime_ns,
               bool valid,
               const bench::BenchmarkReport& report) {
        std::lock_guard<std::mutex> lock(mutex_);
        HistoryIndexEntry entry{};
        entry.size = size;
        entry.mtime_ns = mtime_ns;
        entry.valid = valid;
        if (valid) {
            entry.report = report;
        }
        entries_[path] = std::move(entry);
    }

    // Drops cached entries under `dir_prefix` whose path is not in `seen`.
    void prune(const std::string& dir_prefix, const std::vector<std::string>& seen) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->first.rfind(dir_prefix, 0) == 0 &&
                std::find(seen.begin(), seen.end(), it->first) == seen.end()) {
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
    std::map<std::string, HistoryIndexEntry> entries_;
};

inline std::int64_t file_mtime_ns(const std::filesystem::path& p, std::error_code& ec) {
    const auto ft = std::filesystem::last_write_time(p, ec);
    if (ec) {
        return 0;
    }
    return static_cast<std::int64_t>(ft.time_since_epoch().count());
}
