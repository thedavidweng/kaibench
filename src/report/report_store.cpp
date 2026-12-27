#include "report/report_store.hpp"
#include "report/json_v1.hpp"
#include "report/detail/json_cursor.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <sys/stat.h>
#include <unistd.h>

namespace kaibench::report {

namespace {

std::string encode_report_id(const std::string& id) {
    constexpr char hex[] = "0123456789abcdef";
    std::string out;
    for (unsigned char c : id) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_') {
            out.push_back(static_cast<char>(c));
        } else {
            out += '%';
            out += hex[c >> 4U];
            out += hex[c & 0xFU];
        }
    }
    return out;
}

bool parse_uint_digits(std::string_view s, int& out) noexcept {
    if (s.empty()) {
        return false;
    }
    int v = 0;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
        v = v * 10 + static_cast<int>(c - '0');
    }
    out = v;
    return true;
}

std::uint64_t utc_calendar_to_epoch(int year, int month, int day, int hour, int min, int sec) noexcept {
    if (year < 1970 || month < 1 || month > 12 || day < 1 || day > 31 ||
        hour < 0 || hour > 23 || min < 0 || min > 59 || sec < 0 || sec > 60) {
        return 0ULL;
    }
    // Howard Hinnant's civil-from-days / days-from-civil algorithm (portable across newlib & POSIX).
    std::int64_t y = static_cast<std::int64_t>(year) - (month <= 2 ? 1 : 0);
    const std::int64_t era = (y >= 0 ? y : y - 399) / 400;
    const std::int64_t yoe = y - era * 400;
    const std::int64_t m = static_cast<std::int64_t>(month);
    const std::int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + static_cast<std::int64_t>(day) - 1;
    const std::int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const std::int64_t days = era * 146097 + doe - 719468;
    const std::int64_t total_sec =
        days * 86400LL + static_cast<std::int64_t>(hour) * 3600LL +
        static_cast<std::int64_t>(min) * 60LL + static_cast<std::int64_t>(sec);
    return (total_sec > 0) ? static_cast<std::uint64_t>(total_sec) : 0ULL;
}

bool parse_iso_utc(std::string_view iso, std::uint64_t& epoch_out, std::string& display_out) {
    // Expected: YYYY-MM-DDTHH:MM:SSZ
    if (iso.size() < 19U || iso[4] != '-' || iso[7] != '-' ||
        (iso[10] != 'T' && iso[10] != ' ') || iso[13] != ':' || iso[16] != ':') {
        return false;
    }
    int y = 0, mo = 0, d = 0, h = 0, mi = 0, s = 0;
    if (!parse_uint_digits(iso.substr(0, 4), y) ||
        !parse_uint_digits(iso.substr(5, 2), mo) ||
        !parse_uint_digits(iso.substr(8, 2), d) ||
        !parse_uint_digits(iso.substr(11, 2), h) ||
        !parse_uint_digits(iso.substr(14, 2), mi) ||
        !parse_uint_digits(iso.substr(17, 2), s)) {
        return false;
    }
    epoch_out = utc_calendar_to_epoch(y, mo, d, h, mi, s);
    char buf[80];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02dZ", y, mo, d, h, mi, s);
    display_out = buf;
    return true;
}

bool parse_run_id_timestamp(std::string_view run_id, std::uint64_t& epoch_out, std::string& display_out) {
    // Expected: kb-YYYYMMDD-HHMMSS-...
    if (run_id.size() < 18U || run_id.substr(0, 3) != "kb-" || run_id[11] != '-') {
        return false;
    }
    int y = 0, mo = 0, d = 0, h = 0, mi = 0, s = 0;
    if (!parse_uint_digits(run_id.substr(3, 4), y) ||
        !parse_uint_digits(run_id.substr(7, 2), mo) ||
        !parse_uint_digits(run_id.substr(9, 2), d) ||
        !parse_uint_digits(run_id.substr(12, 2), h) ||
        !parse_uint_digits(run_id.substr(14, 2), mi) ||
        !parse_uint_digits(run_id.substr(16, 2), s)) {
        return false;
    }
    epoch_out = utc_calendar_to_epoch(y, mo, d, h, mi, s);
    char buf[80];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02dZ", y, mo, d, h, mi, s);
    display_out = buf;
    return true;
}

std::string format_epoch_utc(std::uint64_t epoch_s) {
    if (epoch_s == 0ULL) {
        return "Unknown time";
    }
    const std::time_t t = static_cast<std::time_t>(epoch_s);
    std::tm tm_utc{};
    if (epoch_s > static_cast<std::uint64_t>(std::numeric_limits<std::time_t>::max()) ||
        gmtime_r(&t, &tm_utc) == nullptr) {
        return "Unknown time";
    }
    char buf[80];
    std::snprintf(buf,
                  sizeof(buf),
                  "%04d-%02d-%02d %02d:%02d:%02dZ",
                  tm_utc.tm_year + 1900,
                  tm_utc.tm_mon + 1,
                  tm_utc.tm_mday,
                  tm_utc.tm_hour,
                  tm_utc.tm_min,
                  tm_utc.tm_sec);
    return std::string(buf);
}

void compute_sort_metadata(const bench::BenchmarkReport& report,
                           std::uint64_t& sort_epoch_s,
                           std::string& display_datetime) {
    std::uint64_t parsed_epoch = 0ULL;
    std::string display;
    if (!report.created_at_utc.empty() &&
        parse_iso_utc(report.created_at_utc, parsed_epoch, display)) {
        sort_epoch_s =
            (report.created_at_epoch_s > 0ULL) ? report.created_at_epoch_s : parsed_epoch;
        display_datetime = std::move(display);
        return;
    }
    if (report.created_at_epoch_s > 0ULL) {
        sort_epoch_s = report.created_at_epoch_s;
        display_datetime = format_epoch_utc(report.created_at_epoch_s);
        return;
    }
    if (parse_run_id_timestamp(report.run_id, parsed_epoch, display)) {
        sort_epoch_s = parsed_epoch;
        display_datetime = std::move(display);
        return;
    }
    sort_epoch_s = 0ULL;
    display_datetime = "Unknown time";
}

bool is_valid_kaibench_report(const bench::BenchmarkReport& rep) noexcept {
    return rep.schema_version == "1.0" && !rep.run_id.empty();
}

int default_open_excl(const char* path) {
    int flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_BINARY
    flags |= O_BINARY;
#endif
    return ::open(path, flags, 0644);
}

long default_write_fd(int fd, const void* buf, std::size_t count) {
    return static_cast<long>(::write(fd, buf, count));
}

int default_fsync_fd(int fd) {
    return ::fsync(fd);
}

int default_close_fd(int fd) {
    return ::close(fd);
}

int default_rename_excl(const char* from, const char* to) {
#if defined(__APPLE__)
    return ::renamex_np(from, to, RENAME_EXCL);
#elif defined(__linux__)
    return ::renameat2(AT_FDCWD, from, AT_FDCWD, to, RENAME_NOREPLACE);
#else
    // libounce fsdev_rename calls fsFsRenameFile, which rejects an existing destination (EEXIST).
    return std::rename(from, to);
#endif
}

int default_remove_path(const char* path) {
    return std::remove(path);
}

detail::AtomicWriteOps default_atomic_write_ops() noexcept {
    return detail::AtomicWriteOps{
        &default_open_excl,
        &default_write_fd,
        &default_fsync_fd,
        &default_close_fd,
        &default_rename_excl,
        &default_remove_path,
    };
}

#include "detail/report_summary.inc"
#include "detail/history_index.inc"

}  // namespace

namespace detail {

WriteReportResult write_report_atomic_with_ops(const std::string& directory,
                                               const bench::BenchmarkReport& report,
                                               const AtomicWriteOps& ops) {
    WriteReportResult result{};
    if (directory.empty()) {
        result.error = bench::StructuredError{
            "storage", "INVALID_DIRECTORY", "Report directory path is empty", "write_report_atomic"};
        return result;
    }

    if (report.run_id.empty()) {
        result.error = {"storage", "INVALID_RUN_ID", "Report ID is empty", directory};
        return result;
    }
    const std::string stem = encode_report_id(report.run_id);
    if (stem.empty() || stem.size() + 9U > 255U) {
        result.error = bench::StructuredError{
            "storage",
            "RUN_ID_TOO_LONG",
            "Encoded report filename exceeds 255-byte filesystem component limit",
            directory};
        return result;
    }

    std::string dir_norm = directory;
    while (dir_norm.size() > 1 && dir_norm.back() == '/') {
        dir_norm.pop_back();
    }
    const std::string final_path = dir_norm + "/" + stem + ".json";
    const std::string tmp_path = final_path + ".tmp";
    const bool is_sdmc = (dir_norm.rfind("sdmc:", 0) == 0);
    if (tmp_path.size() >= 1024U || (is_sdmc && (tmp_path.size() - 5U) >= 769U)) {
        result.error = bench::StructuredError{
            "storage",
            "PATH_TOO_LONG",
            "Report path exceeds Switch filesystem path limit",
            tmp_path};
        return result;
    }

    std::error_code ec;
    std::filesystem::create_directories(dir_norm, ec);
    if (ec) {
        result.error = bench::StructuredError{
            "storage",
            std::to_string(ec.value()),
            "Failed to create report directory: " + ec.message(),
            dir_norm};
        return result;
    }
    std::error_code dir_ec;
    if (!std::filesystem::is_directory(dir_norm, dir_ec)) {
        result.error = bench::StructuredError{
            "storage",
            dir_ec ? std::to_string(dir_ec.value()) : "NOT_A_DIRECTORY",
            dir_ec ? ("Report path is not a directory: " + dir_ec.message())
                   : "Report path is not a directory",
            dir_norm};
        return result;
    }

    std::error_code exist_ec;
    if (std::filesystem::exists(final_path, exist_ec)) {
        result.error = bench::StructuredError{
            "storage",
            std::to_string(EEXIST),
            "Atomic rename target already exists (refusing to overwrite existing report)",
            final_path};
        return result;
    }
    if (exist_ec) {
        result.error = bench::StructuredError{
            "storage",
            std::to_string(exist_ec.value()),
            "Failed to inspect destination report path: " + exist_ec.message(),
            final_path};
        return result;
    }

    const std::string payload = serialize_report_json_v1(report);
    errno = 0;
    const int fd = ops.open_excl(tmp_path.c_str());
    if (fd < 0) {
        const int open_errno = errno ? errno : EIO;
        result.error = bench::StructuredError{
            "storage",
            std::to_string(open_errno),
            std::string("Failed to open temp report file: ") + std::strerror(open_errno),
            tmp_path};
        return result;
    }

    std::size_t total_written = 0U;
    int write_errno = 0;
    const char* fail_phase = nullptr;
    while (total_written < payload.size()) {
        errno = 0;
        const long n =
            ops.write_fd(fd, payload.data() + total_written, payload.size() - total_written);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            write_errno = (n == 0) ? EIO : (errno ? errno : EIO);
            fail_phase = "write";
            break;
        }
        total_written += static_cast<std::size_t>(n);
    }
    if (write_errno == 0) {
        errno = 0;
        if (ops.fsync_fd(fd) != 0) {
            write_errno = errno ? errno : EIO;
            fail_phase = "fsync";
        }
    }
    errno = 0;
    if (ops.close_fd(fd) != 0 && write_errno == 0) {
        write_errno = errno ? errno : EIO;
        fail_phase = "close";
    }

    if (write_errno != 0) {
        ops.remove_path(tmp_path.c_str());
        result.error = bench::StructuredError{
            "storage",
            std::to_string(write_errno),
            std::string("Temp report ") + (fail_phase ? fail_phase : "write") +
                " failed: " + std::strerror(write_errno),
            tmp_path};
        return result;
    }

    errno = 0;
    if (ops.rename_excl(tmp_path.c_str(), final_path.c_str()) != 0) {
        const int rename_errno = errno ? errno : EIO;
        ops.remove_path(tmp_path.c_str());
        result.error = bench::StructuredError{
            "storage",
            std::to_string(rename_errno),
            std::string("Atomic rename failed: ") + std::strerror(rename_errno),
            final_path};
        return result;
    }

    result.ok = true;
    result.final_path = final_path;
    return result;
}

}  // namespace detail

bool write_diagnostic_file_overwrite(const std::string& path, std::string_view content) {
    if (path.empty()) {
        return false;
    }

    const std::filesystem::path target_path(path);
    const std::filesystem::path parent = target_path.parent_path();
    std::error_code ec;
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            return false;
        }
    }

    const std::string tmp_path = path + ".tmp";
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, static_cast<mode_t>(0644));
    if (fd < 0) {
        return false;
    }

    bool io_ok = true;
    std::size_t written = 0;
    while (written < content.size()) {
        const ssize_t n = ::write(fd, content.data() + written, content.size() - written);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            io_ok = false;
            break;
        }
        if (n == 0) {
            io_ok = false;
            break;
        }
        written += static_cast<std::size_t>(n);
    }
    if (io_ok && ::fsync(fd) != 0) {
        io_ok = false;
    }
    if (::close(fd) != 0) {
        io_ok = false;
    }
    if (!io_ok) {
        std::remove(tmp_path.c_str());
        return false;
    }

    errno = 0;
    if (std::remove(path.c_str()) != 0 && errno != ENOENT) {
        std::error_code exists_ec;
        if (std::filesystem::exists(target_path, exists_ec) || exists_ec) {
            std::remove(tmp_path.c_str());
            return false;
        }
    }

    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }

    return true;
}

std::string default_report_directory() {
#if defined(KAIBENCH_TARGET_NS2)
    return std::string(kNs2DataRoot);
#else
    return "./kaibench-reports";
#endif
}

std::string default_legacy_report_directory() {
#if defined(KAIBENCH_TARGET_NS2)
    return std::string(kNs2LegacyDataRoot);
#else
    return {};
#endif
}

bool is_path_within_directory(std::string_view path, std::string_view root) noexcept {
    while (root.size() > 1U && root.back() == '/') {
        root.remove_suffix(1U);
    }
    if (root.empty() || path.empty()) {
        return false;
    }
    for (const char ch : path) {
        if (ch == '\0' || ch == '\\') {
            return false;
        }
    }
    if (path.size() <= root.size() + 1U || path.substr(0, root.size()) != root ||
        path[root.size()] != '/') {
        return false;
    }

    const std::string_view tail = path.substr(root.size() + 1U);
    bool saw_real_segment = false;
    std::size_t pos = 0U;
    while (pos < tail.size()) {
        while (pos < tail.size() && tail[pos] == '/') {
            ++pos;
        }
        if (pos >= tail.size()) {
            break;
        }
        std::size_t next = tail.find('/', pos);
        if (next == std::string_view::npos) {
            next = tail.size();
        }
        const std::string_view seg = tail.substr(pos, next - pos);
        if (seg == "..") {
            return false;
        }
        if (seg != ".") {
            saw_real_segment = true;
        }
        pos = next;
    }
    return saw_real_segment;
}

WriteReportResult write_report_atomic(const std::string& directory,
                                       const bench::BenchmarkReport& report) {
    return detail::write_report_atomic_with_ops(directory, report, default_atomic_write_ops());
}

bool read_report_file(const std::string& path,
                      bench::BenchmarkReport& out,
                      std::string& error_out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        error_out = "Failed to open report file: " + path;
        return false;
    }
    std::error_code size_ec;
    const auto file_size = std::filesystem::file_size(path, size_ec);
    if (size_ec) {
        error_out = "Failed to size report file: " + path;
        return false;
    }
    if (file_size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        error_out = "Report file is too large: " + path;
        return false;
    }
    std::string contents(file_size, '\0');
    if (file_size != 0U) {
        ifs.read(contents.data(), static_cast<std::streamsize>(file_size));
        if (ifs.gcount() != static_cast<std::streamsize>(file_size)) {
            error_out = "Failed to read report file: " + path;
            return false;
        }
    }
    return deserialize_report_json_v1(contents, out, error_out);
}

HistoryLoadResult list_saved_reports(const std::string& directory,
                                     const std::string& legacy_directory) {
    HistoryLoadResult out{};
    if (directory.empty() && legacy_directory.empty()) {
        return out;
    }

    std::map<std::string, std::size_t> seen_run_ids;
    std::map<std::string, bool> primary_run_ids;

    auto scan_dir = [&](const std::string& dir, bool is_legacy) {
        if (dir.empty()) {
            return;
        }
        std::error_code ec;
        if (!std::filesystem::exists(dir, ec)) {
            if (ec && !is_legacy) {
                out.errors.push_back(bench::StructuredError{
                    "storage", std::to_string(ec.value()), ec.message(), dir});
            }
            return;
        }
        if (!std::filesystem::is_directory(dir, ec)) {
            if (!is_legacy) {
                out.errors.push_back(bench::StructuredError{
                    "storage", "NOT_A_DIRECTORY", "Report path is not a directory", dir});
            }
            return;
        }

        std::vector<std::filesystem::path> json_files;
        const std::filesystem::directory_iterator end;
        for (std::filesystem::directory_iterator it(dir, ec); !ec && it != end; it.increment(ec)) {
            const auto& dir_ent = *it;
            std::error_code file_ec;
            if (!dir_ent.is_regular_file(file_ec)) {
                continue;
            }
            const std::filesystem::path p = dir_ent.path();
            if (p.extension() == ".json") {
                json_files.push_back(p);
            }
        }

        if (ec) {
            out.errors.push_back(
                bench::StructuredError{"storage", std::to_string(ec.value()), ec.message(), dir});
        }

        std::sort(json_files.begin(),
                  json_files.end(),
                  [](const std::filesystem::path& a, const std::filesystem::path& b) {
                      // All entries share the same parent directory, so comparing the
                      // native full paths orders by filename without allocating.
                      return a.native() < b.native();
                  });

        std::vector<std::string> scanned_paths;
        for (const auto& p : json_files) {
            const std::string path_str = p.string();
            scanned_paths.push_back(path_str);

            std::error_code stat_ec;
            const auto fsize = std::filesystem::file_size(p, stat_ec);
            std::error_code mt_ec;
            const std::int64_t mtime_ns = file_mtime_ns(p, mt_ec);
            const bool stat_ok = !stat_ec && !mt_ec;

            bench::BenchmarkReport rep{};
            bool valid = false;
            bool cached = false;
            std::uint64_t sort_epoch_s = 0ULL;
            std::string display_datetime;
            if (stat_ok) {
                cached = HistoryIndex::instance().lookup(path_str, fsize, mtime_ns, valid, rep,
                                                         sort_epoch_s, display_datetime);
            }
            if (!cached) {
                std::string contents;
                {
                    std::ifstream ifs(p, std::ios::binary);
                    if (ifs.is_open() && stat_ok &&
                        fsize <= static_cast<std::uintmax_t>(
                                     std::numeric_limits<std::streamsize>::max())) {
                        contents.assign(std::istreambuf_iterator<char>(ifs),
                                        std::istreambuf_iterator<char>());
                    }
                }
                if (!contents.empty() || (stat_ok && fsize == 0)) {
                    ReportSummary summary{};
                    bool parsed = false;
                    std::string parse_err;
                    if (read_report_summary_v1(contents, summary) && summary.wellformed &&
                        (summary.schema_version != "1.0" || summary.run_id.empty())) {
                        parsed = false;
                    } else {
                        bench::BenchmarkReport full{};
                        parsed = deserialize_report_json_v1(contents, full, parse_err) &&
                                 is_valid_kaibench_report(full);
                        if (parsed) {
                            rep = std::move(full);
                        }
                    }
                    valid = parsed;
                }
                if (valid) {
                    compute_sort_metadata(rep, sort_epoch_s, display_datetime);
                }
                if (stat_ok) {
                    HistoryIndex::instance().store(path_str, fsize, mtime_ns, valid, rep,
                                                   sort_epoch_s, display_datetime);
                }
            }

            if (!valid) {
                out.skipped_files.push_back(p.filename().string());
                continue;
            }

            const std::string canonical_name = encode_report_id(rep.run_id) + ".json";
            const auto existing = seen_run_ids.find(rep.run_id);
            if (existing != seen_run_ids.end()) {
                // Keep primary-directory reports ahead of legacy copies; never overwrite or delete.
                if (is_legacy && primary_run_ids.count(rep.run_id) != 0U) {
                    out.skipped_files.push_back(p.filename().string());
                    continue;
                }
                // Prefer the canonical `<encoded_run_id>.json` filename within the same root.
                if (p.filename().string() == canonical_name &&
                    out.entries[existing->second].file_name != canonical_name) {
                    out.skipped_files.push_back(out.entries[existing->second].file_name);
                    out.errors.push_back(bench::StructuredError{
                        "storage",
                        "DUPLICATE_RUN_ID",
                        "Duplicate run_id ignored in favor of canonical report file",
                        out.entries[existing->second].file_path});
                    SavedReportEntry entry{};
                    entry.file_path = p.string();
                    entry.file_name = p.filename().string();
                    entry.report = std::move(rep);
                    entry.sort_epoch_s = sort_epoch_s;
                    entry.display_datetime = display_datetime;
                    out.entries[existing->second] = std::move(entry);
                } else {
                    out.skipped_files.push_back(p.filename().string());
                    out.errors.push_back(bench::StructuredError{
                        "storage",
                        "DUPLICATE_RUN_ID",
                        "Duplicate run_id ignored; existing report preserved",
                        p.string()});
                }
                continue;
            }

            SavedReportEntry entry{};
            entry.file_path = p.string();
            entry.file_name = p.filename().string();
            entry.report = std::move(rep);
            entry.sort_epoch_s = sort_epoch_s;
            entry.display_datetime = display_datetime;
            seen_run_ids.emplace(entry.report.run_id, out.entries.size());
            if (!is_legacy) {
                primary_run_ids.emplace(entry.report.run_id, true);
            }
            out.entries.push_back(std::move(entry));
        }

        std::string dir_prefix = dir;
        while (dir_prefix.size() > 1 && dir_prefix.back() == '/') {
            dir_prefix.pop_back();
        }
        dir_prefix += '/';
        HistoryIndex::instance().prune(dir_prefix, scanned_paths);
    };

    scan_dir(directory, /*is_legacy=*/false);

    if (!legacy_directory.empty() && legacy_directory != directory) {
        std::error_code legacy_ec;
        if (std::filesystem::exists(legacy_directory, legacy_ec) && !legacy_ec &&
            std::filesystem::is_directory(legacy_directory, legacy_ec) && !legacy_ec) {
            bool same_directory = false;
            std::error_code dir_ec;
            if (!directory.empty() && std::filesystem::exists(directory, dir_ec) && !dir_ec) {
#if defined(KAIBENCH_TARGET_NS2)
                auto ascii_iequals = [](std::string_view a, std::string_view b) noexcept {
                    if (a.size() != b.size()) {
                        return false;
                    }
                    for (std::size_t i = 0; i < a.size(); ++i) {
                        const auto ca = static_cast<unsigned char>(a[i]);
                        const auto cb = static_cast<unsigned char>(b[i]);
                        if (std::tolower(ca) != std::tolower(cb)) {
                            return false;
                        }
                    }
                    return true;
                };
                // Switch SD cards (sdmc:/) use case-insensitive FAT32/exFAT where libounce fs_dev
                // stat() may not provide POSIX inode identity for std::filesystem::equivalent().
                if (directory.rfind("sdmc:/", 0) == 0 &&
                    legacy_directory.rfind("sdmc:/", 0) == 0 &&
                    ascii_iequals(directory, legacy_directory)) {
                    same_directory = true;
                } else {
                    std::error_code eq_ec;
                    same_directory =
                        std::filesystem::equivalent(directory, legacy_directory, eq_ec);
                    if (eq_ec) {
                        same_directory = false;
                    }
                }
#else
                std::error_code eq_ec;
                same_directory =
                    std::filesystem::equivalent(directory, legacy_directory, eq_ec);
                if (eq_ec) {
                    same_directory = false;
                }
#endif
            }
            if (!same_directory) {
                scan_dir(legacy_directory, /*is_legacy=*/true);
            }
        }
    }

    std::sort(out.entries.begin(),
              out.entries.end(),
              [](const SavedReportEntry& a, const SavedReportEntry& b) {
                  if (a.sort_epoch_s != b.sort_epoch_s) {
                      return a.sort_epoch_s > b.sort_epoch_s;
                  }
                  if (a.display_datetime != b.display_datetime) {
                      return a.display_datetime > b.display_datetime;
                  }
                  if (a.report.run_id != b.report.run_id) {
                      return a.report.run_id > b.report.run_id;
                  }
                  return a.file_name < b.file_name;
              });

    return out;
}

ClearHistoryResult clear_app_owned_reports(const std::string& directory) {
    ClearHistoryResult out{};
    if (directory.empty()) {
        out.errors.push_back(bench::StructuredError{
            "storage", "INVALID_DIRECTORY", "Report directory path is empty", "clear_app_owned_reports"});
        return out;
    }

    std::error_code ec;
    if (!std::filesystem::exists(directory, ec)) {
        if (ec) {
            out.errors.push_back(bench::StructuredError{
                "storage", std::to_string(ec.value()), ec.message(), directory});
            return out;
        }
        out.ok = true;
        return out;
    }
    if (!std::filesystem::is_directory(directory, ec)) {
        out.errors.push_back(bench::StructuredError{
            "storage", "NOT_A_DIRECTORY", "Report path is not a directory", directory});
        return out;
    }

    std::vector<std::filesystem::path> targets;
    for (const auto& dir_ent : std::filesystem::directory_iterator(directory, ec)) {
        if (ec) {
            out.errors.push_back(bench::StructuredError{
                "storage", std::to_string(ec.value()), ec.message(), directory});
            return out;
        }
        std::error_code file_ec;
        if (!dir_ent.is_regular_file(file_ec)) {
            ++out.preserved_count;
            continue;
        }
        const std::filesystem::path p = dir_ent.path();
        if (p.extension() != ".json") {
            ++out.preserved_count;
            continue;
        }

        bench::BenchmarkReport rep{};
        std::string parse_err;
        if (!read_report_file(p.string(), rep, parse_err) || !is_valid_kaibench_report(rep)) {
            ++out.preserved_count;
            continue;
        }
        targets.push_back(p);
    }

    for (const auto& p : targets) {
        std::error_code rm_ec;
        if (std::filesystem::remove(p, rm_ec) && !rm_ec) {
            ++out.removed_count;
        } else {
            out.errors.push_back(bench::StructuredError{
                "storage",
                rm_ec ? std::to_string(rm_ec.value()) : "REMOVE_FAILED",
                rm_ec ? rm_ec.message() : "Failed to remove KaiBench report",
                p.string()});
        }
    }

    out.ok = out.errors.empty();
    return out;
}

}  // namespace kaibench::report
