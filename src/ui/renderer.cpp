#include "ui/renderer.hpp"
#include "bench/storage_workloads.hpp"
#include "bench/stress_workloads.hpp"
#include "i18n/strings.hpp"
#include "ui/font.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>

namespace kaibench::ui {

namespace {

constexpr std::size_t kMaxVisibleInfoRows = 8U;
constexpr std::size_t kMaxVisibleCpuRows = 6U;
constexpr std::size_t kMaxVisibleMemoryRows = 4U;
constexpr std::size_t kMaxVisibleHistoryRows = 6U;
constexpr std::size_t kMaxVisibleCompareRows = 7U;
constexpr std::int32_t kContentX = 175;
constexpr std::int32_t kContentW = 443;

using i18n::Str;
using i18n::tr;
using i18n::tr_fmt;

/// Localized counterpart of platform::format_probe_result; the platform one stays English
/// because it also feeds the JSON evidence list.
template <typename T>
std::string probe_text(const platform::ProbeValue<T>& probe) {
    if (probe.ok()) {
        return tr(Str::ProbeOk);
    }
    Str status = Str::ProbeUnavailable;
    switch (probe.status) {
        case platform::ProbeStatus::Unsupported:
            status = Str::ProbeUnsupported;
            break;
        case platform::ProbeStatus::Failed:
            status = Str::ProbeFailed;
            break;
        default:
            break;
    }
    std::string out = tr(status);
    if (probe.raw_result != 0U) {
        out += " (rc=" + platform::format_hex32(probe.raw_result) + ")";
    } else if (!probe.error_reason.empty()) {
        out += " (" + probe.error_reason + ")";
    }
    return out;
}

std::string skipped_memory_value(const bench::WorkloadResult& r) {
    const std::string required = platform::format_bytes_mib(r.required_bytes);
    return "SKIPPED_INSUFFICIENT_MEMORY (" +
           (r.available_bytes.has_value()
                ? tr_fmt(Str::SkipReqAvail, {required, platform::format_bytes_mib(*r.available_bytes)})
                : tr_fmt(Str::SkipReq, {required})) +
           ")";
}

std::string skipped_storage_value(const bench::WorkloadResult& r) {
    const std::string required = platform::format_bytes_mib(r.required_bytes);
    return "SKIPPED_INSUFFICIENT_STORAGE (" +
           (r.available_bytes.has_value()
                ? tr_fmt(Str::SkipReqAvail, {required, platform::format_bytes_mib(*r.available_bytes)})
                : tr_fmt(Str::SkipReq, {required})) +
           ")";
}


std::size_t count_suite_results(const bench::BenchmarkReport* report, const char* suite) {
    if (report == nullptr) {
        return 0U;
    }
    return static_cast<std::size_t>(std::count_if(report->results.begin(),
                                                  report->results.end(),
                                                  [&](const bench::WorkloadResult& row) {
                                                      return row.suite == suite;
                                                  }));
}

void append_last_run_row(std::vector<InfoRow>& rows,
                         const bench::BenchmarkReport& report,
                         Str label,
                         bool include_suite,
                         bool include_profile = true) {
    std::string value;
    if (include_suite) {
        value = report.suite + " \xC2\xB7 ";
    }
    if (include_profile) {
        value += std::string(bench::run_profile_id(report.profile)) + " / ";
    }
    value += std::string(bench::run_status_id(report.status)) + " (" + report.run_id + ")";
    rows.push_back(InfoRow{tr(label),
                           value,
                           report.status != bench::RunStatus::Completed,
                           report.status == bench::RunStatus::Completed});
}

enum class ResultErrorFormat {
    ReasonOnly,
    CodeAndReason,
};

enum class ResultSkipFormat {
    Detailed,
    ErrorReason,
};

void append_noncompleted_result_row(std::vector<InfoRow>& rows,
                                    const bench::WorkloadResult& result,
                                    ResultErrorFormat error_format,
                                    bool terse_cancelled = true,
                                    ResultSkipFormat skip_format = ResultSkipFormat::Detailed) {
    if (skip_format == ResultSkipFormat::Detailed &&
        result.status == bench::SubtestStatus::SkippedInsufficientMemory) {
        rows.push_back(InfoRow{result.display_name, skipped_memory_value(result), true, false});
        return;
    }
    if (skip_format == ResultSkipFormat::Detailed &&
        result.status == bench::SubtestStatus::SkippedInsufficientStorage) {
        rows.push_back(InfoRow{result.display_name, skipped_storage_value(result), true, false});
        return;
    }
    if (terse_cancelled && result.status == bench::SubtestStatus::Cancelled) {
        rows.push_back(InfoRow{result.display_name, "CANCELLED", true, false});
        return;
    }

    std::string value = std::string(bench::subtest_status_id(result.status));
    if (result.error.has_value()) {
        if (error_format == ResultErrorFormat::CodeAndReason && !result.error->code.empty()) {
            value += " (" + result.error->code + ")";
        }
        if (!result.error->reason.empty()) {
            value += ": " + result.error->reason;
        }
    }
    rows.push_back(InfoRow{result.display_name, value, true, false});
}

void clamp_content_scroll(AppState& state, std::size_t row_count, std::size_t max_visible_rows) {
    state.max_content_scroll = row_count > max_visible_rows ? (row_count - max_visible_rows) : 0U;
    state.content_scroll = std::min(state.content_scroll, state.max_content_scroll);
}

const char* profile_label(bench::RunProfile profile) {
    return tr(profile == bench::RunProfile::Quick ? Str::ProfileQuick : Str::ProfileStandard);
}

std::string saved_notice_prefix() {
    return tr_fmt(Str::NoticeSaved, {""});
}
std::string format_memory_pair(const platform::ProbeValue<std::uint64_t>& used,
                               const platform::ProbeValue<std::uint64_t>& total) {
    if (used.ok() && total.ok()) {
        return platform::format_bytes_mib(*used.value) + " / " +
               platform::format_bytes_mib(*total.value);
    }
    if (total.ok()) {
        return tr_fmt(Str::ValUsedPair, {probe_text(used), platform::format_bytes_mib(*total.value)});
    }
    return probe_text(total);
}

std::string format_vulkan_summary(const platform::SystemProbeSnapshot& snap) {
    if (!snap.vulkan_available) {
        return tr_fmt(Str::ValVkUnavailable, {std::to_string(snap.vk_init_result)});
    }
    std::string s = snap.vk_device_name.empty() ? "OunceVK active" : snap.vk_device_name;
    char ver[32];
    std::snprintf(ver,
                  sizeof(ver),
                  " (VK %u.%u.%u, %u dev)",
                  (snap.vk_api_version >> 22U) & 0x7FU,
                  (snap.vk_api_version >> 12U) & 0x3FFU,
                  snap.vk_api_version & 0xFFFU,
                  snap.vk_device_count);
    s += ver;
    return s;
}

using platform::format_double_2;

std::string format_double_1(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", v);
    return std::string(buf);
}

bool is_active_runner_state(bench::RunnerState st) noexcept {
    return st == bench::RunnerState::Preflight || st == bench::RunnerState::Warmup ||
           st == bench::RunnerState::Measure || st == bench::RunnerState::Validate ||
           st == bench::RunnerState::Persist;
}

OverviewMetric overview_metric(const bench::BenchmarkReport* report,
                               const char* test_id, const char* title, const char* workload) {
    OverviewMetric card{};
    card.title = title;
    card.detail = tr(Str::NotTested);
    if (!report) return card;
    for (const auto& result : report->results) {
        if (result.test_id != test_id) continue;
        if (result.status == bench::SubtestStatus::Completed &&
            result.metrics.median_value && std::isfinite(*result.metrics.median_value)) {
            card.value = format_double_2(*result.metrics.median_value);
            card.detail = result.metrics.unit + " \xC2\xB7 " + workload;
            if (result.suite == "cpu") card.detail += " \xC2\xB7 " + std::to_string(result.thread_count) + "T";
            card.measured = true;
        } else {
            card.detail = bench::subtest_status_id(result.status);
            if (result.status == bench::SubtestStatus::SkippedInsufficientMemory) card.detail = tr(Str::SkippedLowMem);
            if (result.status == bench::SubtestStatus::Completed) card.detail = tr(Str::InvalidMeasurement);
        }
        return card;
    }
    if (report->status == bench::RunStatus::Cancelled) card.detail = tr(Str::StateCancelled);
    return card;
}

constexpr std::int32_t kRuleX = 15;
constexpr std::int32_t kRuleW = 610;
constexpr std::int32_t kHeaderRuleY = 48;
constexpr std::int32_t kFooterRuleY = 323;
constexpr std::int32_t kSidebarW = 158;
constexpr std::int32_t kInfoRowStep = 24;

/// Top of a line box whose capitals are vertically centered on center_y.
constexpr std::int32_t text_top(std::int32_t center_y, std::int32_t size) noexcept {
    return center_y - (size * 44 + 50) / 100;
}

std::int32_t hairline_px(const Canvas& canvas) noexcept {
    return std::max<std::int32_t>(1, canvas.height_px() / 540);
}

void draw_hline(Canvas& canvas, std::int32_t x, std::int32_t y, std::int32_t w, Color color) noexcept {
    const std::int32_t px0 = canvas.scale_x(x);
    canvas.fill_rect_px(px0, canvas.scale_y(y), canvas.scale_x(x + w) - px0, hairline_px(canvas), color);
}

void draw_hairline_box(Canvas& canvas,
                       std::int32_t x,
                       std::int32_t y,
                       std::int32_t w,
                       std::int32_t h,
                       Color color) noexcept {
    const std::int32_t t = hairline_px(canvas);
    const std::int32_t px0 = canvas.scale_x(x);
    const std::int32_t py0 = canvas.scale_y(y);
    const std::int32_t px1 = canvas.scale_x(x + w);
    const std::int32_t py1 = canvas.scale_y(y + h);
    canvas.fill_rect_px(px0, py0, px1 - px0, t, color);
    canvas.fill_rect_px(px0, py1 - t, px1 - px0, t, color);
    canvas.fill_rect_px(px0, py0, t, py1 - py0, color);
    canvas.fill_rect_px(px1 - t, py0, t, py1 - py0, color);
}

/// Horizon focus cursor: dark fill framed by a cyan border that sits one unit outside the item.
void draw_focus_frame(Canvas& canvas, std::int32_t x, std::int32_t y, std::int32_t w, std::int32_t h) noexcept {
    using namespace palette;
    canvas.fill_logical_rect(x, y, w, h, kHighlightBg);
    canvas.draw_logical_border(x - 1, y - 1, w + 2, h + 2, kHighlight);
    canvas.draw_logical_border(x, y, w, h, kHighlight);
}

void draw_tile(Canvas& canvas, std::int32_t x, std::int32_t y, std::int32_t w, std::int32_t h) noexcept {
    canvas.fill_logical_rect(x, y, w, h, palette::kSidebar);
    draw_hairline_box(canvas, x, y, w, h, palette::kListRule);
}

void draw_button(Canvas& canvas,
                 std::int32_t x,
                 std::int32_t y,
                 std::int32_t w,
                 std::int32_t h,
                 std::string_view label,
                 bool focused,
                 Color text_color,
                 std::int32_t size = 11) {
    if (focused) {
        draw_focus_frame(canvas, x, y, w, h);
    } else {
        canvas.fill_logical_rect(x, y, w, h, palette::kButtonBg);
    }
    draw_text_centered(canvas, x + 4, text_top(y + h / 2, size), w - 8, label, size, text_color);
}

/// Bordered status row with a leading indicator dot, used for launch context and run banners.
void draw_status_row(Canvas& canvas, std::string_view text, Color dot, bool focused) {
    using namespace palette;
    constexpr std::int32_t kY = 112;
    constexpr std::int32_t kH = 34;
    if (focused) {
        draw_focus_frame(canvas, kContentX, kY, kContentW, kH);
    } else {
        draw_hline(canvas, kContentX, kY, kContentW, kListRule);
        draw_hline(canvas, kContentX, kY + kH - 1, kContentW, kListRule);
    }
    canvas.fill_logical_circle(188, 129, 4, dot);
    draw_text_clipped(canvas, 201, text_top(129, 11), kContentW - 36, text, 11, kTextPrimary);
}

void draw_page_title(Canvas& canvas, std::string_view title, std::string_view subtitle) {
    using namespace palette;
    draw_text_clipped(canvas, kContentX, 60, kContentW, title, 15, kTextPrimary);
    draw_text_clipped(canvas, kContentX, 86, kContentW, subtitle, 9, kTextSecondary);
}

void draw_key_glyph(Canvas& canvas, std::int32_t cx, std::int32_t cy, HintKey key) {
    using namespace palette;
    const std::int32_t pcx = canvas.scale_x(cx);
    const std::int32_t pcy = canvas.scale_y(cy);
    if (key == HintKey::Dpad) {
        const std::int32_t arm = canvas.scale_x(6);
        const std::int32_t half = std::max<std::int32_t>(2, canvas.scale_x(2));
        canvas.fill_rect_px(pcx - arm, pcy - half, 2 * arm, 2 * half, kGlyphBg);
        canvas.fill_rect_px(pcx - half, pcy - arm, 2 * half, 2 * arm, kGlyphBg);
        return;
    }
    canvas.fill_logical_circle(cx, cy, 6, kGlyphBg);
    if (key == HintKey::Plus) {
        const std::int32_t arm = canvas.scale_x(3);
        const std::int32_t half = std::max<std::int32_t>(1, canvas.height_px() / 360);
        canvas.fill_rect_px(pcx - arm, pcy - half, 2 * arm, 2 * half, kGlyphFg);
        canvas.fill_rect_px(pcx - half, pcy - arm, 2 * half, 2 * arm, kGlyphFg);
        return;
    }
    const char* letter = key == HintKey::A ? "A" : key == HintKey::B ? "B" : key == HintKey::X ? "X" : "Y";
    draw_text_centered(canvas, cx - 6, text_top(cy, 9), 12, letter, 9, kGlyphFg);
}

/// Draws the hints right-aligned and returns the x of the leftmost glyph.
std::int32_t draw_footer_hints(Canvas& canvas, const std::vector<FooterHint>& hints) {
    constexpr std::int32_t kCenterY = 341;
    std::int32_t right = 618;
    std::int32_t leftmost = right;
    for (auto it = hints.rbegin(); it != hints.rend(); ++it) {
        const std::int32_t label_w = measure_text_width(it->label, 10);
        const std::int32_t label_x = right - label_w;
        draw_text(canvas, label_x, text_top(kCenterY, 10), it->label, 10, palette::kTextPrimary);
        draw_key_glyph(canvas, label_x - 10, kCenterY, it->key);
        leftmost = label_x - 16;
        right = label_x - 30;
    }
    return leftmost;
}

void draw_header_icon(Canvas& canvas) {
    constexpr std::array<std::int32_t, 3> kBarHeights = {6, 10, 14};
    for (std::size_t i = 0; i < kBarHeights.size(); ++i) {
        const std::int32_t x = 23 + static_cast<std::int32_t>(i) * 5;
        canvas.fill_logical_rect(x, 31 - kBarHeights[i], 3, kBarHeights[i], palette::kTextPrimary);
    }
}

template <typename Snap>
concept HasDisplayScaling = requires(const Snap& s) {
    s.display_scaling.display_width_px;
    s.display_scaling.display_height_px;
    s.display_scaling.framebuffer_width_px;
    s.display_scaling.framebuffer_height_px;
    s.display_scaling.display_resolution_available;
    s.display_scaling.mode;
};

template <typename Prog>
concept HasPersistFailure = requires(const Prog& p) {
    p.persist_failed;
    p.persist_error_reason;
};

template <typename Snap>
std::string format_display_scaling_row(const Canvas& canvas,
                                       const Snap& snap,
                                       bool& out_is_ok,
                                       bool& out_is_warn) {
    out_is_ok = false;
    out_is_warn = false;
    if constexpr (HasDisplayScaling<Snap>) {
        const auto& ds = snap.display_scaling;
        if (ds.framebuffer_width_px > 0U && ds.framebuffer_height_px > 0U) {
            if (ds.display_resolution_available &&
                ds.framebuffer_width_px == 1280U && ds.framebuffer_height_px == 720U &&
                ds.display_width_px == 1920U && ds.display_height_px == 1080U) {
                out_is_warn = true;
                return "720p upscaled (1280x720 FB -> 1920x1080 Disp)";
            }
            if (ds.display_resolution_available &&
                ds.framebuffer_width_px == 1920U && ds.framebuffer_height_px == 1080U &&
                ds.display_width_px == 1920U && ds.display_height_px == 1080U) {
                out_is_ok = true;
                return "Native 1080p (3x) \xC2\xB7 1920x1080 FB / 1920x1080 Disp";
            }
            if (ds.display_resolution_available &&
                ds.framebuffer_width_px == 1280U && ds.framebuffer_height_px == 720U &&
                ds.display_width_px == 1280U && ds.display_height_px == 720U) {
                out_is_ok = true;
                return "Native 720p (2x) \xC2\xB7 1280x720 FB / 1280x720 Disp";
            }
        }
    }
    const auto kind = canvas.scaling_kind();
    if (kind == FramebufferScalingKind::Upscaled720pTo1080p) {
        out_is_warn = true;
    } else if (kind == FramebufferScalingKind::Native1080p ||
               (kind == FramebufferScalingKind::Native720p && canvas.display_width_px() > 0)) {
        out_is_ok = true;
    }
    return canvas.scaling_label();
}

template <typename Snap>
std::string overview_scaling_suffix(const Canvas& canvas,
                                    const Snap& snap) {
    if constexpr (HasDisplayScaling<Snap>) {
        const auto& ds = snap.display_scaling;
        if (ds.display_resolution_available) {
            if (ds.framebuffer_width_px == 1280U && ds.framebuffer_height_px == 720U &&
                ds.display_width_px == 1920U && ds.display_height_px == 1080U) {
                return " \xC2\xB7 720p upscaled";
            }
            if (ds.framebuffer_width_px == 1920U && ds.framebuffer_height_px == 1080U &&
                ds.display_width_px == 1920U && ds.display_height_px == 1080U) {
                return " \xC2\xB7 Native 1080p";
            }
            return {};
        }
    }
    const auto kind = canvas.scaling_kind();
    if (kind == FramebufferScalingKind::Upscaled720pTo1080p) {
        return " \xC2\xB7 720p upscaled";
    }
    if (kind == FramebufferScalingKind::Native1080p) {
        return " \xC2\xB7 Native 1080p";
    }
    return {};
}

void draw_shell(Canvas& canvas,
                const AppState& state,
                const platform::SystemProbeSnapshot& snap) {
    using namespace palette;

    canvas.clear(kBackground);
    canvas.fill_logical_rect(0, kHeaderRuleY, kSidebarW, kFooterRuleY - kHeaderRuleY, kSidebar);

    draw_header_icon(canvas);
    draw_text(canvas, 44, text_top(24, 14), "KaiBench", 14, kTextPrimary);
    const std::string header_right =
        std::string("v0.1 \xC2\xB7 ") +
        (snap.launch_context.kind == platform::LaunchContextKind::Ns1Compat ? tr(Str::HeaderCompat)
                                                                           : "Switch 2");
    draw_text_right(canvas, 618, text_top(24, 9), 200, header_right, 9, kTextFaint);
    draw_hline(canvas, kRuleX, kHeaderRuleY, kRuleW, kHeaderRule);

    for (std::size_t i = 0; i < kSidebarItemCount; ++i) {
        const auto page = static_cast<PageId>(i);
        const std::int32_t row_y = 60 + static_cast<std::int32_t>(i) * 28;
        const bool is_active = (state.active_page == page);
        const bool is_focused =
            (!state.benchmark_running && state.focus_zone == FocusZone::Sidebar &&
             state.focused_nav_index == i);
        if (is_focused) {
            draw_focus_frame(canvas, 12, row_y, 134, 27);
        }
        if (is_active) {
            canvas.fill_logical_rect(18, row_y + 6, 2, 15, kAccent);
        }
        draw_text_clipped(canvas, 28, text_top(row_y + 13, 11), 112, page_label(page), 11,
                          is_active ? kAccent : kTextPrimary);
    }

    draw_hline(canvas, kRuleX, kFooterRuleY, kRuleW, kHeaderRule);
    // The static note gives way to the controller hints when a translation runs long.
    const std::int32_t hints_left = draw_footer_hints(canvas, footer_hints(state));
    draw_text_clipped(canvas, 22, text_top(341, 9), hints_left - 22 - 12, tr(Str::FooterLocalOnly), 9,
                      kTextFaint);
}

Color row_value_color(const InfoRow& row) noexcept {
    using namespace palette;
    return row.is_warning ? kWarning : (row.is_ok ? kAccent : kTextSecondary);
}

void draw_info_row(Canvas& canvas, std::int32_t y, const InfoRow& row, std::int32_t label_w) {
    using namespace palette;
    const std::int32_t top = text_top(y + 12, 9);
    draw_text_clipped(canvas, kContentX + 8, top, label_w, row.label, 9, kTextPrimary);
    draw_text_right(canvas, kContentX + kContentW - 8, top, kContentW - label_w - 24, row.value, 9,
                    row_value_color(row));
}

void draw_info_rows(Canvas& canvas,
                    std::int32_t start_y,
                    const std::vector<InfoRow>& rows,
                    std::size_t scroll_offset,
                    std::size_t max_visible) {
    if (scroll_offset >= rows.size()) {
        return;
    }
    const std::size_t count = std::min(max_visible, rows.size() - scroll_offset);
    draw_hline(canvas, kContentX, start_y, kContentW, palette::kListRule);
    for (std::size_t i = 0; i < count; ++i) {
        const std::int32_t y = start_y + static_cast<std::int32_t>(i) * kInfoRowStep;
        draw_info_row(canvas, y, rows[scroll_offset + i], 150);
        draw_hline(canvas, kContentX, y + kInfoRowStep - 1, kContentW, palette::kListRule);
    }
}

void draw_progress_view(Canvas& canvas,
                        AppState& state,
                        const bench::RunnerProgress& prog) {
    using namespace palette;
    state.max_content_scroll = 0U;

    Str suite_name = Str::PageCpu;
    if (state.active_run_suite == "memory") {
        suite_name = Str::PageMemory;
    } else if (state.active_run_suite == "gpu") {
        suite_name = Str::PageGpu;
    } else if (state.active_run_suite == "storage") {
        suite_name = Str::PageStorage;
    } else if (state.active_run_suite == "storage_sweep") {
        suite_name = Str::SuiteStorageSweep;
    } else if (bench::is_stress_suite_id(state.active_run_suite)) {
        suite_name = Str::PageStressTest;
    } else if (state.active_run_suite == "host_profile") {
        suite_name = Str::PageHostProfile;
    } else if (state.active_run_suite == "full") {
        suite_name = Str::SuitePerformance;
    }
    draw_page_title(canvas,
                    tr_fmt(Str::RunningSuite, {tr(suite_name)}),
                    tr_fmt(Str::ProgressSubtitle, {profile_label(prog.profile)}));

    const Color indicator = prog.cancel_requested ? kWarning : kAccent;
    draw_status_row(canvas,
                    std::string(bench::runner_state_label(prog.state)) + ": " +
                        (prog.current_test_name.empty() ? prog.status_detail : prog.current_test_name),
                    indicator,
                    false);

    draw_tile(canvas, kContentX, 158, kContentW, 76);
    const std::uint32_t pct =
        (prog.total_steps > 0U)
            ? std::min<std::uint32_t>(100U, (prog.completed_steps * 100U) / prog.total_steps)
            : 0U;
    const std::string step_text =
        tr_fmt(Str::ProgressStep, {std::to_string(prog.completed_steps), std::to_string(prog.total_steps),
                                   std::to_string(pct), prog.status_detail});
    draw_text_clipped(canvas, kContentX + 12, 168, kContentW - 24, step_text, 10, kTextPrimary);

    constexpr std::int32_t kBarX = kContentX + 12;
    constexpr std::int32_t kBarW = kContentW - 24;
    constexpr std::int32_t kBarY = 194;
    constexpr std::int32_t kBarH = 6;
    canvas.fill_logical_rect(kBarX, kBarY, kBarW, kBarH, kListRule);
    const auto fill_w = static_cast<std::int32_t>((static_cast<std::int64_t>(kBarW) * pct) / 100);
    canvas.fill_logical_rect(kBarX, kBarY, fill_w, kBarH, indicator);

    draw_text_clipped(canvas,
                      kContentX + 12,
                      212,
                      kContentW - 24,
                      tr(prog.cancel_requested ? Str::ProgressCancelRequested : Str::ProgressBounded),
                      9,
                      kTextFaint);

    draw_button(canvas,
                kContentX,
                246,
                kContentW,
                39,
                tr(prog.cancel_requested ? Str::ProgressCancelling : Str::HintCancelBenchmark),
                true,
                prog.cancel_requested ? kWarning : kTextPrimary,
                12);
}

void draw_overview_page(Canvas& canvas,
                        AppState& state,
                        const platform::SystemProbeSnapshot& snap,
                        const bench::BenchmarkReport* cpu_report,
                        const bench::BenchmarkReport* gpu_report) {
    using namespace palette;
    state.max_content_scroll = 0U;

    const std::string mode_str =
        snap.operation_mode.ok()
            ? platform::operation_mode_label(*snap.operation_mode.value)
            : tr(Str::ModeUnavailable);
    const std::string host = snap.program_id.ok()
                                 ? platform::format_hex64(*snap.program_id.value)
                                 : tr(Str::HostUnknown);
    draw_page_title(canvas,
                    tr(Str::OverviewTitle),
                    tr_fmt(Str::OverviewHostLine, {host, mode_str}) +
                        overview_scaling_suffix(canvas, snap));

    const bool known_context = (snap.launch_context.kind != platform::LaunchContextKind::Unknown);
    draw_status_row(canvas,
                    platform::launch_context_label(snap.launch_context.kind),
                    known_context ? kAccent : kWarning,
                    state.focus_zone == FocusZone::Content &&
                        state.overview_focus == OverviewFocusItem::ContextStrip);

    const auto cards = build_overview_metrics(cpu_report, gpu_report);
    for (std::size_t i = 0; i < cards.size(); ++i) {
        const std::int32_t card_x = kContentX + static_cast<std::int32_t>(i) * 151;
        draw_tile(canvas, card_x, 158, 141, 76);
        draw_text_clipped(canvas, card_x + 12, 166, 118, cards[i].title, 9, kTextSecondary);
        if (cards[i].measured) {
            draw_text_clipped(canvas, card_x + 12, 186, 118, cards[i].value, 14, kAccent);
        } else {
            draw_text(canvas, card_x + 12, 180, cards[i].value, 22, kTextPrimary);
        }
        draw_text_clipped(canvas, card_x + 12, 213, 118, cards[i].detail, 8, kTextSecondary);
    }
    const auto source = [](const bench::BenchmarkReport* report) {
        return report ? std::string(bench::run_profile_id(report->profile)) + " / " +
                            bench::run_status_id(report->status)
                      : tr(Str::NotTestedForHostMode);
    };
    draw_text_clipped(canvas, kContentX, 235, kContentW,
                      tr_fmt(Str::OverviewSources, {source(cpu_report), source(gpu_report)}),
                      8, kTextSecondary);

    draw_button(canvas,
                kContentX,
                246,
                300,
                39,
                tr(Str::ButtonRunPerformance),
                state.focus_zone == FocusZone::Content &&
                    state.overview_focus == OverviewFocusItem::BenchmarkCta,
                kAccent,
                10);
    draw_button(canvas, 485, 246, 133, 39, tr(Str::ButtonCompareSaved),
                state.focus_zone == FocusZone::Content &&
                    state.overview_focus == OverviewFocusItem::Compare,
                kTextPrimary, 10);

    if (!state.cta_notice.empty() && state.cta_notice.rfind(saved_notice_prefix(), 0U) != 0U) {
        draw_text_clipped(canvas, kContentX, 296, kContentW, state.cta_notice, 9, kWarning);
    } else {
        draw_text_clipped(canvas, kContentX, 296, kContentW,
                          tr_fmt(Str::OverviewNext, {profile_label(state.overview_profile)}), 9,
                          kTextSecondary);
    }
}

void draw_suite_profile_buttons(Canvas& canvas, bool quick_focused, bool std_focused) {
    using namespace palette;
    draw_button(canvas, 175, 112, 216, 34, tr(Str::SuiteRunQuick), quick_focused,
                quick_focused ? kAccent : kTextPrimary);
    draw_button(canvas, 401, 112, 217, 34, tr(Str::SuiteRunStandard), std_focused,
                std_focused ? kAccent : kTextPrimary);
}

std::string format_short_ws_label(std::uint64_t bytes) {
    char buf[16];
    if (bytes >= 1024ULL * 1024ULL) {
        std::snprintf(buf, sizeof(buf), "%lluM",
                      static_cast<unsigned long long>(bytes / (1024ULL * 1024ULL)));
    } else if (bytes >= 1024ULL) {
        std::snprintf(buf, sizeof(buf), "%lluK",
                      static_cast<unsigned long long>(bytes / 1024ULL));
    } else {
        std::snprintf(buf, sizeof(buf), "%lluB", static_cast<unsigned long long>(bytes));
    }
    return std::string(buf);
}

void draw_memory_latency_chart(Canvas& canvas, const bench::BenchmarkReport* latest_report) {
    using namespace palette;

    constexpr std::int32_t kChartX = kContentX;
    constexpr std::int32_t kChartY = 152;
    constexpr std::int32_t kChartW = kContentW;
    constexpr std::int32_t kChartH = 64;
    constexpr std::int32_t kBaselineY = 200;
    constexpr std::int32_t kMaxBarH = 24;

    draw_tile(canvas, kChartX, kChartY, kChartW, kChartH);
    draw_text(canvas, kChartX + 10, kChartY + 5, tr(Str::ChartTitle), 8, kTextSecondary);

    std::vector<const bench::WorkloadResult*> pts;
    if (latest_report != nullptr) {
        for (const auto& r : latest_report->results) {
            if (r.suite == "memory" && r.memory_meta.has_value() &&
                r.memory_meta->access_pattern == "dependent_random_chase") {
                pts.push_back(&r);
            }
        }
    }

    if (pts.empty()) {
        draw_text_centered(canvas,
                           kChartX + 10,
                           kChartY + 30,
                           kChartW - 20,
                           tr(Str::ChartNotTested),
                           9,
                           kTextFaint);
        return;
    }

    if (!latest_report->inferences.empty()) {
        draw_text_right(canvas, kChartX + kChartW - 10, kChartY + 5, kChartW - 150,
                        latest_report->inferences[0].summary, 8, kAccent);
    }

    double max_lat = 1.0;
    for (const auto* r : pts) {
        if (r->status == bench::SubtestStatus::Completed && r->metrics.median_value.has_value()) {
            max_lat = std::max(max_lat, *r->metrics.median_value);
        }
    }
    const double denom = std::log1p(max_lat);

    draw_hline(canvas, kChartX + 10, kBaselineY, kChartW - 20, kListRule);

    const std::int32_t plot_x0 = kChartX + 12;
    const std::int32_t plot_w = kChartW - 24;
    const std::int32_t n = static_cast<std::int32_t>(pts.size());
    const std::int32_t slot_w = std::max<std::int32_t>(1, plot_w / n);
    const std::int32_t bar_w = std::clamp(slot_w - 6, 6, 30);

    for (std::int32_t i = 0; i < n; ++i) {
        const auto* r = pts[static_cast<std::size_t>(i)];
        const std::int32_t slot_x = plot_x0 + i * slot_w;
        const std::int32_t bar_x = slot_x + (slot_w - bar_w) / 2;
        const std::string ws_lbl = format_short_ws_label(r->memory_meta->working_set_bytes);
        draw_text_centered(canvas, slot_x, kBaselineY + 3, slot_w, ws_lbl, 7, kTextFaint);

        if (r->status == bench::SubtestStatus::Completed && r->metrics.median_value.has_value()) {
            const double v = std::max(0.0, *r->metrics.median_value);
            const double ratio = (denom > 0.0) ? (std::log1p(v) / denom) : 0.0;
            const std::int32_t bar_h =
                std::clamp(static_cast<std::int32_t>(std::lround(ratio * kMaxBarH)), 3, kMaxBarH);
            canvas.fill_logical_rect(bar_x, kBaselineY - bar_h, bar_w, bar_h, kAccent);
            if (slot_w >= 26) {
                char val_buf[16];
                if (v >= 10.0) {
                    std::snprintf(val_buf, sizeof(val_buf), "%.0f", v);
                } else {
                    std::snprintf(val_buf, sizeof(val_buf), "%.1f", v);
                }
                draw_text_centered(canvas, slot_x, kBaselineY - bar_h - 9, slot_w, val_buf, 7, kTextPrimary);
            }
        } else if (r->status == bench::SubtestStatus::SkippedInsufficientMemory) {
            canvas.fill_logical_rect(bar_x, kBaselineY - 5, bar_w, 5, kWarning);
            if (slot_w >= 26) {
                draw_text_centered(canvas, slot_x, kBaselineY - 14, slot_w, tr(Str::ChartSkip), 7, kWarning);
            }
        } else {
            canvas.fill_logical_rect(bar_x, kBaselineY - 3, bar_w, 3, kTextFaint);
        }
    }
}

void draw_cpu_page(Canvas& canvas,
                   AppState& state,
                   const platform::SystemProbeSnapshot& snap,
                   const bench::BenchmarkReport* latest_report) {
    const std::vector<InfoRow> rows = build_cpu_result_rows(snap, latest_report);
    clamp_content_scroll(state, rows.size(), kMaxVisibleCpuRows);

    draw_page_title(canvas, tr(Str::CpuTitle), tr(Str::CpuSubtitle));
    draw_suite_profile_buttons(
        canvas,
        state.focus_zone == FocusZone::Content && state.cpu_focus == CpuFocusItem::RunQuick,
        state.focus_zone == FocusZone::Content && state.cpu_focus == CpuFocusItem::RunStandard);
    draw_info_rows(canvas, 158, rows, state.content_scroll, kMaxVisibleCpuRows);
}

void draw_memory_page(Canvas& canvas,
                      AppState& state,
                      const platform::SystemProbeSnapshot& snap,
                      const bench::BenchmarkReport* latest_report) {
    const std::vector<InfoRow> rows = build_memory_result_rows(snap, latest_report);
    clamp_content_scroll(state, rows.size(), kMaxVisibleMemoryRows);

    draw_page_title(canvas, tr(Str::MemoryTitle), tr(Str::MemorySubtitle));
    draw_suite_profile_buttons(
        canvas,
        state.focus_zone == FocusZone::Content && state.memory_focus == MemoryFocusItem::RunQuick,
        state.focus_zone == FocusZone::Content && state.memory_focus == MemoryFocusItem::RunStandard);
    draw_memory_latency_chart(canvas, latest_report);
    draw_info_rows(canvas, 222, rows, state.content_scroll, kMaxVisibleMemoryRows);
}

void draw_gpu_page(Canvas& canvas,
                   AppState& state,
                   const platform::SystemProbeSnapshot& snap,
                   const bench::BenchmarkReport* latest_report) {
    const std::vector<InfoRow> rows = build_gpu_result_rows(snap, latest_report);
    clamp_content_scroll(state, rows.size(), kMaxVisibleCpuRows);

    std::string timing_badge = "[unavailable]";
    if (snap.vulkan_available) {
        if (snap.gpu_capabilities.has_value()) {
            timing_badge = "[" + snap.gpu_capabilities->recommended_timing_method + "]";
        } else {
            timing_badge = "[wall_clock_fence]";
        }
    }
    draw_page_title(canvas, tr(Str::GpuTitle), tr_fmt(Str::GpuSubtitle, {timing_badge}));
    draw_suite_profile_buttons(
        canvas,
        state.focus_zone == FocusZone::Content && state.gpu_focus == GpuFocusItem::RunQuick,
        state.focus_zone == FocusZone::Content && state.gpu_focus == GpuFocusItem::RunStandard);
    draw_info_rows(canvas, 158, rows, state.content_scroll, kMaxVisibleCpuRows);
}

void draw_storage_page(Canvas& canvas,
                       AppState& state,
                       const platform::SystemProbeSnapshot& snap,
                       const bench::BenchmarkReport* latest_report) {
    using namespace palette;
    const std::vector<InfoRow> rows = build_storage_result_rows(snap, latest_report);
    clamp_content_scroll(state, rows.size(), kMaxVisibleCpuRows);

    draw_page_title(canvas, tr(Str::PageStorage), tr(Str::StorageSubtitle));
    const bool q_foc = state.focus_zone == FocusZone::Content &&
                       state.storage_focus == StorageFocusItem::RunQuick;
    const bool s_foc = state.focus_zone == FocusZone::Content &&
                       state.storage_focus == StorageFocusItem::RunStandard;
    const bool w_foc = state.focus_zone == FocusZone::Content &&
                       state.storage_focus == StorageFocusItem::RunSweep;
    draw_button(canvas, 175, 112, 141, 34, tr(Str::StorageBtnQuick), q_foc,
                q_foc ? kAccent : kTextPrimary, 10);
    draw_button(canvas, 326, 112, 141, 34, tr(Str::StorageBtnStandard), s_foc,
                s_foc ? kAccent : kTextPrimary, 10);
    draw_button(canvas, 477, 112, 141, 34, tr(Str::SuiteStorageSweep), w_foc,
                w_foc ? kAccent : kTextPrimary, 10);
    draw_info_rows(canvas, 158, rows, state.content_scroll, kMaxVisibleCpuRows);
}

void draw_system_info_page(Canvas& canvas,
                           AppState& state,
                           const platform::SystemProbeSnapshot& snap) {
    std::vector<InfoRow> rows = build_system_info_rows(snap);
    bool disp_ok = false;
    bool disp_warn = false;
    const std::string disp_str = format_display_scaling_row(canvas, snap, disp_ok, disp_warn);
    const std::size_t insert_pos = std::min<std::size_t>(3U, rows.size());
    rows.insert(rows.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                InfoRow{tr(Str::RowDisplayScaling), disp_str, disp_warn, disp_ok});
    clamp_content_scroll(state, rows.size(), kMaxVisibleInfoRows);

    const std::size_t first_row = rows.empty() ? 0U : (state.content_scroll + 1U);
    const std::size_t last_row = std::min(rows.size(), state.content_scroll + kMaxVisibleInfoRows);
    draw_page_title(canvas, tr(Str::PageSystemInfo),
                    tr_fmt(Str::SystemInfoSubtitle, {std::to_string(first_row), std::to_string(last_row),
                                                     std::to_string(rows.size())}));
    draw_info_rows(canvas, 110, rows, state.content_scroll, kMaxVisibleInfoRows);
}

void draw_stress_page(Canvas& canvas,
                      AppState& state,
                      const platform::SystemProbeSnapshot& snap,
                      const bench::BenchmarkReport* latest_report) {
    using namespace palette;
    const bool sensor_ok = bench::is_thermal_sensor_valid(snap);
    state.thermal_sensor_available = sensor_ok;

    const std::vector<InfoRow> rows = build_stress_result_rows(snap, latest_report);
    clamp_content_scroll(state, rows.size(), kMaxVisibleCpuRows);

    const std::string sub = state.cta_notice.empty() ? std::string(tr(Str::StressSubtitle))
                                                     : state.cta_notice;
    draw_page_title(canvas, tr(Str::PageStressTest), sub);

    const bool p_foc = state.focus_zone == FocusZone::Content &&
                       state.stress_focus == StressFocusItem::Preset;
    const bool c_foc = state.focus_zone == FocusZone::Content &&
                       state.stress_focus == StressFocusItem::RunCpu;
    const bool g_foc = state.focus_zone == FocusZone::Content &&
                       state.stress_focus == StressFocusItem::RunGpu;

    const std::uint32_t preset_mins = bench::stress_preset_seconds(state.stress_preset) / 60U;
    draw_button(canvas,
                175,
                112,
                141,
                34,
                tr_fmt(Str::StressBtnPreset, {std::to_string(preset_mins)}),
                p_foc,
                p_foc ? kAccent : kTextPrimary,
                10);
    draw_button(canvas,
                326,
                112,
                141,
                34,
                tr(Str::StressBtnCpu),
                c_foc,
                c_foc ? kAccent : kTextPrimary,
                10);
    draw_button(canvas,
                477,
                112,
                141,
                34,
                tr(Str::StressBtnGpuGated),
                g_foc,
                kWarning,
                10);
    draw_info_rows(canvas, 158, rows, state.content_scroll, kMaxVisibleCpuRows);
}

const char* probe_status_id(platform::ProbeStatus status) noexcept {
    switch (status) {
        case platform::ProbeStatus::Ok:
            return "OK";
        case platform::ProbeStatus::Unsupported:
            return "UNSUPPORTED";
        case platform::ProbeStatus::Failed:
            return "FAILED";
        case platform::ProbeStatus::Unavailable:
            return "UNAVAILABLE";
    }
    return "UNAVAILABLE";
}

std::string host_u64_text(const platform::ProbeValue<std::uint64_t>& probe) {
    if (probe.ok()) {
        return platform::format_bytes_mib(*probe.value);
    }
    return probe_text(probe);
}

bool host_status_neutral(std::string_view status) noexcept {
    return status == "not_tested" || status == "unknown" || status == "unsupported";
}

void push_host_section(std::vector<InfoRow>& rows, Str title) {
    rows.push_back(InfoRow{tr(title), "", false, false});
}

void push_host_status(std::vector<InfoRow>& rows, std::string label, const std::string& status,
                      const std::string& detail = {}) {
    const bool ok = status == "ok";
    const std::string shown = (ok && !detail.empty()) ? detail : status;
    rows.push_back(InfoRow{std::move(label), shown, !ok && !host_status_neutral(status), ok});
}

void push_host_u64(std::vector<InfoRow>& rows, std::string label,
                   const platform::ProbeValue<std::uint64_t>& probe) {
    rows.push_back(InfoRow{std::move(label), host_u64_text(probe), !probe.ok(), probe.ok()});
}

void push_host_u32(std::vector<InfoRow>& rows, std::string label,
                   const platform::ProbeValue<std::uint32_t>& probe) {
    const std::string value =
        probe.ok() ? std::to_string(*probe.value) : probe_text(probe);
    rows.push_back(InfoRow{std::move(label), value, !probe.ok(), probe.ok()});
}

void push_host_i32(std::vector<InfoRow>& rows, std::string label,
                   const platform::ProbeValue<std::int32_t>& probe) {
    const std::string value =
        probe.ok() ? std::to_string(*probe.value) : probe_text(probe);
    rows.push_back(InfoRow{std::move(label), value, !probe.ok(), probe.ok()});
}

void push_host_mask(std::vector<InfoRow>& rows, std::string label,
                    const platform::ProbeValue<std::uint64_t>& probe) {
    const std::string value =
        probe.ok() ? platform::format_hex64(*probe.value) : probe_text(probe);
    rows.push_back(InfoRow{std::move(label), value, !probe.ok(), probe.ok()});
}

std::string host_limit_side(const platform::ProbeValue<std::uint64_t>& probe) {
    if (probe.ok()) {
        return std::to_string(*probe.value);
    }
    return probe_status_id(probe.status);
}

void push_host_limit(std::vector<InfoRow>& rows, Str label, const platform::HostKernelLimit& limit) {
    const bool ok = limit.current.ok() && limit.limit.ok();
    rows.push_back(InfoRow{tr(label),
                           host_limit_side(limit.current) + " / " + host_limit_side(limit.limit),
                           !ok, ok});
}

std::string host_region_label(Str region, Str part) {
    return std::string(tr(region)) + " · " + std::string(tr(part));
}

void push_host_bytes_or_status(std::vector<InfoRow>& rows, std::string label,
                               platform::ProbeStatus status, bool complete,
                               const std::optional<std::uint64_t>& value) {
    if (status == platform::ProbeStatus::Ok && complete && value.has_value()) {
        rows.push_back(InfoRow{std::move(label), platform::format_bytes_mib(*value), false, true});
        return;
    }
    rows.push_back(InfoRow{std::move(label), probe_status_id(status),
                           status != platform::ProbeStatus::Ok, false});
}

void push_host_region(std::vector<InfoRow>& rows, Str name, const platform::HostVirtualRegion& region) {
    const bool ready = region.status == platform::ProbeStatus::Ok && region.probe_complete;
    if (!ready) {
        rows.push_back(InfoRow{tr(name), probe_status_id(region.status),
                               region.status != platform::ProbeStatus::Ok, false});
        return;
    }
    push_host_bytes_or_status(rows, host_region_label(name, Str::HostRowSize), region.status, true,
                              region.size);
    push_host_bytes_or_status(rows, host_region_label(name, Str::HostRowMapped), region.status, true,
                              region.mapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(name, Str::HostRowUnmappedTotal), region.status,
                              true, region.unmapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(name, Str::HostRowUnmapped), region.status, true,
                              region.largest_contiguous_unmapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(name, Str::HostRowAligned), region.status, true,
                              region.aligned_free_span_bytes);
}

void push_host_space(std::vector<InfoRow>& rows, const platform::HostAddressSpace& space) {
    const bool ready = space.status == platform::ProbeStatus::Ok && space.probe_complete;
    if (!ready) {
        rows.push_back(InfoRow{tr(Str::HostRegionProcess), probe_status_id(space.status),
                               space.status != platform::ProbeStatus::Ok, false});
        return;
    }
    push_host_bytes_or_status(rows, host_region_label(Str::HostRegionProcess, Str::HostRowSize),
                              space.status, true, space.total_bytes);
    push_host_bytes_or_status(rows, host_region_label(Str::HostRegionProcess, Str::HostRowMapped),
                              space.status, true, space.mapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(Str::HostRegionProcess, Str::HostRowUnmappedTotal),
                              space.status, true, space.unmapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(Str::HostRegionProcess, Str::HostRowUnmapped),
                              space.status, true, space.largest_contiguous_unmapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(Str::HostRegionProcess, Str::HostRowAligned),
                              space.status, true, space.aligned_free_span_bytes);
}

void push_host_startup(std::vector<InfoRow>& rows, const platform::HostSnapshot& snap) {
    const auto label = [](Str row) {
        return std::string(tr(Str::HostCatStartup)) + " · " + std::string(tr(row));
    };
    push_host_u64(rows, label(Str::HostRowPhysical), snap.physical_memory_bytes);
    push_host_u64(rows, label(Str::HostRowUsed), snap.physical_memory_used_bytes);
    push_host_u64(rows, label(Str::HostRowRemaining), snap.physical_memory_remaining_bytes);
    push_host_u32(rows, label(Str::HostRowThreads), snap.available_thread_count);
    if (snap.address_space.status == platform::ProbeStatus::Ok && snap.address_space.probe_complete &&
        snap.address_space.largest_contiguous_unmapped_bytes.has_value()) {
        rows.push_back(InfoRow{label(Str::HostRowUnmapped),
                               platform::format_bytes_mib(*snap.address_space.largest_contiguous_unmapped_bytes),
                               false, true});
    } else {
        rows.push_back(InfoRow{label(Str::HostRowUnmapped), probe_status_id(snap.address_space.status),
                               snap.address_space.status != platform::ProbeStatus::Ok, false});
    }
}

std::string host_allocation_alignment_text(std::uint64_t bytes) {
    if (bytes == platform::kHostAllocationLargeAlignment) {
        return "2 MiB";
    }
    return std::to_string(bytes / 1024U) + " KiB";
}

std::vector<InfoRow> host_profile_detail_rows(const platform::HostProfile* profile) {
    std::vector<InfoRow> rows;
    if (profile == nullptr) {
        rows.push_back(InfoRow{tr(Str::RowStatus), tr(Str::HostEmpty), false, false});
        return rows;
    }

    push_host_section(rows, Str::HostCatIdentity);
    push_host_status(rows, tr(Str::HostRowTitle), profile->title_identity_status, profile->title_name);
    rows.push_back(InfoRow{tr(Str::HostRowProgram),
                           profile->program_id.value_or(std::string(tr(Str::ValUnknown))),
                           !profile->program_id.has_value(), profile->program_id.has_value()});
    push_host_status(rows, tr(Str::HostRowAppVersion), profile->application_version_status,
                     profile->application_version);
    push_host_status(rows, tr(Str::HostRowLaunch), profile->launch_context_status, profile->launch_context);
    push_host_status(rows, tr(Str::HostRowHos), profile->hos_version_status, profile->hos_version);
    push_host_status(rows, tr(Str::HostRowHen), profile->hen_identity_status, profile->hen_identity);
    push_host_status(rows, tr(Str::HostRowLoader), profile->loader_identity_status, profile->loader_identity);
    push_host_status(rows, tr(Str::HostRowBuild), profile->kaibench_build_status,
                     profile->kaibench_build_version);
    rows.push_back(InfoRow{tr(Str::HostRowGeneration), profile->console_generation, false, false});
    rows.push_back(InfoRow{tr(Str::HostRowDevice), profile->is_real_hardware ? "true" : "false", false,
                           false});
    push_host_status(rows, tr(Str::HostRowDonor), profile->donor_modules_status);
    push_host_status(rows, tr(Str::HostRowBootstrap), profile->bootstrap_entrypoint_status);

    const platform::HostSnapshot& post = profile->post_init;
    push_host_section(rows, Str::HostCatCpu);
    push_host_u32(rows, tr(Str::HostRowCoreCount), post.core_count);
    push_host_mask(rows, tr(Str::HostRowCoreMask), post.core_mask);
    push_host_i32(rows, tr(Str::HostRowPreferred), post.preferred_core);
    push_host_mask(rows, tr(Str::HostRowAffinity), post.affinity_mask);
    push_host_mask(rows, tr(Str::HostRowPriority), post.priority_mask);
    push_host_u32(rows, tr(Str::HostRowThreads), post.available_thread_count);

    push_host_section(rows, Str::HostCatPhysical);
    push_host_u64(rows, tr(Str::HostRowPhysical), post.physical_memory_bytes);
    push_host_u64(rows, tr(Str::HostRowUsed), post.physical_memory_used_bytes);
    push_host_u64(rows, tr(Str::HostRowRemaining), post.physical_memory_remaining_bytes);
    push_host_u64(rows, tr(Str::HostRowNonSystem), post.non_system_memory_bytes);
    push_host_u64(rows, tr(Str::HostRowNonSystemUsed), post.non_system_memory_used_bytes);
    push_host_u64(rows, tr(Str::HostRowHeapOverride), post.heap_override_bytes);
    push_host_u64(rows, tr(Str::HostRowAllocatorTotal), post.allocator_total_bytes);
    push_host_u64(rows, tr(Str::HostRowAllocator), post.allocator_free_bytes);
    push_host_u64(rows, tr(Str::HostRowFootprint), profile->kaibench_footprint_bytes);

    push_host_section(rows, Str::HostCatVirtual);
    push_host_space(rows, post.address_space);
    push_host_region(rows, Str::HostRegionStack, post.stack);
    push_host_region(rows, Str::HostRegionAlias, post.alias);
    push_host_region(rows, Str::HostRegionHeap, post.heap);
    push_host_region(rows, Str::HostRegionAslr, post.aslr);

    push_host_section(rows, Str::HostCatKernel);
    push_host_u64(rows, tr(Str::HostRowKernelLimit), post.kernel_resource_limit);
    push_host_u64(rows, tr(Str::HostRowKernelUsed), post.kernel_resource_used);
    push_host_limit(rows, Str::HostRowThreadLimit, post.thread_limit);
    push_host_limit(rows, Str::HostRowEventLimit, post.event_limit);
    push_host_limit(rows, Str::HostRowTransferLimit, post.transfer_memory_limit);
    push_host_limit(rows, Str::HostRowSessionLimit, post.session_limit);
    push_host_limit(rows, Str::HostRowMemoryLimit, post.memory_limit);

    push_host_section(rows, Str::HostCatGraphics);
    push_host_status(rows, tr(Str::HostRowVulkan), profile->graphics.vulkan_status,
                     profile->graphics.device_name);
    const auto graphics_size = [&](Str label, const std::string& status, std::optional<std::uint64_t> bytes) {
        push_host_status(rows, tr(label), bytes ? status : (status == "ok" ? "unavailable" : status),
                         bytes ? platform::format_bytes_mib(*bytes) : std::string{});
    };
    graphics_size(Str::HostCmpGpuCapacity, profile->graphics.vulkan_status, profile->graphics.device_local_bytes);
    graphics_size(Str::HostCmpGpuBudget, profile->graphics.memory_budget_status,
                  profile->graphics.device_local_budget_bytes);
    push_host_status(rows, tr(Str::HostRowEgl), profile->graphics.egl_gles_status);
    push_host_status(rows, tr(Str::HostRowJit), profile->graphics.jit_status);
    push_host_status(rows, tr(Str::HostRowVideo), profile->graphics.video_decoder_status);

    push_host_section(rows, Str::HostCatAllocation);
    const std::string alloc =
        profile->allocation_capability.has_value()
            ? platform::allocation_capability_status_id(profile->allocation_capability->status)
            : "not_tested";
    push_host_status(rows, tr(Str::HostRowAllocation), alloc);
    if (const auto& cap = profile->allocation_capability; cap && cap->tested) {
        const auto add_size = [&](Str label, std::optional<std::uint64_t> bytes, bool warn = false) {
            if (bytes) {
                rows.push_back(InfoRow{tr(label), platform::format_bytes_mib(*bytes), warn, false});
            }
        };
        const bool integrity_failed = cap->status == platform::AllocationCapabilityStatus::IntegrityFailed;
        const auto verified = cap->largest_verified_bytes ? cap->largest_verified_bytes
            : (cap->status == platform::AllocationCapabilityStatus::Ok ? cap->mapped_bytes : std::nullopt);
        add_size(Str::HostRowLargestTested, verified, integrity_failed);
        add_size(Str::HostRowAllocationReserved, cap->largest_reserved_bytes);
        const Str attempt = cap->stop_reason == "allocation_failed" ? Str::HostRowAllocationFailed
                           : integrity_failed                      ? Str::HostRowAllocationIntegrity
                                                                   : Str::HostRowAllocationAttempt;
        add_size(attempt, cap->last_attempted_bytes, attempt != Str::HostRowAllocationAttempt);
        add_size(Str::HostRowAllocationCeiling, cap->requested_bytes);
        add_size(Str::HostRowPreflightCeiling, cap->preflight_ceiling_bytes);
        add_size(Str::HostCmpReserve, cap->safety_reserve_bytes);
        add_size(Str::HostCmpPoolReserve, cap->alignment_pool_safety_reserve_bytes);
        push_host_status(rows, tr(Str::HostCmpStop), "ok", cap->stop_reason);
        if (cap->alignment_bytes != 0U) {
            rows.push_back(InfoRow{tr(Str::HostRowAlignment),
                                   host_allocation_alignment_text(cap->alignment_bytes), false, false});
        }
    }

    push_host_section(rows, Str::HostCatStartup);
    push_host_startup(rows, profile->startup);

    push_host_section(rows, Str::HostCatLater);
    if (profile->later_snapshots.empty()) {
        push_host_status(rows, tr(Str::HostCatLater), "not_tested");
    } else {
        for (std::size_t i = 0; i < profile->later_snapshots.size(); ++i) {
            push_host_u64(rows, std::to_string(i + 1U),
                          profile->later_snapshots[i].physical_memory_used_bytes);
        }
    }
    return rows;
}

void draw_host_profile_page(Canvas& canvas,
                            AppState& state,
                            const bench::BenchmarkReport* report) {
    using namespace palette;
    const platform::HostProfile* profile =
        (report != nullptr && report->host_profile.has_value()) ? &*report->host_profile : nullptr;
    const std::vector<InfoRow> rows = host_profile_detail_rows(profile);
    clamp_content_scroll(state, rows.size(), kMaxVisibleCpuRows);

    const std::string sub = state.cta_notice.empty() ? std::string(tr(Str::HostProfileSubtitle))
                                                     : state.cta_notice;
    draw_page_title(canvas, tr(Str::PageHostProfile), sub);
    const bool scan_focus = state.focus_zone == FocusZone::Content &&
                            state.host_profile_focus == HostProfileFocusItem::Scan;
    const bool map_focus = state.focus_zone == FocusZone::Content &&
                           state.host_profile_focus == HostProfileFocusItem::AllocationTest;
    draw_button(canvas, 175, 112, 216, 34, tr(Str::HostBtnScan), scan_focus,
                scan_focus ? kAccent : kTextPrimary);
    draw_button(canvas, 401, 112, 217, 34, tr(Str::HostBtnAllocation), map_focus,
                map_focus ? kAccent : kTextPrimary);
    draw_info_rows(canvas, 158, rows, state.content_scroll, kMaxVisibleCpuRows);
}

const report::SavedReportEntry* find_saved_entry(
    const std::vector<report::SavedReportEntry>& entries,
    const std::string& run_id) {
    if (run_id.empty()) {
        return nullptr;
    }
    for (const auto& e : entries) {
        if (e.report.run_id == run_id) {
            return &e;
        }
    }
    return nullptr;
}

void draw_history_page(Canvas& canvas,
                       AppState& state,
                       const std::vector<report::SavedReportEntry>* history_entries) {
    using namespace palette;

    std::vector<report::SavedReportEntry> empty_entries;
    const auto& entries = (history_entries != nullptr) ? *history_entries : empty_entries;

    if (state.history_view_mode == HistoryViewMode::Compare) {
        const auto* ent_a = find_saved_entry(entries, state.selected_run_a_id);
        const auto* ent_b = find_saved_entry(entries, state.selected_run_b_id);
        if (ent_a != nullptr && ent_b != nullptr) {
            const report::ReportComparison cmp =
                report::compare_reports(ent_a->report, ent_b->report);
            const std::vector<InfoRow> rows = build_comparison_rows(cmp);
            state.max_content_scroll =
                rows.size() > kMaxVisibleCompareRows ? (rows.size() - kMaxVisibleCompareRows) : 0U;
            state.content_scroll = std::min(state.content_scroll, state.max_content_scroll);

            draw_page_title(canvas, tr(Str::CompareTitle),
                            "A " + ent_a->display_datetime + " / B " + ent_b->display_datetime);
            draw_button(canvas, 528, 62, 90, 22, tr(Str::HintBack), false, kTextPrimary, 9);

            const bool warn_dot =
                cmp.context.has_partial_or_cancelled_run ||
                cmp.context.experiment_class == report::ComparisonExperimentClass::UncontrolledDifferences ||
                cmp.context.experiment_class ==
                    report::ComparisonExperimentClass::CrossContextWithUncontrolledDiffs;
            const auto host_id = [](const bench::BenchmarkReport& report) {
                return report.probes.program_id.ok()
                           ? platform::format_hex64(*report.probes.program_id.value) : tr(Str::ValUnknown);
            };
            draw_status_row(canvas, "A " + host_id(ent_a->report) + " / B " + host_id(ent_b->report),
                            warn_dot ? kWarning : kAccent, false);
            const std::size_t count = std::min(kMaxVisibleCompareRows, rows.size() - state.content_scroll);
            for (std::size_t i = 0; i < count; ++i) {
                const auto& row = rows[state.content_scroll + i];
                const auto y = 154 + static_cast<std::int32_t>(i) * kInfoRowStep;
                draw_hline(canvas, kContentX, y, kContentW, kListRule);
                draw_text_clipped(canvas, kContentX + 8, y + 2, kContentW - 16, row.label, 9, kTextPrimary);
                draw_text_clipped(canvas, kContentX + 8, y + 14, kContentW - 16, row.value, 8,
                                  row.is_warning ? kWarning : kTextSecondary);
            }
            return;
        }
    }

    const std::vector<InfoRow> rows =
        build_history_list_rows(entries, state.selected_run_a_id, state.selected_run_b_id);
    state.max_content_scroll =
        rows.size() > kMaxVisibleHistoryRows ? (rows.size() - kMaxVisibleHistoryRows) : 0U;
    state.content_scroll = std::min(state.content_scroll, state.max_content_scroll);

    draw_page_title(canvas, tr(Str::PageHistory),
                    tr_fmt(Str::HistorySubtitle, {std::to_string(entries.size())}));

    std::string status_line;
    Color status_color = kTextSecondary;
    if (state.confirm_clear_history) {
        draw_button(canvas, 175, 112, 216, 34, tr(Str::HintConfirmClear), true, kAccent);
        draw_button(canvas, 401, 112, 217, 34, tr(Str::HintCancel), false, kTextPrimary);
        status_line = tr(Str::HistoryClearWarning);
        status_color = kWarning;
    } else {
        const bool cmp_focused = state.focus_zone == FocusZone::Content &&
                                 state.history_focus == HistoryFocusItem::CompareBtn;
        const bool clr_focused = state.focus_zone == FocusZone::Content &&
                                 state.history_focus == HistoryFocusItem::ClearBtn;
        const bool cmp_ready = !state.selected_run_a_id.empty() &&
                               !state.selected_run_b_id.empty() &&
                               state.selected_run_a_id != state.selected_run_b_id;
        draw_button(canvas, 175, 112, 216, 34, tr(Str::ButtonCompareAB), cmp_focused,
                    cmp_focused ? kAccent : (cmp_ready ? kTextPrimary : kTextFaint));
        draw_button(canvas, 401, 112, 217, 34, tr(Str::ButtonClearHistory), clr_focused,
                    clr_focused ? kAccent : kTextPrimary);
        if (state.cta_notice.empty()) {
            status_line = "A: " + (state.selected_run_a_id.empty() ? "-" : state.selected_run_a_id) +
                          "   |   B: " + (state.selected_run_b_id.empty() ? "-" : state.selected_run_b_id);
        } else {
            status_line = state.cta_notice;
            status_color = kWarning;
        }
    }
    draw_text_clipped(canvas, kContentX + 8, text_top(162, 9), kContentW - 16, status_line, 9, status_color);

    if (rows.empty()) {
        draw_tile(canvas, kContentX, 178, kContentW, 42);
        draw_text_centered(canvas,
                           kContentX + 10,
                           text_top(199, 9),
                           kContentW - 20,
                           tr_fmt(Str::HistoryNoRuns, {report::default_report_directory()}),
                           9,
                           kTextFaint);
        return;
    }

    const std::size_t count = std::min(kMaxVisibleHistoryRows, rows.size() - state.content_scroll);
    draw_hline(canvas, kContentX, 178, kContentW, kListRule);
    for (std::size_t i = 0U; i < count; ++i) {
        const std::size_t idx = state.content_scroll + i;
        const std::int32_t y = 178 + static_cast<std::int32_t>(i) * kInfoRowStep;
        const bool is_cursor = state.focus_zone == FocusZone::Content &&
                               state.history_focus == HistoryFocusItem::RunsList &&
                               state.history_cursor == idx;
        if (is_cursor) {
            draw_focus_frame(canvas, kContentX, y, kContentW, kInfoRowStep - 1);
        }
        draw_text_clipped(canvas, kContentX + 8, y + 2, kContentW - 16, rows[idx].label, 9, kTextPrimary);
        draw_text_clipped(canvas, kContentX + 8, y + 14, kContentW - 16, rows[idx].value, 8,
                          rows[idx].is_warning ? kWarning : kTextSecondary);
        draw_hline(canvas, kContentX, y + kInfoRowStep - 1, kContentW, kListRule);
    }
}

void draw_confirmation_actions(Canvas& canvas, bool start_focused) {
    using namespace palette;
    draw_button(canvas, 175, 266, 216, 34, tr(Str::HintBack), !start_focused, kTextPrimary);
    draw_button(canvas, 401, 266, 217, 34, tr(Str::ConfirmStart), start_focused, kAccent);
}

void draw_confirmation_modal(Canvas& canvas,
                             AppState& state,
                             const platform::SystemProbeSnapshot& snap) {
    using namespace palette;
    state.max_content_scroll = 0U;
    const auto& confirmation = *state.benchmark_confirmation;
    if (bench::is_stress_suite_id(confirmation.suite)) {
        const bool is_gpu = bench::is_gpu_stress_suite_id(confirmation.suite);
        const std::uint32_t mins =
            bench::stress_suite_preset_seconds(confirmation.suite) / 60U;
        const bool sensor_ok = bench::is_thermal_sensor_valid(snap);
        draw_page_title(
            canvas,
            tr(Str::ConfirmTitle),
            tr(is_gpu ? Str::ConfirmSubStressGpu : Str::ConfirmSubStressCpu));
        draw_text_clipped(canvas,
                          kContentX,
                          122,
                          kContentW,
                          tr_fmt(Str::ConfirmStressPresetLine, {std::to_string(mins)}),
                          12,
                          kAccent);
        draw_text_clipped(canvas,
                          kContentX,
                          154,
                          kContentW,
                          tr(Str::ConfirmStressReadOnly),
                          10,
                          kTextPrimary);
        const Str sensor_line = is_gpu ? Str::ConfirmStressGpuBlank
                                       : (sensor_ok ? Str::ConfirmStressCpuMonitored
                                                    : Str::ConfirmStressCpuUnmonitored);
        draw_text_clipped(canvas,
                          kContentX,
                          177,
                          kContentW,
                          tr(sensor_line),
                          10,
                          (is_gpu || !sensor_ok) ? kWarning : kTextPrimary);
        draw_text_clipped(canvas,
                          kContentX,
                          208,
                          kContentW,
                          tr(Str::ConfirmStressStopNote),
                          10,
                          kTextSecondary);
        draw_confirmation_actions(canvas, confirmation.start_focused);
        return;
    }
    if (const auto& options = confirmation.host_allocation; options) {
        draw_page_title(canvas, tr(Str::ConfirmTitle), tr(Str::ConfirmSubHostMap));
        draw_text_clipped(canvas, kContentX, 122, kContentW, tr(Str::HostMapLine1), 11, kTextPrimary);
        draw_text_clipped(canvas, kContentX, 154, kContentW, tr(Str::HostMapLine2), 11, kTextPrimary);
        const std::string ceiling = "(X) " + std::string(tr(Str::HostRowAllocationCeiling)) + "  " +
            std::to_string(options->ceiling_bytes / (1024U * 1024U)) + " MiB";
        const std::string alignment = "(Y) " + std::string(tr(Str::HostRowAlignment)) + "  " +
            host_allocation_alignment_text(options->alignment_bytes);
        draw_button(canvas, 175, kHostAllocationOptionsY, 216, 34, ceiling, false, kTextPrimary);
        draw_button(canvas, 401, kHostAllocationOptionsY, 217, 34, alignment, false, kTextPrimary);
        draw_confirmation_actions(canvas, confirmation.start_focused);
        return;
    }
    if (confirmation.suite == "storage" || confirmation.suite == "storage_sweep") {
        const std::uint64_t est_bytes =
            bench::estimate_storage_write_bytes(confirmation.suite, confirmation.profile);
        const std::string temp_dir = bench::default_storage_temp_directory();
        draw_page_title(canvas,
                        tr(Str::ConfirmTitle),
                        tr(confirmation.suite == "storage_sweep" ? Str::ConfirmSubStorageSweep
                                                                 : Str::ConfirmSubStorage));
        draw_text_clipped(canvas,
                          kContentX,
                          122,
                          kContentW,
                          tr_fmt(Str::ConfirmStorageWriteVol,
                                 {platform::format_bytes_mib(est_bytes)}),
                          12,
                          kAccent);
        draw_text_clipped(canvas,
                          kContentX,
                          154,
                          kContentW,
                          tr_fmt(Str::ConfirmStoragePath, {temp_dir}),
                          10,
                          kTextPrimary);
        draw_text_clipped(
            canvas, kContentX, 177, kContentW, tr(Str::ConfirmStorageCleanup), 10, kTextPrimary);
        draw_text_clipped(canvas,
                          kContentX,
                          208,
                          kContentW,
                          tr_fmt(Str::ConfirmStorageCache, {bench::default_storage_io_path()}),
                          10,
                          kTextSecondary);
        draw_text_clipped(canvas,
                          kContentX,
                          240,
                          kContentW,
                          tr(confirmation.profile == bench::RunProfile::Quick
                                 ? Str::ConfirmProfileQuick
                                 : Str::ConfirmProfileStandard),
                          9,
                          kTextSecondary);
        draw_confirmation_actions(canvas, confirmation.start_focused);
        return;
    }
    draw_page_title(canvas, tr(Str::ConfirmTitle),
                    tr(confirmation.suite == "full" ? Str::ConfirmSubFull : Str::ConfirmSubGpu));
    draw_text_clipped(canvas, kContentX, 122, kContentW, tr(Str::ConfirmBlack), 13, kTextPrimary);
    draw_text_clipped(canvas, kContentX, 154, kContentW, tr(Str::ConfirmExpected), 11, kTextPrimary);
    draw_text_clipped(canvas, kContentX, 177, kContentW, tr(Str::ConfirmWait), 11, kTextPrimary);
    draw_text_clipped(canvas, kContentX, 208, kContentW, tr(Str::ConfirmCancelNote), 11, kTextSecondary);
    draw_text_clipped(canvas, kContentX, 240, kContentW,
                      tr(confirmation.profile == bench::RunProfile::Quick ? Str::ConfirmProfileQuick
                                                                          : Str::ConfirmProfileStandard),
                      9, kTextSecondary);
    draw_confirmation_actions(canvas, confirmation.start_focused);
}

void draw_gpu_handoff_notice(Canvas& canvas, AppState& state) {
    using namespace palette;
    state.max_content_scroll = 0U;
    Str suite_name = Str::PageGpu;
    if (state.active_run_suite == "full") {
        suite_name = Str::SuitePerformance;
    } else if (bench::is_stress_suite_id(state.active_run_suite)) {
        suite_name = Str::PageStressTest;
    }
    draw_page_title(canvas,
                    tr(Str::GpuHandoffTitle),
                    tr_fmt(Str::RunningSuite, {tr(suite_name)}));

    draw_tile(canvas, kContentX, 112, kContentW, 134);
    canvas.fill_logical_circle(kContentX + 14, 134, 4, kAccent);
    draw_text_clipped(
        canvas, kContentX + 26, text_top(134, 10), kContentW - 38, tr(Str::GpuHandoffBody), 10, kTextPrimary);

    const double clamped_s = std::clamp(state.gpu_handoff_notice->remaining_seconds, 0.0, 9.9);
    char sec_buf[16];
    std::snprintf(sec_buf, sizeof(sec_buf), "%.1f", clamped_s);

    constexpr std::int32_t kBarX = kContentX + 14;
    constexpr std::int32_t kBarW = kContentW - 28;
    constexpr std::int32_t kBarY = 172;
    constexpr std::int32_t kBarH = 6;
    canvas.fill_logical_rect(kBarX, kBarY, kBarW, kBarH, kListRule);
    const double ratio = std::clamp(clamped_s / 1.5, 0.0, 1.0);
    const auto fill_w = static_cast<std::int32_t>(std::lround(ratio * static_cast<double>(kBarW)));
    canvas.fill_logical_rect(kBarX, kBarY, fill_w, kBarH, kAccent);

    draw_text_clipped(canvas,
                      kContentX + 14,
                      text_top(206, 10),
                      kContentW - 28,
                      tr_fmt(Str::GpuHandoffCountdown, {sec_buf}),
                      10,
                      kAccent);

    draw_button(canvas, 175, 266, 216, 34, tr(Str::HintCancel), false, kTextPrimary);
    draw_button(canvas, 401, 266, 217, 34, tr(Str::GpuHandoffStartNow), true, kAccent);
}

}  // namespace

std::vector<InfoRow> build_host_profile_rows(const platform::HostProfile* profile) {
    return host_profile_detail_rows(profile);
}

std::array<OverviewMetric, 3> build_overview_metrics(
    const bench::BenchmarkReport* cpu, const bench::BenchmarkReport* gpu) {
    return {overview_metric(cpu, "cpu.int.single", tr(Str::CardCpuSingle), "ALU"),
            overview_metric(cpu, "cpu.int.mt.max", tr(Str::CardCpuMulti), "ALU"),
            overview_metric(gpu, "gpu.compute.fp32.fma", tr(Str::CardGpuCompute), "FP32")};
}

const bench::BenchmarkReport* find_current_host_report(
    const std::string& suite, const platform::SystemProbeSnapshot& snap,
    const bench::BenchmarkReport* latest, const bench::BenchmarkReport* recent,
    const std::vector<report::SavedReportEntry>* history) {
    if (suite == "host_profile") {
        const auto is_profile = [](const bench::BenchmarkReport* report) {
            return report != nullptr && report->suite == "host_profile" &&
                   report->host_profile.has_value();
        };
        if (is_profile(latest)) {
            return latest;
        }
        if (is_profile(recent)) {
            return recent;
        }
        if (history != nullptr && snap.program_id.ok()) {
            for (const auto& entry : *history) {
                if (!is_profile(&entry.report) || !entry.report.probes.program_id.ok()) {
                    continue;
                }
                if (entry.report.probes.program_id.value == snap.program_id.value) {
                    return &entry.report;
                }
            }
        }
        return nullptr;
    }
    const auto matches = [&](const bench::BenchmarkReport& report) {
        if (!snap.program_id.ok() || !report.probes.program_id.ok() ||
            snap.program_id.value != report.probes.program_id.value ||
            snap.launch_context.kind != report.probes.launch_context.kind) return false;
        if (snap.operation_mode.ok() && *snap.operation_mode.value != report.environment.operation_mode) return false;
        if (snap.performance_mode.ok() && *snap.performance_mode.value != report.environment.performance_mode) return false;
        const bool in_full = (suite == "cpu" || suite == "memory" || suite == "gpu");
        return report.suite == suite || (in_full && report.suite == "full") ||
               std::any_of(report.results.begin(), report.results.end(),
                           [&](const bench::WorkloadResult& row) { return row.suite == suite; });
    };
    if (latest && matches(*latest)) return latest;
    if (recent && matches(*recent)) return recent;
    if (history) {
        for (const auto& entry : *history) {
            if (matches(entry.report)) return &entry.report;
        }
    }
    return nullptr;
}

std::vector<InfoRow> build_cpu_result_rows(const platform::SystemProbeSnapshot& snap,
                                           const bench::BenchmarkReport* report) {
    std::vector<InfoRow> rows;
    rows.reserve(count_suite_results(report, "cpu") + 4U);

    if (report == nullptr) {
        rows.push_back(InfoRow{tr(Str::RowStatus), tr(Str::ValNotTestedSelect), false, false});
        rows.push_back(InfoRow{
            tr(Str::RowCoreMask),
            snap.allowed_core_mask.ok()
                ? tr_fmt(Str::ValCores,
                         {platform::format_hex64(*snap.allowed_core_mask.value),
                          std::to_string(platform::popcount64(*snap.allowed_core_mask.value))})
                : probe_text(snap.allowed_core_mask),
            !snap.allowed_core_mask.ok(),
            false});
        rows.push_back(InfoRow{
            tr(Str::RowObservedCpu),
            snap.observed_processor_id.ok()
                ? std::to_string(*snap.observed_processor_id.value)
                : probe_text(snap.observed_processor_id),
            !snap.observed_processor_id.ok(),
            false});
        rows.push_back(InfoRow{tr(Str::RowWorkloads), "Int, FP32, FP64, NEON, SHA-256, Zstd, Matmul, MT", false, false});
        return rows;
    }

    append_last_run_row(rows, *report, Str::RowLastRun, false);

    for (const auto& r : report->results) {
        if (r.suite != "cpu") {
            continue;
        }
        if (r.status == bench::SubtestStatus::Completed && r.metrics.median_value.has_value()) {
            std::string val = format_double_2(*r.metrics.median_value) + " " + r.metrics.unit;
            if (r.metrics.cv_percent.has_value()) {
                val += " (CV " + format_double_1(*r.metrics.cv_percent) + "%)";
            }
            if (r.scaling_ratio.has_value() && r.thread_count > 1U) {
                val += " · " + format_double_1(*r.scaling_ratio) + "x";
            }
            if (r.affinity.migrated) {
                val += std::string(" [") + tr(Str::ValMigrated) + "]";
            }
            rows.push_back(InfoRow{r.display_name, val, r.affinity.migrated, !r.affinity.migrated});
        } else {
            append_noncompleted_result_row(rows, r, ResultErrorFormat::ReasonOnly);
        }
    }

    return rows;
}

std::vector<InfoRow> build_memory_result_rows(const platform::SystemProbeSnapshot& snap,
                                              const bench::BenchmarkReport* report) {
    std::vector<InfoRow> rows;
    const std::size_t memory_result_count = count_suite_results(report, "memory");
    rows.reserve(memory_result_count + 6U + (report == nullptr ? 0U : report->inferences.size()));

    if (memory_result_count == 0U) {
        rows.push_back(InfoRow{tr(Str::RowStatus), tr(Str::ValNotTestedSelect), false, false});
        rows.push_back(InfoRow{
            tr(Str::RowProcessMemory),
            format_memory_pair(snap.used_memory_bytes, snap.total_memory_bytes),
            !snap.total_memory_bytes.ok(),
            false});
        rows.push_back(InfoRow{
            tr(Str::RowNroHeapOverride),
            snap.heap_override_size_bytes.ok()
                ? platform::format_bytes_mib(*snap.heap_override_size_bytes.value)
                : probe_text(snap.heap_override_size_bytes),
            !snap.heap_override_size_bytes.ok(),
            false});
        const auto avail = bench::compute_available_memory_bytes(snap);
        rows.push_back(InfoRow{
            tr(Str::RowAvailBeforeReserve),
            avail.has_value() ? tr_fmt(Str::ValReserve, {platform::format_bytes_mib(*avail)})
                              : std::string(tr(Str::ValNoMemProbe)),
            !avail.has_value(),
            false});
        rows.push_back(InfoRow{
            tr(Str::RowWorkloads), "Seq Read/Write/Copy (32 MiB) + 16K..64M chase", false, false});
        return rows;
    }

    append_last_run_row(rows, *report, Str::RowLastRun, false);

    for (const auto& r : report->results) {
        if (r.suite != "memory") {
            continue;
        }
        if (r.status == bench::SubtestStatus::Completed && r.metrics.median_value.has_value()) {
            std::string val = format_double_2(*r.metrics.median_value) + " " + r.metrics.unit;
            if (r.memory_meta.has_value()) {
                if (r.metrics.unit == "MiB/s" && r.memory_meta->bus_traffic_bytes_per_sample > 0ULL) {
                    const std::uint64_t pay_mib =
                        r.memory_meta->payload_bytes_per_sample / (1024ULL * 1024ULL);
                    const std::uint64_t bus_mib =
                        r.memory_meta->bus_traffic_bytes_per_sample / (1024ULL * 1024ULL);
                    val += " (" + tr_fmt(Str::ValPayloadBus, {std::to_string(pay_mib), std::to_string(bus_mib)}) + ")";
                } else if (r.metrics.unit == "ns" && r.memory_meta->control_loop_ns.has_value()) {
                    val += " (ctrl -" + std::to_string(*r.memory_meta->control_loop_ns) + " ns)";
                }
            }
            if (r.metrics.cv_percent.has_value()) {
                val += " CV " + format_double_1(*r.metrics.cv_percent) + "%";
            }
            rows.push_back(InfoRow{r.display_name, val, false, true});
        } else {
            append_noncompleted_result_row(rows, r, ResultErrorFormat::ReasonOnly);
        }
    }

    for (std::size_t i = 0; i < report->inferences.size(); ++i) {
        rows.push_back(InfoRow{
            tr_fmt(Str::RowCacheInference, {std::to_string(i + 1U)}),
            report->inferences[i].summary,
            false,
            true,
        });
    }

    return rows;
}

std::vector<InfoRow> build_gpu_result_rows(const platform::SystemProbeSnapshot& snap,
                                           const bench::BenchmarkReport* report) {
    std::vector<InfoRow> rows;
    rows.reserve(count_suite_results(report, "gpu") * 3U + 24U);

    if (snap.gpu_capabilities.has_value()) {
        const auto& caps = *snap.gpu_capabilities;
        if (!caps.available) {
            std::string msg = tr_fmt(Str::ValVulkanNoFallback, {gpu::format_vk_result(caps.init_result)});
            if (caps.fatal_error.has_value() && !caps.fatal_error->reason.empty()) {
                msg += " (" + caps.fatal_error->reason + ")";
            }
            rows.push_back(InfoRow{tr(Str::RowVulkanStatus), msg, true, false});
            rows.push_back(InfoRow{tr(Str::RowComputeTiming), tr(Str::ValTimingNoDevice), true, false});
        } else {
            std::string dev = caps.device_name.empty() ? "OunceVK Device" : caps.device_name;
            dev += " (" + std::string(gpu::vulkan_device_type_label(caps.device_type)) +
                   ", VK " + gpu::format_vk_api_version(caps.device_api_version) + ")";
            rows.push_back(InfoRow{tr(Str::RowVulkanDevice), dev, false, true});

            std::string drv = caps.driver_name.empty() ? std::string(tr(Str::RowDriver)) : caps.driver_name;
            if (!caps.driver_info.empty()) {
                drv += " " + caps.driver_info;
            }
            if (!caps.conformance_version.empty()) {
                drv += " (conf " + caps.conformance_version + ")";
            }
            rows.push_back(InfoRow{tr(Str::RowDriver), drv, false, false});

            if (caps.timestamps_supported) {
                char ts_buf[96];
                std::snprintf(ts_buf,
                              sizeof(ts_buf),
                              "[vk_timestamp] validBits=%u period=%.2f ns",
                              caps.timestamp_valid_bits,
                              static_cast<double>(caps.timestamp_period_ns));
                rows.push_back(InfoRow{tr(Str::RowComputeTiming), ts_buf, false, true});
            } else {
                rows.push_back(InfoRow{
                    tr(Str::RowComputeTiming),
                    tr(Str::ValTimingWallClock),
                    true,
                    false,
                });
            }

            rows.push_back(InfoRow{tr(Str::RowGraphicsTiming), caps.graphics_recommended_timing_method, false, false});
            for (const auto& h : caps.memory_heaps) {
                const std::string lbl = tr_fmt(h.is_device_local ? Str::RowHeapDevLocal : Str::RowHeapHost,
                                               {std::to_string(h.heap_index)});
                std::string val = tr_fmt(Str::ValHeapCap, {platform::format_bytes_mib(h.capacity_bytes)});
                val += " | " + (h.budget_bytes.has_value()
                                    ? tr_fmt(Str::ValHeapBudget, {platform::format_bytes_mib(*h.budget_bytes)})
                                    : std::string(tr(Str::ValHeapBudgetNA)));
                if (h.usage_bytes.has_value()) {
                    val += " | " + tr_fmt(Str::ValHeapUsed, {platform::format_bytes_mib(*h.usage_bytes)});
                }
                if (caps.is_unified_memory && h.is_device_local) {
                    val += std::string(" ") + tr(Str::ValUnified);
                }
                rows.push_back(InfoRow{lbl, val, false, false});
            }

            const bool fp16_ok =
                caps.features.shader_float16 && caps.features.storage_buffer_16bit_access;
            rows.push_back(InfoRow{
                tr(Str::RowFp16),
                tr(fp16_ok ? Str::ValFp16On : Str::ValFp16Off),
                !fp16_ok,
                fp16_ok,
            });

            const bool rt_ok = caps.ray_tracing.ray_tracing_pipeline_supported ||
                               caps.ray_tracing.ray_query_supported;
            rows.push_back(InfoRow{
                tr(Str::RowRayTracing),
                tr(rt_ok ? Str::ValRtYes : Str::ValRtNo),
                false,
                rt_ok,
            });

            for (const auto& se : caps.sub_errors) {
                rows.push_back(InfoRow{
                    tr(Str::RowVkProbeError),
                    se.context + ": " + se.code + " (" + se.reason + ")",
                    true,
                    false,
                });
            }
        }
    } else {
        rows.push_back(InfoRow{
            tr(Str::RowVulkanStatus),
            format_vulkan_summary(snap),
            !snap.vulkan_available,
            snap.vulkan_available,
        });
        rows.push_back(InfoRow{
            tr(Str::RowComputeTiming),
            snap.vulkan_available ? "[wall_clock_fence]" : "[unavailable]",
            true,
            false,
        });
    }

    rows.push_back(InfoRow{
        tr(Str::RowGpuClock),
        snap.gpu_clock_hz.ok() ? platform::format_hz_mhz(*snap.gpu_clock_hz.value)
                               : probe_text(snap.gpu_clock_hz),
        !snap.gpu_clock_hz.ok(),
        false,
    });

    if (count_suite_results(report, "gpu") == 0U) {
        rows.push_back(InfoRow{
            tr(Str::RowBenchmarks),
            tr(Str::ValNotTestedSelect),
            false,
            false,
        });
        return rows;
    }

    const auto capability_row_count = rows.size();
    append_last_run_row(rows, *report, Str::RowLastGpuRun, false);

    for (const auto& r : report->results) {
        if (r.suite != "gpu") {
            continue;
        }
        if (r.status == bench::SubtestStatus::Completed && r.metrics.median_value.has_value()) {
            std::string val = format_double_2(*r.metrics.median_value) + " " + r.metrics.unit +
                              " [" + r.timing_method + "]";
            if (r.metrics.cv_percent.has_value()) {
                val += " CV " + format_double_1(*r.metrics.cv_percent) + "%";
            }
            if (r.resolution.has_value()) {
                val += " (" + *r.resolution;
                if (r.graphics_meta.has_value() && r.graphics_meta->completed_frames > 0ULL) {
                    val += ", " + std::to_string(r.graphics_meta->completed_frames) + "f";
                }
                val += ")";
            }
            rows.push_back(InfoRow{r.display_name, val, false, true});

            if (r.graphics_meta.has_value()) {
                const auto& gm = *r.graphics_meta;
                std::string t_val;
                if (gm.median_frame_ns.has_value()) {
                    t_val += "med " + format_double_2(static_cast<double>(*gm.median_frame_ns) / 1e6) + "ms";
                }
                if (gm.p95_frame_ns.has_value()) {
                    t_val += " p95 " + format_double_2(static_cast<double>(*gm.p95_frame_ns) / 1e6) + "ms";
                }
                if (gm.p99_frame_ns.has_value()) {
                    t_val += " p99 " + format_double_2(static_cast<double>(*gm.p99_frame_ns) / 1e6) + "ms";
                }
                if (gm.cpu_submit_median_ns.has_value()) {
                    t_val += " | CPU " +
                             format_double_2(static_cast<double>(*gm.cpu_submit_median_ns) / 1e6) + "ms";
                }
                if (!t_val.empty()) {
                    rows.push_back(InfoRow{tr_fmt(Str::RowTimingSuffix, {r.display_name}), t_val, false, false});
                }

                std::string meta_val = "v" + r.workload_version + " | " +
                                       r.resolution.value_or("none") + " | " + r.precision + " | " +
                                       r.backend + " | " + r.timing_method + " | " +
                                       r.dataset_digest;
                rows.push_back(InfoRow{tr_fmt(Str::RowMetaSuffix, {r.display_name}), meta_val, false, false});
            }
        } else {
            append_noncompleted_result_row(rows, r, ResultErrorFormat::CodeAndReason);
        }
    }

    std::rotate(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(capability_row_count), rows.end());
    return rows;
}

std::vector<InfoRow> build_system_info_rows(const platform::SystemProbeSnapshot& snap) {
    std::vector<InfoRow> rows;
    rows.reserve(20U);

    rows.push_back(InfoRow{
        tr(Str::RowLaunchContext),
        std::string(platform::launch_context_short_id(snap.launch_context.kind)) + " (" +
            platform::launch_context_label(snap.launch_context.kind) + ")",
        snap.launch_context.kind == platform::LaunchContextKind::Unknown,
        snap.launch_context.kind != platform::LaunchContextKind::Unknown,
    });

    rows.push_back(InfoRow{
        tr(Str::HostRowProgram),
        snap.program_id.ok() ? platform::format_hex64(*snap.program_id.value)
                             : probe_text(snap.program_id),
        !snap.program_id.ok(),
        false,
    });

    std::string hos_str =
        snap.hos_version_raw != 0U ? platform::format_hos_version(snap.hos_version_raw)
                                   : std::string(tr(Str::ValUnavailable));
    if (snap.firmware_version.ok()) {
        hos_str += " / " + *snap.firmware_version.value;
    }
    hos_str += snap.hos_is_kaihen ? " [kaiHEN]" : "";
    rows.push_back(InfoRow{tr(Str::RowHosDisplay), hos_str, snap.hos_version_raw == 0U, false});

    std::string mode_str =
        snap.operation_mode.ok() ? platform::operation_mode_label(*snap.operation_mode.value)
                                 : probe_text(snap.operation_mode);
    mode_str += " / ";
    mode_str += snap.performance_mode.ok()
                    ? platform::performance_mode_label(*snap.performance_mode.value)
                    : probe_text(snap.performance_mode);
    rows.push_back(InfoRow{tr(Str::RowPowerMode),
                           mode_str,
                           !snap.operation_mode.ok() || !snap.performance_mode.ok(),
                           false});

    rows.push_back(InfoRow{
        tr(Str::RowProcessMemory),
        format_memory_pair(snap.used_memory_bytes, snap.total_memory_bytes),
        !snap.total_memory_bytes.ok() || !snap.used_memory_bytes.ok(),
        false,
    });

    rows.push_back(InfoRow{
        tr(Str::RowNonSystemMem),
        format_memory_pair(snap.used_non_system_memory_bytes, snap.total_non_system_memory_bytes),
        !snap.total_non_system_memory_bytes.ok(),
        false,
    });

    std::string heap_str = snap.heap_override_size_bytes.ok()
                               ? platform::format_bytes_mib(*snap.heap_override_size_bytes.value)
                               : probe_text(snap.heap_override_size_bytes);
    if (snap.allocator_total_bytes.ok() && snap.allocator_free_bytes.ok()) {
        const std::uint64_t used_est =
            *snap.allocator_total_bytes.value > *snap.allocator_free_bytes.value
                ? (*snap.allocator_total_bytes.value - *snap.allocator_free_bytes.value)
                : 0ULL;
        heap_str += " | alloc " + platform::format_bytes_mib(used_est) + " / " +
                    platform::format_bytes_mib(*snap.allocator_total_bytes.value);
    } else if (!snap.allocator_total_bytes.ok()) {
        heap_str += " | alloc " + probe_text(snap.allocator_total_bytes);
    }
    rows.push_back(InfoRow{
        tr(Str::RowNroHeapAlloc),
        heap_str,
        !snap.heap_override_size_bytes.ok() && !snap.allocator_total_bytes.ok(),
        false,
    });

    rows.push_back(InfoRow{
        tr(Str::RowAddressSpace),
        snap.address_space_size_bytes.ok()
            ? platform::format_bytes_mib(*snap.address_space_size_bytes.value)
            : probe_text(snap.address_space_size_bytes),
        !snap.address_space_size_bytes.ok(),
        false,
    });

    std::string mask_str =
        snap.allowed_core_mask.ok()
            ? tr_fmt(Str::ValCores, {platform::format_hex64(*snap.allowed_core_mask.value),
                                     std::to_string(platform::popcount64(*snap.allowed_core_mask.value))})
            : probe_text(snap.allowed_core_mask);
    if (snap.observed_processor_id.ok()) {
        mask_str += " | cpu=" + std::to_string(*snap.observed_processor_id.value);
    } else {
        mask_str += " | cpu=" + probe_text(snap.observed_processor_id);
    }
    rows.push_back(InfoRow{
        tr(Str::RowCoreMaskCpu),
        mask_str,
        !snap.allowed_core_mask.ok() || !snap.observed_processor_id.ok(),
        false,
    });

    rows.push_back(InfoRow{
        tr(Str::RowTickFreq),
        snap.tick_freq_hz.ok() ? platform::format_hz_mhz(*snap.tick_freq_hz.value)
                               : probe_text(snap.tick_freq_hz),
        !snap.tick_freq_hz.ok(),
        false,
    });

    rows.push_back(InfoRow{
        tr(Str::RowCpuClock),
        snap.cpu_clock_hz.ok() ? platform::format_hz_mhz(*snap.cpu_clock_hz.value)
                               : probe_text(snap.cpu_clock_hz),
        !snap.cpu_clock_hz.ok(),
        false,
    });

    rows.push_back(InfoRow{
        tr(Str::RowGpuClock),
        snap.gpu_clock_hz.ok() ? platform::format_hz_mhz(*snap.gpu_clock_hz.value)
                               : probe_text(snap.gpu_clock_hz),
        !snap.gpu_clock_hz.ok(),
        false,
    });

    rows.push_back(InfoRow{
        tr(Str::RowEmcClock),
        snap.emc_clock_hz.ok() ? platform::format_hz_mhz(*snap.emc_clock_hz.value)
                               : probe_text(snap.emc_clock_hz),
        !snap.emc_clock_hz.ok(),
        false,
    });

    rows.push_back(InfoRow{
        tr(Str::RowTemps),
        (snap.soc_temp_mc.ok() ? platform::format_temp_mc(*snap.soc_temp_mc.value)
                               : probe_text(snap.soc_temp_mc)) +
            " / " +
            (snap.pcb_temp_mc.ok() ? platform::format_temp_mc(*snap.pcb_temp_mc.value)
                                   : probe_text(snap.pcb_temp_mc)),
        !snap.soc_temp_mc.ok() && !snap.pcb_temp_mc.ok(),
        false,
    });

    rows.push_back(InfoRow{
        tr(Str::RowSdVolume),
        (snap.sd_free_bytes.ok() && snap.sd_total_bytes.ok())
            ? tr_fmt(Str::ValSdVolume,
                     {platform::format_bytes_mib(*snap.sd_free_bytes.value),
                      platform::format_bytes_mib(*snap.sd_total_bytes.value)})
            : probe_text(snap.sd_free_bytes),
        !snap.sd_free_bytes.ok(),
        snap.sd_free_bytes.ok(),
    });

    rows.push_back(InfoRow{
        "Vulkan (OunceVK)",
        format_vulkan_summary(snap),
        !snap.vulkan_available,
        snap.vulkan_available,
    });

    for (std::size_t i = 0; i < snap.launch_context.evidence.size(); ++i) {
        rows.push_back(InfoRow{
            tr_fmt(Str::RowEvidence, {std::to_string(i + 1U)}),
            snap.launch_context.evidence[i],
            snap.launch_context.evidence[i].rfind("conflict:", 0) == 0,
            false,
        });
    }

    return rows;
}

std::vector<InfoRow> build_history_list_rows(
    const std::vector<report::SavedReportEntry>& entries,
    const std::string& selected_a_id,
    const std::string& selected_b_id) {
    std::vector<InfoRow> rows;
    rows.reserve(entries.size());
    for (const auto& ent : entries) {
        const auto& rep = ent.report;
        std::string badge;
        if (rep.run_id == selected_a_id) {
            badge += "[A] ";
        } else if (rep.run_id == selected_b_id) {
            badge += "[B] ";
        }
        const std::string label = badge +
            (rep.probes.program_id.ok() ? platform::format_hex64(*rep.probes.program_id.value)
                                       : tr(Str::HistoryUnknownHost)) +
            " \xC2\xB7 " + ent.display_datetime;
        const std::string val =
            rep.suite + " \xC2\xB7 " + bench::run_profile_id(rep.profile) + " \xC2\xB7 " +
            platform::launch_context_short_id(rep.probes.launch_context.kind) + " \xC2\xB7 " +
            platform::operation_mode_label(rep.environment.operation_mode) + " \xC2\xB7 " +
            bench::run_status_id(rep.status);
        const bool is_ok = (rep.status == bench::RunStatus::Completed);
        const bool is_warn = (rep.status != bench::RunStatus::Completed);
        rows.push_back(InfoRow{label, val, is_warn, is_ok});
    }
    return rows;
}

std::vector<InfoRow> build_comparison_rows(const report::ReportComparison& cmp) {
    std::vector<InfoRow> rows;
    if (cmp.context.has_partial_or_cancelled_run && !cmp.context.partial_notice.empty()) {
        rows.push_back(InfoRow{tr(Str::RowRunCompleteness), cmp.context.partial_notice, true, false});
    }
    const auto append_metric = [&](const report::SubtestComparison& item) {
        const bool comparable = (item.status == report::ComparisonStatus::Comparable);
        std::string label = item.display_name;
        if (item.cv_percent_a && item.cv_percent_b) {
            label += " \xC2\xB7 CV A " + format_double_1(*item.cv_percent_a) +
                     "% / B " + format_double_1(*item.cv_percent_b) + "%";
        }
        const bool host_observation = item.direction == report::MetricDirection::Neutral;
        const bool integrity_warning = item.observation_status_a == "integrity_failed" ||
                                       item.observation_status_b == "integrity_failed";
        rows.push_back(InfoRow{label, item.summary_line, !comparable || integrity_warning,
                               comparable && !host_observation});
    };
    constexpr std::array<const char*, 6> headlines = {
        "cpu.int.single", "cpu.int.mt.max", "gpu.compute.fp32.fma",
        "gpu.bandwidth.buffer", "mem.seq.copy", "mem.latency.64m"};
    for (const char* id : headlines) {
        for (const auto& item : cmp.items) {
            if (item.test_id == id) append_metric(item);
        }
    }
    rows.push_back(InfoRow{tr(Str::RowInterpretation), tr(Str::ValInterpretation), false, false});
    rows.push_back(InfoRow{tr(Str::RowConditions),
                          tr_fmt(Str::ValConditions,
                                 {cmp.context.classification_label, std::to_string(cmp.comparable_count),
                                  std::to_string(cmp.incomparable_count + cmp.missing_count)}),
                          !cmp.context.uncontrolled_diffs.empty(), false});
    rows.push_back(InfoRow{tr(Str::RowCauseAttribution), cmp.context.attribution_note, false, false});
    for (const auto& env : cmp.context.env_items) {
        rows.push_back(InfoRow{env.label, "A " + env.value_a + " / B " + env.value_b,
                              env.uncontrolled_diff, env.intentional_axis && !env.uncontrolled_diff});
    }
    for (const auto& item : cmp.items) {
        if (std::find(headlines.begin(), headlines.end(), item.test_id) == headlines.end()) append_metric(item);
    }
    return rows;
}

std::vector<InfoRow> build_storage_result_rows(const platform::SystemProbeSnapshot& snap,
                                                const bench::BenchmarkReport* report) {
    std::vector<InfoRow> rows;
    rows.reserve(count_suite_results(report, "storage") + 6U);
    const std::string sd_val =
        (snap.sd_free_bytes.ok() && snap.sd_total_bytes.ok())
            ? tr_fmt(Str::ValSdVolume,
                     {platform::format_bytes_mib(*snap.sd_free_bytes.value),
                      platform::format_bytes_mib(*snap.sd_total_bytes.value)})
            : probe_text(snap.sd_free_bytes);

    if (count_suite_results(report, "storage") == 0U) {
        rows.push_back(InfoRow{tr(Str::RowStatus), tr(Str::ValNotTestedSelect), false, false});
        rows.push_back(InfoRow{tr(Str::RowSdVolume), sd_val, !snap.sd_free_bytes.ok(), snap.sd_free_bytes.ok()});
        rows.push_back(InfoRow{
            tr(Str::RowIoPath),
            tr_fmt(Str::ValIoPath, {bench::default_storage_io_path()}),
            false,
            false,
        });
        rows.push_back(InfoRow{
            tr(Str::RowWorkloads),
            "Seq R/W, Rand 4K IOPS, Small Files, Write Sweep",
            false,
            false,
        });
        return rows;
    }

    append_last_run_row(rows, *report, Str::RowLastRun, true);
    rows.push_back(InfoRow{tr(Str::RowSdVolume), sd_val, !snap.sd_free_bytes.ok(), snap.sd_free_bytes.ok()});
    rows.push_back(InfoRow{
        tr(Str::RowIoPath),
        tr_fmt(Str::ValIoPath, {bench::default_storage_io_path()}),
        false,
        false,
    });

    for (const auto& r : report->results) {
        if (r.suite != "storage") {
            continue;
        }
        if (r.status == bench::SubtestStatus::Completed && r.metrics.median_value.has_value()) {
            std::string val = format_double_2(*r.metrics.median_value) + " " + r.metrics.unit;
            if (r.storage_meta.has_value()) {
                if (r.metrics.unit == "IOPS" && r.storage_meta->throughput_mib_s.has_value()) {
                    val += " (" + format_double_2(*r.storage_meta->throughput_mib_s) + " MiB/s)";
                }
                if (r.storage_meta->fsync) {
                    val += " [fsync]";
                }
            }
            if (r.metrics.cv_percent.has_value()) {
                val += " CV " + format_double_1(*r.metrics.cv_percent) + "%";
            }
            rows.push_back(InfoRow{r.display_name, val, false, true});
        } else {
            append_noncompleted_result_row(rows, r, ResultErrorFormat::ReasonOnly);
        }
    }
    return rows;
}

std::vector<InfoRow> build_stress_result_rows(const platform::SystemProbeSnapshot& snap,
                                              const bench::BenchmarkReport* report) {
    std::vector<InfoRow> rows;
    rows.reserve(count_suite_results(report, "stress") * 4U + 8U);
    const bool sensor_ok = bench::is_thermal_sensor_valid(snap);
    const bool has_stress_results = count_suite_results(report, "stress") > 0U;

    const auto push_live_sensor_rows = [&]() {
        rows.push_back(InfoRow{
            tr(Str::RowThermalGate),
            tr(sensor_ok ? Str::ValThermalMonitored : Str::ValThermalUnmonitored),
            !sensor_ok,
            sensor_ok,
        });
        rows.push_back(InfoRow{
            tr(Str::RowSocTemp),
            snap.soc_temp_mc.ok() ? platform::format_temp_mc(*snap.soc_temp_mc.value)
                                  : probe_text(snap.soc_temp_mc),
            !snap.soc_temp_mc.ok(),
            snap.soc_temp_mc.ok(),
        });
        rows.push_back(InfoRow{
            tr(Str::RowPcbTemp),
            snap.pcb_temp_mc.ok() ? platform::format_temp_mc(*snap.pcb_temp_mc.value)
                                  : probe_text(snap.pcb_temp_mc),
            !snap.pcb_temp_mc.ok(),
            snap.pcb_temp_mc.ok(),
        });
        rows.push_back(InfoRow{tr(Str::RowSafetyPolicy), tr(Str::ValSafetyPolicy), false, false});
        rows.push_back(InfoRow{tr(Str::RowSystemLimits), tr(Str::ValSystemLimits), false, false});
    };

    if (!has_stress_results) {
        rows.push_back(InfoRow{tr(Str::RowStatus), tr(Str::ValNotTestedSelect), false, false});
        push_live_sensor_rows();
        return rows;
    }

    append_last_run_row(rows, *report, Str::RowLastRun, true, false);

    for (const auto& r : report->results) {
        if (r.suite != "stress") {
            continue;
        }
        if ((r.status == bench::SubtestStatus::Completed ||
             r.status == bench::SubtestStatus::Cancelled ||
             r.status == bench::SubtestStatus::ThermalAbort) &&
            r.metrics.median_value.has_value()) {
            std::string val = format_double_2(*r.metrics.median_value) + " " + r.metrics.unit;
            if (r.metrics.min_value.has_value() && r.metrics.max_value.has_value()) {
                val += " (min " + format_double_2(*r.metrics.min_value) + " / max " +
                       format_double_2(*r.metrics.max_value) + ")";
            }
            if (r.status == bench::SubtestStatus::Cancelled) {
                val += " [CANCELLED]";
            } else if (r.status == bench::SubtestStatus::ThermalAbort) {
                val += " [THERMAL_ABORT]";
            }
            rows.push_back(InfoRow{r.display_name,
                                   val,
                                   r.status != bench::SubtestStatus::Completed,
                                   r.status == bench::SubtestStatus::Completed});

            if (r.stress_meta.has_value()) {
                const auto& sm = *r.stress_meta;
                if (sm.initial_throughput.has_value() && sm.final_throughput.has_value()) {
                    std::string s_val = format_double_2(*sm.final_throughput) + " / " +
                                        format_double_2(*sm.initial_throughput) + " " +
                                        r.metrics.unit;
                    if (sm.sustained_ratio.has_value()) {
                        s_val += " (" + format_double_1(*sm.sustained_ratio * 100.0) + "%)";
                    }
                    if (!sm.thermal_sensor_monitored) {
                        s_val += std::string(" [") + tr(Str::ValUnmonitoredTag) + "]";
                    }
                    rows.push_back(InfoRow{tr(Str::RowSustainedRatio),
                                           s_val,
                                           !sm.thermal_sensor_monitored,
                                           sm.thermal_sensor_monitored});
                }

                std::string pk_val =
                    "SoC " +
                    (sm.peak_soc_temp_mc.has_value()
                         ? platform::format_temp_mc(*sm.peak_soc_temp_mc)
                         : std::string("N/A")) +
                    " / PCB " +
                    (sm.peak_pcb_temp_mc.has_value()
                         ? platform::format_temp_mc(*sm.peak_pcb_temp_mc)
                         : std::string("N/A"));
                if (sm.min_gpu_clock_hz.has_value() && sm.max_gpu_clock_hz.has_value()) {
                    pk_val += " \xC2\xB7 GPU " + platform::format_hz_mhz(*sm.min_gpu_clock_hz) +
                              ".." + platform::format_hz_mhz(*sm.max_gpu_clock_hz);
                } else if (sm.min_cpu_clock_hz.has_value() && sm.max_cpu_clock_hz.has_value()) {
                    pk_val += " \xC2\xB7 CPU " + platform::format_hz_mhz(*sm.min_cpu_clock_hz) +
                              ".." + platform::format_hz_mhz(*sm.max_cpu_clock_hz);
                }
                rows.push_back(InfoRow{tr(Str::RowPeakThermals),
                                       pk_val,
                                       !sm.peak_soc_temp_mc.has_value(),
                                       sm.peak_soc_temp_mc.has_value()});

                for (const auto& pt : sm.time_series) {
                    const std::string t_lbl =
                        "t=" + std::to_string(pt.elapsed_ms / 1000ULL) + "s";
                    std::string t_val =
                        format_double_2(pt.throughput_value) + " " + r.metrics.unit + " \xC2\xB7 SoC " +
                        (pt.soc_temp_mc.has_value() ? platform::format_temp_mc(*pt.soc_temp_mc)
                                                    : std::string("N/A"));
                    if (pt.gpu_clock_hz.has_value() && r.backend == "vulkan_ouncevk") {
                        t_val += " \xC2\xB7 GPU " + platform::format_hz_mhz(*pt.gpu_clock_hz);
                    } else if (pt.cpu_clock_hz.has_value()) {
                        t_val += " \xC2\xB7 CPU " + platform::format_hz_mhz(*pt.cpu_clock_hz);
                    }
                    rows.push_back(InfoRow{t_lbl, t_val, false, false});
                }
            }
        } else {
            append_noncompleted_result_row(
                rows, r, ResultErrorFormat::ReasonOnly, false, ResultSkipFormat::ErrorReason);
        }
    }

    push_live_sensor_rows();
    return rows;
}

void RecentSuiteReports::remember(const std::shared_ptr<const bench::BenchmarkReport>& report) {
    if (report->suite == "full" || report->suite == "cpu") cpu = report;
    if (report->suite == "full" || report->suite == "gpu") gpu = report;
    if (report->suite == "full" || report->suite == "memory") memory = report;
    if (report->suite == "storage" || report->suite == "storage_sweep") storage = report;
    if (report->suite == "stress") stress = report;
    if (report->suite == "host_profile") host_profile = report;
}

void render_app_frame(Canvas& canvas,
                      AppState& state,
                      const platform::SystemProbeSnapshot& snap,
                      const bench::RunnerProgress* progress,
                      const bench::BenchmarkReport* latest_report,
                      const std::vector<report::SavedReportEntry>* history_entries,
                      const RecentSuiteReports* recent) {
    state.thermal_sensor_available = bench::is_thermal_sensor_valid(snap);
    draw_shell(canvas, state, snap);

    if (state.benchmark_confirmation) {
        draw_confirmation_modal(canvas, state, snap);
        return;
    }

    if (state.gpu_handoff_notice.has_value()) {
        draw_gpu_handoff_notice(canvas, state);
        return;
    }

    if (progress != nullptr && is_active_runner_state(progress->state)) {
        draw_progress_view(canvas, state, *progress);
        return;
    }

    switch (state.active_page) {
        case PageId::Overview:
            draw_overview_page(
                canvas, state, snap,
                find_current_host_report("cpu", snap, latest_report, recent ? recent->cpu.get() : nullptr, history_entries),
                find_current_host_report("gpu", snap, latest_report, recent ? recent->gpu.get() : nullptr, history_entries));
            break;
        case PageId::Cpu:
            draw_cpu_page(canvas, state, snap, find_current_host_report("cpu", snap, latest_report, recent ? recent->cpu.get() : nullptr, history_entries));
            break;
        case PageId::Gpu:
            draw_gpu_page(canvas, state, snap, find_current_host_report("gpu", snap, latest_report, recent ? recent->gpu.get() : nullptr, history_entries));
            break;
        case PageId::Memory:
            draw_memory_page(canvas, state, snap, find_current_host_report("memory", snap, latest_report, recent ? recent->memory.get() : nullptr, history_entries));
            break;
        case PageId::Storage:
            draw_storage_page(canvas,
                              state,
                              snap,
                              find_current_host_report("storage",
                                                       snap,
                                                       latest_report,
                                                       recent ? recent->storage.get() : nullptr,
                                                       history_entries));
            break;
        case PageId::StressTest:
            draw_stress_page(canvas,
                             state,
                             snap,
                             find_current_host_report("stress",
                                                      snap,
                                                      latest_report,
                                                      recent ? recent->stress.get() : nullptr,
                                                      history_entries));
            break;
        case PageId::History:
            draw_history_page(canvas, state, history_entries);
            break;
        case PageId::SystemInfo:
            draw_system_info_page(canvas, state, snap);
            break;
        case PageId::HostProfile:
            draw_host_profile_page(canvas,
                                   state,
                                   find_current_host_report("host_profile",
                                                            snap,
                                                            latest_report,
                                                            recent ? recent->host_profile.get() : nullptr,
                                                            history_entries));
            break;
    }
}

}  // namespace kaibench::ui
