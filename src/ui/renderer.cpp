#include "ui/renderer.hpp"
#include "bench/storage_workloads.hpp"
#include "bench/stress_workloads.hpp"
#include "i18n/strings.hpp"
#include "ui/detail/view_model.hpp"
#include "ui/font.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>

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
    std::string s = snap.vk_device_name.empty() ? std::string(tr(Str::ValUnknownGpu)) : snap.vk_device_name;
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

/// View-model rows cached by content fingerprint of exactly the inputs the builders
/// read (probe snapshot, report, UI language). Scroll, focus and dimensions do not
/// feed row content, so they stay out of the key and the cache hits across them.
template <typename Build>
const std::vector<InfoRow>& cached_view_rows(std::uint64_t salt,
                                             const platform::SystemProbeSnapshot& snap,
                                             const bench::BenchmarkReport* report,
                                             Build&& build) {
    static detail::ViewModelCache<std::vector<InfoRow>> cache;
    detail::Fingerprint f;
    f.u64(salt);
    f.scalar_enum(i18n::current_language());
    detail::mix_snapshot(f, snap);
    detail::mix_report_ptr(f, report);
    return cache.rows(f.value(), std::forward<Build>(build));
}

// Split rendering fragments (textually included; no separate translation units).
#include "ui/detail/renderer_shell.inc"
#include "ui/detail/renderer_overview.inc"
#include "ui/detail/renderer_suite_pages.inc"
#include "ui/detail/renderer_history.inc"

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
            std::string dev = caps.device_name.empty() ? std::string(tr(Str::ValUnknownGpu)) : caps.device_name;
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
