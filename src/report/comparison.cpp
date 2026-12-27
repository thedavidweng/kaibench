#include "report/comparison.hpp"

#include "i18n/strings.hpp"
#include "platform/host_profile.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace kaibench::report {

namespace {

using namespace kaibench::bench;
using namespace kaibench::platform;
using i18n::Str;
using i18n::tr;
using i18n::tr_fmt;

// Reusable append buffers for multi-part comparison keys and labels: chained
// operator+ allocates one temporary per concatenation, while this builder
// amortizes concatenations into scratch storage. The ring must stay larger
// than the maximum number of join results live at once: region() holds two
// across space(), each add() builds two more, and row() prepends one.
class KeyScratch {
public:
    template <typename... Parts>
    std::string_view join(const Parts&... parts) {
        std::string& buf = bufs_[next_];
        next_ = (next_ + 1U) % bufs_.size();
        buf.clear();
        (buf.append(parts), ...);
        return buf;
    }

private:
    std::array<std::string, 8> bufs_{};
    std::size_t next_{0};
};

std::string format_signed_2(double v) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%+.2f", v);
    return std::string(buf);
}

std::string format_signed_pct_1(double v) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%+.1f%%", v);
    return std::string(buf);
}

std::string format_clocks_summary(const SystemProbeSnapshot& p) {
    auto fmt_one = [](const char* tag, const ProbeValue<std::uint32_t>& clk) {
        if (clk.ok()) {
            return std::string(tag) + ":" + format_hz_mhz(*clk.value);
        }
        return std::string(tag) + ":N/A";
    };
    return fmt_one("CPU", p.cpu_clock_hz) + " " + fmt_one("GPU", p.gpu_clock_hz) + " " +
           fmt_one("EMC", p.emc_clock_hz);
}

std::string format_driver_summary(const SystemProbeSnapshot& p) {
    if (!p.vulkan_available) {
        return tr_fmt(Str::CmpVulkanUnavailable, {std::to_string(p.vk_init_result)});
    }
    if (p.gpu_capabilities.has_value()) {
        const auto& c = *p.gpu_capabilities;
        std::string s = c.driver_name.empty() ? "OunceVK" : c.driver_name;
        if (!c.driver_info.empty()) {
            s += " " + c.driver_info;
        }
        s += " v" + std::to_string(c.driver_version);
        if (!c.device_name.empty()) {
            s += " (" + c.device_name + ")";
        }
        return s;
    }
    return p.vk_device_name.empty() ? "OunceVK active" : p.vk_device_name;
}

std::string format_sdk_summary(const BuildInfo& b) {
    std::string s = b.app_version + " / " + b.compiler;
    if (!b.libounce_version.empty()) s += " / " + b.libounce_version;
    if (!b.ouncevk_version.empty()) s += " / " + b.ouncevk_version;
    if (!b.optimization_flags.empty()) s += " / " + b.optimization_flags;
    if (!b.shader_catalog_digest.empty()) {
        s += " / shd:" + b.shader_catalog_digest.substr(0, std::min<std::size_t>(8U, b.shader_catalog_digest.size()));
    }
    return s;
}

std::string format_program_id_summary(const SystemProbeSnapshot& p) {
    if (!p.program_id.ok()) {
        return "unavailable";
    }
    std::string s = format_hex64(*p.program_id.value);
    if (!p.launch_context.program_id_classification.empty() &&
        p.launch_context.program_id_classification != "unavailable") {
        s += " (" + p.launch_context.program_id_classification + ")";
    }
    return s;
}

std::string format_fw_summary(const EnvironmentInfo& env, const SystemProbeSnapshot& p) {
    std::string fw = env.firmware_version.value_or(
        p.firmware_version.ok() ? *p.firmware_version.value : tr(Str::ValUnknown));
    if (env.hos_version.has_value() && *env.hos_version != fw) {
        fw += " (HOS " + *env.hos_version + ")";
    }
    return fw;
}

std::optional<std::string> observed_program_id(const BenchmarkReport& report) {
    if (report.host_profile && report.host_profile->program_id) {
        auto id = *report.host_profile->program_id;
        for (char& digit : id) {
            if (digit >= 'a' && digit <= 'f') {
                digit = static_cast<char>(digit - 'a' + 'A');
            }
        }
        return id;
    }
    return report.probes.program_id.ok() ? std::make_optional(format_hex64(*report.probes.program_id.value))
                                         : std::nullopt;
}

ComparisonContextSummary build_context_summary(const BenchmarkReport& a,
                                                 const BenchmarkReport& b) {
    ComparisonContextSummary ctx{};

    ctx.has_partial_or_cancelled_run =
        (a.status != RunStatus::Completed) || (b.status != RunStatus::Completed);
    if (ctx.has_partial_or_cancelled_run) {
        ctx.partial_notice = tr_fmt(Str::CmpPartial, {run_status_id(a.status), run_status_id(b.status)});
    }

    auto add_item = [&](const char* label,
                        std::string va,
                        std::string vb,
                        bool intentional,
                        bool uncontrolled_if_diff,
                        bool recorded_difference = false) {
        const bool differs = recorded_difference || va != vb;
        EnvironmentDiffItem item{};
        item.label = label;
        item.value_a = std::move(va);
        item.value_b = std::move(vb);
        item.differs = differs;
        item.intentional_axis = differs && intentional;
        item.uncontrolled_diff = differs && uncontrolled_if_diff;
        ctx.env_items.push_back(std::move(item));
        if (differs) {
            if (intentional) {
                ctx.intentional_axes.push_back(label);
            }
            if (uncontrolled_if_diff) {
                ctx.uncontrolled_diffs.push_back(label);
            }
        }
    };

    const std::string lc_a = launch_context_short_id(a.probes.launch_context.kind);
    const std::string lc_b = launch_context_short_id(b.probes.launch_context.kind);
    const auto host_a = observed_program_id(a);
    const auto host_b = observed_program_id(b);
    const bool known_hosts = host_a.has_value() && host_b.has_value();
    add_item(tr(Str::EnvHostProgramId), host_a.value_or(tr(Str::ValUnknown)),
             host_b.value_or(tr(Str::ValUnknown)), known_hosts, !known_hosts);
    add_item(tr(Str::RowLaunchContext), lc_a, lc_b, true, false);

    const std::string pid_a = format_program_id_summary(a.probes);
    const std::string pid_b = format_program_id_summary(b.probes);
    add_item("Title / Program ID", pid_a, pid_b, true, false);
    if (a.probes.launch_context.kind == LaunchContextKind::Ns1Compat ||
        b.probes.launch_context.kind == LaunchContextKind::Ns1Compat) {
        ctx.title_scope_note =
            "NS1 compatibility results are title-specific (Program ID policy); do not generalize from one NS1 title";
    }

    const std::string mode_a = std::string(operation_mode_label(a.environment.operation_mode)) + "/" +
                               performance_mode_label(a.environment.performance_mode);
    const std::string mode_b = std::string(operation_mode_label(b.environment.operation_mode)) + "/" +
                               performance_mode_label(b.environment.performance_mode);
    add_item(tr(Str::EnvModePerf), mode_a, mode_b, true, false);

    add_item(tr(Str::EnvFirmware),
             format_fw_summary(a.environment, a.probes),
             format_fw_summary(b.environment, b.probes),
             false,
             true);
    const bool different_driver_version =
        a.probes.gpu_capabilities && b.probes.gpu_capabilities &&
        a.probes.gpu_capabilities->driver_version != b.probes.gpu_capabilities->driver_version;
    add_item(tr(Str::EnvDriverGpu),
             format_driver_summary(a.probes),
             format_driver_summary(b.probes),
             false,
             true,
             different_driver_version);
    add_item(tr(Str::EnvSdkBuild),
             format_sdk_summary(a.build_info),
             format_sdk_summary(b.build_info),
             false,
             true,
             a.build_info != b.build_info);
    add_item(tr(Str::EnvClocks),
             format_clocks_summary(a.probes),
             format_clocks_summary(b.probes),
             false,
             true);
    const auto core_mask = [](const SystemProbeSnapshot& p) {
        return p.allowed_core_mask.ok() ? format_hex64(*p.allowed_core_mask.value) : tr(Str::ValUnknown);
    };
    const auto memory_budget = [](const SystemProbeSnapshot& p) {
        return p.total_memory_bytes.ok() ? format_bytes_mib(*p.total_memory_bytes.value) : tr(Str::ValUnknown);
    };
    const auto perf_config = [](const SystemProbeSnapshot& p) {
        return p.performance_config.ok() ? format_hex32(*p.performance_config.value) : tr(Str::ValUnknown);
    };
    const auto temperature = [](const SystemProbeSnapshot& p) {
        return p.soc_temp_mc.ok() ? format_temp_mc(*p.soc_temp_mc.value) : tr(Str::ValUnknown);
    };
    add_item(tr(Str::EnvCpuMask), core_mask(a.probes), core_mask(b.probes), true, false);
    add_item(tr(Str::EnvMemBudget), memory_budget(a.probes), memory_budget(b.probes), true, false);
    add_item(tr(Str::EnvPerfConfig), perf_config(a.probes), perf_config(b.probes), false, true);
    add_item(tr(Str::EnvSocTemp), temperature(a.probes), temperature(b.probes), false, true);
    add_item(tr(Str::EnvProfileStatus),
             std::string(run_profile_id(a.profile)) + " (" + run_status_id(a.status) + ")",
             std::string(run_profile_id(b.profile)) + " (" + run_status_id(b.status) + ")",
             false,
             false);

    if (a.environment.environment_changed || b.environment.environment_changed) {
        ctx.uncontrolled_diffs.push_back("environment_changed");
    }

    const bool has_intent = !ctx.intentional_axes.empty();
    const bool has_uncontrolled = !ctx.uncontrolled_diffs.empty();
    if (has_intent && has_uncontrolled) {
        ctx.experiment_class = ComparisonExperimentClass::CrossContextWithUncontrolledDiffs;
    } else if (has_intent) {
        ctx.experiment_class = ComparisonExperimentClass::IntentionalCrossContext;
    } else if (has_uncontrolled) {
        ctx.experiment_class = ComparisonExperimentClass::UncontrolledDifferences;
    } else {
        ctx.experiment_class = ComparisonExperimentClass::Controlled;
    }
    ctx.classification_label = experiment_class_label(ctx.experiment_class);
    ctx.attribution_note = tr(Str::CmpAttribution);
    return ctx;
}

void collect_mismatch_reasons(const BenchmarkReport& rep_a,
                              const BenchmarkReport& rep_b,
                              const WorkloadResult& a,
                              const WorkloadResult& b,
                              std::vector<std::string>& reasons) {
    if (rep_a.environment.environment_changed) {
        reasons.push_back("environment_changed in Run A");
    }
    if (rep_b.environment.environment_changed) {
        reasons.push_back("environment_changed in Run B");
    }
    if (a.status != SubtestStatus::Completed) {
        reasons.push_back(tr_fmt(Str::CmpRunStatus, {"A", subtest_status_id(a.status)}));
    }
    if (b.status != SubtestStatus::Completed) {
        reasons.push_back(tr_fmt(Str::CmpRunStatus, {"B", subtest_status_id(b.status)}));
    }
    if (a.status == SubtestStatus::Completed && !a.comparable) {
        reasons.push_back(tr_fmt(Str::CmpNonComparable, {"A"}));
    }
    if (b.status == SubtestStatus::Completed && !b.comparable) {
        reasons.push_back(tr_fmt(Str::CmpNonComparable, {"B"}));
    }

    if (a.workload_version != b.workload_version) {
        reasons.push_back("workload_version (" + a.workload_version + " vs " + b.workload_version + ")");
    }
    if (a.dataset_digest != b.dataset_digest) {
        reasons.push_back("dataset_digest");
    }
    if (a.resolution != b.resolution) {
        reasons.push_back("resolution (" + a.resolution.value_or("none") + " vs " +
                          b.resolution.value_or("none") + ")");
    }
    if (a.precision != b.precision) {
        reasons.push_back("precision (" + a.precision + " vs " + b.precision + ")");
    }
    if (a.backend != b.backend) {
        reasons.push_back("backend (" + a.backend + " vs " + b.backend + ")");
    }
    if (a.timing_method != b.timing_method) {
        reasons.push_back("timing_method (" + a.timing_method + " vs " + b.timing_method + ")");
    }
    if (a.profile != b.profile) {
        reasons.push_back(std::string("profile (") + run_profile_id(a.profile) + " vs " +
                          run_profile_id(b.profile) + ")");
    }
    if (a.workload_mode != b.workload_mode) {
        reasons.push_back("workload_mode (" + a.workload_mode + " vs " + b.workload_mode + ")");
    } else if (a.workload_mode != "max_permitted_cores" && a.thread_count != b.thread_count) {
        reasons.push_back("thread_count (" + std::to_string(a.thread_count) + "T vs " +
                          std::to_string(b.thread_count) + "T)");
    }
    if (a.metrics.unit != b.metrics.unit || a.metrics.work_unit != b.metrics.work_unit) {
        reasons.push_back("measurement_definition (" + a.metrics.unit + "/" + a.metrics.work_unit +
                          " vs " + b.metrics.unit + "/" + b.metrics.work_unit + ")");
    }

    if (a.memory_meta.has_value() != b.memory_meta.has_value()) {
        reasons.push_back("memory_meta presence");
    } else if (a.memory_meta.has_value() && b.memory_meta.has_value()) {
        if (a.memory_meta->working_set_bytes != b.memory_meta->working_set_bytes ||
            a.memory_meta->access_pattern != b.memory_meta->access_pattern) {
            reasons.push_back("memory working_set/access_pattern");
        }
    }

    if (a.graphics_meta.has_value() != b.graphics_meta.has_value()) {
        reasons.push_back("graphics_meta presence");
    } else if (a.graphics_meta.has_value() && b.graphics_meta.has_value()) {
        const auto& ga = *a.graphics_meta;
        const auto& gb = *b.graphics_meta;
        if (ga.width != gb.width || ga.height != gb.height ||
            ga.sample_count_msaa != gb.sample_count_msaa ||
            ga.color_format != gb.color_format || ga.depth_format != gb.depth_format ||
            ga.presentation_mode != gb.presentation_mode ||
            ga.fps_basis != gb.fps_basis ||
            ga.vertex_shader_sha256 != gb.vertex_shader_sha256 ||
            ga.fragment_shader_sha256 != gb.fragment_shader_sha256) {
            reasons.push_back("graphics target definition");
        }
    }

    if (a.storage_meta.has_value() != b.storage_meta.has_value()) {
        reasons.push_back("storage_meta presence");
    } else if (a.storage_meta.has_value() && b.storage_meta.has_value()) {
        const auto& sa = *a.storage_meta;
        const auto& sb = *b.storage_meta;
        if (sa.io_path != sb.io_path) {
            reasons.push_back("storage io_path (" + sa.io_path + " vs " + sb.io_path + ")");
        }
        if (sa.fsync != sb.fsync || sa.presized != sb.presized) {
            reasons.push_back("storage fsync/presized semantics");
        }
        if (sa.block_size_bytes != sb.block_size_bytes || sa.dataset_bytes != sb.dataset_bytes) {
            reasons.push_back("storage block_size/dataset_bytes");
        }
    }

    if (a.stress_meta.has_value() != b.stress_meta.has_value()) {
        reasons.push_back("stress_meta presence");
    } else if (a.stress_meta.has_value() && b.stress_meta.has_value()) {
        if (a.stress_meta->preset_seconds != b.stress_meta->preset_seconds) {
            reasons.push_back("stress preset duration");
        }
        if (a.stress_meta->thermal_sensor_monitored != b.stress_meta->thermal_sensor_monitored) {
            reasons.push_back("stress thermal sensor monitoring");
        }
    }

    const auto affinity_invalid = [](const AffinityReport& af) {
        return af.error.has_value() || (af.pin_requested && !af.pin_succeeded);
    };
    if (affinity_invalid(a.affinity) || affinity_invalid(b.affinity)) {
        reasons.push_back("invalid affinity");
    }
}

bool known_generation(const std::string& generation) noexcept {
    return generation == "ns1" || generation == "ns2";
}

void push_host_item(ReportComparison& cmp, SubtestComparison item) {
    if (item.status == ComparisonStatus::Comparable) {
        ++cmp.comparable_count;
    } else if (item.status == ComparisonStatus::MissingInA ||
               item.status == ComparisonStatus::MissingInB) {
        ++cmp.missing_count;
    } else {
        ++cmp.incomparable_count;
    }
    cmp.items.push_back(std::move(item));
}

bool known_capability_status(std::string_view status) noexcept {
    return status == "ok" || status == "not_tested" || status == "unsupported" ||
           status == "unavailable" || status == "failed" || status == "cancelled" ||
           status == "integrity_failed";
}

bool absent_probe(const ProbeValue<std::uint64_t>& probe) noexcept {
    return probe.source.empty() && !probe.ok();
}

bool absent_probe(const ProbeValue<std::uint32_t>& probe) noexcept {
    return probe.source.empty() && !probe.ok();
}

std::optional<std::uint64_t> remaining_budget(const HostSnapshot& snap) {
    if (snap.physical_memory_remaining_bytes.ok()) {
        return *snap.physical_memory_remaining_bytes.value;
    }
    if (!absent_probe(snap.physical_memory_remaining_bytes) ||
        !snap.physical_memory_bytes.ok() || !snap.physical_memory_used_bytes.ok()) {
        return std::nullopt;
    }
    const std::uint64_t total = *snap.physical_memory_bytes.value;
    const std::uint64_t used = *snap.physical_memory_used_bytes.value;
    if (used > total) {
        return std::nullopt;
    }
    return total - used;
}

std::optional<std::uint64_t> observed_core_count(const HostSnapshot& snap) {
    if (snap.core_count.ok()) {
        return *snap.core_count.value;
    }
    if (!absent_probe(snap.core_count) || !snap.core_mask.ok()) {
        return std::nullopt;
    }
    return popcount64(*snap.core_mask.value);
}

std::optional<std::uint64_t> complete_space_value(const HostAddressSpace& space,
                                                 const std::optional<std::uint64_t>& value) {
    if (space.status != ProbeStatus::Ok || !space.probe_complete) {
        return std::nullopt;
    }
    return value;
}

std::optional<std::uint64_t> tested_allocation_bytes(const HostAllocationCapability& cap) {
    if (cap.largest_verified_bytes) {
        return cap.largest_verified_bytes;
    }
    return cap.status == AllocationCapabilityStatus::Ok ? cap.mapped_bytes : std::nullopt;
}

std::string hen_observation(std::string_view identity) {
    // Older reports included the runtime PID and initialization Result in this field.
    if (identity.starts_with("pid=")) {
        const auto pos = identity.find(" protocol=");
        if (pos != std::string_view::npos) {
            const auto end = identity.find(' ', pos + 1U);
            return "kaihen" + std::string(identity.substr(pos, end - pos));
        }
    }
    return std::string(identity);
}

std::string probe_state(ProbeStatus status) {
    switch (status) {
        case ProbeStatus::Ok: return "ok";
        case ProbeStatus::Unavailable: return "unavailable";
        case ProbeStatus::Unsupported: return "unsupported";
        case ProbeStatus::Failed: return "failed";
    }
    return "unknown";
}

void append_host_profile_items(const BenchmarkReport& report_a,
                               const BenchmarkReport& report_b,
                               ReportComparison& cmp) {
    if (!report_a.host_profile && !report_b.host_profile) {
        return;
    }
    if (!report_a.host_profile || !report_b.host_profile) {
        SubtestComparison item{};
        item.test_id = "host_profile";
        item.display_name = tr(Str::PageHostProfile);
        item.suite = "host_profile";
        item.unit = "profile";
        item.direction = MetricDirection::Neutral;
        item.status = report_a.host_profile ? ComparisonStatus::MissingInB : ComparisonStatus::MissingInA;
        item.mismatch_reasons.push_back("missing profile");
        item.summary_line = report_a.host_profile ? "Missing in candidate" : "Missing in baseline";
        push_host_item(cmp, std::move(item));
        return;
    }

    const auto& a = *report_a.host_profile;
    const auto& b = *report_b.host_profile;
    KeyScratch keys;
    const auto row = [&](std::string_view id, std::string name, std::string unit,
                         std::string left, std::string right, std::string status_a,
                         std::string status_b, std::string reason = {}, std::string note = {}) {
        SubtestComparison item{};
        const std::string_view prefixed = keys.join("host_profile.", id);
        item.test_id.assign(prefixed);
        item.display_name = std::move(name);
        item.suite = "host_profile";
        item.unit = std::move(unit);
        item.direction = MetricDirection::Neutral;
        item.observed_a = std::move(left);
        item.observed_b = std::move(right);
        item.observation_status_a = std::move(status_a);
        item.observation_status_b = std::move(status_b);
        item.observation_note = std::move(note);
        if (reason.empty()) {
            item.status = ComparisonStatus::Comparable;
            item.observation_differs = item.unit == "status"
                ? item.observation_status_a != item.observation_status_b : item.observed_a != item.observed_b;
        } else {
            item.mismatch_reasons.push_back(std::move(reason));
        }
        const auto display = [&](const std::string& value, const std::string& status) {
            if (value.empty()) {
                return status == "ok" && item.unit != "status" ? std::string("—") : status;
            }
            return status == "ok" ? value : value + " (" + status + ")";
        };
        item.summary_line = display(item.observed_a, item.observation_status_a) + " vs " +
                            display(item.observed_b, item.observation_status_b);
        if (item.unit != "id" && item.unit != "status" && item.unit != "bitmask") {
            item.summary_line += " " + item.unit;
        }
        if (!item.mismatch_reasons.empty()) {
            const auto& mismatch = item.mismatch_reasons.front();
            if (mismatch == "alignment or margin mismatch") {
                item.summary_line += std::string(" · ") + tr(Str::HostCmpAlignmentMismatch);
            } else if (mismatch == "alignment or margin unknown") {
                item.summary_line += std::string(" · ") + tr(Str::HostCmpAlignmentUnknown);
            }
        }
        if (!item.observation_note.empty()) {
            item.summary_line += " · ";
            if (item.observation_note == "HEN build unverified") {
                item.summary_line += tr(Str::HostCmpHenUnverified);
            } else if (item.observation_note == "Page readback failed in one or both runs") {
                item.summary_line += tr(Str::HostRowAllocationIntegrity);
            } else {
                item.summary_line += item.observation_note;
            }
        }
        return item;
    };
    const auto text = [&](const char* id, const char* name, std::string left, std::string right,
                          const std::string& status_a, const std::string& status_b,
                          std::string reason = {}, std::string note = {}) {
        if (reason.empty() && (status_a != "ok" || status_b != "ok" ||
                               left.empty() || right.empty() || left == "unknown" || right == "unknown")) {
            reason = "unknown probe";
        }
        push_host_item(cmp, row(id, name, "id", std::move(left), std::move(right), status_a, status_b,
                                std::move(reason), std::move(note)));
    };
    const auto state = [&](const char* id, const char* name, const std::string& left, const std::string& right) {
        push_host_item(cmp, row(id, name, "status", "", "", left, right,
                                known_capability_status(left) && known_capability_status(right)
                                    ? "" : "unknown probe"));
    };
    const auto measure = [&](std::string_view id, std::string_view name, const char* unit,
                             auto left, auto right, std::string status_a, std::string status_b,
                             std::string reason = {}, std::string note = {}) {
        if (reason.empty() && (!left || !right)) {
            reason = "unknown probe";
        }
        const bool bitset = std::string_view(unit) == "bitmask";
        const auto display = [&](auto value) -> std::string {
            if (!value) return {};
            return bitset ? format_hex64(static_cast<std::uint64_t>(*value)) : std::to_string(*value);
        };
        if (bitset && left && right && *left != *right) {
            const auto removed = static_cast<std::uint64_t>(*left & ~*right);
            const auto added = static_cast<std::uint64_t>(*right & ~*left);
            note = "-" + format_hex64(removed) + " +" + format_hex64(added);
        }
        auto item = row(id, std::string(name), unit, display(left), display(right),
                        std::move(status_a), std::move(status_b), std::move(reason), std::move(note));
        if (!bitset) {
            if (left) item.value_a = static_cast<double>(*left);
            if (right) item.value_b = static_cast<double>(*right);
        }
        push_host_item(cmp, std::move(item));
    };
    const auto probe = [&](std::string_view id, std::string_view name, const char* unit, const auto& left, const auto& right) {
        measure(id, name, unit, left.ok() ? left.value : std::nullopt,
                right.ok() ? right.value : std::nullopt, probe_state(left.status), probe_state(right.status));
    };
    const auto derived = [&](std::string_view id, std::string_view name, const char* unit, auto left, auto right,
                             ProbeStatus status_a, ProbeStatus status_b) {
        measure(id, name, unit, left, right,
                left ? "ok" : probe_state(status_a), right ? "ok" : probe_state(status_b));
    };

    const auto id_a = observed_program_id(report_a);
    const auto id_b = observed_program_id(report_b);
    text("program_id", tr(Str::HostRowProgram), id_a.value_or(""), id_b.value_or(""),
         id_a ? "ok" : "unknown", id_b ? "ok" : "unknown");
    text("title_name", tr(Str::HostRowTitle), a.title_name, b.title_name, a.title_identity_status, b.title_identity_status);
    text("application_version", tr(Str::HostRowAppVersion), a.application_version, b.application_version,
         a.application_version_status, b.application_version_status);
    text("launch_context", tr(Str::HostRowLaunch), a.launch_context, b.launch_context,
         a.launch_context_status, b.launch_context_status);
    text("hos_version", tr(Str::HostRowHos), a.hos_version, b.hos_version, a.hos_version_status, b.hos_version_status);
    const auto hen_a = hen_observation(a.hen_identity);
    const auto hen_b = hen_observation(b.hen_identity);
    const bool hen_same_kind = (hen_a == "kaihen") == (hen_b == "kaihen");
    text("hen_identity", tr(Str::HostRowHen), hen_a, hen_b, a.hen_identity_status, b.hen_identity_status,
         hen_same_kind || a.hen_identity_status != "ok" || b.hen_identity_status != "ok"
             ? "" : "different HEN identity detail",
         "HEN build unverified");
    text("loader_identity", tr(Str::HostRowLoader), a.loader_identity, b.loader_identity,
         a.loader_identity_status, b.loader_identity_status);
    text("kaibench_build", tr(Str::HostRowBuild), a.kaibench_build_version, b.kaibench_build_version,
         a.kaibench_build_status, b.kaibench_build_status);
    state("donor_modules", tr(Str::HostRowDonor), a.donor_modules_status, b.donor_modules_status);
    state("bootstrap_entrypoint", tr(Str::HostRowBootstrap), a.bootstrap_entrypoint_status, b.bootstrap_entrypoint_status);
    const bool known_a = known_generation(a.console_generation);
    const bool known_b = known_generation(b.console_generation);
    text("generation", tr(Str::HostRowGeneration), a.console_generation, b.console_generation,
         known_a ? "ok" : "unknown", known_b ? "ok" : "unknown",
         !known_a || !known_b ? "generation unknown" :
         a.console_generation != b.console_generation ? "generation mismatch" : "");

    const auto add_snapshot = [&](const HostSnapshot& left, const HostSnapshot& right, bool startup) {
        const std::string prefix = startup ? "startup." : "";
        const std::string label = std::string(tr(startup ? Str::HostPhaseStartup : Str::HostPhasePostInit)) + " · ";
        const auto add_probe = [&](const char* id, const char* name, const char* unit, auto member) {
            probe(keys.join(prefix, id), keys.join(label, name), unit, left.*member, right.*member);
        };
        add_probe("physical_total", tr(Str::HostRowPhysical), "bytes", &HostSnapshot::physical_memory_bytes);
        add_probe("physical_used", tr(Str::HostRowUsed), "bytes", &HostSnapshot::physical_memory_used_bytes);
        derived(keys.join(prefix, "physical_remaining"), keys.join(label, tr(Str::HostRowRemaining)), "bytes",
                remaining_budget(left), remaining_budget(right),
                left.physical_memory_remaining_bytes.status, right.physical_memory_remaining_bytes.status);
        add_probe("non_system_total", tr(Str::HostRowNonSystem), "bytes", &HostSnapshot::non_system_memory_bytes);
        add_probe("non_system_used", tr(Str::HostRowNonSystemUsed), "bytes", &HostSnapshot::non_system_memory_used_bytes);
        add_probe("heap_override", tr(Str::HostRowHeapOverride), "bytes", &HostSnapshot::heap_override_bytes);
        add_probe("allocator_total", tr(Str::HostRowAllocatorTotal), "bytes", &HostSnapshot::allocator_total_bytes);
        add_probe("allocator_free", tr(Str::HostRowAllocator), "bytes", &HostSnapshot::allocator_free_bytes);
        if (!startup) {
            probe("kaibench_footprint", tr(Str::HostRowFootprint), "bytes", a.kaibench_footprint_bytes,
                  b.kaibench_footprint_bytes);
        }
        derived(keys.join(prefix, "core_count"), keys.join(label, tr(Str::HostRowCoreCount)), "count", observed_core_count(left),
                observed_core_count(right), left.core_count.status, right.core_count.status);
        add_probe("preferred_core", tr(Str::HostRowPreferred), "core_id", &HostSnapshot::preferred_core);
        add_probe("core_mask", tr(Str::HostRowCoreMask), "bitmask", &HostSnapshot::core_mask);
        add_probe("affinity_mask", tr(Str::HostRowAffinity), "bitmask", &HostSnapshot::affinity_mask);
        add_probe("priority_mask", tr(Str::HostRowPriority), "bitmask", &HostSnapshot::priority_mask);
        add_probe("free_threads", tr(Str::HostRowThreads), "count", &HostSnapshot::available_thread_count);
        add_probe("kernel_resource_limit", tr(Str::HostRowKernelLimit), "bytes", &HostSnapshot::kernel_resource_limit);
        add_probe("kernel_resource_used", tr(Str::HostRowKernelUsed), "bytes", &HostSnapshot::kernel_resource_used);

        const auto add_limit = [&](std::string_view id, std::string_view name, const char* unit,
                                   const HostKernelLimit& lhs, const HostKernelLimit& rhs) {
            probe(keys.join(prefix, id, "_limit"), keys.join(label, name, " · ", tr(Str::HostCmpLimit)), unit, lhs.limit, rhs.limit);
            probe(keys.join(prefix, id, "_current"), keys.join(label, name, " · ", tr(Str::HostCmpCurrent)), unit, lhs.current, rhs.current);
        };
        add_limit("thread", tr(Str::HostCmpThreads), "count", left.thread_limit, right.thread_limit);
        add_limit("event", tr(Str::HostCmpEvents), "count", left.event_limit, right.event_limit);
        add_limit("transfer_memory", tr(Str::HostCmpTransfer), "count", left.transfer_memory_limit, right.transfer_memory_limit);
        add_limit("session", tr(Str::HostCmpSessions), "count", left.session_limit, right.session_limit);
        add_limit("memory", tr(Str::PageMemory), "bytes", left.memory_limit, right.memory_limit);

        const auto space = [&](const auto& lhs, const auto& rhs, std::string_view id, std::string_view name,
                               std::string largest, std::string aligned, bool known_parameters = true) {
            const auto add = [&](std::string_view key, std::string_view title, const char* unit,
                                 auto lv, auto rv, bool compare_alignment = false) {
                const auto status = [](const auto& value) {
                    return value.status == ProbeStatus::Ok && !value.probe_complete
                               ? std::string("incomplete") : probe_state(value.status);
                };
                const auto ls = status(lhs);
                const auto rs = status(rhs);
                const bool compatible = lhs.alignment_bytes == rhs.alignment_bytes &&
                                        lhs.margin_bytes == rhs.margin_bytes;
                std::string reason;
                if (compare_alignment && lv && rv && ls == "ok" && rs == "ok") {
                    if (!known_parameters) {
                        reason = "alignment or margin unknown";
                    } else if (!compatible) {
                        reason = "alignment or margin mismatch";
                    }
                }
                measure(keys.join(prefix, key), keys.join(label, title), unit, ls == "ok" ? lv : std::nullopt,
                        rs == "ok" ? rv : std::nullopt, ls, rs, std::move(reason));
            };
            add(keys.join(id, "_mapped"), keys.join(name, " · ", tr(Str::HostRowMapped)), "bytes", lhs.mapped_bytes, rhs.mapped_bytes);
            add(keys.join(id, "_unmapped"), keys.join(name, " · ", tr(Str::HostRowUnmappedTotal)), "bytes", lhs.unmapped_bytes, rhs.unmapped_bytes);
            add(std::string_view(largest), keys.join(name, " · ", tr(Str::HostRowUnmapped)), "bytes",
                lhs.largest_contiguous_unmapped_bytes, rhs.largest_contiguous_unmapped_bytes);
            add(std::string_view(aligned), keys.join(name, " · ", tr(Str::HostRowAligned)), "bytes",
                lhs.aligned_free_span_bytes, rhs.aligned_free_span_bytes, true);
            add(keys.join(id, "_free_spans"), keys.join(name, " · ", tr(Str::HostCmpFreeSpans)), "count", lhs.unmapped_span_count, rhs.unmapped_span_count);
        };
        const auto& la = left.address_space;
        const auto& ra = right.address_space;
        derived(keys.join(prefix, "process_total"), keys.join(label, tr(Str::HostRegionProcess), " · ", tr(Str::HostRowSize)), "bytes",
                complete_space_value(la, la.total_bytes), complete_space_value(ra, ra.total_bytes),
                la.status, ra.status);
        space(la, ra, "process", tr(Str::HostRegionProcess), std::string("largest_unmapped"), std::string("aligned_free"));
        const auto region = [&](std::string_view id, std::string_view name, const HostVirtualRegion& lhs,
                                const HostVirtualRegion& rhs) {
            measure(keys.join(prefix, id, "_size"), keys.join(label, name, " · ", tr(Str::HostRowSize)), "bytes", lhs.size, rhs.size,
                    probe_state(lhs.status), probe_state(rhs.status));
            space(lhs, rhs, id, name, std::string(keys.join(id, "_largest")), std::string(keys.join(id, "_aligned")),
                  lhs.alignment_parameters_known && rhs.alignment_parameters_known);
        };
        region("stack", tr(Str::HostRegionStack), left.stack, right.stack);
        region("alias", tr(Str::HostRegionAlias), left.alias, right.alias);
        region("heap", tr(Str::HostRegionHeap), left.heap, right.heap);
        region("aslr", tr(Str::HostRegionAslr), left.aslr, right.aslr);
    };
    add_snapshot(a.post_init, b.post_init, false);
    add_snapshot(a.startup, b.startup, true);

    const auto& ga = a.graphics;
    const auto& gb = b.graphics;
    const auto add_graphics = [&](const char* id, const char* name, auto member,
                                  const std::string& sa, const std::string& sb) {
        measure(id, name, "bytes", sa == "ok" ? ga.*member : std::nullopt,
                sb == "ok" ? gb.*member : std::nullopt, sa, sb);
    };
    add_graphics("gpu_device_local", tr(Str::HostCmpGpuCapacity), &HostGraphicsObservation::device_local_bytes,
                 ga.vulkan_status, gb.vulkan_status);
    add_graphics("gpu_device_local_budget", tr(Str::HostCmpGpuBudget),
                 &HostGraphicsObservation::device_local_budget_bytes, ga.memory_budget_status, gb.memory_budget_status);

    const auto ca = a.allocation_capability.value_or(HostAllocationCapability{});
    const auto cb = b.allocation_capability.value_or(HostAllocationCapability{});
    const std::string sa = allocation_capability_status_id(ca.status);
    const std::string sb = allocation_capability_status_id(cb.status);
    const auto alloc = [&](const char* id, const char* name, auto left, auto right,
                           std::string note = {}) {
        measure(id, name, "bytes", left, right, sa, sb, {}, std::move(note));
    };
    alloc("largest_tested_allocation", tr(Str::HostRowLargestTested), tested_allocation_bytes(ca),
          tested_allocation_bytes(cb), sa == "integrity_failed" || sb == "integrity_failed"
                                           ? "Page readback failed in one or both runs" : "");
    alloc("largest_reserved_allocation", tr(Str::HostRowAllocationReserved),
          ca.largest_reserved_bytes, cb.largest_reserved_bytes);
    alloc("allocation_last_attempt", tr(Str::HostRowAllocationAttempt), ca.last_attempted_bytes, cb.last_attempted_bytes);
    alloc("allocation_requested_ceiling", tr(Str::HostRowAllocationCeiling), ca.requested_bytes, cb.requested_bytes);
    alloc("allocation_preflight_ceiling", tr(Str::HostRowPreflightCeiling),
          ca.preflight_ceiling_bytes, cb.preflight_ceiling_bytes);
    alloc("allocation_alignment", tr(Str::HostRowAlignment),
          ca.alignment_bytes != 0U ? std::make_optional(ca.alignment_bytes) : std::nullopt,
          cb.alignment_bytes != 0U ? std::make_optional(cb.alignment_bytes) : std::nullopt);
    alloc("allocation_safety_reserve", tr(Str::HostCmpReserve), ca.safety_reserve_bytes, cb.safety_reserve_bytes);
    alloc("allocation_pool_reserve", tr(Str::HostCmpPoolReserve),
          ca.alignment_pool_safety_reserve_bytes, cb.alignment_pool_safety_reserve_bytes);
    text("allocation_stop_reason", tr(Str::HostCmpStop), ca.stop_reason, cb.stop_reason, "ok", "ok");
    state("allocation_status", tr(Str::HostRowAllocation), sa, sb);
    state("vulkan", tr(Str::HostRowVulkan), ga.vulkan_status, gb.vulkan_status);
    state("egl_gles", tr(Str::HostRowEgl), ga.egl_gles_status, gb.egl_gles_status);
    state("jit", tr(Str::HostRowJit), ga.jit_status, gb.jit_status);
    state("video_decoder", tr(Str::HostRowVideo), ga.video_decoder_status, gb.video_decoder_status);
}

std::string join_reasons(const std::vector<std::string>& reasons) {
    std::string out;
    for (std::size_t i = 0; i < reasons.size(); ++i) {
        if (i > 0U) {
            out += "; ";
        }
        out += reasons[i];
    }
    return out;
}

}  // namespace

MetricDirection metric_direction_for_unit(const std::string& unit) noexcept {
    if (unit == "ns" || unit == "us" || unit == "ms") {
        return MetricDirection::LowerIsBetter;
    }
    return MetricDirection::HigherIsBetter;
}

const char* experiment_class_label(ComparisonExperimentClass c) noexcept {
    switch (c) {
        case ComparisonExperimentClass::Controlled:
            return tr(Str::ExpControlled);
        case ComparisonExperimentClass::IntentionalCrossContext:
            return tr(Str::ExpIntentional);
        case ComparisonExperimentClass::CrossContextWithUncontrolledDiffs:
            return tr(Str::ExpCrossUncontrolled);
        case ComparisonExperimentClass::UncontrolledDifferences:
            return tr(Str::ExpUncontrolled);
    }
    return tr(Str::ExpControlled);
}

ReportComparison compare_reports(const BenchmarkReport& report_a,
                                 const BenchmarkReport& report_b) {
    ReportComparison cmp{};
    cmp.run_id_a = report_a.run_id;
    cmp.run_id_b = report_b.run_id;
    cmp.publishes_category_score = false;
    cmp.context = build_context_summary(report_a, report_b);

    std::unordered_map<std::string_view, const WorkloadResult*> map_b;
    map_b.reserve(report_b.results.size() * 2U + 1U);
    std::vector<const WorkloadResult*> ordered_b_only;
    for (const auto& rb : report_b.results) {
        map_b.emplace(std::string_view(rb.test_id), &rb);
    }

    std::unordered_set<std::string_view> seen_in_a;
    seen_in_a.reserve(report_a.results.size() * 2U + 1U);
    for (const auto& ra : report_a.results) {
        seen_in_a.insert(std::string_view(ra.test_id));
        const auto it = map_b.find(std::string_view(ra.test_id));
        if (it == map_b.end()) {
            SubtestComparison item{};
            item.test_id = ra.test_id;
            item.display_name = ra.display_name.empty() ? ra.test_id : ra.display_name;
            item.suite = ra.suite;
            item.unit = ra.metrics.unit;
            item.direction = metric_direction_for_unit(ra.metrics.unit);
            item.status = ComparisonStatus::MissingInB;
            item.value_a = ra.metrics.median_value;
            item.thread_count_a = ra.thread_count;
            item.workload_mode_a = ra.workload_mode;
            item.timing_method_a = ra.timing_method;
            item.mismatch_reasons.push_back(tr(Str::CmpMissingB));
            item.summary_line = tr_fmt(Str::CmpIncomparable, {tr(Str::CmpMissingB)});
            ++cmp.missing_count;
            cmp.items.push_back(std::move(item));
            continue;
        }

        const WorkloadResult& rb = *it->second;
        SubtestComparison item{};
        item.test_id = ra.test_id;
        item.display_name = ra.display_name.empty() ? rb.display_name : ra.display_name;
        if (item.display_name.empty()) {
            item.display_name = ra.test_id;
        }
        item.suite = ra.suite;
        item.unit = ra.metrics.unit;
        item.direction = metric_direction_for_unit(ra.metrics.unit);
        item.value_a = ra.metrics.median_value;
        item.value_b = rb.metrics.median_value;
        item.cv_percent_a = ra.metrics.cv_percent;
        item.cv_percent_b = rb.metrics.cv_percent;
        item.thread_count_a = ra.thread_count;
        item.thread_count_b = rb.thread_count;
        item.workload_mode_a = ra.workload_mode;
        item.workload_mode_b = rb.workload_mode;
        item.timing_method_a = ra.timing_method;
        item.timing_method_b = rb.timing_method;

        collect_mismatch_reasons(report_a, report_b, ra, rb, item.mismatch_reasons);

        const bool values_finite =
            item.value_a.has_value() && item.value_b.has_value() &&
            std::isfinite(*item.value_a) && std::isfinite(*item.value_b);
        if (item.mismatch_reasons.empty()) {
            if (!values_finite) {
                item.mismatch_reasons.push_back(tr(Str::CmpMissingValue));
            } else if (*item.value_b <= 0.0 ||
                       (item.direction == MetricDirection::LowerIsBetter && *item.value_a <= 0.0)) {
                item.mismatch_reasons.push_back(tr(Str::CmpInvalidDenominator));
            }
        }

        if (!item.mismatch_reasons.empty()) {
            item.status = ComparisonStatus::Incomparable;
            item.summary_line = tr_fmt(Str::CmpIncomparable, {join_reasons(item.mismatch_reasons)});
            ++cmp.incomparable_count;
            cmp.items.push_back(std::move(item));
            continue;
        }

        const double va = *item.value_a;
        const double vb = *item.value_b;
        const double delta = va - vb;
        const double ratio = (item.direction == MetricDirection::LowerIsBetter) ? (vb / va) : (va / vb);
        const double raw_pct = ((va - vb) / vb) * 100.0;
        const double gain_pct = (ratio - 1.0) * 100.0;

        if (!std::isfinite(delta) || !std::isfinite(ratio) ||
            !std::isfinite(raw_pct) || !std::isfinite(gain_pct)) {
            item.status = ComparisonStatus::Incomparable;
            item.mismatch_reasons.push_back(tr(Str::CmpNonFinite));
            item.summary_line = tr_fmt(Str::CmpIncomparable, {tr(Str::CmpNonFinite)});
            ++cmp.incomparable_count;
            cmp.items.push_back(std::move(item));
            continue;
        }

        item.status = ComparisonStatus::Comparable;
        item.signed_delta = delta;
        item.b_normalized_ratio = ratio;
        item.raw_percent_delta = raw_pct;
        item.normalized_gain_percent = gain_pct;

        const std::string dir_lbl = tr(item.direction == MetricDirection::LowerIsBetter
                                           ? Str::CmpLowerBetter
                                           : Str::CmpHigherBetter);
        std::string thread_tag;
        if (ra.workload_mode == "max_permitted_cores" && ra.thread_count != rb.thread_count) {
            thread_tag = " [" + std::to_string(ra.thread_count) + "T vs " +
                         std::to_string(rb.thread_count) + "T]";
        }
        item.summary_line = "A " + format_double_2(va) + " vs B " + format_double_2(vb) + " " +
                            item.unit + " | " + format_signed_2(delta) + " " + item.unit +
                            " | " + format_double_2(ratio) + "x (" +
                            format_signed_pct_1(gain_pct) + ", " + dir_lbl + ")" + thread_tag;

        ++cmp.comparable_count;
        cmp.items.push_back(std::move(item));
    }

    for (const auto& rb : report_b.results) {
        if (seen_in_a.find(std::string_view(rb.test_id)) == seen_in_a.end()) {
            SubtestComparison item{};
            item.test_id = rb.test_id;
            item.display_name = rb.display_name.empty() ? rb.test_id : rb.display_name;
            item.suite = rb.suite;
            item.unit = rb.metrics.unit;
            item.direction = metric_direction_for_unit(rb.metrics.unit);
            item.status = ComparisonStatus::MissingInA;
            item.value_b = rb.metrics.median_value;
            item.thread_count_b = rb.thread_count;
            item.workload_mode_b = rb.workload_mode;
            item.timing_method_b = rb.timing_method;
            item.mismatch_reasons.push_back(tr(Str::CmpMissingA));
            item.summary_line = tr_fmt(Str::CmpIncomparable, {tr(Str::CmpMissingA)});
            ++cmp.missing_count;
            cmp.items.push_back(std::move(item));
        }
    }

    append_host_profile_items(report_a, report_b, cmp);
    return cmp;
}

}  // namespace kaibench::report
