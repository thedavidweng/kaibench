#include "report/json_v1.hpp"
#include "report/json_dom.hpp"

#include <cmath>
#include <set>
#include <string>

namespace kaibench::report {

using namespace kaibench::bench;
using namespace kaibench::platform;

namespace {

using namespace detail;

bool known_host_capability_status(const std::string& status) noexcept {
    return status == "ok" || status == "not_tested" || status == "unsupported" ||
           status == "unavailable" || status == "failed" || status == "cancelled" ||
           status == "integrity_failed" || status == "unknown";
}

bool complete_host_region(const HostVirtualRegion& region, const char* name, std::string& error_out) {
    if (region.status != ProbeStatus::Ok) {
        return true;
    }
    if (!region.probe_complete || !region.base.has_value() || !region.size.has_value() ||
        !region.mapped_bytes.has_value() || !region.unmapped_bytes.has_value() ||
        !region.largest_contiguous_unmapped_bytes.has_value() ||
        !region.aligned_free_span_bytes.has_value() || !region.unmapped_span_count.has_value()) {
        error_out = std::string("Complete host region is missing measurements: ") + name;
        return false;
    }
    return true;
}

bool complete_host_space(const HostAddressSpace& space, const char* name, std::string& error_out) {
    if (space.status != ProbeStatus::Ok) {
        return true;
    }
    if (!space.probe_complete || !space.total_bytes.has_value() || !space.mapped_bytes.has_value() ||
        !space.unmapped_bytes.has_value() || !space.largest_contiguous_unmapped_bytes.has_value() ||
        !space.aligned_free_span_bytes.has_value() || !space.unmapped_span_count.has_value()) {
        error_out = std::string("Complete address space is missing measurements: ") + name;
        return false;
    }
    return true;
}

bool validate_host_snapshot_v2(const HostSnapshot& snap, const char* name, std::string& error_out) {
    return complete_host_region(snap.stack, (std::string(name) + ".stack").c_str(), error_out) &&
           complete_host_region(snap.alias, (std::string(name) + ".alias").c_str(), error_out) &&
           complete_host_region(snap.heap, (std::string(name) + ".heap").c_str(), error_out) &&
           complete_host_region(snap.aslr, (std::string(name) + ".aslr").c_str(), error_out) &&
           complete_host_space(snap.address_space, (std::string(name) + ".address_space").c_str(), error_out);
}

bool validate_host_profile_semantics(const HostProfile& profile, std::string& error_out) {
    if (profile.profile_version != "1" && profile.profile_version != "2") {
        error_out = "host_profile.profile_version must be \"1\" or \"2\"";
        return false;
    }
    if (profile.allocation_capability.has_value()) {
        const HostAllocationCapability& cap = *profile.allocation_capability;
        const bool not_tested = cap.status == AllocationCapabilityStatus::NotTested;
        if (cap.tested == not_tested) {
            error_out = "allocation_capability.tested is false only when status is not_tested";
            return false;
        }
        if (cap.status == AllocationCapabilityStatus::Ok && !cap.largest_verified_bytes.has_value() &&
            !cap.mapped_bytes.has_value()) {
            error_out = "allocation_capability status ok requires a verified size";
            return false;
        }
    }
    if (profile.profile_version != "2") {
        return true;
    }
    if (!validate_host_snapshot_v2(profile.startup, "startup", error_out) ||
        !validate_host_snapshot_v2(profile.post_init, "post_init", error_out)) {
        return false;
    }
    for (std::size_t i = 0U; i < profile.later_snapshots.size(); ++i) {
        if (!validate_host_snapshot_v2(profile.later_snapshots[i], "later_snapshot", error_out)) {
            return false;
        }
    }
    const HostGraphicsObservation& graphics = profile.graphics;
    if (!known_host_capability_status(graphics.vulkan_status) ||
        !known_host_capability_status(graphics.egl_gles_status) ||
        !known_host_capability_status(graphics.jit_status) ||
        !known_host_capability_status(graphics.video_decoder_status) ||
        !known_host_capability_status(graphics.memory_budget_status)) {
        error_out = "host_profile.graphics status is not a known capability state";
        return false;
    }
    return true;
}

}  // namespace

bool validate_report_semantics(const BenchmarkReport& report,
                               std::string& error_out,
                               const ReportValidationOptions& options) {
    if (report.schema_version != "1.0") {
        error_out = "Unsupported schema_version: " + report.schema_version;
        return false;
    }
    if (report.run_id.empty()) {
        error_out = "Report run_id cannot be empty";
        return false;
    }
    if (!is_valid_report_suite(report.suite)) {
        error_out = "Invalid report suite: " + report.suite;
        return false;
    }
    if (report.finished_at_ns < report.started_at_ns) {
        error_out = "finished_at_ns cannot precede started_at_ns";
        return false;
    }
    if (!is_valid_iso_utc(report.created_at_utc)) {
        error_out = "created_at_utc must be valid ISO-8601 UTC timestamp";
        return false;
    }

    const bool is_fixture_id = report.run_id.rfind("fixture-", 0) == 0;
    if (options.require_real_run_provenance) {
        if (is_fixture_id) {
            error_out = "Real report cannot use fixture-* run_id";
            return false;
        }
        if (report.run_id.rfind("kb-", 0) != 0) {
            error_out = "Real report run_id must start with 'kb-'";
            return false;
        }
        if (report.build_info.target.empty() || report.build_info.compiler.empty()) {
            error_out = "Real report must populate build_info.target and build_info.compiler";
            return false;
        }
        if (report.probes.loader_info == "synthetic_host_fixture") {
            error_out = "Real report cannot claim synthetic_host_fixture loader_info";
            return false;
        }
        for (const auto& ev : report.probes.launch_context.evidence) {
            if (ev.rfind("synthetic_fixture", 0) == 0) {
                error_out = "Real report cannot contain synthetic_fixture evidence";
                return false;
            }
        }
    }

    // Probe invariants
    const bool no_fixture_src = options.require_real_run_provenance;
    if (!validate_probe_value_invariant(report.probes.program_id, "program_id", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.is_application, "is_application", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.firmware_version, "firmware_version", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.total_memory_bytes, "total_memory_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.used_memory_bytes, "used_memory_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.remaining_memory_bytes, "remaining_memory_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.total_non_system_memory_bytes, "total_non_system_memory_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.used_non_system_memory_bytes, "used_non_system_memory_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.address_space_size_bytes, "address_space_size_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.heap_region_size_bytes, "heap_region_size_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.heap_override_size_bytes, "heap_override_size_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.allocator_total_bytes, "allocator_total_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.allocator_used_bytes, "allocator_used_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.allocator_free_bytes, "allocator_free_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.allocator_largest_free_block_bytes, "allocator_largest_free_block_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.resource_limit_memory_bytes, "resource_limit_memory_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.allowed_core_mask, "allowed_core_mask", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.observed_processor_id, "observed_processor_id", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.tick_freq_hz, "tick_freq_hz", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.cpu_clock_hz, "cpu_clock_hz", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.gpu_clock_hz, "gpu_clock_hz", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.emc_clock_hz, "emc_clock_hz", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.soc_temp_mc, "soc_temp_mc", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.pcb_temp_mc, "pcb_temp_mc", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.sd_total_bytes, "sd_total_bytes", no_fixture_src, error_out) ||
        !validate_probe_value_invariant(report.probes.sd_free_bytes, "sd_free_bytes", no_fixture_src, error_out)) {
        return false;
    }

    // Launch context unknown semantics
    const bool missing_required_lc_signals =
        !report.probes.program_id.ok() ||
        !report.probes.total_memory_bytes.ok() || *report.probes.total_memory_bytes.value == 0ULL ||
        !report.probes.allowed_core_mask.ok() || *report.probes.allowed_core_mask.value == 0ULL ||
        (report.probes.used_memory_bytes.ok() &&
         *report.probes.used_memory_bytes.value > *report.probes.total_memory_bytes.value);
    if (missing_required_lc_signals && report.probes.launch_context.kind != LaunchContextKind::Unknown) {
        error_out = "launch_context.kind must be 'unknown' when required identity/resource probes fail or conflict";
        return false;
    }
    if (report.probes.launch_context.kind != LaunchContextKind::Unknown &&
        report.probes.launch_context.evidence.empty()) {
        error_out = "Non-unknown launch_context must include supporting evidence";
        return false;
    }

    // Vulkan capability probe invariants
    if (report.probes.gpu_capabilities.has_value()) {
        const auto& vc = *report.probes.gpu_capabilities;
        if (!std::isfinite(vc.timestamp_period_ns) || vc.timestamp_period_ns < 0.0f) {
            error_out = "vulkan_capabilities.timestamp_period_ns must be finite and >= 0";
            return false;
        }
        if (vc.available && vc.device_count == 0U) {
            error_out = "Available Vulkan capability probe must report device_count >= 1";
            return false;
        }
        if (!vc.available && vc.init_result == 0 && !vc.fatal_error.has_value()) {
            error_out = "Unavailable Vulkan capability probe must retain init_result or fatal_error";
            return false;
        }
        if (vc.timestamps_supported) {
            if (vc.timestamp_valid_bits == 0U || vc.timestamp_period_ns <= 0.0f ||
                vc.recommended_timing_method != "vk_timestamp") {
                error_out = "Inconsistent compute Vulkan timestamp capability flags";
                return false;
            }
        } else if (vc.recommended_timing_method != "wall_clock_fence") {
            error_out = "Unsupported compute Vulkan timestamps must recommend wall_clock_fence";
            return false;
        }
        if (vc.graphics_timestamps_supported) {
            if (vc.graphics_timestamp_valid_bits == 0U || vc.timestamp_period_ns <= 0.0f ||
                vc.graphics_recommended_timing_method != "vk_timestamp") {
                error_out = "Inconsistent graphics Vulkan timestamp capability flags";
                return false;
            }
        } else if (vc.graphics_recommended_timing_method != "wall_clock_fence") {
            error_out = "Unsupported graphics Vulkan timestamps must recommend wall_clock_fence";
            return false;
        }
    }

    for (const auto& se : report.errors) {
        if (!validate_structured_error_value(se, "report.errors", error_out)) return false;
    }

    if (report.environment.environment_changed && report.environment.environment_change_notes.empty()) {
        error_out = "environment_changed=true requires non-empty environment_change_notes";
        return false;
    }

    const bool host_profile_scan =
        report.suite == "host_profile" && report.host_profile.has_value();
    if (options.require_nonempty_results && report.results.empty() && !host_profile_scan) {
        error_out = "Report results[] cannot be empty";
        return false;
    }

    std::set<std::string> seen_ids;
    std::size_t completed_count = 0U;
    std::size_t non_completed_count = 0U;
    bool has_cancelled_subtest = false;

    for (const auto& r : report.results) {
        if (r.test_id.empty() || !seen_ids.insert(r.test_id).second) {
            error_out = "Missing or duplicate test_id: " + r.test_id;
            return false;
        }
        if (!is_valid_subtest_suite(r.suite)) {
            error_out = "Invalid subtest suite: " + r.suite;
            return false;
        }
        if (!is_canonical_result_unit(r.metrics.unit)) {
            error_out = "Non-canonical metric unit: " + r.metrics.unit;
            return false;
        }
        if (r.thread_count == 0U) {
            error_out = "thread_count must be >= 1 for " + r.test_id;
            return false;
        }
        if (report.environment.environment_changed && r.comparable) {
            error_out = "Results must be marked comparable=false when environment_changed=true";
            return false;
        }

        const auto check_opt_finite = [&](const std::optional<double>& v, const char* fname) {
            if (v.has_value() && !std::isfinite(*v)) {
                error_out = std::string("Non-finite float in ") + r.test_id + "." + fname;
                return false;
            }
            return true;
        };
        if (!check_opt_finite(r.scaling_ratio, "scaling_ratio") ||
            !check_opt_finite(r.metrics.median_value, "median_value") ||
            !check_opt_finite(r.metrics.mean_value, "mean_value") ||
            !check_opt_finite(r.metrics.stddev_value, "stddev_value") ||
            !check_opt_finite(r.metrics.cv_percent, "cv_percent") ||
            !check_opt_finite(r.metrics.min_value, "min_value") ||
            !check_opt_finite(r.metrics.max_value, "max_value")) {
            return false;
        }
        if (r.error.has_value() && !validate_structured_error_value(*r.error, r.test_id.c_str(), error_out)) {
            return false;
        }
        if (r.affinity.error.has_value() &&
            !validate_structured_error_value(*r.affinity.error, r.test_id.c_str(), error_out)) {
            return false;
        }

        if (r.status == SubtestStatus::Completed) {
            ++completed_count;
            if (!r.metrics.median_value.has_value()) {
                error_out = "COMPLETED subtest missing median_value: " + r.test_id;
                return false;
            }
            if (!r.validation.checked || !r.validation.passed) {
                error_out = "COMPLETED subtest must pass validation: " + r.test_id;
                return false;
            }
            if (r.error.has_value()) {
                error_out = "COMPLETED subtest must have null error: " + r.test_id;
                return false;
            }
            if (r.metrics.sample_count == 0U) {
                error_out = "COMPLETED subtest must have sample_count >= 1: " + r.test_id;
                return false;
            }
            if (!options.allow_abbreviated_fixture_samples &&
                r.raw_samples.size() != r.metrics.sample_count) {
                error_out = "raw_samples.size() must equal metrics.sample_count for " + r.test_id;
                return false;
            }
            if (options.require_profile_sample_floors) {
                const std::uint32_t min_warmups = (r.profile == RunProfile::Quick) ? 1U : 2U;
                const std::uint32_t min_samples = (r.profile == RunProfile::Quick) ? 3U : 5U;
                if (r.metrics.warmup_count < min_warmups || r.metrics.sample_count < min_samples) {
                    error_out = "COMPLETED subtest violates profile warmup/sample floor: " + r.test_id;
                    return false;
                }
            }
            if (r.scaling_ratio.has_value() && (*r.scaling_ratio <= 0.0 || *r.metrics.median_value <= 0.0)) {
                error_out = "Invalid scaling_ratio or denominator on " + r.test_id;
                return false;
            }
            for (const auto& sr : r.raw_samples) {
                if (!sr.value.has_value() || !std::isfinite(*sr.value) ||
                    (sr.duration_ns == 0ULL && sr.raw_duration_ns.value_or(0ULL) == 0ULL)) {
                    error_out = "Invalid raw_sample in COMPLETED subtest: " + r.test_id;
                    return false;
                }
            }
        } else {
            ++non_completed_count;
            if (r.status == SubtestStatus::Cancelled) {
                has_cancelled_subtest = true;
            }
            if (r.comparable) {
                error_out = "Non-COMPLETED subtest cannot be marked comparable: " + r.test_id;
                return false;
            }
            if (!r.error.has_value()) {
                error_out = "Non-COMPLETED subtest must record structured error: " + r.test_id;
                return false;
            }
            if (r.status == SubtestStatus::SkippedInsufficientMemory ||
                r.status == SubtestStatus::SkippedInsufficientStorage ||
                r.status == SubtestStatus::SkippedThermalSensorUnavailable ||
                r.status == SubtestStatus::Unsupported ||
                r.status == SubtestStatus::Failed ||
                r.status == SubtestStatus::DisabledPendingLiveDisplayLifecycle) {
                if (r.metrics.median_value.has_value()) {
                    error_out = "Skipped/unsupported/failed subtest must have null median_value: " + r.test_id;
                    return false;
                }
            }
            if (r.status == SubtestStatus::SkippedInsufficientMemory ||
                r.status == SubtestStatus::SkippedInsufficientStorage ||
                r.status == SubtestStatus::SkippedThermalSensorUnavailable ||
                r.status == SubtestStatus::Unsupported ||
                r.status == SubtestStatus::DisabledPendingLiveDisplayLifecycle) {
                if (!r.raw_samples.empty() || r.metrics.sample_count != 0U) {
                    error_out = "Skipped/unsupported subtest must have 0 samples: " + r.test_id;
                    return false;
                }
            }
            if (r.status == SubtestStatus::SkippedInsufficientMemory && r.required_bytes == 0ULL) {
                error_out = "SKIPPED_INSUFFICIENT_MEMORY must record required_bytes > 0: " + r.test_id;
                return false;
            }
            if (r.status == SubtestStatus::SkippedInsufficientStorage &&
                r.required_bytes == 0ULL &&
                (!r.storage_meta.has_value() || r.storage_meta->required_storage_bytes == 0ULL)) {
                error_out = "SKIPPED_INSUFFICIENT_STORAGE must record required storage bytes: " + r.test_id;
                return false;
            }
            if (r.status == SubtestStatus::Cancelled && !options.allow_abbreviated_fixture_samples &&
                r.raw_samples.size() != r.metrics.sample_count) {
                error_out = "CANCELLED subtest raw_samples.size() must equal sample_count: " + r.test_id;
                return false;
            }
        }

        if (r.suite == "gpu") {
            if (r.backend != "vulkan_ouncevk") {
                error_out = "GPU subtest must use vulkan_ouncevk backend (no CPU fallback): " + r.test_id;
                return false;
            }
            if (r.status == SubtestStatus::Completed) {
                if (r.workload_mode == "offscreen_draw_submission") {
                    if (r.timing_method != "cpu_submission") {
                        error_out = "Draw submission workload must use timing_method cpu_submission";
                        return false;
                    }
                } else if (!is_valid_timing_method_vk(r.timing_method)) {
                    error_out = "GPU workload timing_method must be vk_timestamp or wall_clock_fence: " + r.test_id;
                    return false;
                }
                if (r.timing_method == "vk_timestamp") {
                    if (!report.probes.gpu_capabilities.has_value()) {
                        error_out = "vk_timestamp result requires probes.vulkan_capabilities";
                        return false;
                    }
                    const auto& vc = *report.probes.gpu_capabilities;
                    const bool ts_ok = (r.workload_mode == "offscreen_graphics")
                                           ? vc.graphics_timestamps_supported
                                           : vc.timestamps_supported;
                    if (!ts_ok) {
                        error_out = "vk_timestamp result conflicts with unsupported Vulkan timestamps: " + r.test_id;
                        return false;
                    }
                }
                if (r.workload_mode == "offscreen_graphics") {
                    if (!r.graphics_meta.has_value() || !r.resolution.has_value() ||
                        r.graphics_meta->width == 0U || r.graphics_meta->height == 0U ||
                        r.graphics_meta->completed_frames == 0ULL ||
                        r.graphics_meta->vertex_shader_sha256.empty() ||
                        r.graphics_meta->fragment_shader_sha256.empty()) {
                        error_out = "COMPLETED offscreen_graphics subtest missing graphics_meta/shaders: " + r.test_id;
                        return false;
                    }
                    if (!options.allow_abbreviated_fixture_samples) {
                        std::size_t total_frame_durs = 0U;
                        for (const auto& sr : r.raw_samples) {
                            total_frame_durs += sr.frame_durations_ns.size();
                        }
                        if (total_frame_durs != r.graphics_meta->completed_frames) {
                            error_out = "graphics_meta.completed_frames does not match frame_durations_ns count";
                            return false;
                        }
                    }
                }
            }
        } else if (r.suite == "memory") {
            if (!r.memory_meta.has_value() || r.memory_meta->working_set_bytes == 0ULL ||
                r.memory_meta->alignment_bytes == 0U || r.memory_meta->access_pattern.empty()) {
                error_out = "Memory subtest missing required memory_meta fields: " + r.test_id;
                return false;
            }
            if (r.status == SubtestStatus::Completed &&
                r.memory_meta->access_pattern == "dependent_random_chase") {
                if (r.metrics.unit != "ns" || r.memory_meta->steps_per_sample == 0ULL ||
                    !r.memory_meta->control_loop_ns.has_value()) {
                    error_out = "Pointer-chase subtest missing latency/control calibration metadata: " + r.test_id;
                    return false;
                }
            }
        } else if (r.suite == "cpu") {
            if (r.timing_method == "vk_timestamp" || r.timing_method == "wall_clock_fence") {
                error_out = "CPU subtest cannot claim GPU timing_method: " + r.test_id;
                return false;
            }
        } else if (r.suite == "storage") {
            if (!r.storage_meta.has_value() || r.storage_meta->io_path.empty()) {
                error_out = "Storage subtest missing storage_meta.io_path: " + r.test_id;
                return false;
            }
            if (r.status == SubtestStatus::Completed &&
                (r.storage_meta->block_size_bytes == 0ULL || r.storage_meta->dataset_bytes == 0ULL)) {
                error_out = "COMPLETED storage subtest missing block_size_bytes or dataset_bytes: " + r.test_id;
                return false;
            }
        } else if (r.suite == "stress") {
            if (!r.stress_meta.has_value() || r.stress_meta->preset_seconds == 0U) {
                error_out = "Stress subtest missing stress_meta.preset_seconds: " + r.test_id;
                return false;
            }
        }
    }

    const bool host_profile_only =
        report.suite == "host_profile" && report.host_profile.has_value() &&
        report.results.empty() && report.errors.empty();
    switch (report.status) {
        case RunStatus::Completed:
            if (host_profile_only) {
                break;
            }
            if (completed_count == 0U || non_completed_count > 0U) {
                error_out = "Completed run status requires >= 1 COMPLETED subtest and zero non-completed subtests";
                return false;
            }
            break;
        case RunStatus::Partial:
            if (completed_count == 0U || (non_completed_count == 0U && report.errors.empty())) {
                error_out = "Partial run status requires >= 1 COMPLETED subtest and a skipped/failed subtest or error";
                return false;
            }
            break;
        case RunStatus::Failed:
            if (completed_count > 0U) {
                error_out = "Failed run status cannot contain COMPLETED subtests";
                return false;
            }
            break;
        case RunStatus::Cancelled:
            if (!has_cancelled_subtest &&
                std::none_of(report.errors.begin(), report.errors.end(), [](const StructuredError& e) {
                    return e.code == "CANCELLED";
                })) {
                error_out = "Cancelled run status requires a CANCELLED subtest or error";
                return false;
            }
            break;
    }

    if (report.host_profile.has_value() &&
        !validate_host_profile_semantics(*report.host_profile, error_out)) {
        return false;
    }

    for (const auto& inf : report.inferences) {
        if (inf.label.empty() || inf.summary.empty() ||
            inf.from_working_set_bytes == 0ULL ||
            inf.from_working_set_bytes >= inf.to_working_set_bytes ||
            !std::isfinite(inf.from_latency_ns) || inf.from_latency_ns <= 0.0 ||
            !std::isfinite(inf.to_latency_ns) || inf.to_latency_ns <= 0.0 ||
            !std::isfinite(inf.jump_ratio) || inf.jump_ratio <= 0.0) {
            error_out = "Invalid CacheTransitionInference invariant";
            return false;
        }
    }

    return true;
}

}  // namespace kaibench::report
