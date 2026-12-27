#pragma once

// Cached immutable page view-model rows. Rows built by the renderer are pure
// functions of the probe snapshot, the report, the history entries and the UI
// language, so a content fingerprint of those inputs keys a bounded cache:
// any input change yields a different fingerprint and a rebuild, while steady
// frames reuse the immutable rows verbatim. raw_samples are the single
// documented exclusion: no row builder reads them, so they cannot affect the
// view model.

#include "bench/types.hpp"
#include "platform/system_probes.hpp"
#include "report/report_store.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kaibench::ui::detail {

class Fingerprint {
public:
    void raw(const void* data, std::size_t size) {
        const auto* p = static_cast<const unsigned char*>(data);
        std::size_t remaining = size;
        while (remaining >= sizeof(std::uint64_t)) {
            std::uint64_t word = 0;
            std::memcpy(&word, p, sizeof(word));
            mix_word(word);
            p += sizeof(word);
            remaining -= sizeof(word);
        }
        if (remaining != 0U) {
            std::uint64_t word = 0;
            std::memcpy(&word, p, remaining);
            mix_word(word);
        }
        mix_word(size);
    }
    void u64(std::uint64_t v) { mix_word(v); }
    void u32(std::uint32_t v) { mix_word(v); }
    void i32(std::int32_t v) { mix_word(static_cast<std::uint32_t>(v)); }
    void dbl(double v) {
        std::uint64_t bits = 0;
        static_assert(sizeof(bits) == sizeof(v));
        std::memcpy(&bits, &v, sizeof(bits));
        mix_word(bits);
    }
    void boolean(bool v) { u64(v ? 1U : 0U); }
    void str(std::string_view s) {
        u64(s.size());
        raw(s.data(), s.size());
    }
    template <typename T>
    void scalar_enum(T v) {
        u64(static_cast<std::uint64_t>(v));
    }
    template <typename T, typename Mix>
    void opt(const std::optional<T>& v, Mix&& mix) {
        boolean(v.has_value());
        if (v.has_value()) {
            mix(*this, *v);
        }
    }
    template <typename T, typename Mix>
    void vec(const std::vector<T>& v, Mix&& mix) {
        u64(v.size());
        for (const T& item : v) {
            mix(*this, item);
        }
    }
    [[nodiscard]] std::uint64_t value() const { return h_; }

private:
    void mix_word(std::uint64_t word) {
        h_ ^= word;
        h_ *= 1099511628211ULL;
        h_ ^= h_ >> 29U;
    }

    std::uint64_t h_{14695981039346656037ULL};
};

inline void mix_value(Fingerprint& f, std::uint64_t v) { f.u64(v); }
inline void mix_value(Fingerprint& f, std::uint32_t v) { f.u32(v); }
inline void mix_value(Fingerprint& f, std::int32_t v) { f.i32(v); }
inline void mix_value(Fingerprint& f, bool v) { f.boolean(v); }
inline void mix_value(Fingerprint& f, double v) { f.dbl(v); }
inline void mix_value(Fingerprint& f, const std::string& v) { f.str(v); }
inline void mix_value(Fingerprint& f, platform::OperationMode v) { f.scalar_enum(v); }
inline void mix_value(Fingerprint& f, platform::PerformanceMode v) { f.scalar_enum(v); }

inline void mix_value(Fingerprint& f, const platform::KaihenHenInfo& v) {
    f.u64(v.hen_process_id);
    f.u32(v.protocol_version);
    f.u32(v.initialization_result);
    f.opt(v.build_identity, [](Fingerprint& ff, const std::string& s) { mix_value(ff, s); });
    f.boolean(v.protocol_identifies_build);
}

template <typename T>
void mix_probe(Fingerprint& f, const platform::ProbeValue<T>& p) {
    f.scalar_enum(p.status);
    f.u32(p.raw_result);
    f.str(p.source);
    f.str(p.error_reason);
    f.boolean(p.value.has_value());
    if (p.value.has_value()) {
        mix_value(f, *p.value);
    }
}

inline void mix_runtime_policy(Fingerprint& f, const platform::RuntimePolicyObservation& v) {
    f.opt(v.is_application, [](Fingerprint& ff, const bool& x) { mix_value(ff, x); });
    f.opt(v.allowed_core_mask, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
    f.u32(v.permitted_core_count);
    f.opt(v.process_memory_limit_bytes, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
    f.opt(v.process_memory_used_bytes, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
    f.opt(v.process_memory_remaining_bytes, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
    f.opt(v.heap_override_bytes, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
    f.boolean(v.vulkan_available);
    f.i32(v.vk_init_result);
    f.str(v.summary);
}

inline void mix_launch_context(Fingerprint& f, const platform::LaunchContext& v) {
    f.scalar_enum(v.kind);
    f.str(v.program_id_classification);
    f.boolean(v.hardware_limits_inferred_from_program_id);
    mix_runtime_policy(f, v.runtime_policy);
    f.vec(v.evidence, [](Fingerprint& ff, const std::string& s) { ff.str(s); });
}

inline void mix_display_scaling(Fingerprint& f, const platform::DisplayScalingInfo& v) {
    f.u32(v.display_width_px);
    f.u32(v.display_height_px);
    f.u32(v.framebuffer_width_px);
    f.u32(v.framebuffer_height_px);
    f.boolean(v.display_resolution_available);
    f.scalar_enum(v.mode);
    f.str(v.source);
}

inline void mix_vulkan_error(Fingerprint& f, const gpu::VulkanErrorRecord& v) {
    f.str(v.domain);
    f.i32(v.vk_result);
    f.str(v.code);
    f.str(v.reason);
    f.str(v.context);
}

inline void mix_vulkan_caps(Fingerprint& f, const gpu::VulkanCapabilityReport& v) {
    f.boolean(v.available);
    f.i32(v.init_result);
    f.opt(v.fatal_error, [](Fingerprint& ff, const gpu::VulkanErrorRecord& e) { mix_vulkan_error(ff, e); });
    f.u32(v.instance_api_version);
    f.u32(v.device_count);
    f.u32(v.device_api_version);
    f.u32(v.driver_version);
    f.u32(v.vendor_id);
    f.u32(v.device_id);
    f.scalar_enum(v.device_type);
    f.str(v.device_name);
    f.u32(v.driver_id);
    f.str(v.driver_name);
    f.str(v.driver_info);
    f.str(v.conformance_version);
    f.boolean(v.is_unified_memory);
    f.boolean(v.memory_budget_ext_supported);
    f.boolean(v.features.shader_float64);
    f.boolean(v.features.shader_int64);
    f.boolean(v.features.shader_int16);
    f.boolean(v.features.shader_float16);
    f.boolean(v.features.storage_buffer_16bit_access);
    f.boolean(v.features.uniform_and_storage_buffer_16bit_access);
    f.boolean(v.features.subgroup_size_control);
    f.boolean(v.ray_tracing.acceleration_structure_ext);
    f.boolean(v.ray_tracing.ray_tracing_pipeline_ext);
    f.boolean(v.ray_tracing.ray_query_ext);
    f.boolean(v.ray_tracing.acceleration_structure_supported);
    f.boolean(v.ray_tracing.ray_tracing_pipeline_supported);
    f.boolean(v.ray_tracing.ray_query_supported);
    f.vec(v.queue_families, [](Fingerprint& ff, const gpu::VulkanQueueFamilyInfo& q) {
        ff.u32(q.family_index);
        ff.u32(q.queue_flags);
        ff.u32(q.queue_count);
        ff.u32(q.timestamp_valid_bits);
        ff.boolean(q.supports_compute);
        ff.boolean(q.supports_graphics);
        ff.boolean(q.supports_transfer);
    });
    f.opt(v.selected_compute_queue_family, [](Fingerprint& ff, const std::uint32_t& x) { mix_value(ff, x); });
    f.u32(v.timestamp_valid_bits);
    f.u64(static_cast<std::uint64_t>(v.timestamp_period_ns * 1000.0F));
    f.boolean(v.timestamps_supported);
    f.str(v.recommended_timing_method);
    f.opt(v.selected_graphics_queue_family, [](Fingerprint& ff, const std::uint32_t& x) { mix_value(ff, x); });
    f.u32(v.graphics_timestamp_valid_bits);
    f.boolean(v.graphics_timestamps_supported);
    f.str(v.graphics_recommended_timing_method);
    f.vec(v.memory_heaps, [](Fingerprint& ff, const gpu::VulkanMemoryHeapInfo& hp) {
        ff.u32(hp.heap_index);
        ff.u32(hp.flags);
        ff.boolean(hp.is_device_local);
        ff.u64(hp.capacity_bytes);
        ff.opt(hp.budget_bytes, [](Fingerprint& f2, const std::uint64_t& x) { mix_value(f2, x); });
        ff.opt(hp.usage_bytes, [](Fingerprint& f2, const std::uint64_t& x) { mix_value(f2, x); });
    });
    f.vec(v.memory_types, [](Fingerprint& ff, const gpu::VulkanMemoryTypeInfo& mt) {
        ff.u32(mt.type_index);
        ff.u32(mt.heap_index);
        ff.u32(mt.property_flags);
    });
    f.vec(v.extensions, [](Fingerprint& ff, const std::string& s) { ff.str(s); });
    f.u64(v.recorded_extension_count);
    f.vec(v.sub_errors, [](Fingerprint& ff, const gpu::VulkanErrorRecord& e) { mix_vulkan_error(ff, e); });
}

inline void mix_snapshot(Fingerprint& f, const platform::SystemProbeSnapshot& v) {
    mix_probe(f, v.program_id);
    mix_probe(f, v.is_application);
    f.u32(v.hos_version_raw);
    f.boolean(v.hos_is_kaihen);
    f.boolean(v.hos_is_atmosphere);
    f.boolean(v.env_is_nso);
    f.str(v.loader_info);
    mix_probe(f, v.firmware_version);
    mix_probe(f, v.kaihen_status);
    f.boolean(v.loader_context_hint.has_value());
    if (v.loader_context_hint.has_value()) {
        f.scalar_enum(*v.loader_context_hint);
    }
    mix_probe(f, v.total_memory_bytes);
    mix_probe(f, v.used_memory_bytes);
    mix_probe(f, v.remaining_memory_bytes);
    mix_probe(f, v.total_non_system_memory_bytes);
    mix_probe(f, v.used_non_system_memory_bytes);
    mix_probe(f, v.address_space_size_bytes);
    mix_probe(f, v.heap_region_size_bytes);
    mix_probe(f, v.heap_override_size_bytes);
    mix_probe(f, v.allocator_total_bytes);
    mix_probe(f, v.allocator_used_bytes);
    mix_probe(f, v.allocator_free_bytes);
    mix_probe(f, v.allocator_largest_free_block_bytes);
    mix_probe(f, v.resource_limit_memory_bytes);
    mix_probe(f, v.allowed_core_mask);
    mix_probe(f, v.thread_preferred_core);
    mix_probe(f, v.thread_affinity_mask);
    mix_probe(f, v.observed_processor_id);
    mix_probe(f, v.tick_freq_hz);
    mix_probe(f, v.operation_mode);
    mix_probe(f, v.performance_mode);
    mix_probe(f, v.performance_config);
    mix_probe(f, v.cpu_clock_hz);
    mix_probe(f, v.gpu_clock_hz);
    mix_probe(f, v.emc_clock_hz);
    mix_probe(f, v.soc_temp_mc);
    mix_probe(f, v.pcb_temp_mc);
    mix_probe(f, v.sd_total_bytes);
    mix_probe(f, v.sd_free_bytes);
    f.boolean(v.vulkan_available);
    f.i32(v.vk_init_result);
    f.u32(v.vk_device_count);
    f.u32(v.vk_api_version);
    f.u32(v.vk_driver_version);
    f.str(v.vk_device_name);
    f.boolean(v.gpu_capabilities.has_value());
    if (v.gpu_capabilities.has_value()) {
        mix_vulkan_caps(f, *v.gpu_capabilities);
    }
    mix_display_scaling(f, v.display_scaling);
    mix_launch_context(f, v.launch_context);
}

inline void mix_structured_error(Fingerprint& f, const bench::StructuredError& v) {
    f.str(v.domain);
    f.str(v.code);
    f.str(v.reason);
    f.str(v.context);
}

inline void mix_metrics(Fingerprint& f, const bench::AggregatedMetrics& v) {
    f.str(v.unit);
    f.opt(v.median_value, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
    f.opt(v.mean_value, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
    f.opt(v.stddev_value, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
    f.opt(v.cv_percent, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
    f.opt(v.min_value, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
    f.opt(v.max_value, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
    f.opt(v.median_duration_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
    f.opt(v.total_duration_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
    f.opt(v.work_count, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
    f.str(v.work_unit);
    f.u32(v.warmup_count);
    f.u32(v.sample_count);
}

inline void mix_workload_result(Fingerprint& f, const bench::WorkloadResult& v) {
    f.str(v.test_id);
    f.str(v.display_name);
    f.str(v.suite);
    f.str(v.workload_version);
    f.str(v.dataset_digest);
    f.opt(v.resolution, [](Fingerprint& ff, const std::string& s) { mix_value(ff, s); });
    f.str(v.precision);
    f.str(v.backend);
    f.str(v.timing_method);
    f.scalar_enum(v.profile);
    f.str(v.workload_mode);
    f.u32(v.thread_count);
    f.opt(v.target_core, [](Fingerprint& ff, const std::int32_t& x) { mix_value(ff, x); });
    f.boolean(v.comparable);
    f.scalar_enum(v.status);
    f.u64(v.required_bytes);
    f.opt(v.available_bytes, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
    f.opt(v.scaling_ratio, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
    mix_metrics(f, v.metrics);
    // raw_samples excluded: no row builder reads them.
    f.str(v.validation.expected_digest);
    f.str(v.validation.actual_digest);
    f.str(v.validation.detail);
    f.boolean(v.validation.checked);
    f.boolean(v.validation.passed);
    f.boolean(v.affinity.pin_requested);
    f.boolean(v.affinity.pin_succeeded);
    f.vec(v.affinity.target_cores, [](Fingerprint& ff, const std::int32_t& x) { ff.i32(x); });
    f.vec(v.affinity.observed_cores, [](Fingerprint& ff, const std::uint32_t& x) { ff.u32(x); });
    f.boolean(v.affinity.migrated);
    f.boolean(v.affinity.pin_supported);
    f.boolean(v.affinity.verified);
    f.opt(v.error, [](Fingerprint& ff, const bench::StructuredError& e) { mix_structured_error(ff, e); });
    f.boolean(v.memory_meta.has_value());
    if (v.memory_meta.has_value()) {
        const auto& m = *v.memory_meta;
        f.u64(m.working_set_bytes);
        f.u32(m.alignment_bytes);
        f.str(m.access_pattern);
        f.str(m.regime_hint);
        f.u64(m.payload_bytes_per_sample);
        f.u64(m.bus_traffic_bytes_per_sample);
        f.u64(m.steps_per_sample);
        f.opt(m.control_loop_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.opt(m.raw_median_batch_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.opt(m.net_median_batch_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.opt(m.min_timer_resolution_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.opt(m.logical_rw_bytes_per_sample, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.str(m.traffic_accounting_model);
    }
    f.boolean(v.graphics_meta.has_value());
    if (v.graphics_meta.has_value()) {
        const auto& m = *v.graphics_meta;
        f.u32(m.width);
        f.u32(m.height);
        f.u32(m.sample_count_msaa);
        f.str(m.color_format);
        f.str(m.depth_format);
        f.u64(m.triangles_per_frame);
        f.u64(m.draw_calls_per_frame);
        f.u64(m.completed_frames);
        f.opt(m.mean_fps, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
        f.opt(m.median_frame_ms, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
        f.opt(m.median_frame_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.opt(m.p95_frame_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.opt(m.p99_frame_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.opt(m.cpu_submit_median_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.opt(m.gpu_exec_median_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.str(m.presentation_mode);
        f.str(m.vertex_shader_sha256);
        f.str(m.fragment_shader_sha256);
        f.str(m.fps_basis);
        f.opt(m.presented_fps, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
        f.opt(m.cpu_record_median_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.opt(m.cpu_queue_submit_median_ns, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
    }
    f.boolean(v.storage_meta.has_value());
    if (v.storage_meta.has_value()) {
        const auto& m = *v.storage_meta;
        f.str(m.io_path);
        f.boolean(m.fsync);
        f.boolean(m.presized);
        f.u64(m.block_size_bytes);
        f.u64(m.dataset_bytes);
        f.u64(m.required_storage_bytes);
        f.opt(m.available_storage_bytes, [](Fingerprint& ff, const std::uint64_t& x) { mix_value(ff, x); });
        f.opt(m.throughput_mib_s, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
    }
    f.boolean(v.stress_meta.has_value());
    if (v.stress_meta.has_value()) {
        const auto& m = *v.stress_meta;
        f.u32(m.preset_seconds);
        f.u32(m.sample_interval_ms);
        f.boolean(m.thermal_sensor_monitored);
        f.opt(m.initial_throughput, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
        f.opt(m.final_throughput, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
        f.opt(m.sustained_ratio, [](Fingerprint& ff, const double& x) { mix_value(ff, x); });
        f.opt(m.peak_soc_temp_mc, [](Fingerprint& ff, const std::int32_t& x) { mix_value(ff, x); });
        f.opt(m.peak_pcb_temp_mc, [](Fingerprint& ff, const std::int32_t& x) { mix_value(ff, x); });
        f.opt(m.min_cpu_clock_hz, [](Fingerprint& ff, const std::uint32_t& x) { mix_value(ff, x); });
        f.opt(m.max_cpu_clock_hz, [](Fingerprint& ff, const std::uint32_t& x) { mix_value(ff, x); });
        f.opt(m.min_gpu_clock_hz, [](Fingerprint& ff, const std::uint32_t& x) { mix_value(ff, x); });
        f.opt(m.max_gpu_clock_hz, [](Fingerprint& ff, const std::uint32_t& x) { mix_value(ff, x); });
        f.vec(m.time_series, [](Fingerprint& ff, const bench::StressTelemetryPoint& pt) {
            ff.u64(pt.elapsed_ms);
            ff.dbl(pt.throughput_value);
            ff.opt(pt.soc_temp_mc, [](Fingerprint& f2, const std::int32_t& x) { mix_value(f2, x); });
            ff.opt(pt.pcb_temp_mc, [](Fingerprint& f2, const std::int32_t& x) { mix_value(f2, x); });
            ff.opt(pt.cpu_clock_hz, [](Fingerprint& f2, const std::uint32_t& x) { mix_value(f2, x); });
            ff.opt(pt.gpu_clock_hz, [](Fingerprint& f2, const std::uint32_t& x) { mix_value(f2, x); });
            ff.opt(pt.emc_clock_hz, [](Fingerprint& f2, const std::uint32_t& x) { mix_value(f2, x); });
        });
    }
}

inline void mix_report_contents(Fingerprint& f, const bench::BenchmarkReport& v) {
    f.str(v.schema_version);
    f.str(v.run_id);
    f.str(v.suite);
    f.scalar_enum(v.profile);
    f.scalar_enum(v.status);
    f.str(v.created_at_utc);
    f.u64(v.created_at_epoch_s);
    f.u64(v.started_at_ns);
    f.u64(v.finished_at_ns);
    // Rows read report.probes.program_id / launch_context.kind and the environment modes;
    // the remaining embedded probe detail is not consumed by any row builder.
    mix_probe(f, v.probes.program_id);
    f.scalar_enum(v.probes.launch_context.kind);
    f.scalar_enum(v.environment.operation_mode);
    f.scalar_enum(v.environment.performance_mode);
    f.boolean(v.environment.environment_changed);
    f.vec(v.environment.environment_change_notes, [](Fingerprint& ff, const std::string& s) { ff.str(s); });
    f.vec(v.results, [](Fingerprint& ff, const bench::WorkloadResult& r) { mix_workload_result(ff, r); });
    f.vec(v.errors, [](Fingerprint& ff, const bench::StructuredError& e) { mix_structured_error(ff, e); });
    f.vec(v.inferences, [](Fingerprint& ff, const bench::CacheTransitionInference& ci) {
        ff.str(ci.label);
        ff.u64(ci.from_working_set_bytes);
        ff.u64(ci.to_working_set_bytes);
        ff.dbl(ci.from_latency_ns);
        ff.dbl(ci.to_latency_ns);
        ff.dbl(ci.jump_ratio);
        ff.str(ci.summary);
    });
    // host_profile detail rows are not cached (see renderer), so the optional
    // host_profile payload only contributes its presence here.
    f.boolean(v.host_profile.has_value());
}

class ReportDigestCache {
public:
    [[nodiscard]] const std::uint64_t* find(const bench::BenchmarkReport& report) const {
        if (size_ == 0U) {
            return nullptr;
        }
        const std::uint64_t hash = key_hash(report);
        for (std::size_t probe = 0U; probe < kCapacity; ++probe) {
            const Entry& entry = entries_[(hash + probe) & (kCapacity - 1U)];
            if (!entry.occupied) {
                return nullptr;
            }
            if (entry.hash == hash && entry.ptr == &report && entry.run_id == report.run_id &&
                entry.status == report.status && entry.results_size == report.results.size()) {
                return &entry.digest;
            }
        }
        return nullptr;
    }

    void store(const bench::BenchmarkReport& report, std::uint64_t digest) {
        const std::uint64_t hash = key_hash(report);
        if (size_ >= kMaxEntries) {
            for (Entry& entry : entries_) {
                entry = Entry{};
            }
            size_ = 0U;
        }
        for (std::size_t probe = 0U; probe < kCapacity; ++probe) {
            Entry& entry = entries_[(hash + probe) & (kCapacity - 1U)];
            if (!entry.occupied) {
                entry.occupied = true;
                entry.hash = hash;
                entry.ptr = &report;
                entry.run_id = report.run_id;
                entry.status = report.status;
                entry.results_size = report.results.size();
                entry.digest = digest;
                ++size_;
                return;
            }
            if (entry.hash == hash && entry.ptr == &report && entry.run_id == report.run_id &&
                entry.status == report.status && entry.results_size == report.results.size()) {
                entry.digest = digest;
                return;
            }
        }
    }

private:
    static constexpr std::size_t kCapacity = 1024U;
    static constexpr std::size_t kMaxEntries = 512U;

    struct Entry {
        bool occupied{false};
        std::uint64_t hash{0};
        const void* ptr{nullptr};
        std::string run_id{};
        bench::RunStatus status{bench::RunStatus::Completed};
        std::size_t results_size{0};
        std::uint64_t digest{0};
    };

    static std::uint64_t key_hash(const bench::BenchmarkReport& report) {
        Fingerprint f;
        f.u64(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&report)));
        f.str(report.run_id);
        f.scalar_enum(report.status);
        f.u64(report.results.size());
        return f.value();
    }

    std::array<Entry, kCapacity> entries_{};
    std::size_t size_{0};
};

inline std::uint64_t report_digest(const bench::BenchmarkReport& report) {
    static ReportDigestCache cache;
    if (const std::uint64_t* cached = cache.find(report)) {
        return *cached;
    }
    Fingerprint f;
    mix_report_contents(f, report);
    const std::uint64_t digest = f.value();
    cache.store(report, digest);
    return digest;
}

inline void mix_report(Fingerprint& f, const bench::BenchmarkReport& v) {
    f.u64(report_digest(v));
}

inline void mix_report_ptr(Fingerprint& f, const bench::BenchmarkReport* report) {
    f.boolean(report != nullptr);
    if (report != nullptr) {
        mix_report(f, *report);
    }
}

inline void mix_history(Fingerprint& f, const std::vector<report::SavedReportEntry>* entries) {
    f.boolean(entries != nullptr);
    if (entries == nullptr) {
        return;
    }
    f.u64(entries->size());
    for (const auto& e : *entries) {
        mix_report(f, e.report);
        f.str(e.file_path);
        f.str(e.file_name);
        f.u64(e.sort_epoch_s);
        f.str(e.display_datetime);
    }
}

/// Bounded fingerprint-keyed cache of immutable rows. A hit returns the rows
/// built when the same inputs were last seen; a miss rebuilds and stores them.
template <typename Rows>
class ViewModelCache {
public:
    static constexpr std::size_t kMaxSlots = 24U;

    template <typename Build>
    const Rows& rows(std::uint64_t fp, Build&& build) {
        if (const auto it = slots_.find(fp); it != slots_.end()) {
            return it->second;
        }
        if (slots_.size() >= kMaxSlots) {
            slots_.clear();
        }
        return slots_.emplace(fp, build()).first->second;
    }

private:
    std::unordered_map<std::uint64_t, Rows> slots_{};
};

}  // namespace kaibench::ui::detail
