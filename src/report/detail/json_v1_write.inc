namespace {

using namespace detail;
using namespace kaibench::bench;
using namespace kaibench::platform;



template <std::size_t N>
inline void append_lit(std::string& out, const char (&lit)[N]) {
    out.append(lit, N - 1);
}

void append_escaped(std::string& out, std::string_view s) {
    constexpr char hex[] = "0123456789abcdef";
    out.push_back('"');
    std::size_t chunk_start = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const bool escaped = c == '"' || c == '\\' || c == '\b' || c == '\f' || c == '\n' ||
                             c == '\r' || c == '\t' || c < 0x20U;
        if (!escaped) {
            continue;
        }
        out.append(s.substr(chunk_start, i - chunk_start));
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                append_lit(out, "\\u00");
                out.push_back(hex[(c >> 4U) & 0x0FU]);
                out.push_back(hex[c & 0x0FU]);
                break;
        }
        chunk_start = i + 1U;
    }
    out.append(s.substr(chunk_start));
    out.push_back('"');
}

void append_opt_double(std::string& out, const std::optional<double>& val) {
    if (!val.has_value() || !std::isfinite(*val)) {
        append_lit(out, "null");
        return;
    }
    append_number(out, *val);
}

void append_opt_u64(std::string& out, const std::optional<std::uint64_t>& val) {
    if (!val.has_value()) {
        append_lit(out, "null");
        return;
    }
    append_number(out, *val);
}

void append_opt_i32(std::string& out, const std::optional<std::int32_t>& val) {
    if (!val.has_value()) {
        append_lit(out, "null");
        return;
    }
    append_number(out, *val);
}

void append_opt_u32(std::string& out, const std::optional<std::uint32_t>& val) {
    if (!val.has_value()) {
        append_lit(out, "null");
        return;
    }
    append_number(out, *val);
}

void append_opt_string(std::string& out, const std::optional<std::string>& val) {
    if (!val.has_value()) {
        append_lit(out, "null");
        return;
    }
    append_escaped(out, *val);
}

void append_structured_error(std::string& out, const StructuredError& err) {
    out += "{\"domain\":";
    append_escaped(out, err.domain);
    out += ",\"code\":";
    append_escaped(out, err.code);
    out += ",\"reason\":";
    append_escaped(out, err.reason);
    out += ",\"context\":";
    append_escaped(out, err.context);
    append_lit(out, "}");
}

void append_worker_observations(std::string& out,
                                const std::vector<WorkerAffinityObservation>& obs) {
    append_lit(out, "[");
    for (std::size_t i = 0; i < obs.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& w = obs[i];
        out += "{\"worker_index\":";
        append_number(out, w.worker_index);
        out += ",\"target_core\":";
        append_opt_i32(out, w.target_core);
        out += ",\"observed_core_before\":";
        append_opt_u32(out, w.observed_core_before);
        out += ",\"observed_core_after\":";
        append_opt_u32(out, w.observed_core_after);
        out += ",\"pin_requested\":";
        out += (w.pin_requested ? "true" : "false");
        out += ",\"pin_attempted\":";
        out += (w.pin_attempted ? "true" : "false");
        out += ",\"pin_succeeded\":";
        out += (w.pin_succeeded ? "true" : "false");
        out += ",\"migrated\":";
        out += (w.migrated ? "true" : "false");
        out += ",\"error\":";
        if (w.error.has_value()) {
            append_structured_error(out, *w.error);
        } else {
            append_lit(out, "null");
        }
        append_lit(out, "}");
    }
    append_lit(out, "]");
}


template <typename T>
void append_probe_field(std::string& out,
                        const char* key,
                        const ProbeValue<T>& probe,
                        const char* unit,
                        bool as_signed = false) {
    append_escaped(out, key);
    out += ":{\"value\":";
    if (probe.ok()) {
        if constexpr (std::is_same_v<T, std::string>) {
            append_escaped(out, *probe.value);
        } else if constexpr (std::is_same_v<T, bool>) {
            out += (*probe.value ? "true" : "false");
        } else if (as_signed) {
            append_number(out, static_cast<std::int64_t>(*probe.value));
        } else {
            append_number(out, static_cast<std::uint64_t>(*probe.value));
        }
    } else {
        append_lit(out, "null");
    }
    out += ",\"unit\":";
    append_escaped(out, unit);
    out += ",\"status\":";
    append_escaped(out, probe_status_str(probe.status));
    out += ",\"source\":";
    append_escaped(out, probe.source);
    out += ",\"raw_result\":";
    append_number(out, probe.raw_result);
    out += ",\"error\":";
    if (!probe.ok() && (!probe.error_reason.empty() || probe.raw_result != 0U ||
                        probe.status != ProbeStatus::Unavailable)) {
        StructuredError err{
            "horizon_svc",
            probe.raw_result != 0U ? format_hex32(probe.raw_result) : probe_status_str(probe.status),
            probe.error_reason.empty() ? std::string(probe_status_str(probe.status))
                                       : probe.error_reason,
            key};
        append_structured_error(out, err);
    } else {
        append_lit(out, "null");
    }
    append_lit(out, "}");
}

void append_vulkan_error(std::string& out, const gpu::VulkanErrorRecord& err) {
    out += "{\"domain\":";
    append_escaped(out, err.domain);
    out += ",\"vk_result\":";
    append_number(out, err.vk_result);
    out += ",\"code\":";
    append_escaped(out, err.code);
    out += ",\"reason\":";
    append_escaped(out, err.reason);
    out += ",\"context\":";
    append_escaped(out, err.context);
    append_lit(out, "}");
}


void append_vulkan_capabilities(std::string& out, const gpu::VulkanCapabilityReport& caps) {
    out += "{\"available\":";
    out += (caps.available ? "true" : "false");
    out += ",\"init_result\":";
    append_number(out, caps.init_result);
    out += ",\"fatal_error\":";
    if (caps.fatal_error.has_value()) {
        append_vulkan_error(out, *caps.fatal_error);
    } else {
        append_lit(out, "null");
    }
    out += ",\"instance_api_version\":";
    append_number(out, caps.instance_api_version);
    out += ",\"device_count\":";
    append_number(out, caps.device_count);
    out += ",\"device_api_version\":";
    append_number(out, caps.device_api_version);
    out += ",\"driver_version\":";
    append_number(out, caps.driver_version);
    out += ",\"vendor_id\":";
    append_number(out, caps.vendor_id);
    out += ",\"device_id\":";
    append_number(out, caps.device_id);
    out += ",\"device_type\":";
    append_escaped(out, vk_device_type_id(caps.device_type));
    out += ",\"device_name\":";
    append_escaped(out, caps.device_name);
    out += ",\"driver_id\":";
    append_number(out, caps.driver_id);
    out += ",\"driver_name\":";
    append_escaped(out, caps.driver_name);
    out += ",\"driver_info\":";
    append_escaped(out, caps.driver_info);
    out += ",\"conformance_version\":";
    append_escaped(out, caps.conformance_version);
    out += ",\"is_unified_memory\":";
    out += (caps.is_unified_memory ? "true" : "false");
    out += ",\"memory_budget_ext_supported\":";
    out += (caps.memory_budget_ext_supported ? "true" : "false");
    out += ",\"selected_compute_queue_family\":";
    append_opt_u32(out, caps.selected_compute_queue_family);
    out += ",\"timestamp_valid_bits\":";
    append_number(out, caps.timestamp_valid_bits);
    out += ",\"timestamp_period_ns\":";
    append_opt_double(out, static_cast<double>(caps.timestamp_period_ns));
    out += ",\"timestamps_supported\":";
    out += (caps.timestamps_supported ? "true" : "false");
    out += ",\"recommended_timing_method\":";
    append_escaped(out, caps.recommended_timing_method);
    out += ",\"selected_graphics_queue_family\":";
    append_opt_u32(out, caps.selected_graphics_queue_family);
    out += ",\"graphics_timestamp_valid_bits\":";
    append_number(out, caps.graphics_timestamp_valid_bits);
    out += ",\"graphics_timestamps_supported\":";
    out += (caps.graphics_timestamps_supported ? "true" : "false");
    out += ",\"graphics_recommended_timing_method\":";
    append_escaped(out, caps.graphics_recommended_timing_method);

    out += ",\"features\":{";
    out += "\"shader_float64\":"; out += (caps.features.shader_float64 ? "true" : "false");
    out += ",\"shader_int64\":"; out += (caps.features.shader_int64 ? "true" : "false");
    out += ",\"shader_int16\":"; out += (caps.features.shader_int16 ? "true" : "false");
    out += ",\"shader_float16\":"; out += (caps.features.shader_float16 ? "true" : "false");
    out += ",\"storage_buffer_16bit_access\":"; out += (caps.features.storage_buffer_16bit_access ? "true" : "false");
    out += ",\"uniform_and_storage_buffer_16bit_access\":"; out += (caps.features.uniform_and_storage_buffer_16bit_access ? "true" : "false");
    out += ",\"subgroup_size_control\":"; out += (caps.features.subgroup_size_control ? "true" : "false");
    append_lit(out, "}");

    out += ",\"ray_tracing\":{";
    out += "\"acceleration_structure_ext\":"; out += (caps.ray_tracing.acceleration_structure_ext ? "true" : "false");
    out += ",\"ray_tracing_pipeline_ext\":"; out += (caps.ray_tracing.ray_tracing_pipeline_ext ? "true" : "false");
    out += ",\"ray_query_ext\":"; out += (caps.ray_tracing.ray_query_ext ? "true" : "false");
    out += ",\"acceleration_structure_supported\":"; out += (caps.ray_tracing.acceleration_structure_supported ? "true" : "false");
    out += ",\"ray_tracing_pipeline_supported\":"; out += (caps.ray_tracing.ray_tracing_pipeline_supported ? "true" : "false");
    out += ",\"ray_query_supported\":"; out += (caps.ray_tracing.ray_query_supported ? "true" : "false");
    append_lit(out, "}");

    out += ",\"memory_heaps\":[";
    for (std::size_t i = 0; i < caps.memory_heaps.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& h = caps.memory_heaps[i];
        out += "{\"heap_index\":";
        append_number(out, h.heap_index);
        out += ",\"flags\":";
        append_number(out, h.flags);
        out += ",\"is_device_local\":"; out += (h.is_device_local ? "true" : "false");
        out += ",\"capacity_bytes\":";
        append_number(out, h.capacity_bytes);
        out += ",\"budget_bytes\":"; append_opt_u64(out, h.budget_bytes);
        out += ",\"usage_bytes\":"; append_opt_u64(out, h.usage_bytes);
        append_lit(out, "}");
    }
    append_lit(out, "]");

    out += ",\"queue_families\":[";
    for (std::size_t i = 0; i < caps.queue_families.size(); ++i) {
        if (i > 0) out.push_back(',');
        const auto& q = caps.queue_families[i];
        out += "{\"family_index\":";
        append_number(out, q.family_index);
        out += ",\"queue_flags\":";
        append_number(out, q.queue_flags);
        out += ",\"queue_count\":";
        append_number(out, q.queue_count);
        out += ",\"timestamp_valid_bits\":";
        append_number(out, q.timestamp_valid_bits);
        out += ",\"supports_compute\":"; out += (q.supports_compute ? "true" : "false");
        out += ",\"supports_graphics\":"; out += (q.supports_graphics ? "true" : "false");
        out += ",\"supports_transfer\":"; out += (q.supports_transfer ? "true" : "false");
        append_lit(out, "}");
    }
    append_lit(out, "]");

    out += ",\"extensions_count\":";
    append_number(out, caps.extensions.empty() ? caps.recorded_extension_count : caps.extensions.size());
    out += ",\"sub_errors\":[";
    for (std::size_t i = 0; i < caps.sub_errors.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_vulkan_error(out, caps.sub_errors[i]);
    }
    append_lit(out, "]}");
}

void append_nullable_u64(std::string& out, const std::optional<std::uint64_t>& value) {
    if (value.has_value()) {
        append_number(out, *value);
    } else {
        append_lit(out, "null");
    }
}

void append_optional_u32(std::string& out, const std::optional<std::uint32_t>& value) {
    if (value.has_value()) {
        append_number(out, *value);
    } else {
        append_lit(out, "null");
    }
}

void append_host_region(std::string& out, const char* key, const HostVirtualRegion& region) {
    out += ",\"";
    out += key;
    out += "\":{\"base\":";
    append_nullable_u64(out, region.base);
    out += ",\"size\":";
    append_nullable_u64(out, region.size);
    out += ",\"mapped_bytes\":";
    append_nullable_u64(out, region.mapped_bytes);
    out += ",\"unmapped_bytes\":";
    append_nullable_u64(out, region.unmapped_bytes);
    out += ",\"largest_contiguous_unmapped_bytes\":";
    append_nullable_u64(out, region.largest_contiguous_unmapped_bytes);
    out += ",\"aligned_free_span_bytes\":";
    append_nullable_u64(out, region.aligned_free_span_bytes);
    out += ",\"unmapped_span_count\":";
    append_optional_u32(out, region.unmapped_span_count);
    if (region.alignment_parameters_known) {
        out += ",\"alignment_bytes\":";
        append_number(out, region.alignment_bytes == 0ULL ? 1ULL : region.alignment_bytes);
        out += ",\"margin_bytes\":";
        append_number(out, region.margin_bytes);
    }
    out += ",\"probe_complete\":";
    out += region.probe_complete ? "true" : "false";
    out += ",\"status\":";
    append_escaped(out, probe_status_str(region.status));
    out += ",\"raw_result\":";
    append_number(out, region.raw_result);
    append_lit(out, "}");
}

void append_host_limit(std::string& out, const char* key, const HostKernelLimit& limit) {
    out += ",\"";
    out += key;
    out += "\":{";
    append_probe_field(out, "limit", limit.limit, "count");
    append_lit(out, ",");
    append_probe_field(out, "current", limit.current, "count");
    append_lit(out, "}");
}

void append_host_snapshot(std::string& out, const HostSnapshot& snap) {
    append_lit(out, "{");
    append_probe_field(out, "physical_memory_bytes", snap.physical_memory_bytes, "bytes");
    append_lit(out, ",");
    append_probe_field(out, "physical_memory_used_bytes", snap.physical_memory_used_bytes, "bytes");
    append_lit(out, ",");
    append_probe_field(out, "physical_memory_remaining_bytes", snap.physical_memory_remaining_bytes, "bytes");
    append_lit(out, ",");
    append_probe_field(out, "non_system_memory_bytes", snap.non_system_memory_bytes, "bytes");
    append_lit(out, ",");
    append_probe_field(out, "non_system_memory_used_bytes", snap.non_system_memory_used_bytes, "bytes");
    append_lit(out, ",");
    append_probe_field(out, "heap_override_bytes", snap.heap_override_bytes, "bytes");
    append_lit(out, ",");
    append_probe_field(out, "allocator_total_bytes", snap.allocator_total_bytes, "bytes");
    append_lit(out, ",");
    append_probe_field(out, "allocator_free_bytes", snap.allocator_free_bytes, "bytes");
    append_lit(out, ",");
    append_probe_field(out, "allocator_largest_free_block_bytes",
                       snap.allocator_largest_free_block_bytes, "bytes");
    append_host_region(out, "stack", snap.stack);
    append_host_region(out, "alias", snap.alias);
    append_host_region(out, "heap", snap.heap);
    append_host_region(out, "aslr", snap.aslr);
    const auto& space = snap.address_space;
    out += ",\"address_space\":{\"total_bytes\":";
    append_nullable_u64(out, space.total_bytes);
    out += ",\"mapped_bytes\":";
    append_nullable_u64(out, space.mapped_bytes);
    out += ",\"unmapped_bytes\":";
    append_nullable_u64(out, space.unmapped_bytes);
    out += ",\"largest_contiguous_unmapped_bytes\":";
    append_nullable_u64(out, space.largest_contiguous_unmapped_bytes);
    out += ",\"aligned_free_span_bytes\":";
    append_nullable_u64(out, space.aligned_free_span_bytes);
    out += ",\"unmapped_span_count\":";
    append_optional_u32(out, space.unmapped_span_count);
    out += ",\"alignment_bytes\":";
    append_number(out, space.alignment_bytes == 0ULL ? 1ULL : space.alignment_bytes);
    out += ",\"margin_bytes\":";
    append_number(out, space.margin_bytes);
    out += ",\"probe_complete\":";
    out += space.probe_complete ? "true" : "false";
    out += ",\"status\":";
    append_escaped(out, probe_status_str(space.status));
    out += ",\"raw_result\":";
    append_number(out, space.raw_result);
    append_lit(out, "}");
    append_lit(out, ",");
    append_probe_field(out, "kernel_resource_limit", snap.kernel_resource_limit, "bytes");
    append_lit(out, ",");
    append_probe_field(out, "kernel_resource_used", snap.kernel_resource_used, "bytes");
    append_lit(out, ",");
    append_probe_field(out, "available_thread_count", snap.available_thread_count, "count");
    append_lit(out, ",");
    append_probe_field(out, "core_mask", snap.core_mask, "bitmask");
    append_lit(out, ",");
    append_probe_field(out, "core_count", snap.core_count, "count");
    append_lit(out, ",");
    append_probe_field(out, "preferred_core", snap.preferred_core, "core_id", /*as_signed=*/true);
    append_lit(out, ",");
    append_probe_field(out, "affinity_mask", snap.affinity_mask, "bitmask");
    append_lit(out, ",");
    append_probe_field(out, "priority_mask", snap.priority_mask, "bitmask");
    append_host_limit(out, "thread_limit", snap.thread_limit);
    append_host_limit(out, "event_limit", snap.event_limit);
    append_host_limit(out, "transfer_memory_limit", snap.transfer_memory_limit);
    append_host_limit(out, "session_limit", snap.session_limit);
    append_host_limit(out, "memory_limit", snap.memory_limit);
    append_lit(out, "}");
}

void append_host_observations(std::string& out,
                              const char* key,
                              const std::vector<StructuredError>& rows) {
    out += ",\"";
    out += key;
    out += "\":[";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (i > 0U) {
            append_lit(out, ",");
        }
        append_structured_error(out, rows[i]);
    }
    append_lit(out, "]");
}

void append_host_profile(std::string& out, const HostProfile& profile) {
    out += "{\"profile_version\":";
    append_escaped(out, profile.profile_version);
    out += ",\"program_id\":";
    if (profile.program_id.has_value()) {
        append_escaped(out, *profile.program_id);
    } else {
        append_lit(out, "null");
    }
    out += ",\"title_name\":";
    append_escaped(out, profile.title_name);
    out += ",\"title_identity_status\":";
    append_escaped(out, profile.title_identity_status);
    out += ",\"application_version\":";
    append_escaped(out, profile.application_version);
    out += ",\"application_version_status\":";
    append_escaped(out, profile.application_version_status);
    out += ",\"launch_context\":";
    append_escaped(out, profile.launch_context);
    out += ",\"launch_context_status\":";
    append_escaped(out, profile.launch_context_status);
    out += ",\"hos_version\":";
    append_escaped(out, profile.hos_version);
    out += ",\"hos_version_status\":";
    append_escaped(out, profile.hos_version_status);
    out += ",\"hen_identity\":";
    append_escaped(out, profile.hen_identity);
    out += ",\"hen_identity_status\":";
    append_escaped(out, profile.hen_identity_status);
    out += ",\"loader_identity\":";
    append_escaped(out, profile.loader_identity);
    out += ",\"loader_identity_status\":";
    append_escaped(out, profile.loader_identity_status);
    out += ",\"kaibench_build_version\":";
    append_escaped(out, profile.kaibench_build_version);
    out += ",\"kaibench_build_status\":";
    append_escaped(out, profile.kaibench_build_status);
    out += ",\"donor_modules_status\":";
    append_escaped(out, profile.donor_modules_status);
    out += ",\"bootstrap_entrypoint_status\":";
    append_escaped(out, profile.bootstrap_entrypoint_status);
    out += ",\"console_generation\":";
    append_escaped(out, profile.console_generation);
    out += ",\"is_real_hardware\":";
    out += profile.is_real_hardware ? "true" : "false";
    out += ",\"startup\":";
    append_host_snapshot(out, profile.startup);
    out += ",\"post_init\":";
    append_host_snapshot(out, profile.post_init);
    append_lit(out, ",");
    append_probe_field(out, "kaibench_footprint_bytes", profile.kaibench_footprint_bytes, "bytes");
    out += ",\"later_snapshots\":[";
    for (std::size_t i = 0U; i < profile.later_snapshots.size(); ++i) {
        if (i > 0U) {
            append_lit(out, ",");
        }
        append_host_snapshot(out, profile.later_snapshots[i]);
    }
    out += "],\"graphics\":{\"vulkan_status\":";
    append_escaped(out, profile.graphics.vulkan_status);
    out += ",\"device_name\":";
    append_escaped(out, profile.graphics.device_name);
    out += ",\"driver_name\":";
    append_escaped(out, profile.graphics.driver_name);
    out += ",\"driver_info\":";
    append_escaped(out, profile.graphics.driver_info);
    out += ",\"queue_family_count\":";
    append_optional_u32(out, profile.graphics.queue_family_count);
    out += ",\"api_version\":";
    append_optional_u32(out, profile.graphics.api_version);
    out += ",\"extension_count\":";
    append_optional_u32(out, profile.graphics.extension_count);
    out += ",\"device_local_bytes\":";
    append_nullable_u64(out, profile.graphics.device_local_bytes);
    out += ",\"device_local_budget_bytes\":";
    append_nullable_u64(out, profile.graphics.device_local_budget_bytes);
    out += ",\"memory_budget_status\":";
    append_escaped(out, profile.graphics.memory_budget_status);
    out += ",\"features\":";
    append_escaped(out, profile.graphics.features);
    out += ",\"egl_gles_status\":";
    append_escaped(out, profile.graphics.egl_gles_status);
    out += ",\"jit_status\":";
    append_escaped(out, profile.graphics.jit_status);
    out += ",\"video_decoder_status\":";
    append_escaped(out, profile.graphics.video_decoder_status);
    append_lit(out, "}");
    append_host_observations(out, "syscall_observations", profile.syscall_observations);
    append_host_observations(out, "service_observations", profile.service_observations);
    out += ",\"allocation_capability\":";
    if (!profile.allocation_capability.has_value()) {
        append_lit(out, "null");
    } else {
        const auto& cap = *profile.allocation_capability;
        out += "{\"tested\":";
        out += cap.tested ? "true" : "false";
        out += ",\"status\":";
        append_escaped(out, allocation_capability_status_id(cap.status));
        out += ",\"requested_bytes\":";
        append_nullable_u64(out, cap.requested_bytes);
        out += ",\"mapped_bytes\":";
        append_nullable_u64(out, cap.mapped_bytes);
        out += ",\"last_attempted_bytes\":";
        append_nullable_u64(out, cap.last_attempted_bytes);
        out += ",\"largest_reserved_bytes\":";
        append_nullable_u64(out, cap.largest_reserved_bytes);
        out += ",\"alignment_pool_safety_reserve_bytes\":";
        append_nullable_u64(out, cap.alignment_pool_safety_reserve_bytes);
        out += ",\"largest_verified_bytes\":";
        append_nullable_u64(out, cap.largest_verified_bytes);
        out += ",\"safety_reserve_bytes\":";
        append_nullable_u64(out, cap.safety_reserve_bytes);
        out += ",\"preflight_ceiling_bytes\":";
        append_nullable_u64(out, cap.preflight_ceiling_bytes);
        out += ",\"alignment_bytes\":";
        append_number(out, cap.alignment_bytes);
        out += ",\"raw_result\":";
        append_number(out, cap.raw_result);
        out += ",\"stop_reason\":";
        append_escaped(out, cap.stop_reason);
        out += ",\"detail\":";
        append_escaped(out, cap.detail);
        append_lit(out, "}");
    }
    append_lit(out, "}");
}


}  // namespace

std::string serialize_report_json_v1(const BenchmarkReport& report) {
    std::string out;
    std::size_t estimated = 8192U + report.results.size() * 1536U + report.inferences.size() * 256U +
                            report.errors.size() * 192U;
    for (const auto& r : report.results) {
        estimated += r.raw_samples.size() * 384U;
        if (r.stress_meta.has_value()) {
            estimated += r.stress_meta->time_series.size() * 128U;
        }
    }
    if (report.host_profile.has_value()) {
        estimated += 4096U;
    }
    out.reserve(estimated);

    out += "{\n";
    out += "  \"schema_version\": ";
    append_escaped(out, report.schema_version);
    out += ",\n  \"run_id\": ";
    append_escaped(out, report.run_id);
    out += ",\n  \"suite\": ";
    append_escaped(out, report.suite);
    out += ",\n  \"profile\": ";
    append_escaped(out, run_profile_id(report.profile));
    out += ",\n  \"status\": ";
    append_escaped(out, run_status_id(report.status));
    out += ",\n  \"created_at_utc\": ";
    append_escaped(out, report.created_at_utc);
    out += ",\n  \"created_at_epoch_s\": ";
    append_number(out, report.created_at_epoch_s);
    out += ",\n  \"started_at_ns\": ";
    append_number(out, report.started_at_ns);
    out += ",\n  \"finished_at_ns\": ";
    append_number(out, report.finished_at_ns);

    // build_info
    out += ",\n  \"build_info\": {";
    out += "\"app_name\":";
    append_escaped(out, report.build_info.app_name);
    out += ",\"app_version\":";
    append_escaped(out, report.build_info.app_version);
    out += ",\"target\":";
    append_escaped(out, report.build_info.target);
    out += ",\"compiler\":";
    append_escaped(out, report.build_info.compiler);
    out += ",\"cxx_standard\":";
    append_escaped(out, report.build_info.cxx_standard);
    out += ",\"isa_flags\":";
    append_escaped(out, report.build_info.isa_flags);
    out += ",\"optimization_flags\":";
    append_escaped(out, report.build_info.optimization_flags);
    out += ",\"workload_catalog_version\":";
    append_escaped(out, report.build_info.workload_catalog_version);
    out += ",\"zstd_version\":";
    append_escaped(out, report.build_info.zstd_version);
    out += ",\"shader_compiler\":";
    append_escaped(out, report.build_info.shader_compiler);
    out += ",\"shader_flags\":";
    append_escaped(out, report.build_info.shader_flags);
    out += ",\"shader_catalog_digest\":";
    append_escaped(out, report.build_info.shader_catalog_digest);
    out += ",\"libounce_version\":";
    append_escaped(out, report.build_info.libounce_version);
    out += ",\"ouncevk_version\":";
    append_escaped(out, report.build_info.ouncevk_version);
    append_lit(out, "}");

    // environment
    out += ",\n  \"environment\": {";
    out += "\"operation_mode\":";
    append_escaped(out, op_mode_id(report.environment.operation_mode));
    out += ",\"performance_mode\":";
    append_escaped(out, perf_mode_id(report.environment.performance_mode));
    out += ",\"hos_version\":";
    append_opt_string(out, report.environment.hos_version);
    out += ",\"firmware_version\":";
    append_opt_string(out, report.environment.firmware_version);
    out += ",\"allowed_core_mask\":";
    append_opt_string(out, report.environment.allowed_core_mask);
    out += ",\"permitted_cores\":[";
    for (std::size_t i = 0; i < report.environment.permitted_cores.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_number(out, report.environment.permitted_cores[i]);
    }
    out += "],\"performance_config\":";
    append_opt_u32(out, report.environment.performance_config);
    out += ",\"environment_changed\":";
    out += (report.environment.environment_changed ? "true" : "false");
    out += ",\"environment_change_notes\":[";
    for (std::size_t i = 0; i < report.environment.environment_change_notes.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_escaped(out, report.environment.environment_change_notes[i]);
    }
    append_lit(out, "]}");

    // launch_context
    out += ",\n  \"launch_context\": {";
    out += "\"kind\":";
    append_escaped(out, launch_context_short_id(report.probes.launch_context.kind));
    out += ",\"program_id\":";
    if (report.probes.program_id.ok()) {
        append_escaped(out, format_hex64(*report.probes.program_id.value));
    } else {
        append_lit(out, "null");
    }
    out += ",\"hos_is_kaihen\":";
    out += (report.probes.hos_is_kaihen ? "true" : "false");
    out += ",\"hos_is_atmosphere\":";
    out += (report.probes.hos_is_atmosphere ? "true" : "false");
    out += ",\"loader_info\":";
    append_escaped(out, report.probes.loader_info);
    out += ",\"program_id_classification\":";
    append_escaped(out, report.probes.launch_context.program_id_classification);
    out += ",\"hardware_limits_inferred_from_program_id\":";
    out += (report.probes.launch_context.hardware_limits_inferred_from_program_id ? "true" : "false");
    out += ",\"kaihen_hen\":";
    if (report.probes.kaihen_status.ok()) {
        const auto& kh = *report.probes.kaihen_status.value;
        out += "{\"hen_process_id\":";
        append_number(out, kh.hen_process_id);
        out += ",\"protocol_version\":";
        append_number(out, kh.protocol_version);
        out += ",\"initialization_result\":";
        append_number(out, kh.initialization_result);
        out += ",\"build_identity\":";
        append_opt_string(out, kh.build_identity);
        out += ",\"protocol_identifies_build\":";
        out += (kh.protocol_identifies_build ? "true" : "false");
        append_lit(out, "}");
    } else {
        append_lit(out, "null");
    }
    out += ",\"runtime_policy\":{";
    {
        const auto& rp = report.probes.launch_context.runtime_policy;
        out += "\"is_application\":";
        if (rp.is_application.has_value()) out += (*rp.is_application ? "true" : "false");
        else append_lit(out, "null");
        out += ",\"allowed_core_mask\":";
        append_opt_u64(out, rp.allowed_core_mask);
        out += ",\"permitted_core_count\":";
        append_number(out, rp.permitted_core_count);
        out += ",\"process_memory_limit_bytes\":";
        append_opt_u64(out, rp.process_memory_limit_bytes);
        out += ",\"process_memory_used_bytes\":";
        append_opt_u64(out, rp.process_memory_used_bytes);
        out += ",\"process_memory_remaining_bytes\":";
        append_opt_u64(out, rp.process_memory_remaining_bytes);
        out += ",\"heap_override_bytes\":";
        append_opt_u64(out, rp.heap_override_bytes);
        out += ",\"vulkan_available\":";
        out += (rp.vulkan_available ? "true" : "false");
        out += ",\"vk_init_result\":";
        append_number(out, rp.vk_init_result);
        out += ",\"summary\":";
        append_escaped(out, rp.summary);
    }
    append_lit(out, "}");
    out += ",\"evidence\":[";
    for (std::size_t i = 0; i < report.probes.launch_context.evidence.size(); ++i) {
        if (i > 0) out.push_back(',');
        append_escaped(out, report.probes.launch_context.evidence[i]);
    }
    append_lit(out, "]}");

    // probes
    out += ",\n  \"probes\": {\n    ";
    append_probe_field(out, "program_id", report.probes.program_id, "id");
    out += ",\n    ";
    append_probe_field(out, "is_application", report.probes.is_application, "bool");
    out += ",\n    ";
    append_probe_field(out, "firmware_version", report.probes.firmware_version, "string");
    out += ",\n    ";
    append_probe_field(out, "total_memory_bytes", report.probes.total_memory_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "used_memory_bytes", report.probes.used_memory_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "remaining_memory_bytes", report.probes.remaining_memory_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "total_non_system_memory_bytes", report.probes.total_non_system_memory_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "used_non_system_memory_bytes", report.probes.used_non_system_memory_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "address_space_size_bytes", report.probes.address_space_size_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "heap_region_size_bytes", report.probes.heap_region_size_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "heap_override_size_bytes", report.probes.heap_override_size_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "allocator_total_bytes", report.probes.allocator_total_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "allocator_used_bytes", report.probes.allocator_used_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "allocator_free_bytes", report.probes.allocator_free_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "allocator_largest_free_block_bytes", report.probes.allocator_largest_free_block_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "resource_limit_memory_bytes", report.probes.resource_limit_memory_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "allowed_core_mask", report.probes.allowed_core_mask, "bitmask");
    out += ",\n    ";
    append_probe_field(out, "observed_processor_id", report.probes.observed_processor_id, "core_id");
    out += ",\n    ";
    append_probe_field(out, "tick_freq_hz", report.probes.tick_freq_hz, "Hz");
    out += ",\n    ";
    append_probe_field(out, "cpu_clock_hz", report.probes.cpu_clock_hz, "Hz");
    out += ",\n    ";
    append_probe_field(out, "gpu_clock_hz", report.probes.gpu_clock_hz, "Hz");
    out += ",\n    ";
    append_probe_field(out, "emc_clock_hz", report.probes.emc_clock_hz, "Hz");
    out += ",\n    ";
    append_probe_field(out, "soc_temp_mc", report.probes.soc_temp_mc, "mC", /*as_signed=*/true);
    out += ",\n    ";
    append_probe_field(out, "pcb_temp_mc", report.probes.pcb_temp_mc, "mC", /*as_signed=*/true);
    out += ",\n    ";
    append_probe_field(out, "sd_total_bytes", report.probes.sd_total_bytes, "bytes");
    out += ",\n    ";
    append_probe_field(out, "sd_free_bytes", report.probes.sd_free_bytes, "bytes");
    out += ",\n    \"hos_version_raw\": ";
    append_number(out, report.probes.hos_version_raw);
    out += ",\n    \"vulkan_available\": ";
    out += (report.probes.vulkan_available ? "true" : "false");
    out += ",\n    \"vk_init_result\": ";
    append_number(out, report.probes.vk_init_result);
    out += ",\n    \"vk_device_count\": ";
    append_number(out, report.probes.vk_device_count);
    out += ",\n    \"vk_device_name\": ";
    append_escaped(out, report.probes.vk_device_name);
    out += ",\n    \"vulkan_capabilities\": ";
    if (report.probes.gpu_capabilities.has_value()) {
        append_vulkan_capabilities(out, *report.probes.gpu_capabilities);
    } else {
        append_lit(out, "null");
    }
    out += ",\n    \"display_scaling\": {";
    out += "\"display_width_px\":";
    append_number(out, report.probes.display_scaling.display_width_px);
    out += ",\"display_height_px\":";
    append_number(out, report.probes.display_scaling.display_height_px);
    out += ",\"framebuffer_width_px\":";
    append_number(out, report.probes.display_scaling.framebuffer_width_px);
    out += ",\"framebuffer_height_px\":";
    append_number(out, report.probes.display_scaling.framebuffer_height_px);
    out += ",\"display_resolution_available\":";
    out += (report.probes.display_scaling.display_resolution_available ? "true" : "false");
    out += ",\"mode\":";
    append_escaped(out, display_scaling_mode_id(report.probes.display_scaling.mode));
    out += ",\"source\":";
    append_escaped(out, report.probes.display_scaling.source);
    append_lit(out, "}");
    out += "\n  }";

    // results
    out += ",\n  \"results\": [";
    for (std::size_t idx = 0; idx < report.results.size(); ++idx) {
        const WorkloadResult& r = report.results[idx];
        if (idx > 0) append_lit(out, ",");
        out += "\n    {";
        out += "\"test_id\":";
        append_escaped(out, r.test_id);
        out += ",\"display_name\":";
        append_escaped(out, r.display_name);
        out += ",\"suite\":";
        append_escaped(out, r.suite);
        out += ",\"workload_version\":";
        append_escaped(out, r.workload_version);
        out += ",\"dataset_digest\":";
        append_escaped(out, r.dataset_digest);
        out += ",\"resolution\":";
        append_opt_string(out, r.resolution);
        out += ",\"precision\":";
        append_escaped(out, r.precision);
        out += ",\"backend\":";
        append_escaped(out, r.backend);
        out += ",\"timing_method\":";
        append_escaped(out, r.timing_method);
        out += ",\"profile\":";
        append_escaped(out, run_profile_id(r.profile));
        out += ",\"workload_mode\":";
        append_escaped(out, r.workload_mode);
        out += ",\"thread_count\":";
        append_number(out, r.thread_count);
        out += ",\"target_core\":";
        append_opt_i32(out, r.target_core);
        out += ",\"comparable\":";
        out += (r.comparable ? "true" : "false");
        out += ",\"status\":";
        append_escaped(out, subtest_status_id(r.status));
        out += ",\"required_bytes\":";
        append_number(out, r.required_bytes);
        out += ",\"available_bytes\":";
        append_opt_u64(out, r.available_bytes);
        out += ",\"scaling_ratio\":";
        append_opt_double(out, r.scaling_ratio);

        // metrics
        out += ",\"metrics\":{";
        out += "\"unit\":";
        append_escaped(out, r.metrics.unit);
        out += ",\"median_value\":";
        append_opt_double(out, r.metrics.median_value);
        out += ",\"mean_value\":";
        append_opt_double(out, r.metrics.mean_value);
        out += ",\"stddev_value\":";
        append_opt_double(out, r.metrics.stddev_value);
        out += ",\"cv_percent\":";
        append_opt_double(out, r.metrics.cv_percent);
        out += ",\"min_value\":";
        append_opt_double(out, r.metrics.min_value);
        out += ",\"max_value\":";
        append_opt_double(out, r.metrics.max_value);
        out += ",\"median_duration_ns\":";
        append_opt_u64(out, r.metrics.median_duration_ns);
        out += ",\"total_duration_ns\":";
        append_opt_u64(out, r.metrics.total_duration_ns);
        out += ",\"work_count\":";
        append_opt_u64(out, r.metrics.work_count);
        out += ",\"work_unit\":";
        append_escaped(out, r.metrics.work_unit);
        out += ",\"warmup_count\":";
        append_number(out, r.metrics.warmup_count);
        out += ",\"sample_count\":";
        append_number(out, r.metrics.sample_count);
        append_lit(out, "}");

        // raw_samples
        out += ",\"raw_samples\":[";
        for (std::size_t s = 0; s < r.raw_samples.size(); ++s) {
            if (s > 0) append_lit(out, ",");
            out += "{\"duration_ns\":";
            append_number(out, r.raw_samples[s].duration_ns);
            out += ",\"value\":";
            append_opt_double(out, r.raw_samples[s].value);
            out += ",\"observed_core_before\":";
            append_opt_u32(out, r.raw_samples[s].observed_core_before);
            out += ",\"observed_core_after\":";
            append_opt_u32(out, r.raw_samples[s].observed_core_after);
            out += ",\"raw_duration_ns\":";
            append_opt_u64(out, r.raw_samples[s].raw_duration_ns);
            out += ",\"control_loop_ns\":";
            append_opt_u64(out, r.raw_samples[s].control_loop_ns);
            out += ",\"cpu_submit_ns\":";
            append_opt_u64(out, r.raw_samples[s].cpu_submit_ns);
            out += ",\"cpu_record_ns\":";
            append_opt_u64(out, r.raw_samples[s].cpu_record_ns);
            out += ",\"cpu_queue_submit_ns\":";
            append_opt_u64(out, r.raw_samples[s].cpu_queue_submit_ns);
            out += ",\"frame_durations_ns\":[";
            for (std::size_t f = 0; f < r.raw_samples[s].frame_durations_ns.size(); ++f) {
                if (f > 0) out.push_back(',');
                append_number(out, r.raw_samples[s].frame_durations_ns[f]);
            }
            out += "],\"worker_observations\":";
            append_worker_observations(out, r.raw_samples[s].worker_observations);
            append_lit(out, "}");
        }
        append_lit(out, "]");

        // validation
        out += ",\"validation\":{";
        out += "\"checked\":";
        out += (r.validation.checked ? "true" : "false");
        out += ",\"passed\":";
        out += (r.validation.passed ? "true" : "false");
        out += ",\"expected_digest\":";
        append_escaped(out, r.validation.expected_digest);
        out += ",\"actual_digest\":";
        append_escaped(out, r.validation.actual_digest);
        out += ",\"detail\":";
        append_escaped(out, r.validation.detail);
        append_lit(out, "}");

        // affinity
        out += ",\"affinity\":{";
        out += "\"pin_requested\":";
        out += (r.affinity.pin_requested ? "true" : "false");
        out += ",\"pin_supported\":";
        out += (r.affinity.pin_supported ? "true" : "false");
        out += ",\"pin_succeeded\":";
        out += (r.affinity.pin_succeeded ? "true" : "false");
        out += ",\"verified\":";
        out += (r.affinity.verified ? "true" : "false");
        out += ",\"target_cores\":[";
        for (std::size_t c = 0; c < r.affinity.target_cores.size(); ++c) {
            if (c > 0) out.push_back(',');
            append_number(out, r.affinity.target_cores[c]);
        }
        out += "],\"observed_cores\":[";
        for (std::size_t c = 0; c < r.affinity.observed_cores.size(); ++c) {
            if (c > 0) out.push_back(',');
            append_number(out, r.affinity.observed_cores[c]);
        }
        out += "],\"migrated\":";
        out += (r.affinity.migrated ? "true" : "false");
        out += ",\"worker_observations\":";
        append_worker_observations(out, r.affinity.worker_observations);
        out += ",\"error\":";
        if (r.affinity.error.has_value()) {
            append_structured_error(out, *r.affinity.error);
        } else {
            append_lit(out, "null");
        }
        append_lit(out, "}");

        // error
        out += ",\"error\":";
        if (r.error.has_value()) {
            append_structured_error(out, *r.error);
        } else {
            append_lit(out, "null");
        }

        // memory_meta
        out += ",\"memory_meta\":";
        if (r.memory_meta.has_value()) {
            const auto& m = *r.memory_meta;
            out += "{\"working_set_bytes\":";
            append_number(out, m.working_set_bytes);
            out += ",\"alignment_bytes\":";
            append_number(out, m.alignment_bytes);
            out += ",\"access_pattern\":";
            append_escaped(out, m.access_pattern);
            out += ",\"regime_hint\":";
            append_escaped(out, m.regime_hint);
            out += ",\"payload_bytes_per_sample\":";
            append_number(out, m.payload_bytes_per_sample);
            out += ",\"bus_traffic_bytes_per_sample\":";
            append_number(out, m.bus_traffic_bytes_per_sample);
            out += ",\"logical_rw_bytes_per_sample\":";
            append_opt_u64(out, m.logical_rw_bytes_per_sample);
            out += ",\"traffic_accounting_model\":";
            append_escaped(out, m.traffic_accounting_model);
            out += ",\"steps_per_sample\":";
            append_number(out, m.steps_per_sample);
            out += ",\"control_loop_ns\":";
            append_opt_u64(out, m.control_loop_ns);
            out += ",\"raw_median_batch_ns\":";
            append_opt_u64(out, m.raw_median_batch_ns);
            out += ",\"net_median_batch_ns\":";
            append_opt_u64(out, m.net_median_batch_ns);
            out += ",\"min_timer_resolution_ns\":";
            append_opt_u64(out, m.min_timer_resolution_ns);
            append_lit(out, "}");
        } else {
            append_lit(out, "null");
        }

        // graphics_meta
        out += ",\"graphics_meta\":";
        if (r.graphics_meta.has_value()) {
            const auto& g = *r.graphics_meta;
            out += "{\"width\":";
            append_number(out, g.width);
            out += ",\"height\":";
            append_number(out, g.height);
            out += ",\"sample_count_msaa\":";
            append_number(out, g.sample_count_msaa);
            out += ",\"color_format\":";
            append_escaped(out, g.color_format);
            out += ",\"depth_format\":";
            append_escaped(out, g.depth_format);
            out += ",\"triangles_per_frame\":";
            append_number(out, g.triangles_per_frame);
            out += ",\"draw_calls_per_frame\":";
            append_number(out, g.draw_calls_per_frame);
            out += ",\"completed_frames\":";
            append_number(out, g.completed_frames);
            out += ",\"mean_fps\":";
            append_opt_double(out, g.mean_fps);
            out += ",\"median_frame_ms\":";
            append_opt_double(out, g.median_frame_ms);
            out += ",\"median_frame_ns\":";
            append_opt_u64(out, g.median_frame_ns);
            out += ",\"p95_frame_ns\":";
            append_opt_u64(out, g.p95_frame_ns);
            out += ",\"p99_frame_ns\":";
            append_opt_u64(out, g.p99_frame_ns);
            out += ",\"cpu_submit_median_ns\":";
            append_opt_u64(out, g.cpu_submit_median_ns);
            out += ",\"gpu_exec_median_ns\":";
            append_opt_u64(out, g.gpu_exec_median_ns);
            out += ",\"fps_basis\":";
            append_escaped(out, g.fps_basis);
            out += ",\"presented_fps\":";
            append_opt_double(out, g.presented_fps);
            out += ",\"cpu_record_median_ns\":";
            append_opt_u64(out, g.cpu_record_median_ns);
            out += ",\"cpu_queue_submit_median_ns\":";
            append_opt_u64(out, g.cpu_queue_submit_median_ns);
            out += ",\"presentation_mode\":";
            append_escaped(out, g.presentation_mode);
            out += ",\"vertex_shader_sha256\":";
            append_escaped(out, g.vertex_shader_sha256);
            out += ",\"fragment_shader_sha256\":";
            append_escaped(out, g.fragment_shader_sha256);
            append_lit(out, "}");
        } else {
            append_lit(out, "null");
        }

        out += ",\"storage_meta\":";
        if (r.storage_meta.has_value()) {
            const auto& sm = *r.storage_meta;
            out += "{\"io_path\":";
            append_escaped(out, sm.io_path);
            out += ",\"fsync\":";
            out += (sm.fsync ? "true" : "false");
            out += ",\"presized\":";
            out += (sm.presized ? "true" : "false");
            out += ",\"block_size_bytes\":";
            append_number(out, sm.block_size_bytes);
            out += ",\"dataset_bytes\":";
            append_number(out, sm.dataset_bytes);
            out += ",\"required_storage_bytes\":";
            append_number(out, sm.required_storage_bytes);
            out += ",\"available_storage_bytes\":";
            append_opt_u64(out, sm.available_storage_bytes);
            out += ",\"throughput_mib_s\":";
            append_opt_double(out, sm.throughput_mib_s);
            append_lit(out, "}");
        } else {
            append_lit(out, "null");
        }

        out += ",\"stress_meta\":";
        if (r.stress_meta.has_value()) {
            const auto& stm = *r.stress_meta;
            out += "{\"preset_seconds\":";
            append_number(out, stm.preset_seconds);
            out += ",\"sample_interval_ms\":";
            append_number(out, stm.sample_interval_ms);
            out += ",\"thermal_sensor_monitored\":";
            out += (stm.thermal_sensor_monitored ? "true" : "false");
            out += ",\"initial_throughput\":";
            append_opt_double(out, stm.initial_throughput);
            out += ",\"final_throughput\":";
            append_opt_double(out, stm.final_throughput);
            out += ",\"sustained_ratio\":";
            append_opt_double(out, stm.sustained_ratio);
            out += ",\"peak_soc_temp_mc\":";
            append_opt_i32(out, stm.peak_soc_temp_mc);
            out += ",\"peak_pcb_temp_mc\":";
            append_opt_i32(out, stm.peak_pcb_temp_mc);
            out += ",\"min_cpu_clock_hz\":";
            append_opt_u32(out, stm.min_cpu_clock_hz);
            out += ",\"max_cpu_clock_hz\":";
            append_opt_u32(out, stm.max_cpu_clock_hz);
            out += ",\"min_gpu_clock_hz\":";
            append_opt_u32(out, stm.min_gpu_clock_hz);
            out += ",\"max_gpu_clock_hz\":";
            append_opt_u32(out, stm.max_gpu_clock_hz);
            out += ",\"time_series\":[";
            for (std::size_t ti = 0; ti < stm.time_series.size(); ++ti) {
                if (ti > 0) out.push_back(',');
                const auto& pt = stm.time_series[ti];
                out += "{\"elapsed_ms\":";
                append_number(out, pt.elapsed_ms);
                out += ",\"throughput_value\":";
                append_opt_double(out, std::optional<double>(pt.throughput_value));
                out += ",\"soc_temp_mc\":";
                append_opt_i32(out, pt.soc_temp_mc);
                out += ",\"pcb_temp_mc\":";
                append_opt_i32(out, pt.pcb_temp_mc);
                out += ",\"cpu_clock_hz\":";
                append_opt_u32(out, pt.cpu_clock_hz);
                out += ",\"gpu_clock_hz\":";
                append_opt_u32(out, pt.gpu_clock_hz);
                out += ",\"emc_clock_hz\":";
                append_opt_u32(out, pt.emc_clock_hz);
                append_lit(out, "}");
            }
            append_lit(out, "]}");
        } else {
            append_lit(out, "null");
        }
        append_lit(out, "}");
    }
    out += "\n  ]";

    // inferences (stored separately from raw observations)
    out += ",\n  \"inferences\": [";
    for (std::size_t i = 0; i < report.inferences.size(); ++i) {
        if (i > 0) append_lit(out, ",");
        const auto& inf = report.inferences[i];
        out += "\n    {\"label\":";
        append_escaped(out, inf.label);
        out += ",\"from_working_set_bytes\":";
        append_number(out, inf.from_working_set_bytes);
        out += ",\"to_working_set_bytes\":";
        append_number(out, inf.to_working_set_bytes);
        out += ",\"from_latency_ns\":";
        append_opt_double(out, inf.from_latency_ns);
        out += ",\"to_latency_ns\":";
        append_opt_double(out, inf.to_latency_ns);
        out += ",\"jump_ratio\":";
        append_opt_double(out, inf.jump_ratio);
        out += ",\"summary\":";
        append_escaped(out, inf.summary);
        append_lit(out, "}");
    }
    out += "\n  ]";

    // errors
    out += ",\n  \"errors\": [";
    for (std::size_t i = 0; i < report.errors.size(); ++i) {
        if (i > 0) append_lit(out, ",");
        out += "\n    ";
        append_structured_error(out, report.errors[i]);
    }
    out += "\n  ]";
    if (report.host_profile.has_value()) {
        out += ",\n  \"host_profile\": ";
        append_host_profile(out, *report.host_profile);
    }
    out += "\n}\n";
    return out;
}
