namespace {

using namespace detail;
using namespace kaibench::bench;
using namespace kaibench::platform;



// Output builder for report serialization: wraps the destination string with
// compile-time-length literal appends, boolean/number/escaped-string helpers,
// and upfront reserved capacity so emission never reallocates mid-document.
struct JsonWriter {
    std::string buf;

    explicit JsonWriter(std::size_t reserve_bytes) {
        buf.reserve(reserve_bytes);
    }

    template <std::size_t N>
    void lit(const char (&lit)[N]) {
        buf.append(lit, N - 1);
    }

    void raw(std::string_view text) {
        buf.append(text);
    }

    void push(char c) {
        buf.push_back(c);
    }

    void boolean(bool value) {
        if (value) {
            lit("true");
        } else {
            lit("false");
        }
    }

    template <typename T>
    void num(T value) {
        append_number(buf, value);
    }

    void escaped(std::string_view text);
};

inline void JsonWriter::escaped(std::string_view text) {
    constexpr char hex[] = "0123456789abcdef";
    push('"');
    if (text.empty()) {
        push('"');
        return;
    }
    const char* p = text.data();
    const char* const end = p + text.size();
    while (p < end) {
        const char* hit = json_scan_string_special(p, end);
        buf.append(p, static_cast<std::size_t>(hit - p));
        if (hit == end) {
            break;
        }
        const unsigned char c = static_cast<unsigned char>(*hit);
        switch (c) {
            case '"': lit("\\\""); break;
            case '\\': lit("\\\\"); break;
            case '\b': lit("\\b"); break;
            case '\f': lit("\\f"); break;
            case '\n': lit("\\n"); break;
            case '\r': lit("\\r"); break;
            case '\t': lit("\\t"); break;
            default:
                lit("\\u00");
                push(hex[(c >> 4U) & 0x0FU]);
                push(hex[c & 0x0FU]);
                break;
        }
        p = hit + 1;
    }
    push('"');
}

void append_opt_double(JsonWriter& out, const std::optional<double>& val) {
    if (!val.has_value() || !std::isfinite(*val)) {
        out.lit("null");
        return;
    }
    out.num(*val);
}

void append_opt_u64(JsonWriter& out, const std::optional<std::uint64_t>& val) {
    if (!val.has_value()) {
        out.lit("null");
        return;
    }
    out.num(*val);
}

void append_opt_i32(JsonWriter& out, const std::optional<std::int32_t>& val) {
    if (!val.has_value()) {
        out.lit("null");
        return;
    }
    out.num(*val);
}

void append_opt_u32(JsonWriter& out, const std::optional<std::uint32_t>& val) {
    if (!val.has_value()) {
        out.lit("null");
        return;
    }
    out.num(*val);
}

void append_opt_string(JsonWriter& out, const std::optional<std::string>& val) {
    if (!val.has_value()) {
        out.lit("null");
        return;
    }
    out.escaped(*val);
}

void append_structured_error(JsonWriter& out, const StructuredError& err) {
    out.lit("{\"domain\":");
    out.escaped(err.domain);
    out.lit(",\"code\":");
    out.escaped(err.code);
    out.lit(",\"reason\":");
    out.escaped(err.reason);
    out.lit(",\"context\":");
    out.escaped(err.context);
    out.lit("}");
}

void append_worker_observations(JsonWriter& out,
                                const std::vector<WorkerAffinityObservation>& obs) {
    out.lit("[");
    for (std::size_t i = 0; i < obs.size(); ++i) {
        if (i > 0) out.push(',');
        const auto& w = obs[i];
        out.lit("{\"worker_index\":");
        out.num(w.worker_index);
        out.lit(",\"target_core\":");
        append_opt_i32(out, w.target_core);
        out.lit(",\"observed_core_before\":");
        append_opt_u32(out, w.observed_core_before);
        out.lit(",\"observed_core_after\":");
        append_opt_u32(out, w.observed_core_after);
        out.lit(",\"pin_requested\":");
        out.boolean(w.pin_requested);
        out.lit(",\"pin_attempted\":");
        out.boolean(w.pin_attempted);
        out.lit(",\"pin_succeeded\":");
        out.boolean(w.pin_succeeded);
        out.lit(",\"migrated\":");
        out.boolean(w.migrated);
        out.lit(",\"error\":");
        if (w.error.has_value()) {
            append_structured_error(out, *w.error);
        } else {
            out.lit("null");
        }
        out.lit("}");
    }
    out.lit("]");
}


template <typename T>
void append_probe_field(JsonWriter& out,
                        const char* key,
                        const ProbeValue<T>& probe,
                        const char* unit,
                        bool as_signed = false) {
    out.escaped(key);
    out.lit(":{\"value\":");
    if (probe.ok()) {
        if constexpr (std::is_same_v<T, std::string>) {
            out.escaped(*probe.value);
        } else if constexpr (std::is_same_v<T, bool>) {
            out.boolean(*probe.value);
        } else if (as_signed) {
            out.num(static_cast<std::int64_t>(*probe.value));
        } else {
            out.num(static_cast<std::uint64_t>(*probe.value));
        }
    } else {
        out.lit("null");
    }
    out.lit(",\"unit\":");
    out.escaped(unit);
    out.lit(",\"status\":");
    out.escaped(probe_status_str(probe.status));
    out.lit(",\"source\":");
    out.escaped(probe.source);
    out.lit(",\"raw_result\":");
    out.num(probe.raw_result);
    out.lit(",\"error\":");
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
        out.lit("null");
    }
    out.lit("}");
}

void append_vulkan_error(JsonWriter& out, const gpu::VulkanErrorRecord& err) {
    out.lit("{\"domain\":");
    out.escaped(err.domain);
    out.lit(",\"vk_result\":");
    out.num(err.vk_result);
    out.lit(",\"code\":");
    out.escaped(err.code);
    out.lit(",\"reason\":");
    out.escaped(err.reason);
    out.lit(",\"context\":");
    out.escaped(err.context);
    out.lit("}");
}


void append_vulkan_capabilities(JsonWriter& out, const gpu::VulkanCapabilityReport& caps) {
    out.lit("{\"available\":");
    out.boolean(caps.available);
    out.lit(",\"init_result\":");
    out.num(caps.init_result);
    out.lit(",\"fatal_error\":");
    if (caps.fatal_error.has_value()) {
        append_vulkan_error(out, *caps.fatal_error);
    } else {
        out.lit("null");
    }
    out.lit(",\"instance_api_version\":");
    out.num(caps.instance_api_version);
    out.lit(",\"device_count\":");
    out.num(caps.device_count);
    out.lit(",\"device_api_version\":");
    out.num(caps.device_api_version);
    out.lit(",\"driver_version\":");
    out.num(caps.driver_version);
    out.lit(",\"vendor_id\":");
    out.num(caps.vendor_id);
    out.lit(",\"device_id\":");
    out.num(caps.device_id);
    out.lit(",\"device_type\":");
    out.escaped(vk_device_type_id(caps.device_type));
    out.lit(",\"device_name\":");
    out.escaped(caps.device_name);
    out.lit(",\"driver_id\":");
    out.num(caps.driver_id);
    out.lit(",\"driver_name\":");
    out.escaped(caps.driver_name);
    out.lit(",\"driver_info\":");
    out.escaped(caps.driver_info);
    out.lit(",\"conformance_version\":");
    out.escaped(caps.conformance_version);
    out.lit(",\"is_unified_memory\":");
    out.boolean(caps.is_unified_memory);
    out.lit(",\"memory_budget_ext_supported\":");
    out.boolean(caps.memory_budget_ext_supported);
    out.lit(",\"selected_compute_queue_family\":");
    append_opt_u32(out, caps.selected_compute_queue_family);
    out.lit(",\"timestamp_valid_bits\":");
    out.num(caps.timestamp_valid_bits);
    out.lit(",\"timestamp_period_ns\":");
    append_opt_double(out, static_cast<double>(caps.timestamp_period_ns));
    out.lit(",\"timestamps_supported\":");
    out.boolean(caps.timestamps_supported);
    out.lit(",\"recommended_timing_method\":");
    out.escaped(caps.recommended_timing_method);
    out.lit(",\"selected_graphics_queue_family\":");
    append_opt_u32(out, caps.selected_graphics_queue_family);
    out.lit(",\"graphics_timestamp_valid_bits\":");
    out.num(caps.graphics_timestamp_valid_bits);
    out.lit(",\"graphics_timestamps_supported\":");
    out.boolean(caps.graphics_timestamps_supported);
    out.lit(",\"graphics_recommended_timing_method\":");
    out.escaped(caps.graphics_recommended_timing_method);

    out.lit(",\"features\":{");
    out.lit("\"shader_float64\":"); out.boolean(caps.features.shader_float64);
    out.lit(",\"shader_int64\":"); out.boolean(caps.features.shader_int64);
    out.lit(",\"shader_int16\":"); out.boolean(caps.features.shader_int16);
    out.lit(",\"shader_float16\":"); out.boolean(caps.features.shader_float16);
    out.lit(",\"storage_buffer_16bit_access\":"); out.boolean(caps.features.storage_buffer_16bit_access);
    out.lit(",\"uniform_and_storage_buffer_16bit_access\":"); out.boolean(caps.features.uniform_and_storage_buffer_16bit_access);
    out.lit(",\"subgroup_size_control\":"); out.boolean(caps.features.subgroup_size_control);
    out.lit("}");

    out.lit(",\"ray_tracing\":{");
    out.lit("\"acceleration_structure_ext\":"); out.boolean(caps.ray_tracing.acceleration_structure_ext);
    out.lit(",\"ray_tracing_pipeline_ext\":"); out.boolean(caps.ray_tracing.ray_tracing_pipeline_ext);
    out.lit(",\"ray_query_ext\":"); out.boolean(caps.ray_tracing.ray_query_ext);
    out.lit(",\"acceleration_structure_supported\":"); out.boolean(caps.ray_tracing.acceleration_structure_supported);
    out.lit(",\"ray_tracing_pipeline_supported\":"); out.boolean(caps.ray_tracing.ray_tracing_pipeline_supported);
    out.lit(",\"ray_query_supported\":"); out.boolean(caps.ray_tracing.ray_query_supported);
    out.lit("}");

    out.lit(",\"memory_heaps\":[");
    for (std::size_t i = 0; i < caps.memory_heaps.size(); ++i) {
        if (i > 0) out.push(',');
        const auto& h = caps.memory_heaps[i];
        out.lit("{\"heap_index\":");
        out.num(h.heap_index);
        out.lit(",\"flags\":");
        out.num(h.flags);
        out.lit(",\"is_device_local\":"); out.boolean(h.is_device_local);
        out.lit(",\"capacity_bytes\":");
        out.num(h.capacity_bytes);
        out.lit(",\"budget_bytes\":"); append_opt_u64(out, h.budget_bytes);
        out.lit(",\"usage_bytes\":"); append_opt_u64(out, h.usage_bytes);
        out.lit("}");
    }
    out.lit("]");

    out.lit(",\"queue_families\":[");
    for (std::size_t i = 0; i < caps.queue_families.size(); ++i) {
        if (i > 0) out.push(',');
        const auto& q = caps.queue_families[i];
        out.lit("{\"family_index\":");
        out.num(q.family_index);
        out.lit(",\"queue_flags\":");
        out.num(q.queue_flags);
        out.lit(",\"queue_count\":");
        out.num(q.queue_count);
        out.lit(",\"timestamp_valid_bits\":");
        out.num(q.timestamp_valid_bits);
        out.lit(",\"supports_compute\":"); out.boolean(q.supports_compute);
        out.lit(",\"supports_graphics\":"); out.boolean(q.supports_graphics);
        out.lit(",\"supports_transfer\":"); out.boolean(q.supports_transfer);
        out.lit("}");
    }
    out.lit("]");

    out.lit(",\"extensions_count\":");
    out.num(caps.extensions.empty() ? caps.recorded_extension_count : caps.extensions.size());
    out.lit(",\"sub_errors\":[");
    for (std::size_t i = 0; i < caps.sub_errors.size(); ++i) {
        if (i > 0) out.push(',');
        append_vulkan_error(out, caps.sub_errors[i]);
    }
    out.lit("]}");
}

void append_nullable_u64(JsonWriter& out, const std::optional<std::uint64_t>& value) {
    if (value.has_value()) {
        out.num(*value);
    } else {
        out.lit("null");
    }
}

void append_optional_u32(JsonWriter& out, const std::optional<std::uint32_t>& value) {
    if (value.has_value()) {
        out.num(*value);
    } else {
        out.lit("null");
    }
}

void append_host_region(JsonWriter& out, const char* key, const HostVirtualRegion& region) {
    out.lit(",\"");
    out.raw(key);
    out.lit("\":{\"base\":");
    append_nullable_u64(out, region.base);
    out.lit(",\"size\":");
    append_nullable_u64(out, region.size);
    out.lit(",\"mapped_bytes\":");
    append_nullable_u64(out, region.mapped_bytes);
    out.lit(",\"unmapped_bytes\":");
    append_nullable_u64(out, region.unmapped_bytes);
    out.lit(",\"largest_contiguous_unmapped_bytes\":");
    append_nullable_u64(out, region.largest_contiguous_unmapped_bytes);
    out.lit(",\"aligned_free_span_bytes\":");
    append_nullable_u64(out, region.aligned_free_span_bytes);
    out.lit(",\"unmapped_span_count\":");
    append_optional_u32(out, region.unmapped_span_count);
    if (region.alignment_parameters_known) {
        out.lit(",\"alignment_bytes\":");
        out.num(region.alignment_bytes == 0ULL ? 1ULL : region.alignment_bytes);
        out.lit(",\"margin_bytes\":");
        out.num(region.margin_bytes);
    }
    out.lit(",\"probe_complete\":");
    out.boolean(region.probe_complete);
    out.lit(",\"status\":");
    out.escaped(probe_status_str(region.status));
    out.lit(",\"raw_result\":");
    out.num(region.raw_result);
    out.lit("}");
}

void append_host_limit(JsonWriter& out, const char* key, const HostKernelLimit& limit) {
    out.lit(",\"");
    out.raw(key);
    out.lit("\":{");
    append_probe_field(out, "limit", limit.limit, "count");
    out.lit(",");
    append_probe_field(out, "current", limit.current, "count");
    out.lit("}");
}

void append_host_snapshot(JsonWriter& out, const HostSnapshot& snap) {
    out.lit("{");
    append_probe_field(out, "physical_memory_bytes", snap.physical_memory_bytes, "bytes");
    out.lit(",");
    append_probe_field(out, "physical_memory_used_bytes", snap.physical_memory_used_bytes, "bytes");
    out.lit(",");
    append_probe_field(out, "physical_memory_remaining_bytes", snap.physical_memory_remaining_bytes, "bytes");
    out.lit(",");
    append_probe_field(out, "non_system_memory_bytes", snap.non_system_memory_bytes, "bytes");
    out.lit(",");
    append_probe_field(out, "non_system_memory_used_bytes", snap.non_system_memory_used_bytes, "bytes");
    out.lit(",");
    append_probe_field(out, "heap_override_bytes", snap.heap_override_bytes, "bytes");
    out.lit(",");
    append_probe_field(out, "allocator_total_bytes", snap.allocator_total_bytes, "bytes");
    out.lit(",");
    append_probe_field(out, "allocator_free_bytes", snap.allocator_free_bytes, "bytes");
    out.lit(",");
    append_probe_field(out, "allocator_largest_free_block_bytes",
                       snap.allocator_largest_free_block_bytes, "bytes");
    append_host_region(out, "stack", snap.stack);
    append_host_region(out, "alias", snap.alias);
    append_host_region(out, "heap", snap.heap);
    append_host_region(out, "aslr", snap.aslr);
    const auto& space = snap.address_space;
    out.lit(",\"address_space\":{\"total_bytes\":");
    append_nullable_u64(out, space.total_bytes);
    out.lit(",\"mapped_bytes\":");
    append_nullable_u64(out, space.mapped_bytes);
    out.lit(",\"unmapped_bytes\":");
    append_nullable_u64(out, space.unmapped_bytes);
    out.lit(",\"largest_contiguous_unmapped_bytes\":");
    append_nullable_u64(out, space.largest_contiguous_unmapped_bytes);
    out.lit(",\"aligned_free_span_bytes\":");
    append_nullable_u64(out, space.aligned_free_span_bytes);
    out.lit(",\"unmapped_span_count\":");
    append_optional_u32(out, space.unmapped_span_count);
    out.lit(",\"alignment_bytes\":");
    out.num(space.alignment_bytes == 0ULL ? 1ULL : space.alignment_bytes);
    out.lit(",\"margin_bytes\":");
    out.num(space.margin_bytes);
    out.lit(",\"probe_complete\":");
    out.boolean(space.probe_complete);
    out.lit(",\"status\":");
    out.escaped(probe_status_str(space.status));
    out.lit(",\"raw_result\":");
    out.num(space.raw_result);
    out.lit("}");
    out.lit(",");
    append_probe_field(out, "kernel_resource_limit", snap.kernel_resource_limit, "bytes");
    out.lit(",");
    append_probe_field(out, "kernel_resource_used", snap.kernel_resource_used, "bytes");
    out.lit(",");
    append_probe_field(out, "available_thread_count", snap.available_thread_count, "count");
    out.lit(",");
    append_probe_field(out, "core_mask", snap.core_mask, "bitmask");
    out.lit(",");
    append_probe_field(out, "core_count", snap.core_count, "count");
    out.lit(",");
    append_probe_field(out, "preferred_core", snap.preferred_core, "core_id", /*as_signed=*/true);
    out.lit(",");
    append_probe_field(out, "affinity_mask", snap.affinity_mask, "bitmask");
    out.lit(",");
    append_probe_field(out, "priority_mask", snap.priority_mask, "bitmask");
    append_host_limit(out, "thread_limit", snap.thread_limit);
    append_host_limit(out, "event_limit", snap.event_limit);
    append_host_limit(out, "transfer_memory_limit", snap.transfer_memory_limit);
    append_host_limit(out, "session_limit", snap.session_limit);
    append_host_limit(out, "memory_limit", snap.memory_limit);
    out.lit("}");
}

void append_host_observations(JsonWriter& out,
                              const char* key,
                              const std::vector<StructuredError>& rows) {
    out.lit(",\"");
    out.raw(key);
    out.lit("\":[");
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (i > 0U) {
            out.lit(",");
        }
        append_structured_error(out, rows[i]);
    }
    out.lit("]");
}

void append_host_profile(JsonWriter& out, const HostProfile& profile) {
    out.lit("{\"profile_version\":");
    out.escaped(profile.profile_version);
    out.lit(",\"program_id\":");
    if (profile.program_id.has_value()) {
        out.escaped(*profile.program_id);
    } else {
        out.lit("null");
    }
    out.lit(",\"title_name\":");
    out.escaped(profile.title_name);
    out.lit(",\"title_identity_status\":");
    out.escaped(profile.title_identity_status);
    out.lit(",\"application_version\":");
    out.escaped(profile.application_version);
    out.lit(",\"application_version_status\":");
    out.escaped(profile.application_version_status);
    out.lit(",\"launch_context\":");
    out.escaped(profile.launch_context);
    out.lit(",\"launch_context_status\":");
    out.escaped(profile.launch_context_status);
    out.lit(",\"hos_version\":");
    out.escaped(profile.hos_version);
    out.lit(",\"hos_version_status\":");
    out.escaped(profile.hos_version_status);
    out.lit(",\"hen_identity\":");
    out.escaped(profile.hen_identity);
    out.lit(",\"hen_identity_status\":");
    out.escaped(profile.hen_identity_status);
    out.lit(",\"loader_identity\":");
    out.escaped(profile.loader_identity);
    out.lit(",\"loader_identity_status\":");
    out.escaped(profile.loader_identity_status);
    out.lit(",\"kaibench_build_version\":");
    out.escaped(profile.kaibench_build_version);
    out.lit(",\"kaibench_build_status\":");
    out.escaped(profile.kaibench_build_status);
    out.lit(",\"donor_modules_status\":");
    out.escaped(profile.donor_modules_status);
    out.lit(",\"bootstrap_entrypoint_status\":");
    out.escaped(profile.bootstrap_entrypoint_status);
    out.lit(",\"console_generation\":");
    out.escaped(profile.console_generation);
    out.lit(",\"is_real_hardware\":");
    out.boolean(profile.is_real_hardware);
    out.lit(",\"startup\":");
    append_host_snapshot(out, profile.startup);
    out.lit(",\"post_init\":");
    append_host_snapshot(out, profile.post_init);
    out.lit(",");
    append_probe_field(out, "kaibench_footprint_bytes", profile.kaibench_footprint_bytes, "bytes");
    out.lit(",\"later_snapshots\":[");
    for (std::size_t i = 0U; i < profile.later_snapshots.size(); ++i) {
        if (i > 0U) {
            out.lit(",");
        }
        append_host_snapshot(out, profile.later_snapshots[i]);
    }
    out.lit("],\"graphics\":{\"vulkan_status\":");
    out.escaped(profile.graphics.vulkan_status);
    out.lit(",\"device_name\":");
    out.escaped(profile.graphics.device_name);
    out.lit(",\"driver_name\":");
    out.escaped(profile.graphics.driver_name);
    out.lit(",\"driver_info\":");
    out.escaped(profile.graphics.driver_info);
    out.lit(",\"queue_family_count\":");
    append_optional_u32(out, profile.graphics.queue_family_count);
    out.lit(",\"api_version\":");
    append_optional_u32(out, profile.graphics.api_version);
    out.lit(",\"extension_count\":");
    append_optional_u32(out, profile.graphics.extension_count);
    out.lit(",\"device_local_bytes\":");
    append_nullable_u64(out, profile.graphics.device_local_bytes);
    out.lit(",\"device_local_budget_bytes\":");
    append_nullable_u64(out, profile.graphics.device_local_budget_bytes);
    out.lit(",\"memory_budget_status\":");
    out.escaped(profile.graphics.memory_budget_status);
    out.lit(",\"features\":");
    out.escaped(profile.graphics.features);
    out.lit(",\"egl_gles_status\":");
    out.escaped(profile.graphics.egl_gles_status);
    out.lit(",\"jit_status\":");
    out.escaped(profile.graphics.jit_status);
    out.lit(",\"video_decoder_status\":");
    out.escaped(profile.graphics.video_decoder_status);
    out.lit("}");
    append_host_observations(out, "syscall_observations", profile.syscall_observations);
    append_host_observations(out, "service_observations", profile.service_observations);
    out.lit(",\"allocation_capability\":");
    if (!profile.allocation_capability.has_value()) {
        out.lit("null");
    } else {
        const auto& cap = *profile.allocation_capability;
        out.lit("{\"tested\":");
        out.boolean(cap.tested);
        out.lit(",\"status\":");
        out.escaped(allocation_capability_status_id(cap.status));
        out.lit(",\"requested_bytes\":");
        append_nullable_u64(out, cap.requested_bytes);
        out.lit(",\"mapped_bytes\":");
        append_nullable_u64(out, cap.mapped_bytes);
        out.lit(",\"last_attempted_bytes\":");
        append_nullable_u64(out, cap.last_attempted_bytes);
        out.lit(",\"largest_reserved_bytes\":");
        append_nullable_u64(out, cap.largest_reserved_bytes);
        out.lit(",\"alignment_pool_safety_reserve_bytes\":");
        append_nullable_u64(out, cap.alignment_pool_safety_reserve_bytes);
        out.lit(",\"largest_verified_bytes\":");
        append_nullable_u64(out, cap.largest_verified_bytes);
        out.lit(",\"safety_reserve_bytes\":");
        append_nullable_u64(out, cap.safety_reserve_bytes);
        out.lit(",\"preflight_ceiling_bytes\":");
        append_nullable_u64(out, cap.preflight_ceiling_bytes);
        out.lit(",\"alignment_bytes\":");
        out.num(cap.alignment_bytes);
        out.lit(",\"raw_result\":");
        out.num(cap.raw_result);
        out.lit(",\"stop_reason\":");
        out.escaped(cap.stop_reason);
        out.lit(",\"detail\":");
        out.escaped(cap.detail);
        out.lit("}");
    }
    out.lit("}");
}


}  // namespace

std::string serialize_report_json_v1(const BenchmarkReport& report) {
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
    JsonWriter out(estimated);

    out.lit("{\n");
    out.lit("  \"schema_version\": ");
    out.escaped(report.schema_version);
    out.lit(",\n  \"run_id\": ");
    out.escaped(report.run_id);
    out.lit(",\n  \"suite\": ");
    out.escaped(report.suite);
    out.lit(",\n  \"profile\": ");
    out.escaped(run_profile_id(report.profile));
    out.lit(",\n  \"status\": ");
    out.escaped(run_status_id(report.status));
    out.lit(",\n  \"created_at_utc\": ");
    out.escaped(report.created_at_utc);
    out.lit(",\n  \"created_at_epoch_s\": ");
    out.num(report.created_at_epoch_s);
    out.lit(",\n  \"started_at_ns\": ");
    out.num(report.started_at_ns);
    out.lit(",\n  \"finished_at_ns\": ");
    out.num(report.finished_at_ns);

    // build_info
    out.lit(",\n  \"build_info\": {");
    out.lit("\"app_name\":");
    out.escaped(report.build_info.app_name);
    out.lit(",\"app_version\":");
    out.escaped(report.build_info.app_version);
    out.lit(",\"target\":");
    out.escaped(report.build_info.target);
    out.lit(",\"compiler\":");
    out.escaped(report.build_info.compiler);
    out.lit(",\"cxx_standard\":");
    out.escaped(report.build_info.cxx_standard);
    out.lit(",\"isa_flags\":");
    out.escaped(report.build_info.isa_flags);
    out.lit(",\"optimization_flags\":");
    out.escaped(report.build_info.optimization_flags);
    out.lit(",\"workload_catalog_version\":");
    out.escaped(report.build_info.workload_catalog_version);
    out.lit(",\"zstd_version\":");
    out.escaped(report.build_info.zstd_version);
    out.lit(",\"shader_compiler\":");
    out.escaped(report.build_info.shader_compiler);
    out.lit(",\"shader_flags\":");
    out.escaped(report.build_info.shader_flags);
    out.lit(",\"shader_catalog_digest\":");
    out.escaped(report.build_info.shader_catalog_digest);
    out.lit(",\"libounce_version\":");
    out.escaped(report.build_info.libounce_version);
    out.lit(",\"ouncevk_version\":");
    out.escaped(report.build_info.ouncevk_version);
    out.lit("}");

    // environment
    out.lit(",\n  \"environment\": {");
    out.lit("\"operation_mode\":");
    out.escaped(op_mode_id(report.environment.operation_mode));
    out.lit(",\"performance_mode\":");
    out.escaped(perf_mode_id(report.environment.performance_mode));
    out.lit(",\"hos_version\":");
    append_opt_string(out, report.environment.hos_version);
    out.lit(",\"firmware_version\":");
    append_opt_string(out, report.environment.firmware_version);
    out.lit(",\"allowed_core_mask\":");
    append_opt_string(out, report.environment.allowed_core_mask);
    out.lit(",\"permitted_cores\":[");
    for (std::size_t i = 0; i < report.environment.permitted_cores.size(); ++i) {
        if (i > 0) out.push(',');
        out.num(report.environment.permitted_cores[i]);
    }
    out.lit("],\"performance_config\":");
    append_opt_u32(out, report.environment.performance_config);
    out.lit(",\"environment_changed\":");
    out.boolean(report.environment.environment_changed);
    out.lit(",\"environment_change_notes\":[");
    for (std::size_t i = 0; i < report.environment.environment_change_notes.size(); ++i) {
        if (i > 0) out.push(',');
        out.escaped(report.environment.environment_change_notes[i]);
    }
    out.lit("]}");

    // launch_context
    out.lit(",\n  \"launch_context\": {");
    out.lit("\"kind\":");
    out.escaped(launch_context_short_id(report.probes.launch_context.kind));
    out.lit(",\"program_id\":");
    if (report.probes.program_id.ok()) {
        out.escaped(format_hex64(*report.probes.program_id.value));
    } else {
        out.lit("null");
    }
    out.lit(",\"hos_is_kaihen\":");
    out.boolean(report.probes.hos_is_kaihen);
    out.lit(",\"hos_is_atmosphere\":");
    out.boolean(report.probes.hos_is_atmosphere);
    out.lit(",\"loader_info\":");
    out.escaped(report.probes.loader_info);
    out.lit(",\"program_id_classification\":");
    out.escaped(report.probes.launch_context.program_id_classification);
    out.lit(",\"hardware_limits_inferred_from_program_id\":");
    out.boolean(report.probes.launch_context.hardware_limits_inferred_from_program_id);
    out.lit(",\"kaihen_hen\":");
    if (report.probes.kaihen_status.ok()) {
        const auto& kh = *report.probes.kaihen_status.value;
        out.lit("{\"hen_process_id\":");
        out.num(kh.hen_process_id);
        out.lit(",\"protocol_version\":");
        out.num(kh.protocol_version);
        out.lit(",\"initialization_result\":");
        out.num(kh.initialization_result);
        out.lit(",\"build_identity\":");
        append_opt_string(out, kh.build_identity);
        out.lit(",\"protocol_identifies_build\":");
        out.boolean(kh.protocol_identifies_build);
        out.lit("}");
    } else {
        out.lit("null");
    }
    out.lit(",\"runtime_policy\":{");
    {
        const auto& rp = report.probes.launch_context.runtime_policy;
        out.lit("\"is_application\":");
        if (rp.is_application.has_value()) out.boolean(*rp.is_application);
        else out.lit("null");
        out.lit(",\"allowed_core_mask\":");
        append_opt_u64(out, rp.allowed_core_mask);
        out.lit(",\"permitted_core_count\":");
        out.num(rp.permitted_core_count);
        out.lit(",\"process_memory_limit_bytes\":");
        append_opt_u64(out, rp.process_memory_limit_bytes);
        out.lit(",\"process_memory_used_bytes\":");
        append_opt_u64(out, rp.process_memory_used_bytes);
        out.lit(",\"process_memory_remaining_bytes\":");
        append_opt_u64(out, rp.process_memory_remaining_bytes);
        out.lit(",\"heap_override_bytes\":");
        append_opt_u64(out, rp.heap_override_bytes);
        out.lit(",\"vulkan_available\":");
        out.boolean(rp.vulkan_available);
        out.lit(",\"vk_init_result\":");
        out.num(rp.vk_init_result);
        out.lit(",\"summary\":");
        out.escaped(rp.summary);
    }
    out.lit("}");
    out.lit(",\"evidence\":[");
    for (std::size_t i = 0; i < report.probes.launch_context.evidence.size(); ++i) {
        if (i > 0) out.push(',');
        out.escaped(report.probes.launch_context.evidence[i]);
    }
    out.lit("]}");

    // probes
    out.lit(",\n  \"probes\": {\n    ");
    append_probe_field(out, "program_id", report.probes.program_id, "id");
    out.lit(",\n    ");
    append_probe_field(out, "is_application", report.probes.is_application, "bool");
    out.lit(",\n    ");
    append_probe_field(out, "firmware_version", report.probes.firmware_version, "string");
    out.lit(",\n    ");
    append_probe_field(out, "total_memory_bytes", report.probes.total_memory_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "used_memory_bytes", report.probes.used_memory_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "remaining_memory_bytes", report.probes.remaining_memory_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "total_non_system_memory_bytes", report.probes.total_non_system_memory_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "used_non_system_memory_bytes", report.probes.used_non_system_memory_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "address_space_size_bytes", report.probes.address_space_size_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "heap_region_size_bytes", report.probes.heap_region_size_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "heap_override_size_bytes", report.probes.heap_override_size_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "allocator_total_bytes", report.probes.allocator_total_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "allocator_used_bytes", report.probes.allocator_used_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "allocator_free_bytes", report.probes.allocator_free_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "allocator_largest_free_block_bytes", report.probes.allocator_largest_free_block_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "resource_limit_memory_bytes", report.probes.resource_limit_memory_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "allowed_core_mask", report.probes.allowed_core_mask, "bitmask");
    out.lit(",\n    ");
    append_probe_field(out, "observed_processor_id", report.probes.observed_processor_id, "core_id");
    out.lit(",\n    ");
    append_probe_field(out, "tick_freq_hz", report.probes.tick_freq_hz, "Hz");
    out.lit(",\n    ");
    append_probe_field(out, "cpu_clock_hz", report.probes.cpu_clock_hz, "Hz");
    out.lit(",\n    ");
    append_probe_field(out, "gpu_clock_hz", report.probes.gpu_clock_hz, "Hz");
    out.lit(",\n    ");
    append_probe_field(out, "emc_clock_hz", report.probes.emc_clock_hz, "Hz");
    out.lit(",\n    ");
    append_probe_field(out, "soc_temp_mc", report.probes.soc_temp_mc, "mC", /*as_signed=*/true);
    out.lit(",\n    ");
    append_probe_field(out, "pcb_temp_mc", report.probes.pcb_temp_mc, "mC", /*as_signed=*/true);
    out.lit(",\n    ");
    append_probe_field(out, "sd_total_bytes", report.probes.sd_total_bytes, "bytes");
    out.lit(",\n    ");
    append_probe_field(out, "sd_free_bytes", report.probes.sd_free_bytes, "bytes");
    out.lit(",\n    \"hos_version_raw\": ");
    out.num(report.probes.hos_version_raw);
    out.lit(",\n    \"vulkan_available\": ");
    out.boolean(report.probes.vulkan_available);
    out.lit(",\n    \"vk_init_result\": ");
    out.num(report.probes.vk_init_result);
    out.lit(",\n    \"vk_device_count\": ");
    out.num(report.probes.vk_device_count);
    out.lit(",\n    \"vk_device_name\": ");
    out.escaped(report.probes.vk_device_name);
    out.lit(",\n    \"vulkan_capabilities\": ");
    if (report.probes.gpu_capabilities.has_value()) {
        append_vulkan_capabilities(out, *report.probes.gpu_capabilities);
    } else {
        out.lit("null");
    }
    out.lit(",\n    \"display_scaling\": {");
    out.lit("\"display_width_px\":");
    out.num(report.probes.display_scaling.display_width_px);
    out.lit(",\"display_height_px\":");
    out.num(report.probes.display_scaling.display_height_px);
    out.lit(",\"framebuffer_width_px\":");
    out.num(report.probes.display_scaling.framebuffer_width_px);
    out.lit(",\"framebuffer_height_px\":");
    out.num(report.probes.display_scaling.framebuffer_height_px);
    out.lit(",\"display_resolution_available\":");
    out.boolean(report.probes.display_scaling.display_resolution_available);
    out.lit(",\"mode\":");
    out.escaped(display_scaling_mode_id(report.probes.display_scaling.mode));
    out.lit(",\"source\":");
    out.escaped(report.probes.display_scaling.source);
    out.lit("}");
    out.lit("\n  }");

    // results
    out.lit(",\n  \"results\": [");
    for (std::size_t idx = 0; idx < report.results.size(); ++idx) {
        const WorkloadResult& r = report.results[idx];
        if (idx > 0) out.lit(",");
        out.lit("\n    {");
        out.lit("\"test_id\":");
        out.escaped(r.test_id);
        out.lit(",\"display_name\":");
        out.escaped(r.display_name);
        out.lit(",\"suite\":");
        out.escaped(r.suite);
        out.lit(",\"workload_version\":");
        out.escaped(r.workload_version);
        out.lit(",\"dataset_digest\":");
        out.escaped(r.dataset_digest);
        out.lit(",\"resolution\":");
        append_opt_string(out, r.resolution);
        out.lit(",\"precision\":");
        out.escaped(r.precision);
        out.lit(",\"backend\":");
        out.escaped(r.backend);
        out.lit(",\"timing_method\":");
        out.escaped(r.timing_method);
        out.lit(",\"profile\":");
        out.escaped(run_profile_id(r.profile));
        out.lit(",\"workload_mode\":");
        out.escaped(r.workload_mode);
        out.lit(",\"thread_count\":");
        out.num(r.thread_count);
        out.lit(",\"target_core\":");
        append_opt_i32(out, r.target_core);
        out.lit(",\"comparable\":");
        out.boolean(r.comparable);
        out.lit(",\"status\":");
        out.escaped(subtest_status_id(r.status));
        out.lit(",\"required_bytes\":");
        out.num(r.required_bytes);
        out.lit(",\"available_bytes\":");
        append_opt_u64(out, r.available_bytes);
        out.lit(",\"scaling_ratio\":");
        append_opt_double(out, r.scaling_ratio);

        // metrics
        out.lit(",\"metrics\":{");
        out.lit("\"unit\":");
        out.escaped(r.metrics.unit);
        out.lit(",\"median_value\":");
        append_opt_double(out, r.metrics.median_value);
        out.lit(",\"mean_value\":");
        append_opt_double(out, r.metrics.mean_value);
        out.lit(",\"stddev_value\":");
        append_opt_double(out, r.metrics.stddev_value);
        out.lit(",\"cv_percent\":");
        append_opt_double(out, r.metrics.cv_percent);
        out.lit(",\"min_value\":");
        append_opt_double(out, r.metrics.min_value);
        out.lit(",\"max_value\":");
        append_opt_double(out, r.metrics.max_value);
        out.lit(",\"median_duration_ns\":");
        append_opt_u64(out, r.metrics.median_duration_ns);
        out.lit(",\"total_duration_ns\":");
        append_opt_u64(out, r.metrics.total_duration_ns);
        out.lit(",\"work_count\":");
        append_opt_u64(out, r.metrics.work_count);
        out.lit(",\"work_unit\":");
        out.escaped(r.metrics.work_unit);
        out.lit(",\"warmup_count\":");
        out.num(r.metrics.warmup_count);
        out.lit(",\"sample_count\":");
        out.num(r.metrics.sample_count);
        out.lit("}");

        // raw_samples
        out.lit(",\"raw_samples\":[");
        for (std::size_t s = 0; s < r.raw_samples.size(); ++s) {
            if (s > 0) out.lit(",");
            out.lit("{\"duration_ns\":");
            out.num(r.raw_samples[s].duration_ns);
            out.lit(",\"value\":");
            append_opt_double(out, r.raw_samples[s].value);
            out.lit(",\"observed_core_before\":");
            append_opt_u32(out, r.raw_samples[s].observed_core_before);
            out.lit(",\"observed_core_after\":");
            append_opt_u32(out, r.raw_samples[s].observed_core_after);
            out.lit(",\"raw_duration_ns\":");
            append_opt_u64(out, r.raw_samples[s].raw_duration_ns);
            out.lit(",\"control_loop_ns\":");
            append_opt_u64(out, r.raw_samples[s].control_loop_ns);
            out.lit(",\"cpu_submit_ns\":");
            append_opt_u64(out, r.raw_samples[s].cpu_submit_ns);
            out.lit(",\"cpu_record_ns\":");
            append_opt_u64(out, r.raw_samples[s].cpu_record_ns);
            out.lit(",\"cpu_queue_submit_ns\":");
            append_opt_u64(out, r.raw_samples[s].cpu_queue_submit_ns);
            out.lit(",\"frame_durations_ns\":[");
            for (std::size_t f = 0; f < r.raw_samples[s].frame_durations_ns.size(); ++f) {
                if (f > 0) out.push(',');
                out.num(r.raw_samples[s].frame_durations_ns[f]);
            }
            out.lit("],\"worker_observations\":");
            append_worker_observations(out, r.raw_samples[s].worker_observations);
            out.lit("}");
        }
        out.lit("]");

        // validation
        out.lit(",\"validation\":{");
        out.lit("\"checked\":");
        out.boolean(r.validation.checked);
        out.lit(",\"passed\":");
        out.boolean(r.validation.passed);
        out.lit(",\"expected_digest\":");
        out.escaped(r.validation.expected_digest);
        out.lit(",\"actual_digest\":");
        out.escaped(r.validation.actual_digest);
        out.lit(",\"detail\":");
        out.escaped(r.validation.detail);
        out.lit("}");

        // affinity
        out.lit(",\"affinity\":{");
        out.lit("\"pin_requested\":");
        out.boolean(r.affinity.pin_requested);
        out.lit(",\"pin_supported\":");
        out.boolean(r.affinity.pin_supported);
        out.lit(",\"pin_succeeded\":");
        out.boolean(r.affinity.pin_succeeded);
        out.lit(",\"verified\":");
        out.boolean(r.affinity.verified);
        out.lit(",\"target_cores\":[");
        for (std::size_t c = 0; c < r.affinity.target_cores.size(); ++c) {
            if (c > 0) out.push(',');
            out.num(r.affinity.target_cores[c]);
        }
        out.lit("],\"observed_cores\":[");
        for (std::size_t c = 0; c < r.affinity.observed_cores.size(); ++c) {
            if (c > 0) out.push(',');
            out.num(r.affinity.observed_cores[c]);
        }
        out.lit("],\"migrated\":");
        out.boolean(r.affinity.migrated);
        out.lit(",\"worker_observations\":");
        append_worker_observations(out, r.affinity.worker_observations);
        out.lit(",\"error\":");
        if (r.affinity.error.has_value()) {
            append_structured_error(out, *r.affinity.error);
        } else {
            out.lit("null");
        }
        out.lit("}");

        // error
        out.lit(",\"error\":");
        if (r.error.has_value()) {
            append_structured_error(out, *r.error);
        } else {
            out.lit("null");
        }

        // memory_meta
        out.lit(",\"memory_meta\":");
        if (r.memory_meta.has_value()) {
            const auto& m = *r.memory_meta;
            out.lit("{\"working_set_bytes\":");
            out.num(m.working_set_bytes);
            out.lit(",\"alignment_bytes\":");
            out.num(m.alignment_bytes);
            out.lit(",\"access_pattern\":");
            out.escaped(m.access_pattern);
            out.lit(",\"regime_hint\":");
            out.escaped(m.regime_hint);
            out.lit(",\"payload_bytes_per_sample\":");
            out.num(m.payload_bytes_per_sample);
            out.lit(",\"bus_traffic_bytes_per_sample\":");
            out.num(m.bus_traffic_bytes_per_sample);
            out.lit(",\"logical_rw_bytes_per_sample\":");
            append_opt_u64(out, m.logical_rw_bytes_per_sample);
            out.lit(",\"traffic_accounting_model\":");
            out.escaped(m.traffic_accounting_model);
            out.lit(",\"steps_per_sample\":");
            out.num(m.steps_per_sample);
            out.lit(",\"control_loop_ns\":");
            append_opt_u64(out, m.control_loop_ns);
            out.lit(",\"raw_median_batch_ns\":");
            append_opt_u64(out, m.raw_median_batch_ns);
            out.lit(",\"net_median_batch_ns\":");
            append_opt_u64(out, m.net_median_batch_ns);
            out.lit(",\"min_timer_resolution_ns\":");
            append_opt_u64(out, m.min_timer_resolution_ns);
            out.lit("}");
        } else {
            out.lit("null");
        }

        // graphics_meta
        out.lit(",\"graphics_meta\":");
        if (r.graphics_meta.has_value()) {
            const auto& g = *r.graphics_meta;
            out.lit("{\"width\":");
            out.num(g.width);
            out.lit(",\"height\":");
            out.num(g.height);
            out.lit(",\"sample_count_msaa\":");
            out.num(g.sample_count_msaa);
            out.lit(",\"color_format\":");
            out.escaped(g.color_format);
            out.lit(",\"depth_format\":");
            out.escaped(g.depth_format);
            out.lit(",\"triangles_per_frame\":");
            out.num(g.triangles_per_frame);
            out.lit(",\"draw_calls_per_frame\":");
            out.num(g.draw_calls_per_frame);
            out.lit(",\"completed_frames\":");
            out.num(g.completed_frames);
            out.lit(",\"mean_fps\":");
            append_opt_double(out, g.mean_fps);
            out.lit(",\"median_frame_ms\":");
            append_opt_double(out, g.median_frame_ms);
            out.lit(",\"median_frame_ns\":");
            append_opt_u64(out, g.median_frame_ns);
            out.lit(",\"p95_frame_ns\":");
            append_opt_u64(out, g.p95_frame_ns);
            out.lit(",\"p99_frame_ns\":");
            append_opt_u64(out, g.p99_frame_ns);
            out.lit(",\"cpu_submit_median_ns\":");
            append_opt_u64(out, g.cpu_submit_median_ns);
            out.lit(",\"gpu_exec_median_ns\":");
            append_opt_u64(out, g.gpu_exec_median_ns);
            out.lit(",\"fps_basis\":");
            out.escaped(g.fps_basis);
            out.lit(",\"presented_fps\":");
            append_opt_double(out, g.presented_fps);
            out.lit(",\"cpu_record_median_ns\":");
            append_opt_u64(out, g.cpu_record_median_ns);
            out.lit(",\"cpu_queue_submit_median_ns\":");
            append_opt_u64(out, g.cpu_queue_submit_median_ns);
            out.lit(",\"presentation_mode\":");
            out.escaped(g.presentation_mode);
            out.lit(",\"vertex_shader_sha256\":");
            out.escaped(g.vertex_shader_sha256);
            out.lit(",\"fragment_shader_sha256\":");
            out.escaped(g.fragment_shader_sha256);
            out.lit("}");
        } else {
            out.lit("null");
        }

        out.lit(",\"storage_meta\":");
        if (r.storage_meta.has_value()) {
            const auto& sm = *r.storage_meta;
            out.lit("{\"io_path\":");
            out.escaped(sm.io_path);
            out.lit(",\"fsync\":");
            out.boolean(sm.fsync);
            out.lit(",\"presized\":");
            out.boolean(sm.presized);
            out.lit(",\"block_size_bytes\":");
            out.num(sm.block_size_bytes);
            out.lit(",\"dataset_bytes\":");
            out.num(sm.dataset_bytes);
            out.lit(",\"required_storage_bytes\":");
            out.num(sm.required_storage_bytes);
            out.lit(",\"available_storage_bytes\":");
            append_opt_u64(out, sm.available_storage_bytes);
            out.lit(",\"throughput_mib_s\":");
            append_opt_double(out, sm.throughput_mib_s);
            out.lit("}");
        } else {
            out.lit("null");
        }

        out.lit(",\"stress_meta\":");
        if (r.stress_meta.has_value()) {
            const auto& stm = *r.stress_meta;
            out.lit("{\"preset_seconds\":");
            out.num(stm.preset_seconds);
            out.lit(",\"sample_interval_ms\":");
            out.num(stm.sample_interval_ms);
            out.lit(",\"thermal_sensor_monitored\":");
            out.boolean(stm.thermal_sensor_monitored);
            out.lit(",\"initial_throughput\":");
            append_opt_double(out, stm.initial_throughput);
            out.lit(",\"final_throughput\":");
            append_opt_double(out, stm.final_throughput);
            out.lit(",\"sustained_ratio\":");
            append_opt_double(out, stm.sustained_ratio);
            out.lit(",\"peak_soc_temp_mc\":");
            append_opt_i32(out, stm.peak_soc_temp_mc);
            out.lit(",\"peak_pcb_temp_mc\":");
            append_opt_i32(out, stm.peak_pcb_temp_mc);
            out.lit(",\"min_cpu_clock_hz\":");
            append_opt_u32(out, stm.min_cpu_clock_hz);
            out.lit(",\"max_cpu_clock_hz\":");
            append_opt_u32(out, stm.max_cpu_clock_hz);
            out.lit(",\"min_gpu_clock_hz\":");
            append_opt_u32(out, stm.min_gpu_clock_hz);
            out.lit(",\"max_gpu_clock_hz\":");
            append_opt_u32(out, stm.max_gpu_clock_hz);
            out.lit(",\"time_series\":[");
            for (std::size_t ti = 0; ti < stm.time_series.size(); ++ti) {
                if (ti > 0) out.push(',');
                const auto& pt = stm.time_series[ti];
                out.lit("{\"elapsed_ms\":");
                out.num(pt.elapsed_ms);
                out.lit(",\"throughput_value\":");
                append_opt_double(out, std::optional<double>(pt.throughput_value));
                out.lit(",\"soc_temp_mc\":");
                append_opt_i32(out, pt.soc_temp_mc);
                out.lit(",\"pcb_temp_mc\":");
                append_opt_i32(out, pt.pcb_temp_mc);
                out.lit(",\"cpu_clock_hz\":");
                append_opt_u32(out, pt.cpu_clock_hz);
                out.lit(",\"gpu_clock_hz\":");
                append_opt_u32(out, pt.gpu_clock_hz);
                out.lit(",\"emc_clock_hz\":");
                append_opt_u32(out, pt.emc_clock_hz);
                out.lit("}");
            }
            out.lit("]}");
        } else {
            out.lit("null");
        }
        out.lit("}");
    }
    out.lit("\n  ]");

    // inferences (stored separately from raw observations)
    out.lit(",\n  \"inferences\": [");
    for (std::size_t i = 0; i < report.inferences.size(); ++i) {
        if (i > 0) out.lit(",");
        const auto& inf = report.inferences[i];
        out.lit("\n    {\"label\":");
        out.escaped(inf.label);
        out.lit(",\"from_working_set_bytes\":");
        out.num(inf.from_working_set_bytes);
        out.lit(",\"to_working_set_bytes\":");
        out.num(inf.to_working_set_bytes);
        out.lit(",\"from_latency_ns\":");
        append_opt_double(out, inf.from_latency_ns);
        out.lit(",\"to_latency_ns\":");
        append_opt_double(out, inf.to_latency_ns);
        out.lit(",\"jump_ratio\":");
        append_opt_double(out, inf.jump_ratio);
        out.lit(",\"summary\":");
        out.escaped(inf.summary);
        out.lit("}");
    }
    out.lit("\n  ]");

    // errors
    out.lit(",\n  \"errors\": [");
    for (std::size_t i = 0; i < report.errors.size(); ++i) {
        if (i > 0) out.lit(",");
        out.lit("\n    ");
        append_structured_error(out, report.errors[i]);
    }
    out.lit("\n  ]");
    if (report.host_profile.has_value()) {
        out.lit(",\n  \"host_profile\": ");
        append_host_profile(out, *report.host_profile);
    }
    out.lit("\n}\n");
    return std::move(out.buf);
}
