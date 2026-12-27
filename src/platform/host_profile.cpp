#include "platform/host_profile.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace kaibench::platform {
namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

bool add_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool align_up_u64(std::uint64_t value, std::uint64_t alignment, std::uint64_t& out) noexcept {
    if (alignment <= 1ULL) {
        out = value;
        return true;
    }
    const bool power_of_two = (alignment & (alignment - 1ULL)) == 0ULL;
    const std::uint64_t rem = power_of_two ? (value & (alignment - 1ULL)) : (value % alignment);
    if (rem == 0ULL) {
        out = value;
        return true;
    }
    return add_u64(value, alignment - rem, out);
}

std::uint64_t align_down_u64(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (alignment <= 1ULL) {
        return value;
    }
    if ((alignment & (alignment - 1ULL)) == 0ULL) {
        return value & ~(alignment - 1ULL);
    }
    return value - (value % alignment);
}

/// Both ends of the usable window are aligned. A span that cannot hold the alignment is zero.
std::uint64_t aligned_free_in_span(std::uint64_t base,
                                   std::uint64_t size,
                                   std::uint64_t alignment,
                                   std::uint64_t margin) noexcept {
    if (size == 0ULL) {
        return 0ULL;
    }
    if (margin > 0ULL && (size < margin || (size - margin) < margin)) {
        return 0ULL;
    }
    std::uint64_t usable_begin = 0ULL;
    std::uint64_t usable_end = 0ULL;
    if (!add_u64(base, margin, usable_begin)) {
        return 0ULL;
    }
    if (!add_u64(base, size - margin, usable_end) || usable_end <= usable_begin) {
        return 0ULL;
    }
    const std::uint64_t align = alignment == 0ULL ? 1ULL : alignment;
    std::uint64_t lo = 0ULL;
    if (!align_up_u64(usable_begin, align, lo)) {
        return 0ULL;
    }
    const std::uint64_t hi = align_down_u64(usable_end, align);
    if (hi <= lo) {
        return 0ULL;
    }
    return hi - lo;
}

template <typename T>
ProbeValue<T> unavailable_probe(std::string_view source) {
    return ProbeValue<T>::failed(ProbeStatus::Unavailable, 0U, std::string(source), "");
}

void fill_unavailable_limits(HostSnapshot& snap, std::string_view source) {
    const auto missing = unavailable_probe<std::uint64_t>(source);
    for (HostKernelLimit* limit : {&snap.thread_limit, &snap.event_limit, &snap.transfer_memory_limit,
                                   &snap.session_limit, &snap.memory_limit}) {
        limit->limit = missing;
        limit->current = missing;
    }
}

struct SpanAgg {
    std::uint64_t mapped{0};
    std::uint64_t unmapped{0};
    std::uint64_t largest{0};
    std::uint64_t best_aligned{0};
    std::uint32_t unmapped_spans{0};
    bool in_run{false};
    std::uint64_t run_base{0};
    std::uint64_t run_end{0};
    bool overflow{false};
};

void close_run(SpanAgg& agg, std::uint64_t alignment, std::uint64_t margin) noexcept {
    if (!agg.in_run) {
        return;
    }
    const std::uint64_t len = agg.run_end - agg.run_base;
    agg.in_run = false;
    if (len == 0ULL) {
        return;
    }
    if (len > agg.largest) {
        agg.largest = len;
    }
    const std::uint64_t aligned = aligned_free_in_span(agg.run_base, len, alignment, margin);
    if (aligned > agg.best_aligned) {
        agg.best_aligned = aligned;
    }
    if (agg.unmapped_spans < std::numeric_limits<std::uint32_t>::max()) {
        ++agg.unmapped_spans;
    }
}

bool add_unmapped(SpanAgg& agg,
                  std::uint64_t lo,
                  std::uint64_t hi,
                  std::uint64_t alignment,
                  std::uint64_t margin) noexcept {
    if (hi <= lo) {
        return true;
    }
    if (!add_u64(agg.unmapped, hi - lo, agg.unmapped)) {
        agg.overflow = true;
        return false;
    }
    if (agg.in_run && agg.run_end == lo) {
        agg.run_end = hi;
        return true;
    }
    close_run(agg, alignment, margin);
    agg.in_run = true;
    agg.run_base = lo;
    agg.run_end = hi;
    return true;
}

bool add_mapped(SpanAgg& agg,
                std::uint64_t piece,
                std::uint64_t alignment,
                std::uint64_t margin) noexcept {
    close_run(agg, alignment, margin);
    if (piece == 0ULL) {
        return true;
    }
    if (!add_u64(agg.mapped, piece, agg.mapped)) {
        agg.overflow = true;
        return false;
    }
    return true;
}

struct RegionWalk {
    RegionBounds bounds{};
    SpanAgg agg{};
    std::uint64_t end{0};
    bool end_ok{false};
};

void prepare_region(RegionWalk& region, const RegionBounds& bounds) noexcept {
    region.bounds = bounds;
    region.end_ok = false;
    region.end = 0ULL;
    if (!bounds.present || bounds.status != ProbeStatus::Ok || bounds.size == 0ULL) {
        return;
    }
    region.end_ok = add_u64(bounds.base, bounds.size, region.end);
}

void clip_piece(RegionWalk& region,
                bool unmapped,
                std::uint64_t piece_lo,
                std::uint64_t piece_hi,
                std::uint64_t alignment,
                std::uint64_t margin) noexcept {
    if (!region.end_ok || region.agg.overflow || piece_hi <= piece_lo) {
        return;
    }
    const std::uint64_t lo = piece_lo > region.bounds.base ? piece_lo : region.bounds.base;
    const std::uint64_t hi = piece_hi < region.end ? piece_hi : region.end;
    if (hi <= lo) {
        return;
    }
    if (unmapped) {
        (void)add_unmapped(region.agg, lo, hi, alignment, margin);
    } else {
        (void)add_mapped(region.agg, hi - lo, alignment, margin);
    }
}

HostVirtualRegion publish_region(const RegionWalk& region,
                                 bool walk_failed,
                                 std::uint32_t fail_rc,
                                 std::uint64_t cursor,
                                 bool query_missing,
                                 std::uint64_t alignment,
                                 std::uint64_t margin) {
    HostVirtualRegion out{};
    out.alignment_bytes = alignment == 0ULL ? 1ULL : alignment;
    out.margin_bytes = margin;
    out.raw_result = region.bounds.raw_result;
    const bool bounds_ok = region.bounds.present && region.bounds.status == ProbeStatus::Ok;
    if (!bounds_ok) {
        out.status = region.bounds.present ? region.bounds.status : ProbeStatus::Unavailable;
        if (out.status == ProbeStatus::Ok) {
            out.status = ProbeStatus::Unavailable;
        }
        out.probe_complete = false;
        return out;
    }
    out.base = region.bounds.base;
    out.size = region.bounds.size;
    if (region.bounds.size == 0ULL) {
        out.status = ProbeStatus::Ok;
        out.probe_complete = true;
        out.mapped_bytes = 0ULL;
        out.unmapped_bytes = 0ULL;
        out.largest_contiguous_unmapped_bytes = 0ULL;
        out.aligned_free_span_bytes = 0ULL;
        out.unmapped_span_count = 0U;
        out.raw_result = 0U;
        return out;
    }
    if (!region.end_ok || query_missing) {
        out.status = query_missing ? ProbeStatus::Unavailable : ProbeStatus::Failed;
        out.probe_complete = false;
        return out;
    }
    const bool covered = cursor >= region.end && !region.agg.overflow;
    const bool failed_inside = (walk_failed || region.agg.overflow) && cursor < region.end;
    if (!covered || failed_inside) {
        out.status = ProbeStatus::Failed;
        out.probe_complete = false;
        if (failed_inside && fail_rc != 0U) {
            out.raw_result = fail_rc;
        }
        return out;
    }
    out.status = ProbeStatus::Ok;
    out.probe_complete = true;
    out.raw_result = 0U;
    out.mapped_bytes = region.agg.mapped;
    out.unmapped_bytes = region.agg.unmapped;
    out.largest_contiguous_unmapped_bytes = region.agg.largest;
    out.aligned_free_span_bytes = region.agg.best_aligned;
    out.unmapped_span_count = region.agg.unmapped_spans;
    return out;
}

void publish_process(HostAddressSpace& out,
                     const SpanAgg& agg,
                     bool failed,
                     std::uint32_t fail_rc,
                     bool saw_span,
                     std::uint64_t cursor,
                     std::uint64_t space_limit) {
    out.raw_result = fail_rc;
    const bool reached = space_limit != 0ULL && cursor >= space_limit && !failed && !agg.overflow;
    if (!saw_span || !reached) {
        out.status = ProbeStatus::Failed;
        out.probe_complete = false;
        if (!saw_span || agg.overflow) {
            return;
        }
        std::uint64_t total = 0ULL;
        if (!add_u64(agg.mapped, agg.unmapped, total)) {
            return;
        }
        out.total_bytes = total;
        out.mapped_bytes = agg.mapped;
        out.unmapped_bytes = agg.unmapped;
        out.largest_contiguous_unmapped_bytes = agg.largest;
        out.aligned_free_span_bytes = agg.best_aligned;
        out.unmapped_span_count = agg.unmapped_spans;
        return;
    }
    std::uint64_t total = 0ULL;
    if (!add_u64(agg.mapped, agg.unmapped, total) || total != cursor) {
        out.status = ProbeStatus::Failed;
        out.probe_complete = false;
        out.total_bytes = agg.mapped;
        out.mapped_bytes = agg.mapped;
        out.unmapped_bytes = agg.unmapped;
        return;
    }
    out.status = ProbeStatus::Ok;
    out.probe_complete = true;
    out.raw_result = 0U;
    out.total_bytes = total;
    out.mapped_bytes = agg.mapped;
    out.unmapped_bytes = agg.unmapped;
    out.largest_contiguous_unmapped_bytes = agg.largest;
    out.aligned_free_span_bytes = agg.best_aligned;
    out.unmapped_span_count = agg.unmapped_spans;
}

std::vector<std::uint64_t> default_allocation_steps() {
    return {2ULL * kMiB, 4ULL * kMiB, 8ULL * kMiB, 16ULL * kMiB, 32ULL * kMiB, 64ULL * kMiB, 128ULL * kMiB, 256ULL * kMiB, 512ULL * kMiB,
            1024ULL * kMiB};
}

HostAllocationCapability failed_probe(std::uint64_t cap,
                                      std::uint64_t alignment,
                                      std::uint32_t raw,
                                      std::string stop,
                                      std::string detail) {
    HostAllocationCapability cap_out{};
    cap_out.tested = true;
    cap_out.status = AllocationCapabilityStatus::Failed;
    cap_out.requested_bytes = cap;
    cap_out.alignment_bytes = alignment;
    cap_out.raw_result = raw;
    cap_out.stop_reason = std::move(stop);
    cap_out.detail = std::move(detail);
    return cap_out;
}

PageCheck touch_pages(void* block, std::uint64_t bytes, const std::function<bool()>& cancelled) {
    if (block == nullptr || bytes < sizeof(std::uint32_t)) {
        return PageCheck::IntegrityFailed;
    }
    auto* bytes_ptr = static_cast<unsigned char*>(block);
    for (const bool write : {true, false}) {
        for (std::uint64_t off = 0ULL; off < bytes; off += kHostAllocationPageBytes) {
            if ((off / kHostAllocationPageBytes) % 32ULL == 0ULL && cancelled && cancelled()) {
                return PageCheck::Cancelled;
            }
            auto* word = reinterpret_cast<volatile std::uint32_t*>(bytes_ptr + off);
            const auto pattern = static_cast<std::uint32_t>(off / kHostAllocationPageBytes) ^ 0xA5A5A5A5U;
            if (write) {
                *word = pattern;
            } else if (*word != pattern) {
                return PageCheck::IntegrityFailed;
            }
        }
    }
    return PageCheck::Ok;
}

const char* launch_kind_id(LaunchContextKind kind) noexcept {
    return launch_context_short_id(kind);
}

}  // namespace

const char* allocation_capability_status_id(AllocationCapabilityStatus status) noexcept {
    switch (status) {
        case AllocationCapabilityStatus::NotTested:
            return "not_tested";
        case AllocationCapabilityStatus::Ok:
            return "ok";
        case AllocationCapabilityStatus::Failed:
            return "failed";
        case AllocationCapabilityStatus::Unavailable:
            return "unavailable";
        case AllocationCapabilityStatus::Cancelled:
            return "cancelled";
        case AllocationCapabilityStatus::IntegrityFailed:
            return "integrity_failed";
    }
    return "unavailable";
}

bool parse_allocation_capability_status(std::string_view text,
                                        AllocationCapabilityStatus& out) noexcept {
    if (text == "not_tested") {
        out = AllocationCapabilityStatus::NotTested;
        return true;
    }
    if (text == "ok") {
        out = AllocationCapabilityStatus::Ok;
        return true;
    }
    if (text == "failed") {
        out = AllocationCapabilityStatus::Failed;
        return true;
    }
    if (text == "unavailable") {
        out = AllocationCapabilityStatus::Unavailable;
        return true;
    }
    if (text == "cancelled") {
        out = AllocationCapabilityStatus::Cancelled;
        return true;
    }
    if (text == "integrity_failed") {
        out = AllocationCapabilityStatus::IntegrityFailed;
        return true;
    }
    return false;
}

bool is_known_console_generation(std::string_view generation) noexcept {
    return generation == "unknown" || generation == "ns1" || generation == "ns2";
}

bool is_allowed_allocation_alignment(std::uint64_t alignment) noexcept {
    return alignment == kHostAllocationPageBytes || alignment == kHostAllocationDefaultAlignment ||
           alignment == kHostAllocationLargeAlignment;
}

std::optional<std::string> format_program_id_hex(std::uint64_t program_id) {
    char buf[19];
    std::snprintf(buf, sizeof(buf), "0x%016llX", static_cast<unsigned long long>(program_id));
    return std::string(buf);
}

#include "detail/host_profile_walk.inc"

HostSnapshot unavailable_host_snapshot(std::string_view source) {
    HostSnapshot snap{};
    snap.physical_memory_bytes = unavailable_probe<std::uint64_t>(source);
    snap.physical_memory_used_bytes = unavailable_probe<std::uint64_t>(source);
    snap.physical_memory_remaining_bytes = unavailable_probe<std::uint64_t>(source);
    snap.non_system_memory_bytes = unavailable_probe<std::uint64_t>(source);
    snap.non_system_memory_used_bytes = unavailable_probe<std::uint64_t>(source);
    snap.heap_override_bytes = unavailable_probe<std::uint64_t>(source);
    snap.allocator_total_bytes = unavailable_probe<std::uint64_t>(source);
    snap.allocator_free_bytes = unavailable_probe<std::uint64_t>(source);
    snap.allocator_largest_free_block_bytes = ProbeValue<std::uint64_t>::failed(
        ProbeStatus::Unsupported, 0U, std::string(source), "Largest free block was not queried");
    snap.kernel_resource_limit = unavailable_probe<std::uint64_t>(source);
    snap.kernel_resource_used = unavailable_probe<std::uint64_t>(source);
    snap.available_thread_count = unavailable_probe<std::uint32_t>(source);
    snap.core_mask = unavailable_probe<std::uint64_t>(source);
    snap.core_count = unavailable_probe<std::uint32_t>(source);
    snap.preferred_core = unavailable_probe<std::int32_t>(source);
    snap.affinity_mask = unavailable_probe<std::uint64_t>(source);
    snap.priority_mask = unavailable_probe<std::uint64_t>(source);
    fill_unavailable_limits(snap, source);
    snap.address_space.alignment_bytes = kHostAddressAlignmentBytes;
    snap.address_space.margin_bytes = kHostAddressMarginBytes;
    snap.address_space.status = ProbeStatus::Unavailable;
    for (HostVirtualRegion* region : {&snap.stack, &snap.alias, &snap.heap, &snap.aslr}) {
        region->status = ProbeStatus::Unavailable;
        region->alignment_bytes = kHostAddressAlignmentBytes;
        region->margin_bytes = kHostAddressMarginBytes;
    }
    return snap;
}

HostObservation unavailable_host_observation(std::string_view reason) {
    HostObservation obs{};
    obs.snapshot = unavailable_host_snapshot("host_profile");
    obs.title_name = "unknown";
    obs.title_identity_status = "unknown";
    obs.service_observations.push_back(
        {"host_profile", "UNAVAILABLE", std::string(reason), "host_profile"});
    return obs;
}

HostObservation observation_from_probes(const SystemProbeSnapshot& snap) {
    HostObservation obs = unavailable_host_observation("Host build has no Horizon services");
    obs.snapshot.physical_memory_bytes = snap.total_memory_bytes;
    obs.snapshot.physical_memory_used_bytes = snap.used_memory_bytes;
    if (snap.remaining_memory_bytes.ok()) {
        obs.snapshot.physical_memory_remaining_bytes = snap.remaining_memory_bytes;
    } else if (snap.total_memory_bytes.ok() && snap.used_memory_bytes.ok()) {
        const std::uint64_t total = *snap.total_memory_bytes.value;
        const std::uint64_t used = *snap.used_memory_bytes.value;
        if (used <= total) {
            obs.snapshot.physical_memory_remaining_bytes = ProbeValue<std::uint64_t>::ok(
                total - used, "derived: TotalMemorySize - UsedMemorySize");
        } else {
            obs.snapshot.physical_memory_remaining_bytes = ProbeValue<std::uint64_t>::failed(
                ProbeStatus::Failed, 0U, "derived", "UsedMemorySize exceeds TotalMemorySize");
        }
    }
    obs.snapshot.non_system_memory_bytes = snap.total_non_system_memory_bytes;
    obs.snapshot.non_system_memory_used_bytes = snap.used_non_system_memory_bytes;
    obs.snapshot.heap_override_bytes = snap.heap_override_size_bytes;
    obs.snapshot.allocator_total_bytes = snap.allocator_total_bytes;
    obs.snapshot.allocator_free_bytes = snap.allocator_free_bytes;
    obs.snapshot.allocator_largest_free_block_bytes = snap.allocator_largest_free_block_bytes;
    obs.snapshot.core_mask = snap.allowed_core_mask;
    if (snap.allowed_core_mask.ok()) {
        obs.snapshot.core_count = ProbeValue<std::uint32_t>::ok(
            static_cast<std::uint32_t>(popcount64(*snap.allowed_core_mask.value)),
            "derived: popcount(CoreMask)");
    }
    obs.snapshot.preferred_core = snap.thread_preferred_core;
    obs.snapshot.affinity_mask = snap.thread_affinity_mask;
    if (snap.resource_limit_memory_bytes.status != ProbeStatus::Unavailable ||
        snap.resource_limit_memory_bytes.ok()) {
        obs.snapshot.memory_limit.limit = snap.resource_limit_memory_bytes;
    }
    if (snap.program_id.ok()) {
        obs.program_id = format_program_id_hex(*snap.program_id.value);
    }
    obs.syscall_observations.push_back(
        {"syscall", "UNAVAILABLE", "Host build has no svcGetInfo", "svcGetInfo"});
    return obs;
}

HostGraphicsObservation graphics_from_probes(const SystemProbeSnapshot& snap) {
    HostGraphicsObservation graphics{};
    graphics.egl_gles_status = "unsupported";
    graphics.jit_status = "not_tested";
    graphics.video_decoder_status = "not_tested";
    if (!snap.gpu_capabilities.has_value()) {
        graphics.vulkan_status = "not_tested";
        graphics.memory_budget_status = "not_tested";
        return graphics;
    }
    const gpu::VulkanCapabilityReport& caps = *snap.gpu_capabilities;
    graphics.vulkan_status = caps.available ? "ok" : "unavailable";
    graphics.device_name = caps.device_name;
    graphics.driver_name = caps.driver_name;
    graphics.driver_info = caps.driver_info;
    graphics.queue_family_count = static_cast<std::uint32_t>(caps.queue_families.size());
    graphics.api_version = caps.device_api_version;
    if (caps.recorded_extension_count <= 0xFFFFFFFFULL) {
        graphics.extension_count = static_cast<std::uint32_t>(caps.recorded_extension_count);
    }
    std::uint64_t local = 0ULL;
    std::uint64_t budget = 0ULL;
    bool any_local = false;
    bool budget_complete = caps.memory_budget_ext_supported;
    bool overflow = false;
    for (const auto& heap : caps.memory_heaps) {
        if (!heap.is_device_local) {
            continue;
        }
        any_local = true;
        if (!add_u64(local, heap.capacity_bytes, local)) {
            overflow = true;
        }
        if (!heap.budget_bytes.has_value() || !add_u64(budget, *heap.budget_bytes, budget)) {
            budget_complete = false;
        }
    }
    if (any_local && !overflow) {
        graphics.device_local_bytes = local;
    }
    if (caps.memory_budget_ext_supported && budget_complete && any_local && !overflow) {
        graphics.memory_budget_status = "ok";
        graphics.device_local_budget_bytes = budget;
    } else if (!caps.memory_budget_ext_supported) {
        graphics.memory_budget_status = "unsupported";
    } else {
        graphics.memory_budget_status = "not_tested";
    }
    std::string features{};
    const auto add_feature = [&](bool enabled, const char* name) {
        if (!enabled) {
            return;
        }
        if (!features.empty()) {
            features += ",";
        }
        features += name;
    };
    add_feature(caps.features.shader_float64, "shader_float64");
    add_feature(caps.features.shader_int64, "shader_int64");
    add_feature(caps.features.shader_int16, "shader_int16");
    add_feature(caps.features.shader_float16, "shader_float16");
    add_feature(caps.features.storage_buffer_16bit_access, "storage_buffer_16bit");
    add_feature(caps.features.uniform_and_storage_buffer_16bit_access, "uniform_storage_16bit");
    add_feature(caps.features.subgroup_size_control, "subgroup_size_control");
    graphics.features = std::move(features);
    return graphics;
}

void apply_profile_context(HostProfile& profile,
                           const SystemProbeSnapshot& snap,
                           std::string_view build_version,
                           const HostObservation& post) {
    profile.application_version = post.application_version.empty() ? "unknown" : post.application_version;
    profile.application_version_status = post.application_version_status.empty()
                                             ? "unknown"
                                             : post.application_version_status;
    profile.kaibench_build_version = build_version.empty() ? "unknown" : std::string(build_version);
#ifdef KAIBENCH_SOURCE_REVISION
    profile.kaibench_build_version += " @" KAIBENCH_SOURCE_REVISION;
    profile.kaibench_build_status = "ok";
#else
    profile.kaibench_build_status = "unavailable";
#endif
    profile.launch_context = launch_kind_id(snap.launch_context.kind);
    profile.launch_context_status =
        snap.launch_context.kind == LaunchContextKind::Unknown ? "unknown" : "ok";
    if (snap.hos_version_raw != 0U) {
        profile.hos_version = format_hos_version(snap.hos_version_raw);
        profile.hos_version_status = "ok";
    } else {
        profile.hos_version = "unknown";
        profile.hos_version_status = "unknown";
    }
    if (snap.kaihen_status.ok()) {
        const auto& hen = *snap.kaihen_status.value;
        profile.hen_identity = "kaihen protocol=" + std::to_string(hen.protocol_version);
        profile.hen_identity_status = "ok";
    } else if (snap.hos_is_kaihen) {
        profile.hen_identity = "kaihen";
        profile.hen_identity_status = "ok";
    } else if (snap.kaihen_status.status == ProbeStatus::Failed) {
        profile.hen_identity = "unknown";
        profile.hen_identity_status = "failed";
    } else {
        profile.hen_identity = "unknown";
        profile.hen_identity_status = "unavailable";
    }
    if (!snap.loader_info.empty()) {
        profile.loader_identity = snap.loader_info;
        profile.loader_identity_status = "ok";
    } else {
        profile.loader_identity = "unknown";
        profile.loader_identity_status = "unknown";
    }
    profile.donor_modules_status = "not_tested";
    profile.bootstrap_entrypoint_status = "not_tested";
    profile.graphics = graphics_from_probes(snap);

    if (profile.startup.physical_memory_used_bytes.ok() &&
        profile.post_init.physical_memory_used_bytes.ok()) {
        const std::uint64_t before = *profile.startup.physical_memory_used_bytes.value;
        const std::uint64_t after = *profile.post_init.physical_memory_used_bytes.value;
        if (after >= before) {
            profile.kaibench_footprint_bytes = ProbeValue<std::uint64_t>::ok(
                after - before, "derived: post_init used - startup used");
        } else {
            profile.kaibench_footprint_bytes = ProbeValue<std::uint64_t>::failed(
                ProbeStatus::Failed,
                0U,
                "derived",
                "post_init used memory is below the startup observation");
        }
    } else {
        profile.kaibench_footprint_bytes = ProbeValue<std::uint64_t>::failed(
            ProbeStatus::Unavailable,
            0U,
            "derived",
            "Startup and post-init used memory were not both measured");
    }
}

HostAllocationCapability allocation_not_tested() {
    HostAllocationCapability cap{};
    cap.tested = false;
    cap.status = AllocationCapabilityStatus::NotTested;
    cap.stop_reason = "not_tested";
    cap.detail = "Read-only scan did not allocate.";
    return cap;
}

namespace {

AllocationBlock default_allocate(std::uint64_t bytes, std::uint64_t alignment) {
    AllocationBlock block{};
    if (bytes == 0ULL || alignment == 0ULL || (bytes % alignment) != 0ULL ||
        bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        block.raw_result = static_cast<std::uint32_t>(EINVAL);
        return block;
    }
    void* ptr = std::aligned_alloc(static_cast<std::size_t>(alignment), static_cast<std::size_t>(bytes));
    if (ptr == nullptr) {
        block.raw_result = static_cast<std::uint32_t>(errno);
        return block;
    }
    block.ok = true;
    block.ptr = ptr;
    return block;
}

void default_release(void* ptr, std::uint64_t) {
    std::free(ptr);
}

}  // namespace

HostAllocationCapability run_bounded_allocation_probe(const AllocationProbeConfig& config) {
    HostAllocationCapability cap{};
    cap.tested = true;
    cap.requested_bytes = config.cap_bytes;
    cap.alignment_bytes = config.alignment_bytes;
    if (!is_allowed_allocation_alignment(config.alignment_bytes)) {
        return failed_probe(config.cap_bytes,
                            config.alignment_bytes,
                            static_cast<std::uint32_t>(EINVAL),
                            "invalid_alignment",
                            "Alignment must be 4 KiB, 64 KiB, or 2 MiB.");
    }
    if (config.cap_bytes == 0ULL || config.cap_bytes > kHostAllocationProbeMaxBytes) {
        return failed_probe(config.cap_bytes, config.alignment_bytes,
                            static_cast<std::uint32_t>(EINVAL), "invalid_cap",
                            "Allocation ceiling must be within the software cap.");
    }

    auto steps = config.steps.empty() ? default_allocation_steps() : config.steps;
    std::sort(steps.begin(), steps.end());
    const auto allocate = config.allocate ? config.allocate : default_allocate;
    const auto release = config.release ? config.release : default_release;
    for (const std::uint64_t step : steps) {
        if (step == 0ULL || step > config.cap_bytes || step % config.alignment_bytes != 0ULL) {
            continue;
        }
        if (config.cancelled && config.cancelled()) {
            cap.status = AllocationCapabilityStatus::Cancelled;
            cap.stop_reason = "cancelled";
            cap.detail = "Cancelled before the next allocation.";
            return cap;
        }

        const AllocationBudget budget = config.observe_budget ? config.observe_budget() : AllocationBudget{};
        if (!budget.allocator_free_bytes.has_value()) {
            cap.status = AllocationCapabilityStatus::Unavailable;
            cap.stop_reason = "preflight_unknown_budget";
            cap.detail = "Live allocator free space is unknown.";
            cap.preflight_ceiling_bytes.reset();
            cap.safety_reserve_bytes.reset();
            cap.alignment_pool_safety_reserve_bytes.reset();
            return cap;
        }
        const std::uint64_t free_bytes = *budget.allocator_free_bytes;
        const std::uint64_t reserve = std::max(free_bytes / 5U, kHostAllocationSafetyFloorBytes);
        cap.safety_reserve_bytes = reserve;
        const auto after_reserve = [](std::uint64_t available, std::uint64_t reserved) {
            return available > reserved ? available - reserved : std::uint64_t{0};
        };
        // Allow for aligned_alloc padding and an allocator metadata slice.
        const std::uint64_t overhead = config.alignment_bytes + kHostAllocationDefaultAlignment;
        std::uint64_t headroom = after_reserve(free_bytes, reserve);
        if (budget.alignment_pool_free_bytes.has_value()) {
            cap.alignment_pool_safety_reserve_bytes = kHostAllocationPoolReserveBytes;
            headroom = std::min(headroom, after_reserve(*budget.alignment_pool_free_bytes,
                                                                 kHostAllocationPoolReserveBytes));
        }
        cap.preflight_ceiling_bytes = std::min(config.cap_bytes, after_reserve(headroom, overhead));
        if (step > *cap.preflight_ceiling_bytes) {
            cap.status = cap.largest_verified_bytes ? AllocationCapabilityStatus::Ok
                                                    : AllocationCapabilityStatus::Unavailable;
            cap.stop_reason = cap.largest_verified_bytes ? "preflight_ceiling" : "preflight_empty";
            cap.detail = "The next ladder step exceeds the live preflight ceiling.";
            return cap;
        }

        cap.last_attempted_bytes = step;
        const AllocationBlock block = allocate(step, config.alignment_bytes);
        if (!block.ok || block.ptr == nullptr) {
            cap.status = AllocationCapabilityStatus::Failed;
            cap.raw_result = block.raw_result;
            cap.stop_reason = "allocation_failed";
            cap.detail = "aligned_alloc failed at the last attempted size.";
            return cap;
        }
        cap.largest_reserved_bytes = step;
        const PageCheck checked = config.verify ? config.verify(block.ptr, step)
                                                : touch_pages(block.ptr, step, config.cancelled);
        release(block.ptr, step);
        if (checked != PageCheck::Ok) {
            const bool cancelled = checked == PageCheck::Cancelled;
            cap.status = cancelled ? AllocationCapabilityStatus::Cancelled
                                   : AllocationCapabilityStatus::IntegrityFailed;
            cap.stop_reason = cancelled ? "cancelled" : "integrity_failed";
            cap.detail = cancelled ? "Cancelled during page verification. The block was released."
                                   : "Page-touch readback did not match. The block was released.";
            return cap;
        }
        cap.largest_verified_bytes = step;
    }
    if (!cap.largest_verified_bytes) {
        cap.status = AllocationCapabilityStatus::Unavailable;
        cap.stop_reason = "preflight_empty";
        cap.detail = "No ladder step fits the configured ceiling and alignment.";
        return cap;
    }
    cap.status = AllocationCapabilityStatus::Ok;
    cap.stop_reason = "completed";
    cap.detail = "All configured ladder steps were allocated, page-checked, and released.";
    return cap;
}

}  // namespace kaibench::platform
