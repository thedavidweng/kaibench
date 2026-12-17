#include "test_runner.hpp"

#include "bench/runner.hpp"
#include "platform/host_profile.hpp"
#include "report/comparison.hpp"
#include "report/json_v1.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace kaibench::bench;
using namespace kaibench::platform;
using namespace kaibench::report;

SystemProbeSnapshot make_snap(std::uint64_t program_id, std::uint64_t total_mem) {
    SystemProbeSnapshot snap{};
    snap.program_id = ProbeValue<std::uint64_t>::ok(program_id, "svcGetInfo");
    snap.is_application = ProbeValue<bool>::ok(true, "svcGetInfo");
    snap.hos_version_raw = (20U << 16U);
    snap.hos_is_kaihen = true;
    snap.total_memory_bytes = ProbeValue<std::uint64_t>::ok(total_mem, "svcGetInfo");
    snap.used_memory_bytes = ProbeValue<std::uint64_t>::ok(64ULL * 1024ULL * 1024ULL, "svcGetInfo");
    snap.allowed_core_mask = ProbeValue<std::uint64_t>::ok(0x3FULL, "svcGetInfo");
    snap.observed_processor_id = ProbeValue<std::uint32_t>::ok(1U, "svcGetCurrentProcessorNumber");
    snap.tick_freq_hz = ProbeValue<std::uint64_t>::ok(31250000ULL, "armGetSystemTickFreq");
    snap.operation_mode = ProbeValue<OperationMode>::ok(OperationMode::Handheld, "appletGetOperationMode");
    snap.performance_mode = ProbeValue<PerformanceMode>::ok(PerformanceMode::Normal, "apmGetPerformanceMode");
    snap.vulkan_available = false;
    snap.launch_context = classify_launch_context(snap);
    return snap;
}

PlatformHooks base_hooks() {
    PlatformHooks hooks = default_platform_hooks();
    hooks.now_ns = []() { return 1000ULL; };
    hooks.console_generation = "ns2";
    hooks.address_space_walk.space_limit = 8ULL * 1024ULL * 1024ULL;
    return hooks;
}

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

MemoryQueryFn spans_covering(std::uint64_t limit, const std::vector<MemoryQuerySpan>& pieces) {
    return [limit, pieces](std::uint64_t address) {
        MemoryQuerySpan span{};
        span.ok = true;
        if (address >= limit) {
            span.size = 0ULL;
            return span;
        }
        for (const MemoryQuerySpan& piece : pieces) {
            if (address >= piece.address && address < piece.address + piece.size) {
                span = piece;
                span.ok = true;
                span.address = address;
                span.size = (piece.address + piece.size) - address;
                return span;
            }
        }
        span.size = 0ULL;
        return span;
    };
}

BenchmarkReport run_scan(const SystemProbeSnapshot& snap, PlatformHooks hooks, RunConfig cfg) {
    BenchmarkRunner runner;
    cfg.persist_to_disk = false;
    KB_EXPECT_TRUE(runner.start(cfg, snap, std::move(hooks)));
    runner.wait();
    return runner.latest_report();
}

HostObservation titled_observation(std::uint64_t program_id,
                                  std::string title,
                                  std::uint64_t physical,
                                  std::uint32_t threads) {
    HostObservation obs{};
    obs.program_id = format_program_id_hex(program_id);
    obs.title_name = std::move(title);
    obs.title_identity_status = "ok";
    obs.snapshot = unavailable_host_snapshot("fixture");
    obs.snapshot.physical_memory_bytes = ProbeValue<std::uint64_t>::ok(physical, "fixture");
    obs.snapshot.available_thread_count = ProbeValue<std::uint32_t>::ok(threads, "fixture");
    return obs;
}

MemoryQueryFn two_span_query() {
    return [](std::uint64_t address) {
        MemoryQuerySpan span{};
        span.ok = true;
        constexpr std::uint64_t kSpan = 4ULL * 1024ULL * 1024ULL;
        if (address >= 2ULL * kSpan) {
            span.size = 0ULL;
            return span;
        }
        span.address = address;
        span.size = kSpan;
        span.type = address == 0ULL ? 1U : 0U;
        return span;
    };
}

const SubtestComparison& find_item(const ReportComparison& cmp, const char* test_id) {
    for (const auto& item : cmp.items) {
        if (item.test_id == test_id) {
            return item;
        }
    }
    throw std::runtime_error(std::string("missing comparison item ") + test_id);
}

KB_TEST(address_space_walk_keeps_virtual_capacity_separate_from_mapping) {
    AddressSpaceWalkConfig cfg{};
    cfg.alignment_bytes = 2ULL * 1024ULL * 1024ULL;
    cfg.margin_bytes = 0ULL;
    cfg.space_limit = 8ULL * 1024ULL * 1024ULL;
    const HostAddressSpace space = walk_address_space(two_span_query(), cfg);
    KB_EXPECT_EQ(space.status, ProbeStatus::Ok);
    KB_EXPECT_EQ(*space.mapped_bytes, 4ULL * 1024ULL * 1024ULL);
    KB_EXPECT_EQ(*space.largest_contiguous_unmapped_bytes, 4ULL * 1024ULL * 1024ULL);
    KB_EXPECT_EQ(*space.aligned_free_span_bytes, 4ULL * 1024ULL * 1024ULL);

    cfg.margin_bytes = 1ULL * 1024ULL * 1024ULL;
    cfg.space_limit = 4ULL * 1024ULL * 1024ULL;
    const HostAddressSpace margined = walk_address_space(
        [](std::uint64_t address) {
            MemoryQuerySpan span{};
            span.ok = true;
            if (address != 0ULL) {
                span.size = 0ULL;
                return span;
            }
            span.address = 0ULL;
            span.size = 4ULL * 1024ULL * 1024ULL;
            span.type = 0U;
            return span;
        },
        cfg);
    KB_EXPECT_EQ(margined.status, ProbeStatus::Ok);
    KB_EXPECT_TRUE(margined.probe_complete);
    KB_EXPECT_EQ(*margined.aligned_free_span_bytes, 0ULL);

    AddressSpaceWalkConfig both_ends{};
    both_ends.alignment_bytes = 2ULL * kMiB;
    both_ends.margin_bytes = 1ULL * kMiB;
    both_ends.space_limit = 8ULL * kMiB;
    const HostAddressSpace positive = walk_address_space(
        [](std::uint64_t address) {
            MemoryQuerySpan span{};
            span.ok = true;
            if (address != 0ULL) {
                span.size = 0ULL;
                return span;
            }
            span.address = 0ULL;
            span.size = 8ULL * kMiB;
            span.type = 0U;
            return span;
        },
        both_ends);
    KB_EXPECT_EQ(positive.status, ProbeStatus::Ok);
    KB_EXPECT_EQ(*positive.aligned_free_span_bytes, 4ULL * kMiB);

    const HostAddressSpace gap = walk_address_space([](std::uint64_t address) {
        MemoryQuerySpan span{};
        span.ok = true;
        span.size = 4096ULL;
        span.type = 1U;
        span.address = address == 0ULL ? 0ULL : 8192ULL;
        return span;
    });
    KB_EXPECT_EQ(gap.status, ProbeStatus::Failed);
    KB_EXPECT_TRUE(gap.mapped_bytes.has_value());

    const HostAddressSpace first_fail = walk_address_space([](std::uint64_t) {
        MemoryQuerySpan span{};
        span.ok = false;
        span.raw_result = 7U;
        return span;
    });
    KB_EXPECT_EQ(first_fail.status, ProbeStatus::Failed);
    KB_EXPECT_EQ(first_fail.raw_result, 7U);
    KB_EXPECT_FALSE(first_fail.total_bytes.has_value());

    const HostAddressSpace empty = walk_address_space([](std::uint64_t) {
        MemoryQuerySpan span{};
        span.ok = true;
        span.size = 0ULL;
        return span;
    });
    KB_EXPECT_EQ(empty.status, ProbeStatus::Failed);
    KB_EXPECT_FALSE(empty.probe_complete);
    KB_EXPECT_FALSE(empty.total_bytes.has_value());

    AddressSpaceWalkConfig capped{};
    capped.max_spans = 1U;
    const HostAddressSpace truncated = walk_address_space(
        [](std::uint64_t address) {
            MemoryQuerySpan span{};
            span.ok = true;
            span.address = address;
            span.size = 4096ULL;
            span.type = 0U;
            return span;
        },
        capped);
    KB_EXPECT_EQ(truncated.status, ProbeStatus::Failed);
    KB_EXPECT_FALSE(truncated.probe_complete);
    KB_EXPECT_EQ(*truncated.unmapped_bytes, 4096ULL);

    AddressSpaceWalkConfig overlap_cfg{};
    overlap_cfg.space_limit = 140ULL;
    const HostAddressSpace overlap = walk_address_space([](std::uint64_t address) {
        MemoryQuerySpan span{};
        span.ok = true;
        span.type = 1U;
        if (address == 0ULL) {
            span.address = 0ULL;
            span.size = 100ULL;
            return span;
        }
        if (address == 100ULL) {
            span.address = 40ULL;
            span.size = 100ULL;
            return span;
        }
        span.size = 0ULL;
        return span;
    },
                                                         overlap_cfg);
    KB_EXPECT_EQ(overlap.status, ProbeStatus::Ok);
    KB_EXPECT_TRUE(overlap.probe_complete);
    KB_EXPECT_EQ(*overlap.mapped_bytes, 140ULL);

    AddressSpaceWalkConfig zero_before_limit{};
    zero_before_limit.space_limit = 1000ULL;
    const HostAddressSpace zero_cut = walk_address_space(
        [](std::uint64_t address) {
            MemoryQuerySpan span{};
            span.ok = true;
            span.type = 1U;
            if (address == 0ULL) {
                span.address = 0ULL;
                span.size = 100ULL;
                return span;
            }
            span.size = 0ULL;
            return span;
        },
        zero_before_limit);
    KB_EXPECT_EQ(zero_cut.status, ProbeStatus::Failed);
    KB_EXPECT_FALSE(zero_cut.probe_complete);
    KB_EXPECT_EQ(*zero_cut.mapped_bytes, 100ULL);

    const HostAddressSpace missing = walk_address_space(MemoryQueryFn{});
    KB_EXPECT_EQ(missing.status, ProbeStatus::Unavailable);
    KB_EXPECT_FALSE(missing.probe_complete);
    KB_EXPECT_FALSE(missing.total_bytes.has_value());
}

KB_TEST(region_walk_clips_merges_aligns_and_keeps_failed_scans_incomplete) {
    AddressSpaceWalkConfig outside_cfg{};
    outside_cfg.alignment_bytes = 2ULL * kMiB;
    outside_cfg.space_limit = 16ULL * kMiB;
    outside_cfg.stack.present = true;
    outside_cfg.stack.status = ProbeStatus::Ok;
    outside_cfg.stack.base = 8ULL * kMiB;
    outside_cfg.stack.size = 4ULL * kMiB;
    // A mapped span separates the 8 MiB hole from the 2 MiB hole inside the
    // stack region, so the process maximum stays outside the region.
    MemoryQuerySpan outside{};
    outside.address = 0ULL;
    outside.size = 8ULL * kMiB;
    outside.type = 0U;
    MemoryQuerySpan mapped_in{};
    mapped_in.address = 8ULL * kMiB;
    mapped_in.size = 2ULL * kMiB;
    mapped_in.type = 1U;
    MemoryQuerySpan free_in{};
    free_in.address = 10ULL * kMiB;
    free_in.size = 2ULL * kMiB;
    free_in.type = 0U;
    MemoryQuerySpan tail{};
    tail.address = 12ULL * kMiB;
    tail.size = 4ULL * kMiB;
    tail.type = 1U;
    const AddressSpaceMeasurement outside_region = measure_address_space(
        spans_covering(16ULL * kMiB, {outside, mapped_in, free_in, tail}), outside_cfg);
    KB_EXPECT_EQ(outside_region.process.status, ProbeStatus::Ok);
    KB_EXPECT_EQ(*outside_region.process.largest_contiguous_unmapped_bytes, 8ULL * kMiB);
    KB_EXPECT_EQ(outside_region.stack.status, ProbeStatus::Ok);
    KB_EXPECT_TRUE(outside_region.stack.probe_complete);
    KB_EXPECT_EQ(*outside_region.stack.base, 8ULL * kMiB);
    KB_EXPECT_EQ(*outside_region.stack.size, 4ULL * kMiB);
    KB_EXPECT_EQ(*outside_region.stack.largest_contiguous_unmapped_bytes, 2ULL * kMiB);
    KB_EXPECT_EQ(*outside_region.stack.mapped_bytes, 2ULL * kMiB);
    KB_EXPECT_EQ(*outside_region.stack.unmapped_bytes, 2ULL * kMiB);

    AddressSpaceWalkConfig partial_cfg{};
    partial_cfg.alignment_bytes = 4096ULL;
    partial_cfg.space_limit = 8ULL * kMiB;
    partial_cfg.alias.present = true;
    partial_cfg.alias.status = ProbeStatus::Ok;
    partial_cfg.alias.base = 3ULL * kMiB;
    partial_cfg.alias.size = 3ULL * kMiB;
    MemoryQuerySpan before{};
    before.address = 0ULL;
    before.size = 2ULL * kMiB;
    before.type = 1U;
    MemoryQuerySpan middle{};
    middle.address = 2ULL * kMiB;
    middle.size = 3ULL * kMiB;
    middle.type = 0U;
    MemoryQuerySpan after{};
    after.address = 5ULL * kMiB;
    after.size = 3ULL * kMiB;
    after.type = 1U;
    const AddressSpaceMeasurement partial =
        measure_address_space(spans_covering(8ULL * kMiB, {before, middle, after}), partial_cfg);
    KB_EXPECT_EQ(partial.alias.status, ProbeStatus::Ok);
    KB_EXPECT_EQ(*partial.alias.unmapped_bytes, 2ULL * kMiB);
    KB_EXPECT_EQ(*partial.alias.largest_contiguous_unmapped_bytes, 2ULL * kMiB);

    AddressSpaceWalkConfig adjacent_cfg{};
    adjacent_cfg.alignment_bytes = 4096ULL;
    adjacent_cfg.space_limit = 4ULL * kMiB;
    adjacent_cfg.heap.present = true;
    adjacent_cfg.heap.status = ProbeStatus::Ok;
    adjacent_cfg.heap.base = 0ULL;
    adjacent_cfg.heap.size = 4ULL * kMiB;
    MemoryQuerySpan left{};
    left.address = 0ULL;
    left.size = 2ULL * kMiB;
    left.type = 0U;
    MemoryQuerySpan right{};
    right.address = 2ULL * kMiB;
    right.size = 2ULL * kMiB;
    right.type = 0U;
    const AddressSpaceMeasurement adjacent =
        measure_address_space(spans_covering(4ULL * kMiB, {left, right}), adjacent_cfg);
    KB_EXPECT_EQ(*adjacent.heap.largest_contiguous_unmapped_bytes, 4ULL * kMiB);
    KB_EXPECT_EQ(*adjacent.heap.unmapped_span_count, 1U);
    KB_EXPECT_EQ(*adjacent.process.unmapped_span_count, 1U);

    AddressSpaceWalkConfig aligned_cfg{};
    aligned_cfg.alignment_bytes = 2ULL * kMiB;
    aligned_cfg.space_limit = 9ULL * kMiB;
    aligned_cfg.aslr.present = true;
    aligned_cfg.aslr.status = ProbeStatus::Ok;
    aligned_cfg.aslr.base = 1ULL * kMiB;
    aligned_cfg.aslr.size = 8ULL * kMiB;
    MemoryQuerySpan whole{};
    whole.address = 0ULL;
    whole.size = 9ULL * kMiB;
    whole.type = 0U;
    const AddressSpaceMeasurement aligned =
        measure_address_space(spans_covering(9ULL * kMiB, {whole}), aligned_cfg);
    KB_EXPECT_EQ(*aligned.aslr.aligned_free_span_bytes, 6ULL * kMiB);
    KB_EXPECT_EQ(*aligned.process.aligned_free_span_bytes, 8ULL * kMiB);

    AddressSpaceWalkConfig overlap_cfg{};
    overlap_cfg.alignment_bytes = 4096ULL;
    overlap_cfg.space_limit = 12ULL * kMiB;
    overlap_cfg.stack.present = true;
    overlap_cfg.stack.status = ProbeStatus::Ok;
    overlap_cfg.stack.base = 0ULL;
    overlap_cfg.stack.size = 8ULL * kMiB;
    overlap_cfg.alias.present = true;
    overlap_cfg.alias.status = ProbeStatus::Ok;
    overlap_cfg.alias.base = 4ULL * kMiB;
    overlap_cfg.alias.size = 8ULL * kMiB;
    MemoryQuerySpan all{};
    all.address = 0ULL;
    all.size = 12ULL * kMiB;
    all.type = 0U;
    const AddressSpaceMeasurement overlap =
        measure_address_space(spans_covering(12ULL * kMiB, {all}), overlap_cfg);
    KB_EXPECT_EQ(*overlap.process.unmapped_bytes, 12ULL * kMiB);
    KB_EXPECT_EQ(*overlap.stack.unmapped_bytes, 8ULL * kMiB);
    KB_EXPECT_EQ(*overlap.alias.unmapped_bytes, 8ULL * kMiB);
    KB_EXPECT_TRUE(*overlap.stack.unmapped_bytes + *overlap.alias.unmapped_bytes !=
                   *overlap.process.unmapped_bytes);

    AddressSpaceWalkConfig denied_cfg{};
    denied_cfg.stack.present = true;
    denied_cfg.stack.status = ProbeStatus::Ok;
    denied_cfg.stack.size = 0ULL;
    denied_cfg.alias.present = true;
    denied_cfg.alias.status = ProbeStatus::Ok;
    denied_cfg.alias.base = 0ULL;
    denied_cfg.alias.size = 4ULL * kMiB;
    const AddressSpaceMeasurement denied = measure_address_space(
        [](std::uint64_t) {
            MemoryQuerySpan span{};
            span.ok = false;
            span.raw_result = 7U;
            return span;
        },
        denied_cfg);
    KB_EXPECT_EQ(denied.process.status, ProbeStatus::Failed);
    KB_EXPECT_FALSE(denied.process.probe_complete);
    KB_EXPECT_FALSE(denied.process.total_bytes.has_value());
    KB_EXPECT_EQ(denied.stack.status, ProbeStatus::Ok);
    KB_EXPECT_TRUE(denied.stack.probe_complete);
    KB_EXPECT_EQ(*denied.stack.unmapped_span_count, 0U);
    KB_EXPECT_EQ(denied.alias.status, ProbeStatus::Failed);
    KB_EXPECT_FALSE(denied.alias.probe_complete);
    KB_EXPECT_EQ(denied.alias.raw_result, 7U);
    KB_EXPECT_EQ(*denied.alias.size, 4ULL * kMiB);
    KB_EXPECT_FALSE(denied.alias.mapped_bytes.has_value());

    const AddressSpaceMeasurement no_query = measure_address_space(MemoryQueryFn{}, denied_cfg);
    KB_EXPECT_EQ(no_query.process.status, ProbeStatus::Unavailable);
    KB_EXPECT_EQ(no_query.stack.status, ProbeStatus::Ok);
    KB_EXPECT_TRUE(no_query.stack.probe_complete);
    KB_EXPECT_EQ(no_query.alias.status, ProbeStatus::Unavailable);
    KB_EXPECT_FALSE(no_query.alias.probe_complete);
    KB_EXPECT_EQ(*no_query.alias.size, 4ULL * kMiB);

    AddressSpaceWalkConfig overflow_cfg{};
    overflow_cfg.space_limit = 0ULL;
    const HostAddressSpace overflow = walk_address_space(
        [](std::uint64_t address) {
            MemoryQuerySpan span{};
            span.ok = true;
            span.type = 1U;
            if (address == 0ULL) {
                span.address = 0ULL;
                span.size = std::numeric_limits<std::uint64_t>::max() - 5ULL;
                return span;
            }
            span.address = address;
            span.size = 100ULL;
            return span;
        },
        overflow_cfg);
    KB_EXPECT_EQ(overflow.status, ProbeStatus::Failed);
    KB_EXPECT_FALSE(overflow.probe_complete);
    KB_EXPECT_EQ(*overflow.mapped_bytes, std::numeric_limits<std::uint64_t>::max() - 5ULL);

    AddressSpaceWalkConfig short_cfg{};
    short_cfg.max_spans = 1U;
    short_cfg.space_limit = 1ULL * kMiB;
    const HostAddressSpace short_walk = walk_address_space(
        [](std::uint64_t address) {
            MemoryQuerySpan span{};
            span.ok = true;
            span.address = address;
            span.size = 4096ULL;
            span.type = 0U;
            return span;
        },
        short_cfg);
    KB_EXPECT_EQ(short_walk.status, ProbeStatus::Failed);
    KB_EXPECT_FALSE(short_walk.probe_complete);
    KB_EXPECT_EQ(*short_walk.unmapped_bytes, 4096ULL);

    AddressSpaceWalkConfig failed_bounds{};
    failed_bounds.space_limit = 4096ULL;
    failed_bounds.stack.present = true;
    failed_bounds.stack.status = ProbeStatus::Failed;
    failed_bounds.stack.raw_result = 9U;
    const AddressSpaceMeasurement failed_region = measure_address_space(
        [](std::uint64_t address) {
            MemoryQuerySpan span{};
            span.ok = true;
            span.address = address;
            span.size = 4096ULL;
            span.type = 0U;
            return span;
        },
        failed_bounds);
    KB_EXPECT_EQ(failed_region.process.status, ProbeStatus::Ok);
    KB_EXPECT_EQ(failed_region.stack.status, ProbeStatus::Failed);
    KB_EXPECT_EQ(failed_region.stack.raw_result, 9U);
    KB_EXPECT_FALSE(failed_region.stack.probe_complete);
    KB_EXPECT_FALSE(failed_region.stack.base.has_value());
    KB_EXPECT_FALSE(failed_region.stack.largest_contiguous_unmapped_bytes.has_value());
}

KB_TEST(allocation_is_opt_in_and_capped_at_the_implementation) {
    const auto idle = allocation_not_tested();
    KB_EXPECT_FALSE(idle.tested);
    KB_EXPECT_EQ(idle.status, AllocationCapabilityStatus::NotTested);
    KB_EXPECT_FALSE(idle.requested_bytes.has_value());

    AllocationProbeConfig config{};
    config.cap_bytes = kHostAllocationProbeMaxBytes + 1U;
    config.alignment_bytes = 4096U;
    config.steps = {4096U};
    config.observe_budget = [] { return AllocationBudget{4ULL << 30U}; };
    const auto too_big = run_bounded_allocation_probe(config);
    KB_EXPECT_TRUE(too_big.tested);
    KB_EXPECT_EQ(too_big.status, AllocationCapabilityStatus::Failed);
    KB_EXPECT_EQ(too_big.raw_result, static_cast<std::uint32_t>(EINVAL));
    KB_EXPECT_FALSE(too_big.last_attempted_bytes.has_value());

    config.cap_bytes = 4096U;
    const auto allocated = run_bounded_allocation_probe(config);
    KB_EXPECT_EQ(allocated.status, AllocationCapabilityStatus::Ok);
    KB_EXPECT_EQ(*allocated.largest_verified_bytes, 4096ULL);
    KB_EXPECT_EQ(*allocated.largest_reserved_bytes, 4096ULL);
    KB_EXPECT_FALSE(allocated.mapped_bytes.has_value());
}

KB_TEST(read_only_host_profile_scan_completes_without_allocating) {
    bool allocation_called = false;
    PlatformHooks hooks = base_hooks();
    hooks.allocation_allocate = [&](std::uint64_t, std::uint64_t) {
        allocation_called = true;
        return AllocationBlock{};
    };
    hooks.memory_query = two_span_query();
    RunConfig cfg{};
    cfg.suite = "host_profile";
    cfg.run_id_override = "kb-host-profile-readonly";
    const BenchmarkReport report = run_scan(make_snap(0x0400000000010000ULL, 4ULL << 30U), std::move(hooks), cfg);
    KB_EXPECT_EQ(report.status, RunStatus::Completed);
    KB_EXPECT_TRUE(report.results.empty());
    KB_EXPECT_TRUE(report.errors.empty());
    KB_EXPECT_FALSE(allocation_called);
    KB_EXPECT_TRUE(report.host_profile.has_value());
    KB_EXPECT_EQ(report.host_profile->console_generation, std::string("ns2"));
    KB_EXPECT_FALSE(report.host_profile->is_real_hardware);
    KB_EXPECT_TRUE(report.host_profile->allocation_capability.has_value());
    KB_EXPECT_EQ(report.host_profile->allocation_capability->status, AllocationCapabilityStatus::NotTested);
    KB_EXPECT_EQ(report.host_profile->post_init.address_space.status, ProbeStatus::Ok);
    KB_EXPECT_EQ(report.build_info.workload_catalog_version, std::string("host-profile-v2"));
    KB_EXPECT_EQ(report.host_profile->profile_version, std::string("2"));
    KB_EXPECT_TRUE(report.host_profile->post_init.address_space.probe_complete);

    std::string err;
    KB_EXPECT_TRUE(validate_report_semantics(report, err));
    const std::string json = serialize_report_json_v1(report);
    KB_EXPECT_TRUE(json.find("spans_visited") == std::string::npos);
    KB_EXPECT_TRUE(json.find("\"host_profile\"") != std::string::npos);
    BenchmarkReport round{};
    KB_EXPECT_TRUE(deserialize_report_json_v1(json, round, err));
    KB_EXPECT_TRUE(round.host_profile.has_value());
    KB_EXPECT_EQ(round.host_profile->program_id.value_or(""), std::string("0x0400000000010000"));
    KB_EXPECT_EQ(round.host_profile->profile_version, std::string("2"));
    KB_EXPECT_EQ(round.host_profile->graphics.egl_gles_status, "unsupported");
    KB_EXPECT_EQ(round.host_profile->graphics.jit_status, "not_tested");
    KB_EXPECT_EQ(round.host_profile->graphics.video_decoder_status, "not_tested");
    KB_EXPECT_EQ(round.host_profile->post_init.address_space.status, ProbeStatus::Ok);
    KB_EXPECT_TRUE(round.host_profile->post_init.address_space.probe_complete);
    KB_EXPECT_EQ(*round.host_profile->post_init.address_space.largest_contiguous_unmapped_bytes,
                 4ULL * kMiB);
    KB_EXPECT_EQ(round.status, RunStatus::Completed);
    KB_EXPECT_TRUE(validate_report_semantics(round, err));
}

KB_TEST(legacy_host_profile_with_application_evaluation_still_parses) {
    PlatformHooks hooks = base_hooks();
    hooks.memory_query = two_span_query();
    RunConfig cfg{};
    cfg.suite = "host_profile";
    cfg.run_id_override = "kb-host-profile-legacy";
    const BenchmarkReport report = run_scan(make_snap(0x0400000000010000ULL, 4ULL << 30U), std::move(hooks), cfg);
    std::string json = serialize_report_json_v1(report);
    const auto marker = json.find("\"allocation_capability\":");
    KB_EXPECT_TRUE(marker != std::string::npos);
    json.insert(marker,
                "\"chromium_nx\":{\"profile_version\":\"1\",\"overall_compatibility\":\"not_claimed\"},");
    BenchmarkReport round{};
    std::string err;
    if (!deserialize_report_json_v1(json, round, err)) {
        throw std::runtime_error(err.empty() ? "legacy host profile did not parse" : err);
    }
    KB_EXPECT_TRUE(round.host_profile.has_value());
    KB_EXPECT_EQ(round.host_profile->program_id.value_or(""), std::string("0x0400000000010000"));
    KB_EXPECT_TRUE(serialize_report_json_v1(round).find("\"chromium_nx\"") == std::string::npos);
}

KB_TEST(opt_in_allocation_failure_stays_on_the_capability_record) {
    PlatformHooks hooks = base_hooks();
    hooks.refresh_probes = [] {
        SystemProbeSnapshot live{};
        live.allocator_free_bytes = ProbeValue<std::uint64_t>::ok(200ULL * kMiB, "test");
        return live;
    };
    hooks.allocation_steps = {4096ULL};
    hooks.allocation_allocate = [](std::uint64_t, std::uint64_t) {
        AllocationBlock block{};
        block.raw_result = 5U;
        return block;
    };
    RunConfig cfg{};
    cfg.suite = "host_profile";
    cfg.run_id_override = "kb-host-profile-map";
    cfg.host_allocation_bytes = 4096ULL;
    cfg.host_allocation_alignment = 4096ULL;
    const BenchmarkReport report = run_scan(make_snap(0x0400000000010000ULL, 4ULL << 30U), std::move(hooks), cfg);
    KB_EXPECT_EQ(report.status, RunStatus::Completed);
    KB_EXPECT_TRUE(report.errors.empty());
    KB_EXPECT_EQ(report.host_profile->allocation_capability->status, AllocationCapabilityStatus::Failed);
    KB_EXPECT_TRUE(report.host_profile->allocation_capability->tested);
    KB_EXPECT_FALSE(report.host_profile->allocation_capability->largest_verified_bytes.has_value());
    KB_EXPECT_EQ(report.host_profile->allocation_capability->stop_reason, std::string("allocation_failed"));
    BenchmarkReport decoded{};
    std::string error;
    KB_EXPECT_TRUE(deserialize_report_json_v1(serialize_report_json_v1(report), decoded, error));
    const auto& cap = *decoded.host_profile->allocation_capability;
    KB_EXPECT_EQ(cap.last_attempted_bytes, std::make_optional<std::uint64_t>(4096U));
    KB_EXPECT_EQ(cap.preflight_ceiling_bytes, std::make_optional<std::uint64_t>(4096U));
    KB_EXPECT_FALSE(cap.largest_reserved_bytes.has_value());
    KB_EXPECT_FALSE(cap.mapped_bytes.has_value());
    KB_EXPECT_EQ(cap.raw_result, 5U);
}

KB_TEST(bounded_allocation_ladder_verifies_releases_and_stops) {
    int releases = 0;
    AllocationProbeConfig cfg{};
    cfg.cap_bytes = 64ULL * 1024ULL;
    cfg.alignment_bytes = 4096ULL;
    cfg.observe_budget = [] { return AllocationBudget{256ULL * kMiB}; };
    cfg.steps = {4096ULL, 8192ULL, 16384ULL};
    cfg.allocate = [](std::uint64_t bytes, std::uint64_t) {
        AllocationBlock block{};
        block.ptr = std::malloc(static_cast<std::size_t>(bytes));
        block.ok = block.ptr != nullptr;
        return block;
    };
    cfg.release = [&](void* ptr, std::uint64_t) {
        ++releases;
        std::free(ptr);
    };
    cfg.verify = [](void*, std::uint64_t) { return PageCheck::Ok; };
    const HostAllocationCapability ok = run_bounded_allocation_probe(cfg);
    KB_EXPECT_EQ(ok.status, AllocationCapabilityStatus::Ok);
    KB_EXPECT_EQ(*ok.largest_verified_bytes, 16384ULL);
    KB_EXPECT_EQ(releases, 3);
    KB_EXPECT_EQ(ok.stop_reason, std::string("completed"));

    releases = 0;
    int attempts = 0;
    cfg.allocate = [&](std::uint64_t bytes, std::uint64_t) {
        AllocationBlock block{};
        ++attempts;
        if (attempts >= 2) {
            block.raw_result = 12U;
            return block;
        }
        block.ptr = std::malloc(static_cast<std::size_t>(bytes));
        block.ok = block.ptr != nullptr;
        return block;
    };
    const HostAllocationCapability failed = run_bounded_allocation_probe(cfg);
    KB_EXPECT_EQ(failed.status, AllocationCapabilityStatus::Failed);
    KB_EXPECT_EQ(*failed.largest_verified_bytes, 4096ULL);
    KB_EXPECT_EQ(*failed.largest_reserved_bytes, 4096ULL);
    KB_EXPECT_EQ(*failed.last_attempted_bytes, 8192ULL);
    KB_EXPECT_EQ(*failed.preflight_ceiling_bytes, 64ULL * 1024ULL);
    KB_EXPECT_FALSE(failed.mapped_bytes.has_value());
    KB_EXPECT_EQ(releases, 1);
    KB_EXPECT_EQ(failed.stop_reason, std::string("allocation_failed"));

    releases = 0;
    attempts = 0;
    cfg.allocate = [&](std::uint64_t bytes, std::uint64_t) {
        AllocationBlock block{};
        block.ptr = std::malloc(static_cast<std::size_t>(bytes));
        block.ok = block.ptr != nullptr;
        return block;
    };
    cfg.cancelled = []() { return true; };
    const HostAllocationCapability cancelled = run_bounded_allocation_probe(cfg);
    KB_EXPECT_EQ(cancelled.status, AllocationCapabilityStatus::Cancelled);
    KB_EXPECT_FALSE(cancelled.largest_verified_bytes.has_value());
    KB_EXPECT_EQ(releases, 0);
    KB_EXPECT_EQ(cancelled.stop_reason, std::string("cancelled"));

    cfg.cancelled = []() { return false; };
    cfg.verify = [&](void*, std::uint64_t) { return PageCheck::IntegrityFailed; };
    const HostAllocationCapability integrity = run_bounded_allocation_probe(cfg);
    KB_EXPECT_EQ(integrity.status, AllocationCapabilityStatus::IntegrityFailed);
    KB_EXPECT_EQ(releases, 1);
    KB_EXPECT_FALSE(integrity.largest_verified_bytes.has_value());

    cfg.observe_budget = {};
    cfg.verify = [](void*, std::uint64_t) { return PageCheck::Ok; };
    const HostAllocationCapability unknown_budget = run_bounded_allocation_probe(cfg);
    KB_EXPECT_EQ(unknown_budget.status, AllocationCapabilityStatus::Unavailable);
    KB_EXPECT_EQ(unknown_budget.stop_reason, std::string("preflight_unknown_budget"));

    cfg.observe_budget = [] { return AllocationBudget{32ULL * kMiB}; };
    const HostAllocationCapability empty = run_bounded_allocation_probe(cfg);
    KB_EXPECT_EQ(empty.status, AllocationCapabilityStatus::Unavailable);
    KB_EXPECT_EQ(empty.stop_reason, std::string("preflight_empty"));
    KB_EXPECT_TRUE(empty.safety_reserve_bytes.has_value());
    KB_EXPECT_EQ(*empty.preflight_ceiling_bytes, 0ULL);
}

KB_TEST(resource_limit_queries_use_independent_hints_and_keep_results) {
    const auto handle = ProbeValue<std::uint64_t>::ok(1U, "svcGetInfo");
    for (const bool limit_hinted : {false, true}) {
        for (const bool current_hinted : {false, true}) {
            std::vector<bool> calls;
            const auto query = [&](bool current, std::uint64_t used_handle) {
                KB_EXPECT_EQ(used_handle, 1U);
                calls.push_back(current);
                return current ? std::pair{0xE401U, std::int64_t{0}}
                               : std::pair{0U, std::int64_t{256}};
            };
            const auto result = observe_host_kernel_limit(limit_hinted, current_hinted, handle, query);
            KB_EXPECT_EQ(calls, [&] {
                std::vector<bool> expected;
                if (limit_hinted) expected.push_back(false);
                if (current_hinted) expected.push_back(true);
                return expected;
            }());
            KB_EXPECT_EQ(result.limit.status, limit_hinted ? ProbeStatus::Ok : ProbeStatus::Unsupported);
            KB_EXPECT_EQ(result.current.status, current_hinted ? ProbeStatus::Failed : ProbeStatus::Unsupported);
            KB_EXPECT_EQ(result.current.raw_result, current_hinted ? 0xE401U : 0U);
            if (limit_hinted) KB_EXPECT_EQ(*result.limit.value, 256U);

            const auto unavailable = ProbeValue<std::uint64_t>::failed(
                ProbeStatus::Failed, 0xE201U, "svcGetInfo", "test");
            calls.clear();
            const auto without_handle = observe_host_kernel_limit(limit_hinted, current_hinted, unavailable, query);
            KB_EXPECT_TRUE(calls.empty());
            KB_EXPECT_EQ(without_handle.limit.raw_result, limit_hinted ? 0xE201U : 0U);
            KB_EXPECT_EQ(without_handle.current.raw_result, current_hinted ? 0xE201U : 0U);
        }
    }
}

KB_TEST(runner_uses_committed_allocator_free_space_and_rechecks_before_each_step) {
    for (const std::uint64_t uncommitted : {0ULL, 4096ULL}) {
        int observed = 0;
        std::vector<std::uint64_t> attempted;
        auto context = make_snap(0x0400000000010000ULL, 4ULL << 30U);
        context.remaining_memory_bytes = ProbeValue<std::uint64_t>::ok(uncommitted, "test");
        context.allocator_free_bytes = ProbeValue<std::uint64_t>::ok(1024ULL * kMiB, "test");
        context.heap_override_size_bytes = ProbeValue<std::uint64_t>::ok(4ULL << 30U, "test");
        auto hooks = base_hooks();
        hooks.refresh_probes = [&] {
            auto live = context;
            if (++observed == 2) {
                live.allocator_free_bytes = ProbeValue<std::uint64_t>::ok(384ULL * kMiB, "test");
            }
            return live;
        };
        int fake_block = 0;
        hooks.allocation_allocate = [&](std::uint64_t bytes, std::uint64_t) {
            attempted.push_back(bytes);
            return AllocationBlock{true, &fake_block, 0U};
        };
        hooks.allocation_release = [](void*, std::uint64_t) {};
        hooks.allocation_verify = [](void*, std::uint64_t) { return PageCheck::Ok; };
        hooks.allocation_steps = {256ULL * kMiB, 512ULL * kMiB};
        RunConfig config{};
        config.suite = "host_profile";
        config.host_allocation_bytes = 512ULL * kMiB;
        const auto report = run_scan(context, std::move(hooks), config);
        const auto& cap = *report.host_profile->allocation_capability;
        KB_EXPECT_EQ(observed, 2);
        KB_EXPECT_EQ(attempted.size(), 1U);
        KB_EXPECT_EQ(cap.status, AllocationCapabilityStatus::Ok);
        KB_EXPECT_EQ(cap.stop_reason, std::string("preflight_ceiling"));
        KB_EXPECT_EQ(*cap.last_attempted_bytes, 256ULL * kMiB);
        KB_EXPECT_EQ(*cap.largest_verified_bytes, 256ULL * kMiB);
        KB_EXPECT_TRUE(*cap.preflight_ceiling_bytes < 256ULL * kMiB);
    }
}

KB_TEST(default_allocation_probe_requests_two_mib_with_64_kib_alignment) {
    AllocationProbeConfig config{};
    config.cap_bytes = 2ULL * kMiB;
    config.observe_budget = [] { return AllocationBudget{256ULL * kMiB}; };
    int fake_block = 0;
    config.allocate = [&](std::uint64_t bytes, std::uint64_t alignment) {
        KB_EXPECT_EQ(bytes, 2ULL * kMiB);
        KB_EXPECT_EQ(alignment, 64ULL * 1024ULL);
        return AllocationBlock{true, &fake_block, 0U};
    };
    config.release = [](void*, std::uint64_t) {};
    config.verify = [](void*, std::uint64_t) { return PageCheck::Ok; };
    const auto cap = run_bounded_allocation_probe(config);
    KB_EXPECT_EQ(cap.status, AllocationCapabilityStatus::Ok);
    KB_EXPECT_EQ(cap.largest_verified_bytes, std::make_optional(config.cap_bytes));
}

KB_TEST(large_alignment_uses_the_allocator_pool_and_partial_verification_survives_cancel) {
    AllocationProbeConfig config{};
    config.alignment_bytes = kHostAllocationLargeAlignment;
    config.observe_budget = [] { return AllocationBudget{2ULL << 30U, 12ULL * kMiB}; };
    int fake_block = 0;
    int releases = 0;
    config.allocate = [&](std::uint64_t, std::uint64_t alignment) {
        KB_EXPECT_EQ(alignment, 2ULL * kMiB);
        return AllocationBlock{true, &fake_block, 0U};
    };
    config.release = [&](void*, std::uint64_t) { ++releases; };
    config.verify = [](void*, std::uint64_t) { return PageCheck::Ok; };
    auto cap = run_bounded_allocation_probe(config);
    KB_EXPECT_EQ(cap.stop_reason, std::string("preflight_ceiling"));
    KB_EXPECT_EQ(*cap.largest_verified_bytes, 4ULL * kMiB);
    KB_EXPECT_EQ(*cap.alignment_pool_safety_reserve_bytes, kHostAllocationPoolReserveBytes);
    KB_EXPECT_TRUE(*cap.preflight_ceiling_bytes < 8ULL * kMiB);

    releases = 0;
    config.verify = [&](void*, std::uint64_t) {
        return releases == 0 ? PageCheck::Ok : PageCheck::Cancelled;
    };
    cap = run_bounded_allocation_probe(config);
    KB_EXPECT_EQ(cap.status, AllocationCapabilityStatus::Cancelled);
    KB_EXPECT_EQ(*cap.largest_verified_bytes, 2ULL * kMiB);
    KB_EXPECT_EQ(*cap.largest_reserved_bytes, 4ULL * kMiB);
    KB_EXPECT_EQ(*cap.last_attempted_bytes, 4ULL * kMiB);
    KB_EXPECT_EQ(releases, 2);
}

KB_TEST(host_profile_cancel_persists_without_a_fake_workload) {
    {
        BenchmarkRunner runner;
        PlatformHooks hooks = base_hooks();
        hooks.now_ns = [&runner]() {
            runner.request_cancel();
            return 1000ULL;
        };
        RunConfig cfg{};
        cfg.suite = "host_profile";
        cfg.run_id_override = "kb-host-profile-cancel";
        cfg.persist_to_disk = false;
        KB_EXPECT_TRUE(runner.start(cfg, make_snap(0x0400000000010000ULL, 4ULL << 30U), std::move(hooks)));
        runner.wait();
        const BenchmarkReport report = runner.latest_report();
        KB_EXPECT_EQ(report.status, RunStatus::Cancelled);
        KB_EXPECT_TRUE(report.results.empty());
        KB_EXPECT_FALSE(report.errors.empty());
        KB_EXPECT_EQ(report.errors.front().code, std::string("CANCELLED"));
    }
    {
        BenchmarkRunner runner;
        int calls = 0;
        PlatformHooks hooks = base_hooks();
        hooks.now_ns = [&runner, &calls]() {
            ++calls;
            if (calls >= 2) {
                runner.request_cancel();
            }
            return static_cast<std::uint64_t>(calls) * 1000ULL;
        };
        RunConfig cfg{};
        cfg.suite = "host_profile";
        cfg.run_id_override = "kb-host-profile-cancel-late";
        cfg.persist_to_disk = false;
        KB_EXPECT_TRUE(runner.start(cfg, make_snap(0x0400000000010000ULL, 4ULL << 30U), std::move(hooks)));
        runner.wait();
        const BenchmarkReport report = runner.latest_report();
        KB_EXPECT_EQ(report.status, RunStatus::Cancelled);
        KB_EXPECT_TRUE(report.host_profile.has_value());
        KB_EXPECT_EQ(report.errors.front().code, std::string("CANCELLED"));
    }
}

KB_TEST(same_generation_profiles_compare_without_a_compatibility_score) {
    const auto scan_titled = [](std::uint64_t program_id, const char* title, std::uint64_t physical,
                                const char* generation) {
        PlatformHooks hooks = base_hooks();
        hooks.console_generation = generation;
        hooks.memory_query = two_span_query();
        hooks.collect_post_init_host_observation = [=]() {
            return titled_observation(program_id, title, physical, 12U);
        };
        RunConfig cfg{};
        cfg.suite = "host_profile";
        cfg.run_id_override = std::string("kb-host-") + generation + "-" +
                              std::to_string(program_id & 0xFFULL);
        return run_scan(make_snap(program_id, physical), std::move(hooks), cfg);
    };

    const BenchmarkReport brotato =
        scan_titled(0x0400000000010000ULL, "Brotato", 4ULL << 30U, "ns2");
    const BenchmarkReport takes_two =
        scan_titled(0x0400000000010001ULL, "It Takes Two", 5ULL << 30U, "ns2");
    const ReportComparison cross = compare_reports(brotato, takes_two);
    KB_EXPECT_FALSE(cross.publishes_category_score);
    KB_EXPECT_EQ(cross.context.experiment_class, ComparisonExperimentClass::IntentionalCrossContext);
    KB_EXPECT_EQ(find_item(cross, "host_profile.physical_total").status, ComparisonStatus::Comparable);
    KB_EXPECT_EQ(find_item(cross, "host_profile.title_name").status, ComparisonStatus::Comparable);
    KB_EXPECT_EQ(find_item(cross, "host_profile.generation").status, ComparisonStatus::Comparable);
    KB_EXPECT_EQ(find_item(cross, "host_profile.largest_unmapped").status, ComparisonStatus::Comparable);

    const BenchmarkReport other_gen =
        scan_titled(0x0400000000010000ULL, "Brotato", 4ULL << 30U, "ns1");
    const ReportComparison mismatch = compare_reports(brotato, other_gen);
    KB_EXPECT_EQ(find_item(mismatch, "host_profile.generation").status, ComparisonStatus::Incomparable);
    KB_EXPECT_EQ(find_item(mismatch, "host_profile.physical_total").status, ComparisonStatus::Comparable);
    KB_EXPECT_EQ(find_item(mismatch, "host_profile.largest_unmapped").status, ComparisonStatus::Comparable);
    KB_EXPECT_EQ(find_item(mismatch, "host_profile.program_id").status, ComparisonStatus::Comparable);
    KB_EXPECT_EQ(find_item(cross, "host_profile.stack_mapped").status, ComparisonStatus::Incomparable);

    PlatformHooks hooks = base_hooks();
    hooks.collect_post_init_host_observation = []() {
        return unavailable_host_observation("probe unavailable");
    };
    RunConfig cfg{};
    cfg.suite = "host_profile";
    cfg.run_id_override = "kb-host-unknown-probe";
    const BenchmarkReport unknown =
        run_scan(make_snap(0x0400000000010000ULL, 4ULL << 30U), std::move(hooks), cfg);
    const ReportComparison unknown_cmp = compare_reports(brotato, unknown);
    KB_EXPECT_EQ(find_item(unknown_cmp, "host_profile.physical_total").status,
                 ComparisonStatus::Incomparable);
    KB_EXPECT_EQ(find_item(unknown_cmp, "host_profile.title_name").status, ComparisonStatus::Incomparable);

    BenchmarkReport missing = brotato;
    missing.host_profile.reset();
    missing.status = RunStatus::Failed;
    missing.errors.push_back({"runner", "FAILED", "Host profile was not collected", "host_profile"});
    const ReportComparison gone = compare_reports(brotato, missing);
    KB_EXPECT_EQ(gone.items.size(), 1U);
    KB_EXPECT_EQ(gone.items.front().test_id, std::string("host_profile"));
    KB_EXPECT_EQ(gone.items.front().status, ComparisonStatus::MissingInB);
}

}  // namespace

int main() {
    return kaibench::test::run_all();
}
