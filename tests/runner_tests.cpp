#include "test_runner.hpp"
#include "bench/runner.hpp"
#include "report/report_store.hpp"
#include "report/json_v1.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <thread>
#include <vector>

namespace {

using namespace kaibench::bench;
using namespace kaibench::platform;
using namespace kaibench::report;

void wire_persist_hook(PlatformHooks& hooks) {
    hooks.persist_report = [](const std::string& dir, const BenchmarkReport& rep) {
        const std::string target = dir.empty() ? default_report_directory() : dir;
        const WriteReportResult wr = write_report_atomic(target, rep);
        return PersistReportResult{wr.ok, wr.final_path, wr.error};
    };
}

SystemProbeSnapshot make_ns2_probe_snapshot(std::uint64_t core_mask,
                                            std::uint64_t total_mem,
                                            std::uint64_t used_mem) {
    SystemProbeSnapshot snap{};
    snap.program_id = ProbeValue<std::uint64_t>::ok(0x0400000000010000ULL, "svcGetInfo");
    snap.is_application = ProbeValue<bool>::ok(true, "svcGetInfo");
    snap.hos_version_raw = (20U << 16U);
    snap.hos_is_kaihen = true;
    snap.total_memory_bytes = ProbeValue<std::uint64_t>::ok(total_mem, "svcGetInfo");
    snap.used_memory_bytes = ProbeValue<std::uint64_t>::ok(used_mem, "svcGetInfo");
    snap.allowed_core_mask = ProbeValue<std::uint64_t>::ok(core_mask, "svcGetInfo");
    snap.observed_processor_id = ProbeValue<std::uint32_t>::ok(0U, "svcGetCurrentProcessorNumber");
    snap.tick_freq_hz = ProbeValue<std::uint64_t>::ok(31250000ULL, "armGetSystemTickFreq");
    snap.operation_mode = ProbeValue<OperationMode>::ok(OperationMode::Handheld, "appletGetOperationMode");
    snap.performance_mode = ProbeValue<PerformanceMode>::ok(PerformanceMode::Normal, "apmGetPerformanceMode");
    snap.vulkan_available = true;
    snap.launch_context = classify_launch_context(snap);
    return snap;
}

struct FakePrepared : PreparedWorkload {
    bool corrupt_output{false};
};

std::vector<CpuWorkloadOps> make_fake_suite(std::uint64_t mem_req_1,
                                            std::uint64_t mem_req_2,
                                            bool corrupt_second,
                                            int sleep_ms_per_slice) {
    std::vector<CpuWorkloadOps> suite;

    // Workload 1
    {
        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "cpu.fake.one", "Fake Workload 1", "1.0", "d1", "fp32", "scalar",
            "single_core", "GFLOP/s", "flops", 1U, 1U, 3U, mem_req_1, 1000000000ULL, "",
        };
        w.prepare = [](std::string&) { return std::make_unique<FakePrepared>(); };
        w.run_slice = [sleep_ms_per_slice](PreparedWorkload&,
                                           const std::vector<std::int32_t>&,
                                           const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                                           const std::atomic<bool>& cancel) {
            if (sleep_ms_per_slice > 0) {
                for (int i = 0; i < sleep_ms_per_slice; i += 10) {
                    if (cancel.load(std::memory_order_relaxed)) {
                        return SliceExecution{false, 0ULL, "", "Cancelled"};
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            return SliceExecution{true, 1000000000ULL, "expected_ok", ""};
        };
        w.validate = [](const PreparedWorkload&, const SliceExecution& ex) {
            return validate_digest_match("expected_ok", ex.actual_digest, "fake1");
        };
        suite.push_back(std::move(w));
    }

    // Workload 2
    {
        CpuWorkloadOps w{};
        w.spec = WorkloadSpec{
            "cpu.fake.two", "Fake Workload 2", "1.0", "d2", "fp32", "scalar",
            "single_core", "GFLOP/s", "flops", 1U, 1U, 3U, mem_req_2, 2000000000ULL, "",
        };
        w.prepare = [corrupt_second](std::string&) {
            auto p = std::make_unique<FakePrepared>();
            p->corrupt_output = corrupt_second;
            return p;
        };
        w.run_slice = [sleep_ms_per_slice](PreparedWorkload& base,
                                           const std::vector<std::int32_t>&,
                                           const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                                           const std::atomic<bool>& cancel) {
            auto& p = static_cast<FakePrepared&>(base);
            if (sleep_ms_per_slice > 0) {
                for (int i = 0; i < sleep_ms_per_slice; i += 10) {
                    if (cancel.load(std::memory_order_relaxed)) {
                        return SliceExecution{false, 0ULL, "", "Cancelled"};
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            return SliceExecution{true, 2000000000ULL, p.corrupt_output ? "bad_digest" : "expected_ok", ""};
        };
        w.validate = [](const PreparedWorkload&, const SliceExecution& ex) {
            return validate_digest_match("expected_ok", ex.actual_digest, "fake2");
        };
        suite.push_back(std::move(w));
    }

    return suite;
}

KB_TEST(runner_skips_oversized_subtest_with_explicit_bytes_and_handles_validation_failure) {
    const auto temp_dir = std::filesystem::temp_directory_path() / "kaibench_runner_test_1";
    std::filesystem::remove_all(temp_dir);

    // 1. Low-memory skip test: total 100 MiB, used 60 MiB -> available 40 MiB, safety margin 32 MiB -> safe 8 MiB.
    // Workload 1 requires 1 MiB (passes), Workload 2 requires 16 MiB (SKIPPED_INSUFFICIENT_MEMORY).
    {
        BenchmarkRunner runner;
        auto snap = make_ns2_probe_snapshot(0x2AULL, 100ULL * 1024ULL * 1024ULL, 60ULL * 1024ULL * 1024ULL);
        PlatformHooks hooks = default_platform_hooks();
        wire_persist_hook(hooks);
        std::atomic<std::uint64_t> fake_ns{1000000ULL};
        hooks.now_ns = [&]() { return fake_ns.fetch_add(10000000ULL); };
        hooks.pin_current_thread = [](std::int32_t) { return PinResult{true, true, 0U, ""}; };
        hooks.current_processor_id = []() { return 1U; };
        hooks.safety_margin_bytes = 32ULL * 1024ULL * 1024ULL;
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            return make_fake_suite(1ULL * 1024ULL * 1024ULL, 16ULL * 1024ULL * 1024ULL, false, 0);
        };

        RunConfig cfg{RunProfile::Quick, "cpu", temp_dir.string(), "run-lowmem", true};
        KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
        runner.wait();

        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_EQ(rep.status, RunStatus::Partial);
        KB_EXPECT_EQ(rep.environment.permitted_cores.size(), 3U);  // 0x2A = bits 1, 3, 5
        KB_EXPECT_EQ(rep.environment.permitted_cores[0], 1);
        KB_EXPECT_EQ(rep.results.size(), 2U);
        KB_EXPECT_EQ(rep.results[0].status, SubtestStatus::Completed);
        KB_EXPECT_EQ(rep.results[0].target_core, std::optional<std::int32_t>(1));
        KB_EXPECT_EQ(rep.results[1].status, SubtestStatus::SkippedInsufficientMemory);
        KB_EXPECT_EQ(rep.results[1].required_bytes, 16ULL * 1024ULL * 1024ULL);
        KB_EXPECT_EQ(rep.results[1].available_bytes, std::optional<std::uint64_t>(40ULL * 1024ULL * 1024ULL));
        KB_EXPECT_FALSE(rep.results[1].comparable);
        KB_EXPECT_TRUE(std::filesystem::exists(temp_dir / "run-lowmem.json"));
    }

    // 2. Validation failure test: Workload 2 returns corrupted digest -> status FAILED & comparable=false
    {
        BenchmarkRunner runner;
        auto snap = make_ns2_probe_snapshot(0x3FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
        PlatformHooks hooks = default_platform_hooks();
        wire_persist_hook(hooks);
        std::atomic<std::uint64_t> fake_ns{1000000ULL};
        hooks.now_ns = [&]() { return fake_ns.fetch_add(10000000ULL); };
        hooks.pin_current_thread = [](std::int32_t) { return PinResult{true, true, 0U, ""}; };
        hooks.current_processor_id = []() { return 0U; };
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            return make_fake_suite(4096ULL, 4096ULL, /*corrupt_second=*/true, 0);
        };

        RunConfig cfg{RunProfile::Quick, "cpu", temp_dir.string(), "run-badval", false};
        KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
        runner.wait();

        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_EQ(rep.status, RunStatus::Partial);
        KB_EXPECT_EQ(rep.results[0].status, SubtestStatus::Completed);
        KB_EXPECT_EQ(rep.results[1].status, SubtestStatus::Failed);
        KB_EXPECT_FALSE(rep.results[1].validation.passed);
        KB_EXPECT_FALSE(rep.results[1].comparable);
        KB_EXPECT_EQ(rep.results[1].error->domain, "validation");
    }

    std::filesystem::remove_all(temp_dir);
}

KB_TEST(available_memory_uses_free_allocator_heap_when_system_memory_counts_reserved_heap) {
    constexpr std::uint64_t total_memory = 9592373248ULL;
    constexpr std::uint64_t used_memory = 9588355072ULL;
    constexpr std::uint64_t allocator_total = 9504686080ULL;
    constexpr std::uint64_t allocator_free = 9462415360ULL;

    auto snap = make_ns2_probe_snapshot(0x3FULL, total_memory, used_memory);
    snap.allocator_total_bytes = ProbeValue<std::uint64_t>::ok(allocator_total, "heapGetTotalSize");
    snap.allocator_free_bytes = ProbeValue<std::uint64_t>::ok(allocator_free, "heapGetFreeSize");

    KB_EXPECT_EQ(compute_available_memory_bytes(snap),
                 std::optional<std::uint64_t>(allocator_free));
}

KB_TEST(runner_executes_small_workloads_with_free_preallocated_heap) {
    constexpr std::uint64_t total_memory = 9592373248ULL;
    constexpr std::uint64_t used_memory = 9588355072ULL;
    constexpr std::uint64_t allocator_total = 9504686080ULL;
    constexpr std::uint64_t allocator_free = 9462415360ULL;

    BenchmarkRunner runner;
    auto snap = make_ns2_probe_snapshot(0x3FULL, total_memory, used_memory);
    snap.allocator_total_bytes = ProbeValue<std::uint64_t>::ok(allocator_total, "heapGetTotalSize");
    snap.allocator_free_bytes = ProbeValue<std::uint64_t>::ok(allocator_free, "heapGetFreeSize");

    PlatformHooks hooks = default_platform_hooks();
    hooks.safety_margin_bytes = 32ULL * 1024ULL * 1024ULL;
    hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
        return make_fake_suite(4096ULL, 4096ULL, false, 0);
    };

    RunConfig cfg{RunProfile::Quick, "cpu", "", "run-preallocated-heap", false};
    KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
    runner.wait();

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.status, RunStatus::Completed);
    KB_EXPECT_EQ(rep.results.size(), 2U);
    for (const auto& result : rep.results) {
        KB_EXPECT_EQ(result.status, SubtestStatus::Completed);
        KB_EXPECT_EQ(result.available_bytes, std::optional<std::uint64_t>(allocator_free));
        KB_EXPECT_TRUE(result.metrics.median_value.has_value());
    }
}

KB_TEST(runner_records_affinity_pin_failure_and_core_migration) {
    BenchmarkRunner runner;
    auto snap = make_ns2_probe_snapshot(0x07ULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
    PlatformHooks hooks = default_platform_hooks();
    std::atomic<std::uint64_t> fake_ns{1000000ULL};
    std::atomic<std::uint32_t> fake_cpu{0U};
    hooks.now_ns = [&]() { return fake_ns.fetch_add(10000000ULL); };
    hooks.pin_current_thread = [](std::int32_t) {
        return PinResult{true, false, 0xF001U, "svcSetThreadCoreMask denied"};
    };
    hooks.current_processor_id = [&]() {
        return fake_cpu.fetch_add(1U) % 3U;  // migrates across cores 0, 1, 2
    };
    hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
        return make_fake_suite(4096ULL, 4096ULL, false, 0);
    };

    RunConfig cfg{RunProfile::Quick, "cpu", "", "run-aff", false};
    KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
    runner.wait();

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.results.size(), 2U);
    KB_EXPECT_TRUE(rep.results[0].affinity.pin_requested);
    KB_EXPECT_FALSE(rep.results[0].affinity.pin_succeeded);
    KB_EXPECT_TRUE(rep.results[0].affinity.migrated);
    KB_EXPECT_TRUE(rep.results[0].affinity.error.has_value());
    KB_EXPECT_EQ(rep.results[0].affinity.error->domain, "horizon_svc");
    KB_EXPECT_EQ(rep.results[0].affinity.error->code, "0x0000F001");
}

KB_TEST(runner_cancels_within_one_second_and_persists_partial_results) {
    const auto temp_dir = std::filesystem::temp_directory_path() / "kaibench_runner_cancel_test";
    std::filesystem::remove_all(temp_dir);

    BenchmarkRunner runner;
    auto snap = make_ns2_probe_snapshot(0x3FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
    PlatformHooks hooks = default_platform_hooks();
    wire_persist_hook(hooks);
    hooks.pin_current_thread = [](std::int32_t) { return PinResult{true, true, 0U, ""}; };
    hooks.current_processor_id = []() { return 0U; };
    std::atomic<bool> second_entered{false};
    hooks.build_suite = [&](RunProfile, const std::vector<std::int32_t>&) {
        auto suite = make_fake_suite(4096ULL, 4096ULL, false, 0);
        auto second = std::move(suite[1].run_slice);
        suite[1].run_slice = [&, second](auto& prepared, const auto& cores, const auto& pin, const auto& cancel) {
            second_entered.store(true, std::memory_order_release);
            kaibench::test::wait_until([&] { return cancel.load(std::memory_order_acquire); },
                                       std::chrono::seconds(5));
            return second(prepared, cores, pin, cancel);
        };
        return suite;
    };

    RunConfig cfg{RunProfile::Quick, "cpu", temp_dir.string(), "run-cancel", true};
    KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));

    KB_EXPECT_TRUE(kaibench::test::wait_until([&] {
        return second_entered.load(std::memory_order_acquire);
    }, std::chrono::seconds(5)));
    const auto t_cancel = std::chrono::steady_clock::now();
    runner.request_cancel();
    runner.wait();
    const auto cancel_latency_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_cancel)
            .count();

    KB_EXPECT_TRUE(cancel_latency_ms <= 1000);

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.status, RunStatus::Cancelled);
    KB_EXPECT_EQ(runner.snapshot_progress().state, RunnerState::Cancelled);
    KB_EXPECT_TRUE(std::filesystem::exists(temp_dir / "run-cancel.json"));

    BenchmarkReport disk{};
    std::string err;
    KB_EXPECT_TRUE(read_report_file((temp_dir / "run-cancel.json").string(), disk, err));
    KB_EXPECT_EQ(disk.status, RunStatus::Cancelled);
    KB_EXPECT_EQ(disk.results.size(), 2U);
    KB_EXPECT_EQ(disk.results[0].status, SubtestStatus::Completed);
    KB_EXPECT_EQ(disk.results[0].test_id, "cpu.fake.one");
    KB_EXPECT_EQ(disk.results[1].status, SubtestStatus::Cancelled);

    std::filesystem::remove_all(temp_dir);
}

KB_TEST(end_to_end_real_quick_cpu_suite_runs_validates_and_persists_json_v1) {
    const auto temp_dir = std::filesystem::temp_directory_path() / "kaibench_e2e_quick_cpu";
    std::filesystem::remove_all(temp_dir);

    BenchmarkRunner runner;
    auto snap = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
    PlatformHooks hooks = default_platform_hooks();
    wire_persist_hook(hooks);
    RunConfig cfg{RunProfile::Quick, "cpu", temp_dir.string(), "e2e-quick-cpu", true};
    KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
    runner.wait();

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.status, RunStatus::Completed);
    KB_EXPECT_TRUE(rep.results.size() >= 10U);
    for (const auto& r : rep.results) {
        KB_EXPECT_EQ(r.status, SubtestStatus::Completed);
        KB_EXPECT_TRUE(r.validation.passed);
        KB_EXPECT_TRUE(r.comparable);
        KB_EXPECT_TRUE(r.metrics.median_value.has_value());
        KB_EXPECT_TRUE(*r.metrics.median_value > 0.0);
        KB_EXPECT_TRUE(r.metrics.cv_percent.has_value());
    }

    BenchmarkReport parsed{};
    std::string err;
    KB_EXPECT_TRUE(read_report_file((temp_dir / "e2e-quick-cpu.json").string(), parsed, err));
    KB_EXPECT_EQ(parsed.schema_version, "1.0");
    KB_EXPECT_EQ(parsed.results.size(), rep.results.size());

    std::filesystem::remove_all(temp_dir);
}

KB_TEST(runner_memory_suite_enforces_low_memory_skip_without_downsizing) {
    // Available = 50 MiB, safety margin = 32 MiB -> safe ceiling = 18 MiB.
    // Seq Read/Write (32 MiB), Seq Copy (64 MiB), and 64 MiB latency sweep MUST skip with SKIPPED_INSUFFICIENT_MEMORY
    // without shrinking working sets; <= 16 MiB latency sweep points MUST complete.
    BenchmarkRunner runner;
    auto snap = make_ns2_probe_snapshot(0x0FULL, 100ULL * 1024ULL * 1024ULL, 50ULL * 1024ULL * 1024ULL);
    PlatformHooks hooks = default_platform_hooks();
    hooks.safety_margin_bytes = 32ULL * 1024ULL * 1024ULL;

    RunConfig cfg{RunProfile::Quick, "memory", "", "mem-lowmem", false};
    KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
    runner.wait();

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.suite, "memory");
    KB_EXPECT_EQ(rep.status, RunStatus::Partial);
    KB_EXPECT_EQ(rep.results.size(), 10U);

    std::size_t skipped_count = 0U;
    std::size_t completed_count = 0U;
    bool saw_64m_skipped_exact = false;
    for (const auto& r : rep.results) {
        KB_EXPECT_EQ(r.suite, "memory");
        if (r.status == SubtestStatus::SkippedInsufficientMemory) {
            ++skipped_count;
            KB_EXPECT_EQ(*r.available_bytes, 50ULL * 1024ULL * 1024ULL);
            KB_EXPECT_FALSE(r.comparable);
            if (r.test_id == "mem.latency.64m") {
                saw_64m_skipped_exact =
                    (r.memory_meta.has_value() &&
                     r.memory_meta->working_set_bytes == 64ULL * 1024ULL * 1024ULL &&
                     r.required_bytes > 64ULL * 1024ULL * 1024ULL);
            }
        } else if (r.status == SubtestStatus::Completed) {
            ++completed_count;
            KB_EXPECT_TRUE(r.validation.passed);
            KB_EXPECT_TRUE(r.metrics.median_value.has_value());
        }
    }
    KB_EXPECT_EQ(skipped_count, 4U);    // seq.read, seq.write, seq.copy, latency.64m
    KB_EXPECT_EQ(completed_count, 6U);  // 16k, 64k, 256k, 1m, 4m, 16m
    KB_EXPECT_TRUE(saw_64m_skipped_exact);
}

KB_TEST(runner_subtracts_calibrated_control_loop_overhead_and_infers_transitions) {
    BenchmarkRunner runner;
    auto snap = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
    PlatformHooks hooks = default_platform_hooks();
    std::atomic<std::uint64_t> fake_clock_ns{1000000ULL};
    hooks.now_ns = [&]() { return fake_clock_ns.load(std::memory_order_relaxed); };
    hooks.tick_freq_hz = []() { return 31250000ULL; };
    hooks.timing_method = "arm_cntpct";
    std::atomic<bool> ctrl_saw_timed_slice{false};
    hooks.build_suite = [&](RunProfile, const std::vector<std::int32_t>&) {
        std::vector<CpuWorkloadOps> suite;
        auto make_chase_pt = [&](const char* id, std::uint64_t ws_bytes, std::uint64_t gross_ns) {
            MemoryWorkloadMeta meta{};
            meta.working_set_bytes = ws_bytes;
            meta.alignment_bytes = 64U;
            meta.access_pattern = "dependent_random_chase";
            meta.steps_per_sample = 1000ULL;

            CpuWorkloadOps w{};
            w.spec = WorkloadSpec{
                id, id, "1.0", "d", "latency_ns", "pointer_chase_batched", "single_core",
                "ns", "steps", 1U, 1U, 3U, ws_bytes, 1000ULL, "", "memory", meta,
            };
            w.prepare = [](std::string&) { return std::make_unique<FakePrepared>(); };
            w.run_slice = [&, gross_ns](PreparedWorkload&,
                                        const std::vector<std::int32_t>&,
                                        const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                                        const std::atomic<bool>&) {
                fake_clock_ns.fetch_add(gross_ns, std::memory_order_relaxed);
                return SliceExecution{true, 1000ULL, "expected_ok", ""};
            };
            w.run_control_slice = [&](PreparedWorkload&, const std::function<std::uint64_t()>&) {
                if (runner.in_timed_slice()) {
                    ctrl_saw_timed_slice.store(true, std::memory_order_relaxed);
                }
                fake_clock_ns.fetch_add(2500ULL, std::memory_order_relaxed);
                return ControlSliceResult{1000ULL, 125ULL};
            };
            w.validate = [](const PreparedWorkload&, const SliceExecution& ex) {
                return validate_digest_match("expected_ok", ex.actual_digest, "chase");
            };
            suite.push_back(std::move(w));
        };
        // L1 point: gross 21500 ns - ctrl 20000 ns = 1500 ns / 1000 steps = 1.5 ns/step
        make_chase_pt("mem.latency.64k", 64ULL * 1024ULL, 21500ULL);
        // DRAM point: gross 120000 ns - ctrl 20000 ns = 100000 ns / 1000 steps = 100.0 ns/step
        make_chase_pt("mem.latency.16m", 16ULL * 1024ULL * 1024ULL, 120000ULL);
        return suite;
    };

    RunConfig cfg{RunProfile::Quick, "memory", "", "mem-ctrl", false};
    KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
    runner.wait();

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.status, RunStatus::Completed);
    KB_EXPECT_EQ(rep.results.size(), 2U);
    KB_EXPECT_TRUE(std::abs(*rep.results[0].metrics.median_value - 1.5) < 1e-6);
    KB_EXPECT_TRUE(std::abs(*rep.results[1].metrics.median_value - 100.0) < 1e-6);
    KB_EXPECT_EQ(*rep.results[1].raw_samples[0].raw_duration_ns, 120000ULL);
    KB_EXPECT_EQ(*rep.results[1].raw_samples[0].control_loop_ns, 20000ULL);
    KB_EXPECT_EQ(rep.results[1].raw_samples[0].duration_ns, 100000ULL);
    KB_EXPECT_EQ(*rep.results[1].memory_meta->control_loop_ns, 20000ULL);
    KB_EXPECT_EQ(*rep.results[1].memory_meta->net_median_batch_ns, 100000ULL);
    KB_EXPECT_EQ(*rep.results[1].memory_meta->min_timer_resolution_ns, 32ULL);
    KB_EXPECT_EQ(rep.inferences.size(), 1U);
    KB_EXPECT_EQ(rep.inferences[0].from_working_set_bytes, 64ULL * 1024ULL);
    KB_EXPECT_EQ(rep.inferences[0].to_working_set_bytes, 16ULL * 1024ULL * 1024ULL);
    KB_EXPECT_TRUE(ctrl_saw_timed_slice.load(std::memory_order_relaxed));
    KB_EXPECT_FALSE(runner.in_timed_slice());
}

KB_TEST(end_to_end_real_quick_memory_suite_runs_validates_and_persists_json_v1) {
    const auto temp_dir = std::filesystem::temp_directory_path() / "kaibench_e2e_quick_mem";
    std::filesystem::remove_all(temp_dir);

    BenchmarkRunner runner;
    auto snap = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
    PlatformHooks hooks = default_platform_hooks();
    wire_persist_hook(hooks);
    RunConfig cfg{RunProfile::Quick, "memory", temp_dir.string(), "e2e-quick-mem", true};
    KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
    runner.wait();

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.status, RunStatus::Completed);
    KB_EXPECT_EQ(rep.suite, "memory");
    KB_EXPECT_EQ(rep.results.size(), 10U);
    for (const auto& r : rep.results) {
        KB_EXPECT_EQ(r.suite, "memory");
        KB_EXPECT_EQ(r.status, SubtestStatus::Completed);
        KB_EXPECT_TRUE(r.validation.passed);
        KB_EXPECT_TRUE(r.comparable);
        KB_EXPECT_TRUE(r.metrics.median_value.has_value());
        KB_EXPECT_TRUE(*r.metrics.median_value > 0.0);
        if (r.memory_meta.has_value() && r.memory_meta->access_pattern == "dependent_random_chase") {
            KB_EXPECT_TRUE(r.memory_meta->control_loop_ns.has_value());
            KB_EXPECT_TRUE(r.memory_meta->raw_median_batch_ns.has_value());
            // Raw batched chase duration must exceed 31.25 MHz NS2 tick (32 ns) by >= 100x
            KB_EXPECT_TRUE(*r.memory_meta->raw_median_batch_ns >= 3200ULL);
        }
    }

    BenchmarkReport parsed{};
    std::string err;
    KB_EXPECT_TRUE(read_report_file((temp_dir / "e2e-quick-mem.json").string(), parsed, err));
    KB_EXPECT_EQ(parsed.schema_version, "1.0");
    KB_EXPECT_EQ(parsed.suite, "memory");
    KB_EXPECT_EQ(parsed.results.size(), rep.results.size());

    std::filesystem::remove_all(temp_dir);
}

KB_TEST(runner_multithreaded_pin_succeeded_reflects_actual_pin_outcome_and_abort_preserves_memory_meta) {
    // 1. Multithreaded CPU subtest with unsupported pinning MUST report pin_succeeded=false
    {
        BenchmarkRunner runner;
        auto snap = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
        PlatformHooks hooks = default_platform_hooks();
        hooks.pin_current_thread = [](std::int32_t) {
            return PinResult{false, false, 0U, "Unsupported on host"};
        };
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            std::vector<CpuWorkloadOps> suite;
            CpuWorkloadOps w{};
            w.spec = WorkloadSpec{
                "cpu.mt.fake", "Fake MT", "1.0", "d", "fp32", "neon",
                "fixed_per_worker", "GFLOP/s", "flops", 4U, 1U, 3U, 4096ULL, 1000000000ULL, "",
            };
            w.prepare = [](std::string&) { return std::make_unique<FakePrepared>(); };
            w.run_slice = [](PreparedWorkload&,
                             const std::vector<std::int32_t>& cores,
                             const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>& pin_fn,
                             const std::atomic<bool>&) {
                for (std::int32_t c : cores) {
                    std::uint32_t b = 0, a = 0;
                    bool ok = false;
                    StructuredError err{};
                    pin_fn(c, b, a, ok, err);
                }
                return SliceExecution{true, 1000000000ULL, "expected_ok", ""};
            };
            w.validate = [](const PreparedWorkload&, const SliceExecution& ex) {
                return validate_digest_match("expected_ok", ex.actual_digest, "mt");
            };
            suite.push_back(std::move(w));
            return suite;
        };
        RunConfig cfg{RunProfile::Quick, "cpu", "", "mt-unpinned", false};
        KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
        runner.wait();
        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_EQ(rep.results.size(), 1U);
        KB_EXPECT_TRUE(rep.results[0].affinity.pin_requested);
        KB_EXPECT_FALSE(rep.results[0].affinity.pin_succeeded);
    }

    // 2. Multithreaded CPU subtest where all workers pin cleanly MUST report pin_succeeded=true
    {
        BenchmarkRunner runner;
        auto snap = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
        PlatformHooks hooks = default_platform_hooks();
        hooks.pin_current_thread = [](std::int32_t) { return PinResult{true, true, 0U, ""}; };
        hooks.current_processor_id = []() { return 0U; };
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            std::vector<CpuWorkloadOps> suite;
            CpuWorkloadOps w{};
            w.spec = WorkloadSpec{
                "cpu.mt.fake.ok", "Fake MT OK", "1.0", "d", "fp32", "neon",
                "fixed_per_worker", "GFLOP/s", "flops", 2U, 1U, 3U, 4096ULL, 1000000000ULL, "",
            };
            w.prepare = [](std::string&) { return std::make_unique<FakePrepared>(); };
            w.run_slice = [](PreparedWorkload&,
                             const std::vector<std::int32_t>& cores,
                             const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>& pin_fn,
                             const std::atomic<bool>&) {
                for (std::int32_t c : cores) {
                    std::uint32_t b = 0, a = 0;
                    bool ok = false;
                    StructuredError err{};
                    pin_fn(c, b, a, ok, err);
                }
                return SliceExecution{true, 1000000000ULL, "expected_ok", ""};
            };
            w.validate = [](const PreparedWorkload&, const SliceExecution& ex) {
                return validate_digest_match("expected_ok", ex.actual_digest, "mt");
            };
            suite.push_back(std::move(w));
            return suite;
        };
        RunConfig cfg{RunProfile::Quick, "cpu", "", "mt-pinned", false};
        KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
        runner.wait();
        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_EQ(rep.results.size(), 1U);
        KB_EXPECT_TRUE(rep.results[0].affinity.pin_succeeded);
    }

    // 3. suite_aborted preserves memory_meta on skipped downstream memory subtests
    {
        BenchmarkRunner runner;
        auto snap = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
        PlatformHooks hooks = default_platform_hooks();
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            std::vector<CpuWorkloadOps> suite;
            {
                CpuWorkloadOps w{};
                w.spec = WorkloadSpec{
                    "gpu.abort.first", "Abort First", "1.0", "d", "fp32", "vulkan",
                    "offscreen_compute", "GFLOP/s", "flops", 1U, 1U, 3U, 4096ULL, 1ULL, "", "gpu",
                };
                w.prepare = [](std::string&) { return std::make_unique<FakePrepared>(); };
                w.run_slice = [](PreparedWorkload&,
                                 const std::vector<std::int32_t>&,
                                 const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                                 const std::atomic<bool>&) {
                    return SliceExecution{
                        false, 0ULL, "", "Device lost", std::nullopt, "vk_timestamp",
                        StructuredError{"vulkan", "VK_ERROR_DEVICE_LOST", "Device lost", "gpu.abort.first"},
                        true, false,
                    };
                };
                suite.push_back(std::move(w));
            }
            {
                MemoryWorkloadMeta meta{};
                meta.working_set_bytes = 64ULL * 1024ULL;
                meta.access_pattern = "dependent_random_chase";
                CpuWorkloadOps w{};
                w.spec = WorkloadSpec{
                    "mem.after.abort", "Mem After Abort", "1.0", "d", "latency_ns", "pointer_chase",
                    "single_core", "ns", "steps", 1U, 1U, 3U, 65536ULL, 1000ULL, "", "memory", meta,
                };
                w.prepare = [](std::string&) { return std::make_unique<FakePrepared>(); };
                suite.push_back(std::move(w));
            }
            return suite;
        };
        RunConfig cfg{RunProfile::Quick, "full", "", "abort-mem-meta", false};
        KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
        runner.wait();
        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_EQ(rep.results.size(), 2U);
        KB_EXPECT_EQ(rep.results[1].status, SubtestStatus::Failed);
        KB_EXPECT_TRUE(rep.results[1].error.has_value());
        KB_EXPECT_EQ(rep.results[1].error->code, "VK_ERROR_DEVICE_LOST");
        KB_EXPECT_TRUE(rep.results[1].memory_meta.has_value());
        KB_EXPECT_EQ(rep.results[1].memory_meta->working_set_bytes, 64ULL * 1024ULL);
    }

    // 4. persist_report callback decoupling: default hooks do not touch disk; custom hook receives report
    {
        PlatformHooks def_hooks = default_platform_hooks();
        KB_EXPECT_FALSE(static_cast<bool>(def_hooks.persist_report));

        BenchmarkRunner runner;
        auto snap = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
        bool persist_called = false;
        std::string captured_dir;
        std::string captured_run_id;
        def_hooks.persist_report = [&](const std::string& dir, const BenchmarkReport& rep) {
            persist_called = true;
            captured_dir = dir;
            captured_run_id = rep.run_id;
            return PersistReportResult{true, dir + "/" + rep.run_id + ".json", StructuredError{}};
        };
        def_hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            return make_fake_suite(4096ULL, 4096ULL, false, 0);
        };
        RunConfig cfg{RunProfile::Quick, "cpu", "/virtual/reports", "hook-run-1", true};
        KB_EXPECT_TRUE(runner.start(cfg, snap, def_hooks));
        runner.wait();
        KB_EXPECT_TRUE(persist_called);
        KB_EXPECT_EQ(captured_dir, "/virtual/reports");
        KB_EXPECT_EQ(captured_run_id, "hook-run-1");
        KB_EXPECT_EQ(runner.snapshot_progress().last_report_path, "/virtual/reports/hook-run-1.json");
    }
}

KB_TEST(runner_does_not_aggregate_an_invalid_first_sample_or_lose_previous_results) {
    PlatformHooks hooks = default_platform_hooks();
    hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
        auto suite = make_fake_suite(4096, 4096, false, 0);
        auto run_first = std::move(suite[0].run_slice);
        suite[0].run_slice = [run_first, calls = 0](auto& prepared, const auto& cores,
                                                    const auto& pin, const auto& cancel) mutable {
            auto result = run_first(prepared, cores, pin, cancel);
            if (++calls == 2) result.actual_digest = "invalid first sample";
            return result;
        };
        auto completed = suite[1];
        suite[1].prepare = [](std::string&) -> std::unique_ptr<PreparedWorkload> {
            throw std::runtime_error("injected preparation failure");
        };
        suite.insert(suite.begin(), std::move(completed));
        return suite;
    };
    BenchmarkRunner runner;
    RunConfig config{RunProfile::Quick, "cpu", "", "invalid-first", false};
    const auto probes = make_ns2_probe_snapshot(0x3F, 1ULL << 32U, 1ULL << 28U);
    KB_EXPECT_TRUE(runner.start(config, probes, hooks));
    runner.wait();
    const auto report = runner.latest_report();
    KB_EXPECT_EQ(report.results.size(), 3U);
    KB_EXPECT_EQ(report.results[0].status, SubtestStatus::Completed);
    KB_EXPECT_EQ(report.results[1].status, SubtestStatus::Failed);
    KB_EXPECT_FALSE(report.results[1].comparable);
    KB_EXPECT_TRUE(report.results[1].raw_samples.empty());
    KB_EXPECT_EQ(report.results[2].status, SubtestStatus::Failed);
    KB_EXPECT_TRUE(report.results[2].error.has_value());
    KB_EXPECT_EQ(report.results[2].error->reason, "injected preparation failure");
}

KB_TEST(runner_persists_completed_results_after_execution_throws) {
    for (const bool throw_standard : {true, false}) {
        PlatformHooks hooks = default_platform_hooks();
        hooks.build_suite = [throw_standard](RunProfile, const std::vector<std::int32_t>&) {
            auto suite = make_fake_suite(4096, 4096, false, 0);
            suite[1].run_slice = [throw_standard](auto&, const auto&, const auto&, const auto&) -> SliceExecution {
                if (throw_standard) throw std::runtime_error("injected execution failure");
                throw 1;
            };
            return suite;
        };
        std::string saved_json;
        hooks.persist_report = [&](const std::string&, const BenchmarkReport& report) {
            saved_json = kaibench::report::serialize_report_json_v1(report);
            return PersistReportResult{true, "exception-report.json", {}};
        };

        BenchmarkRunner runner;
        const RunConfig config{RunProfile::Quick, "cpu", "", "execution-error", true};
        const auto probes = make_ns2_probe_snapshot(0x3F, 1ULL << 32U, 1ULL << 28U);
        KB_EXPECT_TRUE(runner.start(config, probes, hooks));
        runner.wait();
        KB_EXPECT_FALSE(runner.in_timed_slice());
        KB_EXPECT_FALSE(runner.is_running());
        KB_EXPECT_EQ(runner.snapshot_progress().last_report_path, "exception-report.json");

        BenchmarkReport saved{};
        std::string error;
        KB_EXPECT_TRUE(kaibench::report::deserialize_report_json_v1(saved_json, saved, error));
        KB_EXPECT_EQ(saved.run_id, config.run_id_override);
        KB_EXPECT_EQ(saved.status, RunStatus::Partial);
        KB_EXPECT_EQ(saved.results.size(), 1U);
        KB_EXPECT_EQ(saved.results.front().status, SubtestStatus::Completed);
        KB_EXPECT_EQ(saved.results.front().raw_samples.size(), 3U);
        KB_EXPECT_FALSE(saved.errors.empty());
        KB_EXPECT_EQ(saved.errors.back().code, "EXECUTION_EXCEPTION");
        KB_EXPECT_EQ(runner.latest_report().results.size(), saved.results.size());
    }
}

KB_TEST(runner_missing_core_mask_fails_cpu_without_fabricating_core_zero_and_skips_unverified_scaling) {
    // 1. Unavailable core mask -> extract_permitted_cores returns empty, CPU subtests fail cleanly (no core 0)
    {
        SystemProbeSnapshot snap = make_ns2_probe_snapshot(0ULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
        snap.allowed_core_mask = ProbeValue<std::uint64_t>::failed(
            ProbeStatus::Failed, 0xE401U, "svcGetInfo", "CoreMask unavailable");
        KB_EXPECT_TRUE(extract_permitted_cores(snap).empty());

        BenchmarkRunner runner;
        PlatformHooks hooks = default_platform_hooks();
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            return make_fake_suite(4096ULL, 4096ULL, false, 0);
        };
        RunConfig cfg{RunProfile::Quick, "cpu", "", "no-core-mask", false};
        KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
        runner.wait();

        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_EQ(rep.status, RunStatus::Failed);
        KB_EXPECT_TRUE(rep.environment.permitted_cores.empty());
        KB_EXPECT_EQ(rep.results.size(), 2U);
        for (const auto& r : rep.results) {
            KB_EXPECT_EQ(r.status, SubtestStatus::Failed);
            KB_EXPECT_FALSE(r.comparable);
            KB_EXPECT_FALSE(r.target_core.has_value());
            KB_EXPECT_TRUE(r.affinity.target_cores.empty());
            KB_EXPECT_FALSE(r.affinity.verified);
            KB_EXPECT_EQ(r.error->code, "0x0000E401");
        }
    }

    // 2. Host default hooks never fabricate core 0 in observed_cores / sample records
    {
        BenchmarkRunner runner;
        auto snap = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
        PlatformHooks hooks = default_platform_hooks();
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            return make_fake_suite(4096ULL, 4096ULL, false, 0);
        };
        RunConfig cfg{RunProfile::Quick, "cpu", "", "host-no-fake-core", false};
        KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
        runner.wait();
        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_TRUE(rep.results[0].affinity.observed_cores.empty());
        KB_EXPECT_FALSE(rep.results[0].raw_samples[0].observed_core_before.has_value());
        KB_EXPECT_FALSE(rep.results[0].raw_samples[0].observed_core_after.has_value());
    }

    // 3. Affinity failure / migration marks subtests non-comparable and blocks scaling_ratio
    {
        BenchmarkRunner runner;
        auto snap = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
        PlatformHooks hooks = default_platform_hooks();
        std::atomic<std::uint64_t> fake_ns{1000000ULL};
        std::atomic<std::uint32_t> cpu_seq{0U};
        hooks.now_ns = [&]() { return fake_ns.fetch_add(10000000ULL); };
        hooks.pin_current_thread = [](std::int32_t) {
            return PinResult{true, false, 0xF001U, "svcSetThreadCoreMask denied"};
        };
        hooks.current_processor_id = [&]() -> std::optional<std::uint32_t> {
            return cpu_seq.fetch_add(1U) % 4U;
        };
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            auto suite = make_fake_suite(4096ULL, 4096ULL, false, 0);
            suite[0].spec.scaling_group = "fake.scale";
            suite[0].spec.thread_count = 1U;
            suite[1].spec.scaling_group = "fake.scale";
            suite[1].spec.thread_count = 4U;
            return suite;
        };
        RunConfig cfg{RunProfile::Quick, "cpu", "", "unverified-scaling", false};
        KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
        runner.wait();
        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_EQ(rep.results.size(), 2U);
        KB_EXPECT_FALSE(rep.results[0].affinity.verified);
        KB_EXPECT_FALSE(rep.results[0].comparable);
        KB_EXPECT_FALSE(rep.results[0].scaling_ratio.has_value());
        KB_EXPECT_FALSE(rep.results[1].scaling_ratio.has_value());
    }
}

KB_TEST(runner_refreshes_memory_budget_per_workload_tracks_transient_mode_revert_and_save_failure) {
    // 1. Refresh memory budget before EACH allocation-heavy workload + suite-aware libounce heap distinction
    {
        SystemProbeSnapshot libounce_snap =
            make_ns2_probe_snapshot(0x0FULL, 600ULL * 1024ULL * 1024ULL, 550ULL * 1024ULL * 1024ULL);
        libounce_snap.remaining_memory_bytes = ProbeValue<std::uint64_t>::ok(
            50ULL * 1024ULL * 1024ULL, "derived: TotalMemorySize - UsedMemorySize");
        libounce_snap.heap_override_size_bytes = ProbeValue<std::uint64_t>::ok(
            512ULL * 1024ULL * 1024ULL, "envGetHeapOverrideSize");
        libounce_snap.allocator_total_bytes = ProbeValue<std::uint64_t>::ok(
            512ULL * 1024ULL * 1024ULL, "heapGetTotalSize");
        libounce_snap.allocator_free_bytes = ProbeValue<std::uint64_t>::ok(
            480ULL * 1024ULL * 1024ULL, "heapGetFreeSize");
        KB_EXPECT_EQ(compute_available_memory_bytes_for_suite(libounce_snap, "memory"),
                     std::optional<std::uint64_t>(480ULL * 1024ULL * 1024ULL));
        KB_EXPECT_EQ(compute_available_memory_bytes_for_suite(libounce_snap, "gpu"),
                     std::optional<std::uint64_t>(50ULL * 1024ULL * 1024ULL));

        BenchmarkRunner runner;
        auto snap_init = make_ns2_probe_snapshot(0x0FULL, 200ULL * 1024ULL * 1024ULL, 50ULL * 1024ULL * 1024ULL);
        PlatformHooks hooks = default_platform_hooks();
        hooks.safety_margin_bytes = 32ULL * 1024ULL * 1024ULL;
        std::atomic<int> refresh_calls{0};
        hooks.refresh_probes = [&]() {
            const int c = refresh_calls.fetch_add(1);
            // Before workload 1: 150 MiB remaining (passes 16 MiB req); before workload 2: 40 MiB remaining -> safe 8 MiB (skips 16 MiB req)
            return make_ns2_probe_snapshot(
                0x0FULL,
                200ULL * 1024ULL * 1024ULL,
                (c == 0 ? 50ULL : 160ULL) * 1024ULL * 1024ULL);
        };
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            return make_fake_suite(16ULL * 1024ULL * 1024ULL, 16ULL * 1024ULL * 1024ULL, false, 0);
        };

        RunConfig cfg{RunProfile::Quick, "memory", "", "refresh-mem-per-workload", false};
        KB_EXPECT_TRUE(runner.start(cfg, snap_init, hooks));
        runner.wait();

        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_EQ(rep.status, RunStatus::Partial);
        KB_EXPECT_EQ(rep.results[0].status, SubtestStatus::Completed);
        KB_EXPECT_EQ(rep.results[0].available_bytes, std::optional<std::uint64_t>(150ULL * 1024ULL * 1024ULL));
        KB_EXPECT_EQ(rep.results[1].status, SubtestStatus::SkippedInsufficientMemory);
        KB_EXPECT_EQ(rep.results[1].available_bytes, std::optional<std::uint64_t>(40ULL * 1024ULL * 1024ULL));
    }

    // 2. Transient mode switch that reverts mid-run (Handheld -> Docked -> Handheld) outside timed slices
    {
        BenchmarkRunner runner;
        auto snap_init = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
        PlatformHooks hooks = default_platform_hooks();
        std::atomic<int> poll_idx{0};
        std::atomic<bool> saw_poll_inside_timed_slice{false};
        hooks.poll_mode_state = [&]() {
            if (runner.in_timed_slice()) {
                saw_poll_inside_timed_slice.store(true, std::memory_order_relaxed);
            }
            const int idx = poll_idx.fetch_add(1);
            SystemProbeSnapshot s = snap_init;
            // Subtest 0 runs cleanly under Handheld; Subtest 1 sees transient Docked then reverts to Handheld
            if (idx == 6) {
                s.operation_mode = ProbeValue<OperationMode>::ok(OperationMode::Docked, "applet");
            } else {
                s.operation_mode = ProbeValue<OperationMode>::ok(OperationMode::Handheld, "applet");
            }
            return s;
        };
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            return make_fake_suite(4096ULL, 4096ULL, false, 0);
        };

        RunConfig cfg{RunProfile::Quick, "cpu", "", "transient-mode-revert", false};
        KB_EXPECT_TRUE(runner.start(cfg, snap_init, hooks));
        runner.wait();

        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_FALSE(saw_poll_inside_timed_slice.load());
        KB_EXPECT_TRUE(rep.environment.environment_changed);
        KB_EXPECT_TRUE(rep.environment.environment_change_notes.size() >= 2U);
        KB_EXPECT_TRUE(rep.results[0].comparable);
        KB_EXPECT_FALSE(rep.results[1].comparable);
    }

    // 3. Report save failure is explicitly communicated in RunnerProgress and rep.errors
    {
        BenchmarkRunner runner;
        auto snap = make_ns2_probe_snapshot(0x0FULL, 4ULL * 1024ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL);
        PlatformHooks hooks = default_platform_hooks();
        hooks.persist_report = [](const std::string& dir, const BenchmarkReport&) {
            return PersistReportResult{
                false,
                "",
                StructuredError{"storage", "EIO", "SD card write protected", dir},
            };
        };
        hooks.build_suite = [](RunProfile, const std::vector<std::int32_t>&) {
            return make_fake_suite(4096ULL, 4096ULL, false, 0);
        };

        RunConfig cfg{RunProfile::Quick, "cpu", "/bad/sdmc", "save-fail-run", true};
        KB_EXPECT_TRUE(runner.start(cfg, snap, hooks));
        runner.wait();

        const RunnerProgress prog = runner.snapshot_progress();
        KB_EXPECT_TRUE(prog.persist_attempted);
        KB_EXPECT_FALSE(prog.persist_succeeded);
        KB_EXPECT_TRUE(prog.persist_failed);
        KB_EXPECT_TRUE(prog.last_report_path.empty());
        KB_EXPECT_EQ(prog.persist_error_reason, "SD card write protected");
        KB_EXPECT_TRUE(prog.status_detail.find("report save failed") != std::string::npos);

        const BenchmarkReport rep = runner.latest_report();
        KB_EXPECT_EQ(rep.status, RunStatus::Completed);
        KB_EXPECT_FALSE(rep.errors.empty());
        KB_EXPECT_EQ(rep.errors.back().code, "EIO");
    }
}

}  // namespace

int main() {
    return kaibench::test::run_all();
}
