#include "test_runner.hpp"
#include "bench/memory_workloads.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using namespace kaibench::bench;

std::uint64_t now_ns() {
    const auto tp = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(tp).count());
}

void noop_pin(std::int32_t target_core,
              std::uint32_t& before_cpu,
              std::uint32_t& after_cpu,
              bool& pin_ok,
              StructuredError& err) {
    (void)err;
    before_cpu = static_cast<std::uint32_t>(target_core >= 0 ? target_core : 0);
    after_cpu = before_cpu;
    pin_ok = true;
}

bool near(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) <= tol;
}

KB_TEST(sattolo_cycle_is_single_hamiltonian_cycle_and_deterministic) {
    constexpr std::size_t kCount = 256U;
    const auto a = build_sattolo_cycle_indices(kCount, 0x4B414942454E4348ULL);
    const auto b = build_sattolo_cycle_indices(kCount, 0x4B414942454E4348ULL);
    KB_EXPECT_EQ(a.size(), kCount);
    KB_EXPECT_EQ(a, b);

    std::vector<bool> visited(kCount, false);
    std::uint32_t cur = 0U;
    std::size_t hops = 0U;
    while (!visited[cur]) {
        visited[cur] = true;
        KB_EXPECT_TRUE(a[cur] < kCount);
        KB_EXPECT_TRUE(a[cur] != cur);  // No fixed points for count > 1
        cur = a[cur];
        ++hops;
    }
    KB_EXPECT_EQ(cur, 0U);
    KB_EXPECT_EQ(hops, kCount);
}

KB_TEST(compute_latency_ns_per_step_subtracts_control_overhead_and_rejects_nonpositive) {
    // 100,000 ns raw batch - 15,000 ns control overhead over 1,000 steps = 85.0 ns/step
    const auto lat = compute_latency_ns_per_step(100000ULL, 15000ULL, 1000ULL);
    KB_EXPECT_TRUE(lat.has_value());
    KB_EXPECT_TRUE(near(*lat, 85.0));

    // When control overhead >= raw batch or raw_batch_ns == 0, reject with nullopt (never 0.0 ns)
    KB_EXPECT_FALSE(compute_latency_ns_per_step(10000ULL, 15000ULL, 1000ULL).has_value());
    KB_EXPECT_FALSE(compute_latency_ns_per_step(15000ULL, 15000ULL, 1000ULL).has_value());
    KB_EXPECT_FALSE(compute_latency_ns_per_step(0ULL, 0ULL, 1000ULL).has_value());

    // Zero steps returns nullopt
    KB_EXPECT_FALSE(compute_latency_ns_per_step(100000ULL, 10000ULL, 0ULL).has_value());
}

KB_TEST(infer_cache_transitions_detects_l1_l2_dram_jumps_and_ignores_skipped_points) {
    const std::vector<LatencySweepPoint> points = {
        {16ULL * 1024ULL, 1.1, SubtestStatus::Completed},
        {32ULL * 1024ULL, 1.2, SubtestStatus::Completed},
        {64ULL * 1024ULL, 1.25, SubtestStatus::Completed},
        {128ULL * 1024ULL, 3.8, SubtestStatus::Completed},   // L1 -> L2 jump (3.04x)
        {256ULL * 1024ULL, 4.0, SubtestStatus::Completed},
        {1024ULL * 1024ULL, 14.5, SubtestStatus::Completed}, // L2 -> LLC/L3 jump (3.625x)
        {16ULL * 1024ULL * 1024ULL, 78.0, SubtestStatus::Completed}, // LLC -> DRAM jump (5.38x)
        {64ULL * 1024ULL * 1024ULL, 0.0, SubtestStatus::SkippedInsufficientMemory},
    };

    const auto inf = infer_cache_transitions(points);
    KB_EXPECT_EQ(inf.size(), 3U);
    KB_EXPECT_EQ(inf[0].from_working_set_bytes, 64ULL * 1024ULL);
    KB_EXPECT_EQ(inf[0].to_working_set_bytes, 128ULL * 1024ULL);
    KB_EXPECT_EQ(inf[1].from_working_set_bytes, 256ULL * 1024ULL);
    KB_EXPECT_EQ(inf[1].to_working_set_bytes, 1024ULL * 1024ULL);
    KB_EXPECT_EQ(inf[2].from_working_set_bytes, 1024ULL * 1024ULL);
    KB_EXPECT_EQ(inf[2].to_working_set_bytes, 16ULL * 1024ULL * 1024ULL);
    KB_EXPECT_TRUE(inf[0].jump_ratio > 2.5);
    KB_EXPECT_TRUE(inf[0].summary.find("Inferred") != std::string::npos);
}

KB_TEST(quick_and_standard_memory_suites_cover_bandwidth_and_sweep_with_validation) {
    const std::vector<std::int32_t> cores = {0, 1, 2, 3};
    const auto quick = build_p0_memory_suite(RunProfile::Quick, cores);
    const auto standard = build_p0_memory_suite(RunProfile::Standard, cores);

    KB_EXPECT_EQ(quick.size(), 10U);     // 3 bandwidth + 7 latency sweep
    KB_EXPECT_EQ(standard.size(), 14U);  // 3 bandwidth + 11 latency sweep

    bool saw_read = false;
    bool saw_write = false;
    bool saw_copy = false;
    bool saw_16k = false;
    bool saw_64m = false;

    std::atomic<bool> cancel{false};
    for (const auto& w : quick) {
        KB_EXPECT_EQ(w.spec.suite, "memory");
        KB_EXPECT_TRUE(w.spec.warmup_count >= 1U);
        KB_EXPECT_TRUE(w.spec.sample_count >= 3U);
        KB_EXPECT_TRUE(w.spec.memory_meta.has_value());
        KB_EXPECT_EQ(w.spec.memory_meta->alignment_bytes, 64U);
        KB_EXPECT_TRUE(w.spec.required_bytes >= w.spec.memory_meta->working_set_bytes);

        if (w.spec.test_id == "mem.seq.read") {
            saw_read = true;
            KB_EXPECT_EQ(w.spec.unit, "MiB/s");
            KB_EXPECT_EQ(w.spec.work_unit, "logical_rw_bytes");
            KB_EXPECT_EQ(w.spec.memory_meta->regime_hint, "stream_logical_rw_excl_rfo");
            KB_EXPECT_EQ(w.spec.memory_meta->bus_traffic_bytes_per_sample,
                         w.spec.memory_meta->payload_bytes_per_sample);
        }
        if (w.spec.test_id == "mem.seq.write") {
            saw_write = true;
            KB_EXPECT_EQ(w.spec.unit, "MiB/s");
            KB_EXPECT_EQ(w.spec.work_unit, "logical_rw_bytes");
            KB_EXPECT_EQ(w.spec.memory_meta->regime_hint, "stream_logical_rw_excl_rfo");
            KB_EXPECT_EQ(w.spec.memory_meta->bus_traffic_bytes_per_sample,
                         w.spec.memory_meta->payload_bytes_per_sample);
        }
        if (w.spec.test_id == "mem.seq.copy") {
            saw_copy = true;
            KB_EXPECT_EQ(w.spec.unit, "MiB/s");
            KB_EXPECT_EQ(w.spec.work_unit, "logical_rw_bytes");
            KB_EXPECT_EQ(w.spec.memory_meta->regime_hint, "stream_logical_rw_excl_rfo");
            KB_EXPECT_EQ(w.spec.memory_meta->bus_traffic_bytes_per_sample,
                         w.spec.memory_meta->payload_bytes_per_sample * 2ULL);
        }
        if (w.spec.test_id == "mem.latency.16k") {
            saw_16k = true;
            KB_EXPECT_EQ(w.spec.unit, "ns");
            KB_EXPECT_TRUE(static_cast<bool>(w.run_control_slice));
        }
        if (w.spec.test_id == "mem.latency.64m") {
            saw_64m = true;
            KB_EXPECT_TRUE(w.spec.work_count >= 131072ULL);
            KB_EXPECT_TRUE(w.spec.required_bytes > w.spec.memory_meta->working_set_bytes +
                                                      (w.spec.memory_meta->working_set_bytes / 64ULL) * sizeof(std::uint32_t));
            KB_EXPECT_EQ(w.spec.unit, "ns");
            KB_EXPECT_TRUE(static_cast<bool>(w.run_control_slice));
        }

        std::string prep_err;
        auto prepared = w.prepare(prep_err);
        KB_EXPECT_TRUE(prepared != nullptr);

        const std::vector<std::int32_t> target_cores = {0};
        const std::uint64_t t0 = now_ns();
        const SliceExecution exec = w.run_slice(*prepared, target_cores, noop_pin, cancel);
        const std::uint64_t dt_ns = now_ns() - t0;

        KB_EXPECT_TRUE(exec.ok);
        KB_EXPECT_EQ(exec.work_completed, w.spec.work_count);
        KB_EXPECT_TRUE(dt_ns <= 500000000ULL);

        if (w.run_control_slice) {
            const ControlSliceResult ctrl = w.run_control_slice(*prepared, now_ns);
            KB_EXPECT_EQ(ctrl.logical_work_completed, w.spec.work_count);
            KB_EXPECT_TRUE(ctrl.measured_work_completed > 0ULL);
            KB_EXPECT_TRUE(ctrl.measured_work_completed <= ctrl.logical_work_completed / 7ULL);
            KB_EXPECT_TRUE(ctrl.full_duration_ns.has_value());
            if (w.spec.test_id == "mem.latency.16k") {
                const std::uint64_t scripted_times[] = {1000ULL, 1100ULL, 1200ULL, 2000ULL};
                std::uint32_t time_index = 0U;
                const auto scripted_now = [&]() -> std::uint64_t {
                    return scripted_times[std::min<std::uint32_t>(time_index++, 3U)];
                };
                const ControlSliceResult scripted =
                    w.run_control_slice(*prepared, scripted_now);
                KB_EXPECT_TRUE(scripted.full_duration_ns.has_value());
                KB_EXPECT_TRUE(*scripted.full_duration_ns > 5500ULL);
                KB_EXPECT_TRUE(*scripted.full_duration_ns < 6100ULL);
            }
        }

        const ValidationReport ok_val = w.validate(*prepared, exec);
        KB_EXPECT_TRUE(ok_val.checked);
        KB_EXPECT_TRUE(ok_val.passed);

        SliceExecution bad = exec;
        bad.actual_digest = "corrupted_digest";
        const ValidationReport bad_val = w.validate(*prepared, bad);
        KB_EXPECT_TRUE(bad_val.checked);
        KB_EXPECT_FALSE(bad_val.passed);
    }

    KB_EXPECT_TRUE(saw_read && saw_write && saw_copy && saw_16k && saw_64m);

    for (const auto& w : standard) {
        KB_EXPECT_EQ(w.spec.suite, "memory");
        KB_EXPECT_TRUE(w.spec.warmup_count >= 2U);
        KB_EXPECT_TRUE(w.spec.sample_count >= 5U);
    }
}

}  // namespace

int main() {
    return kaibench::test::run_all();
}
