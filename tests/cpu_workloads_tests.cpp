#include "test_runner.hpp"
#include "bench/cpu_workloads.hpp"
#include "bench/detail/persistent_worker_pool.hpp"
#include "platform/system_probes.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <mutex>
#include <set>
#include <string>
#include <thread>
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

KB_TEST(sha256_matches_nist_abc_and_multiblock_vectors) {
    const std::string msg = "abc";
    const std::string digest =
        sha256_hex(reinterpret_cast<const std::uint8_t*>(msg.data()), msg.size());
    KB_EXPECT_EQ(digest, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const std::string multi = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    const std::string multi_digest =
        sha256_hex(reinterpret_cast<const std::uint8_t*>(multi.data()), multi.size());
    KB_EXPECT_EQ(multi_digest, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

KB_TEST(quick_and_standard_profiles_meet_warmup_sample_floors_and_bounded_slice) {
    const std::vector<std::int32_t> cores = {0, 1, 2, 3};
    const auto quick_suite = build_p0_cpu_suite(RunProfile::Quick, cores);
    const auto std_suite = build_p0_cpu_suite(RunProfile::Standard, cores);

    KB_EXPECT_TRUE(quick_suite.size() >= 9U);
    KB_EXPECT_EQ(quick_suite.size(), std_suite.size());

    bool saw_int = false;
    bool saw_fp32 = false;
    bool saw_fp64 = false;
    bool saw_neon = false;
    bool saw_sha256 = false;
    bool saw_zstd_c = false;
    bool saw_zstd_d = false;
    bool saw_matmul = false;
    bool saw_mt_4t = false;

    for (const auto& w : quick_suite) {
        KB_EXPECT_TRUE(w.spec.warmup_count >= 1U);
        KB_EXPECT_TRUE(w.spec.sample_count >= 3U);
        KB_EXPECT_TRUE(w.spec.work_count > 0ULL);
        KB_EXPECT_TRUE(w.spec.required_bytes > 0ULL);
        if (w.spec.test_id == "cpu.int.single") {
            saw_int = true;
            KB_EXPECT_EQ(w.spec.unit, "GOPS");
        }
        if (w.spec.test_id == "cpu.int.mt.max") {
            KB_EXPECT_EQ(w.spec.unit, "GOPS");
            KB_EXPECT_EQ(w.spec.workload_mode, "max_permitted_cores");
            KB_EXPECT_EQ(w.spec.scaling_group, "");
        }
        if (w.spec.test_id == "cpu.fp32.single") saw_fp32 = true;
        if (w.spec.test_id == "cpu.fp64.single") saw_fp64 = true;
        if (w.spec.test_id == "cpu.neon.single") saw_neon = true;
        if (w.spec.test_id == "cpu.sha256.single") saw_sha256 = true;
        if (w.spec.test_id == "cpu.zstd.compress.single") {
            saw_zstd_c = true;
            KB_EXPECT_TRUE(w.spec.required_bytes > 1024ULL * 1024ULL);
        }
        if (w.spec.test_id == "cpu.zstd.decompress.single") saw_zstd_d = true;
        if (w.spec.test_id == "cpu.matmul.single") {
            saw_matmul = true;
            KB_EXPECT_EQ(w.spec.backend, "blocked_fp32");
        }
        if (w.spec.test_id == "cpu.neon.mt.4t") {
            saw_mt_4t = true;
            KB_EXPECT_EQ(w.spec.workload_mode, "fixed_per_worker");
            KB_EXPECT_EQ(w.spec.scaling_group, "cpu.neon.mt.fixed_per_worker");
        }
    }
    KB_EXPECT_TRUE(saw_int && saw_fp32 && saw_fp64 && saw_neon && saw_sha256 &&
                   saw_zstd_c && saw_zstd_d && saw_matmul && saw_mt_4t);

    for (const auto& w : std_suite) {
        KB_EXPECT_TRUE(w.spec.warmup_count >= 2U);
        KB_EXPECT_TRUE(w.spec.sample_count >= 5U);
    }

    // Run every Quick workload for 1 slice and verify deterministic output validation + <= 500ms bound
    std::atomic<bool> cancel{false};
    for (const auto& w : quick_suite) {
        std::string prep_err;
        auto prepared = w.prepare(prep_err);
        KB_EXPECT_TRUE(prepared != nullptr);

        std::vector<std::int32_t> target_cores;
        for (std::uint32_t i = 0; i < w.spec.thread_count; ++i) {
            target_cores.push_back(cores[i % cores.size()]);
        }

        const std::uint64_t t0 = now_ns();
        const SliceExecution exec = w.run_slice(*prepared, target_cores, noop_pin, cancel);
        const std::uint64_t dt_ns = now_ns() - t0;

        KB_EXPECT_TRUE(exec.ok);
        KB_EXPECT_EQ(exec.work_completed, w.spec.work_count);
        // Bounded slice duration contract: <= 500ms per slice
        KB_EXPECT_TRUE(dt_ns <= 500000000ULL);

        const ValidationReport val = w.validate(*prepared, exec);
        KB_EXPECT_TRUE(val.checked);
        KB_EXPECT_TRUE(val.passed);

        // Tamper with digest to verify output validation catches corruption (defeats DCE)
        SliceExecution corrupted = exec;
        corrupted.actual_digest = "00000000_corrupted";
        const ValidationReport bad_val = w.validate(*prepared, corrupted);
        KB_EXPECT_TRUE(bad_val.checked);
        KB_EXPECT_FALSE(bad_val.passed);
    }
}

KB_TEST(persistent_worker_pool_dispatches_stack_tasks_and_recovers_after_exceptions) {
    for (const std::uint32_t thread_count : {1U, 2U, 4U}) {
        detail::PersistentWorkerPool pool(thread_count);
        std::string err;
        KB_EXPECT_TRUE(pool.start(err));
        std::vector<std::uint64_t> slots(thread_count, 0ULL);
        for (std::uint32_t iter = 0U; iter < 500U; ++iter) {
            const std::uint64_t stack_value = iter;
            const bool ok = pool.dispatch([&](std::uint32_t worker) {
                slots[worker] += stack_value + worker;
            });
            KB_EXPECT_TRUE(ok);
        }
        for (std::uint32_t worker = 0U; worker < thread_count; ++worker) {
            const std::uint64_t expected =
                (499ULL * 500ULL / 2ULL) + static_cast<std::uint64_t>(worker) * 500ULL;
            KB_EXPECT_EQ(slots[worker], expected);
        }

        KB_EXPECT_FALSE(pool.dispatch([](std::uint32_t) { throw 7; }));
        std::atomic<std::uint64_t> recovered{0ULL};
        KB_EXPECT_TRUE(pool.dispatch([&](std::uint32_t worker) {
            recovered.fetch_add(worker + 1U, std::memory_order_relaxed);
        }));
        KB_EXPECT_EQ(recovered.load(),
                     static_cast<std::uint64_t>(thread_count) * (thread_count + 1U) / 2ULL);

        std::vector<std::uint32_t> sleeping_slots(thread_count, 0U);
        for (std::uint32_t iter = 0U; iter < 8U; ++iter) {
            KB_EXPECT_TRUE(pool.dispatch([&](std::uint32_t worker) {
                std::this_thread::sleep_for(std::chrono::microseconds(350));
                ++sleeping_slots[worker];
            }));
        }
        for (const std::uint32_t count : sleeping_slots) {
            KB_EXPECT_EQ(count, 8U);
        }
        pool.stop();
    }
}

KB_TEST(multithreaded_cancel_does_not_deadlock_on_barrier) {
    const std::vector<std::int32_t> cores = {0, 1, 2, 3};
    const auto std_suite = build_p0_cpu_suite(RunProfile::Standard, cores);

    std::vector<const CpuWorkloadOps*> mt_targets;
    for (const auto& w : std_suite) {
        if (w.spec.test_id == "cpu.neon.mt.4t" || w.spec.test_id == "cpu.int.mt.max") {
            mt_targets.push_back(&w);
        }
    }
    KB_EXPECT_EQ(mt_targets.size(), 2U);

    for (const CpuWorkloadOps* w : mt_targets) {
        std::string prep_err;
        auto prepared = w->prepare(prep_err);
        KB_EXPECT_TRUE(prepared != nullptr);

        const std::atomic<bool> already_cancelled{true};
        std::atomic<std::uint32_t> pin_calls{0};
        const auto count_pin = [&](std::int32_t, std::uint32_t&, std::uint32_t&,
                                   bool&, StructuredError&) { ++pin_calls; };
        const auto cancelled_slice = w->run_slice(*prepared, cores, count_pin, already_cancelled);
        KB_EXPECT_FALSE(cancelled_slice.ok);
        KB_EXPECT_EQ(cancelled_slice.error_reason, "Cancelled");
        KB_EXPECT_EQ(pin_calls.load(), 0U);

        std::atomic<bool> cancel{false};
        const auto cancel_at_pin = [&](std::int32_t core, std::uint32_t& before_cpu,
                                       std::uint32_t& after_cpu, bool& pin_ok,
                                       StructuredError& err) {
            noop_pin(core, before_cpu, after_cpu, pin_ok, err);
            cancel.store(true, std::memory_order_relaxed);
        };
        auto slice = std::async(std::launch::async, [&]() {
            return w->run_slice(*prepared, cores, cancel_at_pin, cancel);
        });
        if (slice.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
            std::fprintf(stderr, "Cancellation stalled at the worker barrier for %s\n",
                         w->spec.test_id.c_str());
            std::abort();
        }
        const auto exec = slice.get();
        KB_EXPECT_FALSE(exec.ok);
        KB_EXPECT_EQ(exec.error_reason, "Cancelled");
    }
}

KB_TEST(persistent_mt_workers_exclude_pinning_from_slices_and_capture_per_worker_cores) {
    const std::vector<std::int32_t> cores = {0, 2, 4};
    const auto quick_suite = build_p0_cpu_suite(RunProfile::Quick, cores);

    const CpuWorkloadOps* mt_3t = nullptr;
    for (const auto& w : quick_suite) {
        if (w.spec.test_id == "cpu.neon.mt.3t") {
            mt_3t = &w;
            break;
        }
    }
    KB_EXPECT_TRUE(mt_3t != nullptr);
    KB_EXPECT_TRUE(static_cast<bool>(mt_3t->setup_workers));

    std::string prep_err;
    auto prepared = mt_3t->prepare(prep_err);
    KB_EXPECT_TRUE(prepared != nullptr);

    std::atomic<std::uint32_t> pin_calls{0};
    std::mutex tid_mtx;
    std::set<std::thread::id> setup_tids;
    std::set<std::thread::id> slice_tids;
    const auto tracking_pin = [&](std::int32_t target_core, std::uint32_t& before_cpu,
                                  std::uint32_t& after_cpu, bool& pin_ok, StructuredError& err) {
        ++pin_calls;
        {
            std::lock_guard<std::mutex> lk(tid_mtx);
            setup_tids.insert(std::this_thread::get_id());
        }
        noop_pin(target_core, before_cpu, after_cpu, pin_ok, err);
    };
    std::atomic<std::uint32_t> obs_calls{0};
    const auto observe_with_migration = [&]() -> std::optional<std::uint32_t> {
        {
            std::lock_guard<std::mutex> lk(tid_mtx);
            slice_tids.insert(std::this_thread::get_id());
        }
        const std::uint32_t seq = obs_calls.fetch_add(1U, std::memory_order_relaxed);
        // Simulate migration between before and after observations on worker threads
        return seq % 2U == 0U ? 0U : 5U;
    };

    std::vector<WorkerCoreSample> setup_obs;
    std::string setup_err;
    KB_EXPECT_TRUE(mt_3t->setup_workers(*prepared, cores, tracking_pin, observe_with_migration, &setup_obs, setup_err));
    KB_EXPECT_EQ(pin_calls.load(), 3U);
    KB_EXPECT_EQ(setup_obs.size(), 3U);
    KB_EXPECT_EQ(setup_tids.size(), 3U);

    // Run 2 slices: pin_fn must NOT be called again, and same persistent worker threads execute
    std::atomic<bool> cancel{false};
    for (int s = 0; s < 2; ++s) {
        slice_tids.clear();
        const SliceExecution exec = mt_3t->run_slice(*prepared, cores, tracking_pin, cancel);
        KB_EXPECT_TRUE(exec.ok);
        KB_EXPECT_EQ(pin_calls.load(), 3U);  // Zero pin calls inside timed slices
        KB_EXPECT_EQ(exec.worker_observations.size(), 3U);
        KB_EXPECT_EQ(slice_tids, setup_tids);
        bool any_migrated = false;
        for (const auto& obs : exec.worker_observations) {
            KB_EXPECT_TRUE(obs.pin_requested);
            KB_EXPECT_TRUE(obs.pin_succeeded);
            KB_EXPECT_TRUE(obs.observed_core_before.has_value());
            KB_EXPECT_TRUE(obs.observed_core_after.has_value());
            if (obs.migrated) {
                any_migrated = true;
            }
        }
        KB_EXPECT_TRUE(any_migrated);
    }

    // Empty target_cores must never fabricate core IDs
    auto prepared_empty = mt_3t->prepare(prep_err);
    KB_EXPECT_TRUE(prepared_empty != nullptr);
    std::atomic<std::uint32_t> empty_pin_calls{0};
    const auto empty_pin = [&](std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&) {
        ++empty_pin_calls;
    };
    const SliceExecution exec_empty = mt_3t->run_slice(*prepared_empty, {}, empty_pin, cancel);
    KB_EXPECT_TRUE(exec_empty.ok);
    KB_EXPECT_EQ(empty_pin_calls.load(), 0U);
    KB_EXPECT_EQ(exec_empty.worker_observations.size(), 3U);
    for (const auto& obs : exec_empty.worker_observations) {
        KB_EXPECT_FALSE(obs.pin_requested);
        KB_EXPECT_FALSE(obs.pin_succeeded);
        KB_EXPECT_FALSE(obs.target_core.has_value());
    }
}

}  // namespace

int main() {
    return kaibench::test::run_all();
}
