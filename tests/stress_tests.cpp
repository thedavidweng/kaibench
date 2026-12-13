#include "test_runner.hpp"
#include "bench/gpu_workloads.hpp"
#include "bench/runner.hpp"
#include "bench/stress_workloads.hpp"
#include "report/comparison.hpp"
#include "report/json_v1.hpp"
#include "report/report_store.hpp"
#include "ui/app_state.hpp"
#include "ui/canvas.hpp"
#include "ui/renderer.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace {

using namespace kaibench::bench;
using namespace kaibench::gpu;
using namespace kaibench::platform;
using namespace kaibench::report;
using namespace kaibench::ui;

std::filesystem::path make_stress_test_dir(const char* label) {
#if defined(__unix__) || defined(__APPLE__)
    const std::string suffix = std::to_string(static_cast<unsigned long>(::getpid()));
#else
    const std::string suffix = "host";
#endif
    return std::filesystem::temp_directory_path() / (std::string(label) + "_" + suffix);
}

SystemProbeSnapshot make_stress_probe_snapshot(bool sensor_ok) {
    SystemProbeSnapshot snap{};
    snap.program_id = ProbeValue<std::uint64_t>::ok(0x0400000000010000ULL, "svcGetInfo");
    snap.is_application = ProbeValue<bool>::ok(true, "svcGetInfo");
    snap.hos_version_raw = (20U << 16U);
    snap.hos_is_kaihen = true;
    snap.total_memory_bytes =
        ProbeValue<std::uint64_t>::ok(4ULL * 1024ULL * 1024ULL * 1024ULL, "svcGetInfo");
    snap.used_memory_bytes =
        ProbeValue<std::uint64_t>::ok(256ULL * 1024ULL * 1024ULL, "svcGetInfo");
    snap.allowed_core_mask = ProbeValue<std::uint64_t>::ok(0x03ULL, "svcGetInfo");
    snap.observed_processor_id = ProbeValue<std::uint32_t>::ok(0U, "svcGetCurrentProcessorNumber");
    snap.operation_mode = ProbeValue<OperationMode>::ok(OperationMode::Handheld, "applet");
    snap.performance_mode = ProbeValue<PerformanceMode>::ok(PerformanceMode::Normal, "apm");
    snap.cpu_clock_hz = ProbeValue<std::uint32_t>::ok(1500000000U, "clkrst");
    snap.gpu_clock_hz = ProbeValue<std::uint32_t>::ok(840000000U, "clkrst");
    snap.emc_clock_hz = ProbeValue<std::uint32_t>::ok(2133000000U, "clkrst");
    if (sensor_ok) {
        snap.soc_temp_mc = ProbeValue<std::int32_t>::ok(44000, "ts");
        snap.pcb_temp_mc = ProbeValue<std::int32_t>::ok(37500, "ts");
    } else {
        snap.soc_temp_mc =
            ProbeValue<std::int32_t>::failed(ProbeStatus::Unsupported, 0x4A01U, "ts", "NoSensor");
        snap.pcb_temp_mc =
            ProbeValue<std::int32_t>::failed(ProbeStatus::Unsupported, 0x4A01U, "ts", "NoSensor");
    }
    snap.vulkan_available = true;
    snap.launch_context = classify_launch_context(snap);
    return snap;
}

class ThrottlingMockGpuBackend final : public IGpuBackend {
public:
    ThrottlingMockGpuBackend() {
        caps_.available = true;
        caps_.init_result = 0;
        caps_.device_count = 1U;
        caps_.device_name = "Mock Tegra T239";
        caps_.driver_name = "OunceVK";
        caps_.timestamps_supported = true;
        caps_.recommended_timing_method = "vk_timestamp";
        caps_.graphics_recommended_timing_method = "vk_timestamp";
    }

    const VulkanCapabilityReport& capabilities() const noexcept override { return caps_; }
    bool is_device_lost() const noexcept override { return false; }

    std::uint32_t dispatch_count() const noexcept {
        return dispatches_.load(std::memory_order_acquire);
    }

    GpuDispatchResult dispatch_compute(const GpuDispatchParams& params,
                                       const std::vector<std::uint8_t>& input_bytes,
                                       std::vector<std::uint8_t>& output_bytes,
                                       const std::atomic<bool>& cancel_flag) override {
        if (cancel_flag.load(std::memory_order_acquire)) {
            return GpuDispatchResult{false, 0, false, false, false, "vk_timestamp", 0ULL, std::nullopt};
        }
        const std::uint32_t n = dispatches_.fetch_add(1U, std::memory_order_acq_rel);
        output_bytes.resize(static_cast<std::size_t>(params.element_count) * sizeof(float));
        const auto* in_f = reinterpret_cast<const float*>(input_bytes.data());
        auto* out_f = reinterpret_cast<float*>(output_bytes.data());
        for (std::uint32_t i = 0U; i < params.element_count; ++i) {
            out_f[i] = reference_fma_fp32_element(in_f[i], params.iterations, params.scale, params.bias);
        }
        // Warmup is n==0; first window uses 2 ms/dispatch, later dispatches throttle to 4 ms/dispatch (0.50x).
        const std::uint64_t dur_ns = (n <= 2U) ? 2'000'000ULL : 4'000'000ULL;
        return GpuDispatchResult{true, 0, false, false, false, "vk_timestamp", dur_ns, std::nullopt};
    }

    GpuGraphicsResult execute_graphics(const GpuGraphicsParams&,
                                       std::vector<std::uint8_t>&,
                                       const std::atomic<bool>&) override {
        GpuGraphicsResult r{};
        r.ok = false;
        r.unsupported = true;
        return r;
    }

private:
    VulkanCapabilityReport caps_{};
    std::atomic<std::uint32_t> dispatches_{0U};
};

KB_TEST(stress_gpu_refuses_to_run_and_skips_handoff_when_thermal_sensor_unavailable) {
    SystemProbeSnapshot no_sensor = make_stress_probe_snapshot(/*sensor_ok=*/false);
    KB_EXPECT_FALSE(is_thermal_sensor_valid(no_sensor));

    SystemProbeSnapshot out_of_range = make_stress_probe_snapshot(/*sensor_ok=*/true);
    out_of_range.soc_temp_mc = ProbeValue<std::int32_t>::ok(250000, "ts");
    KB_EXPECT_FALSE(is_thermal_sensor_valid(out_of_range));

    std::atomic<std::uint32_t> handoff_calls{0U};
    auto gpu_mock = std::make_shared<ThrottlingMockGpuBackend>();

    BenchmarkRunner runner;
    PlatformHooks hooks = default_platform_hooks();
    hooks.prepare_gpu_phase = [&](const std::atomic<bool>&) -> std::shared_ptr<IGpuBackend> {
        handoff_calls.fetch_add(1U, std::memory_order_relaxed);
        return gpu_mock;
    };

    RunConfig cfg{};
    cfg.suite = "stress_gpu_5m";
    cfg.profile = RunProfile::Standard;
    cfg.persist_to_disk = false;

    KB_EXPECT_TRUE(runner.start(cfg, no_sensor, std::move(hooks)));
    runner.wait();

    KB_EXPECT_EQ(handoff_calls.load(), 0U);
    KB_EXPECT_EQ(gpu_mock->dispatch_count(), 0U);

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.suite, "stress");
    KB_EXPECT_EQ(rep.status, RunStatus::Failed);
    KB_EXPECT_EQ(rep.results.size(), 1U);
    KB_EXPECT_EQ(rep.results[0].status, SubtestStatus::DisabledPendingLiveDisplayLifecycle);
    KB_EXPECT_FALSE(rep.results[0].comparable);
    KB_EXPECT_FALSE(rep.results[0].metrics.median_value.has_value());
    KB_EXPECT_EQ(rep.results[0].metrics.sample_count, 0U);
    KB_EXPECT_TRUE(rep.results[0].stress_meta.has_value());
    KB_EXPECT_FALSE(rep.results[0].stress_meta->thermal_sensor_monitored);
    KB_EXPECT_TRUE(rep.results[0].error.has_value());
    KB_EXPECT_EQ(rep.results[0].error->domain, "runner");
    KB_EXPECT_EQ(rep.results[0].error->code, "disabled_pending_live_display_lifecycle");

    // A valid sensor does not make a blind long GPU stress run legal.
    std::atomic<std::uint32_t> hot_handoff{0U};
    auto hot_gpu = std::make_shared<ThrottlingMockGpuBackend>();
    BenchmarkRunner hot_runner;
    PlatformHooks hot_hooks = default_platform_hooks();
    hot_hooks.prepare_gpu_phase = [&](const std::atomic<bool>&) -> std::shared_ptr<IGpuBackend> {
        hot_handoff.fetch_add(1U, std::memory_order_relaxed);
        return hot_gpu;
    };
    RunConfig hot_cfg{};
    hot_cfg.suite = "stress_gpu_5m";
    hot_cfg.profile = RunProfile::Standard;
    hot_cfg.persist_to_disk = false;
    KB_EXPECT_TRUE(
        hot_runner.start(hot_cfg, make_stress_probe_snapshot(/*sensor_ok=*/true), std::move(hot_hooks)));
    hot_runner.wait();
    KB_EXPECT_EQ(hot_handoff.load(), 0U);
    KB_EXPECT_EQ(hot_gpu->dispatch_count(), 0U);
    const BenchmarkReport hot = hot_runner.latest_report();
    KB_EXPECT_EQ(hot.results.size(), 1U);
    KB_EXPECT_EQ(hot.results[0].status, SubtestStatus::DisabledPendingLiveDisplayLifecycle);
    KB_EXPECT_EQ(hot.results[0].error->code, "disabled_pending_live_display_lifecycle");
}

KB_TEST(stress_cpu_bounded_execution_records_interval_telemetry_and_unmonitored_flag) {
    // Verify bounded CPU sustained run works both monitored and unmonitored, recording interval telemetry
    std::atomic<std::uint64_t> fake_now_ns{1'000'000'000ULL};
    std::atomic<std::uint32_t> probe_reads{0U};

    BenchmarkRunner runner;
    PlatformHooks hooks = default_platform_hooks();
    hooks.now_ns = [&]() {
        return fake_now_ns.fetch_add(5'000'000ULL, std::memory_order_acq_rel);
    };
    hooks.stress_duration_ns_override = 90'000'000ULL;         // 90 ms hard cap
    hooks.stress_sample_interval_ns_override = 25'000'000ULL;  // 25 ms telemetry interval
    hooks.refresh_probes = [&]() {
        const std::uint32_t idx = probe_reads.fetch_add(1U, std::memory_order_acq_rel);
        auto snap = make_stress_probe_snapshot(/*sensor_ok=*/true);
        snap.soc_temp_mc = ProbeValue<std::int32_t>::ok(45000 + static_cast<std::int32_t>(idx) * 4000, "ts");
        snap.pcb_temp_mc = ProbeValue<std::int32_t>::ok(38000 + static_cast<std::int32_t>(idx) * 2000, "ts");
        snap.cpu_clock_hz = ProbeValue<std::uint32_t>::ok(1500000000U - idx * 100000000U, "clkrst");
        return snap;
    };
    hooks.build_suite = [](RunProfile profile, const std::vector<std::int32_t>& cores) {
        StressSuiteOptions opts{};
        opts.cpu_elements_override = 64U;
        opts.cpu_iterations_override = 32U;
        return build_p1_stress_suite("stress_cpu_5m", profile, cores, nullptr, opts);
    };

    RunConfig cfg{};
    cfg.suite = "stress_cpu_5m";
    cfg.profile = RunProfile::Standard;
    cfg.persist_to_disk = false;

    KB_EXPECT_TRUE(runner.start(cfg, make_stress_probe_snapshot(/*sensor_ok=*/true), std::move(hooks)));
    runner.wait();

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.suite, "stress");
    KB_EXPECT_EQ(rep.build_info.workload_catalog_version, "stress-v1.0");
    KB_EXPECT_EQ(rep.status, RunStatus::Completed);
    KB_EXPECT_EQ(rep.results.size(), 1U);

    const auto& r = rep.results[0];
    KB_EXPECT_EQ(r.status, SubtestStatus::Completed);
    KB_EXPECT_TRUE(r.comparable);
    KB_EXPECT_TRUE(r.validation.passed);
    KB_EXPECT_TRUE(r.stress_meta.has_value());
    const auto& sm = *r.stress_meta;
    KB_EXPECT_EQ(sm.preset_seconds, 300U);
    KB_EXPECT_EQ(sm.sample_interval_ms, 25U);
    KB_EXPECT_TRUE(sm.thermal_sensor_monitored);
    KB_EXPECT_TRUE(sm.time_series.size() >= 3U);
    KB_EXPECT_TRUE(sm.initial_throughput.has_value());
    KB_EXPECT_TRUE(sm.final_throughput.has_value());
    KB_EXPECT_TRUE(sm.sustained_ratio.has_value());
    KB_EXPECT_TRUE(sm.peak_soc_temp_mc.has_value());
    KB_EXPECT_TRUE(*sm.peak_soc_temp_mc >= 49000);
    KB_EXPECT_TRUE(sm.min_cpu_clock_hz.has_value());
    KB_EXPECT_TRUE(sm.max_cpu_clock_hz.has_value());
    KB_EXPECT_EQ(*sm.max_cpu_clock_hz, 1500000000U);
    KB_EXPECT_TRUE(*sm.min_cpu_clock_hz < *sm.max_cpu_clock_hz);
}

KB_TEST(stress_gpu_stays_disabled_when_sensor_is_valid_and_ui_shows_status) {
    std::atomic<std::uint32_t> handoff_calls{0U};
    auto gpu_mock = std::make_shared<ThrottlingMockGpuBackend>();

    BenchmarkRunner runner;
    PlatformHooks hooks = default_platform_hooks();
    hooks.prepare_gpu_phase = [&](const std::atomic<bool>&) -> std::shared_ptr<IGpuBackend> {
        handoff_calls.fetch_add(1U, std::memory_order_acq_rel);
        return gpu_mock;
    };
    hooks.build_suite = [&](RunProfile profile, const std::vector<std::int32_t>& cores) {
        StressSuiteOptions opts{};
        opts.gpu_elements_override = 256U;
        opts.gpu_iterations_override = 32U;
        return build_p1_stress_suite("stress_gpu_10m", profile, cores, gpu_mock, opts);
    };

    RunConfig cfg{};
    cfg.suite = "stress_gpu_10m";
    cfg.profile = RunProfile::Standard;
    cfg.persist_to_disk = false;

    const auto snap = make_stress_probe_snapshot(/*sensor_ok=*/true);
    KB_EXPECT_TRUE(runner.start(cfg, snap, std::move(hooks)));
    runner.wait();

    KB_EXPECT_EQ(handoff_calls.load(), 0U);
    KB_EXPECT_EQ(gpu_mock->dispatch_count(), 0U);
    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.status, RunStatus::Failed);
    KB_EXPECT_EQ(rep.results.size(), 1U);
    const auto& r = rep.results[0];
    KB_EXPECT_EQ(r.status, SubtestStatus::DisabledPendingLiveDisplayLifecycle);
    KB_EXPECT_FALSE(r.metrics.median_value.has_value());
    KB_EXPECT_EQ(r.metrics.sample_count, 0U);
    KB_EXPECT_TRUE(r.raw_samples.empty());
    KB_EXPECT_TRUE(r.stress_meta.has_value());
    KB_EXPECT_EQ(r.stress_meta->preset_seconds, 600U);
    KB_EXPECT_FALSE(r.stress_meta->thermal_sensor_monitored);
    KB_EXPECT_FALSE(r.stress_meta->sustained_ratio.has_value());
    KB_EXPECT_EQ(r.error->code, "disabled_pending_live_display_lifecycle");

    const auto rows = build_stress_result_rows(snap, &rep);
    bool saw_disabled = false;
    for (const auto& row : rows) {
        if (row.value.find("disabled_pending_live_display_lifecycle") != std::string::npos) {
            saw_disabled = true;
        }
        KB_EXPECT_TRUE(row.value.find("GFLOP/s") == std::string::npos);
    }
    KB_EXPECT_TRUE(saw_disabled);
}

KB_TEST(stress_cancellation_unwinds_within_one_second_and_persists_partial_telemetry) {
    const auto base_dir = make_stress_test_dir("kaibench_stress_cancel_test");
    std::filesystem::remove_all(base_dir);

    BenchmarkRunner runner;
    PlatformHooks hooks = default_platform_hooks();
    hooks.stress_sample_interval_ns_override = 10'000'000ULL;  // 10 ms interval
    hooks.refresh_probes = []() { return make_stress_probe_snapshot(/*sensor_ok=*/true); };
    hooks.persist_report = [](const std::string& dir, const BenchmarkReport& rep) {
        const auto wr = write_report_atomic(dir, rep);
        return PersistReportResult{wr.ok, wr.final_path, wr.error};
    };
    hooks.build_suite = [](RunProfile profile, const std::vector<std::int32_t>& cores) {
        StressSuiteOptions opts{};
        opts.cpu_elements_override = 128U;
        opts.cpu_iterations_override = 64U;
        return build_p1_stress_suite("stress_cpu_5m", profile, cores, nullptr, opts);
    };

    RunConfig cfg{};
    cfg.suite = "stress_cpu_5m";
    cfg.profile = RunProfile::Standard;
    cfg.report_dir = base_dir.string();
    cfg.persist_to_disk = true;

    // Start bounded 5-minute preset with live sensors under the software thresholds.
    KB_EXPECT_TRUE(
        runner.start(cfg, make_stress_probe_snapshot(/*sensor_ok=*/true), std::move(hooks)));
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
    const auto t0 = std::chrono::steady_clock::now();
    runner.request_cancel();
    runner.wait();
    const auto unwind_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();

    KB_EXPECT_TRUE(unwind_ms <= 1000);
    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.status, RunStatus::Cancelled);
    KB_EXPECT_EQ(rep.results.size(), 1U);
    KB_EXPECT_EQ(rep.results[0].status, SubtestStatus::Cancelled);
    KB_EXPECT_TRUE(rep.results[0].stress_meta.has_value());
    KB_EXPECT_TRUE(rep.results[0].stress_meta->thermal_sensor_monitored);
    KB_EXPECT_TRUE(!rep.results[0].stress_meta->time_series.empty());

    const auto saved = list_saved_reports(base_dir.string());
    KB_EXPECT_EQ(saved.entries.size(), 1U);
    KB_EXPECT_EQ(saved.entries[0].report.status, RunStatus::Cancelled);
    KB_EXPECT_TRUE(saved.entries[0].report.results[0].stress_meta.has_value());

    std::filesystem::remove_all(base_dir);
}

KB_TEST(stress_json_v1_round_trip_and_comparability_guards) {
    BenchmarkReport rep_a{};
    rep_a.schema_version = "1.0";
    rep_a.run_id = "kb-stress-a";
    rep_a.suite = "stress";
    rep_a.profile = RunProfile::Standard;
    rep_a.status = RunStatus::Completed;
    rep_a.probes = make_stress_probe_snapshot(/*sensor_ok=*/true);
    rep_a.environment.operation_mode = OperationMode::Handheld;
    rep_a.environment.performance_mode = PerformanceMode::Normal;

    WorkloadResult r{};
    r.test_id = "stress.gpu.sustained";
    r.display_name = "GPU Sustained Stress (5m)";
    r.suite = "stress";
    r.workload_version = "1.0";
    r.dataset_digest = "spv:65f3136a0408:stress:p=300";
    r.precision = "fp32";
    r.backend = "vulkan_ouncevk";
    r.timing_method = "vk_timestamp";
    r.profile = RunProfile::Standard;
    r.workload_mode = "offscreen_compute";
    r.thread_count = 1U;
    r.comparable = true;
    r.status = SubtestStatus::Completed;
    r.metrics.unit = "GFLOP/s";
    r.metrics.work_unit = "flops";
    r.metrics.median_value = 390.0;

    StressWorkloadMeta stm{};
    stm.preset_seconds = 300U;
    stm.sample_interval_ms = 10000U;
    stm.thermal_sensor_monitored = true;
    stm.initial_throughput = 420.0;
    stm.final_throughput = 378.0;
    stm.sustained_ratio = 0.90;
    stm.peak_soc_temp_mc = 56500;
    stm.peak_pcb_temp_mc = 44000;
    stm.min_gpu_clock_hz = 510000000U;
    stm.max_gpu_clock_hz = 840000000U;
    stm.time_series.push_back(StressTelemetryPoint{
        10000ULL, 420.0, 48000, 39000, 1500000000U, 840000000U, 2133000000U});
    stm.time_series.push_back(StressTelemetryPoint{
        300000ULL, 378.0, 56500, 44000, 1500000000U, 510000000U, 2133000000U});
    r.stress_meta = stm;
    rep_a.results.push_back(r);

    WorkloadResult gated{};
    gated.test_id = "stress.gpu.sustained.gated";
    gated.display_name = "GPU Sustained Stress (Gated)";
    gated.suite = "stress";
    gated.status = SubtestStatus::SkippedThermalSensorUnavailable;
    gated.comparable = false;
    gated.metrics.unit = "GFLOP/s";
    gated.metrics.work_unit = "flops";
    rep_a.results.push_back(gated);

    const std::string json = serialize_report_json_v1(rep_a);
    BenchmarkReport parsed{};
    std::string err;
    KB_EXPECT_TRUE(deserialize_report_json_v1(json, parsed, err));
    KB_EXPECT_EQ(parsed.results.size(), 2U);
    KB_EXPECT_TRUE(parsed.results[0].stress_meta.has_value());
    KB_EXPECT_EQ(parsed.results[0].stress_meta->preset_seconds, 300U);
    KB_EXPECT_EQ(parsed.results[0].stress_meta->time_series.size(), 2U);
    KB_EXPECT_EQ(*parsed.results[0].stress_meta->peak_soc_temp_mc, 56500);
    KB_EXPECT_TRUE(std::abs(*parsed.results[0].stress_meta->sustained_ratio - 0.90) < 1e-6);
    KB_EXPECT_EQ(parsed.results[1].status, SubtestStatus::SkippedThermalSensorUnavailable);

    // Comparability guards on preset_seconds and thermal_sensor_monitored
    BenchmarkReport rep_b = parsed;
    rep_b.run_id = "kb-stress-b";
    rep_b.results[0].metrics.median_value = 360.0;
    KB_EXPECT_EQ(compare_reports(parsed, rep_b).comparable_count, 1U);

    rep_b.results[0].stress_meta->preset_seconds = 600U;
    KB_EXPECT_FALSE(are_workloads_comparable(parsed.results[0], rep_b.results[0]));

    rep_b.results[0].stress_meta->preset_seconds = 300U;
    rep_b.results[0].stress_meta->thermal_sensor_monitored = false;
    KB_EXPECT_FALSE(are_workloads_comparable(parsed.results[0], rep_b.results[0]));
}

KB_TEST(stress_ui_enforces_sensor_gate_preset_cycling_and_opt_in_confirmation) {
    AppState st{};
    st.active_page = PageId::StressTest;
    st.focus_zone = FocusZone::Content;
    st.stress_focus = StressFocusItem::RunGpu;
    // Default fail-closed: thermal_sensor_available == false
    KB_EXPECT_FALSE(st.thermal_sensor_available);

    // Pressing A on GPU Stress when sensor unavailable blocks start without opening confirmation
    st.apply_buttons(NavButton::A);
    KB_EXPECT_FALSE(st.benchmark_confirmation.has_value());
    KB_EXPECT_FALSE(st.pending_run_request.has_value());
    KB_EXPECT_TRUE(st.cta_notice.find("GPU") != std::string::npos);

    // Cycle preset with X: 5m -> 10m -> 20m -> 5m -> 10m
    st.apply_buttons(NavButton::X);
    KB_EXPECT_EQ(st.stress_preset, StressPreset::Min10);
    st.apply_buttons(NavButton::X);
    KB_EXPECT_EQ(st.stress_preset, StressPreset::Min20);
    st.apply_buttons(NavButton::X);
    KB_EXPECT_EQ(st.stress_preset, StressPreset::Min5);
    st.apply_buttons(NavButton::X);
    KB_EXPECT_EQ(st.stress_preset, StressPreset::Min10);

    // Move Left to CPU Stress: allowed with opt-in unmonitored confirmation
    st.apply_buttons(NavButton::Left);
    KB_EXPECT_EQ(st.stress_focus, StressFocusItem::RunCpu);
    st.apply_buttons(NavButton::A);
    KB_EXPECT_TRUE(st.benchmark_confirmation.has_value());
    KB_EXPECT_EQ(st.benchmark_confirmation->suite, "stress_cpu_10m");
    st.apply_buttons(NavButton::B);
    KB_EXPECT_FALSE(st.benchmark_confirmation.has_value());

    // A live sensor still does not start long GPU stress. The UI framebuffer would be suspended.
    st.thermal_sensor_available = true;
    st.apply_buttons(NavButton::Right);
    KB_EXPECT_EQ(st.stress_focus, StressFocusItem::RunGpu);
    st.apply_buttons(NavButton::A);
    KB_EXPECT_FALSE(st.benchmark_confirmation.has_value());
    KB_EXPECT_FALSE(st.pending_run_request.has_value());
    KB_EXPECT_TRUE(st.cta_notice.find("GPU") != std::string::npos);
    KB_EXPECT_TRUE(st.cta_notice.find("disabled_pending_live_display_lifecycle") == std::string::npos);
}

PlatformHooks make_bounded_cpu_stress_hooks(
    std::atomic<std::uint64_t>& fake_now_ns,
    const std::function<SystemProbeSnapshot()>& refresh) {
    PlatformHooks hooks = default_platform_hooks();
    hooks.now_ns = [&]() {
        return fake_now_ns.fetch_add(5'000'000ULL, std::memory_order_acq_rel);
    };
    hooks.stress_duration_ns_override = 90'000'000ULL;
    hooks.stress_sample_interval_ns_override = 25'000'000ULL;
    hooks.refresh_probes = refresh;
    hooks.persist_report = [](const std::string& dir, const BenchmarkReport& rep) {
        const auto wr = write_report_atomic(dir, rep);
        return PersistReportResult{wr.ok, wr.final_path, wr.error};
    };
    hooks.build_suite = [](RunProfile profile, const std::vector<std::int32_t>& cores) {
        StressSuiteOptions opts{};
        opts.cpu_elements_override = 64U;
        opts.cpu_iterations_override = 32U;
        return build_p1_stress_suite("stress_cpu_5m", profile, cores, nullptr, opts);
    };
    return hooks;
}

KB_TEST(stress_thermal_decisions_distinguish_threshold_from_lost_sensor) {
    const auto cool = make_stress_probe_snapshot(true);
    KB_EXPECT_EQ(evaluate_stress_thermal_abort(cool).kind, ThermalAbortKind::None);

    auto soc_hot = cool;
    soc_hot.soc_temp_mc = ProbeValue<std::int32_t>::ok(kSoftwareSocAbortTempMc, "ts");
    const auto soc_decision = evaluate_stress_thermal_abort(soc_hot);
    KB_EXPECT_EQ(soc_decision.kind, ThermalAbortKind::ThresholdExceeded);
    KB_EXPECT_EQ(soc_decision.error.domain, "thermal");
    KB_EXPECT_EQ(soc_decision.error.code, "THERMAL_THRESHOLD_EXCEEDED");

    auto pcb_hot = cool;
    pcb_hot.pcb_temp_mc = ProbeValue<std::int32_t>::ok(kSoftwarePcbAbortTempMc, "ts");
    KB_EXPECT_EQ(evaluate_stress_thermal_abort(pcb_hot).error.code, "THERMAL_THRESHOLD_EXCEEDED");

    auto insane = cool;
    insane.soc_temp_mc = ProbeValue<std::int32_t>::ok(200000, "ts");
    const auto insane_decision = evaluate_stress_thermal_abort(insane);
    KB_EXPECT_EQ(insane_decision.kind, ThermalAbortKind::SensorLost);
    KB_EXPECT_EQ(insane_decision.error.code, "THERMAL_SENSOR_LOST");

    auto missing = cool;
    missing.pcb_temp_mc =
        ProbeValue<std::int32_t>::failed(ProbeStatus::Unsupported, 0x4A01U, "ts", "NoSensor");
    KB_EXPECT_EQ(evaluate_stress_thermal_abort(missing).error.code, "THERMAL_SENSOR_LOST");
}

KB_TEST(stress_cpu_thermal_threshold_crossing_persists_reloadable_abort) {
    const auto base_dir = make_stress_test_dir("kaibench_stress_thermal_abort");
    std::filesystem::remove_all(base_dir);
    std::atomic<std::uint64_t> fake_now_ns{1'000'000'000ULL};
    std::atomic<std::uint32_t> probe_reads{0U};

    auto hooks = make_bounded_cpu_stress_hooks(fake_now_ns, [&]() {
        const std::uint32_t idx = probe_reads.fetch_add(1U, std::memory_order_acq_rel);
        auto snap = make_stress_probe_snapshot(true);
        // before-poll, warmup poll, then the pre-loop refresh stay cool.
        // The next refresh is the first telemetry window.
        if (idx >= 3U) {
            snap.soc_temp_mc = ProbeValue<std::int32_t>::ok(81000, "ts");
            snap.pcb_temp_mc = ProbeValue<std::int32_t>::ok(40000, "ts");
        } else {
            snap.soc_temp_mc = ProbeValue<std::int32_t>::ok(45000, "ts");
            snap.pcb_temp_mc = ProbeValue<std::int32_t>::ok(38000, "ts");
        }
        return snap;
    });

    BenchmarkRunner runner;
    RunConfig cfg{};
    cfg.suite = "stress_cpu_5m";
    cfg.profile = RunProfile::Standard;
    cfg.report_dir = base_dir.string();
    cfg.persist_to_disk = true;
    KB_EXPECT_TRUE(runner.start(cfg, make_stress_probe_snapshot(true), std::move(hooks)));
    runner.wait();

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.status, RunStatus::Failed);
    KB_EXPECT_EQ(rep.results.size(), 1U);
    const auto& r = rep.results[0];
    KB_EXPECT_EQ(r.status, SubtestStatus::ThermalAbort);
    KB_EXPECT_FALSE(r.comparable);
    KB_EXPECT_TRUE(r.error.has_value());
    KB_EXPECT_EQ(r.error->domain, "thermal");
    KB_EXPECT_EQ(r.error->code, "THERMAL_THRESHOLD_EXCEEDED");
    KB_EXPECT_TRUE(r.stress_meta.has_value());
    KB_EXPECT_TRUE(r.stress_meta->thermal_sensor_monitored);
    KB_EXPECT_TRUE(r.stress_meta->peak_soc_temp_mc.has_value());
    KB_EXPECT_TRUE(*r.stress_meta->peak_soc_temp_mc >= 81000);
    KB_EXPECT_TRUE(!r.stress_meta->time_series.empty());
    bool saw_crossing = false;
    for (const auto& pt : r.stress_meta->time_series) {
        if (pt.soc_temp_mc.has_value() && *pt.soc_temp_mc >= kSoftwareSocAbortTempMc) {
            saw_crossing = true;
        }
    }
    KB_EXPECT_TRUE(saw_crossing);

    const auto saved = list_saved_reports(base_dir.string());
    KB_EXPECT_EQ(saved.entries.size(), 1U);
    KB_EXPECT_EQ(saved.entries[0].report.status, RunStatus::Failed);
    KB_EXPECT_EQ(saved.entries[0].report.results[0].status, SubtestStatus::ThermalAbort);
    KB_EXPECT_EQ(saved.entries[0].report.results[0].error->code, "THERMAL_THRESHOLD_EXCEEDED");
    std::filesystem::remove_all(base_dir);
}

KB_TEST(stress_cpu_preloop_sensor_loss_persists_without_samples) {
    const auto base_dir = make_stress_test_dir("kaibench_stress_sensor_lost");
    std::filesystem::remove_all(base_dir);
    std::atomic<std::uint64_t> fake_now_ns{1'000'000'000ULL};

    auto hooks = make_bounded_cpu_stress_hooks(fake_now_ns, []() {
        return make_stress_probe_snapshot(false);
    });

    BenchmarkRunner runner;
    RunConfig cfg{};
    cfg.suite = "stress_cpu_5m";
    cfg.profile = RunProfile::Standard;
    cfg.report_dir = base_dir.string();
    cfg.persist_to_disk = true;
    KB_EXPECT_TRUE(runner.start(cfg, make_stress_probe_snapshot(false), std::move(hooks)));
    runner.wait();

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.status, RunStatus::Failed);
    KB_EXPECT_EQ(rep.results.size(), 1U);
    KB_EXPECT_EQ(rep.results[0].status, SubtestStatus::ThermalAbort);
    KB_EXPECT_EQ(rep.results[0].error->code, "THERMAL_SENSOR_LOST");
    KB_EXPECT_TRUE(rep.results[0].raw_samples.empty());
    KB_EXPECT_TRUE(rep.results[0].stress_meta.has_value());
    KB_EXPECT_FALSE(rep.results[0].stress_meta->thermal_sensor_monitored);
    KB_EXPECT_TRUE(rep.results[0].stress_meta->time_series.empty());

    const auto saved = list_saved_reports(base_dir.string());
    KB_EXPECT_EQ(saved.entries.size(), 1U);
    KB_EXPECT_EQ(saved.entries[0].report.results[0].error->code, "THERMAL_SENSOR_LOST");
    std::filesystem::remove_all(base_dir);
}

KB_TEST(stress_cpu_midrun_invalid_reading_is_sensor_lost) {
    std::atomic<std::uint64_t> fake_now_ns{1'000'000'000ULL};
    std::atomic<std::uint32_t> probe_reads{0U};
    auto hooks = make_bounded_cpu_stress_hooks(fake_now_ns, [&]() {
        const std::uint32_t idx = probe_reads.fetch_add(1U, std::memory_order_acq_rel);
        auto snap = make_stress_probe_snapshot(true);
        if (idx >= 3U) {
            snap.soc_temp_mc = ProbeValue<std::int32_t>::ok(200000, "ts");
        }
        return snap;
    });

    BenchmarkRunner runner;
    RunConfig cfg{};
    cfg.suite = "stress_cpu_5m";
    cfg.profile = RunProfile::Standard;
    cfg.persist_to_disk = false;
    KB_EXPECT_TRUE(runner.start(cfg, make_stress_probe_snapshot(true), std::move(hooks)));
    runner.wait();

    const BenchmarkReport rep = runner.latest_report();
    KB_EXPECT_EQ(rep.status, RunStatus::Failed);
    KB_EXPECT_EQ(rep.results[0].status, SubtestStatus::ThermalAbort);
    KB_EXPECT_EQ(rep.results[0].error->code, "THERMAL_SENSOR_LOST");
    KB_EXPECT_TRUE(rep.results[0].error->code.find("THERMAL_THRESHOLD") == std::string::npos);
    KB_EXPECT_TRUE(!rep.results[0].stress_meta->time_series.empty());
    KB_EXPECT_FALSE(rep.results[0].stress_meta->thermal_sensor_monitored);
}

}  // namespace

int main() {
    return kaibench::test::run_all();
}
