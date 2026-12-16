#include "test_runner.hpp"
#include "bench/cpu_workloads.hpp"
#include "bench/gpu_workloads.hpp"
#include "bench/memory_workloads.hpp"
#include "bench/runner.hpp"
#include "gpu/vulkan_backend.hpp"
#include "i18n/language.hpp"
#include "report/json_v1.hpp"
#include "report/report_store.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <string_view>

namespace {

using namespace kaibench::bench;
using namespace kaibench::platform;
using namespace kaibench::report;

BenchmarkReport make_sample_report() {
    BenchmarkReport rep{};
    rep.schema_version = "1.0";
    rep.run_id = "kb-20261127-0001";
    rep.suite = "full";
    rep.profile = RunProfile::Standard;
    rep.status = RunStatus::Cancelled;
    rep.created_at_utc = "2026-11-27T00:00:00Z";
    rep.created_at_epoch_s = 1795737600ULL;
    rep.started_at_ns = 1000000000ULL;
    rep.finished_at_ns = 2500000000ULL;

    rep.build_info.target = "ns2";
    rep.build_info.compiler = "GCC 15.2.0";
    rep.build_info.isa_flags = "-mcpu=cortex-a78c+crypto";
    rep.build_info.optimization_flags = "-O2";
    rep.build_info.zstd_version = "1.5.7";
    rep.build_info.libounce_version = "libounce-test";
    rep.build_info.ouncevk_version = "ouncevk-test";

    rep.probes.program_id = ProbeValue<std::uint64_t>::ok(0x0400000000010000ULL, "svcGetInfo");
    rep.probes.hos_version_raw = (20U << 16U);
    rep.probes.hos_is_kaihen = true;
    rep.probes.kaihen_status = ProbeValue<KaihenHenInfo>::ok(
        KaihenHenInfo{123ULL, 1U, 0U, std::string("kaiHEN-1.0"), true}, "kaihen");
    rep.probes.firmware_version = ProbeValue<std::string>::ok("20.0.0", "setsysGetFirmwareVersion");
    rep.probes.total_memory_bytes = ProbeValue<std::uint64_t>::ok(4ULL * 1024ULL * 1024ULL * 1024ULL, "svcGetInfo");
    rep.probes.used_memory_bytes = ProbeValue<std::uint64_t>::ok(256ULL * 1024ULL * 1024ULL, "svcGetInfo");
    rep.probes.remaining_memory_bytes = ProbeValue<std::uint64_t>::ok(3840ULL * 1024ULL * 1024ULL, "svcGetInfo");
    rep.probes.allocator_used_bytes = ProbeValue<std::uint64_t>::ok(64ULL * 1024ULL * 1024ULL, "mallinfo");
    rep.probes.allocator_largest_free_block_bytes = ProbeValue<std::uint64_t>::ok(512ULL * 1024ULL * 1024ULL, "mallinfo");
    rep.probes.display_scaling = DisplayScalingInfo{1920U, 1080U, 1280U, 720U, true,
                                                    DisplayScalingMode::Upscaled720pTo1080p, "appletGetDisplayResolution"};
    rep.probes.allowed_core_mask = ProbeValue<std::uint64_t>::ok(0x3FULL, "svcGetInfo");
    rep.probes.observed_processor_id = ProbeValue<std::uint32_t>::ok(0U, "svcGetCurrentProcessorNumber");
    rep.probes.tick_freq_hz = ProbeValue<std::uint64_t>::ok(31250000ULL, "armGetSystemTickFreq");
    rep.probes.cpu_clock_hz = ProbeValue<std::uint32_t>::ok(1020000000U, "clkrst");
    rep.probes.soc_temp_mc = ProbeValue<std::int32_t>::failed(
        ProbeStatus::Unsupported, 0x4A01U, "tsSessionGetTemperature", "Unsupported sensor");
    rep.probes.operation_mode = ProbeValue<OperationMode>::ok(OperationMode::Handheld, "appletGetOperationMode");
    rep.probes.performance_mode = ProbeValue<PerformanceMode>::ok(PerformanceMode::Normal, "apmGetPerformanceMode");
    rep.probes.launch_context = classify_launch_context(rep.probes);
    rep.probes.launch_context.program_id_classification = "retail_app";
    rep.probes.launch_context.runtime_policy.permitted_core_count = 6U;
    rep.probes.launch_context.runtime_policy.summary = "6 cores permitted";

    rep.environment.operation_mode = OperationMode::Handheld;
    rep.environment.performance_mode = PerformanceMode::Normal;
    rep.environment.performance_config = 0x00020001U;
    rep.environment.hos_version = "20.0.0";
    rep.environment.firmware_version = "20.0.0";
    rep.environment.allowed_core_mask = "0x000000000000003F";
    rep.environment.permitted_cores = {0, 1, 2, 3, 4, 5};
    rep.environment.environment_changed = false;

    // 1. Completed subtest
    WorkloadResult completed{};
    completed.test_id = "cpu.fp32.single";
    completed.display_name = "Scalar FP32 FMA (1T)";
    completed.workload_version = "1.0";
    completed.dataset_digest = "deadbeef";
    completed.precision = "fp32";
    completed.backend = "scalar";
    completed.timing_method = "arm_cntpct";
    completed.profile = RunProfile::Standard;
    completed.workload_mode = "single_core";
    completed.thread_count = 1U;
    completed.target_core = 0;
    completed.comparable = true;
    completed.status = SubtestStatus::Completed;
    completed.required_bytes = 4096ULL;
    completed.available_bytes = 512ULL * 1024ULL * 1024ULL;
    completed.metrics.unit = "GFLOP/s";
    completed.metrics.median_value = 3.5;
    completed.metrics.mean_value = 3.5;
    completed.metrics.stddev_value = 0.1;
    completed.metrics.cv_percent = 2.857;
    completed.metrics.min_value = 3.4;
    completed.metrics.max_value = 3.6;
    completed.metrics.median_duration_ns = 10000000ULL;
    completed.metrics.total_duration_ns = 30000000ULL;
    completed.metrics.work_count = 35000000ULL;
    completed.metrics.work_unit = "flops";
    completed.metrics.warmup_count = 2U;
    completed.metrics.sample_count = 3U;
    completed.raw_samples = {
        {10294118ULL, 3.4, 0, 0},
        {10000000ULL, 3.5, 0, 0},
        {9722222ULL, 3.6, 0, 0},
    };
    completed.validation = ValidationReport{true, true, "0x1234", "0x1234", "within tolerance"};
    completed.affinity = AffinityReport{true, true, {0}, {0}, false, std::nullopt};
    rep.results.push_back(completed);

    // 2. Low-memory skipped subtest + ensure NaN is never emitted
    WorkloadResult skipped{};
    skipped.test_id = "cpu.zstd.compress.single";
    skipped.display_name = "Zstd Compress (1T)";
    skipped.workload_version = "1.0";
    skipped.dataset_digest = "cafebabe";
    skipped.precision = "bytes";
    skipped.backend = "libzstd";
    skipped.timing_method = "arm_cntpct";
    skipped.profile = RunProfile::Standard;
    skipped.workload_mode = "single_core";
    skipped.thread_count = 1U;
    skipped.comparable = false;
    skipped.status = SubtestStatus::SkippedInsufficientMemory;
    skipped.required_bytes = 64ULL * 1024ULL * 1024ULL;
    skipped.available_bytes = 16ULL * 1024ULL * 1024ULL;
    skipped.metrics.unit = "MiB/s";
    skipped.metrics.median_value = std::numeric_limits<double>::quiet_NaN();
    skipped.metrics.cv_percent = std::numeric_limits<double>::infinity();
    skipped.error = StructuredError{"runner", "SKIPPED_INSUFFICIENT_MEMORY", "Low memory ceiling exceeded", skipped.test_id};
    rep.results.push_back(skipped);

    // 3. Cancelled subtest
    WorkloadResult cancelled{};
    cancelled.test_id = "cpu.matmul.single";
    cancelled.display_name = "Blocked Matmul FP32 (1T)";
    cancelled.workload_version = "1.0";
    cancelled.dataset_digest = "feedface";
    cancelled.precision = "fp32";
    cancelled.backend = "scalar";
    cancelled.timing_method = "arm_cntpct";
    cancelled.profile = RunProfile::Standard;
    cancelled.workload_mode = "single_core";
    cancelled.thread_count = 1U;
    cancelled.comparable = false;
    cancelled.status = SubtestStatus::Cancelled;
    cancelled.metrics.unit = "GFLOP/s";
    cancelled.error = StructuredError{"runner", "CANCELLED", "Cancelled by user", cancelled.test_id};
    rep.results.push_back(cancelled);

    rep.errors.push_back(StructuredError{"horizon_svc", "0x00004A01", "Unsupported sensor", "soc_temp_mc"});
    rep.errors.push_back(*skipped.error);
    rep.errors.push_back(*cancelled.error);

    WorkloadResult mem_lat{};
    mem_lat.test_id = "mem.latency.64k";
    mem_lat.display_name = "Pointer Chase 64 KiB";
    mem_lat.suite = "memory";
    mem_lat.workload_version = "1.0";
    mem_lat.dataset_digest = "sattolo-64k";
    mem_lat.precision = "latency_ns";
    mem_lat.backend = "pointer_chase";
    mem_lat.timing_method = "arm_cntpct";
    mem_lat.profile = RunProfile::Standard;
    mem_lat.workload_mode = "single_core";
    mem_lat.thread_count = 1U;
    mem_lat.comparable = true;
    mem_lat.status = SubtestStatus::Completed;
    mem_lat.required_bytes = 64ULL * 1024ULL;
    mem_lat.metrics.unit = "ns";
    mem_lat.metrics.median_value = 1.25;
    mem_lat.metrics.warmup_count = 2U;
    mem_lat.metrics.sample_count = 1U;
    mem_lat.raw_samples = {{2500000ULL, 1.25, 0, 0, 2600000ULL, 100000ULL}};
    mem_lat.validation = ValidationReport{true, true, "0", "0", "verified"};
    MemoryWorkloadMeta mm{};
    mm.working_set_bytes = 64ULL * 1024ULL;
    mm.alignment_bytes = 64U;
    mm.access_pattern = "dependent_random_chase";
    mm.regime_hint = "sweep_point";
    mm.payload_bytes_per_sample = 0ULL;
    mm.bus_traffic_bytes_per_sample = 0ULL;
    mm.logical_rw_bytes_per_sample = 128ULL;
    mm.traffic_accounting_model = "logical_payload_only";
    mm.steps_per_sample = 2000000ULL;
    mm.control_loop_ns = 100000ULL;
    mm.raw_median_batch_ns = 2600000ULL;
    mm.net_median_batch_ns = 2500000ULL;
    mm.min_timer_resolution_ns = 32ULL;
    mem_lat.memory_meta = mm;
    mem_lat.affinity.pin_supported = true;
    mem_lat.affinity.verified = true;
    mem_lat.affinity.worker_observations.push_back(WorkerAffinityObservation{
        0U, 0, 0U, 0U, true, true, true, false, std::nullopt});
    rep.results.push_back(mem_lat);

    rep.inferences.push_back(CacheTransitionInference{
        "cache_regime_transition_1",
        64ULL * 1024ULL,
        128ULL * 1024ULL,
        1.25,
        3.8,
        3.04,
        "Inferred transition 64 KiB (1.25 ns) -> 128 KiB (3.80 ns, 3.04x)",
    });
    return rep;
}

KB_TEST(json_v1_contains_required_top_level_fields_and_never_emits_nan_or_inf) {
    const BenchmarkReport rep = make_sample_report();
    const std::string json = serialize_report_json_v1(rep);

    KB_EXPECT_TRUE(json.find("\"schema_version\":\"1.0\"") != std::string::npos ||
                   json.find("\"schema_version\": \"1.0\"") != std::string::npos);
    for (const char* key : {"\"run_id\"",
                            "\"profile\"",
                            "\"status\"",
                            "\"build_info\"",
                            "\"environment\"",
                            "\"launch_context\"",
                            "\"probes\"",
                            "\"results\"",
                            "\"errors\""}) {
        KB_EXPECT_TRUE(json.find(key) != std::string::npos);
    }

    // Must never emit NaN or Infinity
    KB_EXPECT_TRUE(json.find("NaN") == std::string::npos);
    KB_EXPECT_TRUE(json.find("nan") == std::string::npos);
    KB_EXPECT_TRUE(json.find("Infinity") == std::string::npos);
    KB_EXPECT_TRUE(json.find("inf") == std::string::npos ||
                   json.find("\"build_info\"") != std::string::npos);  // avoid false positive on build_info
    KB_EXPECT_TRUE(json.find(":inf") == std::string::npos);
    KB_EXPECT_TRUE(json.find(": inf") == std::string::npos);

    // Canonical units and explicit skipped/cancelled status
    KB_EXPECT_TRUE(json.find("\"GFLOP/s\"") != std::string::npos);
    KB_EXPECT_TRUE(json.find("\"MiB/s\"") != std::string::npos);
    KB_EXPECT_TRUE(json.find("\"SKIPPED_INSUFFICIENT_MEMORY\"") != std::string::npos);
    KB_EXPECT_TRUE(json.find("\"CANCELLED\"") != std::string::npos);
    KB_EXPECT_TRUE(json.find("\"mC\"") != std::string::npos);
    KB_EXPECT_TRUE(json.find("\"Hz\"") != std::string::npos);
    KB_EXPECT_TRUE(json.find("\"bytes\"") != std::string::npos);
}

KB_TEST(json_v1_round_trips_report_and_atomic_writer_leaves_no_tmp_files) {
    const BenchmarkReport orig = make_sample_report();
    const std::string json = serialize_report_json_v1(orig);

    BenchmarkReport parsed{};
    std::string parse_err;
    KB_EXPECT_TRUE(deserialize_report_json_v1(json, parsed, parse_err));
    KB_EXPECT_EQ(parsed.schema_version, "1.0");
    KB_EXPECT_EQ(parsed.run_id, orig.run_id);
    KB_EXPECT_EQ(parsed.profile, orig.profile);
    KB_EXPECT_EQ(parsed.status, RunStatus::Cancelled);
    KB_EXPECT_EQ(parsed.build_info.zstd_version, "1.5.7");
    KB_EXPECT_EQ(parsed.build_info.libounce_version, "libounce-test");
    KB_EXPECT_EQ(parsed.build_info.ouncevk_version, "ouncevk-test");
    KB_EXPECT_EQ(parsed.environment.performance_config, std::optional<std::uint32_t>(0x00020001U));
    KB_EXPECT_EQ(parsed.probes.launch_context.kind, LaunchContextKind::Ns2Native);
    KB_EXPECT_EQ(parsed.probes.launch_context.program_id_classification, "retail_app");
    KB_EXPECT_EQ(parsed.probes.launch_context.runtime_policy.permitted_core_count, 6U);
    KB_EXPECT_TRUE(parsed.probes.kaihen_status.ok());
    KB_EXPECT_EQ(parsed.probes.kaihen_status.value->build_identity, std::optional<std::string>("kaiHEN-1.0"));
    KB_EXPECT_TRUE(parsed.probes.remaining_memory_bytes.ok());
    KB_EXPECT_EQ(parsed.probes.display_scaling.mode, DisplayScalingMode::Upscaled720pTo1080p);
    KB_EXPECT_FALSE(parsed.probes.soc_temp_mc.ok());
    KB_EXPECT_EQ(parsed.probes.soc_temp_mc.raw_result, 0x4A01U);
    KB_EXPECT_EQ(parsed.results.size(), 4U);
    KB_EXPECT_TRUE(parsed.results[0].comparable);
    KB_EXPECT_EQ(parsed.results[0].raw_samples.size(), 3U);
    KB_EXPECT_TRUE(std::abs(*parsed.results[0].metrics.median_value - 3.5) < 1e-6);
    KB_EXPECT_EQ(parsed.results[1].status, SubtestStatus::SkippedInsufficientMemory);
    KB_EXPECT_FALSE(parsed.results[1].metrics.median_value.has_value());
    KB_EXPECT_EQ(parsed.results[1].required_bytes, 64ULL * 1024ULL * 1024ULL);
    KB_EXPECT_EQ(*parsed.results[1].available_bytes, 16ULL * 1024ULL * 1024ULL);
    KB_EXPECT_EQ(parsed.results[2].status, SubtestStatus::Cancelled);
    KB_EXPECT_EQ(parsed.results[3].suite, "memory");
    KB_EXPECT_TRUE(parsed.results[3].memory_meta.has_value());
    KB_EXPECT_EQ(parsed.results[3].memory_meta->working_set_bytes, 64ULL * 1024ULL);
    KB_EXPECT_EQ(parsed.results[3].memory_meta->logical_rw_bytes_per_sample, std::optional<std::uint64_t>(128ULL));
    KB_EXPECT_EQ(parsed.results[3].memory_meta->traffic_accounting_model, "logical_payload_only");
    KB_EXPECT_TRUE(parsed.results[3].affinity.pin_supported);
    KB_EXPECT_TRUE(parsed.results[3].affinity.verified);
    KB_EXPECT_EQ(parsed.results[3].affinity.worker_observations.size(), 1U);
    KB_EXPECT_EQ(*parsed.results[3].memory_meta->control_loop_ns, 100000ULL);
    KB_EXPECT_EQ(*parsed.results[3].raw_samples[0].control_loop_ns, 100000ULL);
    KB_EXPECT_EQ(parsed.inferences.size(), 1U);
    KB_EXPECT_EQ(parsed.inferences[0].from_working_set_bytes, 64ULL * 1024ULL);
    KB_EXPECT_EQ(parsed.errors.size(), 3U);

    // Atomic file write + read back
    const auto temp_dir = std::filesystem::temp_directory_path() / "kaibench_json_v1_test";
    std::filesystem::remove_all(temp_dir);

    const WriteReportResult wr = write_report_atomic(temp_dir.string(), orig);
    KB_EXPECT_TRUE(wr.ok);
    KB_EXPECT_TRUE(std::filesystem::exists(wr.final_path));
    KB_EXPECT_FALSE(std::filesystem::exists(wr.final_path + ".tmp"));

    BenchmarkReport disk_parsed{};
    KB_EXPECT_TRUE(read_report_file(wr.final_path, disk_parsed, parse_err));
    KB_EXPECT_EQ(disk_parsed.run_id, orig.run_id);
    KB_EXPECT_EQ(disk_parsed.results.size(), 4U);
    KB_EXPECT_EQ(disk_parsed.inferences.size(), 1U);

    std::filesystem::remove_all(temp_dir);
}

#ifdef KAIBENCH_SOURCE_DIR
KB_TEST(committed_sample_fixtures_parse_and_round_trip_cleanly) {
    namespace i18n = kaibench::i18n;
    struct RestoreLanguage {
        i18n::Language previous = i18n::current_language();
        ~RestoreLanguage() { i18n::set_language(previous); }
    } restore;

    const std::filesystem::path fixtures_dir =
        std::filesystem::path(KAIBENCH_SOURCE_DIR) / "docs" / "verification" / "fixtures";
    KB_EXPECT_TRUE(std::filesystem::exists(fixtures_dir));

    std::size_t count = 0U;
    for (const auto& entry : std::filesystem::directory_iterator(fixtures_dir)) {
        if (entry.path().extension() != ".json") {
            continue;
        }
        ++count;
        BenchmarkReport parsed{};
        std::string err;
        KB_EXPECT_TRUE(read_report_file(entry.path().string(), parsed, err));
        KB_EXPECT_EQ(parsed.schema_version, "1.0");
        KB_EXPECT_EQ(parsed.run_id.rfind("fixture-", 0), 0U);
        KB_EXPECT_TRUE(!parsed.results.empty());

        i18n::set_language(i18n::Language::En);
        const std::string reserialized = serialize_report_json_v1(parsed);
        for (std::size_t i = 0; i < i18n::kLanguageCount; ++i) {
            const auto language = static_cast<i18n::Language>(i);
            i18n::set_language(language);
            if (serialize_report_json_v1(parsed) != reserialized) {
                throw std::runtime_error(entry.path().filename().string() +
                                         ": report changed with UI language " + i18n::language_tag(language));
            }
        }
        i18n::set_language(i18n::Language::En);
        BenchmarkReport round_tripped{};
        KB_EXPECT_TRUE(deserialize_report_json_v1(reserialized, round_tripped, err));
        KB_EXPECT_EQ(round_tripped.run_id, parsed.run_id);
        KB_EXPECT_EQ(round_tripped.status, parsed.status);
        KB_EXPECT_EQ(round_tripped.results.size(), parsed.results.size());

        ReportValidationOptions fixture_opts{};
        fixture_opts.require_real_run_provenance = false;
        fixture_opts.allow_abbreviated_fixture_samples = true;
        KB_EXPECT_TRUE(validate_report_semantics(round_tripped, err, fixture_opts));

        // Synthetic fixtures must be rejected when real-run provenance is required
        ReportValidationOptions real_opts{};
        real_opts.require_real_run_provenance = true;
        KB_EXPECT_FALSE(validate_report_semantics(round_tripped, err, real_opts));
    }
    KB_EXPECT_TRUE(count >= 2U);
}
#endif

KB_TEST(all_p0_workloads_emit_canonical_units_accepted_by_schema) {
    const std::set<std::string> canonical = {
        "ns", "MiB/s", "GFLOP/s", "GOPS", "MTris/s", "MPix/s", "MTex/s", "FPS", "KDraws/s",
    };
    const std::vector<std::int32_t> cores = {0, 1, 2, 3};
    auto gpu_backend = kaibench::gpu::create_default_gpu_backend(kaibench::gpu::VulkanCapabilityReport{});

    for (RunProfile profile : {RunProfile::Quick, RunProfile::Standard}) {
        const auto cpu = build_p0_cpu_suite(profile, cores);
        const auto mem = build_p0_memory_suite(profile, cores);
        const auto gpu = build_p0_gpu_full_suite(profile, gpu_backend, gpu_backend);

        for (const auto& w : cpu) {
            KB_EXPECT_TRUE(canonical.count(w.spec.unit) == 1U);
        }
        for (const auto& w : mem) {
            KB_EXPECT_TRUE(canonical.count(w.spec.unit) == 1U);
        }
        for (const auto& w : gpu) {
            KB_EXPECT_TRUE(canonical.count(w.spec.unit) == 1U);
        }
    }
}

KB_TEST(json_checks_required_fields_number_grammar_and_unicode) {
    BenchmarkReport parsed{};
    std::string error;
    KB_EXPECT_FALSE(deserialize_report_json_v1(R"({"schema_version":"1.0","run_id":"fixture"})", parsed, error));
    BenchmarkReport fixture{};
    fixture.run_id = "fixture";
    auto json = serialize_report_json_v1(fixture);
    const auto replace = [&](std::string_view from, std::string_view to) {
        auto mutated = json;
        const auto pos = mutated.find(from);
        KB_EXPECT_TRUE(pos != std::string::npos);
        mutated.replace(pos, from.size(), to);
        return mutated;
    };
    for (const std::string_view number : {"01", "0.", "1e+", "18446744073709551616", "-9223372036854775809"}) {
        const auto invalid = replace(R"("started_at_ns": 0)", std::string(R"("started_at_ns": )") + std::string(number));
        KB_EXPECT_FALSE(deserialize_report_json_v1(invalid, parsed, error));
    }
    const auto escaped = replace(R"("fixture")", R"("\u03a9\ud83d\ude00")");
    KB_EXPECT_TRUE(deserialize_report_json_v1(escaped, parsed, error));
    KB_EXPECT_EQ(parsed.run_id, "\xCE\xA9\xF0\x9F\x98\x80");
    KB_EXPECT_FALSE(deserialize_report_json_v1(std::string(65, '[') + std::string(65, ']'), parsed, error));
}

SystemProbeSnapshot make_real_test_probes() {
    SystemProbeSnapshot snap{};
    snap.program_id = ProbeValue<std::uint64_t>::ok(0x0400000000010000ULL, "svcGetInfo");
    snap.is_application = ProbeValue<bool>::ok(true, "svcGetInfo");
    snap.hos_version_raw = (20U << 16U);
    snap.hos_is_kaihen = true;
    snap.total_memory_bytes = ProbeValue<std::uint64_t>::ok(4ULL * 1024ULL * 1024ULL * 1024ULL, "svcGetInfo");
    snap.used_memory_bytes = ProbeValue<std::uint64_t>::ok(256ULL * 1024ULL * 1024ULL, "svcGetInfo");
    snap.allowed_core_mask = ProbeValue<std::uint64_t>::ok(0x0FULL, "svcGetInfo");
    snap.observed_processor_id = ProbeValue<std::uint32_t>::ok(0U, "svcGetCurrentProcessorNumber");
    snap.tick_freq_hz = ProbeValue<std::uint64_t>::ok(31250000ULL, "armGetSystemTickFreq");
    snap.operation_mode = ProbeValue<OperationMode>::ok(OperationMode::Handheld, "appletGetOperationMode");
    snap.performance_mode = ProbeValue<PerformanceMode>::ok(PerformanceMode::Normal, "apmGetPerformanceMode");
    snap.vulkan_available = false;
    snap.vk_init_result = -3;
    snap.launch_context = classify_launch_context(snap);
    return snap;
}

std::string run_real_cpu_report_json() {
    BenchmarkRunner runner;
    PlatformHooks hooks = default_platform_hooks();
    RunConfig cfg{RunProfile::Quick, "cpu", "", "", false};
    const auto snap = make_real_test_probes();
    if (!runner.start(cfg, snap, hooks)) {
        throw std::runtime_error("Failed to start real CPU runner");
    }
    runner.wait();
    return serialize_report_json_v1(runner.latest_report());
}

KB_TEST(real_serialized_runner_reports_pass_schema_and_semantic_validation) {
    const std::string json = run_real_cpu_report_json();
    BenchmarkReport parsed{};
    std::string err;
    KB_EXPECT_TRUE(deserialize_report_json_v1(json, parsed, err));

    ReportValidationOptions real_opts{};
    real_opts.require_real_run_provenance = true;
    real_opts.require_profile_sample_floors = true;
    real_opts.require_nonempty_results = true;
    real_opts.allow_abbreviated_fixture_samples = false;
    KB_EXPECT_TRUE(validate_report_semantics(parsed, err, real_opts));
    KB_EXPECT_EQ(parsed.status, RunStatus::Completed);
    KB_EXPECT_FALSE(parsed.results.empty());
    for (const auto& r : parsed.results) {
        KB_EXPECT_EQ(r.raw_samples.size(), r.metrics.sample_count);
    }
}

KB_TEST(json_v1_rejects_malformed_truncated_duplicate_ids_and_semantic_violations) {
    BenchmarkReport parsed{};
    std::string err;

    // 1. Truncated & malformed JSON
    KB_EXPECT_FALSE(deserialize_report_json_v1("", parsed, err));
    KB_EXPECT_FALSE(deserialize_report_json_v1("{\"schema_version\":\"1.0\"", parsed, err));
    KB_EXPECT_FALSE(deserialize_report_json_v1("[]", parsed, err));

    // 2. Duplicate object key rejected
    KB_EXPECT_FALSE(deserialize_report_json_v1(
        R"({"schema_version":"1.0","schema_version":"1.0"})", parsed, err));

    // 3. Duplicate test_id in results[] rejected
    {
        BenchmarkReport rep = make_sample_report();
        rep.results.push_back(rep.results.front());
        const std::string dup_json = serialize_report_json_v1(rep);
        KB_EXPECT_FALSE(deserialize_report_json_v1(dup_json, parsed, err));
    }

    // 4. Semantic violations rejected by validate_report_semantics
    const auto base = [&]() {
        BenchmarkReport r = make_sample_report();
        r.status = RunStatus::Partial;
        r.results[0].metrics.warmup_count = 2U;
        r.results[0].metrics.sample_count = 3U;
        r.results[3].metrics.warmup_count = 2U;
        r.results[3].metrics.sample_count = 1U;
        BenchmarkReport round_tripped{};
        std::string rt_err;
        KB_EXPECT_TRUE(deserialize_report_json_v1(serialize_report_json_v1(r), round_tripped, rt_err));
        return round_tripped;
    };
    {
        auto ok_rep = base();
        ReportValidationOptions opts{};
        opts.require_profile_sample_floors = false;
        KB_EXPECT_TRUE(validate_report_semantics(ok_rep, err, opts));
    }

    // 4a. OK probe with null value
    {
        auto bad = base();
        bad.probes.cpu_clock_hz.status = ProbeStatus::Ok;
        bad.probes.cpu_clock_hz.value.reset();
        KB_EXPECT_FALSE(validate_report_semantics(bad, err));
    }
    // 4b. Failed probe with non-null value
    {
        auto bad = base();
        bad.probes.soc_temp_mc.status = ProbeStatus::Failed;
        bad.probes.soc_temp_mc.value = 0;
        KB_EXPECT_FALSE(validate_report_semantics(bad, err));
    }
    // 4c. COMPLETED subtest with null median_value
    {
        auto bad = base();
        bad.results[0].metrics.median_value.reset();
        KB_EXPECT_FALSE(validate_report_semantics(bad, err));
    }
    // 4d. COMPLETED subtest with mismatched raw_samples.size()
    {
        auto bad = base();
        bad.results[0].raw_samples.pop_back();
        KB_EXPECT_FALSE(validate_report_semantics(bad, err));
    }
    // 4e. Non-COMPLETED subtest marked comparable=true
    {
        auto bad = base();
        bad.results[1].comparable = true;
        KB_EXPECT_FALSE(validate_report_semantics(bad, err));
    }
    // 4f. environment_changed=true with comparable=true result
    {
        auto bad = base();
        bad.environment.environment_changed = true;
        bad.environment.environment_change_notes.push_back("Docked mid-run");
        KB_EXPECT_FALSE(validate_report_semantics(bad, err));
    }
    // 4g. Unknown launch context violation: missing program_id yet kind != Unknown
    {
        auto bad = base();
        bad.probes.program_id = ProbeValue<std::uint64_t>::failed(
            ProbeStatus::Failed, 0xF001U, "svcGetInfo", "Denied");
        bad.probes.launch_context.kind = LaunchContextKind::Ns2Native;
        KB_EXPECT_FALSE(validate_report_semantics(bad, err));
    }
    // 4h. GPU subtest claiming CPU fallback backend
    {
        auto bad = base();
        bad.results[0].suite = "gpu";
        bad.results[0].backend = "scalar";
        KB_EXPECT_FALSE(validate_report_semantics(bad, err));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--dump-real-report") {
        const std::string json = run_real_cpu_report_json();
        std::ofstream ofs(argv[2], std::ios::binary);
        if (!ofs.is_open()) {
            std::fprintf(stderr, "Failed to open output path: %s\n", argv[2]);
            return 2;
        }
        ofs << json;
        return ofs.good() ? 0 : 2;
    }
    return kaibench::test::run_all();
}
