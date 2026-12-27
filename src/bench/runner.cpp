#include "bench/runner.hpp"
#include "bench/gpu_workloads.hpp"
#include "bench/memory_workloads.hpp"
#include "bench/stats.hpp"
#include "bench/storage_workloads.hpp"
#include "bench/stress_workloads.hpp"
#include "compiled_shaders.hpp"

#if defined(KAIBENCH_TARGET_NS2)
#include <switch.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <map>
#include <thread>

namespace kaibench::bench {

namespace {

std::atomic<std::uint64_t> g_run_sequence{0ULL};

std::uint64_t host_steady_now_ns() noexcept {
    const auto tp = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(tp).count());
}

void capture_wall_utc(std::string& iso_out, std::uint64_t& epoch_out) {
    const std::time_t t = std::time(nullptr);
    epoch_out = (t > 0) ? static_cast<std::uint64_t>(t) : 0ULL;
    std::tm tm_utc{};
    gmtime_r(&t, &tm_utc);
    char buf[80];
    std::snprintf(buf,
                  sizeof(buf),
                  "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  tm_utc.tm_year + 1900,
                  tm_utc.tm_mon + 1,
                  tm_utc.tm_mday,
                  tm_utc.tm_hour,
                  tm_utc.tm_min,
                  tm_utc.tm_sec);
    iso_out = buf;
}

std::string build_run_id(std::uint64_t counter, const std::string& report_dir, bool avoid_collision) {
    const std::time_t t = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&t, &tm_utc);
    for (std::uint64_t attempt = 0ULL; attempt < 1000ULL; ++attempt) {
        const std::uint64_t seq = counter + attempt;
        char buf[48];
        std::snprintf(buf,
                      sizeof(buf),
                      "kb-%04d%02d%02d-%02d%02d%02d-%04llu",
                      tm_utc.tm_year + 1900,
                      tm_utc.tm_mon + 1,
                      tm_utc.tm_mday,
                      tm_utc.tm_hour,
                      tm_utc.tm_min,
                      tm_utc.tm_sec,
                      static_cast<unsigned long long>(seq));
        std::string candidate(buf);
        if (!avoid_collision || report_dir.empty()) {
            return candidate;
        }
        std::error_code ec;
        const std::filesystem::path target = std::filesystem::path(report_dir) / (candidate + ".json");
        if (!std::filesystem::exists(target, ec)) {
            return candidate;
        }
    }
    return "kb-run-" + std::to_string(counter);
}

BuildInfo collect_build_info() {
    BuildInfo bi{};
#if defined(KAIBENCH_TARGET_NS2)
    bi.target = "ns2";
    bi.isa_flags = "-mcpu=cortex-a78c+crypto -mtp=soft -ftls-model=local-exec";
#else
    bi.target = "host";
#if defined(__aarch64__)
    bi.isa_flags = "host-aarch64";
#elif defined(__x86_64__)
    bi.isa_flags = "host-x86_64";
#else
    bi.isa_flags = "host-generic";
#endif
#endif

#if defined(__clang__)
    bi.compiler = "Clang " __clang_version__;
#elif defined(__GNUC__)
    bi.compiler = "GCC " __VERSION__;
#else
    bi.compiler = "Unknown C++20";
#endif

#if defined(NDEBUG)
    bi.optimization_flags = "-O2/-O3 (Release)";
#else
    bi.optimization_flags = "Debug/Default";
#endif
    bi.zstd_version = compiled_zstd_version();
    bi.shader_compiler = std::string(gpu::shaders::kShaderCompiler);
    bi.shader_flags = std::string(gpu::shaders::kShaderCompilerFlags);
    bi.shader_catalog_digest = std::string(gpu::shaders::kShaderCatalogSha256);
#if defined(KAIBENCH_TARGET_NS2)
#if defined(KAIBENCH_LIBOUNCE_VERSION)
    bi.libounce_version = KAIBENCH_LIBOUNCE_VERSION;
#else
    bi.libounce_version = "libounce (ns2-sdk)";
#endif
#if defined(KAIBENCH_OUNCEVK_VERSION)
    bi.ouncevk_version = KAIBENCH_OUNCEVK_VERSION;
#else
    bi.ouncevk_version = "ouncevk (ns2-sdk)";
#endif
#else
    bi.libounce_version = "unavailable (host)";
    bi.ouncevk_version = "unavailable (host)";
#endif
    return bi;
}

class DeferredGpuBackend final : public gpu::IGpuBackend {
public:
    DeferredGpuBackend() {
        unavailable_caps_.available = false;
        unavailable_caps_.init_result = -3;
        unavailable_caps_.fatal_error = gpu::VulkanErrorRecord{
            "vulkan",
            -3,
            gpu::format_vk_result(-3),
            "GPU phase not initialized",
            "prepare_gpu_phase",
        };
    }

    void bind(std::shared_ptr<gpu::IGpuBackend> backend) {
        backend_ = std::move(backend);
    }

    const gpu::VulkanCapabilityReport& capabilities() const noexcept override {
        return backend_ ? backend_->capabilities() : unavailable_caps_;
    }

    bool is_device_lost() const noexcept override {
        return backend_ ? backend_->is_device_lost() : false;
    }

    gpu::GpuDispatchResult dispatch_compute(const gpu::GpuDispatchParams& params,
                                            const std::vector<std::uint8_t>& input_bytes,
                                            std::vector<std::uint8_t>& output_bytes,
                                            const std::atomic<bool>& cancel_flag) override {
        if (!backend_) {
            return gpu::GpuDispatchResult{
                false, -3, false, false, true, "wall_clock_fence", 0ULL, unavailable_caps_.fatal_error};
        }
        return backend_->dispatch_compute(params, input_bytes, output_bytes, cancel_flag);
    }

    gpu::GpuGraphicsResult execute_graphics(const gpu::GpuGraphicsParams& params,
                                            std::vector<std::uint8_t>& out_rgba_bytes,
                                            const std::atomic<bool>& cancel_flag) override {
        if (!backend_) {
            gpu::GpuGraphicsResult res{};
            res.ok = false;
            res.vk_result = -3;
            res.unsupported = true;
            res.error = unavailable_caps_.fatal_error;
            return res;
        }
        return backend_->execute_graphics(params, out_rgba_bytes, cancel_flag);
    }

private:
    std::shared_ptr<gpu::IGpuBackend> backend_{};
    gpu::VulkanCapabilityReport unavailable_caps_{};
};

std::vector<CpuWorkloadOps> build_suite_for_config(const std::string& suite_id,
                                                   RunProfile profile,
                                                   const std::vector<std::int32_t>& permitted_cores,
                                                   const std::shared_ptr<gpu::IGpuBackend>& gpu_backend,
                                                   const StorageSuiteOptions& storage_opts) {
    if (suite_id == "memory") {
        return build_p0_memory_suite(profile, permitted_cores);
    }
    if (suite_id == "gpu") {
        return build_p0_gpu_full_suite(profile, gpu_backend, gpu_backend);
    }
    if (suite_id == "storage") {
        return build_p1_storage_suite(profile, storage_opts);
    }
    if (suite_id == "storage_sweep") {
        return build_p1_storage_write_sweep_suite(profile, storage_opts);
    }
    if (is_stress_suite_id(suite_id)) {
        return build_p1_stress_suite(suite_id, profile, permitted_cores, gpu_backend);
    }
    if (suite_id == "full") {
        // Legacy report ID for CPU/Memory/GPU performance, never opt-in Storage/Stress.
        auto cpu = build_p0_cpu_suite(profile, permitted_cores);
        auto mem = build_p0_memory_suite(profile, permitted_cores);
        auto gpu = build_p0_gpu_full_suite(profile, gpu_backend, gpu_backend);
        cpu.insert(cpu.end(),
                   std::make_move_iterator(mem.begin()),
                   std::make_move_iterator(mem.end()));
        cpu.insert(cpu.end(),
                   std::make_move_iterator(gpu.begin()),
                   std::make_move_iterator(gpu.end()));
        return cpu;
    }
    return build_p0_cpu_suite(profile, permitted_cores);
}

EnvironmentInfo build_environment_info(const platform::SystemProbeSnapshot& snap,
                                       const std::vector<std::int32_t>& permitted_cores) {
    EnvironmentInfo env{};
    env.operation_mode = snap.operation_mode.ok() ? *snap.operation_mode.value
                                                  : platform::OperationMode::Unknown;
    env.performance_mode = snap.performance_mode.ok() ? *snap.performance_mode.value
                                                      : platform::PerformanceMode::Unknown;
    if (snap.hos_version_raw != 0U) {
        env.hos_version = platform::format_hos_version(snap.hos_version_raw);
    }
    if (snap.firmware_version.ok()) {
        env.firmware_version = *snap.firmware_version.value;
    }
    if (snap.allowed_core_mask.ok()) {
        env.allowed_core_mask = platform::format_hex64(*snap.allowed_core_mask.value);
    }
    env.permitted_cores = permitted_cores;
    if (snap.performance_config.ok()) {
        env.performance_config = *snap.performance_config.value;
    }
    return env;
}

void push_unique_u32(std::vector<std::uint32_t>& vec, std::uint32_t val) {
    if (std::find(vec.begin(), vec.end(), val) == vec.end()) {
        vec.push_back(val);
    }
}

class TimedSliceGuard {
public:
    explicit TimedSliceGuard(std::atomic<bool>& flag) noexcept : flag_(flag) {
        flag_.store(true, std::memory_order_release);
    }
    ~TimedSliceGuard() { flag_.store(false, std::memory_order_release); }
    TimedSliceGuard(const TimedSliceGuard&) = delete;
    TimedSliceGuard& operator=(const TimedSliceGuard&) = delete;

private:
    std::atomic<bool>& flag_;
};

WorkloadResult init_workload_result(const WorkloadSpec& spec,
                                    const std::string& subtest_suite,
                                    const std::string& timing_method,
                                    RunProfile profile,
                                    const std::optional<std::uint64_t>& available_mem) {
    WorkloadResult r{};
    r.test_id = spec.test_id;
    r.display_name = spec.display_name;
    r.suite = subtest_suite;
    r.workload_version = spec.workload_version;
    r.dataset_digest = spec.dataset_digest;
    r.resolution = spec.resolution;
    r.precision = spec.precision;
    r.backend = spec.backend;
    r.timing_method = timing_method;
    r.profile = profile;
    r.workload_mode = spec.workload_mode;
    r.thread_count = spec.thread_count;
    r.required_bytes = spec.required_bytes;
    r.available_bytes = available_mem;
    r.memory_meta = spec.memory_meta;
    r.graphics_meta = spec.graphics_meta;
    r.storage_meta = spec.storage_meta;
    r.stress_meta = spec.stress_meta;
    r.metrics.unit = spec.unit;
    r.metrics.work_unit = spec.work_unit;
    r.metrics.warmup_count = spec.warmup_count;
    return r;
}

void append_probe_errors(const platform::SystemProbeSnapshot& snap,
                         std::vector<StructuredError>& errors) {
    auto check_probe = [&](const char* name, const auto& p, const char* domain) {
        if (!p.ok() && (p.raw_result != 0U || p.status == platform::ProbeStatus::Failed)) {
            errors.push_back(StructuredError{
                domain,
                p.raw_result != 0U ? platform::format_hex32(p.raw_result) : "PROBE_FAILED",
                p.error_reason.empty() ? platform::format_probe_result(p) : p.error_reason,
                name,
            });
        }
    };
    check_probe("program_id", snap.program_id, "horizon_svc");
    check_probe("total_memory_bytes", snap.total_memory_bytes, "horizon_svc");
    check_probe("used_memory_bytes", snap.used_memory_bytes, "horizon_svc");
    check_probe("remaining_memory_bytes", snap.remaining_memory_bytes, "horizon_svc");
    check_probe("allocator_total_bytes", snap.allocator_total_bytes, "allocator");
    check_probe("allocator_used_bytes", snap.allocator_used_bytes, "allocator");
    check_probe("allocator_free_bytes", snap.allocator_free_bytes, "allocator");
    check_probe("allocator_largest_free_block_bytes", snap.allocator_largest_free_block_bytes, "allocator");
    check_probe("allowed_core_mask", snap.allowed_core_mask, "horizon_svc");
    check_probe("cpu_clock_hz", snap.cpu_clock_hz, "horizon_svc");
    check_probe("gpu_clock_hz", snap.gpu_clock_hz, "horizon_svc");
    check_probe("emc_clock_hz", snap.emc_clock_hz, "horizon_svc");
    check_probe("soc_temp_mc", snap.soc_temp_mc, "horizon_svc");
    check_probe("pcb_temp_mc", snap.pcb_temp_mc, "horizon_svc");
    check_probe("sd_total_bytes", snap.sd_total_bytes, "filesystem");
    check_probe("sd_free_bytes", snap.sd_free_bytes, "filesystem");
    if (!snap.vulkan_available && snap.vk_init_result != 0) {
        errors.push_back(StructuredError{
            "vulkan",
            std::to_string(snap.vk_init_result),
            "OunceVK initialization unavailable",
            "vkCreateInstance",
        });
    }
}

bool is_core_permitted(const std::vector<std::int32_t>& permitted_cores,
                       std::uint32_t observed_core) noexcept {
    return std::any_of(permitted_cores.begin(), permitted_cores.end(),
                       [observed_core](std::int32_t c) {
                           return c >= 0 && static_cast<std::uint32_t>(c) == observed_core;
                       });
}

bool are_scaling_compatible(const WorkloadResult& base_1t, const WorkloadResult& mt) noexcept {
    return base_1t.workload_version == mt.workload_version &&
           base_1t.dataset_digest == mt.dataset_digest &&
           base_1t.precision == mt.precision &&
           base_1t.backend == mt.backend &&
           base_1t.timing_method == mt.timing_method &&
           base_1t.profile == mt.profile &&
           base_1t.metrics.unit == mt.metrics.unit &&
           base_1t.metrics.work_unit == mt.metrics.work_unit;
}

bool is_affinity_verified_for_scaling(const WorkloadResult& r) noexcept {
    if (r.status != SubtestStatus::Completed || !r.comparable) {
        return false;
    }
    if (r.affinity.migrated) {
        return false;
    }
    if (r.affinity.pin_supported && !r.affinity.pin_succeeded) {
        return false;
    }
    return true;
}

template <typename Obs, typename TargetVec>
void record_worker_affinity_observation(const Obs& obs,
                                        std::vector<WorkerAffinityObservation>& out_vec,
                                        AffinityReport& affinity,
                                        const TargetVec& permitted_cores) {
    WorkerAffinityObservation wao{};
    wao.worker_index = obs.worker_index;
    wao.target_core = obs.target_core;
    wao.observed_core_before = obs.observed_core_before;
    wao.observed_core_after = obs.observed_core_after;
    wao.pin_requested = obs.pin_requested;
    wao.pin_attempted = obs.pin_attempted;
    wao.pin_succeeded = obs.pin_succeeded;
    wao.migrated = obs.migrated;
    if (obs.error.has_value() &&
        (!obs.error->domain.empty() || !obs.error->code.empty() || !obs.error->reason.empty())) {
        wao.error = obs.error;
    }
    out_vec.push_back(wao);

    if (obs.observed_core_before.has_value()) {
        push_unique_u32(affinity.observed_cores, *obs.observed_core_before);
        if (!permitted_cores.empty() && !is_core_permitted(permitted_cores, *obs.observed_core_before)) {
            affinity.migrated = true;
        }
    }
    if (obs.observed_core_after.has_value()) {
        push_unique_u32(affinity.observed_cores, *obs.observed_core_after);
        if (!permitted_cores.empty() && !is_core_permitted(permitted_cores, *obs.observed_core_after)) {
            affinity.migrated = true;
        }
    }
    if (obs.observed_core_before.has_value() && obs.observed_core_after.has_value() &&
        *obs.observed_core_before != *obs.observed_core_after) {
        affinity.migrated = true;
    }
    if (obs.pin_succeeded && obs.target_core.has_value()) {
        if ((obs.observed_core_before.has_value() &&
             static_cast<std::int32_t>(*obs.observed_core_before) != *obs.target_core) ||
            (obs.observed_core_after.has_value() &&
             static_cast<std::int32_t>(*obs.observed_core_after) != *obs.target_core)) {
            affinity.migrated = true;
        }
    }
    if (obs.migrated) {
        affinity.migrated = true;
    }
    if (obs.pin_requested && obs.pin_attempted && !obs.pin_succeeded) {
        affinity.pin_succeeded = false;
    }
    if (wao.error.has_value() && !affinity.error.has_value()) {
        affinity.error = wao.error;
    }
}

template <typename Ops, typename PinFn, typename ObsFn>
bool maybe_setup_workers(Ops& w,
                         PreparedWorkload& prepared,
                         const std::vector<std::int32_t>& target_cores,
                         const PinFn& pin_fn,
                         const ObsFn& obs_fn,
                         std::string& error_out) {
    if constexpr (requires { w.setup_workers(prepared, target_cores, pin_fn, obs_fn, nullptr, error_out); }) {
        if (w.setup_workers) {
            return w.setup_workers(prepared, target_cores, pin_fn, obs_fn, nullptr, error_out);
        }
    } else {
        (void)w;
        (void)prepared;
        (void)target_cores;
        (void)pin_fn;
        (void)obs_fn;
        (void)error_out;
    }
    return true;
}

template <typename Exec>
void maybe_collect_worker_observations(const Exec& exec,
                                       SampleRecord& sr,
                                       AffinityReport& affinity,
                                       const std::vector<std::int32_t>& permitted_cores) {
    if constexpr (requires { exec.worker_observations; }) {
        for (const auto& obs : exec.worker_observations) {
            record_worker_affinity_observation(obs, sr.worker_observations, affinity, permitted_cores);
        }
        if (!sr.worker_observations.empty()) {
            affinity.worker_observations = sr.worker_observations;
        }
    } else {
        (void)exec;
        (void)sr;
        (void)affinity;
        (void)permitted_cores;
    }
}

template <typename Exec>
void maybe_apply_graphics_sample_fields(const Exec& exec, SampleRecord& sr) {
    if constexpr (requires { exec.cpu_record_ns; exec.cpu_queue_submit_ns; }) {
        sr.cpu_record_ns = exec.cpu_record_ns;
        sr.cpu_queue_submit_ns = exec.cpu_queue_submit_ns;
    } else {
        (void)exec;
        (void)sr;
    }
}

template <typename Exec>
void maybe_apply_graphics_meta_fields(const Exec& last_exec,
                                      const std::vector<SampleRecord>& raw_samples,
                                      const std::string& timing_method,
                                      GraphicsWorkloadMeta& gm) {
    if constexpr (requires { last_exec.sample_count_msaa; }) {
        if (last_exec.sample_count_msaa > 0U) {
            gm.sample_count_msaa = last_exec.sample_count_msaa;
        }
    } else {
        (void)last_exec;
    }
    std::vector<std::uint64_t> cpu_records;
    std::vector<std::uint64_t> cpu_queue_submits;
    for (const auto& sr : raw_samples) {
        if (sr.cpu_record_ns.has_value()) {
            cpu_records.push_back(*sr.cpu_record_ns);
        }
        if (sr.cpu_queue_submit_ns.has_value()) {
            cpu_queue_submits.push_back(*sr.cpu_queue_submit_ns);
        }
    }
    gm.cpu_record_median_ns = compute_percentile_u64(cpu_records, 50.0);
    gm.cpu_queue_submit_median_ns = compute_percentile_u64(cpu_queue_submits, 50.0);
    if (timing_method == "cpu_submission") {
        gm.fps_basis = "not_applicable";
        if constexpr (requires { last_exec.cpu_record_ns; }) {
            gm.mean_fps.reset();
            gm.gpu_exec_median_ns.reset();
        }
    } else if (gm.fps_basis.empty()) {
        gm.fps_basis = "offscreen_gpu_execution";
    }
}

struct EnvironmentTracker {
    platform::OperationMode initial_op{platform::OperationMode::Unknown};
    platform::PerformanceMode initial_pm{platform::PerformanceMode::Unknown};
    std::optional<std::uint32_t> initial_perf_cfg{};
    std::optional<std::uint64_t> initial_core_mask{};

    platform::OperationMode prev_op{platform::OperationMode::Unknown};
    platform::PerformanceMode prev_pm{platform::PerformanceMode::Unknown};
    std::optional<std::uint32_t> prev_perf_cfg{};
    std::optional<std::uint64_t> prev_core_mask{};

    explicit EnvironmentTracker(const platform::SystemProbeSnapshot& initial_probes) {
        initial_op = initial_probes.operation_mode.ok() ? *initial_probes.operation_mode.value
                                                        : platform::OperationMode::Unknown;
        initial_pm = initial_probes.performance_mode.ok() ? *initial_probes.performance_mode.value
                                                          : platform::PerformanceMode::Unknown;
        if (initial_probes.performance_config.ok()) {
            initial_perf_cfg = *initial_probes.performance_config.value;
        }
        if (initial_probes.allowed_core_mask.ok()) {
            initial_core_mask = *initial_probes.allowed_core_mask.value;
        }
        prev_op = initial_op;
        prev_pm = initial_pm;
        prev_perf_cfg = initial_perf_cfg;
        prev_core_mask = initial_core_mask;
    }

    bool differs_from_initial() const noexcept {
        if (prev_op != initial_op || prev_pm != initial_pm) {
            return true;
        }
        if (initial_perf_cfg.has_value() && prev_perf_cfg.has_value() &&
            *initial_perf_cfg != *prev_perf_cfg) {
            return true;
        }
        if (initial_core_mask.has_value() && prev_core_mask.has_value() &&
            *initial_core_mask != *prev_core_mask) {
            return true;
        }
        return false;
    }

    void poll(const PlatformHooks& hooks,
              bool prefer_full_refresh,
              const char* phase,
              const std::string& test_id,
              EnvironmentInfo& env_out,
              std::optional<platform::SystemProbeSnapshot>& snap_out,
              bool& subtest_affected) {
        const auto& fn = (prefer_full_refresh && hooks.refresh_probes)
                             ? hooks.refresh_probes
                             : (hooks.poll_mode_state ? hooks.poll_mode_state : hooks.refresh_probes);
        if (!fn) {
            if (differs_from_initial()) {
                subtest_affected = true;
            }
            return;
        }
        platform::SystemProbeSnapshot snap = fn();
        const auto cur_op = snap.operation_mode.ok() ? *snap.operation_mode.value
                                                     : platform::OperationMode::Unknown;
        const auto cur_pm = snap.performance_mode.ok() ? *snap.performance_mode.value
                                                       : platform::PerformanceMode::Unknown;

        if (cur_op != prev_op) {
            env_out.environment_changed = true;
            subtest_affected = true;
            std::string note = std::string("Operation mode changed (") +
                               platform::operation_mode_label(prev_op) + " -> " +
                               platform::operation_mode_label(cur_op) + ")";
            if (cur_op == initial_op) {
                note += " [reverted]";
            }
            note += " [" + std::string(phase) + " " + test_id + "]";
            env_out.environment_change_notes.push_back(std::move(note));
            prev_op = cur_op;
        }

        if (cur_pm != prev_pm) {
            env_out.environment_changed = true;
            subtest_affected = true;
            std::string note = std::string("Performance mode changed (") +
                               platform::performance_mode_label(prev_pm) + " -> " +
                               platform::performance_mode_label(cur_pm) + ")";
            if (cur_pm == initial_pm) {
                note += " [reverted]";
            }
            note += " [" + std::string(phase) + " " + test_id + "]";
            env_out.environment_change_notes.push_back(std::move(note));
            prev_pm = cur_pm;
        }

        if (snap.performance_config.ok()) {
            const std::uint32_t cur_cfg = *snap.performance_config.value;
            if (prev_perf_cfg.has_value() && cur_cfg != *prev_perf_cfg) {
                env_out.environment_changed = true;
                subtest_affected = true;
                std::string note = "Performance config changed (" +
                                   platform::format_hex32(*prev_perf_cfg) + " -> " +
                                   platform::format_hex32(cur_cfg) + ")";
                if (initial_perf_cfg.has_value() && cur_cfg == *initial_perf_cfg) {
                    note += " [reverted]";
                }
                note += " [" + std::string(phase) + " " + test_id + "]";
                env_out.environment_change_notes.push_back(std::move(note));
            }
            prev_perf_cfg = cur_cfg;
        }

        if (snap.allowed_core_mask.ok()) {
            const std::uint64_t cur_mask = *snap.allowed_core_mask.value;
            if (prev_core_mask.has_value() && cur_mask != *prev_core_mask) {
                env_out.environment_changed = true;
                subtest_affected = true;
                std::string note = "Allowed core mask changed (" +
                                   platform::format_hex64(*prev_core_mask) + " -> " +
                                   platform::format_hex64(cur_mask) + ")";
                if (initial_core_mask.has_value() && cur_mask == *initial_core_mask) {
                    note += " [reverted]";
                }
                note += " [" + std::string(phase) + " " + test_id + "]";
                env_out.environment_change_notes.push_back(std::move(note));
            }
            prev_core_mask = cur_mask;
        }

        if (differs_from_initial()) {
            subtest_affected = true;
        }
        snap_out = std::move(snap);
    }
};

}  // namespace

PlatformHooks default_platform_hooks() {
    PlatformHooks hooks{};
#if defined(KAIBENCH_TARGET_NS2)
    hooks.now_ns = []() -> std::uint64_t {
        const std::uint64_t freq = static_cast<std::uint64_t>(armGetSystemTickFreq());
        const std::uint64_t ticks = static_cast<std::uint64_t>(armGetSystemTick());
        if (freq == 0ULL) {
            return host_steady_now_ns();
        }
        // Pure uint64_t split avoids overflow and non-standard __int128 under -Wpedantic.
        const std::uint64_t secs = ticks / freq;
        const std::uint64_t rem = ticks % freq;
        return secs * 1000000000ULL + (rem * 1000000000ULL) / freq;
    };
    hooks.tick_freq_hz = []() -> std::uint64_t {
        return static_cast<std::uint64_t>(armGetSystemTickFreq());
    };
    hooks.timing_method = "arm_cntpct";
    hooks.pin_current_thread = [](std::int32_t core_id) -> PinResult {
        if (core_id < 0 || core_id >= 32) {
            return PinResult{true, false, 0U, "Core ID out of 32-bit affinity mask range"};
        }
        const u32 mask = 1U << static_cast<u32>(core_id);
        const Result rc = svcSetThreadCoreMask(CUR_THREAD_HANDLE, core_id, mask);
        if (R_FAILED(rc)) {
            return PinResult{true, false, static_cast<std::uint32_t>(rc), "svcSetThreadCoreMask failed"};
        }
        return PinResult{true, true, 0U, ""};
    };
    hooks.current_processor_id = []() -> std::optional<std::uint32_t> {
        return static_cast<std::uint32_t>(svcGetCurrentProcessorNumber());
    };
#else
    hooks.now_ns = host_steady_now_ns;
    hooks.tick_freq_hz = []() -> std::uint64_t { return 1000000000ULL; };
    hooks.timing_method = "steady_clock";
    hooks.pin_current_thread = [](std::int32_t) -> PinResult {
        return PinResult{false, false, 0U, "Host scheduler (no svcSetThreadCoreMask)"};
    };
    hooks.current_processor_id = []() -> std::optional<std::uint32_t> { return std::nullopt; };
#endif
    return hooks;
}

std::vector<std::int32_t> extract_permitted_cores(const platform::SystemProbeSnapshot& snap) {
    std::vector<std::int32_t> cores;
    if (snap.allowed_core_mask.ok() && *snap.allowed_core_mask.value != 0ULL) {
        const std::uint64_t mask = *snap.allowed_core_mask.value;
        for (std::int32_t bit = 0; bit < 64; ++bit) {
            if (((mask >> static_cast<unsigned>(bit)) & 1ULL) != 0ULL) {
                cores.push_back(bit);
            }
        }
    }
    return cores;
}

static std::optional<std::uint64_t> allocator_available_bytes(
    const platform::ProbeValue<std::uint64_t>& free,
    const platform::ProbeValue<std::uint64_t>& largest_block) {
    if (free.ok() && largest_block.ok()) {
        return std::min(*free.value, *largest_block.value);
    }
    return free.ok() ? free.value : (largest_block.ok() ? largest_block.value : std::nullopt);
}

std::optional<std::uint64_t> compute_available_memory_bytes_for_suite(
    const platform::SystemProbeSnapshot& snap,
    std::string_view suite) {
    std::optional<std::uint64_t> proc_remaining;
    if (snap.remaining_memory_bytes.ok()) {
        proc_remaining = *snap.remaining_memory_bytes.value;
    } else if (snap.total_memory_bytes.ok() && snap.used_memory_bytes.ok()) {
        const std::uint64_t tot = *snap.total_memory_bytes.value;
        const std::uint64_t used = *snap.used_memory_bytes.value;
        proc_remaining = (tot > used) ? (tot - used) : 0ULL;
    }

    if (suite == "gpu") {
        if (proc_remaining.has_value()) {
            return proc_remaining;
        }
        return std::nullopt;
    }

    // CPU / Memory allocations use the C/C++ heap (mimalloc in libounce).
    // Under hbloader envHasHeapOverride(), the heap override is already mapped in UsedMemorySize,
    // so allocator_free_bytes is the authoritative CPU/Memory budget rather than min(Total - Used, free).
    if (const auto heap_avail = allocator_available_bytes(
            snap.allocator_free_bytes, snap.allocator_largest_free_block_bytes)) {
        return heap_avail;
    }
    if (proc_remaining.has_value()) {
        return proc_remaining;
    }
    if (snap.heap_override_size_bytes.ok()) {
        return *snap.heap_override_size_bytes.value;
    }
    return std::nullopt;
}

std::optional<std::uint64_t> compute_available_memory_bytes(
    const platform::SystemProbeSnapshot& snap) {
    return compute_available_memory_bytes_for_suite(snap, "cpu");
}

BenchmarkRunner::~BenchmarkRunner() {
    request_cancel();
    wait();
}

bool BenchmarkRunner::start(const RunConfig& config,
                            const platform::SystemProbeSnapshot& initial_probes,
                            PlatformHooks hooks) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_requested_.store(false, std::memory_order_release);
    in_timed_slice_.store(false, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(mtx_);
        progress_ = RunnerProgress{};
        progress_.state = RunnerState::Preflight;
        progress_.profile = config.profile;
        progress_.status_detail = i18n::tr(i18n::Str::RunInitPreflight);
    }

    running_.store(true, std::memory_order_release);
    try {
        worker_ = std::thread([this, config, initial_probes, hooks = std::move(hooks)]() mutable {
            try {
                execute_run(std::move(config), std::move(initial_probes), std::move(hooks));
            } catch (const std::exception& error) {
                std::lock_guard lock(mtx_);
                progress_.state = RunnerState::Error;
                progress_.status_detail = error.what();
                running_.store(false, std::memory_order_release);
            } catch (...) {
                std::lock_guard lock(mtx_);
                progress_.state = RunnerState::Error;
                running_.store(false, std::memory_order_release);
            }
        });
    } catch (const std::exception& error) {
        std::lock_guard lock(mtx_);
        progress_.state = RunnerState::Error;
        progress_.status_detail = error.what();
        running_.store(false, std::memory_order_release);
        return false;
    }
    return true;
}

void BenchmarkRunner::request_cancel() noexcept {
    cancel_requested_.store(true, std::memory_order_release);
}

RunnerProgress BenchmarkRunner::snapshot_progress() const {
    std::lock_guard<std::mutex> lk(mtx_);
    RunnerProgress copy = progress_;
    copy.in_timed_slice = in_timed_slice_.load(std::memory_order_acquire);
    copy.cancel_requested = cancel_requested_.load(std::memory_order_acquire);
    return copy;
}

void BenchmarkRunner::wait() {
    if (worker_.joinable()) {
        worker_.join();
    }
}

ImmutableReportSnapshot BenchmarkRunner::latest_report() const {
    std::shared_ptr<const BenchmarkReport> snapshot;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        snapshot = latest_report_;
    }
    if (!snapshot) {
        static const std::shared_ptr<const BenchmarkReport> empty =
            std::make_shared<const BenchmarkReport>();
        snapshot = empty;
    }
    return ImmutableReportSnapshot(std::move(snapshot));
}

void BenchmarkRunner::execute_run(RunConfig config,
                                  platform::SystemProbeSnapshot initial_probes,
                                  PlatformHooks hooks) {
    if (!hooks.now_ns) {
        hooks.now_ns = host_steady_now_ns;
    }
    if (hooks.timing_method.empty()) {
        hooks.timing_method = "steady_clock";
    }

    const std::uint64_t seq = g_run_sequence.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        ++run_counter_;
    }

    BenchmarkReport rep{};
    rep.schema_version = "1.0";
    rep.run_id = config.run_id_override.empty()
                     ? build_run_id(seq, config.report_dir, config.persist_to_disk)
                     : config.run_id_override;
    rep.suite = is_stress_suite_id(config.suite) ? "stress" : config.suite;
    rep.profile = config.profile;
    capture_wall_utc(rep.created_at_utc, rep.created_at_epoch_s);
    rep.build_info = collect_build_info();
    if (config.suite == "memory") {
        rep.build_info.workload_catalog_version = "mem-v1.0";
    } else if (config.suite == "gpu") {
        rep.build_info.workload_catalog_version = "gpu-v1.0";
    } else if (config.suite == "storage") {
        rep.build_info.workload_catalog_version = "storage-v1.0";
    } else if (config.suite == "storage_sweep") {
        rep.build_info.workload_catalog_version = "storage-sweep-v1.0";
    } else if (is_stress_suite_id(config.suite)) {
        rep.build_info.workload_catalog_version = "stress-v1.0";
    } else if (config.suite == "full") {
        rep.build_info.workload_catalog_version = "cpu-v1.0+mem-v1.0+gpu-v1.0";
    } else if (config.suite == "host_profile") {
        rep.build_info.workload_catalog_version = "host-profile-v2";
    }
    rep.probes = initial_probes;

    std::uint32_t total_steps = 0U;
    std::uint32_t completed_steps = 0U;
    auto record_execution_error = [&](const char* reason) {
        const bool has_completed_results = std::any_of(rep.results.begin(), rep.results.end(),
            [](const WorkloadResult& row) { return row.status == SubtestStatus::Completed; });
        rep.status = has_completed_results ? RunStatus::Partial : RunStatus::Failed;
        rep.errors.push_back({"runner", "EXECUTION_EXCEPTION", reason, rep.suite});
    };
    try {
        execute_workloads(config, initial_probes, hooks, rep, total_steps, completed_steps);
    } catch (const std::exception& error) {
        record_execution_error(error.what());
    } catch (...) {
        record_execution_error("Unexpected benchmark execution exception");
    }

    std::string report_path;
    bool persist_attempted = false;
    bool persist_succeeded = false;
    bool persist_failed = false;
    std::string persist_error_reason;
    if (config.persist_to_disk) {
        persist_attempted = true;
        if (!hooks.persist_report) {
            persist_failed = true;
            persist_error_reason = "No persistence handler configured";
            rep.errors.push_back({"storage", "PERSIST_UNAVAILABLE", persist_error_reason, config.report_dir});
        } else {
            {
                std::lock_guard lock(mtx_);
                progress_.state = RunnerState::Persist;
                progress_.status_detail = i18n::tr(i18n::Str::RunSaving);
            }
            try {
                const PersistReportResult wr = hooks.persist_report(config.report_dir, rep);
                if (wr.ok) {
                    persist_succeeded = true;
                    report_path = wr.final_path;
                } else {
                    persist_failed = true;
                    persist_error_reason = !wr.error.reason.empty()
                                               ? wr.error.reason
                                               : (!wr.error.code.empty() ? wr.error.code : "Failed to save report");
                    rep.errors.push_back(wr.error);
                }
            } catch (const std::exception& error) {
                persist_failed = true;
                persist_error_reason = error.what();
                rep.errors.push_back({"storage", "PERSIST_EXCEPTION", error.what(), config.report_dir});
            } catch (...) {
                persist_failed = true;
                persist_error_reason = "Unexpected report persistence exception";
                rep.errors.push_back({"storage", "PERSIST_EXCEPTION", persist_error_reason, config.report_dir});
            }
        }
    }


    RunnerState final_state = RunnerState::Completed;
    if (rep.status == RunStatus::Cancelled) {
        final_state = RunnerState::Cancelled;
    } else if (rep.status == RunStatus::Failed) {
        final_state = RunnerState::Error;
    }

    std::string status_detail =
        (final_state == RunnerState::Cancelled)
            ? (persist_succeeded ? "Cancelled (partial report saved)" : "Cancelled")
            : (final_state == RunnerState::Error ? "Failed" : "Completed");
    if (persist_failed) {
        status_detail += " (report save failed: " + persist_error_reason + ")";
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);
        latest_report_ = std::make_shared<const BenchmarkReport>(std::move(rep));
        progress_.state = final_state;
        progress_.completed_steps = completed_steps;
        progress_.total_steps = total_steps;
        progress_.last_report_path = report_path;
        progress_.persist_attempted = persist_attempted;
        progress_.persist_succeeded = persist_succeeded;
        progress_.persist_failed = persist_failed;
        progress_.persist_error_reason = persist_error_reason;
        if (persist_failed) {
            status_detail = i18n::tr_fmt(i18n::Str::NoticeSaveFailed, {persist_error_reason});
            if (final_state == RunnerState::Cancelled) {
                status_detail = i18n::tr_fmt(i18n::Str::NoticeCancelledSaveFailed, {persist_error_reason});
            }
        } else if (final_state == RunnerState::Cancelled) {
            status_detail = i18n::tr(report_path.empty() ? i18n::Str::StateCancelled
                                                         : i18n::Str::NoticeCancelledPartial);
        } else if (final_state == RunnerState::Error) {
            status_detail = i18n::tr(i18n::Str::StateFailed);
        } else {
            status_detail = i18n::tr(i18n::Str::StateCompleted);
        }
        progress_.status_detail = std::move(status_detail);
    }

    running_.store(false, std::memory_order_release);
}

void run_host_profile_scan(const RunConfig& config,
                           const platform::SystemProbeSnapshot& initial_probes,
                           const PlatformHooks& hooks,
                           BenchmarkReport& rep,
                           const std::atomic<bool>& cancel_flag) {
    rep.started_at_ns = hooks.now_ns();
    rep.environment = build_environment_info(initial_probes, extract_permitted_cores(initial_probes));
    if (cancel_flag.load(std::memory_order_acquire)) {
        rep.status = RunStatus::Cancelled;
        rep.errors.push_back(
            {"runner", "CANCELLED", "Host profile scan cancelled before collection", "host_profile"});
        rep.finished_at_ns = hooks.now_ns();
        return;
    }

    platform::HostObservation startup =
        hooks.startup_host_observation.has_value()
            ? *hooks.startup_host_observation
            : platform::unavailable_host_observation(
                  "Startup snapshot was not captured before initialization");
    platform::HostObservation post_init = hooks.collect_post_init_host_observation
                                              ? hooks.collect_post_init_host_observation()
                                              : platform::observation_from_probes(initial_probes);
    if (hooks.memory_query) {
        const platform::AddressSpaceMeasurement measured =
            platform::measure_address_space(hooks.memory_query, hooks.address_space_walk);
        post_init.snapshot.address_space = measured.process;
        if (hooks.address_space_walk.stack.present) {
            post_init.snapshot.stack = measured.stack;
        }
        if (hooks.address_space_walk.alias.present) {
            post_init.snapshot.alias = measured.alias;
        }
        if (hooks.address_space_walk.heap.present) {
            post_init.snapshot.heap = measured.heap;
        }
        if (hooks.address_space_walk.aslr.present) {
            post_init.snapshot.aslr = measured.aslr;
        }
    }

    platform::HostProfile profile{};
    profile.profile_version = "2";
    profile.console_generation = platform::is_known_console_generation(hooks.console_generation)
                                     ? hooks.console_generation
                                     : "unknown";
    profile.is_real_hardware = hooks.host_profile_device_process;
    profile.program_id = post_init.program_id.has_value() ? post_init.program_id : startup.program_id;
    profile.title_name = post_init.title_name.empty() ? "unknown" : post_init.title_name;
    profile.title_identity_status = post_init.title_identity_status;
    if (profile.title_identity_status != "ok" && profile.title_identity_status != "unknown" &&
        profile.title_identity_status != "unavailable") {
        profile.title_identity_status = "unknown";
    }
    profile.syscall_observations = std::move(post_init.syscall_observations);
    profile.syscall_observations.insert(profile.syscall_observations.end(),
                                        startup.syscall_observations.begin(),
                                        startup.syscall_observations.end());
    profile.service_observations = std::move(post_init.service_observations);
    profile.service_observations.insert(profile.service_observations.end(),
                                        startup.service_observations.begin(),
                                        startup.service_observations.end());
    profile.service_observations.push_back(
        {"host_profile",
         "BUILD_TARGET",
         "console_generation is the KaiBench build target or an explicit label, not a Program ID inference and not a measured hardware limit.",
         "console_generation"});
    profile.service_observations.push_back(
        {"host_profile",
         "PROCESS_BUDGET",
         "physical_memory_bytes is the process memory budget from InfoType_TotalMemorySize, not installed RAM.",
         "physical_memory_bytes"});
    profile.service_observations.push_back(
        {"runtime",
         "NOT_TESTED",
         "EGL/OpenGL ES is not linked. JIT was not probed with an executable mapping. Hardware video decode was not probed.",
         "graphics"});
    profile.startup = std::move(startup.snapshot);
    profile.post_init = std::move(post_init.snapshot);
    platform::apply_profile_context(profile, initial_probes, rep.build_info.app_version, post_init);
    if (config.host_allocation_bytes.has_value()) {
        platform::AllocationProbeConfig probe{};
        probe.cap_bytes = *config.host_allocation_bytes;
        probe.alignment_bytes = config.host_allocation_alignment;
#if defined(KAIBENCH_TARGET_NS2)
        probe.observe_budget = [&] { return platform::observe_device_allocation_budget(probe.alignment_bytes); };
#else
        probe.observe_budget = [&]() -> platform::AllocationBudget {
            const auto free_bytes = [&](const auto& snapshot) {
                return allocator_available_bytes(snapshot.allocator_free_bytes,
                                                 snapshot.allocator_largest_free_block_bytes);
            };
            return {hooks.refresh_probes ? free_bytes(hooks.refresh_probes()) : free_bytes(profile.post_init)};
        };
#endif
        probe.steps = hooks.allocation_steps;
        probe.allocate = hooks.allocation_allocate;
        probe.release = hooks.allocation_release;
        probe.verify = hooks.allocation_verify;
        probe.cancelled = [&cancel_flag]() {
            return cancel_flag.load(std::memory_order_acquire);
        };
        profile.allocation_capability = platform::run_bounded_allocation_probe(probe);
        profile.service_observations.push_back(
            {"allocation",
             profile.allocation_capability->last_attempted_bytes ? "ATTEMPTED" : "NO_ATTEMPT",
             "aligned_alloc reserves a block in the committed heap. The page-touch check verifies readback separately. Physical mapping was not tested.",
             "allocation_ladder"});
    } else {
        profile.allocation_capability = platform::allocation_not_tested();
        profile.service_observations.push_back(
            {"allocation",
             "NOT_TESTED",
             "Read-only scan did not call a mapping or allocation API.",
             "allocation_capability"});
    }
    rep.host_profile = std::move(profile);
    rep.finished_at_ns = hooks.now_ns();
    if (cancel_flag.load(std::memory_order_acquire)) {
        rep.status = RunStatus::Cancelled;
        rep.errors.push_back(
            {"runner", "CANCELLED", "Host profile scan cancelled", "host_profile"});
        return;
    }
    rep.status = RunStatus::Completed;
}

namespace {

enum class PhaseOutcome {
    Proceed,
    EndIteration,
    BreakSuite,
};

enum class IterationControl {
    Next,
    Stop,
};

struct SliceFailureClassification {
    bool insufficient_memory{false};
    bool unsupported{false};
    bool failed{false};
    StructuredError error{};
};

SliceFailureClassification classify_slice_failure(const SliceExecution& exec,
                                                  const char* fallback_reason,
                                                  const std::string& test_id) {
    SliceFailureClassification failure{};
    failure.insufficient_memory = exec.is_insufficient_memory;
    failure.unsupported = exec.is_unsupported;
    failure.failed = !exec.is_unsupported && !exec.is_insufficient_memory;
    failure.error = exec.error.has_value()
                        ? *exec.error
                        : StructuredError{
                              "runner",
                              exec.is_insufficient_memory
                                  ? "SKIPPED_INSUFFICIENT_MEMORY"
                                  : (exec.is_unsupported ? "UNSUPPORTED" : "SLICE_FAILED"),
                              exec.error_reason.empty() ? fallback_reason : exec.error_reason,
                              test_id,
                          };
    return failure;
}

void apply_slice_memory_observation(const SliceExecution& exec, WorkloadResult& res) {
    if (!exec.is_insufficient_memory) {
        return;
    }
    if (exec.required_bytes > 0ULL) {
        res.required_bytes = exec.required_bytes;
    }
    if (exec.available_bytes.has_value()) {
        res.available_bytes = exec.available_bytes;
    }
}

struct PreparedReleaseGuard {
    CpuWorkloadOps* ops{nullptr};
    PreparedWorkload* state{nullptr};
    BenchmarkReport* report{nullptr};
    ~PreparedReleaseGuard() {
        if (ops == nullptr || state == nullptr || report == nullptr || !ops->release_resources) {
            return;
        }
        try {
            if (auto err = ops->release_resources(*state)) {
                report->errors.push_back(std::move(*err));
            }
        } catch (const std::exception& ex) {
            report->errors.push_back(
                StructuredError{"storage", "CLEANUP_FAILED", ex.what(), {}});
        } catch (...) {
            report->errors.push_back(StructuredError{
                "storage", "CLEANUP_FAILED", "Storage cleanup failed", {}});
        }
    }
};

struct SubtestRunState {
    explicit SubtestRunState(CpuWorkloadOps& workload) : w(workload), spec(workload.spec) {}

    CpuWorkloadOps& w;
    const WorkloadSpec& spec;
    std::string subtest_suite{};
    bool subtest_env_affected{false};
    std::optional<std::uint64_t> available_mem{};
    WorkloadResult res{};
    std::unique_ptr<PreparedWorkload> prepared{};
    std::vector<std::int32_t> target_cores{};
    std::mutex aff_mtx{};
    bool mt_pin_attempted{false};
    bool mt_all_pins_ok{true};
    std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>
        worker_pin_fn{};
    bool has_control_calibration{false};
    std::uint64_t control_loop_ns{0ULL};
    SliceExecution last_exec{};
};

struct WorkloadRunExecutor {
    WorkloadRunExecutor(const RunConfig& config_in,
                        const platform::SystemProbeSnapshot& initial_probes_in,
                        const PlatformHooks& hooks_in,
                        BenchmarkReport& rep_in,
                        std::uint32_t& total_steps_in,
                        std::uint32_t& completed_steps_in,
                        std::atomic<bool>& cancel_requested_in,
                        std::mutex& presentation_mutex_in,
                        std::atomic<bool>& in_timed_slice_in,
                        std::mutex& progress_mtx_in,
                        RunnerProgress& progress_in)
        : config(config_in),
          initial_probes(initial_probes_in),
          hooks(hooks_in),
          rep(rep_in),
          total_steps(total_steps_in),
          completed_steps(completed_steps_in),
          cancel_requested(cancel_requested_in),
          presentation_mutex(presentation_mutex_in),
          in_timed_slice(in_timed_slice_in),
          progress_mtx(progress_mtx_in),
          progress(progress_in),
          permitted_cores(extract_permitted_cores(initial_probes_in)),
          env_tracker(initial_probes_in) {}

    void set_progress(RunnerState state,
                      const WorkloadSpec* spec,
                      std::uint32_t completed_steps_snapshot,
                      std::uint32_t sample_idx,
                      std::string detail) {
        std::lock_guard<std::mutex> lk(progress_mtx);
        progress.state = state;
        progress.profile = config.profile;
        progress.completed_steps = completed_steps_snapshot;
        progress.total_steps = total_steps;
        if (spec != nullptr) {
            progress.current_test_id = spec->test_id;
            progress.current_test_name = spec->display_name;
            progress.total_samples = spec->sample_count;
        }
        progress.current_sample = sample_idx;
        progress.status_detail = std::move(detail);
    }

#include "bench/detail/runner_suite_preparation.inc"

#include "bench/detail/runner_iteration_init.inc"

#include "bench/detail/runner_pre_execution_gates.inc"

#include "bench/detail/runner_preflight_checks.inc"

#include "bench/detail/runner_worker_wiring.inc"

#include "bench/detail/runner_warmup_slices.inc"

#include "bench/detail/runner_control_calibration.inc"
#include "bench/detail/runner_stress_measurement.inc"
#include "bench/detail/runner_standard_samples.inc"
#include "bench/detail/runner_workload_phases.inc"

#include "bench/detail/runner_report_finalization.inc"
    const RunConfig& config;
    const platform::SystemProbeSnapshot& initial_probes;
    const PlatformHooks& hooks;
    BenchmarkReport& rep;
    std::uint32_t& total_steps;
    std::uint32_t& completed_steps;
    std::atomic<bool>& cancel_requested;
    std::mutex& presentation_mutex;
    std::atomic<bool>& in_timed_slice;
    std::mutex& progress_mtx;
    RunnerProgress& progress;
    std::vector<std::int32_t> permitted_cores{};
    std::shared_ptr<DeferredGpuBackend> deferred_gpu{};
    StorageSuiteOptions storage_opts{};
    std::vector<CpuWorkloadOps> suite{};
    EnvironmentTracker env_tracker;
    std::optional<platform::SystemProbeSnapshot> latest_refreshed_snap{};
    std::optional<platform::SystemProbeSnapshot> unused_snap{};
    bool cancelled{false};
    bool suite_aborted{false};
    bool thermal_aborted_run{false};
    bool gpu_phase_prepared{false};
    StructuredError suite_abort_error{};
    std::uint32_t completed_subtests{0U};
    std::uint32_t failed_or_skipped_subtests{0U};
};

}  // namespace

void BenchmarkRunner::execute_workloads(const RunConfig& config,
                                        const platform::SystemProbeSnapshot& initial_probes,
                                        const PlatformHooks& hooks, BenchmarkReport& rep,
                                        std::uint32_t& total_steps, std::uint32_t& completed_steps) {
    if (config.suite == "host_profile") {
        run_host_profile_scan(config, initial_probes, hooks, rep, cancel_requested_);
        total_steps = 1U;
        completed_steps = rep.status == RunStatus::Cancelled ? 0U : 1U;
        return;
    }

    WorkloadRunExecutor executor(config,
                                 initial_probes,
                                 hooks,
                                 rep,
                                 total_steps,
                                 completed_steps,
                                 cancel_requested_,
                                 presentation_mutex_,
                                 in_timed_slice_,
                                 mtx_,
                                 progress_);
    executor.run();
}

}  // namespace kaibench::bench
