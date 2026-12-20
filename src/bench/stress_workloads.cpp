#include "bench/stress_workloads.hpp"
#include "bench/detail/persistent_worker_pool.hpp"
#include "bench/gpu_workloads.hpp"
#include "compiled_shaders.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>

namespace kaibench::bench {

namespace {

using PinFn = std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>;

class StressBarrier {
public:
    explicit StressBarrier(std::size_t count) : remaining_(count) {}

    bool wait() {
        std::unique_lock lock(mutex_);
        if (--remaining_ == 0U) {
            ready_.notify_all();
        } else {
            ready_.wait(lock, [this] { return aborted_ || remaining_ == 0U; });
        }
        return !aborted_;
    }

    void abort() {
        std::lock_guard lock(mutex_);
        aborted_ = true;
        ready_.notify_all();
    }

    bool aborted() const noexcept { return aborted_; }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::size_t remaining_;
    bool aborted_{false};
};

float eval_cpu_fma_element(float a, std::uint32_t iterations, float scale, float bias) noexcept {
#if defined(__aarch64__)
    float32x4_t v = {a, a + 0.125f, a + 0.25f, a + 0.375f};
    const float32x4_t b1 = {
        bias, bias + 0.0009765625f, bias + 0.001953125f, bias + 0.0029296875f};
    const float32x4_t b2 = {
        bias * 1.5f,
        bias * 1.5f + 0.0009765625f,
        bias * 1.5f + 0.001953125f,
        bias * 1.5f + 0.0029296875f,
    };
    const float32x4_t pos_scale = vdupq_n_f32(scale);
    const float32x4_t neg_scale = vdupq_n_f32(-scale);
    for (std::uint32_t i = 0U; i < iterations; ++i) {
        v = vfmaq_f32(b1, v, pos_scale);
        v = vfmaq_f32(b2, v, neg_scale);
    }
    return (vgetq_lane_f32(v, 0) + vgetq_lane_f32(v, 1)) +
           (vgetq_lane_f32(v, 2) + vgetq_lane_f32(v, 3));
#else
    return reference_fma_fp32_element(a, iterations, scale, bias);
#endif
}

std::string cpu_stress_backend_id() {
#if defined(__aarch64__)
    return "neon_aarch64_mt";
#else
    return "portable_fma_mt";
#endif
}

std::string format_fp6(double v) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    return std::string(buf);
}

StructuredError to_vk_structured_error(const gpu::VulkanErrorRecord& vk_err,
                                       const std::string& fallback_ctx) {
    return StructuredError{
        vk_err.domain.empty() ? "vulkan" : vk_err.domain,
        vk_err.code.empty() ? gpu::format_vk_result(vk_err.vk_result) : vk_err.code,
        vk_err.reason,
        vk_err.context.empty() ? fallback_ctx : vk_err.context,
    };
}

struct CpuStressPrepared : PreparedWorkload {
    std::vector<float> input{};
    std::vector<double> thread_sums{};
    std::uint32_t elements{0};
    std::uint32_t iterations{0};
    std::uint32_t rounds{4};
    std::uint32_t thread_count{1};
    double expected_per_thread_sum{0.0};
    std::uint64_t work_flops{0};
    bool inject_corruption{false};
    detail::PersistentWorkerPool pool;

    explicit CpuStressPrepared(std::uint32_t threads) : pool(threads) {}

    ~CpuStressPrepared() override { pool.stop(); }
};

struct GpuStressPrepared : PreparedWorkload {
    std::shared_ptr<gpu::IGpuComputeBackend> backend{};
    gpu::GpuDispatchParams dispatch{};
    std::vector<std::uint8_t> input_bytes{};
    std::vector<std::uint8_t> last_output_bytes{};
    std::uint32_t elements{0};
    std::uint32_t iterations{0};
    std::uint64_t work_flops{0};
    bool unavailable{false};
    bool inject_corruption{false};
    std::optional<StructuredError> unsupported_error{};
};

CpuWorkloadOps make_cpu_stress_workload(std::uint32_t preset_seconds,
                                        const std::vector<std::int32_t>& permitted_cores,
                                        const StressSuiteOptions& opts) {
    const std::uint32_t threads =
        permitted_cores.empty() ? 1U : static_cast<std::uint32_t>(permitted_cores.size());
    const std::uint32_t elements = opts.cpu_elements_override.value_or(1024U);
    const std::uint32_t iterations = opts.cpu_iterations_override.value_or(512U);
    constexpr std::uint32_t kRounds = 4U;
    constexpr float kScale = 0.9990234375f;
    constexpr float kBias = 0.0009765625f;
    // 16 FLOPs per element per iteration across kRounds and all worker threads.
    const std::uint64_t work_flops = static_cast<std::uint64_t>(threads) * kRounds *
                                     static_cast<std::uint64_t>(elements) *
                                     static_cast<std::uint64_t>(iterations) * 16ULL;

    StressWorkloadMeta sm{};
    sm.preset_seconds = preset_seconds;
    sm.sample_interval_ms = kDefaultStressSampleIntervalMs;

    CpuWorkloadOps op{};
    op.spec = WorkloadSpec{
        "stress.cpu.sustained",
        "CPU Sustained Stress (" + std::to_string(preset_seconds / 60U) + "m)",
        "1.0",
        "stress-cpu:fma32:e=" + std::to_string(elements) + ":i=" + std::to_string(iterations) +
            ":p=" + std::to_string(preset_seconds),
        "fp32",
        cpu_stress_backend_id(),
        "max_permitted_cores",
        "GFLOP/s",
        "flops",
        threads,
        1U,
        1U,
        static_cast<std::uint64_t>(elements) * sizeof(float) + 65536ULL,
        work_flops,
        "",
        "stress",
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        sm,
    };

    op.prepare = [elements, iterations, threads, work_flops, opts](std::string& error_out) -> std::unique_ptr<PreparedWorkload> {
        auto st = std::make_unique<CpuStressPrepared>(threads);
        st->elements = elements;
        st->iterations = iterations;
        st->rounds = kRounds;
        st->thread_count = threads;
        st->work_flops = work_flops;
        st->inject_corruption = opts.inject_validation_corruption;
        st->input.resize(elements);
        st->thread_sums.assign(threads, 0.0);
        double single_round_sum = 0.0;
        for (std::uint32_t i = 0U; i < elements; ++i) {
            st->input[i] = static_cast<float>(i % 64U) * 0.03125f;
            single_round_sum += static_cast<double>(
                reference_fma_fp32_element(st->input[i], iterations, kScale, kBias));
        }
        st->expected_per_thread_sum = single_round_sum * static_cast<double>(kRounds);
        if (!st->pool.start(error_out)) {
            return nullptr;
        }
        return st;
    };

    op.run_slice = [](PreparedWorkload& base,
                      const std::vector<std::int32_t>& target_cores,
                      const PinFn& pin_fn,
                      const std::atomic<bool>& cancel_flag) -> SliceExecution {
        auto& st = static_cast<CpuStressPrepared&>(base);
        SliceExecution ex{};
        std::fill(st.thread_sums.begin(), st.thread_sums.end(), 0.0);
        std::atomic<bool> cancelled_inner{false};

        StressBarrier barrier(st.thread_count);
        const bool dispatched = st.pool.dispatch([&](std::uint32_t tid) {
            try {
                const std::int32_t core =
                    target_cores.empty() ? static_cast<std::int32_t>(tid)
                                         : target_cores[tid % target_cores.size()];
                if (!cancel_flag.load(std::memory_order_relaxed) && pin_fn) {
                    std::uint32_t b = 0U, a = 0U;
                    bool pinned = false;
                    StructuredError err{};
                    pin_fn(core, b, a, pinned, err);
                }
                if (!barrier.wait()) return;
                double acc = 0.0;
                for (std::uint32_t r = 0U; r < st.rounds; ++r) {
                    if (cancel_flag.load(std::memory_order_relaxed)) {
                        cancelled_inner.store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (std::uint32_t i = 0U; i < st.elements; ++i) {
                        acc += static_cast<double>(eval_cpu_fma_element(
                            st.input[i], st.iterations, kScale, kBias));
                    }
                }
                st.thread_sums[tid] = acc;
            } catch (...) {
                barrier.abort();
            }
        });

        if (!dispatched || barrier.aborted()) {
            ex.error_reason = "CPU stress worker thread execution failed";
            return ex;
        }
        if (cancelled_inner.load(std::memory_order_relaxed) ||
            cancel_flag.load(std::memory_order_relaxed)) {
            ex.error_reason = "Cancelled";
            return ex;
        }

        double total_sum = 0.0;
        for (double s : st.thread_sums) {
            total_sum += s;
        }
        if (st.inject_corruption) {
            total_sum += 1234.5;
        }
        ex.ok = true;
        ex.work_completed = st.work_flops;
        ex.actual_digest = format_fp6(total_sum);
        return ex;
    };

    op.validate = [](const PreparedWorkload& base, const SliceExecution& exec) -> ValidationReport {
        const auto& st = static_cast<const CpuStressPrepared&>(base);
        const double expected_total =
            st.expected_per_thread_sum * static_cast<double>(st.thread_count);
        ValidationReport vr{};
        vr.checked = true;
        vr.expected_digest = format_fp6(expected_total);
        vr.actual_digest = exec.actual_digest;
        char* endp = nullptr;
        const double actual = std::strtod(exec.actual_digest.c_str(), &endp);
        const bool parsed =
            (endp == exec.actual_digest.c_str() + exec.actual_digest.size()) &&
            std::isfinite(actual);
        const double tol = std::max(1e-2, std::abs(expected_total) * 1e-5);
        vr.passed = parsed && (std::abs(actual - expected_total) <= tol);
        vr.detail = vr.passed ? "CPU sustained FMA slice verified"
                              : "CPU sustained FMA checksum mismatch";
        return vr;
    };

    return op;
}

CpuWorkloadOps make_gpu_stress_workload(std::uint32_t preset_seconds,
                                        std::shared_ptr<gpu::IGpuComputeBackend> backend,
                                        const StressSuiteOptions& opts) {
    const std::uint32_t elements = opts.gpu_elements_override.value_or(262144U);
    const std::uint32_t iterations = opts.gpu_iterations_override.value_or(256U);
    constexpr float kScale = 0.9990234375f;
    constexpr float kBias = 0.0009765625f;
    const std::uint64_t work_flops =
        static_cast<std::uint64_t>(elements) * static_cast<std::uint64_t>(iterations) * 16ULL;
    const std::uint64_t required_bytes =
        static_cast<std::uint64_t>(elements) * sizeof(float) * 3ULL;

    StressWorkloadMeta sm{};
    sm.preset_seconds = preset_seconds;
    sm.sample_interval_ms = kDefaultStressSampleIntervalMs;

    CpuWorkloadOps op{};
    op.spec = WorkloadSpec{
        "stress.gpu.sustained",
        "GPU Sustained Stress (" + std::to_string(preset_seconds / 60U) + "m)",
        "1.0",
        "spv:" + std::string(gpu::shaders::kFmaFp32SpvSha256.substr(0, 16)) + ":stress:e=" +
            std::to_string(elements) + ":i=" + std::to_string(iterations) + ":p=" +
            std::to_string(preset_seconds),
        "fp32",
        "vulkan_ouncevk",
        "offscreen_compute",
        "GFLOP/s",
        "flops",
        1U,
        1U,
        1U,
        required_bytes,
        work_flops,
        "",
        "stress",
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        sm,
    };

    op.prepare = [backend, spec = op.spec, elements, iterations, work_flops, opts](std::string&) {
        auto st = std::make_unique<GpuStressPrepared>();
        st->backend = backend;
        st->elements = elements;
        st->iterations = iterations;
        st->work_flops = work_flops;
        st->inject_corruption = opts.inject_validation_corruption;
        st->dispatch = gpu::GpuDispatchParams{
            gpu::GpuKernelKind::Fp32Fma,
            spec.test_id,
            gpu::shaders::kFmaFp32SpvWords.data(),
            gpu::shaders::kFmaFp32SpvWords.size(),
            std::string(gpu::shaders::kFmaFp32SpvSha256),
            64U,
            elements,
            iterations,
            kScale,
            kBias,
            1U,
            500'000'000ULL,
            spec.required_bytes,
        };
        if (!backend) {
            st->unavailable = true;
            st->unsupported_error = StructuredError{
                "vulkan",
                gpu::format_vk_result(-3),
                "Vulkan compute backend unavailable (no CPU fallback)",
                spec.test_id,
            };
            return st;
        }
        const auto& caps = backend->capabilities();
        if (!caps.available) {
            st->unavailable = true;
            st->unsupported_error =
                caps.fatal_error.has_value()
                    ? to_vk_structured_error(*caps.fatal_error, spec.test_id)
                    : StructuredError{
                          "vulkan",
                          gpu::format_vk_result(caps.init_result != 0 ? caps.init_result : -3),
                          "Vulkan context unavailable (no CPU fallback)",
                          spec.test_id,
                      };
            return st;
        }
        st->input_bytes.resize(static_cast<std::size_t>(elements) * sizeof(float));
        auto* in_f = reinterpret_cast<float*>(st->input_bytes.data());
        for (std::uint32_t i = 0U; i < elements; ++i) {
            in_f[i] = static_cast<float>(i % 64U) * 0.03125f;
        }
        return st;
    };

    op.run_slice = [](PreparedWorkload& base,
                      const std::vector<std::int32_t>&,
                      const PinFn&,
                      const std::atomic<bool>& cancel_flag) -> SliceExecution {
        auto& st = static_cast<GpuStressPrepared&>(base);
        if (st.unavailable) {
            return SliceExecution{
                false,
                0ULL,
                "",
                st.unsupported_error ? st.unsupported_error->reason : "Vulkan unavailable",
                std::nullopt,
                st.backend ? st.backend->capabilities().recommended_timing_method
                           : "wall_clock_fence",
                st.unsupported_error,
                false,
                true,
            };
        }
        if (st.backend->is_device_lost()) {
            return SliceExecution{
                false,
                0ULL,
                "",
                "Stopped after VK_ERROR_DEVICE_LOST",
                std::nullopt,
                st.backend->capabilities().recommended_timing_method,
                StructuredError{
                    "vulkan",
                    gpu::format_vk_result(-4),
                    "Vulkan device lost",
                    st.dispatch.test_id,
                },
                true,
                false,
            };
        }

        st.last_output_bytes.clear();
        const gpu::GpuDispatchResult dres = st.backend->dispatch_compute(
            st.dispatch, st.input_bytes, st.last_output_bytes, cancel_flag);
        if (!dres.ok) {
            const bool is_oom =
                dres.insufficient_memory || gpu::is_vulkan_oom_result(dres.vk_result);
            StructuredError err =
                dres.error.has_value()
                    ? to_vk_structured_error(*dres.error, st.dispatch.test_id)
                    : StructuredError{
                          "vulkan",
                          gpu::format_vk_result(dres.vk_result),
                          is_oom ? "Insufficient GPU memory for stress compute workload"
                                 : (dres.timed_out ? "Vulkan fence wait timed out"
                                                   : "Vulkan dispatch failed"),
                          st.dispatch.test_id,
                      };
            if (is_oom) {
                return SliceExecution{
                    false,
                    0ULL,
                    "",
                    err.reason,
                    std::nullopt,
                    dres.timing_method,
                    err,
                    false,
                    false,
                    true,
                    dres.required_bytes > 0ULL ? dres.required_bytes : st.dispatch.required_bytes,
                    dres.available_bytes,
                };
            }
            return SliceExecution{
                false,
                0ULL,
                "",
                err.reason,
                std::nullopt,
                dres.timing_method,
                err,
                dres.device_lost,
                dres.unsupported,
            };
        }

        if (st.inject_corruption && st.last_output_bytes.size() >= sizeof(float)) {
            float bad = -999.0f;
            std::memcpy(st.last_output_bytes.data(), &bad, sizeof(float));
        }

        return SliceExecution{
            true,
            st.work_flops,
            "gpu_stress_dispatch_ok",
            "",
            dres.duration_ns,
            dres.timing_method,
            std::nullopt,
            false,
            false,
        };
    };

    op.validate = [elements, iterations](const PreparedWorkload& base,
                                         const SliceExecution&) -> ValidationReport {
        const auto& st = static_cast<const GpuStressPrepared&>(base);
        const std::size_t expected_bytes = static_cast<std::size_t>(elements) * sizeof(float);
        if (st.last_output_bytes.size() != expected_bytes) {
            return ValidationReport{
                true,
                false,
                "len=" + std::to_string(expected_bytes),
                "len=" + std::to_string(st.last_output_bytes.size()),
                "GPU stress output buffer size mismatch",
            };
        }
        constexpr float kScale = 0.9990234375f;
        constexpr float kBias = 0.0009765625f;
        const auto* in_f = reinterpret_cast<const float*>(st.input_bytes.data());
        const auto* out_f = reinterpret_cast<const float*>(st.last_output_bytes.data());
        double max_err = 0.0;
        std::size_t worst_idx = 0U;
        for (std::uint32_t i = 0U; i < elements; ++i) {
            const float out_v = out_f[i];
            if (!std::isfinite(out_v)) {
                return ValidationReport{
                    true,
                    false,
                    "finite",
                    "non-finite",
                    "Non-finite GPU stress output at index " + std::to_string(i),
                };
            }
            if ((i < 64U) || ((i & 1023U) == 0U) || (i + 1U == elements)) {
                const float exp_v = reference_fma_fp32_element(in_f[i], iterations, kScale, kBias);
                const double err = std::abs(static_cast<double>(out_v) - static_cast<double>(exp_v));
                if (err > max_err) {
                    max_err = err;
                    worst_idx = i;
                }
            }
        }
        const bool ok = max_err <= 1e-3;
        return ValidationReport{
            true,
            ok,
            format_fp6(reference_fma_fp32_element(in_f[worst_idx], iterations, kScale, kBias)),
            format_fp6(out_f[worst_idx]),
            ok ? ("GPU sustained FP32 FMA verified (max_err=" + format_fp6(max_err) + ")")
               : ("GPU sustained FP32 FMA mismatch at idx=" + std::to_string(worst_idx)),
        };
    };

    return op;
}

}  // namespace

namespace {

[[nodiscard]] bool thermal_reading_sane(const platform::ProbeValue<std::int32_t>& probe,
                                        std::int32_t& value_out) noexcept {
    if (!probe.ok() || !probe.value.has_value()) {
        return false;
    }
    value_out = *probe.value;
    return value_out >= kThermalSaneMinMc && value_out <= kThermalSaneMaxMc;
}

}  // namespace

bool is_thermal_sensor_valid(const platform::SystemProbeSnapshot& snap) noexcept {
    std::int32_t soc = 0;
    std::int32_t pcb = 0;
    return thermal_reading_sane(snap.soc_temp_mc, soc) && thermal_reading_sane(snap.pcb_temp_mc, pcb);
}

ThermalAbortDecision evaluate_stress_thermal_abort(const platform::SystemProbeSnapshot& snap) {
    std::int32_t soc = 0;
    std::int32_t pcb = 0;
    const bool soc_ok = thermal_reading_sane(snap.soc_temp_mc, soc);
    const bool pcb_ok = thermal_reading_sane(snap.pcb_temp_mc, pcb);
    if (!soc_ok || !pcb_ok) {
        std::string which;
        if (!soc_ok) {
            which += "soc_temp_mc";
        }
        if (!pcb_ok) {
            if (!which.empty()) {
                which += ", ";
            }
            which += "pcb_temp_mc";
        }
        return ThermalAbortDecision{
            ThermalAbortKind::SensorLost,
            StructuredError{
                "thermal",
                "THERMAL_SENSOR_LOST",
                "Required thermal sensor lost or outside the sane window (" + which +
                    "). Sustained stress stopped. Clocks, fans, and system thermal limits were not changed.",
                which,
            },
        };
    }
    if (soc >= kSoftwareSocAbortTempMc || pcb >= kSoftwarePcbAbortTempMc) {
        std::string reason = "Software thermal protection stopped the run at SoC " +
                             std::to_string(soc) + " mC / PCB " + std::to_string(pcb) +
                             " mC. Defaults are SoC >= " + std::to_string(kSoftwareSocAbortTempMc) +
                             " mC (80 C) or PCB >= " + std::to_string(kSoftwarePcbAbortTempMc) +
                             " mC (65 C). These are conservative software defaults, not official hardware limits. "
                             "Clocks, fans, and system thermal limits were not changed.";
        return ThermalAbortDecision{
            ThermalAbortKind::ThresholdExceeded,
            StructuredError{"thermal", "THERMAL_THRESHOLD_EXCEEDED", std::move(reason), "soc_temp_mc,pcb_temp_mc"},
        };
    }
    return {};
}

const char* make_stress_suite_id(StressTarget target, StressPreset preset) noexcept {
    if (target == StressTarget::Gpu) {
        switch (preset) {
            case StressPreset::Min5:
                return "stress_gpu_5m";
            case StressPreset::Min10:
                return "stress_gpu_10m";
            case StressPreset::Min20:
                return "stress_gpu_20m";
        }
        return "stress_gpu_5m";
    }
    switch (preset) {
        case StressPreset::Min5:
            return "stress_cpu_5m";
        case StressPreset::Min10:
            return "stress_cpu_10m";
        case StressPreset::Min20:
            return "stress_cpu_20m";
    }
    return "stress_cpu_5m";
}

bool is_stress_suite_id(std::string_view suite_id) noexcept {
    return suite_id == "stress" || suite_id == "stress_cpu_5m" || suite_id == "stress_cpu_10m" ||
           suite_id == "stress_cpu_20m" || suite_id == "stress_gpu_5m" ||
           suite_id == "stress_gpu_10m" || suite_id == "stress_gpu_20m";
}

bool is_gpu_stress_suite_id(std::string_view suite_id) noexcept {
    return suite_id == "stress_gpu_5m" || suite_id == "stress_gpu_10m" ||
           suite_id == "stress_gpu_20m";
}

std::uint32_t stress_suite_preset_seconds(std::string_view suite_id) noexcept {
    if (suite_id.size() >= 4U && suite_id.substr(suite_id.size() - 4U) == "_20m") {
        return 1200U;
    }
    if (suite_id.size() >= 4U && suite_id.substr(suite_id.size() - 4U) == "_10m") {
        return 600U;
    }
    return 300U;
}

std::vector<CpuWorkloadOps> build_p1_stress_suite(
    std::string_view suite_id,
    RunProfile /*profile*/,
    const std::vector<std::int32_t>& permitted_cores,
    std::shared_ptr<gpu::IGpuComputeBackend> gpu_backend,
    const StressSuiteOptions& opts) {
    const std::uint32_t preset_s = stress_suite_preset_seconds(suite_id);
    std::vector<CpuWorkloadOps> suite;
    suite.reserve(1U);
    if (is_gpu_stress_suite_id(suite_id)) {
        if (!gpu_backend) {
            gpu_backend = gpu::create_default_gpu_backend(gpu::probe_default_vulkan_capabilities());
        }
        suite.push_back(make_gpu_stress_workload(preset_s, std::move(gpu_backend), opts));
    } else {
        suite.push_back(make_cpu_stress_workload(preset_s, permitted_cores, opts));
    }
    return suite;
}

}  // namespace kaibench::bench
