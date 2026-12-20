#pragma once

#include "bench/types.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace kaibench::bench {

struct WorkloadSpec {
    std::string test_id{};
    std::string display_name{};
    std::string workload_version{"1.0"};
    std::string dataset_digest{};
    std::string precision{};
    std::string backend{};
    std::string workload_mode{"single_core"};
    std::string unit{};
    std::string work_unit{};
    std::uint32_t thread_count{1};
    std::uint32_t warmup_count{1};
    std::uint32_t sample_count{3};
    std::uint64_t required_bytes{0};
    std::uint64_t work_count{0};
    std::string scaling_group{};
    std::string suite{"cpu"};
    std::optional<MemoryWorkloadMeta> memory_meta{};
    std::optional<std::string> resolution{};
    std::optional<GraphicsWorkloadMeta> graphics_meta{};
    std::optional<StorageWorkloadMeta> storage_meta{};
    std::optional<StressWorkloadMeta> stress_meta{};
};

/// Opaque prepared dataset/buffers allocated during preflight outside timed windows.
struct PreparedWorkload {
    virtual ~PreparedWorkload() = default;
};

struct WorkerCoreSample {
    std::uint32_t worker_index{0};
    std::optional<std::int32_t> target_core{};
    std::optional<std::uint32_t> observed_core_before{};
    std::optional<std::uint32_t> observed_core_after{};
    bool pin_requested{false};
    bool pin_attempted{false};
    bool pin_succeeded{false};
    bool migrated{false};
    std::optional<StructuredError> error{};
};

struct SliceExecution {
    bool ok{false};
    std::uint64_t work_completed{0};
    std::string actual_digest{};
    std::string error_reason{};
    std::optional<std::uint64_t> measured_duration_ns{};
    std::string timing_method{};
    std::optional<StructuredError> error{};
    bool abort_suite{false};
    bool is_unsupported{false};
    bool is_insufficient_memory{false};
    std::uint64_t required_bytes{0ULL};
    std::optional<std::uint64_t> available_bytes{};
    std::optional<std::uint64_t> cpu_submit_ns{};
    std::vector<std::uint64_t> frame_durations_ns{};
    std::string color_format{};
    std::string depth_format{};
    std::optional<std::uint64_t> cpu_record_ns{};
    std::optional<std::uint64_t> cpu_queue_submit_ns{};
    std::uint32_t sample_count_msaa{1U};
    std::vector<WorkerCoreSample> worker_observations{};
};

struct ControlSliceResult {
    std::uint64_t logical_work_completed{0};
    std::uint64_t measured_work_completed{0};
    std::optional<std::uint64_t> full_duration_ns{};
};

struct CpuWorkloadOps {
    WorkloadSpec spec{};
    std::function<std::unique_ptr<PreparedWorkload>(std::string& error_out)> prepare{};
    std::function<SliceExecution(PreparedWorkload& state,
                                 const std::vector<std::int32_t>& target_cores,
                                 const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>& worker_pin_fn,
                                 const std::atomic<bool>& cancel_flag)> run_slice{};
    std::function<ValidationReport(const PreparedWorkload& state, const SliceExecution& exec)> validate{};
    std::function<ControlSliceResult(PreparedWorkload& state, const std::function<std::uint64_t()>& now_ns)> run_control_slice{};
    std::function<bool(PreparedWorkload& state,
                       const std::vector<std::int32_t>& target_cores,
                       const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>& worker_pin_fn,
                       const std::function<std::optional<std::uint32_t>()>& observe_cpu_fn,
                       std::vector<WorkerCoreSample>* setup_observations_out,
                       std::string& error_out)> setup_workers{};
    /// Optional teardown. A returned error is recorded on the report and does not
    /// rewrite a completed measurement.
    std::function<std::optional<StructuredError>(PreparedWorkload& state)> release_resources{};
};

/// Builds the P0 CPU workload suite for the requested profile and permitted core list.
/// Never invents cores outside permitted_cores; falls back to {0} only when empty on host fallback.
[[nodiscard]] std::vector<CpuWorkloadOps> build_p0_cpu_suite(
    RunProfile profile,
    const std::vector<std::int32_t>& permitted_cores);

/// Returns compiled libzstd version string (e.g., "1.5.7").
[[nodiscard]] std::string compiled_zstd_version();

/// Reference FIPS 180-4 SHA-256 hex digest helper (used for workload validation & tests).
[[nodiscard]] std::string sha256_hex(const std::uint8_t* data, std::size_t len);

/// Exposes fault-injection test hook: corrupts prepared output digest before validation when enabled.
[[nodiscard]] ValidationReport validate_digest_match(const std::string& expected,
                                                     const std::string& actual,
                                                     const std::string& detail);

}  // namespace kaibench::bench
