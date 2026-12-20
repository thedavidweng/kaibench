#pragma once

#include "bench/cpu_workloads.hpp"
#include "bench/types.hpp"
#include "gpu/vulkan_backend.hpp"
#include "platform/host_profile.hpp"
#include "platform/system_probes.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kaibench::bench {

struct RunnerProgress {
    RunnerState state{RunnerState::Idle};
    RunProfile profile{RunProfile::Quick};
    std::string current_test_id{};
    std::string current_test_name{};
    std::uint32_t completed_steps{0};
    std::uint32_t total_steps{0};
    std::uint32_t current_sample{0};
    std::uint32_t total_samples{0};
    bool cancel_requested{false};
    bool in_timed_slice{false};
    std::string last_report_path{};
    std::string status_detail{};
    bool persist_attempted{false};
    bool persist_succeeded{false};
    bool persist_failed{false};
    std::string persist_error_reason{};
};

struct PinResult {
    bool pin_supported{false};
    bool succeeded{false};
    std::uint32_t raw_result{0};
    std::string error_reason{};
};

struct PersistReportResult {
    bool ok{false};
    std::string final_path{};
    StructuredError error{};
};

struct PlatformHooks {
    std::function<std::uint64_t()> now_ns{};
    std::function<std::uint64_t()> tick_freq_hz{};
    std::string timing_method{};
    std::function<PinResult(std::int32_t core_id)> pin_current_thread{};
    std::function<std::optional<std::uint32_t>()> current_processor_id{};
    std::function<platform::SystemProbeSnapshot()> refresh_probes{};
    std::function<platform::SystemProbeSnapshot()> poll_mode_state{};
    std::function<std::vector<CpuWorkloadOps>(RunProfile, const std::vector<std::int32_t>&)> build_suite{};
    std::function<PersistReportResult(const std::string& report_dir, const BenchmarkReport& report)> persist_report{};
    std::shared_ptr<gpu::IGpuBackend> gpu_backend{};
    std::function<std::shared_ptr<gpu::IGpuBackend>(const std::atomic<bool>& cancel_flag)> prepare_gpu_phase{};
    std::uint64_t safety_margin_bytes{32ULL * 1024ULL * 1024ULL};
    std::optional<std::uint64_t> override_available_bytes{};
    std::optional<std::uint64_t> override_available_storage_bytes{};
    std::string storage_temp_dir{};
    std::optional<std::uint64_t> stress_duration_ns_override{};
    std::optional<std::uint64_t> stress_sample_interval_ns_override{};
    std::optional<platform::HostObservation> startup_host_observation{};
    std::function<platform::HostObservation()> collect_post_init_host_observation{};
    /// True only for the on-device process. Not a hardware-qualification flag.
    bool host_profile_device_process{false};
    /// `unknown`, `ns1`, or `ns2`. Build target or an explicit label, never a Program ID inference.
    std::string console_generation{"unknown"};
    /// Opt-in ladder seams. Empty callbacks use aligned_alloc, page touch, and free.
    std::function<platform::AllocationBlock(std::uint64_t bytes, std::uint64_t alignment)>
        allocation_allocate{};
    std::function<void(void* ptr, std::uint64_t bytes)> allocation_release{};
    std::function<platform::PageCheck(void* ptr, std::uint64_t bytes)> allocation_verify{};
    std::vector<std::uint64_t> allocation_steps{};
    platform::MemoryQueryFn memory_query{};
    platform::AddressSpaceWalkConfig address_space_walk{};
};

struct RunConfig {
    RunProfile profile{RunProfile::Quick};
    std::string suite{"cpu"};
    std::string report_dir{};
    std::string run_id_override{};
    bool persist_to_disk{true};
    /// Set only for an explicit opt-in. This is the ladder ceiling, not one allocation.
    /// The read-only scan leaves it empty.
    std::optional<std::uint64_t> host_allocation_bytes{};
    std::uint64_t host_allocation_alignment{platform::kHostAllocationDefaultAlignment};
};

/// Returns default live PlatformHooks for the active target (NS2 SVCs/armGetSystemTick vs host steady_clock).
[[nodiscard]] PlatformHooks default_platform_hooks();

/// Extracts permitted core IDs from SystemProbeSnapshot::allowed_core_mask (returns empty when unavailable).
[[nodiscard]] std::vector<std::int32_t> extract_permitted_cores(const platform::SystemProbeSnapshot& snap);

/// Computes conservative safe available memory bytes before allocation (nullopt if no memory probe is ok).
/// Distinguishes process remaining, allocator free, largest free block, and heap override fallback.
[[nodiscard]] std::optional<std::uint64_t> compute_available_memory_bytes(
    const platform::SystemProbeSnapshot& snap);

/// Suite-aware available memory ceiling: CPU/Memory use CPU heap allocator headroom when available
/// (because libounce pre-maps heap override into UsedMemorySize), while GPU uses unmapped process headroom.
[[nodiscard]] std::optional<std::uint64_t> compute_available_memory_bytes_for_suite(
    const platform::SystemProbeSnapshot& snap,
    std::string_view suite);

class ImmutableReportSnapshot {
    std::shared_ptr<const BenchmarkReport> report_;

public:
    explicit ImmutableReportSnapshot(std::shared_ptr<const BenchmarkReport> report)
        : report_(std::move(report)),
          schema_version(report_->schema_version),
          run_id(report_->run_id),
          suite(report_->suite),
          profile(report_->profile),
          status(report_->status),
          created_at_utc(report_->created_at_utc),
          created_at_epoch_s(report_->created_at_epoch_s),
          started_at_ns(report_->started_at_ns),
          finished_at_ns(report_->finished_at_ns),
          build_info(report_->build_info),
          environment(report_->environment),
          probes(report_->probes),
          results(report_->results),
          errors(report_->errors),
          inferences(report_->inferences),
          host_profile(report_->host_profile) {}

    const std::string& schema_version;
    const std::string& run_id;
    const std::string& suite;
    const RunProfile& profile;
    const RunStatus& status;
    const std::string& created_at_utc;
    const std::uint64_t& created_at_epoch_s;
    const std::uint64_t& started_at_ns;
    const std::uint64_t& finished_at_ns;
    const BuildInfo& build_info;
    const EnvironmentInfo& environment;
    const platform::SystemProbeSnapshot& probes;
    const std::vector<WorkloadResult>& results;
    const std::vector<StructuredError>& errors;
    const std::vector<CacheTransitionInference>& inferences;
    const std::optional<platform::HostProfile>& host_profile;

    [[nodiscard]] const BenchmarkReport& get() const noexcept { return *report_; }
    operator const BenchmarkReport&() const noexcept { return *report_; }
    [[nodiscard]] const BenchmarkReport* operator->() const noexcept { return report_.get(); }
};

/// UI-independent asynchronous benchmark runner with atomic cancellation and slice-freeze isolation.
class BenchmarkRunner {
public:
    BenchmarkRunner() = default;
    ~BenchmarkRunner();

    BenchmarkRunner(const BenchmarkRunner&) = delete;
    BenchmarkRunner& operator=(const BenchmarkRunner&) = delete;

    /// Starts a benchmark run if idle; returns false if a run is already active.
    bool start(const RunConfig& config,
               const platform::SystemProbeSnapshot& initial_probes,
               PlatformHooks hooks = default_platform_hooks());

    /// Signals cooperative cancellation (non-blocking, safe from UI/HID thread).
    void request_cancel() noexcept;

    /// Returns true while a timed measurement slice is executing (UI should freeze redraws & telemetry).
    [[nodiscard]] bool in_timed_slice() const noexcept {
        return in_timed_slice_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool is_running() const noexcept {
        return running_.load(std::memory_order_acquire);
    }

    /// Holds the timing gate through a UI frame. An empty lock means a slice owns it.
    [[nodiscard]] std::unique_lock<std::mutex> try_lock_presentation() {
        return std::unique_lock(presentation_mutex_, std::try_to_lock);
    }

    [[nodiscard]] RunnerProgress snapshot_progress() const;

    /// Waits for the background run thread to finish.
    void wait();

    /// Returns the finished report (available once !is_running()).
    [[nodiscard]] ImmutableReportSnapshot latest_report() const;

private:
    void execute_run(RunConfig config,
                     platform::SystemProbeSnapshot initial_probes,
                     PlatformHooks hooks);

    void execute_workloads(const RunConfig& config,
                           const platform::SystemProbeSnapshot& initial_probes,
                           const PlatformHooks& hooks, BenchmarkReport& report,
                           std::uint32_t& total_steps, std::uint32_t& completed_steps);

    std::mutex presentation_mutex_{};
    mutable std::mutex mtx_{};
    std::thread worker_{};
    std::atomic<bool> running_{false};
    std::atomic<bool> cancel_requested_{false};
    std::atomic<bool> in_timed_slice_{false};
    RunnerProgress progress_{};
    std::shared_ptr<const BenchmarkReport> latest_report_{};
    std::uint64_t run_counter_{0};
};

}  // namespace kaibench::bench
