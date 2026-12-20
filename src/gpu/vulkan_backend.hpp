#pragma once

#include "gpu/vulkan_probe.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace kaibench::gpu {

using VkHandle = std::uint64_t;
inline constexpr VkHandle kNullVkHandle = 0ULL;

enum class GpuKernelKind {
    Fp32Fma,
    Fp16Fma,
    BufferBandwidth,
};

struct GpuDispatchParams {
    GpuKernelKind kernel{GpuKernelKind::Fp32Fma};
    std::string test_id{};
    const std::uint32_t* spirv_words{nullptr};
    std::size_t spirv_word_count{0};
    std::string spirv_sha256{};
    std::uint32_t workgroup_size_x{64U};
    std::uint32_t element_count{0U};
    std::uint32_t iterations{0U};
    float scale{0.0f};
    float bias{0.0f};
    std::uint32_t passes{1U};
    std::uint64_t fence_timeout_ns{500'000'000ULL};
    std::uint64_t required_bytes{0ULL};
};

struct GpuDispatchResult {
    bool ok{false};
    std::int32_t vk_result{0};
    bool device_lost{false};
    bool timed_out{false};
    bool unsupported{false};
    std::string timing_method{"wall_clock_fence"};
    std::uint64_t duration_ns{0};
    std::optional<VulkanErrorRecord> error{};
    bool insufficient_memory{false};
    std::uint64_t required_bytes{0ULL};
    std::optional<std::uint64_t> available_bytes{};
    bool cancelled{false};
    std::uint64_t device_allocated_bytes{0ULL};
    std::uint64_t host_visible_allocated_bytes{0ULL};
};

enum class GpuGraphicsWorkloadKind {
    GeometryThroughput,
    FillRate,
    TextureSampling,
    TechnicalPbr,
    DrawSubmission,
};

struct GpuGraphicsParams {
    GpuGraphicsWorkloadKind kind{GpuGraphicsWorkloadKind::GeometryThroughput};
    std::string test_id{};
    std::uint32_t width{1280U};
    std::uint32_t height{720U};
    const std::uint32_t* vert_spirv_words{nullptr};
    std::size_t vert_spirv_word_count{0};
    const std::uint32_t* frag_spirv_words{nullptr};
    std::size_t frag_spirv_word_count{0};
    std::string vert_sha256{};
    std::string frag_sha256{};
    std::uint32_t frames_per_slice{4U};
    std::uint32_t batch_count{1U};
    std::uint64_t required_bytes{0ULL};
    std::uint64_t fence_timeout_ns{500'000'000ULL};
};

struct GpuGraphicsResult {
    bool ok{false};
    std::int32_t vk_result{0};
    bool device_lost{false};
    bool timed_out{false};
    bool unsupported{false};
    bool insufficient_memory{false};
    std::uint64_t required_bytes{0ULL};
    std::optional<std::uint64_t> available_bytes{};
    std::string timing_method{"wall_clock_fence"};
    std::string color_format{"R8G8B8A8_UNORM"};
    std::string depth_format{"D32_SFLOAT"};
    std::vector<std::uint64_t> frame_gpu_ns{};
    std::vector<std::uint64_t> frame_cpu_submit_ns{};
    std::uint64_t total_gpu_ns{0ULL};
    std::uint64_t total_cpu_submit_ns{0ULL};
    std::optional<VulkanErrorRecord> error{};
    bool cancelled{false};
    std::uint32_t sample_count_msaa{1U};
    std::vector<std::uint64_t> frame_cpu_record_ns{};
    std::vector<std::uint64_t> frame_cpu_queue_submit_ns{};
    std::uint64_t total_cpu_record_ns{0ULL};
    std::uint64_t total_cpu_queue_submit_ns{0ULL};
    std::uint64_t device_allocated_bytes{0ULL};
    std::uint64_t host_visible_allocated_bytes{0ULL};
};

enum class VulkanDepthFormat {
    D32Sfloat,
    D24UnormS8Uint,
    D16Unorm,
};

enum class VulkanBufferKind {
    DeviceStorage,
    ComputeStaging,
    UploadStaging,
    VertexBuffer,
    IndexBuffer,
    ReadbackStaging,
};

enum class VulkanImageKind {
    ColorTarget,
    DepthTarget,
    SampledTexture,
};

/// One leg of a batched transfer upload: staging buffer copy or texture image upload.
struct VulkanTransferCopy {
    VkHandle staging_buf{kNullVkHandle};
    VkHandle dst_buffer{kNullVkHandle};
    VkHandle dst_image{kNullVkHandle};
    std::uint64_t size{0ULL};
    std::uint32_t width{0U};
    std::uint32_t height{0U};
    bool is_image{false};
};

/// Narrow seam abstracting Vulkan device/resource/submission calls for OunceVK and host fault injection.
class IVulkanDeviceOps {
public:
    virtual ~IVulkanDeviceOps() = default;

    [[nodiscard]] virtual std::uint64_t monotonic_now_ns() noexcept = 0;

    virtual std::int32_t create_instance(std::uint32_t& out_api_version, VkHandle& out_instance) = 0;
    virtual void destroy_instance(VkHandle instance) = 0;
    virtual std::int32_t enumerate_first_physical_device(VkHandle instance, VkHandle& out_phys_device) = 0;
    virtual std::int32_t create_device(VkHandle phys_device,
                                       const std::vector<std::uint32_t>& queue_families,
                                       bool enable_fp16,
                                       std::uint32_t device_api_version,
                                       VkHandle& out_device) = 0;
    virtual void destroy_device(VkHandle device) = 0;
    virtual void get_device_queue(VkHandle device, std::uint32_t queue_family_index, VkHandle& out_queue) = 0;
    virtual std::int32_t device_wait_idle(VkHandle device) = 0;
    virtual std::int32_t queue_wait_idle(VkHandle queue) = 0;

    virtual std::int32_t query_device_memory_budget(VkHandle phys_device,
                                                    bool budget_ext_supported,
                                                    std::vector<VulkanMemoryHeapInfo>& out_heaps) = 0;
    virtual VulkanDepthFormat select_depth_format(VkHandle phys_device) = 0;

    virtual std::int32_t create_command_pool(VkHandle device,
                                             std::uint32_t queue_family_index,
                                             VkHandle& out_pool) = 0;
    virtual void destroy_command_pool(VkHandle device, VkHandle pool) = 0;
    virtual std::int32_t allocate_command_buffer(VkHandle device, VkHandle pool, VkHandle& out_cmd) = 0;
    virtual std::int32_t reset_command_buffer(VkHandle cmd) = 0;

    virtual std::int32_t create_fence(VkHandle device, VkHandle& out_fence) = 0;
    virtual void destroy_fence(VkHandle device, VkHandle fence) = 0;
    virtual std::int32_t reset_fence(VkHandle device, VkHandle fence) = 0;
    virtual std::int32_t get_fence_status(VkHandle device, VkHandle fence) = 0;
    virtual std::int32_t wait_for_fence(VkHandle device, VkHandle fence, std::uint64_t timeout_ns) = 0;

    virtual std::int32_t create_timestamp_query_pool(VkHandle device,
                                                     std::uint32_t query_count,
                                                     VkHandle& out_pool) = 0;
    virtual void destroy_query_pool(VkHandle device, VkHandle pool) = 0;
    virtual std::int32_t get_timestamp_query_results(VkHandle device,
                                                     VkHandle pool,
                                                     std::uint64_t& out_start,
                                                     std::uint64_t& out_end) = 0;

    virtual std::int32_t create_allocated_buffer(VkHandle device,
                                                 VkHandle phys_device,
                                                 std::uint64_t size,
                                                 VulkanBufferKind kind,
                                                 VkHandle& out_buf,
                                                 VkHandle& out_mem,
                                                 std::uint64_t& out_alloc_size,
                                                 std::string& out_failed_op) = 0;
    virtual void destroy_buffer(VkHandle device, VkHandle buf) = 0;
    virtual void free_memory(VkHandle device, VkHandle mem) = 0;
    virtual std::int32_t write_mapped_memory(VkHandle device,
                                             VkHandle mem,
                                             const void* data,
                                             std::size_t size) = 0;
    virtual std::int32_t read_mapped_memory(VkHandle device,
                                            VkHandle mem,
                                            void* out_data,
                                            std::size_t size) = 0;

    virtual std::int32_t create_compute_descriptor_set_layout(VkHandle device, VkHandle& out_layout) = 0;
    virtual void destroy_descriptor_set_layout(VkHandle device, VkHandle layout) = 0;
    virtual std::int32_t create_compute_pipeline_layout(VkHandle device,
                                                        VkHandle desc_layout,
                                                        std::uint32_t push_constant_size,
                                                        VkHandle& out_layout) = 0;
    virtual void destroy_pipeline_layout(VkHandle device, VkHandle layout) = 0;
    virtual std::int32_t create_compute_descriptor_pool_and_sets(VkHandle device,
                                                                 VkHandle desc_layout,
                                                                 VkHandle& out_pool,
                                                                 VkHandle& out_set_ab,
                                                                 VkHandle& out_set_ba) = 0;
    virtual void destroy_descriptor_pool(VkHandle device, VkHandle pool) = 0;
    virtual void update_compute_descriptor_sets(VkHandle device,
                                                VkHandle set_ab,
                                                VkHandle set_ba,
                                                VkHandle buf_a,
                                                VkHandle buf_b,
                                                std::uint64_t size) = 0;

    virtual std::int32_t create_shader_module(VkHandle device,
                                              const std::uint32_t* words,
                                              std::size_t word_count,
                                              VkHandle& out_mod) = 0;
    virtual void destroy_shader_module(VkHandle device, VkHandle mod) = 0;
    virtual std::int32_t create_compute_pipeline(VkHandle device,
                                                 VkHandle layout,
                                                 VkHandle mod,
                                                 VkHandle& out_pipe) = 0;
    virtual void destroy_pipeline(VkHandle device, VkHandle pipe) = 0;

    /// Optional batching capability: when false, callers fall back to split per-copy submissions.
    [[nodiscard]] virtual bool supports_batched_compute_recording() const noexcept { return false; }
    [[nodiscard]] virtual bool supports_batched_transfer_recording() const noexcept { return false; }

    /// Records transfer-in copy + compute dispatch + transfer-out copy into one command buffer.
    /// Only called when supports_batched_compute_recording() is true.
    virtual std::int32_t record_compute_transfer_pipeline(VkHandle cmd_buf,
                                                          VkHandle query_pool,
                                                          bool use_ts,
                                                          VkHandle pipeline,
                                                          VkHandle pipeline_layout,
                                                          VkHandle desc_set_ab,
                                                          VkHandle desc_set_ba,
                                                          VkHandle staging_buf,
                                                          VkHandle buf_a,
                                                          VkHandle final_buf,
                                                          std::uint64_t size,
                                                          const GpuDispatchParams& params) {
        (void)cmd_buf;
        (void)query_pool;
        (void)use_ts;
        (void)pipeline;
        (void)pipeline_layout;
        (void)desc_set_ab;
        (void)desc_set_ba;
        (void)staging_buf;
        (void)buf_a;
        (void)final_buf;
        (void)size;
        (void)params;
        return -8;  // VK_ERROR_FEATURE_NOT_PRESENT
    }

    /// Records several independent buffer copies into one command buffer.
    /// Only called when supports_batched_transfer_recording() is true.
    virtual std::int32_t record_transfer_batch(VkHandle cmd_buf,
                                               const VulkanTransferCopy* copies,
                                               std::size_t copy_count) {
        (void)cmd_buf;
        (void)copies;
        (void)copy_count;
        return -8;  // VK_ERROR_FEATURE_NOT_PRESENT
    }

    virtual std::int32_t record_buffer_copy(VkHandle cmd_buf,
                                            VkHandle src,
                                            VkHandle dst,
                                            std::uint64_t size,
                                            bool make_host_visible) = 0;
    virtual std::int32_t record_compute_dispatch(VkHandle cmd_buf,
                                                 VkHandle query_pool,
                                                 bool use_ts,
                                                 VkHandle pipeline,
                                                 VkHandle pipeline_layout,
                                                 VkHandle desc_set_ab,
                                                 VkHandle desc_set_ba,
                                                 const GpuDispatchParams& params) = 0;
    virtual std::int32_t queue_submit(VkHandle queue, VkHandle cmd_buf, VkHandle fence) = 0;

    virtual std::int32_t create_texture_descriptor_set_layout(VkHandle device, VkHandle& out_layout) = 0;
    virtual std::int32_t create_graphics_pipeline_layout(VkHandle device,
                                                         VkHandle optional_desc_layout,
                                                         std::uint32_t push_constant_size,
                                                         VkHandle& out_layout) = 0;
    virtual std::int32_t create_texture_descriptor_pool_and_set(VkHandle device,
                                                                VkHandle desc_layout,
                                                                VkHandle& out_pool,
                                                                VkHandle& out_set) = 0;
    virtual std::int32_t create_render_pass(VkHandle device,
                                            VulkanDepthFormat depth_format,
                                            VkHandle& out_render_pass) = 0;
    virtual void destroy_render_pass(VkHandle device, VkHandle render_pass) = 0;

    virtual std::int32_t create_allocated_image_2d(VkHandle device,
                                                   VkHandle phys_device,
                                                   std::uint32_t width,
                                                   std::uint32_t height,
                                                   VulkanImageKind kind,
                                                   VulkanDepthFormat depth_format,
                                                   VkHandle& out_img,
                                                   VkHandle& out_mem,
                                                   VkHandle& out_view,
                                                   std::uint64_t& out_alloc_size,
                                                   std::string& out_failed_op) = 0;
    virtual void destroy_image_view(VkHandle device, VkHandle view) = 0;
    virtual void destroy_image(VkHandle device, VkHandle img) = 0;
    virtual std::int32_t create_framebuffer(VkHandle device,
                                            VkHandle render_pass,
                                            VkHandle color_view,
                                            VkHandle depth_view,
                                            std::uint32_t width,
                                            std::uint32_t height,
                                            VkHandle& out_fb) = 0;
    virtual void destroy_framebuffer(VkHandle device, VkHandle fb) = 0;
    virtual std::int32_t create_sampler(VkHandle device, VkHandle& out_sampler) = 0;
    virtual void destroy_sampler(VkHandle device, VkHandle sampler) = 0;
    virtual void update_texture_descriptor_set(VkHandle device,
                                               VkHandle desc_set,
                                               VkHandle sampler,
                                               VkHandle image_view) = 0;

    virtual std::int32_t record_texture_upload(VkHandle cmd_buf,
                                               VkHandle staging_buf,
                                               VkHandle tex_image,
                                               std::uint32_t width,
                                               std::uint32_t height) = 0;
    virtual std::int32_t record_color_readback(VkHandle cmd_buf,
                                               VkHandle color_image,
                                               VkHandle staging_buf,
                                               std::uint32_t width,
                                               std::uint32_t height) = 0;
    virtual std::int32_t create_graphics_pipeline(VkHandle device,
                                                  VkHandle vert_mod,
                                                  VkHandle frag_mod,
                                                  VkHandle layout,
                                                  VkHandle render_pass,
                                                  GpuGraphicsWorkloadKind kind,
                                                  VkHandle& out_pipe) = 0;
    virtual std::int32_t record_graphics_frame(VkHandle cmd_buf,
                                               VkHandle query_pool,
                                               bool use_ts,
                                               VkHandle render_pass,
                                               VkHandle framebuffer,
                                               VkHandle pipeline,
                                               VkHandle pipe_layout_plain,
                                               VkHandle pipe_layout_tex,
                                               VkHandle tex_desc_set,
                                               VkHandle vbo,
                                               VkHandle ibo,
                                               std::uint32_t index_count,
                                               const GpuGraphicsParams& params,
                                               std::uint32_t frame_idx) = 0;
};

/// Shared capability/device-loss base for Vulkan compute and graphics backend seams.
class IGpuBackendBase {
public:
    virtual ~IGpuBackendBase() = default;

    [[nodiscard]] virtual const VulkanCapabilityReport& capabilities() const noexcept = 0;
    [[nodiscard]] virtual bool is_device_lost() const noexcept = 0;
};

/// Narrow seam owning Vulkan compute dispatch execution.
class IGpuComputeBackend : public virtual IGpuBackendBase {
public:
    ~IGpuComputeBackend() override = default;

    /// Executes one bounded GPU compute dispatch. Buffer allocation, upload, and readback
    /// occur outside the timed window; timing uses vk_timestamp or wall_clock_fence fallback.
    virtual GpuDispatchResult dispatch_compute(const GpuDispatchParams& params,
                                               const std::vector<std::uint8_t>& input_bytes,
                                               std::vector<std::uint8_t>& output_bytes,
                                               const std::atomic<bool>& cancel_flag) = 0;
};

/// Narrow seam owning offscreen fixed-resolution Vulkan graphics execution.
class IGpuGraphicsBackend : public virtual IGpuBackendBase {
public:
    ~IGpuGraphicsBackend() override = default;

    /// Executes one bounded offscreen graphics slice at params.width x params.height.
    /// Render target allocation, asset upload, and readback occur outside timed windows.
    virtual GpuGraphicsResult execute_graphics(const GpuGraphicsParams& params,
                                               std::vector<std::uint8_t>& out_rgba_bytes,
                                               const std::atomic<bool>& cancel_flag) = 0;
};

/// Unified Vulkan backend owning one VkInstance/VkDevice for both compute and offscreen graphics.
class IGpuBackend : public IGpuComputeBackend, public IGpuGraphicsBackend {
public:
    ~IGpuBackend() override = default;
};

/// Creates and initializes the platform GPU backend. The UI framebuffer must be closed first.
[[nodiscard]] std::shared_ptr<IGpuBackend> create_default_gpu_backend(
    const VulkanCapabilityReport& caps);

/// Creates a Vulkan GPU backend backed by the supplied IVulkanDeviceOps seam (used by OunceVK and host fault-injection tests).
[[nodiscard]] std::shared_ptr<IGpuBackend> create_vulkan_backend_with_ops(
    const VulkanCapabilityReport& caps,
    std::shared_ptr<IVulkanDeviceOps> ops);

/// Probes and initializes Vulkan while the UI framebuffer is closed.
[[nodiscard]] std::shared_ptr<IGpuBackend> probe_and_create_default_gpu_backend(
    VulkanCapabilityReport& out_caps);

/// Sums available bytes across device-local heaps with reported budgets.
/// Returns false only when a budget was reported and the total is below required_bytes.
[[nodiscard]] bool check_vulkan_device_memory_budget(const VulkanCapabilityReport& caps,
                                                     std::uint64_t required_bytes,
                                                     std::uint64_t& out_available_bytes) noexcept;

/// Returns true if vk_result is VK_ERROR_OUT_OF_HOST_MEMORY (-1) or VK_ERROR_OUT_OF_DEVICE_MEMORY (-2).
[[nodiscard]] bool is_vulkan_oom_result(std::int32_t vk_result) noexcept;

/// Merges GPU timing methods across frames or slices so any wall_clock_fence fallback taints the whole subtest.
[[nodiscard]] std::string merge_gpu_timing_methods(const std::string& current_method,
                                                   const std::string& next_method);

}  // namespace kaibench::gpu
