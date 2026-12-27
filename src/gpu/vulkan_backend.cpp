#include "gpu/vulkan_backend.hpp"
#include "bench/gpu_workloads.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(KAIBENCH_TARGET_NS2)
#include <switch.h>
#include <vulkan/vulkan.h>
#endif

namespace kaibench::gpu {

namespace {

constexpr std::int32_t kVkSuccess = 0;
constexpr std::int32_t kVkNotReady = 1;
constexpr std::int32_t kVkTimeout = 2;
constexpr std::int32_t kVkErrorOutOfDeviceMemory = -2;
constexpr std::int32_t kVkErrorInitializationFailed = -3;
constexpr std::int32_t kVkErrorDeviceLost = -4;
constexpr std::int32_t kVkErrorFeatureNotPresent = -8;
constexpr std::int32_t kVkErrorIncompatibleDriver = -9;

struct PushConstants {
    std::uint32_t u0{0};
    std::uint32_t u1{0};
    float f0{0.0f};
    float f1{0.0f};
};

struct GfxVertex {
    float px, py, pz;
    float nx, ny, nz;
    float u, v;
};

#include "detail/gfx_mesh_assets.inc"

struct DeferredStagingBuffer {
    VkHandle buffer{kNullVkHandle};
    VkHandle memory{kNullVkHandle};
    std::uint64_t bytes{0ULL};
};

const char* depth_format_name(VulkanDepthFormat fmt) noexcept {
    switch (fmt) {
        case VulkanDepthFormat::D32Sfloat:
            return "D32_SFLOAT";
        case VulkanDepthFormat::D24UnormS8Uint:
            return "D24_UNORM_S8_UINT";
        case VulkanDepthFormat::D16Unorm:
            return "D16_UNORM";
    }
    return "D32_SFLOAT";
}


class VulkanGpuBackend final : public IGpuBackend {
public:
    VulkanGpuBackend(VulkanCapabilityReport caps, std::shared_ptr<IVulkanDeviceOps> ops)
        : caps_(std::move(caps)), ops_(std::move(ops)) {
        if (!caps_.available) {
            if (caps_.fatal_error.has_value()) {
                init_error_ = *caps_.fatal_error;
            } else {
                const std::int32_t rc =
                    (caps_.init_result != 0) ? caps_.init_result : kVkErrorInitializationFailed;
                init_error_ = VulkanErrorRecord{
                    "vulkan",
                    rc,
                    format_vk_result(rc),
                    "Vulkan context unavailable (no CPU fallback)",
                    "VulkanGpuBackend",
                };
            }
        } else if (!ops_) {
            caps_.available = false;
            caps_.init_result = kVkErrorIncompatibleDriver;
            init_error_ = VulkanErrorRecord{
                "vulkan",
                kVkErrorIncompatibleDriver,
                format_vk_result(kVkErrorIncompatibleDriver),
                "Vulkan device operations unavailable (no CPU fallback)",
                "VulkanGpuBackend",
            };
        }
    }

    ~VulkanGpuBackend() override { cleanup(); }

    void initialize() {
        if (!caps_.available || initialized_) {
            return;
        }
        if (const auto err = ensure_initialized()) {
            cleanup();
            init_error_ = *err;
            caps_.available = false;
            caps_.init_result = err->vk_result;
            caps_.fatal_error = *err;
        }
    }

    const VulkanCapabilityReport& capabilities() const noexcept override { return caps_; }
    bool is_device_lost() const noexcept override { return device_lost_.load(std::memory_order_acquire); }


#include "detail/vulkan_compute_pipeline.inc"
#include "detail/vulkan_graphics_pipeline.inc"

private:
    VulkanCapabilityReport caps_;
    std::shared_ptr<IVulkanDeviceOps> ops_;
    std::optional<VulkanErrorRecord> init_error_{};
    std::atomic<bool> device_lost_{false};

    bool initialized_{false};
    VkHandle instance_{kNullVkHandle};
    VkHandle phys_device_{kNullVkHandle};
    VkHandle device_{kNullVkHandle};
    VkHandle queue_{kNullVkHandle};
    VkHandle cmd_pool_{kNullVkHandle};
    VkHandle cmd_buf_{kNullVkHandle};
    VkHandle fence_{kNullVkHandle};
    bool compute_pending_{false};
    bool release_compute_buffers_when_idle_{false};
    std::vector<DeferredStagingBuffer> deferred_compute_staging_{};
    VkHandle query_pool_{kNullVkHandle};

    VkHandle desc_layout_{kNullVkHandle};
    VkHandle pipeline_layout_{kNullVkHandle};
    VkHandle desc_pool_{kNullVkHandle};
    VkHandle desc_set_ab_{kNullVkHandle};
    VkHandle desc_set_ba_{kNullVkHandle};

    VkHandle mod_fp32_{kNullVkHandle};
    VkHandle pipe_fp32_{kNullVkHandle};
    VkHandle mod_fp16_{kNullVkHandle};
    VkHandle pipe_fp16_{kNullVkHandle};
    VkHandle mod_bw_{kNullVkHandle};
    VkHandle pipe_bw_{kNullVkHandle};

    std::uint64_t buffer_capacity_{0ULL};
    VkHandle buf_a_{kNullVkHandle};
    VkHandle mem_a_{kNullVkHandle};
    VkHandle buf_b_{kNullVkHandle};
    VkHandle mem_b_{kNullVkHandle};
    VkHandle staging_buf_{kNullVkHandle};
    VkHandle staging_mem_{kNullVkHandle};
    std::uint64_t compute_device_bytes_{0ULL};
    std::uint64_t compute_host_bytes_{0ULL};

    bool gfx_initialized_{false};
    bool gfx_assets_ready_{false};
    bool gfx_pending_{false};
    bool release_gfx_assets_when_idle_{false};
    bool release_gfx_targets_when_idle_{false};
    std::vector<DeferredStagingBuffer> deferred_gfx_staging_{};
    VkHandle gfx_queue_{kNullVkHandle};
    VkHandle gfx_cmd_pool_{kNullVkHandle};
    VkHandle gfx_cmd_buf_{kNullVkHandle};
    VkHandle gfx_fence_{kNullVkHandle};
    VkHandle gfx_query_pool_{kNullVkHandle};
    bool upload_batch_open_{false};
    std::vector<VulkanTransferCopy> upload_batch_copies_{};
    std::vector<DeferredStagingBuffer> upload_batch_staging_{};
    std::vector<VkHandle> frame_cmds_{};
    std::vector<VkHandle> frame_fences_{};
    std::vector<VkHandle> frame_query_pools_{};
    VkHandle gfx_pending_fence_{kNullVkHandle};
    VulkanDepthFormat depth_format_{VulkanDepthFormat::D32Sfloat};

    std::uint32_t rt_width_{0U};
    std::uint32_t rt_height_{0U};
    VkHandle color_image_{kNullVkHandle};
    VkHandle color_mem_{kNullVkHandle};
    VkHandle color_view_{kNullVkHandle};
    VkHandle depth_image_{kNullVkHandle};
    VkHandle depth_mem_{kNullVkHandle};
    VkHandle depth_view_{kNullVkHandle};
    VkHandle gfx_staging_buf_{kNullVkHandle};
    VkHandle gfx_staging_mem_{kNullVkHandle};
    VkHandle gfx_render_pass_{kNullVkHandle};
    VkHandle gfx_fb_{kNullVkHandle};
    std::uint64_t gfx_rt_device_bytes_{0ULL};
    std::uint64_t gfx_rt_host_bytes_{0ULL};

    VkHandle gfx_tex_desc_layout_{kNullVkHandle};
    VkHandle gfx_tex_desc_pool_{kNullVkHandle};
    VkHandle gfx_tex_desc_set_{kNullVkHandle};
    VkHandle gfx_pipe_layout_plain_{kNullVkHandle};
    VkHandle gfx_pipe_layout_tex_{kNullVkHandle};

    VkHandle tex_image_{kNullVkHandle};
    VkHandle tex_mem_{kNullVkHandle};
    VkHandle tex_view_{kNullVkHandle};
    VkHandle tex_sampler_{kNullVkHandle};

    VkHandle grid_vbo_{kNullVkHandle};
    VkHandle grid_vbo_mem_{kNullVkHandle};
    VkHandle grid_ibo_{kNullVkHandle};
    VkHandle grid_ibo_mem_{kNullVkHandle};
    std::uint32_t grid_index_count_{0U};

    VkHandle quad_vbo_{kNullVkHandle};
    VkHandle quad_vbo_mem_{kNullVkHandle};
    VkHandle quad_ibo_{kNullVkHandle};
    VkHandle quad_ibo_mem_{kNullVkHandle};
    std::uint32_t quad_index_count_{0U};

    VkHandle sphere_vbo_{kNullVkHandle};
    VkHandle sphere_vbo_mem_{kNullVkHandle};
    VkHandle sphere_ibo_{kNullVkHandle};
    VkHandle sphere_ibo_mem_{kNullVkHandle};
    std::uint32_t sphere_index_count_{0U};
    std::uint64_t gfx_assets_device_bytes_{0ULL};

    VkHandle mod_geom_v_{kNullVkHandle}, mod_geom_f_{kNullVkHandle};
    VkHandle pipe_geom_{kNullVkHandle};
    VkHandle mod_quad_v_{kNullVkHandle};
    VkHandle mod_fill_f_{kNullVkHandle};
    VkHandle pipe_fill_{kNullVkHandle};
    VkHandle mod_tex_f_{kNullVkHandle};
    VkHandle pipe_tex_{kNullVkHandle};
    VkHandle mod_pbr_v_{kNullVkHandle}, mod_pbr_f_{kNullVkHandle};
    VkHandle pipe_pbr_{kNullVkHandle};
    VkHandle mod_draw_v_{kNullVkHandle}, mod_draw_f_{kNullVkHandle};
    VkHandle pipe_draw_{kNullVkHandle};


#include "detail/vulkan_error.inc"
#include "detail/vulkan_memory.inc"
#include "detail/vulkan_command_stream.inc"

};

#include "detail/ounce_vk_device_ops.inc"

}  // namespace

bool check_vulkan_device_memory_budget(const VulkanCapabilityReport& caps,
                                       std::uint64_t required_bytes,
                                       std::uint64_t& out_available_bytes) noexcept {
    out_available_bytes = 0ULL;
    if (required_bytes == 0ULL) {
        return true;
    }
    bool has_budget = false;
    constexpr auto max_bytes = std::numeric_limits<std::uint64_t>::max();
    for (const auto& h : caps.memory_heaps) {
        if (h.is_device_local && h.budget_bytes.has_value()) {
            has_budget = true;
            const std::uint64_t used = h.usage_bytes.value_or(0ULL);
            const std::uint64_t avail = (*h.budget_bytes > used) ? (*h.budget_bytes - used) : 0ULL;
            out_available_bytes += std::min(avail, max_bytes - out_available_bytes);
        }
    }
    return !has_budget || out_available_bytes >= required_bytes;
}

bool is_vulkan_oom_result(std::int32_t vk_result) noexcept {
    // VK_ERROR_OUT_OF_HOST_MEMORY (-1), VK_ERROR_OUT_OF_DEVICE_MEMORY (-2)
    return vk_result == -1 || vk_result == -2;
}

std::string merge_gpu_timing_methods(const std::string& current_method,
                                     const std::string& next_method) {
    if (current_method == "wall_clock_fence" || next_method == "wall_clock_fence") {
        return "wall_clock_fence";
    }
    return next_method.empty() ? current_method : next_method;
}

std::shared_ptr<IGpuBackend> create_vulkan_backend_with_ops(const VulkanCapabilityReport& caps,
                                                            std::shared_ptr<IVulkanDeviceOps> ops) {
    return std::make_shared<VulkanGpuBackend>(caps, std::move(ops));
}

std::shared_ptr<IGpuBackend> create_default_gpu_backend(const VulkanCapabilityReport& caps) {
#if defined(KAIBENCH_TARGET_NS2)
    auto backend = std::make_shared<VulkanGpuBackend>(caps, std::make_shared<OunceVkDeviceOps>());
    backend->initialize();
    return backend;
#else
    return std::make_shared<VulkanGpuBackend>(caps, nullptr);
#endif
}

std::shared_ptr<IGpuBackend> probe_and_create_default_gpu_backend(
    VulkanCapabilityReport& out_caps) {
    out_caps = probe_default_vulkan_capabilities();
    auto backend = create_default_gpu_backend(out_caps);
    out_caps = backend->capabilities();
    return backend;
}

}  // namespace kaibench::gpu

