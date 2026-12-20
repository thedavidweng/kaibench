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

#if defined(KAIBENCH_TARGET_NS2)

template <typename HandleT>
VkHandle to_handle(HandleT h) noexcept {
    static_assert(sizeof(HandleT) <= sizeof(VkHandle));
    VkHandle out = 0ULL;
    std::memcpy(&out, &h, sizeof(HandleT));
    return out;
}

template <typename HandleT>
HandleT from_handle(VkHandle h) noexcept {
    static_assert(sizeof(HandleT) <= sizeof(VkHandle));
    HandleT out{};
    std::memcpy(&out, &h, sizeof(HandleT));
    return out;
}

VkFormat to_vk_depth_format(VulkanDepthFormat fmt) noexcept {
    switch (fmt) {
        case VulkanDepthFormat::D32Sfloat:
            return VK_FORMAT_D32_SFLOAT;
        case VulkanDepthFormat::D24UnormS8Uint:
            return VK_FORMAT_D24_UNORM_S8_UINT;
        case VulkanDepthFormat::D16Unorm:
            return VK_FORMAT_D16_UNORM;
    }
    return VK_FORMAT_D32_SFLOAT;
}

std::uint32_t find_vk_memory_type(VkPhysicalDevice phys,
                                  std::uint32_t type_filter,
                                  VkMemoryPropertyFlags preferred,
                                  VkMemoryPropertyFlags required) {
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    for (std::uint32_t i = 0U; i < mem_props.memoryTypeCount; ++i) {
        if ((type_filter & (1U << i)) != 0U &&
            (mem_props.memoryTypes[i].propertyFlags & preferred) == preferred) {
            return i;
        }
    }
    for (std::uint32_t i = 0U; i < mem_props.memoryTypeCount; ++i) {
        if ((type_filter & (1U << i)) != 0U &&
            (mem_props.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

void make_copy_visible_to_host(VkCommandBuffer cb) {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                            nullptr,
                            VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT,
                         0U,
                         1U,
                         &barrier,
                         0U,
                         nullptr,
                         0U,
                         nullptr);
}

class OunceVkDeviceOps final : public IVulkanDeviceOps {
public:
    std::uint64_t monotonic_now_ns() noexcept override {
        const std::uint64_t freq = static_cast<std::uint64_t>(armGetSystemTickFreq());
        const std::uint64_t ticks = static_cast<std::uint64_t>(armGetSystemTick());
        if (freq != 0ULL) {
            const std::uint64_t secs = ticks / freq;
            const std::uint64_t rem = ticks % freq;
            return secs * 1000000000ULL + (rem * 1000000000ULL) / freq;
        }
        const auto tp = std::chrono::steady_clock::now().time_since_epoch();
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(tp).count());
    }

    std::int32_t create_instance(std::uint32_t& out_api_version, VkHandle& out_instance) override {
        out_instance = kNullVkHandle;
        std::uint32_t supported_ver = VK_API_VERSION_1_0;
        if (vkEnumerateInstanceVersion(&supported_ver) != VK_SUCCESS) {
            supported_ver = VK_API_VERSION_1_0;
        }
        const std::uint32_t req_ver =
            (supported_ver >= VK_API_VERSION_1_3) ? VK_API_VERSION_1_3 : supported_ver;

        VkApplicationInfo app_info{};
        app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app_info.pApplicationName = "KaiBench";
        app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
        app_info.pEngineName = "KaiBenchEngine";
        app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
        app_info.apiVersion = req_ver;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app_info;
        VkInstance inst = VK_NULL_HANDLE;
        VkResult rc = vkCreateInstance(&ici, nullptr, &inst);
        if (rc == VK_ERROR_INCOMPATIBLE_DRIVER && req_ver > VK_API_VERSION_1_0) {
            app_info.apiVersion = VK_API_VERSION_1_0;
            rc = vkCreateInstance(&ici, nullptr, &inst);
        }
        if (rc == VK_SUCCESS) {
            instance_api_version_ = app_info.apiVersion;
            out_api_version = app_info.apiVersion;
            out_instance = to_handle(inst);
        }
        return static_cast<std::int32_t>(rc);
    }

    void destroy_instance(VkHandle instance) override {
        if (instance != kNullVkHandle) {
            vkDestroyInstance(from_handle<VkInstance>(instance), nullptr);
        }
    }

    std::int32_t enumerate_first_physical_device(VkHandle instance, VkHandle& out_phys_device) override {
        out_phys_device = kNullVkHandle;
        VkInstance inst = from_handle<VkInstance>(instance);
        std::uint32_t dev_count = 0U;
        VkResult rc = vkEnumeratePhysicalDevices(inst, &dev_count, nullptr);
        if (rc != VK_SUCCESS || dev_count == 0U) {
            return static_cast<std::int32_t>(rc != VK_SUCCESS ? rc : VK_ERROR_INITIALIZATION_FAILED);
        }
        std::vector<VkPhysicalDevice> devs(dev_count);
        rc = vkEnumeratePhysicalDevices(inst, &dev_count, devs.data());
        if (rc != VK_SUCCESS && rc != VK_INCOMPLETE) {
            return static_cast<std::int32_t>(rc);
        }
        if (dev_count == 0U) {
            return static_cast<std::int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        out_phys_device = to_handle(devs[0]);
        return static_cast<std::int32_t>(VK_SUCCESS);
    }

    std::int32_t create_device(VkHandle phys_device,
                               const std::vector<std::uint32_t>& queue_families,
                               bool enable_fp16,
                               std::uint32_t device_api_version,
                               VkHandle& out_device) override {
        out_device = kNullVkHandle;
        const float queue_prio = 1.0f;
        std::vector<VkDeviceQueueCreateInfo> qcis;
        qcis.reserve(queue_families.size());
        for (const std::uint32_t qf : queue_families) {
            VkDeviceQueueCreateInfo qci{};
            qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qci.queueFamilyIndex = qf;
            qci.queueCount = 1U;
            qci.pQueuePriorities = &queue_prio;
            qcis.push_back(qci);
        }

        VkPhysicalDevice16BitStorageFeatures f16_store{};
        f16_store.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        VkPhysicalDeviceShaderFloat16Int8Features f16_arith{};
        f16_arith.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = static_cast<std::uint32_t>(qcis.size());
        dci.pQueueCreateInfos = qcis.data();

        std::vector<const char*> dev_exts;
        if (enable_fp16) {
            f16_store.storageBuffer16BitAccess = VK_TRUE;
            f16_arith.shaderFloat16 = VK_TRUE;
            f16_store.pNext = &f16_arith;
            dci.pNext = &f16_store;
            if (device_api_version < VK_API_VERSION_1_2) {
                dev_exts.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
                dev_exts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
            }
        }
        dci.enabledExtensionCount = static_cast<std::uint32_t>(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

        VkDevice dev = VK_NULL_HANDLE;
        const VkResult rc =
            vkCreateDevice(from_handle<VkPhysicalDevice>(phys_device), &dci, nullptr, &dev);
        if (rc == VK_SUCCESS) {
            out_device = to_handle(dev);
        }
        return static_cast<std::int32_t>(rc);
    }

    void destroy_device(VkHandle device) override {
        if (device != kNullVkHandle) {
            vkDestroyDevice(from_handle<VkDevice>(device), nullptr);
        }
    }

    void get_device_queue(VkHandle device, std::uint32_t queue_family_index, VkHandle& out_queue) override {
        VkQueue q = VK_NULL_HANDLE;
        vkGetDeviceQueue(from_handle<VkDevice>(device), queue_family_index, 0U, &q);
        out_queue = to_handle(q);
    }

    std::int32_t device_wait_idle(VkHandle device) override {
        return static_cast<std::int32_t>(vkDeviceWaitIdle(from_handle<VkDevice>(device)));
    }

    std::int32_t queue_wait_idle(VkHandle queue) override {
        return static_cast<std::int32_t>(vkQueueWaitIdle(from_handle<VkQueue>(queue)));
    }

    std::int32_t query_device_memory_budget(VkHandle phys_device,
                                            bool budget_ext_supported,
                                            std::vector<VulkanMemoryHeapInfo>& out_heaps) override {
        out_heaps.clear();
        VkPhysicalDevice phys = from_handle<VkPhysicalDevice>(phys_device);
        VkPhysicalDeviceMemoryProperties mem_props{};
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_props{};
        budget_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        bool got_budget = false;
        if (budget_ext_supported && instance_api_version_ >= VK_API_VERSION_1_1) {
            VkPhysicalDeviceMemoryProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
            props2.pNext = &budget_props;
            vkGetPhysicalDeviceMemoryProperties2(phys, &props2);
            mem_props = props2.memoryProperties;
            got_budget = true;
        } else {
            vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
        }
        out_heaps.reserve(mem_props.memoryHeapCount);
        for (std::uint32_t i = 0U; i < mem_props.memoryHeapCount; ++i) {
            VulkanMemoryHeapInfo hi{};
            hi.heap_index = i;
            hi.flags = static_cast<std::uint32_t>(mem_props.memoryHeaps[i].flags);
            hi.is_device_local =
                (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0U;
            hi.capacity_bytes = static_cast<std::uint64_t>(mem_props.memoryHeaps[i].size);
            if (got_budget) {
                hi.budget_bytes = static_cast<std::uint64_t>(budget_props.heapBudget[i]);
                hi.usage_bytes = static_cast<std::uint64_t>(budget_props.heapUsage[i]);
            }
            out_heaps.push_back(hi);
        }
        return kVkSuccess;
    }

    VulkanDepthFormat select_depth_format(VkHandle phys_device) override {
        VkPhysicalDevice phys = from_handle<VkPhysicalDevice>(phys_device);
        const struct {
            VkFormat vk;
            VulkanDepthFormat fmt;
        } candidates[3] = {
            {VK_FORMAT_D32_SFLOAT, VulkanDepthFormat::D32Sfloat},
            {VK_FORMAT_D24_UNORM_S8_UINT, VulkanDepthFormat::D24UnormS8Uint},
            {VK_FORMAT_D16_UNORM, VulkanDepthFormat::D16Unorm},
        };
        for (const auto& c : candidates) {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(phys, c.vk, &fp);
            if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0U) {
                return c.fmt;
            }
        }
        return VulkanDepthFormat::D16Unorm;
    }

    std::int32_t create_command_pool(VkHandle device,
                                     std::uint32_t queue_family_index,
                                     VkHandle& out_pool) override {
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_index;
        VkCommandPool pool = VK_NULL_HANDLE;
        const VkResult rc = vkCreateCommandPool(from_handle<VkDevice>(device), &cpci, nullptr, &pool);
        if (rc == VK_SUCCESS) out_pool = to_handle(pool);
        return static_cast<std::int32_t>(rc);
    }

    void destroy_command_pool(VkHandle device, VkHandle pool) override {
        if (pool != kNullVkHandle) {
            vkDestroyCommandPool(from_handle<VkDevice>(device), from_handle<VkCommandPool>(pool), nullptr);
        }
    }

    std::int32_t allocate_command_buffer(VkHandle device, VkHandle pool, VkHandle& out_cmd) override {
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = from_handle<VkCommandPool>(pool);
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1U;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        const VkResult rc = vkAllocateCommandBuffers(from_handle<VkDevice>(device), &cbai, &cb);
        if (rc == VK_SUCCESS) out_cmd = to_handle(cb);
        return static_cast<std::int32_t>(rc);
    }

    std::int32_t reset_command_buffer(VkHandle cmd) override {
        return static_cast<std::int32_t>(vkResetCommandBuffer(from_handle<VkCommandBuffer>(cmd), 0U));
    }

    std::int32_t create_fence(VkHandle device, VkHandle& out_fence) override {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence f = VK_NULL_HANDLE;
        const VkResult rc = vkCreateFence(from_handle<VkDevice>(device), &fci, nullptr, &f);
        if (rc == VK_SUCCESS) out_fence = to_handle(f);
        return static_cast<std::int32_t>(rc);
    }

    void destroy_fence(VkHandle device, VkHandle fence) override {
        if (fence != kNullVkHandle) {
            vkDestroyFence(from_handle<VkDevice>(device), from_handle<VkFence>(fence), nullptr);
        }
    }

    std::int32_t reset_fence(VkHandle device, VkHandle fence) override {
        VkFence f = from_handle<VkFence>(fence);
        return static_cast<std::int32_t>(vkResetFences(from_handle<VkDevice>(device), 1U, &f));
    }

    std::int32_t get_fence_status(VkHandle device, VkHandle fence) override {
        return static_cast<std::int32_t>(
            vkGetFenceStatus(from_handle<VkDevice>(device), from_handle<VkFence>(fence)));
    }

    std::int32_t wait_for_fence(VkHandle device, VkHandle fence, std::uint64_t timeout_ns) override {
        VkFence f = from_handle<VkFence>(fence);
        return static_cast<std::int32_t>(
            vkWaitForFences(from_handle<VkDevice>(device), 1U, &f, VK_TRUE, timeout_ns));
    }

    std::int32_t create_timestamp_query_pool(VkHandle device,
                                             std::uint32_t query_count,
                                             VkHandle& out_pool) override {
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = query_count;
        VkQueryPool qp = VK_NULL_HANDLE;
        const VkResult rc = vkCreateQueryPool(from_handle<VkDevice>(device), &qpci, nullptr, &qp);
        if (rc == VK_SUCCESS) out_pool = to_handle(qp);
        return static_cast<std::int32_t>(rc);
    }

    void destroy_query_pool(VkHandle device, VkHandle pool) override {
        if (pool != kNullVkHandle) {
            vkDestroyQueryPool(from_handle<VkDevice>(device), from_handle<VkQueryPool>(pool), nullptr);
        }
    }

    std::int32_t get_timestamp_query_results(VkHandle device,
                                             VkHandle pool,
                                             std::uint64_t& out_start,
                                             std::uint64_t& out_end) override {
        std::uint64_t ts[2] = {0ULL, 0ULL};
        const VkResult rc = vkGetQueryPoolResults(
            from_handle<VkDevice>(device),
            from_handle<VkQueryPool>(pool),
            0U,
            2U,
            sizeof(ts),
            ts,
            sizeof(std::uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        out_start = ts[0];
        out_end = ts[1];
        return static_cast<std::int32_t>(rc);
    }

    std::int32_t create_allocated_buffer(VkHandle device,
                                         VkHandle phys_device,
                                         std::uint64_t size,
                                         VulkanBufferKind kind,
                                         VkHandle& out_buf,
                                         VkHandle& out_mem,
                                         std::uint64_t& out_alloc_size,
                                         std::string& out_failed_op) override {
        out_buf = kNullVkHandle;
        out_mem = kNullVkHandle;
        out_alloc_size = 0ULL;

        VkBufferUsageFlags usage = 0U;
        VkMemoryPropertyFlags preferred = 0U;
        VkMemoryPropertyFlags required = 0U;
        switch (kind) {
            case VulkanBufferKind::DeviceStorage:
                usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                required = 0U;
                break;
            case VulkanBufferKind::ComputeStaging:
                usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                preferred = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
                break;
            case VulkanBufferKind::UploadStaging:
                usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
                preferred = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
                break;
            case VulkanBufferKind::VertexBuffer:
                usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                required = 0U;
                break;
            case VulkanBufferKind::IndexBuffer:
                usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                required = 0U;
                break;
            case VulkanBufferKind::ReadbackStaging:
                usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                preferred = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
                break;
        }

        VkDevice dev = from_handle<VkDevice>(device);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = static_cast<VkDeviceSize>(size);
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buf = VK_NULL_HANDLE;
        VkResult rc = vkCreateBuffer(dev, &bci, nullptr, &buf);
        if (rc != VK_SUCCESS) {
            out_failed_op = "vkCreateBuffer";
            return static_cast<std::int32_t>(rc);
        }

        VkMemoryRequirements reqs{};
        vkGetBufferMemoryRequirements(dev, buf, &reqs);
        const std::uint32_t type_idx = find_vk_memory_type(
            from_handle<VkPhysicalDevice>(phys_device), reqs.memoryTypeBits, preferred, required);
        if (type_idx == UINT32_MAX) {
            vkDestroyBuffer(dev, buf, nullptr);
            out_failed_op = "vkAllocateMemory";
            return static_cast<std::int32_t>(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = reqs.size;
        mai.memoryTypeIndex = type_idx;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        rc = vkAllocateMemory(dev, &mai, nullptr, &mem);
        if (rc != VK_SUCCESS) {
            vkDestroyBuffer(dev, buf, nullptr);
            out_failed_op = "vkAllocateMemory";
            return static_cast<std::int32_t>(rc);
        }

        rc = vkBindBufferMemory(dev, buf, mem, 0ULL);
        if (rc != VK_SUCCESS) {
            vkFreeMemory(dev, mem, nullptr);
            vkDestroyBuffer(dev, buf, nullptr);
            out_failed_op = "vkBindBufferMemory";
            return static_cast<std::int32_t>(rc);
        }

        out_buf = to_handle(buf);
        out_mem = to_handle(mem);
        out_alloc_size = static_cast<std::uint64_t>(reqs.size);
        return kVkSuccess;
    }

    void destroy_buffer(VkHandle device, VkHandle buf) override {
        if (buf != kNullVkHandle) {
            vkDestroyBuffer(from_handle<VkDevice>(device), from_handle<VkBuffer>(buf), nullptr);
        }
    }

    void free_memory(VkHandle device, VkHandle mem) override {
        if (mem != kNullVkHandle) {
            vkFreeMemory(from_handle<VkDevice>(device), from_handle<VkDeviceMemory>(mem), nullptr);
        }
    }

    std::int32_t write_mapped_memory(VkHandle device,
                                     VkHandle mem,
                                     const void* data,
                                     std::size_t size) override {
        VkDevice dev = from_handle<VkDevice>(device);
        VkDeviceMemory dm = from_handle<VkDeviceMemory>(mem);
        void* mapped = nullptr;
        VkResult rc = vkMapMemory(dev, dm, 0ULL, VK_WHOLE_SIZE, 0U, &mapped);
        if (rc != VK_SUCCESS || mapped == nullptr) {
            return static_cast<std::int32_t>(rc != VK_SUCCESS ? rc : VK_ERROR_MEMORY_MAP_FAILED);
        }
        std::memcpy(mapped, data, size);
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, dm, 0ULL, VK_WHOLE_SIZE};
        rc = vkFlushMappedMemoryRanges(dev, 1U, &range);
        vkUnmapMemory(dev, dm);
        return static_cast<std::int32_t>(rc);
    }

    std::int32_t read_mapped_memory(VkHandle device,
                                    VkHandle mem,
                                    void* out_data,
                                    std::size_t size) override {
        VkDevice dev = from_handle<VkDevice>(device);
        VkDeviceMemory dm = from_handle<VkDeviceMemory>(mem);
        void* mapped = nullptr;
        VkResult rc = vkMapMemory(dev, dm, 0ULL, VK_WHOLE_SIZE, 0U, &mapped);
        if (rc != VK_SUCCESS || mapped == nullptr) {
            return static_cast<std::int32_t>(rc != VK_SUCCESS ? rc : VK_ERROR_MEMORY_MAP_FAILED);
        }
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, dm, 0ULL, VK_WHOLE_SIZE};
        rc = vkInvalidateMappedMemoryRanges(dev, 1U, &range);
        if (rc == VK_SUCCESS) {
            std::memcpy(out_data, mapped, size);
        }
        vkUnmapMemory(dev, dm);
        return static_cast<std::int32_t>(rc);
    }

    std::int32_t create_compute_descriptor_set_layout(VkHandle device, VkHandle& out_layout) override {
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0U;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1U;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1U;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1U;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2U;
        dslci.pBindings = bindings;
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        const VkResult rc =
            vkCreateDescriptorSetLayout(from_handle<VkDevice>(device), &dslci, nullptr, &layout);
        if (rc == VK_SUCCESS) out_layout = to_handle(layout);
        return static_cast<std::int32_t>(rc);
    }

    void destroy_descriptor_set_layout(VkHandle device, VkHandle layout) override {
        if (layout != kNullVkHandle) {
            vkDestroyDescriptorSetLayout(
                from_handle<VkDevice>(device), from_handle<VkDescriptorSetLayout>(layout), nullptr);
        }
    }

    std::int32_t create_compute_pipeline_layout(VkHandle device,
                                                VkHandle desc_layout,
                                                std::uint32_t push_constant_size,
                                                VkHandle& out_layout) override {
        VkDescriptorSetLayout dsl = from_handle<VkDescriptorSetLayout>(desc_layout);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0U, push_constant_size};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1U;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1U;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        const VkResult rc =
            vkCreatePipelineLayout(from_handle<VkDevice>(device), &plci, nullptr, &layout);
        if (rc == VK_SUCCESS) out_layout = to_handle(layout);
        return static_cast<std::int32_t>(rc);
    }

    void destroy_pipeline_layout(VkHandle device, VkHandle layout) override {
        if (layout != kNullVkHandle) {
            vkDestroyPipelineLayout(
                from_handle<VkDevice>(device), from_handle<VkPipelineLayout>(layout), nullptr);
        }
    }

    std::int32_t create_compute_descriptor_pool_and_sets(VkHandle device,
                                                         VkHandle desc_layout,
                                                         VkHandle& out_pool,
                                                         VkHandle& out_set_ab,
                                                         VkHandle& out_set_ba) override {
        VkDevice dev = from_handle<VkDevice>(device);
        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4U};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 2U;
        dpci.poolSizeCount = 1U;
        dpci.pPoolSizes = &pool_size;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkResult rc = vkCreateDescriptorPool(dev, &dpci, nullptr, &pool);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkDescriptorSetLayout dsl = from_handle<VkDescriptorSetLayout>(desc_layout);
        VkDescriptorSetLayout layouts[2] = {dsl, dsl};
        VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = pool;
        dsai.descriptorSetCount = 2U;
        dsai.pSetLayouts = layouts;
        rc = vkAllocateDescriptorSets(dev, &dsai, sets);
        if (rc != VK_SUCCESS) {
            vkDestroyDescriptorPool(dev, pool, nullptr);
            return static_cast<std::int32_t>(rc);
        }
        out_pool = to_handle(pool);
        out_set_ab = to_handle(sets[0]);
        out_set_ba = to_handle(sets[1]);
        return kVkSuccess;
    }

    void destroy_descriptor_pool(VkHandle device, VkHandle pool) override {
        if (pool != kNullVkHandle) {
            vkDestroyDescriptorPool(
                from_handle<VkDevice>(device), from_handle<VkDescriptorPool>(pool), nullptr);
        }
    }

    void update_compute_descriptor_sets(VkHandle device,
                                        VkHandle set_ab,
                                        VkHandle set_ba,
                                        VkHandle buf_a,
                                        VkHandle buf_b,
                                        std::uint64_t size) override {
        VkDescriptorBufferInfo info_a{from_handle<VkBuffer>(buf_a), 0ULL, static_cast<VkDeviceSize>(size)};
        VkDescriptorBufferInfo info_b{from_handle<VkBuffer>(buf_b), 0ULL, static_cast<VkDeviceSize>(size)};
        VkWriteDescriptorSet writes[4]{};
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, from_handle<VkDescriptorSet>(set_ab),
                     0U, 0U, 1U, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info_a, nullptr};
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, from_handle<VkDescriptorSet>(set_ab),
                     1U, 0U, 1U, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info_b, nullptr};
        writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, from_handle<VkDescriptorSet>(set_ba),
                     0U, 0U, 1U, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info_b, nullptr};
        writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, from_handle<VkDescriptorSet>(set_ba),
                     1U, 0U, 1U, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info_a, nullptr};
        vkUpdateDescriptorSets(from_handle<VkDevice>(device), 4U, writes, 0U, nullptr);
    }

    std::int32_t create_shader_module(VkHandle device,
                                      const std::uint32_t* words,
                                      std::size_t word_count,
                                      VkHandle& out_mod) override {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = word_count * sizeof(std::uint32_t);
        smci.pCode = words;
        VkShaderModule mod = VK_NULL_HANDLE;
        const VkResult rc = vkCreateShaderModule(from_handle<VkDevice>(device), &smci, nullptr, &mod);
        if (rc == VK_SUCCESS) out_mod = to_handle(mod);
        return static_cast<std::int32_t>(rc);
    }

    void destroy_shader_module(VkHandle device, VkHandle mod) override {
        if (mod != kNullVkHandle) {
            vkDestroyShaderModule(
                from_handle<VkDevice>(device), from_handle<VkShaderModule>(mod), nullptr);
        }
    }

    std::int32_t create_compute_pipeline(VkHandle device,
                                         VkHandle layout,
                                         VkHandle mod,
                                         VkHandle& out_pipe) override {
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = from_handle<VkShaderModule>(mod);
        cpci.stage.pName = "main";
        cpci.layout = from_handle<VkPipelineLayout>(layout);
        VkPipeline pipe = VK_NULL_HANDLE;
        const VkResult rc =
            vkCreateComputePipelines(from_handle<VkDevice>(device), VK_NULL_HANDLE, 1U, &cpci, nullptr, &pipe);
        if (rc == VK_SUCCESS) out_pipe = to_handle(pipe);
        return static_cast<std::int32_t>(rc);
    }

    void destroy_pipeline(VkHandle device, VkHandle pipe) override {
        if (pipe != kNullVkHandle) {
            vkDestroyPipeline(from_handle<VkDevice>(device), from_handle<VkPipeline>(pipe), nullptr);
        }
    }

    bool supports_batched_compute_recording() const noexcept override { return true; }
    bool supports_batched_transfer_recording() const noexcept override { return true; }

    std::int32_t record_compute_transfer_pipeline(VkHandle cmd_buf,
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
                                                  const GpuDispatchParams& params) override {
        VkCommandBuffer cb = from_handle<VkCommandBuffer>(cmd_buf);
        VkResult rc = vkResetCommandBuffer(cb, 0U);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        rc = vkBeginCommandBuffer(cb, &bi);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkBufferCopy in_region{0ULL, 0ULL, static_cast<VkDeviceSize>(size)};
        vkCmdCopyBuffer(cb, from_handle<VkBuffer>(staging_buf), from_handle<VkBuffer>(buf_a), 1U, &in_region);

        VkMemoryBarrier in_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                   nullptr,
                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0U,
                             1U,
                             &in_barrier,
                             0U,
                             nullptr,
                             0U,
                             nullptr);

        VkQueryPool qp = from_handle<VkQueryPool>(query_pool);
        if (use_ts) {
            vkCmdResetQueryPool(cb, qp, 0U, 2U);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0U);
        }

        const std::uint32_t passes = (params.passes == 0U) ? 1U : params.passes;
        const std::uint32_t wg = params.workgroup_size_x;
        const std::uint32_t groups_x = (params.element_count + wg - 1U) / wg;
        VkPipelineLayout pl = from_handle<VkPipelineLayout>(pipeline_layout);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, from_handle<VkPipeline>(pipeline));
        for (std::uint32_t p = 0U; p < passes; ++p) {
            VkDescriptorSet dset = ((p % 2U) == 0U)
                                       ? from_handle<VkDescriptorSet>(desc_set_ab)
                                       : from_handle<VkDescriptorSet>(desc_set_ba);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0U, 1U, &dset, 0U, nullptr);

            PushConstants pc{};
            pc.u0 = params.element_count;
            if (params.kernel == GpuKernelKind::BufferBandwidth) {
                pc.u1 = p;
                pc.f0 = params.bias;
                pc.f1 = 0.0f;
            } else {
                pc.u1 = params.iterations;
                pc.f0 = params.scale;
                pc.f1 = params.bias;
            }
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(PushConstants), &pc);
            vkCmdDispatch(cb, groups_x, 1U, 1U);

            if (p + 1U < passes) {
                VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                        nullptr,
                                        VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_ACCESS_SHADER_READ_BIT};
                vkCmdPipelineBarrier(cb,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0U,
                                     1U,
                                     &barrier,
                                     0U,
                                     nullptr,
                                     0U,
                                     nullptr);
            }
        }

        VkMemoryBarrier end_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                    nullptr,
                                    VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0U,
                             1U,
                             &end_barrier,
                             0U,
                             nullptr,
                             0U,
                             nullptr);

        if (use_ts) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1U);
        }

        VkBufferCopy out_region{0ULL, 0ULL, static_cast<VkDeviceSize>(size)};
        vkCmdCopyBuffer(cb, from_handle<VkBuffer>(final_buf), from_handle<VkBuffer>(staging_buf), 1U, &out_region);
        make_copy_visible_to_host(cb);
        return static_cast<std::int32_t>(vkEndCommandBuffer(cb));
    }

    std::int32_t record_transfer_batch(VkHandle cmd_buf,
                                       const VulkanTransferCopy* copies,
                                       std::size_t copy_count) override {
        VkCommandBuffer cb = from_handle<VkCommandBuffer>(cmd_buf);
        VkResult rc = vkResetCommandBuffer(cb, 0U);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        rc = vkBeginCommandBuffer(cb, &bi);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        for (std::size_t i = 0U; i < copy_count; ++i) {
            const VulkanTransferCopy& copy = copies[i];
            if (copy.is_image) {
                VkImageMemoryBarrier to_transfer{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                                 nullptr,
                                                 0U,
                                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                                                 VK_IMAGE_LAYOUT_UNDEFINED,
                                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                 VK_QUEUE_FAMILY_IGNORED,
                                                 VK_QUEUE_FAMILY_IGNORED,
                                                 from_handle<VkImage>(copy.dst_image),
                                                 {VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U}};
                vkCmdPipelineBarrier(cb,
                                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0U,
                                     0U,
                                     nullptr,
                                     0U,
                                     nullptr,
                                     1U,
                                     &to_transfer);

                VkBufferImageCopy region{};
                region.bufferOffset = 0ULL;
                region.bufferRowLength = 0U;
                region.bufferImageHeight = 0U;
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U};
                region.imageOffset = {0, 0, 0};
                region.imageExtent = {copy.width, copy.height, 1U};
                vkCmdCopyBufferToImage(cb,
                                       from_handle<VkBuffer>(copy.staging_buf),
                                       from_handle<VkImage>(copy.dst_image),
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       1U,
                                       &region);

                VkImageMemoryBarrier to_shader{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                               nullptr,
                                               VK_ACCESS_TRANSFER_WRITE_BIT,
                                               VK_ACCESS_SHADER_READ_BIT,
                                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                               VK_QUEUE_FAMILY_IGNORED,
                                               VK_QUEUE_FAMILY_IGNORED,
                                               from_handle<VkImage>(copy.dst_image),
                                               {VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U}};
                vkCmdPipelineBarrier(cb,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                     0U,
                                     0U,
                                     nullptr,
                                     0U,
                                     nullptr,
                                     1U,
                                     &to_shader);
            } else {
                VkBufferCopy region{0ULL, 0ULL, static_cast<VkDeviceSize>(copy.size)};
                vkCmdCopyBuffer(
                    cb, from_handle<VkBuffer>(copy.staging_buf), from_handle<VkBuffer>(copy.dst_buffer), 1U, &region);
            }
        }

        VkMemoryBarrier end_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                    nullptr,
                                    VK_ACCESS_TRANSFER_WRITE_BIT,
                                    VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT};
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                             0U,
                             1U,
                             &end_barrier,
                             0U,
                             nullptr,
                             0U,
                             nullptr);
        return static_cast<std::int32_t>(vkEndCommandBuffer(cb));
    }

    std::int32_t record_buffer_copy(VkHandle cmd_buf,
                                    VkHandle src,
                                    VkHandle dst,
                                    std::uint64_t size,
                                    bool make_host_visible) override {
        VkCommandBuffer cb = from_handle<VkCommandBuffer>(cmd_buf);
        VkResult rc = vkResetCommandBuffer(cb, 0U);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        rc = vkBeginCommandBuffer(cb, &bi);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkBufferCopy region{0ULL, 0ULL, static_cast<VkDeviceSize>(size)};
        vkCmdCopyBuffer(cb, from_handle<VkBuffer>(src), from_handle<VkBuffer>(dst), 1U, &region);
        if (make_host_visible) {
            make_copy_visible_to_host(cb);
        }
        return static_cast<std::int32_t>(vkEndCommandBuffer(cb));
    }

    std::int32_t record_compute_dispatch(VkHandle cmd_buf,
                                         VkHandle query_pool,
                                         bool use_ts,
                                         VkHandle pipeline,
                                         VkHandle pipeline_layout,
                                         VkHandle desc_set_ab,
                                         VkHandle desc_set_ba,
                                         const GpuDispatchParams& params) override {
        VkCommandBuffer cb = from_handle<VkCommandBuffer>(cmd_buf);
        VkResult rc = vkResetCommandBuffer(cb, 0U);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        rc = vkBeginCommandBuffer(cb, &bi);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkQueryPool qp = from_handle<VkQueryPool>(query_pool);
        if (use_ts) {
            vkCmdResetQueryPool(cb, qp, 0U, 2U);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0U);
        }

        const std::uint32_t passes = (params.passes == 0U) ? 1U : params.passes;
        const std::uint32_t wg = params.workgroup_size_x;
        const std::uint32_t groups_x = (params.element_count + wg - 1U) / wg;
        VkPipelineLayout pl = from_handle<VkPipelineLayout>(pipeline_layout);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, from_handle<VkPipeline>(pipeline));
        for (std::uint32_t p = 0U; p < passes; ++p) {
            VkDescriptorSet dset = ((p % 2U) == 0U)
                                       ? from_handle<VkDescriptorSet>(desc_set_ab)
                                       : from_handle<VkDescriptorSet>(desc_set_ba);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0U, 1U, &dset, 0U, nullptr);

            PushConstants pc{};
            pc.u0 = params.element_count;
            if (params.kernel == GpuKernelKind::BufferBandwidth) {
                pc.u1 = p;
                pc.f0 = params.bias;
                pc.f1 = 0.0f;
            } else {
                pc.u1 = params.iterations;
                pc.f0 = params.scale;
                pc.f1 = params.bias;
            }
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, sizeof(PushConstants), &pc);
            vkCmdDispatch(cb, groups_x, 1U, 1U);

            if (p + 1U < passes) {
                VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                        nullptr,
                                        VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_ACCESS_SHADER_READ_BIT};
                vkCmdPipelineBarrier(cb,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0U,
                                     1U,
                                     &barrier,
                                     0U,
                                     nullptr,
                                     0U,
                                     nullptr);
            }
        }

        VkMemoryBarrier end_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                    nullptr,
                                    VK_ACCESS_SHADER_WRITE_BIT,
                                    VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0U,
                             1U,
                             &end_barrier,
                             0U,
                             nullptr,
                             0U,
                             nullptr);

        if (use_ts) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1U);
        }
        return static_cast<std::int32_t>(vkEndCommandBuffer(cb));
    }

    std::int32_t queue_submit(VkHandle queue, VkHandle cmd_buf, VkHandle fence) override {
        VkCommandBuffer cb = from_handle<VkCommandBuffer>(cmd_buf);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1U;
        si.pCommandBuffers = &cb;
        return static_cast<std::int32_t>(
            vkQueueSubmit(from_handle<VkQueue>(queue), 1U, &si, from_handle<VkFence>(fence)));
    }

    std::int32_t create_texture_descriptor_set_layout(VkHandle device, VkHandle& out_layout) override {
        VkDescriptorSetLayoutBinding tex_binding{};
        tex_binding.binding = 0U;
        tex_binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        tex_binding.descriptorCount = 1U;
        tex_binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 1U;
        dslci.pBindings = &tex_binding;
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        const VkResult rc =
            vkCreateDescriptorSetLayout(from_handle<VkDevice>(device), &dslci, nullptr, &layout);
        if (rc == VK_SUCCESS) out_layout = to_handle(layout);
        return static_cast<std::int32_t>(rc);
    }

    std::int32_t create_graphics_pipeline_layout(VkHandle device,
                                                 VkHandle optional_desc_layout,
                                                 std::uint32_t push_constant_size,
                                                 VkHandle& out_layout) override {
        VkPushConstantRange pcr{
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0U, push_constant_size};
        VkDescriptorSetLayout dsl = from_handle<VkDescriptorSetLayout>(optional_desc_layout);
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        if (optional_desc_layout != kNullVkHandle) {
            plci.setLayoutCount = 1U;
            plci.pSetLayouts = &dsl;
        }
        plci.pushConstantRangeCount = 1U;
        plci.pPushConstantRanges = &pcr;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        const VkResult rc =
            vkCreatePipelineLayout(from_handle<VkDevice>(device), &plci, nullptr, &layout);
        if (rc == VK_SUCCESS) out_layout = to_handle(layout);
        return static_cast<std::int32_t>(rc);
    }

    std::int32_t create_texture_descriptor_pool_and_set(VkHandle device,
                                                        VkHandle desc_layout,
                                                        VkHandle& out_pool,
                                                        VkHandle& out_set) override {
        VkDevice dev = from_handle<VkDevice>(device);
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1U};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1U;
        dpci.poolSizeCount = 1U;
        dpci.pPoolSizes = &dps;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkResult rc = vkCreateDescriptorPool(dev, &dpci, nullptr, &pool);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkDescriptorSetLayout dsl = from_handle<VkDescriptorSetLayout>(desc_layout);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = pool;
        dsai.descriptorSetCount = 1U;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        rc = vkAllocateDescriptorSets(dev, &dsai, &set);
        if (rc != VK_SUCCESS) {
            vkDestroyDescriptorPool(dev, pool, nullptr);
            return static_cast<std::int32_t>(rc);
        }
        out_pool = to_handle(pool);
        out_set = to_handle(set);
        return kVkSuccess;
    }

    std::int32_t create_render_pass(VkHandle device,
                                    VulkanDepthFormat depth_format,
                                    VkHandle& out_render_pass) override {
        VkAttachmentDescription attachments[2]{};
        attachments[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        attachments[1].format = to_vk_depth_format(depth_format);
        attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference color_ref{0U, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference depth_ref{1U, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1U;
        subpass.pColorAttachments = &color_ref;
        subpass.pDepthStencilAttachment = &depth_ref;

        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0U;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo rpci{};
        rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 2U;
        rpci.pAttachments = attachments;
        rpci.subpassCount = 1U;
        rpci.pSubpasses = &subpass;
        rpci.dependencyCount = 1U;
        rpci.pDependencies = &dep;
        VkRenderPass rp = VK_NULL_HANDLE;
        const VkResult rc = vkCreateRenderPass(from_handle<VkDevice>(device), &rpci, nullptr, &rp);
        if (rc == VK_SUCCESS) out_render_pass = to_handle(rp);
        return static_cast<std::int32_t>(rc);
    }

    void destroy_render_pass(VkHandle device, VkHandle render_pass) override {
        if (render_pass != kNullVkHandle) {
            vkDestroyRenderPass(
                from_handle<VkDevice>(device), from_handle<VkRenderPass>(render_pass), nullptr);
        }
    }

    std::int32_t create_allocated_image_2d(VkHandle device,
                                           VkHandle phys_device,
                                           std::uint32_t width,
                                           std::uint32_t height,
                                           VulkanImageKind kind,
                                           VulkanDepthFormat depth_format,
                                           VkHandle& out_img,
                                           VkHandle& out_mem,
                                           VkHandle& out_view,
                                           std::uint64_t& out_alloc_size,
                                           std::string& out_failed_op) override {
        out_img = kNullVkHandle;
        out_mem = kNullVkHandle;
        out_view = kNullVkHandle;
        out_alloc_size = 0ULL;

        VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        VkImageUsageFlags usage = 0U;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        switch (kind) {
            case VulkanImageKind::ColorTarget:
                format = VK_FORMAT_R8G8B8A8_UNORM;
                usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                break;
            case VulkanImageKind::DepthTarget:
                format = to_vk_depth_format(depth_format);
                usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
                aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
                break;
            case VulkanImageKind::SampledTexture:
                format = VK_FORMAT_R8G8B8A8_UNORM;
                usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                break;
        }

        VkDevice dev = from_handle<VkDevice>(device);
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = format;
        ici.extent = {width, height, 1U};
        ici.mipLevels = 1U;
        ici.arrayLayers = 1U;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImage img = VK_NULL_HANDLE;
        VkResult rc = vkCreateImage(dev, &ici, nullptr, &img);
        if (rc != VK_SUCCESS) {
            out_failed_op = "vkCreateImage";
            return static_cast<std::int32_t>(rc);
        }

        VkMemoryRequirements reqs{};
        vkGetImageMemoryRequirements(dev, img, &reqs);
        const std::uint32_t type_idx = find_vk_memory_type(
            from_handle<VkPhysicalDevice>(phys_device),
            reqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0U);
        if (type_idx == UINT32_MAX) {
            vkDestroyImage(dev, img, nullptr);
            out_failed_op = "vkAllocateMemory";
            return static_cast<std::int32_t>(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = reqs.size;
        mai.memoryTypeIndex = type_idx;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        rc = vkAllocateMemory(dev, &mai, nullptr, &mem);
        if (rc != VK_SUCCESS) {
            vkDestroyImage(dev, img, nullptr);
            out_failed_op = "vkAllocateMemory";
            return static_cast<std::int32_t>(rc);
        }

        rc = vkBindImageMemory(dev, img, mem, 0ULL);
        if (rc != VK_SUCCESS) {
            vkFreeMemory(dev, mem, nullptr);
            vkDestroyImage(dev, img, nullptr);
            out_failed_op = "vkBindImageMemory";
            return static_cast<std::int32_t>(rc);
        }

        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = img;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = format;
        ivci.subresourceRange = {aspect, 0U, 1U, 0U, 1U};
        VkImageView view = VK_NULL_HANDLE;
        rc = vkCreateImageView(dev, &ivci, nullptr, &view);
        if (rc != VK_SUCCESS) {
            vkFreeMemory(dev, mem, nullptr);
            vkDestroyImage(dev, img, nullptr);
            out_failed_op = "vkCreateImageView";
            return static_cast<std::int32_t>(rc);
        }

        out_img = to_handle(img);
        out_mem = to_handle(mem);
        out_view = to_handle(view);
        out_alloc_size = static_cast<std::uint64_t>(reqs.size);
        return kVkSuccess;
    }

    void destroy_image_view(VkHandle device, VkHandle view) override {
        if (view != kNullVkHandle) {
            vkDestroyImageView(from_handle<VkDevice>(device), from_handle<VkImageView>(view), nullptr);
        }
    }

    void destroy_image(VkHandle device, VkHandle img) override {
        if (img != kNullVkHandle) {
            vkDestroyImage(from_handle<VkDevice>(device), from_handle<VkImage>(img), nullptr);
        }
    }

    std::int32_t create_framebuffer(VkHandle device,
                                    VkHandle render_pass,
                                    VkHandle color_view,
                                    VkHandle depth_view,
                                    std::uint32_t width,
                                    std::uint32_t height,
                                    VkHandle& out_fb) override {
        VkImageView views[2] = {
            from_handle<VkImageView>(color_view),
            from_handle<VkImageView>(depth_view),
        };
        VkFramebufferCreateInfo fbci{};
        fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass = from_handle<VkRenderPass>(render_pass);
        fbci.attachmentCount = 2U;
        fbci.pAttachments = views;
        fbci.width = width;
        fbci.height = height;
        fbci.layers = 1U;
        VkFramebuffer fb = VK_NULL_HANDLE;
        const VkResult rc = vkCreateFramebuffer(from_handle<VkDevice>(device), &fbci, nullptr, &fb);
        if (rc == VK_SUCCESS) out_fb = to_handle(fb);
        return static_cast<std::int32_t>(rc);
    }

    void destroy_framebuffer(VkHandle device, VkHandle fb) override {
        if (fb != kNullVkHandle) {
            vkDestroyFramebuffer(
                from_handle<VkDevice>(device), from_handle<VkFramebuffer>(fb), nullptr);
        }
    }

    std::int32_t create_sampler(VkHandle device, VkHandle& out_sampler) override {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.maxLod = 0.0f;
        VkSampler sampler = VK_NULL_HANDLE;
        const VkResult rc = vkCreateSampler(from_handle<VkDevice>(device), &sci, nullptr, &sampler);
        if (rc == VK_SUCCESS) out_sampler = to_handle(sampler);
        return static_cast<std::int32_t>(rc);
    }

    void destroy_sampler(VkHandle device, VkHandle sampler) override {
        if (sampler != kNullVkHandle) {
            vkDestroySampler(from_handle<VkDevice>(device), from_handle<VkSampler>(sampler), nullptr);
        }
    }

    void update_texture_descriptor_set(VkHandle device,
                                       VkHandle desc_set,
                                       VkHandle sampler,
                                       VkHandle image_view) override {
        VkDescriptorImageInfo dii{
            from_handle<VkSampler>(sampler),
            from_handle<VkImageView>(image_view),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        VkWriteDescriptorSet wds{};
        wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds.dstSet = from_handle<VkDescriptorSet>(desc_set);
        wds.dstBinding = 0U;
        wds.descriptorCount = 1U;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wds.pImageInfo = &dii;
        vkUpdateDescriptorSets(from_handle<VkDevice>(device), 1U, &wds, 0U, nullptr);
    }

    std::int32_t record_texture_upload(VkHandle cmd_buf,
                                       VkHandle staging_buf,
                                       VkHandle tex_image,
                                       std::uint32_t width,
                                       std::uint32_t height) override {
        VkCommandBuffer cb = from_handle<VkCommandBuffer>(cmd_buf);
        VkResult rc = vkResetCommandBuffer(cb, 0U);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        rc = vkBeginCommandBuffer(cb, &bi);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkImage img = from_handle<VkImage>(tex_image);
        VkImageMemoryBarrier to_dst{};
        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = img;
        to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U};
        to_dst.srcAccessMask = 0U;
        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0U,
                             0U, nullptr, 0U, nullptr, 1U, &to_dst);

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U};
        bic.imageExtent = {width, height, 1U};
        vkCmdCopyBufferToImage(
            cb, from_handle<VkBuffer>(staging_buf), img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1U, &bic);

        VkImageMemoryBarrier to_srv{};
        to_srv.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_srv.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_srv.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_srv.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_srv.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_srv.image = img;
        to_srv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U};
        to_srv.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_srv.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0U,
                             0U, nullptr, 0U, nullptr, 1U, &to_srv);

        return static_cast<std::int32_t>(vkEndCommandBuffer(cb));
    }

    std::int32_t record_color_readback(VkHandle cmd_buf,
                                       VkHandle color_image,
                                       VkHandle staging_buf,
                                       std::uint32_t width,
                                       std::uint32_t height) override {
        VkCommandBuffer cb = from_handle<VkCommandBuffer>(cmd_buf);
        VkResult rc = vkResetCommandBuffer(cb, 0U);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        rc = vkBeginCommandBuffer(cb, &bi);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U};
        bic.imageExtent = {width, height, 1U};
        vkCmdCopyImageToBuffer(cb,
                               from_handle<VkImage>(color_image),
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               from_handle<VkBuffer>(staging_buf),
                               1U,
                               &bic);
        make_copy_visible_to_host(cb);
        return static_cast<std::int32_t>(vkEndCommandBuffer(cb));
    }

    std::int32_t create_graphics_pipeline(VkHandle device,
                                          VkHandle vert_mod,
                                          VkHandle frag_mod,
                                          VkHandle layout,
                                          VkHandle render_pass,
                                          GpuGraphicsWorkloadKind kind,
                                          VkHandle& out_pipe) override {
        const bool use_vertex_input = (kind != GpuGraphicsWorkloadKind::DrawSubmission);
        const bool depth_test = (kind != GpuGraphicsWorkloadKind::DrawSubmission);
        const VkCompareOp depth_op =
            (kind == GpuGraphicsWorkloadKind::FillRate || kind == GpuGraphicsWorkloadKind::TextureSampling)
                ? VK_COMPARE_OP_LESS_OR_EQUAL
                : (kind == GpuGraphicsWorkloadKind::DrawSubmission ? VK_COMPARE_OP_ALWAYS
                                                                   : VK_COMPARE_OP_LESS);

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = from_handle<VkShaderModule>(vert_mod);
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = from_handle<VkShaderModule>(frag_mod);
        stages[1].pName = "main";

        VkVertexInputBindingDescription bind_desc{0U, sizeof(GfxVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attr_descs[3]{};
        attr_descs[0] = {0U, 0U, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GfxVertex, px)};
        attr_descs[1] = {1U, 0U, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GfxVertex, nx)};
        attr_descs[2] = {2U, 0U, VK_FORMAT_R32G32_SFLOAT, offsetof(GfxVertex, u)};

        VkPipelineVertexInputStateCreateInfo vis{};
        vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        if (use_vertex_input) {
            vis.vertexBindingDescriptionCount = 1U;
            vis.pVertexBindingDescriptions = &bind_desc;
            vis.vertexAttributeDescriptionCount = 3U;
            vis.pVertexAttributeDescriptions = attr_descs;
        }

        VkPipelineInputAssemblyStateCreateInfo ias{};
        ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1U;
        vps.scissorCount = 1U;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo dss{};
        dss.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        dss.depthTestEnable = depth_test ? VK_TRUE : VK_FALSE;
        dss.depthWriteEnable = depth_test ? VK_TRUE : VK_FALSE;
        dss.depthCompareOp = depth_op;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cbs{};
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbs.attachmentCount = 1U;
        cbs.pAttachments = &cba;

        const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dys{};
        dys.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dys.dynamicStateCount = 2U;
        dys.pDynamicStates = dyn_states;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount = 2U;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vis;
        gpci.pInputAssemblyState = &ias;
        gpci.pViewportState = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &dss;
        gpci.pColorBlendState = &cbs;
        gpci.pDynamicState = &dys;
        gpci.layout = from_handle<VkPipelineLayout>(layout);
        gpci.renderPass = from_handle<VkRenderPass>(render_pass);
        gpci.subpass = 0U;

        VkPipeline pipe = VK_NULL_HANDLE;
        const VkResult rc = vkCreateGraphicsPipelines(
            from_handle<VkDevice>(device), VK_NULL_HANDLE, 1U, &gpci, nullptr, &pipe);
        if (rc == VK_SUCCESS) out_pipe = to_handle(pipe);
        return static_cast<std::int32_t>(rc);
    }

    std::int32_t record_graphics_frame(VkHandle cmd_buf,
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
                                       std::uint32_t frame_idx) override {
        VkCommandBuffer cb = from_handle<VkCommandBuffer>(cmd_buf);
        VkResult rc = vkResetCommandBuffer(cb, 0U);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        rc = vkBeginCommandBuffer(cb, &bi);
        if (rc != VK_SUCCESS) return static_cast<std::int32_t>(rc);

        if (frame_idx > 0U) {
            VkMemoryBarrier frame_order{VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                        nullptr,
                                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                            VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                                 VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                                 0U,
                                 1U,
                                 &frame_order,
                                 0U,
                                 nullptr,
                                 0U,
                                 nullptr);
        }

        VkQueryPool qp = from_handle<VkQueryPool>(query_pool);
        if (use_ts) {
            vkCmdResetQueryPool(cb, qp, 0U, 2U);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0U);
        }

        VkClearValue clears[2]{};
        clears[0].color = {{16.0f / 255.0f, 17.0f / 255.0f, 20.0f / 255.0f, 1.0f}};
        clears[1].depthStencil = {1.0f, 0U};

        VkRenderPassBeginInfo rpbi{};
        rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass = from_handle<VkRenderPass>(render_pass);
        rpbi.framebuffer = from_handle<VkFramebuffer>(framebuffer);
        rpbi.renderArea.offset = {0, 0};
        rpbi.renderArea.extent = {params.width, params.height};
        rpbi.clearValueCount = 2U;
        rpbi.pClearValues = clears;

        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport vp{0.0f, 0.0f, static_cast<float>(params.width), static_cast<float>(params.height), 0.0f, 1.0f};
        vkCmdSetViewport(cb, 0U, 1U, &vp);
        VkRect2D scissor{{0, 0}, {params.width, params.height}};
        vkCmdSetScissor(cb, 0U, 1U, &scissor);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, from_handle<VkPipeline>(pipeline));

        const VkDeviceSize zero_off = 0ULL;
        const VkShaderStageFlags pc_stages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        VkPipelineLayout plain_pl = from_handle<VkPipelineLayout>(pipe_layout_plain);
        VkPipelineLayout tex_pl = from_handle<VkPipelineLayout>(pipe_layout_tex);
        VkBuffer vb = from_handle<VkBuffer>(vbo);
        VkBuffer ib = from_handle<VkBuffer>(ibo);

        switch (params.kind) {
            case GpuGraphicsWorkloadKind::GeometryThroughput: {
                vkCmdBindVertexBuffers(cb, 0U, 1U, &vb, &zero_off);
                vkCmdBindIndexBuffer(cb, ib, 0ULL, VK_INDEX_TYPE_UINT32);
                PushConstants pc{params.batch_count, frame_idx, 0.85f, 0.70f};
                vkCmdPushConstants(cb, plain_pl, pc_stages, 0U, sizeof(pc), &pc);
                vkCmdDrawIndexed(cb, index_count, params.batch_count, 0U, 0, 0U);
                break;
            }
            case GpuGraphicsWorkloadKind::FillRate: {
                vkCmdBindVertexBuffers(cb, 0U, 1U, &vb, &zero_off);
                vkCmdBindIndexBuffer(cb, ib, 0ULL, VK_INDEX_TYPE_UINT32);
                const std::uint32_t layers = (params.batch_count == 0U) ? 1U : params.batch_count;
                for (std::uint32_t k = 0U; k < layers; ++k) {
                    const float z = 0.90f - 0.80f * (static_cast<float>(k) / static_cast<float>(layers));
                    PushConstants pc{k, layers, z, 0.0f};
                    vkCmdPushConstants(cb, plain_pl, pc_stages, 0U, sizeof(pc), &pc);
                    vkCmdDrawIndexed(cb, index_count, 1U, 0U, 0, 0U);
                }
                break;
            }
            case GpuGraphicsWorkloadKind::TextureSampling: {
                vkCmdBindVertexBuffers(cb, 0U, 1U, &vb, &zero_off);
                vkCmdBindIndexBuffer(cb, ib, 0ULL, VK_INDEX_TYPE_UINT32);
                VkDescriptorSet ds = from_handle<VkDescriptorSet>(tex_desc_set);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, tex_pl, 0U, 1U, &ds, 0U, nullptr);
                const std::uint32_t layers = (params.batch_count == 0U) ? 1U : params.batch_count;
                for (std::uint32_t k = 0U; k < layers; ++k) {
                    const float z = 0.90f - 0.80f * (static_cast<float>(k) / static_cast<float>(layers));
                    PushConstants pc{k, layers, z, 1.0f / 256.0f};
                    vkCmdPushConstants(cb, tex_pl, pc_stages, 0U, sizeof(pc), &pc);
                    vkCmdDrawIndexed(cb, index_count, 1U, 0U, 0, 0U);
                }
                break;
            }
            case GpuGraphicsWorkloadKind::TechnicalPbr: {
                vkCmdBindVertexBuffers(cb, 0U, 1U, &vb, &zero_off);
                vkCmdBindIndexBuffer(cb, ib, 0ULL, VK_INDEX_TYPE_UINT32);
                const float cols = (params.batch_count <= 4U) ? 2.0f : 4.0f;
                PushConstants pc{params.batch_count, frame_idx, cols, 2.0f};
                vkCmdPushConstants(cb, plain_pl, pc_stages, 0U, sizeof(pc), &pc);
                vkCmdDrawIndexed(cb, index_count, params.batch_count, 0U, 0, 0U);
                break;
            }
            case GpuGraphicsWorkloadKind::DrawSubmission: {
                const std::uint32_t draws = (params.batch_count == 0U) ? 1U : params.batch_count;
                const float cols = (draws <= 1000U) ? 40.0f : 50.0f;
                const float rows = (draws <= 1000U) ? 25.0f : 40.0f;
                for (std::uint32_t d = 0U; d < draws; ++d) {
                    PushConstants pc{d, draws, cols, rows};
                    vkCmdPushConstants(cb, plain_pl, pc_stages, 0U, sizeof(pc), &pc);
                    vkCmdDraw(cb, 6U, 1U, 0U, 0U);
                }
                break;
            }
        }

        vkCmdEndRenderPass(cb);

        if (use_ts) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1U);
        }
        return static_cast<std::int32_t>(vkEndCommandBuffer(cb));
    }

private:
    std::uint32_t instance_api_version_{0U};
};

#endif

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

