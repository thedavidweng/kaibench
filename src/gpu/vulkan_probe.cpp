#include "gpu/vulkan_probe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

#if defined(KAIBENCH_TARGET_NS2)
#include <vulkan/vulkan.h>
#endif

namespace kaibench::gpu {

namespace {

bool has_extension(const std::vector<std::string>& exts, const char* name) {
    return std::find(exts.begin(), exts.end(), name) != exts.end();
}

VulkanErrorRecord make_vk_error(std::int32_t rc, const char* context, const std::string& reason) {
    return VulkanErrorRecord{
        "vulkan",
        rc,
        format_vk_result(rc),
        reason,
        context != nullptr ? context : "",
    };
}

#if defined(KAIBENCH_TARGET_NS2)

VulkanDeviceType map_vk_device_type(VkPhysicalDeviceType t) noexcept {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_OTHER:
            return VulkanDeviceType::Other;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
            return VulkanDeviceType::IntegratedGpu;
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
            return VulkanDeviceType::DiscreteGpu;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
            return VulkanDeviceType::VirtualGpu;
        case VK_PHYSICAL_DEVICE_TYPE_CPU:
            return VulkanDeviceType::Cpu;
        default:
            return VulkanDeviceType::Unknown;
    }
}

class OunceVkProbeDriver final : public IVulkanProbeDriver {
public:
    ~OunceVkProbeDriver() override { destroy_instance(); }

    std::int32_t create_instance(std::uint32_t& out_instance_api_version) override {
        destroy_instance();

        std::uint32_t supported_ver = VK_API_VERSION_1_0;
        if (vkEnumerateInstanceVersion(&supported_ver) != VK_SUCCESS) {
            supported_ver = VK_API_VERSION_1_0;
        }
        const std::uint32_t requested_ver =
            (supported_ver >= VK_API_VERSION_1_3) ? VK_API_VERSION_1_3 : supported_ver;
        out_instance_api_version = requested_ver;
        instance_api_version_ = requested_ver;

        VkApplicationInfo app_info{};
        app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app_info.pApplicationName = "KaiBench";
        app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
        app_info.pEngineName = "KaiBenchEngine";
        app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
        app_info.apiVersion = requested_ver;

        // Offscreen-only VkInstance: never requests Vi2Layer or surface extensions.
        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app_info;

        VkResult rc = vkCreateInstance(&ci, nullptr, &instance_);
        if (rc == VK_ERROR_INCOMPATIBLE_DRIVER && requested_ver > VK_API_VERSION_1_0) {
            app_info.apiVersion = VK_API_VERSION_1_0;
            out_instance_api_version = VK_API_VERSION_1_0;
            instance_api_version_ = VK_API_VERSION_1_0;
            rc = vkCreateInstance(&ci, nullptr, &instance_);
        }
        return static_cast<std::int32_t>(rc);
    }

    std::int32_t enumerate_physical_devices(std::uint32_t& out_device_count) override {
        devices_.clear();
        out_device_count = 0U;
        if (instance_ == VK_NULL_HANDLE) {
            return static_cast<std::int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        std::uint32_t count = 0U;
        VkResult rc = vkEnumeratePhysicalDevices(instance_, &count, nullptr);
        if (rc != VK_SUCCESS) {
            return static_cast<std::int32_t>(rc);
        }
        if (count == 0U) {
            return static_cast<std::int32_t>(VK_SUCCESS);
        }
        devices_.resize(count);
        rc = vkEnumeratePhysicalDevices(instance_, &count, devices_.data());
        if (rc != VK_SUCCESS && rc != VK_INCOMPLETE) {
            devices_.clear();
            return static_cast<std::int32_t>(rc);
        }
        devices_.resize(count);
        out_device_count = count;
        return static_cast<std::int32_t>(VK_SUCCESS);
    }

    std::int32_t query_device_extensions(std::uint32_t device_index,
                                         std::vector<std::string>& out_extensions) override {
        out_extensions.clear();
        if (device_index >= devices_.size()) {
            return static_cast<std::int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        std::uint32_t count = 0U;
        VkResult rc = vkEnumerateDeviceExtensionProperties(devices_[device_index], nullptr, &count, nullptr);
        if (rc != VK_SUCCESS) {
            return static_cast<std::int32_t>(rc);
        }
        if (count == 0U) {
            return static_cast<std::int32_t>(VK_SUCCESS);
        }
        std::vector<VkExtensionProperties> props(count);
        rc = vkEnumerateDeviceExtensionProperties(devices_[device_index], nullptr, &count, props.data());
        if (rc != VK_SUCCESS && rc != VK_INCOMPLETE) {
            return static_cast<std::int32_t>(rc);
        }
        out_extensions.reserve(count);
        for (std::uint32_t i = 0U; i < count; ++i) {
            out_extensions.emplace_back(props[i].extensionName);
        }
        return static_cast<std::int32_t>(VK_SUCCESS);
    }

    std::int32_t query_device_info(std::uint32_t device_index,
                                   const std::vector<std::string>& extensions,
                                   VulkanRawDeviceInfo& out_info) override {
        if (device_index >= devices_.size()) {
            return static_cast<std::int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        VkPhysicalDevice phys = devices_[device_index];

        VkPhysicalDeviceProperties core_props{};
        vkGetPhysicalDeviceProperties(phys, &core_props);

        out_info.api_version = core_props.apiVersion;
        out_info.driver_version = core_props.driverVersion;
        out_info.vendor_id = core_props.vendorID;
        out_info.device_id = core_props.deviceID;
        out_info.device_type = map_vk_device_type(core_props.deviceType);
        out_info.device_name = core_props.deviceName;
        out_info.timestamp_period_ns = core_props.limits.timestampPeriod;

        VkPhysicalDeviceFeatures core_feats{};
        vkGetPhysicalDeviceFeatures(phys, &core_feats);
        out_info.features.shader_float64 = (core_feats.shaderFloat64 == VK_TRUE);
        out_info.features.shader_int64 = (core_feats.shaderInt64 == VK_TRUE);
        out_info.features.shader_int16 = (core_feats.shaderInt16 == VK_TRUE);

        const bool can_query_v11 =
            (instance_api_version_ >= VK_API_VERSION_1_1) && (core_props.apiVersion >= VK_API_VERSION_1_1);
        if (can_query_v11) {
            VkPhysicalDeviceDriverProperties driver_props{};
            driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
            const bool has_driver_props =
                (core_props.apiVersion >= VK_API_VERSION_1_2) ||
                has_extension(extensions, VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME);

            VkPhysicalDeviceProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            if (has_driver_props) {
                props2.pNext = &driver_props;
            }
            vkGetPhysicalDeviceProperties2(phys, &props2);

            if (has_driver_props) {
                out_info.driver_id = static_cast<std::uint32_t>(driver_props.driverID);
                out_info.driver_name = driver_props.driverName;
                out_info.driver_info = driver_props.driverInfo;
                char conf[32];
                std::snprintf(conf,
                              sizeof(conf),
                              "%u.%u.%u.%u",
                              driver_props.conformanceVersion.major,
                              driver_props.conformanceVersion.minor,
                              driver_props.conformanceVersion.subminor,
                              driver_props.conformanceVersion.patch);
                out_info.conformance_version = conf;
            }

            VkPhysicalDevice16BitStorageFeatures feat_16bit{};
            feat_16bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;

            VkPhysicalDeviceShaderFloat16Int8Features feat_fp16{};
            feat_fp16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

            VkPhysicalDeviceSubgroupSizeControlFeatures feat_subgroup{};
            feat_subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;

            VkPhysicalDeviceAccelerationStructureFeaturesKHR feat_as{};
            feat_as.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;

            VkPhysicalDeviceRayTracingPipelineFeaturesKHR feat_rtp{};
            feat_rtp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;

            VkPhysicalDeviceRayQueryFeaturesKHR feat_rq{};
            feat_rq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;

            void* head = nullptr;
            auto push_pnext = [&head](void* node, auto* typed_ptr) {
                typed_ptr->pNext = head;
                head = node;
            };

            const bool query_16bit =
                (core_props.apiVersion >= VK_API_VERSION_1_1) ||
                has_extension(extensions, VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
            const bool query_fp16 =
                (core_props.apiVersion >= VK_API_VERSION_1_2) ||
                has_extension(extensions, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
            const bool query_subgroup =
                (core_props.apiVersion >= VK_API_VERSION_1_3) ||
                has_extension(extensions, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
            const bool query_as = has_extension(extensions, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
            const bool query_rtp = has_extension(extensions, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
            const bool query_rq = has_extension(extensions, VK_KHR_RAY_QUERY_EXTENSION_NAME);

            if (query_16bit) push_pnext(&feat_16bit, &feat_16bit);
            if (query_fp16) push_pnext(&feat_fp16, &feat_fp16);
            if (query_subgroup) push_pnext(&feat_subgroup, &feat_subgroup);
            if (query_as) push_pnext(&feat_as, &feat_as);
            if (query_rtp) push_pnext(&feat_rtp, &feat_rtp);
            if (query_rq) push_pnext(&feat_rq, &feat_rq);

            VkPhysicalDeviceFeatures2 feats2{};
            feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            feats2.pNext = head;
            vkGetPhysicalDeviceFeatures2(phys, &feats2);

            if (query_16bit) {
                out_info.features.storage_buffer_16bit_access = (feat_16bit.storageBuffer16BitAccess == VK_TRUE);
                out_info.features.uniform_and_storage_buffer_16bit_access =
                    (feat_16bit.uniformAndStorageBuffer16BitAccess == VK_TRUE);
            }
            if (query_fp16) {
                out_info.features.shader_float16 = (feat_fp16.shaderFloat16 == VK_TRUE);
            }
            if (query_subgroup) {
                out_info.features.subgroup_size_control = (feat_subgroup.subgroupSizeControl == VK_TRUE);
            }
            if (query_as) {
                out_info.rt_accel_feature_supported = (feat_as.accelerationStructure == VK_TRUE);
            }
            if (query_rtp) {
                out_info.rt_pipeline_feature_supported = (feat_rtp.rayTracingPipeline == VK_TRUE);
            }
            if (query_rq) {
                out_info.rt_query_feature_supported = (feat_rq.rayQuery == VK_TRUE);
            }
        }

        return static_cast<std::int32_t>(VK_SUCCESS);
    }

    std::int32_t query_queue_families(std::uint32_t device_index,
                                      std::vector<VulkanQueueFamilyInfo>& out_queues) override {
        out_queues.clear();
        if (device_index >= devices_.size()) {
            return static_cast<std::int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        std::uint32_t count = 0U;
        vkGetPhysicalDeviceQueueFamilyProperties(devices_[device_index], &count, nullptr);
        std::vector<VkQueueFamilyProperties> props(count);
        if (count > 0U) {
            vkGetPhysicalDeviceQueueFamilyProperties(devices_[device_index], &count, props.data());
        }
        out_queues.reserve(count);
        for (std::uint32_t i = 0U; i < count; ++i) {
            VulkanQueueFamilyInfo qi{};
            qi.family_index = i;
            qi.queue_flags = static_cast<std::uint32_t>(props[i].queueFlags);
            qi.queue_count = props[i].queueCount;
            qi.timestamp_valid_bits = props[i].timestampValidBits;
            qi.supports_graphics = (props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0U;
            qi.supports_compute = (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0U;
            qi.supports_transfer = (props[i].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0U;
            out_queues.push_back(qi);
        }
        return static_cast<std::int32_t>(VK_SUCCESS);
    }

    std::int32_t query_memory_info(std::uint32_t device_index,
                                   bool query_budget_ext,
                                   std::vector<VulkanMemoryHeapInfo>& out_heaps,
                                   std::vector<VulkanMemoryTypeInfo>& out_types) override {
        out_heaps.clear();
        out_types.clear();
        if (device_index >= devices_.size()) {
            return static_cast<std::int32_t>(VK_ERROR_INITIALIZATION_FAILED);
        }
        VkPhysicalDevice phys = devices_[device_index];

        VkPhysicalDeviceMemoryProperties mem_props{};
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_props{};
        budget_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;

        bool got_budget = false;
        if (query_budget_ext && instance_api_version_ >= VK_API_VERSION_1_1) {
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
            hi.is_device_local = (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0U;
            hi.capacity_bytes = static_cast<std::uint64_t>(mem_props.memoryHeaps[i].size);
            if (got_budget) {
                hi.budget_bytes = static_cast<std::uint64_t>(budget_props.heapBudget[i]);
                hi.usage_bytes = static_cast<std::uint64_t>(budget_props.heapUsage[i]);
            }
            out_heaps.push_back(hi);
        }

        out_types.reserve(mem_props.memoryTypeCount);
        for (std::uint32_t i = 0U; i < mem_props.memoryTypeCount; ++i) {
            VulkanMemoryTypeInfo ti{};
            ti.type_index = i;
            ti.heap_index = mem_props.memoryTypes[i].heapIndex;
            ti.property_flags = static_cast<std::uint32_t>(mem_props.memoryTypes[i].propertyFlags);
            out_types.push_back(ti);
        }

        return static_cast<std::int32_t>(VK_SUCCESS);
    }

    void destroy_instance() override {
        devices_.clear();
        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
    }

private:
    VkInstance instance_{VK_NULL_HANDLE};
    std::uint32_t instance_api_version_{0U};
    std::vector<VkPhysicalDevice> devices_{};
};

#else

class HostUnavailableProbeDriver final : public IVulkanProbeDriver {
public:
    std::int32_t create_instance(std::uint32_t& out_instance_api_version) override {
        out_instance_api_version = 0U;
        return -9;  // VK_ERROR_INCOMPATIBLE_DRIVER (host build has no OunceVK)
    }
    std::int32_t enumerate_physical_devices(std::uint32_t& out_device_count) override {
        out_device_count = 0U;
        return -9;
    }
    std::int32_t query_device_extensions(std::uint32_t, std::vector<std::string>&) override {
        return -9;
    }
    std::int32_t query_device_info(std::uint32_t,
                                   const std::vector<std::string>&,
                                   VulkanRawDeviceInfo&) override {
        return -9;
    }
    std::int32_t query_queue_families(std::uint32_t, std::vector<VulkanQueueFamilyInfo>&) override {
        return -9;
    }
    std::int32_t query_memory_info(std::uint32_t,
                                   bool,
                                   std::vector<VulkanMemoryHeapInfo>&,
                                   std::vector<VulkanMemoryTypeInfo>&) override {
        return -9;
    }
    void destroy_instance() override {}
};

#endif

}  // namespace

#include "detail/probe_format.inc"

bool queue_family_supports_timestamps(const VulkanQueueFamilyInfo& queue_family,
                                      float timestamp_period_ns) noexcept {
    const bool valid_bits =
        queue_family.timestamp_valid_bits > 0U && queue_family.timestamp_valid_bits <= 64U;
    const bool valid_period =
        std::isfinite(timestamp_period_ns) && timestamp_period_ns > 0.0f;
    return queue_family.queue_count > 0U && valid_bits && valid_period;
}

std::optional<std::uint64_t> compute_vulkan_timestamp_delta_ns(
    std::uint64_t raw_start,
    std::uint64_t raw_end,
    std::uint32_t timestamp_valid_bits,
    float timestamp_period_ns) noexcept {
    if (timestamp_valid_bits == 0U || timestamp_valid_bits > 64U) {
        return std::nullopt;
    }
    if (!std::isfinite(timestamp_period_ns) || timestamp_period_ns <= 0.0f) {
        return std::nullopt;
    }
    const std::uint64_t mask =
        (timestamp_valid_bits == 64U)
            ? std::numeric_limits<std::uint64_t>::max()
            : ((1ULL << timestamp_valid_bits) - 1ULL);
    const std::uint64_t t0 = raw_start & mask;
    const std::uint64_t t1 = raw_end & mask;
    const std::uint64_t delta_ticks = (t1 - t0) & mask;
    if (delta_ticks == 0ULL) {
        return std::nullopt;
    }
    const double ns =
        static_cast<double>(delta_ticks) * static_cast<double>(timestamp_period_ns);
    if (!std::isfinite(ns) || ns < 1.0 || ns > 9e18) {
        return std::nullopt;
    }
    return static_cast<std::uint64_t>(std::llround(ns));
}

VulkanCapabilityReport probe_vulkan_capabilities(IVulkanProbeDriver& driver,
                                                 bool retain_instance) {
    VulkanCapabilityReport rep{};

    const std::int32_t inst_rc = driver.create_instance(rep.instance_api_version);
    rep.init_result = inst_rc;
    if (inst_rc != 0) {
        rep.available = false;
        rep.fatal_error = make_vk_error(inst_rc, "vkCreateInstance", "Vulkan instance unavailable");
        driver.destroy_instance();
        return rep;
    }

    const std::int32_t enum_rc = driver.enumerate_physical_devices(rep.device_count);
    if (enum_rc != 0) {
        rep.available = false;
        rep.init_result = enum_rc;
        rep.fatal_error = make_vk_error(enum_rc, "vkEnumeratePhysicalDevices", "Physical device enumeration failed");
        driver.destroy_instance();
        return rep;
    }
    if (rep.device_count == 0U) {
        rep.available = false;
        rep.init_result = -3;  // VK_ERROR_INITIALIZATION_FAILED
        rep.fatal_error = make_vk_error(-3, "vkEnumeratePhysicalDevices", "No Vulkan physical devices reported");
        driver.destroy_instance();
        return rep;
    }

    const std::int32_t ext_rc = driver.query_device_extensions(0U, rep.extensions);
    if (ext_rc != 0) {
        rep.sub_errors.push_back(
            make_vk_error(ext_rc, "vkEnumerateDeviceExtensionProperties", "Failed to enumerate device extensions"));
    } else {
        std::sort(rep.extensions.begin(), rep.extensions.end());
    }

    rep.memory_budget_ext_supported = has_extension(rep.extensions, "VK_EXT_memory_budget");
    rep.ray_tracing.acceleration_structure_ext = has_extension(rep.extensions, "VK_KHR_acceleration_structure");
    rep.ray_tracing.ray_tracing_pipeline_ext = has_extension(rep.extensions, "VK_KHR_ray_tracing_pipeline");
    rep.ray_tracing.ray_query_ext = has_extension(rep.extensions, "VK_KHR_ray_query");

    VulkanRawDeviceInfo raw{};
    const std::int32_t info_rc = driver.query_device_info(0U, rep.extensions, raw);
    if (info_rc != 0) {
        rep.sub_errors.push_back(
            make_vk_error(info_rc, "vkGetPhysicalDeviceProperties2", "Failed to query device properties/features"));
    } else {
        rep.device_api_version = raw.api_version;
        rep.driver_version = raw.driver_version;
        rep.vendor_id = raw.vendor_id;
        rep.device_id = raw.device_id;
        rep.device_type = raw.device_type;
        rep.device_name = raw.device_name;
        rep.driver_id = raw.driver_id;
        rep.driver_name = raw.driver_name;
        rep.driver_info = raw.driver_info;
        rep.conformance_version = raw.conformance_version;
        rep.features = raw.features;
        rep.timestamp_period_ns = raw.timestamp_period_ns;

        rep.ray_tracing.acceleration_structure_supported =
            rep.ray_tracing.acceleration_structure_ext && raw.rt_accel_feature_supported;
        rep.ray_tracing.ray_tracing_pipeline_supported =
            rep.ray_tracing.ray_tracing_pipeline_ext && raw.rt_pipeline_feature_supported;
        rep.ray_tracing.ray_query_supported =
            rep.ray_tracing.ray_query_ext && raw.rt_query_feature_supported;
    }

    const std::int32_t queue_rc = driver.query_queue_families(0U, rep.queue_families);
    if (queue_rc != 0) {
        rep.sub_errors.push_back(
            make_vk_error(queue_rc, "vkGetPhysicalDeviceQueueFamilyProperties", "Failed to query queue families"));
    } else {
        // Prefer dedicated compute queue with timestamps, else any compute queue with timestamps, else any compute queue.
        std::optional<std::uint32_t> best_q;
        int best_score = -1;
        for (const auto& q : rep.queue_families) {
            if (!q.supports_compute || q.queue_count == 0U) {
                continue;
            }
            int score = 0;
            if (!q.supports_graphics) {
                score += 1;  // dedicated compute/async queue
            }
            if (q.timestamp_valid_bits > 0U && q.timestamp_valid_bits <= 64U) {
                score += 2;
            }
            if (score > best_score) {
                best_score = score;
                best_q = q.family_index;
            }
        }
        rep.selected_compute_queue_family = best_q;
        if (best_q.has_value()) {
            for (const auto& q : rep.queue_families) {
                if (q.family_index == *best_q) {
                    rep.timestamp_valid_bits = q.timestamp_valid_bits;
                    break;
                }
            }
        }

        // Select graphics queue family (preferring valid timestamps and transfer/compute support).
        std::optional<std::uint32_t> best_gfx;
        int best_gfx_score = -1;
        for (const auto& q : rep.queue_families) {
            if (!q.supports_graphics || q.queue_count == 0U) {
                continue;
            }
            int score = 0;
            if (q.supports_transfer) {
                score += 1;
            }
            if (q.timestamp_valid_bits > 0U && q.timestamp_valid_bits <= 64U) {
                score += 2;
            }
            if (score > best_gfx_score) {
                best_gfx_score = score;
                best_gfx = q.family_index;
            }
        }
        rep.selected_graphics_queue_family = best_gfx;
        if (best_gfx.has_value()) {
            for (const auto& q : rep.queue_families) {
                if (q.family_index == *best_gfx) {
                    rep.graphics_timestamp_valid_bits = q.timestamp_valid_bits;
                    break;
                }
            }
        }
    }

    const bool valid_period =
        std::isfinite(rep.timestamp_period_ns) && rep.timestamp_period_ns > 0.0f;
    rep.timestamps_supported =
        rep.selected_compute_queue_family.has_value() &&
        rep.timestamp_valid_bits > 0U && rep.timestamp_valid_bits <= 64U && valid_period;
    rep.recommended_timing_method = rep.timestamps_supported ? "vk_timestamp" : "wall_clock_fence";

    rep.graphics_timestamps_supported = rep.selected_graphics_queue_family.has_value() &&
                                        rep.graphics_timestamp_valid_bits > 0U &&
                                        rep.graphics_timestamp_valid_bits <= 64U && valid_period;
    rep.graphics_recommended_timing_method =
        rep.graphics_timestamps_supported ? "vk_timestamp" : "wall_clock_fence";

    const std::int32_t mem_rc = driver.query_memory_info(
        0U, rep.memory_budget_ext_supported, rep.memory_heaps, rep.memory_types);
    if (mem_rc != 0) {
        rep.sub_errors.push_back(
            make_vk_error(mem_rc, "vkGetPhysicalDeviceMemoryProperties2", "Failed to query memory heaps/budget"));
    } else {
        bool all_device_local_host_visible = !rep.memory_types.empty();
        bool saw_device_local_type = false;
        for (const auto& t : rep.memory_types) {
            const bool dev_local = (t.property_flags & 0x01U) != 0U;
            const bool host_vis = (t.property_flags & 0x02U) != 0U;
            if (dev_local) {
                saw_device_local_type = true;
                if (!host_vis) {
                    all_device_local_host_visible = false;
                }
            }
        }
        rep.is_unified_memory = (rep.device_type == VulkanDeviceType::IntegratedGpu) ||
                                (saw_device_local_type && all_device_local_host_visible);
    }

    if (!retain_instance) {
        driver.destroy_instance();
    }
    rep.available = true;
    rep.init_result = 0;
    return rep;
}

VulkanCapabilityReport probe_default_vulkan_capabilities() {
#if defined(KAIBENCH_TARGET_NS2)
    OunceVkProbeDriver driver;
#else
    HostUnavailableProbeDriver driver;
#endif
    return probe_vulkan_capabilities(driver);
}

}  // namespace kaibench::gpu
