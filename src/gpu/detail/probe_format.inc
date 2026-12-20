std::string format_vk_result(std::int32_t vk_result) {
    const char* name = nullptr;
    switch (vk_result) {
        case 0: name = "VK_SUCCESS"; break;
        case 1: name = "VK_NOT_READY"; break;
        case 2: name = "VK_TIMEOUT"; break;
        case 5: name = "VK_INCOMPLETE"; break;
        case -1: name = "VK_ERROR_OUT_OF_HOST_MEMORY"; break;
        case -2: name = "VK_ERROR_OUT_OF_DEVICE_MEMORY"; break;
        case -3: name = "VK_ERROR_INITIALIZATION_FAILED"; break;
        case -4: name = "VK_ERROR_DEVICE_LOST"; break;
        case -5: name = "VK_ERROR_MEMORY_MAP_FAILED"; break;
        case -6: name = "VK_ERROR_LAYER_NOT_PRESENT"; break;
        case -7: name = "VK_ERROR_EXTENSION_NOT_PRESENT"; break;
        case -8: name = "VK_ERROR_FEATURE_NOT_PRESENT"; break;
        case -9: name = "VK_ERROR_INCOMPATIBLE_DRIVER"; break;
        case -10: name = "VK_ERROR_TOO_MANY_OBJECTS"; break;
        case -11: name = "VK_ERROR_FORMAT_NOT_SUPPORTED"; break;
        case -12: name = "VK_ERROR_FRAGMENTED_POOL"; break;
        case -13: name = "VK_ERROR_UNKNOWN"; break;
        case -1000069000: name = "VK_ERROR_OUT_OF_POOL_MEMORY"; break;
        case -1000072003: name = "VK_ERROR_INVALID_EXTERNAL_HANDLE"; break;
        case -1000161000: name = "VK_ERROR_FRAGMENTATION"; break;
        case -1000255000: name = "VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT"; break;
        case -1000257000: name = "VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS"; break;
        default: break;
    }
    if (name != nullptr) {
        return std::string(name) + " (" + std::to_string(vk_result) + ")";
    }
    return "VkResult(" + std::to_string(vk_result) + ")";
}

std::string format_vk_api_version(std::uint32_t api_version) {
    const unsigned major = (api_version >> 22U) & 0x7FU;
    const unsigned minor = (api_version >> 12U) & 0x3FFU;
    const unsigned patch = api_version & 0xFFFU;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%u.%u.%u", major, minor, patch);
    return std::string(buf);
}

const char* vulkan_device_type_label(VulkanDeviceType type) noexcept {
    switch (type) {
        case VulkanDeviceType::Other:
            return "Other";
        case VulkanDeviceType::IntegratedGpu:
            return "Integrated GPU";
        case VulkanDeviceType::DiscreteGpu:
            return "Discrete GPU";
        case VulkanDeviceType::VirtualGpu:
            return "Virtual GPU";
        case VulkanDeviceType::Cpu:
            return "CPU";
        case VulkanDeviceType::Unknown:
            return "Unknown";
    }
    return "Unknown";
}

