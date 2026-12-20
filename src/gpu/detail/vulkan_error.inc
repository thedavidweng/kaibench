    GpuDispatchResult make_unavailable_dispatch(const std::string& timing_method) const {
        return GpuDispatchResult{
            false,
            (caps_.init_result != 0) ? caps_.init_result : kVkErrorInitializationFailed,
            false,
            false,
            true,
            timing_method,
            0ULL,
            init_error_,
        };
    }

    GpuDispatchResult make_device_lost_dispatch(const std::string& reason) const {
        return GpuDispatchResult{
            false,
            kVkErrorDeviceLost,
            true,
            false,
            false,
            caps_.timestamps_supported ? "vk_timestamp" : "wall_clock_fence",
            0ULL,
            VulkanErrorRecord{
                "vulkan",
                kVkErrorDeviceLost,
                format_vk_result(kVkErrorDeviceLost),
                reason,
                "vkDevice",
            },
            false,
            0ULL,
            std::nullopt,
            false,
            total_device_allocated_bytes(),
            total_host_visible_allocated_bytes(),
        };
    }

    GpuDispatchResult make_unsupported_dispatch(std::int32_t rc,
                                                const std::string& reason,
                                                const std::string& context,
                                                const std::string& timing_method) const {
        return GpuDispatchResult{
            false,
            rc,
            false,
            false,
            true,
            timing_method,
            0ULL,
            VulkanErrorRecord{"vulkan", rc, format_vk_result(rc), reason, context},
        };
    }

    GpuDispatchResult make_cancelled_dispatch(const std::string& context,
                                              const std::string& timing_method) const {
        return GpuDispatchResult{
            false,
            kVkTimeout,
            false,
            false,
            false,
            timing_method,
            0ULL,
            VulkanErrorRecord{
                "vulkan",
                kVkTimeout,
                format_vk_result(kVkTimeout),
                "Cancelled during compute execution",
                context,
            },
            false,
            0ULL,
            std::nullopt,
            true,
            total_device_allocated_bytes(),
            total_host_visible_allocated_bytes(),
        };
    }

    GpuDispatchResult make_compute_oom_result(std::int32_t rc,
                                              const char* context,
                                              const std::string& reason,
                                              std::uint64_t required_bytes,
                                              std::optional<std::uint64_t> avail_bytes,
                                              const std::string& timing_method) const {
        return GpuDispatchResult{
            false,
            rc,
            false,
            false,
            false,
            timing_method,
            0ULL,
            VulkanErrorRecord{
                "vulkan",
                rc,
                format_vk_result(rc),
                reason,
                context,
            },
            true,
            required_bytes,
            avail_bytes,
            false,
            total_device_allocated_bytes(),
            total_host_visible_allocated_bytes(),
        };
    }

    GpuDispatchResult make_compute_err_result(const VulkanErrorRecord& err,
                                              const std::string& timing_method,
                                              std::uint64_t required_bytes) const {
        const bool oom = is_vulkan_oom_result(err.vk_result);
        return GpuDispatchResult{
            false,
            err.vk_result,
            err.vk_result == kVkErrorDeviceLost,
            err.vk_result == kVkTimeout,
            false,
            timing_method,
            0ULL,
            err,
            oom,
            oom ? required_bytes : 0ULL,
            oom ? reported_device_local_available() : std::nullopt,
            false,
            total_device_allocated_bytes(),
            total_host_visible_allocated_bytes(),
        };
    }

    GpuDispatchResult handle_vk_failure(std::int32_t rc,
                                        const char* context,
                                        const std::string& reason,
                                        const std::string& timing_method) {
        if (rc == kVkErrorDeviceLost) {
            device_lost_.store(true, std::memory_order_release);
        }
        const bool oom = is_vulkan_oom_result(rc);
        return GpuDispatchResult{
            false,
            rc,
            rc == kVkErrorDeviceLost,
            rc == kVkTimeout,
            false,
            timing_method,
            0ULL,
            VulkanErrorRecord{
                "vulkan",
                rc,
                format_vk_result(rc),
                reason,
                context != nullptr ? context : "",
            },
            oom,
            0ULL,
            oom ? reported_device_local_available() : std::nullopt,
            false,
            total_device_allocated_bytes(),
            total_host_visible_allocated_bytes(),
        };
    }

    std::optional<VulkanErrorRecord> make_err(std::int32_t rc,
                                              const char* ctx,
                                              const std::string& reason) {
        if (rc == kVkErrorDeviceLost) {
            device_lost_.store(true, std::memory_order_release);
        }
        return VulkanErrorRecord{
            "vulkan",
            rc,
            format_vk_result(rc),
            reason,
            ctx != nullptr ? ctx : "",
        };
    }

