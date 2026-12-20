    GpuDispatchResult dispatch_compute(const GpuDispatchParams& params,
                                       const std::vector<std::uint8_t>& input_bytes,
                                       std::vector<std::uint8_t>& output_bytes,
                                       const std::atomic<bool>& cancel_flag) override {
        const std::string fallback_method =
            caps_.timestamps_supported ? "vk_timestamp" : "wall_clock_fence";

        if (!caps_.available) {
            return make_unavailable_dispatch(fallback_method);
        }
        if (device_lost_.load(std::memory_order_acquire)) {
            return make_device_lost_dispatch("Previous Vulkan device loss");
        }

        if (params.kernel == GpuKernelKind::Fp16Fma &&
            !(caps_.features.shader_float16 && caps_.features.storage_buffer_16bit_access)) {
            return make_unsupported_dispatch(
                kVkErrorFeatureNotPresent,
                "Requires shaderFloat16 and storageBuffer16BitAccess",
                params.test_id,
                fallback_method);
        }

        if (!caps_.selected_compute_queue_family.has_value()) {
            return make_unsupported_dispatch(
                kVkErrorFeatureNotPresent, "No compute queue family", params.test_id, fallback_method);
        }
        if (params.workgroup_size_x != 64U) {
            return handle_vk_failure(
                kVkErrorInitializationFailed, "workgroupSize", "Unsupported workgroup size", fallback_method);
        }

        if (const std::int32_t pending = poll_pending_submissions(); pending != kVkSuccess) {
            return handle_vk_failure(
                pending, "vkGetFenceStatus", "Previous Vulkan submission is still pending or failed", fallback_method);
        }

        const std::uint64_t buf_size = static_cast<std::uint64_t>(input_bytes.size());
        if (buf_size == 0ULL) {
            return handle_vk_failure(
                kVkErrorInitializationFailed, params.test_id.c_str(), "Empty input buffer", fallback_method);
        }

        const std::uint64_t required_bytes =
            (params.required_bytes > 0ULL) ? params.required_bytes : buf_size * 3ULL;

        if (!initialized_) {
            std::uint64_t avail_bytes = 0ULL;
            if (!check_vulkan_device_memory_budget(caps_, required_bytes, avail_bytes)) {
                return make_compute_oom_result(
                    kVkErrorOutOfDeviceMemory,
                    "memoryBudget",
                    "Compute workload exceeds Vulkan device heap budget",
                    required_bytes,
                    avail_bytes,
                    fallback_method);
            }
        }

        if (const auto err = ensure_initialized()) {
            return make_compute_err_result(*err, fallback_method, required_bytes);
        }

        if (cancel_flag.load(std::memory_order_acquire)) {
            return make_cancelled_dispatch(params.test_id, fallback_method);
        }

        VkHandle pipeline = kNullVkHandle;
        if (const auto err = ensure_pipeline(params, pipeline)) {
            return make_compute_err_result(*err, fallback_method, required_bytes);
        }

        if (buffer_capacity_ < buf_size || buf_a_ == kNullVkHandle || buf_b_ == kNullVkHandle ||
            staging_buf_ == kNullVkHandle) {
            std::uint64_t avail_bytes = 0ULL;
            if (!check_live_memory_budget(required_bytes,
                                          compute_device_bytes_ + compute_host_bytes_,
                                          /*can_evict_compute=*/false,
                                          /*can_evict_gfx=*/true,
                                          avail_bytes)) {
                return make_compute_oom_result(
                    kVkErrorOutOfDeviceMemory,
                    "memoryBudget",
                    "Compute workload exceeds Vulkan device heap budget",
                    required_bytes,
                    avail_bytes,
                    fallback_method);
            }
            if (auto err = ensure_buffers(buf_size)) {
                if (is_vulkan_oom_result(err->vk_result) && !gfx_pending_ &&
                    (rt_width_ > 0U || gfx_assets_ready_)) {
                    release_render_targets();
                    release_graphics_assets();
                    err = ensure_buffers(buf_size);
                }
                if (err) {
                    return make_compute_err_result(*err, fallback_method, required_bytes);
                }
            }
        } else {
            ops_->update_compute_descriptor_sets(
                device_, desc_set_ab_, desc_set_ba_, buf_a_, buf_b_, buf_size);
        }

        const bool use_ts = (caps_.timestamps_supported && query_pool_ != kNullVkHandle);
        const std::uint32_t passes = (params.passes == 0U) ? 1U : params.passes;
        const VkHandle final_buf = ((passes % 2U) == 1U) ? buf_b_ : buf_a_;
        const bool batched = ops_->supports_batched_compute_recording();
        std::int32_t rc = kVkSuccess;

        if (batched) {
            const std::int32_t write_rc = ops_->write_mapped_memory(
                device_, staging_mem_, input_bytes.data(), static_cast<std::size_t>(buf_size));
            if (write_rc != kVkSuccess) {
                return make_compute_err_result(
                    *make_err(write_rc, "vkMapMemory", "Failed to write compute staging buffer"),
                    fallback_method,
                    required_bytes);
            }
            if (cancel_flag.load(std::memory_order_acquire)) {
                return make_cancelled_dispatch(params.test_id, fallback_method);
            }
            rc = ops_->record_compute_transfer_pipeline(
                cmd_buf_,
                query_pool_,
                use_ts,
                pipeline,
                pipeline_layout_,
                desc_set_ab_,
                desc_set_ba_,
                staging_buf_,
                buf_a_,
                final_buf,
                buf_size,
                params);
            if (rc != kVkSuccess) {
                return handle_vk_failure(
                    rc, "recordComputeTransferPipeline", "Failed to record batched compute commands", fallback_method);
            }
        } else {
            if (const auto err = upload_input(input_bytes, buf_size)) {
                return make_compute_err_result(*err, fallback_method, required_bytes);
            }

            if (cancel_flag.load(std::memory_order_acquire)) {
                return make_cancelled_dispatch(params.test_id, fallback_method);
            }

            rc = ops_->record_compute_dispatch(
                cmd_buf_, query_pool_, use_ts, pipeline, pipeline_layout_, desc_set_ab_, desc_set_ba_, params);
            if (rc != kVkSuccess) {
                return handle_vk_failure(rc, "recordComputeCommandBuffer", "Failed to record compute commands", fallback_method);
            }
        }

        rc = ops_->reset_fence(device_, fence_);
        if (rc != kVkSuccess) {
            return handle_vk_failure(rc, "vkResetFences", "Failed to reset compute fence", fallback_method);
        }

        const std::uint64_t t_submit = ops_->monotonic_now_ns();
        rc = ops_->queue_submit(queue_, cmd_buf_, fence_);
        if (rc != kVkSuccess) {
            return handle_vk_failure(rc, "vkQueueSubmit", "Compute vkQueueSubmit failed", fallback_method);
        }

        compute_pending_ = true;
        bool was_cancelled = false;
        const std::uint64_t bounded_timeout_ns =
            std::min<std::uint64_t>(params.fence_timeout_ns, 500'000'000ULL);
        const std::int32_t wait_rc =
            wait_fence_handle(fence_, compute_pending_, bounded_timeout_ns, cancel_flag, was_cancelled);
        const std::uint64_t t_fence = ops_->monotonic_now_ns();

        if (wait_rc == kVkTimeout) {
            if (was_cancelled) {
                return make_cancelled_dispatch(params.test_id, fallback_method);
            }
            return GpuDispatchResult{
                false,
                kVkTimeout,
                false,
                true,
                false,
                fallback_method,
                0ULL,
                VulkanErrorRecord{
                    "vulkan",
                    kVkTimeout,
                    format_vk_result(kVkTimeout),
                    "GPU fence wait exceeded bounded timeout",
                    params.test_id,
                },
                false,
                0ULL,
                std::nullopt,
                false,
                total_device_allocated_bytes(),
                total_host_visible_allocated_bytes(),
            };
        }
        if (wait_rc != kVkSuccess) {
            return handle_vk_failure(wait_rc, "vkWaitForFences", "Compute fence wait failed", fallback_method);
        }

        std::uint64_t duration_ns = (t_fence > t_submit) ? (t_fence - t_submit) : 0ULL;
        std::string used_method = "wall_clock_fence";

        if (use_ts) {
            std::uint64_t ts_start = 0ULL;
            std::uint64_t ts_end = 0ULL;
            const std::int32_t qrc =
                ops_->get_timestamp_query_results(device_, query_pool_, ts_start, ts_end);
            if (qrc == kVkErrorDeviceLost) {
                return handle_vk_failure(qrc, "vkGetQueryPoolResults", "Device lost reading compute timestamps", "vk_timestamp");
            }
            if (qrc == kVkSuccess) {
                const auto ts_ns = compute_vulkan_timestamp_delta_ns(
                    ts_start, ts_end, caps_.timestamp_valid_bits, caps_.timestamp_period_ns);
                if (ts_ns.has_value()) {
                    duration_ns = *ts_ns;
                    used_method = "vk_timestamp";
                }
            }
        }

        if (batched) {
            output_bytes.resize(static_cast<std::size_t>(buf_size));
            const std::int32_t read_rc = ops_->read_mapped_memory(
                device_, staging_mem_, output_bytes.data(), static_cast<std::size_t>(buf_size));
            if (read_rc != kVkSuccess) {
                output_bytes.clear();
                return make_compute_err_result(
                    *make_err(read_rc, "vkMapMemory", "Failed to read compute staging buffer"),
                    used_method,
                    required_bytes);
            }
        } else {
            if (const auto err = download_output(final_buf, output_bytes, buf_size)) {
                return make_compute_err_result(*err, used_method, required_bytes);
            }
        }

        return GpuDispatchResult{
            true,
            kVkSuccess,
            false,
            false,
            false,
            used_method,
            duration_ns,
            std::nullopt,
            false,
            0ULL,
            std::nullopt,
            false,
            total_device_allocated_bytes(),
            total_host_visible_allocated_bytes(),
        };
    }

private:
    std::optional<VulkanErrorRecord> ensure_initialized() {
        if (initialized_) {
            return std::nullopt;
        }
        if (!caps_.selected_compute_queue_family.has_value() &&
            !caps_.selected_graphics_queue_family.has_value()) {
            return make_err(
                kVkErrorInitializationFailed,
                "queueFamily",
                "No compute or graphics queue family available");
        }

        std::uint32_t inst_ver = 0U;
        std::int32_t rc = ops_->create_instance(inst_ver, instance_);
        if (rc != kVkSuccess) {
            cleanup();
            return make_err(rc, "vkCreateInstance", "Failed to create offscreen VkInstance");
        }

        rc = ops_->enumerate_first_physical_device(instance_, phys_device_);
        if (rc != kVkSuccess || phys_device_ == kNullVkHandle) {
            cleanup();
            return make_err(
                (rc != kVkSuccess) ? rc : kVkErrorInitializationFailed,
                "vkEnumeratePhysicalDevices",
                "No physical devices available");
        }

        std::vector<std::uint32_t> q_families;
        if (caps_.selected_compute_queue_family.has_value()) {
            q_families.push_back(*caps_.selected_compute_queue_family);
        }
        if (caps_.selected_graphics_queue_family.has_value()) {
            const std::uint32_t gqf = *caps_.selected_graphics_queue_family;
            if (std::find(q_families.begin(), q_families.end(), gqf) == q_families.end()) {
                q_families.push_back(gqf);
            }
        }

        const bool enable_fp16 =
            caps_.features.shader_float16 && caps_.features.storage_buffer_16bit_access;
        rc = ops_->create_device(
            phys_device_, q_families, enable_fp16, caps_.device_api_version, device_);
        if (rc != kVkSuccess) {
            cleanup();
            return make_err(rc, "vkCreateDevice", "Failed to create Vulkan logical device");
        }

        if (caps_.selected_graphics_queue_family.has_value()) {
            ops_->get_device_queue(device_, *caps_.selected_graphics_queue_family, gfx_queue_);
        }

        if (caps_.selected_compute_queue_family.has_value()) {
            ops_->get_device_queue(device_, *caps_.selected_compute_queue_family, queue_);

            rc = ops_->create_command_pool(device_, *caps_.selected_compute_queue_family, cmd_pool_);
            if (rc != kVkSuccess) {
                cleanup();
                return make_err(rc, "vkCreateCommandPool", "Failed to create command pool");
            }

            rc = ops_->allocate_command_buffer(device_, cmd_pool_, cmd_buf_);
            if (rc != kVkSuccess) {
                cleanup();
                return make_err(rc, "vkAllocateCommandBuffers", "Failed to allocate command buffer");
            }

            rc = ops_->create_fence(device_, fence_);
            if (rc != kVkSuccess) {
                cleanup();
                return make_err(rc, "vkCreateFence", "Failed to create fence");
            }

            if (caps_.timestamps_supported) {
                rc = ops_->create_timestamp_query_pool(device_, 2U, query_pool_);
                if (rc != kVkSuccess) {
                    query_pool_ = kNullVkHandle;
                    caps_.timestamps_supported = false;
                    caps_.recommended_timing_method = "wall_clock_fence";
                }
            }

            rc = ops_->create_compute_descriptor_set_layout(device_, desc_layout_);
            if (rc != kVkSuccess) {
                cleanup();
                return make_err(rc, "vkCreateDescriptorSetLayout", "Failed to create descriptor set layout");
            }

            rc = ops_->create_compute_pipeline_layout(
                device_, desc_layout_, sizeof(PushConstants), pipeline_layout_);
            if (rc != kVkSuccess) {
                cleanup();
                return make_err(rc, "vkCreatePipelineLayout", "Failed to create pipeline layout");
            }

            rc = ops_->create_compute_descriptor_pool_and_sets(
                device_, desc_layout_, desc_pool_, desc_set_ab_, desc_set_ba_);
            if (rc != kVkSuccess) {
                cleanup();
                return make_err(rc, "vkAllocateDescriptorSets", "Failed to allocate compute descriptor sets");
            }
        }

        initialized_ = true;
        return std::nullopt;
    }

    std::optional<VulkanErrorRecord> ensure_pipeline(const GpuDispatchParams& params,
                                                     VkHandle& out_pipeline) {
        VkHandle* mod_ptr = nullptr;
        VkHandle* pipe_ptr = nullptr;
        switch (params.kernel) {
            case GpuKernelKind::Fp32Fma:
                mod_ptr = &mod_fp32_;
                pipe_ptr = &pipe_fp32_;
                break;
            case GpuKernelKind::Fp16Fma:
                mod_ptr = &mod_fp16_;
                pipe_ptr = &pipe_fp16_;
                break;
            case GpuKernelKind::BufferBandwidth:
                mod_ptr = &mod_bw_;
                pipe_ptr = &pipe_bw_;
                break;
        }
        if (*pipe_ptr != kNullVkHandle) {
            out_pipeline = *pipe_ptr;
            return std::nullopt;
        }
        if (*mod_ptr == kNullVkHandle) {
            if (params.spirv_words == nullptr || params.spirv_word_count == 0U) {
                return make_err(kVkErrorInitializationFailed, "shaderModule", "Missing SPIR-V binary");
            }
            const std::int32_t rc = ops_->create_shader_module(
                device_, params.spirv_words, params.spirv_word_count, *mod_ptr);
            if (rc != kVkSuccess) {
                *mod_ptr = kNullVkHandle;
                return make_err(rc, "vkCreateShaderModule", "Failed to create SPIR-V shader module");
            }
        }

        const std::int32_t rc =
            ops_->create_compute_pipeline(device_, pipeline_layout_, *mod_ptr, *pipe_ptr);
        if (rc != kVkSuccess) {
            *pipe_ptr = kNullVkHandle;
            return make_err(rc, "vkCreateComputePipelines", "Failed to create compute pipeline");
        }
        out_pipeline = *pipe_ptr;
        return std::nullopt;
    }

