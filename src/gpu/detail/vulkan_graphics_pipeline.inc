    GpuGraphicsResult execute_graphics(const GpuGraphicsParams& params,
                                       std::vector<std::uint8_t>& out_rgba_bytes,
                                       const std::atomic<bool>& cancel_flag) override {
        out_rgba_bytes.clear();
        const bool is_draw_sub = (params.kind == GpuGraphicsWorkloadKind::DrawSubmission);
        const std::string default_method =
            is_draw_sub ? "cpu_submission"
                        : (caps_.graphics_timestamps_supported ? "vk_timestamp" : "wall_clock_fence");

        auto make_gfx_err = [&](std::int32_t rc,
                                const char* ctx,
                                const std::string& reason,
                                bool unsupported = false,
                                bool oom = false,
                                bool cancelled = false) {
            if (rc == kVkErrorDeviceLost) {
                device_lost_.store(true, std::memory_order_release);
            }
            GpuGraphicsResult r{};
            r.ok = false;
            r.vk_result = rc;
            r.device_lost = (rc == kVkErrorDeviceLost);
            r.timed_out = (!cancelled && rc == kVkTimeout);
            r.cancelled = cancelled;
            r.unsupported = unsupported;
            r.insufficient_memory = oom || is_vulkan_oom_result(rc);
            r.required_bytes = params.required_bytes;
            r.timing_method = default_method;
            r.color_format = "R8G8B8A8_UNORM";
            r.depth_format = is_draw_sub ? "NONE" : depth_format_name(depth_format_);
            r.sample_count_msaa = 1U;
            r.device_allocated_bytes = total_device_allocated_bytes();
            r.host_visible_allocated_bytes = total_host_visible_allocated_bytes();
            r.error = VulkanErrorRecord{
                "vulkan",
                rc,
                format_vk_result(rc),
                reason,
                ctx != nullptr ? ctx : "",
            };
            return r;
        };

        if (!caps_.available) {
            GpuGraphicsResult r{};
            r.ok = false;
            r.vk_result = (caps_.init_result != 0) ? caps_.init_result : kVkErrorInitializationFailed;
            r.unsupported = true;
            r.timing_method = is_draw_sub ? "cpu_submission" : "wall_clock_fence";
            r.depth_format = is_draw_sub ? "NONE" : depth_format_name(depth_format_);
            r.error = init_error_;
            return r;
        }

        if (device_lost_.load(std::memory_order_acquire)) {
            return make_gfx_err(kVkErrorDeviceLost, "vkDevice", "Previous Vulkan device loss");
        }

        if (const std::int32_t pending = poll_pending_submissions(); pending != kVkSuccess) {
            return make_gfx_err(
                pending, "vkGetFenceStatus", "Previous Vulkan submission is still pending or failed");
        }

        if (!caps_.selected_graphics_queue_family.has_value()) {
            return make_gfx_err(
                kVkErrorInitializationFailed,
                "queueFamily",
                "No Vulkan graphics queue family available",
                true);
        }

        if (params.width == 0U || params.height == 0U) {
            return make_gfx_err(kVkErrorInitializationFailed, "renderTarget", "Zero render target dimensions");
        }

        if (!initialized_) {
            std::uint64_t avail_bytes = 0ULL;
            if (!check_vulkan_device_memory_budget(caps_, params.required_bytes, avail_bytes)) {
                auto r = make_gfx_err(
                    kVkErrorOutOfDeviceMemory,
                    "memoryBudget",
                    "Fixed offscreen render target exceeds Vulkan device heap budget",
                    false,
                    true);
                r.available_bytes = avail_bytes;
                return r;
            }
        }

        if (const auto err = ensure_initialized()) {
            return make_gfx_err(err->vk_result, err->context.c_str(), err->reason);
        }

        if (const auto err = ensure_graphics_initialized()) {
            release_graphics_init();
            return make_gfx_err(err->vk_result, err->context.c_str(), err->reason);
        }

        if (cancel_flag.load(std::memory_order_acquire)) {
            return make_gfx_err(
                kVkTimeout, "cancel", "Cancelled before graphics target setup", false, false, true);
        }

        if (rt_width_ != params.width || rt_height_ != params.height || gfx_fb_ == kNullVkHandle) {
            std::uint64_t avail_bytes = 0ULL;
            if (!check_live_memory_budget(params.required_bytes,
                                          gfx_rt_device_bytes_ + gfx_rt_host_bytes_,
                                          /*can_evict_compute=*/true,
                                          /*can_evict_gfx=*/false,
                                          avail_bytes)) {
                auto r = make_gfx_err(
                    kVkErrorOutOfDeviceMemory,
                    "memoryBudget",
                    "Fixed offscreen render target exceeds Vulkan device heap budget",
                    false,
                    true);
                r.available_bytes = avail_bytes;
                return r;
            }
            if (auto err = ensure_render_targets(params.width, params.height)) {
                if (is_vulkan_oom_result(err->vk_result) && !compute_pending_ &&
                    buffer_capacity_ > 0ULL) {
                    release_buffers();
                    err = ensure_render_targets(params.width, params.height);
                }
                if (err) {
                    auto r = make_gfx_err(
                        err->vk_result,
                        err->context.c_str(),
                        err->reason,
                        false,
                        is_vulkan_oom_result(err->vk_result));
                    if (r.insufficient_memory) {
                        r.available_bytes = reported_device_local_available();
                    }
                    return r;
                }
            }
        }

        if (auto err = ensure_graphics_assets()) {
            if (is_vulkan_oom_result(err->vk_result) && !compute_pending_ &&
                buffer_capacity_ > 0ULL) {
                release_buffers();
                err = ensure_graphics_assets();
            }
            if (err) {
                auto r = make_gfx_err(
                    err->vk_result,
                    err->context.c_str(),
                    err->reason,
                    false,
                    is_vulkan_oom_result(err->vk_result));
                if (r.insufficient_memory) {
                    r.available_bytes = reported_device_local_available();
                }
                return r;
            }
        }

        VkHandle pipeline = kNullVkHandle;
        if (const auto err = ensure_graphics_pipeline(params, pipeline)) {
            return make_gfx_err(err->vk_result, err->context.c_str(), err->reason);
        }

        if (cancel_flag.load(std::memory_order_acquire)) {
            return make_gfx_err(
                kVkTimeout, "cancel", "Cancelled before graphics frame submission", false, false, true);
        }

        const std::uint32_t frames = (params.frames_per_slice == 0U) ? 1U : params.frames_per_slice;
        const bool use_ts =
            !is_draw_sub && caps_.graphics_timestamps_supported && gfx_query_pool_ != kNullVkHandle;

        GpuGraphicsResult result{};
        result.color_format = "R8G8B8A8_UNORM";
        result.depth_format = is_draw_sub ? "NONE" : depth_format_name(depth_format_);
        result.sample_count_msaa = 1U;
        result.timing_method = is_draw_sub ? "cpu_submission" : (use_ts ? "vk_timestamp" : "wall_clock_fence");
        result.frame_gpu_ns.reserve(frames);
        result.frame_cpu_submit_ns.reserve(frames);
        result.frame_cpu_record_ns.reserve(frames);
        result.frame_cpu_queue_submit_ns.reserve(frames);

        std::vector<std::uint64_t> wall_frame_ns;
        wall_frame_ns.reserve(frames);
        const std::uint64_t per_submit_timeout_ns =
            std::min<std::uint64_t>(params.fence_timeout_ns, 500'000'000ULL);

        VkHandle vbo = kNullVkHandle;
        VkHandle ibo = kNullVkHandle;
        std::uint32_t index_count = 0U;
        switch (params.kind) {
            case GpuGraphicsWorkloadKind::GeometryThroughput:
                vbo = grid_vbo_;
                ibo = grid_ibo_;
                index_count = grid_index_count_;
                break;
            case GpuGraphicsWorkloadKind::FillRate:
            case GpuGraphicsWorkloadKind::TextureSampling:
                vbo = quad_vbo_;
                ibo = quad_ibo_;
                index_count = quad_index_count_;
                break;
            case GpuGraphicsWorkloadKind::TechnicalPbr:
                vbo = sphere_vbo_;
                ibo = sphere_ibo_;
                index_count = sphere_index_count_;
                break;
            case GpuGraphicsWorkloadKind::DrawSubmission:
                break;
        }

        const bool pipelined =
            use_ts && frames > 1U && ensure_frame_resources(frames, use_ts) == std::nullopt;

        std::vector<std::uint64_t> submit_t_submit(frames, 0ULL);
        std::vector<std::uint64_t> submit_cpu_record(frames, 0ULL);
        std::vector<std::uint64_t> submit_cpu_queue(frames, 0ULL);
        std::vector<std::uint64_t> submit_cpu_total(frames, 0ULL);
        std::uint32_t submitted = 0U;
        bool submit_cancelled = false;
        std::optional<GpuGraphicsResult> submit_error{};

        for (std::uint32_t frame_idx = 0U; frame_idx < frames; ++frame_idx) {
            if (cancel_flag.load(std::memory_order_acquire)) {
                submit_cancelled = true;
                break;
            }

            VkHandle frame_cmd = gfx_cmd_buf_;
            VkHandle frame_fence = gfx_fence_;
            VkHandle frame_qp = gfx_query_pool_;
            if (pipelined) {
                frame_cmd = frame_cmds_[frame_idx];
                frame_fence = frame_fences_[frame_idx];
                if (use_ts && frame_query_pools_.size() > frame_idx) {
                    frame_qp = frame_query_pools_[frame_idx];
                }
            }

            const std::uint64_t t_cpu0 = ops_->monotonic_now_ns();
            std::int32_t rc = ops_->record_graphics_frame(
                frame_cmd,
                frame_qp,
                use_ts,
                gfx_render_pass_,
                gfx_fb_,
                pipeline,
                gfx_pipe_layout_plain_,
                gfx_pipe_layout_tex_,
                gfx_tex_desc_set_,
                vbo,
                ibo,
                index_count,
                params,
                frame_idx);
            if (rc != kVkSuccess) {
                submit_error = make_gfx_err(rc, "recordGraphicsFrame", "Failed to record graphics frame commands");
                break;
            }

            rc = ops_->reset_fence(device_, frame_fence);
            if (rc != kVkSuccess) {
                submit_error = make_gfx_err(rc, "vkResetFences", "Failed to reset graphics fence");
                break;
            }

            const std::uint64_t t_submit = ops_->monotonic_now_ns();
            rc = ops_->queue_submit(gfx_queue_, frame_cmd, frame_fence);
            const std::uint64_t t_cpu1 = ops_->monotonic_now_ns();
            if (rc != kVkSuccess) {
                submit_error = make_gfx_err(rc, "vkQueueSubmit", "Graphics vkQueueSubmit failed");
                break;
            }
            gfx_pending_ = true;
            gfx_pending_fence_ = frame_fence;
            submit_t_submit[frame_idx] = t_submit;
            submit_cpu_record[frame_idx] = (t_submit > t_cpu0) ? (t_submit - t_cpu0) : 0ULL;
            submit_cpu_queue[frame_idx] = (t_cpu1 > t_submit) ? (t_cpu1 - t_submit) : 0ULL;
            submit_cpu_total[frame_idx] = (t_cpu1 > t_cpu0) ? (t_cpu1 - t_cpu0) : 0ULL;
            ++submitted;

            if (!pipelined) {
                break;
            }
        }

        if (!pipelined && submitted == 0U && !submit_error.has_value() && !submit_cancelled) {
            submit_error = make_gfx_err(
                kVkTimeout, "cancel", "Cancelled during graphics slice", false, false, true);
            submit_cancelled = true;
        }

        const std::uint32_t drain_count =
            pipelined ? submitted : ((submitted == 0U && submit_cancelled) ? 0U : frames);
        std::uint32_t frame_idx = 0U;
        while (frame_idx < drain_count) {
            VkHandle frame_fence = gfx_fence_;
            VkHandle frame_qp = gfx_query_pool_;
            if (pipelined) {
                if (frame_idx >= submitted) {
                    break;
                }
                frame_fence = frame_fences_[frame_idx];
                if (use_ts && frame_query_pools_.size() > frame_idx) {
                    frame_qp = frame_query_pools_[frame_idx];
                }
            }

            if (!pipelined && frame_idx > 0U) {
                if (cancel_flag.load(std::memory_order_acquire)) {
                    return make_gfx_err(
                        kVkTimeout, "cancel", "Cancelled during graphics slice", false, false, true);
                }
                const std::uint64_t t_cpu0 = ops_->monotonic_now_ns();
                std::int32_t rc = ops_->record_graphics_frame(
                    gfx_cmd_buf_,
                    gfx_query_pool_,
                    use_ts,
                    gfx_render_pass_,
                    gfx_fb_,
                    pipeline,
                    gfx_pipe_layout_plain_,
                    gfx_pipe_layout_tex_,
                    gfx_tex_desc_set_,
                    vbo,
                    ibo,
                    index_count,
                    params,
                    frame_idx);
                if (rc != kVkSuccess) {
                    return make_gfx_err(rc, "recordGraphicsFrame", "Failed to record graphics frame commands");
                }
                rc = ops_->reset_fence(device_, gfx_fence_);
                if (rc != kVkSuccess) {
                    return make_gfx_err(rc, "vkResetFences", "Failed to reset graphics fence");
                }
                const std::uint64_t t_submit = ops_->monotonic_now_ns();
                rc = ops_->queue_submit(gfx_queue_, gfx_cmd_buf_, gfx_fence_);
                const std::uint64_t t_cpu1 = ops_->monotonic_now_ns();
                if (rc != kVkSuccess) {
                    return make_gfx_err(rc, "vkQueueSubmit", "Graphics vkQueueSubmit failed");
                }
                gfx_pending_ = true;
                gfx_pending_fence_ = gfx_fence_;
                submit_t_submit[frame_idx] = t_submit;
                submit_cpu_record[frame_idx] = (t_submit > t_cpu0) ? (t_submit - t_cpu0) : 0ULL;
                submit_cpu_queue[frame_idx] = (t_cpu1 > t_submit) ? (t_cpu1 - t_submit) : 0ULL;
                submit_cpu_total[frame_idx] = (t_cpu1 > t_cpu0) ? (t_cpu1 - t_cpu0) : 0ULL;
            }

            bool was_cancelled = false;
            bool frame_pending_dummy = true;
            bool& wait_pending_flag = pipelined ? frame_pending_dummy : gfx_pending_;
            const std::int32_t wait_rc = wait_fence_handle(
                frame_fence, wait_pending_flag, per_submit_timeout_ns, cancel_flag, was_cancelled);
            const std::uint64_t t_fence = ops_->monotonic_now_ns();
            if (wait_rc == kVkTimeout) {
                if (was_cancelled) {
                    return make_gfx_err(
                        kVkTimeout,
                        "cancel",
                        "Graphics slice cancelled during fence wait",
                        false,
                        false,
                        true);
                }
                return make_gfx_err(kVkTimeout, "vkWaitForFences", "Graphics fence wait timed out");
            }
            if (wait_rc != kVkSuccess) {
                return make_gfx_err(wait_rc, "vkWaitForFences", "Graphics fence wait failed");
            }
            if (!pipelined || frame_idx + 1U >= submitted) {
                gfx_pending_fence_ = kNullVkHandle;
            }

            const std::uint64_t t_submit = submit_t_submit[frame_idx];
            std::uint64_t gpu_ns = (t_fence > t_submit) ? (t_fence - t_submit) : 0ULL;
            wall_frame_ns.push_back(gpu_ns);
            std::string frame_method = "wall_clock_fence";
            if (use_ts) {
                std::uint64_t ts_start = 0ULL;
                std::uint64_t ts_end = 0ULL;
                const std::int32_t qrc =
                    ops_->get_timestamp_query_results(device_, frame_qp, ts_start, ts_end);
                if (qrc == kVkErrorDeviceLost) {
                    return make_gfx_err(
                        qrc, "vkGetQueryPoolResults", "Device lost reading graphics timestamps");
                }
                if (qrc == kVkSuccess) {
                    const auto ts_ns = compute_vulkan_timestamp_delta_ns(
                        ts_start, ts_end, caps_.graphics_timestamp_valid_bits, caps_.timestamp_period_ns);
                    if (ts_ns.has_value()) {
                        gpu_ns = *ts_ns;
                        frame_method = "vk_timestamp";
                    }
                }
            }

            if (!is_draw_sub) {
                result.timing_method = merge_gpu_timing_methods(result.timing_method, frame_method);
            }
            result.frame_gpu_ns.push_back(gpu_ns);
            result.frame_cpu_submit_ns.push_back(submit_cpu_total[frame_idx]);
            result.frame_cpu_record_ns.push_back(submit_cpu_record[frame_idx]);
            result.frame_cpu_queue_submit_ns.push_back(submit_cpu_queue[frame_idx]);
            result.total_cpu_submit_ns += submit_cpu_total[frame_idx];
            result.total_cpu_record_ns += submit_cpu_record[frame_idx];
            result.total_cpu_queue_submit_ns += submit_cpu_queue[frame_idx];
            ++frame_idx;

            if (!pipelined && frame_idx >= frames) {
                break;
            }
        }

        if (pipelined && frame_idx >= submitted) {
            gfx_pending_ = false;
            gfx_pending_fence_ = kNullVkHandle;
        }

        if (submit_error.has_value()) {
            return *submit_error;
        }
        if (submit_cancelled) {
            return make_gfx_err(
                kVkTimeout, "cancel", "Cancelled during graphics slice", false, false, true);
        }

        if (!is_draw_sub && result.timing_method == "wall_clock_fence") {
            result.frame_gpu_ns = std::move(wall_frame_ns);
        }
        for (const auto duration : result.frame_gpu_ns) {
            result.total_gpu_ns += duration;
        }

        if (const auto err = download_color_image(params.width, params.height, out_rgba_bytes)) {
            return make_gfx_err(err->vk_result, err->context.c_str(), err->reason);
        }

        result.ok = true;
        result.vk_result = kVkSuccess;
        result.device_allocated_bytes = total_device_allocated_bytes();
        result.host_visible_allocated_bytes = total_host_visible_allocated_bytes();
        return result;
    }

private:
    std::optional<VulkanErrorRecord> ensure_frame_resources(std::uint32_t frames, bool use_ts) {
        while (frame_cmds_.size() < frames) {
            VkHandle cmd = kNullVkHandle;
            if (ops_->allocate_command_buffer(device_, gfx_cmd_pool_, cmd) != kVkSuccess) {
                return make_err(
                    kVkErrorInitializationFailed, "vkAllocateCommandBuffers", "Failed to allocate per-frame command buffer");
            }
            frame_cmds_.push_back(cmd);
        }
        while (frame_fences_.size() < frames) {
            VkHandle fence = kNullVkHandle;
            if (ops_->create_fence(device_, fence) != kVkSuccess) {
                return make_err(kVkErrorInitializationFailed, "vkCreateFence", "Failed to create per-frame fence");
            }
            frame_fences_.push_back(fence);
        }
        if (use_ts) {
            while (frame_query_pools_.size() < frames) {
                VkHandle qp = kNullVkHandle;
                if (ops_->create_timestamp_query_pool(device_, 2U, qp) != kVkSuccess) {
                    return make_err(
                        kVkErrorInitializationFailed, "vkCreateQueryPool", "Failed to create per-frame query pool");
                }
                frame_query_pools_.push_back(qp);
            }
        }
        return std::nullopt;
    }

    void release_frame_resources() {
        for (const VkHandle qp : frame_query_pools_) {
            if (qp != kNullVkHandle) {
                ops_->destroy_query_pool(device_, qp);
            }
        }
        frame_query_pools_.clear();
        for (const VkHandle fence : frame_fences_) {
            if (fence != kNullVkHandle) {
                ops_->destroy_fence(device_, fence);
            }
        }
        frame_fences_.clear();
        frame_cmds_.clear();
        gfx_pending_fence_ = kNullVkHandle;
    }

    std::optional<VulkanErrorRecord> ensure_graphics_initialized() {
        if (gfx_initialized_) {
            return std::nullopt;
        }
        if (!caps_.selected_graphics_queue_family.has_value()) {
            return make_err(kVkErrorInitializationFailed, "queueFamily", "No graphics queue family");
        }

        depth_format_ = ops_->select_depth_format(phys_device_);

        std::int32_t rc =
            ops_->create_command_pool(device_, *caps_.selected_graphics_queue_family, gfx_cmd_pool_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkCreateCommandPool", "Failed to create graphics command pool");
        }

        rc = ops_->allocate_command_buffer(device_, gfx_cmd_pool_, gfx_cmd_buf_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkAllocateCommandBuffers", "Failed to allocate graphics command buffer");
        }

        rc = ops_->create_fence(device_, gfx_fence_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkCreateFence", "Failed to create graphics fence");
        }

        if (caps_.graphics_timestamps_supported) {
            rc = ops_->create_timestamp_query_pool(device_, 2U, gfx_query_pool_);
            if (rc != kVkSuccess) {
                gfx_query_pool_ = kNullVkHandle;
                caps_.graphics_timestamps_supported = false;
                caps_.graphics_recommended_timing_method = "wall_clock_fence";
            }
        }

        rc = ops_->create_texture_descriptor_set_layout(device_, gfx_tex_desc_layout_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkCreateDescriptorSetLayout", "Failed to create texture descriptor layout");
        }

        rc = ops_->create_graphics_pipeline_layout(
            device_, kNullVkHandle, sizeof(PushConstants), gfx_pipe_layout_plain_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkCreatePipelineLayout", "Failed to create plain graphics pipeline layout");
        }

        rc = ops_->create_graphics_pipeline_layout(
            device_, gfx_tex_desc_layout_, sizeof(PushConstants), gfx_pipe_layout_tex_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkCreatePipelineLayout", "Failed to create textured pipeline layout");
        }

        rc = ops_->create_texture_descriptor_pool_and_set(
            device_, gfx_tex_desc_layout_, gfx_tex_desc_pool_, gfx_tex_desc_set_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkAllocateDescriptorSets", "Failed to allocate texture descriptor set");
        }

        rc = ops_->create_render_pass(device_, depth_format_, gfx_render_pass_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkCreateRenderPass", "Failed to create offscreen render pass");
        }

        gfx_initialized_ = true;
        return std::nullopt;
    }

    void release_render_targets() {
        if (gfx_pending_) {
            release_gfx_targets_when_idle_ = true;
            return;
        }
        release_gfx_targets_when_idle_ = false;
        if (device_ == kNullVkHandle) {
            return;
        }
        if (!device_lost_.load(std::memory_order_acquire) && gfx_queue_ != kNullVkHandle) {
            const std::int32_t idle_rc = ops_->queue_wait_idle(gfx_queue_);
            if (idle_rc == kVkErrorDeviceLost) {
                device_lost_.store(true, std::memory_order_release);
            }
        }
        if (gfx_fb_ != kNullVkHandle) { ops_->destroy_framebuffer(device_, gfx_fb_); gfx_fb_ = kNullVkHandle; }
        if (color_view_ != kNullVkHandle) { ops_->destroy_image_view(device_, color_view_); color_view_ = kNullVkHandle; }
        if (color_image_ != kNullVkHandle) { ops_->destroy_image(device_, color_image_); color_image_ = kNullVkHandle; }
        if (color_mem_ != kNullVkHandle) { ops_->free_memory(device_, color_mem_); color_mem_ = kNullVkHandle; }
        if (depth_view_ != kNullVkHandle) { ops_->destroy_image_view(device_, depth_view_); depth_view_ = kNullVkHandle; }
        if (depth_image_ != kNullVkHandle) { ops_->destroy_image(device_, depth_image_); depth_image_ = kNullVkHandle; }
        if (depth_mem_ != kNullVkHandle) { ops_->free_memory(device_, depth_mem_); depth_mem_ = kNullVkHandle; }
        if (gfx_staging_buf_ != kNullVkHandle) { ops_->destroy_buffer(device_, gfx_staging_buf_); gfx_staging_buf_ = kNullVkHandle; }
        if (gfx_staging_mem_ != kNullVkHandle) { ops_->free_memory(device_, gfx_staging_mem_); gfx_staging_mem_ = kNullVkHandle; }
        rt_width_ = 0U;
        rt_height_ = 0U;
        gfx_rt_device_bytes_ = 0ULL;
        gfx_rt_host_bytes_ = 0ULL;
    }

    std::optional<VulkanErrorRecord> ensure_render_targets(std::uint32_t width, std::uint32_t height) {
        if (rt_width_ == width && rt_height_ == height && gfx_fb_ != kNullVkHandle) {
            return std::nullopt;
        }
        release_render_targets();

        std::uint64_t color_alloc = 0ULL;
        std::uint64_t depth_alloc = 0ULL;
        std::uint64_t stg_alloc = 0ULL;
        std::string failed_op;

        std::int32_t rc = ops_->create_allocated_image_2d(
            device_,
            phys_device_,
            width,
            height,
            VulkanImageKind::ColorTarget,
            depth_format_,
            color_image_,
            color_mem_,
            color_view_,
            color_alloc,
            failed_op);
        if (rc != kVkSuccess) {
            release_render_targets();
            return make_err(rc, failed_op.c_str(), "Failed to create offscreen color target");
        }

        rc = ops_->create_allocated_image_2d(
            device_,
            phys_device_,
            width,
            height,
            VulkanImageKind::DepthTarget,
            depth_format_,
            depth_image_,
            depth_mem_,
            depth_view_,
            depth_alloc,
            failed_op);
        if (rc != kVkSuccess) {
            release_render_targets();
            return make_err(rc, failed_op.c_str(), "Failed to create offscreen depth target");
        }

        const std::uint64_t readback_bytes =
            static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) * 4ULL;
        rc = ops_->create_allocated_buffer(
            device_,
            phys_device_,
            readback_bytes,
            VulkanBufferKind::ReadbackStaging,
            gfx_staging_buf_,
            gfx_staging_mem_,
            stg_alloc,
            failed_op);
        if (rc != kVkSuccess) {
            release_render_targets();
            return make_err(rc, failed_op.c_str(), "Failed to allocate readback staging buffer");
        }

        rc = ops_->create_framebuffer(
            device_, gfx_render_pass_, color_view_, depth_view_, width, height, gfx_fb_);
        if (rc != kVkSuccess) {
            release_render_targets();
            return make_err(rc, "vkCreateFramebuffer", "Failed to create offscreen framebuffer");
        }

        rt_width_ = width;
        rt_height_ = height;
        gfx_rt_device_bytes_ = color_alloc + depth_alloc;
        gfx_rt_host_bytes_ = stg_alloc;
        return std::nullopt;
    }


    void release_graphics_assets() {
        discard_upload_batch();
        if (gfx_pending_) {
            release_gfx_assets_when_idle_ = true;
            return;
        }
        release_gfx_assets_when_idle_ = false;
        if (device_ == kNullVkHandle) {
            return;
        }
        auto destroy_bm = [&](VkHandle& b, VkHandle& m) {
            if (b != kNullVkHandle) { ops_->destroy_buffer(device_, b); b = kNullVkHandle; }
            if (m != kNullVkHandle) { ops_->free_memory(device_, m); m = kNullVkHandle; }
        };
        destroy_bm(grid_vbo_, grid_vbo_mem_);
        destroy_bm(grid_ibo_, grid_ibo_mem_);
        destroy_bm(quad_vbo_, quad_vbo_mem_);
        destroy_bm(quad_ibo_, quad_ibo_mem_);
        destroy_bm(sphere_vbo_, sphere_vbo_mem_);
        destroy_bm(sphere_ibo_, sphere_ibo_mem_);
        grid_index_count_ = 0U;
        quad_index_count_ = 0U;
        sphere_index_count_ = 0U;
        if (tex_sampler_ != kNullVkHandle) { ops_->destroy_sampler(device_, tex_sampler_); tex_sampler_ = kNullVkHandle; }
        if (tex_view_ != kNullVkHandle) { ops_->destroy_image_view(device_, tex_view_); tex_view_ = kNullVkHandle; }
        if (tex_image_ != kNullVkHandle) { ops_->destroy_image(device_, tex_image_); tex_image_ = kNullVkHandle; }
        if (tex_mem_ != kNullVkHandle) { ops_->free_memory(device_, tex_mem_); tex_mem_ = kNullVkHandle; }
        gfx_assets_ready_ = false;
        gfx_assets_device_bytes_ = 0ULL;
    }

    std::optional<VulkanErrorRecord> ensure_graphics_assets() {
        if (gfx_assets_ready_) {
            return std::nullopt;
        }

        upload_batch_open_ = ops_->supports_batched_transfer_recording();
        std::uint64_t total_asset_bytes = 0ULL;

        // 1. 32x32 triangle grid mesh (2048 triangles)
        {
            constexpr std::uint32_t kN = 32U;
            std::vector<GfxVertex> verts;
            std::vector<std::uint32_t> idxs;
            verts.reserve((kN + 1U) * (kN + 1U));
            idxs.reserve(kN * kN * 6U);
            for (std::uint32_t y = 0U; y <= kN; ++y) {
                const float v = static_cast<float>(y) / static_cast<float>(kN);
                const float ny = v * 2.0f - 1.0f;
                for (std::uint32_t x = 0U; x <= kN; ++x) {
                    const float u = static_cast<float>(x) / static_cast<float>(kN);
                    const float nx = u * 2.0f - 1.0f;
                    verts.push_back(GfxVertex{nx, ny, 0.0f, 0.0f, 0.0f, 1.0f, u, v});
                }
            }
            for (std::uint32_t y = 0U; y < kN; ++y) {
                for (std::uint32_t x = 0U; x < kN; ++x) {
                    const std::uint32_t i0 = y * (kN + 1U) + x;
                    const std::uint32_t i1 = i0 + 1U;
                    const std::uint32_t i2 = i0 + (kN + 1U);
                    const std::uint32_t i3 = i2 + 1U;
                    idxs.push_back(i0);
                    idxs.push_back(i1);
                    idxs.push_back(i3);
                    idxs.push_back(i0);
                    idxs.push_back(i3);
                    idxs.push_back(i2);
                }
            }
            grid_index_count_ = static_cast<std::uint32_t>(idxs.size());
            std::uint64_t alloc_v = 0ULL;
            std::uint64_t alloc_i = 0ULL;
            if (auto err = upload_device_buffer(verts.data(),
                                                verts.size() * sizeof(GfxVertex),
                                                VulkanBufferKind::VertexBuffer,
                                                grid_vbo_,
                                                grid_vbo_mem_,
                                                alloc_v)) {
                release_graphics_assets();
                return err;
            }
            total_asset_bytes += alloc_v;
            if (auto err = upload_device_buffer(idxs.data(),
                                                idxs.size() * sizeof(std::uint32_t),
                                                VulkanBufferKind::IndexBuffer,
                                                grid_ibo_,
                                                grid_ibo_mem_,
                                                alloc_i)) {
                release_graphics_assets();
                return err;
            }
            total_asset_bytes += alloc_i;
        }

        // 2. Fullscreen quad
        {
            const GfxVertex verts[4] = {
                {-1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
                { 1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f},
                { 1.0f,  1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f},
                {-1.0f,  1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f},
            };
            const std::uint32_t idxs[6] = {0U, 1U, 2U, 0U, 2U, 3U};
            quad_index_count_ = 6U;
            std::uint64_t alloc_v = 0ULL;
            std::uint64_t alloc_i = 0ULL;
            if (auto err = upload_device_buffer(verts, sizeof(verts), VulkanBufferKind::VertexBuffer,
                                                quad_vbo_, quad_vbo_mem_, alloc_v)) {
                release_graphics_assets();
                return err;
            }
            total_asset_bytes += alloc_v;
            if (auto err = upload_device_buffer(idxs, sizeof(idxs), VulkanBufferKind::IndexBuffer,
                                                quad_ibo_, quad_ibo_mem_, alloc_i)) {
                release_graphics_assets();
                return err;
            }
            total_asset_bytes += alloc_i;
        }

        // 3. Technical UV-sphere mesh (64x32 = 4096 triangles)
        {
            constexpr std::uint32_t kLon = 64U;
            constexpr std::uint32_t kLat = 32U;
            constexpr float kPi = 3.14159265358979f;
            std::vector<GfxVertex> verts;
            std::vector<std::uint32_t> idxs;
            verts.reserve((kLon + 1U) * (kLat + 1U));
            idxs.reserve(kLon * kLat * 6U);
            for (std::uint32_t la = 0U; la <= kLat; ++la) {
                const float v = static_cast<float>(la) / static_cast<float>(kLat);
                const float theta = v * kPi;
                const float st = std::sin(theta);
                const float ct = std::cos(theta);
                for (std::uint32_t lo = 0U; lo <= kLon; ++lo) {
                    const float u = static_cast<float>(lo) / static_cast<float>(kLon);
                    const float phi = u * 2.0f * kPi;
                    const float x = st * std::cos(phi);
                    const float y = st * std::sin(phi);
                    const float z = ct;
                    verts.push_back(GfxVertex{x, y, z, x, y, z, u, v});
                }
            }
            for (std::uint32_t la = 0U; la < kLat; ++la) {
                for (std::uint32_t lo = 0U; lo < kLon; ++lo) {
                    const std::uint32_t i0 = la * (kLon + 1U) + lo;
                    const std::uint32_t i1 = i0 + 1U;
                    const std::uint32_t i2 = i0 + (kLon + 1U);
                    const std::uint32_t i3 = i2 + 1U;
                    idxs.push_back(i0);
                    idxs.push_back(i1);
                    idxs.push_back(i3);
                    idxs.push_back(i0);
                    idxs.push_back(i3);
                    idxs.push_back(i2);
                }
            }
            sphere_index_count_ = static_cast<std::uint32_t>(idxs.size());
            std::uint64_t alloc_v = 0ULL;
            std::uint64_t alloc_i = 0ULL;
            if (auto err = upload_device_buffer(verts.data(),
                                                verts.size() * sizeof(GfxVertex),
                                                VulkanBufferKind::VertexBuffer,
                                                sphere_vbo_,
                                                sphere_vbo_mem_,
                                                alloc_v)) {
                release_graphics_assets();
                return err;
            }
            total_asset_bytes += alloc_v;
            if (auto err = upload_device_buffer(idxs.data(),
                                                idxs.size() * sizeof(std::uint32_t),
                                                VulkanBufferKind::IndexBuffer,
                                                sphere_ibo_,
                                                sphere_ibo_mem_,
                                                alloc_i)) {
                release_graphics_assets();
                return err;
            }
            total_asset_bytes += alloc_i;
        }

        // 4. Deterministic 256x256 RGBA8 calibration texture + linear sampler
        {
            const std::vector<std::uint8_t> tex_bytes =
                kaibench::bench::build_reference_calibration_texture_256();
            std::uint64_t tex_alloc = 0ULL;
            std::string failed_op;
            std::int32_t rc = ops_->create_allocated_image_2d(
                device_,
                phys_device_,
                256U,
                256U,
                VulkanImageKind::SampledTexture,
                depth_format_,
                tex_image_,
                tex_mem_,
                tex_view_,
                tex_alloc,
                failed_op);
            if (rc != kVkSuccess) {
                release_graphics_assets();
                return make_err(rc, failed_op.c_str(), "Failed to create calibration texture image");
            }
            total_asset_bytes += tex_alloc;

            VkHandle stg = kNullVkHandle;
            VkHandle stg_mem = kNullVkHandle;
            std::uint64_t stg_alloc = 0ULL;
            rc = ops_->create_allocated_buffer(
                device_,
                phys_device_,
                tex_bytes.size(),
                VulkanBufferKind::UploadStaging,
                stg,
                stg_mem,
                stg_alloc,
                failed_op);
            if (rc != kVkSuccess) {
                release_graphics_assets();
                return make_err(rc, failed_op.c_str(), "Failed to allocate texture staging buffer");
            }
            rc = ops_->write_mapped_memory(device_, stg_mem, tex_bytes.data(), tex_bytes.size());
            if (rc != kVkSuccess) {
                ops_->destroy_buffer(device_, stg);
                ops_->free_memory(device_, stg_mem);
                release_graphics_assets();
                return make_err(rc, "vkMapMemory", "Failed to write texture staging buffer");
            }

            if (upload_batch_open_) {
                upload_batch_copies_.push_back(
                    VulkanTransferCopy{stg, kNullVkHandle, tex_image_, tex_bytes.size(), 256U, 256U, true});
                upload_batch_staging_.push_back(DeferredStagingBuffer{stg, stg_mem, stg_alloc});
            } else {
                const auto up_err = submit_gfx_oneshot_copy([&](VkHandle cb) {
                    return ops_->record_texture_upload(cb, stg, tex_image_, 256U, 256U);
                });
                release_upload_staging(stg, stg_mem, stg_alloc, /*is_gfx=*/true);
                if (up_err) {
                    release_graphics_assets();
                    return up_err;
                }
            }

            if (upload_batch_open_) {
                if (const auto flush_err = flush_upload_batch()) {
                    release_graphics_assets();
                    return flush_err;
                }
            }

            rc = ops_->create_sampler(device_, tex_sampler_);
            if (rc != kVkSuccess) {
                release_graphics_assets();
                return make_err(rc, "vkCreateSampler", "Failed to create calibration texture sampler");
            }

            ops_->update_texture_descriptor_set(device_, gfx_tex_desc_set_, tex_sampler_, tex_view_);
        }

        gfx_assets_device_bytes_ = total_asset_bytes;
        gfx_assets_ready_ = true;
        return std::nullopt;
    }

    std::optional<VulkanErrorRecord> create_shader_mod(const std::uint32_t* words,
                                                       std::size_t word_count,
                                                       VkHandle& out_mod) {
        if (out_mod != kNullVkHandle) {
            return std::nullopt;
        }
        if (words == nullptr || word_count == 0U) {
            return make_err(kVkErrorInitializationFailed, "shaderModule", "Missing graphics SPIR-V binary");
        }
        const std::int32_t rc = ops_->create_shader_module(device_, words, word_count, out_mod);
        if (rc != kVkSuccess) {
            out_mod = kNullVkHandle;
            return make_err(rc, "vkCreateShaderModule", "Failed to create graphics shader module");
        }
        return std::nullopt;
    }

    std::optional<VulkanErrorRecord> build_graphics_pipeline(VkHandle vert_mod,
                                                             VkHandle frag_mod,
                                                             VkHandle layout,
                                                             GpuGraphicsWorkloadKind kind,
                                                             VkHandle& out_pipe) {
        const std::int32_t rc = ops_->create_graphics_pipeline(
            device_, vert_mod, frag_mod, layout, gfx_render_pass_, kind, out_pipe);
        if (rc != kVkSuccess) {
            out_pipe = kNullVkHandle;
            return make_err(rc, "vkCreateGraphicsPipelines", "Failed to create graphics pipeline");
        }
        return std::nullopt;
    }

    std::optional<VulkanErrorRecord> ensure_graphics_pipeline(const GpuGraphicsParams& params,
                                                              VkHandle& out_pipe) {
        switch (params.kind) {
            case GpuGraphicsWorkloadKind::GeometryThroughput:
                if (pipe_geom_ != kNullVkHandle) { out_pipe = pipe_geom_; return std::nullopt; }
                if (auto e = create_shader_mod(params.vert_spirv_words, params.vert_spirv_word_count, mod_geom_v_)) return e;
                if (auto e = create_shader_mod(params.frag_spirv_words, params.frag_spirv_word_count, mod_geom_f_)) return e;
                if (auto e = build_graphics_pipeline(mod_geom_v_, mod_geom_f_, gfx_pipe_layout_plain_, params.kind, pipe_geom_)) return e;
                out_pipe = pipe_geom_;
                return std::nullopt;
            case GpuGraphicsWorkloadKind::FillRate:
                if (pipe_fill_ != kNullVkHandle) { out_pipe = pipe_fill_; return std::nullopt; }
                if (auto e = create_shader_mod(params.vert_spirv_words, params.vert_spirv_word_count, mod_quad_v_)) return e;
                if (auto e = create_shader_mod(params.frag_spirv_words, params.frag_spirv_word_count, mod_fill_f_)) return e;
                if (auto e = build_graphics_pipeline(mod_quad_v_, mod_fill_f_, gfx_pipe_layout_plain_, params.kind, pipe_fill_)) return e;
                out_pipe = pipe_fill_;
                return std::nullopt;
            case GpuGraphicsWorkloadKind::TextureSampling:
                if (pipe_tex_ != kNullVkHandle) { out_pipe = pipe_tex_; return std::nullopt; }
                if (auto e = create_shader_mod(params.vert_spirv_words, params.vert_spirv_word_count, mod_quad_v_)) return e;
                if (auto e = create_shader_mod(params.frag_spirv_words, params.frag_spirv_word_count, mod_tex_f_)) return e;
                if (auto e = build_graphics_pipeline(mod_quad_v_, mod_tex_f_, gfx_pipe_layout_tex_, params.kind, pipe_tex_)) return e;
                out_pipe = pipe_tex_;
                return std::nullopt;
            case GpuGraphicsWorkloadKind::TechnicalPbr:
                if (pipe_pbr_ != kNullVkHandle) { out_pipe = pipe_pbr_; return std::nullopt; }
                if (auto e = create_shader_mod(params.vert_spirv_words, params.vert_spirv_word_count, mod_pbr_v_)) return e;
                if (auto e = create_shader_mod(params.frag_spirv_words, params.frag_spirv_word_count, mod_pbr_f_)) return e;
                if (auto e = build_graphics_pipeline(mod_pbr_v_, mod_pbr_f_, gfx_pipe_layout_plain_, params.kind, pipe_pbr_)) return e;
                out_pipe = pipe_pbr_;
                return std::nullopt;
            case GpuGraphicsWorkloadKind::DrawSubmission:
                if (pipe_draw_ != kNullVkHandle) { out_pipe = pipe_draw_; return std::nullopt; }
                if (auto e = create_shader_mod(params.vert_spirv_words, params.vert_spirv_word_count, mod_draw_v_)) return e;
                if (auto e = create_shader_mod(params.frag_spirv_words, params.frag_spirv_word_count, mod_draw_f_)) return e;
                if (auto e = build_graphics_pipeline(mod_draw_v_, mod_draw_f_, gfx_pipe_layout_plain_, params.kind, pipe_draw_)) return e;
                out_pipe = pipe_draw_;
                return std::nullopt;
        }
        return make_err(kVkErrorInitializationFailed, "pipeline", "Unknown graphics workload kind");
    }

    std::optional<VulkanErrorRecord> download_color_image(std::uint32_t width,
                                                          std::uint32_t height,
                                                          std::vector<std::uint8_t>& out_rgba) {
        if (auto err = submit_gfx_oneshot_copy([&](VkHandle cb) {
                return ops_->record_color_readback(cb, color_image_, gfx_staging_buf_, width, height);
            })) {
            return err;
        }

        const std::size_t bytes =
            static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U;
        out_rgba.resize(bytes);
        const std::int32_t rc =
            ops_->read_mapped_memory(device_, gfx_staging_mem_, out_rgba.data(), bytes);
        if (rc != kVkSuccess) {
            out_rgba.clear();
            return make_err(rc, "vkMapMemory", "Failed to read offscreen color readback buffer");
        }
        return std::nullopt;
    }

    void release_graphics_init() {
        if (device_ == kNullVkHandle || !ops_) {
            return;
        }
        if (gfx_render_pass_ != kNullVkHandle) { ops_->destroy_render_pass(device_, gfx_render_pass_); gfx_render_pass_ = kNullVkHandle; }
        if (gfx_tex_desc_pool_ != kNullVkHandle) { ops_->destroy_descriptor_pool(device_, gfx_tex_desc_pool_); gfx_tex_desc_pool_ = kNullVkHandle; }
        if (gfx_pipe_layout_tex_ != kNullVkHandle) { ops_->destroy_pipeline_layout(device_, gfx_pipe_layout_tex_); gfx_pipe_layout_tex_ = kNullVkHandle; }
        if (gfx_pipe_layout_plain_ != kNullVkHandle) { ops_->destroy_pipeline_layout(device_, gfx_pipe_layout_plain_); gfx_pipe_layout_plain_ = kNullVkHandle; }
        if (gfx_tex_desc_layout_ != kNullVkHandle) { ops_->destroy_descriptor_set_layout(device_, gfx_tex_desc_layout_); gfx_tex_desc_layout_ = kNullVkHandle; }
        release_frame_resources();
        if (gfx_query_pool_ != kNullVkHandle) { ops_->destroy_query_pool(device_, gfx_query_pool_); gfx_query_pool_ = kNullVkHandle; }
        if (gfx_fence_ != kNullVkHandle) { ops_->destroy_fence(device_, gfx_fence_); gfx_fence_ = kNullVkHandle; }
        if (gfx_cmd_pool_ != kNullVkHandle) { ops_->destroy_command_pool(device_, gfx_cmd_pool_); gfx_cmd_pool_ = kNullVkHandle; }
        gfx_tex_desc_set_ = kNullVkHandle;
        gfx_cmd_buf_ = kNullVkHandle;
        gfx_initialized_ = false;
    }

    void cleanup() {
        if (!ops_) {
            return;
        }
        if (device_ != kNullVkHandle) {
            if (!device_lost_.load(std::memory_order_acquire)) {
                const std::int32_t idle_rc = ops_->device_wait_idle(device_);
                if (idle_rc == kVkErrorDeviceLost) {
                    device_lost_.store(true, std::memory_order_release);
                }
            }
            compute_pending_ = false;
            gfx_pending_ = false;
            release_compute_buffers_when_idle_ = false;
            release_gfx_assets_when_idle_ = false;
            release_gfx_targets_when_idle_ = false;
            drain_deferred_staging(deferred_compute_staging_);
            drain_deferred_staging(deferred_gfx_staging_);

            release_render_targets();
            release_graphics_assets();

            auto destroy_pipe = [&](VkHandle& p) {
                if (p != kNullVkHandle) { ops_->destroy_pipeline(device_, p); p = kNullVkHandle; }
            };
            auto destroy_mod = [&](VkHandle& m) {
                if (m != kNullVkHandle) { ops_->destroy_shader_module(device_, m); m = kNullVkHandle; }
            };
            destroy_pipe(pipe_geom_);
            destroy_pipe(pipe_fill_);
            destroy_pipe(pipe_tex_);
            destroy_pipe(pipe_pbr_);
            destroy_pipe(pipe_draw_);
            destroy_mod(mod_geom_v_);
            destroy_mod(mod_geom_f_);
            destroy_mod(mod_quad_v_);
            destroy_mod(mod_fill_f_);
            destroy_mod(mod_tex_f_);
            destroy_mod(mod_pbr_v_);
            destroy_mod(mod_pbr_f_);
            destroy_mod(mod_draw_v_);
            destroy_mod(mod_draw_f_);
            release_graphics_init();
            gfx_queue_ = kNullVkHandle;

            release_buffers();
            destroy_pipe(pipe_fp32_);
            destroy_mod(mod_fp32_);
            destroy_pipe(pipe_fp16_);
            destroy_mod(mod_fp16_);
            destroy_pipe(pipe_bw_);
            destroy_mod(mod_bw_);
            if (desc_pool_ != kNullVkHandle) { ops_->destroy_descriptor_pool(device_, desc_pool_); desc_pool_ = kNullVkHandle; }
            if (pipeline_layout_ != kNullVkHandle) { ops_->destroy_pipeline_layout(device_, pipeline_layout_); pipeline_layout_ = kNullVkHandle; }
            if (desc_layout_ != kNullVkHandle) { ops_->destroy_descriptor_set_layout(device_, desc_layout_); desc_layout_ = kNullVkHandle; }
            if (query_pool_ != kNullVkHandle) { ops_->destroy_query_pool(device_, query_pool_); query_pool_ = kNullVkHandle; }
            if (fence_ != kNullVkHandle) { ops_->destroy_fence(device_, fence_); fence_ = kNullVkHandle; }
            if (cmd_pool_ != kNullVkHandle) { ops_->destroy_command_pool(device_, cmd_pool_); cmd_pool_ = kNullVkHandle; }
            ops_->destroy_device(device_);
            device_ = kNullVkHandle;
            queue_ = kNullVkHandle;
            cmd_buf_ = kNullVkHandle;
            desc_set_ab_ = kNullVkHandle;
            desc_set_ba_ = kNullVkHandle;
        }
        if (instance_ != kNullVkHandle) {
            ops_->destroy_instance(instance_);
            instance_ = kNullVkHandle;
        }
        phys_device_ = kNullVkHandle;
        initialized_ = false;
    }

