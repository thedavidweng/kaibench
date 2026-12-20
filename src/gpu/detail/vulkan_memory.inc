    std::uint64_t total_device_allocated_bytes() const noexcept {
        return compute_device_bytes_ + gfx_rt_device_bytes_ + gfx_assets_device_bytes_;
    }

    std::uint64_t total_host_visible_allocated_bytes() const noexcept {
        std::uint64_t total = compute_host_bytes_ + gfx_rt_host_bytes_;
        for (const auto& d : deferred_compute_staging_) {
            total += d.bytes;
        }
        for (const auto& d : deferred_gfx_staging_) {
            total += d.bytes;
        }
        return total;
    }

    std::optional<std::uint64_t> reported_device_local_available() const noexcept {
        const bool reported = std::any_of(
            caps_.memory_heaps.begin(),
            caps_.memory_heaps.end(),
            [](const auto& heap) { return heap.is_device_local && heap.budget_bytes.has_value(); });
        if (reported) {
            std::uint64_t available = 0ULL;
            (void)check_vulkan_device_memory_budget(caps_, 1ULL, available);
            return available;
        }
        return std::nullopt;
    }

    std::optional<std::uint64_t> query_live_device_local_available() const {
        if (phys_device_ != kNullVkHandle && caps_.memory_budget_ext_supported && ops_) {
            std::vector<VulkanMemoryHeapInfo> live_heaps;
            if (ops_->query_device_memory_budget(phys_device_, true, live_heaps) == kVkSuccess &&
                !live_heaps.empty()) {
                VulkanCapabilityReport tmp = caps_;
                tmp.memory_heaps = std::move(live_heaps);
                std::uint64_t avail = 0ULL;
                (void)check_vulkan_device_memory_budget(tmp, 1ULL, avail);
                const bool has_budget = std::any_of(
                    tmp.memory_heaps.begin(),
                    tmp.memory_heaps.end(),
                    [](const auto& h) { return h.is_device_local && h.budget_bytes.has_value(); });
                if (has_budget) {
                    return avail;
                }
            }
        }
        return reported_device_local_available();
    }

    bool check_live_memory_budget(std::uint64_t required_bytes,
                                  std::uint64_t reusable_bytes,
                                  bool can_evict_compute,
                                  bool can_evict_gfx,
                                  std::uint64_t& out_available_bytes) {
        out_available_bytes = 0ULL;
        if (required_bytes == 0ULL) {
            return true;
        }
        auto avail_opt = query_live_device_local_available();
        if (!avail_opt.has_value()) {
            return true;
        }
        out_available_bytes = *avail_opt;
        constexpr auto kMaxU64 = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t effective =
            (reusable_bytes > kMaxU64 - out_available_bytes)
                ? kMaxU64
                : (out_available_bytes + reusable_bytes);
        if (effective >= required_bytes) {
            return true;
        }
        if (can_evict_gfx && !gfx_pending_ && (rt_width_ > 0U || gfx_assets_ready_)) {
            release_render_targets();
            release_graphics_assets();
            avail_opt = query_live_device_local_available();
            if (!avail_opt.has_value()) {
                return true;
            }
            out_available_bytes = *avail_opt;
            const std::uint64_t effective2 =
                (reusable_bytes > kMaxU64 - out_available_bytes)
                    ? kMaxU64
                    : (out_available_bytes + reusable_bytes);
            if (effective2 >= required_bytes) {
                return true;
            }
        }
        if (can_evict_compute && !compute_pending_ && buffer_capacity_ > 0ULL) {
            release_buffers();
            avail_opt = query_live_device_local_available();
            if (!avail_opt.has_value()) {
                return true;
            }
            out_available_bytes = *avail_opt;
            const std::uint64_t effective2 =
                (reusable_bytes > kMaxU64 - out_available_bytes)
                    ? kMaxU64
                    : (out_available_bytes + reusable_bytes);
            if (effective2 >= required_bytes) {
                return true;
            }
        }
        return false;
    }

    void drain_deferred_staging(std::vector<DeferredStagingBuffer>& list) {
        if (device_ == kNullVkHandle || !ops_) {
            list.clear();
            return;
        }
        for (const auto& entry : list) {
            if (entry.buffer != kNullVkHandle) {
                ops_->destroy_buffer(device_, entry.buffer);
            }
            if (entry.memory != kNullVkHandle) {
                ops_->free_memory(device_, entry.memory);
            }
        }
        list.clear();
    }

    void release_upload_staging(VkHandle buffer,
                                VkHandle memory,
                                std::uint64_t bytes,
                                bool is_gfx) {
        if (buffer == kNullVkHandle && memory == kNullVkHandle) {
            return;
        }
        const bool pending = is_gfx ? gfx_pending_ : compute_pending_;
        if (pending) {
            auto& vec = is_gfx ? deferred_gfx_staging_ : deferred_compute_staging_;
            vec.push_back(DeferredStagingBuffer{buffer, memory, bytes});
        } else {
            if (buffer != kNullVkHandle) {
                ops_->destroy_buffer(device_, buffer);
            }
            if (memory != kNullVkHandle) {
                ops_->free_memory(device_, memory);
            }
        }
    }

    void release_buffers() {
        if (compute_pending_) {
            release_compute_buffers_when_idle_ = true;
            return;
        }
        release_compute_buffers_when_idle_ = false;
        if (device_ == kNullVkHandle) {
            return;
        }
        if (buf_a_ != kNullVkHandle) { ops_->destroy_buffer(device_, buf_a_); buf_a_ = kNullVkHandle; }
        if (mem_a_ != kNullVkHandle) { ops_->free_memory(device_, mem_a_); mem_a_ = kNullVkHandle; }
        if (buf_b_ != kNullVkHandle) { ops_->destroy_buffer(device_, buf_b_); buf_b_ = kNullVkHandle; }
        if (mem_b_ != kNullVkHandle) { ops_->free_memory(device_, mem_b_); mem_b_ = kNullVkHandle; }
        if (staging_buf_ != kNullVkHandle) { ops_->destroy_buffer(device_, staging_buf_); staging_buf_ = kNullVkHandle; }
        if (staging_mem_ != kNullVkHandle) { ops_->free_memory(device_, staging_mem_); staging_mem_ = kNullVkHandle; }
        buffer_capacity_ = 0ULL;
        compute_device_bytes_ = 0ULL;
        compute_host_bytes_ = 0ULL;
    }

    std::optional<VulkanErrorRecord> ensure_buffers(std::uint64_t size) {
        if (buffer_capacity_ >= size && buf_a_ != kNullVkHandle && buf_b_ != kNullVkHandle &&
            staging_buf_ != kNullVkHandle) {
            ops_->update_compute_descriptor_sets(
                device_, desc_set_ab_, desc_set_ba_, buf_a_, buf_b_, size);
            return std::nullopt;
        }
        release_buffers();

        std::uint64_t alloc_a = 0ULL;
        std::uint64_t alloc_b = 0ULL;
        std::uint64_t alloc_stg = 0ULL;
        std::string failed_op;

        std::int32_t rc = ops_->create_allocated_buffer(
            device_, phys_device_, size, VulkanBufferKind::DeviceStorage, buf_a_, mem_a_, alloc_a, failed_op);
        if (rc != kVkSuccess) {
            release_buffers();
            return make_err(rc, failed_op.c_str(), "Failed to allocate compute buffer A");
        }
        rc = ops_->create_allocated_buffer(
            device_, phys_device_, size, VulkanBufferKind::DeviceStorage, buf_b_, mem_b_, alloc_b, failed_op);
        if (rc != kVkSuccess) {
            release_buffers();
            return make_err(rc, failed_op.c_str(), "Failed to allocate compute buffer B");
        }
        rc = ops_->create_allocated_buffer(
            device_, phys_device_, size, VulkanBufferKind::ComputeStaging, staging_buf_, staging_mem_, alloc_stg, failed_op);
        if (rc != kVkSuccess) {
            release_buffers();
            return make_err(rc, failed_op.c_str(), "Failed to allocate compute staging buffer");
        }
        buffer_capacity_ = size;
        compute_device_bytes_ = alloc_a + alloc_b;
        compute_host_bytes_ = alloc_stg;
        ops_->update_compute_descriptor_sets(
            device_, desc_set_ab_, desc_set_ba_, buf_a_, buf_b_, size);
        return std::nullopt;
    }

