    std::int32_t poll_pending_submissions() {
        if (device_ == kNullVkHandle) {
            return kVkSuccess;
        }
        if (compute_pending_) {
            const std::int32_t st = ops_->get_fence_status(device_, fence_);
            if (st == kVkSuccess || st == kVkErrorDeviceLost) {
                if (st == kVkErrorDeviceLost) {
                    device_lost_.store(true, std::memory_order_release);
                }
                compute_pending_ = false;
                drain_deferred_staging(deferred_compute_staging_);
                if (release_compute_buffers_when_idle_) {
                    release_buffers();
                }
                if (st == kVkErrorDeviceLost) {
                    return kVkErrorDeviceLost;
                }
            } else if (st == kVkNotReady) {
                return kVkTimeout;
            } else {
                return st;
            }
        }

        if (gfx_pending_) {
            const VkHandle poll_fence =
                (gfx_pending_fence_ != kNullVkHandle) ? gfx_pending_fence_ : gfx_fence_;
            const std::int32_t st = ops_->get_fence_status(device_, poll_fence);
            if (st == kVkSuccess || st == kVkErrorDeviceLost) {
                if (st == kVkErrorDeviceLost) {
                    device_lost_.store(true, std::memory_order_release);
                }
                gfx_pending_ = false;
                drain_deferred_staging(deferred_gfx_staging_);
                if (release_gfx_targets_when_idle_) {
                    release_render_targets();
                }
                if (release_gfx_assets_when_idle_) {
                    release_graphics_assets();
                }
                if (st == kVkErrorDeviceLost) {
                    return kVkErrorDeviceLost;
                }
            } else if (st == kVkNotReady) {
                return kVkTimeout;
            } else {
                return st;
            }
        }

        return kVkSuccess;
    }

    std::int32_t wait_fence_handle(VkHandle target_fence,
                                   bool& pending_flag,
                                   std::uint64_t timeout_ns,
                                   const std::atomic<bool>& cancel_flag,
                                   bool& out_cancelled) {
        out_cancelled = false;
        constexpr std::uint64_t kStepNs = 50'000'000ULL;
        const std::uint64_t start = ops_->monotonic_now_ns();
        while (true) {
            if (cancel_flag.load(std::memory_order_acquire)) {
                const std::int32_t rc = ops_->wait_for_fence(device_, target_fence, 0ULL);
                if (rc == kVkSuccess || rc == kVkErrorDeviceLost) {
                    pending_flag = false;
                    if (rc == kVkErrorDeviceLost) {
                        device_lost_.store(true, std::memory_order_release);
                    }
                    return rc;
                }
                out_cancelled = true;
                return kVkTimeout;
            }

            const std::uint64_t now = ops_->monotonic_now_ns();
            const std::uint64_t elapsed = (now > start) ? (now - start) : 0ULL;
            const std::uint64_t remaining = (elapsed < timeout_ns) ? (timeout_ns - elapsed) : 0ULL;
            const std::uint64_t wait_ns = std::min<std::uint64_t>(remaining, kStepNs);
            const std::int32_t rc = ops_->wait_for_fence(device_, target_fence, wait_ns);
            if (rc != kVkTimeout) {
                if (rc == kVkSuccess || rc == kVkErrorDeviceLost) {
                    pending_flag = false;
                    if (rc == kVkErrorDeviceLost) {
                        device_lost_.store(true, std::memory_order_release);
                    }
                }
                return rc;
            }
            if (remaining <= wait_ns || wait_ns == 0ULL) {
                return kVkTimeout;
            }
        }
    }

    std::optional<VulkanErrorRecord> copy_buffer_sync(VkHandle src, VkHandle dst, std::uint64_t size) {
        std::int32_t rc = ops_->record_buffer_copy(cmd_buf_, src, dst, size, dst == staging_buf_);
        if (rc != kVkSuccess) {
            return make_err(rc, "recordBufferCopy", "Buffer copy command recording failed");
        }
        rc = ops_->reset_fence(device_, fence_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkResetFences", "Copy fence reset failed");
        }
        rc = ops_->queue_submit(queue_, cmd_buf_, fence_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkQueueSubmit", "Copy queue submit failed");
        }
        compute_pending_ = true;
        const std::atomic<bool> no_cancel{false};
        bool cancelled = false;
        const std::int32_t wrc =
            wait_fence_handle(fence_, compute_pending_, 500'000'000ULL, no_cancel, cancelled);
        if (wrc != kVkSuccess) {
            return make_err(wrc, "vkWaitForFences", "Copy fence wait failed");
        }
        return std::nullopt;
    }

    std::optional<VulkanErrorRecord> upload_input(const std::vector<std::uint8_t>& input_bytes,
                                                  std::uint64_t size) {
        const std::int32_t rc =
            ops_->write_mapped_memory(device_, staging_mem_, input_bytes.data(), static_cast<std::size_t>(size));
        if (rc != kVkSuccess) {
            return make_err(rc, "vkMapMemory", "Failed to write compute staging buffer");
        }
        return copy_buffer_sync(staging_buf_, buf_a_, size);
    }

    std::optional<VulkanErrorRecord> download_output(VkHandle src_buf,
                                                     std::vector<std::uint8_t>& output_bytes,
                                                     std::uint64_t size) {
        if (auto err = copy_buffer_sync(src_buf, staging_buf_, size)) {
            return err;
        }
        output_bytes.resize(static_cast<std::size_t>(size));
        const std::int32_t rc =
            ops_->read_mapped_memory(device_, staging_mem_, output_bytes.data(), static_cast<std::size_t>(size));
        if (rc != kVkSuccess) {
            output_bytes.clear();
            return make_err(rc, "vkMapMemory", "Failed to read compute staging buffer");
        }
        return std::nullopt;
    }

    template <typename RecordFn>
    std::optional<VulkanErrorRecord> submit_gfx_oneshot_copy(RecordFn&& recorder) {
        std::int32_t rc = recorder(gfx_cmd_buf_);
        if (rc != kVkSuccess) {
            return make_err(rc, "recordGraphicsCopy", "Graphics oneshot copy recording failed");
        }
        rc = ops_->reset_fence(device_, gfx_fence_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkResetFences", "Graphics oneshot fence reset failed");
        }
        rc = ops_->queue_submit(gfx_queue_, gfx_cmd_buf_, gfx_fence_);
        if (rc != kVkSuccess) {
            return make_err(rc, "vkQueueSubmit", "Graphics oneshot submit failed");
        }
        gfx_pending_ = true;
        const std::atomic<bool> no_cancel{false};
        bool cancelled = false;
        const std::int32_t wrc =
            wait_fence_handle(gfx_fence_, gfx_pending_, 500'000'000ULL, no_cancel, cancelled);
        if (wrc != kVkSuccess) {
            return make_err(wrc, "vkWaitForFences", "Graphics oneshot fence wait failed");
        }
        return std::nullopt;
    }

    std::optional<VulkanErrorRecord> upload_device_buffer(const void* data,
                                                          std::uint64_t size,
                                                          VulkanBufferKind usage_kind,
                                                          VkHandle& out_buf,
                                                          VkHandle& out_mem,
                                                          std::uint64_t& out_alloc_bytes) {
        VkHandle stg = kNullVkHandle;
        VkHandle stg_mem = kNullVkHandle;
        std::uint64_t stg_alloc = 0ULL;
        std::string failed_op;

        std::int32_t rc = ops_->create_allocated_buffer(
            device_, phys_device_, size, VulkanBufferKind::UploadStaging, stg, stg_mem, stg_alloc, failed_op);
        if (rc != kVkSuccess) {
            return make_err(rc, failed_op.c_str(), "Failed to allocate geometry upload staging buffer");
        }

        rc = ops_->write_mapped_memory(device_, stg_mem, data, static_cast<std::size_t>(size));
        if (rc != kVkSuccess) {
            ops_->destroy_buffer(device_, stg);
            ops_->free_memory(device_, stg_mem);
            return make_err(rc, "vkMapMemory", "Failed to write geometry staging buffer");
        }

        rc = ops_->create_allocated_buffer(
            device_, phys_device_, size, usage_kind, out_buf, out_mem, out_alloc_bytes, failed_op);
        if (rc != kVkSuccess) {
            ops_->destroy_buffer(device_, stg);
            ops_->free_memory(device_, stg_mem);
            return make_err(rc, failed_op.c_str(), "Failed to allocate device geometry buffer");
        }

        if (upload_batch_open_) {
            upload_batch_copies_.push_back(VulkanTransferCopy{stg, out_buf, kNullVkHandle, size, 0U, 0U, false});
            upload_batch_staging_.push_back(DeferredStagingBuffer{stg, stg_mem, stg_alloc});
            return std::nullopt;
        }

        const auto copy_err = submit_gfx_oneshot_copy([&](VkHandle cb) {
            return ops_->record_buffer_copy(cb, stg, out_buf, size, false);
        });
        release_upload_staging(stg, stg_mem, stg_alloc, /*is_gfx=*/true);
        return copy_err;
    }

    std::optional<VulkanErrorRecord> flush_upload_batch() {
        upload_batch_open_ = false;
        if (upload_batch_copies_.empty()) {
            return std::nullopt;
        }
        const auto copy_err = submit_gfx_oneshot_copy([&](VkHandle cb) {
            return ops_->record_transfer_batch(cb, upload_batch_copies_.data(), upload_batch_copies_.size());
        });
        for (const auto& stg : upload_batch_staging_) {
            release_upload_staging(stg.buffer, stg.memory, stg.bytes, /*is_gfx=*/true);
        }
        upload_batch_copies_.clear();
        upload_batch_staging_.clear();
        return copy_err;
    }

    void discard_upload_batch() {
        upload_batch_open_ = false;
        for (const auto& stg : upload_batch_staging_) {
            if (stg.buffer != kNullVkHandle) {
                ops_->destroy_buffer(device_, stg.buffer);
            }
            if (stg.memory != kNullVkHandle) {
                ops_->free_memory(device_, stg.memory);
            }
        }
        upload_batch_copies_.clear();
        upload_batch_staging_.clear();
    }

