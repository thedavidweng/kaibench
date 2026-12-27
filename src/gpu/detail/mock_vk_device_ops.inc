class MockVulkanDeviceOps final : public IVulkanDeviceOps {
public:
    struct FaultSpec {
        std::string op{};
        int trigger_on_call{1};
        std::int32_t rc{-4};
    };

    std::uint64_t fake_clock_ns{1'000'000ULL};
    bool use_real_clock{false};
    std::uint64_t clock_step_ns{250'000ULL};
    std::vector<FaultSpec> faults{};
    std::unordered_map<std::string, int> call_counts{};

    bool fence_returns_not_ready{false};
    int fence_not_ready_after_submits{0};  // if > 0, returns VK_NOT_READY once queue_submit count >= N
    std::int32_t fence_status_override{0};  // 0 = use fence_returns_not_ready
    std::int32_t wait_fence_override{0};    // 0 = normal, 2 = VK_TIMEOUT, -4 = VK_ERROR_DEVICE_LOST
    int wait_fence_timeout_after_calls{0};  // if > 0, return VK_TIMEOUT once call count >= N
    std::uint64_t ts_start_raw{1000ULL};
    std::uint64_t ts_end_raw{1001000ULL};
    bool device_lost_seen{false};
    bool device_wait_idle_called_after_loss{false};
    bool queue_wait_idle_called_after_loss{false};
    int double_destroy_count{0};
    int submit_while_pending_count{0};
    int submit_after_device_lost_count{0};
    std::set<VkHandle> destroyed_in_flight_buffers{};
    std::vector<VulkanMemoryHeapInfo> live_heaps{};

    std::set<VkHandle> live_handles{};
    std::unordered_map<VkHandle, std::vector<std::uint8_t>> mem_contents{};
    std::unordered_map<VkHandle, VkHandle> buf_to_mem{};
    std::unordered_map<VkHandle, VkHandle> pending_fence_buffers{};
    VkHandle last_compute_ab_buf_a{kNullVkHandle};
    VkHandle last_compute_ab_buf_b{kNullVkHandle};
    VkHandle active_compute_buf_a{kNullVkHandle};
    VkHandle active_compute_buf_b{kNullVkHandle};
    std::vector<std::uint8_t> rendered_rgba{};
    GpuGraphicsParams last_gfx_params{};
    bool pending_compute_work{false};
    bool pending_gfx_work{false};
    VkHandle active_compute_fence{kNullVkHandle};
    VkHandle active_gfx_fence{kNullVkHandle};
    VkHandle last_upload_staging_buf{kNullVkHandle};
    VkHandle last_upload_staging_mem{kNullVkHandle};

    std::size_t live_handle_count() const noexcept { return live_handles.size(); }
    int calls(const std::string& op) const {
        const auto it = call_counts.find(op);
        return (it == call_counts.end()) ? 0 : it->second;
    }

    void add_fault(std::string op, int on_call, std::int32_t rc) {
        faults.push_back(FaultSpec{std::move(op), on_call, rc});
    }

    std::uint64_t monotonic_now_ns() noexcept override {
        if (use_real_clock) {
            const auto tp = std::chrono::steady_clock::now().time_since_epoch();
            return static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(tp).count());
        }
        fake_clock_ns += clock_step_ns;
        return fake_clock_ns;
    }

    std::int32_t create_instance(std::uint32_t& out_api_version, VkHandle& out_instance) override {
        if (const auto rc = check_fault("create_instance")) return rc;
        out_api_version = (1U << 22U) | (3U << 12U);
        out_instance = alloc_handle();
        return 0;
    }
    void destroy_instance(VkHandle instance) override { free_handle(instance); }

    std::int32_t enumerate_first_physical_device(VkHandle, VkHandle& out_phys_device) override {
        if (const auto rc = check_fault("enumerate_first_physical_device")) return rc;
        out_phys_device = 0x9001ULL;
        return 0;
    }

    std::int32_t create_device(VkHandle,
                               const std::vector<std::uint32_t>&,
                               bool,
                               std::uint32_t,
                               VkHandle& out_device) override {
        if (const auto rc = check_fault("create_device")) return rc;
        out_device = alloc_handle();
        return 0;
    }
    void destroy_device(VkHandle device) override { free_handle(device); }

    void get_device_queue(VkHandle, std::uint32_t qf, VkHandle& out_queue) override {
        out_queue = 0xA000ULL + qf;
    }

    std::int32_t device_wait_idle(VkHandle) override {
        if (device_lost_seen) device_wait_idle_called_after_loss = true;
        if (const auto rc = check_fault("device_wait_idle")) return rc;
        return 0;
    }

    std::int32_t queue_wait_idle(VkHandle) override {
        if (device_lost_seen) queue_wait_idle_called_after_loss = true;
        if (const auto rc = check_fault("queue_wait_idle")) return rc;
        return 0;
    }

    bool track_live_budget_usage{false};
    std::uint64_t tracked_budget_base_usage{0ULL};
    std::unordered_map<VkHandle, std::uint64_t> handle_sizes{};

    std::int32_t query_device_memory_budget(VkHandle,
                                            bool,
                                            std::vector<VulkanMemoryHeapInfo>& out_heaps) override {
        ++call_counts["query_device_memory_budget"];
        out_heaps = live_heaps;
        if (track_live_budget_usage && !out_heaps.empty()) {
            std::uint64_t sum = tracked_budget_base_usage;
            for (const auto& [h, sz] : handle_sizes) {
                (void)h;
                sum += sz;
            }
            out_heaps[0].usage_bytes = sum;
        }
        return 0;
    }

    VulkanDepthFormat select_depth_format(VkHandle) override { return VulkanDepthFormat::D32Sfloat; }

    std::int32_t create_command_pool(VkHandle, std::uint32_t, VkHandle& out_pool) override {
        if (const auto rc = check_fault("create_command_pool")) return rc;
        out_pool = alloc_handle();
        return 0;
    }
    void destroy_command_pool(VkHandle, VkHandle pool) override { free_handle(pool); }

    std::int32_t allocate_command_buffer(VkHandle, VkHandle, VkHandle& out_cmd) override {
        if (const auto rc = check_fault("allocate_command_buffer")) return rc;
        out_cmd = 0xB000ULL + static_cast<std::uint64_t>(++call_counts["alloc_cb_seq"]);
        return 0;
    }

    std::int32_t reset_command_buffer(VkHandle) override {
        if (const auto rc = check_fault("reset_command_buffer")) return rc;
        return 0;
    }

    std::int32_t create_fence(VkHandle, VkHandle& out_fence) override {
        if (const auto rc = check_fault("create_fence")) return rc;
        out_fence = alloc_handle();
        return 0;
    }
    void destroy_fence(VkHandle, VkHandle fence) override { free_handle(fence); }

    std::int32_t reset_fence(VkHandle, VkHandle fence) override {
        if (const auto rc = check_fault("reset_fence")) return rc;
        if ((fence == active_compute_fence && pending_compute_work) ||
            (fence == active_gfx_fence && pending_gfx_work)) {
            ++submit_while_pending_count;
        }
        return 0;
    }

    bool is_fence_not_ready() const {
        if (fence_not_ready_after_submits > 0) {
            return calls("queue_submit") >= fence_not_ready_after_submits;
        }
        return fence_returns_not_ready;
    }

    std::int32_t get_fence_status(VkHandle, VkHandle) override {
        if (const auto rc = check_fault("get_fence_status")) return rc;
        if (fence_status_override != 0) return fence_status_override;
        if (is_fence_not_ready()) return 1;  // VK_NOT_READY
        pending_compute_work = false;
        pending_gfx_work = false;
        pending_fence_buffers.clear();
        return 0;
    }

    std::int32_t wait_for_fence(VkHandle, VkHandle fence, std::uint64_t timeout_ns) override {
        if (const auto rc = check_fault("wait_for_fence")) return rc;
        if (wait_fence_override != 0) {
            if (wait_fence_override == -4) device_lost_seen = true;
            return wait_fence_override;
        }
        if (wait_fence_timeout_after_calls > 0 &&
            call_counts["wait_for_fence"] >= wait_fence_timeout_after_calls) {
            return 2;  // VK_TIMEOUT
        }
        if (is_fence_not_ready() && timeout_ns == 0ULL) {
            return 2;  // VK_TIMEOUT when polling during cancel
        }
        if (is_fence_not_ready()) {
            if (!use_real_clock) {
                fake_clock_ns += std::min<std::uint64_t>(timeout_ns, 50'000'000ULL);
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            return 2;
        }
        if (fence == active_compute_fence) pending_compute_work = false;
        if (fence == active_gfx_fence) pending_gfx_work = false;
        pending_fence_buffers.erase(fence);
        return 0;
    }

    std::int32_t create_timestamp_query_pool(VkHandle, std::uint32_t, VkHandle& out_pool) override {
        if (const auto rc = check_fault("create_timestamp_query_pool")) return rc;
        out_pool = alloc_handle();
        return 0;
    }
    void destroy_query_pool(VkHandle, VkHandle pool) override { free_handle(pool); }

    std::int32_t get_timestamp_query_results(VkHandle,
                                             VkHandle,
                                             std::uint64_t& out_start,
                                             std::uint64_t& out_end) override {
        if (const auto rc = check_fault("get_timestamp_query_results")) return rc;
        out_start = ts_start_raw;
        out_end = ts_end_raw;
        return 0;
    }

    std::int32_t create_allocated_buffer(VkHandle,
                                         VkHandle,
                                         std::uint64_t size,
                                         VulkanBufferKind kind,
                                         VkHandle& out_buf,
                                         VkHandle& out_mem,
                                         std::uint64_t& out_alloc_size,
                                         std::string& out_failed_op) override {
        if (const auto rc = check_fault("create_allocated_buffer")) {
            out_failed_op = "vkAllocateMemory";
            return rc;
        }
        out_buf = alloc_handle();
        out_mem = alloc_handle();
        out_alloc_size = size;
        buf_to_mem[out_buf] = out_mem;
        handle_sizes[out_mem] = size;
        mem_contents[out_mem].assign(static_cast<std::size_t>(size), 0U);
        if (kind == VulkanBufferKind::UploadStaging) {
            last_upload_staging_buf = out_buf;
            last_upload_staging_mem = out_mem;
        }
        return 0;
    }
    void destroy_buffer(VkHandle, VkHandle buf) override {
        for (const auto& [f, b] : pending_fence_buffers) {
            (void)f;
            if (b == buf) destroyed_in_flight_buffers.insert(buf);
        }
        free_handle(buf);
    }
    void free_memory(VkHandle, VkHandle mem) override {
        mem_contents.erase(mem);
        handle_sizes.erase(mem);
        free_handle(mem);
    }

    std::int32_t write_mapped_memory(VkHandle,
                                     VkHandle mem,
                                     const void* data,
                                     std::size_t size) override {
        if (const auto rc = check_fault("write_mapped_memory")) return rc;
        auto it = mem_contents.find(mem);
        if (it == mem_contents.end()) return -5;
        if (it->second.size() < size) it->second.resize(size);
        std::memcpy(it->second.data(), data, size);
        return 0;
    }
    std::int32_t read_mapped_memory(VkHandle,
                                    VkHandle mem,
                                    void* out_data,
                                    std::size_t size) override {
        if (const auto rc = check_fault("read_mapped_memory")) return rc;
        auto it = mem_contents.find(mem);
        if (it == mem_contents.end() || it->second.size() < size) return -5;
        std::memcpy(out_data, it->second.data(), size);
        return 0;
    }

    std::int32_t create_compute_descriptor_set_layout(VkHandle, VkHandle& out_layout) override {
        if (const auto rc = check_fault("create_compute_descriptor_set_layout")) return rc;
        out_layout = alloc_handle();
        return 0;
    }
    void destroy_descriptor_set_layout(VkHandle, VkHandle layout) override { free_handle(layout); }

    std::int32_t create_compute_pipeline_layout(VkHandle,
                                                VkHandle,
                                                std::uint32_t,
                                                VkHandle& out_layout) override {
        if (const auto rc = check_fault("create_compute_pipeline_layout")) return rc;
        out_layout = alloc_handle();
        return 0;
    }
    void destroy_pipeline_layout(VkHandle, VkHandle layout) override { free_handle(layout); }

    std::int32_t create_compute_descriptor_pool_and_sets(VkHandle,
                                                         VkHandle,
                                                         VkHandle& out_pool,
                                                         VkHandle& out_set_ab,
                                                         VkHandle& out_set_ba) override {
        if (const auto rc = check_fault("create_compute_descriptor_pool_and_sets")) return rc;
        out_pool = alloc_handle();
        out_set_ab = 0xC001ULL;
        out_set_ba = 0xC002ULL;
        return 0;
    }
    void destroy_descriptor_pool(VkHandle, VkHandle pool) override { free_handle(pool); }

    void update_compute_descriptor_sets(VkHandle,
                                        VkHandle,
                                        VkHandle,
                                        VkHandle buf_a,
                                        VkHandle buf_b,
                                        std::uint64_t) override {
        active_compute_buf_a = buf_a;
        active_compute_buf_b = buf_b;
    }

    std::int32_t create_shader_module(VkHandle,
                                      const std::uint32_t*,
                                      std::size_t,
                                      VkHandle& out_mod) override {
        if (const auto rc = check_fault("create_shader_module")) return rc;
        out_mod = alloc_handle();
        return 0;
    }
    void destroy_shader_module(VkHandle, VkHandle mod) override { free_handle(mod); }

    std::int32_t create_compute_pipeline(VkHandle,
                                         VkHandle,
                                         VkHandle,
                                         VkHandle& out_pipe) override {
        if (const auto rc = check_fault("create_compute_pipeline")) return rc;
        out_pipe = alloc_handle();
        return 0;
    }
    void destroy_pipeline(VkHandle, VkHandle pipe) override { free_handle(pipe); }

    std::int32_t record_buffer_copy(VkHandle,
                                    VkHandle src,
                                    VkHandle dst,
                                    std::uint64_t size,
                                    bool) override {
        if (const auto rc = check_fault("record_buffer_copy")) return rc;
        if (src == last_upload_staging_buf) {
            pending_upload_staging_ = src;
        }
        auto it_src = buf_to_mem.find(src);
        auto it_dst = buf_to_mem.find(dst);
        if (it_src != buf_to_mem.end() && it_dst != buf_to_mem.end()) {
            auto& m_src = mem_contents[it_src->second];
            auto& m_dst = mem_contents[it_dst->second];
            if (m_src.size() >= size && m_dst.size() >= size) {
                std::memcpy(m_dst.data(), m_src.data(), static_cast<std::size_t>(size));
            }
        }
        return 0;
    }

    std::int32_t record_compute_dispatch(VkHandle,
                                         VkHandle,
                                         bool,
                                         VkHandle,
                                         VkHandle,
                                         VkHandle,
                                         VkHandle,
                                         const GpuDispatchParams& params) override {
        if (const auto rc = check_fault("record_compute_dispatch")) return rc;
        auto it_a = buf_to_mem.find(active_compute_buf_a);
        auto it_b = buf_to_mem.find(active_compute_buf_b);
        if (it_a != buf_to_mem.end() && it_b != buf_to_mem.end()) {
            const auto& in_bytes = mem_contents[it_a->second];
            auto& out_bytes = mem_contents[it_b->second];
            out_bytes.resize(in_bytes.size());
            if (params.kernel == GpuKernelKind::Fp32Fma) {
                const auto* in_f = reinterpret_cast<const float*>(in_bytes.data());
                auto* out_f = reinterpret_cast<float*>(out_bytes.data());
                const std::size_t n = in_bytes.size() / sizeof(float);
                std::unordered_map<std::uint32_t, float> cache;
                for (std::size_t i = 0; i < n; ++i) {
                    std::uint32_t bits = 0U;
                    std::memcpy(&bits, &in_f[i], sizeof(bits));
                    auto [it, ins] = cache.emplace(bits, 0.0f);
                    if (ins) {
                        it->second = reference_fma_fp32_element(
                            in_f[i], params.iterations, params.scale, params.bias);
                    }
                    out_f[i] = it->second;
                }
            } else if (params.kernel == GpuKernelKind::Fp16Fma) {
                const auto* in_h = reinterpret_cast<const std::uint16_t*>(in_bytes.data());
                auto* out_h = reinterpret_cast<std::uint16_t*>(out_bytes.data());
                const std::size_t n = in_bytes.size() / sizeof(std::uint16_t);
                std::unordered_map<std::uint16_t, std::uint16_t> cache;
                for (std::size_t i = 0; i < n; ++i) {
                    auto [it, ins] = cache.emplace(in_h[i], std::uint16_t{0});
                    if (ins) {
                        it->second = float32_to_fp16_bits(reference_fma_fp16_element(
                            fp16_bits_to_float32(in_h[i]), params.iterations, params.scale, params.bias));
                    }
                    out_h[i] = it->second;
                }
            } else {
                const auto* in_f = reinterpret_cast<const float*>(in_bytes.data());
                const std::size_t n = in_bytes.size() / sizeof(float);
                const float total_bias = params.bias * static_cast<float>(params.passes);
                auto* target_f = ((params.passes % 2U) == 1U)
                                     ? reinterpret_cast<float*>(out_bytes.data())
                                     : reinterpret_cast<float*>(mem_contents[it_a->second].data());
                for (std::size_t i = 0; i < n; ++i) {
                    target_f[i] = in_f[i] + total_bias;
                }
            }
        }
        return 0;
    }

    std::int32_t queue_submit(VkHandle, VkHandle, VkHandle fence) override {
        if (device_lost_seen) ++submit_after_device_lost_count;
        if (const auto rc = check_fault("queue_submit")) return rc;
        if (pending_compute_work && fence == active_compute_fence) ++submit_while_pending_count;
        if (pending_gfx_work && fence == active_gfx_fence) ++submit_while_pending_count;
        if (pending_upload_staging_ != kNullVkHandle) {
            pending_fence_buffers[fence] = pending_upload_staging_;
            pending_upload_staging_ = kNullVkHandle;
        }
        return 0;
    }

    std::int32_t create_texture_descriptor_set_layout(VkHandle, VkHandle& out_layout) override {
        if (const auto rc = check_fault("create_texture_descriptor_set_layout")) return rc;
        out_layout = alloc_handle();
        return 0;
    }
    std::int32_t create_graphics_pipeline_layout(VkHandle,
                                                 VkHandle,
                                                 std::uint32_t,
                                                 VkHandle& out_layout) override {
        if (const auto rc = check_fault("create_graphics_pipeline_layout")) return rc;
        out_layout = alloc_handle();
        return 0;
    }
    std::int32_t create_texture_descriptor_pool_and_set(VkHandle,
                                                        VkHandle,
                                                        VkHandle& out_pool,
                                                        VkHandle& out_set) override {
        if (const auto rc = check_fault("create_texture_descriptor_pool_and_set")) return rc;
        out_pool = alloc_handle();
        out_set = 0xD001ULL;
        return 0;
    }
    std::int32_t create_render_pass(VkHandle, VulkanDepthFormat, VkHandle& out_render_pass) override {
        if (const auto rc = check_fault("create_render_pass")) return rc;
        out_render_pass = alloc_handle();
        return 0;
    }
    void destroy_render_pass(VkHandle, VkHandle render_pass) override { free_handle(render_pass); }

    std::int32_t create_allocated_image_2d(VkHandle,
                                           VkHandle,
                                           std::uint32_t,
                                           std::uint32_t,
                                           VulkanImageKind,
                                           VulkanDepthFormat,
                                           VkHandle& out_img,
                                           VkHandle& out_mem,
                                           VkHandle& out_view,
                                           std::uint64_t& out_alloc_size,
                                           std::string& out_failed_op) override {
        if (const auto rc = check_fault("create_allocated_image_2d")) {
            out_failed_op = "vkCreateImage";
            return rc;
        }
        out_img = alloc_handle();
        out_mem = alloc_handle();
        out_view = alloc_handle();
        out_alloc_size = 4096ULL;
        return 0;
    }
    void destroy_image_view(VkHandle, VkHandle view) override { free_handle(view); }
    void destroy_image(VkHandle, VkHandle img) override { free_handle(img); }

    std::int32_t create_framebuffer(VkHandle,
                                    VkHandle,
                                    VkHandle,
                                    VkHandle,
                                    std::uint32_t,
                                    std::uint32_t,
                                    VkHandle& out_fb) override {
        if (const auto rc = check_fault("create_framebuffer")) return rc;
        out_fb = alloc_handle();
        return 0;
    }
    void destroy_framebuffer(VkHandle, VkHandle fb) override { free_handle(fb); }

    std::int32_t create_sampler(VkHandle, VkHandle& out_sampler) override {
        if (const auto rc = check_fault("create_sampler")) return rc;
        out_sampler = alloc_handle();
        return 0;
    }
    void destroy_sampler(VkHandle, VkHandle sampler) override { free_handle(sampler); }
    void update_texture_descriptor_set(VkHandle, VkHandle, VkHandle, VkHandle) override {}

    std::int32_t record_texture_upload(VkHandle, VkHandle, VkHandle, std::uint32_t, std::uint32_t) override {
        if (const auto rc = check_fault("record_texture_upload")) return rc;
        return 0;
    }
    std::int32_t record_color_readback(VkHandle,
                                       VkHandle,
                                       VkHandle staging_buf,
                                       std::uint32_t width,
                                       std::uint32_t height) override {
        if (const auto rc = check_fault("record_color_readback")) return rc;
        auto it = buf_to_mem.find(staging_buf);
        if (it != buf_to_mem.end()) {
            if (rendered_rgba.size() != static_cast<std::size_t>(width) * height * 4U) {
                render_reference_graphics_frame(
                    last_gfx_params.kind, width, height, last_gfx_params.batch_count, rendered_rgba);
            }
            mem_contents[it->second] = rendered_rgba;
        }
        return 0;
    }
    std::int32_t create_graphics_pipeline(VkHandle,
                                          VkHandle,
                                          VkHandle,
                                          VkHandle,
                                          VkHandle,
                                          GpuGraphicsWorkloadKind,
                                          VkHandle& out_pipe) override {
        if (const auto rc = check_fault("create_graphics_pipeline")) return rc;
        out_pipe = alloc_handle();
        return 0;
    }
    std::int32_t record_graphics_frame(VkHandle,
                                       VkHandle,
                                       bool,
                                       VkHandle,
                                       VkHandle,
                                       VkHandle,
                                       VkHandle,
                                       VkHandle,
                                       VkHandle,
                                       VkHandle,
                                       VkHandle,
                                       std::uint32_t,
                                       const GpuGraphicsParams& params,
                                       std::uint32_t) override {
        if (const auto rc = check_fault("record_graphics_frame")) return rc;
        last_gfx_params = params;
        return 0;
    }

private:
    VkHandle next_handle_{1000ULL};
    VkHandle pending_upload_staging_{kNullVkHandle};

    VkHandle alloc_handle() {
        const VkHandle h = next_handle_++;
        live_handles.insert(h);
        return h;
    }
    void free_handle(VkHandle h) {
        if (h == kNullVkHandle) return;
        if (live_handles.erase(h) == 0U) {
            ++double_destroy_count;
        }
    }
    std::int32_t check_fault(const std::string& op) {
        const int c = ++call_counts[op];
        for (const auto& f : faults) {
            if (f.op == op && c == f.trigger_on_call) {
                if (f.rc == -4) device_lost_seen = true;
                return f.rc;
            }
        }
        return 0;
    }
};
