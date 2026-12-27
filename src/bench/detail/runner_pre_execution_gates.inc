    PhaseOutcome handle_pre_execution_gates(SubtestRunState& st) {
        const WorkloadSpec& spec = st.spec;
        const std::string& subtest_suite = st.subtest_suite;
        const std::optional<std::uint64_t>& available_mem = st.available_mem;
        if (cancel_requested.load(std::memory_order_acquire)) {
            cancelled = true;
            WorkloadResult cr = init_workload_result(
                spec, subtest_suite, hooks.timing_method, config.profile, available_mem);
            cr.comparable = false;
            cr.status = SubtestStatus::Cancelled;
            cr.error = StructuredError{"runner", "CANCELLED", "Cancelled by user", spec.test_id};
            rep.errors.push_back(*cr.error);
            rep.results.push_back(std::move(cr));
            return PhaseOutcome::BreakSuite;
        }

        if (suite_aborted) {
            WorkloadResult ar = init_workload_result(
                spec, subtest_suite, hooks.timing_method, config.profile, available_mem);
            ar.comparable = false;
            ar.status = SubtestStatus::Failed;
            ar.error = StructuredError{
                suite_abort_error.domain,
                suite_abort_error.code,
                "Stopped after fatal error: " + suite_abort_error.reason,
                spec.test_id,
            };
            rep.errors.push_back(*ar.error);
            rep.results.push_back(std::move(ar));
            ++failed_or_skipped_subtests;
            completed_steps += spec.warmup_count + spec.sample_count;
            return PhaseOutcome::EndIteration;
        }

        const bool is_gpu_stress =
            spec.stress_meta.has_value() && spec.backend == "vulkan_ouncevk";
        if (is_gpu_stress) {
            // OunceVK suspends the UI framebuffer, so a 5–20 minute GPU stress run would
            // hide live progress and thermal probes. Do not start it.
            WorkloadResult sr = init_workload_result(
                spec, subtest_suite, hooks.timing_method, config.profile, available_mem);
            sr.comparable = false;
            sr.status = SubtestStatus::DisabledPendingLiveDisplayLifecycle;
            sr.metrics.median_value.reset();
            sr.metrics.sample_count = 0U;
            sr.raw_samples.clear();
            if (sr.stress_meta.has_value()) {
                sr.stress_meta->thermal_sensor_monitored = false;
            }
            sr.error = StructuredError{
                "runner",
                "disabled_pending_live_display_lifecycle",
                "Long GPU stress is disabled (disabled_pending_live_display_lifecycle) because "
                "OunceVK suspends the UI framebuffer, so live progress and thermal probes would not be visible",
                spec.test_id,
            };
            rep.errors.push_back(*sr.error);
            rep.results.push_back(std::move(sr));
            ++failed_or_skipped_subtests;
            completed_steps += spec.warmup_count + 100U;
            return PhaseOutcome::EndIteration;
        }

        if ((subtest_suite == "gpu" || is_gpu_stress) && !gpu_phase_prepared &&
            hooks.prepare_gpu_phase) {
            gpu_phase_prepared = true;
            set_progress(RunnerState::Preflight,
                         &spec,
                         completed_steps,
                         0U,
                         i18n::tr(i18n::Str::GpuHandoffTitle));
            std::shared_ptr<gpu::IGpuBackend> prepared_gpu =
                hooks.prepare_gpu_phase(cancel_requested);
            if (cancel_requested.load(std::memory_order_acquire)) {
                cancelled = true;
                WorkloadResult cr = init_workload_result(
                    spec, subtest_suite, hooks.timing_method, config.profile, available_mem);
                cr.comparable = false;
                cr.status = SubtestStatus::Cancelled;
                cr.error = StructuredError{
                    "runner", "CANCELLED", "Cancelled during GPU handoff", spec.test_id};
                rep.errors.push_back(*cr.error);
                rep.results.push_back(std::move(cr));
                return PhaseOutcome::BreakSuite;
            }
            if (!prepared_gpu) {
                suite_aborted = true;
                suite_abort_error = StructuredError{
                    "vulkan",
                    "GPU_HANDOFF_FAILED",
                    "Display-to-Vulkan GPU handoff failed",
                    spec.test_id,
                };
                WorkloadResult ar = init_workload_result(
                    spec, subtest_suite, hooks.timing_method, config.profile, available_mem);
                ar.comparable = false;
                ar.status = SubtestStatus::Failed;
                ar.error = suite_abort_error;
                rep.errors.push_back(*ar.error);
                rep.results.push_back(std::move(ar));
                ++failed_or_skipped_subtests;
                completed_steps += spec.warmup_count + spec.sample_count;
                return PhaseOutcome::EndIteration;
            }
            if (deferred_gpu) {
                deferred_gpu->bind(prepared_gpu);
            }
            const auto& caps = prepared_gpu->capabilities();
            rep.probes.gpu_capabilities = caps;
            rep.probes.vulkan_available = caps.available;
            rep.probes.vk_init_result = caps.init_result;
            rep.probes.vk_device_count = caps.device_count;
            rep.probes.vk_api_version = caps.device_api_version;
            rep.probes.vk_driver_version = caps.driver_version;
            rep.probes.vk_device_name = caps.device_name;
        }
        return PhaseOutcome::Proceed;
    }
