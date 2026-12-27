    void record_single_thread_affinity(SubtestRunState& st) {
        const WorkloadSpec& spec = st.spec;
        WorkloadResult& res = st.res;
        const auto& target_cores = st.target_cores;
        if (spec.thread_count == 1U && !target_cores.empty()) {
            res.target_core = target_cores[0];
            if (hooks.pin_current_thread) {
                const PinResult pr = hooks.pin_current_thread(target_cores[0]);
                res.affinity.pin_supported = pr.pin_supported;
                res.affinity.pin_succeeded = pr.succeeded;
                if (pr.pin_supported && !pr.succeeded) {
                    res.affinity.error = StructuredError{
                        "horizon_svc",
                        pr.raw_result != 0U ? platform::format_hex32(pr.raw_result) : "AFFINITY_FAILED",
                        pr.error_reason,
                        spec.test_id,
                    };
                    rep.errors.push_back(*res.affinity.error);
                }
            }
        }
    }

    PhaseOutcome setup_affinity_and_workers(SubtestRunState& st) {
        auto& w = st.w;
        const WorkloadSpec& spec = st.spec;
        const std::string& subtest_suite = st.subtest_suite;
        WorkloadResult& res = st.res;
        auto& prepared = st.prepared;
        auto& target_cores = st.target_cores;
        auto& aff_mtx = st.aff_mtx;
        auto& mt_pin_attempted = st.mt_pin_attempted;
        auto& mt_all_pins_ok = st.mt_all_pins_ok;
        auto& worker_pin_fn = st.worker_pin_fn;
        // Target core(s) and affinity setup (CPU and CPU stress; never fabricate cores).
        worker_pin_fn = [&](std::int32_t core,
                                 std::uint32_t& cpu_before,
                                 std::uint32_t& cpu_after,
                                 bool& pin_ok,
                                 StructuredError& pin_err) {
            pin_ok = false;
            bool pin_sup = false;
            if (hooks.pin_current_thread) {
                const PinResult pr = hooks.pin_current_thread(core);
                pin_sup = pr.pin_supported;
                pin_ok = pr.succeeded;
                if (pr.pin_supported && !pr.succeeded) {
                    pin_err = StructuredError{
                        "horizon_svc",
                        pr.raw_result != 0U ? platform::format_hex32(pr.raw_result) : "AFFINITY_FAILED",
                        pr.error_reason,
                        spec.test_id,
                    };
                    std::lock_guard<std::mutex> lk(aff_mtx);
                    res.affinity.pin_supported = true;
                    res.affinity.pin_succeeded = false;
                    if (!res.affinity.error.has_value()) {
                        res.affinity.error = pin_err;
                    }
                }
            }
            const std::optional<std::uint32_t> obs_cpu =
                hooks.current_processor_id ? hooks.current_processor_id() : std::nullopt;
            cpu_before = obs_cpu.value_or(0U);
            cpu_after = cpu_before;
            std::lock_guard<std::mutex> lk(aff_mtx);
            mt_pin_attempted = true;
            if (pin_sup) {
                res.affinity.pin_supported = true;
            }
            if (!pin_ok) {
                mt_all_pins_ok = false;
            }
            if (spec.thread_count > 1U) {
                res.affinity.pin_succeeded = mt_pin_attempted && mt_all_pins_ok;
            }
            if (obs_cpu.has_value()) {
                push_unique_u32(res.affinity.observed_cores, *obs_cpu);
                if (!is_core_permitted(permitted_cores, *obs_cpu) ||
                    (pin_ok && static_cast<std::int32_t>(*obs_cpu) != core)) {
                    res.affinity.migrated = true;
                }
            }
        };

        if (subtest_suite == "cpu" ||
            (subtest_suite == "stress" && spec.backend != "vulkan_ouncevk")) {
            for (std::uint32_t t = 0; t < spec.thread_count; ++t) {
                target_cores.push_back(permitted_cores[t % permitted_cores.size()]);
            }
            res.affinity.pin_requested = true;
            res.affinity.target_cores = target_cores;
            record_single_thread_affinity(st);
            {
                std::string setup_err;
                if (!maybe_setup_workers(
                        w, *prepared, target_cores, worker_pin_fn, hooks.current_processor_id, setup_err)) {
                    res.status = SubtestStatus::Failed;
                    res.comparable = false;
                    res.error = StructuredError{
                        "runner",
                        "WORKER_SETUP_FAILED",
                        setup_err.empty() ? "Failed to setup persistent CPU workers" : setup_err,
                        spec.test_id,
                    };
                    rep.errors.push_back(*res.error);
                    rep.results.push_back(std::move(res));
                    ++failed_or_skipped_subtests;
                    completed_steps += spec.warmup_count + spec.sample_count;
                    return PhaseOutcome::EndIteration;
                }
            }
        }
        return PhaseOutcome::Proceed;
    }
