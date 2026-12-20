    PhaseOutcome run_stress_measurement(SubtestRunState& st) {
        auto& w = st.w;
        const WorkloadSpec& spec = st.spec;
        WorkloadResult& res = st.res;
        auto& prepared = st.prepared;
        auto& target_cores = st.target_cores;
        auto& worker_pin_fn = st.worker_pin_fn;
        auto& sm = *res.stress_meta;
        sm.thermal_sensor_monitored = false;
        const std::uint64_t target_duration_ns =
            hooks.stress_duration_ns_override.value_or(
                static_cast<std::uint64_t>(sm.preset_seconds) * 1'000'000'000ULL);
        const std::uint64_t sample_interval_ns = std::max<std::uint64_t>(
            1ULL,
            hooks.stress_sample_interval_ns_override.value_or(
                static_cast<std::uint64_t>(sm.sample_interval_ms) * 1'000'000ULL));
        if (hooks.stress_sample_interval_ns_override.has_value()) {
            sm.sample_interval_ms = static_cast<std::uint32_t>(
                std::max<std::uint64_t>(1ULL, sample_interval_ns / 1'000'000ULL));
        }

        auto observe_probe_extremes = [&](const platform::SystemProbeSnapshot& ps) {
            if (ps.soc_temp_mc.ok()) {
                sm.peak_soc_temp_mc = sm.peak_soc_temp_mc.has_value()
                                          ? std::max(*sm.peak_soc_temp_mc, *ps.soc_temp_mc.value)
                                          : *ps.soc_temp_mc.value;
            }
            if (ps.pcb_temp_mc.ok()) {
                sm.peak_pcb_temp_mc = sm.peak_pcb_temp_mc.has_value()
                                          ? std::max(*sm.peak_pcb_temp_mc, *ps.pcb_temp_mc.value)
                                          : *ps.pcb_temp_mc.value;
            }
            if (ps.cpu_clock_hz.ok()) {
                const auto v = *ps.cpu_clock_hz.value;
                sm.min_cpu_clock_hz =
                    sm.min_cpu_clock_hz.has_value() ? std::min(*sm.min_cpu_clock_hz, v) : v;
                sm.max_cpu_clock_hz =
                    sm.max_cpu_clock_hz.has_value() ? std::max(*sm.max_cpu_clock_hz, v) : v;
            }
            if (ps.gpu_clock_hz.ok()) {
                const auto v = *ps.gpu_clock_hz.value;
                sm.min_gpu_clock_hz =
                    sm.min_gpu_clock_hz.has_value() ? std::min(*sm.min_gpu_clock_hz, v) : v;
                sm.max_gpu_clock_hz =
                    sm.max_gpu_clock_hz.has_value() ? std::max(*sm.max_gpu_clock_hz, v) : v;
            }
        };
        observe_probe_extremes(initial_probes);

        const std::uint32_t base_completed_steps = completed_steps;
        const std::uint64_t stress_t0_ns = hooks.now_ns();
        std::uint64_t next_sample_ns = std::min(sample_interval_ns, target_duration_ns);
        std::uint64_t window_work = 0ULL;
        std::uint64_t window_measured_ns = 0ULL;
        std::uint64_t total_work_accum = 0ULL;

        bool thermal_abort = false;
        StructuredError thermal_err{};
        auto record_telemetry_window = [&](std::uint64_t elapsed_ns) -> bool {
            const platform::SystemProbeSnapshot snap_now =
                hooks.refresh_probes ? hooks.refresh_probes() : initial_probes;
            observe_probe_extremes(snap_now);

            const auto post_op = snap_now.operation_mode.ok()
                                     ? *snap_now.operation_mode.value
                                     : platform::OperationMode::Unknown;
            const auto post_pm = snap_now.performance_mode.ok()
                                     ? *snap_now.performance_mode.value
                                     : platform::PerformanceMode::Unknown;
            if (post_op != rep.environment.operation_mode) {
                rep.environment.environment_changed = true;
            }
            if (post_pm != rep.environment.performance_mode) {
                rep.environment.environment_changed = true;
            }

            if (window_measured_ns > 0ULL && window_work > 0ULL) {
                const auto val = compute_metric_value(window_work, window_measured_ns, spec.unit);
                if (val.has_value()) {
                    res.raw_samples.push_back(SampleRecord{
                        window_measured_ns, val, std::nullopt, std::nullopt, std::nullopt,
                        std::nullopt, std::nullopt, {}});
                    StressTelemetryPoint pt{};
                    pt.elapsed_ms = elapsed_ns / 1'000'000ULL;
                    pt.throughput_value = *val;
                    if (snap_now.soc_temp_mc.ok()) pt.soc_temp_mc = *snap_now.soc_temp_mc.value;
                    if (snap_now.pcb_temp_mc.ok()) pt.pcb_temp_mc = *snap_now.pcb_temp_mc.value;
                    if (snap_now.cpu_clock_hz.ok()) pt.cpu_clock_hz = *snap_now.cpu_clock_hz.value;
                    if (snap_now.gpu_clock_hz.ok()) pt.gpu_clock_hz = *snap_now.gpu_clock_hz.value;
                    if (snap_now.emc_clock_hz.ok()) pt.emc_clock_hz = *snap_now.emc_clock_hz.value;
                    sm.time_series.push_back(pt);
                }
                window_work = 0ULL;
                window_measured_ns = 0ULL;
            }

            const ThermalAbortDecision decision = evaluate_stress_thermal_abort(snap_now);
            if (decision.kind == ThermalAbortKind::SensorLost) {
                sm.thermal_sensor_monitored = false;
            }
            if (decision.kind != ThermalAbortKind::None) {
                thermal_err = decision.error;
                return true;
            }
            return false;
        };

        {
            const platform::SystemProbeSnapshot live =
                hooks.refresh_probes ? hooks.refresh_probes() : initial_probes;
            observe_probe_extremes(live);
            const ThermalAbortDecision decision = evaluate_stress_thermal_abort(live);
            sm.thermal_sensor_monitored = decision.kind != ThermalAbortKind::SensorLost;
            if (decision.kind != ThermalAbortKind::None) {
                thermal_abort = true;
                thermal_err = decision.error;
            }
        }

        bool stress_failed = false;
        bool stress_unsupported = false;
        bool stress_insufficient_mem = false;
        StructuredError stress_err{};
        constexpr std::uint64_t kMaxStressSlicesSafetyCap = 1'000'000ULL;

        for (std::uint64_t slice_idx = 0ULL;
             !thermal_abort && slice_idx < kMaxStressSlicesSafetyCap;
             ++slice_idx) {
            if (cancel_requested.load(std::memory_order_acquire)) {
                cancelled = true;
                break;
            }
            const std::uint64_t now_before = hooks.now_ns();
            const std::uint64_t elapsed_before =
                (now_before > stress_t0_ns) ? (now_before - stress_t0_ns) : 0ULL;
            if (elapsed_before >= target_duration_ns && slice_idx > 0ULL) {
                break;
            }

            const std::uint32_t pct_steps =
                (target_duration_ns > 0ULL)
                    ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                          99ULL, (elapsed_before * 100ULL) / target_duration_ns))
                    : 0U;
            completed_steps = base_completed_steps + pct_steps;
            const std::uint64_t elapsed_s = elapsed_before / 1'000'000'000ULL;
            const std::uint64_t target_s =
                std::max<std::uint64_t>(1ULL, target_duration_ns / 1'000'000'000ULL);
            std::string detail =
                std::to_string(elapsed_s) + "s / " + std::to_string(target_s) + "s";
            if (!sm.time_series.empty() && sm.time_series.back().soc_temp_mc.has_value()) {
                detail += " · SoC " + platform::format_temp_mc(*sm.time_series.back().soc_temp_mc);
            }
            set_progress(RunnerState::Measure,
                         &spec,
                         completed_steps,
                         static_cast<std::uint32_t>(sm.time_series.size() + 1U),
                         std::move(detail));

            std::uint64_t t0 = 0ULL;
            std::uint64_t t1 = 0ULL;
            SliceExecution exec{};
            {
                std::lock_guard presentation_lock(presentation_mutex);
                TimedSliceGuard slice_guard(in_timed_slice);
                t0 = hooks.now_ns();
                exec = w.run_slice(*prepared, target_cores, worker_pin_fn, cancel_requested);
                t1 = hooks.now_ns();
            }

            if (cancel_requested.load(std::memory_order_acquire)) {
                cancelled = true;
                break;
            }
            if (!exec.ok) {
                const SliceFailureClassification failure =
                    classify_slice_failure(exec, "Stress slice failed", spec.test_id);
                stress_insufficient_mem = failure.insufficient_memory;
                stress_unsupported = failure.unsupported;
                stress_failed = failure.failed;
                stress_err = failure.error;
                if (exec.abort_suite) {
                    suite_aborted = true;
                    suite_abort_error = stress_err;
                }
                break;
            }

            const std::uint64_t raw_dt_ns =
                exec.measured_duration_ns.has_value()
                    ? *exec.measured_duration_ns
                    : ((t1 > t0) ? (t1 - t0) : 0ULL);
            if (raw_dt_ns == 0ULL) {
                stress_failed = true;
                stress_err = {"runner", "INVALID_DURATION", "Zero stress slice duration", spec.test_id};
                break;
            }
            if (!exec.timing_method.empty()) {
                res.timing_method = exec.timing_method;
            }
            res.validation = w.validate ? w.validate(*prepared, exec)
                                        : ValidationReport{true, true, "", "", "No validator"};
            if (!res.validation.passed) {
                break;
            }

            window_work += exec.work_completed;
            window_measured_ns += raw_dt_ns;
            total_work_accum += exec.work_completed;

            const std::uint64_t now_after = hooks.now_ns();
            const std::uint64_t elapsed_after =
                (now_after > stress_t0_ns) ? (now_after - stress_t0_ns) : raw_dt_ns;
            if (elapsed_after >= next_sample_ns || elapsed_after >= target_duration_ns) {
                if (record_telemetry_window(elapsed_after)) {
                    thermal_abort = true;
                    break;
                }
                next_sample_ns =
                    ((elapsed_after / sample_interval_ns) + 1ULL) * sample_interval_ns;
            }
            if (elapsed_after >= target_duration_ns) {
                break;
            }
        }

        const std::uint64_t end_ns = hooks.now_ns();
        const std::uint64_t total_elapsed_ns =
            (end_ns > stress_t0_ns) ? (end_ns - stress_t0_ns) : window_measured_ns;
        if (!thermal_abort && window_measured_ns > 0ULL && window_work > 0ULL &&
            res.validation.passed && !stress_failed && !stress_unsupported &&
            !stress_insufficient_mem) {
            if (record_telemetry_window(total_elapsed_ns)) {
                thermal_abort = true;
            }
        }

        if (!sm.time_series.empty()) {
            sm.initial_throughput = sm.time_series.front().throughput_value;
            sm.final_throughput = sm.time_series.back().throughput_value;
            if (*sm.initial_throughput > 0.0) {
                sm.sustained_ratio = *sm.final_throughput / *sm.initial_throughput;
            }
        }

        res.metrics = aggregate_samples(
            res.raw_samples, total_work_accum, spec.work_unit, spec.unit, spec.warmup_count);
        completed_steps = base_completed_steps + 100U;

        if (cancelled) {
            res.status = SubtestStatus::Cancelled;
            res.comparable = false;
            res.error = StructuredError{
                "runner", "CANCELLED", "Cancelled during sustained stress test", spec.test_id};
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            return PhaseOutcome::BreakSuite;
        }
        if (thermal_abort) {
            res.status = SubtestStatus::ThermalAbort;
            res.comparable = false;
            res.error = thermal_err;
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            ++failed_or_skipped_subtests;
            thermal_aborted_run = true;
            return PhaseOutcome::BreakSuite;
        }
        if (stress_insufficient_mem || stress_unsupported || stress_failed) {
            res.status = stress_insufficient_mem
                             ? SubtestStatus::SkippedInsufficientMemory
                             : (stress_unsupported ? SubtestStatus::Unsupported
                                                   : SubtestStatus::Failed);
            res.comparable = false;
            res.error = stress_err;
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            ++failed_or_skipped_subtests;
            return PhaseOutcome::EndIteration;
        }
        if (!res.validation.passed) {
            res.status = SubtestStatus::Failed;
            res.comparable = false;
            res.error = StructuredError{
                "validation",
                "VALIDATION_MISMATCH",
                res.validation.detail.empty() ? "Stress checksum validation failed"
                                              : res.validation.detail,
                spec.test_id,
            };
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            ++failed_or_skipped_subtests;
            return PhaseOutcome::EndIteration;
        }
        res.status = SubtestStatus::Completed;
        res.comparable = !rep.environment.environment_changed;
        ++completed_subtests;
        rep.results.push_back(std::move(res));
        return PhaseOutcome::EndIteration;
    }
