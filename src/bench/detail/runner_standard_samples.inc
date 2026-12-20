    struct StandardSampleRunOutcome {
        bool failed{false};
        bool unsupported{false};
        bool insufficient_memory{false};
        StructuredError error{};
    };

    StandardSampleRunOutcome run_standard_samples(SubtestRunState& st) {
        auto& w = st.w;
        const WorkloadSpec& spec = st.spec;
        const std::string& subtest_suite = st.subtest_suite;
        WorkloadResult& res = st.res;
        auto& prepared = st.prepared;
        auto& target_cores = st.target_cores;
        auto& worker_pin_fn = st.worker_pin_fn;
        bool& subtest_env_affected = st.subtest_env_affected;
        auto& last_exec = st.last_exec;
        const bool has_control_calibration = st.has_control_calibration;
        const std::uint64_t control_loop_ns = st.control_loop_ns;
        StandardSampleRunOutcome outcome{};
        bool& slice_failed = outcome.failed;
        bool& slice_unsupported = outcome.unsupported;
        bool& slice_insufficient_mem = outcome.insufficient_memory;
        StructuredError& slice_err = outcome.error;
        for (std::uint32_t s = 0; s < spec.sample_count; ++s) {
            if (cancel_requested.load(std::memory_order_acquire)) {
                cancelled = true;
                break;
            }
            env_tracker.poll(hooks, false, "sample", spec.test_id, rep.environment, unused_snap, subtest_env_affected);
            set_progress(RunnerState::Measure,
                         &spec,
                         completed_steps,
                         s + 1U,
                         i18n::tr_fmt(i18n::Str::RunMeasuring,
                                      {std::to_string(s + 1U), std::to_string(spec.sample_count)}));

            const std::optional<std::uint32_t> cpu_b =
                (subtest_suite == "cpu" && hooks.current_processor_id)
                    ? hooks.current_processor_id()
                    : std::nullopt;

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

            const std::optional<std::uint32_t> cpu_a =
                (subtest_suite == "cpu" && hooks.current_processor_id)
                    ? hooks.current_processor_id()
                    : std::nullopt;

            if (subtest_suite == "cpu" && spec.thread_count == 1U) {
                if (cpu_b.has_value()) {
                    push_unique_u32(res.affinity.observed_cores, *cpu_b);
                    if (!is_core_permitted(permitted_cores, *cpu_b)) {
                        res.affinity.migrated = true;
                    }
                }
                if (cpu_a.has_value()) {
                    push_unique_u32(res.affinity.observed_cores, *cpu_a);
                    if (!is_core_permitted(permitted_cores, *cpu_a)) {
                        res.affinity.migrated = true;
                    }
                }
                if (cpu_b.has_value() && cpu_a.has_value() && *cpu_b != *cpu_a) {
                    res.affinity.migrated = true;
                }
                if (res.affinity.observed_cores.size() > 1U) {
                    res.affinity.migrated = true;
                }
                if (res.affinity.pin_succeeded && res.target_core.has_value()) {
                    if ((cpu_b.has_value() && static_cast<std::int32_t>(*cpu_b) != *res.target_core) ||
                        (cpu_a.has_value() && static_cast<std::int32_t>(*cpu_a) != *res.target_core)) {
                        res.affinity.migrated = true;
                    }
                }
            }

            if (cancel_requested.load(std::memory_order_acquire)) {
                cancelled = true;
                break;
            }
            if (!exec.ok) {
                const SliceFailureClassification failure =
                    classify_slice_failure(exec, "Workload slice failed", spec.test_id);
                apply_slice_memory_observation(exec, res);
                slice_insufficient_mem = failure.insufficient_memory;
                slice_unsupported = failure.unsupported;
                slice_failed = failure.failed;
                slice_err = failure.error;
                if (exec.abort_suite) {
                    suite_aborted = true;
                    suite_abort_error = slice_err;
                }
                break;
            }

            const std::uint64_t raw_dt_ns =
                exec.measured_duration_ns.has_value()
                    ? *exec.measured_duration_ns
                    : ((t1 > t0) ? (t1 - t0) : 0ULL);
            if (raw_dt_ns == 0ULL) {
                slice_failed = true;
                slice_err = {"runner", "INVALID_DURATION", "No positive measured duration", spec.test_id};
                break;
            }
            if (!exec.timing_method.empty()) {
                if (!res.raw_samples.empty() && res.timing_method != exec.timing_method) {
                    slice_failed = true;
                    slice_err = {"runner", "TIMING_METHOD_CHANGED", "Timing method changed between samples", spec.test_id};
                    break;
                }
                res.timing_method = exec.timing_method;
            }
            // Validate while the prepared output still belongs to this sample.
            set_progress(RunnerState::Validate, &spec, completed_steps, s + 1U, i18n::tr_fmt(i18n::Str::RunValidating, {spec.display_name}));
            res.validation = w.validate ? w.validate(*prepared, exec)
                                        : ValidationReport{true, true, "", "", "No validator"};
            if (!res.validation.passed) break;
            if (has_control_calibration) {
                if (raw_dt_ns <= control_loop_ns) {
                    slice_failed = true;
                    slice_err = {
                        "runner",
                        "INVALID_CALIBRATED_SAMPLE",
                        "Raw duration did not exceed calibrated control loop overhead",
                        spec.test_id,
                    };
                    break;
                }
                const std::uint64_t net_dt_ns = raw_dt_ns - control_loop_ns;
                const auto metric_val =
                    compute_latency_ns_per_step(raw_dt_ns, control_loop_ns, exec.work_completed);
                if (!metric_val.has_value() || !std::isfinite(*metric_val) || *metric_val <= 0.0) {
                    slice_failed = true;
                    slice_err = {
                        "runner",
                        "INVALID_CALIBRATED_SAMPLE",
                        "Calibrated pointer-chase metric is invalid or non-positive",
                        spec.test_id,
                    };
                    break;
                }
                SampleRecord sr{net_dt_ns, metric_val, cpu_b, cpu_a, raw_dt_ns, control_loop_ns, std::nullopt, {}};
                maybe_collect_worker_observations(exec, sr, res.affinity, permitted_cores);
                res.raw_samples.push_back(std::move(sr));
            } else {
                const auto metric_val = compute_metric_value(exec.work_completed, raw_dt_ns, spec.unit);
                SampleRecord sr{raw_dt_ns, metric_val, cpu_b, cpu_a, std::nullopt, std::nullopt,
                                exec.cpu_submit_ns, exec.frame_durations_ns};
                maybe_collect_worker_observations(exec, sr, res.affinity, permitted_cores);
                maybe_apply_graphics_sample_fields(exec, sr);
                res.raw_samples.push_back(std::move(sr));
            }
            last_exec = std::move(exec);
            ++completed_steps;
        }
        return outcome;
    }

    PhaseOutcome finalize_standard_result(SubtestRunState& st,
                                          const StandardSampleRunOutcome& outcome) {
        const WorkloadSpec& spec = st.spec;
        WorkloadResult& res = st.res;
        const bool has_control_calibration = st.has_control_calibration;
        const std::uint64_t control_loop_ns = st.control_loop_ns;
        const auto& last_exec = st.last_exec;
        bool& subtest_env_affected = st.subtest_env_affected;
        const bool slice_failed = outcome.failed;
        const bool slice_unsupported = outcome.unsupported;
        const bool slice_insufficient_mem = outcome.insufficient_memory;
        const StructuredError& slice_err = outcome.error;

        if (cancelled) {
            res.status = SubtestStatus::Cancelled;
            res.comparable = false;
            res.metrics = aggregate_samples(
                res.raw_samples, spec.work_count, spec.work_unit, spec.unit, spec.warmup_count);
            res.error = StructuredError{"runner", "CANCELLED", "Cancelled during measurement", spec.test_id};
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            return PhaseOutcome::BreakSuite;
        }

        if (slice_insufficient_mem || slice_unsupported || slice_failed) {
            res.status = slice_insufficient_mem
                             ? SubtestStatus::SkippedInsufficientMemory
                             : (slice_unsupported ? SubtestStatus::Unsupported : SubtestStatus::Failed);
            res.comparable = false;
            res.error = slice_err;
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            ++failed_or_skipped_subtests;
            return PhaseOutcome::EndIteration;
        }

        res.metrics = aggregate_samples(
            res.raw_samples, spec.work_count, spec.work_unit, spec.unit, spec.warmup_count);

        if (res.memory_meta.has_value()) {
            if (hooks.tick_freq_hz) {
                const std::uint64_t freq = hooks.tick_freq_hz();
                if (freq > 0ULL) {
                    res.memory_meta->min_timer_resolution_ns =
                        std::max<std::uint64_t>(1ULL, 1000000000ULL / freq);
                }
            }
            if (has_control_calibration) {
                res.memory_meta->control_loop_ns = control_loop_ns;
                res.memory_meta->net_median_batch_ns = res.metrics.median_duration_ns;
                std::vector<std::uint64_t> raw_durs;
                for (const auto& sr : res.raw_samples) {
                    if (sr.raw_duration_ns.has_value()) {
                        raw_durs.push_back(*sr.raw_duration_ns);
                    }
                }
                if (!raw_durs.empty()) {
                    std::sort(raw_durs.begin(), raw_durs.end());
                    const std::size_t rn = raw_durs.size();
                    res.memory_meta->raw_median_batch_ns =
                        (rn % 2U == 1U) ? raw_durs[rn / 2U]
                                        : (raw_durs[rn / 2U - 1U] + raw_durs[rn / 2U]) / 2ULL;
                }
            }
        }

        if (res.graphics_meta.has_value()) {
            if (!last_exec.color_format.empty()) {
                res.graphics_meta->color_format = last_exec.color_format;
            }
            if (!last_exec.depth_format.empty() && res.graphics_meta->depth_format != "NONE") {
                res.graphics_meta->depth_format = last_exec.depth_format;
            }
            std::vector<std::uint64_t> all_frames;
            std::vector<std::uint64_t> cpu_submits;
            std::uint64_t total_frame_gpu_ns = 0ULL;
            for (const auto& sr : res.raw_samples) {
                for (const std::uint64_t fns : sr.frame_durations_ns) {
                    all_frames.push_back(fns);
                    total_frame_gpu_ns += fns;
                }
                if (sr.cpu_submit_ns.has_value()) {
                    cpu_submits.push_back(*sr.cpu_submit_ns);
                }
            }
            res.graphics_meta->completed_frames = static_cast<std::uint64_t>(all_frames.size());
            res.graphics_meta->median_frame_ns = compute_percentile_u64(all_frames, 50.0);
            res.graphics_meta->p95_frame_ns = compute_percentile_u64(all_frames, 95.0);
            res.graphics_meta->p99_frame_ns = compute_percentile_u64(all_frames, 99.0);
            res.graphics_meta->gpu_exec_median_ns = res.graphics_meta->median_frame_ns;
            res.graphics_meta->cpu_submit_median_ns = compute_percentile_u64(cpu_submits, 50.0);
            if (res.graphics_meta->median_frame_ns.has_value()) {
                res.graphics_meta->median_frame_ms =
                    static_cast<double>(*res.graphics_meta->median_frame_ns) / 1e6;
            }
            if (!all_frames.empty() && total_frame_gpu_ns > 0ULL) {
                res.graphics_meta->mean_fps =
                    static_cast<double>(all_frames.size()) /
                    (static_cast<double>(total_frame_gpu_ns) * 1e-9);
            }
            maybe_apply_graphics_meta_fields(last_exec, res.raw_samples, res.timing_method, *res.graphics_meta);
        }

        if (res.storage_meta.has_value() && res.metrics.unit == "IOPS" &&
            res.metrics.median_value.has_value()) {
            res.storage_meta->throughput_mib_s =
                (*res.metrics.median_value * static_cast<double>(res.storage_meta->block_size_bytes)) /
                (1024.0 * 1024.0);
        }

        if (spec.thread_count > 1U && res.affinity.error.has_value()) {
            rep.errors.push_back(*res.affinity.error);
        }

        env_tracker.poll(hooks, false, "after", spec.test_id, rep.environment, unused_snap, subtest_env_affected);

        res.affinity.verified = (!permitted_cores.empty() &&
                                 res.affinity.pin_supported &&
                                 res.affinity.pin_succeeded &&
                                 !res.affinity.migrated &&
                                 !res.affinity.observed_cores.empty());
        const bool affinity_unverified_failure =
            (res.affinity.pin_requested &&
             ((res.affinity.pin_supported && !res.affinity.pin_succeeded) || res.affinity.migrated));

        if (!res.validation.passed) {
            res.status = SubtestStatus::Failed;
            res.comparable = false;
            res.error = StructuredError{
                "validation",
                "VALIDATION_MISMATCH",
                res.validation.detail.empty() ? "Output checksum validation failed" : res.validation.detail,
                spec.test_id,
            };
            rep.errors.push_back(*res.error);
            ++failed_or_skipped_subtests;
        } else if (res.metrics.sample_count == 0U || !res.metrics.median_value.has_value() ||
                   !std::isfinite(*res.metrics.median_value)) {
            res.status = SubtestStatus::Failed;
            res.comparable = false;
            res.error = StructuredError{
                "runner",
                "NO_VALID_SAMPLES",
                "Subtest completed with zero valid finite samples",
                spec.test_id,
            };
            rep.errors.push_back(*res.error);
            ++failed_or_skipped_subtests;
        } else {
            res.status = SubtestStatus::Completed;
            res.comparable = !subtest_env_affected && !affinity_unverified_failure;
            ++completed_subtests;
        }

        rep.results.push_back(std::move(res));
        return PhaseOutcome::EndIteration;
    }

    PhaseOutcome run_standard_measurement(SubtestRunState& st) {
        const StandardSampleRunOutcome outcome = run_standard_samples(st);
        return finalize_standard_result(st, outcome);
    }
