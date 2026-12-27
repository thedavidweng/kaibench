    PhaseOutcome run_warmup_slices(SubtestRunState& st) {
        auto& w = st.w;
        const WorkloadSpec& spec = st.spec;
        WorkloadResult& res = st.res;
        auto& prepared = st.prepared;
        auto& target_cores = st.target_cores;
        auto& worker_pin_fn = st.worker_pin_fn;
        bool& subtest_env_affected = st.subtest_env_affected;
        // Warmup slices
        bool warmup_failed = false;
        bool warmup_unsupported = false;
        bool warmup_insufficient_mem = false;
        StructuredError warmup_err{};
        for (std::uint32_t wu = 0; wu < spec.warmup_count; ++wu) {
            if (cancel_requested.load(std::memory_order_acquire)) {
                cancelled = true;
                break;
            }
            env_tracker.poll(hooks, false, "warmup", spec.test_id, rep.environment, unused_snap, subtest_env_affected);
            set_progress(RunnerState::Warmup,
                         &spec,
                         completed_steps,
                         0U,
                         i18n::tr_fmt(i18n::Str::RunWarmup, {std::to_string(wu + 1U), std::to_string(spec.warmup_count)}));
            SliceExecution wu_exec{};
            {
                std::lock_guard presentation_lock(presentation_mutex);
                TimedSliceGuard slice_guard(in_timed_slice);
                wu_exec = w.run_slice(*prepared, target_cores, worker_pin_fn, cancel_requested);
            }
            if (!wu_exec.ok) {
                if (cancel_requested.load(std::memory_order_acquire)) {
                    cancelled = true;
                    break;
                }
                const SliceFailureClassification failure =
                    classify_slice_failure(wu_exec, "Warmup slice failed", spec.test_id);
                apply_slice_memory_observation(wu_exec, res);
                warmup_insufficient_mem = failure.insufficient_memory;
                warmup_unsupported = failure.unsupported;
                warmup_failed = failure.failed;
                warmup_err = failure.error;
                if (wu_exec.abort_suite) {
                    suite_aborted = true;
                    suite_abort_error = warmup_err;
                }
                break;
            }
            ++completed_steps;
        }

        if (cancelled || cancel_requested.load(std::memory_order_acquire)) {
            cancelled = true;
            res.status = SubtestStatus::Cancelled;
            res.comparable = false;
            res.error = StructuredError{"runner", "CANCELLED", "Cancelled during warmup", spec.test_id};
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            return PhaseOutcome::BreakSuite;
        }

        if (warmup_insufficient_mem || warmup_unsupported || warmup_failed) {
            res.status = warmup_insufficient_mem
                             ? SubtestStatus::SkippedInsufficientMemory
                             : (warmup_unsupported ? SubtestStatus::Unsupported : SubtestStatus::Failed);
            res.comparable = false;
            res.error = warmup_err;
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            ++failed_or_skipped_subtests;
            completed_steps += spec.sample_count;
            return PhaseOutcome::EndIteration;
        }
        return PhaseOutcome::Proceed;
    }
