    IterationControl execute_workload(CpuWorkloadOps& workload) {
        SubtestRunState st(workload);
        initialize_iteration(st);

        auto control_for = [](PhaseOutcome outcome) {
            return outcome == PhaseOutcome::BreakSuite ? IterationControl::Stop
                                                       : IterationControl::Next;
        };

        PhaseOutcome outcome = handle_pre_execution_gates(st);
        if (outcome != PhaseOutcome::Proceed) {
            return control_for(outcome);
        }

        set_progress(RunnerState::Preflight,
                     &st.spec,
                     completed_steps,
                     0U,
                     i18n::tr_fmt(i18n::Str::RunPreflightTest, {st.spec.display_name}));

        st.res = init_workload_result(
            st.spec, st.subtest_suite, hooks.timing_method, config.profile, st.available_mem);
        st.res.raw_samples.reserve(st.spec.sample_count);

        outcome = run_preflight_checks(st);
        if (outcome != PhaseOutcome::Proceed) {
            return control_for(outcome);
        }

        PreparedReleaseGuard release_guard{&workload, st.prepared.get(), &rep};

        outcome = setup_affinity_and_workers(st);
        if (outcome != PhaseOutcome::Proceed) {
            return control_for(outcome);
        }
        outcome = run_warmup_slices(st);
        if (outcome != PhaseOutcome::Proceed) {
            return control_for(outcome);
        }
        outcome = run_control_calibration(st);
        if (outcome != PhaseOutcome::Proceed) {
            return control_for(outcome);
        }
        if (st.res.stress_meta.has_value()) {
            return control_for(run_stress_measurement(st));
        }
        return control_for(run_standard_measurement(st));
    }
