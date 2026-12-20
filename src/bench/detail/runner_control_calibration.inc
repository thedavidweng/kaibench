    PhaseOutcome run_control_calibration(SubtestRunState& st) {
        auto& w = st.w;
        const WorkloadSpec& spec = st.spec;
        WorkloadResult& res = st.res;
        auto& prepared = st.prepared;
        if (!w.run_control_slice) {
            return PhaseOutcome::Proceed;
        }
        std::vector<std::uint64_t> ctrl_durs;
        ctrl_durs.reserve(3U);
        for (int ct = 0; ct < 3; ++ct) {
            if (cancel_requested.load(std::memory_order_acquire)) {
                cancelled = true;
                break;
            }
            std::uint64_t tc0 = 0ULL;
            std::uint64_t tc1 = 0ULL;
            {
                std::lock_guard presentation_lock(presentation_mutex);
                TimedSliceGuard slice_guard(in_timed_slice);
                tc0 = hooks.now_ns();
                const ControlSliceResult control = w.run_control_slice(*prepared);
                tc1 = hooks.now_ns();
                const std::uint64_t measured_ns = (tc1 > tc0) ? (tc1 - tc0) : 0ULL;
                if (control.measured_work_completed == 0ULL ||
                    control.logical_work_completed < control.measured_work_completed) {
                    ctrl_durs.push_back(measured_ns);
                } else if (control.logical_work_completed == control.measured_work_completed) {
                    ctrl_durs.push_back(measured_ns);
                } else {
                    ctrl_durs.push_back(
                        (measured_ns * control.logical_work_completed +
                         control.measured_work_completed / 2ULL) /
                        control.measured_work_completed);
                }
            }
        }
        if (cancelled) {
            res.status = SubtestStatus::Cancelled;
            res.comparable = false;
            res.error = StructuredError{"runner", "CANCELLED", "Cancelled during calibration", spec.test_id};
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            return PhaseOutcome::BreakSuite;
        }
        std::sort(ctrl_durs.begin(), ctrl_durs.end());
        st.control_loop_ns = ctrl_durs[ctrl_durs.size() / 2U];
        st.has_control_calibration = true;
        return PhaseOutcome::Proceed;
    }
