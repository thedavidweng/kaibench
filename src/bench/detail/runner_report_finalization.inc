    void finalize_run() {
        // Compute multi-core scaling ratios relative to verified compatible 1T baseline in the same scaling group
        std::map<std::string, const WorkloadResult*> baseline_1t;
        for (std::size_t i = 0; i < suite.size() && i < rep.results.size(); ++i) {
            if (!suite[i].spec.scaling_group.empty() && rep.results[i].thread_count == 1U &&
                is_affinity_verified_for_scaling(rep.results[i]) &&
                rep.results[i].metrics.median_value.has_value() &&
                *rep.results[i].metrics.median_value > 0.0) {
                baseline_1t[suite[i].spec.scaling_group] = &rep.results[i];
            }
        }
        for (std::size_t i = 0; i < suite.size() && i < rep.results.size(); ++i) {
            if (!suite[i].spec.scaling_group.empty() &&
                is_affinity_verified_for_scaling(rep.results[i]) &&
                rep.results[i].metrics.median_value.has_value()) {
                const auto it = baseline_1t.find(suite[i].spec.scaling_group);
                if (it != baseline_1t.end() &&
                    are_scaling_compatible(*it->second, rep.results[i]) &&
                    *it->second->metrics.median_value > 0.0) {
                    rep.results[i].scaling_ratio =
                        *rep.results[i].metrics.median_value / *it->second->metrics.median_value;
                }
            }
        }

        // Infer memory cache/DRAM transitions separately from raw observations
        {
            std::vector<LatencySweepPoint> sweep_points;
            for (const auto& r : rep.results) {
                if (r.suite == "memory" && r.memory_meta.has_value() &&
                    r.memory_meta->access_pattern == "dependent_random_chase") {
                    sweep_points.push_back(LatencySweepPoint{
                        r.memory_meta->working_set_bytes,
                        r.metrics.median_value.value_or(0.0),
                        r.status,
                    });
                }
            }
            if (!sweep_points.empty()) {
                rep.inferences = infer_cache_transitions(sweep_points);
            }
        }

        // Post-run environment change check (catches any change after the final subtest)
        {
            bool post_affected = false;
            env_tracker.poll(hooks, false, "post_run", rep.suite, rep.environment, unused_snap, post_affected);
        }

        rep.finished_at_ns = hooks.now_ns();

        if (cancelled || cancel_requested.load(std::memory_order_acquire)) {
            rep.status = RunStatus::Cancelled;
        } else if (thermal_aborted_run && completed_subtests > 0U) {
            rep.status = RunStatus::Partial;
        } else if (completed_subtests > 0U && failed_or_skipped_subtests == 0U) {
            rep.status = RunStatus::Completed;
        } else if (completed_subtests > 0U) {
            rep.status = RunStatus::Partial;
        } else {
            // A thermal stop with no completed subtest stays Failed so the saved JSON
            // remains a valid v1 report. The subtest status is THERMAL_ABORT.
            rep.status = RunStatus::Failed;
        }
    }

    void run() {
        prepare_storage_and_suite();
        for (auto& workload : suite) {
            if (execute_workload(workload) == IterationControl::Stop) {
                break;
            }
        }
        finalize_run();
    }
