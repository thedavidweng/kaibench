    PhaseOutcome run_preflight_checks(SubtestRunState& st) {
        auto& w = st.w;
        const WorkloadSpec& spec = st.spec;
        const std::string& subtest_suite = st.subtest_suite;
        const std::optional<std::uint64_t>& available_mem = st.available_mem;
        WorkloadResult& res = st.res;
        auto& prepared = st.prepared;
        if (subtest_suite == "cpu" && permitted_cores.empty()) {
            const bool mask_unsup =
                (initial_probes.allowed_core_mask.status == platform::ProbeStatus::Unsupported);
            res.status = mask_unsup ? SubtestStatus::Unsupported : SubtestStatus::Failed;
            res.comparable = false;
            res.affinity.pin_requested = true;
            res.affinity.pin_supported = false;
            res.affinity.pin_succeeded = false;
            res.affinity.verified = false;
            res.affinity.error = StructuredError{
                "horizon_svc",
                initial_probes.allowed_core_mask.raw_result != 0U
                    ? platform::format_hex32(initial_probes.allowed_core_mask.raw_result)
                    : "CORE_MASK_UNAVAILABLE",
                "Allowed core mask unavailable; refusing to fabricate core 0",
                spec.test_id,
            };
            res.error = res.affinity.error;
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            ++failed_or_skipped_subtests;
            completed_steps += spec.warmup_count + spec.sample_count;
            return PhaseOutcome::EndIteration;
        }

        // Low-memory preflight check
        if (available_mem.has_value()) {
            const std::uint64_t safe_ceiling =
                (*available_mem > hooks.safety_margin_bytes)
                    ? (*available_mem - hooks.safety_margin_bytes)
                    : 0ULL;
            if (spec.required_bytes > safe_ceiling) {
                res.status = SubtestStatus::SkippedInsufficientMemory;
                res.comparable = false;
                res.error = StructuredError{
                    "runner",
                    "SKIPPED_INSUFFICIENT_MEMORY",
                    "Required " + std::to_string(spec.required_bytes) +
                        " bytes exceeds safe ceiling (" + std::to_string(safe_ceiling) +
                        " bytes; available=" + std::to_string(*available_mem) + ")",
                    spec.test_id,
                };
                rep.errors.push_back(*res.error);
                rep.results.push_back(std::move(res));
                ++failed_or_skipped_subtests;
                completed_steps += spec.warmup_count + spec.sample_count;
                return PhaseOutcome::EndIteration;
            }
        }

        // Storage free-space preflight check (dataset + 512 MiB safety reserve; never shrink)
        if (res.storage_meta.has_value()) {
            std::optional<std::uint64_t> avail_storage = hooks.override_available_storage_bytes;
            if (!avail_storage.has_value()) {
                const auto vol = query_storage_volume_space(storage_opts.temp_dir);
                if (vol.ok) {
                    avail_storage = vol.free_bytes;
                } else if (initial_probes.sd_free_bytes.ok()) {
                    avail_storage = *initial_probes.sd_free_bytes.value;
                }
            }
            res.storage_meta->available_storage_bytes = avail_storage;
            if (avail_storage.has_value() &&
                *avail_storage < res.storage_meta->required_storage_bytes) {
                res.status = SubtestStatus::SkippedInsufficientStorage;
                res.comparable = false;
                res.required_bytes = res.storage_meta->required_storage_bytes;
                res.available_bytes = avail_storage;
                res.error = StructuredError{
                    "storage",
                    "SKIPPED_INSUFFICIENT_STORAGE",
                    "Required " + std::to_string(res.storage_meta->required_storage_bytes) +
                        " bytes (dataset + 512 MiB reserve) exceeds free volume space (" +
                        std::to_string(*avail_storage) + " bytes)",
                    spec.test_id,
                };
                rep.errors.push_back(*res.error);
                rep.results.push_back(std::move(res));
                ++failed_or_skipped_subtests;
                completed_steps += spec.warmup_count + spec.sample_count;
                return PhaseOutcome::EndIteration;
            }
        }

        // Prepare deterministic dataset outside timed windows
        std::string prep_err;
        try {
            if (w.prepare) prepared = w.prepare(prep_err);
        } catch (const std::exception& error) {
            prep_err = error.what();
        }
        if (!prepared) {
            res.status = SubtestStatus::Failed;
            res.comparable = false;
            res.error = StructuredError{
                "runner",
                "PREPARE_FAILED",
                prep_err.empty() ? "Failed to prepare workload dataset" : prep_err,
                spec.test_id,
            };
            rep.errors.push_back(*res.error);
            rep.results.push_back(std::move(res));
            ++failed_or_skipped_subtests;
            completed_steps += spec.warmup_count + spec.sample_count;
            return PhaseOutcome::EndIteration;
        }
        return PhaseOutcome::Proceed;
    }
