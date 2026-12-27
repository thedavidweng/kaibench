    void prepare_storage_and_suite() {
        rep.started_at_ns = hooks.now_ns();
        rep.finished_at_ns = rep.started_at_ns;
        std::shared_ptr<gpu::IGpuBackend> suite_gpu_backend = hooks.gpu_backend;
        if (hooks.prepare_gpu_phase && !suite_gpu_backend) {
            deferred_gpu = std::make_shared<DeferredGpuBackend>();
            suite_gpu_backend = deferred_gpu;
        }
        storage_opts.now_ns = hooks.now_ns;
        const bool isolate_storage_run =
            hooks.storage_temp_dir.empty() &&
            (config.suite == "storage" || config.suite == "storage_sweep");
        if (isolate_storage_run) {
            const std::string storage_root = default_storage_temp_directory(config.report_dir);
            const StorageCleanupReport stale = cleanup_stale_storage_runs(storage_root);
            for (const auto& err : stale.errors) {
                rep.errors.push_back(err);
            }
            storage_opts.run_id = sanitize_storage_run_id(rep.run_id);
            storage_opts.temp_dir = storage_root + "/run-" + storage_opts.run_id;
        } else {
            storage_opts.temp_dir = hooks.storage_temp_dir.empty()
                                        ? default_storage_temp_directory(config.report_dir)
                                        : hooks.storage_temp_dir;
        }
        suite =
            hooks.build_suite
                ? hooks.build_suite(config.profile, permitted_cores)
                : build_suite_for_config(
                      config.suite, config.profile, permitted_cores, suite_gpu_backend, storage_opts);

        rep.environment = build_environment_info(initial_probes, permitted_cores);
        append_probe_errors(initial_probes, rep.errors);

        for (auto& w : suite) {
            total_steps += w.spec.warmup_count +
                           (w.spec.stress_meta.has_value() ? 100U : w.spec.sample_count);
        }
        rep.results.reserve(suite.size());
    }
