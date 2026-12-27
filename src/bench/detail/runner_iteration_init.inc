    void initialize_iteration(SubtestRunState& st) {
        st.subtest_suite =
            st.spec.suite.empty() ? (config.suite.empty() ? "cpu" : config.suite) : st.spec.suite;
        st.subtest_env_affected = false;
        env_tracker.poll(hooks,
                         /*prefer_full_refresh=*/true,
                         "before",
                         st.spec.test_id,
                         rep.environment,
                         latest_refreshed_snap,
                         st.subtest_env_affected);

        const platform::SystemProbeSnapshot& active_snap =
            latest_refreshed_snap.has_value() ? *latest_refreshed_snap : initial_probes;
        st.available_mem =
            hooks.override_available_bytes.has_value()
                ? hooks.override_available_bytes
                : compute_available_memory_bytes_for_suite(active_snap, st.subtest_suite);
    }
