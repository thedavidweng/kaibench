void draw_progress_view(Canvas& canvas,
                        AppState& state,
                        const bench::RunnerProgress& prog) {
    using namespace palette;
    state.max_content_scroll = 0U;

    Str suite_name = Str::PageCpu;
    if (state.active_run_suite == "memory") {
        suite_name = Str::PageMemory;
    } else if (state.active_run_suite == "gpu") {
        suite_name = Str::PageGpu;
    } else if (state.active_run_suite == "storage") {
        suite_name = Str::PageStorage;
    } else if (state.active_run_suite == "storage_sweep") {
        suite_name = Str::SuiteStorageSweep;
    } else if (bench::is_stress_suite_id(state.active_run_suite)) {
        suite_name = Str::PageStressTest;
    } else if (state.active_run_suite == "host_profile") {
        suite_name = Str::PageHostProfile;
    } else if (state.active_run_suite == "full") {
        suite_name = Str::SuitePerformance;
    }
    draw_page_title(canvas,
                    tr_fmt(Str::RunningSuite, {tr(suite_name)}),
                    tr_fmt(Str::ProgressSubtitle, {profile_label(prog.profile)}));

    const Color indicator = prog.cancel_requested ? kWarning : kAccent;
    draw_status_row(canvas,
                    std::string(bench::runner_state_label(prog.state)) + ": " +
                        (prog.current_test_name.empty() ? prog.status_detail : prog.current_test_name),
                    indicator,
                    false);

    draw_tile(canvas, kContentX, 158, kContentW, 76);
    const std::uint32_t pct =
        (prog.total_steps > 0U)
            ? std::min<std::uint32_t>(100U, (prog.completed_steps * 100U) / prog.total_steps)
            : 0U;
    const std::string step_text =
        tr_fmt(Str::ProgressStep, {std::to_string(prog.completed_steps), std::to_string(prog.total_steps),
                                   std::to_string(pct), prog.status_detail});
    draw_text_clipped(canvas, kContentX + 12, 168, kContentW - 24, step_text, 10, kTextPrimary);

    constexpr std::int32_t kBarX = kContentX + 12;
    constexpr std::int32_t kBarW = kContentW - 24;
    constexpr std::int32_t kBarY = 194;
    constexpr std::int32_t kBarH = 6;
    canvas.fill_logical_rect(kBarX, kBarY, kBarW, kBarH, kListRule);
    const auto fill_w = static_cast<std::int32_t>((static_cast<std::int64_t>(kBarW) * pct) / 100);
    canvas.fill_logical_rect(kBarX, kBarY, fill_w, kBarH, indicator);

    if (prog.cancel_requested) {
        draw_text_clipped(canvas, kContentX + 12, 212, kContentW - 24, tr(Str::ProgressCancelRequested), 9,
                          kTextFaint);
    }

    draw_button(canvas,
                kContentX,
                246,
                kContentW,
                39,
                tr(prog.cancel_requested ? Str::ProgressCancelling : Str::HintCancelBenchmark),
                true,
                prog.cancel_requested ? kWarning : kTextPrimary,
                12);
}

void draw_overview_page(Canvas& canvas,
                        AppState& state,
                        const platform::SystemProbeSnapshot& snap,
                        const bench::BenchmarkReport* cpu_report,
                        const bench::BenchmarkReport* gpu_report) {
    using namespace palette;
    state.max_content_scroll = 0U;

    const std::string mode_str =
        snap.operation_mode.ok()
            ? platform::operation_mode_label(*snap.operation_mode.value)
            : tr(Str::ModeUnavailable);
    const std::string host = snap.program_id.ok()
                                 ? platform::format_hex64(*snap.program_id.value)
                                 : tr(Str::HostUnknown);
    draw_page_title(canvas,
                    tr(Str::OverviewTitle),
                    tr_fmt(Str::OverviewHostLine, {host, mode_str}) +
                        overview_scaling_suffix(canvas, snap));

    const bool known_context = (snap.launch_context.kind != platform::LaunchContextKind::Unknown);
    draw_status_row(canvas,
                    platform::launch_context_label(snap.launch_context.kind),
                    known_context ? kAccent : kWarning,
                    state.focus_zone == FocusZone::Content &&
                        state.overview_focus == OverviewFocusItem::ContextStrip);

    const auto cards = build_overview_metrics(cpu_report, gpu_report);
    for (std::size_t i = 0; i < cards.size(); ++i) {
        const std::int32_t card_x = kContentX + static_cast<std::int32_t>(i) * 151;
        draw_tile(canvas, card_x, 158, 141, 76);
        draw_text_clipped(canvas, card_x + 12, 166, 118, cards[i].title, 9, kTextSecondary);
        if (cards[i].measured) {
            draw_text_clipped(canvas, card_x + 12, 186, 118, cards[i].value, 14, kAccent);
        } else {
            draw_text(canvas, card_x + 12, 180, cards[i].value, 22, kTextPrimary);
        }
        draw_text_clipped(canvas, card_x + 12, 213, 118, cards[i].detail, 8, kTextSecondary);
    }
    const auto source = [](const bench::BenchmarkReport* report) {
        return report ? std::string(bench::run_profile_id(report->profile)) + " / " +
                            bench::run_status_id(report->status)
                      : tr(Str::NotTestedForHostMode);
    };
    draw_text_clipped(canvas, kContentX, 235, kContentW,
                      tr_fmt(Str::OverviewSources, {source(cpu_report), source(gpu_report)}),
                      8, kTextSecondary);

    draw_button(canvas,
                kContentX,
                246,
                300,
                39,
                tr(Str::ButtonRunPerformance),
                state.focus_zone == FocusZone::Content &&
                    state.overview_focus == OverviewFocusItem::BenchmarkCta,
                kAccent,
                10);
    draw_button(canvas, 485, 246, 133, 39, tr(Str::ButtonCompareSaved),
                state.focus_zone == FocusZone::Content &&
                    state.overview_focus == OverviewFocusItem::Compare,
                kTextPrimary, 10);

    if (!state.cta_notice.empty() && state.cta_notice.rfind(saved_notice_prefix(), 0U) != 0U) {
        draw_text_clipped(canvas, kContentX, 296, kContentW, state.cta_notice, 9, kWarning);
    } else {
        draw_text_clipped(canvas, kContentX, 296, kContentW,
                          tr_fmt(Str::OverviewNext, {profile_label(state.overview_profile)}), 9,
                          kTextSecondary);
    }
}
