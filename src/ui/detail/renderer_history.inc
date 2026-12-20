const report::SavedReportEntry* find_saved_entry(
    const std::vector<report::SavedReportEntry>& entries,
    const std::string& run_id) {
    if (run_id.empty()) {
        return nullptr;
    }
    for (const auto& e : entries) {
        if (e.report.run_id == run_id) {
            return &e;
        }
    }
    return nullptr;
}

void draw_history_page(Canvas& canvas,
                       AppState& state,
                       const std::vector<report::SavedReportEntry>* history_entries) {
    using namespace palette;

    std::vector<report::SavedReportEntry> empty_entries;
    const auto& entries = (history_entries != nullptr) ? *history_entries : empty_entries;

    if (state.history_view_mode == HistoryViewMode::Compare) {
        const auto* ent_a = find_saved_entry(entries, state.selected_run_a_id);
        const auto* ent_b = find_saved_entry(entries, state.selected_run_b_id);
        if (ent_a != nullptr && ent_b != nullptr) {
            const report::ReportComparison cmp =
                report::compare_reports(ent_a->report, ent_b->report);
            const std::vector<InfoRow> rows = build_comparison_rows(cmp);
            state.max_content_scroll =
                rows.size() > kMaxVisibleCompareRows ? (rows.size() - kMaxVisibleCompareRows) : 0U;
            state.content_scroll = std::min(state.content_scroll, state.max_content_scroll);

            draw_page_title(canvas, tr(Str::CompareTitle),
                            "A " + ent_a->display_datetime + " / B " + ent_b->display_datetime);
            draw_button(canvas, 528, 62, 90, 22, tr(Str::HintBack), false, kTextPrimary, 9);

            const bool warn_dot =
                cmp.context.has_partial_or_cancelled_run ||
                cmp.context.experiment_class == report::ComparisonExperimentClass::UncontrolledDifferences ||
                cmp.context.experiment_class ==
                    report::ComparisonExperimentClass::CrossContextWithUncontrolledDiffs;
            const auto host_id = [](const bench::BenchmarkReport& report) {
                return report.probes.program_id.ok()
                           ? platform::format_hex64(*report.probes.program_id.value) : tr(Str::ValUnknown);
            };
            draw_status_row(canvas, "A " + host_id(ent_a->report) + " / B " + host_id(ent_b->report),
                            warn_dot ? kWarning : kAccent, false);
            const std::size_t count = std::min(kMaxVisibleCompareRows, rows.size() - state.content_scroll);
            for (std::size_t i = 0; i < count; ++i) {
                const auto& row = rows[state.content_scroll + i];
                const auto y = 154 + static_cast<std::int32_t>(i) * kInfoRowStep;
                draw_hline(canvas, kContentX, y, kContentW, kListRule);
                draw_text_clipped(canvas, kContentX + 8, y + 2, kContentW - 16, row.label, 9, kTextPrimary);
                draw_text_clipped(canvas, kContentX + 8, y + 14, kContentW - 16, row.value, 8,
                                  row.is_warning ? kWarning : kTextSecondary);
            }
            return;
        }
    }

    const std::vector<InfoRow>& rows = [&]() -> const std::vector<InfoRow>& {
        static detail::ViewModelCache<std::vector<InfoRow>> cache;
        detail::Fingerprint f;
        f.u64(0xC0FFEEC507ULL);
        f.scalar_enum(i18n::current_language());
        detail::mix_history(f, history_entries);
        f.str(state.selected_run_a_id);
        f.str(state.selected_run_b_id);
        return cache.rows(f.value(), [&] {
            return build_history_list_rows(entries, state.selected_run_a_id,
                                           state.selected_run_b_id);
        });
    }();
    state.max_content_scroll =
        rows.size() > kMaxVisibleHistoryRows ? (rows.size() - kMaxVisibleHistoryRows) : 0U;
    state.content_scroll = std::min(state.content_scroll, state.max_content_scroll);

    draw_page_title(canvas, tr(Str::PageHistory),
                    tr_fmt(Str::HistorySubtitle, {std::to_string(entries.size())}));

    std::string status_line;
    Color status_color = kTextSecondary;
    if (state.confirm_clear_history) {
        draw_button(canvas, 175, 112, 216, 34, tr(Str::HintConfirmClear), true, kAccent);
        draw_button(canvas, 401, 112, 217, 34, tr(Str::HintCancel), false, kTextPrimary);
        status_line = tr(Str::HistoryClearWarning);
        status_color = kWarning;
    } else {
        const bool cmp_focused = state.focus_zone == FocusZone::Content &&
                                 state.history_focus == HistoryFocusItem::CompareBtn;
        const bool clr_focused = state.focus_zone == FocusZone::Content &&
                                 state.history_focus == HistoryFocusItem::ClearBtn;
        const bool cmp_ready = !state.selected_run_a_id.empty() &&
                               !state.selected_run_b_id.empty() &&
                               state.selected_run_a_id != state.selected_run_b_id;
        draw_button(canvas, 175, 112, 216, 34, tr(Str::ButtonCompareAB), cmp_focused,
                    cmp_focused ? kAccent : (cmp_ready ? kTextPrimary : kTextFaint));
        draw_button(canvas, 401, 112, 217, 34, tr(Str::ButtonClearHistory), clr_focused,
                    clr_focused ? kAccent : kTextPrimary);
        if (state.cta_notice.empty()) {
            status_line = "A: " + (state.selected_run_a_id.empty() ? "-" : state.selected_run_a_id) +
                          "   |   B: " + (state.selected_run_b_id.empty() ? "-" : state.selected_run_b_id);
        } else {
            status_line = state.cta_notice;
            status_color = kWarning;
        }
    }
    draw_text_clipped(canvas, kContentX + 8, text_top(162, 9), kContentW - 16, status_line, 9, status_color);

    if (rows.empty()) {
        draw_tile(canvas, kContentX, 178, kContentW, 42);
        draw_text_centered(canvas,
                           kContentX + 10,
                           text_top(199, 9),
                           kContentW - 20,
                           tr_fmt(Str::HistoryNoRuns, {report::default_report_directory()}),
                           9,
                           kTextFaint);
        return;
    }

    const std::size_t count = std::min(kMaxVisibleHistoryRows, rows.size() - state.content_scroll);
    draw_hline(canvas, kContentX, 178, kContentW, kListRule);
    for (std::size_t i = 0U; i < count; ++i) {
        const std::size_t idx = state.content_scroll + i;
        const std::int32_t y = 178 + static_cast<std::int32_t>(i) * kInfoRowStep;
        const bool is_cursor = state.focus_zone == FocusZone::Content &&
                               state.history_focus == HistoryFocusItem::RunsList &&
                               state.history_cursor == idx;
        if (is_cursor) {
            draw_focus_frame(canvas, kContentX, y, kContentW, kInfoRowStep - 1);
        }
        draw_text_clipped(canvas, kContentX + 8, y + 2, kContentW - 16, rows[idx].label, 9, kTextPrimary);
        draw_text_clipped(canvas, kContentX + 8, y + 14, kContentW - 16, rows[idx].value, 8,
                          rows[idx].is_warning ? kWarning : kTextSecondary);
        draw_hline(canvas, kContentX, y + kInfoRowStep - 1, kContentW, kListRule);
    }
}

void draw_confirmation_actions(Canvas& canvas, bool start_focused) {
    using namespace palette;
    draw_button(canvas, 175, 266, 216, 34, tr(Str::HintBack), !start_focused, kTextPrimary);
    draw_button(canvas, 401, 266, 217, 34, tr(Str::ConfirmStart), start_focused, kAccent);
}

void draw_confirmation_modal(Canvas& canvas,
                             AppState& state,
                             const platform::SystemProbeSnapshot& snap) {
    using namespace palette;
    state.max_content_scroll = 0U;
    const auto& confirmation = *state.benchmark_confirmation;
    if (bench::is_stress_suite_id(confirmation.suite)) {
        const bool is_gpu = bench::is_gpu_stress_suite_id(confirmation.suite);
        const std::uint32_t mins =
            bench::stress_suite_preset_seconds(confirmation.suite) / 60U;
        const bool sensor_ok = bench::is_thermal_sensor_valid(snap);
        draw_page_title(
            canvas,
            tr(Str::ConfirmTitle),
            tr(is_gpu ? Str::ConfirmSubStressGpu : Str::ConfirmSubStressCpu));
        draw_text_clipped(canvas,
                          kContentX,
                          122,
                          kContentW,
                          tr_fmt(Str::ConfirmStressPresetLine, {std::to_string(mins)}),
                          12,
                          kAccent);
        draw_text_clipped(canvas,
                          kContentX,
                          154,
                          kContentW,
                          tr(Str::ConfirmStressReadOnly),
                          10,
                          kTextPrimary);
        const Str sensor_line = is_gpu ? Str::ConfirmStressGpuBlank
                                       : (sensor_ok ? Str::ConfirmStressCpuMonitored
                                                    : Str::ConfirmStressCpuUnmonitored);
        draw_text_clipped(canvas,
                          kContentX,
                          177,
                          kContentW,
                          tr(sensor_line),
                          10,
                          (is_gpu || !sensor_ok) ? kWarning : kTextPrimary);
        draw_text_clipped(canvas,
                          kContentX,
                          208,
                          kContentW,
                          tr(Str::ConfirmStressStopNote),
                          10,
                          kTextSecondary);
        draw_confirmation_actions(canvas, confirmation.start_focused);
        return;
    }
    if (const auto& options = confirmation.host_allocation; options) {
        draw_page_title(canvas, tr(Str::ConfirmTitle), tr(Str::ConfirmSubHostMap));
        draw_text_clipped(canvas, kContentX, 122, kContentW, tr(Str::HostMapLine1), 11, kTextPrimary);
        draw_text_clipped(canvas, kContentX, 154, kContentW, tr(Str::HostMapLine2), 11, kTextPrimary);
        const std::string ceiling = "(X) " + std::string(tr(Str::HostRowAllocationCeiling)) + "  " +
            std::to_string(options->ceiling_bytes / (1024U * 1024U)) + " MiB";
        const std::string alignment = "(Y) " + std::string(tr(Str::HostRowAlignment)) + "  " +
            host_allocation_alignment_text(options->alignment_bytes);
        draw_button(canvas, 175, kHostAllocationOptionsY, 216, 34, ceiling, false, kTextPrimary);
        draw_button(canvas, 401, kHostAllocationOptionsY, 217, 34, alignment, false, kTextPrimary);
        draw_confirmation_actions(canvas, confirmation.start_focused);
        return;
    }
    if (confirmation.suite == "storage" || confirmation.suite == "storage_sweep") {
        const std::uint64_t est_bytes =
            bench::estimate_storage_write_bytes(confirmation.suite, confirmation.profile);
        const std::string temp_dir = bench::default_storage_temp_directory();
        draw_page_title(canvas,
                        tr(Str::ConfirmTitle),
                        tr(confirmation.suite == "storage_sweep" ? Str::ConfirmSubStorageSweep
                                                                 : Str::ConfirmSubStorage));
        draw_text_clipped(canvas,
                          kContentX,
                          122,
                          kContentW,
                          tr_fmt(Str::ConfirmStorageWriteVol,
                                 {platform::format_bytes_mib(est_bytes)}),
                          12,
                          kAccent);
        draw_text_clipped(canvas,
                          kContentX,
                          154,
                          kContentW,
                          tr_fmt(Str::ConfirmStoragePath, {temp_dir}),
                          10,
                          kTextPrimary);
        draw_text_clipped(
            canvas, kContentX, 177, kContentW, tr(Str::ConfirmStorageCleanup), 10, kTextPrimary);
        draw_text_clipped(canvas,
                          kContentX,
                          208,
                          kContentW,
                          tr_fmt(Str::ConfirmStorageCache, {bench::default_storage_io_path()}),
                          10,
                          kTextSecondary);
        draw_text_clipped(canvas,
                          kContentX,
                          240,
                          kContentW,
                          tr(confirmation.profile == bench::RunProfile::Quick
                                 ? Str::ConfirmProfileQuick
                                 : Str::ConfirmProfileStandard),
                          9,
                          kTextSecondary);
        draw_confirmation_actions(canvas, confirmation.start_focused);
        return;
    }
    draw_page_title(canvas, tr(Str::ConfirmTitle),
                    tr(confirmation.suite == "full" ? Str::ConfirmSubFull : Str::ConfirmSubGpu));
    draw_text_clipped(canvas, kContentX, 122, kContentW, tr(Str::ConfirmBlack), 13, kTextPrimary);
    draw_text_clipped(canvas, kContentX, 154, kContentW, tr(Str::ConfirmExpected), 11, kTextPrimary);
    draw_text_clipped(canvas, kContentX, 177, kContentW, tr(Str::ConfirmWait), 11, kTextPrimary);
    draw_text_clipped(canvas, kContentX, 208, kContentW, tr(Str::ConfirmCancelNote), 11, kTextSecondary);
    draw_text_clipped(canvas, kContentX, 240, kContentW,
                      tr(confirmation.profile == bench::RunProfile::Quick ? Str::ConfirmProfileQuick
                                                                          : Str::ConfirmProfileStandard),
                      9, kTextSecondary);
    draw_confirmation_actions(canvas, confirmation.start_focused);
}

void draw_gpu_handoff_notice(Canvas& canvas, AppState& state) {
    using namespace palette;
    state.max_content_scroll = 0U;
    Str suite_name = Str::PageGpu;
    if (state.active_run_suite == "full") {
        suite_name = Str::SuitePerformance;
    } else if (bench::is_stress_suite_id(state.active_run_suite)) {
        suite_name = Str::PageStressTest;
    }
    draw_page_title(canvas,
                    tr(Str::GpuHandoffTitle),
                    tr_fmt(Str::RunningSuite, {tr(suite_name)}));

    draw_tile(canvas, kContentX, 112, kContentW, 134);
    canvas.fill_logical_circle(kContentX + 14, 134, 4, kAccent);
    draw_text_clipped(
        canvas, kContentX + 26, text_top(134, 10), kContentW - 38, tr(Str::GpuHandoffBody), 10, kTextPrimary);

    const double clamped_s = std::clamp(state.gpu_handoff_notice->remaining_seconds, 0.0, 9.9);
    const std::string sec_buf = format_double_1(clamped_s);

    constexpr std::int32_t kBarX = kContentX + 14;
    constexpr std::int32_t kBarW = kContentW - 28;
    constexpr std::int32_t kBarY = 172;
    constexpr std::int32_t kBarH = 6;
    canvas.fill_logical_rect(kBarX, kBarY, kBarW, kBarH, kListRule);
    const double ratio = std::clamp(clamped_s / 1.5, 0.0, 1.0);
    const auto fill_w = static_cast<std::int32_t>(std::lround(ratio * static_cast<double>(kBarW)));
    canvas.fill_logical_rect(kBarX, kBarY, fill_w, kBarH, kAccent);

    draw_text_clipped(canvas,
                      kContentX + 14,
                      text_top(206, 10),
                      kContentW - 28,
                      tr_fmt(Str::GpuHandoffCountdown, {sec_buf}),
                      10,
                      kAccent);

    draw_button(canvas, 175, 266, 216, 34, tr(Str::HintCancel), false, kTextPrimary);
    draw_button(canvas, 401, 266, 217, 34, tr(Str::GpuHandoffStartNow), true, kAccent);
}
