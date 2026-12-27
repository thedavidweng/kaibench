void draw_suite_profile_buttons(Canvas& canvas, bool quick_focused, bool std_focused) {
    using namespace palette;
    draw_button(canvas, 175, 112, 216, 34, tr(Str::SuiteRunQuick), quick_focused,
                quick_focused ? kAccent : kTextPrimary);
    draw_button(canvas, 401, 112, 217, 34, tr(Str::SuiteRunStandard), std_focused,
                std_focused ? kAccent : kTextPrimary);
}

std::string format_short_ws_label(std::uint64_t bytes) {
    char buf[16];
    if (bytes >= 1024ULL * 1024ULL) {
        std::snprintf(buf, sizeof(buf), "%lluM",
                      static_cast<unsigned long long>(bytes / (1024ULL * 1024ULL)));
    } else if (bytes >= 1024ULL) {
        std::snprintf(buf, sizeof(buf), "%lluK",
                      static_cast<unsigned long long>(bytes / 1024ULL));
    } else {
        std::snprintf(buf, sizeof(buf), "%lluB", static_cast<unsigned long long>(bytes));
    }
    return std::string(buf);
}

void draw_memory_latency_chart(Canvas& canvas, const bench::BenchmarkReport* latest_report) {
    using namespace palette;

    constexpr std::int32_t kChartX = kContentX;
    constexpr std::int32_t kChartY = 152;
    constexpr std::int32_t kChartW = kContentW;
    constexpr std::int32_t kChartH = 64;
    constexpr std::int32_t kBaselineY = 200;
    constexpr std::int32_t kMaxBarH = 24;

    draw_tile(canvas, kChartX, kChartY, kChartW, kChartH);
    draw_text(canvas, kChartX + 10, kChartY + 5, tr(Str::ChartTitle), 8, kTextSecondary);

    std::vector<const bench::WorkloadResult*> pts;
    if (latest_report != nullptr) {
        for (const auto& r : latest_report->results) {
            if (r.suite == "memory" && r.memory_meta.has_value() &&
                r.memory_meta->access_pattern == "dependent_random_chase") {
                pts.push_back(&r);
            }
        }
    }

    if (pts.empty()) {
        draw_text_centered(canvas,
                           kChartX + 10,
                           kChartY + 30,
                           kChartW - 20,
                           tr(Str::ChartNotTested),
                           9,
                           kTextFaint);
        return;
    }

    if (!latest_report->inferences.empty()) {
        draw_text_right(canvas, kChartX + kChartW - 10, kChartY + 5, kChartW - 150,
                        latest_report->inferences[0].summary, 8, kAccent);
    }

    double max_lat = 1.0;
    for (const auto* r : pts) {
        if (r->status == bench::SubtestStatus::Completed && r->metrics.median_value.has_value()) {
            max_lat = std::max(max_lat, *r->metrics.median_value);
        }
    }
    const double denom = std::log1p(max_lat);

    draw_hline(canvas, kChartX + 10, kBaselineY, kChartW - 20, kListRule);

    const std::int32_t plot_x0 = kChartX + 12;
    const std::int32_t plot_w = kChartW - 24;
    const std::int32_t n = static_cast<std::int32_t>(pts.size());
    const std::int32_t slot_w = std::max<std::int32_t>(1, plot_w / n);
    const std::int32_t bar_w = std::clamp(slot_w - 6, 6, 30);

    for (std::int32_t i = 0; i < n; ++i) {
        const auto* r = pts[static_cast<std::size_t>(i)];
        const std::int32_t slot_x = plot_x0 + i * slot_w;
        const std::int32_t bar_x = slot_x + (slot_w - bar_w) / 2;
        const std::string ws_lbl = format_short_ws_label(r->memory_meta->working_set_bytes);
        draw_text_centered(canvas, slot_x, kBaselineY + 3, slot_w, ws_lbl, 7, kTextFaint);

        if (r->status == bench::SubtestStatus::Completed && r->metrics.median_value.has_value()) {
            const double v = std::max(0.0, *r->metrics.median_value);
            const double ratio = (denom > 0.0) ? (std::log1p(v) / denom) : 0.0;
            const std::int32_t bar_h =
                std::clamp(static_cast<std::int32_t>(std::lround(ratio * kMaxBarH)), 3, kMaxBarH);
            canvas.fill_logical_rect(bar_x, kBaselineY - bar_h, bar_w, bar_h, kAccent);
            if (slot_w >= 26) {
                char val_buf[16];
                std::string val_text;
                if (v >= 10.0) {
                    std::snprintf(val_buf, sizeof(val_buf), "%.0f", v);
                    val_text = val_buf;
                } else {
                    val_text = format_double_1(v);
                }
                draw_text_centered(canvas, slot_x, kBaselineY - bar_h - 9, slot_w, val_text, 7, kTextPrimary);
            }
        } else if (r->status == bench::SubtestStatus::SkippedInsufficientMemory) {
            canvas.fill_logical_rect(bar_x, kBaselineY - 5, bar_w, 5, kWarning);
            if (slot_w >= 26) {
                draw_text_centered(canvas, slot_x, kBaselineY - 14, slot_w, tr(Str::ChartSkip), 7, kWarning);
            }
        } else {
            canvas.fill_logical_rect(bar_x, kBaselineY - 3, bar_w, 3, kTextFaint);
        }
    }
}

void draw_cpu_page(Canvas& canvas,
                   AppState& state,
                   const platform::SystemProbeSnapshot& snap,
                   const bench::BenchmarkReport* latest_report) {
    const std::vector<InfoRow>& rows = cached_view_rows(
        0xC0FFEEC501ULL, snap, latest_report,
        [&] { return build_cpu_result_rows(snap, latest_report); });
    clamp_content_scroll(state, rows.size(), kMaxVisibleCpuRows);

    draw_page_title(canvas, tr(Str::CpuTitle), tr(Str::CpuSubtitle));
    draw_suite_profile_buttons(
        canvas,
        state.focus_zone == FocusZone::Content && state.cpu_focus == CpuFocusItem::RunQuick,
        state.focus_zone == FocusZone::Content && state.cpu_focus == CpuFocusItem::RunStandard);
    draw_info_rows(canvas, 158, rows, state.content_scroll, kMaxVisibleCpuRows);
}

void draw_memory_page(Canvas& canvas,
                      AppState& state,
                      const platform::SystemProbeSnapshot& snap,
                      const bench::BenchmarkReport* latest_report) {
    const std::vector<InfoRow>& rows = cached_view_rows(
        0xC0FFEEC502ULL, snap, latest_report,
        [&] { return build_memory_result_rows(snap, latest_report); });
    clamp_content_scroll(state, rows.size(), kMaxVisibleMemoryRows);

    draw_page_title(canvas, tr(Str::MemoryTitle), tr(Str::MemorySubtitle));
    draw_suite_profile_buttons(
        canvas,
        state.focus_zone == FocusZone::Content && state.memory_focus == MemoryFocusItem::RunQuick,
        state.focus_zone == FocusZone::Content && state.memory_focus == MemoryFocusItem::RunStandard);
    draw_memory_latency_chart(canvas, latest_report);
    draw_info_rows(canvas, 222, rows, state.content_scroll, kMaxVisibleMemoryRows);
}

void draw_gpu_page(Canvas& canvas,
                   AppState& state,
                   const platform::SystemProbeSnapshot& snap,
                   const bench::BenchmarkReport* latest_report) {
    const std::vector<InfoRow>& rows = cached_view_rows(
        0xC0FFEEC503ULL, snap, latest_report,
        [&] { return build_gpu_result_rows(snap, latest_report); });
    clamp_content_scroll(state, rows.size(), kMaxVisibleCpuRows);

    draw_page_title(canvas, tr(Str::GpuTitle), tr(Str::GpuSubtitle));
    draw_suite_profile_buttons(
        canvas,
        state.focus_zone == FocusZone::Content && state.gpu_focus == GpuFocusItem::RunQuick,
        state.focus_zone == FocusZone::Content && state.gpu_focus == GpuFocusItem::RunStandard);
    draw_info_rows(canvas, 158, rows, state.content_scroll, kMaxVisibleCpuRows);
}

void draw_storage_page(Canvas& canvas,
                       AppState& state,
                       const platform::SystemProbeSnapshot& snap,
                       const bench::BenchmarkReport* latest_report) {
    using namespace palette;
    const std::vector<InfoRow>& rows = cached_view_rows(
        0xC0FFEEC504ULL, snap, latest_report,
        [&] { return build_storage_result_rows(snap, latest_report); });
    clamp_content_scroll(state, rows.size(), kMaxVisibleCpuRows);

    draw_page_title(canvas, tr(Str::PageStorage), tr(Str::StorageSubtitle));
    const bool q_foc = state.focus_zone == FocusZone::Content &&
                       state.storage_focus == StorageFocusItem::RunQuick;
    const bool s_foc = state.focus_zone == FocusZone::Content &&
                       state.storage_focus == StorageFocusItem::RunStandard;
    const bool w_foc = state.focus_zone == FocusZone::Content &&
                       state.storage_focus == StorageFocusItem::RunSweep;
    draw_button(canvas, 175, 112, 141, 34, tr(Str::StorageBtnQuick), q_foc,
                q_foc ? kAccent : kTextPrimary, 10);
    draw_button(canvas, 326, 112, 141, 34, tr(Str::StorageBtnStandard), s_foc,
                s_foc ? kAccent : kTextPrimary, 10);
    draw_button(canvas, 477, 112, 141, 34, tr(Str::SuiteStorageSweep), w_foc,
                w_foc ? kAccent : kTextPrimary, 10);
    draw_info_rows(canvas, 158, rows, state.content_scroll, kMaxVisibleCpuRows);
}

void draw_system_info_page(Canvas& canvas,
                           AppState& state,
                           const platform::SystemProbeSnapshot& snap) {
    std::vector<InfoRow> rows = cached_view_rows(
        0xC0FFEEC506ULL, snap, nullptr,
        [&] { return build_system_info_rows(snap); });
    bool disp_ok = false;
    bool disp_warn = false;
    const std::string disp_str = format_display_scaling_row(canvas, snap, disp_ok, disp_warn);
    const std::size_t insert_pos = std::min<std::size_t>(3U, rows.size());
    rows.insert(rows.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                InfoRow{tr(Str::RowDisplayScaling), disp_str, disp_warn, disp_ok});
    clamp_content_scroll(state, rows.size(), kMaxVisibleInfoRows);

    const std::size_t first_row = rows.empty() ? 0U : (state.content_scroll + 1U);
    const std::size_t last_row = std::min(rows.size(), state.content_scroll + kMaxVisibleInfoRows);
    draw_page_title(canvas, tr(Str::PageSystemInfo),
                    tr_fmt(Str::SystemInfoSubtitle, {std::to_string(first_row), std::to_string(last_row),
                                                     std::to_string(rows.size())}));
    draw_info_rows(canvas, 110, rows, state.content_scroll, kMaxVisibleInfoRows);
}

void draw_stress_page(Canvas& canvas,
                      AppState& state,
                      const platform::SystemProbeSnapshot& snap,
                      const bench::BenchmarkReport* latest_report) {
    using namespace palette;
    const bool sensor_ok = bench::is_thermal_sensor_valid(snap);
    state.thermal_sensor_available = sensor_ok;

    const std::vector<InfoRow>& rows = cached_view_rows(
        0xC0FFEEC505ULL, snap, latest_report,
        [&] { return build_stress_result_rows(snap, latest_report); });
    clamp_content_scroll(state, rows.size(), kMaxVisibleCpuRows);

    const std::string sub = state.cta_notice.empty() ? std::string(tr(Str::StressSubtitle))
                                                     : state.cta_notice;
    draw_page_title(canvas, tr(Str::PageStressTest), sub);

    const bool p_foc = state.focus_zone == FocusZone::Content &&
                       state.stress_focus == StressFocusItem::Preset;
    const bool c_foc = state.focus_zone == FocusZone::Content &&
                       state.stress_focus == StressFocusItem::RunCpu;
    const bool g_foc = state.focus_zone == FocusZone::Content &&
                       state.stress_focus == StressFocusItem::RunGpu;

    const std::uint32_t preset_mins = bench::stress_preset_seconds(state.stress_preset) / 60U;
    draw_button(canvas,
                175,
                112,
                141,
                34,
                tr_fmt(Str::StressBtnPreset, {std::to_string(preset_mins)}),
                p_foc,
                p_foc ? kAccent : kTextPrimary,
                10);
    draw_button(canvas,
                326,
                112,
                141,
                34,
                tr(Str::StressBtnCpu),
                c_foc,
                c_foc ? kAccent : kTextPrimary,
                10);
    draw_button(canvas,
                477,
                112,
                141,
                34,
                tr(Str::StressBtnGpuGated),
                g_foc,
                kWarning,
                10);
    draw_info_rows(canvas, 158, rows, state.content_scroll, kMaxVisibleCpuRows);
}

const char* probe_status_id(platform::ProbeStatus status) noexcept {
    switch (status) {
        case platform::ProbeStatus::Ok:
            return "OK";
        case platform::ProbeStatus::Unsupported:
            return "UNSUPPORTED";
        case platform::ProbeStatus::Failed:
            return "FAILED";
        case platform::ProbeStatus::Unavailable:
            return "UNAVAILABLE";
    }
    return "UNAVAILABLE";
}

std::string host_u64_text(const platform::ProbeValue<std::uint64_t>& probe) {
    if (probe.ok()) {
        return platform::format_bytes_mib(*probe.value);
    }
    return probe_text(probe);
}

bool host_status_neutral(std::string_view status) noexcept {
    return status == "not_tested" || status == "unknown" || status == "unsupported";
}

void push_host_section(std::vector<InfoRow>& rows, Str title) {
    rows.push_back(InfoRow{tr(title), "", false, false});
}

void push_host_status(std::vector<InfoRow>& rows, std::string label, const std::string& status,
                      const std::string& detail = {}) {
    const bool ok = status == "ok";
    const std::string shown = (ok && !detail.empty()) ? detail : status;
    rows.push_back(InfoRow{std::move(label), shown, !ok && !host_status_neutral(status), ok});
}

void push_host_u64(std::vector<InfoRow>& rows, std::string label,
                   const platform::ProbeValue<std::uint64_t>& probe) {
    rows.push_back(InfoRow{std::move(label), host_u64_text(probe), !probe.ok(), probe.ok()});
}

void push_host_u32(std::vector<InfoRow>& rows, std::string label,
                   const platform::ProbeValue<std::uint32_t>& probe) {
    const std::string value =
        probe.ok() ? std::to_string(*probe.value) : probe_text(probe);
    rows.push_back(InfoRow{std::move(label), value, !probe.ok(), probe.ok()});
}

void push_host_i32(std::vector<InfoRow>& rows, std::string label,
                   const platform::ProbeValue<std::int32_t>& probe) {
    const std::string value =
        probe.ok() ? std::to_string(*probe.value) : probe_text(probe);
    rows.push_back(InfoRow{std::move(label), value, !probe.ok(), probe.ok()});
}

void push_host_mask(std::vector<InfoRow>& rows, std::string label,
                    const platform::ProbeValue<std::uint64_t>& probe) {
    const std::string value =
        probe.ok() ? platform::format_hex64(*probe.value) : probe_text(probe);
    rows.push_back(InfoRow{std::move(label), value, !probe.ok(), probe.ok()});
}

std::string host_limit_side(const platform::ProbeValue<std::uint64_t>& probe) {
    if (probe.ok()) {
        return std::to_string(*probe.value);
    }
    return probe_status_id(probe.status);
}

void push_host_limit(std::vector<InfoRow>& rows, Str label, const platform::HostKernelLimit& limit) {
    const bool ok = limit.current.ok() && limit.limit.ok();
    rows.push_back(InfoRow{tr(label),
                           host_limit_side(limit.current) + " / " + host_limit_side(limit.limit),
                           !ok, ok});
}

std::string host_region_label(Str region, Str part) {
    return std::string(tr(region)) + " · " + std::string(tr(part));
}

void push_host_bytes_or_status(std::vector<InfoRow>& rows, std::string label,
                               platform::ProbeStatus status, bool complete,
                               const std::optional<std::uint64_t>& value) {
    if (status == platform::ProbeStatus::Ok && complete && value.has_value()) {
        rows.push_back(InfoRow{std::move(label), platform::format_bytes_mib(*value), false, true});
        return;
    }
    rows.push_back(InfoRow{std::move(label), probe_status_id(status),
                           status != platform::ProbeStatus::Ok, false});
}

void push_host_region(std::vector<InfoRow>& rows, Str name, const platform::HostVirtualRegion& region) {
    const bool ready = region.status == platform::ProbeStatus::Ok && region.probe_complete;
    if (!ready) {
        rows.push_back(InfoRow{tr(name), probe_status_id(region.status),
                               region.status != platform::ProbeStatus::Ok, false});
        return;
    }
    push_host_bytes_or_status(rows, host_region_label(name, Str::HostRowSize), region.status, true,
                              region.size);
    push_host_bytes_or_status(rows, host_region_label(name, Str::HostRowMapped), region.status, true,
                              region.mapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(name, Str::HostRowUnmappedTotal), region.status,
                              true, region.unmapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(name, Str::HostRowUnmapped), region.status, true,
                              region.largest_contiguous_unmapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(name, Str::HostRowAligned), region.status, true,
                              region.aligned_free_span_bytes);
}

void push_host_space(std::vector<InfoRow>& rows, const platform::HostAddressSpace& space) {
    const bool ready = space.status == platform::ProbeStatus::Ok && space.probe_complete;
    if (!ready) {
        rows.push_back(InfoRow{tr(Str::HostRegionProcess), probe_status_id(space.status),
                               space.status != platform::ProbeStatus::Ok, false});
        return;
    }
    push_host_bytes_or_status(rows, host_region_label(Str::HostRegionProcess, Str::HostRowSize),
                              space.status, true, space.total_bytes);
    push_host_bytes_or_status(rows, host_region_label(Str::HostRegionProcess, Str::HostRowMapped),
                              space.status, true, space.mapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(Str::HostRegionProcess, Str::HostRowUnmappedTotal),
                              space.status, true, space.unmapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(Str::HostRegionProcess, Str::HostRowUnmapped),
                              space.status, true, space.largest_contiguous_unmapped_bytes);
    push_host_bytes_or_status(rows, host_region_label(Str::HostRegionProcess, Str::HostRowAligned),
                              space.status, true, space.aligned_free_span_bytes);
}

void push_host_startup(std::vector<InfoRow>& rows, const platform::HostSnapshot& snap) {
    const auto label = [](Str row) {
        return std::string(tr(Str::HostCatStartup)) + " · " + std::string(tr(row));
    };
    push_host_u64(rows, label(Str::HostRowPhysical), snap.physical_memory_bytes);
    push_host_u64(rows, label(Str::HostRowUsed), snap.physical_memory_used_bytes);
    push_host_u64(rows, label(Str::HostRowRemaining), snap.physical_memory_remaining_bytes);
    push_host_u32(rows, label(Str::HostRowThreads), snap.available_thread_count);
    if (snap.address_space.status == platform::ProbeStatus::Ok && snap.address_space.probe_complete &&
        snap.address_space.largest_contiguous_unmapped_bytes.has_value()) {
        rows.push_back(InfoRow{label(Str::HostRowUnmapped),
                               platform::format_bytes_mib(*snap.address_space.largest_contiguous_unmapped_bytes),
                               false, true});
    } else {
        rows.push_back(InfoRow{label(Str::HostRowUnmapped), probe_status_id(snap.address_space.status),
                               snap.address_space.status != platform::ProbeStatus::Ok, false});
    }
}

std::string host_allocation_alignment_text(std::uint64_t bytes) {
    if (bytes == platform::kHostAllocationLargeAlignment) {
        return "2 MiB";
    }
    return std::to_string(bytes / 1024U) + " KiB";
}

std::vector<InfoRow> host_profile_detail_rows(const platform::HostProfile* profile) {
    std::vector<InfoRow> rows;
    if (profile == nullptr) {
        rows.push_back(InfoRow{tr(Str::RowStatus), tr(Str::HostEmpty), false, false});
        return rows;
    }

    push_host_section(rows, Str::HostCatIdentity);
    push_host_status(rows, tr(Str::HostRowTitle), profile->title_identity_status, profile->title_name);
    rows.push_back(InfoRow{tr(Str::HostRowProgram),
                           profile->program_id.value_or(std::string(tr(Str::ValUnknown))),
                           !profile->program_id.has_value(), profile->program_id.has_value()});
    push_host_status(rows, tr(Str::HostRowAppVersion), profile->application_version_status,
                     profile->application_version);
    push_host_status(rows, tr(Str::HostRowLaunch), profile->launch_context_status, profile->launch_context);
    push_host_status(rows, tr(Str::HostRowHos), profile->hos_version_status, profile->hos_version);
    push_host_status(rows, tr(Str::HostRowHen), profile->hen_identity_status, profile->hen_identity);
    push_host_status(rows, tr(Str::HostRowLoader), profile->loader_identity_status, profile->loader_identity);
    push_host_status(rows, tr(Str::HostRowBuild), profile->kaibench_build_status,
                     profile->kaibench_build_version);
    rows.push_back(InfoRow{tr(Str::HostRowGeneration), profile->console_generation, false, false});
    rows.push_back(InfoRow{tr(Str::HostRowDevice), profile->is_real_hardware ? "true" : "false", false,
                           false});
    push_host_status(rows, tr(Str::HostRowDonor), profile->donor_modules_status);
    push_host_status(rows, tr(Str::HostRowBootstrap), profile->bootstrap_entrypoint_status);

    const platform::HostSnapshot& post = profile->post_init;
    push_host_section(rows, Str::HostCatCpu);
    push_host_u32(rows, tr(Str::HostRowCoreCount), post.core_count);
    push_host_mask(rows, tr(Str::HostRowCoreMask), post.core_mask);
    push_host_i32(rows, tr(Str::HostRowPreferred), post.preferred_core);
    push_host_mask(rows, tr(Str::HostRowAffinity), post.affinity_mask);
    push_host_mask(rows, tr(Str::HostRowPriority), post.priority_mask);
    push_host_u32(rows, tr(Str::HostRowThreads), post.available_thread_count);

    push_host_section(rows, Str::HostCatPhysical);
    push_host_u64(rows, tr(Str::HostRowPhysical), post.physical_memory_bytes);
    push_host_u64(rows, tr(Str::HostRowUsed), post.physical_memory_used_bytes);
    push_host_u64(rows, tr(Str::HostRowRemaining), post.physical_memory_remaining_bytes);
    push_host_u64(rows, tr(Str::HostRowNonSystem), post.non_system_memory_bytes);
    push_host_u64(rows, tr(Str::HostRowNonSystemUsed), post.non_system_memory_used_bytes);
    push_host_u64(rows, tr(Str::HostRowHeapOverride), post.heap_override_bytes);
    push_host_u64(rows, tr(Str::HostRowAllocatorTotal), post.allocator_total_bytes);
    push_host_u64(rows, tr(Str::HostRowAllocator), post.allocator_free_bytes);
    push_host_u64(rows, tr(Str::HostRowFootprint), profile->kaibench_footprint_bytes);

    push_host_section(rows, Str::HostCatVirtual);
    push_host_space(rows, post.address_space);
    push_host_region(rows, Str::HostRegionStack, post.stack);
    push_host_region(rows, Str::HostRegionAlias, post.alias);
    push_host_region(rows, Str::HostRegionHeap, post.heap);
    push_host_region(rows, Str::HostRegionAslr, post.aslr);

    push_host_section(rows, Str::HostCatKernel);
    push_host_u64(rows, tr(Str::HostRowKernelLimit), post.kernel_resource_limit);
    push_host_u64(rows, tr(Str::HostRowKernelUsed), post.kernel_resource_used);
    push_host_limit(rows, Str::HostRowThreadLimit, post.thread_limit);
    push_host_limit(rows, Str::HostRowEventLimit, post.event_limit);
    push_host_limit(rows, Str::HostRowTransferLimit, post.transfer_memory_limit);
    push_host_limit(rows, Str::HostRowSessionLimit, post.session_limit);
    push_host_limit(rows, Str::HostRowMemoryLimit, post.memory_limit);

    push_host_section(rows, Str::HostCatGraphics);
    push_host_status(rows, tr(Str::HostRowVulkan), profile->graphics.vulkan_status,
                     profile->graphics.device_name);
    const auto graphics_size = [&](Str label, const std::string& status, std::optional<std::uint64_t> bytes) {
        push_host_status(rows, tr(label), bytes ? status : (status == "ok" ? "unavailable" : status),
                         bytes ? platform::format_bytes_mib(*bytes) : std::string{});
    };
    graphics_size(Str::HostCmpGpuCapacity, profile->graphics.vulkan_status, profile->graphics.device_local_bytes);
    graphics_size(Str::HostCmpGpuBudget, profile->graphics.memory_budget_status,
                  profile->graphics.device_local_budget_bytes);
    push_host_status(rows, tr(Str::HostRowEgl), profile->graphics.egl_gles_status);
    push_host_status(rows, tr(Str::HostRowJit), profile->graphics.jit_status);
    push_host_status(rows, tr(Str::HostRowVideo), profile->graphics.video_decoder_status);

    push_host_section(rows, Str::HostCatAllocation);
    const std::string alloc =
        profile->allocation_capability.has_value()
            ? platform::allocation_capability_status_id(profile->allocation_capability->status)
            : "not_tested";
    push_host_status(rows, tr(Str::HostRowAllocation), alloc);
    if (const auto& cap = profile->allocation_capability; cap && cap->tested) {
        const auto add_size = [&](Str label, std::optional<std::uint64_t> bytes, bool warn = false) {
            if (bytes) {
                rows.push_back(InfoRow{tr(label), platform::format_bytes_mib(*bytes), warn, false});
            }
        };
        const bool integrity_failed = cap->status == platform::AllocationCapabilityStatus::IntegrityFailed;
        std::optional<std::uint64_t> verified = cap->largest_verified_bytes;
        if (!verified && cap->status == platform::AllocationCapabilityStatus::Ok) {
            verified = cap->mapped_bytes;
        }
        add_size(Str::HostRowLargestTested, verified, integrity_failed);
        add_size(Str::HostRowAllocationReserved, cap->largest_reserved_bytes);
        const Str attempt = cap->stop_reason == "allocation_failed" ? Str::HostRowAllocationFailed
                           : integrity_failed                      ? Str::HostRowAllocationIntegrity
                                                                   : Str::HostRowAllocationAttempt;
        add_size(attempt, cap->last_attempted_bytes, attempt != Str::HostRowAllocationAttempt);
        add_size(Str::HostRowAllocationCeiling, cap->requested_bytes);
        add_size(Str::HostRowPreflightCeiling, cap->preflight_ceiling_bytes);
        add_size(Str::HostCmpReserve, cap->safety_reserve_bytes);
        add_size(Str::HostCmpPoolReserve, cap->alignment_pool_safety_reserve_bytes);
        push_host_status(rows, tr(Str::HostCmpStop), "ok", cap->stop_reason);
        if (cap->alignment_bytes != 0U) {
            rows.push_back(InfoRow{tr(Str::HostRowAlignment),
                                   host_allocation_alignment_text(cap->alignment_bytes), false, false});
        }
    }

    push_host_section(rows, Str::HostCatStartup);
    push_host_startup(rows, profile->startup);

    push_host_section(rows, Str::HostCatLater);
    if (profile->later_snapshots.empty()) {
        push_host_status(rows, tr(Str::HostCatLater), "not_tested");
    } else {
        for (std::size_t i = 0; i < profile->later_snapshots.size(); ++i) {
            push_host_u64(rows, std::to_string(i + 1U),
                          profile->later_snapshots[i].physical_memory_used_bytes);
        }
    }
    return rows;
}

void draw_host_profile_page(Canvas& canvas,
                            AppState& state,
                            const bench::BenchmarkReport* report) {
    using namespace palette;
    const platform::HostProfile* profile =
        (report != nullptr && report->host_profile.has_value()) ? &*report->host_profile : nullptr;
    const std::vector<InfoRow> rows = host_profile_detail_rows(profile);
    clamp_content_scroll(state, rows.size(), kMaxVisibleCpuRows);

    const std::string sub = state.cta_notice.empty() ? std::string(tr(Str::HostProfileSubtitle))
                                                     : state.cta_notice;
    draw_page_title(canvas, tr(Str::PageHostProfile), sub);
    const bool scan_focus = state.focus_zone == FocusZone::Content &&
                            state.host_profile_focus == HostProfileFocusItem::Scan;
    const bool map_focus = state.focus_zone == FocusZone::Content &&
                           state.host_profile_focus == HostProfileFocusItem::AllocationTest;
    draw_button(canvas, 175, 112, 216, 34, tr(Str::HostBtnScan), scan_focus,
                scan_focus ? kAccent : kTextPrimary);
    draw_button(canvas, 401, 112, 217, 34, tr(Str::HostBtnAllocation), map_focus,
                map_focus ? kAccent : kTextPrimary);
    draw_info_rows(canvas, 158, rows, state.content_scroll, kMaxVisibleCpuRows);
}
