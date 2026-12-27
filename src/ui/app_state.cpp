#include "ui/app_state.hpp"

#include "ui/detail/nav_layout.hpp"

#include "i18n/strings.hpp"

#include <algorithm>
#include <array>
#include <string_view>

namespace kaibench::ui {

namespace {

using i18n::Str;
using i18n::tr;

constexpr std::array<Str, kSidebarItemCount> kPageLabels = {
    Str::PageOverview, Str::PageCpu,        Str::PageGpu,         Str::PageMemory,
    Str::PageStorage,  Str::PageStressTest, Str::PageHistory,     Str::PageSystemInfo,
    Str::PageHostProfile,
};

constexpr std::int32_t kStickDeadzone = 16384;
constexpr std::int32_t kSidebarX0 = 15;
constexpr std::int32_t kSidebarX1 = 144;
constexpr std::int32_t kSidebarY0 = 60;
constexpr std::int32_t kSidebarRowH = 27;
constexpr std::int32_t kSidebarRowStep = 28;

constexpr std::int32_t kContentX0 = 175;
constexpr std::int32_t kContentX1 = 618;
constexpr std::int32_t kContextStripY0 = 112;
constexpr std::int32_t kContextStripY1 = 146;
constexpr std::int32_t kCtaY0 = 246;
constexpr std::int32_t kCtaY1 = 285;
constexpr std::int32_t kOverviewProfileY0 = 290;
constexpr std::int32_t kOverviewProfileY1 = 314;

constexpr std::int32_t kBtnLeftX0 = 175;
constexpr std::int32_t kBtnLeftX1 = 391;
constexpr std::int32_t kBtnRightX0 = 401;
constexpr std::int32_t kBtnRightX1 = 618;
constexpr std::int32_t kBtnY0 = 112;
constexpr std::int32_t kBtnY1 = 146;

constexpr std::int32_t kHistoryListY0 = 178;
constexpr std::int32_t kHistoryRowStep = 24;
constexpr std::int32_t kHistoryRowH = 21;
constexpr std::size_t kMaxVisibleHistoryRows = 6U;

constexpr std::int32_t kCompareBackX0 = 528;
constexpr std::int32_t kCompareBackY0 = 62;
constexpr std::int32_t kCompareBackX1 = 618;
constexpr std::int32_t kCompareBackY1 = 84;

bool in_rect(std::int32_t x,
             std::int32_t y,
             std::int32_t x0,
             std::int32_t y0,
             std::int32_t x1,
             std::int32_t y1) noexcept {
    return x >= x0 && x <= x1 && y >= y0 && y <= y1;
}

bool contains_id(const std::vector<std::string>& ids, const std::string& target) {
    return !target.empty() && std::find(ids.begin(), ids.end(), target) != ids.end();
}

void keep_history_cursor_in_view(AppState& state) {
    if (state.history_cursor < state.content_scroll) {
        state.content_scroll = state.history_cursor;
    } else if (state.history_cursor >= state.content_scroll + kMaxVisibleHistoryRows) {
        state.content_scroll = state.history_cursor + 1U - kMaxVisibleHistoryRows;
    }
}

void activate_page(AppState& state, PageId page) {
    state.active_page = page;
    state.focused_nav_index = static_cast<std::size_t>(page);
    state.content_scroll = 0U;
    state.confirm_clear_history = false;
    state.cta_notice.clear();
    if (page == PageId::History) {
        state.history_view_mode = HistoryViewMode::List;
        if (!state.history_run_ids.empty()) {
            state.history_focus = HistoryFocusItem::RunsList;
            keep_history_cursor_in_view(state);
        }
    }
}

void toggle_overview_profile(AppState& state) {
    state.overview_profile = (state.overview_profile == bench::RunProfile::Standard)
                                 ? bench::RunProfile::Quick
                                 : bench::RunProfile::Standard;
    state.cta_notice = tr(state.overview_profile == bench::RunProfile::Quick
                              ? Str::NoticeProfileQuick
                              : Str::NoticeProfileStandard);
}

void open_history(AppState& state) {
    activate_page(state, PageId::History);
    state.focus_zone = FocusZone::Content;
}

void request_benchmark(AppState& state, const char* suite, bench::RunProfile profile,
                       Str label) {
    const std::string_view sv(suite);
    if (sv == "full" || sv == "gpu" || sv == "storage" || sv == "storage_sweep" ||
        bench::is_stress_suite_id(sv)) {
        state.benchmark_confirmation = BenchmarkConfirmation{suite, profile};
        state.cta_notice = tr(Str::NoticeReviewScreen);
        return;
    }
    state.pending_run_suite = suite;
    state.pending_run_request = profile;
    state.cta_notice = i18n::tr_fmt(Str::NoticeStarting, {tr(label)});
}

void close_benchmark_confirmation(AppState& state, bool start) {
    if (state.benchmark_confirmation && start) {
        state.pending_run_suite = state.benchmark_confirmation->suite;
        state.pending_run_request = state.benchmark_confirmation->profile;
        state.pending_host_allocation = state.benchmark_confirmation->host_allocation;
    }
    state.benchmark_confirmation.reset();
    state.cta_notice = tr(start ? Str::NoticeStartingBenchmark : Str::NoticeNotStarted);
}

void toggle_history_slot(AppState& state, const std::string& id) {
    if (id.empty()) {
        return;
    }
    if (state.selected_run_a_id == id) {
        state.selected_run_a_id.clear();
    } else if (state.selected_run_b_id == id) {
        state.selected_run_b_id.clear();
    } else if (state.selected_run_a_id.empty()) {
        state.selected_run_a_id = id;
    } else if (state.selected_run_b_id.empty()) {
        state.selected_run_b_id = id;
    } else {
        state.selected_run_b_id = id;
    }
}

bool can_open_comparison(const AppState& state) {
    return !state.selected_run_a_id.empty() && !state.selected_run_b_id.empty() &&
           state.selected_run_a_id != state.selected_run_b_id &&
           contains_id(state.history_run_ids, state.selected_run_a_id) &&
           contains_id(state.history_run_ids, state.selected_run_b_id);
}

void try_open_comparison(AppState& state) {
    if (can_open_comparison(state)) {
        state.history_view_mode = HistoryViewMode::Compare;
        state.content_scroll = 0U;
        state.cta_notice.clear();
    } else {
        state.cta_notice = tr(Str::NoticeSelectTwoRuns);
    }
}

void execute_clear_confirm(AppState& state) {
    state.confirm_clear_history = false;
    state.pending_clear_history = true;
    state.selected_run_a_id.clear();
    state.selected_run_b_id.clear();
    state.history_cursor = 0U;
    state.content_scroll = 0U;
    state.cta_notice = tr(Str::NoticeClearing);
}


void cycle_stress_preset_ui(AppState& state) {
    state.stress_preset = bench::next_stress_preset(state.stress_preset);
    const std::uint32_t mins = bench::stress_preset_seconds(state.stress_preset) / 60U;
    state.cta_notice = i18n::tr_fmt(Str::NoticeStressPreset, {std::to_string(mins)});
}

void trigger_stress_target(AppState& state, bench::StressTarget target) {
    if (target == bench::StressTarget::Gpu) {
        state.cta_notice = tr(Str::NoticeStressGpuBlockedNoSensor);
        return;
    }
    const char* suite_id = bench::make_stress_suite_id(target, state.stress_preset);
    request_benchmark(state, suite_id, bench::RunProfile::Standard, Str::PageStressTest);
}

void start_host_profile_scan(AppState& state) {
    state.pending_host_allocation.reset();
    state.pending_run_suite = "host_profile";
    state.pending_run_request = bench::RunProfile::Quick;
    state.cta_notice = tr(Str::NoticeHostScan);
}

void cycle_allocation_ceiling(HostAllocationOptions& options) {
    options.ceiling_bytes = options.ceiling_bytes == platform::kHostAllocationProbeMaxBytes
                                ? platform::kHostAllocationProbeMaxBytes / 4U
                                : options.ceiling_bytes * 2U;
}

void cycle_allocation_alignment(HostAllocationOptions& options) {
    switch (options.alignment_bytes) {
        case platform::kHostAllocationPageBytes:
            options.alignment_bytes = platform::kHostAllocationDefaultAlignment;
            break;
        case platform::kHostAllocationDefaultAlignment:
            options.alignment_bytes = platform::kHostAllocationLargeAlignment;
            break;
        default:
            options.alignment_bytes = platform::kHostAllocationPageBytes;
            break;
    }
}

void request_host_allocation_test(AppState& state) {
    state.benchmark_confirmation =
        BenchmarkConfirmation{"host_profile", bench::RunProfile::Quick, false, HostAllocationOptions{}};
    state.cta_notice = tr(Str::NoticeReviewScreen);
}

bool suite_nav_model_for(PageId page, detail::SuiteNavModel& model) noexcept {
    switch (page) {
        case PageId::Cpu:
        case PageId::Gpu:
        case PageId::Memory:
            model = detail::SuiteNavModel::Suite;
            return true;
        case PageId::Storage:
            model = detail::SuiteNavModel::Storage;
            return true;
        case PageId::StressTest:
            model = detail::SuiteNavModel::Stress;
            return true;
        case PageId::HostProfile:
            model = detail::SuiteNavModel::HostProfile;
            return true;
        default:
            return false;
    }
}

std::uint8_t nav_focus_index(const AppState& state) noexcept {
    switch (state.active_page) {
        case PageId::Cpu:
            return static_cast<std::uint8_t>(state.cpu_focus);
        case PageId::Gpu:
            return static_cast<std::uint8_t>(state.gpu_focus);
        case PageId::Memory:
            return static_cast<std::uint8_t>(state.memory_focus);
        case PageId::Storage:
            return static_cast<std::uint8_t>(state.storage_focus);
        case PageId::StressTest:
            return static_cast<std::uint8_t>(state.stress_focus);
        case PageId::HostProfile:
            return static_cast<std::uint8_t>(state.host_profile_focus);
        default:
            return 0U;
    }
}

void set_nav_focus_index(AppState& state, std::uint8_t index) noexcept {
    switch (state.active_page) {
        case PageId::Cpu:
            state.cpu_focus = static_cast<SuiteFocusItem>(index);
            break;
        case PageId::Gpu:
            state.gpu_focus = static_cast<SuiteFocusItem>(index);
            break;
        case PageId::Memory:
            state.memory_focus = static_cast<SuiteFocusItem>(index);
            break;
        case PageId::Storage:
            state.storage_focus = static_cast<StorageFocusItem>(index);
            break;
        case PageId::StressTest:
            state.stress_focus = static_cast<StressFocusItem>(index);
            break;
        case PageId::HostProfile:
            state.host_profile_focus = static_cast<HostProfileFocusItem>(index);
            break;
        default:
            break;
    }
}

const char* suite_id_for_page(PageId page) noexcept {
    switch (page) {
        case PageId::Cpu:
            return "cpu";
        case PageId::Gpu:
            return "gpu";
        default:
            return "memory";
    }
}

Str suite_label_for_page(PageId page) noexcept {
    switch (page) {
        case PageId::Cpu:
            return Str::PageCpu;
        case PageId::Gpu:
            return Str::PageGpu;
        default:
            return Str::PageMemory;
    }
}

void activate_nav_item(AppState& state, detail::NavItemAction action) {
    switch (action) {
        case detail::NavItemAction::SuiteQuick:
            request_benchmark(state, suite_id_for_page(state.active_page), bench::RunProfile::Quick,
                              suite_label_for_page(state.active_page));
            return;
        case detail::NavItemAction::SuiteStandard:
            request_benchmark(state, suite_id_for_page(state.active_page), bench::RunProfile::Standard,
                              suite_label_for_page(state.active_page));
            return;
        case detail::NavItemAction::StorageQuick:
            request_benchmark(state, "storage", bench::RunProfile::Quick, Str::PageStorage);
            return;
        case detail::NavItemAction::StorageStandard:
            request_benchmark(state, "storage", bench::RunProfile::Standard, Str::PageStorage);
            return;
        case detail::NavItemAction::StorageSweep:
            request_benchmark(state, "storage_sweep", bench::RunProfile::Standard,
                              Str::SuiteStorageSweep);
            return;
        case detail::NavItemAction::StressPreset:
            cycle_stress_preset_ui(state);
            return;
        case detail::NavItemAction::StressCpu:
            trigger_stress_target(state, bench::StressTarget::Cpu);
            return;
        case detail::NavItemAction::StressGpu:
            trigger_stress_target(state, bench::StressTarget::Gpu);
            return;
        case detail::NavItemAction::HostScan:
            start_host_profile_scan(state);
            return;
        case detail::NavItemAction::HostAllocation:
            request_host_allocation_test(state);
            return;
    }
}

void activate_nav_x_action(AppState& state, const detail::SuitePageDescriptor& desc) {
    switch (desc.x_action) {
        case detail::NavXAction::StorageSweep: {
            const auto profile = nav_focus_index(state) == 0U ? bench::RunProfile::Quick
                                                              : bench::RunProfile::Standard;
            request_benchmark(state, "storage_sweep", profile, Str::SuiteStorageSweep);
            return;
        }
        case detail::NavXAction::StressCyclePreset:
            cycle_stress_preset_ui(state);
            return;
        case detail::NavXAction::None:
            return;
    }
}

void handle_declarative_suite_buttons(AppState& state,
                                      const detail::SuitePageDescriptor& desc,
                                      std::uint32_t buttons_pressed) {
    if ((buttons_pressed & NavButton::B) != 0U) {
        state.focus_zone = FocusZone::Sidebar;
        state.focused_nav_index = static_cast<std::size_t>(state.active_page);
        return;
    }
    if (desc.x_before_navigation && (buttons_pressed & NavButton::X) != 0U) {
        activate_nav_x_action(state, desc);
        return;
    }

    const std::uint8_t focus = nav_focus_index(state);
    if ((buttons_pressed & NavButton::Left) != 0U) {
        if (focus > 0U && focus < desc.button_count) {
            set_nav_focus_index(state, focus - 1U);
        } else {
            state.focus_zone = FocusZone::Sidebar;
            state.focused_nav_index = static_cast<std::size_t>(state.active_page);
        }
        return;
    }
    if ((buttons_pressed & NavButton::Right) != 0U) {
        if (focus + 1U < desc.button_count) {
            set_nav_focus_index(state, focus + 1U);
        }
        return;
    }
    if ((buttons_pressed & NavButton::Down) != 0U) {
        if (focus != desc.button_count) {
            if (state.max_content_scroll > 0U) {
                set_nav_focus_index(state, desc.button_count);
            }
        } else if (state.content_scroll < state.max_content_scroll) {
            ++state.content_scroll;
        }
        return;
    }
    if ((buttons_pressed & NavButton::Up) != 0U) {
        if (focus == desc.button_count) {
            if (state.content_scroll > 0U) {
                --state.content_scroll;
            } else {
                set_nav_focus_index(state, desc.up_focus_index);
            }
        }
        return;
    }
    if (!desc.x_before_navigation && desc.x_action != detail::NavXAction::None &&
        (buttons_pressed & NavButton::X) != 0U) {
        activate_nav_x_action(state, desc);
        return;
    }
    if ((buttons_pressed & NavButton::A) != 0U && focus < desc.button_count) {
        for (std::uint8_t i = 0U; i < desc.button_count; ++i) {
            if (desc.buttons[i].focus_index == focus) {
                activate_nav_item(state, desc.buttons[i].action);
                return;
            }
        }
    }
}

bool handle_declarative_suite_touch(AppState& state,
                                    const detail::SuitePageDescriptor& desc,
                                    const TouchInput& touch) {
    for (std::uint8_t i = 0U; i < desc.button_count; ++i) {
        const detail::NavButtonItem& item = desc.buttons[i];
        if (!detail::contains_logical_point(item.rect, touch.x_logical, touch.y_logical)) {
            continue;
        }
        state.focus_zone = FocusZone::Content;
        set_nav_focus_index(state, item.focus_index);
        activate_nav_item(state, item.action);
        return true;
    }
    return false;
}

void handle_history_buttons(AppState& state, std::uint32_t buttons_pressed) {
    if (state.history_view_mode == HistoryViewMode::Compare) {
        if ((buttons_pressed & NavButton::B) != 0U) {
            state.history_view_mode = HistoryViewMode::List;
            state.content_scroll = 0U;
            keep_history_cursor_in_view(state);
            return;
        }
        if ((buttons_pressed & NavButton::Left) != 0U) {
            state.history_view_mode = HistoryViewMode::List;
            state.content_scroll = 0U;
            keep_history_cursor_in_view(state);
            return;
        }
        if ((buttons_pressed & NavButton::Up) != 0U && state.content_scroll > 0U) {
            --state.content_scroll;
        }
        if ((buttons_pressed & NavButton::Down) != 0U &&
            state.content_scroll < state.max_content_scroll) {
            ++state.content_scroll;
        }
        return;
    }

    // HistoryViewMode::List
    if (state.confirm_clear_history) {
        if ((buttons_pressed & NavButton::A) != 0U) {
            execute_clear_confirm(state);
        } else if ((buttons_pressed & NavButton::B) != 0U) {
            state.confirm_clear_history = false;
            state.cta_notice = tr(Str::NoticeClearCancelled);
        }
        return;
    }

    if ((buttons_pressed & NavButton::B) != 0U) {
        state.focus_zone = FocusZone::Sidebar;
        state.focused_nav_index = static_cast<std::size_t>(PageId::History);
        return;
    }

    if ((buttons_pressed & NavButton::Left) != 0U) {
        if (state.history_focus == HistoryFocusItem::ClearBtn) {
            state.history_focus = HistoryFocusItem::CompareBtn;
        } else {
            state.focus_zone = FocusZone::Sidebar;
            state.focused_nav_index = static_cast<std::size_t>(PageId::History);
        }
        return;
    }

    if ((buttons_pressed & NavButton::Right) != 0U) {
        if (state.history_focus == HistoryFocusItem::CompareBtn) {
            state.history_focus = HistoryFocusItem::ClearBtn;
        }
        return;
    }

    if ((buttons_pressed & NavButton::Up) != 0U) {
        if (state.history_focus == HistoryFocusItem::RunsList) {
            if (state.history_cursor > 0U) {
                --state.history_cursor;
                keep_history_cursor_in_view(state);
            } else {
                state.history_focus = HistoryFocusItem::CompareBtn;
            }
        }
        return;
    }

    if ((buttons_pressed & NavButton::Down) != 0U) {
        if (state.history_focus == HistoryFocusItem::CompareBtn ||
            state.history_focus == HistoryFocusItem::ClearBtn) {
            if (!state.history_run_ids.empty()) {
                state.history_focus = HistoryFocusItem::RunsList;
                state.history_cursor = 0U;
                state.content_scroll = 0U;
            }
        } else if (state.history_focus == HistoryFocusItem::RunsList) {
            if (state.history_cursor + 1U < state.history_run_ids.size()) {
                ++state.history_cursor;
                keep_history_cursor_in_view(state);
            }
        }
        return;
    }

    if ((buttons_pressed & NavButton::A) != 0U) {
        if (state.history_focus == HistoryFocusItem::CompareBtn) {
            try_open_comparison(state);
        } else if (state.history_focus == HistoryFocusItem::ClearBtn) {
            if (state.history_run_ids.empty()) {
                state.cta_notice = tr(Str::NoticeNothingToClear);
            } else {
                state.confirm_clear_history = true;
                state.cta_notice.clear();
            }
        } else if (state.history_focus == HistoryFocusItem::RunsList &&
                   state.history_cursor < state.history_run_ids.size()) {
            toggle_history_slot(state, state.history_run_ids[state.history_cursor]);
        }
        return;
    }

    if ((buttons_pressed & NavButton::X) != 0U) {
        if (state.history_focus == HistoryFocusItem::RunsList &&
            state.history_cursor < state.history_run_ids.size()) {
            const std::string& id = state.history_run_ids[state.history_cursor];
            state.selected_run_a_id = id;
            if (state.selected_run_b_id == id) {
                state.selected_run_b_id.clear();
            }
        }
        return;
    }

    if ((buttons_pressed & NavButton::Y) != 0U) {
        if (state.history_focus == HistoryFocusItem::RunsList &&
            state.history_cursor < state.history_run_ids.size()) {
            const std::string& id = state.history_run_ids[state.history_cursor];
            state.selected_run_b_id = id;
            if (state.selected_run_a_id == id) {
                state.selected_run_a_id.clear();
            }
        }
        return;
    }
}

bool handle_history_touch(AppState& state, const TouchInput& touch) {
    if (state.history_view_mode == HistoryViewMode::Compare) {
        if (in_rect(touch.x_logical,
                    touch.y_logical,
                    kCompareBackX0,
                    kCompareBackY0,
                    kCompareBackX1,
                    kCompareBackY1)) {
            state.history_view_mode = HistoryViewMode::List;
            state.content_scroll = 0U;
            keep_history_cursor_in_view(state);
            return true;
        }
        return false;
    }

    if (state.confirm_clear_history) {
        if (in_rect(touch.x_logical, touch.y_logical, kBtnLeftX0, kBtnY0, kBtnLeftX1, kBtnY1)) {
            execute_clear_confirm(state);
            return true;
        }
        if (in_rect(touch.x_logical, touch.y_logical, kBtnRightX0, kBtnY0, kBtnRightX1, kBtnY1)) {
            state.confirm_clear_history = false;
            state.cta_notice = tr(Str::NoticeClearCancelled);
            return true;
        }
        return true;
    }

    if (in_rect(touch.x_logical, touch.y_logical, kBtnLeftX0, kBtnY0, kBtnLeftX1, kBtnY1)) {
        state.focus_zone = FocusZone::Content;
        state.history_focus = HistoryFocusItem::CompareBtn;
        try_open_comparison(state);
        return true;
    }
    if (in_rect(touch.x_logical, touch.y_logical, kBtnRightX0, kBtnY0, kBtnRightX1, kBtnY1)) {
        state.focus_zone = FocusZone::Content;
        state.history_focus = HistoryFocusItem::ClearBtn;
        if (state.history_run_ids.empty()) {
            state.cta_notice = tr(Str::NoticeNothingToClear);
        } else {
            state.confirm_clear_history = true;
            state.cta_notice.clear();
        }
        return true;
    }

    if (touch.x_logical >= kContentX0 && touch.x_logical <= kContentX1 &&
        touch.y_logical >= kHistoryListY0) {
        for (std::size_t vis = 0U; vis < kMaxVisibleHistoryRows; ++vis) {
            const std::int32_t y0 = kHistoryListY0 + static_cast<std::int32_t>(vis) * kHistoryRowStep;
            const std::int32_t y1 = y0 + kHistoryRowH;
            if (touch.y_logical >= y0 && touch.y_logical <= y1) {
                const std::size_t idx = state.content_scroll + vis;
                if (idx < state.history_run_ids.size()) {
                    state.focus_zone = FocusZone::Content;
                    state.history_focus = HistoryFocusItem::RunsList;
                    state.history_cursor = idx;
                    toggle_history_slot(state, state.history_run_ids[idx]);
                }
                return true;
            }
        }
    }
    return false;
}

}  // namespace

const char* page_label(PageId page) noexcept {
    const auto idx = static_cast<std::size_t>(page);
    if (idx >= kPageLabels.size()) {
        return tr(Str::PageOverview);
    }
    return tr(kPageLabels[idx]);
}

std::uint32_t translate_left_stick(std::int32_t stick_x, std::int32_t stick_y) noexcept {
    std::uint32_t mask = 0U;
    if (stick_x <= -kStickDeadzone) {
        mask |= NavButton::Left;
    } else if (stick_x >= kStickDeadzone) {
        mask |= NavButton::Right;
    }
    if (stick_y >= kStickDeadzone) {
        mask |= NavButton::Up;
    } else if (stick_y <= -kStickDeadzone) {
        mask |= NavButton::Down;
    }
    return mask;
}

void AppState::set_history_run_ids(std::vector<std::string> ids) {
    history_run_ids = std::move(ids);
    if (history_run_ids.empty()) {
        history_cursor = 0U;
        selected_run_a_id.clear();
        selected_run_b_id.clear();
        history_view_mode = HistoryViewMode::List;
        return;
    }
    if (history_cursor >= history_run_ids.size()) {
        history_cursor = history_run_ids.size() - 1U;
    }
    if (!contains_id(history_run_ids, selected_run_a_id)) {
        selected_run_a_id.clear();
    }
    if (!contains_id(history_run_ids, selected_run_b_id)) {
        selected_run_b_id.clear();
    }
    if (!can_open_comparison(*this) && history_view_mode == HistoryViewMode::Compare) {
        history_view_mode = HistoryViewMode::List;
    }
}

void AppState::apply_buttons(std::uint32_t buttons_pressed) {
    if (gpu_handoff_notice.has_value()) {
        if ((buttons_pressed & NavButton::B) != 0U) {
            pending_cancel_request = true;
            cta_notice = tr(Str::NoticeCancelling);
        } else if ((buttons_pressed & NavButton::A) != 0U) {
            pending_gpu_handoff_start_now = true;
        }
        return;
    }

    if (benchmark_running) {
        if ((buttons_pressed & NavButton::B) != 0U) {
            pending_cancel_request = true;
            cta_notice = tr(Str::NoticeCancelling);
        }
        return;
    }

    if (benchmark_confirmation) {
        if ((buttons_pressed & NavButton::B) != 0U) {
            close_benchmark_confirmation(*this, false);
            return;
        }
        if (auto& options = benchmark_confirmation->host_allocation; options) {
            if ((buttons_pressed & NavButton::X) != 0U) {
                cycle_allocation_ceiling(*options);
            }
            if ((buttons_pressed & NavButton::Y) != 0U) {
                cycle_allocation_alignment(*options);
            }
        }
        if ((buttons_pressed & (NavButton::Left | NavButton::Up)) != 0U) {
            benchmark_confirmation->start_focused = false;
        } else if ((buttons_pressed & (NavButton::Right | NavButton::Down)) != 0U) {
            benchmark_confirmation->start_focused = true;
        }
        if ((buttons_pressed & NavButton::A) != 0U) {
            close_benchmark_confirmation(*this, benchmark_confirmation->start_focused);
        }
        return;
    }

    if ((buttons_pressed & NavButton::Plus) != 0U) {
        should_exit = true;
        return;
    }

    if (focus_zone == FocusZone::Sidebar) {
        if ((buttons_pressed & NavButton::Up) != 0U && focused_nav_index > 0U) {
            --focused_nav_index;
        }
        if ((buttons_pressed & NavButton::Down) != 0U &&
            focused_nav_index + 1U < kSidebarItemCount) {
            ++focused_nav_index;
        }
        if ((buttons_pressed & NavButton::A) != 0U) {
            activate_page(*this, static_cast<PageId>(focused_nav_index));
        } else if ((buttons_pressed & NavButton::Right) != 0U) {
            focus_zone = FocusZone::Content;
            if (active_page == PageId::History && history_run_ids.empty()) {
                history_focus = HistoryFocusItem::ClearBtn;
            }
        } else if ((buttons_pressed & NavButton::B) != 0U && active_page != PageId::Overview) {
            activate_page(*this, PageId::Overview);
        }
        return;
    }

    // FocusZone::Content
    detail::SuiteNavModel nav_model{};
    if (suite_nav_model_for(active_page, nav_model)) {
        handle_declarative_suite_buttons(*this, detail::suite_page_descriptor(nav_model),
                                         buttons_pressed);
        return;
    }
    if (active_page == PageId::History) {
        handle_history_buttons(*this, buttons_pressed);
        return;
    }

    if (active_page == PageId::Overview && overview_focus == OverviewFocusItem::Compare &&
        (buttons_pressed & NavButton::Left) != 0U) {
        overview_focus = OverviewFocusItem::BenchmarkCta;
        return;
    }
    if ((buttons_pressed & NavButton::Left) != 0U || (buttons_pressed & NavButton::B) != 0U) {
        focus_zone = FocusZone::Sidebar;
        focused_nav_index = static_cast<std::size_t>(active_page);
        return;
    }

    if (active_page == PageId::Overview) {
        if ((buttons_pressed & NavButton::Y) != 0U) {
            open_history(*this);
            return;
        }
        if ((buttons_pressed & NavButton::Right) != 0U) {
            overview_focus = OverviewFocusItem::Compare;
        }
        if ((buttons_pressed & NavButton::Up) != 0U) {
            overview_focus = OverviewFocusItem::ContextStrip;
        }
        if ((buttons_pressed & NavButton::Down) != 0U) {
            overview_focus = OverviewFocusItem::BenchmarkCta;
        }
        if ((buttons_pressed & NavButton::X) != 0U) {
            toggle_overview_profile(*this);
        }
        if ((buttons_pressed & NavButton::A) != 0U) {
            if (overview_focus == OverviewFocusItem::ContextStrip) {
                activate_page(*this, PageId::SystemInfo);
            } else if (overview_focus == OverviewFocusItem::Compare) {
                open_history(*this);
            } else {
                request_benchmark(*this, "full", overview_profile, Str::SuitePerformance);
            }
        }
        return;
    }

    if (max_content_scroll > 0U) {
        if ((buttons_pressed & NavButton::Up) != 0U && content_scroll > 0U) {
            --content_scroll;
        }
        if ((buttons_pressed & NavButton::Down) != 0U && content_scroll < max_content_scroll) {
            ++content_scroll;
        }
    }
}

void AppState::apply_touch(const TouchInput& touch) {
    if (!touch.active) {
        prev_touch_active = false;
        return;
    }

    if (gpu_handoff_notice.has_value()) {
        if (prev_touch_active) return;
        prev_touch_active = true;
        if (in_rect(touch.x_logical, touch.y_logical, kBtnLeftX0, 266, kBtnLeftX1, 300)) {
            pending_cancel_request = true;
            cta_notice = tr(Str::NoticeCancelling);
        } else if (in_rect(touch.x_logical, touch.y_logical, kBtnRightX0, 266, kBtnRightX1, 300)) {
            pending_gpu_handoff_start_now = true;
        }
        return;
    }

    if (benchmark_running) {
        if (!prev_touch_active) {
            prev_touch_active = true;
            if (in_rect(touch.x_logical, touch.y_logical, kContentX0, kCtaY0, kContentX1, kCtaY1)) {
                pending_cancel_request = true;
                cta_notice = tr(Str::NoticeCancelling);
            }
        }
        return;
    }

    if (benchmark_confirmation) {
        if (prev_touch_active) return;
        prev_touch_active = true;
        if (auto& options = benchmark_confirmation->host_allocation; options) {
            if (in_rect(touch.x_logical, touch.y_logical, kBtnLeftX0, kHostAllocationOptionsY,
                        kBtnLeftX1, kHostAllocationOptionsY + 34)) {
                cycle_allocation_ceiling(*options);
                return;
            }
            if (in_rect(touch.x_logical, touch.y_logical, kBtnRightX0, kHostAllocationOptionsY,
                        kBtnRightX1, kHostAllocationOptionsY + 34)) {
                cycle_allocation_alignment(*options);
                return;
            }
        }
        if (in_rect(touch.x_logical, touch.y_logical, kBtnLeftX0, 266, kBtnLeftX1, 300)) {
            close_benchmark_confirmation(*this, false);
        } else if (in_rect(touch.x_logical, touch.y_logical, kBtnRightX0, 266, kBtnRightX1, 300)) {
            close_benchmark_confirmation(*this, true);
        }
        return;
    }

    if (prev_touch_active) {
        if (max_content_scroll > 0U && touch.x_logical >= kContentX0) {
            const std::int32_t dy = touch.y_logical - touch_drag_last_y;
            if (dy <= -16 && content_scroll < max_content_scroll) {
                ++content_scroll;
                touch_drag_last_y = touch.y_logical;
            } else if (dy >= 16 && content_scroll > 0U) {
                --content_scroll;
                touch_drag_last_y = touch.y_logical;
            }
        }
        if (active_page == PageId::History && history_view_mode == HistoryViewMode::List &&
            content_scroll < history_run_ids.size()) {
            const auto last_visible = std::min(history_run_ids.size() - 1U,
                                               content_scroll + kMaxVisibleHistoryRows - 1U);
            history_cursor = std::clamp(history_cursor, content_scroll, last_visible);
        }
        return;
    }

    prev_touch_active = true;
    touch_drag_last_y = touch.y_logical;

    if (touch.x_logical >= kSidebarX0 && touch.x_logical <= kSidebarX1) {
        for (std::size_t i = 0; i < kSidebarItemCount; ++i) {
            const std::int32_t y0 = kSidebarY0 + static_cast<std::int32_t>(i) * kSidebarRowStep;
            const std::int32_t y1 = y0 + kSidebarRowH;
            if (touch.y_logical >= y0 && touch.y_logical <= y1) {
                activate_page(*this, static_cast<PageId>(i));
                focus_zone = FocusZone::Sidebar;
                return;
            }
        }
    }

    if (active_page == PageId::Overview) {
        if (in_rect(touch.x_logical,
                    touch.y_logical,
                    kContentX0,
                    kContextStripY0,
                    kContentX1,
                    kContextStripY1)) {
            activate_page(*this, PageId::SystemInfo);
            focus_zone = FocusZone::Content;
            return;
        }
        if (in_rect(touch.x_logical,
                    touch.y_logical,
                    kContentX0,
                    kCtaY0,
                    kContentX1,
                    kCtaY1)) {
            if (touch.x_logical >= 485) {
                open_history(*this);
                return;
            }
            if (touch.x_logical > 475) return;
            focus_zone = FocusZone::Content;
            overview_focus = OverviewFocusItem::BenchmarkCta;
            request_benchmark(*this, "full", overview_profile, Str::SuitePerformance);
            return;
        }
        if (in_rect(touch.x_logical,
                    touch.y_logical,
                    kContentX0,
                    kOverviewProfileY0,
                    kContentX1,
                    kOverviewProfileY1)) {
            focus_zone = FocusZone::Content;
            toggle_overview_profile(*this);
            return;
        }
    }

    detail::SuiteNavModel nav_model{};
    if (suite_nav_model_for(active_page, nav_model) &&
        handle_declarative_suite_touch(*this, detail::suite_page_descriptor(nav_model), touch)) {
        return;
    }
    if (active_page == PageId::History) {
        if (handle_history_touch(*this, touch)) {
            return;
        }
    }
}

std::vector<FooterHint> footer_hints(const AppState& state) {
    using K = HintKey;
    if (state.gpu_handoff_notice.has_value()) {
        return {{K::A, tr(Str::GpuHandoffStartNow)}, {K::B, tr(Str::HintCancel)}};
    }
    if (state.benchmark_running) {
        return {{K::B, tr(Str::HintCancelBenchmark)}};
    }
    if (state.benchmark_confirmation) {
        return {{K::Dpad, tr(Str::HintChoose)}, {K::A, tr(Str::HintSelect)}, {K::B, tr(Str::HintBack)}};
    }
    if (state.focus_zone == FocusZone::Sidebar) {
        if (state.focused_nav_index != static_cast<std::size_t>(state.active_page)) {
            return {{K::A, tr(Str::HintOpen)}, {K::B, tr(Str::HintBack)}, {K::Plus, tr(Str::HintExit)}};
        }
        if (state.active_page != PageId::Overview) {
            return {{K::Dpad, tr(Str::HintContent)}, {K::B, tr(Str::PageOverview)}, {K::Plus, tr(Str::HintExit)}};
        }
        return {{K::A, tr(Str::HintSelect)}, {K::Dpad, tr(Str::HintBenchmark)}, {K::Plus, tr(Str::HintExit)}};
    }

    const std::vector<FooterHint> scroll = {
        {K::Dpad, tr(Str::HintScroll)}, {K::B, tr(Str::HintSidebar)}, {K::Plus, tr(Str::HintExit)}};
    if (state.active_page == PageId::Overview) {
        if (state.overview_focus == OverviewFocusItem::ContextStrip) {
            return {{K::A, tr(Str::PageSystemInfo)}, {K::B, tr(Str::HintSidebar)}, {K::Plus, tr(Str::HintExit)}};
        }
        return {{K::A, tr(state.overview_focus == OverviewFocusItem::Compare ? Str::HintCompare : Str::HintRun)},
                {K::X, tr(Str::HintProfile)}, {K::Y, tr(Str::HintCompare)}, {K::B, tr(Str::HintSidebar)}};
    }
    const auto run_hints = [&](Str suite) -> std::vector<FooterHint> {
        return {{K::A, i18n::tr_fmt(Str::HintRunSuite, {tr(suite)})},
                {K::Dpad, tr(Str::HintProfile)},
                {K::B, tr(Str::HintSidebar)}};
    };
    if (state.active_page == PageId::Cpu) {
        return state.cpu_focus == CpuFocusItem::ResultsList ? scroll : run_hints(Str::PageCpu);
    }
    if (state.active_page == PageId::Gpu) {
        return state.gpu_focus == GpuFocusItem::ResultsList ? scroll : run_hints(Str::PageGpu);
    }
    if (state.active_page == PageId::Memory) {
        return state.memory_focus == MemoryFocusItem::ResultsList ? scroll : run_hints(Str::PageMemory);
    }
    if (state.active_page == PageId::Storage) {
        return state.storage_focus == StorageFocusItem::ResultsList ? scroll : run_hints(Str::PageStorage);
    }
    if (state.active_page == PageId::StressTest) {
        if (state.stress_focus == StressFocusItem::ResultsList) {
            return scroll;
        }
        return {{K::A, tr(Str::HintSelect)},
                {K::X, tr(Str::StressHintPreset)},
                {K::B, tr(Str::HintSidebar)}};
    }
    if (state.active_page == PageId::HostProfile) {
        if (state.host_profile_focus == HostProfileFocusItem::ResultsList) {
            return scroll;
        }
        const Str action = state.host_profile_focus == HostProfileFocusItem::AllocationTest
                               ? Str::HostBtnAllocation
                               : Str::HostBtnScan;
        return {{K::A, tr(action)}, {K::B, tr(Str::HintSidebar)}};
    }
    if (state.active_page == PageId::History) {
        if (state.history_view_mode == HistoryViewMode::Compare) {
            return {{K::Dpad, tr(Str::HintScroll)}, {K::B, tr(Str::HintBackToHistory)}, {K::Plus, tr(Str::HintExit)}};
        }
        if (state.confirm_clear_history) {
            return {{K::A, tr(Str::HintConfirmClear)}, {K::B, tr(Str::HintCancel)}};
        }
        return {{K::A, tr(Str::HintSelectAB)}, {K::X, tr(Str::HintSetA)}, {K::Y, tr(Str::HintSetB)},
                {K::B, tr(Str::HintSidebar)}};
    }
    if (state.max_content_scroll > 0U) return scroll;
    return {{K::B, tr(Str::HintSidebar)}, {K::Plus, tr(Str::HintExit)}};
}

}  // namespace kaibench::ui
