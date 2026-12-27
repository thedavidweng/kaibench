#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace kaibench::ui::detail {

struct LogicalRect {
    std::int32_t x0{0};
    std::int32_t y0{0};
    std::int32_t x1{0};
    std::int32_t y1{0};
};

constexpr bool contains_logical_point(LogicalRect rect,
                                      std::int32_t x,
                                      std::int32_t y) noexcept {
    return x >= rect.x0 && x <= rect.x1 && y >= rect.y0 && y <= rect.y1;
}

enum class SuiteNavModel : std::uint8_t {
    Suite = 0,
    Storage = 1,
    Stress = 2,
    HostProfile = 3,
};

enum class NavItemAction : std::uint8_t {
    SuiteQuick,
    SuiteStandard,
    StorageQuick,
    StorageStandard,
    StorageSweep,
    StressPreset,
    StressCpu,
    StressGpu,
    HostScan,
    HostAllocation,
};

enum class NavXAction : std::uint8_t {
    None,
    StorageSweep,
    StressCyclePreset,
};

struct NavButtonItem {
    LogicalRect rect{};
    std::uint8_t focus_index{0};
    NavItemAction action{NavItemAction::SuiteQuick};
};

struct SuitePageDescriptor {
    std::uint8_t button_count{0};
    std::uint8_t up_focus_index{0};
    NavXAction x_action{NavXAction::None};
    bool x_before_navigation{false};
    std::array<NavButtonItem, 3> buttons{};
};

inline constexpr std::array<SuitePageDescriptor, 4> kSuitePageDescriptors{{
    SuitePageDescriptor{
        2,
        0,
        NavXAction::None,
        false,
        std::array<NavButtonItem, 3>{
            NavButtonItem{LogicalRect{175, 112, 391, 146}, 0, NavItemAction::SuiteQuick},
            NavButtonItem{LogicalRect{401, 112, 618, 146}, 1, NavItemAction::SuiteStandard},
            NavButtonItem{},
        }},
    SuitePageDescriptor{
        3,
        0,
        NavXAction::StorageSweep,
        false,
        std::array<NavButtonItem, 3>{
            NavButtonItem{LogicalRect{175, 112, 316, 146}, 0, NavItemAction::StorageQuick},
            NavButtonItem{LogicalRect{326, 112, 467, 146}, 1, NavItemAction::StorageStandard},
            NavButtonItem{LogicalRect{477, 112, 618, 146}, 2, NavItemAction::StorageSweep},
        }},
    SuitePageDescriptor{
        3,
        1,
        NavXAction::StressCyclePreset,
        true,
        std::array<NavButtonItem, 3>{
            NavButtonItem{LogicalRect{175, 112, 316, 146}, 0, NavItemAction::StressPreset},
            NavButtonItem{LogicalRect{326, 112, 467, 146}, 1, NavItemAction::StressCpu},
            NavButtonItem{LogicalRect{477, 112, 618, 146}, 2, NavItemAction::StressGpu},
        }},
    SuitePageDescriptor{
        2,
        0,
        NavXAction::None,
        false,
        std::array<NavButtonItem, 3>{
            NavButtonItem{LogicalRect{175, 112, 391, 146}, 0, NavItemAction::HostScan},
            NavButtonItem{LogicalRect{401, 112, 618, 146}, 1, NavItemAction::HostAllocation},
            NavButtonItem{},
        }},
}};

constexpr const SuitePageDescriptor& suite_page_descriptor(SuiteNavModel model) noexcept {
    return kSuitePageDescriptors[static_cast<std::size_t>(model)];
}

}  // namespace kaibench::ui::detail
