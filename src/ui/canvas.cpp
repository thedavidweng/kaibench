#include "ui/canvas.hpp"

#include "ui/detail/span_raster.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace kaibench::ui {

namespace {

std::int32_t scale_coord(std::int32_t logical,
                         std::int32_t physical_extent,
                         std::int32_t logical_extent) noexcept {
    return (logical * physical_extent) / logical_extent;
}

// 4x4 subpixel coverage in 1/8th-pixel units (subpixel centers at px*8 + {1,3,5,7}).
bool inside_rounded_rect_sub8(std::int64_t sx8,
                                std::int64_t sy8,
                                std::int64_t x0_8,
                                std::int64_t y0_8,
                                std::int64_t x1_8,
                                std::int64_t y1_8,
                                std::int64_t r8) noexcept {
    if (sx8 < x0_8 || sx8 >= x1_8 || sy8 < y0_8 || sy8 >= y1_8) {
        return false;
    }
    if (r8 <= 0) {
        return true;
    }
    const bool in_left = sx8 < x0_8 + r8;
    const bool in_right = sx8 >= x1_8 - r8;
    const bool in_top = sy8 < y0_8 + r8;
    const bool in_bottom = sy8 >= y1_8 - r8;
    if ((!in_left && !in_right) || (!in_top && !in_bottom)) {
        return true;
    }
    const std::int64_t cx8 = in_left ? x0_8 + r8 : x1_8 - r8;
    const std::int64_t cy8 = in_top ? y0_8 + r8 : y1_8 - r8;
    const std::int64_t dx = sx8 - cx8;
    const std::int64_t dy = sy8 - cy8;
    return dx * dx + dy * dy <= r8 * r8;
}

std::uint8_t coverage_from_hits_16(int hits) noexcept {
    if (hits <= 0) return 0U;
    if (hits >= 16) return 255U;
    return static_cast<std::uint8_t>((hits * 255 + 8) / 16);
}

struct DistanceBounds8 {
    std::int64_t nearest2{0};
    std::int64_t farthest2{0};
};

struct CircleRejection8 {
    std::int64_t cx8{0};
    std::int64_t cy8{0};
    std::int64_t outer2{0};
    std::int64_t inner2{0};
};

DistanceBounds8 circle_sample_distance_bounds8(std::int32_t px,
                                               std::int32_t py,
                                               std::int64_t cx8,
                                               std::int64_t cy8) noexcept {
    const std::int64_t x0 = static_cast<std::int64_t>(px) * 8 + 1;
    const std::int64_t y0 = static_cast<std::int64_t>(py) * 8 + 1;
    const std::int64_t x1 = x0 + 6;
    const std::int64_t y1 = y0 + 6;
    const std::int64_t nearest_x = std::clamp(cx8, x0, x1);
    const std::int64_t nearest_y = std::clamp(cy8, y0, y1);
    const std::int64_t ndx = cx8 - nearest_x;
    const std::int64_t ndy = cy8 - nearest_y;
    const std::int64_t fdx = std::max(std::llabs(cx8 - x0), std::llabs(cx8 - x1));
    const std::int64_t fdy = std::max(std::llabs(cy8 - y0), std::llabs(cy8 - y1));
    return {ndx * ndx + ndy * ndy, fdx * fdx + fdy * fdy};
}

template <typename Contains>
void rasterize_ssaa_box(Canvas& canvas,
                        std::int32_t bx0,
                        std::int32_t by0,
                        std::int32_t bx1,
                        std::int32_t by1,
                        Color color,
                        Contains&& contains,
                        const CircleRejection8* circle_reject = nullptr) noexcept {
    const std::int32_t cx0 = std::max<std::int32_t>(0, bx0);
    const std::int32_t cy0 = std::max<std::int32_t>(0, by0);
    const std::int32_t cx1 = std::min<std::int32_t>(canvas.width_px(), bx1);
    const std::int32_t cy1 = std::min<std::int32_t>(canvas.height_px(), by1);
    for (std::int32_t py = cy0; py < cy1; ++py) {
        std::int32_t run_start = -1;
        for (std::int32_t px = cx0; px < cx1; ++px) {
            bool fully_inside = false;
            if (circle_reject != nullptr) {
                const DistanceBounds8 bounds =
                    circle_sample_distance_bounds8(px, py, circle_reject->cx8, circle_reject->cy8);
                const bool outside_outer = bounds.nearest2 > circle_reject->outer2;
                const bool inside_hole =
                    circle_reject->inner2 > 0 && bounds.farthest2 < circle_reject->inner2;
                if (outside_outer || inside_hole) {
                    if (run_start >= 0) {
                        canvas.blend_full_span_px(run_start, px, py, color);
                        run_start = -1;
                    }
                    continue;
                }
                const bool clear_of_hole =
                    circle_reject->inner2 == 0 || bounds.nearest2 > circle_reject->inner2;
                fully_inside = bounds.farthest2 <= circle_reject->outer2 && clear_of_hole;
            }
            int hits = 16;
            if (!fully_inside) {
                hits = 0;
                for (int sy = 0; sy < 4; ++sy) {
                    const std::int64_t sy8 = static_cast<std::int64_t>(py) * 8 + sy * 2 + 1;
                    for (int sx = 0; sx < 4; ++sx) {
                        const std::int64_t sx8 = static_cast<std::int64_t>(px) * 8 + sx * 2 + 1;
                        if (contains(sx8, sy8)) {
                            ++hits;
                        }
                    }
                }
            }
            if (hits == 16) {
                if (run_start < 0) {
                    run_start = px;
                }
                continue;
            }
            if (run_start >= 0) {
                canvas.blend_full_span_px(run_start, px, py, color);
                run_start = -1;
            }
            if (hits > 0) {
                canvas.blend_pixel_px(px, py, color, coverage_from_hits_16(hits));
            }
        }
        if (run_start >= 0) {
            canvas.blend_full_span_px(run_start, cx1, py, color);
        }
    }
}

struct MirroredCornerBox {
    std::int32_t x0{0};
    std::int32_t y0{0};
    std::int32_t x1{0};
    std::int32_t y1{0};
    bool flip_x{false};
    bool flip_y{false};
};

template <typename Contains>
void rasterize_mirrored_corner_coverage(Canvas& canvas,
                                        const std::array<MirroredCornerBox, 4>& boxes,
                                        std::int32_t span,
                                        Color color,
                                        std::int64_t corner_cx8,
                                        std::int64_t corner_cy8,
                                        std::int64_t outer_r8,
                                        std::int64_t inner_r8,
                                        Contains&& contains) noexcept {
    std::array<std::uint8_t, 128U * 128U> coverage;
    const std::int32_t base_x = boxes[0].x0;
    const std::int32_t base_y = boxes[0].y0;
    const std::int64_t outer2 = outer_r8 * outer_r8;
    const std::int64_t inner2 = inner_r8 * inner_r8;
    for (std::int32_t ly = 0; ly < span; ++ly) {
        for (std::int32_t lx = 0; lx < span; ++lx) {
            const DistanceBounds8 bounds = circle_sample_distance_bounds8(
                base_x + lx, base_y + ly, corner_cx8, corner_cy8);
            int hits = 0;
            if (bounds.nearest2 <= outer2 &&
                (inner2 == 0 || bounds.farthest2 >= inner2)) {
                const bool clear_of_hole = inner2 == 0 || bounds.nearest2 > inner2;
                hits = bounds.farthest2 <= outer2 && clear_of_hole ? 16 : 0;
                if (hits == 0) {
                    for (int sy = 0; sy < 4; ++sy) {
                        const std::int64_t sy8 =
                            static_cast<std::int64_t>(base_y + ly) * 8 + sy * 2 + 1;
                        for (int sx = 0; sx < 4; ++sx) {
                            const std::int64_t sx8 =
                                static_cast<std::int64_t>(base_x + lx) * 8 + sx * 2 + 1;
                            if (contains(sx8, sy8)) {
                                ++hits;
                            }
                        }
                    }
                }
            }
            coverage[static_cast<std::size_t>(ly * span + lx)] = coverage_from_hits_16(hits);
        }
    }

    for (const MirroredCornerBox& box : boxes) {
        const std::int32_t cx0 = std::max<std::int32_t>(0, box.x0);
        const std::int32_t cy0 = std::max<std::int32_t>(0, box.y0);
        const std::int32_t cx1 = std::min<std::int32_t>(canvas.width_px(), box.x1);
        const std::int32_t cy1 = std::min<std::int32_t>(canvas.height_px(), box.y1);
        for (std::int32_t py = cy0; py < cy1; ++py) {
            std::int32_t run_start = -1;
            for (std::int32_t px = cx0; px < cx1; ++px) {
                std::int32_t lx = px - box.x0;
                std::int32_t ly = py - box.y0;
                if (box.flip_x) lx = span - 1 - lx;
                if (box.flip_y) ly = span - 1 - ly;
                const std::uint8_t cov = coverage[static_cast<std::size_t>(ly * span + lx)];
                if (cov == 255U) {
                    if (run_start < 0) run_start = px;
                    continue;
                }
                if (run_start >= 0) {
                    canvas.blend_full_span_px(run_start, px, py, color);
                    run_start = -1;
                }
                if (cov != 0U) {
                    canvas.blend_pixel_px(px, py, color, cov);
                }
            }
            if (run_start >= 0) {
                canvas.blend_full_span_px(run_start, cx1, py, color);
            }
        }
    }
}

}  // namespace

Canvas::Canvas(std::uint32_t* pixels,
               std::int32_t width_px,
               std::int32_t height_px,
               std::int32_t stride_pixels) noexcept
    : pixels_(pixels),
      width_px_(width_px > 0 ? width_px : 0),
      height_px_(height_px > 0 ? height_px : 0),
      stride_pixels_(stride_pixels > 0 ? stride_pixels : 0) {}

void Canvas::set_display_dimensions_px(std::int32_t disp_width_px,
                                       std::int32_t disp_height_px) noexcept {
    display_width_px_ = disp_width_px > 0 ? disp_width_px : 0;
    display_height_px_ = disp_height_px > 0 ? disp_height_px : 0;
}

std::int32_t Canvas::scale_x(std::int32_t logical_x) const noexcept {
    return scale_coord(logical_x, width_px_, kLogicalWidth);
}

std::int32_t Canvas::scale_y(std::int32_t logical_y) const noexcept {
    return scale_coord(logical_y, height_px_, kLogicalHeight);
}

bool Canvas::is_integer_scale() const noexcept {
    if (width_px_ <= 0 || height_px_ <= 0) {
        return false;
    }
    return (width_px_ % kLogicalWidth) == 0 && (height_px_ % kLogicalHeight) == 0 &&
           (width_px_ / kLogicalWidth) == (height_px_ / kLogicalHeight);
}

std::int32_t Canvas::integer_scale_factor() const noexcept {
    return is_integer_scale() ? (width_px_ / kLogicalWidth) : 0;
}

FramebufferScalingKind Canvas::scaling_kind() const noexcept {
    if (width_px_ <= 0 || height_px_ <= 0) {
        return FramebufferScalingKind::Unknown;
    }
    if (display_width_px_ > 0 && display_height_px_ > 0) {
        if (width_px_ == 1280 && height_px_ == 720 &&
            display_width_px_ == 1920 && display_height_px_ == 1080) {
            return FramebufferScalingKind::Upscaled720pTo1080p;
        }
        if (width_px_ == 1920 && height_px_ == 1080 &&
            display_width_px_ == 1920 && display_height_px_ == 1080) {
            return FramebufferScalingKind::Native1080p;
        }
        if (width_px_ == 1280 && height_px_ == 720 &&
            display_width_px_ == 1280 && display_height_px_ == 720) {
            return FramebufferScalingKind::Native720p;
        }
        return FramebufferScalingKind::Custom;
    }
    if (width_px_ == 1920 && height_px_ == 1080) {
        return FramebufferScalingKind::Native1080p;
    }
    if (width_px_ == 1280 && height_px_ == 720) {
        return FramebufferScalingKind::Native720p;
    }
    return FramebufferScalingKind::Custom;
}

std::string Canvas::scaling_label() const {
    char buf[128];
    const auto kind = scaling_kind();
    const bool has_disp = (display_width_px_ > 0 && display_height_px_ > 0);
    switch (kind) {
        case FramebufferScalingKind::Native1080p:
            if (has_disp) {
                return "Native 1080p (3x) \xC2\xB7 1920x1080 FB / 1920x1080 Disp";
            }
            return "1080p FB (3x logical, display probe N/A)";
        case FramebufferScalingKind::Native720p:
            if (has_disp) {
                return "Native 720p (2x) \xC2\xB7 1280x720 FB / 1280x720 Disp";
            }
            return "720p FB (2x logical, display probe N/A)";
        case FramebufferScalingKind::Upscaled720pTo1080p:
            return "720p upscaled (1280x720 FB -> 1920x1080 Disp)";
        case FramebufferScalingKind::Custom:
            if (has_disp) {
                std::snprintf(buf, sizeof(buf), "%dx%d FB -> %dx%d Disp",
                              width_px_, height_px_, display_width_px_, display_height_px_);
            } else {
                std::snprintf(buf, sizeof(buf), "%dx%d FB (custom scale)", width_px_, height_px_);
            }
            return std::string(buf);
        case FramebufferScalingKind::Unknown:
            return "Unknown";
    }
    return "Unknown";
}

void Canvas::clear(Color color) noexcept {
    fill_rect_px(0, 0, width_px_, height_px_, color);
}

void Canvas::put_pixel_px(std::int32_t x, std::int32_t y, Color color) noexcept {
    if (pixels_ == nullptr || x < 0 || y < 0 || x >= width_px_ || y >= height_px_ ||
        stride_pixels_ < width_px_) {
        return;
    }
    pixels_[static_cast<std::size_t>(y) * static_cast<std::size_t>(stride_pixels_) +
            static_cast<std::size_t>(x)] = color.to_abgr8888();
}

void Canvas::blend_uncovered_px(std::uint32_t& dst_px,
                                Color color,
                                std::uint8_t coverage) noexcept {
    if (coverage == 0U) {
        return;
    }
    const std::uint32_t eff_alpha = detail::div255_round(
        static_cast<std::uint32_t>(coverage) * static_cast<std::uint32_t>(color.a));
    if (eff_alpha == 0U) {
        return;
    }
    if (eff_alpha == 255U) {
        dst_px = Color{color.r, color.g, color.b, 255}.to_abgr8888();
        return;
    }
    const std::uint32_t src_rb = static_cast<std::uint32_t>(color.r) |
                                 (static_cast<std::uint32_t>(color.b) << 16U);
    dst_px = detail::blend_uncovered_word(dst_px, src_rb, color.g, eff_alpha);
}

void Canvas::blend_pixel_px(std::int32_t x,
                            std::int32_t y,
                            Color color,
                            std::uint8_t coverage) noexcept {
    if (pixels_ == nullptr || x < 0 || y < 0 || x >= width_px_ || y >= height_px_ ||
        stride_pixels_ < width_px_ || coverage == 0U) {
        return;
    }
    blend_uncovered_px(
        pixels_[static_cast<std::size_t>(y) * static_cast<std::size_t>(stride_pixels_) +
                static_cast<std::size_t>(x)],
        color, coverage);
}

void Canvas::blend_full_span_px(std::int32_t x0,
                                std::int32_t x1,
                                std::int32_t y,
                                Color color) noexcept {
    if (pixels_ == nullptr || x0 >= x1 || y < 0 || y >= height_px_ || stride_pixels_ < width_px_) {
        return;
    }
    const std::int32_t cx0 = std::max<std::int32_t>(0, x0);
    const std::int32_t cx1 = std::min<std::int32_t>(width_px_, x1);
    if (cx0 >= cx1) {
        return;
    }
    std::uint32_t* row =
        pixels_ + static_cast<std::size_t>(y) * static_cast<std::size_t>(stride_pixels_);
    const std::uint32_t packed = color.to_abgr8888();
    if (color.a == 255U) {
        detail::fill_span_words(row, cx0, cx1, packed);
        return;
    }
    if (color.a == 0U) {
        return;
    }
    const std::uint32_t src_rb = static_cast<std::uint32_t>(color.r) |
                                 (static_cast<std::uint32_t>(color.b) << 16U);
    const std::uint32_t alpha = color.a;
    for (std::int32_t px = cx0; px < cx1; ++px) {
        row[px] = detail::blend_uncovered_word(row[px], src_rb, color.g, alpha);
    }
}

void Canvas::blend_mask_px(std::int32_t x,
                           std::int32_t y,
                           std::int32_t w,
                           std::int32_t h,
                           const std::uint8_t* coverage,
                           Color color) noexcept {
    if (pixels_ == nullptr || coverage == nullptr || width_px_ <= 0 || height_px_ <= 0 ||
        stride_pixels_ < width_px_ || w <= 0 || h <= 0) {
        return;
    }
    const std::int32_t x0 = std::max<std::int32_t>(0, x);
    const std::int32_t y0 = std::max<std::int32_t>(0, y);
    const std::int32_t x1 = static_cast<std::int32_t>(
        std::min<std::int64_t>(width_px_, static_cast<std::int64_t>(x) + w));
    const std::int32_t y1 = static_cast<std::int32_t>(
        std::min<std::int64_t>(height_px_, static_cast<std::int64_t>(y) + h));
    if (x0 >= x1 || y0 >= y1) {
        return;
    }
    if (color.a == 0U) {
        return;
    }
    const std::uint32_t packed = Color{color.r, color.g, color.b, 255}.to_abgr8888();
    const std::uint32_t src_rb = static_cast<std::uint32_t>(color.r) |
                                 (static_cast<std::uint32_t>(color.b) << 16U);
    const std::uint32_t color_alpha = color.a;
    for (std::int32_t py = y0; py < y1; ++py) {
        const std::uint8_t* mask_row =
            coverage + (static_cast<std::size_t>(py - y) * static_cast<std::size_t>(w)) +
            static_cast<std::size_t>(x0 - x);
        std::uint32_t* dst_row =
            pixels_ + static_cast<std::size_t>(py) * static_cast<std::size_t>(stride_pixels_);
        for (std::int32_t px = x0; px < x1; ++px) {
            const std::uint8_t cov = mask_row[px - x0];
            if (cov == 0U) {
                continue;
            }
            if (cov == 255U && color_alpha == 255U) {
                dst_row[px] = packed;
                continue;
            }
            const std::uint32_t eff_alpha = color_alpha == 255U
                                                ? cov
                                                : detail::div255_round(cov * color_alpha);
            if (eff_alpha != 0U) {
                dst_row[px] =
                    detail::blend_uncovered_word(dst_row[px], src_rb, color.g, eff_alpha);
            }
        }
    }
}

void Canvas::fill_rect_px(std::int32_t x,
                          std::int32_t y,
                          std::int32_t w,
                          std::int32_t h,
                          Color color) noexcept {
    if (pixels_ == nullptr || width_px_ <= 0 || height_px_ <= 0 || stride_pixels_ < width_px_ ||
        w <= 0 || h <= 0) {
        return;
    }

    const std::int32_t x0 = std::max<std::int32_t>(0, x);
    const std::int32_t y0 = std::max<std::int32_t>(0, y);
    const std::int32_t x1 = std::min<std::int32_t>(width_px_, x + w);
    const std::int32_t y1 = std::min<std::int32_t>(height_px_, y + h);
    if (x0 >= x1 || y0 >= y1) {
        return;
    }

    const std::uint32_t packed = color.to_abgr8888();
    for (std::int32_t py = y0; py < y1; ++py) {
        std::uint32_t* row =
            pixels_ + static_cast<std::size_t>(py) * static_cast<std::size_t>(stride_pixels_);
        detail::fill_span_words(row, x0, x1, packed);
    }
}

void Canvas::fill_logical_rect(std::int32_t x,
                               std::int32_t y,
                               std::int32_t w,
                               std::int32_t h,
                               Color color) noexcept {
    if (width_px_ <= 0 || height_px_ <= 0 || w <= 0 || h <= 0) {
        return;
    }
    const std::int32_t px0 = scale_x(x);
    const std::int32_t py0 = scale_y(y);
    const std::int32_t px1 = scale_x(x + w);
    const std::int32_t py1 = scale_y(y + h);
    fill_rect_px(px0, py0, px1 - px0, py1 - py0, color);
}

void Canvas::draw_logical_border(std::int32_t x,
                                 std::int32_t y,
                                 std::int32_t w,
                                 std::int32_t h,
                                 Color color) noexcept {
    if (width_px_ <= 0 || height_px_ <= 0 || w <= 0 || h <= 0) {
        return;
    }
    const std::int32_t px0 = scale_x(x);
    const std::int32_t py0 = scale_y(y);
    const std::int32_t px1 = scale_x(x + w);
    const std::int32_t py1 = scale_y(y + h);
    const std::int32_t pw = px1 - px0;
    const std::int32_t ph = py1 - py0;
    const std::int32_t thickness = std::max<std::int32_t>(1, width_px_ / kLogicalWidth);
    fill_rect_px(px0, py0, pw, thickness, color);
    fill_rect_px(px0, py1 - thickness, pw, thickness, color);
    fill_rect_px(px0, py0, thickness, ph, color);
    fill_rect_px(px1 - thickness, py0, thickness, ph, color);
}

void Canvas::fill_logical_rounded_rect(std::int32_t x,
                                       std::int32_t y,
                                       std::int32_t w,
                                       std::int32_t h,
                                       std::int32_t radius,
                                       Color color) noexcept {
    if (pixels_ == nullptr || width_px_ <= 0 || height_px_ <= 0 || stride_pixels_ < width_px_ ||
        w <= 0 || h <= 0) {
        return;
    }
    const std::int32_t x0 = scale_x(x);
    const std::int32_t y0 = scale_y(y);
    const std::int32_t x1 = scale_x(x + w);
    const std::int32_t y1 = scale_y(y + h);
    const std::int32_t r = std::max<std::int32_t>(
        0, std::min({scale_x(radius), (x1 - x0) / 2, (y1 - y0) / 2}));

    if (r <= 0) {
        fill_rect_px(x0, y0, x1 - x0, y1 - y0, color);
        return;
    }

    // Fast-fill interior bands that have zero rounded corners.
    fill_rect_px(x0 + r, y0, (x1 - x0) - 2 * r, r, color);
    fill_rect_px(x0, y0 + r, x1 - x0, (y1 - y0) - 2 * r, color);
    fill_rect_px(x0 + r, y1 - r, (x1 - x0) - 2 * r, r, color);

    const std::int64_t x0_8 = static_cast<std::int64_t>(x0) * 8;
    const std::int64_t y0_8 = static_cast<std::int64_t>(y0) * 8;
    const std::int64_t x1_8 = static_cast<std::int64_t>(x1) * 8;
    const std::int64_t y1_8 = static_cast<std::int64_t>(y1) * 8;
    const std::int64_t r8 = static_cast<std::int64_t>(r) * 8;

    auto contains = [&](std::int64_t sx8, std::int64_t sy8) {
        return inside_rounded_rect_sub8(sx8, sy8, x0_8, y0_8, x1_8, y1_8, r8);
    };
    if (r <= 128) {
        const std::array<MirroredCornerBox, 4> boxes{{
            {x0, y0, x0 + r, y0 + r, false, false},
            {x1 - r, y0, x1, y0 + r, true, false},
            {x0, y1 - r, x0 + r, y1, false, true},
            {x1 - r, y1 - r, x1, y1, true, true},
        }};
        rasterize_mirrored_corner_coverage(*this, boxes, r, color, x0_8 + r8, y0_8 + r8, r8, 0,
                                            contains);
        return;
    }

    const std::int64_t r2_8 = r8 * r8;
    auto draw_corner_box = [&](std::int32_t bx0, std::int32_t by0, std::int32_t bx1,
                               std::int32_t by1, std::int64_t corner_cx8,
                               std::int64_t corner_cy8) {
        const CircleRejection8 reject{corner_cx8, corner_cy8, r2_8, 0};
        rasterize_ssaa_box(*this, bx0, by0, bx1, by1, color, contains, &reject);
    };

    draw_corner_box(x0, y0, x0 + r, y0 + r, x0_8 + r8, y0_8 + r8);
    draw_corner_box(x1 - r, y0, x1, y0 + r, x1_8 - r8, y0_8 + r8);
    draw_corner_box(x0, y1 - r, x0 + r, y1, x0_8 + r8, y1_8 - r8);
    draw_corner_box(x1 - r, y1 - r, x1, y1, x1_8 - r8, y1_8 - r8);
}

void Canvas::draw_logical_rounded_border(std::int32_t x,
                                         std::int32_t y,
                                         std::int32_t w,
                                         std::int32_t h,
                                         std::int32_t radius,
                                         Color color) noexcept {
    if (pixels_ == nullptr || width_px_ <= 0 || height_px_ <= 0 || stride_pixels_ < width_px_ ||
        w <= 0 || h <= 0) {
        return;
    }
    const std::int32_t x0 = scale_x(x);
    const std::int32_t y0 = scale_y(y);
    const std::int32_t x1 = scale_x(x + w);
    const std::int32_t y1 = scale_y(y + h);
    const std::int32_t r = std::max<std::int32_t>(
        0, std::min({scale_x(radius), (x1 - x0) / 2, (y1 - y0) / 2}));
    const std::int32_t t = std::max<std::int32_t>(1, width_px_ / kLogicalWidth);

    if (r <= 0) {
        draw_logical_border(x, y, w, h, color);
        return;
    }

    // Solid straight border segments between corners.
    fill_rect_px(x0 + r, y0, (x1 - x0) - 2 * r, t, color);
    fill_rect_px(x0 + r, y1 - t, (x1 - x0) - 2 * r, t, color);
    fill_rect_px(x0, y0 + r, t, (y1 - y0) - 2 * r, color);
    fill_rect_px(x1 - t, y0 + r, t, (y1 - y0) - 2 * r, color);

    const std::int32_t r_inner = std::max<std::int32_t>(0, r - t);
    const std::int64_t x0_8 = static_cast<std::int64_t>(x0) * 8;
    const std::int64_t y0_8 = static_cast<std::int64_t>(y0) * 8;
    const std::int64_t x1_8 = static_cast<std::int64_t>(x1) * 8;
    const std::int64_t y1_8 = static_cast<std::int64_t>(y1) * 8;
    const std::int64_t r8 = static_cast<std::int64_t>(r) * 8;
    const std::int64_t t8 = static_cast<std::int64_t>(t) * 8;
    const std::int64_t r_in_8 = static_cast<std::int64_t>(r_inner) * 8;

    auto contains = [&](std::int64_t sx8, std::int64_t sy8) {
        return inside_rounded_rect_sub8(sx8, sy8, x0_8, y0_8, x1_8, y1_8, r8) &&
               !inside_rounded_rect_sub8(sx8, sy8, x0_8 + t8, y0_8 + t8, x1_8 - t8,
                                         y1_8 - t8, r_in_8);
    };
    const std::int64_t r_out2_8 = r8 * r8;
    const std::int64_t r_in2_8 = r_in_8 * r_in_8;
    auto draw_corner_box = [&](std::int32_t bx0, std::int32_t by0, std::int32_t bx1,
                               std::int32_t by1, std::int64_t corner_cx8,
                               std::int64_t corner_cy8) {
        const CircleRejection8 reject{corner_cx8, corner_cy8, r_out2_8, r_in2_8};
        rasterize_ssaa_box(*this, bx0, by0, bx1, by1, color, contains,
                           r_inner > 0 ? &reject : nullptr);
    };

    const std::int32_t span = std::max(r, t);
    if (span <= 128) {
        const std::array<MirroredCornerBox, 4> boxes{{
            {x0, y0, x0 + span, y0 + span, false, false},
            {x1 - span, y0, x1, y0 + span, true, false},
            {x0, y1 - span, x0 + span, y1, false, true},
            {x1 - span, y1 - span, x1, y1, true, true},
        }};
        rasterize_mirrored_corner_coverage(*this, boxes, span, color, x0_8 + r8, y0_8 + r8,
                                            r8, r_in_8, contains);
        return;
    }
    draw_corner_box(x0, y0, x0 + span, y0 + span, x0_8 + r8, y0_8 + r8);
    draw_corner_box(x1 - span, y0, x1, y0 + span, x1_8 - r8, y0_8 + r8);
    draw_corner_box(x0, y1 - span, x0 + span, y1, x0_8 + r8, y1_8 - r8);
    draw_corner_box(x1 - span, y1 - span, x1, y1, x1_8 - r8, y1_8 - r8);
}

void Canvas::fill_logical_circle(std::int32_t cx,
                                 std::int32_t cy,
                                 std::int32_t radius,
                                 Color color) noexcept {
    if (pixels_ == nullptr || width_px_ <= 0 || height_px_ <= 0 || radius <= 0) {
        return;
    }
    const std::int32_t pcx = scale_x(cx);
    const std::int32_t pcy = scale_y(cy);
    const std::int32_t pr = std::max<std::int32_t>(1, scale_x(radius));
    const std::int64_t pr8 = static_cast<std::int64_t>(pr) * 8;
    const std::int64_t r2 = pr8 * pr8;
    const std::int64_t cx8 = static_cast<std::int64_t>(pcx) * 8 + 4;
    const std::int64_t cy8 = static_cast<std::int64_t>(pcy) * 8 + 4;

    auto contains = [&](std::int64_t sx8, std::int64_t sy8) {
        const std::int64_t ddx = sx8 - cx8;
        const std::int64_t ddy = sy8 - cy8;
        return ddx * ddx + ddy * ddy <= r2;
    };

    // Scanline spans: per row, the fully-inside pixel columns form one contiguous run
    // derived analytically from the same farthest-sample-corner test the SSAA edge path
    // uses, so interior pixels word-fill and only edge spans blend per sample.
    const std::int32_t cx0 = std::max<std::int32_t>(0, pcx - pr - 1);
    const std::int32_t cy0 = std::max<std::int32_t>(0, pcy - pr - 1);
    const std::int32_t cx1 = std::min<std::int32_t>(width_px_, pcx + pr + 2);
    const std::int32_t cy1 = std::min<std::int32_t>(height_px_, pcy + pr + 2);
    // A pixel can only contribute when one of its samples sits within r8 of the
    // center horizontally, so edge blending never scans columns outside this range.
    const std::int32_t scan_lo =
        std::clamp<std::int32_t>(static_cast<std::int32_t>(detail::ceil_div8(cx8 - pr8 - 7)),
                                 cx0, cx1);
    const std::int32_t scan_hi =
        std::clamp<std::int32_t>(static_cast<std::int32_t>(detail::floor_div8(cx8 + pr8 - 1)) + 1,
                                 cx0, cx1);
    for (std::int32_t py = cy0; py < cy1; ++py) {
        const std::int64_t y0 = static_cast<std::int64_t>(py) * 8 + 1;
        const std::int64_t y1v = y0 + 6;
        const std::int64_t nearest_y = std::clamp(cy8, y0, y1v);
        const std::int64_t ndy = cy8 - nearest_y;
        const std::int64_t fdy =
            std::max(std::llabs(cy8 - y0), std::llabs(cy8 - y1v));
        if (ndy * ndy > r2) {
            continue;
        }
        std::int32_t span_lo = cx1;
        std::int32_t span_hi = cx0;
        if (fdy * fdy <= r2) {
            const std::int64_t fx = detail::isqrt_floor(r2 - fdy * fdy);
            const std::int64_t x0lo = cx8 - fx;
            const std::int64_t x0hi = cx8 + fx - 6;
            if (x0lo <= x0hi) {
                span_lo = static_cast<std::int32_t>(detail::ceil_div8(x0lo - 1));
                span_hi = static_cast<std::int32_t>(detail::floor_div8(x0hi - 1)) + 1;
                span_lo = std::clamp(span_lo, cx0, cx1);
                span_hi = std::clamp(span_hi, cx0, cx1);
                if (span_lo < span_hi) {
                    blend_full_span_px(span_lo, span_hi, py, color);
                }
            } else {
                span_lo = cx1;
                span_hi = cx0;
            }
        }
        if (span_lo >= span_hi) {
            // No interior run: scan the whole contributing range once on the left.
            span_lo = scan_hi;
            span_hi = scan_hi;
        }
        const std::int32_t edge_right = std::max(span_hi, scan_lo);
        const std::int32_t edge_left_end = std::min(span_lo, scan_hi);
        const std::pair<std::int32_t, std::int32_t> edges[2] = {
            {scan_lo, edge_left_end}, {edge_right, scan_hi}};
        for (const auto& edge : edges) {
            for (std::int32_t px = edge.first; px < edge.second; ++px) {
                const DistanceBounds8 bounds = circle_sample_distance_bounds8(px, py, cx8, cy8);
                if (bounds.nearest2 > r2) {
                    continue;
                }
                int hits = 0;
                for (int sy = 0; sy < 4; ++sy) {
                    const std::int64_t sy8 = static_cast<std::int64_t>(py) * 8 + sy * 2 + 1;
                    for (int sx = 0; sx < 4; ++sx) {
                        const std::int64_t sx8 = static_cast<std::int64_t>(px) * 8 + sx * 2 + 1;
                        if (contains(sx8, sy8)) {
                            ++hits;
                        }
                    }
                }
                if (hits > 0) {
                    blend_pixel_px(px, py, color, coverage_from_hits_16(hits));
                }
            }
        }
    }
}

void Canvas::draw_logical_circle(std::int32_t cx,
                                 std::int32_t cy,
                                 std::int32_t radius,
                                 Color color) noexcept {
    if (pixels_ == nullptr || width_px_ <= 0 || height_px_ <= 0 || radius <= 0) {
        return;
    }
    const std::int32_t pcx = scale_x(cx);
    const std::int32_t pcy = scale_y(cy);
    const std::int32_t pr = std::max<std::int32_t>(2, scale_x(radius));
    const std::int32_t t = std::max<std::int32_t>(1, width_px_ / kLogicalWidth);
    const std::int64_t r_outer8 = static_cast<std::int64_t>(pr) * 8;
    const std::int64_t r_inner8 = static_cast<std::int64_t>(std::max<std::int32_t>(0, pr - t)) * 8;
    const std::int64_t r_out2 = r_outer8 * r_outer8;
    const std::int64_t r_in2 = r_inner8 * r_inner8;
    const std::int64_t cx8 = static_cast<std::int64_t>(pcx) * 8 + 4;
    const std::int64_t cy8 = static_cast<std::int64_t>(pcy) * 8 + 4;

    auto contains = [&](std::int64_t sx8, std::int64_t sy8) {
        const std::int64_t ddx = sx8 - cx8;
        const std::int64_t ddy = sy8 - cy8;
        const std::int64_t d2 = ddx * ddx + ddy * ddy;
        return d2 <= r_out2 && d2 >= r_in2;
    };

    const std::int32_t cx0 = std::max<std::int32_t>(0, pcx - pr - 1);
    const std::int32_t cy0 = std::max<std::int32_t>(0, pcy - pr - 1);
    const std::int32_t cx1 = std::min<std::int32_t>(width_px_, pcx + pr + 2);
    const std::int32_t cy1 = std::min<std::int32_t>(height_px_, pcy + pr + 2);
    struct Span {
        std::int32_t x0{0};
        std::int32_t x1{0};
    };
    for (std::int32_t py = cy0; py < cy1; ++py) {
        const std::int64_t y0 = static_cast<std::int64_t>(py) * 8 + 1;
        const std::int64_t y1v = y0 + 6;
        const std::int64_t nearest_y = std::clamp(cy8, y0, y1v);
        const std::int64_t ndy = cy8 - nearest_y;
        const std::int64_t fdy =
            std::max(std::llabs(cy8 - y0), std::llabs(cy8 - y1v));
        if (ndy * ndy > r_out2) {
            continue;
        }
        const std::int64_t scan_x =
            detail::isqrt_floor(r_out2 - ndy * ndy);
        std::int32_t scan_lo = static_cast<std::int32_t>(
            detail::ceil_div8(cx8 - scan_x - 7));
        std::int32_t scan_hi = static_cast<std::int32_t>(
            detail::floor_div8(cx8 + scan_x - 1) + 1);
        scan_lo = std::clamp(scan_lo, cx0, cx1);
        scan_hi = std::clamp(scan_hi, cx0, cx1);
        if (scan_lo >= scan_hi) {
            continue;
        }

        std::int32_t outer_lo = scan_hi;
        std::int32_t outer_hi = scan_lo;
        if (fdy * fdy <= r_out2) {
            const std::int64_t fx = detail::isqrt_floor(r_out2 - fdy * fdy);
            const std::int64_t x0lo = cx8 - fx;
            const std::int64_t x0hi = cx8 + fx - 6;
            if (x0lo <= x0hi) {
                outer_lo = static_cast<std::int32_t>(detail::ceil_div8(x0lo - 1));
                outer_hi = static_cast<std::int32_t>(detail::floor_div8(x0hi - 1)) + 1;
                outer_lo = std::clamp(outer_lo, scan_lo, scan_hi);
                outer_hi = std::clamp(outer_hi, scan_lo, scan_hi);
            }
        }

        std::int32_t inner_lo = scan_hi;
        std::int32_t inner_hi = scan_lo;
        if (r_in2 > 0 && ndy * ndy < r_in2) {
            const std::int64_t ix = detail::isqrt_floor(r_in2 - ndy * ndy - 1);
            inner_lo = static_cast<std::int32_t>(
                detail::ceil_div8(cx8 - ix - 7));
            inner_hi = static_cast<std::int32_t>(
                detail::floor_div8(cx8 + ix - 1) + 1);
            inner_lo = std::clamp(inner_lo, scan_lo, scan_hi);
            inner_hi = std::clamp(inner_hi, scan_lo, scan_hi);
        }

        std::int32_t hole_lo = scan_hi;
        std::int32_t hole_hi = scan_lo;
        if (r_in2 > 0 && fdy * fdy < r_in2) {
            const std::int64_t hx = detail::isqrt_floor(r_in2 - fdy * fdy - 1);
            hole_lo = static_cast<std::int32_t>(
                detail::ceil_div8(cx8 - hx - 1));
            hole_hi = static_cast<std::int32_t>(
                detail::floor_div8(cx8 + hx - 7) + 1);
            hole_lo = std::clamp(hole_lo, scan_lo, scan_hi);
            hole_hi = std::clamp(hole_hi, scan_lo, scan_hi);
        }

        Span full[2]{};
        int full_count = 0;
        if (outer_lo < outer_hi) {
            if (inner_lo >= inner_hi) {
                full[full_count++] = {outer_lo, outer_hi};
            } else {
                if (outer_lo < std::min(outer_hi, inner_lo)) {
                    full[full_count++] = {outer_lo, std::min(outer_hi, inner_lo)};
                }
                if (std::max(outer_lo, inner_hi) < outer_hi) {
                    full[full_count++] = {std::max(outer_lo, inner_hi), outer_hi};
                }
            }
        }
        for (int i = 0; i < full_count; ++i) {
            blend_full_span_px(full[i].x0, full[i].x1, py, color);
        }

        Span blocked[3]{};
        int blocked_count = 0;
        for (int i = 0; i < full_count; ++i) {
            blocked[blocked_count++] = full[i];
        }
        if (hole_lo < hole_hi) {
            blocked[blocked_count++] = {hole_lo, hole_hi};
        }
        for (int i = 0; i + 1 < blocked_count; ++i) {
            for (int j = i + 1; j < blocked_count; ++j) {
                if (blocked[j].x0 < blocked[i].x0) {
                    const Span tmp = blocked[i];
                    blocked[i] = blocked[j];
                    blocked[j] = tmp;
                }
            }
        }

        std::int32_t edge_lo = scan_lo;
        auto evaluate_edge = [&](std::int32_t x0e, std::int32_t x1e) {
            for (std::int32_t px = x0e; px < x1e; ++px) {
                int hits = 0;
                for (int sy = 0; sy < 4; ++sy) {
                    const std::int64_t sy8 = static_cast<std::int64_t>(py) * 8 + sy * 2 + 1;
                    for (int sx = 0; sx < 4; ++sx) {
                        const std::int64_t sx8 = static_cast<std::int64_t>(px) * 8 + sx * 2 + 1;
                        if (contains(sx8, sy8)) {
                            ++hits;
                        }
                    }
                }
                if (hits > 0) {
                    blend_pixel_px(px, py, color, coverage_from_hits_16(hits));
                }
            }
        };
        for (int i = 0; i < blocked_count; ++i) {
            const std::int32_t end = std::min(blocked[i].x0, scan_hi);
            if (edge_lo < end) {
                evaluate_edge(edge_lo, end);
            }
            edge_lo = std::max(edge_lo, blocked[i].x1);
        }
        if (edge_lo < scan_hi) {
            evaluate_edge(edge_lo, scan_hi);
        }
    }
}

}  // namespace kaibench::ui
