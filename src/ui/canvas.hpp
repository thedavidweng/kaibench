#pragma once

#include <cstdint>
#include <string>

namespace kaibench::ui {

struct Color {
    std::uint8_t r{0};
    std::uint8_t g{0};
    std::uint8_t b{0};
    std::uint8_t a{255};

    static constexpr Color from_rgb(std::uint8_t red,
                                    std::uint8_t green,
                                    std::uint8_t blue,
                                    std::uint8_t alpha = 255) noexcept {
        return Color{red, green, blue, alpha};
    }

    /// Packs RGBA byte order [R, G, B, A] into little-endian uint32_t for PIXEL_FORMAT_RGBA_8888.
    [[nodiscard]] constexpr std::uint32_t to_abgr8888() const noexcept {
        return (static_cast<std::uint32_t>(a) << 24U) |
               (static_cast<std::uint32_t>(b) << 16U) |
               (static_cast<std::uint32_t>(g) << 8U) |
               static_cast<std::uint32_t>(r);
    }
};

/// Horizon OS "Basic Black" palette, shared with KaiLocale's System Settings styling.
namespace palette {
inline constexpr Color kBackground = Color::from_rgb(45, 45, 45);
inline constexpr Color kSidebar = Color::from_rgb(50, 50, 50);
inline constexpr Color kHeaderRule = Color::from_rgb(255, 255, 255);
inline constexpr Color kListRule = Color::from_rgb(78, 78, 78);
inline constexpr Color kTextPrimary = Color::from_rgb(255, 255, 255);
inline constexpr Color kTextSecondary = Color::from_rgb(163, 163, 163);
inline constexpr Color kTextFaint = Color::from_rgb(125, 125, 125);
inline constexpr Color kAccent = Color::from_rgb(0, 255, 204);
inline constexpr Color kHighlight = Color::from_rgb(64, 200, 232);
inline constexpr Color kHighlightBg = Color::from_rgb(31, 34, 39);
inline constexpr Color kButtonBg = Color::from_rgb(70, 70, 70);
inline constexpr Color kWarning = Color::from_rgb(255, 196, 0);
inline constexpr Color kGlyphBg = Color::from_rgb(255, 255, 255);
inline constexpr Color kGlyphFg = Color::from_rgb(45, 45, 45);
}  // namespace palette

/// Distinguishes native integer framebuffer scaling from upscaled 720p output.
enum class FramebufferScalingKind {
    Unknown,
    Native720p,
    Native1080p,
    Upscaled720pTo1080p,
    Custom,
};

/// Logical 640x360 -> physical framebuffer RGBA8888 software surface.
class Canvas {
public:
    static constexpr std::int32_t kLogicalWidth = 640;
    static constexpr std::int32_t kLogicalHeight = 360;

    Canvas(std::uint32_t* pixels,
           std::int32_t width_px,
           std::int32_t height_px,
           std::int32_t stride_pixels) noexcept;

    void set_display_dimensions_px(std::int32_t disp_width_px,
                                   std::int32_t disp_height_px) noexcept;

    void clear(Color color) noexcept;
    void put_pixel_px(std::int32_t x, std::int32_t y, Color color) noexcept;
    /// Blends color over the existing pixel with coverage 0..255 (glyph antialiasing).
    void blend_pixel_px(std::int32_t x, std::int32_t y, Color color, std::uint8_t coverage) noexcept;
    /// Blends a horizontal run of fully covered (coverage 255) pixels in row y,
    /// word-filling when the color is opaque. x0 inclusive, x1 exclusive.
    void blend_full_span_px(std::int32_t x0,
                            std::int32_t x1,
                            std::int32_t y,
                            Color color) noexcept;
    /// Blends a row-major coverage mask, clipping the whole mask once before blending.
    void blend_mask_px(std::int32_t x,
                       std::int32_t y,
                       std::int32_t w,
                       std::int32_t h,
                       const std::uint8_t* coverage,
                       Color color) noexcept;
    void fill_rect_px(std::int32_t x,
                      std::int32_t y,
                      std::int32_t w,
                      std::int32_t h,
                      Color color) noexcept;
    void fill_logical_rect(std::int32_t x,
                           std::int32_t y,
                           std::int32_t w,
                           std::int32_t h,
                           Color color) noexcept;
    void draw_logical_border(std::int32_t x,
                             std::int32_t y,
                             std::int32_t w,
                             std::int32_t h,
                             Color color) noexcept;
    void fill_logical_rounded_rect(std::int32_t x,
                                   std::int32_t y,
                                   std::int32_t w,
                                   std::int32_t h,
                                   std::int32_t radius,
                                   Color color) noexcept;
    void draw_logical_rounded_border(std::int32_t x,
                                     std::int32_t y,
                                     std::int32_t w,
                                     std::int32_t h,
                                     std::int32_t radius,
                                     Color color) noexcept;
    void fill_logical_circle(std::int32_t cx,
                             std::int32_t cy,
                             std::int32_t radius,
                             Color color) noexcept;
    void draw_logical_circle(std::int32_t cx,
                             std::int32_t cy,
                             std::int32_t radius,
                             Color color) noexcept;

    [[nodiscard]] std::int32_t scale_x(std::int32_t logical_x) const noexcept;
    [[nodiscard]] std::int32_t scale_y(std::int32_t logical_y) const noexcept;
    [[nodiscard]] std::int32_t width_px() const noexcept { return width_px_; }
    [[nodiscard]] std::int32_t height_px() const noexcept { return height_px_; }
    [[nodiscard]] std::int32_t display_width_px() const noexcept { return display_width_px_; }
    [[nodiscard]] std::int32_t display_height_px() const noexcept { return display_height_px_; }
    [[nodiscard]] bool is_integer_scale() const noexcept;
    [[nodiscard]] std::int32_t integer_scale_factor() const noexcept;
    [[nodiscard]] FramebufferScalingKind scaling_kind() const noexcept;
    [[nodiscard]] std::string scaling_label() const;

private:
    void blend_uncovered_px(std::uint32_t& dst_px, Color color, std::uint8_t coverage) noexcept;

    std::uint32_t* pixels_{nullptr};
    std::int32_t width_px_{0};
    std::int32_t height_px_{0};
    std::int32_t stride_pixels_{0};
    std::int32_t display_width_px_{0};
    std::int32_t display_height_px_{0};
};

}  // namespace kaibench::ui
