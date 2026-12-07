#include "test_runner.hpp"
#include "ui/canvas.hpp"

#include <vector>

namespace {

using kaibench::ui::Canvas;
using kaibench::ui::Color;
using kaibench::ui::palette::kBackground;
using kaibench::ui::palette::kAccent;
using kaibench::ui::palette::kSidebar;

KB_TEST(canvas_clears_and_draws_clamped_rectangles_in_rgba8888) {
    std::vector<std::uint32_t> pixels(1280U * 720U, 0U);
    Canvas canvas(pixels.data(), 1280, 720, 1280);

    canvas.clear(kBackground);
    KB_EXPECT_EQ(pixels[0], kBackground.to_abgr8888());
    KB_EXPECT_EQ(pixels[1280U * 720U - 1U], kBackground.to_abgr8888());

    // Logical 640x360 header bar (48 units tall -> 96 physical pixels at 2x scale).
    canvas.fill_logical_rect(0, 0, 640, 48, kSidebar);
    KB_EXPECT_EQ(pixels[0], kSidebar.to_abgr8888());
    KB_EXPECT_EQ(pixels[95U * 1280U + 100U], kSidebar.to_abgr8888());
    KB_EXPECT_EQ(pixels[96U * 1280U + 100U], kBackground.to_abgr8888());

    // Out-of-bounds negative/oversized rectangles clamp safely without UB.
    canvas.fill_logical_rect(-10, -10, 20, 20, kAccent);
    KB_EXPECT_EQ(pixels[0], kAccent.to_abgr8888());
    KB_EXPECT_EQ(pixels[19U * 1280U + 19U], kAccent.to_abgr8888());
    KB_EXPECT_EQ(pixels[20U * 1280U + 19U], kSidebar.to_abgr8888());
}

KB_TEST(canvas_handles_zero_dimensions_or_null_buffer_without_crashing) {
    Canvas empty(nullptr, 0, 0, 0);
    empty.clear(kBackground);
    empty.fill_logical_rect(0, 0, 100, 100, kSidebar);
    KB_EXPECT_EQ(Color::from_rgb(0x10, 0x11, 0x14).to_abgr8888(), 0xFF141110U);
}

KB_TEST(canvas_blend_mask_clips_once_skips_zero_and_blends_exactly) {
    std::vector<std::uint32_t> pixels(4U * 3U, Color::from_rgb(10, 20, 30).to_abgr8888());
    Canvas canvas(pixels.data(), 4, 3, 4);
    const std::vector<std::uint8_t> mask{0U, 129U, 255U, 255U, 0U, 129U};
    const Color color = Color::from_rgb(200, 100, 50);

    canvas.blend_mask_px(-1, 0, 3, 2, mask.data(), color);

    const auto blended = Color::from_rgb(106, 60, 40).to_abgr8888();
    const auto opaque = Color::from_rgb(200, 100, 50).to_abgr8888();
    const auto untouched = Color::from_rgb(10, 20, 30).to_abgr8888();
    KB_EXPECT_EQ(pixels[0], blended);
    KB_EXPECT_EQ(pixels[1], opaque);
    KB_EXPECT_EQ(pixels[4], untouched);
    KB_EXPECT_EQ(pixels[5], blended);
}

KB_TEST(canvas_distinguishes_native_720p_native_1080p_and_upscaled_720p) {
    using kaibench::ui::FramebufferScalingKind;
    std::vector<std::uint32_t> px_720(1280U * 720U, 0U);
    Canvas c720_native(px_720.data(), 1280, 720, 1280);
    c720_native.set_display_dimensions_px(1280, 720);
    KB_EXPECT_TRUE(c720_native.is_integer_scale());
    KB_EXPECT_EQ(c720_native.integer_scale_factor(), 2);
    KB_EXPECT_EQ(c720_native.scaling_kind(), FramebufferScalingKind::Native720p);
    KB_EXPECT_TRUE(c720_native.scaling_label().find("Native 720p") != std::string::npos);

    Canvas c720_upscaled(px_720.data(), 1280, 720, 1280);
    c720_upscaled.set_display_dimensions_px(1920, 1080);
    KB_EXPECT_EQ(c720_upscaled.scaling_kind(), FramebufferScalingKind::Upscaled720pTo1080p);
    KB_EXPECT_TRUE(c720_upscaled.scaling_label().find("720p upscaled") != std::string::npos);

    std::vector<std::uint32_t> px_1080(1920U * 1080U, 0U);
    Canvas c1080_native(px_1080.data(), 1920, 1080, 1920);
    c1080_native.set_display_dimensions_px(1920, 1080);
    KB_EXPECT_TRUE(c1080_native.is_integer_scale());
    KB_EXPECT_EQ(c1080_native.integer_scale_factor(), 3);
    KB_EXPECT_EQ(c1080_native.scaling_kind(), FramebufferScalingKind::Native1080p);
    KB_EXPECT_TRUE(c1080_native.scaling_label().find("Native 1080p") != std::string::npos);
}

}  // namespace

int main() {
    return kaibench::test::run_all();
}
