/// Top of a line box whose capitals are vertically centered on center_y.
constexpr std::int32_t text_top(std::int32_t center_y, std::int32_t size) noexcept {
    return center_y - (size * 44 + 50) / 100;
}

std::int32_t hairline_px(const Canvas& canvas) noexcept {
    return std::max<std::int32_t>(1, canvas.height_px() / 540);
}

void draw_hline(Canvas& canvas, std::int32_t x, std::int32_t y, std::int32_t w, Color color) noexcept {
    const std::int32_t px0 = canvas.scale_x(x);
    canvas.fill_rect_px(px0, canvas.scale_y(y), canvas.scale_x(x + w) - px0, hairline_px(canvas), color);
}

void draw_hairline_box(Canvas& canvas,
                       std::int32_t x,
                       std::int32_t y,
                       std::int32_t w,
                       std::int32_t h,
                       Color color) noexcept {
    const std::int32_t t = hairline_px(canvas);
    const std::int32_t px0 = canvas.scale_x(x);
    const std::int32_t py0 = canvas.scale_y(y);
    const std::int32_t px1 = canvas.scale_x(x + w);
    const std::int32_t py1 = canvas.scale_y(y + h);
    canvas.fill_rect_px(px0, py0, px1 - px0, t, color);
    canvas.fill_rect_px(px0, py1 - t, px1 - px0, t, color);
    canvas.fill_rect_px(px0, py0, t, py1 - py0, color);
    canvas.fill_rect_px(px1 - t, py0, t, py1 - py0, color);
}

/// Horizon focus cursor: dark fill framed by a cyan border that sits one unit outside the item.
void draw_focus_frame(Canvas& canvas, std::int32_t x, std::int32_t y, std::int32_t w, std::int32_t h) noexcept {
    using namespace palette;
    canvas.fill_logical_rect(x, y, w, h, kHighlightBg);
    canvas.draw_logical_border(x - 1, y - 1, w + 2, h + 2, kHighlight);
    canvas.draw_logical_border(x, y, w, h, kHighlight);
}

void draw_tile(Canvas& canvas, std::int32_t x, std::int32_t y, std::int32_t w, std::int32_t h) noexcept {
    canvas.fill_logical_rect(x, y, w, h, palette::kSidebar);
    draw_hairline_box(canvas, x, y, w, h, palette::kListRule);
}

void draw_button(Canvas& canvas,
                 std::int32_t x,
                 std::int32_t y,
                 std::int32_t w,
                 std::int32_t h,
                 std::string_view label,
                 bool focused,
                 Color text_color,
                 std::int32_t size = 11) {
    if (focused) {
        draw_focus_frame(canvas, x, y, w, h);
    } else {
        canvas.fill_logical_rect(x, y, w, h, palette::kButtonBg);
    }
    draw_text_centered(canvas, x + 4, text_top(y + h / 2, size), w - 8, label, size, text_color);
}

/// Bordered status row with a leading indicator dot, used for launch context and run banners.
void draw_status_row(Canvas& canvas, std::string_view text, Color dot, bool focused) {
    using namespace palette;
    constexpr std::int32_t kY = 112;
    constexpr std::int32_t kH = 34;
    if (focused) {
        draw_focus_frame(canvas, kContentX, kY, kContentW, kH);
    } else {
        draw_hline(canvas, kContentX, kY, kContentW, kListRule);
        draw_hline(canvas, kContentX, kY + kH - 1, kContentW, kListRule);
    }
    canvas.fill_logical_circle(188, 129, 4, dot);
    draw_text_clipped(canvas, 201, text_top(129, 11), kContentW - 36, text, 11, kTextPrimary);
}

void draw_page_title(Canvas& canvas, std::string_view title, std::string_view subtitle) {
    using namespace palette;
    draw_text_clipped(canvas, kContentX, 60, kContentW, title, 15, kTextPrimary);
    draw_text_clipped(canvas, kContentX, 86, kContentW, subtitle, 9, kTextSecondary);
}

void draw_key_glyph(Canvas& canvas, std::int32_t cx, std::int32_t cy, HintKey key) {
    using namespace palette;
    const std::int32_t pcx = canvas.scale_x(cx);
    const std::int32_t pcy = canvas.scale_y(cy);
    if (key == HintKey::Dpad) {
        const std::int32_t arm = canvas.scale_x(6);
        const std::int32_t half = std::max<std::int32_t>(2, canvas.scale_x(2));
        canvas.fill_rect_px(pcx - arm, pcy - half, 2 * arm, 2 * half, kGlyphBg);
        canvas.fill_rect_px(pcx - half, pcy - arm, 2 * half, 2 * arm, kGlyphBg);
        return;
    }
    canvas.fill_logical_circle(cx, cy, 6, kGlyphBg);
    if (key == HintKey::Plus) {
        const std::int32_t arm = canvas.scale_x(3);
        const std::int32_t half = std::max<std::int32_t>(1, canvas.height_px() / 360);
        canvas.fill_rect_px(pcx - arm, pcy - half, 2 * arm, 2 * half, kGlyphFg);
        canvas.fill_rect_px(pcx - half, pcy - arm, 2 * half, 2 * arm, kGlyphFg);
        return;
    }
    const char* letter = key == HintKey::A ? "A" : key == HintKey::B ? "B" : key == HintKey::X ? "X" : "Y";
    draw_text_centered(canvas, cx - 6, text_top(cy, 9), 12, letter, 9, kGlyphFg);
}

/// Draws the hints right-aligned and returns the x of the leftmost glyph.
std::int32_t draw_footer_hints(Canvas& canvas, const std::vector<FooterHint>& hints) {
    constexpr std::int32_t kCenterY = 341;
    std::int32_t right = 618;
    std::int32_t leftmost = right;
    for (auto it = hints.rbegin(); it != hints.rend(); ++it) {
        const std::int32_t label_w = measure_text_width(it->label, 10);
        const std::int32_t label_x = right - label_w;
        draw_text(canvas, label_x, text_top(kCenterY, 10), it->label, 10, palette::kTextPrimary);
        draw_key_glyph(canvas, label_x - 10, kCenterY, it->key);
        leftmost = label_x - 16;
        right = label_x - 30;
    }
    return leftmost;
}

void draw_header_icon(Canvas& canvas) {
    constexpr std::array<std::int32_t, 3> kBarHeights = {6, 10, 14};
    for (std::size_t i = 0; i < kBarHeights.size(); ++i) {
        const std::int32_t x = 23 + static_cast<std::int32_t>(i) * 5;
        canvas.fill_logical_rect(x, 31 - kBarHeights[i], 3, kBarHeights[i], palette::kTextPrimary);
    }
}

template <typename Snap>
concept HasDisplayScaling = requires(const Snap& s) {
    s.display_scaling.display_width_px;
    s.display_scaling.display_height_px;
    s.display_scaling.framebuffer_width_px;
    s.display_scaling.framebuffer_height_px;
    s.display_scaling.display_resolution_available;
    s.display_scaling.mode;
};

template <typename Prog>
concept HasPersistFailure = requires(const Prog& p) {
    p.persist_failed;
    p.persist_error_reason;
};

template <typename Snap>
std::string format_display_scaling_row(const Canvas& canvas,
                                       const Snap& snap,
                                       bool& out_is_ok,
                                       bool& out_is_warn) {
    out_is_ok = false;
    out_is_warn = false;
    if constexpr (HasDisplayScaling<Snap>) {
        const auto& ds = snap.display_scaling;
        if (ds.framebuffer_width_px > 0U && ds.framebuffer_height_px > 0U) {
            if (ds.display_resolution_available &&
                ds.framebuffer_width_px == 1280U && ds.framebuffer_height_px == 720U &&
                ds.display_width_px == 1920U && ds.display_height_px == 1080U) {
                out_is_warn = true;
                return "720p upscaled (1280x720 FB -> 1920x1080 Disp)";
            }
            if (ds.display_resolution_available &&
                ds.framebuffer_width_px == 1920U && ds.framebuffer_height_px == 1080U &&
                ds.display_width_px == 1920U && ds.display_height_px == 1080U) {
                out_is_ok = true;
                return "Native 1080p (3x) \xC2\xB7 1920x1080 FB / 1920x1080 Disp";
            }
            if (ds.display_resolution_available &&
                ds.framebuffer_width_px == 1280U && ds.framebuffer_height_px == 720U &&
                ds.display_width_px == 1280U && ds.display_height_px == 720U) {
                out_is_ok = true;
                return "Native 720p (2x) \xC2\xB7 1280x720 FB / 1280x720 Disp";
            }
        }
    }
    const auto kind = canvas.scaling_kind();
    if (kind == FramebufferScalingKind::Upscaled720pTo1080p) {
        out_is_warn = true;
    } else if (kind == FramebufferScalingKind::Native1080p ||
               (kind == FramebufferScalingKind::Native720p && canvas.display_width_px() > 0)) {
        out_is_ok = true;
    }
    return canvas.scaling_label();
}

template <typename Snap>
std::string overview_scaling_suffix(const Canvas& canvas,
                                    const Snap& snap) {
    if constexpr (HasDisplayScaling<Snap>) {
        const auto& ds = snap.display_scaling;
        if (ds.display_resolution_available) {
            if (ds.framebuffer_width_px == 1280U && ds.framebuffer_height_px == 720U &&
                ds.display_width_px == 1920U && ds.display_height_px == 1080U) {
                return " \xC2\xB7 720p upscaled";
            }
            if (ds.framebuffer_width_px == 1920U && ds.framebuffer_height_px == 1080U &&
                ds.display_width_px == 1920U && ds.display_height_px == 1080U) {
                return " \xC2\xB7 Native 1080p";
            }
            return {};
        }
    }
    const auto kind = canvas.scaling_kind();
    if (kind == FramebufferScalingKind::Upscaled720pTo1080p) {
        return " \xC2\xB7 720p upscaled";
    }
    if (kind == FramebufferScalingKind::Native1080p) {
        return " \xC2\xB7 Native 1080p";
    }
    return {};
}

void draw_shell(Canvas& canvas,
                const AppState& state,
                const platform::SystemProbeSnapshot& snap) {
    using namespace palette;

    canvas.clear(kBackground);
    canvas.fill_logical_rect(0, kHeaderRuleY, kSidebarW, kFooterRuleY - kHeaderRuleY, kSidebar);

    draw_header_icon(canvas);
    draw_text(canvas, 44, text_top(24, 14), "KaiBench", 14, kTextPrimary);
    const std::string header_right =
        std::string("v0.1 \xC2\xB7 ") +
        (snap.launch_context.kind == platform::LaunchContextKind::Ns1Compat ? tr(Str::HeaderCompat)
                                                                           : "Switch 2");
    draw_text_right(canvas, 618, text_top(24, 9), 200, header_right, 9, kTextFaint);
    draw_hline(canvas, kRuleX, kHeaderRuleY, kRuleW, kHeaderRule);

    for (std::size_t i = 0; i < kSidebarItemCount; ++i) {
        const auto page = static_cast<PageId>(i);
        const std::int32_t row_y = 60 + static_cast<std::int32_t>(i) * 28;
        const bool is_active = (state.active_page == page);
        const bool is_focused =
            (!state.benchmark_running && state.focus_zone == FocusZone::Sidebar &&
             state.focused_nav_index == i);
        if (is_focused) {
            draw_focus_frame(canvas, 12, row_y, 134, 27);
        }
        if (is_active) {
            canvas.fill_logical_rect(18, row_y + 6, 2, 15, kAccent);
        }
        draw_text_clipped(canvas, 28, text_top(row_y + 13, 11), 112, page_label(page), 11,
                          is_active ? kAccent : kTextPrimary);
    }

    draw_hline(canvas, kRuleX, kFooterRuleY, kRuleW, kHeaderRule);
    // The static note gives way to the controller hints when a translation runs long.
    const std::int32_t hints_left = draw_footer_hints(canvas, footer_hints(state));
    draw_text_clipped(canvas, 22, text_top(341, 9), hints_left - 22 - 12, tr(Str::FooterLocalOnly), 9,
                      kTextFaint);
}

Color row_value_color(const InfoRow& row) noexcept {
    using namespace palette;
    return row.is_warning ? kWarning : (row.is_ok ? kAccent : kTextSecondary);
}

void draw_info_row(Canvas& canvas, std::int32_t y, const InfoRow& row, std::int32_t label_w) {
    using namespace palette;
    const std::int32_t top = text_top(y + 12, 9);
    draw_text_clipped(canvas, kContentX + 8, top, label_w, row.label, 9, kTextPrimary);
    draw_text_right(canvas, kContentX + kContentW - 8, top, kContentW - label_w - 24, row.value, 9,
                    row_value_color(row));
}

void draw_info_rows(Canvas& canvas,
                    std::int32_t start_y,
                    const std::vector<InfoRow>& rows,
                    std::size_t scroll_offset,
                    std::size_t max_visible) {
    if (scroll_offset >= rows.size()) {
        return;
    }
    const std::size_t count = std::min(max_visible, rows.size() - scroll_offset);
    draw_hline(canvas, kContentX, start_y, kContentW, palette::kListRule);
    for (std::size_t i = 0; i < count; ++i) {
        const std::int32_t y = start_y + static_cast<std::int32_t>(i) * kInfoRowStep;
        draw_info_row(canvas, y, rows[scroll_offset + i], 150);
        draw_hline(canvas, kContentX, y + kInfoRowStep - 1, kContentW, palette::kListRule);
    }
}
