#include "ui/font.hpp"

#include "i18n/language.hpp"
#include "ui/detail/text_layout_cache.hpp"

#include <ft2build.h>
#include FT_FREETYPE_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace kaibench::ui {

namespace {

constexpr std::string_view kEllipsis = "\xE2\x80\xA6";

struct Glyph {
    std::int32_t left{0};
    std::int32_t top{0};
    std::int32_t advance{0};
    std::int32_t width{0};
    std::int32_t rows{0};
    std::vector<std::uint8_t> coverage{};
};

class GlyphCache {
public:
    GlyphCache() {
        for (auto& table : ascii_slots_) {
            table.fill(kSlotUnresolved);
        }
        if (FT_Init_FreeType(&library_) != 0) {
            throw std::runtime_error("FreeType initialization failed");
        }
        try {
            const FontSet set = load_platform_fonts();
            for (std::size_t i = 0; i < kFontSlotCount; ++i) {
                if (set[i].data == nullptr) {
                    continue;
                }
                if (FT_New_Memory_Face(library_, static_cast<const FT_Byte*>(set[i].data),
                                       static_cast<FT_Long>(set[i].size), 0, &faces_[i]) != 0) {
                    throw std::runtime_error("UI font face " + std::to_string(i) + " failed to load");
                }
            }
            if (faces_[static_cast<std::size_t>(FontSlot::Standard)] == nullptr) {
                throw std::runtime_error("Standard UI font is missing");
            }
        } catch (...) {
            release();
            throw;
        }
    }

    ~GlyphCache() { release(); }

    GlyphCache(const GlyphCache&) = delete;
    GlyphCache& operator=(const GlyphCache&) = delete;

    struct ResolvedGlyph {
        const Glyph& glyph;
        FontSlot slot;
    };

    ResolvedGlyph get(std::uint32_t codepoint,
                      std::int32_t size_px,
                      std::optional<FontSlot> active_slot = std::nullopt) {
        const i18n::Language lang = i18n::current_language();
        if (codepoint < 0x80U) {
            if (const AsciiGlyphEntry* entry = ascii_entry(lang, size_px)) {
                if (const Glyph* cached = entry->glyphs[codepoint]) {
                    return {*cached, entry->slots[codepoint]};
                }
            }
        }
        // A codepoint no face covers renders the Standard face's missing-glyph box.
        const FontSlot slot = resolve_slot(codepoint, lang, active_slot);
        const std::uint64_t key = (static_cast<std::uint64_t>(size_px) << 32U) |
                                  (static_cast<std::uint64_t>(slot) << 24U) | codepoint;
        if (const auto it = glyphs_.find(key); it != glyphs_.end()) {
            remember_ascii_glyph(lang, size_px, codepoint, &it->second, slot);
            return {it->second, slot};
        }
        const auto slot_index = static_cast<std::size_t>(slot);
        FT_Face face = faces_[slot_index];
        if (size_px != face_size_px_[slot_index]) {
            if (FT_Set_Pixel_Sizes(face, 0, static_cast<FT_UInt>(size_px)) != 0) {
                throw std::runtime_error("FreeType rejected UI font size");
            }
            face_size_px_[slot_index] = size_px;
        }
        if (FT_Load_Char(face, codepoint, FT_LOAD_RENDER | FT_LOAD_TARGET_LIGHT) != 0) {
            throw std::runtime_error("FreeType failed to render UI glyph");
        }
        const FT_GlyphSlot glyph_slot = face->glyph;
        const FT_Bitmap& bmp = glyph_slot->bitmap;
        Glyph g{};
        g.left = glyph_slot->bitmap_left;
        g.top = glyph_slot->bitmap_top;
        g.advance = static_cast<std::int32_t>((glyph_slot->advance.x + 32) >> 6);
        g.width = static_cast<std::int32_t>(bmp.width);
        g.rows = static_cast<std::int32_t>(bmp.rows);
        g.coverage.resize(static_cast<std::size_t>(g.width) * static_cast<std::size_t>(g.rows));
        for (std::int32_t row = 0; row < g.rows; ++row) {
            const unsigned char* src = bmp.buffer + static_cast<std::ptrdiff_t>(row) * bmp.pitch;
            std::copy(src, src + g.width, g.coverage.begin() + static_cast<std::ptrdiff_t>(row) * g.width);
        }
        const Glyph& stored = glyphs_.emplace(key, std::move(g)).first->second;
        remember_ascii_glyph(lang, size_px, codepoint, &stored, slot);
        return {stored, slot};
    }

private:
    static constexpr std::uint8_t kSlotUnresolved = 0xFFU;
    static constexpr std::uint8_t kSlotMissing = 0xFEU;
    static constexpr std::size_t kAsciiCacheSlots = 32U;

    struct AsciiGlyphEntry {
        bool valid{false};
        i18n::Language lang{i18n::Language::En};
        std::int32_t size_px{0};
        std::array<const Glyph*, 0x80U> glyphs{};
        std::array<FontSlot, 0x80U> slots{};
    };

    const AsciiGlyphEntry* ascii_entry(i18n::Language lang, std::int32_t size_px) const {
        const AsciiGlyphEntry& entry = ascii_glyph_entries_[ascii_entry_index(lang, size_px)];
        return entry.valid && entry.lang == lang && entry.size_px == size_px ? &entry : nullptr;
    }

    void remember_ascii_glyph(i18n::Language lang,
                              std::int32_t size_px,
                              std::uint32_t codepoint,
                              const Glyph* glyph,
                              FontSlot slot) {
        if (codepoint >= 0x80U) {
            return;
        }
        AsciiGlyphEntry& entry = ascii_glyph_entries_[ascii_entry_index(lang, size_px)];
        if (entry.valid && entry.lang == lang && entry.size_px == size_px) {
            entry.glyphs[codepoint] = glyph;
            entry.slots[codepoint] = slot;
            return;
        }
        entry.valid = true;
        entry.lang = lang;
        entry.size_px = size_px;
        entry.glyphs.fill(nullptr);
        entry.glyphs[codepoint] = glyph;
        entry.slots[codepoint] = slot;
    }

    static constexpr std::size_t ascii_entry_index(i18n::Language lang,
                                                   std::int32_t size_px) noexcept {
        const std::uint32_t key = static_cast<std::uint32_t>(size_px) * 33U +
                                  static_cast<std::uint32_t>(lang) * 29U;
        return key & (kAsciiCacheSlots - 1U);
    }

    bool has_glyph(FontSlot slot, std::uint32_t codepoint) const {
        FT_Face face = faces_[static_cast<std::size_t>(slot)];
        return face != nullptr && FT_Get_Char_Index(face, codepoint) != 0;
    }

    std::uint8_t resolve_uncached(std::uint32_t codepoint,
                                  i18n::Language lang,
                                  std::optional<FontSlot> active_slot) const {
        if (active_slot.has_value() && is_combining_mark(codepoint) &&
            has_glyph(*active_slot, codepoint)) {
            return static_cast<std::uint8_t>(*active_slot);
        }
        for (const FontSlot slot : font_priority(lang)) {
            if (has_glyph(slot, codepoint)) {
                return static_cast<std::uint8_t>(slot);
            }
        }
        return kSlotMissing;
    }

    FontSlot resolve_slot(std::uint32_t codepoint,
                          i18n::Language lang,
                          std::optional<FontSlot> active_slot) {
        const auto lang_index = static_cast<std::size_t>(lang);
        std::uint32_t cache_key = codepoint;
        if (codepoint >= 0x80U && active_slot.has_value() && is_combining_mark(codepoint)) {
            cache_key |= (static_cast<std::uint32_t>(*active_slot) + 1U) << 24U;
        }
        std::uint8_t resolved = kSlotUnresolved;
        if (codepoint < 0x80U) {
            resolved = ascii_slots_[lang_index][codepoint];
        } else if (const auto it = non_ascii_slots_[lang_index].find(cache_key);
                   it != non_ascii_slots_[lang_index].end()) {
            resolved = it->second;
        }
        if (resolved == kSlotUnresolved) {
            resolved = resolve_uncached(codepoint, lang, active_slot);
            if (codepoint < 0x80U) {
                ascii_slots_[lang_index][codepoint] = resolved;
            } else {
                non_ascii_slots_[lang_index].emplace(cache_key, resolved);
            }
        }
        return resolved == kSlotMissing ? FontSlot::Standard : static_cast<FontSlot>(resolved);
    }

    void release() {
        for (FT_Face& face : faces_) {
            if (face != nullptr) {
                FT_Done_Face(face);
                face = nullptr;
            }
        }
        FT_Done_FreeType(library_);
        library_ = nullptr;
    }

    FT_Library library_{nullptr};
    std::array<FT_Face, kFontSlotCount> faces_{};
    std::array<std::int32_t, kFontSlotCount> face_size_px_{};
    std::array<std::array<std::uint8_t, 0x80U>, i18n::kLanguageCount> ascii_slots_{};
    std::array<std::unordered_map<std::uint32_t, std::uint8_t>, i18n::kLanguageCount>
        non_ascii_slots_{};
    std::unordered_map<std::uint64_t, Glyph> glyphs_{};
    std::array<AsciiGlyphEntry, kAsciiCacheSlots> ascii_glyph_entries_{};
};

GlyphCache& glyph_cache() {
    static GlyphCache cache;
    return cache;
}

std::int32_t size_px_for(const Canvas& canvas, std::int32_t logical_y, std::int32_t size) {
    return std::max(1, canvas.scale_y(logical_y + size) - canvas.scale_y(logical_y));
}

detail::TextLayoutCache<std::int32_t>& measure_cache();

std::int32_t measure_px_uncached(std::string_view text, std::int32_t size_px) {
    std::int32_t width = 0;
    std::size_t pos = 0U;
    std::optional<FontSlot> active_slot;
    while (pos < text.size()) {
        const auto resolved = glyph_cache().get(next_utf8(text, pos), size_px, active_slot);
        active_slot = resolved.slot;
        width += resolved.glyph.advance;
    }
    return width;
}

std::int32_t measure_px(std::string_view text, std::int32_t size_px) {
    const auto language = static_cast<std::uint8_t>(i18n::current_language());
    if (const std::int32_t* hit = measure_cache().find(language, size_px, -1, text)) {
        return *hit;
    }
    const std::int32_t width = measure_px_uncached(text, size_px);
    measure_cache().store(language, size_px, -1, text, width);
    return width;
}

std::int32_t draw_px(Canvas& canvas,
                     std::int32_t pen_x,
                     std::int32_t top_px,
                     std::string_view text,
                     std::int32_t size_px,
                     Color color) {
    const std::int32_t baseline = top_px + (size_px * 4 + 2) / 5;
    const std::int32_t start_x = pen_x;
    std::size_t pos = 0U;
    std::optional<FontSlot> active_slot;
    while (pos < text.size()) {
        const auto resolved = glyph_cache().get(next_utf8(text, pos), size_px, active_slot);
        active_slot = resolved.slot;
        const Glyph& g = resolved.glyph;
        canvas.blend_mask_px(pen_x + g.left, baseline - g.top, g.width, g.rows,
                             g.coverage.data(), color);
        pen_x += g.advance;
    }
    return pen_x - start_x;
}

struct FittedText {
    std::size_t prefix_bytes{0};
    bool append_ellipsis{false};
    std::int32_t width_px{0};
};

detail::TextLayoutCache<FittedText>& fit_cache() {
    static detail::TextLayoutCache<FittedText> cache;
    return cache;
}

detail::TextLayoutCache<std::int32_t>& measure_cache() {
    static detail::TextLayoutCache<std::int32_t> cache;
    return cache;
}

/// Measures once, keeping the longest prefix that leaves room for an ellipsis when needed.
FittedText fit_px_uncached(std::string_view text, std::int32_t size_px, std::int32_t max_px) {
    const std::int32_t ellipsis_width = measure_px(kEllipsis, size_px);
    std::int32_t width = 0;
    std::int32_t fitting_width = 0;
    std::size_t pos = 0U;
    std::size_t fitting = 0U;
    std::optional<FontSlot> active_slot;
    while (pos < text.size()) {
        const auto resolved = glyph_cache().get(next_utf8(text, pos), size_px, active_slot);
        active_slot = resolved.slot;
        width += resolved.glyph.advance;
        if (width + ellipsis_width <= max_px) {
            fitting = pos;
            fitting_width = width;
        }
    }
    if (width <= max_px) {
        return {text.size(), false, width};
    }
    if (ellipsis_width > max_px) {
        return {};
    }
    return {fitting, true, fitting_width + ellipsis_width};
}

FittedText fit_px(std::string_view text, std::int32_t size_px, std::int32_t max_px) {
    const auto language = static_cast<std::uint8_t>(i18n::current_language());
    if (const FittedText* hit = fit_cache().find(language, size_px, max_px, text)) {
        return *hit;
    }
    const FittedText result = fit_px_uncached(text, size_px, max_px);
    fit_cache().store(language, size_px, max_px, text, result);
    return result;
}

void draw_fitted_px(Canvas& canvas,
                    std::int32_t pen_x,
                    std::int32_t top_px,
                    std::string_view text,
                    const FittedText& fitted,
                    std::int32_t size_px,
                    Color color) {
    const std::int32_t prefix_width =
        draw_px(canvas, pen_x, top_px, text.substr(0, fitted.prefix_bytes), size_px, color);
    if (fitted.append_ellipsis) {
        draw_px(canvas, pen_x + prefix_width, top_px, kEllipsis, size_px, color);
    }
}

}  // namespace

void init_fonts() {
    (void)glyph_cache();
}

std::int32_t measure_text_width(std::string_view text, std::int32_t font_size_logical) {
    if (text.empty() || font_size_logical <= 0) {
        return 0;
    }
    // Measured at the 720p (2x) reference so layout decisions match the default framebuffer.
    return (measure_px(text, font_size_logical * 2) + 1) / 2;
}

void draw_text(Canvas& canvas,
               std::int32_t logical_x,
               std::int32_t logical_y,
               std::string_view text,
               std::int32_t font_size_logical,
               Color color) {
    if (text.empty() || font_size_logical <= 0 || canvas.width_px() <= 0 || canvas.height_px() <= 0) {
        return;
    }
    draw_px(canvas, canvas.scale_x(logical_x), canvas.scale_y(logical_y), text,
            size_px_for(canvas, logical_y, font_size_logical), color);
}

void draw_text_clipped(Canvas& canvas,
                       std::int32_t logical_x,
                       std::int32_t logical_y,
                       std::int32_t max_width_logical,
                       std::string_view text,
                       std::int32_t font_size_logical,
                       Color color) {
    if (max_width_logical <= 0 || font_size_logical <= 0 || text.empty()) {
        return;
    }
    const std::int32_t size_px = size_px_for(canvas, logical_y, font_size_logical);
    const std::int32_t max_px = canvas.scale_x(logical_x + max_width_logical) - canvas.scale_x(logical_x);
    draw_fitted_px(canvas, canvas.scale_x(logical_x), canvas.scale_y(logical_y), text,
                   fit_px(text, size_px, max_px), size_px, color);
}

void draw_text_right(Canvas& canvas,
                     std::int32_t logical_right,
                     std::int32_t logical_y,
                     std::int32_t max_width_logical,
                     std::string_view text,
                     std::int32_t font_size_logical,
                     Color color) {
    if (max_width_logical <= 0 || font_size_logical <= 0 || text.empty()) {
        return;
    }
    const std::int32_t size_px = size_px_for(canvas, logical_y, font_size_logical);
    const std::int32_t right_px = canvas.scale_x(logical_right);
    const std::int32_t max_px = right_px - canvas.scale_x(logical_right - max_width_logical);
    const FittedText fitted = fit_px(text, size_px, max_px);
    draw_fitted_px(canvas, right_px - fitted.width_px, canvas.scale_y(logical_y), text, fitted,
                   size_px, color);
}

void draw_text_centered(Canvas& canvas,
                        std::int32_t logical_x,
                        std::int32_t logical_y,
                        std::int32_t width_logical,
                        std::string_view text,
                        std::int32_t font_size_logical,
                        Color color) {
    if (text.empty() || font_size_logical <= 0 || canvas.width_px() <= 0 || canvas.height_px() <= 0) {
        return;
    }
    const std::int32_t size_px = size_px_for(canvas, logical_y, font_size_logical);
    const std::int32_t left_px = canvas.scale_x(logical_x);
    const std::int32_t width_px = canvas.scale_x(logical_x + width_logical) - left_px;
    const FittedText fitted = fit_px(text, size_px, width_px);
    draw_fitted_px(canvas, left_px + std::max(0, (width_px - fitted.width_px) / 2),
                   canvas.scale_y(logical_y), text, fitted, size_px, color);
}

}  // namespace kaibench::ui
