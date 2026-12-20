#pragma once

// Bounded memoization for fitted-text layout. Keys are the exact inputs of a
// layout query (text bytes, pixel size, width budget, UI language); values are
// trivially copyable results. The cache is filled only by lookup-or-compute
// callers and resets wholesale once it outgrows its bound, which keeps memory
// flat for cycling strings while repeated static strings hit every frame.

#include <cstdint>
#include <string>
#include <unordered_map>

namespace kaibench::ui::detail {

template <typename Result>
class TextLayoutCache {
public:
    static constexpr std::size_t kMaxEntries = 512U;

    /// Returns the cached result for key, or nullptr when missing.
    [[nodiscard]] const Result* find(std::uint8_t language,
                                     std::int32_t size_px,
                                     std::int32_t max_px,
                                     std::string_view text) const {
        const auto it = entries_.find(make_key(language, size_px, max_px, text));
        return it == entries_.end() ? nullptr : &it->second;
    }

    void store(std::uint8_t language,
               std::int32_t size_px,
               std::int32_t max_px,
               std::string_view text,
               const Result& result) {
        if (entries_.size() >= kMaxEntries) {
            entries_.clear();
        }
        entries_.emplace(make_key(language, size_px, max_px, text), result);
    }

private:
    static std::string make_key(std::uint8_t language,
                                std::int32_t size_px,
                                std::int32_t max_px,
                                std::string_view text) {
        std::string key;
        key.reserve(text.size() + 13U);
        key.push_back(static_cast<char>(language));
        for (int shift = 24; shift >= 0; shift -= 8) {
            key.push_back(static_cast<char>((static_cast<std::uint32_t>(size_px) >> shift) & 0xFFU));
        }
        for (int shift = 24; shift >= 0; shift -= 8) {
            key.push_back(static_cast<char>((static_cast<std::uint32_t>(max_px) >> shift) & 0xFFU));
        }
        key.append(text);
        return key;
    }

    std::unordered_map<std::string, Result> entries_{};
};

}  // namespace kaibench::ui::detail
