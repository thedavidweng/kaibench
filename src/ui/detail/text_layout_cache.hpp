#pragma once

// Bounded memoization for fitted-text layout. Keys are the exact inputs of a
// layout query (text bytes, pixel size, width budget, UI language); values are
// trivially copyable results. Lookup hashes and compares those inputs directly,
// so steady-state hits perform no key allocation.

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace kaibench::ui::detail {

template <typename Result>
class TextLayoutCache {
public:
    static constexpr std::size_t kMaxEntries = 512U;

    [[nodiscard]] const Result* find(std::uint8_t language,
                                     std::int32_t size_px,
                                     std::int32_t max_px,
                                     std::string_view text) const {
        if (size_ == 0U) {
            return nullptr;
        }
        const std::uint64_t hash = hash_key(language, size_px, max_px, text);
        for (std::size_t probe = 0U; probe < kCapacity; ++probe) {
            const Slot& slot = slots_[slot_index(hash, probe)];
            if (!slot.occupied) {
                return nullptr;
            }
            if (slot.hash == hash && slot.language == language && slot.size_px == size_px &&
                slot.max_px == max_px && slot.text == text) {
                return &slot.result;
            }
        }
        return nullptr;
    }

    void store(std::uint8_t language,
               std::int32_t size_px,
               std::int32_t max_px,
               std::string_view text,
               const Result& result) {
        const std::uint64_t hash = hash_key(language, size_px, max_px, text);
        if (size_ >= kMaxEntries) {
            clear();
        }
        for (std::size_t probe = 0U; probe < kCapacity; ++probe) {
            Slot& slot = slots_[slot_index(hash, probe)];
            if (!slot.occupied) {
                slot.occupied = true;
                slot.hash = hash;
                slot.language = language;
                slot.size_px = size_px;
                slot.max_px = max_px;
                slot.text = text;
                slot.result = result;
                ++size_;
                return;
            }
            if (slot.hash == hash && slot.language == language && slot.size_px == size_px &&
                slot.max_px == max_px && slot.text == text) {
                slot.result = result;
                return;
            }
        }
    }

private:
    static constexpr std::size_t kCapacity = 1024U;

    struct Slot {
        bool occupied{false};
        std::uint64_t hash{0};
        std::uint8_t language{0};
        std::int32_t size_px{0};
        std::int32_t max_px{0};
        std::string text{};
        Result result{};
    };

    static void mix_u64(std::uint64_t& h, std::uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
        h ^= h >> 29U;
    }

    static std::uint64_t hash_key(std::uint8_t language,
                                  std::int32_t size_px,
                                  std::int32_t max_px,
                                  std::string_view text) {
        std::uint64_t h = 14695981039346656037ULL;
        mix_u64(h, language);
        mix_u64(h, static_cast<std::uint32_t>(size_px));
        mix_u64(h, static_cast<std::uint32_t>(max_px));
        mix_u64(h, text.size());
        const char* p = text.data();
        std::size_t remaining = text.size();
        while (remaining >= sizeof(std::uint64_t)) {
            std::uint64_t word = 0;
            std::memcpy(&word, p, sizeof(word));
            mix_u64(h, word);
            p += sizeof(word);
            remaining -= sizeof(word);
        }
        if (remaining != 0U) {
            std::uint64_t word = 0;
            std::memcpy(&word, p, remaining);
            mix_u64(h, word);
        }
        return h;
    }

    static constexpr std::size_t slot_index(std::uint64_t hash, std::size_t probe) {
        return static_cast<std::size_t>(hash + probe) & (kCapacity - 1U);
    }

    void clear() {
        for (Slot& slot : slots_) {
            slot = Slot{};
        }
        size_ = 0U;
    }

    std::array<Slot, kCapacity> slots_{};
    std::size_t size_{0};
};

}  // namespace kaibench::ui::detail
