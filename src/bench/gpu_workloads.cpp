#include "bench/gpu_workloads.hpp"
#include "bench/stats.hpp"
#include "compiled_shaders.hpp"

#include <algorithm>
#include <bit>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

namespace kaibench::bench {

namespace {

using namespace kaibench::gpu;

#include "gpu/detail/gpu_validation.inc"

template <typename ExecT>
void assign_optional_gfx_slice_fields(ExecT& exec,
                                      const std::optional<std::uint64_t>& cpu_rec_med,
                                      const std::optional<std::uint64_t>& cpu_qsub_med,
                                      std::uint32_t msaa) {
    if constexpr (requires(ExecT e) { e.cpu_record_ns; }) {
        exec.cpu_record_ns = cpu_rec_med;
    }
    if constexpr (requires(ExecT e) { e.cpu_queue_submit_ns; }) {
        exec.cpu_queue_submit_ns = cpu_qsub_med;
    }
    if constexpr (requires(ExecT e) { e.sample_count_msaa; }) {
        exec.sample_count_msaa = msaa;
    }
}

template <typename MetaT>
void assign_optional_fps_basis(MetaT& meta, const char* basis) {
    if constexpr (requires(MetaT m) { m.fps_basis; }) {
        meta.fps_basis = basis;
    }
}

template <typename MetaT>
void append_optional_fps_basis(std::string& key, const MetaT& meta) {
    if constexpr (requires(MetaT m) { m.fps_basis; }) {
        key += "|" + meta.fps_basis;
    }
}

StructuredError to_structured_error(const VulkanErrorRecord& vk_err, const std::string& fallback_ctx) {
    return StructuredError{
        vk_err.domain.empty() ? "vulkan" : vk_err.domain,
        vk_err.code.empty() ? format_vk_result(vk_err.vk_result) : vk_err.code,
        vk_err.reason,
        vk_err.context.empty() ? fallback_ctx : vk_err.context,
    };
}

struct GpuPreparedState : PreparedWorkload {
    std::shared_ptr<IGpuComputeBackend> backend{};
    GpuDispatchParams dispatch{};
    std::vector<std::uint8_t> input_bytes{};
    std::vector<std::uint8_t> last_output_bytes{};
    std::string expected_summary{};
    std::uint64_t work_count{0};
    bool unavailable{false};
    std::optional<StructuredError> unsupported_error{};
};

std::string format_digest_with_spv(std::string_view spv_sha256, const char* tag) {
    return std::string("spv:") + std::string(spv_sha256.substr(0, 16)) + ":" + tag;
}

std::string format_gfx_digest(std::string_view vert_sha256,
                              std::string_view frag_sha256,
                              std::uint32_t width,
                              std::uint32_t height,
                              const char* tag) {
    return std::string("spv:") + std::string(vert_sha256.substr(0, 12)) + "+" +
           std::string(frag_sha256.substr(0, 12)) + ":" + std::to_string(width) + "x" +
           std::to_string(height) + ":" + tag;
}

std::string fnv1a_64_hex(const std::uint8_t* data, std::size_t len) {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0U; i < len; ++i) {
        h ^= static_cast<std::uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

std::uint8_t float_to_unorm8(float v) noexcept {
    const float c = std::clamp(v, 0.0f, 1.0f);
    return static_cast<std::uint8_t>(std::lround(c * 255.0f));
}

void set_clear_pixel(std::uint8_t out_rgba[4]) noexcept {
    out_rgba[0] = 16U;
    out_rgba[1] = 17U;
    out_rgba[2] = 20U;
    out_rgba[3] = 255U;
}

struct GfxProbePoint {
    std::uint32_t x{0};
    std::uint32_t y{0};
};

std::vector<GfxProbePoint> build_gfx_probe_points(GpuGraphicsWorkloadKind kind,
                                                  std::uint32_t w,
                                                  std::uint32_t h,
                                                  std::uint32_t batch_count) {
    std::vector<GfxProbePoint> pts;
    if (w < 6U || h < 6U) {
        return {{0U, 0U}};
    }
    // Exterior/corner background pixels + 4x4 interior grid across the full frame
    pts.push_back({2U, 2U});
    pts.push_back({w - 3U, h - 3U});
    for (std::uint32_t gy = 1U; gy <= 4U; ++gy) {
        const std::uint32_t py = (h * gy) / 5U;
        for (std::uint32_t gx = 1U; gx <= 4U; ++gx) {
            const std::uint32_t px = (w * gx) / 5U;
            pts.push_back({px, py});
        }
    }

    if (kind == GpuGraphicsWorkloadKind::TechnicalPbr) {
        const std::uint32_t cols = (batch_count <= 4U) ? 2U : 4U;
        constexpr std::uint32_t kRows = 2U;
        auto cell_center = [w, h, cols](std::uint32_t c, std::uint32_t r) {
            const float cell_w = 1.64f / static_cast<float>(cols);
            const float cell_h = 1.64f / static_cast<float>(kRows);
            const float ndc_x = -0.82f + (static_cast<float>(c) + 0.5f) * cell_w;
            const float ndc_y = -0.82f + (static_cast<float>(r) + 0.5f) * cell_h;
            const auto px = static_cast<std::uint32_t>(
                std::clamp((ndc_x * 0.5f + 0.5f) * static_cast<float>(w), 0.0f, static_cast<float>(w - 1U)));
            const auto py = static_cast<std::uint32_t>(
                std::clamp((ndc_y * 0.5f + 0.5f) * static_cast<float>(h), 0.0f, static_cast<float>(h - 1U)));
            return GfxProbePoint{px, py};
        };
        for (std::uint32_t r = 0U; r < kRows; ++r) {
            for (std::uint32_t c = 0U; c < cols; ++c) {
                pts.push_back(cell_center(c, r));
            }
        }
        return pts;
    }
    if (kind == GpuGraphicsWorkloadKind::DrawSubmission) {
        const std::uint32_t draws = (batch_count == 0U) ? 1U : batch_count;
        const std::uint32_t cols = (draws <= 1000U) ? 40U : 50U;
        const std::uint32_t rows = (draws <= 1000U) ? 25U : 40U;
        auto cell_point = [w, h, cols, rows](std::uint32_t c, std::uint32_t r, float inset) {
            const float cell_w = 1.80f / static_cast<float>(cols);
            const float cell_h = 1.80f / static_cast<float>(rows);
            const float ndc_x = -0.90f + (static_cast<float>(c) + inset) * cell_w;
            const float ndc_y = -0.90f + (static_cast<float>(r) + inset) * cell_h;
            const auto px = static_cast<std::uint32_t>(
                std::clamp((ndc_x * 0.5f + 0.5f) * static_cast<float>(w), 0.0f, static_cast<float>(w - 1U)));
            const auto py = static_cast<std::uint32_t>(
                std::clamp((ndc_y * 0.5f + 0.5f) * static_cast<float>(h), 0.0f, static_cast<float>(h - 1U)));
            return GfxProbePoint{px, py};
        };
        pts.push_back(cell_point(0U, 0U, 0.45f));
        pts.push_back(cell_point(cols / 2U, rows / 2U, 0.45f));
        pts.push_back(cell_point(cols - 1U, rows - 1U, 0.45f));
        pts.push_back(cell_point(cols / 4U, rows / 4U, 0.45f));
        pts.push_back(cell_point((cols * 3U) / 4U, (rows * 3U) / 4U, 0.45f));
        return pts;
    }
    pts.push_back({w / 4U, h / 4U});
    pts.push_back({w / 2U, h / 2U});
    pts.push_back({(w * 3U) / 4U, h / 4U});
    pts.push_back({w / 2U, (h * 3U) / 4U});
    return pts;
}

struct GfxPreparedState : PreparedWorkload {
    std::shared_ptr<IGpuGraphicsBackend> backend{};
    GpuGraphicsParams params{};
    std::vector<std::uint8_t> last_rgba_bytes{};
    std::string expected_summary{};
    std::uint64_t work_count{0};
    bool unavailable{false};
    std::optional<StructuredError> unsupported_error{};
};

SliceExecution run_gpu_graphics_slice(PreparedWorkload& base,
                                      const std::atomic<bool>& cancel_flag) {
    auto& st = static_cast<GfxPreparedState&>(base);
    if (st.unavailable) {
        return SliceExecution{
            false,
            0ULL,
            "",
            st.unsupported_error ? st.unsupported_error->reason : "Vulkan unavailable",
            std::nullopt,
            st.backend ? st.backend->capabilities().graphics_recommended_timing_method
                       : "wall_clock_fence",
            st.unsupported_error,
            false,
            true,
        };
    }

    if (st.backend->is_device_lost()) {
        return SliceExecution{
            false,
            0ULL,
            "",
            "Stopped after VK_ERROR_DEVICE_LOST",
            std::nullopt,
            st.backend->capabilities().graphics_recommended_timing_method,
            StructuredError{
                "vulkan",
                format_vk_result(-4),
                "Vulkan device lost",
                st.params.test_id,
            },
            true,
            false,
        };
    }

    st.last_rgba_bytes.clear();
    const GpuGraphicsResult gres = st.backend->execute_graphics(
        st.params, st.last_rgba_bytes, cancel_flag);

    if (!gres.ok) {
        if (gres.insufficient_memory) {
            const std::optional<StructuredError> mem_err =
                gres.error.has_value()
                    ? std::optional<StructuredError>(to_structured_error(*gres.error, st.params.test_id))
                    : std::optional<StructuredError>(StructuredError{
                          "runner",
                          "SKIPPED_INSUFFICIENT_MEMORY",
                          "Insufficient GPU memory for fixed offscreen target",
                          st.params.test_id,
                      });
            return SliceExecution{
                false,
                0ULL,
                "",
                mem_err->reason,
                std::nullopt,
                gres.timing_method,
                mem_err,
                false,
                false,
                true,
                gres.required_bytes > 0ULL ? gres.required_bytes : st.params.required_bytes,
                gres.available_bytes,
            };
        }
        StructuredError err = gres.error.has_value()
                                  ? to_structured_error(*gres.error, st.params.test_id)
                                  : StructuredError{
                                        "vulkan",
                                        format_vk_result(gres.vk_result),
                                        gres.timed_out ? "Vulkan graphics fence wait timed out"
                                                       : "Vulkan graphics execution failed",
                                        st.params.test_id,
                                    };
        return SliceExecution{
            false,
            0ULL,
            "",
            err.reason,
            std::nullopt,
            gres.timing_method,
            err,
            gres.device_lost,
            gres.unsupported,
        };
    }

    const bool is_cpu_sub = (st.params.kind == GpuGraphicsWorkloadKind::DrawSubmission);
    if (!is_cpu_sub && gres.timing_method == "cpu_submission") {
        return SliceExecution{
            false,
            0ULL,
            "",
            "Invalid timing method 'cpu_submission' reported for GPU execution workload",
            std::nullopt,
            gres.timing_method,
            StructuredError{
                "vulkan",
                "INVALID_TIMING_METHOD",
                "Non-submission graphics workload must use vk_timestamp or wall_clock_fence",
                st.params.test_id,
            },
            false,
            false,
        };
    }
    const std::uint64_t measured_ns =
        is_cpu_sub ? gres.total_cpu_submit_ns : gres.total_gpu_ns;
    const std::string timing_method =
        is_cpu_sub ? "cpu_submission" : gres.timing_method;
    const std::optional<std::uint64_t> cpu_sub_med =
        compute_percentile_u64(gres.frame_cpu_submit_ns, 50.0);
    const std::optional<std::uint64_t> cpu_rec_med =
        compute_percentile_u64(gres.frame_cpu_record_ns, 50.0);
    const std::optional<std::uint64_t> cpu_qsub_med =
        compute_percentile_u64(gres.frame_cpu_queue_submit_ns, 50.0);

    SliceExecution exec{};
    exec.ok = true;
    exec.work_completed = st.work_count;
    exec.actual_digest = "gpu_gfx_ok";
    exec.measured_duration_ns = measured_ns;
    exec.timing_method = timing_method;
    exec.cpu_submit_ns = cpu_sub_med;
    exec.frame_durations_ns = gres.frame_gpu_ns;
    exec.color_format = gres.color_format;
    exec.depth_format = gres.depth_format;
    assign_optional_gfx_slice_fields(exec, cpu_rec_med, cpu_qsub_med, gres.sample_count_msaa);
    return exec;
}

ValidationReport validate_graphics_output(const GfxPreparedState& st) {
    const std::uint32_t w = st.params.width;
    const std::uint32_t h = st.params.height;
    const std::size_t expected_bytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U;
    if (st.last_rgba_bytes.size() != expected_bytes) {
        return ValidationReport{
            true,
            false,
            "rgba=" + std::to_string(expected_bytes),
            "rgba=" + std::to_string(st.last_rgba_bytes.size()),
            "Offscreen readback size mismatch",
        };
    }

    const std::string actual_fnv = fnv1a_64_hex(st.last_rgba_bytes.data(), expected_bytes);
    const auto probes = build_gfx_probe_points(st.params.kind, w, h, st.params.batch_count);

    std::uint32_t max_channel_diff = 0U;
    std::uint8_t worst_exp[4]{};
    std::uint8_t worst_act[4]{};
    std::uint32_t worst_x = 0U;
    std::uint32_t worst_y = 0U;
    bool non_trivial = false;
    const std::uint8_t* first_px = st.last_rgba_bytes.data();

    for (const auto& pt : probes) {
        std::uint8_t exp_rgba[4]{};
        reference_graphics_pixel(st.params.kind, w, h, st.params.batch_count, pt.x, pt.y, exp_rgba);
        const std::size_t off =
            (static_cast<std::size_t>(pt.y) * static_cast<std::size_t>(w) + pt.x) * 4U;
        const std::uint8_t* act_rgba = &st.last_rgba_bytes[off];

        if (act_rgba[0] != first_px[0] || act_rgba[1] != first_px[1] ||
            act_rgba[2] != first_px[2] || act_rgba[3] != first_px[3]) {
            non_trivial = true;
        }
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t d = (act_rgba[c] > exp_rgba[c])
                                        ? (act_rgba[c] - exp_rgba[c])
                                        : (exp_rgba[c] - act_rgba[c]);
            if (d > max_channel_diff) {
                max_channel_diff = d;
                std::memcpy(worst_exp, exp_rgba, 4U);
                std::memcpy(worst_act, act_rgba, 4U);
                worst_x = pt.x;
                worst_y = pt.y;
            }
        }
    }

    constexpr std::uint32_t kTolerance = 8U;
    const bool ok = non_trivial && (max_channel_diff <= kTolerance);

    char exp_buf[32];
    char act_buf[32];
    std::snprintf(exp_buf, sizeof(exp_buf), "%u,%u,%u,%u",
                  worst_exp[0], worst_exp[1], worst_exp[2], worst_exp[3]);
    std::snprintf(act_buf, sizeof(act_buf), "%u,%u,%u,%u#%s",
                  worst_act[0], worst_act[1], worst_act[2], worst_act[3], actual_fnv.substr(0, 8).c_str());

    std::string detail;
    if (!non_trivial) {
        detail = "Offscreen readback is uniform/blank (possible unexecuted render pass)";
    } else if (!ok) {
        detail = "Pixel mismatch at (" + std::to_string(worst_x) + "," + std::to_string(worst_y) +
                 ") max_diff=" + std::to_string(max_channel_diff);
    } else {
        detail = "Offscreen " + std::to_string(w) + "x" + std::to_string(h) +
                 " readback verified (max_diff=" + std::to_string(max_channel_diff) +
                 ", fnv1a=" + actual_fnv.substr(0, 12) + ")";
    }

    return ValidationReport{true, ok, exp_buf, act_buf, detail};
}

CpuWorkloadOps make_graphics_workload(GpuGraphicsWorkloadKind kind,
                                      RunProfile profile,
                                      std::shared_ptr<IGpuGraphicsBackend> backend) {
    const std::uint32_t width = (profile == RunProfile::Standard) ? 1920U : 1280U;
    const std::uint32_t height = (profile == RunProfile::Standard) ? 1080U : 720U;
    const std::string res_str = (profile == RunProfile::Standard) ? "1920x1080" : "1280x720";
    const std::uint32_t warmups = (profile == RunProfile::Quick) ? 1U : 2U;
    const std::uint32_t samples = (profile == RunProfile::Quick) ? 3U : 5U;
    const std::uint32_t frames_per_slice = (profile == RunProfile::Quick) ? 4U : 6U;

    // Color + Depth + Host-visible Readback Staging + 4 MiB pipeline/VBO/descriptor headroom.
    const std::uint64_t rt_bytes =
        static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) * 4ULL;
    std::uint64_t required_bytes = rt_bytes * 3ULL + 4ULL * 1024ULL * 1024ULL;
    if (kind == GpuGraphicsWorkloadKind::TextureSampling) {
        required_bytes += 512ULL * 1024ULL;
    }

    std::string test_id;
    std::string display_name;
    std::string precision = "rgba8_unorm_d32f";
    std::string workload_mode = "offscreen_graphics";
    std::string unit;
    std::string work_unit;
    std::uint32_t batch_count = 1U;
    std::uint64_t tris_per_frame = 0ULL;
    std::uint64_t draws_per_frame = 1ULL;
    std::uint64_t work_count = 0ULL;
    const std::uint32_t* vert_words = nullptr;
    std::size_t vert_word_count = 0U;
    std::string_view vert_sha;
    const std::uint32_t* frag_words = nullptr;
    std::size_t frag_word_count = 0U;
    std::string_view frag_sha;

    switch (kind) {
        case GpuGraphicsWorkloadKind::GeometryThroughput:
            test_id = "gpu.graphics.geometry";
            display_name = "GPU Graphics Geometry";
            unit = "MTris/s";
            work_unit = "triangles";
            batch_count = (profile == RunProfile::Quick) ? 64U : 128U;  // instances of 32x32 quad grid (2048 tris)
            tris_per_frame = 2048ULL * static_cast<std::uint64_t>(batch_count);
            draws_per_frame = 1ULL;
            work_count = tris_per_frame * static_cast<std::uint64_t>(frames_per_slice);
            vert_words = shaders::kGfxGeomVertSpvWords.data();
            vert_word_count = shaders::kGfxGeomVertSpvWords.size();
            vert_sha = shaders::kGfxGeomVertSpvSha256;
            frag_words = shaders::kGfxGeomFragSpvWords.data();
            frag_word_count = shaders::kGfxGeomFragSpvWords.size();
            frag_sha = shaders::kGfxGeomFragSpvSha256;
            break;
        case GpuGraphicsWorkloadKind::FillRate:
            test_id = "gpu.graphics.fill_rate";
            display_name = "GPU Graphics Fill-Rate";
            unit = "MPix/s";
            work_unit = "pixels";
            batch_count = (profile == RunProfile::Quick) ? 16U : 24U;  // back-to-front fullscreen layers
            tris_per_frame = 2ULL * static_cast<std::uint64_t>(batch_count);
            draws_per_frame = static_cast<std::uint64_t>(batch_count);
            work_count = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) *
                         static_cast<std::uint64_t>(batch_count) *
                         static_cast<std::uint64_t>(frames_per_slice);
            vert_words = shaders::kGfxQuadVertSpvWords.data();
            vert_word_count = shaders::kGfxQuadVertSpvWords.size();
            vert_sha = shaders::kGfxQuadVertSpvSha256;
            frag_words = shaders::kGfxFillFragSpvWords.data();
            frag_word_count = shaders::kGfxFillFragSpvWords.size();
            frag_sha = shaders::kGfxFillFragSpvSha256;
            break;
        case GpuGraphicsWorkloadKind::TextureSampling:
            test_id = "gpu.graphics.texture";
            display_name = "GPU Graphics Texture";
            unit = "MTex/s";
            work_unit = "texel_samples";
            batch_count = (profile == RunProfile::Quick) ? 8U : 12U;  // layers x 8 bilinear taps
            tris_per_frame = 2ULL * static_cast<std::uint64_t>(batch_count);
            draws_per_frame = static_cast<std::uint64_t>(batch_count);
            work_count = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) *
                         8ULL * static_cast<std::uint64_t>(batch_count) *
                         static_cast<std::uint64_t>(frames_per_slice);
            vert_words = shaders::kGfxQuadVertSpvWords.data();
            vert_word_count = shaders::kGfxQuadVertSpvWords.size();
            vert_sha = shaders::kGfxQuadVertSpvSha256;
            frag_words = shaders::kGfxTextureFragSpvWords.data();
            frag_word_count = shaders::kGfxTextureFragSpvWords.size();
            frag_sha = shaders::kGfxTextureFragSpvSha256;
            break;
        case GpuGraphicsWorkloadKind::TechnicalPbr:
            test_id = "gpu.graphics.pbr";
            display_name = "GPU Graphics Technical PBR";
            unit = "FPS";
            work_unit = "frames";
            batch_count = (profile == RunProfile::Quick) ? 4U : 8U;  // sphere instances (64x32 grid = 4096 tris)
            tris_per_frame = 4096ULL * static_cast<std::uint64_t>(batch_count);
            draws_per_frame = 1ULL;
            work_count = static_cast<std::uint64_t>(frames_per_slice);
            vert_words = shaders::kGfxPbrVertSpvWords.data();
            vert_word_count = shaders::kGfxPbrVertSpvWords.size();
            vert_sha = shaders::kGfxPbrVertSpvSha256;
            frag_words = shaders::kGfxPbrFragSpvWords.data();
            frag_word_count = shaders::kGfxPbrFragSpvWords.size();
            frag_sha = shaders::kGfxPbrFragSpvSha256;
            break;
        case GpuGraphicsWorkloadKind::DrawSubmission:
            test_id = "gpu.graphics.draw_submission";
            display_name = "CPU Draw Record & Submit";
            precision = "rgba8_unorm";
            workload_mode = "offscreen_draw_submission";
            unit = "KDraws/s";
            work_unit = "draws";
            batch_count = (profile == RunProfile::Quick) ? 1000U : 2000U;
            tris_per_frame = 2ULL * static_cast<std::uint64_t>(batch_count);
            draws_per_frame = static_cast<std::uint64_t>(batch_count);
            work_count = draws_per_frame * static_cast<std::uint64_t>(frames_per_slice);
            vert_words = shaders::kGfxDrawVertSpvWords.data();
            vert_word_count = shaders::kGfxDrawVertSpvWords.size();
            vert_sha = shaders::kGfxDrawVertSpvSha256;
            frag_words = shaders::kGfxDrawFragSpvWords.data();
            frag_word_count = shaders::kGfxDrawFragSpvWords.size();
            frag_sha = shaders::kGfxDrawFragSpvSha256;
            break;
    }

    GraphicsWorkloadMeta meta{};
    meta.width = width;
    meta.height = height;
    meta.sample_count_msaa = 1U;
    meta.color_format = "R8G8B8A8_UNORM";
    meta.depth_format = (kind == GpuGraphicsWorkloadKind::DrawSubmission) ? "NONE" : "D32_SFLOAT";
    meta.triangles_per_frame = tris_per_frame;
    meta.draw_calls_per_frame = draws_per_frame;
    meta.presentation_mode = "offscreen_only";
    meta.vertex_shader_sha256 = std::string(vert_sha);
    meta.fragment_shader_sha256 = std::string(frag_sha);
    assign_optional_fps_basis(
        meta,
        (kind == GpuGraphicsWorkloadKind::DrawSubmission) ? "not_applicable"
                                                          : "offscreen_gpu_execution");

    CpuWorkloadOps op{};
    op.spec = WorkloadSpec{
        test_id,
        display_name,
        "1.0",
        format_gfx_digest(vert_sha, frag_sha, width, height,
                          profile == RunProfile::Quick ? "q1" : "s1"),
        precision,
        "vulkan_ouncevk",
        workload_mode,
        unit,
        work_unit,
        1U,
        warmups,
        samples,
        required_bytes,
        work_count,
        "",
        "gpu",
        std::nullopt,
        res_str,
        meta,
    };

    op.prepare = [backend,
                  spec = op.spec,
                  kind,
                  width,
                  height,
                  vert_words,
                  vert_word_count,
                  vert_sha,
                  frag_words,
                  frag_word_count,
                  frag_sha,
                  frames_per_slice,
                  batch_count,
                  required_bytes,
                  work_count](std::string&) {
        auto st = std::make_unique<GfxPreparedState>();
        st->backend = backend;
        st->work_count = work_count;
        st->params = GpuGraphicsParams{
            kind,
            spec.test_id,
            width,
            height,
            vert_words,
            vert_word_count,
            frag_words,
            frag_word_count,
            std::string(vert_sha),
            std::string(frag_sha),
            frames_per_slice,
            batch_count,
            required_bytes,
            500'000'000ULL,
        };
        const auto& caps = backend->capabilities();
        if (!caps.available) {
            st->unavailable = true;
            st->unsupported_error = caps.fatal_error.has_value()
                                        ? to_structured_error(*caps.fatal_error, spec.test_id)
                                        : StructuredError{
                                              "vulkan",
                                              format_vk_result(caps.init_result != 0 ? caps.init_result : -3),
                                              "Vulkan context unavailable (no CPU fallback)",
                                              spec.test_id,
                                          };
            return st;
        }
        return st;
    };

    op.run_slice = [](PreparedWorkload& base,
                      const std::vector<std::int32_t>&,
                      const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                      const std::atomic<bool>& cancel_flag) {
        return run_gpu_graphics_slice(base, cancel_flag);
    };

    op.validate = [](const PreparedWorkload& base, const SliceExecution&) -> ValidationReport {
        const auto& st = static_cast<const GfxPreparedState&>(base);
        return validate_graphics_output(st);
    };

    return op;
}

std::string format_fp_value(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    return std::string(buf);
}

SliceExecution run_gpu_dispatch_slice(PreparedWorkload& base,
                                      const std::atomic<bool>& cancel_flag) {
    auto& state = static_cast<GpuPreparedState&>(base);
    if (state.unavailable) {
        return SliceExecution{
            false,
            0ULL,
            "",
            state.unsupported_error ? state.unsupported_error->reason : "Vulkan unavailable",
            std::nullopt,
            state.backend ? state.backend->capabilities().recommended_timing_method : "wall_clock_fence",
            state.unsupported_error,
            false,
            true,
        };
    }

    if (state.backend->is_device_lost()) {
        return SliceExecution{
            false,
            0ULL,
            "",
            "Stopped after VK_ERROR_DEVICE_LOST",
            std::nullopt,
            state.backend->capabilities().recommended_timing_method,
            StructuredError{
                "vulkan",
                format_vk_result(-4),
                "Vulkan device lost",
                state.dispatch.test_id,
            },
            true,
            false,
        };
    }

    state.last_output_bytes.clear();
    const GpuDispatchResult dres = state.backend->dispatch_compute(
        state.dispatch, state.input_bytes, state.last_output_bytes, cancel_flag);

    if (!dres.ok) {
        const bool is_oom = dres.insufficient_memory || is_vulkan_oom_result(dres.vk_result);
        StructuredError err = dres.error.has_value()
                                  ? to_structured_error(*dres.error, state.dispatch.test_id)
                                  : StructuredError{
                                        "vulkan",
                                        format_vk_result(dres.vk_result),
                                        is_oom ? "Insufficient GPU memory for compute workload"
                                               : (dres.timed_out ? "Vulkan fence wait timed out"
                                                                 : "Vulkan dispatch failed"),
                                        state.dispatch.test_id,
                                    };
        if (is_oom) {
            std::uint64_t avail_bytes = 0ULL;
            std::optional<std::uint64_t> avail_opt = dres.available_bytes;
            if (!avail_opt.has_value() && state.backend &&
                !check_vulkan_device_memory_budget(
                    state.backend->capabilities(),
                    dres.required_bytes > 0ULL ? dres.required_bytes : state.dispatch.required_bytes,
                    avail_bytes)) {
                avail_opt = avail_bytes;
            }
            return SliceExecution{
                false,
                0ULL,
                "",
                err.reason,
                std::nullopt,
                dres.timing_method,
                err,
                false,
                false,
                true,
                dres.required_bytes > 0ULL ? dres.required_bytes : state.dispatch.required_bytes,
                avail_opt,
            };
        }
        return SliceExecution{
            false,
            0ULL,
            "",
            err.reason,
            std::nullopt,
            dres.timing_method,
            err,
            dres.device_lost,
            dres.unsupported,
        };
    }

    return SliceExecution{
        true,
        state.work_count,
        "gpu_dispatch_ok",
        "",
        dres.duration_ns,
        dres.timing_method,
        std::nullopt,
        false,
        false,
    };
}

CpuWorkloadOps make_fp32_workload(RunProfile profile, std::shared_ptr<IGpuComputeBackend> backend) {
    const std::uint32_t elements = (profile == RunProfile::Quick) ? 131072U : 524288U;
    const std::uint32_t iterations = (profile == RunProfile::Quick) ? 128U : 512U;
    constexpr float kScale = 0.9990234375f;  // 1023/1024 exact binary
    constexpr float kBias = 0.0009765625f;   // 1/1024 exact binary
    // 2 fma(vec4) per iteration = 8 FMAs = 16 FLOPs per element per iteration.
    const std::uint64_t work_flops =
        static_cast<std::uint64_t>(elements) * static_cast<std::uint64_t>(iterations) * 16ULL;

    CpuWorkloadOps op{};
    op.spec = WorkloadSpec{
        "gpu.compute.fp32.fma",
        "GPU Compute FP32 FMA",
        "1.0",
        format_digest_with_spv(shaders::kFmaFp32SpvSha256, profile == RunProfile::Quick ? "q1" : "s1"),
        "fp32",
        "vulkan_ouncevk",
        "offscreen_compute",
        "GFLOP/s",
        "flops",
        1U,
        profile == RunProfile::Quick ? 1U : 2U,
        profile == RunProfile::Quick ? 3U : 5U,
        static_cast<std::uint64_t>(elements) * sizeof(float) * 3ULL,
        work_flops,
        "",
        "gpu",
    };

    op.prepare = [backend, spec = op.spec, elements, iterations, work_flops](std::string&) {
        auto st = std::make_unique<GpuPreparedState>();
        st->backend = backend;
        st->work_count = work_flops;
        st->dispatch = GpuDispatchParams{
            GpuKernelKind::Fp32Fma,
            spec.test_id,
            shaders::kFmaFp32SpvWords.data(),
            shaders::kFmaFp32SpvWords.size(),
            std::string(shaders::kFmaFp32SpvSha256),
            64U,
            elements,
            iterations,
            kScale,
            kBias,
            1U,
            500'000'000ULL,
            spec.required_bytes,
        };
        const auto& caps = backend->capabilities();
        if (!caps.available) {
            st->unavailable = true;
            st->unsupported_error = caps.fatal_error.has_value()
                                        ? to_structured_error(*caps.fatal_error, spec.test_id)
                                        : StructuredError{
                                              "vulkan",
                                              format_vk_result(caps.init_result != 0 ? caps.init_result : -3),
                                              "Vulkan context unavailable (no CPU fallback)",
                                              spec.test_id,
                                          };
            return st;
        }
        st->input_bytes.resize(static_cast<std::size_t>(elements) * sizeof(float));
        auto* in_f = reinterpret_cast<float*>(st->input_bytes.data());
        for (std::uint32_t i = 0U; i < elements; ++i) {
            in_f[i] = static_cast<float>(i % 64U) * 0.03125f;
        }
        return st;
    };

    op.run_slice = [](PreparedWorkload& base,
                      const std::vector<std::int32_t>&,
                      const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                      const std::atomic<bool>& cancel_flag) {
        return run_gpu_dispatch_slice(base, cancel_flag);
    };

    op.validate = [elements, iterations](const PreparedWorkload& base,
                                         const SliceExecution&) -> ValidationReport {
        const auto& st = static_cast<const GpuPreparedState&>(base);
        const std::size_t expected_bytes = static_cast<std::size_t>(elements) * sizeof(float);
        if (st.last_output_bytes.size() != expected_bytes) {
            return ValidationReport{true, false, "len=" + std::to_string(expected_bytes),
                                    "len=" + std::to_string(st.last_output_bytes.size()),
                                    "Output buffer length mismatch"};
        }
        const auto* in_f = reinterpret_cast<const float*>(st.input_bytes.data());
        const auto* out_f = reinterpret_cast<const float*>(st.last_output_bytes.data());

        // Precompute exact reference outputs for the 64 distinct deterministic inputs, then verify 100% of elements.
        std::array<float, 64U> ref_in{};
        std::array<float, 64U> ref_out{};
        for (std::uint32_t k = 0U; k < 64U; ++k) {
            ref_in[k] = static_cast<float>(k) * 0.03125f;
            ref_out[k] = reference_fma_fp32_element(ref_in[k], iterations, kScale, kBias);
        }

        double max_abs_err = 0.0;
        std::size_t worst_idx = 0U;
        std::size_t nonfinite_idx = static_cast<std::size_t>(-1);
        if (gpu_validation::count_pattern_mismatches(in_f, ref_in.data(), elements, 64U) == 0U) {
            max_abs_err = gpu_validation::scan_max_abs_error_fp32(
                out_f, ref_out.data(), elements, 64U, worst_idx, nonfinite_idx);
        } else {
            for (std::uint32_t i = 0U; i < elements; ++i) {
                const float out_v = out_f[i];
                if (!std::isfinite(out_v)) {
                    nonfinite_idx = i;
                    break;
                }
                const std::uint32_t slot = i % 64U;
                const float exp_v = (in_f[i] == ref_in[slot])
                                        ? ref_out[slot]
                                        : reference_fma_fp32_element(in_f[i], iterations, kScale, kBias);
                const double err = std::abs(static_cast<double>(out_v) - static_cast<double>(exp_v));
                if (err > max_abs_err) {
                    max_abs_err = err;
                    worst_idx = i;
                }
            }
        }
        if (nonfinite_idx != static_cast<std::size_t>(-1)) {
            return ValidationReport{true, false, "finite", "non-finite",
                                    "Non-finite FP32 output at index " + std::to_string(nonfinite_idx)};
        }
        const bool ok = max_abs_err <= 1e-3;
        return ValidationReport{
            true,
            ok,
            format_fp_value(reference_fma_fp32_element(in_f[worst_idx], iterations, kScale, kBias)),
            format_fp_value(out_f[worst_idx]),
            ok ? ("FP32 FMA verified 100% (max_err=" + format_fp_value(max_abs_err) + ")")
               : ("FP32 FMA mismatch at idx=" + std::to_string(worst_idx) +
                  " err=" + format_fp_value(max_abs_err)),
        };
    };

    return op;
}

CpuWorkloadOps make_fp16_workload(RunProfile profile, std::shared_ptr<IGpuComputeBackend> backend) {
    const std::uint32_t elements = (profile == RunProfile::Quick) ? 262144U : 1048576U;
    const std::uint32_t iterations = (profile == RunProfile::Quick) ? 128U : 512U;
    constexpr float kScale = 0.9375f;
    constexpr float kBias = 0.0625f;
    const std::uint64_t work_flops =
        static_cast<std::uint64_t>(elements) * static_cast<std::uint64_t>(iterations) * 16ULL;

    CpuWorkloadOps op{};
    op.spec = WorkloadSpec{
        "gpu.compute.fp16.fma",
        "GPU Compute FP16 FMA",
        "1.0",
        format_digest_with_spv(shaders::kFmaFp16SpvSha256, profile == RunProfile::Quick ? "q1" : "s1"),
        "fp16",
        "vulkan_ouncevk",
        "offscreen_compute",
        "GFLOP/s",
        "flops",
        1U,
        profile == RunProfile::Quick ? 1U : 2U,
        profile == RunProfile::Quick ? 3U : 5U,
        static_cast<std::uint64_t>(elements) * sizeof(std::uint16_t) * 3ULL,
        work_flops,
        "",
        "gpu",
    };

    op.prepare = [backend, spec = op.spec, elements, iterations, work_flops](std::string&) {
        auto st = std::make_unique<GpuPreparedState>();
        st->backend = backend;
        st->work_count = work_flops;
        st->dispatch = GpuDispatchParams{
            GpuKernelKind::Fp16Fma,
            spec.test_id,
            shaders::kFmaFp16SpvWords.data(),
            shaders::kFmaFp16SpvWords.size(),
            std::string(shaders::kFmaFp16SpvSha256),
            64U,
            elements,
            iterations,
            kScale,
            kBias,
            1U,
            500'000'000ULL,
            spec.required_bytes,
        };
        const auto& caps = backend->capabilities();
        if (!caps.available) {
            st->unavailable = true;
            st->unsupported_error = caps.fatal_error.has_value()
                                        ? to_structured_error(*caps.fatal_error, spec.test_id)
                                        : StructuredError{
                                              "vulkan",
                                              format_vk_result(caps.init_result != 0 ? caps.init_result : -3),
                                              "Vulkan context unavailable (no CPU fallback)",
                                              spec.test_id,
                                          };
            return st;
        }
        if (!(caps.features.shader_float16 && caps.features.storage_buffer_16bit_access)) {
            st->unavailable = true;
            st->unsupported_error = StructuredError{
                "vulkan",
                format_vk_result(-8),
                "FP16 compute gated: requires shaderFloat16 and storageBuffer16BitAccess",
                spec.test_id,
            };
            return st;
        }
        st->input_bytes.resize(static_cast<std::size_t>(elements) * sizeof(std::uint16_t));
        auto* in_h = reinterpret_cast<std::uint16_t*>(st->input_bytes.data());
        for (std::uint32_t i = 0U; i < elements; ++i) {
            in_h[i] = float32_to_fp16_bits(static_cast<float>(i % 32U) * 0.0625f);
        }
        return st;
    };

    op.run_slice = [](PreparedWorkload& base,
                      const std::vector<std::int32_t>&,
                      const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                      const std::atomic<bool>& cancel_flag) {
        return run_gpu_dispatch_slice(base, cancel_flag);
    };

    op.validate = [elements, iterations](const PreparedWorkload& base,
                                         const SliceExecution&) -> ValidationReport {
        const auto& st = static_cast<const GpuPreparedState&>(base);
        const std::size_t expected_bytes = static_cast<std::size_t>(elements) * sizeof(std::uint16_t);
        if (st.last_output_bytes.size() != expected_bytes) {
            return ValidationReport{true, false, "len=" + std::to_string(expected_bytes),
                                    "len=" + std::to_string(st.last_output_bytes.size()),
                                    "FP16 output buffer length mismatch"};
        }
        const auto* in_h = reinterpret_cast<const std::uint16_t*>(st.input_bytes.data());
        const auto* out_h = reinterpret_cast<const std::uint16_t*>(st.last_output_bytes.data());

        // Precompute exact reference outputs for the 32 distinct deterministic inputs, then verify 100% of elements.
        std::array<std::uint16_t, 32U> ref_in{};
        std::array<float, 32U> ref_out{};
        for (std::uint32_t k = 0U; k < 32U; ++k) {
            ref_in[k] = float32_to_fp16_bits(static_cast<float>(k) * 0.0625f);
            ref_out[k] = reference_fma_fp16_element(
                fp16_bits_to_float32(ref_in[k]), iterations, kScale, kBias);
        }

        double max_abs_err = 0.0;
        std::size_t worst_idx = 0U;
        std::size_t nonfinite_idx = static_cast<std::size_t>(-1);
        if (gpu_validation::count_pattern_mismatches(in_h, ref_in.data(), elements, 32U) == 0U) {
            max_abs_err = gpu_validation::scan_max_abs_error_fp16(
                out_h, ref_out.data(), elements, 32U, worst_idx, nonfinite_idx);
        } else {
            for (std::uint32_t i = 0U; i < elements; ++i) {
                const float out_v = gpu_validation::fp16_lookup(out_h[i]);
                if (!std::isfinite(out_v)) {
                    nonfinite_idx = i;
                    break;
                }
                const std::uint32_t slot = i % 32U;
                const float exp_v = (in_h[i] == ref_in[slot])
                                        ? ref_out[slot]
                                        : reference_fma_fp16_element(
                                              gpu_validation::fp16_lookup(in_h[i]), iterations, kScale, kBias);
                const double err = std::abs(static_cast<double>(out_v) - static_cast<double>(exp_v));
                if (err > max_abs_err) {
                    max_abs_err = err;
                    worst_idx = i;
                }
            }
        }
        if (nonfinite_idx != static_cast<std::size_t>(-1)) {
            return ValidationReport{true, false, "finite", "non-finite",
                                    "Non-finite FP16 output at index " + std::to_string(nonfinite_idx)};
        }
        const bool ok = max_abs_err <= 0.005;
        return ValidationReport{
            true,
            ok,
            format_fp_value(reference_fma_fp16_element(
                fp16_bits_to_float32(in_h[worst_idx]), iterations, kScale, kBias)),
            format_fp_value(fp16_bits_to_float32(out_h[worst_idx])),
            ok ? ("FP16 FMA verified 100% (max_err=" + format_fp_value(max_abs_err) + ")")
               : ("FP16 FMA mismatch at idx=" + std::to_string(worst_idx) +
                  " err=" + format_fp_value(max_abs_err)),
        };
    };

    return op;
}

CpuWorkloadOps make_buffer_bandwidth_workload(RunProfile profile,
                                              std::shared_ptr<IGpuComputeBackend> backend) {
    // 16 MiB (Quick) or 32 MiB (Standard) per buffer; 2 device-local + 1 staging = 48 MiB / 96 MiB required.
    const std::uint32_t vec4_count = (profile == RunProfile::Quick) ? 1048576U : 2097152U;
    const std::uint32_t passes = (profile == RunProfile::Quick) ? 4U : 8U;
    constexpr float kBias = 0.25f;
    const std::uint64_t buffer_bytes = static_cast<std::uint64_t>(vec4_count) * 16ULL;
    // Each pass reads buffer_bytes and writes buffer_bytes across device-local memory.
    const std::uint64_t work_bytes = buffer_bytes * 2ULL * static_cast<std::uint64_t>(passes);

    CpuWorkloadOps op{};
    op.spec = WorkloadSpec{
        "gpu.bandwidth.buffer",
        "GPU Buffer Bandwidth",
        "1.0",
        format_digest_with_spv(shaders::kBufferBwSpvSha256, profile == RunProfile::Quick ? "q1" : "s1"),
        "fp32_vec4",
        "vulkan_ouncevk",
        "offscreen_compute",
        "MiB/s",
        "bytes",
        1U,
        profile == RunProfile::Quick ? 1U : 2U,
        profile == RunProfile::Quick ? 3U : 5U,
        buffer_bytes * 3ULL,
        work_bytes,
        "",
        "gpu",
    };

    op.prepare = [backend, spec = op.spec, vec4_count, passes, buffer_bytes, work_bytes](std::string&) {
        auto st = std::make_unique<GpuPreparedState>();
        st->backend = backend;
        st->work_count = work_bytes;
        st->dispatch = GpuDispatchParams{
            GpuKernelKind::BufferBandwidth,
            spec.test_id,
            shaders::kBufferBwSpvWords.data(),
            shaders::kBufferBwSpvWords.size(),
            std::string(shaders::kBufferBwSpvSha256),
            64U,
            vec4_count,
            0U,
            0.0f,
            kBias,
            passes,
            500'000'000ULL,
            spec.required_bytes,
        };
        const auto& caps = backend->capabilities();
        if (!caps.available) {
            st->unavailable = true;
            st->unsupported_error = caps.fatal_error.has_value()
                                        ? to_structured_error(*caps.fatal_error, spec.test_id)
                                        : StructuredError{
                                              "vulkan",
                                              format_vk_result(caps.init_result != 0 ? caps.init_result : -3),
                                              "Vulkan context unavailable (no CPU fallback)",
                                              spec.test_id,
                                          };
            return st;
        }
        st->input_bytes.resize(static_cast<std::size_t>(buffer_bytes));
        auto* in_f = reinterpret_cast<float*>(st->input_bytes.data());
        const std::size_t float_count = static_cast<std::size_t>(vec4_count) * 4U;
        for (std::size_t i = 0U; i < float_count; ++i) {
            in_f[i] = static_cast<float>(i & 255U) * 0.125f;
        }
        return st;
    };

    op.run_slice = [](PreparedWorkload& base,
                      const std::vector<std::int32_t>&,
                      const std::function<void(std::int32_t, std::uint32_t&, std::uint32_t&, bool&, StructuredError&)>&,
                      const std::atomic<bool>& cancel_flag) {
        return run_gpu_dispatch_slice(base, cancel_flag);
    };

    op.validate = [vec4_count, passes, buffer_bytes](const PreparedWorkload& base,
                                                      const SliceExecution&) -> ValidationReport {
        const auto& st = static_cast<const GpuPreparedState&>(base);
        if (st.last_output_bytes.size() != static_cast<std::size_t>(buffer_bytes)) {
            return ValidationReport{true, false, "len=" + std::to_string(buffer_bytes),
                                    "len=" + std::to_string(st.last_output_bytes.size()),
                                    "Buffer bandwidth output size mismatch"};
        }
        const auto* in_f = reinterpret_cast<const float*>(st.input_bytes.data());
        const auto* out_f = reinterpret_cast<const float*>(st.last_output_bytes.data());
        const std::size_t float_count = static_cast<std::size_t>(vec4_count) * 4U;
        const float expected_delta = kBias * static_cast<float>(passes);
        std::size_t worst_idx = 0U;
        std::size_t nonfinite_idx = static_cast<std::size_t>(-1);
        const double max_err = gpu_validation::scan_max_abs_error_affine(
            in_f, out_f, float_count, expected_delta, worst_idx, nonfinite_idx);
        if (nonfinite_idx != static_cast<std::size_t>(-1)) {
            return ValidationReport{true, false, "finite", "non-finite",
                                    "Non-finite bandwidth buffer element"};
        }
        const bool ok = max_err <= 1e-4;
        return ValidationReport{
            true,
            ok,
            format_fp_value(in_f[worst_idx] + expected_delta),
            format_fp_value(out_f[worst_idx]),
            ok ? ("Buffer bandwidth verified (" + std::to_string(passes) + " passes)")
               : ("Buffer mismatch at float idx=" + std::to_string(worst_idx)),
        };
    };

    return op;
}

}  // namespace

std::vector<CpuWorkloadOps> build_p0_gpu_suite(RunProfile profile,
                                               std::shared_ptr<gpu::IGpuComputeBackend> backend) {
    if (!backend) {
        backend = create_default_gpu_backend(probe_default_vulkan_capabilities());
    }
    std::vector<CpuWorkloadOps> suite;
    suite.reserve(3U);
    suite.push_back(make_fp32_workload(profile, backend));
    suite.push_back(make_fp16_workload(profile, backend));
    suite.push_back(make_buffer_bandwidth_workload(profile, backend));
    return suite;
}

std::vector<CpuWorkloadOps> build_p0_gpu_graphics_suite(
    RunProfile profile,
    std::shared_ptr<gpu::IGpuGraphicsBackend> backend) {
    if (!backend) {
        backend = create_default_gpu_backend(probe_default_vulkan_capabilities());
    }
    std::vector<CpuWorkloadOps> suite;
    suite.reserve(5U);
    suite.push_back(make_graphics_workload(
        GpuGraphicsWorkloadKind::GeometryThroughput, profile, backend));
    suite.push_back(make_graphics_workload(
        GpuGraphicsWorkloadKind::FillRate, profile, backend));
    suite.push_back(make_graphics_workload(
        GpuGraphicsWorkloadKind::TextureSampling, profile, backend));
    suite.push_back(make_graphics_workload(
        GpuGraphicsWorkloadKind::TechnicalPbr, profile, backend));
    suite.push_back(make_graphics_workload(
        GpuGraphicsWorkloadKind::DrawSubmission, profile, backend));
    return suite;
}

std::vector<CpuWorkloadOps> build_p0_gpu_full_suite(
    RunProfile profile,
    std::shared_ptr<gpu::IGpuComputeBackend> compute_backend,
    std::shared_ptr<gpu::IGpuGraphicsBackend> graphics_backend) {
    if (!compute_backend || !graphics_backend) {
        auto shared = create_default_gpu_backend(probe_default_vulkan_capabilities());
        if (!compute_backend) {
            compute_backend = shared;
        }
        if (!graphics_backend) {
            graphics_backend = shared;
        }
    }
    auto compute = build_p0_gpu_suite(profile, std::move(compute_backend));
    auto graphics = build_p0_gpu_graphics_suite(profile, std::move(graphics_backend));
    compute.insert(compute.end(),
                   std::make_move_iterator(graphics.begin()),
                   std::make_move_iterator(graphics.end()));
    return compute;
}

std::vector<std::uint8_t> build_reference_calibration_texture_256() {
    constexpr std::uint32_t kSize = 256U;
    std::vector<std::uint8_t> tex(kSize * kSize * 4U);
    for (std::uint32_t y = 0U; y < kSize; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(kSize);
        for (std::uint32_t x = 0U; x < kSize; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(kSize);
            const std::uint32_t tile = ((x / 16U) + (y / 16U)) & 1U;
            const float b = (tile == 0U) ? 0.72f : 0.34f;
            const std::size_t off = (static_cast<std::size_t>(y) * kSize + x) * 4U;
            tex[off + 0U] = float_to_unorm8(0.20f + 0.65f * u);
            tex[off + 1U] = float_to_unorm8(0.20f + 0.65f * v);
            tex[off + 2U] = float_to_unorm8(b);
            tex[off + 3U] = 255U;
        }
    }
    return tex;
}

namespace {

std::array<float, 3> sample_tex_bilinear(const std::vector<std::uint8_t>& tex, float u, float v) {
    u = u - std::floor(u);
    v = v - std::floor(v);
    const float fx = u * 256.0f - 0.5f;
    const float fy = v * 256.0f - 0.5f;
    const std::int32_t x0 = static_cast<std::int32_t>(std::floor(fx));
    const std::int32_t y0 = static_cast<std::int32_t>(std::floor(fy));
    const float ax = fx - static_cast<float>(x0);
    const float ay = fy - static_cast<float>(y0);
    const std::uint32_t ix0 = static_cast<std::uint32_t>(x0 & 255);
    const std::uint32_t iy0 = static_cast<std::uint32_t>(y0 & 255);
    const std::uint32_t ix1 = (ix0 + 1U) & 255U;
    const std::uint32_t iy1 = (iy0 + 1U) & 255U;

    auto fetch = [&](std::uint32_t x, std::uint32_t y, int c) -> float {
        return static_cast<float>(tex[(static_cast<std::size_t>(y) * 256U + x) * 4U + c]) / 255.0f;
    };
    std::array<float, 3> out{};
    for (int c = 0; c < 3; ++c) {
        const float top = fetch(ix0, iy0, c) * (1.0f - ax) + fetch(ix1, iy0, c) * ax;
        const float bot = fetch(ix0, iy1, c) * (1.0f - ax) + fetch(ix1, iy1, c) * ax;
        out[static_cast<std::size_t>(c)] = top * (1.0f - ay) + bot * ay;
    }
    return out;
}

std::array<float, 3> eval_pbr_light(const std::array<float, 3>& N,
                                    const std::array<float, 3>& V,
                                    const std::array<float, 3>& L,
                                    const std::array<float, 3>& lcol,
                                    const std::array<float, 3>& albedo,
                                    float metallic,
                                    float roughness) {
    constexpr float kPi = 3.14159265f;
    auto dot3 = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    std::array<float, 3> H{V[0] + L[0], V[1] + L[1], V[2] + L[2]};
    const float h_len = std::sqrt(dot3(H, H));
    if (h_len > 0.0f) {
        H[0] /= h_len;
        H[1] /= h_len;
        H[2] /= h_len;
    }
    const float ndotl = std::max(dot3(N, L), 0.0f);
    const float ndotv = std::max(dot3(N, V), 0.001f);
    const float ndoth = std::max(dot3(N, H), 0.0f);
    const float hdotv = std::max(dot3(H, V), 0.0f);

    const float a = roughness * roughness;
    const float a2 = a * a;
    const float d_den = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
    const float ndf = a2 / std::max(kPi * d_den * d_den, 0.0001f);

    const float r1 = roughness + 1.0f;
    const float k = (r1 * r1) / 8.0f;
    const float g = (ndotv / std::max(ndotv * (1.0f - k) + k, 0.0001f)) *
                    (ndotl / std::max(ndotl * (1.0f - k) + k, 0.0001f));
    const float f_pow = std::pow(std::clamp(1.0f - hdotv, 0.0f, 1.0f), 5.0f);

    std::array<float, 3> out{};
    for (int c = 0; c < 3; ++c) {
        const float f0 = 0.04f * (1.0f - metallic) + albedo[c] * metallic;
        const float f = f0 + (1.0f - f0) * f_pow;
        const float spec = (ndf * g * f) / std::max(4.0f * ndotv * ndotl, 0.001f);
        const float kd = (1.0f - f) * (1.0f - metallic);
        out[static_cast<std::size_t>(c)] = (kd * albedo[c] / kPi + spec) * lcol[c] * ndotl;
    }
    return out;
}

}  // namespace

void reference_graphics_pixel(GpuGraphicsWorkloadKind kind,
                              std::uint32_t width,
                              std::uint32_t height,
                              std::uint32_t batch_count,
                              std::uint32_t px,
                              std::uint32_t py,
                              std::uint8_t out_rgba[4]) {
    if (width == 0U || height == 0U) {
        set_clear_pixel(out_rgba);
        return;
    }
    const float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(width);
    const float v = (static_cast<float>(py) + 0.5f) / static_cast<float>(height);
    const float ndc_x = u * 2.0f - 1.0f;
    const float ndc_y = v * 2.0f - 1.0f;

    switch (kind) {
        case GpuGraphicsWorkloadKind::GeometryThroughput: {
            if (std::abs(ndc_x) > 0.85f || std::abs(ndc_y) > 0.85f) {
                set_clear_pixel(out_rgba);
                return;
            }
            const float in_px = ndc_x / 0.85f;
            const std::uint32_t inst_count = std::max(batch_count, 1U);
            const float denom = static_cast<float>(std::max(inst_count, 2U) - 1U);
            float best_z = 2.0f;
            float best_layer_t = 0.0f;
            for (std::uint32_t inst = 0U; inst < inst_count; ++inst) {
                const float layer_t = static_cast<float>(inst) / denom;
                // Wave amplitude is 0.04; once 0.15 + 0.70*layer_t - 0.04 > best_z, no later instance can win.
                if (0.15f + 0.70f * layer_t - 0.04f > best_z) {
                    break;
                }
                const float wave =
                    0.04f * std::sin(in_px * 6.2831853f + static_cast<float>(inst) * 0.37f);
                const float z = std::clamp(0.15f + 0.70f * layer_t + wave, 0.05f, 0.95f);
                if (z < best_z) {
                    best_z = z;
                    best_layer_t = layer_t;
                }
            }
            const float gu = (ndc_x + 0.85f) / 1.70f;
            const float gv = (ndc_y + 0.85f) / 1.70f;
            out_rgba[0] = float_to_unorm8(0.20f + 0.60f * gu);
            out_rgba[1] = float_to_unorm8(0.20f + 0.60f * gv);
            out_rgba[2] = float_to_unorm8(0.25f + 0.55f * (1.0f - best_layer_t));
            out_rgba[3] = 255U;
            return;
        }
        case GpuGraphicsWorkloadKind::FillRate: {
            const float gx = (u * 8.0f) - std::floor(u * 8.0f);
            const float gy = (v * 4.0f) - std::floor(v * 4.0f);
            out_rgba[0] = float_to_unorm8(0.15f + 0.65f * u + 0.10f);
            out_rgba[1] = float_to_unorm8(0.15f + 0.65f * v + 0.10f * gx);
            out_rgba[2] = float_to_unorm8(0.20f + 0.55f + 0.10f * gy);
            out_rgba[3] = 255U;
            return;
        }
        case GpuGraphicsWorkloadKind::TextureSampling: {
            static const std::vector<std::uint8_t> kTex = build_reference_calibration_texture_256();
            constexpr float kStepUv = 1.0f / 256.0f;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 8; ++i) {
                const float off = static_cast<float>(i) * kStepUv * 0.5f;
                const auto s = sample_tex_bilinear(kTex, u + off, v + off * 0.5f);
                acc[0] += s[0];
                acc[1] += s[1];
                acc[2] += s[2];
            }
            out_rgba[0] = float_to_unorm8(acc[0] * 0.125f);
            out_rgba[1] = float_to_unorm8(acc[1] * 0.125f);
            out_rgba[2] = float_to_unorm8(acc[2] * 0.125f);
            out_rgba[3] = 255U;
            return;
        }
        case GpuGraphicsWorkloadKind::TechnicalPbr: {
            const std::uint32_t cols = (batch_count <= 4U) ? 2U : 4U;
            const std::uint32_t rows = 2U;
            const float cell_w = 1.64f / static_cast<float>(cols);
            const float cell_h = 1.64f / static_cast<float>(rows);
            const float radius = std::min(cell_w, cell_h) * 0.38f;
            for (std::uint32_t r = 0U; r < rows; ++r) {
                for (std::uint32_t c = 0U; c < cols; ++c) {
                    const float cx = -0.82f + (static_cast<float>(c) + 0.5f) * cell_w;
                    const float cy = -0.82f + (static_cast<float>(r) + 0.5f) * cell_h;
                    const float dx = (ndc_x - cx) / radius;
                    const float dy = (ndc_y - cy) / radius;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 <= 1.0f) {
                        const float nz = std::sqrt(std::max(0.0f, 1.0f - d2));
                        const std::array<float, 3> N{dx, dy, nz};
                        const std::array<float, 3> V{0.0f, 0.0f, 1.0f};
                        const std::array<float, 3> L0{0.57735f, 0.57735f, 0.57735f};
                        const std::array<float, 3> L1{-0.60f, 0.30f, 0.74162f};
                        const std::array<float, 3> albedo{0.42f, 0.72f, 0.58f};
                        const float metallic =
                            static_cast<float>(c) / static_cast<float>(std::max(cols - 1U, 1U));
                        const float roughness = std::clamp(
                            0.18f + 0.65f * (static_cast<float>(r) /
                                             static_cast<float>(std::max(rows - 1U, 1U))),
                            0.15f,
                            0.90f);
                        const auto e0 =
                            eval_pbr_light(N, V, L0, {2.4f, 2.35f, 2.25f}, albedo, metallic, roughness);
                        const auto e1 =
                            eval_pbr_light(N, V, L1, {0.95f, 1.10f, 1.35f}, albedo, metallic, roughness);
                        for (int ch = 0; ch < 3; ++ch) {
                            const float lo = 0.04f * albedo[ch] + e0[ch] + e1[ch];
                            out_rgba[ch] = float_to_unorm8(lo / (lo + 1.0f));
                        }
                        out_rgba[3] = 255U;
                        return;
                    }
                }
            }
            set_clear_pixel(out_rgba);
            return;
        }
        case GpuGraphicsWorkloadKind::DrawSubmission: {
            if (std::abs(ndc_x) > 0.90f || std::abs(ndc_y) > 0.90f) {
                set_clear_pixel(out_rgba);
                return;
            }
            const std::uint32_t cols = (batch_count <= 1000U) ? 40U : 50U;
            const std::uint32_t rows = (batch_count <= 1000U) ? 25U : 40U;
            const float cell_w = 1.80f / static_cast<float>(cols);
            const float cell_h = 1.80f / static_cast<float>(rows);
            const float fx = (ndc_x + 0.90f) / cell_w;
            const float fy = (ndc_y + 0.90f) / cell_h;
            const auto col = std::min<std::uint32_t>(cols - 1U, static_cast<std::uint32_t>(fx));
            const auto row = std::min<std::uint32_t>(rows - 1U, static_cast<std::uint32_t>(fy));
            if ((fx - static_cast<float>(col)) > 0.92f || (fy - static_cast<float>(row)) > 0.92f) {
                set_clear_pixel(out_rgba);
                return;
            }
            const std::uint32_t cell = row * cols + col;
            const float t = static_cast<float>(cell + 1U) /
                            static_cast<float>(std::max(batch_count, 1U));
            out_rgba[0] = float_to_unorm8(
                0.20f + 0.65f * (static_cast<float>(col) / static_cast<float>(std::max(cols - 1U, 1U))));
            out_rgba[1] = float_to_unorm8(
                0.20f + 0.65f * (static_cast<float>(row) / static_cast<float>(std::max(rows - 1U, 1U))));
            out_rgba[2] = float_to_unorm8(0.25f + 0.55f * t);
            out_rgba[3] = 255U;
            return;
        }
    }
    set_clear_pixel(out_rgba);
}

void render_reference_graphics_frame(GpuGraphicsWorkloadKind kind,
                                     std::uint32_t width,
                                     std::uint32_t height,
                                     std::uint32_t batch_count,
                                     std::vector<std::uint8_t>& out_rgba) {
    out_rgba.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U);
    if (width == 0U || height == 0U) {
        return;
    }
    if (kind == GpuGraphicsWorkloadKind::GeometryThroughput) {
        // Depth/winning layer only depends on px; cache per-x blue channel for fast host test rendering.
        std::vector<std::uint8_t> row_b(width, 20U);
        std::vector<std::uint8_t> row_r(width, 16U);
        std::vector<bool> inside_x(width, false);
        for (std::uint32_t x = 0U; x < width; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
            const float ndc_x = u * 2.0f - 1.0f;
            if (std::abs(ndc_x) <= 0.85f) {
                inside_x[x] = true;
                std::uint8_t px_rgba[4]{};
                reference_graphics_pixel(kind, width, height, batch_count, x, height / 2U, px_rgba);
                row_r[x] = px_rgba[0];
                row_b[x] = px_rgba[2];
            }
        }
        for (std::uint32_t y = 0U; y < height; ++y) {
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
            const float ndc_y = v * 2.0f - 1.0f;
            const bool in_y = std::abs(ndc_y) <= 0.85f;
            const std::uint8_t g_val =
                in_y ? float_to_unorm8(0.20f + 0.60f * ((ndc_y + 0.85f) / 1.70f)) : 17U;
            for (std::uint32_t x = 0U; x < width; ++x) {
                const std::size_t off =
                    (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + x) * 4U;
                if (in_y && inside_x[x]) {
                    out_rgba[off + 0U] = row_r[x];
                    out_rgba[off + 1U] = g_val;
                    out_rgba[off + 2U] = row_b[x];
                    out_rgba[off + 3U] = 255U;
                } else {
                    out_rgba[off + 0U] = 16U;
                    out_rgba[off + 1U] = 17U;
                    out_rgba[off + 2U] = 20U;
                    out_rgba[off + 3U] = 255U;
                }
            }
        }
        return;
    }
    for (std::uint32_t y = 0U; y < height; ++y) {
        for (std::uint32_t x = 0U; x < width; ++x) {
            const std::size_t off =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + x) * 4U;
            reference_graphics_pixel(kind, width, height, batch_count, x, y, &out_rgba[off]);
        }
    }
}

std::string comparability_group_key(const WorkloadResult& r) {
    const std::string thread_scope =
        (r.workload_mode == "max_permitted_cores")
            ? "max_permitted_cores"
            : (r.workload_mode + ":" + std::to_string(r.thread_count) + "T");
    std::string key = r.test_id + "|" +
                      r.workload_version + "|" +
                      r.dataset_digest + "|" +
                      r.resolution.value_or("none") + "|" +
                      r.precision + "|" +
                      r.backend + "|" +
                      r.timing_method + "|" +
                      run_profile_id(r.profile) + "|" +
                      thread_scope + "|" +
                      r.metrics.unit + "|" +
                      r.metrics.work_unit;
    if (r.graphics_meta.has_value()) {
        const auto& g = *r.graphics_meta;
        key += "|" + std::to_string(g.width) + "x" + std::to_string(g.height) +
               "|msaa:" + std::to_string(g.sample_count_msaa) +
               "|" + g.color_format +
               "|" + g.depth_format +
               "|" + g.presentation_mode +
               "|" + g.vertex_shader_sha256 +
               "|" + g.fragment_shader_sha256;
        append_optional_fps_basis(key, g);
    }
    if (r.storage_meta.has_value()) {
        const auto& sm = *r.storage_meta;
        key += "|io=" + sm.io_path +
               ":fsync=" + (sm.fsync ? "1" : "0") +
               ":pre=" + (sm.presized ? "1" : "0") +
               ":blk=" + std::to_string(sm.block_size_bytes) +
               ":ds=" + std::to_string(sm.dataset_bytes);
    }
    if (r.stress_meta.has_value()) {
        const auto& stm = *r.stress_meta;
        key += "|preset=" + std::to_string(stm.preset_seconds) +
               ":mon=" + (stm.thermal_sensor_monitored ? "1" : "0");
    }
    return key;
}

bool are_workloads_comparable(const WorkloadResult& a, const WorkloadResult& b) {
    if (!a.comparable || !b.comparable) {
        return false;
    }
    if (a.status != SubtestStatus::Completed || b.status != SubtestStatus::Completed) {
        return false;
    }
    return comparability_group_key(a) == comparability_group_key(b);
}

float reference_fma_fp32_element(float a,
                                 std::uint32_t iterations,
                                 float scale,
                                 float bias) {
    float v[4] = {a, a + 0.125f, a + 0.25f, a + 0.375f};
    const float b1[4] = {bias, bias + 0.0009765625f, bias + 0.001953125f, bias + 0.0029296875f};
    const float b2[4] = {
        bias * 1.5f,
        bias * 1.5f + 0.0009765625f,
        bias * 1.5f + 0.001953125f,
        bias * 1.5f + 0.0029296875f,
    };
    const float neg_scale = -scale;
    for (std::uint32_t i = 0U; i < iterations; ++i) {
        for (int k = 0; k < 4; ++k) {
            v[k] = std::fmaf(v[k], scale, b1[k]);
            v[k] = std::fmaf(v[k], neg_scale, b2[k]);
        }
    }
    return (v[0] + v[1]) + (v[2] + v[3]);
}

std::uint16_t float32_to_fp16_bits(float v) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127;
    std::uint32_t mant = bits & 0x7FFFFFU;

    if (exp == 128) {  // Inf / NaN
        return static_cast<std::uint16_t>(sign | 0x7C00U | (mant != 0U ? 0x0200U : 0U));
    }
    if (exp > 15) {  // Overflow -> Inf
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (exp >= -14) {  // Normal binary16
        const std::uint32_t half_exp = static_cast<std::uint32_t>(exp + 15) << 10U;
        const std::uint32_t round_bit = (mant >> 12U) & 1U;
        const std::uint32_t sticky = (mant & 0xFFFU) != 0U ? 1U : 0U;
        std::uint32_t res = sign | half_exp | (mant >> 13U);
        if (round_bit != 0U && (sticky != 0U || (res & 1U) != 0U)) {
            ++res;
        }
        return static_cast<std::uint16_t>(res);
    }
    if (exp >= -25) {  // Subnormal binary16 and its rounding boundary
        mant |= 0x800000U;
        const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp + 13);
        std::uint32_t sub = mant >> shift;
        const std::uint32_t half = 1U << (shift - 1U);
        const std::uint32_t remainder = mant & ((1U << shift) - 1U);
        if (remainder > half || (remainder == half && (sub & 1U) != 0U)) {
            ++sub;
        }
        return static_cast<std::uint16_t>(sign | sub);
    }
    return static_cast<std::uint16_t>(sign);
}

float fp16_bits_to_float32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    const std::uint32_t exp = (h >> 10U) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t out = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            out = sign;
        } else {
            // Normalize subnormal
            std::uint32_t m = mant;
            std::uint32_t e = 127U - 14U;
            while ((m & 0x0400U) == 0U) {
                m <<= 1U;
                --e;
            }
            m &= 0x03FFU;
            out = sign | (e << 23U) | (m << 13U);
        }
    } else if (exp == 0x1FU) {
        out = sign | 0x7F800000U | (mant << 13U);
    } else {
        out = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

float reference_fma_fp16_element(float a,
                                 std::uint32_t iterations,
                                 float scale,
                                 float bias) {
    auto to_f16 = [](float x) { return fp16_bits_to_float32(float32_to_fp16_bits(x)); };
    const float ah = to_f16(a);
    const float s = to_f16(scale);
    const float ns = to_f16(-s);
    const float b = to_f16(bias);
    float v[4] = {ah, to_f16(ah + 0.125f), to_f16(ah + 0.25f), to_f16(ah + 0.375f)};
    const float b1[4] = {b, to_f16(b + 0.0625f), to_f16(b + 0.125f), to_f16(b + 0.1875f)};
    const float b2[4] = {
        to_f16(b * 1.5f),
        to_f16(b * 1.5f + 0.0625f),
        to_f16(b * 1.5f + 0.125f),
        to_f16(b * 1.5f + 0.1875f),
    };
    for (std::uint32_t i = 0U; i < iterations; ++i) {
        for (int k = 0; k < 4; ++k) {
            v[k] = to_f16(std::fmaf(v[k], s, b1[k]));
            v[k] = to_f16(std::fmaf(v[k], ns, b2[k]));
        }
    }
    return to_f16(to_f16(v[0] + v[1]) + to_f16(v[2] + v[3]));
}

}  // namespace kaibench::bench
