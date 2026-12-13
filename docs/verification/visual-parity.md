# Visual Parity Review (`1280×720` & `1920×1080` Scaling)

**Verification Status:** Passed on the host software renderer (`kaibench::ui::Canvas` + `render_app_frame`) with the same FreeType text pipeline the NRO links (host: embedded Noto Sans subsets; NRO: Horizon shared fonts). Hardware console captures remain **Pending Console Access**.

## Normative Reference

- Approved target: [`design/overview.png`](../../design/overview.png) — a live `1280×720` render of the actual UI, regenerated from capture `01` below.
- Style: Horizon OS (System Settings) "Basic Black", unified with [KaiLocale](https://github.com/thedavidweng/kailocale) (`#2D2D2D` background, `#323232` sidebar, white header/footer rules, `#00FFCC` accent, `#40C8E8` focus border, `#1F2227` focus fill, `#FFC400` warning).
- Logical canvas: `640 × 360` (16:9), scaled cleanly to `1280 × 720` (2×) and `1920 × 1080` (3×) without decorative 3D scenes, gradients, neon accents, or unapproved structural changes.

## Side-by-Side Comparison (`1280×720` Overview vs. `design/overview.png`)

The table and committed captures below record the current host render. The current host-comparison revision preserves the shell and three-card geometry, but replaces score placeholders with unit-labeled ALU/FP32 medians, adds the current host Program ID, splits the action row into Run (`300×39`) and Compare (`133×39`), and adds Y comparison navigation. History and comparison use two-line rows so host IDs and metric values are not squeezed into the old value column. GPU results precede device capabilities.

For local real-report replay, run the visual test with `KAIBENCH_REPLAY_REPORT_DIR` pointing to a directory containing at least two saved reports and `KAIBENCH_DUMP_SCREENSHOTS_DIR` pointing to an output directory. Captures `19`–`23` cover Overview, History, comparison, conditions and GPU results at both 720p and 1080p. This replays existing data through controller navigation and the production renderer, not new console measurements.

| Element | Normative Spec (`SPEC.md` / `design/overview.png`) | Rendered Output (`01_overview_idle_1280x720.png`) | Status |
|---|---|---|---|
| Header (`y=0..48`) | Benchmark-bars glyph (`x=23`), `KaiBench` (`x=44`), `v0.1 · Switch 2` right-aligned (`x=618`), white rule at `y=48` spanning `x=15..625` | Exact palette & alignment (`2x` scaled to `1280×720`) | Pass |
| Sidebar (`x=0..158`) | `#323232` fill; `Overview`, `CPU`, `GPU`, `Memory`, `Storage`, `Stress Test`, `History`, `System Info`, `Host Profile` at 28-unit spacing from `y=60`; active item marked by a 2-unit `#00FFCC` accent bar | Exact item order, spacing, accent bar, and sidebar fill | Pass |
| Overview Header & Context | `System overview`, `Nintendo Switch 2 · Handheld`, context strip (`x=175, y=112, 443×34`) with `#00FFCC` dot | Exact coordinates, dot position `(188, 129)`, hairline row rules | Pass |
| Summary Cards (`y=158`) | 3 equal `141×76` cards (`10`-unit gaps): `Single-Core`, `Multi-Core`, `GPU Vulkan` showing `—` and `Not tested` | Exact card geometry, hairline `#4E4E4E` borders, `—` / `Not tested` | Pass |
| Primary CTA (`y=246`) | `Run Performance Benchmark` (`443×39`, Horizon button with `#40C8E8` focus frame and `#00FFCC` label) | Original geometry; updated wording limits the action to CPU/Memory/GPU | Host renderer verified; committed overview reference predates the wording change |
| Footer (`y=323..360`) | White rule at `y=323`, `Local results only` left, Horizon circular button glyphs + hints right | Exact rule, `Ⓐ Ⓑ Ⓧ ⊕` glyphs, dynamic action hints | Pass |

*Renderer note:* Text is rasterized by FreeType. The NRO draws the Horizon shared fonts, while host captures use embedded Noto Sans subsets, so glyph shapes differ slightly from the console (see ADR 0001); controller hints use Horizon-style circular glyphs instead of literal `(A)` labels. `Canvas::scaling_kind()` distinguishes native 720p, native 1080p, and 720p upscaled to 1080p.

## Captured States & Findings

Generated via `KAIBENCH_DUMP_SCREENSHOTS_DIR=... ./build-host/kaibench_visual_parity_tests` and indexed in [`screenshots/manifest.json`](screenshots/manifest.json) for CI freshness verification (`python3 scripts/verify-ci.py`). Host captures use embedded Noto Sans subsets. Localized Han and Hangul samples also set `KAIBENCH_HOST_CJK_FONT` to a pan-CJK face. To refresh the indexed captures, dump PPM files to a temporary directory, convert each indexed capture with `convert input.ppm output.png`, copy `01_overview_idle_1280x720.png` over `design/overview.png`, update the manifest input and file hashes with the same algorithm as `scripts/verify-ci.py`, then run `python3 scripts/verify-ci.py`:

The current renderer also captures a **Before you start** screen at `1280×720` and `1920×1080`, with Back and Start focus states and the GPU-only variant (`16`–`18`). It explains the black screen, asks the user not to power off/restart, and describes B cancellation. Host tests drive real controller/touch state transitions; console confirmation still needs a new hardware run. Captures `16`–`18` are produced by the host test but are not part of the committed index. The committed captures below include the current plain-language copy.

| Capture | State Covered | Key Findings |
|---|---|---|
| [`01_overview_idle_1280x720.png`](screenshots/01_overview_idle_1280x720.png) | Idle Overview (`1280×720`) | Matches `design/overview.png` hierarchy, spacing, and Horizon palette. |
| [`02_overview_docked_1920x1080.png`](screenshots/02_overview_docked_1920x1080.png) | Docked Overview (`1920×1080`, 3×) | Clean integer scaling (`Docked`), zero clipping or margin overflow. |
| [`03_overview_measured_sidebar_focus.png`](screenshots/03_overview_measured_sidebar_focus.png) | Measured/Partial cards + Sidebar focus | Active `Overview` accent bar stays distinct from the focused `History` cyan frame; no uncalibrated numeric scores shown. |
| [`04_progress_running.png`](screenshots/04_progress_running.png) | Active benchmark progress | Restrained progress tile, percentage bar, frozen-redraw disclosure, focused `Cancel Benchmark` button. |
| [`05_progress_cancelling.png`](screenshots/05_progress_cancelling.png) | Cancel requested state | Warning indicator (`#FFC400`), `Cancelling...` button, slice unwind status. |
| [`06_cpu_detail.png`](screenshots/06_cpu_detail.png) | CPU detail (`Quick`/`Standard` + rows) | Canonical units (`GOPS`, `GFLOP/s`, `MiB/s`), CV%, scaling ratio, `SKIPPED_INSUFFICIENT_MEMORY`. |
| [`07_memory_detail_chart.png`](screenshots/07_memory_detail_chart.png) | Memory detail + 13-point latency chart | Log-scaled bars (`16K..32M`), `SKIP` marker on `64M`, inference summary stored separately, payload vs bus accounting. |
| [`08_gpu_detail_vulkan.png`](screenshots/08_gpu_detail_vulkan.png) | GPU detail (`OunceVK` active) | `[vk_timestamp]` badge, heap Capacity vs Budget vs Used, FP16/RT probe status. |
| [`09_gpu_detail_unavailable.png`](screenshots/09_gpu_detail_unavailable.png) | GPU detail (Vulkan unavailable) | Explicit `VK_ERROR_INITIALIZATION_FAILED (-3)` and no-CPU-fallback state. |
| [`10_storage_planned.png`](screenshots/10_storage_planned.png) | Storage opt-in page | Quick, Standard, and Write Sweep actions, SD free/total, I/O path, and real workload rows. Filename kept from the original capture set. |
| [`11_stress_test_planned.png`](screenshots/11_stress_test_planned.png) | Stress Test page | CPU presets, GPU shown off (`disabled_pending_live_display_lifecycle`), and live thermal probe rows. Filename kept from the original capture set. |
| [`12_system_info.png`](screenshots/12_system_info.png) | System Info probes | Launch context, Program ID, `Display / Scaling`, `Font Renderer`, memory budget vs usage, NRO heap vs allocator, clocks, temps. |
| [`24_host_profile.png`](screenshots/24_host_profile.png) | Host Profile page | Read-only scan and opt-in Allocation Test. Idle capture shows the empty state. A saved profile is not an application compatibility claim. |
| [`25_host_profile_detail.png`](screenshots/25_host_profile_detail.png) | Host Profile with a saved observation | Scrollable categories for identity, CPU, physical memory, virtual regions, kernel limits, graphics, and the allocation test. Values come from the synthetic profile in the visual test. |
| [Allocation confirmation](screenshots/i18n/i18n_en_22_host_allocation_confirm.png) | Opt-in allocation | Controller and touch input select the ceiling and alignment. The host visual test renders both controls in all 14 languages. |
| [`13_history_list.png`](screenshots/13_history_list.png) | History list (`[A]` / `[B]` selected) | Chronological JSON v1 entries with profile, context, mode, and status. |
| [`14_history_compare.png`](screenshots/14_history_compare.png) | Comparison (`A vs B`) | Intentional cross-context classification, partial-run warning, `Back`, no cause auto-attribution. |
| [`i18n/i18n_zh-Hans_1_overview.png`](screenshots/i18n/i18n_zh-Hans_1_overview.png), [`i18n_ja_16_confirm`](screenshots/i18n/i18n_ja_16_confirm.png), [`i18n_de_14_compare`](screenshots/i18n/i18n_de_14_compare.png), [`i18n_th_2_cpu`](screenshots/i18n/i18n_th_2_cpu.png), [`i18n_ru_15_history_clear`](screenshots/i18n/i18n_ru_15_history_clear.png), [`i18n_zh-Hans_21_host_profile`](screenshots/i18n/i18n_zh-Hans_21_host_profile.png) | Localized states (zh-Hans, ja, de, th, ru) | `every_language_renders_every_state_without_overflowing_the_right_margin` renders every state in all 14 languages (`i18n_<tag>_<n>_<state>` with `KAIBENCH_DUMP_SCREENSHOTS_DIR`). Shot 21 is Host Profile and does not renumber shots 1–20. Han and Hangul captures use a host pan-CJK font from `KAIBENCH_HOST_CJK_FONT`, not the Horizon shared fonts; console glyph shapes are unverified. Thai uses the embedded Noto Sans Thai subset. |
| [`15_edge_long_clipping.png`](screenshots/15_edge_long_clipping.png) | Long string / missing telemetry clipping | Scrolled `System Info` confirms `draw_text_clipped` truncates long device/evidence strings cleanly with an ellipsis inside `kContentW`. |
