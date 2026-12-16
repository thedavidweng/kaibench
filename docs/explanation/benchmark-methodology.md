# KaiBench Measurement Methodology

KaiBench is designed for transparent, reproducible performance diagnostics rather than opaque synthetic scores.

## 1. Execution Lifecycle & Profiles

Every run follows the deterministic runner state machine:

`idle → preflight → warmup → measure → validate → persist → completed` (with cooperative cancellation unwinding to `cancelled` and persisting partial results).

| Profile | Warmups | Timed Samples | Intended Use |
|---|---|---|---|
| `Quick` | >= 1 | >= 3 | Fast diagnostic check (~30–60 s target) |
| `Standard` | >= 2 | >= 5 | Reproducible cross-context baseline (~2–5 min target) |

- **Zero UI Contamination:** During active timed slices, UI framebuffer presentation and periodic telemetry polling are paused.
- **Responsive Cancellation:** CPU slices and GPU command-buffer submissions are bounded (`<= 500 ms` per slice) and poll an atomic cancel flag between slices (`<= 1 s` cancellation latency).
- **Low-Memory Contract:** Preflight checks available memory (`InfoType_TotalMemorySize - InfoType_UsedMemorySize` and `envGetHeapOverrideSize`, minus a 32 MiB safety margin). Oversized fixed datasets or render targets are **never** silently shrunk; instead the subtest is recorded as `SKIPPED_INSUFFICIENT_MEMORY` with `required_bytes` and `available_bytes`.

## 2. CPU Suite (`KB-005`)

- **Workloads:** Deterministic integer mix (`GOPS`), scalar FP32/FP64 (`GFLOP/s`), ARM NEON SIMD FP32 (`GFLOP/s`), SHA-256 (`MiB/s`), Zstandard L3 compress/decompress (`MiB/s` with lossless round-trip verification), and blocked FP32 matrix multiplication (`GFLOP/s`), plus multi-core scaling across permitted cores.
- **Core Affinity:** Single-core tests pin to the lowest set bit of `InfoType_CoreMask` via `svcSetThreadCoreMask` and verify `svcGetCurrentProcessorNumber` before and after each sample; any pinning error or core migration is recorded in `affinity`.
- **Multi-Core Accounting:** Parallel throughput is aggregate work divided by wall-clock elapsed time; scaling ratio is relative to the corresponding single-core workload. Fixed-thread and `max_permitted_cores` runs are tracked separately.

## 3. Memory Suite (`KB-006`)

- **Bandwidth (`MiB/s`):** 64-byte aligned Sequential Read, Write, and Copy (`32 MiB`) explicitly distinguish **payload bytes** from **logical R/W bytes** (`logical_rw_bytes`: e.g., copy = 1× payload read + 1× payload write = 2× logical R/W traffic, distinct from unmeasured physical DRAM write-allocate RFO traffic) and validate output checksums outside timed windows.
- **Pointer-Chase Latency (`ns`):** Working-set sweep (`16 KiB` to `64 MiB`) uses a single-cycle Sattolo permutation with odd step counts coprime to power-of-2 node counts so hardware prefetchers cannot predict dependent loads.
- **Control-Loop Overhead Calibration:** Batched pointer-chase loops run enough steps to exceed `armGetSystemTick` resolution by >= 100×, and a calibrated median empty control-loop slice (`control_loop_ns`) is subtracted from `raw_duration_ns`.
- **Observations vs. Inferences:** Cache regime jumps detected across the working-set sweep are emitted in `inferences[]` separately from raw `results[]` observations.

## 4. GPU Suite (`KB-007`, `KB-008`, `KB-009`)

- **Offscreen Fixed Resolution:** Graphics workloads (`Geometry`, `Fill-Rate`, `Texture Sampling`, `Technical PBR`, `Draw-Call Overhead`) render to fixed offscreen `1280×720` (`Quick`) or `1920×1080` (`Standard`) `R8G8B8A8_UNORM` + `D32_SFLOAT` targets (`presentation_mode: "offscreen_only"`), isolated from display refresh/VSync.
- **Pre-Compiled SPIR-V:** All 12 compute and graphics shaders are compiled offline with `glslangValidator -V --target-env vulkan1.2` and verified by SHA-256 catalog digest in `build_info`.
- **Compute Feature Gating:** FP32 FMA and buffer-bandwidth kernels validate output buffers outside timed windows; FP16 FMA runs **only** when `shaderFloat16` and `storageBuffer16BitAccess` are confirmed supported.
- **Vulkan Timing Rule:** `vk_timestamp` is used **only** when `timestampValidBits > 0` and `timestampPeriod > 0` on the selected queue family. Otherwise KaiBench falls back to submit-to-fence completion labeled `wall_clock_fence` in a separate comparability group.
- **No Silent Fallback:** Unavailable Vulkan contexts or `VK_ERROR_DEVICE_LOST` fail explicitly with raw `VkResult` and never substitute CPU execution.

## 5. Repeatability Gates & A/B Comparison

- **CV Investigation Gates:** Across 3+ `Standard` runs in controlled conditions, target coefficient of variation is **`<= 3%`** for single-core CPU and **`<= 5%`** for multi-core CPU and GPU workloads.
- **Comparability Keys:** Two subtests are comparable only when `test_id`, `workload_version`, `dataset_digest`, `resolution`, `precision`, `backend`, `timing_method`, `profile`, `workload_mode`, and `thread_count` all match. When both runs use `max_permitted_cores`, differing thread counts are allowed and shown in the comparison. Mismatches are marked `INCOMPARABLE` with explicit reasons.
- **Normalization Direction:** Latency (`ns`) uses lower-is-better ratios (`B / A`); throughput (`MiB/s`, `GFLOP/s`, `GOPS`, `MTris/s`, `MPix/s`, `MTex/s`, `FPS`, `KDraws/s`) uses higher-is-better ratios (`A / B`).

## 6. Host Profile

Host Profile is a read-only scan. It does not run the CPU, memory, GPU, storage, or stress workloads, and it does not score application compatibility. `libnx`/`libounce` crt0, the loader heap, and `env` are already live before `main()`. The early snapshot is taken after that, and before pad configuration, language services, font loading, Vulkan, and the framebuffer. The post-init snapshot is a second read-only observation after KaiBench has initialized. The difference in process memory between those two snapshots is KaiBench's own observed footprint. Optional later snapshots may be stored on the same profile. The startup snapshot is KaiBench's own process, not another application's launch environment. ASLR, the allocator, SDK initialization, threads, and each title's memory layout still differ.

Physical memory, allocator capacity, kernel system-resource usage, and virtual address space stay separate. `svcGetInfo` total memory is the process budget, not installed RAM and not a heap override. One bounded `svcQueryMemory` walk clips every span to the stack, alias, heap, and ASLR regions and also aggregates the whole process. Each complete region reports its base, size, mapped bytes, unmapped bytes, largest contiguous unmapped span, largest aligned unmapped span, span count, alignment, and margin. Adjacent unmapped spans merge. Both ends of a candidate span are aligned, and a configured margin is removed before alignment. A zero-sized query result, a gap, an overflow, a permission failure, or a walk that stops at the span limit marks that measurement incomplete. A truncated or failed scan is never stored as a complete success. Overlapping region definitions are not added into the whole-process totals. Virtual availability is not physical capacity and not a mapping permission.

The opt-in [allocation test](../user-guide.md) doubles from 2 MiB up to the selected cap. It defaults to 64 KiB alignment. Each step rechecks allocator headroom after the safety reserve, optional alignment-pool reserve and allocation overhead (see [preflight](../../src/platform/host_profile.cpp)). It writes and checks one word per 4 KiB page and frees the block before the next step. The largest verified size is not an absolute maximum or a physical mapping guarantee. The test does not exercise JIT, executable mappings or GPU allocation, or change the loader heap.

Known numeric resource values compare across saved profiles, including two titles and two console generations. The generation identity row is incomparable when the generations differ or either one is unknown. Unknown, unsupported, failed, and untested observations stay distinct from zero. A resource-capacity difference is not a throughput regression, and KaiBench does not emit an overall host score. Chromium-NX is prior art for why regions are measured separately. See [chromium-nx-prior-art.md](chromium-nx-prior-art.md). Brotato and It Takes Two are hardware-validation examples, not built-in host profiles.
