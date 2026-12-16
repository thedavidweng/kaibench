# KaiBench P0 vs. P1 Scope Boundary

This boundary note records the authoritative P0 release contract from `SPEC.md` and prevents P1 scope from blocking P0 delivery.

## P0 (Initial Release Scope)

- Build, toolchain bring-up, `kaibench.nro` packaging (`sdmc:/switch/kaibench/kaibench.nro`), and UI + `OunceVK` coexistence (`KB-001`, `KB-002`).
- Read-only hardware, memory, core-mask, Program ID, and `launch_context` probes (`ns2_native`, `ns1_compat`, `unknown`) (`KB-003`).
- Deterministic benchmark runner with `Quick` / `Standard` / individual-suite profiles, `<= 1 s` cancellation, and `SKIPPED_INSUFFICIENT_MEMORY` contract (`KB-004`).
- CPU workloads (integer, scalar FP32/FP64, NEON, SHA-256, Zstandard, matrix multiply, thread scaling) (`KB-005`).
- Memory bandwidth and batched pointer-chase latency sweeps (`KB-006`).
- Vulkan capability probe, compute/buffer bandwidth, and fixed-resolution **offscreen** graphics benchmarks (`KB-007`, `KB-008`, `KB-009`).
- JSON Schema v1 atomic local persistence under `sdmc:/config/kaibench/`, on-device History, and compatible A/B comparison (`KB-010`).
- Approved 640×360-logical dark two-pane UI with controller + touch navigation (`KB-012`), plus [NS2 native hardware qualification](../verification/hardware-acceptance.md) (`KB-011`).
- Host Profile: a read-only resource scan and A/B comparison of observed resources. It is not a homebrew compatibility database and it does not infer limits from Program ID. EGL/OpenGL ES is reported `unsupported`. JIT and hardware video decode are reported `not_tested` until the P1 probes below exist.

## Deferred to P1 (Explicitly Out of P0 Scope)

| Feature | Spec Reference | Status in P0 |
|---|---|---|
| Image decoding workload (`libjpeg-turbo`) | US-13 | **P1** (P0 compression/decompression uses Zstandard in `KB-005`) |
| Onscreen Vulkan frame-pacing & presentation benchmark | US-21 (`KB-021`) | **P1** (P0 GPU tests render offscreen only; coexistence protocol reserved) |
| CLI / `hbloader` argument-driven execution | US-41 (`KB-017`) | **P1** (contingent on verified `hbloader` argument support) |
| Desktop JSON diff / regression comparison tool | US-40 (`KB-017`) | **Implemented (P1)** — Zero-dependency `scripts/kaibench_compare.py` (`text`/`markdown`/`json`, strict comparability guards, `--fail-on-regression-pct`) |
| Reference baseline scoring & category weights | US-36, US-37 (`KB-013`) | **P1** (P0 displays `—` / measured raw units with score pending) |
| Non-destructive SD storage benchmark | US-42, US-43 (`KB-014`) | **Implemented (P1 opt-in)** — Non-destructive SD suite & Write Sweep in `sdmc:/config/kaibench/tmp/run-<run_id>/` with an ownership marker, `statvfs` + 512 MiB reserve, cleanup of only benchmark-created files, read-back digest verification, and `[hos_fs_cached_possible]` comparability tag |
| Opt-in bounded sustained / thermal stress test | US-44, US-45 (`KB-015`) | **Implemented (P1 opt-in)** — CPU presets `5/10/20 min` with live SoC and PCB checks. Software stops at SoC >= 80,000 mC or PCB >= 65,000 mC (`THERMAL_THRESHOLD_EXCEEDED`) and when a required sensor is lost (`THERMAL_SENSOR_LOST`), recorded as `THERMAL_ABORT`. These are conservative software defaults, not official hardware limits. Long GPU stress is `disabled_pending_live_display_lifecycle`. Clocks, fans, and thermal limits are not modified. `(B) Stop` still unwinds within `<= 1 s` |
| JIT and hardware video-decoder capability probes | US-46 (`KB-016`) | **P1** (Host Profile reports both `not_tested`; do not add an executable-mapping probe to fill the field) |

## Deferred to P2

- Shareable PNG result export (`KB-018`, US-50), separate NS1-native build (`KB-019`), optional opt-in public results database (`KB-020`), and NS1 compatibility-context qualification (`KB-022`).
