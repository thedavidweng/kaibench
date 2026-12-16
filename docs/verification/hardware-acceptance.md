# NS2 Native Hardware Acceptance Checklist (P0-08 / KB-011)

> **Current Verification Status: PENDING CONSOLE ACCESS**
> NS2 native Docked reports have completed on one host; full acceptance, repeatability gates, and the new host-comparison UI remain pending console validation. Host unit tests, ASan+UBSan, SPIR-V checks, host UI captures and NRO cross-compilation do not complete those hardware gates. NS1 compatibility-context qualification is roadmap work, not a release gate. Do **not** mark P0 as `hardware verified` until the NS2 gates below are completed with real console reports, NRO checksums, and capture evidence.

---

## 1. Manual NS2 Test Runbook & Pre-Flight Binary Identity

Because no physical Nintendo Switch 2 console is attached to CI/build hosts, execute these steps manually on console:

1. **Verify & install archive:**
   ```sh
   sha256sum -c KaiBench-v0.1.0-ns2.tar.gz.sha256
   tar -xzf KaiBench-v0.1.0-ns2.tar.gz
   sha256sum -c SHA256SUMS
   cp sdmc/switch/kaibench/kaibench.nro /Volumes/<SDCARD>/switch/kaibench/kaibench.nro
   ```
2. **Record exact artifact identity & environment:**
   - [ ] Binary installed at `sdmc:/switch/kaibench/kaibench.nro` (from `build-ns2/kaibench.nro` or verified release archive).
   - [ ] Exact binary checksum recorded (`sha256sum kaibench.nro`): `______________________________`
   - [ ] Release archive checksum recorded (`sha256sum KaiBench-v0.1.0-ns2.tar.gz`): `______________________________`
   - [ ] Console: `Nintendo Switch 2` | Firmware (`HOS`): `__________` | HEN / CFW build: `__________`
   - [ ] Clean environment confirmed: no `sys-clk`, fan overrides, thermal limit overrides, or background overlays; power source & battery level noted (`AC attached` / `Battery ___%`); `sdmc:/config/kaibench/` initially empty or backed up.
3. **Run NS2 native qualification:**
   - Follow the repeat and cooldown rules below for Handheld and, where available, Docked. Record each mode separately.
   - Verify `(B) Cancel` unwinds in `<= 1 s` and preserves partial JSON.
   - Copy `sdmc:/config/kaibench/*.json` and console capture screenshots back for review before updating `provenance/release-status.json`.

---

## 2. Thermal & Run-Order Hygiene Rules

For cross-host acceptance, also follow the [two-title workflow](../user-guide.md#comparing-two-title-swap-hosts): verify distinct observed Program IDs, use the same NRO/profile/mode, retain at least three runs per host, and confirm that switching hosts never labels the previous host's measurements as current. Verify numeric Overview cards, Y/touch comparison navigation, and A/B values/percentages on console. A same-ID pair or host-side report replay is not cross-host hardware evidence.

1. **Identical binary & settings:** Use the **exact same `kaibench.nro` binary**, NS2 native title, firmware, HEN build, and `Standard` profile (`2 warmups / 5 timed samples`) across all required runs.
2. **Minimum 3 repeats:** Execute at least **3 complete `Standard` profile Performance Benchmark runs** (CPU + memory + GPU only) in Handheld mode. If Docked mode is supported and available, repeat at least 3 runs there as a separate group.
3. **Cooldown between runs:** Allow **30–60 seconds of idle cooldown** (or verify SoC/PCB temperature returns within `<= 2 °C` of baseline where `ts` sensors are supported) between back-to-back runs.
4. **Mode separation:** Keep Handheld and Docked runs separate; do not combine them into one repeatability group.
5. **No cherry-picking:** Never discard runs or select a single best run to satisfy CV gates. Record every run ID and investigate outliers.

---

## 3. NS2 Native Title

Launch the **exact same `kaibench.nro` binary** inside an NS2 native title context on the same HEN/firmware.

### 3.1 Probe Verification (`System Info` & `GPU` views)

- [ ] `Launch Context` classifies as `ns2_native` (Program ID `0x04...` + `kaiHEN` status recorded).
- [ ] `Allowed Core Mask` (`InfoType_CoreMask`) and `Observed CPU` recorded: `__________`
- [ ] `Process Memory` (`Used / Total`) and `NRO Heap Override` recorded: `__________`
- [ ] `OunceVK` device initialized; heap Capacity vs Budget vs Used recorded; timing method (`vk_timestamp` vs `wall_clock_fence`) recorded.

### 3.2 Standard Runs (Minimum 3 Repeats — Handheld)

| Run # | `run_id` | Status | Single-Core Median (unit) | Multi-Core Median (unit) | Memory Seq/Chase | GPU Graphics (`FPS`) & Compute (`GFLOP/s`) | Notes / Cooldown Temp |
|---|---|---|---|---|---|---|---|
| B1 | | | | | | | |
| B2 | | | | | | | |
| B3 | | | | | | | |

- [ ] Confirm offscreen GPU `FPS` is not throttled by display refresh / VSync (`presentation_mode: "offscreen_only"`).
- [ ] Repeat **Docked** (3× Standard, if supported and available): Run IDs `______________________`
- [ ] If Docked testing is unavailable at sign-off, record `status: "docked_unavailable"` and a non-empty `skip_reason` for `hardware_handheld_docked_comparison` instead of claiming it passed. The native Handheld runs and all other applicable checks remain mandatory.

---

## 4. Calibrated Repeatability (CV) Investigation Gates

Compute CV across the 3+ `Standard` runs separately for each supported mode:

| Metric Category | CV Gate Target | NS2 Native Observed CV | Gate Status |
|---|---|---|---|
| **Single-Core CPU** workloads | **`<= 3.0%`** | `___%` | `PENDING` |
| **Multi-Core CPU** workloads | **`<= 5.0%`** | `___%` | `PENDING` |
| **GPU** workloads (Compute & Graphics) | **`<= 5.0%`** | `___%` | `PENDING` |

> *Note:* CV targets are investigation gates, not excuses to drop runs. If hardware scheduling or thermal drift pushes CV above threshold, document the cause (clocks, core migration, thermal rise, background activity) and keep the full dataset.

---

## 5. Functional & Integrity Checks on Real Console

- [ ] **Black-screen warning:** Overview **Run Performance Benchmark** and GPU-only runs show the warning before every start. **Back** is initially focused; B dismisses it without running. Explicit Start works with both controller and a fresh touch. No Storage/Stress Test is included in the Overview run.
- [ ] **In-app A/B Comparison (`History -> Compare A vs B`):** Compare two NS2 native reports from the same mode; verify lower-is-better latency direction and the `INCOMPARABLE` guard for different timing methods or fixed thread counts. Two `max_permitted_cores` runs can still compare at different thread counts; show both counts.
- [ ] **Cancellation Latency:** Press `(B) Cancel` mid-benchmark; confirm transition to `cancelled` in **`<= 1 s`** and partial JSON persisted cleanly without corrupting prior reports.
- [ ] **Low-Memory Contract:** Verify any subtest exceeding available memory ceiling skips cleanly with `SKIPPED_INSUFFICIENT_MEMORY` (`available_bytes` & `required_bytes` recorded) rather than shrinking working sets or render targets.
- [ ] **Storage Hygiene:** Verify all writes, including reports, diagnostics and temporary data, stay under `sdmc:/config/kaibench/`. Check for writes outside that directory and leftover `.tmp` files; both counts must be zero.
- [ ] **Controller & Touch + Scaling:** Verify D-pad/left-stick, `(A)/(B)/(X)/(Y)/(+)`, and touch navigation work cleanly in Handheld (`1280×720`) and Docked output where available, without text clipping.
- [ ] **Console Language & Fonts:** For each of `zh-Hans`, `zh-Hant`, `ja`, `ko`, `th` and one European language, set the console language, launch KaiBench and confirm the UI text and Horizon shared-font glyphs match the language (no missing-glyph boxes, Han forms follow the region), nothing clips past the content edge, and `lifecycle.log` shows `language_detect: 0` and `fonts_loaded: 0`. An unsupported language (for example `sv`) must show English. Saved JSON must stay English.
- [ ] **Screen Capture Evidence:** Attach real hardware screenshots (`Overview`, `System Info`, `GPU`, `History Compare`) alongside exported JSON v1 reports.

---

## 6. NS1 Compatibility Roadmap

NS1 compatibility-context qualification and cross-context comparisons are deferred until an NS1 CFW test environment is available. This work is not required to sign off the NS2-first release. Keep `ns1_compat` probe behavior labeled as unverified until real hardware evidence exists.

---

## 7. Release Gate Sign-Off

| Gate | Status | Evidence Required |
|---|---|---|
| Host Unit Tests + ASan/UBSan + SPIR-V + NRO Cross-Build | **PASSED** (CI / Host) | `ctest`, `compile-shaders.sh --check`, `package-release.sh` |
| NS2 native 3× Standard Runs + Validated Vulkan | **PENDING CONSOLE ACCESS** | JSON reports + offscreen Vulkan evidence |
| Handheld/Docked Repeats + CV Investigation Gates | **PENDING CONSOLE ACCESS** | Signed summary + capture screenshots |
| NS1 compatibility-context qualification | **ROADMAP, NOT A RELEASE GATE** | Requires a supported NS1 CFW test environment |

---

## 8. Host Profile across titles

This procedure collects observations. It does not decide whether another homebrew application runs, and it does not mark KaiBench hardware-verified. Brotato and It Takes Two are examples, not built-in profiles. Do not invent title-specific resource values.

Use the same `kaibench.nro`, console, firmware, kaiHEN build, and operation mode for every title. Record the NRO SHA-256 from the release archive before you start. Do not change clocks, fan curves, or thermal limits.

Read the bundled NRO's SHA-256 from `SHA256SUMS` in the install archive and the archive checksum from its `.sha256` sidecar. `provenance/release-status.json` records the packaged NRO's checksum and retains `hardware_verified: false` pending this procedure.

1. Boot the title. From hbmenu, launch KaiBench. Repeat from a fresh title launch.
2. Open **Host Profile** and run the read-only scan. The saved profile includes host identity, process memory, CPU and kernel limits, and stack, alias, heap, ASLR, and whole-process virtual address measurements. Leave the opt-in allocation test alone unless you mean to allocate. The read-only scan does not map memory.
3. Copy the new JSON from `sdmc:/config/kaibench/` off the card. Do not edit probe values. `console_generation` on the device build is the KaiBench target label `ns2`, not a probed hardware limit.
4. Collect at least three independent scans per title.
5. On a computer, compare Host Profile JSON files with `python3 scripts/kaibench_compare.py`. A resource difference is not a benchmark regression and not a reason one title is universally better.
6. Chromium-NX, if you launch it, stays outside KaiBench. Read its own log by hand. Do not infer causation from a correlation.

- [ ] Three Host Profile JSON files from the first title. `run_id`s: `______________________________`
- [ ] Three Host Profile JSON files from the second title. `run_id`s: `______________________________`
- [ ] Same NRO, firmware, kaiHEN build, and operation mode: `______________________________`
