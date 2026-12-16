# UI Renderer + OunceVK Coexistence Spike (KB-001)

## Decision

KaiBench selects **native `libounce` linear `Framebuffer` (`PIXEL_FORMAT_RGBA_8888`)** over an internal 640×360-logical software RGBA8888 canvas (`kaibench::ui::Canvas`, scaled cleanly to `1280×720` or native `1920×1080` via `appletGetDefaultDisplayResolution`), using [the shared-font policy in ADR 0001](../adr/0001-console-language-ui-and-shared-fonts.md) and paired with **`OunceVK` (`-lvulkan` → `libouncevk.a`)** for Vulkan capability probes and offscreen GPU benchmarks.

## Evidence from `ounce-devkit:latest` Inspection

1. **SDL2 (`libSDL2.a` in `/opt/devkitpro/portlibs/switch/lib/`) has no non-EGL Switch framebuffer backend:**
   - Symbol inspection of `SDL_switchvideo.o` shows no `CreateWindowFramebuffer` / `UpdateWindowFramebuffer` entrypoints.
   - `SDL_switchvideo.o` unconditionally depends on `SDL_EGL_CreateSurface` / `SWITCH_GLES_*` (`libEGL.a` → `libouncevk-gl.a`, 44 MB static archive with Zink OpenGL ES over OunceVK).
   - `SDL_switchvideo.o` also imports Switch 1 assumptions (`psmInitialize`, `appletGetOperationMode`) rather than `libounce`'s Switch 2 mode sizing (`nwindowSetModeDimensions`).

2. **Why EGL/Zink UI is unsuitable for KaiBench P0:**
   - **NS1 compatibility resilience (`SPEC.md` Launch-Context Contract):** If `OunceVK` / GPU services fail to initialize in an `ns1_compat` launch context, an EGL/Zink-backed UI fails to open a window at all. With a linear `Framebuffer`, the dashboard remains fully functional to display `Launch context`, `System Info`, raw `VkResult` diagnostics, and CPU/Memory benchmarks.
   - **Zero UI GPU contention:** A software `Framebuffer` avoids running an active Zink Vulkan instance/queue for UI rendering while timing Vulkan compute or graphics workloads.

3. **`Vi2Layer` & `GSV1` Coexistence Protocol (`libounce/include/switch/display/native_window.h` & `framebuffer.h`):**
   - **Single-producer rule:** Only one producer presents to `nwindowGetDefault()`'s `Vi2Layer` at a time (`Framebuffer` or a `VkSwapchainKHR`).
   - **P0 Offscreen Vulkan (`KB-007`, `KB-008`, `KB-009`):** Not creating a swapchain is insufficient for simultaneous framebuffer/Vulkan use. `libounce`'s `cpu_window.c` opens a GSV GPU worker, client, and address space for the framebuffer. OunceVK needs its own worker and delegates nvservices through the same process root. CPU framebuffer and Vulkan therefore use an explicit handoff, even for offscreen workloads.
   - **Runtime ordering:** Startup performs only a temporary capability probe, destroys it, and opens the framebuffer. All suites start with the UI `Framebuffer` open so CPU and Memory progress render live during `full` runs. Right before the first GPU subtest (`PlatformHooks::prepare_gpu_phase`), the main thread displays a 1.5 s cancelable pre-blank notice (`(A) Start now` / `(B) Cancel`), then closes the framebuffer and releases its VI2 layer before probing and initializing Vulkan on the main thread. After the runner joins (if the GPU session was entered), the main thread destroys the backend, releases the layer, and reopens the framebuffer. Cancelling before or during the 1.5 s notice keeps the framebuffer open and saves completed CPU/Memory subtests as a partial cancelled report.
   - **P1 Onscreen Swapchain Handoff (`KB-021`, US-21):** Before creating a `VK_NN_vi_surface` swapchain, the UI closes `Framebuffer` (`framebufferClose`), unregistering the layer image and waiting for release. Before resuming `Framebuffer` after swapchain teardown, the swapchain/surface must be destroyed; if the Vulkan driver was shut down, `nwindowReleaseVi2Layer(nwindowGetDefault())` must be called first so the `GSV1` root closes cleanly before reopening GPU access.
   - **Exit hooks:** `libounce`'s `__appExit` weak-calls both `__nx_win_exit` and `__nx_gpu_exit` (exported by `libouncevk.a`).

## Verification Status

- **Host unit tests (`tests/coexistence_tests.cpp`, `tests/canvas_tests.cpp`):** Enforces exclusive GPU ownership and executes the same handoff callbacks as the console entry point, including repeated runs, GPU initialization failure, and layer-release failure. These tests validate ordering, not the actual GSV IPC.
- **NRO cross-build (`kaibench.nro` via `ounce-devkit:latest`):** Verified `src/platform/ns2_main.cpp` compiles and links `framebufferCreate`, `framebufferBegin`, `framebufferEnd`, `framebufferClose`, `nwindowGetDefault`, `nwindowReleaseVi2Layer`, `vkCreateInstance`, `vkEnumeratePhysicalDevices`, and `vkDestroyInstance` into a single `kaibench.nro` with zero symbol collisions.
- **Observed hardware runs:** CPU and Memory initially completed 29 subtests while GPU enumeration failed after the framebuffer opened. Moving Vulkan initialization ahead of the framebuffer then caused immediate return to hbmenu. After the exclusive handoff replaced both unsafe orderings, one NS2 native Standard run completed all 37 subtests (185 samples) in 8.35 seconds with no report errors and all workload validations passed. The lifecycle trace records successful UI restoration and exit. This is one run, not repeatability, cancellation, or full hardware qualification; GPU buffer-bandwidth sample CV was 6.02%.
- **Diagnostics:** `sdmc:/config/kaibench/lifecycle.log` atomically records startup, framebuffer results, GPU handoff, and restoration. A failed graphics startup no longer leaves no diagnostic file.
