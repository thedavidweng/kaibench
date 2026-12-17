# KaiBench

- Keep the app offline and non-destructive. No system, save, game, clock, fan, thermal or language changes. Confine writes to `sdmc:/config/kaibench/`; commit reports atomically. This runtime policy does not restrict developer tools or CI.
- Never present fixtures as console evidence, process budgets as installed RAM, or another app's constants as limits. No normalized scores without a real baseline, silent Vulkan substitutes, or executable mappings to fill missing probes. Require a zero-new-dependency SDK probe before claiming EGL/OpenGL ES support.
- Skip rather than shrink oversized workloads. Keep timed slices ≤500 ms, free of redraw and telemetry, so cancellation saves a partial report within one second.
- Preserve `design/overview.png` and [ADR 0001](docs/adr/0001-console-language-ui-and-shared-fonts.md). Localize UI only; never bundle Nintendo fonts.
- Respect [reuse boundaries](THIRD_PARTY_LICENSES.md): no exploit, donor or CFW payloads; no static linking of GPL kaihen components or vkmark.

[Build commands](README.md#building) · [Local gate](mise.toml) · [Full CI](.github/workflows/ci.yml) · [Hardware evidence](docs/verification/hardware-acceptance.md)

## Agent skills

[Domain](docs/agents/domain.md) · [GitHub issues](docs/agents/issue-tracker.md) · [Triage labels](docs/agents/triage-labels.md)
