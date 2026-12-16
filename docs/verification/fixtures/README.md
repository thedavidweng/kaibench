# Synthetic JSON Schema v1.0 Fixtures

> **Important:** Each top-level JSON report is a **synthetic host test fixture** (`run_id` prefixed with `fixture-`), **not** a measurement from real Nintendo Switch 2 hardware. Full console qualification is pending (see [`../hardware-acceptance.md`](../hardware-acceptance.md)).

The [release record](../../../provenance/release-status.json) lists the top-level sample reports and their simulated launch contexts. The `parity/` subdirectory holds separate comparison vectors.

## Validation

`python3 scripts/verify-ci.py` checks both groups. CTest runs `json_v1_tests` on the top-level reports and `comparison_parity_tests` on the shared comparison vectors.
