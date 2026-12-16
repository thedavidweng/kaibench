# Synthetic JSON Schema v1.0 Fixtures

> **Important:** Every file in this directory is a **synthetic host test fixture** (`run_id` prefixed with `fixture-`), **not** a measurement from real Nintendo Switch 2 hardware. Full console qualification is pending (see [`../hardware-acceptance.md`](../hardware-acceptance.md)).

The [release record](../../../provenance/release-status.json) lists the top-level sample reports and their simulated launch contexts. The `parity/` subdirectory holds separate comparison vectors.

## Validation

These fixtures are validated by both `python3 scripts/verify-ci.py` and the C++ `json_v1_tests` CTest round-trip suite.
