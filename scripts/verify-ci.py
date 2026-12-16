#!/usr/bin/env python3
"""Deterministic CI artifact, JSON Schema Draft 2020-12, semantic invariant, shader digest, and provenance verifier."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

VALID_PROFILES = {"quick", "standard"}
VALID_RUN_STATUSES = {"completed", "partial", "cancelled", "failed"}
VALID_LAUNCH_CONTEXTS = {"ns2_native", "ns1_compat", "unknown"}
VALID_SUBTEST_STATUSES = {
    "COMPLETED",
    "SKIPPED_INSUFFICIENT_MEMORY",
    "SKIPPED_INSUFFICIENT_STORAGE",
    "SKIPPED_THERMAL_SENSOR_UNAVAILABLE",
    "UNSUPPORTED",
    "FAILED",
    "CANCELLED",
    "THERMAL_ABORT",
    "disabled_pending_live_display_lifecycle",
}
CANONICAL_RESULT_UNITS = {
    "ns",
    "MiB/s",
    "IOPS",
    "files/s",
    "GFLOP/s",
    "GOPS",
    "MTris/s",
    "MPix/s",
    "MTex/s",
    "FPS",
    "KDraws/s",
}


def reject_nonfinite(obj: object, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            reject_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            reject_nonfinite(v, f"{path}[{i}]")


def parse_json_strict(raw_text: str, source_name: str) -> object:
    if any(tok in raw_text for tok in ("NaN", "Infinity", "-Infinity")):
        raise ValueError(f"Disallowed non-finite literal in {source_name}")

    def no_dup_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {source_name}")
            out[k] = v
        return out

    doc = json.loads(raw_text, object_pairs_hook=no_dup_pairs)
    reject_nonfinite(doc)
    return doc


def _json_type_matches(value: object, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def _resolve_ref(ref: str, root_schema: dict[str, object]) -> dict[str, object]:
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported external $ref: {ref}")
    cur: object = root_schema
    for part in ref[2:].split("/"):
        if not isinstance(cur, dict) or part not in cur:
            raise ValueError(f"Unresolvable $ref {ref} at {part}")
        cur = cur[part]
    if not isinstance(cur, dict):
        raise ValueError(f"$ref target is not an object: {ref}")
    return cur


def validate_draft_202012(instance: object, schema: dict[str, object]) -> None:
    """Draft 2020-12 check through jsonschema when it is installed.

    scripts/kaibench_compare.py stays stdlib-only. CI sets KAIBENCH_REQUIRE_JSONSCHEMA=1.
    """
    require = os.environ.get("KAIBENCH_REQUIRE_JSONSCHEMA") == "1"
    try:
        import jsonschema
    except ImportError:
        if require:
            raise ValueError("KAIBENCH_REQUIRE_JSONSCHEMA=1 but the jsonschema package is not installed")
        return
    validator_cls = jsonschema.Draft202012Validator
    validator_cls.check_schema(schema)
    errors = sorted(validator_cls(schema).iter_errors(instance), key=lambda err: list(err.absolute_path))
    if errors:
        first = errors[0]
        loc = "/".join(str(part) for part in first.absolute_path) or "$"
        raise ValueError(f"Draft 2020-12 {loc}: {first.message}")


def validate_against_schema(
    instance: object,
    schema: dict[str, object],
    root_schema: dict[str, object],
    path: str = "$",
) -> None:
    if "$ref" in schema:
        target = _resolve_ref(str(schema["$ref"]), root_schema)
        validate_against_schema(instance, target, root_schema, path)

    if "const" in schema:
        expected = schema["const"]
        if instance != expected or type(instance) is not type(expected):
            raise ValueError(f"{path}: expected const {expected!r}, got {instance!r}")

    if "enum" in schema:
        allowed = schema["enum"]
        assert isinstance(allowed, list)
        if not any(instance == opt and type(instance) is type(opt) for opt in allowed):
            raise ValueError(f"{path}: value {instance!r} not in enum {allowed!r}")

    if "type" in schema:
        t = schema["type"]
        types = [t] if isinstance(t, str) else list(t)  # type: ignore[arg-type]
        if not any(_json_type_matches(instance, tp) for tp in types):
            raise ValueError(f"{path}: expected type {t!r}, got {type(instance).__name__}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):  # type: ignore[arg-type]
            raise ValueError(f"{path}: string shorter than minLength {schema['minLength']}")
        if "pattern" in schema and re.search(str(schema["pattern"]), instance) is None:
            raise ValueError(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < float(schema["minimum"]):  # type: ignore[arg-type]
            raise ValueError(f"{path}: {instance} < minimum {schema['minimum']}")
        if "exclusiveMinimum" in schema and instance <= float(schema["exclusiveMinimum"]):  # type: ignore[arg-type]
            raise ValueError(f"{path}: {instance} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "maximum" in schema and instance > float(schema["maximum"]):  # type: ignore[arg-type]
            raise ValueError(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):  # type: ignore[arg-type]
            raise ValueError(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):  # type: ignore[arg-type]
            raise ValueError(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if "items" in schema and isinstance(schema["items"], dict):
            item_schema = schema["items"]
            for idx, elem in enumerate(instance):
                validate_against_schema(elem, item_schema, root_schema, f"{path}[{idx}]")

    if isinstance(instance, dict):
        if "required" in schema:
            for req in schema["required"]:  # type: ignore[attr-defined]
                if req not in instance:
                    raise ValueError(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        assert isinstance(props, dict)
        addl = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                validate_against_schema(v, props[k], root_schema, f"{path}.{k}")
            elif addl is False:
                raise ValueError(f"{path}: unexpected additional property {k!r}")
            elif isinstance(addl, dict):
                validate_against_schema(v, addl, root_schema, f"{path}.{k}")

    if "allOf" in schema:
        for sub in schema["allOf"]:  # type: ignore[attr-defined]
            validate_against_schema(instance, sub, root_schema, path)

    if "anyOf" in schema:
        errors: list[str] = []
        matched = False
        for sub in schema["anyOf"]:  # type: ignore[attr-defined]
            try:
                validate_against_schema(instance, sub, root_schema, path)
                matched = True
                break
            except ValueError as exc:
                errors.append(str(exc))
        if not matched:
            raise ValueError(f"{path}: failed anyOf: {'; '.join(errors)}")

    if "if" in schema:
        cond_ok = True
        try:
            validate_against_schema(instance, schema["if"], root_schema, path)  # type: ignore[arg-type]
        except ValueError:
            cond_ok = False
        if cond_ok and "then" in schema:
            validate_against_schema(instance, schema["then"], root_schema, path)  # type: ignore[arg-type]
        elif not cond_ok and "else" in schema:
            validate_against_schema(instance, schema["else"], root_schema, path)  # type: ignore[arg-type]


def validate_report_semantics_py(doc: dict[str, object], *, real_report: bool) -> None:
    if doc["finished_at_ns"] < doc["started_at_ns"]:  # type: ignore[operator]
        raise ValueError("finished_at_ns < started_at_ns")

    run_id = str(doc["run_id"])
    lc = doc["launch_context"]
    assert isinstance(lc, dict)
    probes = doc["probes"]
    assert isinstance(probes, dict)
    env = doc["environment"]
    assert isinstance(env, dict)
    build_info = doc["build_info"]
    assert isinstance(build_info, dict)

    if real_report:
        if not run_id.startswith("kb-"):
            raise ValueError(f"Real report run_id must start with 'kb-', got {run_id!r}")
        if not build_info.get("target") or not build_info.get("compiler"):
            raise ValueError("Real report missing build_info.target or build_info.compiler")
        if lc.get("loader_info") == "synthetic_host_fixture":
            raise ValueError("Real report cannot claim synthetic_host_fixture")
        for ev in lc.get("evidence", []):  # type: ignore[union-attr]
            if str(ev).startswith("synthetic_fixture"):
                raise ValueError("Real report cannot contain synthetic_fixture evidence")
        for pkey, pval in probes.items():
            if isinstance(pval, dict) and pval.get("source") == "fixture":
                raise ValueError(f"Real report probe {pkey} cannot have source='fixture'")
    else:
        if not run_id.startswith("fixture-"):
            raise ValueError(f"Fixture run_id must start with 'fixture-', got {run_id!r}")

    # Launch-context unknown invariant
    pid_ok = isinstance(probes.get("program_id"), dict) and probes["program_id"].get("status") == "OK"  # type: ignore[union-attr]
    mem_ok = (
        isinstance(probes.get("total_memory_bytes"), dict)
        and probes["total_memory_bytes"].get("status") == "OK"  # type: ignore[union-attr]
        and int(probes["total_memory_bytes"].get("value") or 0) > 0  # type: ignore[union-attr]
    )
    mask_ok = (
        isinstance(probes.get("allowed_core_mask"), dict)
        and probes["allowed_core_mask"].get("status") == "OK"  # type: ignore[union-attr]
        and int(probes["allowed_core_mask"].get("value") or 0) > 0  # type: ignore[union-attr]
    )
    if (not pid_ok or not mem_ok or not mask_ok) and lc.get("kind") != "unknown":
        raise ValueError("launch_context.kind must be 'unknown' when required probes are not OK")
    if lc.get("kind") != "unknown" and not lc.get("program_id"):
        raise ValueError("Non-unknown launch_context must include non-null program_id")

    # Vulkan capability timestamp invariants
    vc = probes.get("vulkan_capabilities")
    if isinstance(vc, dict):
        if vc.get("timestamps_supported"):
            if int(vc.get("timestamp_valid_bits", 0)) == 0 or float(vc.get("timestamp_period_ns", 0)) <= 0:
                raise ValueError("timestamps_supported=true requires positive valid bits and period")
            if vc.get("recommended_timing_method") != "vk_timestamp":
                raise ValueError("timestamps_supported=true must recommend vk_timestamp")
        elif vc.get("recommended_timing_method") != "wall_clock_fence":
            raise ValueError("timestamps_supported=false must recommend wall_clock_fence")

        if vc.get("graphics_timestamps_supported"):
            if int(vc.get("graphics_timestamp_valid_bits", 0)) == 0 or float(vc.get("timestamp_period_ns", 0)) <= 0:
                raise ValueError("graphics_timestamps_supported=true requires positive valid bits and period")
            if vc.get("graphics_recommended_timing_method") != "vk_timestamp":
                raise ValueError("graphics_timestamps_supported=true must recommend vk_timestamp")
        elif vc.get("graphics_recommended_timing_method") != "wall_clock_fence":
            raise ValueError("graphics_timestamps_supported=false must recommend wall_clock_fence")

    results = doc["results"]
    assert isinstance(results, list)
    seen_test_ids: set[str] = set()
    completed_count = 0
    non_completed_count = 0
    has_cancelled = False

    for i, res in enumerate(results):
        assert isinstance(res, dict)
        tid = str(res["test_id"])
        if tid in seen_test_ids:
            raise ValueError(f"Duplicate test_id in results[{i}]: {tid!r}")
        seen_test_ids.add(tid)

        st = str(res["status"])
        metrics = res["metrics"]
        assert isinstance(metrics, dict)
        raw_samples = res["raw_samples"]
        assert isinstance(raw_samples, list)

        if env.get("environment_changed") and res.get("comparable"):
            raise ValueError(f"results[{i}] cannot be comparable when environment_changed=true")

        if st == "COMPLETED":
            completed_count += 1
            if real_report:
                if len(raw_samples) != int(metrics["sample_count"]):
                    raise ValueError(
                        f"results[{i}] ({tid}) raw_samples length {len(raw_samples)} != sample_count {metrics['sample_count']}"
                    )
                min_w = 1 if res["profile"] == "quick" else 2
                min_s = 3 if res["profile"] == "quick" else 5
                if int(metrics["warmup_count"]) < min_w or int(metrics["sample_count"]) < min_s:
                    raise ValueError(f"results[{i}] ({tid}) violates profile warmup/sample floor")
        else:
            non_completed_count += 1
            if st == "CANCELLED":
                has_cancelled = True

        if res["suite"] == "gpu":
            if res["backend"] != "vulkan_ouncevk":
                raise ValueError(f"GPU subtest {tid} must use vulkan_ouncevk backend")
            if st == "COMPLETED":
                if res["workload_mode"] == "offscreen_draw_submission":
                    if res["timing_method"] != "cpu_submission":
                        raise ValueError(f"{tid} must use cpu_submission")
                elif res["timing_method"] not in {"vk_timestamp", "wall_clock_fence"}:
                    raise ValueError(f"{tid} invalid GPU timing_method {res['timing_method']!r}")
                if res["timing_method"] == "vk_timestamp":
                    if not isinstance(vc, dict):
                        raise ValueError(f"{tid} uses vk_timestamp without vulkan_capabilities")
                    ts_key = "graphics_timestamps_supported" if res["workload_mode"] == "offscreen_graphics" else "timestamps_supported"
                    if not vc.get(ts_key):
                        raise ValueError(f"{tid} uses vk_timestamp when {ts_key}=false")

    run_status = str(doc["status"])
    host_profile = doc.get("host_profile")
    host_profile_only = (
        doc.get("suite") == "host_profile"
        and isinstance(host_profile, dict)
        and len(results) == 0
        and not doc["errors"]
    )
    if run_status == "completed" and not host_profile_only and (
        completed_count == 0 or non_completed_count > 0
    ):
        raise ValueError("completed run must have >= 1 COMPLETED subtest and zero non-completed subtests")
    if run_status == "partial" and (completed_count == 0 or (non_completed_count == 0 and not doc["errors"])):
        raise ValueError("partial run must have >= 1 COMPLETED subtest and a failure/skip/error")
    if run_status == "failed" and completed_count > 0:
        raise ValueError("failed run cannot have COMPLETED subtests")
    if run_status == "cancelled" and not has_cancelled and not any(
        isinstance(e, dict) and e.get("code") == "CANCELLED" for e in doc["errors"]  # type: ignore[union-attr]
    ):
        raise ValueError("cancelled run must record a CANCELLED subtest or error")


def verify_provenance() -> None:
    deps_path = ROOT / "provenance" / "dependencies.json"
    status_path = ROOT / "provenance" / "release-status.json"
    deps = json.loads(deps_path.read_text(encoding="utf-8"))
    status = json.loads(status_path.read_text(encoding="utf-8"))

    if deps.get("schema_version") != "1.0":
        raise ValueError("provenance/dependencies.json schema_version must be '1.0'")

    glslang_entry = next(
        (d for d in deps.get("dependencies", []) if d.get("name") == "glslang-tools"),
        None,
    )
    if glslang_entry is None:
        raise ValueError("provenance/dependencies.json missing glslang-tools entry")

    digests = glslang_entry.get("shader_digests", {})
    hpp_text = (ROOT / "shaders" / "generated" / "compiled_shaders.hpp").read_text(encoding="utf-8")

    for spv_name, expected_sha in digests.items():
        if spv_name == "catalog_sha256":
            m = re.search(r'kShaderCatalogSha256\s*=\s*"([0-9a-f]{64})"', hpp_text)
            if not m or m.group(1) != expected_sha:
                raise ValueError("catalog_sha256 mismatch between dependencies.json and compiled_shaders.hpp")
            continue
        spv_path = ROOT / "shaders" / "generated" / spv_name
        if not spv_path.is_file():
            raise ValueError(f"Missing precompiled shader: {spv_path}")
        actual_sha = hashlib.sha256(spv_path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f"Shader digest mismatch for {spv_name}: {actual_sha} != {expected_sha}")
        match = re.search(
            rf'\b(k\w+)Sha256\s*=\s*"{expected_sha}";\s*'
            r'inline constexpr std::array<std::uint32_t, (\d+)> \1Words = \{([^}]+)\};',
            hpp_text,
        )
        if not match:
            raise ValueError(f"Missing shader array for {spv_name} in compiled_shaders.hpp")
        word_literal = r"0x[0-9A-Fa-f]{8}U"
        if not re.fullmatch(rf"\s*{word_literal}(?:\s*,\s*{word_literal})*\s*,?\s*", match[3]):
            raise ValueError(f"Invalid embedded SPIR-V initializer for {spv_name}")
        words = [int(word[:-1], 16) for word in re.findall(word_literal, match[3])]
        if len(words) != int(match[2]) or struct.pack(f"<{len(words)}I", *words) != spv_path.read_bytes():
            raise ValueError(f"Embedded SPIR-V words do not match {spv_name}")

    if status.get("schema_version") != "1.0":
        raise ValueError("provenance/release-status.json schema_version must be '1.0'")
    if status.get("release_artifact") != "sdmc:/switch/kaibench/kaibench.nro":
        raise ValueError("provenance/release-status.json release_artifact must be sdmc:/switch/kaibench/kaibench.nro")
    if status.get("writable_data_dir") != "sdmc:/config/kaibench/":
        raise ValueError("provenance/release-status.json writable_data_dir must be sdmc:/config/kaibench/")
    if status.get("host_cross_build", {}).get("nro_path") != "build-ns2/kaibench.nro":
        raise ValueError("provenance/release-status.json host_cross_build.nro_path must be build-ns2/kaibench.nro")
    verified = status.get("hardware_verified")
    if not isinstance(verified, bool):
        raise ValueError("release-status.json hardware_verified must be boolean")
    if verified and status.get("overall_status") == "pending_console_access":
        raise ValueError("Inconsistent release-status.json: pending_console_access cannot set hardware_verified=true")

    gates = status.get("verification_gates", {})
    for hw_gate in (
        "hardware_ns2_native_3x_standard",
        "hardware_handheld_docked_comparison",
    ):
        gate = gates.get(hw_gate)
        if not isinstance(gate, dict):
            raise ValueError(f"release-status.json missing hardware gate: {hw_gate}")
        if verified and hw_gate == "hardware_handheld_docked_comparison" and gate.get("status") == "docked_unavailable":
            reason = gate.get("skip_reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("An unavailable Docked comparison needs a skip_reason")
            continue
        expected_status = "passed" if verified else "pending_console_access"
        if gate.get("status") != expected_status:
            raise ValueError(f"Hardware gate {hw_gate} must be {expected_status} for hardware_verified={verified}")

    native = gates["hardware_ns2_native_3x_standard"]
    runs = native.get("required_runs")
    if not isinstance(runs, int) or runs < 3 or native.get("requires_validated_vulkan") is not True:
        raise ValueError("NS2 native qualification requires at least three Standard runs and validated Vulkan")

    fixtures = status.get("synthetic_fixtures")
    if not isinstance(fixtures, list) or any(
        not isinstance(entry, dict) or entry.get("is_real_hardware") is not False for entry in fixtures
    ):
        raise ValueError("Every synthetic fixture must explicitly set is_real_hardware=false")
    if any(not isinstance(entry.get("path"), str) for entry in fixtures):
        raise ValueError("Each synthetic fixture needs a path")
    catalog = {entry["path"]: entry.get("context") for entry in fixtures}
    expected = {
        path.relative_to(ROOT).as_posix(): json.loads(path.read_text(encoding="utf-8"))["launch_context"]["kind"]
        for path in (ROOT / "docs/verification/fixtures").glob("*.json")
    }
    if len(catalog) != len(fixtures) or catalog != expected:
        raise ValueError("List each top-level report fixture exactly once with its actual launch context")

    ns1_roadmap = status.get("roadmap", {}).get("ns1_compat_hardware_qualification", {})
    if ns1_roadmap.get("status") != "roadmap" or ns1_roadmap.get("required_for_release") is not False:
        raise ValueError("NS1 compatibility hardware qualification must remain a non-release roadmap item")

    print(f"Provenance & SPIR-V digest verification OK ({len(digests) - 1} shaders verified)")


def load_report_schema() -> dict[str, object]:
    schema_path = ROOT / "docs" / "reference" / "report-v1.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if schema.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
        raise ValueError("report-v1.schema.json must declare Draft 2020-12 $schema")
    return schema


def verify_schema_negative_cases(schema: dict[str, object], valid_fixture: dict[str, object]) -> None:
    def expect_reject(label: str, mutator, *, real_report: bool = False) -> None:
        bad = copy.deepcopy(valid_fixture)
        mutator(bad)
        try:
            validate_against_schema(bad, schema, schema)
            validate_draft_202012(bad, schema)
            validate_report_semantics_py(bad, real_report=real_report)
        except ValueError:
            return
        raise AssertionError(f"Negative schema/semantic test did NOT reject: {label}")

    expect_reject("missing required top-level key", lambda d: d.pop("errors"))
    expect_reject("invalid profile", lambda d: d.__setitem__("profile", "ultra"))
    expect_reject("non-canonical unit", lambda d: d["results"][0]["metrics"].__setitem__("unit", "bogus"))
    expect_reject("OK probe with null value", lambda d: d["probes"]["cpu_clock_hz"].__setitem__("value", None))
    expect_reject("COMPLETED with null median", lambda d: d["results"][0]["metrics"].__setitem__("median_value", None))
    expect_reject("duplicate test_id", lambda d: d["results"].append(copy.deepcopy(d["results"][0])))
    expect_reject("environment_changed=true with comparable=true", lambda d: d["environment"].__setitem__("environment_changed", True))
    expect_reject("unknown launch_context violation", lambda d: d["probes"]["program_id"].update({"status": "FAILED", "value": None}))
    expect_reject("fixture-* rejected as real report", lambda d: None, real_report=True)
    print("Schema & semantic negative tests OK (9/9 invalid cases rejected)")


def verify_fixtures_and_real_reports() -> None:
    schema = load_report_schema()
    fixtures_dir = ROOT / "docs" / "verification" / "fixtures"
    fixture_files = sorted(fixtures_dir.glob("*.json"))
    if not fixture_files:
        raise ValueError("No JSON v1 fixtures found in docs/verification/fixtures/")

    first_doc: dict[str, object] | None = None
    for path in fixture_files:
        doc = parse_json_strict(path.read_text(encoding="utf-8"), path.name)
        assert isinstance(doc, dict)
        validate_against_schema(doc, schema, schema)
        validate_draft_202012(doc, schema)
        validate_report_semantics_py(doc, real_report=False)
        if first_doc is None:
            first_doc = doc
        print(f"JSON v1 fixture OK (Draft 2020-12 + semantics): {path.relative_to(ROOT)} ({len(doc['results'])} results)")  # type: ignore[arg-type]

    assert first_doc is not None
    verify_schema_negative_cases(schema, first_doc)

    # If host test binary is built, generate and validate a REAL serialized report end-to-end
    for build_dir in ("build-host", "build-host-san"):
        bin_path = ROOT / build_dir / "kaibench_json_v1_tests"
        if bin_path.is_file():
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                tmp_report = pathlib.Path(tf.name)
            try:
                subprocess.run(
                    [str(bin_path), "--dump-real-report", str(tmp_report)],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                real_doc = parse_json_strict(tmp_report.read_text(encoding="utf-8"), str(tmp_report))
                assert isinstance(real_doc, dict)
                validate_against_schema(real_doc, schema, schema)
                validate_draft_202012(real_doc, schema)
                validate_report_semantics_py(real_doc, real_report=True)
                print(
                    f"Real serialized report OK (Draft 2020-12 + strict semantics via {build_dir}): "
                    f"{real_doc['run_id']} ({len(real_doc['results'])} results)"  # type: ignore[arg-type]
                )
            finally:
                tmp_report.unlink(missing_ok=True)
            break


def verify_screenshot_manifest_if_present() -> None:
    manifest_path = ROOT / "docs" / "verification" / "screenshots" / "manifest.json"
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_inputs_sha = manifest.get("renderer_inputs_sha256")
    if expected_inputs_sha:
        input_files: list[pathlib.Path] = []
        ui_dir = ROOT / "src" / "ui"
        if ui_dir.is_dir():
            input_files.extend(p for p in ui_dir.rglob("*") if p.is_file())
        for rel in ("design/overview.svg", "design/overview.png", "tests/visual_parity_tests.cpp"):
            p = ROOT / rel
            if p.is_file():
                input_files.append(p)
        h = hashlib.sha256()
        for p in sorted(set(input_files), key=lambda x: x.relative_to(ROOT).as_posix()):
            rel_posix = p.relative_to(ROOT).as_posix()
            data = p.read_bytes()
            h.update(f"{rel_posix}\n{len(data)}\n".encode("utf-8"))
            h.update(data)
        actual_inputs_sha = h.hexdigest()
        if actual_inputs_sha != expected_inputs_sha:
            raise ValueError(
                f"Stale screenshot manifest: renderer_inputs_sha256 {actual_inputs_sha} != {expected_inputs_sha}"
            )

    files_meta = manifest.get("files", manifest.get("screenshots", {}))
    if isinstance(files_meta, dict):
        for rel_name, info in files_meta.items():
            png_path = (ROOT / "docs" / "verification" / "screenshots" / rel_name)
            if not png_path.is_file():
                raise ValueError(f"Missing screenshot listed in manifest.json: {rel_name}")
            raw = png_path.read_bytes()
            if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[12:16] != b"IHDR":
                raise ValueError(f"Invalid PNG header in {rel_name}")
            width, height = struct.unpack(">II", raw[16:24])
            if isinstance(info, dict):
                if "sha256" in info and hashlib.sha256(raw).hexdigest() != info["sha256"]:
                    raise ValueError(f"Screenshot SHA-256 mismatch for {rel_name}")
                if "width" in info and width != info["width"]:
                    raise ValueError(f"Screenshot width mismatch for {rel_name}: {width} != {info['width']}")
                if "height" in info and height != info["height"]:
                    raise ValueError(f"Screenshot height mismatch for {rel_name}: {height} != {info['height']}")
    print("Screenshot manifest freshness OK")


def verify_docs_and_assets() -> None:
    required_files = [
        "design/overview.png",
        "LICENSE",
        "assets/icon.jpg",
        "assets/fonts/NotoSans-Latin-Subset.ttf",
        "assets/fonts/NotoSansThai-Subset.ttf",
        "assets/fonts/OFL-1.1.txt",
        "docs/images/icon.png",
        "docs/images/overview-dark.png",
        "THIRD_PARTY_LICENSES.md",
        "README.md",
        "AGENTS.md",
        "docs/verification/visual-parity.md",
        "docs/verification/hardware-acceptance.md",
        "docs/verification/screenshots/01_overview_idle_1280x720.png",
        "docs/verification/screenshots/02_overview_docked_1920x1080.png",
        "docs/user-guide.md",
        "docs/explanation/benchmark-methodology.md",
        "docs/reference/json-schema-v1.md",
        "scripts/kaibench_compare.py",
        "docs/reference/report-v1.schema.json",
    ]
    for rel in required_files:
        p = ROOT / rel
        if not p.is_file() or p.stat().st_size == 0:
            raise ValueError(f"Missing or empty required file: {rel}")
    verify_screenshot_manifest_if_present()
    print(f"Docs & reference assets OK ({len(required_files)} files verified)")


def verify_compare_cli() -> None:
    cli = ROOT / "scripts" / "kaibench_compare.py"
    f_ns2 = ROOT / "docs" / "verification" / "fixtures" / "sample_ns2_native_standard.fixture.json"
    f_ns1 = ROOT / "docs" / "verification" / "fixtures" / "sample_ns1_compat_partial.fixture.json"
    f_sto = ROOT / "docs" / "verification" / "fixtures" / "sample_ns2_storage_standard.fixture.json"

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(cli), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    # 1. Cross-context partial vs standard comparison across text, markdown, and json
    for fmt in ("text", "markdown", "json"):
        proc = run_cli(str(f_ns1), str(f_ns2), "--format", fmt)
        if proc.returncode != 0:
            raise ValueError(f"kaibench_compare.py --format {fmt} failed: {proc.stderr}")
        if fmt == "json":
            out = json.loads(proc.stdout)
            if out["comparable_count"] != 1 or out["publishes_category_score"] is not False:
                raise ValueError(f"Unexpected JSON summary counts: {out}")
            by_id = {item["test_id"]: item for item in out["items"]}
            if by_id["cpu.neon.single"]["status"] != "comparable":
                raise ValueError("cpu.neon.single must be comparable across fixtures")
            if by_id["gpu.compute.fp32.fma"]["status"] != "missing_in_candidate":
                raise ValueError("gpu.compute.fp32.fma expected missing_in_candidate")
        else:
            if "cpu.neon.single" not in proc.stdout or "INCOMPARABLE" not in proc.stdout:
                raise ValueError(f"Missing expected output markers in {fmt} output")

    # 2. Regression gate (higher-is-better MiB/s + lower-is-better ns + storage_meta mismatch)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        sto_base = json.loads(f_sto.read_text(encoding="utf-8"))
        sto_cand = json.loads(f_sto.read_text(encoding="utf-8"))
        sto_cand["run_id"] = "fixture-synth-ns2-storage-0002"
        # Regress sequential read by 12.5% (640 -> 560 MiB/s)
        sto_cand["results"][0]["metrics"]["median_value"] = 560.0
        # Mismatch fsync on random 4K read -> must become INCOMPARABLE with null delta
        sto_cand["results"][1]["storage_meta"]["fsync"] = True

        p_base = tmp_dir / "base.json"
        p_cand = tmp_dir / "cand.json"
        p_base.write_text(json.dumps(sto_base), encoding="utf-8")
        p_cand.write_text(json.dumps(sto_cand), encoding="utf-8")

        fail_proc = run_cli(str(p_base), str(p_cand), "--format", "json", "--fail-on-regression-pct", "5.0")
        if fail_proc.returncode != 1:
            raise ValueError(f"Expected exit code 1 on 12.5% throughput regression, got {fail_proc.returncode}")
        fail_doc = json.loads(fail_proc.stdout)
        items = {item["test_id"]: item for item in fail_doc["items"]}
        if not items["storage.seq.read"]["regressed"]:
            raise ValueError("storage.seq.read should be flagged regressed")
        if items["storage.rand.read_4k"]["status"] != "incomparable" or items["storage.rand.read_4k"]["speedup_ratio"] is not None:
            raise ValueError("Mismatched storage_meta.fsync must be incomparable with null ratio")
        if items["storage.seq.write"]["status"] != "incomparable":
            raise ValueError("SKIPPED_INSUFFICIENT_STORAGE must be incomparable")

        pass_proc = run_cli(str(p_base), str(p_cand), "--fail-on-regression-pct", "15.0")
        if pass_proc.returncode != 0:
            raise ValueError(f"Expected exit code 0 within 15% threshold, got {pass_proc.returncode}")

        # Lower-is-better latency regression check (72.4 ns -> 90.5 ns = +25% regression)
        lat_base = json.loads(f_ns2.read_text(encoding="utf-8"))
        lat_cand = json.loads(f_ns2.read_text(encoding="utf-8"))
        lat_cand["run_id"] = "fixture-synth-ns2-native-0002"
        lat_cand["results"][1]["metrics"]["median_value"] = 90.5
        # Timing method mismatch on GPU -> incomparable
        lat_cand["results"][2]["timing_method"] = "wall_clock_fence"
        p_lb = tmp_dir / "lat_base.json"
        p_lc = tmp_dir / "lat_cand.json"
        p_lb.write_text(json.dumps(lat_base), encoding="utf-8")
        p_lc.write_text(json.dumps(lat_cand), encoding="utf-8")
        lat_proc = run_cli(str(p_lb), str(p_lc), "--format", "json", "--fail-on-regression-pct", "10.0")
        if lat_proc.returncode != 1:
            raise ValueError(f"Expected exit code 1 on latency regression, got {lat_proc.returncode}")
        lat_items = {item["test_id"]: item for item in json.loads(lat_proc.stdout)["items"]}
        if not lat_items["mem.latency.16m"]["regressed"]:
            raise ValueError("mem.latency.16m latency increase must trigger regression")
        if lat_items["gpu.graphics.pbr"]["status"] != "incomparable":
            raise ValueError("vk_timestamp vs wall_clock_fence must be incomparable")

        # Stress preset mismatch & SKIPPED_THERMAL_SENSOR_UNAVAILABLE comparability check
        st_base = json.loads(f_ns2.read_text(encoding="utf-8"))
        st_cand = json.loads(f_ns2.read_text(encoding="utf-8"))
        st_base["suite"] = "stress"
        st_cand["suite"] = "stress"
        st_cand["run_id"] = "fixture-synth-ns2-stress-0002"
        st_base["results"][0]["stress_meta"] = {"preset_seconds": 300, "thermal_sensor_monitored": True}
        st_cand["results"][0]["stress_meta"] = {"preset_seconds": 600, "thermal_sensor_monitored": True}
        st_cand["results"][2]["status"] = "SKIPPED_THERMAL_SENSOR_UNAVAILABLE"
        st_cand["results"][2]["comparable"] = False
        st_cand["results"][2]["metrics"]["median_value"] = None
        p_sb = tmp_dir / "stress_base.json"
        p_sc = tmp_dir / "stress_cand.json"
        p_sb.write_text(json.dumps(st_base), encoding="utf-8")
        p_sc.write_text(json.dumps(st_cand), encoding="utf-8")
        st_proc = run_cli(str(p_sb), str(p_sc), "--format", "json")
        if st_proc.returncode != 0:
            raise ValueError(f"Expected exit code 0 on stress comparison, got {st_proc.returncode}")
        st_items = {item["test_id"]: item for item in json.loads(st_proc.stdout)["items"]}
        if st_items["cpu.neon.single"]["status"] != "incomparable":
            raise ValueError("Mismatched stress_meta.preset_seconds must be incomparable")
        if st_items["gpu.graphics.pbr"]["status"] != "incomparable":
            raise ValueError("SKIPPED_THERMAL_SENSOR_UNAVAILABLE must be incomparable")

        # 3. Malformed / NaN / bad schema_version must exit with code 2
        bad_nan = tmp_dir / "bad_nan.json"
        bad_nan.write_text('{"schema_version": "1.0", "val": NaN}', encoding="utf-8")
        if run_cli(str(bad_nan), str(p_base)).returncode != 2:
            raise ValueError("NaN JSON literal must fail with exit code 2")

        bad_ver = json.loads(f_ns2.read_text(encoding="utf-8"))
        bad_ver["schema_version"] = "2.0"
        p_bad_ver = tmp_dir / "bad_ver.json"
        p_bad_ver.write_text(json.dumps(bad_ver), encoding="utf-8")
        if run_cli(str(p_bad_ver), str(f_ns2)).returncode != 2:
            raise ValueError("Unsupported schema_version must fail with exit code 2")

        bad_unit = copy.deepcopy(sto_base)
        bad_unit["results"][0]["metrics"]["unit"] = "Hz"
        invalid = tmp_dir / "invalid.json"
        for name, report in (
            ("missing inferences", {k: v for k, v in sto_base.items() if k != "inferences"}),
            ("non-array inferences", {**sto_base, "inferences": {}}),
            ("probe unit used as a result unit", bad_unit),
        ):
            invalid.write_text(json.dumps(report), encoding="utf-8")
            if run_cli(str(invalid), str(p_base)).returncode != 2:
                raise ValueError(f"{name} must fail with exit code 2")

    print("kaibench_compare.py CLI & regression gate checks OK")


def verify_compare_parity() -> None:
    """Shared vectors must agree across Python compare, the schema, and cases.txt."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "kaibench_compare", ROOT / "scripts" / "kaibench_compare.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError("Unable to load scripts/kaibench_compare.py")
    compare_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare_mod)

    schema = load_report_schema()
    required = set(schema["required"])
    units = set(schema["$defs"]["AggregatedMetrics"]["properties"]["unit"]["enum"])
    if compare_mod.REQUIRED_TOP_LEVEL_KEYS != required:
        raise ValueError("Desktop comparison required fields differ from report-v1.schema.json")
    if compare_mod.CANONICAL_UNITS != units or CANONICAL_RESULT_UNITS != units:
        raise ValueError("Result units differ from report-v1.schema.json")

    parity = ROOT / "docs" / "verification" / "fixtures" / "parity"
    cases_path = parity / "cases.txt"
    lines = [ln for ln in cases_path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 8:
        raise ValueError("parity/cases.txt must list the shared comparison vectors")

    observations = [
        line.split("\t")
        for line in (parity / "host-observations.tsv").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    for line in lines:
        case_id, base_name, cand_name, exp_class, partial, differs, intentional, item_spec = line.split(" ", 7)
        base_doc = json.loads((parity / base_name).read_text(encoding="utf-8"))
        cand_doc = json.loads((parity / cand_name).read_text(encoding="utf-8"))
        validate_against_schema(base_doc, schema, schema)
        validate_draft_202012(base_doc, schema)
        validate_against_schema(cand_doc, schema, schema)
        validate_draft_202012(cand_doc, schema)
        validate_report_semantics_py(base_doc, real_report=False)
        validate_report_semantics_py(cand_doc, real_report=False)
        compared = compare_mod.compare_reports(base_doc, cand_doc, fail_on_regression_pct=0.0)
        ctx = compared["context"]
        host = next(item for item in ctx["env_items"] if item["label"] == "Host Program ID")
        got_items = {item["test_id"]: item["status"] for item in compared["items"]}
        item_specs = item_spec.split(",")
        expect_items = dict(part.split("=", 1) for part in item_specs if part != "*")
        if ctx["experiment_class"] != exp_class:
            raise ValueError(f"{case_id}: experiment class {ctx['experiment_class']} != {exp_class}")
        if bool(ctx["has_partial_or_cancelled_run"]) != bool(int(partial)):
            raise ValueError(f"{case_id}: partial flag mismatch")
        if bool(host["differs"]) != bool(int(differs)) or bool(host["intentional_axis"]) != bool(int(intentional)):
            raise ValueError(f"{case_id}: host identity axis mismatch")
        if "*" in item_specs:
            got_items = {key: got_items.get(key) for key in expect_items}
        if got_items != expect_items:
            raise ValueError(f"{case_id}: item statuses {got_items} != {expect_items}")

        for case, key, status, va, vb, sa, sb, differs, *notes in observations:
            if case != case_id:
                continue
            row = next(item for item in compared["items"] if item["test_id"] == f"host_profile.{key}")
            actual = (
                row["status"], row["observed_baseline"], row["observed_candidate"],
                row["observation_status_baseline"], row["observation_status_candidate"],
                row["observation_differs"], next(iter(row["mismatch_reasons"]), row["observation_note"]),
            )
            expected = (status, va, vb, sa, sb, {"-": None, "true": True, "false": False}[differs],
                        notes[0] if notes else "")
            if actual != expected:
                raise ValueError(f"{case_id} {key}: {actual} != {expected}")
            if (row["direction"] != "neutral" or row["speedup_ratio"] is not None or
                    row["normalized_gain_percent"] is not None or row["regressed"]):
                raise ValueError(f"{case_id} {key}: resource observation treated as a benchmark")
        if case_id.startswith("host_allocation_"):
            if compared["regression_count"] or compared["regression_failed"]:
                raise ValueError(f"{case_id}: host observations must not trigger the regression gate")
            for render in (compare_mod.format_text, compare_mod.format_markdown):
                rendered = render(compared)
                for expected in ("536870912", "1073741824", "allocation_failed", "0x8000000000000004"):
                    if expected not in rendered:
                        raise ValueError(f"{case_id}: missing {expected} in {render.__name__}")
    print(f"Shared comparison parity vectors OK ({len(lines)} cases, schema + Python)")


def main() -> int:
    verify_provenance()
    verify_fixtures_and_real_reports()
    verify_docs_and_assets()
    verify_compare_cli()
    verify_compare_parity()
    return 0


if __name__ == "__main__":
    sys.exit(main())
