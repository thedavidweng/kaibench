#!/usr/bin/env python3
"""Offline JSON Schema v1 comparison and CI regression gate for KaiBench reports."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

EXIT_OK = 0
EXIT_REGRESSION = 1
EXIT_ERROR = 2

REQUIRED_TOP_LEVEL_KEYS = {
    "schema_version",
    "run_id",
    "suite",
    "profile",
    "status",
    "created_at_utc",
    "created_at_epoch_s",
    "started_at_ns",
    "finished_at_ns",
    "build_info",
    "environment",
    "launch_context",
    "probes",
    "results",
    "inferences",
    "errors",
}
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
CANONICAL_UNITS = {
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
LOWER_IS_BETTER_UNITS = {"ns"}


class SchemaValidationError(ValueError):
    """Raised when a report file violates KaiBench JSON Schema v1.0."""


def _reject_nonfinite_constant(token: str) -> Any:
    raise SchemaValidationError(f"Disallowed non-finite JSON literal: {token}")


def _check_finite_numbers(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise SchemaValidationError(f"Non-finite float at {path}: {obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_numbers(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_finite_numbers(item, f"{path}[{idx}]")


def load_and_validate_report(path: pathlib.Path) -> dict[str, Any]:
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SchemaValidationError(f"Cannot read {path}: {exc}") from exc

    try:
        doc = json.loads(raw_text, parse_constant=_reject_nonfinite_constant)
    except SchemaValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Malformed JSON in {path}: {exc}") from exc

    if not isinstance(doc, dict):
        raise SchemaValidationError(f"{path}: top-level JSON value must be an object")

    _check_finite_numbers(doc)

    ver = doc.get("schema_version")
    if ver != "1.0":
        raise SchemaValidationError(f"{path}: unsupported schema_version {ver!r} (expected '1.0')")

    missing = sorted(REQUIRED_TOP_LEVEL_KEYS - set(doc.keys()))
    if missing:
        raise SchemaValidationError(f"{path}: missing required top-level keys: {missing}")

    if not isinstance(doc["run_id"], str) or not doc["run_id"]:
        raise SchemaValidationError(f"{path}: run_id must be a non-empty string")
    if doc["profile"] not in VALID_PROFILES:
        raise SchemaValidationError(f"{path}: invalid profile {doc['profile']!r}")
    if doc["status"] not in VALID_RUN_STATUSES:
        raise SchemaValidationError(f"{path}: invalid run status {doc['status']!r}")

    for obj_key in ("build_info", "environment", "launch_context", "probes"):
        if not isinstance(doc[obj_key], dict):
            raise SchemaValidationError(f"{path}: '{obj_key}' must be an object")
    for arr_key in ("results", "inferences", "errors"):
        if not isinstance(doc[arr_key], list):
            raise SchemaValidationError(f"{path}: '{arr_key}' must be an array")

    lc_kind = doc["launch_context"].get("kind")
    if lc_kind not in VALID_LAUNCH_CONTEXTS:
        raise SchemaValidationError(f"{path}: invalid launch_context.kind {lc_kind!r}")

    for i, res in enumerate(doc["results"]):
        if not isinstance(res, dict):
            raise SchemaValidationError(f"{path}: results[{i}] must be an object")
        if not isinstance(res.get("test_id"), str) or not res["test_id"]:
            raise SchemaValidationError(f"{path}: results[{i}].test_id must be a non-empty string")
        st = res.get("status")
        if st not in VALID_SUBTEST_STATUSES:
            raise SchemaValidationError(f"{path}: results[{i}] invalid status {st!r}")
        metrics = res.get("metrics")
        if not isinstance(metrics, dict):
            raise SchemaValidationError(f"{path}: results[{i}].metrics must be an object")
        unit = metrics.get("unit")
        if not isinstance(unit, str) or unit not in CANONICAL_UNITS:
            raise SchemaValidationError(f"{path}: results[{i}] non-canonical unit {unit!r}")

    return doc


def _probe_ok_val(probes: dict[str, Any], key: str) -> Any:
    entry = probes.get(key)
    if isinstance(entry, dict) and entry.get("status") == "OK":
        return entry.get("value")
    return None


def _fmt_hex64(val: Any) -> str:
    if isinstance(val, int) and val >= 0:
        return f"0x{val:016X}"
    return "Unknown"


def _fmt_mib(val: Any) -> str:
    if isinstance(val, int) and val >= 0:
        mib = val / (1024.0 * 1024.0)
        if mib >= 1024.0:
            return f"{mib / 1024.0:.2f} GiB ({mib:.0f} MiB)"
        return f"{mib:.1f} MiB"
    return "Unknown"


def _fmt_clocks(probes: dict[str, Any]) -> str:
    parts = []
    for tag, key in (("CPU", "cpu_clock_hz"), ("GPU", "gpu_clock_hz"), ("EMC", "emc_clock_hz")):
        hz = _probe_ok_val(probes, key)
        parts.append(f"{tag}:{hz / 1_000_000.0:.2f} MHz" if isinstance(hz, int) else f"{tag}:N/A")
    return " ".join(parts)


def _fmt_driver(probes: dict[str, Any]) -> str:
    if not probes.get("vulkan_available", False):
        return f"Vulkan unavailable ({probes.get('vk_init_result', 0)})"
    vc = probes.get("vulkan_capabilities")
    if isinstance(vc, dict):
        name = vc.get("driver_name") or "OunceVK"
        info = vc.get("driver_info") or ""
        ver = vc.get("driver_version", 0)
        dev = vc.get("device_name") or ""
        s = f"{name} {info}".strip() + f" v{ver}"
        if dev:
            s += f" ({dev})"
        return s
    return probes.get("vk_device_name") or "OunceVK active"


def _fmt_sdk(bi: dict[str, Any]) -> str:
    s = f"{bi.get('app_version', '')} / {bi.get('compiler', '')}"
    opt = bi.get("optimization_flags")
    if opt:
        s += f" / {opt}"
    shd = bi.get("shader_catalog_digest")
    if isinstance(shd, str) and shd:
        s += f" / shd:{shd[:8]}"
    return s


def _fmt_fw(env: dict[str, Any], probes: dict[str, Any]) -> str:
    fw = env.get("firmware_version") or _probe_ok_val(probes, "firmware_version") or "Unknown"
    hos = env.get("hos_version")
    if hos and hos != fw:
        fw = f"{fw} (HOS {hos})"
    return str(fw)


def _observed_program_id(report: dict[str, Any]) -> str | None:
    profile = report.get("host_profile")
    value = profile.get("program_id") if isinstance(profile, dict) else None
    if isinstance(value, str):
        return "0x" + value[2:].upper()
    value = _probe_ok_val(report.get("probes", {}), "program_id")
    return _fmt_hex64(value) if value is not None else None


def _build_context(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    env_items: list[dict[str, Any]] = []
    intentional: list[str] = []
    uncontrolled: list[str] = []

    def add_item(
        label: str,
        v_base: str,
        v_cand: str,
        is_intentional: bool,
        uncontrolled_if_diff: bool,
        recorded_diff: bool = False,
    ) -> None:
        differs = recorded_diff or (v_base != v_cand)
        item = {
            "label": label,
            "baseline": v_base,
            "candidate": v_cand,
            "differs": differs,
            "intentional_axis": differs and is_intentional,
            "uncontrolled_diff": differs and uncontrolled_if_diff,
        }
        env_items.append(item)
        if differs:
            if is_intentional:
                intentional.append(label)
            if uncontrolled_if_diff:
                uncontrolled.append(label)

    p_b, p_c = base["probes"], cand["probes"]
    e_b, e_c = base["environment"], cand["environment"]

    pid_b = _observed_program_id(base)
    pid_c = _observed_program_id(cand)
    known_hosts = (pid_b is not None) and (pid_c is not None)
    add_item("Host Program ID", pid_b or _fmt_hex64(None), pid_c or _fmt_hex64(None), known_hosts, not known_hosts)
    add_item(
        "Launch Context",
        str(base["launch_context"].get("kind", "unknown")),
        str(cand["launch_context"].get("kind", "unknown")),
        True,
        False,
    )
    add_item(
        "Mode / Perf",
        f"{e_b.get('operation_mode', 'unknown')}/{e_b.get('performance_mode', 'unknown')}",
        f"{e_c.get('operation_mode', 'unknown')}/{e_c.get('performance_mode', 'unknown')}",
        True,
        False,
    )
    add_item("Firmware / HOS", _fmt_fw(e_b, p_b), _fmt_fw(e_c, p_c), False, True)

    vc_b = p_b.get("vulkan_capabilities")
    vc_c = p_c.get("vulkan_capabilities")
    diff_drv = (
        isinstance(vc_b, dict)
        and isinstance(vc_c, dict)
        and vc_b.get("driver_version") != vc_c.get("driver_version")
    )
    add_item("Driver / GPU", _fmt_driver(p_b), _fmt_driver(p_c), False, True, diff_drv)
    add_item(
        "SDK / Build",
        _fmt_sdk(base["build_info"]),
        _fmt_sdk(cand["build_info"]),
        False,
        True,
        base["build_info"] != cand["build_info"],
    )
    add_item("Clocks", _fmt_clocks(p_b), _fmt_clocks(p_c), False, True)
    add_item(
        "Allowed CPU mask",
        _fmt_hex64(_probe_ok_val(p_b, "allowed_core_mask")),
        _fmt_hex64(_probe_ok_val(p_c, "allowed_core_mask")),
        True,
        False,
    )
    add_item(
        "Process memory budget",
        _fmt_mib(_probe_ok_val(p_b, "total_memory_bytes")),
        _fmt_mib(_probe_ok_val(p_c, "total_memory_bytes")),
        True,
        False,
    )
    t_b = _probe_ok_val(p_b, "soc_temp_mc")
    t_c = _probe_ok_val(p_c, "soc_temp_mc")
    add_item(
        "SoC temperature",
        f"{t_b / 1000.0:.1f} C ({t_b} mC)" if isinstance(t_b, int) else "Unknown",
        f"{t_c / 1000.0:.1f} C ({t_c} mC)" if isinstance(t_c, int) else "Unknown",
        False,
        True,
    )
    add_item(
        "Profile / Status",
        f"{base['profile']} ({base['status']})",
        f"{cand['profile']} ({cand['status']})",
        False,
        False,
    )

    if e_b.get("environment_changed") or e_c.get("environment_changed"):
        uncontrolled.append("environment_changed")

    if intentional and uncontrolled:
        exp_class = "cross_context_with_uncontrolled_diffs"
    elif intentional:
        exp_class = "intentional_cross_context"
    elif uncontrolled:
        exp_class = "uncontrolled_differences"
    else:
        exp_class = "controlled"

    return {
        "experiment_class": exp_class,
        "has_partial_or_cancelled_run": base["status"] != "completed" or cand["status"] != "completed",
        "intentional_axes": intentional,
        "uncontrolled_diffs": uncontrolled,
        "env_items": env_items,
    }


def _collect_mismatch_reasons(
    base_rep: dict[str, Any],
    cand_rep: dict[str, Any],
    rb: dict[str, Any],
    rc: dict[str, Any],
) -> list[str]:
    reasons: list[str] = []
    if base_rep["environment"].get("environment_changed"):
        reasons.append("environment_changed in baseline")
    if cand_rep["environment"].get("environment_changed"):
        reasons.append("environment_changed in candidate")

    sb = rb.get("status", "FAILED")
    sc = rc.get("status", "FAILED")
    if sb != "COMPLETED":
        reasons.append(f"baseline status: {sb}")
    if sc != "COMPLETED":
        reasons.append(f"candidate status: {sc}")
    if sb == "COMPLETED" and rb.get("comparable") is not True:
        reasons.append("baseline marked non-comparable")
    if sc == "COMPLETED" and rc.get("comparable") is not True:
        reasons.append("candidate marked non-comparable")

    for field in (
        "workload_version",
        "dataset_digest",
        "resolution",
        "precision",
        "backend",
        "timing_method",
        "profile",
    ):
        vb = rb.get(field)
        vc = rc.get(field)
        if vb != vc:
            if field == "dataset_digest":
                reasons.append("dataset_digest")
            else:
                reasons.append(f"{field} ({vb if vb is not None else 'none'} vs {vc if vc is not None else 'none'})")

    wmb = rb.get("workload_mode", "")
    wmc = rc.get("workload_mode", "")
    tcb = rb.get("thread_count", 1)
    tcc = rc.get("thread_count", 1)
    if wmb != wmc:
        reasons.append(f"workload_mode ({wmb} vs {wmc})")
    elif wmb != "max_permitted_cores" and tcb != tcc:
        reasons.append(f"thread_count ({tcb}T vs {tcc}T)")

    mb = rb.get("metrics", {})
    mc = rc.get("metrics", {})
    ub, wub = mb.get("unit", ""), mb.get("work_unit", "")
    uc, wuc = mc.get("unit", ""), mc.get("work_unit", "")
    if ub != uc or wub != wuc:
        reasons.append(f"measurement_definition ({ub}/{wub} vs {uc}/{wuc})")

    mmb, mmc = rb.get("memory_meta"), rc.get("memory_meta")
    if isinstance(mmb, dict) != isinstance(mmc, dict):
        reasons.append("memory_meta presence")
    elif isinstance(mmb, dict) and isinstance(mmc, dict):
        if (
            mmb.get("working_set_bytes") != mmc.get("working_set_bytes")
            or mmb.get("access_pattern") != mmc.get("access_pattern")
        ):
            reasons.append("memory working_set/access_pattern")

    gmb, gmc = rb.get("graphics_meta"), rc.get("graphics_meta")
    if isinstance(gmb, dict) != isinstance(gmc, dict):
        reasons.append("graphics_meta presence")
    elif isinstance(gmb, dict) and isinstance(gmc, dict):
        for gf in (
            "width",
            "height",
            "sample_count_msaa",
            "color_format",
            "depth_format",
            "presentation_mode",
            "fps_basis",
            "vertex_shader_sha256",
            "fragment_shader_sha256",
        ):
            if gmb.get(gf) != gmc.get(gf):
                reasons.append("graphics target definition")
                break

    smb, smc = rb.get("storage_meta"), rc.get("storage_meta")
    if isinstance(smb, dict) != isinstance(smc, dict):
        reasons.append("storage_meta presence")
    elif isinstance(smb, dict) and isinstance(smc, dict):
        if smb.get("io_path") != smc.get("io_path"):
            reasons.append(f"storage io_path ({smb.get('io_path')} vs {smc.get('io_path')})")
        if bool(smb.get("fsync", False)) != bool(smc.get("fsync", False)) or bool(
            smb.get("presized", False)
        ) != bool(smc.get("presized", False)):
            reasons.append("storage fsync/presized semantics")
        if smb.get("block_size_bytes") != smc.get("block_size_bytes") or smb.get(
            "dataset_bytes"
        ) != smc.get("dataset_bytes"):
            reasons.append("storage block_size/dataset_bytes")

    stmb, stmc = rb.get("stress_meta"), rc.get("stress_meta")
    if isinstance(stmb, dict) != isinstance(stmc, dict):
        reasons.append("stress_meta presence")
    elif isinstance(stmb, dict) and isinstance(stmc, dict):
        if stmb.get("preset_seconds") != stmc.get("preset_seconds"):
            reasons.append("stress preset duration")
        if bool(stmb.get("thermal_sensor_monitored", False)) != bool(
            stmc.get("thermal_sensor_monitored", False)
        ):
            reasons.append("stress thermal sensor monitoring")

    def _invalid_affinity(result: dict[str, Any]) -> bool:
        affinity = result.get("affinity")
        if not isinstance(affinity, dict):
            return False
        if affinity.get("error"):
            return True
        return bool(affinity.get("pin_requested")) and not bool(affinity.get("pin_succeeded"))

    if _invalid_affinity(rb) or _invalid_affinity(rc):
        reasons.append("invalid affinity")

    return reasons


def _known_generation(generation: object) -> bool:
    return generation in {"ns1", "ns2"}


_KNOWN_CAPABILITY = {
    "ok",
    "not_tested",
    "unsupported",
    "unavailable",
    "failed",
    "cancelled",
    "integrity_failed",
}


def _as_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _observed_probe(probe: object) -> tuple[int | None, str]:
    probe = _object(probe)
    status = str(probe.get("status", "UNAVAILABLE")).lower()
    return (_as_int(probe.get("value")) if status == "ok" else None, status)


def _hen_observation(identity: str) -> str:
    if identity.startswith("pid=") and " protocol=" in identity:
        return "kaihen protocol=" + identity.split(" protocol=", 1)[1].split(" ", 1)[0]
    return identity


def _largest_tested_allocation(cap: dict[str, Any]) -> int | None:
    verified = _as_int(cap.get("largest_verified_bytes"))
    if verified is not None:
        return verified
    return _as_int(cap.get("mapped_bytes")) if cap.get("status") == "ok" else None


def _host_row(
    test_id: str, name: str, unit: str, status: str, reason: str,
    left: str = "", right: str = "", status_a: str = "", status_b: str = "",
    note: str = "",
) -> dict[str, Any]:
    numeric = unit not in {"id", "status", "bitmask", "profile"}
    return {
        "test_id": test_id,
        "display_name": name,
        "suite": "host_profile",
        "unit": unit,
        "direction": "neutral",
        "status": status,
        "baseline_median": int(left) if numeric and left else None,
        "candidate_median": int(right) if numeric and right else None,
        "baseline_cv_percent": None,
        "candidate_cv_percent": None,
        "signed_delta": None,
        "speedup_ratio": None,
        "raw_percent_delta": None,
        "normalized_gain_percent": None,
        "regression_percent": None,
        "regressed": False,
        "mismatch_reasons": [reason] if reason else [],
        "observed_baseline": left,
        "observed_candidate": right,
        "observation_status_baseline": status_a,
        "observation_status_candidate": status_b,
        "observation_differs": (
            (status_a != status_b if unit == "status" else left != right)
            if status == "comparable" else None
        ),
        "observation_note": note,
    }


def _host_profile_items(
    base_rep: dict[str, Any], cand_rep: dict[str, Any]
) -> tuple[list[dict[str, Any]], int, int, int]:
    base = base_rep.get("host_profile")
    cand = cand_rep.get("host_profile")
    has_base = isinstance(base, dict)
    has_cand = isinstance(cand, dict)
    if not has_base and not has_cand:
        return [], 0, 0, 0
    if has_base != has_cand:
        status = "missing_in_candidate" if has_base else "missing_in_baseline"
        return [_host_row("host_profile", "Host Profile", "profile", status, "missing profile")], 0, 0, 1

    assert isinstance(base, dict) and isinstance(cand, dict)
    rows: list[dict[str, Any]] = []

    def add_row(
        key: str, name: str, unit: str, left: str, right: str, sa: str, sb: str,
        reason: str = "", note: str = "",
    ) -> None:
        rows.append(_host_row(f"host_profile.{key}", name, unit,
                              "incomparable" if reason else "comparable", reason, left, right, sa, sb, note))

    def text(
        key: str, name: str, left: str, right: str, sa: str, sb: str,
        reason: str = "", note: str = "",
    ) -> None:
        if not reason and (sa != "ok" or sb != "ok" or left in {"", "unknown"} or right in {"", "unknown"}):
            reason = "unknown probe"
        add_row(key, name, "id", left, right, sa, sb, reason, note)

    def state(key: str, name: str, sa: str, sb: str) -> None:
        reason = "" if sa in _KNOWN_CAPABILITY and sb in _KNOWN_CAPABILITY else "unknown probe"
        add_row(key, name, "status", "", "", sa, sb, reason)

    def measure(
        key: str, name: str, unit: str, left: int | None, right: int | None, sa: str, sb: str,
        reason: str = "", note: str = "",
    ) -> None:
        if not reason and (left is None or right is None):
            reason = "unknown probe"
        if unit == "bitmask":
            if left is not None and right is not None and left != right:
                note = f"-{left & ~right:#018X} +{right & ~left:#018X}".replace("0X", "0x")
            display = lambda value: f"0x{value:016X}" if value is not None else ""
        else:
            display = lambda value: str(value) if value is not None else ""
        add_row(key, name, unit, display(left), display(right), sa, sb, reason, note)

    program_a, program_b = _observed_program_id(base_rep), _observed_program_id(cand_rep)
    text("program_id", "Program ID", program_a or "", program_b or "",
         "ok" if program_a else "unknown", "ok" if program_b else "unknown")
    for key, field, status, name in (
        ("title_name", "title_name", "title_identity_status", "Title"),
        ("application_version", "application_version", "application_version_status", "Application version"),
        ("launch_context", "launch_context", "launch_context_status", "Launch context"),
        ("hos_version", "hos_version", "hos_version_status", "HOS version"),
        ("hen_identity", "hen_identity", "hen_identity_status", "HEN identity"),
        ("loader_identity", "loader_identity", "loader_identity_status", "Loader identity"),
        ("kaibench_build", "kaibench_build_version", "kaibench_build_status", "KaiBench build"),
    ):
        left, right = str(base.get(field, "unknown")), str(cand.get(field, "unknown"))
        sa, sb = str(base.get(status, "unknown")), str(cand.get(status, "unknown"))
        reason, note = "", ""
        if key == "hen_identity":
            left, right = _hen_observation(left), _hen_observation(right)
            if sa == sb == "ok" and (left == "kaihen") != (right == "kaihen"):
                reason = "different HEN identity detail"
            note = "HEN build unverified"
        text(key, name, left, right, sa, sb, reason, note)
    for field, name in (("donor_modules", "Donor modules"), ("bootstrap_entrypoint", "Bootstrap entrypoint")):
        state(field, name, base.get(f"{field}_status", "not_tested"), cand.get(f"{field}_status", "not_tested"))

    gen_a, gen_b = str(base.get("console_generation", "unknown")), str(cand.get("console_generation", "unknown"))
    known_a, known_b = _known_generation(gen_a), _known_generation(gen_b)
    reason = "generation unknown" if not (known_a and known_b) else "generation mismatch" if gen_a != gen_b else ""
    text("generation", "Generation", gen_a, gen_b, "ok" if known_a else "unknown",
         "ok" if known_b else "unknown", reason)

    def snapshot(stage: str) -> None:
        left, right = _object(base.get(stage)), _object(cand.get(stage))
        prefix, label = ("startup.", "Startup ") if stage == "startup" else ("", "")

        def add_probe(key: str, name: str, unit: str, a: object, b: object) -> None:
            lv, ls = _observed_probe(a)
            rv, rs = _observed_probe(b)
            measure(prefix + key, label + name, unit, lv, rv, ls, rs)

        for key, field, name, unit in (
            ("physical_total", "physical_memory_bytes", "Process memory budget", "bytes"),
            ("physical_used", "physical_memory_used_bytes", "Process memory used", "bytes"),
            ("physical_remaining", "physical_memory_remaining_bytes", "Process memory remaining", "bytes"),
            ("non_system_total", "non_system_memory_bytes", "Non-system memory budget", "bytes"),
            ("non_system_used", "non_system_memory_used_bytes", "Non-system memory used", "bytes"),
            ("heap_override", "heap_override_bytes", "Heap override", "bytes"),
            ("allocator_total", "allocator_total_bytes", "Allocator committed", "bytes"),
            ("allocator_free", "allocator_free_bytes", "Allocator free", "bytes"),
            ("core_count", "core_count", "CPU core count", "count"),
            ("preferred_core", "preferred_core", "Preferred core", "core_id"),
            ("core_mask", "core_mask", "CPU core mask", "bitmask"),
            ("affinity_mask", "affinity_mask", "Thread affinity mask", "bitmask"),
            ("priority_mask", "priority_mask", "Priority mask", "bitmask"),
            ("free_threads", "available_thread_count", "Free threads", "count"),
            ("kernel_resource_limit", "kernel_resource_limit", "Kernel system resource limit", "bytes"),
            ("kernel_resource_used", "kernel_resource_used", "Kernel system resource used", "bytes"),
        ):
            def observation(snap: dict[str, Any]) -> object:
                if field not in snap and key == "physical_remaining":
                    total, _ = _observed_probe(snap.get("physical_memory_bytes"))
                    used, _ = _observed_probe(snap.get("physical_memory_used_bytes"))
                    if total is not None and used is not None and used <= total:
                        return {"value": total - used, "status": "OK"}
                if field not in snap and key == "core_count":
                    mask, _ = _observed_probe(snap.get("core_mask"))
                    if mask is not None:
                        return {"value": mask.bit_count(), "status": "OK"}
                return snap.get(field)

            add_probe(key, name, unit, observation(left), observation(right))

        if stage == "post_init":
            add_probe("kaibench_footprint", "KaiBench footprint", "bytes",
                      base.get("kaibench_footprint_bytes"), cand.get("kaibench_footprint_bytes"))
        for key, name, unit in (
            ("thread", "Thread", "count"),
            ("event", "Event", "count"),
            ("transfer_memory", "Transfer memory", "count"),
            ("session", "Session", "count"),
            ("memory", "Memory", "bytes"),
        ):
            for which in ("limit", "current"):
                add_probe(f"{key}_{which}", f"{name} {which}", unit,
                          _object(left.get(f"{key}_limit")).get(which),
                          _object(right.get(f"{key}_limit")).get(which))

        for region, name in (
            ("address_space", "Process"),
            ("stack", "Stack region"),
            ("alias", "Alias region"),
            ("heap", "Heap region"),
            ("aslr", "ASLR region"),
        ):
            lhs, rhs = _object(left.get(region)), _object(right.get(region))
            process = region == "address_space"
            region_id = "process" if process else region
            ls, rs = str(lhs.get("status", "UNAVAILABLE")).lower(), str(rhs.get("status", "UNAVAILABLE")).lower()
            complete_l, complete_r = ls == "ok" and lhs.get("probe_complete", True), rs == "ok" and rhs.get("probe_complete", True)
            if process:
                measure(prefix + "process_total", label + "Process address space", "bytes",
                        _as_int(lhs.get("total_bytes")) if complete_l else None,
                        _as_int(rhs.get("total_bytes")) if complete_r else None, ls, rs)
            else:
                measure(prefix + region_id + "_size", label + name + " size", "bytes",
                        _as_int(lhs.get("size")), _as_int(rhs.get("size")), ls, rs)
            for key, title, field, unit in (
                (region_id + "_mapped", "mapped", "mapped_bytes", "bytes"),
                (region_id + "_unmapped", "unmapped", "unmapped_bytes", "bytes"),
                ("largest_unmapped" if process else region_id + "_largest",
                 "largest unmapped", "largest_contiguous_unmapped_bytes", "bytes"),
                ("aligned_free" if process else region_id + "_aligned",
                 "aligned free", "aligned_free_span_bytes", "bytes"),
                (region_id + "_free_spans", "free spans", "unmapped_span_count", "count"),
            ):
                lv = _as_int(lhs.get(field)) if complete_l else None
                rv = _as_int(rhs.get(field)) if complete_r else None
                reason = ""
                if field == "aligned_free_span_bytes" and lv is not None and rv is not None:
                    keys = ("alignment_bytes", "margin_bytes")
                    if not all(k in lhs and k in rhs for k in keys):
                        reason = "alignment or margin unknown"
                    elif any(lhs[k] != rhs[k] for k in keys):
                        reason = "alignment or margin mismatch"
                measure(prefix + key, label + name + " " + title, unit, lv, rv,
                        "incomplete" if ls == "ok" and not complete_l else ls,
                        "incomplete" if rs == "ok" and not complete_r else rs, reason)

    snapshot("post_init")
    snapshot("startup")
    ga, gb = _object(base.get("graphics")), _object(cand.get("graphics"))
    for key, name, field, status in (
        ("gpu_device_local", "GPU device-local capacity", "device_local_bytes", "vulkan_status"),
        ("gpu_device_local_budget", "GPU device-local budget", "device_local_budget_bytes", "memory_budget_status"),
    ):
        sa, sb = ga.get(status, "not_tested"), gb.get(status, "not_tested")
        measure(key, name, "bytes", _as_int(ga.get(field)) if sa == "ok" else None,
                _as_int(gb.get(field)) if sb == "ok" else None, sa, sb)

    ca, cb = _object(base.get("allocation_capability")), _object(cand.get("allocation_capability"))
    sa, sb = ca.get("status", "not_tested"), cb.get("status", "not_tested")
    measure("largest_tested_allocation", "Largest verified allocation", "bytes",
            _largest_tested_allocation(ca), _largest_tested_allocation(cb), sa, sb,
            note="Page readback failed in one or both runs" if "integrity_failed" in (sa, sb) else "")
    for key, name, field in (
        ("largest_reserved_allocation", "Largest allocator reservation", "largest_reserved_bytes"),
        ("allocation_last_attempt", "Last allocation attempt", "last_attempted_bytes"),
        ("allocation_requested_ceiling", "Allocation requested ceiling", "requested_bytes"),
        ("allocation_preflight_ceiling", "Allocation preflight ceiling", "preflight_ceiling_bytes"),
        ("allocation_alignment", "Allocation alignment", "alignment_bytes"),
        ("allocation_safety_reserve", "Allocation safety reserve", "safety_reserve_bytes"),
        ("allocation_pool_reserve", "Allocation alignment pool reserve", "alignment_pool_safety_reserve_bytes"),
    ):
        lv, rv = _as_int(ca.get(field)), _as_int(cb.get(field))
        if field == "alignment_bytes":
            lv, rv = lv or None, rv or None
        measure(key, name, "bytes", lv, rv, sa, sb)
    text("allocation_stop_reason", "Allocation stop reason",
         ca.get("stop_reason", "unknown" if ca.get("tested") else "not_tested"),
         cb.get("stop_reason", "unknown" if cb.get("tested") else "not_tested"), "ok", "ok")
    state("allocation_status", "Allocation test", sa, sb)
    for key, name, default in (
        ("vulkan", "Vulkan", "not_tested"),
        ("egl_gles", "EGL/OpenGL ES", "unsupported"),
        ("jit", "JIT", "not_tested"),
        ("video_decoder", "Hardware video decoder", "not_tested"),
    ):
        state(key, name, ga.get(f"{key}_status", default), gb.get(f"{key}_status", default))
    comparable = sum(row["status"] == "comparable" for row in rows)
    return rows, comparable, len(rows) - comparable, 0


def compare_reports(
    base_rep: dict[str, Any],
    cand_rep: dict[str, Any],
    fail_on_regression_pct: float | None = None,
) -> dict[str, Any]:
    context = _build_context(base_rep, cand_rep)
    cand_map: dict[str, dict[str, Any]] = {r["test_id"]: r for r in cand_rep["results"]}
    seen_ids: set[str] = set()

    items: list[dict[str, Any]] = []
    comparable_count = 0
    incomparable_count = 0
    missing_count = 0
    regressions: list[dict[str, Any]] = []

    for rb in base_rep["results"]:
        tid = rb["test_id"]
        seen_ids.add(tid)
        mb = rb.get("metrics", {})
        unit = mb.get("unit", "")
        direction = "lower_is_better" if unit in LOWER_IS_BETTER_UNITS else "higher_is_better"

        if tid not in cand_map:
            missing_count += 1
            items.append(
                {
                    "test_id": tid,
                    "display_name": rb.get("display_name") or tid,
                    "suite": rb.get("suite", "cpu"),
                    "unit": unit,
                    "direction": direction,
                    "status": "missing_in_candidate",
                    "baseline_median": mb.get("median_value"),
                    "candidate_median": None,
                    "baseline_cv_percent": mb.get("cv_percent"),
                    "candidate_cv_percent": None,
                    "signed_delta": None,
                    "speedup_ratio": None,
                    "raw_percent_delta": None,
                    "normalized_gain_percent": None,
                    "regression_percent": None,
                    "regressed": False,
                    "mismatch_reasons": ["Missing in candidate"],
                }
            )
            continue

        rc = cand_map[tid]
        mc = rc.get("metrics", {})
        vb = mb.get("median_value")
        vc = mc.get("median_value")
        reasons = _collect_mismatch_reasons(base_rep, cand_rep, rb, rc)

        if not reasons:
            if (
                not isinstance(vb, (int, float))
                or isinstance(vb, bool)
                or not isinstance(vc, (int, float))
                or isinstance(vc, bool)
                or not math.isfinite(float(vb))
                or not math.isfinite(float(vc))
            ):
                reasons.append("Missing or non-finite median value")
            elif float(vb) <= 0.0 or (direction == "lower_is_better" and float(vc) <= 0.0):
                reasons.append("Invalid denominator (zero or non-positive)")

        if reasons:
            incomparable_count += 1
            items.append(
                {
                    "test_id": tid,
                    "display_name": rc.get("display_name") or rb.get("display_name") or tid,
                    "suite": rc.get("suite") or rb.get("suite", "cpu"),
                    "unit": unit,
                    "direction": direction,
                    "status": "incomparable",
                    "baseline_median": vb,
                    "candidate_median": vc,
                    "baseline_cv_percent": mb.get("cv_percent"),
                    "candidate_cv_percent": mc.get("cv_percent"),
                    "signed_delta": None,
                    "speedup_ratio": None,
                    "raw_percent_delta": None,
                    "normalized_gain_percent": None,
                    "regression_percent": None,
                    "regressed": False,
                    "mismatch_reasons": reasons,
                }
            )
            continue

        fvb = float(vb)
        fvc = float(vc)
        signed_delta = fvc - fvb
        ratio = (fvb / fvc) if direction == "lower_is_better" else (fvc / fvb)
        raw_pct = ((fvc - fvb) / fvb) * 100.0
        gain_pct = (ratio - 1.0) * 100.0
        reg_pct = max(0.0, raw_pct) if direction == "lower_is_better" else max(0.0, -raw_pct)
        is_regressed = (
            fail_on_regression_pct is not None and reg_pct > fail_on_regression_pct
        )

        comparable_count += 1
        entry = {
            "test_id": tid,
            "display_name": rc.get("display_name") or rb.get("display_name") or tid,
            "suite": rc.get("suite") or rb.get("suite", "cpu"),
            "unit": unit,
            "direction": direction,
            "status": "comparable",
            "baseline_median": fvb,
            "candidate_median": fvc,
            "baseline_cv_percent": mb.get("cv_percent"),
            "candidate_cv_percent": mc.get("cv_percent"),
            "signed_delta": signed_delta,
            "speedup_ratio": ratio,
            "raw_percent_delta": raw_pct,
            "normalized_gain_percent": gain_pct,
            "regression_percent": reg_pct,
            "regressed": is_regressed,
            "mismatch_reasons": [],
        }
        if is_regressed:
            regressions.append(entry)
        items.append(entry)

    for rc in cand_rep["results"]:
        tid = rc["test_id"]
        if tid in seen_ids:
            continue
        mc = rc.get("metrics", {})
        unit = mc.get("unit", "")
        direction = "lower_is_better" if unit in LOWER_IS_BETTER_UNITS else "higher_is_better"
        missing_count += 1
        items.append(
            {
                "test_id": tid,
                "display_name": rc.get("display_name") or tid,
                "suite": rc.get("suite", "cpu"),
                "unit": unit,
                "direction": direction,
                "status": "missing_in_baseline",
                "baseline_median": None,
                "candidate_median": mc.get("median_value"),
                "baseline_cv_percent": None,
                "candidate_cv_percent": mc.get("cv_percent"),
                "signed_delta": None,
                "speedup_ratio": None,
                "raw_percent_delta": None,
                "normalized_gain_percent": None,
                "regression_percent": None,
                "regressed": False,
                "mismatch_reasons": ["Missing in baseline"],
            }
        )

    host_items, host_comparable, host_incomparable, host_missing = _host_profile_items(base_rep, cand_rep)
    items.extend(host_items)
    comparable_count += host_comparable
    incomparable_count += host_incomparable
    missing_count += host_missing

    return {
        "schema_version": "1.0",
        "baseline_run_id": base_rep["run_id"],
        "candidate_run_id": cand_rep["run_id"],
        "publishes_category_score": False,
        "category_score": None,
        "regression_threshold_pct": fail_on_regression_pct,
        "regression_failed": bool(regressions),
        "regression_count": len(regressions),
        "comparable_count": comparable_count,
        "incomparable_count": incomparable_count,
        "missing_count": missing_count,
        "context": context,
        "items": items,
    }


def _fmt_num(val: Any) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return f"{float(val):.2f}"
    return "—"


def _format_host_observations(item: dict[str, Any]) -> tuple[str, str, str]:
    def display(side: str) -> str:
        value = item[f"observed_{side}"]
        status = item[f"observation_status_{side}"]
        if not value:
            return status if status and (status != "ok" or item["unit"] == "status") else "—"
        return value if status == "ok" else f"{value} ({status})"

    notes = item["mismatch_reasons"] + ([item["observation_note"]] if item["observation_note"] else [])
    return display("baseline"), display("candidate"), "; ".join(notes)


def format_text(summary: dict[str, Any]) -> str:
    ctx = summary["context"]
    lines = [
        f"KaiBench Report Comparison (schema {summary['schema_version']})",
        f"Baseline : {summary['baseline_run_id']}",
        f"Candidate: {summary['candidate_run_id']}",
        f"Class    : {ctx['experiment_class']} | Category Score: — (not published)",
        f"Counts   : {summary['comparable_count']} comparable, "
        f"{summary['incomparable_count']} incomparable, {summary['missing_count']} missing",
    ]
    if ctx["has_partial_or_cancelled_run"]:
        lines.append("Notice   : Partial or cancelled run present; comparing completed matching subtests only.")
    if summary["regression_threshold_pct"] is not None:
        gate_state = "FAILED" if summary["regression_failed"] else "PASSED"
        lines.append(
            f"Gate     : {gate_state} (--fail-on-regression-pct {summary['regression_threshold_pct']:.2f}%)"
        )

    diffs = [e for e in ctx["env_items"] if e["differs"]]
    if diffs:
        lines.append("")
        lines.append("Environment Differences:")
        for e in diffs:
            tag = "intentional" if e["intentional_axis"] and not e["uncontrolled_diff"] else "uncontrolled"
            lines.append(f"  - {e['label']} [{tag}]: {e['baseline']} -> {e['candidate']}")

    lines.append("")
    lines.append("Subtest Results:")
    for item in summary["items"]:
        head = f"  [{item['suite']}] {item['test_id']} ({item['display_name']})"
        if item["suite"] == "host_profile":
            left, right, note = _format_host_observations(item)
            unit = f" ({item['unit']})" if item["unit"] not in {"id", "status", "bitmask", "profile"} else ""
            lines.append(f"{head}{unit}: {left} -> {right} [{item['status']}] {note}".rstrip())
            continue
        if item["status"] == "comparable":
            dir_note = "lower is better" if item["direction"] == "lower_is_better" else "higher is better"
            flag = " [REGRESSION]" if item["regressed"] else ""
            lines.append(
                f"{head}: {_fmt_num(item['baseline_median'])} -> {_fmt_num(item['candidate_median'])} "
                f"{item['unit']} | {item['signed_delta']:+.2f} {item['unit']} | "
                f"{item['speedup_ratio']:.2f}x ({item['normalized_gain_percent']:+.1f}%, {dir_note}){flag}"
            )
        else:
            reasons = "; ".join(item["mismatch_reasons"])
            lines.append(f"{head}: INCOMPARABLE [{item['status']}] ({reasons})")

    return "\n".join(lines) + "\n"


def format_markdown(summary: dict[str, Any]) -> str:
    ctx = summary["context"]
    lines = [
        "## KaiBench Report Comparison",
        "",
        f"- **Baseline:** `{summary['baseline_run_id']}`",
        f"- **Candidate:** `{summary['candidate_run_id']}`",
        f"- **Experiment Class:** `{ctx['experiment_class']}`",
        f"- **Summary:** {summary['comparable_count']} comparable, "
        f"{summary['incomparable_count']} incomparable, {summary['missing_count']} missing "
        "(Category score: `—`)",
    ]
    if summary["regression_threshold_pct"] is not None:
        gate_state = "FAILED" if summary["regression_failed"] else "PASSED"
        lines.append(
            f"- **Regression Gate (`{summary['regression_threshold_pct']:.2f}%`):** **{gate_state}** "
            f"({summary['regression_count']} regressions)"
        )

    diffs = [e for e in ctx["env_items"] if e["differs"]]
    if diffs:
        lines.extend(
            [
                "",
                "### Environment Differences",
                "",
                "| Axis | Baseline | Candidate | Classification |",
                "|---|---|---|---|",
            ]
        )
        for e in diffs:
            cls = "intentional" if e["intentional_axis"] and not e["uncontrolled_diff"] else "uncontrolled"
            lines.append(f"| {e['label']} | `{e['baseline']}` | `{e['candidate']}` | `{cls}` |")

    lines.extend(
        [
            "",
            "### Subtests",
            "",
            "| Subtest | Unit | Baseline | Candidate | Delta | Speedup | Status / Notes |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for item in summary["items"]:
        if item["suite"] == "host_profile":
            left, right, note = _format_host_observations(item)
            cells = (left, right, f"{item['status']} {note}".strip())
            left, right, note = (cell.replace("|", r"\|").replace("\n", " ") for cell in cells)
            lines.append(f"| `{item['test_id']}` | `{item['unit']}` | {left} | {right} | — | — | {note} |")
            continue
        if item["status"] == "comparable":
            note = "REGRESSION" if item["regressed"] else (
                "lower is better" if item["direction"] == "lower_is_better" else "higher is better"
            )
            lines.append(
                f"| `{item['test_id']}` | `{item['unit']}` | "
                f"{_fmt_num(item['baseline_median'])} | {_fmt_num(item['candidate_median'])} | "
                f"{item['signed_delta']:+.2f} | {item['speedup_ratio']:.2f}x "
                f"({item['normalized_gain_percent']:+.1f}%) | {note} |"
            )
        else:
            reasons = "; ".join(item["mismatch_reasons"])
            lines.append(
                f"| `{item['test_id']}` | `{item['unit']}` | "
                f"{_fmt_num(item['baseline_median'])} | {_fmt_num(item['candidate_median'])} | "
                f"— | — | `INCOMPARABLE`: {reasons} |"
            )

    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kaibench_compare.py",
        description=(
            "Compare two KaiBench JSON Schema v1.0 reports with strict comparability guards. "
            "Exits 0 on success, 1 when --fail-on-regression-pct is exceeded, and 2 on invalid input."
        ),
    )
    parser.add_argument("baseline", type=pathlib.Path, help="Baseline KaiBench JSON v1 report")
    parser.add_argument("candidate", type=pathlib.Path, help="Candidate KaiBench JSON v1 report")
    parser.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
        dest="output_format",
        help="Output format (default: text)",
    )
    parser.add_argument(
        "--fail-on-regression-pct",
        type=float,
        default=None,
        metavar="PCT",
        help=(
            "Exit with status 1 if any comparable subtest regresses relative to baseline by more than PCT%% "
            "(throughput drop %% for higher-is-better units, latency increase %% for ns/us/ms)"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_ERROR
        return EXIT_OK if code == 0 else EXIT_ERROR

    if args.fail_on_regression_pct is not None:
        if not math.isfinite(args.fail_on_regression_pct) or args.fail_on_regression_pct < 0.0:
            print(
                "Error: --fail-on-regression-pct must be a finite non-negative number",
                file=sys.stderr,
            )
            return EXIT_ERROR

    try:
        base_rep = load_and_validate_report(args.baseline)
        cand_rep = load_and_validate_report(args.candidate)
    except SchemaValidationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    summary = compare_reports(base_rep, cand_rep, args.fail_on_regression_pct)
    if args.output_format == "json":
        sys.stdout.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    elif args.output_format == "markdown":
        sys.stdout.write(format_markdown(summary))
    else:
        sys.stdout.write(format_text(summary))

    return EXIT_REGRESSION if summary["regression_failed"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
