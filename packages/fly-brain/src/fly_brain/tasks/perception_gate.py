"""The endgame E5 offline gate (docs/records/issues/endgame/E5.md), on the standard perception
metrics (ADR 0040). The values were set before any result and are not tuned afterwards."""

from typing import Any, cast

GATE: dict[str, Any] = {
    "detection_rate_min_per_band": 0.95,
    "bands": ("0-6", "6-10", "10-16"),
    "false_alarm_rate_max": 0.05,
    "azimuth_error_deg_median_max": 10.0,
}


def gate(standard: dict[str, Any]) -> dict[str, Any]:
    """Each check of the gate on one model's standard test metrics, and whether all pass. A
    band with no in-view frames fails: a gate cannot pass on missing evidence."""
    checks: dict[str, dict[str, Any]] = {}
    bands = cast(dict[str, dict[str, Any]], standard.get("by_distance") or {})
    for band in GATE["bands"]:
        value = cast(float | None, (bands.get(band) or {}).get("detection_rate"))
        checks[f"detection_rate {band}"] = {
            "value": value,
            "limit": f">= {GATE['detection_rate_min_per_band']}",
            "pass": value is not None and value >= GATE["detection_rate_min_per_band"],
        }
    false_alarm = standard.get("false_alarm_rate")
    checks["false_alarm_rate"] = {
        "value": false_alarm,
        "limit": f"<= {GATE['false_alarm_rate_max']}",
        "pass": false_alarm is not None and false_alarm <= GATE["false_alarm_rate_max"],
    }
    azimuth = standard.get("azimuth_error_deg_median")
    checks["azimuth_error_deg_median"] = {
        "value": azimuth,
        "limit": f"<= {GATE['azimuth_error_deg_median_max']}",
        "pass": azimuth is not None and azimuth <= GATE["azimuth_error_deg_median_max"],
    }
    return {"pass": all(c["pass"] for c in checks.values()), "checks": checks}
