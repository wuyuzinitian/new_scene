"""Aggregate reusable evidence for the simulation-only depalletizing closure."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .analyze_smoothness import analyze_run
from .validate_run import validate_run


REPO_DIR = Path(__file__).resolve().parents[1]


def _read(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _check(name, passed, evidence, details=None):
    return {
        "name": name,
        "passed": bool(passed),
        "evidence": str(Path(evidence).expanduser().resolve()),
        "details": details or {},
    }


def audit_simulation(
    regression_reports,
    preflight_report,
    asset_report,
    frame_report,
    fk_report,
    minimum_seeds=4,
    closure_run_dir=None,
):
    checks = []
    preflight = _read(preflight_report)
    required_preflight_failures = [
        item.get("name")
        for item in preflight.get("checks", [])
        if item.get("required") is True and item.get("ok") is not True
    ]
    checks.append(
        _check(
            "simulation_preflight",
            preflight.get("ok") is True and not required_preflight_failures,
            preflight_report,
            {
                "warnings": preflight.get("warnings", []),
                "required_failures": required_preflight_failures,
            },
        )
    )

    assets = _read(asset_report)
    checks.append(
        _check(
            "obj_to_usd_dimensions",
            assets.get("passed") is True
            and float(assets.get("max_dimension_error_m", 1.0)) < 0.001,
            asset_report,
            {
                "asset_count": assets.get("asset_count"),
                "max_dimension_error_m": assets.get("max_dimension_error_m"),
            },
        )
    )

    frames = _read(frame_report)
    checks.append(
        _check(
            "camera_robot_roundtrip",
            frames.get("passed") is True
            and float(frames.get("max_roundtrip_error_m", 1.0)) < 0.002,
            frame_report,
            {"max_roundtrip_error_m": frames.get("max_roundtrip_error_m")},
        )
    )

    fk = _read(fk_report)
    checks.append(
        _check(
            "isaac_curobo_fk",
            fk.get("passed") is True
            and int(fk.get("sample_count", 0)) >= 10
            and float(fk.get("max_position_error_m", 1.0)) < 0.002
            and float(fk.get("max_rotation_error_rad", 1.0)) < 0.01,
            fk_report,
            {
                "sample_count": fk.get("sample_count"),
                "max_position_error_m": fk.get("max_position_error_m"),
                "max_rotation_error_rad": fk.get("max_rotation_error_rad"),
            },
        )
    )

    cases = []
    for path in regression_reports:
        report = _read(path)
        for result in report.get("results", []):
            run = result.get("run", {})
            run_dir = Path(result.get("run_dir", ""))
            expected_picks = int(result.get("max_picks", 0))
            try:
                validation = validate_run(run_dir, expected_picks=expected_picks)
                smoothness = analyze_run(run_dir)
            except Exception as exc:
                validation = {"passed": False, "checks": []}
                smoothness = {
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            source_check = next(
                (
                    item
                    for item in validation.get("checks", [])
                    if item.get("name") == "runtime_source_manifest"
                ),
                {},
            )
            case_ok = bool(
                result.get("return_code") == 0
                and result.get("timed_out") is False
                and validation.get("passed") is True
                and smoothness.get("passed") is True
                and source_check.get("passed") is True
                and run.get("successful_picks") == result.get("max_picks")
                and run.get("stop_reason") == "max_picks"
            )
            cases.append(
                {
                    "name": result.get("name"),
                    "seed": result.get("seed"),
                    "parcel_count": result.get("parcel_count"),
                    "max_picks": result.get("max_picks"),
                    "cycles": run.get("cycles"),
                    "successful_picks": run.get("successful_picks"),
                    "physical_lift_acceptances": run.get(
                        "physical_lift_acceptances"
                    ),
                    "strict_validation_passed": validation.get("passed"),
                    "smoothness_passed": smoothness.get("passed"),
                    "smoothness_error": smoothness.get("error"),
                    "runtime_source_manifest_passed": source_check.get("passed"),
                    "passed": case_ok,
                    "run_dir": result.get("run_dir"),
                }
            )
    seeds = {case["seed"] for case in cases if case["seed"] is not None}
    regression_ok = bool(
        cases
        and all(case["passed"] for case in cases)
        and len(seeds) >= int(minimum_seeds)
        and any(case["max_picks"] >= 8 for case in cases)
    )
    checks.append(
        _check(
            "multiseed_closed_loop_regression",
            regression_ok,
            regression_reports[0],
            {
                "reports": [str(Path(path).resolve()) for path in regression_reports],
                "minimum_seeds": int(minimum_seeds),
                "distinct_seeds": sorted(seeds),
                "cases": cases,
            },
        )
    )
    if closure_run_dir is not None:
        closure_run_dir = Path(closure_run_dir).expanduser().resolve()
        closure_validation = validate_run(closure_run_dir, expected_picks=8)
        closure_smoothness = analyze_run(closure_run_dir)
        closure_summary = _read(closure_run_dir / "run_summary.json")
        checks.append(
            _check(
                "current_eight_pick_closure",
                closure_validation.get("passed") is True
                and closure_smoothness.get("passed") is True
                and closure_summary.get("successful_picks") == 8
                and closure_summary.get("cycles") == 8
                and closure_summary.get("stop_reason") == "max_picks",
                closure_run_dir,
                {
                    "strict_validation_passed": closure_validation.get("passed"),
                    "smoothness_passed": closure_smoothness.get("passed"),
                    "successful_picks": closure_summary.get("successful_picks"),
                    "cycles": closure_summary.get("cycles"),
                    "stop_reason": closure_summary.get("stop_reason"),
                },
            )
        )
    return {
        "schema_version": 1,
        "scope": "isaaclab_simulation_only",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
        "known_non_blocking_warnings": preflight.get("warnings", []),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--regression-report",
        type=Path,
        action="append",
        default=None,
    )
    parser.add_argument(
        "--preflight-report",
        type=Path,
        default=REPO_DIR / "test_previews" / "isaaclab_preflight.json",
    )
    parser.add_argument(
        "--asset-report",
        type=Path,
        default=REPO_DIR / "test_previews" / "deployment_audit" / "assets.json",
    )
    parser.add_argument(
        "--frame-report",
        type=Path,
        default=REPO_DIR / "test_previews" / "deployment_audit" / "frames.json",
    )
    parser.add_argument(
        "--fk-report",
        type=Path,
        default=REPO_DIR
        / "test_previews"
        / "isaaclab_fk_validation_corrected"
        / "fk_validation.json",
    )
    parser.add_argument("--minimum-seeds", type=int, default=4)
    parser.add_argument("--closure-run-dir", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR
        / "test_previews"
        / "isaaclab_simulation_audit"
        / "completion.json",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    regression_reports = args.regression_report or [
        REPO_DIR
        / "test_previews"
        / "isaaclab_regression_sim_closure_v3"
        / "regression_report.json",
        REPO_DIR
        / "test_previews"
        / "isaaclab_regression_sim_closure_v4"
        / "regression_report.json",
    ]
    try:
        report = audit_simulation(
            regression_reports,
            args.preflight_report,
            args.asset_report,
            args.frame_report,
            args.fk_report,
            minimum_seeds=args.minimum_seeds,
            closure_run_dir=args.closure_run_dir,
        )
    except Exception as exc:
        report = {
            "schema_version": 1,
            "scope": "isaaclab_simulation_only",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "checks": [],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "failed_checks": [
                    check["name"]
                    for check in report.get("checks", [])
                    if check["passed"] is not True
                ],
                "output": str(args.output),
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
