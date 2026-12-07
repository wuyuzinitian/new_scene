"""Run deterministic IsaacLab depalletizing cases sequentially and validate them."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from isaaclab_pipeline.analyze_smoothness import analyze_run
from isaaclab_pipeline.validate_run import validate_run


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ("20260721:4:4", "20260722:4:4", "20260720:8:8")


@dataclass(frozen=True)
class RegressionCase:
    seed: int
    parcel_count: int
    max_picks: int

    @property
    def name(self):
        return f"seed_{self.seed}_parcels_{self.parcel_count}_picks_{self.max_picks}"


def parse_case(value):
    parts = value.split(":")
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError("case must be SEED:PARCEL_COUNT[:MAX_PICKS]")
    try:
        seed, parcel_count = (int(item) for item in parts[:2])
        max_picks = int(parts[2]) if len(parts) == 3 else parcel_count
    except ValueError as exc:
        raise argparse.ArgumentTypeError("case values must be integers") from exc
    if parcel_count < 1 or max_picks < 1 or max_picks > parcel_count:
        raise argparse.ArgumentTypeError(
            "case requires 1 <= MAX_PICKS <= PARCEL_COUNT"
        )
    return RegressionCase(seed, parcel_count, max_picks)


def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def summarize_run(summary):
    summary = summary or {}
    cycle_results = [
        event.get("result")
        for event in summary.get("events", [])
        if isinstance(event, dict) and "cycle" in event
    ]
    return {
        "successful_picks": summary.get("successful_picks"),
        "cycles": summary.get("cycles"),
        "stop_reason": summary.get("stop_reason"),
        "cycle_results": cycle_results,
        "physical_lift_acceptances": sum(
            1
            for event in summary.get("events", [])
            if isinstance(event, dict)
            and event.get("stage") == "lift_physical_acceptance"
            and event.get("ok") is True
        ),
    }


def _terminate_process_group(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def run_case(case, output_root, timeout_s):
    run_dir = output_root / case.name
    run_dir.mkdir(parents=True, exist_ok=False)
    command = [
        str(REPO_DIR / "scripts" / "run_isaaclab_depalletize.sh"),
        "--headless",
        "--seed",
        str(case.seed),
        "--parcel-count",
        str(case.parcel_count),
        "--max-picks",
        str(case.max_picks),
        "--out-dir",
        str(run_dir),
    ]
    environment = dict(os.environ)
    environment["ISAACLAB_PREFLIGHT_REPORT"] = str(run_dir / "preflight.json")
    started = time.monotonic()
    timed_out = False
    with (run_dir / "run.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=REPO_DIR,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        try:
            return_code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_group(process)
            return_code = process.returncode
        except KeyboardInterrupt:
            _terminate_process_group(process)
            raise
    elapsed = time.monotonic() - started
    summary = _read_json(run_dir / "run_summary.json", {})
    try:
        validation = validate_run(run_dir, expected_picks=case.max_picks)
    except Exception as exc:
        validation = {
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "checks": [],
        }
    (run_dir / "validation_report.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    try:
        smoothness = analyze_run(run_dir)
    except Exception as exc:
        smoothness = {
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "cycles": [],
        }
    (run_dir / "smoothness_report.json").write_text(
        json.dumps(smoothness, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    return {
        "name": case.name,
        "seed": case.seed,
        "parcel_count": case.parcel_count,
        "max_picks": case.max_picks,
        "run_dir": str(run_dir),
        "command": command,
        "return_code": return_code,
        "timed_out": timed_out,
        "elapsed_s": elapsed,
        "run": summarize_run(summary),
        "validation_passed": validation.get("passed") is True,
        "smoothness_passed": smoothness.get("passed") is True,
        "failed_checks": [
            check.get("name")
            for check in validation.get("checks", [])
            if check.get("passed") is not True
        ],
        "error": validation.get("error"),
        "smoothness_error": smoothness.get("error"),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        dest="cases",
        action="append",
        type=parse_case,
        help="SEED:PARCEL_COUNT[:MAX_PICKS]; repeat for multiple cases",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    return parser.parse_args()


def main():
    args = parse_args()
    cases = args.cases or [parse_case(value) for value in DEFAULT_CASES]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = (
        args.output_root
        or REPO_DIR / "test_previews" / "isaaclab_regression" / stamp
    ).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    results = []
    for case in cases:
        print(f"[regression] starting {case.name}", flush=True)
        result = run_case(case, output_root, args.timeout_seconds)
        results.append(result)
        print(
            f"[regression] {case.name}: "
            f"passed={result['validation_passed']} "
            f"smooth={result['smoothness_passed']} "
            f"picks={result['run']['successful_picks']} "
            f"cycles={result['run']['cycles']} "
            f"elapsed_s={result['elapsed_s']:.1f}",
            flush=True,
        )
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_root": str(output_root),
        "passed": all(
            item["return_code"] == 0
            and not item["timed_out"]
            and item["validation_passed"]
            and item["smoothness_passed"]
            for item in results
        ),
        "case_count": len(results),
        "results": results,
    }
    report_path = output_root / "regression_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    print(json.dumps({"passed": report["passed"], "report": str(report_path)}, indent=2))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
