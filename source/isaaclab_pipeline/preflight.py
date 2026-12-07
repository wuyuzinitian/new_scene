"""Validate the reusable IsaacLab depalletizing runtime before Kit starts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
import yaml

from .scene import OBJ_ROOT, USD_CACHE, obj_material_textures, select_parcel_sources


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "DIFFUSION_SUCTION_CHECKPOINT",
        REPO_DIR / "train" / "logs" / "aaaa" / "corrected_v1" / "checkpoint.tar",
    )
)
DEFAULT_ROBOT_CONFIG = REPO_DIR / "isaaclab_pipeline" / "config" / "piper_suction.yml"


def _check(name, ok, details=None, error=None, required=True):
    record = {"name": name, "required": bool(required), "ok": bool(ok)}
    if details is not None:
        record["details"] = details
    if error is not None:
        record["error"] = f"{type(error).__name__}: {error}"
    return record


def _package_version(distribution):
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def split_training_processes(lines, proc_root=Path('/proc')):
    """Paused jobs retain memory but do not compete for GPU compute."""
    active, paused = [], []
    for line in lines:
        pid = line.split(maxsplit=1)[0]
        try:
            status = (proc_root / pid / 'status').read_text()
        except FileNotFoundError:
            continue
        state = next(row.split()[1] for row in status.splitlines() if row.startswith('State:'))
        (paused if state in {'T', 't'} else active).append(line)
    return active, paused


def run_preflight(parcel_count=8, seed=20260720, checkpoint=DEFAULT_CHECKPOINT):
    checks = []
    checkpoint = Path(checkpoint).expanduser().resolve()
    checks.append(
        _check(
            "repository_layout",
            (REPO_DIR / "isaaclab_pipeline" / "run_depalletize.py").is_file(),
            {"repository": str(REPO_DIR)},
        )
    )
    python_paths = {
        "isaaclab": Path(os.environ.get("ISAACLAB_PYTHON", sys.executable)),
        "diffusion_suction": Path(
            os.environ.get(
                "DIFFUSION_SUCTION_PYTHON",
                "/data1/conda_envs/diffusion_suction/bin/python",
            )
        ),
        "sam3": Path(os.environ.get("SAM3_PYTHON", "/data1/conda_envs/sam3/bin/python")),
    }
    checks.append(
        _check(
            "python_environments",
            all(path.is_file() for path in python_paths.values()),
            {name: str(path) for name, path in python_paths.items()},
        )
    )
    checks.append(
        _check(
            "runtime_versions",
            _package_version("isaaclab") is not None
            and _package_version("isaacsim") is not None,
            {
                "python": sys.version.split()[0],
                "isaaclab": _package_version("isaaclab"),
                "isaacsim": _package_version("isaacsim"),
                "torch": torch.__version__,
            },
        )
    )
    checks.append(
        _check(
            "cuda_planner_device",
            torch.cuda.is_available() and torch.cuda.device_count() > 0,
            {
                "available": torch.cuda.is_available(),
                "device_count": torch.cuda.device_count(),
                "device_0": torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None,
            },
        )
    )
    sam_checkpoint = Path(
        os.environ.get("SAM3_CHECKPOINT", "/data1/dataengine/Sam_Model/sam3.pt")
    ).expanduser().resolve()
    checks.append(
        _check(
            "model_checkpoints",
            checkpoint.is_file()
            and checkpoint.stat().st_size > 1_000_000
            and sam_checkpoint.is_file()
            and sam_checkpoint.stat().st_size > 1_000_000,
            {
                "diffusion": str(checkpoint),
                "diffusion_bytes": checkpoint.stat().st_size if checkpoint.is_file() else None,
                "sam3": str(sam_checkpoint),
                "sam3_bytes": sam_checkpoint.stat().st_size if sam_checkpoint.is_file() else None,
            },
        )
    )
    curobo_root = Path(
        os.environ.get("CUROBO_ROOT", "/data1/external_repos/curobo_v0.7.8")
    ).expanduser().resolve()
    checks.append(
        _check(
            "curobo_0_7_8",
            (curobo_root / "src" / "curobo").is_dir(),
            {"root": str(curobo_root)},
        )
    )
    try:
        from .curobo_planner import load_portable_robot_config

        robot_config = load_portable_robot_config(DEFAULT_ROBOT_CONFIG)
        kinematics = robot_config["robot_cfg"]["kinematics"]
        referenced = [
            Path(kinematics["urdf_path"]),
            Path(kinematics["asset_root_path"]),
            Path(kinematics["collision_spheres"]),
        ]
        checks.append(
            _check(
                "robot_suction_planner_assets",
                all(path.exists() for path in referenced)
                and kinematics.get("ee_link") == "ee_suction_link"
                and int(kinematics.get("extra_collision_spheres", {}).get("ee_suction_link", 0))
                >= 128,
                {"config": str(DEFAULT_ROBOT_CONFIG), "referenced": [str(path) for path in referenced]},
            )
        )
    except Exception as exc:
        checks.append(_check("robot_suction_planner_assets", False, error=exc))
    try:
        from .piper_analytic_ik import solver_metadata

        analytic_metadata = solver_metadata()
        checks.append(
            _check(
                "piper_analytic_ik",
                analytic_metadata.get("joint_count") == 6
                and analytic_metadata.get("free_joint_count") == 0,
                analytic_metadata,
            )
        )
    except Exception as exc:
        checks.append(_check("piper_analytic_ik", False, error=exc))
    try:
        selected = select_parcel_sources(int(parcel_count), int(seed), obj_root=OBJ_ROOT)
        texture_count = sum(len(obj_material_textures(path)) for path, _, _ in selected)
        checks.append(
            _check(
                "parcel_assets",
                len(selected) == int(parcel_count),
                {
                    "obj_root": str(OBJ_ROOT),
                    "cache": str(USD_CACHE),
                    "selected_count": len(selected),
                    "referenced_texture_count": texture_count,
                    "asset_ids": [path.parent.name for path, _, _ in selected],
                },
            )
        )
    except Exception as exc:
        checks.append(_check("parcel_assets", False, error=exc))
    disk = shutil.disk_usage(REPO_DIR)
    # RGB-D cycle artifacts are normally below 100 MiB for an eight-parcel
    # non-recording run. Keep ample crash/cache headroom without imposing the
    # previous unrelated 20 GiB workstation-wide gate.
    minimum_free_disk_bytes = int(
        float(os.environ.get("ISAACLAB_MIN_FREE_DISK_GIB", "8")) * 1024**3
    )
    checks.append(
        _check(
            "disk_space",
            disk.free >= minimum_free_disk_bytes,
            {
                "free_bytes": disk.free,
                "minimum_bytes": minimum_free_disk_bytes,
                "override_env": "ISAACLAB_MIN_FREE_DISK_GIB",
            },
        )
    )
    try:
        inotify = int(Path("/proc/sys/fs/inotify/max_user_instances").read_text().strip())
        checks.append(
            _check(
                "inotify_capacity",
                inotify >= 512,
                {"max_user_instances": inotify, "recommended_minimum": 512},
                required=False,
            )
        )
    except Exception as exc:
        checks.append(_check("inotify_capacity", False, error=exc, required=False))
    training_processes = []
    paused_training_processes = []
    training_process_check_error = None
    try:
        result = subprocess.run(
            ["pgrep", "-af", r"/train\.py|train_full|auto_train|wait_then_train"],
            text=True,
            capture_output=True,
            check=False,
            timeout=2.0,
        )
        training_processes, paused_training_processes = split_training_processes(
            [line for line in result.stdout.splitlines() if line.strip()])
    except (OSError, subprocess.TimeoutExpired, StopIteration) as exc:
        training_process_check_error = exc
    checks.append(
        _check(
            "no_training_process",
            training_process_check_error is None and not training_processes,
            {
                "matches": training_processes,
                "paused_matches": paused_training_processes,
                "paused_memory_note": "Paused jobs may still reserve GPU memory; no signals sent",
                "inspection": (
                    "complete"
                    if training_process_check_error is None
                    else "unavailable"
                ),
            },
            error=training_process_check_error,
            required=training_process_check_error is None,
        )
    )
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parcel_count": int(parcel_count),
        "seed": int(seed),
        "checks": checks,
        "warnings": [item["name"] for item in checks if not item["required"] and not item["ok"]],
        "ok": all(item["ok"] for item in checks if item["required"]),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parcel-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    report = run_preflight(args.parcel_count, args.seed, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "warnings": report["warnings"], "output": str(args.output)}, indent=2))
    raise SystemExit(0 if report["ok"] else 2)


if __name__ == "__main__":
    main()
