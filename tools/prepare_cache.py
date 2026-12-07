"""Resolve package-local planner assets in a fresh output directory."""
import json
from pathlib import Path
import sys

import yaml

cache = Path(sys.argv[1]).resolve(strict=True)
report = cache / "asset_preflight.json"
payload = json.loads(report.read_text())
payload["assembly_urdf"] = str(cache / "er7_910_robotiq_sim.urdf")
report.write_text(json.dumps(payload, indent=2) + "\n")
config = cache / "er7_curobo.yml"
payload = yaml.safe_load(config.read_text())
kinematics = payload["robot_cfg"]["kinematics"]
kinematics.update(urdf_path=str(cache / "er7_910_robotiq_sim.urdf"),
                  asset_root_path=str(cache),
                  collision_spheres=str(cache / "er7_spheres.yml"))
config.write_text(yaml.safe_dump(payload, sort_keys=False))
