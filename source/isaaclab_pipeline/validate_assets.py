#!/usr/bin/env python3
"""Validate cached parcel USD dimensions against millimeter OBJ sources."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom


REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

from isaaclab_pipeline.scene import USD_CACHE, select_parcel_sources


def usd_dimensions(path):
    stage = Usd.Stage.Open(str(path))
    if stage is None or not stage.GetDefaultPrim().IsValid():
        raise RuntimeError(f"could not open USD asset: {path}")
    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    ).ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedBox()
    return np.asarray(bounds.GetSize(), dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--cache-dir", type=Path, default=USD_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for obj_path, minimum_mm, maximum_mm in select_parcel_sources(
        args.count, args.seed
    ):
        expected = (maximum_mm - minimum_mm) * 0.001
        usd_path = args.cache_dir / obj_path.parent.name / "parcel.usd"
        actual = usd_dimensions(usd_path)
        error = float(np.max(np.abs(actual - expected)))
        records.append(
            {
                "asset_id": obj_path.parent.name,
                "obj": str(obj_path.resolve()),
                "usd": str(usd_path.resolve()),
                "expected_dimensions_m": expected.tolist(),
                "actual_dimensions_m": actual.tolist(),
                "max_dimension_error_m": error,
                "passed": error < 0.001,
            }
        )
    report = {
        "asset_count": len(records),
        "tolerance_m": 0.001,
        "max_dimension_error_m": max(item["max_dimension_error_m"] for item in records),
        "passed": all(item["passed"] for item in records),
        "assets": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=True)
    print(json.dumps({key: report[key] for key in report if key != "assets"}, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
