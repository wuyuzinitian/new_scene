"""Bind a stored loaded route to its selected contact before actual-state checks."""
import hashlib
import json
from pathlib import Path

import numpy as np


def joint_boundary_matches(expected, observed):
    expected, observed = np.asarray(expected, dtype=float), np.asarray(observed, dtype=float)
    return bool(expected.shape == observed.shape == (6,) and
        np.isfinite(expected).all() and np.isfinite(observed).all() and
        (np.array_equal(expected, observed) or
         np.array_equal(expected.astype(np.float32).astype(float), observed)))


def load_selected_route(choice, joint_names):
    report_path = Path(choice['loaded_transfer_preflight']).resolve()
    report = json.loads(report_path.read_text())
    if (not all(report.get(k) is True for k in
                 ('passed', 'checked_before_physical_grip', 'lift_checked', 'transport_checked'))
            or report.get('target') != choice['target']['name']):
        raise ValueError('Cached route has no complete matching selected-target preflight')
    source = Path(report['source_paths']).resolve()
    if source.parent != report_path.parent:
        raise ValueError('Cached source belongs to a different preflight directory')
    if report.get('source_sha256') and hashlib.sha256(source.read_bytes()).hexdigest() != report['source_sha256']:
        raise ValueError('Cached source hash mismatch')
    with np.load(source, allow_pickle=False) as data:
        if tuple(data['joint_names'].tolist()) != tuple(joint_names):
            raise ValueError('Cached source joint order changed')
        lift, transport = data['lift_positions'].copy(), data['transport_positions'].copy()
        local = data['predicted_object_from_tool'].copy()
    if (any(q.ndim != 2 or len(q) < 2 or q.shape[1] != len(joint_names) or
            not np.isfinite(q).all() for q in (lift, transport)) or
            local.shape != (4, 4) or not np.isfinite(local).all()):
        raise ValueError('Invalid cached route arrays')
    selected = np.asarray(choice['contact'].positions[-1])
    start = np.asarray(report['start_joints_rad'])
    if (not joint_boundary_matches(selected, start)
            or not joint_boundary_matches(start, lift[0])
            or not joint_boundary_matches(lift[-1], transport[0])):
        raise ValueError('Cached route is disconnected from selected contact or transport')
    return np.vstack((lift, transport[1:])), len(lift)-1, dict(
        preflight=str(report_path), source=str(source), predicted_object_from_tool=local)
