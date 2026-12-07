"""Bind a checked approach to an unchanged actuator position reference."""
import hashlib

import numpy as np


def _positions_digest(positions):
    rows = np.asarray(positions, dtype='<f8')
    return hashlib.sha256(rows.tobytes()).hexdigest()


def continuous_reference_snapshot(joint_names, positions, measured, position_target,
                                  velocity_target):
    """Tracking lag alone is not a new command; preserve the existing 40mrad gate."""
    names = tuple(joint_names)
    rows = np.asarray(positions, dtype=np.float64)
    actual = np.asarray(measured, dtype=np.float64)
    target = np.asarray(position_target, dtype=np.float32)
    velocity = np.asarray(velocity_target, dtype=np.float32)
    shape = (len(names),)
    if (not names or len(set(names)) != len(names) or rows.ndim != 2
            or rows.shape[0] < 2 or rows.shape[1:] != shape
            or actual.shape != shape or target.shape != shape or velocity.shape != shape
            or not all(np.isfinite(value).all() for value in (rows, actual, target, velocity))
            or not np.array_equal(rows[0].astype(np.float32), target)
            or np.any(velocity != 0.) or np.max(np.abs(rows[0] - actual)) > .04):
        return None
    return dict(joint_names=list(names), measured=actual.tolist(),
                position_target=target.tolist(), velocity_target=velocity.tolist())


def bind_checked_reference(snapshot, positions, proof):
    """Only the original nominal fit AND its actual lead-in authorize continuity."""
    if (snapshot is None or proof.get('passed') is not True
            or proof.get('complete_contact_tail_checked') is not True
            or proof.get('repair_attempted') is not False
            or proof.get('original_curve', {}).get('passed') is not True
            or proof.get('measured_lead_check', {}).get('passed') is not True):
        return None
    if continuous_reference_snapshot(snapshot['joint_names'], positions,
            snapshot['measured'], snapshot['position_target'], snapshot['velocity_target']) != snapshot:
        return None
    return dict(snapshot=snapshot, positions_sha256=_positions_digest(positions))


def checked_reference_matches(certificate, joint_names, positions, measured,
                              position_target, velocity_target):
    """Recheck exact source, state and command; this never bypasses curve checks."""
    if not isinstance(certificate, dict):
        return False
    current = continuous_reference_snapshot(joint_names, positions, measured,
                                            position_target, velocity_target)
    return bool(current is not None and current == certificate.get('snapshot')
                and _positions_digest(positions) == certificate.get('positions_sha256'))
