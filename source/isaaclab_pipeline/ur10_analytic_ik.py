"""Closed-form UR10 kinematics adapted from ROS-Industrial.

The equations are derived from ``ur_kinematics/src/ur_kin.cpp`` in
ros-industrial/universal_robot (BSD-3-Clause).  They solve the original UR10,
not the geometrically different UR10e.  Public poses use the project's
``base_link`` and ``ee_suction_link`` frames.
"""

from __future__ import annotations

import math

import numpy as np


ZERO_THRESHOLD = 1.0e-8
PI = math.pi
D1 = 0.1273
A2 = -0.612
A3 = -0.5723
D4 = 0.163941
D5 = 0.1157
D6 = 0.0922
SUCTION_EXTENSION_M = 0.161709


def _sign(value):
    return int(value > 0.0) - int(value < 0.0)


def _clamped_acos(value):
    return math.acos(float(np.clip(value, -1.0, 1.0)))


def _rotation_x(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.asarray(
        [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]],
        dtype=np.float64,
    )


def _rotation_y(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.asarray(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float64,
    )


def _rotation_z(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _transform(rotation=None, translation=None):
    result = np.eye(4, dtype=np.float64)
    if rotation is not None:
        result[:3, :3] = rotation
    if translation is not None:
        result[:3, 3] = translation
    return result


# ROS-Industrial's public FK frame differs from the literal URDF ``tool0``
# link convention.  This fixed transform was derived from the URDF and checked
# against cuRobo FK over random joint states (sub-micrometre/radian residuals).
_TOOL0_TO_SUCTION = _transform(
    _rotation_x(0.5 * PI), [SUCTION_EXTENSION_M, 0.0, 0.0]
)


def quaternion_wxyz_to_matrix(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= ZERO_THRESHOLD:
        raise ValueError("quaternion must be nonzero")
    w, x, y, z = (w / norm, x / norm, y / norm, z / norm)
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def forward_tool0(joint_positions):
    """Return the ROS-Industrial ``base_link -> tool0`` transform."""
    q1, q2, q3, q4, q5, q6 = np.asarray(joint_positions, dtype=np.float64)
    s1, c1 = math.sin(q1), math.cos(q1)
    s2, c2 = math.sin(q2), math.cos(q2)
    s5, c5 = math.sin(q5), math.cos(q5)
    s6, c6 = math.sin(q6), math.cos(q6)
    q23, q234 = q2 + q3, q2 + q3 + q4
    s23, c23 = math.sin(q23), math.cos(q23)
    s234, c234 = math.sin(q234), math.cos(q234)
    result = np.asarray(
        [
            [
                c234 * c1 * s5 - c5 * s1,
                c6 * (s1 * s5 + c234 * c1 * c5) - s234 * c1 * s6,
                -s6 * (s1 * s5 + c234 * c1 * c5) - s234 * c1 * c6,
                D6 * c234 * c1 * s5 - A3 * c23 * c1 - A2 * c1 * c2 - D6 * c5 * s1 - D5 * s234 * c1 - D4 * s1,
            ],
            [
                c1 * c5 + c234 * s1 * s5,
                -c6 * (c1 * s5 - c234 * c5 * s1) - s234 * s1 * s6,
                s6 * (c1 * s5 - c234 * c5 * s1) - s234 * c6 * s1,
                D6 * (c1 * c5 + c234 * s1 * s5) + D4 * c1 - A3 * c23 * s1 - A2 * c2 * s1 - D5 * s234 * s1,
            ],
            [
                -s234 * s5,
                -c234 * s6 - s234 * c5 * c6,
                s234 * c5 * s6 - c234 * c6,
                D1 + A3 * s23 + A2 * s2 - D5 * c234 - D6 * s234 * s5,
            ],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return result


def forward_suction(joint_positions):
    return forward_tool0(joint_positions) @ _TOOL0_TO_SUCTION


def inverse_tool0(transform, q6_des=0.0):
    """Return up to eight closed-form joint solutions in ``[0, 2*pi)``."""
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("transform must be a finite 4x4 matrix")

    # ROS-Industrial's solver changes from the public matrix convention to
    # the internal DH convention before applying the closed-form equations.
    t02, t00, t01, t03 = -matrix[0, 0], matrix[0, 1], matrix[0, 2], -matrix[0, 3]
    t12, t10, t11, t13 = -matrix[1, 0], matrix[1, 1], matrix[1, 2], -matrix[1, 3]
    t22, t20, t21, t23 = matrix[2, 0], -matrix[2, 1], -matrix[2, 2], matrix[2, 3]

    a_value = D6 * t12 - t13
    b_value = D6 * t02 - t03
    radius = a_value * a_value + b_value * b_value
    if abs(a_value) < ZERO_THRESHOLD:
        if abs(b_value) < ZERO_THRESHOLD:
            return np.empty((0, 6), dtype=np.float64)
        ratio = -_sign(D4) * _sign(b_value) if abs(abs(D4) - abs(b_value)) < ZERO_THRESHOLD else -D4 / b_value
        angle = math.asin(float(np.clip(ratio, -1.0, 1.0)))
        q1_values = [angle if angle >= 0.0 else angle + 2.0 * PI, PI - angle]
    elif abs(b_value) < ZERO_THRESHOLD:
        ratio = _sign(D4) * _sign(a_value) if abs(abs(D4) - abs(a_value)) < ZERO_THRESHOLD else D4 / a_value
        angle = _clamped_acos(ratio)
        q1_values = [angle, 2.0 * PI - angle]
    elif D4 * D4 > radius:
        return np.empty((0, 6), dtype=np.float64)
    else:
        angle = _clamped_acos(D4 / math.sqrt(radius))
        tangent = math.atan2(-b_value, a_value)
        q1_values = [(angle + tangent) % (2.0 * PI), (-angle + tangent) % (2.0 * PI)]

    solutions = []
    for q1 in q1_values:
        c1, s1 = math.cos(q1), math.sin(q1)
        numerator = t03 * s1 - t13 * c1 - D4
        if abs(numerator) > abs(D6) + ZERO_THRESHOLD:
            continue
        ratio = _sign(numerator) * _sign(D6) if abs(abs(numerator) - abs(D6)) < ZERO_THRESHOLD else numerator / D6
        q5_base = _clamped_acos(ratio)
        for q5 in (q5_base, 2.0 * PI - q5_base):
            c5, s5 = math.cos(q5), math.sin(q5)
            if abs(s5) < ZERO_THRESHOLD:
                q6 = float(q6_des) % (2.0 * PI)
            else:
                q6 = math.atan2(
                    _sign(s5) * -(t01 * s1 - t11 * c1),
                    _sign(s5) * (t00 * s1 - t10 * c1),
                ) % (2.0 * PI)
            c6, s6 = math.cos(q6), math.sin(q6)
            x04x = -s5 * (t02 * c1 + t12 * s1) - c5 * (
                s6 * (t01 * c1 + t11 * s1) - c6 * (t00 * c1 + t10 * s1)
            )
            x04y = c5 * (t20 * c6 - t21 * s6) - t22 * s5
            p13x = D5 * (
                s6 * (t00 * c1 + t10 * s1) + c6 * (t01 * c1 + t11 * s1)
            ) - D6 * (t02 * c1 + t12 * s1) + t03 * c1 + t13 * s1
            p13y = t23 - D1 - D6 * t22 + D5 * (t21 * c6 + t20 * s6)
            c3 = (p13x * p13x + p13y * p13y - A2 * A2 - A3 * A3) / (2.0 * A2 * A3)
            if abs(c3) > 1.0 + ZERO_THRESHOLD:
                continue
            c3 = float(np.clip(c3, -1.0, 1.0))
            q3_base = _clamped_acos(c3)
            denominator = A2 * A2 + A3 * A3 + 2.0 * A2 * A3 * c3
            if abs(denominator) < ZERO_THRESHOLD:
                continue
            s3 = math.sin(q3_base)
            a_term, b_term = A2 + A3 * c3, A3 * s3
            q2_values = (
                math.atan2((a_term * p13y - b_term * p13x) / denominator, (a_term * p13x + b_term * p13y) / denominator),
                math.atan2((a_term * p13y + b_term * p13x) / denominator, (a_term * p13x - b_term * p13y) / denominator),
            )
            for q2, q3 in zip(q2_values, (q3_base, 2.0 * PI - q3_base)):
                c23, s23 = math.cos(q2 + q3), math.sin(q2 + q3)
                q4 = math.atan2(
                    c23 * x04y - s23 * x04x,
                    x04x * c23 + x04y * s23,
                )
                solutions.append([q1, q2 % (2.0 * PI), q3, q4 % (2.0 * PI), q5, q6])
    return np.asarray(solutions, dtype=np.float64).reshape(-1, 6)


def inverse_suction(position, quaternion_wxyz, q6_des=0.0):
    target = _transform(
        quaternion_wxyz_to_matrix(quaternion_wxyz),
        np.asarray(position, dtype=np.float64),
    )
    target_tool0 = target @ np.linalg.inv(_TOOL0_TO_SUCTION)
    return inverse_tool0(target_tool0, q6_des=q6_des)
