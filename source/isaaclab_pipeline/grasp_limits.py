"""Approved deployment aperture, separate from checkpoint training metadata."""
import math


MAX_GRASP_WIDTH_M = .128
LEGACY_GRASP_WIDTH_M = .120


def validate_grasp_width(value=MAX_GRASP_WIDTH_M):
    width = float(value)
    if not math.isfinite(width) or not 0. < width <= MAX_GRASP_WIDTH_M:
        raise ValueError('Requested grasp width must be in (0, 0.128] metres')
    return width
