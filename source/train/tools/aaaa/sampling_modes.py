"""Sampling-mode constants shared by RGB-D deployment entry points."""


SAMPLING_MODES = ("balanced_fps", "direct_random")


def sampling_candidate_count(mode, target_count, fps_candidate_count):
    """Resolve the dense candidate count for a named deployment strategy."""
    if mode not in SAMPLING_MODES:
        raise ValueError(f"unsupported sampling mode: {mode}")
    if mode == "direct_random":
        return int(target_count)
    return max(int(target_count), int(fps_candidate_count))
