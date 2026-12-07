"""Allow a pending same-parcel route to finish before duplicating the search."""
import math
import os
import time


class _HintWindow:
    def __init__(self, hint, seconds):
        self.hint = hint
        self.deadline = None if seconds == -1 else time.perf_counter() + seconds

    def done(self):
        return self.hint.done() or (self.deadline is not None and time.perf_counter() >= self.deadline)

    def result(self):
        # The caller uses the existing adoption API to read the actual result.
        return self.hint.done()


def wait_for_loaded_hint(task, target, hint):
    seconds = float(os.environ.get('LITEARM_LOADED_HINT_WAIT_S', '-1'))
    if not math.isfinite(seconds) or (seconds < 0 and seconds != -1):
        raise ValueError('LITEARM_LOADED_HINT_WAIT_S must be -1 or finite and nonnegative')
    if not seconds or hint is None or getattr(hint, 'target_name', None) != target['name']:
        return {}
    from isaaclab_pipeline.lookahead import completed_loaded_route

    class AdoptableHint:
        def done(self):
            final = getattr(hint, 'final_future', None)
            if final is None or final.done():
                return hint.done()
            route, _ = completed_loaded_route(hint, target['name'])
            return route is not None

    pending = AdoptableHint()
    if pending.done():
        return {}

    import numpy as np
    from scipy.spatial.transform import Rotation
    from isaaclab_pipeline.grasp_encoder_closure import hand_closed_empty
    from isaaclab_pipeline.grasp_execution import PhysicalGraspFailure
    from isaaclab_pipeline.grasp_runtime_signals import raise_pending_interrupt

    start = task.q()

    def held_state():
        raise_pending_interrupt()
        relative = task.physical_carried_relative()
        reference = task.held_relative_reference
        shift = np.linalg.norm(relative[:3, 3] - reference[:3, 3])
        turn = Rotation.from_matrix(relative[:3, :3].T @ reference[:3, :3]).magnitude()
        if hand_closed_empty(float(task.robot.data.joint_pos[0, task.drive_ids[0]])) or shift > .035 or turn > .35:
            raise PhysicalGraspFailure('Grip lost while waiting for loaded hint')
        arm_reference = getattr(task, 'held_arm_reference_q', None)
        task.check_held_arm_drift(start if arm_reference is None else arm_reference, 'loaded_hint_wait')

    from isaaclab_pipeline.grasp_runtime_io import write_json

    began = time.perf_counter()
    event = dict(target=target['name'], completed=False)
    try:
        ready, elapsed, steps = task.piper_runtime()._await_planner_while_rendering(
            _HintWindow(pending, seconds), 'loaded_hint_wait', step_hook=held_state)
        event.update(completed=True, terminal_or_usable=ready, physics_steps=steps)
    finally:
        event['elapsed_wall_s'] = time.perf_counter() - began
        write_json(task.cycle_dir / 'loaded_hint_wait_event.json', event)
    if ready and steps:
        held_state()
        task.refresh_carried_model(target, 'loaded_hint_wait_model')
    return dict(waited_for_hint=True, hint_wait_s=elapsed, hint_wait_steps=steps,
                hint_ready_after_wait=ready, hint_wait_budget_s=None if seconds == -1 else seconds)
