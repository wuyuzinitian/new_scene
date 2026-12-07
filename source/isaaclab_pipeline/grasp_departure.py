"""Piper's checked release-to-next-pick contact-exit context for jaw tools."""
import numpy as np
from .piper_asset import PIPER_ARM_JOINT_NAMES


def sync_departure_context(task, boxes):
    name=getattr(task,'released_departure_target',None)
    departure_cycle=getattr(task,'released_departure_cycle',None)
    current_cycle=getattr(task,'active_cycle',None)
    eligible=bool(name is not None and getattr(task,'attached',None) is None and
        (departure_cycle is None or current_cycle==departure_cycle) and
        any(box['name']==name and box['index'] in task.finished for box in boxes))
    task.planner.release_departure_obstacle=name if eligible else None


def departure_start_report(task):
    """Permission to SEARCH only; every resulting path still needs exit proof."""
    name=getattr(task.planner,'release_departure_obstacle',None)
    if name is None or getattr(task,'attached',None) is not None:
        return dict(search_allowed=False,reason='no_unloaded_release_context')
    angle=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
    if not np.isfinite(angle) or abs(angle)>.005:
        return dict(search_allowed=False,reason='hand_not_open')
    return task.planner.check_release_departure_start(PIPER_ARM_JOINT_NAMES,task.q(),name)


def unloaded_curve_clear(task,positions):
    if getattr(task.planner,'release_departure_obstacle',None) is not None:
        return bool(task.planner.check_execution_curve(PIPER_ARM_JOINT_NAMES,positions)['passed'])
    return bool(all(task.planner.check_states(PIPER_ARM_JOINT_NAMES,positions)))
