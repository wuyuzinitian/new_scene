"""Refine released-parcel sphere rejections without changing shared planning."""
from types import MethodType
import os
import time

import numpy as np


def refine_departure(planner, names, positions, released_name, native_state, original):
    report = original(names, positions, released_name, native_state)
    if report.get('passed') or report.get('reason') != 'contact_penetration_increased':
        return report
    refiner = getattr(planner, 'grasp_pad_refiner', None)
    if refiner is None or getattr(planner, '_attached_payload_box', None) is not None:
        return report
    started = time.perf_counter()
    if native_state is None:
        native_state = planner._native_constraint_state(names, positions)
    if native_state is None:
        return report
    from .grasp_loaded_hull import certified_hand_pairs
    from .contact_escape import validate_contact_escape
    checker = planner.motion_gen.world_collision
    index = checker._env_obbs_names[0].index(released_name)
    sizes, poses = [t[0].detach().cpu().numpy().copy()
                    for t in checker._cube_tensor_list[:2]]
    obstacle = dict(name=released_name, dimensions=sizes[index], inverse_pose=poses[index])
    spheres = native_state.robot_spheres[:, 0].detach().cpu().numpy().copy()
    config = planner.motion_gen.kinematics.kinematics_config
    links = config.link_sphere_idx_map.detach().cpu().numpy()
    allowed = {int(value) for value in np.unique(links)}
    certificates = certified_hand_pairs(refiner, names, positions, spheres, links,
        [obstacle], contact_links=allowed, minimum_exit_clearance_m=.005)
    certified = certificates.get(released_name, {})
    if not certified:
        return report
    # Only proxy pairs proved separated at every sample may be removed.
    spheres[:, np.isin(links, list(certified)), 3] = -10.
    refined = validate_contact_escape(spheres, links, [obstacle], allowed)
    if not refined['passed']:
        return report
    return dict(refined, release_hand_hull_certificates=certificates,
                original_sphere_rejection=report,
                other_obstacles_and_self_checked=True,
                release_hull_refinement_s=time.perf_counter()-started)


def install(planner):
    if os.environ.get('GRASP_RELEASE_HULL_REFINEMENT', '0') != '1':
        return
    if getattr(planner, '_grasp_release_refinement_installed', False):
        return
    original = getattr(planner, '_release_departure_from_state', None)
    if original is None:
        return

    def checked(self, names, positions, released_name, native_state):
        return refine_departure(self, names, positions, released_name, native_state, original)

    planner._release_departure_from_state = MethodType(checked, planner)
    planner._grasp_release_refinement_installed = True
