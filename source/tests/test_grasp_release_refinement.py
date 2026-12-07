from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_release_refinement import install, refine_departure


def fixture():
    checker = SimpleNamespace(_env_obbs_names=[['released']], _cube_tensor_list=[
        torch.tensor([[[.1, .1, .1, 0.]]]),
        torch.tensor([[[0., 0., 0., 1., 0., 0., 0., 0.]]])])
    config = SimpleNamespace(link_sphere_idx_map=torch.tensor([16, 2]))
    planner = SimpleNamespace(grasp_pad_refiner=object(), _attached_payload_box=None,
        motion_gen=SimpleNamespace(world_collision=checker,
            kinematics=SimpleNamespace(kinematics_config=config)))
    state = SimpleNamespace(robot_spheres=torch.tensor([
        [[[0., 0., 0., .02], [1., 0., 0., .01]]],
        [[[0., 0., 0., .02], [1., 0., 0., .01]]]]))
    original = Mock(return_value=dict(passed=False, reason='contact_penetration_increased'))
    return planner, state, original


def test_only_positive_certificate_refines_released_tool_proxy():
    planner, state, original = fixture()
    with patch('isaaclab_pipeline.grasp_loaded_hull.certified_hand_pairs',
               return_value={'released': {16: {'minimum_certified_gap_m': .01}}}):
        report = refine_departure(planner, ['q'], [[0.], [1.]], 'released', state, original)
    assert report['passed']
    assert report['other_obstacles_and_self_checked']
    assert np.all(state.robot_spheres.numpy()[..., 3] > 0.)


def test_no_certificate_preserves_failure():
    planner, state, original = fixture()
    with patch('isaaclab_pipeline.grasp_loaded_hull.certified_hand_pairs', return_value={}):
        assert refine_departure(planner, ['q'], [[0.], [1.]], 'released', state, original) == original.return_value


def test_uncertified_arm_collision_still_rejected():
    planner, state, original = fixture()
    state.robot_spheres[1, 0, 1, :3] = 0.
    with patch('isaaclab_pipeline.grasp_loaded_hull.certified_hand_pairs', return_value={'released': {16: {}}}):
        assert not refine_departure(planner, ['q'], [[0.], [1.]], 'released', state, original)['passed']


def test_other_world_failures_and_loaded_paths_not_refined():
    planner, state, original = fixture()
    for reason, payload in [('other_obstacle_or_self_collision', None),
                            ('contact_penetration_increased', {'name': 'held'})]:
        original.return_value = dict(passed=False, reason=reason)
        planner._attached_payload_box = payload
        with patch('isaaclab_pipeline.grasp_loaded_hull.certified_hand_pairs') as exact:
            assert not refine_departure(planner, ['q'], [[0.]], 'released', state, original)['passed']
            exact.assert_not_called()


def test_install_is_idempotent():
    planner = SimpleNamespace(_release_departure_from_state=Mock(return_value={'passed': True}))
    with patch.dict('os.environ', {'GRASP_RELEASE_HULL_REFINEMENT': '1'}):
        install(planner)
        installed = planner._release_departure_from_state
        install(planner)
    assert planner._release_departure_from_state is installed
    assert installed([], [], 'released', None)['passed']
