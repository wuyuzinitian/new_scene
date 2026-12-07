import threading
import sys
from types import SimpleNamespace, ModuleType
import numpy as np
import pytest

from litearm_migration.lift_paths import LiftPathChecks
from litearm_migration.payload_cover import fit_source_hull


def test_source_payload_cover_includes_interior_and_surface():
    vertices = np.array([[x, y, z] for x in (-.09, .09) for y in (-.06, .06) for z in (-.05, .05)])
    centers, radii, report = fit_source_hull(vertices, 128)
    rng = np.random.default_rng(3)
    points = np.vstack([vertices, rng.uniform(vertices.min(0), vertices.max(0), (10000, 3))])
    assert len(centers) <= 128
    assert np.max(np.min(np.linalg.norm(points[:, None]-centers[None], axis=-1)-radii, axis=1)) < 1e-8
    assert report['fitting_source'] == 'physical_source_convex_hull'


def test_transfer_keeps_full_collision_checks_without_exit_history():
    class Planner(LiftPathChecks):
        _motion_gen_lock = threading.RLock()
        _attached_payload_box = {'name': 'parcel'}
        def check_states(self, names, rows):
            self.checked = rows.copy()
            return [True, False]
        def _loaded_states_without_exit(self, names, rows):
            return np.asarray(self.check_states(names, rows))
    planner = Planner()
    rows = np.zeros((2, 7))
    report = planner.check_attached_transfer(list(range(7)), rows, 'parcel')
    assert not report['passed']
    assert report['invalid_sample_indices'] == [1]
    assert report['exit_history_check'] is False
    np.testing.assert_array_equal(planner.checked, rows)
    assert not planner.check_attached_transfer(list(range(7)), rows, 'other')['passed']
    with pytest.raises(ValueError):
        planner.check_attached_transfer(list(range(7)), np.empty((0, 7)), 'parcel')


@pytest.mark.parametrize('obstacle,other_link,expected', [
    ('support', 2, False),
    ('parcel_07', 2, False),
    ('parcel_07', 17, True),
    ('support', 17, False),
])
def test_initial_contact_exemption_does_not_disable_other_links(
        monkeypatch, obstacle, other_link, expected):
    module = ModuleType('curobo.types.state')
    module.JointState = SimpleNamespace(from_position=lambda *a, **kw: None)
    monkeypatch.setitem(sys.modules, 'curobo.types.state', module)
    class Tensor:
        def __init__(self, values): self.values = np.asarray(values)
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return self.values
    balls = np.array([[[0, 0, 0, .1], [2, 0, 0, .1]],
                      [[0, 0, 0, .1], [0, 0, 0, .1]]])
    balls = np.tile(balls, (301, 1, 1))
    config = SimpleNamespace(link_sphere_idx_map=Tensor([14, other_link]),
        link_name_to_idx_map={'graspgen_base': 14, 'rq_left_inner_finger': 17, 'arm': 2})
    checker = SimpleNamespace(_env_obbs_names=[[obstacle]],
        _cube_tensor_list=[[Tensor([[1, 1, 1]])], [Tensor([[0, 0, 0, 1, 0, 0, 0]])], [Tensor([True])]])
    class Planner(LiftPathChecks):
        joint_names = ['q']
        tensor_args = SimpleNamespace(to_device=lambda x: x)
        motion_gen = SimpleNamespace(world_collision=checker,
            kinematics=SimpleNamespace(kinematics_config=config),
            compute_kinematics=lambda state: SimpleNamespace(robot_spheres=Tensor(balls)))
        def set_obstacle_states(self, values): self.last_states = values
        def check_states(self, names, rows): return np.ones(len(rows), dtype=bool)
    planner = Planner()
    result = planner._loaded_states_without_exit(['q'], np.zeros((len(balls), 1)))
    assert result.tolist() == [True, expected] * 301
    assert planner.last_states == [(obstacle, True)]
    assert planner.last_initial_contact_exemptions == [
        {'obstacle': obstacle, 'link_indices': [14, 17] if obstacle.startswith('parcel_') else [14]}]
