from pathlib import Path
from types import SimpleNamespace
import pytest

from isaaclab_pipeline.grasp_clearance_profile import clearance_profile, exit_gap, source_gap
from isaaclab_pipeline.grasp_config import configuration_paths


def test_relaxed_profile_keeps_positive_clearance_and_actuator_limits():
    profile = clearance_profile('simulation-relaxed')
    assert profile.sphere_buffer_m == .0001
    assert profile.target_gap_m == .0001
    assert profile.exit_gap_m == .0005
    assert profile.report()['collision_checks_enabled']
    assert profile.report()['actuator_limits_unchanged']
    assert profile.report()['hardware_validated'] is False


def test_strict_margins_are_preserved_and_unknown_profile_rejected():
    strict = clearance_profile()
    assert (strict.sphere_buffer_m, strict.target_gap_m, strict.exit_gap_m) == (.003, .0005, .005)
    with pytest.raises(ValueError):
        clearance_profile('disabled')


def test_zero_gap_changes_only_margins_and_keeps_existing_model_files_separate():
    zero=clearance_profile('simulation-zero-gap')
    assert (zero.sphere_buffer_m,zero.target_gap_m,zero.exit_gap_m)==(0.,0.,0.)
    assert exit_gap(SimpleNamespace(clearance_profile=zero),.005)==0.
    assert source_gap(SimpleNamespace(clearance_profile=zero,neighbor_gap_m=0.))==0.
    assert set(configuration_paths('convex-clipped',clearance=zero.name)).isdisjoint(
        configuration_paths('convex-clipped',clearance='simulation-relaxed'))


def test_native_margin_is_never_undercut_by_hull_refinement():
    refiner = SimpleNamespace(neighbor_gap_m=.003, clearance_profile=clearance_profile('simulation-relaxed'))
    assert source_gap(refiner) == .003
    refiner.neighbor_gap_m = .0001
    assert source_gap(refiner) == .0001
    assert exit_gap(refiner, .005) == .0005
    assert exit_gap(refiner, 0.) == 0.
    assert source_gap(SimpleNamespace(neighbor_gap_m=.0001)) == .003


@pytest.mark.parametrize('cover', ['aabb', 'convex-clipped'])
def test_relaxed_generated_model_cannot_overwrite_strict_model(cover):
    for urdf in (Path('/tmp/robot_assets/piper.urdf'), Path('/tmp/wall/piper_SIM_DEMO_wall.urdf')):
        strict = configuration_paths(cover, urdf)
        relaxed = configuration_paths(cover, urdf, clearance='simulation-relaxed')
        assert set(strict).isdisjoint(relaxed)
        assert all('simulation_relaxed' in path.name for path in relaxed)
