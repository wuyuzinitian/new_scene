from types import SimpleNamespace
import numpy as np
from scripts.benchmark_grasp_acceleration_grid import dense_validation,refine_conservative_intervals


def test_grid_benchmark_validation_checks_speed_acceleration_and_torque():
    robot=SimpleNamespace(speed=np.array([5.]),effort=np.array([16.]),
        acceleration_limits=np.array([5.]),inverse_dynamics_batch=lambda q,v,a:a)
    values=dict(timing_grid=np.array([0.,.5,1.]),timing_times=np.array([0.,1.,2.]),
        timing_speeds=np.array([0.,1.,0.]),path_knots=np.array([0.,1.]),
        path_positions=np.array([[0.],[5.]]),path_spline_coefficients=np.array([0.,0.,5.,0.]).reshape(4,1,1))
    report=dense_validation(values,robot)
    assert report['passed'] and report['validation_samples']>=20001
    np.testing.assert_allclose(report['any_joint_near_acceleration_limit_fraction'],1.)
    for factor in (2.,):
        bad=dict(values,path_spline_coefficients=values['path_spline_coefficients']*factor)
        assert not dense_validation(bad,robot)['passed']
    robot.effort=np.array([4.])
    assert not dense_validation(values,robot)['passed']


def test_adaptive_refinement_targets_bernstein_slack_and_preserves_all_knots():
    # Acceleration is4.5+t-t^2: true maximum4.75, Bernstein middle control5.
    coefficients=np.array([-.4/6.,1./6.,4.5,0.]).reshape(4,1,1)
    values=dict(timing_grid=np.array([0.,1.]),timing_times=np.array([0.,2.**.5]),
        timing_speeds=np.array([0.,2.**.5]),path_knots=np.array([0.,1.]),
        path_positions=np.array([[0.],[coefficients[:,0,0].sum()]]),path_spline_coefficients=coefficients)
    grid,count=refine_conservative_intervals(values,np.array([5.]))
    assert count==1
    np.testing.assert_array_equal(grid,[0.,.25,.5,.75,1.])
    # A true acceleration bound must not be reclassified as false-active.
    values['path_spline_coefficients']=np.array([0.,0.,5.,0.]).reshape(4,1,1)
    grid,count=refine_conservative_intervals(values,np.array([5.]))
    assert count==0
