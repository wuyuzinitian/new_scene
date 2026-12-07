import numpy as np
import pytest
from isaaclab_pipeline.grasp_acceleration_audit import AccelerationAudit


def test_time_weighted_duty_does_not_confuse_peak_with_full_utilization():
    audit=AccelerationAudit([5.,5.])
    audit.sample(0.,[0.,0.],[0.,0.])
    audit.sample(.1,[.5,0.],[.6,0.])
    audit.sample(.4,[.5,0.],[.6,0.])
    report=audit.report()
    np.testing.assert_allclose(report['maximum_command_acceleration_rad_s2'],[5.,0.])
    np.testing.assert_allclose(report['maximum_actual_acceleration_rad_s2'],[6.,0.])
    np.testing.assert_allclose(report['command_near_limit_time_fraction_per_joint'],[.25,0.])
    assert report['any_joint_command_near_limit_time_fraction']==.25
    assert report['all_joints_command_near_limit_time_fraction']==0.
    assert report['any_joint_command_exceeds_limit_time_fraction']==0.
    assert not report['commands_modified']


def test_invalid_sample_and_clock_are_rejected():
    audit=AccelerationAudit([5.])
    assert not audit.report()['available']
    audit.sample(1.,[0.],[0.])
    for time,command in [(1.,[0.]),(.5,[0.]),(2.,[np.nan]),(2.,[0.,0.])]:
        with pytest.raises(ValueError):audit.sample(time,command,[0.])


def test_absolute_mean_velocity_and_duty_exclude_callback_time():
    audit=AccelerationAudit([5.])
    audit.sample(0.,[0.],[0.])
    audit.sample(.1,[.5],[.6])
    audit.sample(.3,[.5],[.6],motion=False)
    audit.sample(.4,[0.],[0.])
    report=audit.report()
    np.testing.assert_allclose(report['observed_simulation_s'],.2)
    np.testing.assert_allclose(report['excluded_callback_simulation_s'],.2)
    np.testing.assert_allclose(report['mean_actual_joint_speed_rad_s'],[.3])
    np.testing.assert_allclose(report['mean_command_joint_speed_rad_s'],[.25])
    np.testing.assert_allclose(report['command_near_limit_time_fraction_per_joint'],[1.])
    np.testing.assert_allclose(report['actual_near_command_limit_time_fraction_per_joint'],[1.])
    assert audit.arrays()['motion_interval'].tolist()==[True,True,False,True]
