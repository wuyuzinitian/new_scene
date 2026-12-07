from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np

from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.grasp_execution import GraspSortingTask,PhysicalGraspFailure
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES
from isaaclab_pipeline.dynamics_client import DynamicsCurve,prepare_dynamics_result


class SeatedTransferContract(unittest.TestCase):
    def fixture(self,directory):
        names=tuple(PIPER_ARM_JOINT_NAMES)
        combined=PlannedTrajectory(True,'source',names,
            positions=np.stack((np.zeros(6),np.full(6,.1),np.full(6,.2))))
        transport=PlannedTrajectory(True,'actual_measured_transport',names,
            positions=np.stack((np.full(6,.1),np.full(6,.3))))
        order=[];runtime=SimpleNamespace(playback=Mock(side_effect=lambda p,n,**kw:order.append(n)))
        task=SimpleNamespace(cycle_dir=Path(directory),contact_links=('pad',),next_release_context=object(),
            timing_parameters=lambda:{},dynamics=SimpleNamespace(model_signature='model'),
            planner=SimpleNamespace(check_attached_transfer=Mock(return_value=dict(passed=True))),
            prepare_plan_timing=Mock(side_effect=lambda p,n:setattr(p,'prepared_dynamics',{}) or True),
            piper_runtime=lambda:runtime,refresh_carried_model=Mock(side_effect=lambda *a:order.append('rebind')),
            transport_path=Mock(side_effect=lambda t:order.append('actual_plan') or transport),
            set_next_release_context=Mock(side_effect=lambda t:order.append('release_context')),
            physical_carried_relative=lambda:np.eye(4))
        confirm=Mock(side_effect=lambda:order.append('physical_lift_confirmed'))
        return task,combined,transport,runtime,confirm,order

    def test_confirm_actual_lift_before_rebinding_and_planning_from_measured_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            task,combined,transport,runtime,confirm,order=self.fixture(directory)
            before=combined.positions.copy();release=Mock(return_value=True)
            curve=SimpleNamespace(collision_samples=lambda:np.stack((np.zeros(6),np.full(6,.1))))
            with patch('isaaclab_pipeline.grasp_execution.reuse_prepared_dynamics',return_value=(curve,{})):
                GraspSortingTask.execute_seated_transfer(task,combined,1,dict(name='parcel'),confirm,release)
            self.assertEqual(order,['physical_seating_lift','physical_lift_confirmed','rebind',
                'actual_plan','release_context','seated_transport'])
            self.assertIsNone(task.next_release_context)
            np.testing.assert_array_equal(combined.positions,before)
            self.assertIs(runtime.playback.call_args.args[0],transport)
            self.assertIs(runtime.playback.call_args.kwargs['events'][0]['callback'],release)
            self.assertEqual(task.planner.check_attached_transfer.call_count,2)

    def test_failed_actual_lift_does_not_fake_rebind_or_transport(self):
        with tempfile.TemporaryDirectory() as directory:
            task,combined,_,runtime,confirm,_=self.fixture(directory)
            confirm.side_effect=PhysicalGraspFailure('Only21mm physical rise')
            curve=SimpleNamespace(collision_samples=lambda:combined.positions[:2])
            with patch('isaaclab_pipeline.grasp_execution.reuse_prepared_dynamics',return_value=(curve,{})):
                with self.assertRaises(PhysicalGraspFailure):
                    GraspSortingTask.execute_seated_transfer(task,combined,1,dict(name='parcel'),confirm,Mock())
            task.refresh_carried_model.assert_not_called()
            task.transport_path.assert_not_called()
            self.assertEqual(runtime.playback.call_count,1)

    def test_invalid_new_lift_curve_cannot_be_executed(self):
        with tempfile.TemporaryDirectory() as directory:
            task,combined,_,runtime,confirm,_=self.fixture(directory)
            task.planner.check_attached_transfer.return_value=dict(passed=False)
            with self.assertRaises(PhysicalGraspFailure):
                GraspSortingTask.execute_seated_transfer(task,combined,1,dict(name='parcel'),confirm,Mock())
            runtime.playback.assert_not_called()
            confirm.assert_not_called()

    def test_real_prepared_dynamics_interface_is_used_in_the_declared_argument_order(self):
        with tempfile.TemporaryDirectory() as directory:
            task,combined,_,runtime,confirm,_=self.fixture(directory)
            def prepare(plan,label):
                curve=DynamicsCurve(dict(timing_grid=[0.,1.],timing_times=[0.,1.],
                    timing_speeds=[1.,1.],path_knots=[0.,1.],path_positions=plan.positions))
                plan.prepared_dynamics=prepare_dynamics_result(plan.positions,plan.joint_names,
                    {},curve,{},0.,'model')
                return True
            task.prepare_plan_timing=prepare
            GraspSortingTask.execute_seated_transfer(task,combined,1,dict(name='parcel'),confirm,Mock())
            self.assertEqual(runtime.playback.call_count,2)


if __name__=='__main__':unittest.main()
