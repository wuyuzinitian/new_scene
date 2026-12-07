from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np

from isaaclab_pipeline.grasp_execution import GraspSortingTask
from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES


def path(first,last,success=True):
    return PlannedTrajectory(success,'checked' if success else 'blocked',tuple(PIPER_ARM_JOINT_NAMES),
        positions=np.stack([np.full(6,first),np.full(6,last)]))


def prepare(plan,label,parameters=None):
    plan.prepared_dynamics={'unit_test_only':True}
    return True


class LoadedPairContract(unittest.TestCase):
    def lift_task(self,directory):
        return SimpleNamespace(frame=lambda:np.eye(4),attached=None,cycle_dir=Path(directory),
            contact_links=('pad',),prepare_plan_timing=prepare,
            dynamics=SimpleNamespace(static_reports=lambda rows,*args:[dict(passed=True) for _ in rows]),
            planner=SimpleNamespace(plan_contact_escape_interpolated=Mock(return_value=path(0.,.01)),
                check_attached_transfer=Mock(return_value=dict(passed=True))))

    def test_next_spatial_lift_is_tried_when_first_cannot_continue(self):
        with tempfile.TemporaryDirectory() as directory,patch(
                'isaaclab_pipeline.grasp_execution.world_clearance_reports',
                return_value=[dict(passed=True)]):
            task=self.lift_task(directory)
            task.planner.plan_cartesian_line_interpolated=Mock(side_effect=[path(.01,.1),path(.01,.2)])
            ends=[]
            def continuation(plan):
                ends.append(plan.positions[-1,0])
                return ends[-1]>.15
            result=GraspSortingTask.lift_path(task,dict(name='parcel'),start=np.zeros(6),
                tool=np.eye(4),obj=np.eye(4),timing_override={},continuation=continuation)
            self.assertTrue(result.success)
            np.testing.assert_allclose(ends,[.1,.2])
            np.testing.assert_allclose(result.positions[-1],np.full(6,.2))

    def test_rotation_fallback_checks_continuation_for_each_goal_not_only_first(self):
        with tempfile.TemporaryDirectory() as directory,patch(
                'isaaclab_pipeline.grasp_execution.world_clearance_reports',
                side_effect=lambda planner,names,rows:[dict(passed=True) for _ in rows]):
            task=self.lift_task(directory)
            task.planner.plan_cartesian_line_interpolated=Mock(return_value=path(.01,.1,False))
            task.planner.analytic_batch_goal_candidates=Mock(return_value=[[
                dict(joint_positions=np.full(6,.1)),dict(joint_positions=np.full(6,.2))]])
            task.planner.plan_fixed_goal_options_interpolated=Mock(return_value=[path(.01,.1),path(.01,.2)])
            ends=[]
            def continuation(plan):
                ends.append(plan.positions[-1,0]);return ends[-1]>.15
            result=GraspSortingTask.lift_path(task,dict(name='parcel'),start=np.zeros(6),
                tool=np.eye(4),obj=np.eye(4),timing_override={},continuation=continuation)
            self.assertTrue(result.success)
            np.testing.assert_allclose(ends,[.1,.2])
            rows=json.loads((Path(directory)/'lift_proposals.json').read_text())['rotation_attempts']
            self.assertEqual([row['continuation_passed'] for row in rows],[False,True])

    def test_pair_search_binds_selected_transport_to_accepted_lift_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            lifts=[path(0.,.1),path(0.,.2)]
            for plan in lifts:prepare(plan,'test')
            def search(*args,**kwargs):
                for plan in lifts:
                    if kwargs['continuation'](plan):return plan
                return path(0.,0.,False)
            good=path(.2,.3);prepare(good,'test')
            task=SimpleNamespace(lift_path=search,cycle_dir=Path(directory),
                planner=SimpleNamespace(tcp_pose=lambda names,q:([0.,0.,float(q[0])],[1.,0.,0.,0.])),
                transport_path=Mock(side_effect=[path(.1,.3,False),good]))
            result=GraspSortingTask.plan_loaded_transfer(task,dict(name='parcel'),start=np.zeros(6),
                tool=np.eye(4),obj=np.eye(4),parameters={},hand_angle=.3,label_prefix='test_')
            self.assertTrue(result.success)
            self.assertIs(result.prepared_loaded_route['transport'],good)
            self.assertEqual([row['passed'] for row in result.prepared_loaded_route['attempts']],[False,True])
            np.testing.assert_array_equal(task.transport_path.call_args.kwargs['start'],np.full(6,.2))

    def test_first_lift_tier_defers_without_discarding_alternate_lifts(self):
        with tempfile.TemporaryDirectory() as directory:
            lifts=[path(0.,.1),path(0.,.2)]
            for plan in lifts:prepare(plan,'test')
            def search(*args,**kwargs):
                for plan in lifts:
                    if kwargs['continuation'](plan):return plan
                return path(0.,0.,False)
            good=path(.2,.3);prepare(good,'test')
            task=SimpleNamespace(lift_path=search,cycle_dir=Path(directory),
                planner=SimpleNamespace(tcp_pose=lambda names,q:([0.,0.,float(q[0])],[1.,0.,0.,0.])),
                transport_path=Mock(side_effect=[path(.1,.3,False),path(.1,.3,False),good]))
            kwargs=dict(start=np.zeros(6),tool=np.eye(4),obj=np.eye(4),parameters={},hand_angle=.3)
            deferred=GraspSortingTask.plan_loaded_transfer(task,dict(name='parcel'),first_lift_only=True,**kwargs)
            self.assertFalse(deferred.success)
            self.assertEqual(deferred.status,'DEFERRED_ALTERNATE_LIFT_SEARCH')
            self.assertEqual(task.transport_path.call_count,1)
            report=json.loads((Path(directory)/'held_loaded_pair_search.json').read_text())
            self.assertFalse(report['passed'] or report['search_complete'])
            complete=GraspSortingTask.plan_loaded_transfer(task,dict(name='parcel'),**kwargs)
            self.assertTrue(complete.success)
            self.assertIs(complete.prepared_loaded_route['transport'],good)
            self.assertEqual(task.transport_path.call_count,3)

    def test_complete_tier_resumes_checked_lifts_without_regenerating_them(self):
        with tempfile.TemporaryDirectory() as directory:
            lifts=[path(0.,.1),path(0.,.2)]
            for plan in lifts:prepare(plan,'test')
            first=path(.1,.3,False);second=path(.2,.3,False);good=path(.2,.3)
            prepare(good,'test')
            first.resume_loaded_search=Mock(return_value=path(.1,.3,False))
            second.resume_loaded_search=Mock(return_value=good)
            def search(*args,**kwargs):
                for plan in lifts:
                    if kwargs['continuation'](plan):return plan
                return path(0.,0.,False)
            task=SimpleNamespace(lift_path=Mock(side_effect=search),cycle_dir=Path(directory),
                planner=SimpleNamespace(tcp_pose=lambda names,q:([0.,0.,float(q[0])],[1.,0.,0.,0.])),
                transport_path=Mock(side_effect=[first,second]))
            result=GraspSortingTask.plan_loaded_transfer(task,dict(name='parcel'),start=np.zeros(6),
                tool=np.eye(4),obj=np.eye(4),parameters={},hand_angle=.3)
            self.assertIs(result,lifts[1])
            self.assertIs(result.prepared_loaded_route['transport'],good)
            task.lift_path.assert_called_once()
            self.assertEqual(task.transport_path.call_count,2)
            first.resume_loaded_search.assert_called_once_with()
            second.resume_loaded_search.assert_called_once_with()
            self.assertEqual([r['search_tier'] for r in result.prepared_loaded_route['attempts']],
                ['interpolated','interpolated','complete','complete'])


class PairedTransportRevalidation(unittest.TestCase):
    def task(self,directory):
        reference=np.eye(4)
        return SimpleNamespace(attached=0,cycle_dir=Path(directory),held_relative_reference=reference,
            q=lambda:np.full(6,.10001),assets=[SimpleNamespace(dimensions_m=(.1,.1,.1))],
            frame=lambda:np.eye(4),carried_pose=lambda:(np.eye(4),np.eye(4),np.eye(4)),
            contact_links=('pad',),planner=SimpleNamespace(
                tcp_pose=lambda *args:([.35,0.,.35],[1.,0.,0.,0.]),
                check_attached_transfer=Mock(return_value=dict(passed=True))),
            opening_sweep_at=Mock(return_value=dict(passed=True)),
            timing_parameters=Mock(return_value=dict(actual_payload=True)),
            prepare_plan_timing=Mock(side_effect=prepare),dynamics=SimpleNamespace(model_signature='model'))

    def test_measured_start_and_dynamics_rebind_without_mutating_cached_source_or_slip_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.task(directory);original=path(.1,.2);before=original.positions.copy()
            reference=task.held_relative_reference
            curve=SimpleNamespace(collision_samples=lambda:np.stack([task.q(),np.full(6,.2)]))
            with patch('isaaclab_pipeline.grasp_execution.reuse_prepared_dynamics',return_value=(curve,{})) as reuse:
                result=GraspSortingTask.revalidate_paired_transport(task,original,dict(name='parcel',index=0))
            self.assertIsNotNone(result)
            np.testing.assert_array_equal(result.positions[0],task.q())
            np.testing.assert_array_equal(original.positions,before)
            self.assertIs(task.held_relative_reference,reference)
            self.assertEqual(task.planner.check_attached_transfer.call_count,2)
            self.assertTrue(reuse.call_args.args[3]['actual_payload'])

    def test_unsafe_source_opening_timing_or_retimed_curve_never_reuses_path(self):
        for fault in ('source','opening','timing','retimed','region','payload'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as directory:
                task=self.task(directory)
                if fault=='source':task.planner.check_attached_transfer.return_value=dict(passed=False)
                elif fault=='opening':task.opening_sweep_at.return_value=dict(passed=False)
                elif fault=='timing':task.prepare_plan_timing.side_effect=None;task.prepare_plan_timing.return_value=False
                elif fault=='retimed':task.planner.check_attached_transfer.side_effect=[dict(passed=True),dict(passed=False)]
                elif fault=='region':
                    local=np.eye(4);local[0,3]=-.3
                    task.carried_pose=lambda:(np.eye(4),np.eye(4),local)
                else:task.attached=1
                curve=SimpleNamespace(collision_samples=lambda:np.stack([task.q(),np.full(6,.2)]))
                with patch('isaaclab_pipeline.grasp_execution.reuse_prepared_dynamics',return_value=(curve,{})):
                    self.assertIsNone(GraspSortingTask.revalidate_paired_transport(
                        task,path(.1,.2),dict(name='parcel',index=0)))
                report=json.loads((Path(directory)/'paired_transport_revalidation.json').read_text())
                self.assertFalse(report['passed'])


if __name__=='__main__':
    unittest.main()
