from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock
import tempfile
import unittest

import numpy as np

from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.grasp_approach import coarse_clear_states,staged_grasp_approach,anchor_joint_polyline
from isaaclab_pipeline.grasp_execution import GraspSortingTask
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES


NAMES=tuple(PIPER_ARM_JOINT_NAMES)


class StagedApproachContract(unittest.TestCase):
    def test_polyline_anchors_keep_vertices_and_do_not_create_controller_stops(self):
        source=np.array([[0.,0.],[.0025,.001],[.001,.003]])
        dense=anchor_joint_polyline(source)
        np.testing.assert_array_equal(dense[[0,-1]],source[[0,-1]])
        self.assertTrue(any(np.array_equal(q,source[1]) for q in dense))
        self.assertLessEqual(np.max(abs(np.diff(dense,axis=0))),.001+1.e-12)
        np.testing.assert_array_equal(source,[[0.,0.],[.0025,.001],[.001,.003]])

    def task(self,directory):
        start=np.zeros(6);goal=np.full(6,.05);far=np.full(6,.1)
        refiner=SimpleNamespace(target=dict(name='parcel'))
        planner=SimpleNamespace(_motion_gen_lock=RLock(),grasp_pad_refiner=refiner,
            tcp_pose=Mock(return_value=([0.,0.,1.],[1.,0.,0.,0.])),
            plan_cartesian_line_interpolated=Mock(return_value=PlannedTrajectory(
                True,'checked',NAMES,positions=np.array([goal,far]))),
            check_states=Mock(side_effect=lambda names,values:[True]*len(values)))
        task=SimpleNamespace(planner=planner,pad_refiner=refiner,attached=None,
            cycle_dir=Path(directory),prepare_plan_timing=Mock(return_value=True),
            joint_path=Mock(side_effect=lambda a,b,**kwargs:PlannedTrajectory(
                True,'far_checked',NAMES,positions=np.array([a,b]))))
        return task,start,goal

    def test_reverse_insertion_preserves_near_branch_and_rechecks_joined_curve(self):
        with tempfile.TemporaryDirectory() as directory:
            task,start,goal=self.task(directory)
            plan,report=staged_grasp_approach(task,start,goal)
            self.assertTrue(plan.success);self.assertTrue(report['passed'])
            np.testing.assert_array_equal(plan.positions[0],start)
            np.testing.assert_array_equal(plan.positions[-1],goal)
            np.testing.assert_allclose(task.planner.plan_cartesian_line_interpolated.call_args.args[2],[0.,0.,.97])
            self.assertEqual(task.joint_path.call_args.kwargs,dict(allow_trajopt=True))
            self.assertGreater(report['attempts'][0]['cubic_samples'],2)
            task.prepare_plan_timing.assert_called_once()

    def test_coarse_query_restores_refiner_even_on_exception(self):
        refiner=object();planner=SimpleNamespace(_motion_gen_lock=RLock(),grasp_pad_refiner=refiner)
        def fail(*args):
            self.assertIsNone(planner.grasp_pad_refiner)
            raise RuntimeError('native query fault')
        planner.check_states=fail
        with self.assertRaises(RuntimeError):coarse_clear_states(planner,NAMES,[np.zeros(6)])
        self.assertIs(planner.grasp_pad_refiner,refiner)

    def test_precise_only_far_endpoint_cannot_become_a_motiongen_goal(self):
        with tempfile.TemporaryDirectory() as directory:
            task,start,goal=self.task(directory)
            task.planner.check_states.side_effect=lambda names,values:[task.planner.grasp_pad_refiner is not None]*len(values)
            plan,report=staged_grasp_approach(task,start,goal)
            self.assertFalse(plan.success);task.joint_path.assert_not_called()
            self.assertEqual(len(report['attempts']),3)

    def test_joined_cubic_collision_cannot_be_accepted_from_clear_legs(self):
        with tempfile.TemporaryDirectory() as directory:
            task,start,goal=self.task(directory)
            task.planner.check_states.side_effect=lambda names,values:[len(values)==1]*len(values)
            plan,report=staged_grasp_approach(task,start,goal)
            self.assertFalse(plan.success);task.prepare_plan_timing.assert_not_called()
            self.assertTrue(all(not row['cubic_clear'] for row in report['attempts']))

    def test_anchored_join_requires_its_own_complete_collision_check(self):
        with tempfile.TemporaryDirectory() as directory:
            task,start,goal=self.task(directory)
            task.planner.check_states.side_effect=lambda names,values:[len(values)==1 or len(values)>100]*len(values)
            plan,report=staged_grasp_approach(task,start,goal)
            self.assertTrue(plan.success)
            self.assertFalse(report['attempts'][0]['cubic_clear'])
            self.assertTrue(report['attempts'][0]['anchored_join']['cubic_clear'])
            self.assertGreater(len(plan.positions),3)

    def test_insertion_cannot_silently_switch_its_selected_near_ik_branch(self):
        with tempfile.TemporaryDirectory() as directory:
            task,start,goal=self.task(directory)
            task.planner.plan_cartesian_line_interpolated.return_value.positions[0]+=.1
            plan,_=staged_grasp_approach(task,start,goal)
            self.assertFalse(plan.success);task.joint_path.assert_not_called()

    def test_timing_failure_or_carried_payload_never_accepted(self):
        for kind in ('timing','attached'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as directory:
                task,start,goal=self.task(directory)
                if kind=='timing':task.prepare_plan_timing.return_value=False
                else:task.attached=1
                plan,_=staged_grasp_approach(task,start,goal)
                self.assertFalse(plan.success)
                if kind=='attached':task.joint_path.assert_not_called()

    def test_raw_motiongen_is_skipped_only_for_proven_raw_endpoint_collision(self):
        for clear in (False,True):
            with self.subTest(clear=clear):
                failed=PlannedTrajectory(False,'interpolated_collision',NAMES)
                refiner=SimpleNamespace(target=dict(name='parcel'))
                planner=SimpleNamespace(_motion_gen_lock=RLock(),grasp_pad_refiner=refiner,
                    tcp_pose=Mock(return_value=([0.,0.,1.],[1.,0.,0.,0.])),
                    plan_pose_interpolated=Mock(return_value=failed),
                    check_states=Mock(return_value=[True,clear]),
                    plan_joint_positions=Mock(return_value=PlannedTrajectory(True,'optimized',NAMES)))
                task=SimpleNamespace(planner=planner,pad_refiner=refiner,attached=None)
                plan=GraspSortingTask.joint_path(task,np.zeros(6),np.full(6,.1),allow_graph=False)
                self.assertEqual(plan.success,clear)
                self.assertEqual(planner.plan_joint_positions.call_count,int(clear))
                self.assertIs(planner.grasp_pad_refiner,refiner)


if __name__=='__main__':unittest.main()
