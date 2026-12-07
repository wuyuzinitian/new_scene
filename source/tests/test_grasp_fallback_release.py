from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import tempfile
import unittest

import numpy as np
import torch

from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.piper_selection_runtime import PiperSelectionRuntime
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES


class FallbackReleaseContract(unittest.TestCase):
    def test_actual_no_release_endpoint_is_a_typed_plan_rejection_not_a_lift_only_success(self):
        from isaaclab_pipeline.grasp_source_planning import compile_actual_loaded_source
        with tempfile.TemporaryDirectory() as directory:
            target=dict(index=0,name='parcel',center=[0.,0.,0.],dimensions=[.1]*3,
                quaternion_wxyz=[1.,0.,0.,0.])
            task=SimpleNamespace(cycle_dir=Path(directory),args=SimpleNamespace(lift_rise_m=.12),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)))),
                drive_ids=[0],hand_ids=[0],jaw_angles=[0.,.7],jaw_gaps=[.128,0.],
                boxes=lambda:[target],frame=lambda:np.eye(4),attached=0,
                planner=SimpleNamespace(_collision_cuboids={},model_provenance={}))
            runner=SimpleNamespace(_scene2_early_drop_contract=Mock(return_value=dict(options=[])),
                loaded_query_scope=lambda *args:nullcontext(),closed_tool=lambda:nullcontext(),
                release_check_counts={},tool_records=[],prepare_scene2_attached_lift=Mock())
            with patch('isaaclab_pipeline.grasp_source_planning.JawPiperSelection',return_value=runner),patch(
                    'isaaclab_pipeline.grasp_source_planning.measured_piper_lift_handoff',
                    return_value=dict(lift_position=[0.,0.,.12])):
                plan=compile_actual_loaded_source(task,target,start=np.zeros(6),tool=np.eye(4),obj=np.eye(4))
            self.assertFalse(plan.success)
            self.assertEqual(plan.status,'NO_LOAD_FEASIBLE_RELEASE_ENDPOINT')
            runner.prepare_scene2_attached_lift.assert_not_called()

    def test_preferred_xy_unreachable_falls_back_to_grid_placements(self):
        from isaaclab_pipeline.grasp_source_planning import JawPiperSelection
        runner=JawPiperSelection.__new__(JawPiperSelection)
        runner.args=SimpleNamespace(jaw_release_search='fixed',jaw_release_center_world_xy=(.34,-.12))
        runner.current_candidate=SimpleNamespace(pose=np.eye(4))
        runner.target=dict(center=[0.,0.,0.],quaternion_wxyz=[1.,0.,0.,0.],dimensions=[.1,.05,.06])
        runner.tool_records=[]
        runner.release_options=None
        calls=[]
        def placements(mode):
            calls.append(mode)
            return [dict(release_position=[0.,0.,.2],predrop_position=[0.,0.,.2],
                drop_quaternion_wxyz=[1.,0.,0.,0.],drop_roll_index=0,release_search_mode=mode)]
        def cache(options):
            mode=options[0]['release_search_mode']
            return [dict(options[0],exact_release_analytic_ik=(mode=='grid'),
                predrop_joint_candidates=([np.zeros(6)] if mode=='grid' else []))]
        runner._jaw_release_placement_options=placements
        runner.cache_jaw_release_options=cache
        runner.checked_release_endpoints=lambda options:[row for row in options if row['exact_release_analytic_ik']]
        result=JawPiperSelection._scene2_early_drop_contract(
            runner,'parcel',runner.target,np.zeros(3),np.zeros(3),None)
        self.assertEqual(calls,['fixed','grid'])
        self.assertEqual(len(result['options']),1)
        self.assertEqual(result['options'][0]['release_search_mode'],'grid')
        self.assertEqual(runner.tool_records[0]['kind'],'held_release_preferred_xy_unreachable')

    def test_fallback_skips_a_geometric_goal_that_fails_the_same_tool_check(self):
        names=tuple(PIPER_ARM_JOINT_NAMES)
        def plan(*args,**kwargs):
            goal=np.full(6,args[2][0])
            return PlannedTrajectory(True,'checked',names,np.array([args[1],goal]),selected_goal=goal)
        planner=SimpleNamespace(robot_family='piper',_attached_payload_box=None,
            tcp_pose=lambda *args:([0.,0.,0.],[1.,0.,0.,0.]),
            nearest_cached_joint_candidate=lambda *args:None,
            check_state=lambda *args:(True,'clear'),plan_pose_interpolated=plan,
            trajectory_tcp_path_efficiency=lambda *args:1.)
        def release(names,start,predrop,position,quaternion):
            path=plan(names,start,position,quaternion)
            record=dict(release_position=position,height_offset_m=0.,success=True,status='checked')
            return path,record,[record]
        runner=SimpleNamespace(planner=planner,args=SimpleNamespace(drop_plan_total_timeout=10.,
            interpolated_joint_speed=5.,suction_ik_solver='analytic'),
            _plan_release_segment=release,tool_release_goal_clear=Mock(side_effect=[False,True]))
        options=[dict(release_position=[x,0.,.4],predrop_position=[x,0.,.4],
            drop_quaternion_wxyz=[1.,0.,0.,0.]) for x in (.30,.34)]
        result=PiperSelectionRuntime._plan_drop_from_actual_lift(runner,names,np.zeros(6),
            [1.,0.,0.,0.],options,fast_path_only=True)
        self.assertIsNotNone(result['trajectory'])
        self.assertTrue(result['attempts'][0]['jaw_release_goal_rejected'])
        self.assertEqual(result['selected_option']['release_position'][0],.34)
        self.assertEqual(runner.tool_release_goal_clear.call_count,2)


if __name__=='__main__':unittest.main()
