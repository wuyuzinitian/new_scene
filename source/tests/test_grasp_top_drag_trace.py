from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch,Mock

from isaaclab_pipeline.grasp_top_drag import execute_top_drag_phase,edge_reposition_outcome,refresh_deferred_edge_observations,observed_edge_motion_verified,edge_retry_after_stroke


class TopDragPhaseTraceContract(unittest.TestCase):
    def test_partial_side_pad_motion_does_not_claim_side_access_is_ready_for_grasp(self):
        event=dict(observed_change=dict(changed=True),outward_tool_travel_m=.05,
            final_support=dict(passed=True),contact_mode='pad-side')
        self.assertFalse(edge_retry_after_stroke(event))
        event['proposal']=dict(edge_access=dict(partial_observed_stroke=True))
        self.assertFalse(edge_retry_after_stroke(event))
        event['proposal']['edge_access']['partial_observed_stroke']=False
        self.assertTrue(edge_retry_after_stroke(event))
        event['contact_mode']='tips';event['proposal']['edge_access']['partial_observed_stroke']=True
        self.assertTrue(edge_retry_after_stroke(event))

    def test_each_edge_round_discards_old_cloud_and_uses_normal_acquisition(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(out=Path(directory),reposition_observations={4:'stale'})
            def acquire(index,attempt):
                self.assertEqual(task.reposition_observations,{})
                self.assertEqual(task.cycle_dir,task.out/'cycle_002')
                self.assertTrue(task.cycle_dir.is_dir())
                task.reposition_observations={4:'fresh',3:'other'}
            task.acquire_choice=Mock(side_effect=acquire)
            refreshed=refresh_deferred_edge_observations(task,2,target_index=4)
            self.assertEqual(refreshed,dict(cached_observed_parcels=[4],direct_choice=None))
            self.assertEqual(task.reposition_observations,{4:'fresh'})
            task.acquire_choice.assert_called_once_with(2,0)

    def test_failed_fresh_acquisition_never_leaves_old_edge_cloud(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(out=Path(directory),reposition_observations={4:'stale'},
                acquire_choice=Mock(side_effect=RuntimeError('camera')))
            with self.assertRaisesRegex(RuntimeError,'camera'):refresh_deferred_edge_observations(task,1)
            self.assertEqual(task.reposition_observations,{})

    def test_observed_motion_reenables_model_without_hidden_mesh_success(self):
        event=dict(observed_change=dict(changed=True),outward_tool_travel_m=.01,final_support=dict(passed=True))
        self.assertTrue(observed_edge_motion_verified(event))
        self.assertFalse(edge_reposition_outcome(event)['edge_exposure_verified'])
        event['outward_tool_travel_m']=.001
        self.assertFalse(observed_edge_motion_verified(event))

    def test_fresh_normal_grasp_is_not_rejected_by_edge_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            choice=dict(target=dict(index=4))
            task=SimpleNamespace(out=Path(directory),reposition_observations={4:'old'},
                acquire_choice=Mock(return_value=choice))
            refreshed=refresh_deferred_edge_observations(task,2,target_index=4)
            self.assertIs(refreshed['direct_choice'],choice)
    def test_scene_change_is_not_misreported_as_edge_success(self):
        event=dict(observed_change=dict(changed=True),outward_tool_travel_m=.01,
            final_support=dict(passed=True),edge_exposure_success_metric=dict(actual_source_mesh_overhang_m=-.02))
        self.assertEqual(edge_reposition_outcome(event),dict(requires_fresh_rgbd=True,edge_exposure_verified=False))
        event['edge_exposure_success_metric']['actual_source_mesh_overhang_m']=.02
        self.assertEqual(edge_reposition_outcome(event),dict(requires_fresh_rgbd=True,edge_exposure_verified=True))

    def test_exposure_without_observation_or_support_is_not_accepted(self):
        for observation,support in ((False,True),(True,False)):
            event=dict(observed_change=dict(changed=observation),outward_tool_travel_m=.01,
                final_support=dict(passed=support),edge_exposure_success_metric=dict(actual_source_mesh_overhang_m=.02))
            self.assertEqual(edge_reposition_outcome(event),dict(requires_fresh_rgbd=False,edge_exposure_verified=False))

    def test_occluded_physical_contact_requires_refresh_not_false_success(self):
        event=dict(observed_change=dict(changed=False,visible_fraction=.72),outward_tool_travel_m=.014,
            execution=dict(observed_target_contact=True),final_support=dict(passed=True),
            edge_exposure_success_metric=dict(actual_source_mesh_overhang_m=-.026))
        self.assertEqual(edge_reposition_outcome(event),dict(requires_fresh_rgbd=True,edge_exposure_verified=False))
        event['final_support']['passed']=False
        self.assertEqual(edge_reposition_outcome(event),dict(requires_fresh_rgbd=False,edge_exposure_verified=False))

    def test_contact_during_press_discards_geometry_without_claiming_useful_motion(self):
        event=dict(observed_change=dict(changed=False),outward_tool_travel_m=0.,
            press_execution=dict(observed_target_contact=True),final_support=dict(passed=True))
        self.assertEqual(edge_reposition_outcome(event),dict(requires_fresh_rgbd=True,edge_exposure_verified=False))

    def test_press_and_drag_do_not_overwrite_each_other(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(cycle_dir=Path(directory));seen=[]
            def execute(task,*args,**kwargs):
                seen.append(task.cycle_dir)
                return dict(executed=True)
            with patch('isaaclab_pipeline.grasp_top_drag.execute_guarded_push',side_effect=execute):
                for label in ('press','drag'):
                    execute_top_drag_phase(task,label,None,{},[])
                    self.assertEqual(task.cycle_dir,Path(directory))
            self.assertEqual(seen,[Path(directory)/'press',Path(directory)/'drag'])

    def test_phase_directory_restores_on_control_error(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(cycle_dir=Path(directory))
            with patch('isaaclab_pipeline.grasp_top_drag.execute_guarded_push',side_effect=RuntimeError('guard')):
                with self.assertRaises(RuntimeError):execute_top_drag_phase(task,'press',None,{},[])
            self.assertEqual(task.cycle_dir,Path(directory))


if __name__=='__main__':unittest.main()
