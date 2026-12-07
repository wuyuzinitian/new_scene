from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from scripts.sync_piper_runtime import SOURCE,execution_call_profiles
from isaaclab_pipeline.piper_task_runtime import PIPER_EXECUTION_CALL_PROFILES
from isaaclab_pipeline.grasp_piper_runtime import GraspPiperRuntime
from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from scripts.audit_grasp_piper_alignment import audit_execution_calls


class SourceCallProfiles(unittest.TestCase):
    def test_audit_rejects_identical_executor_called_with_generic_or_missing_stage_options(self):
        profile=PIPER_EXECUTION_CALL_PROFILES['approach_contact']
        row=dict(stage='approach_contact',adapter_execution_call_profile=profile,
            joint_tracking_tolerance_rad=.025,requested_minimum_duration_s=0.)
        self.assertTrue(audit_execution_calls([row],PIPER_EXECUTION_CALL_PROFILES)['passed'])
        row['joint_tracking_tolerance_rad']=.03
        self.assertFalse(audit_execution_calls([row],PIPER_EXECUTION_CALL_PROFILES)['passed'])
        row['joint_tracking_tolerance_rad']=.025;row.pop('adapter_execution_call_profile')
        self.assertFalse(audit_execution_calls([row],PIPER_EXECUTION_CALL_PROFILES)['passed'])
        self.assertFalse(audit_execution_calls([],PIPER_EXECUTION_CALL_PROFILES)['passed'])

    def test_actual_source_calls_not_executor_defaults_are_exported(self):
        profiles=execution_call_profiles(SOURCE.read_text())
        self.assertEqual(profiles,PIPER_EXECUTION_CALL_PROFILES)
        self.assertEqual(profiles['approach_contact'],dict(minimum_duration_s=0.,settle_steps=60,
            joint_tracking_tolerance_rad=.025))
        self.assertEqual(profiles['lift_transport_continuous'],dict(minimum_duration_s=.58,settle_steps=100,
            joint_tracking_tolerance_rad=.04))

    def test_wrapper_passes_source_call_arguments_without_a_second_time_law(self):
        for stage,profile in PIPER_EXECUTION_CALL_PROFILES.items():
            with self.subTest(stage=stage),tempfile.TemporaryDirectory() as directory:
                task=SimpleNamespace(attached=None,held_relative_reference=None,q=lambda:np.zeros(1),
                    args=SimpleNamespace(headless=True),cycle_dir=Path(directory),out=Path(directory),events=[])
                runtime=GraspPiperRuntime.__new__(GraspPiperRuntime)
                runtime.task=task;runtime.trajectories=[]
                def execute(*args,**kwargs):
                    runtime.trajectories.append(dict(command_duration_s=.1,dynamics_timing_report={}))
                    return True
                runtime.execute_trajectory=Mock(side_effect=execute)
                plan=PlannedTrajectory(True,'checked',('j',),np.zeros((2,1)))
                runtime.playback(plan,stage)
                actual=runtime.execute_trajectory.call_args.kwargs
                for name,value in profile.items():self.assertEqual(actual[name],value)
                self.assertNotIn('accept_physical_contact_stop',actual)
                self.assertEqual(runtime.trajectories[-1]['adapter_execution_call_profile'],profile)


if __name__=='__main__':unittest.main()
