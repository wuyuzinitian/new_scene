import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

from isaaclab_pipeline.grasp_alignment_profile import resolve_alignment_profile
from isaaclab_pipeline.piper_task_runtime import PIPER_RUNTIME_ARGUMENT_DEFAULTS,apply_piper_runtime_arguments
from scripts.sync_piper_runtime import SOURCE,runtime_argument_defaults,runtime_argument_normalizer


class EffectiveSourceProfile(unittest.TestCase):
    def test_runtime_arguments_are_exported_from_source_not_adapter_literals(self):
        self.assertEqual(runtime_argument_defaults(SOURCE.read_text()),PIPER_RUNTIME_ARGUMENT_DEFAULTS)
        changed=SOURCE.read_text().replace('default=0.55,','default=0.57,')
        self.assertNotEqual(changed,SOURCE.read_text())
        self.assertEqual(runtime_argument_defaults(changed)['transition_velocity_feedforward'],.57)

    def test_effective_source_dynamics_normalization_is_exported(self):
        args=SimpleNamespace()
        apply_piper_runtime_arguments(args)
        self.assertTrue(args.dynamics_timing)
        self.assertEqual(args.motion_limit_policy,'joint-model')
        self.assertEqual(args.piper_control_mode,'acceleration')
        self.assertIn("args.piper_acceleration_timing == 'dynamics'",runtime_argument_normalizer(SOURCE.read_text()))

    def test_default_profile_preserves_workload_and_required_tool_arguments(self):
        args=SimpleNamespace(max_picks=2,max_cycles=3,jaw_pregrasp_mode='finger-envelope',
            gripper_force_model='catalog-per-jaw')
        report=resolve_alignment_profile(args)
        self.assertTrue(report['source_strategy_matches'])
        self.assertEqual((args.max_picks,args.max_cycles),(2,3))
        self.assertEqual(args.jaw_pregrasp_mode,'finger-envelope')
        self.assertFalse(args.piper_precommit_delivery)
        self.assertTrue(args.piper_loaded_route_hints)

    def test_wrong_scheduling_is_rejected_not_silently_corrected(self):
        for field,value in (('piper_precommit_delivery',True),('piper_refine_precommit',True),
                ('piper_loaded_route_hints',False),('jaw_release_search','grid'),
                ('disable_next_pick_planning',True),('planning_backend','legacy'),
                ('trajectory_velocity_feedforward',.3),('max_empty_cycles',9)):
            with self.subTest(field=field):
                args=SimpleNamespace(**{field:value})
                with self.assertRaisesRegex(ValueError,field):resolve_alignment_profile(args)
                self.assertEqual(getattr(args,field),value)

    def test_explicit_experiment_is_recorded_as_mismatch_not_baseline_success(self):
        report=resolve_alignment_profile(SimpleNamespace(piper_profile='experiment',
            piper_precommit_delivery=True,jaw_release_search='grid'))
        self.assertFalse(report['source_strategy_matches'])
        self.assertEqual(set(report['differences']),{'piper_precommit_delivery','jaw_release_search'})

    def test_all_cli_launches_validate_before_app_launcher(self):
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/'isaaclab_pipeline/run_grasp_sort.py').read_text())
        calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)]
        guard=next(node for node in calls if isinstance(node.func,ast.Name)
            and node.func.id=='resolve_alignment_profile')
        launch=next(node for node in calls if isinstance(node.func,ast.Name) and node.func.id=='AppLauncher')
        self.assertLess(guard.lineno,launch.lineno)

    def test_configuration_check_does_not_freeze_scene_before_cli_mount_offset(self):
        code='''
import json,os,sys
from types import SimpleNamespace
from isaaclab_pipeline.grasp_alignment_profile import resolve_alignment_profile
resolve_alignment_profile(SimpleNamespace())
assert 'isaaclab_pipeline.scene2_conveyor' not in sys.modules
os.environ['GRASP_ROBOT_BASE_OFFSET_W']=json.dumps([-.05,.105,.15])
from isaaclab_pipeline.scene2_conveyor import SCENE2_ROBOT_BASE_W
import numpy as np
np.testing.assert_allclose(SCENE2_ROBOT_BASE_W,[-.10,-.445,.45],atol=1e-12)
'''
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1')
        result=subprocess.run([sys.executable,'-c',code],text=True,capture_output=True,env=env)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
