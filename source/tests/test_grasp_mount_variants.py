from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from isaaclab_pipeline.grasp_asset import ASSETS,DEFAULT_MOUNT,RIGHT_ANGLE_MOUNT,asset_urdf_path
from isaaclab_pipeline.grasp_config import configuration_paths
from isaaclab_pipeline.curobo_planner import load_portable_robot_config


class PhysicalMountIsolation(unittest.TestCase):
    def test_default_asset_and_config_paths_stay_unchanged(self):
        default=asset_urdf_path(DEFAULT_MOUNT)
        alternate=asset_urdf_path(RIGHT_ANGLE_MOUNT)
        self.assertEqual(default,ASSETS/'piper_robotiq_2f140.urdf')
        self.assertNotEqual(default.parent,alternate.parent)
        for mode in ('aabb','convex-clipped'):
            original=configuration_paths(mode,default);experiment=configuration_paths(mode,alternate)
            self.assertTrue(all(a!=b for a,b in zip(original,experiment)))
            self.assertEqual(experiment[0].parent,alternate.parent/'planner')
            self.assertEqual(experiment[2].parent,alternate.parent)
        with self.assertRaises(ValueError):asset_urdf_path('../unreviewed')

    def test_portable_loader_relocates_the_selected_variant_without_replacing_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            selected=root/'robot_assets/mount_variants/right-angle/piper_robotiq_2f140.urdf'
            selected.parent.mkdir(parents=True);selected.write_text('<robot name="test"/>')
            config=root/'robot.yml'
            config.write_text(yaml.safe_dump(dict(robot_cfg=dict(kinematics=dict(
                urdf_path='/old/checkout/robot_assets/mount_variants/right-angle/piper_robotiq_2f140.urdf')))))
            with patch('isaaclab_pipeline.curobo_planner.REPO_DIR',root):
                loaded=load_portable_robot_config(config)['robot_cfg']['kinematics']
            self.assertEqual(loaded['urdf_path'],str(selected))

    def test_missing_requested_model_cannot_silently_load_straight_gripper(self):
        with tempfile.TemporaryDirectory() as directory:
            config=Path(directory)/'robot.yml'
            config.write_text(yaml.safe_dump(dict(robot_cfg=dict(kinematics=dict(
                urdf_path=str(Path(directory)/'missing.urdf'))))))
            with self.assertRaises(FileNotFoundError):load_portable_robot_config(config)
