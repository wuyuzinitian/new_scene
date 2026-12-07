import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_asset import asset_urdf_path,flange_yaw_urdf,link_poses


class FlangeYawTests(unittest.TestCase):
    def test_rotates_hand_only_and_updates_manifest_without_editing_source(self):
        source=asset_urdf_path();before=source.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            copied=Path(directory)/source.name;copied.write_bytes(before)
            (copied.parent/'assembly_manifest.json').write_bytes(
                (source.parent/'assembly_manifest.json').read_bytes())
            with patch.dict(os.environ,{'GRASP_FLANGE_YAW_DEG':'0'}):
                self.assertEqual(flange_yaw_urdf(copied),copied)
            with patch.dict(os.environ,{'GRASP_FLANGE_YAW_DEG':'90'}):
                result=flange_yaw_urdf(copied)
                self.assertEqual(flange_yaw_urdf(copied),result)
            old=ET.fromstring(before);new=ET.parse(result).getroot()
            changed=[(a.tag,a.get('name')) for a,b in zip(old,new)
                if ET.tostring(a)!=ET.tostring(b)]
            self.assertEqual(changed,[('joint','rq_robotiq_base_joint')])
            frames0=link_poses(old);frames=link_poses(new)
            for name in ('base_link','link6','adapter_link','coupling_link'):
                np.testing.assert_allclose(frames[name],frames0[name])
            original=np.linalg.inv(frames0['link6'])@frames0['graspgen_base']
            actual=np.linalg.inv(frames['link6'])@frames['graspgen_base']
            np.testing.assert_allclose(actual[:3,3],original[:3,3],atol=1e-12)
            np.testing.assert_allclose(actual[:3,:3],
                Rotation.from_euler('z',np.pi/2).as_matrix()@original[:3,:3],atol=1e-12)
            manifest=json.loads((result.parent/'assembly_manifest.json').read_text())
            np.testing.assert_allclose(manifest['flange_to_graspgen_base'],actual,atol=1e-12)
            self.assertEqual(copied.read_bytes(),before)
        self.assertEqual(source.read_bytes(),before)

    def test_wall_rotated_tool_analytic_fk_and_inverse(self):
        env=dict(os.environ,GRASP_FLANGE_YAW_DEG='90',GRASP_BASE_MOUNT='wall-toward-belt',
            GRASP_DEMO_IGNORE_ARM_POSITION_LIMITS='1')
        code='''
import numpy as np,xml.etree.ElementTree as ET
from isaaclab_pipeline.grasp_asset import URDF,link_poses
from isaaclab_pipeline.piper_analytic_ik import forward_suction,inverse_suction_batch
from isaaclab_pipeline.geometry import matrix_to_quat_wxyz
root=ET.parse(URDF).getroot()
qs=np.random.default_rng(42).uniform(-1.,1.,(10,6))
poses=np.asarray([forward_suction(q) for q in qs])
for q,pose in zip(qs,poses):
    measured=link_poses(root,dict(zip([f'joint{i}' for i in range(1,7)],q)))['graspgen_base']
    assert np.max(abs(measured-pose))<1e-6
solutions=inverse_suction_batch(poses[:,:3,3],
    [matrix_to_quat_wxyz(p[:3,:3]) for p in poses],qs[0])
for values,pose in zip(solutions,poses):
    assert len(values)>0
    assert min(np.max(abs(forward_suction(q)-pose)) for q in values)<1e-5
'''
        result=subprocess.run([sys.executable,'-c',code],env=env,
            cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,timeout=60.)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
