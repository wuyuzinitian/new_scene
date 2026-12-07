import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from isaaclab_pipeline.grasp_base_mount import mounted_urdf,wall_support,initial_arm_joints
from isaaclab_pipeline.grasp_asset import origin_transform


class BaseMountAssetTests(unittest.TestCase):
    def test_extended_posture_does_not_mean_all_zero_folded_joints(self):
        from isaaclab_pipeline.grasp_asset import URDF,link_poses
        from isaaclab_pipeline.piper_asset import PIPER_HOME_JOINTS
        with patch.dict(os.environ,{'GRASP_INITIAL_POSTURE':'existing'}):
            self.assertEqual(initial_arm_joints(PIPER_HOME_JOINTS),PIPER_HOME_JOINTS)
        with patch.dict(os.environ,{'GRASP_INITIAL_POSTURE':'extended'}):
            joints=initial_arm_joints(PIPER_HOME_JOINTS)
            frames=link_poses(ET.parse(URDF).getroot(),dict(zip([f'joint{i}' for i in range(1,7)],joints)))
            upper=frames['link3'][:3,3]-frames['link2'][:3,3]
            lower=frames['link4'][:3,3]-frames['link3'][:3,3]
            self.assertGreater(float(upper@lower/np.linalg.norm(upper)/np.linalg.norm(lower)),.99)
    def test_wall_analytic_fk_and_inverse_match_the_actual_urdf_in_isolation(self):
        code='''
import numpy as np, xml.etree.ElementTree as ET
from isaaclab_pipeline.grasp_asset import URDF,link_poses
from isaaclab_pipeline.piper_analytic_ik import forward_suction,inverse_suction_batch
from isaaclab_pipeline.geometry import matrix_to_quat_wxyz
root=ET.parse(URDF).getroot()
qs=np.random.default_rng(42).uniform(-1.,1.,(10,6))
poses=np.asarray([forward_suction(q) for q in qs])
for q,pose in zip(qs,poses):
    actual=link_poses(root,dict(zip([f'joint{i}' for i in range(1,7)],q)))['graspgen_base']
    assert np.max(abs(actual-pose))<1e-6
solutions=inverse_suction_batch(poses[:,:3,3],
    [matrix_to_quat_wxyz(p[:3,:3]) for p in poses],qs[0])
assert all(len(values)>0 for values in solutions)
for values,pose in zip(solutions,poses):
    assert min(np.max(abs(forward_suction(q)-pose)) for q in values)<1e-5
'''
        env=dict(os.environ,GRASP_BASE_MOUNT='wall-toward-belt',GRASP_DEMO_IGNORE_ARM_POSITION_LIMITS='1')
        result=subprocess.run([sys.executable,'-c',code],env=env,
            cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,timeout=60.)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_wall_asset_preserves_anchor_and_source_file(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'robot.urdf'
            contents=b'<robot name="r"><joint name="piper_mount_joint" type="fixed"><origin xyz="0 0 .22" rpy="0 0 0"/></joint></robot>'
            source.write_bytes(contents)
            (source.parent/'assembly_manifest.json').write_text(json.dumps(dict(mount_configuration='straight')))
            with patch.dict(os.environ,{'GRASP_BASE_MOUNT':'tabletop'}):
                self.assertEqual(mounted_urdf(source),source)
            with patch.dict(os.environ,{'GRASP_BASE_MOUNT':'wall-toward-belt'}):
                result=mounted_urdf(source)
                self.assertNotEqual(result,source)
                pose=origin_transform(ET.parse(result).getroot().find('joint/origin'))
                np.testing.assert_allclose(pose[:3,3],[0,0,.22])
                np.testing.assert_allclose(pose[:3,2],[1,0,0],atol=1e-12)
                yaw=origin_transform(ET.fromstring('<origin rpy="0 0 1.5707963267948966"/>'))[:3,:3]
                np.testing.assert_allclose(yaw@pose[:3,:3]@[-1.,0.,0.],[0,0,-1],atol=1e-12)
                self.assertEqual(result,mounted_urdf(source))
            self.assertEqual(source.read_bytes(),contents)

    def test_wall_front_down_uses_zero_j1_and_wrist_without_counterrotation(self):
        from isaaclab_pipeline.grasp_asset import URDF,link_poses
        root=ET.parse(URDF).getroot()
        with patch.dict(os.environ,{'GRASP_BASE_MOUNT':'wall-toward-belt',
                'GRASP_INITIAL_POSTURE':'extended'}):
            q=initial_arm_joints((0.,)*6)
        np.testing.assert_array_equal(np.asarray(q)[[0,3,4,5]],np.zeros(4))
        mount=root.find('joint[@name="piper_mount_joint"]/origin')
        mount.set('rpy',f'{np.pi} {-np.pi/2} 0')
        poses=link_poses(root,dict(zip([f'joint{i}' for i in range(1,7)],q)))
        yaw=origin_transform(ET.fromstring('<origin rpy="0 0 1.5707963267948966"/>'))[:3,:3]
        tip=yaw@(poses['graspgen_base'][:3,3]-poses['base_link'][:3,3])
        # Unlike the compensated posture, the arm bends in the world YZ plane.
        self.assertAlmostEqual(tip[0],0.,places=6)
        self.assertGreater(tip[1],.5)
        self.assertGreater(tip[2],.3)

    def test_wall_initial_shoulder_gravity_fits_existing_effort_limit(self):
        from isaaclab_pipeline.grasp_asset import URDF,link_poses
        root=ET.parse(URDF).getroot()
        root.find('joint[@name="piper_mount_joint"]/origin').set('rpy',f'{np.pi} {-np.pi/2} 0')
        with patch.dict(os.environ,{'GRASP_BASE_MOUNT':'wall-toward-belt','GRASP_INITIAL_POSTURE':'extended'}):
            q=np.asarray(initial_arm_joints((0.,)*6))
        def potential(joints):
            poses=link_poses(root,dict(zip([f'joint{i}' for i in range(1,7)],joints)))
            return sum(float(link.find('inertial/mass').get('value'))*9.81*
                (poses[link.get('name')]@origin_transform(link.find('inertial/origin')))[2,3]
                for link in root.findall('link') if link.find('inertial/mass') is not None)
        plus=q.copy();minus=q.copy();plus[1]+=1e-5;minus[1]-=1e-5
        torque=abs((potential(plus)-potential(minus))/2e-5)
        limit=float(root.find('joint[@name="joint2"]/limit').get('effort'))
        self.assertLess(torque,limit-1.)

    def test_wall_support_front_and_post_match_actual_bolt_anchor(self):
        result=wall_support([-.1,-.445,.45],np.pi/2,.22,.16)
        np.testing.assert_allclose(result['anchor_world_m'],[-.1,-.445,.67])
        self.assertAlmostEqual(result['plate_center'][1]+result['plate_size'][1]/2,-.445)
        self.assertAlmostEqual(result['pedestal_center'][2]+result['pedestal_size'][2]/2,
            result['plate_center'][2]-.15)
        with self.assertRaises(ValueError):wall_support([0,0,0],0.,.22,.16)

    def test_raising_root_moves_anchor_and_plate_up_five_cm(self):
        old=wall_support([-.1,-.445,.45],np.pi/2,.22,.16)
        raised=wall_support([-.1,-.445,.50],np.pi/2,.22,.16)
        for key in ('anchor_world_m','plate_center'):
            np.testing.assert_allclose(np.asarray(raised[key])-old[key],[0,0,.05],atol=1e-12)
        self.assertAlmostEqual(raised['pedestal_size'][2]-old['pedestal_size'][2],.05)
