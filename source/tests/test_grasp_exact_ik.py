import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_asset import URDF,link_poses
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES,PIPER_JOINT_LIMITS,PIPER_HOME_JOINTS
from isaaclab_pipeline.piper_analytic_ik import inverse_suction_batch,forward_suction


class ExactPhysicalIkContract(unittest.TestCase):
    def check_roundtrip(self,joints):
        root=ET.parse(URDF).getroot()
        poses=np.array([link_poses(root,dict(zip(PIPER_ARM_JOINT_NAMES,q)))['graspgen_base'] for q in joints])
        quats=Rotation.from_matrix(poses[:,:3,:3]).as_quat()[:,[3,0,1,2]]
        solutions=inverse_suction_batch(poses[:,:3,3],quats,PIPER_HOME_JOINTS)
        limits=np.array(list(PIPER_JOINT_LIMITS.values()))
        for i,rows in enumerate(solutions):
            self.assertGreater(len(rows),0,f'Known physically reachable pose {i}')
            for row in rows:
                self.assertTrue(np.all(row>=limits[:,0]-1e-9) and np.all(row<=limits[:,1]+1e-9))
                actual=link_poses(root,dict(zip(PIPER_ARM_JOINT_NAMES,row)))['graspgen_base']
                np.testing.assert_allclose(actual,poses[i],atol=2e-8,rtol=0)

    def test_independent_urdf_poses_with_a_different_seed(self):
        limits=np.array(list(PIPER_JOINT_LIMITS.values()))
        joints=np.random.default_rng(20261029).uniform(limits[:,0]+.001,limits[:,1]-.001,(128,6))
        self.check_roundtrip(joints)

    def test_near_parallel_wrist_axes(self):
        limits=np.array(list(PIPER_JOINT_LIMITS.values()))
        joints=np.random.default_rng(73).uniform(limits[:,0]+.05,limits[:,1]-.05,(32,6))
        joints[:,4]=np.tile([0.,1e-6,-1e-6,1e-4],8)
        self.check_roundtrip(joints)

    def test_far_outside_workspace_is_not_made_reachable_by_seed_perturbation(self):
        solutions=inverse_suction_batch([[10.,10.,10.]],[[1.,0.,0.,0.]],PIPER_HOME_JOINTS)
        self.assertEqual(len(solutions[0]),0)

    def test_tool_transform_is_derived_from_actual_assembly(self):
        root=ET.parse(URDF).getroot();frames=link_poses(root)
        expected=np.linalg.inv(frames['link6'])@frames['graspgen_base']
        manifest=json.loads((URDF.parent/'assembly_manifest.json').read_text())
        np.testing.assert_allclose(manifest['flange_to_graspgen_base'],expected,atol=1e-12)
        q=np.asarray(PIPER_HOME_JOINTS)
        np.testing.assert_allclose(forward_suction(q),
            link_poses(root,dict(zip(PIPER_ARM_JOINT_NAMES,q)))['graspgen_base'],atol=1e-12)
        if manifest['mount_configuration']=='right-angle-y-minus90':
            self.assertEqual(len(root.findall('link[@name="adapter_link"]/collision/geometry/box')),2)
            self.assertTrue(np.allclose(expected[:3,2],[1,0,0],atol=1e-10))


if __name__=='__main__':unittest.main()
