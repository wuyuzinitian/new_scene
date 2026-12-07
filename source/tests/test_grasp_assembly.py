"""Asset and frame-contract tests; not substitutes for physical grasp tests."""
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse,unquote
import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_asset import (URDF,link_poses,origin_transform,DRIVE_JOINT,PAD_LINKS,
    grasp_force_torque_limit,GRIPPER_GRASP_FORCE_CAP_N)
from isaaclab_pipeline.piper_asset import PIPER_JOINT_LIMITS
from isaaclab_pipeline.piper_analytic_ik import forward_suction,inverse_suction_batch


class AssemblyContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=ET.parse(URDF).getroot()

    def test_no_suction_or_attachment_joint(self):
        names=[n.get('name','').lower() for n in self.root]
        self.assertFalse(any('suction' in n or 'surfacegripper' in n for n in names))
        self.assertEqual(len(self.root.findall('joint[@name="adapter_fixed"]')),1)
        self.assertEqual(len(self.root.findall('joint[@name="coupling_fixed"]')),1)
        self.assertEqual(len(self.root.findall('joint/mimic')),5)

    def test_analytic_fk_matches_new_urdf_twenty_states(self):
        rng=np.random.default_rng(20261026)
        for q in rng.uniform(np.array(list(PIPER_JOINT_LIMITS.values()))[:,0]+.05,
                             np.array(list(PIPER_JOINT_LIMITS.values()))[:,1]-.05,(20,6)):
            actual=link_poses(self.root,dict(zip(PIPER_JOINT_LIMITS,q)))['graspgen_base']
            modeled=forward_suction(q)
            np.testing.assert_allclose(modeled[:3,:3],actual[:3,:3],atol=2e-6)
            # Physical source geometry is retained; the native analytic seeds
            # are corrected against it rather than zeroing the wrist offset.
            error=float(np.linalg.norm(modeled[:3,3]-actual[:3,3]))
            self.assertLess(error,1e-10)

    def test_analytic_inverse_roundtrip(self):
        rng=np.random.default_rng(20261026)
        q=rng.uniform(np.array(list(PIPER_JOINT_LIMITS.values()))[:,0]+.10,
                      np.array(list(PIPER_JOINT_LIMITS.values()))[:,1]-.10,(20,6))
        poses=[link_poses(self.root,dict(zip(PIPER_JOINT_LIMITS,x)))['graspgen_base'] for x in q]
        quat=Rotation.from_matrix(np.asarray(poses)[:,:3,:3]).as_quat()[:,[3,0,1,2]]
        solutions=inverse_suction_batch(np.asarray(poses)[:,:3,3],quat,q)
        for candidates,target in zip(solutions,poses):
            self.assertGreater(len(candidates),0)
            np.testing.assert_allclose(forward_suction(candidates[0]),target,atol=2e-6)

    def test_closing_axis_and_gap(self):
        gaps=[]
        for angle in (0.,.2,.4,.7):
            poses=link_poses(self.root,{DRIVE_JOINT:angle})
            pads=np.array([(np.linalg.inv(poses['graspgen_base'])@np.r_[poses[n][:3,3],1])[:3] for n in PAD_LINKS])
            self.assertLess(abs(pads[0,1]-pads[1,1]),1e-8)
            gaps.append(abs(pads[0,0]-pads[1,0]))
        self.assertTrue(np.all(np.diff(gaps)<0))
        self.assertGreater(gaps[0],.13)
        self.assertLess(gaps[-1],.008)

    def test_force_cap_uses_actual_jaw_jacobian(self):
        for angle in np.linspace(.01,.69,12):
            positions=[]
            for q in (angle-1e-5,angle+1e-5):
                frames=link_poses(self.root,{DRIVE_JOINT:q})
                positions.append(np.linalg.norm(frames[PAD_LINKS[0]][:3,3]-frames[PAD_LINKS[1]][:3,3]))
            derivative=abs(positions[1]-positions[0])/2e-5
            predicted_combined_force=2*grasp_force_torque_limit(angle)/derivative
            self.assertLessEqual(predicted_combined_force,GRIPPER_GRASP_FORCE_CAP_N+.02)
            self.assertGreater(predicted_combined_force,120.)

    def test_open_geometry_matches_official_graspgen_frame(self):
        import trimesh
        reference=Path('/data1/external_repos/GraspGen/assets/robotiq/robotiq_140_collision.obj')
        if not reference.is_file():
            self.skipTest('Pinned GraspGen collision-mesh fixture unavailable')
        frames=link_poses(self.root);inverse=np.linalg.inv(frames['graspgen_base']);points=[]
        for link in self.root.findall('link'):
            if not link.get('name').startswith('rq_'):
                continue
            for collision in link.findall('collision'):
                geometry=collision.find('geometry');mesh=geometry.find('mesh');box=geometry.find('box')
                if mesh is not None:
                    vertices=trimesh.load_mesh(unquote(urlparse(mesh.get('filename')).path)).vertices
                elif box is not None:
                    vertices=trimesh.creation.box(np.fromstring(box.get('size'),sep=' ')).vertices
                else:
                    self.fail('Unverified source hand geometry')
                transform=inverse@frames[link.get('name')]@origin_transform(collision.find('origin'))
                points.extend(vertices@transform[:3,:3].T+transform[:3,3])
        points=np.asarray(points)
        np.testing.assert_allclose([points.min(0),points.max(0)],trimesh.load_mesh(reference).bounds,atol=1e-4)


if __name__=='__main__':
    unittest.main()
