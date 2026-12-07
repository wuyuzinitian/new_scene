from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest

import numpy as np
import torch

from isaaclab_pipeline.grasp_asset import DRIVE_JOINT,PAD_LINKS
from isaaclab_pipeline.grasp_kinematics import world_clearance_reports
from isaaclab_pipeline.grasp_pad_narrowphase import SourceHullPadRefiner,ConvexSeparationProbe


class EndpointSourceClearance(unittest.TestCase):
    def planner(self,arm_overlap=False):
        spheres=torch.tensor([[[.15,0.,0.,.1],[.15 if arm_overlap else 1.,0.,0.,.1]]])
        config=SimpleNamespace(link_sphere_idx_map=torch.tensor([1,2]))
        kinematics=SimpleNamespace(kinematics_config=config,
            get_state=lambda q:SimpleNamespace(get_link_spheres=lambda:spheres))
        checker=SimpleNamespace(_env_obbs_names=[['parcel']],_cube_tensor_list=[
            torch.tensor([[[.2,.2,.2,0.]]]),torch.tensor([[[0.,0.,0.,1.,0.,0.,0.,0.]]]),torch.ones((1,1))])
        proof=Mock(side_effect=lambda obstacle,names,q,link,margin:
            dict(passed=True,certified_extra_gap_m=.006) if link==1 else None)
        return SimpleNamespace(joint_names=['q'],_motion_gen_lock=RLock(),
            tensor_args=SimpleNamespace(to_device=torch.as_tensor),
            motion_gen=SimpleNamespace(kinematics=kinematics,world_collision=checker),
            grasp_pad_refiner=SimpleNamespace(endpoint_link_separation=proof))

    def test_positive_source_pair_replaces_only_false_hand_proxy(self):
        planner=self.planner()
        report=world_clearance_reports(planner,['q'],[[0.]])[0]
        self.assertTrue(report['passed']);self.assertAlmostEqual(report['minimum_gap_m'],.006)
        self.assertEqual(planner.grasp_pad_refiner.endpoint_link_separation.call_args.args[-1],.005)
        self.assertEqual(len(report['source_hand_clearance_certificates']),1)

    def test_arm_or_unproved_hand_proxy_remains_rejected(self):
        planner=self.planner(arm_overlap=True)
        self.assertFalse(world_clearance_reports(planner,['q'],[[0.]])[0]['passed'])
        planner=self.planner();planner.grasp_pad_refiner.endpoint_link_separation.return_value=None
        planner.grasp_pad_refiner.endpoint_link_separation.side_effect=None
        self.assertFalse(world_clearance_reports(planner,['q'],[[0.]])[0]['passed'])

    def pad_case(self):
        refiner=SourceHullPadRefiner.__new__(SourceHullPadRefiner)
        refiner.refine_neighbors=True;refiner.neighbor_gap_m=.003
        config=SimpleNamespace(link_name_to_idx_map={PAD_LINKS[0]:1,'link2':2},
            lock_jointstate=SimpleNamespace(joint_names=[DRIVE_JOINT],position=torch.zeros((1,1))))
        refiner.planner=SimpleNamespace(motion_gen=SimpleNamespace(kinematics=SimpleNamespace(kinematics_config=config)))
        obstacle=dict(name='parcel',dimensions=np.asarray([1.,1.,1.,0.]),inverse_pose=np.asarray([0.,0.,0.,1.,0.,0.,0.,0.]))
        refiner.scene_targets=[dict(name='parcel',index=0,rotation=np.eye(3),center=np.zeros(3),
            native_dimensions=obstacle['dimensions'].copy(),native_inverse=obstacle['inverse_pose'].copy())]
        vertices=np.asarray([[x,y,z] for x in (-.1,.1) for y in (-.1,.1) for z in (-.1,.1)])
        refiner.hulls={0:ConvexSeparationProbe(vertices)};refiner.root=None
        refiner.pad_boxes=[(PAD_LINKS[0],np.eye(4),np.asarray([.02,.02,.02]))]
        return refiner,obstacle

    def test_pad_requires_native_three_plus_extra_five_mm(self):
        refiner,obstacle=self.pad_case()
        for position,passed in ((.1185,True),(.1175,False),(.11,False)):
            frame=np.eye(4);frame[0,3]=position
            with patch('isaaclab_pipeline.grasp_pad_narrowphase.link_poses',return_value={PAD_LINKS[0]:frame}):
                proof=refiner.endpoint_link_separation(obstacle,['q'],[0.],1,.005)
            self.assertEqual(bool(proof),passed)
            if proof:self.assertGreaterEqual(proof['certified_extra_gap_m'],.005)

    def test_stale_binding_unknown_link_or_disabled_mode_has_no_authority(self):
        refiner,obstacle=self.pad_case()
        self.assertIsNone(refiner.endpoint_link_separation(obstacle,['q'],[0.],2,.005))
        refiner.refine_neighbors=False
        self.assertIsNone(refiner.endpoint_link_separation(obstacle,['q'],[0.],1,.005))
        refiner.refine_neighbors=True
        obstacle=dict(obstacle,dimensions=np.asarray([2.,2.,2.,0.]))
        self.assertIsNone(refiner.endpoint_link_separation(obstacle,['q'],[0.],1,.005))

    def test_full_scene_binding_does_not_require_current_selected_target(self):
        refiner,_=self.pad_case();refiner.target=None
        refiner._refine_bound_targets=Mock(return_value=np.asarray([True]))
        self.assertTrue(refiner(['q'],[[0.]])[0])
        self.assertIs(refiner._refine_bound_targets.call_args.args[-1],refiner.scene_targets)
        refiner.refine_neighbors=False
        self.assertFalse(refiner(['q'],[[0.]])[0])


if __name__=='__main__':unittest.main()
