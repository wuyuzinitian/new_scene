import itertools
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_asset import DRIVE_JOINT,PAD_LINKS
from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe,SourceHullPadRefiner


class ConvexOverlapWitnessContract(unittest.TestCase):
    def test_contained_convex_pair_skips_edge_axes_only_after_overlap_witness(self):
        big=ConvexSeparationProbe(np.asarray(list(itertools.product((-.1,.1),repeat=3))))
        small=ConvexSeparationProbe(np.asarray(list(itertools.product((-.01,.01),repeat=3))))
        with patch('isaaclab_pipeline.grasp_pad_narrowphase.np.cross',
                side_effect=AssertionError('Containment already proves overlap')):
            self.assertLess(big.sufficient_convex_gap(small,[0.,0.,0.],np.eye(3),minimum_gap_m=.003),.003)
            self.assertLess(small.sufficient_convex_gap(big,[0.,0.,0.],np.eye(3),minimum_gap_m=.003),.003)

    def test_convex_pair_decisions_match_complete_box_sat(self):
        rng=np.random.default_rng(20261031)
        hull=ConvexSeparationProbe(rng.normal(size=(24,3))*.04)
        dimensions=np.array([.03,.04,.02])
        box=ConvexSeparationProbe(np.asarray(list(itertools.product((-1.,1.),repeat=3)))*dimensions/2)
        for _ in range(25):
            center=rng.uniform(-.1,.1,3);rotation=Rotation.random(random_state=rng).as_matrix()
            for margin in (.0005,.003):
                self.assertEqual(hull.sufficient_convex_gap(box,center,rotation,minimum_gap_m=margin)>=margin,
                    self.exhaustive(hull,center,rotation,dimensions)>=margin)
        for center,rotation,margin in (([0.,0.,float('nan')],np.eye(3),.003),
                ([0.,0.,0.],np.diag([1.,1.,-1.]),.003),([0.,0.,0.],np.eye(3),-.01)):
            with self.assertRaises(ValueError):hull.sufficient_convex_gap(box,center,rotation,minimum_gap_m=margin)

    def exhaustive(self,hull,center,rotation,dimensions):
        edges=np.cross(hull.edges[:,None,:],rotation.T[None,:,:]).reshape(-1,3)
        lengths=np.linalg.norm(edges,axis=1)
        edges=edges[lengths>1e-10]/lengths[lengths>1e-10,None]
        axes=np.concatenate((hull.axes,rotation.T,edges))
        projected=hull.vertices@axes.T
        mid=axes@center;radius=abs(axes@rotation)@(dimensions/2)
        return float(np.maximum(projected.min(0)-mid-radius,mid-radius-projected.max(0)).max())

    def test_contained_pad_uses_a_real_overlap_witness_without_edge_work(self):
        hull=ConvexSeparationProbe(np.asarray(list(itertools.product((-.1,.1),repeat=3))))
        with patch('isaaclab_pipeline.grasp_pad_narrowphase.np.cross',
                side_effect=AssertionError('Overlap is already proved')):
            self.assertLess(hull.sufficient_gap(np.zeros(3),np.eye(3),np.full(3,.02),
                minimum_gap_m=.0005),.0005)

    def test_randomized_complete_sat_clearance_decisions_are_unchanged(self):
        rng=np.random.default_rng(20261030)
        hull=ConvexSeparationProbe(rng.normal(size=(40,3))*.04)
        for _ in range(80):
            center=rng.uniform(-.12,.12,3)
            rotation=Rotation.random(random_state=rng).as_matrix()
            dimensions=rng.uniform(.005,.08,3)
            expected=self.exhaustive(hull,center,rotation,dimensions)
            for margin in (.0005,.003):
                actual=hull.sufficient_gap(center,rotation,dimensions,minimum_gap_m=margin)
                self.assertEqual(actual>=margin,expected>=margin)


class PadRefinementContract(unittest.TestCase):
    def test_gripper_broad_overlap_requires_actual_hull_clearance_in_normal_state_queries(self):
        name='rq_inner_knuckle'
        for x,passed in ((.08,True),(.062,False),(.055,False)):
            with self.subTest(x=x):
                refiner,enabled=self.fixture(arm_at_target=True)
                config=refiner.planner.motion_gen.kinematics.kinematics_config
                config.link_name_to_idx_map.pop('arm');config.link_name_to_idx_map[name]=2
                refiner.refine_neighbors=True;refiner.scene_targets=[refiner.target]
                cube=ConvexSeparationProbe(np.asarray(list(itertools.product((-.01,.01),repeat=3))))
                refiner.opening_link_hulls={name:[(np.eye(4),cube)]};refiner.opening_link_gap_m=.003
                def frames(root,joints):
                    poses=self.frames(root,joints);frame=np.eye(4);frame[0,3]=x;poses[name]=frame
                    return poses
                with patch('isaaclab_pipeline.grasp_pad_narrowphase.link_poses',side_effect=frames):
                    self.assertEqual(refiner(['joint'],[[.08]]).tolist(),[passed])
                self.assertTrue(bool(enabled[0,0]))

    def test_opening_nonpad_hull_proof_keeps_native_buffer_and_world_binding(self):
        refiner,_=self.fixture()
        name='rq_inner_knuckle';config=refiner.planner.motion_gen.kinematics.kinematics_config
        config.link_name_to_idx_map[name]=3
        refiner.refine_neighbors=True;refiner.scene_targets=[refiner.target]
        cube=ConvexSeparationProbe(np.asarray(list(itertools.product((-.01,.01),repeat=3))))
        refiner.opening_link_hulls={name:[(np.eye(4),cube)]};refiner.opening_link_gap_m=.003
        checker=refiner.planner.motion_gen.world_collision
        obstacle=dict(name='parcel',dimensions=checker._cube_tensor_list[0][0,0].numpy(),
            inverse_pose=checker._cube_tensor_list[1][0,0].numpy())
        def frames(root,joints):
            frame=np.eye(4);frame[0,3]=joints['joint']
            return {name:frame}
        with patch('isaaclab_pipeline.grasp_pad_narrowphase.link_poses',side_effect=frames):
            for x,clear in ((.08,True),(.062,False),(.055,False)):
                report=refiner.opening_link_separation(obstacle,['joint'],[x],[.5,.4],3)
                self.assertEqual(report['passed'],clear)
                self.assertEqual(report['minimum_gap_m'],.003)
        stale=dict(obstacle,inverse_pose=obstacle['inverse_pose'].copy());stale['inverse_pose'][0]+=.001
        self.assertIsNone(refiner.opening_link_separation(stale,['joint'],[.08],[.5],3))
        self.assertIsNone(refiner.opening_link_separation(obstacle,['joint'],[.08],[.5],2))

    def fixture(self,*,arm_at_target=False,native_clear=True):
        enabled=torch.tensor([[1.]])
        dimensions=torch.tensor([[[.1,.1,.1]]],dtype=torch.float64)
        poses=torch.tensor([[[0.,0.,0.,1.,0.,0.,0.]]],dtype=torch.float64)
        config=SimpleNamespace(link_name_to_idx_map={PAD_LINKS[0]:0,PAD_LINKS[1]:1,'arm':2},
            link_sphere_idx_map=torch.tensor([0,1,2]),
            lock_jointstate=SimpleNamespace(position=torch.tensor([[0.]]),joint_names=[DRIVE_JOINT]))
        checker=SimpleNamespace(_env_obbs_names=[['parcel']],_cube_tensor_list=[dimensions,poses,enabled])
        def spheres(values):
            result=torch.zeros((len(values),3,4),dtype=torch.float64)
            result[:,:2,0]=values[:,0,None];result[:,:2,3]=.04
            result[:,2,0]=0. if arm_at_target else 2.;result[:,2,3]=.01
            return SimpleNamespace(get_link_spheres=lambda:result)
        planner=SimpleNamespace(joint_names=['joint'],_attached_payload_box=None,
            tensor_args=SimpleNamespace(to_device=lambda values:torch.as_tensor(values)),
            motion_gen=SimpleNamespace(world_collision=checker,
                kinematics=SimpleNamespace(kinematics_config=config,get_state=spheres)))
        def flags(values):
            for name,state in values:enabled[0,0]=state
        def check(names,rows):
            self.assertFalse(bool(enabled[0,0]))
            return [native_clear]*len(rows)
        planner.set_obstacle_states=flags;planner.check_states=check
        refiner=SourceHullPadRefiner.__new__(SourceHullPadRefiner)
        refiner.planner=planner;refiner.target=None;refiner.minimum_gap_m=.0005;refiner.root=None
        refiner.hulls={0:ConvexSeparationProbe(np.asarray(list(itertools.product((-.05,.05),repeat=3))))}
        refiner.pad_boxes=[(name,np.eye(4),np.array([.02,.04,.01])) for name in PAD_LINKS]
        refiner.stats=dict(queried_invalid_states=0,other_native_clear_states=0,refined_clear_states=0)
        refiner.set_target(dict(index=0,name='parcel',center=[0.,0.,0.],quaternion_wxyz=[1.,0.,0.,0.]))
        return refiner,enabled

    def frames(self,root,joints):
        transform=np.eye(4);transform[0,3]=joints['joint']
        return {name:transform.copy() for name in PAD_LINKS}

    def run_refiner(self,refiner,rows):
        with patch('isaaclab_pipeline.grasp_pad_narrowphase.link_poses',side_effect=self.frames):
            return refiner(['joint'],rows).tolist()

    def test_mixed_batch_only_exactly_clear_pad_pairs_recover(self):
        refiner,enabled=self.fixture()
        self.assertEqual(self.run_refiner(refiner,[[.08],[.055],[.0602]]),[True,False,False])
        self.assertTrue(bool(enabled[0,0]))

    def test_native_other_constraints_cannot_be_overridden(self):
        for kwargs in (dict(native_clear=False),dict(arm_at_target=True)):
            refiner,enabled=self.fixture(**kwargs)
            self.assertEqual(self.run_refiner(refiner,[[.08]]),[False])
            self.assertTrue(bool(enabled[0,0]))

    def test_target_is_restored_on_native_exception(self):
        refiner,enabled=self.fixture()
        def fail(*args):raise RuntimeError('native check failed')
        refiner.planner.check_states=fail
        with self.assertRaises(RuntimeError):self.run_refiner(refiner,[[.08]])
        self.assertTrue(bool(enabled[0,0]))

    def test_disabled_target_prevents_recursive_refinement(self):
        refiner,enabled=self.fixture();enabled[0,0]=0.
        self.assertEqual(self.run_refiner(refiner,[[.08]]),[False])
        self.assertFalse(bool(enabled[0,0]))

    def test_payload_and_stale_world_disable_refinement(self):
        refiner,_=self.fixture();refiner.planner._attached_payload_box={}
        self.assertEqual(self.run_refiner(refiner,[[.08]]),[False])
        refiner.planner._attached_payload_box=None
        refiner.planner.motion_gen.world_collision._cube_tensor_list[1][0,0,0]=.001
        self.assertEqual(self.run_refiner(refiner,[[.08]]),[False])

    def test_uncontained_hull_rejected_before_binding(self):
        refiner,_=self.fixture()
        with self.assertRaises(ValueError):
            refiner.set_target(dict(index=0,name='parcel',center=[.02,0.,0.],quaternion_wxyz=[1.,0.,0.,0.]))
        self.assertIsNone(refiner.target)

    def test_clearing_target_and_invalid_inputs_fail_closed(self):
        refiner,_=self.fixture();refiner.clear()
        self.assertEqual(self.run_refiner(refiner,[[.08]]),[False])
        with self.assertRaises(ValueError):self.run_refiner(refiner,[[float('nan')]])


class ScenePadRefinementContract(unittest.TestCase):
    fixture=PadRefinementContract.fixture
    frames=PadRefinementContract.frames
    run_refiner=PadRefinementContract.run_refiner

    def scene(self,*,native_clear=True,arm_x=2.,tight_neighbor=False):
        refiner,_=self.fixture(native_clear=native_clear)
        checker=refiner.planner.motion_gen.world_collision
        dimensions,poses,_=checker._cube_tensor_list
        poses=poses.repeat(1,2,1);poses[0,1,0]=-.20
        enabled=torch.tensor([[1.,1.]])
        checker._cube_tensor_list=[dimensions.repeat(1,2,1),poses,enabled]
        checker._env_obbs_names=[['parcel','neighbor']]
        half=.02 if tight_neighbor else .05
        refiner.hulls[1]=ConvexSeparationProbe(np.asarray(list(itertools.product((-half,half),repeat=3))))
        refiner.refine_neighbors=True;refiner.neighbor_gap_m=.003
        refiner.scene_targets=[]
        boxes=[dict(index=i,name=name,center=[x,0.,0.],quaternion_wxyz=[1.,0.,0.,0.])
            for i,name,x in ((0,'parcel',0.),(1,'neighbor',.20))]
        def flags(values):
            for name,value in values:enabled[0,checker._env_obbs_names[0].index(name)]=value
        def check(names,rows):
            self.assertFalse(bool(enabled.any()))
            return [native_clear]*len(rows)
        def spheres(values):
            result=torch.zeros((len(values),3,4),dtype=torch.float64)
            result[:,:2,0]=values[:,0,None];result[:,:2,3]=.04
            result[:,2,0]=arm_x;result[:,2,3]=.01
            return SimpleNamespace(get_link_spheres=lambda:result)
        refiner.planner.set_obstacle_states=flags;refiner.planner.check_states=check
        refiner.planner.motion_gen.kinematics.get_state=spheres
        refiner.refresh(boxes)
        return refiner,enabled

    def test_neighbor_exact_hull_can_clear_empty_part_of_its_native_box(self):
        refiner,enabled=self.scene(tight_neighbor=True)
        self.assertEqual(self.run_refiner(refiner,[[.145],[.08]]),[True,True])
        np.testing.assert_array_equal(enabled.numpy(),[[1.,1.]])

    def test_neighbor_native_margin_is_not_replaced_by_target_contact_margin(self):
        refiner,enabled=self.scene()
        self.assertEqual(self.run_refiner(refiner,[[.138],[.130],[.055]]),[False,True,False])
        np.testing.assert_array_equal(enabled.numpy(),[[1.,1.]])

    def test_nonpad_neighbor_collision_or_other_native_constraints_still_reject(self):
        for kwargs in (dict(arm_x=.20),dict(native_clear=False)):
            refiner,enabled=self.scene(**kwargs)
            self.assertEqual(self.run_refiner(refiner,[[.08]]),[False])
            np.testing.assert_array_equal(enabled.numpy(),[[1.,1.]])

    def test_temporarily_disabled_target_does_not_disable_neighbor_proof(self):
        refiner,enabled=self.scene();enabled[0,0]=0.
        self.assertEqual(self.run_refiner(refiner,[[.055],[.138]]),[True,False])
        np.testing.assert_array_equal(enabled.numpy(),[[0.,1.]])

    def test_recursive_native_call_stops_when_all_parcels_are_disabled(self):
        refiner,enabled=self.scene();enabled.zero_()
        self.assertEqual(self.run_refiner(refiner,[[.08]]),[False])
        self.assertFalse(bool(enabled.any()))

    def test_neighbor_pose_change_or_missing_identity_requires_explicit_refresh(self):
        refiner,enabled=self.scene()
        checker=refiner.planner.motion_gen.world_collision
        checker._cube_tensor_list[1][0,1,0]+=.001
        self.assertEqual(self.run_refiner(refiner,[[.08]]),[False])
        checker._env_obbs_names[0][1]='unknown'
        self.assertEqual(self.run_refiner(refiner,[[.08]]),[False])
        np.testing.assert_array_equal(enabled.numpy(),[[1.,1.]])

    def test_native_exception_restores_every_original_enable_flag(self):
        refiner,enabled=self.scene();enabled[0,0]=0.
        def fail(*args):raise RuntimeError('native')
        refiner.planner.check_states=fail
        with self.assertRaises(RuntimeError):self.run_refiner(refiner,[[.08]])
        np.testing.assert_array_equal(enabled.numpy(),[[0.,1.]])


if __name__=='__main__':unittest.main()
