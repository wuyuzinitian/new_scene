import copy
import unittest

import numpy as np

from scripts.audit_held_grasp_mount import shifted_world
from isaaclab_pipeline.geometry import pose_matrix


class HeldMountFrameContract(unittest.TestCase):
    def world(self):
        frame=pose_matrix([-.2,-.5,.35],[np.sqrt(.5),0.,0.,np.sqrt(.5)])
        parcel=dict(name='parcel_00',index=0,center=[.4,.2,.3],dimensions=[.1,.2,.3],
            quaternion_wxyz=[1.,0.,0.,0.])
        def box(name,center,dimensions):
            return dict(name=name,center=center,dimensions=dimensions,quaternion_wxyz=[1.,0.,0.,0.])
        return dict(robot_frame_world_m=frame.tolist(),boxes=[parcel],
            parcel_collision_boxes=[copy.deepcopy(parcel)],target=copy.deepcopy(parcel),arm_q=[0.]*6,
            lift_choice=dict(pose=pose_matrix([.1,.2,.5],[1.,0.,0.,0.]).tolist()),static_boxes=[
                box('robot_platform',[0.,0.,.2],[.5,.3,.04]),
                box('robot_platform_pedestal',[0.,0.,-.08],[.42,.16,.5]),
                box('ground',[0.,0.,-.38],[6.,6.,.05])])

    def test_world_frame_grasp_and_parcels_remain_identical(self):
        original=self.world();saved=copy.deepcopy(original);delta=np.array([.05,0.,.025])
        shifted=shifted_world(original,delta,[.1]*6)
        before=np.asarray(original['robot_frame_world_m']);after=np.asarray(shifted['robot_frame_world_m'])
        np.testing.assert_allclose(after@shifted['lift_choice']['pose'],before@np.asarray(original['lift_choice']['pose']),atol=1e-12)
        for old,new in zip(original['boxes'],shifted['boxes']):
            np.testing.assert_allclose(after@pose_matrix(new['center'],new['quaternion_wxyz']),
                before@pose_matrix(old['center'],old['quaternion_wxyz']),atol=1e-12)
        self.assertEqual(original,saved)

    def test_only_robot_support_moves_while_fixed_scene_stays_in_world(self):
        original=self.world();delta=np.array([.05,0.,.025]);shifted=shifted_world(original,delta,[.1]*6)
        before=np.asarray(original['robot_frame_world_m']);after=np.asarray(shifted['robot_frame_world_m'])
        for old,new in zip(original['static_boxes'],shifted['static_boxes']):
            a=before@np.r_[old['center'],1.];b=after@np.r_[new['center'],1.]
            if old['name']=='robot_platform':np.testing.assert_allclose(b[:3]-a[:3],delta,atol=1e-12)
            elif old['name']=='ground':np.testing.assert_allclose(a,b,atol=1e-12)
