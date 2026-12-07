import unittest
import numpy as np
from isaaclab_pipeline.grasp_asset import URDF,DRIVE_JOINT,link_poses
from isaaclab_pipeline.grasp_self_filter import RobotSelfGeometry
from isaaclab_pipeline.perception_geometry import points_inside_oriented_boxes


class RobotSelfFilterContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry=RobotSelfGeometry(URDF)

    def test_jaw_gap_is_not_removed_as_a_whole_hand_box(self):
        frames=link_poses(self.geometry.root,{DRIVE_JOINT:0.})
        center=(frames['graspgen_base']@np.asarray([0.,0.,.195,1.]))[:3]
        self.assertFalse(points_inside_oriented_boxes(center[None],self.geometry.boxes({}),margin_m=.005)[0])

    def test_each_link_bound_covers_all_of_its_local_corners(self):
        frames=link_poses(self.geometry.root,{DRIVE_JOINT:.3})
        boxes=self.geometry.boxes({DRIVE_JOINT:.3})
        for name,(low,high) in self.geometry.bounds.items():
            local=np.asarray([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
            points=local@frames[name][:3,:3].T+frames[name][:3,3]
            own=[box for box in boxes if box['name']=='robot_self_'+name]
            self.assertTrue(points_inside_oriented_boxes(points,own,margin_m=1e-6).all(),name)

    def test_measured_joint_change_moves_self_geometry(self):
        first=self.geometry.boxes({});second=self.geometry.boxes(dict(joint1=.4,joint2=.6,joint3=-1.))
        a=next(box for box in first if box['name']=='robot_self_link6')
        b=next(box for box in second if box['name']=='robot_self_link6')
        self.assertGreater(np.linalg.norm(np.asarray(a['center'])-b['center']),.01)


if __name__=='__main__':
    unittest.main()
