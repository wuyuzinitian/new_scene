import unittest
import numpy as np

from scripts.probe_grasp_instance_layout import shift_world,proposals,contact_lookup


class RecordedProbeContract(unittest.TestCase):
    def test_replay_uses_actual_recorded_collision_geometry_not_parent_metadata(self):
        parent=dict(name='parcel_03',center=[1.,2.,3.],dimensions=[.3]*3,
            quaternion_wxyz=[1.,0.,0.,0.])
        actual=dict(parent,center=[1.02,2.03,3.04],dimensions=[.03,.17,.24],
            quaternion_wxyz=[2**-.5,0.,0.,2**-.5])
        world=dict(robot_frame_world_m=np.eye(4).tolist(),boxes=[parent],
            parcel_collision_boxes=[actual],static_boxes=[])
        shift,boxes=shift_world(world,np.asarray([.05,0.,0.]))
        np.testing.assert_allclose(shift,[.05,0.,0.])
        np.testing.assert_allclose(boxes[0]['center'],[.97,2.03,3.04])
        self.assertEqual(boxes[0]['dimensions'],actual['dimensions'])
        self.assertEqual(boxes[0]['quaternion_wxyz'],actual['quaternion_wxyz'])
        self.assertEqual(parent['center'],[1.,2.,3.])

    def test_old_recording_without_collision_overrides_remains_supported(self):
        box=dict(name='parcel_00',center=[1.,2.,3.],dimensions=[.1]*3)
        world=dict(robot_frame_world_m=np.eye(4).tolist(),boxes=[box],static_boxes=[])
        _,boxes=shift_world(world,np.zeros(3))
        self.assertEqual(boxes,[box])

    def test_replay_depth_modes_match_runtime_supported_variant_sets(self):
        x,y=np.meshgrid(np.linspace(-.05,.05,30),np.linspace(-.01,.01,8))
        points=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,.195)])
        poses=np.eye(4)[None];scores=np.asarray([.9]);lookup=contact_lookup()
        old=proposals(poses,scores,points,lookup)
        new=proposals(poses,scores,points,lookup,insertion_mode='bidirectional')
        self.assertTrue(old)
        self.assertTrue(all(row['insertion_backoff_m']>=0. for row in old))
        self.assertTrue(any(row['insertion_backoff_m']<0. for row in new))
        old_keys={(row['insertion_backoff_m'],row['jaw_symmetry']) for row in old}
        new_keys={(row['insertion_backoff_m'],row['jaw_symmetry']) for row in new}
        self.assertTrue(old_keys.issubset(new_keys))


if __name__=='__main__':
    unittest.main()
