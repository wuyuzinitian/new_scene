import unittest
import numpy as np
from isaaclab_pipeline.curobo_planner import clear_inactive_obstacle_names


class CollisionCacheNamesContract(unittest.TestCase):
    def test_shorter_world_has_no_duplicate_inactive_aliases(self):
        names=['target','parcel_part_0','parcel_part_1','parcel_part_1','old_part']
        enabled=np.asarray([1,1,1,0,0],dtype=np.uint8)
        before=enabled.copy()
        clear_inactive_obstacle_names(names,3,enabled)
        self.assertEqual(names,['target','parcel_part_0','parcel_part_1',None,None])
        np.testing.assert_array_equal(enabled,before)
        self.assertEqual({name:i for i,name in enumerate(names) if name}['parcel_part_1'],2)

    def test_live_tail_is_not_silently_disabled(self):
        names=['target','still_live']
        with self.assertRaises(ValueError):
            clear_inactive_obstacle_names(names,1,[1,1])
        self.assertEqual(names,['target','still_live'])

    def test_active_duplicates_are_rejected(self):
        with self.assertRaises(ValueError):
            clear_inactive_obstacle_names(['duplicate','duplicate'],2,[1,1])


if __name__=='__main__':
    unittest.main()
