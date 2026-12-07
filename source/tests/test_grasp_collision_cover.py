"""Conservative geometry cover and native capacity contracts."""
import unittest
import numpy as np
import yaml
from isaaclab_pipeline.grasp_asset import ROOT
from isaaclab_pipeline.grasp_config import cover_box


class CollisionCoverContract(unittest.TestCase):
    def test_payload_only_ignores_intentional_distal_finger_contacts(self):
        allowed={'rq_left_inner_finger','rq_right_inner_finger',
                 'rq_left_inner_finger_pad','rq_right_inner_finger_pad'}
        for suffix in ('','_convex_clipped'):
            config=yaml.safe_load((ROOT/f'isaaclab_pipeline/config/piper_grasp{suffix}.yml').read_text())
            ignored=config['robot_cfg']['kinematics']['self_collision_ignore']
            self.assertEqual(set(ignored['graspgen_base']),allowed)
            for name,others in ignored.items():
                if name not in allowed:
                    self.assertNotIn('graspgen_base',others,name)

    def test_all_cells_cover_their_full_box(self):
        low=np.asarray([-.011,-.00375,-.035])
        high=-low
        cells=cover_box(low,high,spacing=.006)
        centers=np.asarray([cell['center'] for cell in cells])
        radii=np.asarray([cell['radius'] for cell in cells])
        rng=np.random.default_rng(20261027)
        points=np.vstack([rng.uniform(low,high,(2000,3)),
            np.asarray([[x,y,z] for x in (low[0],high[0])
                        for y in (low[1],high[1]) for z in (low[2],high[2])])])
        clearance=np.linalg.norm(points[:,None]-centers,axis=-1)-radii
        self.assertTrue(np.all(clearance.min(axis=1)<0.))

    def test_native_capacity_includes_attached_slots(self):
        config=yaml.safe_load((ROOT/'isaaclab_pipeline/config/piper_grasp.yml').read_text())['robot_cfg']['kinematics']
        spheres=yaml.safe_load((ROOT/'isaaclab_pipeline/config/piper_grasp_spheres.yml').read_text())['collision_spheres']
        total=sum(len(value) for value in spheres.values())
        total+=sum(max(0,count-len(spheres[name])) for name,count in config['extra_collision_spheres'].items())
        self.assertLess(total,1024)
        self.assertEqual(config['collision_sphere_buffer'],.003)

    def test_thin_pad_single_layer_still_covers_all_corners(self):
        low=np.asarray([-.015,-.035,-.00375]);high=-low
        cells=cover_box(low,high,spacing=np.asarray([.003,.0032,.008]))
        self.assertEqual(len(cells),220)
        centers=np.asarray([cell['center'] for cell in cells]);radii=np.asarray([cell['radius'] for cell in cells])
        rng=np.random.default_rng(20261027)
        points=np.vstack([rng.uniform(low,high,(3000,3)),
            [[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])]])
        self.assertTrue(np.all((np.linalg.norm(points[:,None]-centers,axis=-1)-radii).min(axis=1)<0.))


if __name__=='__main__':
    unittest.main()
