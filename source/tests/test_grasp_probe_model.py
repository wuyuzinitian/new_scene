import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.probe_grasp_instance_layout import resolve_collision_model


class ProbeCollisionModelBinding(unittest.TestCase):
    def record(self,directory):
        record={}
        for key in ('robot_config','robot_urdf','collision_spheres'):
            path=Path(directory)/key;path.write_text(key)
            record[key]=str(path);record[key+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        return dict(robot_collision_model=record)

    def test_recorded_alternate_model_is_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            world=self.record(directory);selected,binding=resolve_collision_model([world])
            self.assertEqual(selected,Path(world['robot_collision_model']['robot_config']))
            self.assertTrue(binding['verified_recorded_model'])

    def test_changed_sphere_file_is_not_an_exact_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            world=self.record(directory);Path(world['robot_collision_model']['collision_spheres']).write_text('changed')
            with self.assertRaises(ValueError):resolve_collision_model([world])

    def test_explicit_model_change_is_labeled_experimental(self):
        with tempfile.TemporaryDirectory() as directory:
            world=self.record(directory);override=Path(directory)/'other.yml'
            selected,binding=resolve_collision_model([world],override)
            self.assertEqual(selected,override)
            self.assertTrue(binding['experimental_override'])
            self.assertFalse(binding['verified_recorded_model'])

    def test_legacy_observation_is_not_silently_verified(self):
        _,binding=resolve_collision_model([{}])
        self.assertFalse(binding['verified_recorded_model'])


if __name__=='__main__':unittest.main()
