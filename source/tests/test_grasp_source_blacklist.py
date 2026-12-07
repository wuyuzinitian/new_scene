from inspect import signature
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.geometry import filter_suction_candidates
from isaaclab_pipeline.grasp_asset import GRASPGEN_DEPTH_M
from isaaclab_pipeline.grasp_source_planning import source_contact_blacklisted


class SourceContactBlacklist(unittest.TestCase):
    def test_radius_matches_the_protected_piper_contact_filter_default(self):
        radius=signature(filter_suction_candidates).parameters['blacklist_radius_m'].default
        old=np.eye(4);inside=old.copy();outside=old.copy()
        inside[0,3]=radius-.001;outside[0,3]=radius+.001
        self.assertTrue(source_contact_blacklisted(inside,[old]))
        self.assertFalse(source_contact_blacklisted(outside,[old]))

    def test_alignment_audit_includes_foreground_background_and_typed_failures(self):
        from scripts.audit_grasp_piper_alignment import audit_failed_contact_contract
        root=Path(__file__).resolve().parents[1]
        report=audit_failed_contact_contract(Path('/data1/Diffusion_Suction_piper'),root)
        self.assertTrue(report['passed'])
        self.assertEqual(report['source_contact_radius_m'],.03)

    def test_same_contact_with_a_different_jaw_approach_is_not_a_failed_grasp_duplicate(self):
        old=np.eye(4);changed=old.copy()
        changed[:3,:3]=Rotation.from_euler('y',90.,degrees=True).as_matrix()
        changed[:3,3]=old[:3,3]+GRASPGEN_DEPTH_M*(old[:3,2]-changed[:3,2])
        saved=changed.copy()
        self.assertFalse(source_contact_blacklisted(changed,[old]))
        np.testing.assert_array_equal(changed,saved)

    def test_same_base_with_a_distant_contact_is_not_blocked(self):
        old=np.eye(4);changed=old.copy()
        changed[:3,:3]=Rotation.from_euler('y',90.,degrees=True).as_matrix()
        self.assertFalse(source_contact_blacklisted(changed,[old]))
        self.assertFalse(source_contact_blacklisted(old,[]))

    def test_ready_background_plan_cannot_reintroduce_a_failed_contact_area(self):
        from tests.test_grasp_lookahead import DetachedLookaheadTests
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        with tempfile.TemporaryDirectory() as directory:
            task,result=DetachedLookaheadTests().adoption_task(directory)
            result['choice'].update(planning_implementation='PiperSelectionRuntime',pose=np.eye(4))
            task.failed_poses=[np.eye(4)]
            self.assertIsNone(GraspSortingTask.adopt_next_planning(task,1,0))
            record=json.loads((Path(directory)/'next_planning_adoption.json').read_text())
            self.assertEqual(record['reason'],'failed_contact_area')
            self.assertIsNone(task.ready_next_planning)


if __name__=='__main__':unittest.main()
