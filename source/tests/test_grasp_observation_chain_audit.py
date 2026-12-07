import unittest
import json
from pathlib import Path
import tempfile
import numpy as np
from scripts.audit_grasp_observation_chain import camera_visibility,points_in_pad,resolve_source_request


class ObservationChainAudit(unittest.TestCase):
    def test_duplicate_final_capture_id_is_resolved_only_by_exact_fingerprint(self):
        from isaaclab_pipeline.grasp_frame_cache import observation_key
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);prediction=root/'perception/grasp_predictions.npz'
            prediction.parent.mkdir()
            rgb=root/'rgb.png';rgb.write_bytes(b'first image')
            depth=root/'depth.npy';np.save(depth,np.ones((2,2)))
            request=dict(id='cycle_000',rgb=str(rgb),depth_npy=str(depth),camera_params={},camera_to_robot={})
            key=observation_key(request)
            (root/'request.json').write_text(json.dumps(request))
            (root/'final_request.json').write_text(json.dumps(dict(request,camera_params=dict(fx=100.))))
            (prediction.parent/'grasp_metadata.json').write_text(json.dumps(dict(
                observation_cache=dict(source_request_id='cycle_000',frame_key=key))))
            path,selected=resolve_source_request(root,prediction)
            self.assertEqual(path.name,'request.json');self.assertEqual(selected,request)
            rgb.write_bytes(b'modified image')
            with self.assertRaisesRegex(ValueError,'fingerprint'):resolve_source_request(root,prediction)

    def test_source_capture_is_resolved_instead_of_stale_cycle_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);prediction=root/'perception/grasp_predictions.npz'
            prediction.parent.mkdir()
            (prediction.parent/'grasp_metadata.json').write_text(json.dumps(
                dict(observation_cache=dict(source_request_id='fresh'))))
            stale=dict(id='stale',rgb='old.png',depth_npy='old.npy',camera_params={},camera_to_robot={})
            fresh=dict(stale,id='fresh',rgb='new.png',depth_npy='new.npy')
            (root/'request.json').write_text(json.dumps(stale))
            (root/'request_capture_01.json').write_text(json.dumps(fresh))
            path,request=resolve_source_request(root,prediction)
            self.assertEqual(request,fresh);self.assertEqual(path.name,'request_capture_01.json')
            (root/'another_request.json').write_text(json.dumps(dict(fresh,depth_npy='different.npy')))
            with self.assertRaisesRegex(ValueError,'Ambiguous'):resolve_source_request(root,prediction)

    def test_occluded_point_is_not_visible_point_cloud_evidence(self):
        k=dict(fx=100.,fy=100.,cx=2.,cy=2.)
        report=camera_visibility([0.,0.,1.03],np.ones((5,5)),k)
        self.assertTrue(report['occluded_at_2mm'])
        self.assertAlmostEqual(report['behind_observed_surface_mm'],30.)

    def test_invalid_depth_and_out_of_view_are_explicit(self):
        k=dict(fx=100.,fy=100.,cx=2.,cy=2.)
        for point in ([0.,0.,-1.],[1.,0.,1.],[0.,0.,1.]):
            self.assertFalse(camera_visibility(point,np.zeros((5,5)),k)['valid'])

    def test_translated_pad_uses_local_coordinates(self):
        pose=np.eye(4);pose[:3,3]=[1.,2.,3.]
        np.testing.assert_array_equal(points_in_pad([[1.,2.,3.],[0.,0.,0.]],pose,[.1,.1,.1]),[True,False])
