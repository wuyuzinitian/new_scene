from pathlib import Path
import tempfile
import unittest

from isaaclab_pipeline.grasp_frame_cache import LastObservationCache


class ObservationCacheContract(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        root=Path(self.directory.name)
        for name in ('rgb.png','depth.npy'):
            (root/name).write_bytes(b'fixture')
        self.request=dict(id='capture_1',rgb=str(root/'rgb.png'),depth_npy=str(root/'depth.npy'),
            camera_frame=1,simulation_time_s=1.,camera_params=dict(fx=900.),
            camera_to_robot=dict(translation_m=[0.,0.,0.],quaternion_xyzw=[0.,0.,0.,1.]),
            static_exclusion_boxes_robot_m=[],robot_exclusion_boxes_robot_m=[],
            workspace_bounds_robot_m=dict(min=[-1.,-1.,0.],max=[1.,1.,2.]))
        self.cache=LastObservationCache();self.calls=[]

    def build(self,request):
        value=dict(call=len(self.calls));self.calls.append(value);return value

    def test_instance_and_model_parameters_reuse_same_observation(self):
        original,hit,key=self.cache.prepare(self.request,self.build)
        self.assertFalse(hit)
        request=dict(self.request,id='another_id',out_dir='another',instance_rank=3,
            num_grasps=1024,seed=123,max_candidates=512,max_grasp_width_m=.12,first_instance_batch_only=True)
        reused,hit,reused_key=self.cache.prepare(request,self.build)
        self.assertIs(reused,original);self.assertTrue(hit);self.assertEqual(key,reused_key)
        self.assertEqual(len(self.calls),1)

    def test_camera_freshness_and_preprocessing_inputs_invalidate(self):
        changes=[dict(camera_frame=2),dict(simulation_time_s=2.),dict(sam_prompts=['box']),
            dict(camera_params=dict(fx=901.)),dict(static_surface_tolerance_m=.003),
            dict(robot_exclusion_boxes_robot_m=[dict(name='link')]),
            dict(static_exclusion_boxes_robot_m=[dict(name='table')]),
            dict(camera_to_robot=dict(translation_m=[.01,0.,0.],quaternion_xyzw=[0.,0.,0.,1.])),
            dict(workspace_bounds_robot_m=dict(min=[0.,0.,0.],max=[1.,1.,2.]))]
        for change in changes:
            with self.subTest(change=change):
                self.cache.prepare(self.request,self.build)
                _,hit,_=self.cache.prepare(dict(self.request,**change),self.build)
                self.assertFalse(hit)

    def test_depth_overwrite_is_not_a_hit(self):
        self.cache.prepare(self.request,self.build)
        Path(self.request['depth_npy']).write_bytes(b'new capture')
        self.assertFalse(self.cache.prepare(self.request,self.build)[1])

    def test_rgb_overwrite_is_not_a_hit(self):
        self.cache.prepare(self.request,self.build)
        Path(self.request['rgb']).write_bytes(b'new capture')
        self.assertFalse(self.cache.prepare(self.request,self.build)[1])

    def test_only_last_capture_is_retained(self):
        self.cache.prepare(self.request,self.build)
        self.cache.prepare(dict(self.request,camera_frame=2),self.build)
        self.assertFalse(self.cache.prepare(self.request,self.build)[1])

    def test_files_changed_during_preparation_never_publish_a_frame(self):
        def changed(request):
            Path(request['depth_npy']).write_bytes(b'racing frame')
            return dict(invalid=True)
        with self.assertRaisesRegex(RuntimeError,'changed while preprocessing'):
            self.cache.prepare(self.request,changed)
        self.assertIsNone(self.cache.value)
        self.assertFalse(self.cache.prepare(self.request,self.build)[1])

    def test_failed_preprocessing_evicts_old_observation(self):
        self.cache.prepare(self.request,self.build)
        def fail(request):
            raise ValueError('invalid observation')
        with self.assertRaisesRegex(ValueError,'invalid observation'):
            self.cache.prepare(dict(self.request,camera_frame=2),fail)
        self.assertIsNone(self.cache.value)

    def test_explicit_disable_recomputes_and_does_not_keep_a_cache(self):
        self.cache.prepare(self.request,self.build)
        self.assertFalse(self.cache.prepare(dict(self.request,reuse_frame_observation=False),self.build)[1])
        self.assertIsNone(self.cache.value)
        self.assertFalse(self.cache.prepare(self.request,self.build)[1])

    def test_nonboolean_cache_switch_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'JSON boolean'):
            self.cache.prepare(dict(self.request,reuse_frame_observation='false'),self.build)


if __name__=='__main__':unittest.main()
