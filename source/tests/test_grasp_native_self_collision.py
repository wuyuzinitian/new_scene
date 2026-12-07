from types import SimpleNamespace
import unittest
import torch

from isaaclab_pipeline.grasp_native_self_collision import install_self_collision_buffer_guard


class NativeBufferGuardTests(unittest.TestCase):
    def test_shards_preserve_every_enabled_pair_once_and_pad_full_warps(self):
        from isaaclab_pipeline.grasp_self_collision_shards import pair_shards,CHECKS_PER_THREAD
        count=180
        matrix=torch.ones(count,count,dtype=torch.uint8)
        matrix.fill_diagonal_(0)
        chunks=pair_shards(matrix,count)
        self.assertGreater(len(chunks),1)
        pairs=torch.cat([chunk.reshape(-1,2) for chunk in chunks])
        enabled=pairs[pairs[:,0]>=0].long()
        expected=torch.triu(matrix.bool(),diagonal=1).nonzero()
        torch.testing.assert_close(enabled,expected)
        for chunk in chunks:
            self.assertEqual((chunk.numel()//(2*CHECKS_PER_THREAD))%32,0)
            self.assertLessEqual(chunk.numel()//(2*CHECKS_PER_THREAD),1024)

    def test_shards_reject_non_symmetric_or_too_large_native_inputs(self):
        from isaaclab_pipeline.grasp_self_collision_shards import pair_shards
        with self.assertRaises(ValueError):pair_shards(torch.ones(2,2,dtype=torch.uint8),2)
        with self.assertRaises(ValueError):pair_shards(torch.zeros(1024,1024,dtype=torch.uint8),1024)

    def cost(self, experimental=False):
        class Cost:
            def __init__(self):
                self.self_collision_kin_config=SimpleNamespace(experimental_kernel=experimental)
                self._batch_size=None

            def update_batch_size(self, spheres):
                if self._batch_size != spheres.shape:
                    self._batch_size=spheres.shape
                    self._out_distance=torch.zeros(spheres.shape[:2])
                    self._out_vec=torch.zeros_like(spheres)
                    self._sparse_sphere_idx=torch.zeros(spheres.shape[:-1])

            def forward(self, spheres):
                self.update_batch_size(spheres)
                if spheres[0,0,0,0] > 0:
                    self._out_distance.fill_(1.)
                    self._out_vec.fill_(1.)
                    self._sparse_sphere_idx.fill_(1.)
                return self._out_distance.clone()
        install_self_collision_buffer_guard(Cost)
        first=Cost.forward
        install_self_collision_buffer_guard(Cost)
        self.assertIs(Cost.forward,first)
        return Cost()

    def test_collision_clear_collision_same_shape(self):
        cost=self.cost()
        spheres=torch.ones(1,1,945,4)
        self.assertEqual(cost.forward(spheres).item(),1.)
        spheres.zero_()
        self.assertEqual(cost.forward(spheres).item(),0.)
        self.assertEqual(cost._out_vec.abs().sum().item(),0.)
        self.assertEqual(cost._sparse_sphere_idx.sum().item(),0.)
        spheres.fill_(1.)
        self.assertEqual(cost.forward(spheres).item(),1.)

    def test_shape_change_and_fast_kernels(self):
        cost=self.cost()
        cost.forward(torch.ones(1,1,945,4))
        self.assertEqual(cost.forward(torch.zeros(2,1,945,4)).sum().item(),0.)
        for experimental,count in ((True,945),(False,160)):
            cost=self.cost(experimental)
            spheres=torch.ones(1,1,count,4)
            cost.forward(spheres)
            # Fast kernels own their output clearing; wrapper must not change them.
            self.assertEqual(cost.forward(spheres*0.).item(),1.)
