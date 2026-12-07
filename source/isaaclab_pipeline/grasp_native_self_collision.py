"""Contain cuRobo 0.7.8 serial self-collision kernel's stale output buffers."""
from functools import wraps
from threading import Lock
import os

_INSTALL_LOCK = Lock()


def install_self_collision_buffer_guard(cost_class=None):
    if cost_class is None:
        from curobo.rollout.cost.self_collision_cost import SelfCollisionCost
        cost_class = SelfCollisionCost
    with _INSTALL_LOCK:
        original = cost_class.forward
        if getattr(original, '_grasp_serial_buffer_guard', False):
            return

        @wraps(original)
        def checked(self, robot_spheres):
            count = int(robot_spheres.shape[-2])
            threads = ((count+31)//32)**2*32
            if not self.self_collision_kin_config.experimental_kernel and threads >= 1024:
                if (count<1024 and robot_spheres.is_cuda and robot_spheres.dtype.is_floating_point
                        and robot_spheres.element_size()==4
                        and os.environ.get('GRASP_SELF_COLLISION_KERNEL','sharded')=='sharded'):
                    from .grasp_self_collision_shards import sharded_self_collision
                    return sharded_self_collision(self,robot_spheres)
                # The serial fallback writes distance/gradients only on collision.
                # Clear all reusable outputs on the current CUDA stream first.
                self.update_batch_size(robot_spheres)
                self._out_distance.zero_()
                self._out_vec.zero_()
                self._sparse_sphere_idx.zero_()
            return original(self, robot_spheres)

        checked._grasp_serial_buffer_guard = True
        cost_class.forward = checked
