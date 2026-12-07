"""Seven-axis GPU IK adapter with collision checks and explicit world frames."""
import threading
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .assets import JOINT_NAMES

POSITION_THRESHOLD_M = .002
# With cuRobo's unit convergence weights this is the norm of the relative
# quaternion's vector, not the rotation angle in radians.
ROTATION_THRESHOLD = .01
ROTATION_THRESHOLD_RAD = 2. * np.arcsin(ROTATION_THRESHOLD)


class LiteArmBatchIK:
    def __init__(self, config, device='cuda:0', collision_checks=True, use_cuda_graph=False,
                 kinematic_batch_size=32):
        from .v2_contract import verify
        self.v2_contract = verify()
        from isaaclab_pipeline.curobo_planner import ensure_curobo_path
        ensure_curobo_path()
        import torch
        from curobo.types.base import TensorDeviceType
        from curobo.types.robot import RobotConfig
        from curobo.geom.types import WorldConfig
        from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
        from isaaclab_pipeline.grasp_native_self_collision import install_self_collision_buffer_guard
        install_self_collision_buffer_guard()
        self.torch = torch
        if kinematic_batch_size not in (8, 16, 32, 64, 128, 256):
            raise ValueError('Unsupported kinematic batch size')
        self.batch_limit = 4 if collision_checks else kinematic_batch_size
        self.use_cuda_graph = bool(use_cuda_graph)
        self.lock = threading.RLock()
        self.tensor_args = TensorDeviceType(device=torch.device(device))
        self.config = yaml.safe_load(Path(config).read_text())
        robot = RobotConfig.from_dict(self.config['robot_cfg'], self.tensor_args)
        solver_config = IKSolverConfig.load_from_robot_config(robot, WorldConfig(cuboid=[]),
            tensor_args=self.tensor_args, num_seeds=32, position_threshold=POSITION_THRESHOLD_M,
            rotation_threshold=ROTATION_THRESHOLD, self_collision_check=collision_checks,
            self_collision_opt=collision_checks,
            collision_cache={'obb': 128}, use_cuda_graph=self.use_cuda_graph)
        self.solver = IKSolver(solver_config)
        from .gpu_timing import disable_solver_timing
        disable_solver_timing(self.solver)
        if tuple(self.solver.kinematics.joint_names) != JOINT_NAMES:
            raise ValueError('Native seven-axis joint order differs from URDF')

    def update_world(self, boxes, world_from_base):
        from curobo.geom.types import WorldConfig, Cuboid
        base_from_world = np.linalg.inv(world_from_base)
        result = []
        for row in boxes:
            pose = np.eye(4)
            wxyz = np.asarray(row['quaternion_wxyz'])
            pose[:3, :3] = Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()
            pose[:3, 3] = row['position_m']
            local = base_from_world @ pose
            xyzw = Rotation.from_matrix(local[:3, :3]).as_quat()
            result.append(Cuboid(name=row['name'], dims=row['dimensions_m'],
                pose=[*local[:3, 3], *xyzw[[3, 0, 1, 2]]]))
        with self.lock:
            self.solver.update_world(WorldConfig(cuboid=result))

    def solve(self, poses_base, reference, return_seeds=4):
        from curobo.types.math import Pose
        poses = np.asarray(poses_base, dtype=float)
        reference = np.asarray(reference, dtype=float)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or reference.shape not in ((7,), (len(poses), 7)):
            raise ValueError('Expected (N,4,4) poses and (7,) or (N,7) references')
        if not np.isfinite(poses).all() or not np.isfinite(reference).all():
            raise ValueError('Nonfinite IK request')
        if len(poses) > self.batch_limit:
            limit = self.batch_limit
            chunks = [self.solve(poses[start:start+limit],
                      reference if reference.ndim == 1 else reference[start:start+limit], return_seeds)
                      for start in range(0, len(poses), limit)]
            return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
        count = len(poses)
        if self.use_cuda_graph and count < self.batch_limit:
            if not count:
                raise ValueError('IK batch must not be empty')
            # Keep the captured solver shape stable, including the final chunk.
            poses = np.concatenate([poses, np.repeat(poses[-1:], self.batch_limit-count, axis=0)])
            if reference.ndim == 2:
                reference = np.concatenate([reference, np.repeat(reference[-1:], self.batch_limit-count, axis=0)])
        quat = Rotation.from_matrix(poses[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
        references = np.tile(reference, (len(poses), 1)) if reference.ndim == 1 else reference
        with self.lock:
            result = self.solver.solve_batch(Pose(
                position=self.tensor_args.to_device(poses[:, :3, 3]),
                quaternion=self.tensor_args.to_device(quat)),
                retract_config=self.tensor_args.to_device(references),
                seed_config=self.tensor_args.to_device(references[:, None, :]),
                return_seeds=return_seeds)
            return dict(success=result.success.cpu().numpy()[:count], joints=result.solution.cpu().numpy()[:count],
                position_error=result.position_error.cpu().numpy()[:count],
                rotation_error=result.rotation_error.cpu().numpy()[:count])

    def fk(self, rows):
        with self.lock:
            state = self.solver.fk(self.tensor_args.to_device(rows))
            return state.ee_position.cpu().numpy(), state.ee_quaternion.cpu().numpy()
