"""Seven-axis numerical IK behind the existing V2 planner contracts."""
import os
import time
import numpy as np

from .assets import JOINT_NAMES
from .runtime_assets import CONFIG, joint_limits
from isaaclab_pipeline import curobo_planner as source
from .lift_paths import LiftPathChecks


class LiteArmPlanner(LiftPathChecks, source.Ur10CuroboPlanner):
    def __init__(self, robot_config=CONFIG, **kwargs):
        # This adapter runs in a separate LiteArm process. Source files and
        # the Piper process are untouched; only model registration differs.
        source.PIPER_ARM_JOINT_NAMES = JOINT_NAMES
        source.PIPER_JOINT_LIMITS = joint_limits()
        super().__init__(robot_config=robot_config, **kwargs)
        # This is the protected executor's dispatch key, not asset identity.
        # All arm-specific inverse functions are bound to the seven-axis model.
        self.robot_family = 'piper'
        self.physical_robot_model = 'litearm_7dof'
        self.elbow_joint_name = 'joint4'
        self._attached_payload_box = None
        from .fixed_mount import install
        install(self)

    def update_world(self, boxes):
        from .fixed_mount import validate_world
        validate_world(boxes)
        return super().update_world(boxes)

    def check_states(self, joint_names, joint_positions):
        valid = super().check_states(joint_names, joint_positions)
        from .collision_diagnostics import record
        record(self, joint_names, joint_positions, valid)
        return valid

    def _native_constraint_state(self, names, positions):
        # Shared-state feasibility bypasses source-mesh refinement. Its recursive
        # queries can also overwrite borrowed FK buffers used by departure checks.
        # Retain V2's complete check_states fallback for refined LiteArm geometry.
        if getattr(self, 'grasp_pad_refiner', None) is not None:
            return None
        return super()._native_constraint_state(names, positions)

    def batch_pose_solutions(self, names, q, positions, quaternions, return_seeds=4):
        rows = []
        # Seven-axis numerical optimization has a larger seed/sphere tensor
        # than the source analytical solver. Chunking preserves every goal.
        for start in range(0, len(positions), 4):
            rows.extend(super().batch_pose_solutions(names, q, positions[start:start+4],
                quaternions[start:start+4], return_seeds=return_seeds))
        return rows

    def analytic_batch_goal_candidates(self, joint_names, joint_positions,
                                       target_positions, target_quaternions_wxyz):
        if os.environ.get('LITEARM_V2_BRANCH_ORDER', '0') != '1':
            from .ik_compat import inverse_suction_batch
            reference = np.asarray(joint_positions, dtype=float)
            raw = inverse_suction_batch(target_positions, target_quaternions_wxyz, reference)
            flat = [q for group in raw for q in group]
            valid = iter(self.check_states(joint_names, flat) if flat else [])
            result = []
            for group in raw:
                records = []
                for values in group:
                    if not next(valid):
                        continue
                    q = np.asarray(values, dtype=float)
                    margins = [min(q[i]-self.joint_limits[n][0],
                                   self.joint_limits[n][1]-q[i])
                               for i, n in enumerate(joint_names)]
                    cost = float(np.sum((q-reference)**2))
                    records.append(dict(success=True, joint_positions=q.tolist(),
                        continuity_cost=cost, minimum_joint_limit_margin_rad=float(min(margins)),
                        limit_penalty=0., score=cost, elbow_abs_rad=abs(float(q[3])),
                        ik_solver='litearm_curobo_numerical_7dof', numeric_fallback=True))
                result.append(records)
            return result
        # The inverse function is robot-specific; wrapping, limit penalties,
        # collision admission and branch ordering remain the V2 implementation.
        rows = super().analytic_batch_goal_candidates(joint_names, joint_positions,
            target_positions, target_quaternions_wxyz)
        for candidates in rows:
            for record in candidates:
                record.update(ik_solver='litearm_curobo_numerical_7dof', numeric_fallback=True,
                              elbow_abs_rad=abs(record['joint_positions'][3]))
        return rows

    def analytic_batch_continuous_goal_pairs(self, *args, **kwargs):
        # Reuse V2's analytical-proposal endpoint pairing and full collision
        # checks, substituting only the robot-specific inverse function.
        with self._motion_gen_lock:
            previous = self.robot_family
            self.robot_family = 'piper'
            try:
                rows = super().analytic_batch_continuous_goal_pairs(*args, **kwargs)
            finally:
                self.robot_family = previous
        for row in rows:
            for record in [row, *row.get('pair_candidates', [])]:
                record['ik_solver'] = 'litearm_curobo_numerical_7dof'
                record['numeric_fallback'] = True
        return rows

    def analytic_goal_candidates(self, names, q, position, quaternion):
        return self.analytic_batch_goal_candidates(names, q, [position], [quaternion])[0]

    def cartesian_line_endpoint_mask(self, names, q, positions, quaternion):
        if os.environ.get('LITEARM_V2_ENDPOINT_SCREEN', '0') != '1':
            return [bool(row) for row in self.analytic_batch_goal_candidates(
                names, q, positions, [quaternion] * len(positions))]
        # Match V2's terminal IK-only screen and orientation recovery. The
        # subsequent continuous path remains responsible for collision proof.
        return super().cartesian_line_endpoint_mask(names, q, positions, quaternion)

    def analytic_constant_attitude_lines(self, names, q, targets, quaternion, sample_spacing_m=.005):
        if os.environ.get('LITEARM_BATCH_LIFT_SCREEN', '0') != '1':
            started = time.perf_counter()
            paths = [self.plan_cartesian_line_interpolated(names, q, target, quaternion,
                        sample_spacing_m=sample_spacing_m) for target in targets]
            mask = [p.success for p in paths]
            return mask, dict(input_count=len(targets), continuous_ik_count=sum(mask),
                wall_s=time.perf_counter()-started, ik_solver='litearm_curobo_numerical_7dof',
                path_and_payload_checks_still_required=True)
        # The source screen batches kinematics only. Full collision validation
        # belongs to the subsequent loaded route, not this preliminary screen.
        mask, report = super().analytic_constant_attitude_lines(
            names, q, targets, quaternion, sample_spacing_m=sample_spacing_m)
        report['ik_solver'] = 'litearm_curobo_numerical_7dof'
        return mask, report
