"""Contact-gated, ideal physical latch for the requested suction-style jaw demo."""
import numpy as np


def latch_local_frame(flange_world, parcel_world, contact):
    """Bind the measured relative pose; never reposition either rigid body."""
    if not contact or contact.get('passed') is not True:
        raise ValueError('Physical latch requires bilateral selected-parcel contact')
    forces = np.asarray(contact.get('target_force_norm_n'), dtype=float)
    threshold = float(contact.get('required_force_norm_n', float('nan')))
    if (forces.shape != (2,) or not np.isfinite(forces).all()
            or not np.isfinite(threshold) or threshold <= 0. or np.min(forces) < threshold):
        raise ValueError('Physical latch requires two finite measured contact forces')
    transforms = []
    for value in (flange_world, parcel_world):
        matrix = np.asarray(value, dtype=float)
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0., 0., 0., 1.])
                or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-6)):
            raise ValueError('Latch frames must be finite rigid transforms')
        transforms.append(matrix)
    return np.linalg.inv(transforms[0]) @ transforms[1]


class PhysicalPayloadLatch:
    """A USD fixed constraint, not a pose writer or a friction-grasp certificate."""
    def __init__(self, stage, path):
        self.stage, self.path = stage, path
        self.joint = None

    def engage(self, flange_path, parcel_path, flange_world, parcel_world, contact):
        from pxr import Gf, Sdf, UsdPhysics
        from .geometry import matrix_to_quat_wxyz

        if self.joint is not None:
            raise RuntimeError('Payload latch is already engaged')
        local = latch_local_frame(flange_world, parcel_world, contact)
        for path in (flange_path, parcel_path):
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(f'Latch endpoint is not a physical rigid body: {path}')
        if self.stage.GetPrimAtPath(self.path).IsValid():
            raise RuntimeError('Stale payload latch prim; refusing to overwrite it')
        try:
            joint = UsdPhysics.FixedJoint.Define(self.stage, self.path)
            joint.CreateJointEnabledAttr().Set(False)
            joint.CreateExcludeFromArticulationAttr().Set(True)
            # Retain native contact response, including jaws and neighboring parcels.
            joint.CreateCollisionEnabledAttr().Set(True)
            joint.CreateBody0Rel().SetTargets([Sdf.Path(flange_path)])
            joint.CreateBody1Rel().SetTargets([Sdf.Path(parcel_path)])
            quaternion = matrix_to_quat_wxyz(local[:3, :3])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float, local[:3, 3])))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(*map(float, quaternion)))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.))
            joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.))
            joint.CreateJointEnabledAttr().Set(True)
            self.joint = joint
        except BaseException:
            self.stage.RemovePrim(self.path)
            raise
        return dict(mode='physx_fixed_joint', joint_path=self.path,
            flange_path=str(flange_path), parcel_path=str(parcel_path),
            measured_flange_world_m=np.asarray(flange_world).tolist(),
            measured_parcel_world_m=np.asarray(parcel_world).tolist(),
            flange_to_parcel_m=local.tolist(),
            bilateral_contact=contact, collision_enabled=True, pose_writes=False,
            ideal_latch=True, friction_grasp_certified=False)

    def release(self):
        if self.joint is not None:
            self.joint.CreateJointEnabledAttr().Set(False)
            self.stage.RemovePrim(self.path)
            self.joint = None
