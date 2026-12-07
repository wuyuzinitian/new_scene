"""A stationary belt body whose contact surface moves, not its parcels."""
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from .assets import frames, transform, write_xml


def split_surface(root, destination):
    link = root.find('link[@name="placement_belt"]')
    visual = link.find('visual')
    pose = frames(root)['placement_belt'] @ transform(visual.find('origin'))
    dimensions = np.fromstring(visual.find('geometry/box').get('size'), sep=' ')
    material = visual.find('material').get('name')
    rgba = np.fromstring(root.find(f'material[@name="{material}"]/color').get('rgba'), sep=' ')
    mass = float(link.find('inertial/mass').get('value'))
    physical = deepcopy(root)
    surface = physical.find('link[@name="placement_belt"]')
    for element in (list(surface.findall('visual')) + list(surface.findall('collision'))
                    + list(surface.findall('inertial'))):
        surface.remove(element)
    write_xml(physical, destination)
    quaternion = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
    return dict(position_m=pose[:3, 3].tolist(), quaternion_wxyz=quaternion.tolist(),
                dimensions_m=dimensions.tolist(), diffuse_color=rgba[:3].tolist(), mass_kg=mass)


def configure(stage, path, speed):
    from pxr import Gf, PhysxSchema, UsdPhysics
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError('Physical placement belt must have its own rigid body')
    api = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(prim)
    api.CreateSurfaceVelocityEnabledAttr(True)
    api.CreateSurfaceVelocityLocalSpaceAttr(True)
    api.CreateSurfaceVelocityAttr(Gf.Vec3f(float(speed), 0., 0.))
    api.CreateSurfaceAngularVelocityAttr(Gf.Vec3f(0., 0., 0.))
    return dict(mode='physx_contact_surface_velocity', prim=path,
                speed_m_s=float(speed), velocity_frame='belt_local',
                parcel_pose_overrides=False, parcel_velocity_overrides=False,
                parcel_gravity_enabled=True, parcel_orientation_locked=False)
