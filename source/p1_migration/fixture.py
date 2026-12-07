"""Optional physical sample parcel for P1 integration smoke tests."""

import json

import numpy as np
from scipy.spatial.transform import Rotation


def spawn_sample(feed, asset_id, cache, *, index=0, indexed=False):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab_pipeline.scene import convert_parcel_assets
    import omni.usd
    from pxr import Usd, UsdPhysics

    asset, = convert_parcel_assets(1, 42, cache_dir=cache / 'test_parcel_cache',
                                   asset_overrides={0: asset_id})
    dimensions = np.asarray(asset.dimensions_m)
    if min(dimensions[:2]) > .128 or max(dimensions[:2]) > .22:
        raise ValueError(f'Fixture asset {asset_id} is outside the pick-zone smoke-test envelope')
    axes = np.asarray(feed['feed_axes_world'])
    lane = index % 2
    x, y = ((1.35, .29), (1.40, .13) if indexed else (1.38, .065))[lane]
    x -= .23 * (index // 2)
    position = np.asarray(feed['feed_center_m']) + np.array(
        [x, y, .5 * (feed['feed_dimensions_m'][2] + dimensions[2]) + .001]) @ axes
    quaternion = Rotation.from_matrix(axes.T).as_quat()[[3, 0, 1, 2]]
    path = '/World/P1SampleParcel' if index == 0 else f'/World/P1SampleParcel{index}'
    parcel = RigidObject(RigidObjectCfg(
        prim_path=path,
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(position), rot=tuple(quaternion)),
        spawn=sim_utils.UsdFileCfg(usd_path=str(asset.usd_path), activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False))))
    # Stopped-belt test assumption, not a measured material calibration.
    stage = omni.usd.get_context().get_stage()
    material = f'/World/P1SampleMaterial{index}'
    friction = (.7, .65)
    cfg = sim_utils.RigidBodyMaterialCfg(static_friction=friction[0], dynamic_friction=friction[1],
                                       friction_combine_mode='max', restitution=0.)
    cfg.func(material, cfg)
    prim = stage.GetPrimAtPath(path)
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.CollisionAPI):
            sim_utils.bind_physics_material(str(child.GetPath()), material)
    sim_utils.bind_physics_material(str(prim.GetPath()), material)
    return parcel, dict(asset_id=asset_id, dimensions_m=dimensions.tolist(), assumed_friction=list(friction),
                        path=path)


def conveyor_drive(stage, feed, *, rubber_belt=False):
    from pxr import Gf, PhysxSchema, Usd, UsdPhysics, UsdShade

    prim = stage.GetPrimAtPath('/World/conveyor_module/conveyor_belt')
    if rubber_belt:
        import isaaclab.sim as sim_utils

        path = '/World/P1FeedBeltMaterial'
        material = sim_utils.RigidBodyMaterialCfg(
            static_friction=.90, dynamic_friction=.82, restitution=0., friction_combine_mode='max')
        material.func(path, material)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            UsdShade.Material(stage.GetPrimAtPath(path)), UsdShade.Tokens.strongerThanDescendants, 'physics')
        colliders = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
                     if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not colliders or any(
                str(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial('physics')[0].GetPath()) != path
                for p in colliders):
            raise RuntimeError('P1 feed belt material did not bind to its collision shape')
    api = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(prim)
    api.CreateSurfaceVelocityEnabledAttr(True)
    api.CreateSurfaceVelocityLocalSpaceAttr(False)
    velocity = api.CreateSurfaceVelocityAttr(Gf.Vec3f(0., 0., 0.))
    axis = np.asarray(feed['feed_axes_world'][0])

    def drive(speed):
        # PhysX's contact-surface velocity is relative to the contacted body.
        velocity.Set(Gf.Vec3f(*(float(v) for v in -axis * speed)))

    return drive


def record_settling(parcel, record, out):
    position = parcel.data.root_pos_w[0].cpu().numpy()
    velocity = parcel.data.root_lin_vel_w[0].cpu().numpy()
    report = dict(record, settled_center_world_m=position.tolist(), velocity_world_m_s=velocity.tolist(),
                  scope='Physics diagnostic only; not an input to the perception worker.')
    (out / 'sample_parcel_physics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
