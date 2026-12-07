"""New conveyor scene; package sources and physical hand are shared read-only."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from .assets import JOINT_NAMES, SCENE_SCALE, frames

# Provisional installation, not yet a collision-certified workspace placement.
SUPPORT_CENTER_XY = (.57, -.65)
SUPPORT_SIZE = (.18, .18, 1.28)
# Mount origin lies on the +Y face, 160 mm below the column top.
BASE_POSITION = (.57, -.56, 1.12)
BASE_QUATERNION_WXYZ = (2 ** -.5, -(2 ** -.5), 0., 0.)
HOME = (0., -.5, 0., -1.4, 0., .5, 0.)
CAMERA_EYE = (.80, -.85, 2.50)
CAMERA_TARGET = (.80, 0., 1.35)


def world_from_base():
    pose = np.eye(4)
    wxyz = np.asarray(BASE_QUATERNION_WXYZ)
    pose[:3, :3] = Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()
    pose[:3, 3] = BASE_POSITION
    return pose


def support_cuboid():
    return dict(name='robot_support', dimensions_m=list(SUPPORT_SIZE),
        position_m=[*SUPPORT_CENTER_XY, SUPPORT_SIZE[2] / 2],
        quaternion_wxyz=[1., 0., 0., 0.])


def bind_shared_materials(stage, root, count):
    """Use the unchanged grasp material preset with the new scene's prim paths."""
    import isaaclab.sim as sim_utils
    from isaaclab_pipeline.grasp_materials import material_preset
    preset = material_preset('separated-moderate')
    groups = {
        'parcel': [root + '/Conveyor'] + [root + f'/Parcel_{i:02d}' for i in range(count)],
        'finger': [root + '/Robot/' + n for n in ('rq_left_inner_finger', 'rq_right_inner_finger')],
    }
    for name, paths in groups.items():
        path = '/World/PhysicsMaterials/LiteArm_' + name
        static, dynamic = preset[name]
        cfg = sim_utils.RigidBodyMaterialCfg(static_friction=static,
            dynamic_friction=dynamic, restitution=0., friction_combine_mode='max')
        cfg.func(path, cfg)
        for target in paths:
            if not stage.GetPrimAtPath(target).IsValid():
                raise ValueError('Missing contact target: ' + target)
            sim_utils.bind_physics_material(target, path)


def parcel_poses(assets, scene_urdf):
    belt = frames(ET.parse(scene_urdf).getroot())['conveyor_belt']
    rotation = belt[:3, :3]
    xyzw = Rotation.from_matrix(rotation).as_quat()
    quat = tuple(xyzw[[3, 0, 1, 2]])
    result = []
    levels = [0.] * 4
    for i, asset in enumerate(assets):
        column = i % 4
        # Two rows near the discharge end of the inclined source conveyor.
        x, y = np.array((1.01 + .27 * (column // 2), -.17 + .34 * (column % 2))) * SCENE_SCALE
        size = np.asarray(asset.dimensions_m)
        # Shared convert_parcel_assets already centers the USD geometry.
        local = np.array([x, y, .01 * SCENE_SCALE + levels[column] + size[2] / 2 + .005])
        position = belt[:3, 3] + rotation @ local
        levels[column] += size[2] + .005
        result.append((tuple(position), quat))
    return result


def build_scene(manifest, assets):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils import configclass
    from isaaclab_pipeline.scene import D435_INTRINSICS, ros_camera_look_at_quaternion
    from isaaclab_pipeline.grasp_asset import GRIPPER_JOINTS, grasp_force_profile

    @configclass
    class LiteScene(InteractiveSceneCfg):
        pass

    cfg = LiteScene(num_envs=1, env_spacing=8., replicate_physics=False)
    cfg.floor = AssetBaseCfg(prim_path='/World/Ground', spawn=sim_utils.GroundPlaneCfg())
    cfg.light = AssetBaseCfg(prim_path='/World/Light', spawn=sim_utils.DomeLightCfg(intensity=2200.))
    drive = sim_utils.UrdfConverterCfg.JointDriveCfg(
        gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0., damping=0.))
    cfg.conveyor = AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Conveyor', spawn=sim_utils.UrdfFileCfg(
        asset_path=manifest['scene_physics_urdf'], fix_base=True, merge_fixed_joints=True,
        joint_drive=drive))
    from isaaclab_pipeline.grasp_materials import material_preset
    belt_material = material_preset('separated-moderate')['parcel']
    surface = manifest['placement_surface']
    cfg.placement_belt = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/PlacementBelt',
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(surface['position_m']),
            rot=tuple(surface['quaternion_wxyz'])),
        spawn=sim_utils.CuboidCfg(size=tuple(surface['dimensions_m']),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=surface['mass_kg']),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=belt_material[0],
                dynamic_friction=belt_material[1], restitution=0., friction_combine_mode='max'),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(surface['diffuse_color']))))
    cfg.robot = ArticulationCfg(prim_path='{ENV_REGEX_NS}/Robot',
        spawn=sim_utils.UrdfFileCfg(asset_path=manifest['robot_urdf'], fix_base=True,
            merge_fixed_joints=True, self_collision=False, collider_type='convex_hull',
            activate_contact_sensors=True, joint_drive=drive,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=64,
                solver_velocity_iteration_count=8)),
        init_state=ArticulationCfg.InitialStateCfg(pos=BASE_POSITION,
            rot=BASE_QUATERNION_WXYZ, joint_pos=dict(zip(JOINT_NAMES, HOME))),
        actuators={
            'arm': ImplicitActuatorCfg(joint_names_expr=list(JOINT_NAMES),
                effort_limit_sim={n: manifest['urdf_limits'][n]['effort'] for n in JOINT_NAMES},
                velocity_limit_sim={n: manifest['urdf_limits'][n]['velocity'] for n in JOINT_NAMES},
                stiffness=400., damping=40.),
            'finger': ImplicitActuatorCfg(joint_names_expr=['rq_finger_joint'],
                effort_limit_sim=grasp_force_profile('catalog-per-jaw')['virtual_joint_torque_limit_nm'],
                velocity_limit_sim=2., stiffness=40., damping=1.),
            'passive': ImplicitActuatorCfg(joint_names_expr=GRIPPER_JOINTS[1:],
                effort_limit_sim=0., velocity_limit_sim=1000., stiffness=0., damping=0.)})
    # A separate support, not a change to the supplied conveyor model.
    cfg.support = AssetBaseCfg(prim_path='{ENV_REGEX_NS}/Support',
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(support_cuboid()['position_m'])),
        spawn=sim_utils.CuboidCfg(size=SUPPORT_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.25, .28, .30))))
    objects = {}
    for i, (asset, (position, quat)) in enumerate(zip(assets, parcel_poses(assets, manifest['scene_urdf']))):
        objects[f'parcel_{i:02d}'] = RigidObjectCfg(prim_path=f'{{ENV_REGEX_NS}}/Parcel_{i:02d}',
            init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=quat),
            spawn=sim_utils.UsdFileCfg(usd_path=str(asset.usd_path), activate_contact_sensors=True,
                semantic_tags=[('class', 'parcel')],
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,
                    angular_damping=2., solver_position_iteration_count=16,
                    solver_velocity_iteration_count=2, max_depenetration_velocity=2.)))
    cfg.parcels = RigidObjectCollectionCfg(rigid_objects=objects)
    cfg.rgbd_camera = CameraCfg(prim_path='{ENV_REGEX_NS}/Camera', width=1280, height=720,
        data_types=['rgb', 'distance_to_image_plane'], depth_clipping_behavior='zero',
        offset=CameraCfg.OffsetCfg(pos=CAMERA_EYE,
            rot=tuple(ros_camera_look_at_quaternion(CAMERA_EYE, CAMERA_TARGET)), convention='ros'),
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=D435_INTRINSICS, width=1280, height=720, clipping_range=(.05, 6.)))
    cfg.overview_camera = CameraCfg(prim_path='{ENV_REGEX_NS}/OverviewCamera', width=1280, height=720,
        data_types=['rgb'], offset=CameraCfg.OffsetCfg(pos=(4., -4., 3.2),
            rot=tuple(ros_camera_look_at_quaternion((4., -4., 3.2), (.9, 0., .8))), convention='ros'),
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=[700., 0., 640., 0., 700., 360., 0., 0., 1.],
            width=1280, height=720, clipping_range=(.05, 12.)))
    return cfg
