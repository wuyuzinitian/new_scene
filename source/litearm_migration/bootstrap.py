"""Process-local robot/scene bindings; the original V2 files remain read-only."""
import sys
import xml.etree.ElementTree as ET
import numpy as np


def install():
    from .runtime_overlay import install as install_overlay
    install_overlay()
    from .assets import JOINT_NAMES
    from .runtime_assets import CONFIG, URDF, joint_limits
    from .scene import HOME
    from isaaclab_pipeline import piper_asset
    piper_asset.PIPER_ARM_JOINT_NAMES = list(JOINT_NAMES)
    piper_asset.PIPER_JOINT_LIMITS = joint_limits()
    piper_asset.PIPER_HOME_JOINTS = np.asarray(HOME)
    root = ET.parse(URDF).getroot()
    speeds = [float(root.find(f'joint[@name="{n}"]/limit').get('velocity')) for n in JOINT_NAMES]
    piper_asset.PIPER_JOINT_SPEED_LIMITS_RAD_S = np.asarray(speeds)
    from .fixed_mount import install_cpu_world_queries
    install_cpu_world_queries()
    from . import ik_compat
    sys.modules['isaaclab_pipeline.piper_analytic_ik'] = ik_compat
    from .planner import LiteArmPlanner
    from isaaclab_pipeline import curobo_planner, grasp_config, dynamics_client
    from .continuous_route import continuous_route
    curobo_planner.continuous_analytic_route = continuous_route
    curobo_planner.Ur10CuroboPlanner = LiteArmPlanner
    grasp_config.build = lambda **kwargs: CONFIG
    from .dynamics_service import LiteArmDynamicsClient
    dynamics_client.DynamicsClient = LiteArmDynamicsClient
    from isaaclab_pipeline import piper_control_profiles
    from copy import deepcopy
    def control_parameters(parameters, mode):
        if mode != 'acceleration':
            raise ValueError('LiteArm migration currently validates acceleration mode only')
        result = deepcopy(parameters)
        if len(result['joint_names']) != 7:
            raise ValueError('LiteArm control parameters require seven joints')
        result.update(control_mode=mode, robot_gravity_enabled=True,
            interface_limits_source='LiteArm URDF effort/velocity and local acceleration extension',
            actuator_ceiling_scope='Supplied asset limits, not hardware certified')
        return result
    piper_control_profiles.control_parameters = control_parameters
    from .workspace import install_constants, release_center_is_safe, release_centers_world
    install_constants()
    from isaaclab_pipeline import grasp_release
    grasp_release._v2_release_center_is_safe = grasp_release.release_center_is_safe
    grasp_release.release_center_is_safe = release_center_is_safe
    grasp_release.release_centers_world = release_centers_world
    from .conveyor import install as install_conveyor
    install_conveyor()
    from .hull_witness import install as install_hull_witness
    install_hull_witness()
    from .branch_frontier import install as install_branch_frontier
    install_branch_frontier()
    from .transport_fallback import install as install_transport_fallback
    install_transport_fallback()
