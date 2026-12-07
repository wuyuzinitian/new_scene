"""Execute the preserved V2 grasp task with the LiteArm scene/model bindings."""
import json
import os
import traceback
from pathlib import Path

from .bootstrap import install
install()
# Reuse its argument contract and AppLauncher, not its Piper scene builder.
from isaaclab_pipeline import run_grasp_sort as source


def main():
    import numpy as np
    import torch
    import omni.usd
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_pipeline.grasp_asset import (configure_mimic_constraints,
        configure_pad_contacts, DRIVE_JOINT)
    from isaaclab_pipeline.grasp_materials import configure_contact_materials
    from isaaclab_pipeline.grasp_motor_control import apply_motor_command
    from isaaclab_pipeline.grasp_execution import GraspSortingTask
    from isaaclab_pipeline.grasp_runtime_signals import install_interrupt_handlers, raise_pending_interrupt
    from isaaclab_pipeline.scene import convert_parcel_assets
    from .assets import OUTPUT, JOINT_NAMES
    from .scene import build_scene, HOME, BASE_POSITION, BASE_QUATERNION_WXYZ
    from .runtime_assets import URDF
    from .v2_contract import verify

    args = source.ARGS
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((OUTPUT/'manifest.json').read_text())
    manifest['robot_urdf'] = str(URDF)
    assets = convert_parcel_assets(8, args.seed, uniform_scale=args.parcel_scale,
        relative_scales=source.parcel_relative_scales(args.parcel_relative_scale, 8),
        asset_overrides=source.parcel_asset_overrides(args.parcel_asset_override, 8),
        cache_dir=OUTPUT/'parcel_cache')[:args.parcel_count]
    cfg = build_scene(manifest, assets)
    from isaaclab_pipeline.piper_asset import PIPER_ACTUATOR_STIFFNESS, PIPER_ACTUATOR_DAMPING
    cfg.robot.actuators['arm'].stiffness = PIPER_ACTUATOR_STIFFNESS
    cfg.robot.actuators['arm'].damping = PIPER_ACTUATOR_DAMPING
    cfg.robot.actuators['fingers'] = cfg.robot.actuators.pop('finger')
    if args.camera_eye_world is not None:
        from isaaclab_pipeline.scene import ros_camera_look_at_quaternion
        cfg.rgbd_camera.offset.pos = tuple(args.camera_eye_world)
        cfg.rgbd_camera.offset.rot = tuple(ros_camera_look_at_quaternion(
            args.camera_eye_world, args.camera_target_world))
    # The same physical side mounting is encoded in a fixed root URDF joint.
    cfg.robot.init_state.rot = (1., 0., 0., 0.)
    cfg.finger_contacts = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/rq_.*_inner_finger',
        update_period=0., history_length=2)
    if os.environ.get('LITEARM_TRACE_EXECUTION') == '1':
        cfg.arm_contacts = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Robot/joint[1-7]',
            update_period=0., history_length=1)
    for side in ('left', 'right'):
        setattr(cfg, side+'_parcel_contacts', ContactSensorCfg(
            prim_path=f'{{ENV_REGEX_NS}}/Robot/rq_{side}_inner_finger', update_period=0., history_length=2,
            filter_prim_paths_expr=[f'{{ENV_REGEX_NS}}/Parcel_{i:02d}' for i in range(len(assets))],
            max_contact_data_count_per_prim=4))
    for i in range(len(assets)):
        setattr(cfg, f'parcel_{i:02d}_belt_contacts', ContactSensorCfg(
            prim_path=f'{{ENV_REGEX_NS}}/Parcel_{i:02d}', update_period=0., history_length=2,
            filter_prim_paths_expr=['{ENV_REGEX_NS}/PlacementBelt']))
    sim = SimulationContext(SimulationCfg(dt=args.physics_dt, device='cpu', gravity=(0., 0., -9.81)))
    scene = InteractiveScene(cfg)
    stage = omni.usd.get_context().get_stage()
    root = scene.env_prim_paths[0]
    from .surface_belt import configure as configure_surface_belt
    from isaaclab_pipeline.scene2_conveyor import SCENE2_CONVEYOR_ADVANCE_SPEED_M_S
    (out/'surface_belt.json').write_text(json.dumps(configure_surface_belt(
        stage, root+'/PlacementBelt', SCENE2_CONVEYOR_ADVANCE_SPEED_M_S), indent=2)+'\n')
    from pxr import Usd
    # Imported fixed conveyor meshes are instanceable by default. Material
    # binding must reach their real colliders, as in the source V2 scene.
    for prim in list(Usd.PrimRange(stage.GetPrimAtPath(root+'/Conveyor'))):
        if prim.IsInstance():
            prim.SetInstanceable(False)
    pad = configure_pad_contacts(stage, root+'/Robot')
    configure_mimic_constraints(stage, root+'/Robot')
    contact, bindings = configure_contact_materials(stage, root, len(assets), pad,
        args.contact_material_model, pad_contact_model=args.pad_contact_model)
    for name, value in [('pad_contact_model', pad), ('contact_material', contact),
                        ('pad_material_bindings', bindings), ('piper_alignment_profile', source.PIPER_ALIGNMENT_REPORT)]:
        (out/(name+'.json')).write_text(json.dumps(value, indent=2)+'\n')
    sim.set_camera_view(eye=(2., -2.5, 2.2), target=(.5, 0., .8))
    sim.reset()
    scene.reset()
    robot = scene['robot']
    arm_ids = robot.find_joints(list(JOINT_NAMES), preserve_order=True)[0]
    q = torch.tensor([HOME], dtype=torch.float32)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=arm_ids)
    robot.set_joint_position_target(q, joint_ids=arm_ids)
    robot.set_joint_velocity_target(torch.zeros_like(q), joint_ids=arm_ids)
    finger_ids = robot.find_joints(DRIVE_JOINT)[0]
    robot.set_joint_position_target(torch.zeros((1, 1)), joint_ids=finger_ids)
    install_interrupt_handlers()
    trace = []
    contact_trace = []
    trace_stages, trace_cycles = [], []
    task = None
    diagnostic = os.environ.get('LITEARM_TRACE_EXECUTION', '0') == '1'

    def step(count, before=None, after=None, grip_force_n=125.):
        for _ in range(int(round(count*.01/args.physics_dt))):
            if before is not None:
                before()
            apply_motor_command(robot, finger_ids, grip_force_n, args.gripper_controller, args.gripper_force_model)
            scene.write_data_to_sim()
            sim.step(render=not args.headless and sim.current_time_step_index % max(1, round(.02/args.physics_dt)) == 0)
            scene.update(args.physics_dt)
            if diagnostic:
                runtime = getattr(task, '_piper_runtime', None)
                trace_stages.append(getattr(runtime, 'active_stage', 'idle'))
                trace_cycles.append(Path(task.cycle_dir).name if task is not None else '')
                contact_trace.append(scene['arm_contacts'].data.net_forces_w[0].cpu().numpy().copy())
                trace.append(np.concatenate(([float(sim.current_time)],
                    robot.data.joint_pos[0, arm_ids].cpu().numpy(),
                    robot.data.joint_vel[0, arm_ids].cpu().numpy(),
                    robot.data.joint_pos_target[0, arm_ids].cpu().numpy(),
                    robot.data.joint_vel_target[0, arm_ids].cpu().numpy(),
                    robot.data.applied_torque[0, arm_ids].cpu().numpy())))
            raise_pending_interrupt()
            if after is not None:
                after()

    step(150)
    from .assets import frames
    import xml.etree.ElementTree as ET
    measured = robot.data.joint_pos[0, arm_ids].cpu().numpy()
    urdf_root = ET.parse(URDF).getroot()
    source_mass = sum(float(n.get('value')) for n in urdf_root.findall('link/inertial/mass'))
    physical_mass = float(robot.root_physx_view.get_masses()[0].sum())
    expected = frames(urdf_root, dict(zip(JOINT_NAMES, measured)))['joint7'][:3, 3]+BASE_POSITION
    actual = robot.data.body_pos_w[0, robot.find_bodies('joint7')[0][0]].cpu().numpy()
    fk_error = float(np.linalg.norm(expected-actual))
    (out/'litearm_binding.json').write_text(json.dumps(dict(v2_contract=verify(),
        mounting_position=BASE_POSITION, physical_mounting_quaternion_wxyz=BASE_QUATERNION_WXYZ,
        fk_position_error_m=fk_error, joint_names=list(JOINT_NAMES),
        source_mass_kg=source_mass, physical_mass_kg=physical_mass,
        ik_solver='curobo_numerical_7dof', executor_dispatch='piper_compatible',
        ik_cuda_graph=os.environ.get('LITEARM_IK_CUDA_GRAPH', '1') == '1',
        experimental_batch_lift_screen=os.environ.get('LITEARM_BATCH_LIFT_SCREEN', '0') == '1',
        static_geometry_cache=True, batched_endpoint_collision=True,
        next_pick_schedule='reuse_pending_background_no_foreground_race',
        progressive_contact_branches=True,
        parallel_opening=os.environ.get('GRASP_PARALLEL_OPENING', '0') == '1',
        fixed_base_bounds_prefilter=True,
        belt_diagnostic_coordinates='belt-local; see belt_frame_world.json'), indent=2)+'\n')
    from .workspace import belt_frame
    (out/'belt_frame_world.json').write_text(json.dumps(belt_frame().tolist())+'\n')
    if fk_error > .002:
        raise RuntimeError('Physical/URDF flange FK mismatch')
    if abs(source_mass-physical_mass) > .01:
        raise RuntimeError('Physical/URDF robot mass mismatch')
    if os.environ.get('LITEARM_REPLAY_BELT'):
        from .replay_belt import run as replay_belt
        replay_belt(scene, assets, step, args.physics_dt, os.environ['LITEARM_REPLAY_BELT'], out)
        return
    sim.render()
    scene['rgbd_camera'].update(0., force_recompute=True)
    if args.scene_only:
        import cv2
        camera = scene['rgbd_camera']
        rgb = camera.data.output['rgb'][0].cpu().numpy()[..., :3]
        cv2.imwrite(str(out/'rgb.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.save(out/'depth.npy', camera.data.output['distance_to_image_plane'][0].cpu().numpy())
        (out/'scene_only.json').write_text(json.dumps(dict(scene_only=True, task_closed_loop=False))+'\n')
        if not args.headless:
            while source.APP.is_running():
                step(1)
        return
    task = GraspSortingTask(sim, scene, assets, out, args, step)
    if os.environ.get('LITEARM_PROFILE_ACTUAL_LOADED', '0') == '1':
        from .profile_loaded import install as install_loaded_profile
        install_loaded_profile()
    try:
        valid, reason = task.planner.check_state(list(JOINT_NAMES), measured)
        if not valid:
            raise RuntimeError('Initial measured arm state invalid: '+str(reason))
        from .ik_compat import inverse_suction_batch
        position, quaternion = task.planner.tcp_pose(list(JOINT_NAMES), measured)
        inverse_suction_batch([position]*4, [quaternion]*4, measured)
        replay = os.environ.get('LITEARM_REPLAY_LOADED_HINT')
        replay_next = os.environ.get('LITEARM_REPLAY_NEXT_PICK')
        replay_prefix = os.environ.get('LITEARM_REPLAY_LOADED_PREFIX')
        if sum(map(bool, (replay, replay_next, replay_prefix))) > 1:
            raise ValueError('Only one planning replay mode can be selected')
        if replay_prefix:
            if not args.headless:
                raise ValueError('Loaded prefix replay requires headless mode')
            from .replay_loaded_prefix import run as replay_loaded_prefix
            replay_loaded_prefix(task, replay_prefix)
        elif replay_next:
            if not args.headless:
                raise ValueError('Next-pick replay requires headless mode')
            from .replay_next_pick import run as replay_next_pick
            replay_next_pick(task, replay_next)
        elif replay:
            if not args.headless:
                raise ValueError('Loaded hint replay requires headless mode')
            from .replay_loaded_hint import run as replay_loaded_hint
            replay_loaded_hint(task, replay)
        else:
            task.run()
    finally:
        if diagnostic:
            import shutil
            shutil.copy2(URDF, out/'motion_audit_robot.urdf')
            np.savez_compressed(out/'execution_tracking.npz', samples=np.asarray(trace),
                arm_contact_forces_w=np.asarray(contact_trace),
                stages=np.asarray(trace_stages), cycles=np.asarray(trace_cycles),
                columns=np.asarray(['sim_time'] + [f'{field}:{name}' for field in
                    ('q', 'qd', 'target_q', 'target_qd', 'applied_torque') for name in JOINT_NAMES]))
        from .fixed_mount import geometry_cache_info
        (out/'fixed_mount_geometry_cache.json').write_text(
            json.dumps(geometry_cache_info(), indent=2)+'\n')
        (out/'final_robot_state.json').write_text(json.dumps(dict(
            joint_names=list(JOINT_NAMES),
            positions=robot.data.joint_pos[0, arm_ids].cpu().tolist(),
            targets=robot.data.joint_pos_target[0, arm_ids].cpu().tolist(),
            velocities=robot.data.joint_vel[0, arm_ids].cpu().tolist(),
            applied_torque=robot.data.applied_torque[0, arm_ids].cpu().tolist(),
            finger_forces=scene['finger_contacts'].data.net_forces_w[0].cpu().tolist()), indent=2)+'\n')
        task.close()


if __name__ == '__main__':
    import os
    import sys
    code = 0
    try:
        main()
    except BaseException:
        code = 1
        source.ARGS.out_dir.mkdir(parents=True, exist_ok=True)
        (source.ARGS.out_dir/'litearm_error.txt').write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
