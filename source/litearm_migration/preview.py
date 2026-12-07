"""Asset/physics preview only. Does not claim an integrated sorting controller."""
import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out-dir', type=Path, required=True)
parser.add_argument('--steps', type=int, default=1000)
parser.add_argument('--seed', type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def main():
    import cv2
    import numpy as np
    import torch
    import xml.etree.ElementTree as ET
    import omni.usd
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_pipeline.scene import convert_parcel_assets
    from isaaclab_pipeline.grasp_asset import configure_mimic_constraints, configure_pad_contacts
    from .assets import prepare, JOINT_NAMES, frames
    from .scene import (build_scene, HOME, BASE_POSITION, BASE_QUATERNION_WXYZ,
                        world_from_base, bind_shared_materials)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = prepare()
    assets = convert_parcel_assets(8, args.seed, uniform_scale=.8,
        relative_scales={1: .9}, asset_overrides={3: '37'},
        cache_dir=Path(__file__).parent / 'generated/parcel_cache')
    sim = SimulationContext(SimulationCfg(dt=.002, device='cpu'))
    scene = InteractiveScene(build_scene(manifest, assets))
    stage = omni.usd.get_context().get_stage()
    robot_path = scene.env_prim_paths[0] + '/Robot'
    configure_mimic_constraints(stage, robot_path)
    configure_pad_contacts(stage, robot_path)
    bind_shared_materials(stage, scene.env_prim_paths[0], len(assets))
    sim.set_camera_view(eye=(4., -4., 3.2), target=(1.2, 0., 1.))
    sim.reset()
    scene.reset()
    robot = scene['robot']
    ids = robot.find_joints(list(JOINT_NAMES), preserve_order=True)[0]
    q = torch.tensor([HOME], dtype=torch.float32)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids)
    robot.set_joint_position_target(q, joint_ids=ids)
    for step in range(args.steps):
        if not app.is_running():
            break
        scene.write_data_to_sim()
        sim.step(render=step % 10 == 0)
        scene.update(.002)
    sim.render()
    camera = scene['rgbd_camera']
    camera.update(.002, force_recompute=True)
    rgb = camera.data.output['rgb'][0].cpu().numpy()[..., :3]
    depth = camera.data.output['distance_to_image_plane'][0].cpu().numpy()
    cv2.imwrite(str(args.out_dir / 'rgb.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    np.save(args.out_dir / 'depth.npy', depth)
    scene['overview_camera'].update(.002, force_recompute=True)
    overview = scene['overview_camera'].data.output['rgb'][0].cpu().numpy()[..., :3]
    cv2.imwrite(str(args.out_dir / 'overview.png'), cv2.cvtColor(overview, cv2.COLOR_RGB2BGR))
    actual_q = robot.data.joint_pos[0, ids].cpu().numpy()
    expected_wrist = (world_from_base() @ frames(ET.parse(manifest['robot_urdf']).getroot(),
        dict(zip(JOINT_NAMES, actual_q)))['joint7'])[:3, 3]
    wrist_id = robot.find_bodies('joint7')[0][0]
    wrist_error = float(np.linalg.norm(robot.data.body_pos_w[0, wrist_id].cpu().numpy() - expected_wrist))
    report = dict(mode='scene_preview_only', closed_loop=False,
        arm_joint_names=[robot.joint_names[i] for i in ids],
        actual_arm_positions=robot.data.joint_pos[0, ids].cpu().tolist(),
        parcel_positions=scene['parcels'].data.object_pos_w[0].cpu().tolist(),
        parcel_quaternions_wxyz=scene['parcels'].data.object_quat_w[0].cpu().tolist(),
        parcel_dimensions_m=[list(a.dimensions_m) for a in assets],
        robot_base_position_m=list(BASE_POSITION),
        robot_base_quaternion_wxyz=list(BASE_QUATERNION_WXYZ),
        assets=[a.asset_id for a in assets],
        measured_wrist_fk_position_error_m=wrist_error,
        finite_depth_pixels=int((np.isfinite(depth) & (depth > 0)).sum()))
    (args.out_dir / 'preview.json').write_text(json.dumps(report, indent=2) + '\n')
    stage.Export(str(args.out_dir / 'scene.usda'))
    if not args.headless:
        while app.is_running():
            scene.write_data_to_sim()
            sim.step()
            scene.update(.002)


try:
    main()
finally:
    app.close(wait_for_replicator=False, skip_cleanup=True)
