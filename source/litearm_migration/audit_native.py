"""GPU FK/IK audit. No robot commands, no grasp-success claim."""
import argparse
import json
import time
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from .assets import OUTPUT
from .kinematics import LiteArmKinematics
from .native_ik import LiteArmBatchIK
from .scene import HOME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    cpu = LiteArmKinematics(OUTPUT / 'litearm_robotiq.urdf')
    gpu = LiteArmBatchIK(OUTPUT / 'litearm_grasp.yml')
    rng = np.random.default_rng(17)
    q = rng.uniform(cpu.lower, cpu.upper, (10, 7))
    q[0] = HOME
    expected = np.asarray([cpu.fk(row) for row in q])
    positions, wxyz = gpu.fk(q)
    rotations = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix()
    pe = np.linalg.norm(positions - expected[:, :3, 3], axis=1)
    re = Rotation.from_matrix(np.transpose(rotations, (0, 2, 1)) @ expected[:, :3, :3]).magnitude()
    started = time.perf_counter()
    result = gpu.solve(expected, np.asarray(HOME))
    model = gpu.solver.kinematics
    state = model.get_state(gpu.tensor_args.to_device([HOME]))
    spheres = state.link_spheres_tensor[0].cpu().numpy()
    config = model.kinematics_config
    names = {v: k for k, v in config.link_name_to_idx_map.items()}
    sphere_links = [names[int(i)] for i in config.link_sphere_idx_map.cpu().numpy()]
    matrix = model.self_collision_config.collision_matrix.cpu().numpy()
    overlap = spheres[:, 3, None] + spheres[None, :, 3] - np.linalg.norm(
        spheres[:, None, :3] - spheres[None, :, :3], axis=-1)
    pairs = {}
    for i, j in zip(*np.where(np.triu((overlap > 0) & (matrix > 0), 1))):
        key = (sphere_links[i], sphere_links[j])
        pairs[key] = max(pairs.get(key, 0.), float(overlap[i, j]))
    report = dict(kind='native_seven_axis_kinematics_audit', closed_loop=False,
        source_config_sha256=hashlib.sha256((OUTPUT / 'litearm_grasp.yml').read_bytes()).hexdigest(),
        source_spheres_sha256=hashlib.sha256((OUTPUT / 'litearm_spheres.yml').read_bytes()).hexdigest(),
        v2_contract=gpu.v2_contract,
        home_native_overlaps=[dict(links=list(pair), penetration_m=depth)
            for pair, depth in sorted(pairs.items(), key=lambda row: -row[1])],
        fk_position_errors_m=pe.tolist(), fk_rotation_errors_rad=re.tolist(),
        fk_passed=bool(pe.max() < .002 and re.max() < .01),
        self_collision_checked=True, environment='empty for FK/IK roundtrip only',
        ik_success=result['success'].tolist(),
        source_states_native_valid=gpu.solver.check_valid(gpu.tensor_args.to_device(q)).cpu().tolist(),
        ik_position_errors_m=result['position_error'].tolist(),
        ik_rotation_errors_rad=result['rotation_error'].tolist(),
        cold_batch_wall_s=time.perf_counter() - started,
        notes='Random FK targets may self collide; IK must not accept them without collision proof.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if not report['fk_passed']:
        raise RuntimeError('Native FK does not match independent URDF FK')


if __name__ == '__main__':
    main()
