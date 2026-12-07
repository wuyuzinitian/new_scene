"""Source handoff policy for the fixed-camera rigid Isaac scene."""
import os

import numpy as np

from .geometry import camera_to_robot_extrinsic,quat_wxyz_to_matrix
from .lookahead import stationary_pickup_snapshot


def observation_handoff(task,result,response,report):
    """No image re-render when the existing source snapshot is still valid.

    Only the Isaac app supplies the live rigid collision map used here. This
    is not an automatic freshness shortcut for a real camera/deformable scene.
    Missing sensor metadata retains the original depth test.
    """
    if os.environ.get('GRASP_SOURCE_HANDOFF_OBSERVATION','0')!='1':
        report['observation_policy']='fresh_depth'
        return task.observation_current(response,result['request'])
    request=result['request']
    try:
        camera=task.scene['rgbd_camera']
        actual=camera_to_robot_extrinsic(camera.data.pos_w[0].cpu().numpy(),
            camera.data.quat_w_ros[0].cpu().numpy(),task.robot.data.root_pos_w[0].cpu().numpy(),
            task.robot.data.root_quat_w[0].cpu().numpy())
        expected=request['camera_to_robot'];params=request['camera_params']
        k=camera.data.intrinsic_matrices[0].cpu().numpy()
        calibration=np.array([params['fx'],params['fy'],params['cx'],params['cy']])
        measured=np.array([k[0,0],k[1,1],k[0,2],k[1,2]])
        rotate=lambda q:quat_wxyz_to_matrix(np.asarray(q)[[3,0,1,2]])
        fixed=bool(np.allclose(actual['translation_m'],expected['translation_m'],atol=1e-6,rtol=0.) and
            np.allclose(rotate(actual['quaternion_xyzw']),rotate(expected['quaternion_xyzw']),atol=1e-6,rtol=0.) and
            np.allclose(calibration,measured,atol=1e-6,rtol=0.))
    except (AttributeError,KeyError,TypeError,ValueError,IndexError):
        report['observation_policy']='fresh_depth_missing_fixed_camera_evidence'
        return task.observation_current(response,request)
    if not fixed:
        report['observation_policy']='reject_camera_calibration_or_pose_changed'
        return False
    current=task.boxes()
    released={box['name'] for box in current if box['index'] in task.finished}
    stable=stationary_pickup_snapshot(result['boxes'],current,released)
    frame=np.allclose(result['frame'],task.frame(),atol=1e-6,rtol=0.)
    report.update(observation_policy='source_fixed_camera_rigid_snapshot',
        pickup_snapshot_unchanged=bool(stable),fixed_camera_verified=True,
        base_frame_unchanged=bool(frame),actual_curve_check_still_required=True,
        raw_prediction_or_score_changed=False)
    return bool(stable and frame)
