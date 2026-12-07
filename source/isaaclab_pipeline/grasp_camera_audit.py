"""Explicit diagnostic camera sweep; never pick, reposition or count deliveries."""
import json
from pathlib import Path
import time

import numpy as np

from .grasp_runtime_io import write_json


def load_layouts(path):
    rows=json.loads(Path(path).read_text())
    if not isinstance(rows,list) or not rows:raise ValueError('Nonempty camera layout list required')
    for row in rows:
        if not isinstance(row,dict) or set(row)!={'eye_world_m','target_world_m'}:
            raise ValueError('Each layout requires only eye_world_m and target_world_m')
        eye=np.asarray(row['eye_world_m'],dtype=float);target=np.asarray(row['target_world_m'],dtype=float)
        if (eye.shape!=(3,) or target.shape!=(3,) or not np.isfinite([eye,target]).all()
                or np.linalg.norm((target-eye)[:2])<.001 or np.linalg.norm(target-eye)<.1):
            raise ValueError('Finite nonvertical separated camera eye and target required')
    return rows


def layout_calibration_report(request,frame,layout):
    from scipy.spatial.transform import Rotation
    from .scene import ros_camera_look_at_quaternion
    extrinsic=request['camera_to_robot'];frame=np.asarray(frame,dtype=float)
    observed=np.eye(4)
    observed[:3,:3]=Rotation.from_quat(extrinsic['quaternion_xyzw']).as_matrix()
    observed[:3,3]=extrinsic['translation_m']
    expected=np.eye(4);expected[:3,3]=layout['eye_world_m']
    quaternion=ros_camera_look_at_quaternion(layout['eye_world_m'],layout['target_world_m'])
    expected[:3,:3]=Rotation.from_quat(np.asarray(quaternion)[[1,2,3,0]]).as_matrix()
    expected=np.linalg.inv(frame)@expected
    translation=float(np.linalg.norm(expected[:3,3]-observed[:3,3]))
    angle=float(Rotation.from_matrix(expected[:3,:3].T@observed[:3,:3]).magnitude())
    return dict(passed=translation<=1e-5 and angle<=1e-5,
        translation_error_m=translation,rotation_error_rad=angle,
        source='Requested camera mount vs freshly reported camera/robot calibration')


def run_camera_audit(task,path):
    import torch
    from .scene import ros_camera_look_at_quaternion
    from .grasp_loaded_hint import start_loaded_hint
    from .lookahead import loaded_hint_completion_summary
    layouts=load_layouts(path);camera=task.scene['rgbd_camera'];results=[]
    camera.cfg.update_latest_camera_pose=True
    for index,layout in enumerate(layouts):
        directory=task.out/f'camera_{index:02d}';directory.mkdir(parents=True,exist_ok=True)
        task.cycle_dir=directory
        row=dict(layout=layout,model_seed=int(task.args.seed),physical_grip_verified=False,
            selected=False,complete_loaded_hint=None)
        started=time.perf_counter()
        try:
            task.planner.detach_object()
            quaternion=ros_camera_look_at_quaternion(layout['eye_world_m'],layout['target_world_m'])
            camera.set_world_poses(torch.as_tensor(np.asarray([layout['eye_world_m']]),device=camera.device),
                torch.as_tensor(np.asarray([quaternion]),device=camera.device),convention='ros')
            # Populate the new camera render before taking the frame-bound request.
            for _ in range(2):task.sim.render()
            request=task.capture(index,cycle_dir=directory)
            # Capture IDs differ; the learned sampler seed must not.
            request['seed']=int(task.args.seed)
            write_json(directory/'request.json',request)
            write_json(directory/'request_capture_00.json',request)
            row['calibration']=layout_calibration_report(request,task.frame(),layout)
            if not row['calibration']['passed']:
                raise ValueError('Rendered camera layout and frame-bound calibration disagree')
            response=task.receive_perception(request)
            row.update(distinct_sam_instances=response['metadata']['distinct_instance_count'],
                model_input_instances=response['metadata']['model_input_instances'])
            choice=task.select(response)
            if choice is not None:
                write_json(directory/'selected_grasp.json',{key:value for key,value in choice.items()
                    if key not in ('pregrasp','contact')})
                row.update(selected=True,target=choice['target']['name'],score=choice['score'],
                    candidate=choice['candidate'],pregrasp_offset_m=choice['pregrasp_offset_m'])
                hint=start_loaded_hint(task,choice)
                if hint is not None:
                    completed=hint.final_future.result()
                    row['complete_loaded_hint']=loaded_hint_completion_summary(completed)
                    hint.mark_consumed()
        except Exception as error:
            row.update(error=str(error),error_type=type(error).__name__)
        finally:
            row['diagnostic_wall_s']=time.perf_counter()-started;results.append(row)
            write_json(task.out/'camera_layout_native_audit.json',dict(
                diagnostic_only=True,arm_trajectory_executed=False,actor_poses_overridden_during_sweep=False,
                same_model_seed_for_all_layouts=True,
                gt_used_for_model_inputs=False,physical_task_verified=False,sorted_pick_count=0,
                results=results,scope='Rendered RGB-D, original model and source preflight only; NOT grip success'))
            print('GRASP_CAMERA_AUDIT:'+json.dumps(row),flush=True)
    return results
