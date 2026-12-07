"""Physical replay of one archived learned candidate; never a whole-task gate."""
import json
from pathlib import Path

import numpy as np

from .geometry import quat_wxyz_to_matrix,pose_matrix
from .grasp_candidates import observed_pad_contact
from .grasp_execution import write_json
from .piper_asset import PIPER_ARM_JOINT_NAMES


def run_recorded_candidate(task,source_world,audit_path,candidate_index):
    source_world=Path(source_world).resolve();audit=json.loads(Path(audit_path).read_text())
    if Path(audit['source_world']).resolve()!=source_world:
        raise ValueError('Candidate provenance differs from the fixture world')
    if getattr(task,'pad_refiner',None) is None:
        raise ValueError('Recorded candidate requires explicit source-hull narrow-phase mode')
    world=json.loads(source_world.read_text());example=audit['target_only_examples'][candidate_index]
    predictions=Path(world['perception_predictions']).resolve()
    requests=[json.loads(path.read_text()) for path in source_world.parent.glob('request*.json')]
    requests=[row for row in requests if Path(row['out_dir']).resolve()==predictions.parent]
    if not requests:raise ValueError('No exact frame-bound RGB-D request for the learned candidate')
    response=dict(predictions=str(predictions),metadata=json.loads((predictions.parent/'grasp_metadata.json').read_text()))
    task.cycle_dir=task.out/'recorded_grasp';task.cycle_dir.mkdir(parents=True,exist_ok=True)
    task.active_cycle=0
    report=dict(diagnostic_only=True,whole_eight_verified=False,passed=False,executed=False,
        source_world=str(source_world),source_contact_audit=str(audit_path),candidate_index=candidate_index,
        archived_learned_predictions=str(predictions),fresh_model_inference=False,
        archived_rgbd_must_match_live_depth=True,physical_attachment_used=False,
        runtime_actor_pose_override=False,all_other_original_parcels_retained=True)
    def phase(name):
        report['phase']=name
        write_json(task.out/'recorded_candidate_fixture.json',report)
    try:
        phase('validate_archived_observation')
        target=next(box for box in task.sync_world() if box['index']==world['target']['index'])
        task.pad_refiner.set_target(target)
        if not task.prepare_pick_start():
            raise RuntimeError('Actual initial arm state needed recovery; archived grasp is not adopted')
        if not task.observation_current(response,requests[-1]):
            raise RuntimeError('Archived learned candidate RGB-D is stale in the physical fixture')
        goal=np.asarray(example['joints_rad'])
        rotation=quat_wxyz_to_matrix(example['pregrasp_quaternion_wxyz'])
        position=np.asarray(example['pregrasp_position_m'])+.015*rotation[:,2]
        phase('plan_actual_approach_and_contact')
        approach=task.joint_path(task.q(),goal)
        if not approach.success:raise RuntimeError('Actual checked approach failed: '+str(approach.status))
        contact=task.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,approach.positions[-1],
            position,example['pregrasp_quaternion_wxyz'],minimum_duration_s=.02,
            maximum_joint_speed_rad_s=5.,sample_spacing_m=.001)
        if not contact.success:raise RuntimeError('Actual checked contact failed: '+str(contact.status))
        pose=pose_matrix(*task.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,contact.positions[-1]))
        with np.load(predictions.parent/'observed_instances.npz',allow_pickle=False) as obs:
            pix=obs['pixels'];mask=obs['masks'][int(obs['target_mask_index'])]
            points=obs['points_robot_m'][mask[pix[:,1],pix[:,0]]]
        geometry=observed_pad_contact((points-pose[:3,3])@pose[:3,:3],task.jaw_angles,
            task.jaw_gaps,task.pad_z_centers,task.pad_half_extents,task.args.max_grasp_width)
        if geometry is None:raise RuntimeError('Recorded candidate no longer has observed pad support')
        width=geometry.get('contact_aperture_m',geometry['observed_width_m'])
        closing,checks=task.closing_sweep_clear(contact.positions[-1],target['name'])
        report['closing_sweep']=dict(passed=closing,checks=checks)
        if not closing:raise RuntimeError('Actual closing sweep failed')
        phase('actual_loaded_preflight')
        passed,status=task.preflight_loaded_transfer(contact.positions[-1],target,width)
        report['loaded_preflight']=dict(passed=passed,status=status)
        if not passed:raise RuntimeError('Actual complete loaded preflight failed: '+str(status))
        choice=dict(candidate=candidate_index,pose=pose,target=target,width=width,
            pregrasp=approach,contact=contact,perception_predictions=str(predictions),
            predicted_pad_contact=geometry,loaded_transfer_preflight=str(task.cycle_dir/'loaded_transfer_preflight.json'),
            candidate_source=dict(kind='archived_learned_candidate_diagnostic',audit=str(audit_path),
                index=candidate_index,world=str(source_world)))
        write_json(task.cycle_dir/'selected_grasp.json',{key:value for key,value in choice.items()
            if key not in ('pregrasp','contact')})
        phase('physical_pick')
        report['executed']=True
        result=task.pick(choice);report['physical_pick']=result
        phase('physical_conveyor_acceptance')
        while task.conveyor.tasks:task.step(1)
        report['conveyor_records']=task.conveyor.records
        report['conveyor_failures']=task.conveyor.failures
        report['passed']=bool(result.get('success') and result['status']=='released_on_conveyor'
            and not task.conveyor.failures and len(task.conveyor.records)==1)
        if not report['passed']:raise RuntimeError('Recorded candidate did not prove physical delivery')
        return report
    except BaseException as error:
        report.update(passed=False,error=str(error),error_type=type(error).__name__)
        raise
    finally:
        report['refiner_stats']=dict(task.pad_refiner.stats)
        write_json(task.out/'recorded_candidate_fixture.json',report)
