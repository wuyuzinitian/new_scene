"""Opt-in GraspNet scene backend, retaining Piper's RGB-D/SAM and JSONL transport."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from .grasp_perception import GraspPerception
from .graspnet_model import GraspNetModel
from .grasp_comparison_frames import to_robotiq_frame,restore_graspnet_scale,robotiq_open_pad_tip_depth
from .grasp_frame_cache import LastObservationCache
from .grasp_sam_client import SamClient
from .perception_fast_geometry import CachedProjector


def associate_contacts(contacts,frame,maximum_distance_m=.002):
    """Associate original decoder seed points to measured SAM pixels, not GT boxes."""
    contacts=np.asarray(contacts,dtype=float)
    masks=np.full(len(contacts),-1,dtype=np.int64);ranks=masks.copy()
    if not len(contacts) or not len(frame['points_camera']):return masks,ranks
    distances,nearest=cKDTree(frame['points_camera']).query(contacts)
    pixels=frame['pixels'][nearest];valid=distances<=maximum_distance_m
    for rank,index in enumerate(frame['unique']):
        mask=int(frame['indices'][index])
        selected=valid&(masks<0)&frame['masks'][mask,pixels[:,1],pixels[:,0]]
        masks[selected]=mask;ranks[selected]=rank
    return masks,ranks


class GraspNetPerception(GraspPerception):
    def __init__(self):
        torch.set_num_threads(int(os.environ.get('DIFFUSION_SUCTION_CPU_THREADS','4')))
        from threadpoolctl import threadpool_limits
        self.cpu_thread_limit=threadpool_limits(limits=1,user_api='blas')
        self.model=GraspNetModel(os.environ.get('GRASPNET_REPO','/data2/grasp_model_comparison/graspnet-baseline'),
            os.environ.get('GRASPNET_CHECKPOINT','/data2/grasp_model_comparison/checkpoint-rs.tar'))
        self.checkpoints={str(self.model.checkpoint):hashlib.sha256(self.model.checkpoint.read_bytes()).hexdigest()}
        self.scene_scale=float(os.environ.get('GRASPNET_SCENE_SCALE','1.0'))
        if not np.isfinite(self.scene_scale) or not 0.<self.scene_scale<=1.:
            raise ValueError('GRASPNET_SCENE_SCALE must be in (0,1]')
        from .grasp_asset import URDF
        self.tool_tip_depth=robotiq_open_pad_tip_depth(URDF)
        self.native_filter=os.environ.get('GRASPNET_OBSERVED_COLLISION_FILTER','0')=='1'
        self.last_native_collision=None
        self.sam=SamClient();self.projector=CachedProjector();self.observations=LastObservationCache()
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='sam3-graspnet')
        self.last_model_key=None;self.last_prediction=None

    def process(self,request):
        total=time.perf_counter();out=Path(request['out_dir']).resolve();out.mkdir(parents=True,exist_ok=True)
        started=time.perf_counter()
        frame,cache_hit,key=self.observations.prepare(request,self.prepare_observation)
        observation_wall=time.perf_counter()-started
        rank=int(request.get('instance_rank',0));unique=frame['unique']
        if not 0<=rank<len(unique):raise ValueError('Instance rank outside distinct SAM parcels')
        all_instances=bool(request.get('predict_all_instances',False))
        target_mask=frame['indices'][unique[rank]]
        seed=int(request.get('seed',42));model_key=(key,seed,self.scene_scale)
        prediction_hit=self.last_model_key==model_key and self.last_prediction is not None
        started=time.perf_counter()
        model_compute_wall=0.;native_filter_wall=0.
        if not prediction_hit:
            self.last_prediction=None;self.last_model_key=None
            result=self.model.predict(frame['points_camera']*self.scene_scale,np.random.RandomState(seed))
            model_compute_wall=time.perf_counter()-started
            if self.native_filter:
                from .graspnet_observed_filter import observed_collision_mask
                filter_started=time.perf_counter()
                self.last_native_collision=observed_collision_mask(self.model.repo,
                    frame['points_camera']*self.scene_scale,result[0],result[2],result[3])
                native_filter_wall=time.perf_counter()-filter_started
            self.last_prediction=result;self.last_model_key=model_key
        model_native,scores,model_widths,model_depths,sampled_count,model_contacts=self.last_prediction
        native,widths,depths,contacts=restore_graspnet_scale(model_native,model_widths,model_depths,
            model_contacts,self.scene_scale)
        model_wall=0. if prediction_hit else time.perf_counter()-started
        started=time.perf_counter()
        masks,ranks=associate_contacts(contacts,frame)
        adapted=to_robotiq_frame(native,'graspnet-baseline',depths,tcp_depth_m=self.tool_tip_depth)
        eligible=(masks>=0)&np.isfinite(scores)&np.isfinite(adapted).all(axis=(1,2))
        if getattr(self,'native_filter',False):eligible&=~self.last_native_collision
        if not all_instances:eligible&=masks==target_mask
        indices=np.flatnonzero(eligible);indices=indices[np.argsort(-scores[indices],kind='stable')]
        association_wall=time.perf_counter()-started
        extrinsic=request['camera_to_robot'];transform=np.eye(4)
        transform[:3,:3]=Rotation.from_quat(extrinsic['quaternion_xyzw']).as_matrix()
        transform[:3,3]=extrinsic['translation_m']
        # Preserve native reference poses and decoder widths/depths, separately
        # from the fixed tool-frame conversion consumed by the shared planner.
        np.savez(out/'graspnet_model_predictions.npz',poses_native_camera_m=native,scores=scores,
            poses_native_model_m=model_native,model_widths_m=model_widths,model_depths_m=model_depths,
            model_contacts_m=model_contacts,virtual_input_scale=self.scene_scale,
            observed_collision_mask=(self.last_native_collision if getattr(self,'native_filter',False)
                else np.zeros(len(scores),dtype=bool)),
            predicted_widths_m=widths,predicted_depths_m=depths,contacts_camera_m=contacts,
            candidate_mask_indices=masks,candidate_instance_ranks=ranks)
        np.savez(out/'raw_grasp_predictions.npz',poses_camera_m=adapted,scores=scores,
            widths_m=widths,candidate_mask_indices=masks,candidate_instance_ranks=ranks)
        np.savez(out/'grasp_predictions.npz',poses_camera_m=adapted[indices],
            poses_robot_m=(transform[None]@adapted)[indices],scores=scores[indices],
            estimated_observed_width_m=widths[indices],predicted_widths_m=widths[indices],
            predicted_depths_m=depths[indices],target_mask_index=target_mask,
            raw_candidate_indices=indices,candidate_mask_indices=masks[indices],candidate_instance_ranks=ranks[indices])
        np.savez(out/'observed_instances.npz',masks=frame['masks'],sam_scores=frame['sam_scores'],
            pixels=frame['pixels'],points_robot_m=frame['points_robot'],points_camera_m=frame['points_camera'],
            target_mask_index=target_mask,predicted_mask_indices=np.unique(masks[indices]))
        cv2.imwrite(str(out/'target_mask.png'),frame['masks'][target_mask].astype(np.uint8)*255)
        metadata=dict(model='GraspNet/official-baseline-realsense',source='RGB-D + SAM3 only',
            model_input_mode='scene',model_input_points=sampled_count,
            model_scene_source_points=len(frame['points_camera']),model_input_instances=1,
            model_instance_batch_size=1,model_points_unit='m',model_pose_frame='gripper_base',
            model_pose_convention='Native +X approach/+Y closing mapped to 2F140 +Z approach/+X closing',
            fixed_tool_reference_depth_m=self.tool_tip_depth,tool_contact_equivalence_verified=False,
            tool_reference_source='Actual URDF open pad collision front plane, not legacy suction/contact TCP',
            native_width_limit_m=.1,width_is_model_prediction=True,width_is_observed_geometry_estimate=False,
            virtual_input_scale=self.scene_scale,physical_parcel_scale_unchanged=True,
            scaled_native_width_limit_m=.1/self.scene_scale,
            width_estimate_filter_enabled=False,pose_nms_enabled=False,
            observed_collision_filter_enabled=getattr(self,'native_filter',False),
            observed_collision_rejections=int(self.last_native_collision.sum()) if getattr(self,'native_filter',False) else 0,
            all_instances_predicted=all_instances,selected_instance_rank=rank,selected_sam_instance=target_mask,
            distinct_instance_count=len(unique),distinct_sam_indices=[frame['indices'][i] for i in unique],
            instance_height_quantile95_robot_m=frame['heights'],instance_geometry_support=frame['instance_support'],
            retained_candidates=len(indices),original_predictions_preserved=True,
            native_predictions_file=str(out/'graspnet_model_predictions.npz'),
            sam_pid=self.sam.ready.get('pid'),worker_pid=os.getpid(),checkpoints=self.checkpoints,
            observation_cache=dict(enabled=request.get('reuse_frame_observation',True),hit=cache_hit,
                frame_key=key,source_request_id=frame['source_request_id']),
            scene_model_cache_hit=prediction_hit,gt_used=False,h5_used=False,diffusion_suction_used=False,
            timings=dict(observation_prepare_wall_s=observation_wall,
                geometry_cpu_s=0. if cache_hit else frame['geometry_wall'],
                sam_report={} if cache_hit else frame['sam_timings'],
                graspnet_prepare_and_model_wall_s=model_wall,instance_association_wall_s=association_wall,
                graspnet_sampling_forward_decode_wall_s=model_compute_wall,
                observed_collision_filter_wall_s=native_filter_wall,
                end_to_end_wall_s=time.perf_counter()-total))
        (out/'grasp_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        return dict(id=request['id'],ok=True,predictions=str(out/'grasp_predictions.npz'),metadata=metadata)
