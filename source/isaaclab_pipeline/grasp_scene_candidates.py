"""Associate a whole observed GraspGen batch with collision identities only."""
import numpy as np
from .geometry import quat_wxyz_to_matrix


def observed_collision_identity(points,boxes,tolerance_m=.002):
    """Associate measured surfaces to collision bodies, never generate poses."""
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Finite observed points required for collision identity')
    center=np.median(points,axis=0);ranked=[]
    for index,box in enumerate(boxes):
        rotation=quat_wxyz_to_matrix(box.get('quaternion_wxyz',[1.,0.,0.,0.]))
        local=(points-np.asarray(box['center']))@rotation
        outside=np.linalg.norm(np.maximum(abs(local)-np.asarray(box['dimensions'])/2,0.),axis=1)
        coverage=float(np.mean(outside<=tolerance_m))
        ranked.append(((-coverage,float(np.median(outside)),
            float(np.linalg.norm(np.asarray(box['center'])-center)),index),box))
    return min(ranked,key=lambda item:item[0])[1] if ranked else None


def observed_pixel_selection(observation,mask_indices=None):
    if mask_indices is None:
        mask_indices=(observation['predicted_mask_indices'] if 'predicted_mask_indices' in observation else
            [int(observation['target_mask_index'])])
    ids=np.asarray(mask_indices,dtype=np.int64)
    masks=np.asarray(observation['masks']);pixels=np.asarray(observation['pixels'])
    if ids.ndim!=1 or not len(ids) or np.any(ids<0) or np.any(ids>=len(masks)):
        raise ValueError('Invalid observed instance mask binding')
    union=masks[ids].astype(bool).any(axis=0)
    return union[pixels[:,1],pixels[:,0]]


def observed_candidate_contexts(candidate_masks,observation,boxes,excluded=()):
    masks=np.asarray(observation['masks']);pixels=np.asarray(observation['pixels'])
    points=np.asarray(observation['points_robot_m']);camera=np.asarray(observation['points_camera_m'])
    excluded=set(excluded)
    contexts={};mask_targets={}
    if not boxes or all(box['index'] in excluded for box in boxes):return contexts,mask_targets
    for mask_index in np.unique(candidate_masks):
        mask_index=int(mask_index)
        if not 0<=mask_index<len(masks):raise ValueError('Candidate SAM mask index is outside this frame')
        chosen=masks[mask_index,pixels[:,1],pixels[:,0]].astype(bool)
        if not chosen.any():continue
        center=np.median(points[chosen],axis=0)
        # Excluding a body must not make its visible surface belong to a
        # neighboring body. Resolve identity before applying task eligibility.
        target=observed_collision_identity(points[chosen],boxes)
        if target['index'] in excluded:continue
        if np.linalg.norm(np.asarray(target['center'])-center)>.5*np.linalg.norm(target['dimensions'])+.03:
            continue
        name=target['name'];mask_targets[mask_index]=name
        context=contexts.setdefault(name,dict(target=target,mask_indices=[],selected=np.zeros(len(points),dtype=bool)))
        context['mask_indices'].append(mask_index);context['selected']|=chosen
    for name,context in contexts.items():
        chosen=context.pop('selected');cloud=points[chosen].copy()
        low=np.quantile(cloud,.01,axis=0);high=np.quantile(cloud,.99,axis=0)
        context.update(points=cloud,pixels=pixels[chosen].copy(),reference_depth_m=camera[chosen,2].copy(),
            visible=dict(name=name,center=((low+high)/2).tolist(),dimensions=np.maximum(high-low,.025).tolist(),
                quaternion_wxyz=[1.,0.,0.,0.],source='sam3_rgbd',height_q95_m=float(np.quantile(cloud[:,2],.95))))
    return contexts,mask_targets
