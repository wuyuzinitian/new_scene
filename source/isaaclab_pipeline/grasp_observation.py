"""Depth-only freshness check for an asynchronously processed RGB-D frame."""
import numpy as np


def rank_distinct_instances(masks,scores,heights,iou_threshold=.65):
    """Deduplicate prompt detections by confidence, then rank parcels by height."""
    masks=np.asarray(masks,dtype=bool)
    scores=np.asarray(scores,dtype=float)
    heights=np.asarray(heights,dtype=float)
    if (masks.ndim!=3 or scores.shape!=(len(masks),) or
            heights.shape!=scores.shape or not np.isfinite(scores).all() or
            not np.isfinite(heights).all() or not 0.<iou_threshold<1.):
        raise ValueError('Invalid instance masks, confidence or heights')
    distinct=[]
    for item in np.argsort(-scores,kind='stable'):
        current=masks[item]
        if any(np.count_nonzero(current&masks[old])/
               max(1,np.count_nonzero(current|masks[old]))>iou_threshold
               for old in distinct):
            continue
        distinct.append(int(item))
    return sorted(distinct,key=lambda i:-heights[i])


def instance_geometry_support(mask,pixels,minimum_points=80):
    """A mask dominated by excluded robot/background is not a parcel instance."""
    mask=np.asarray(mask,dtype=bool);pixels=np.asarray(pixels)
    count=int(np.count_nonzero(mask[pixels[:,1],pixels[:,0]]))
    total=int(np.count_nonzero(mask))
    fraction=count/max(1,total)
    return dict(passed=bool(count>=minimum_points and 2*count>=total),
        foreground_points=count,mask_pixels=total,foreground_fraction=fraction,
        criterion='At least half of the observed mask has valid nonrobot workspace depth')


def frame_depth_consistency(reference,current,pixels,max_change_m=.005,maximum_samples=4096):
    reference=np.asarray(reference);current=np.asarray(current);pixels=np.asarray(pixels)
    if reference.ndim!=2 or current.shape!=reference.shape or pixels.ndim!=2 or pixels.shape[1]!=2:
        raise ValueError('Depth frames and selected pixel coordinates do not match')
    if len(pixels)>maximum_samples:
        pixels=pixels[np.linspace(0,len(pixels)-1,maximum_samples,dtype=int)]
    if len(pixels)==0:
        return dict(passed=False,reason='empty_target_pixels',samples=0,source='depth_only_no_gt')
    xy=pixels.astype(np.int64)
    if (xy<0).any() or (xy[:,0]>=reference.shape[1]).any() or (xy[:,1]>=reference.shape[0]).any():
        raise ValueError('Target pixels outside depth image')
    old=reference[xy[:,1],xy[:,0]];new=current[xy[:,1],xy[:,0]]
    valid=np.isfinite(old)&np.isfinite(new)&(old>0)&(new>0)
    fraction=float(valid.mean())
    change=float(np.quantile(abs(old[valid]-new[valid]),.95)) if valid.any() else None
    passed=bool(fraction>=.9 and change is not None and change<=max_change_m)
    return dict(passed=passed,samples=len(xy),valid_fraction=fraction,depth_change_p95_m=change,
        threshold_m=max_change_m,source='depth_only_no_gt')
