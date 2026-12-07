"""Measured top-face and opposed-edge eligibility; never modifies learned poses."""
import numpy as np


def seeded_plane(points,threshold_m=.003,hypotheses=256,seed=0):
    """RANSAC with a fixed hypothesis set, then a least-squares fixed point.

    A curved or dented top has many near-equal planes; Open3D's multithreaded
    RANSAC picks a different one per call, so identical clouds gave different
    top rectangles (and admitted candidates) from run to run.
    """
    samples=points[np.random.default_rng(seed).integers(0,len(points),(hypotheses,3))]
    normals=np.cross(samples[:,1]-samples[:,0],samples[:,2]-samples[:,0])
    norms=np.linalg.norm(normals,axis=1);usable=norms>1e-12
    if not usable.any():return None
    normals=normals[usable]/norms[usable,None];levels=np.einsum('ij,ij->i',normals,samples[usable,0])
    counts=(abs(points@normals.T-levels)<=threshold_m).sum(axis=0)
    best=int(np.argmax(counts));normal,level=normals[best],float(levels[best])
    for _ in range(8):
        face=points@normal;face=points[abs(face-level)<=threshold_m]
        if len(face)<12:break
        fitted=np.linalg.svd(face-face.mean(0),full_matrices=False)[2][-1]
        fitted*=1 if fitted@normal>=0. else -1
        updated=float(np.median(face@fitted))
        converged=np.allclose(fitted,normal,atol=1e-9) and abs(updated-level)<=1e-9
        normal,level=fitted,updated
        if converged:break
    return normal,level,np.flatnonzero(abs(points@normal-level)<=threshold_m)


def top_opposed_candidates(poses,points,world_up_robot,max_width_m,depth_m=.195):
    import cv2
    poses=np.asarray(poses,dtype=float);cloud=np.asarray(points,dtype=float)
    up=np.asarray(world_up_robot,dtype=float)
    if (poses.ndim!=3 or poses.shape[1:]!=(4,4) or cloud.ndim!=2 or cloud.shape[1]!=3 or
            up.shape!=(3,) or not np.isfinite(up).all() or np.linalg.norm(up)<1e-9 or
            not np.isfinite(max_width_m) or max_width_m<=0.):
        raise ValueError('Finite top-grasp geometry and positive aperture required')
    up=up/np.linalg.norm(up);cloud=cloud[np.isfinite(cloud).all(axis=1)]
    valid=np.isfinite(poses).all(axis=(1,2));reasons=np.full(len(poses),'accepted',dtype=object)
    reasons[~valid]='invalid_pose'
    if len(cloud)<12:
        return np.zeros(len(poses),dtype=bool),dict(available=False,reason='insufficient_top_points'),[
            'insufficient_top_points']*len(poses)
    heights=cloud@up
    upper=cloud[heights>=np.quantile(heights,.50)]
    upper=upper[np.linspace(0,len(upper)-1,min(len(upper),2048),dtype=int)]
    center=upper.mean(0)
    _,_,vectors=np.linalg.svd(upper-center,full_matrices=False)
    normal=vectors[-1];normal*=1 if normal@up>=0. else -1
    fitted=bool(normal@up>=np.cos(np.deg2rad(35.)))
    if not fitted:normal=up.copy()
    level=float(np.quantile(cloud@normal,.9));plane_source='upper_cloud_pca_fallback'
    # Fit the full visible face, not just its highest strip on the slope.
    # Otherwise a tilted large top can be cropped into an artificially narrow
    # rectangle.
    sampled=cloud[np.linspace(0,len(cloud)-1,min(len(cloud),4096),dtype=int)]
    remaining=sampled
    for _ in range(3):
        if len(remaining)<12:break
        plane=seeded_plane(remaining)
        if plane is None:break
        candidate,candidate_level,inliers=plane
        sign=1. if candidate@up>=0. else -1.
        candidate,candidate_level=sign*candidate,sign*candidate_level
        if len(inliers)>=12 and candidate@up>=np.cos(np.deg2rad(35.)):
            normal,level=candidate,candidate_level;fitted=True;plane_source='visible_face_ransac'
            break
        keep=np.ones(len(remaining),dtype=bool);keep[inliers]=False;remaining=remaining[keep]
    surface=cloud[abs(cloud@normal-level)<=.005]
    if len(surface)<12:
        surface=upper;normal=up.copy();level=float(np.quantile(heights,.9));fitted=False
        plane_source='upper_cloud_fallback'
    tangent=np.eye(3)[int(np.argmin(abs(normal)))]
    tangent-=normal*(tangent@normal);tangent/=np.linalg.norm(tangent)
    other=np.cross(normal,tangent);basis=np.column_stack((tangent,other))
    origin=surface.mean(0)
    outline=(surface-origin)@basis
    corners=cv2.boxPoints(cv2.minAreaRect(np.asarray(outline,dtype=np.float32)))
    edges=np.asarray([corners[1]-corners[0],corners[2]-corners[1]],dtype=float)
    lengths=np.linalg.norm(edges,axis=1)
    if np.min(lengths)<.005:
        return np.zeros(len(poses),dtype=bool),dict(available=False,reason='degenerate_top_outline'),[
            'degenerate_top_outline']*len(poses)
    axes=(edges/lengths[:,None])@basis.T
    def require(mask,reason):
        failed=valid&~mask;reasons[failed]=reason;valid[failed]=False
    require((-poses[:,:3,2])@normal>=np.cos(np.deg2rad(40.)),'not_top_approach')
    closing=poses[:,:3,0]
    require(abs(closing@normal)<=np.sin(np.deg2rad(35.)),'closing_axis_not_tangent')
    require(np.max(abs(closing@axes.T),axis=1)>=np.cos(np.deg2rad(35.)),
        'closing_axis_not_opposed_edges')
    contact=poses[:,:3,3]+depth_m*poses[:,:3,2]
    signed=contact@normal-level
    require((signed>=-.06)&(signed<=.04),'contact_outside_top_band')
    # Project measured top surfaces about the unchanged symmetric jaw centre.
    # This tests open-aperture compatibility, not an estimated closed state.
    for i in np.flatnonzero(valid):
        span=np.quantile((surface-contact[i])@closing[i],[.01,.99])
        aperture=float(2*np.max(abs(span)))
        if not (span[0]<=.005 and span[1]>=-.005):
            valid[i]=False;reasons[i]='centre_not_between_top_edges'
        elif aperture>max_width_m+1e-6:
            valid[i]=False;reasons[i]='top_span_exceeds_open_aperture'
    report=dict(available=True,normal_robot=normal.tolist(),plane_level_m=level,
        up_facing_plane_fit=fitted,top_points=len(surface),top_rectangle_sides_m=lengths.tolist(),
        plane_source=plane_source,
        max_approach_angle_deg=40.,max_edge_alignment_error_deg=35.,max_open_aperture_m=max_width_m,
        max_closing_tangent_angle_deg=35.,contact_height_band_m=[-.06,.04],centre_edge_tolerance_m=.005,
        source='Observed RGB-D instance only; no simulator object dimensions',
        poses_modified=False,closed_state_or_grip_verified=False)
    return valid,report,reasons.tolist()
