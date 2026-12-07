"""Observed-geometry ranking only; learned GraspGen poses/scores are retained."""
import numpy as np
from .grasp_asset import GRASPGEN_DEPTH_M,PAD_CONTACT_RADIUS_M


def insertion_backoffs(mode='backoff'):
    if mode=='original':
        return (0.,)
    if mode=='backoff':
        return (.02,.01,0.,.03,.04,.05)
    if mode=='bidirectional':
        # Negative backoff seats the existing learned pose deeper; orientation
        # is unchanged and the caller must validate the entire insertion sweep.
        return (0.,-.01,-.02,-.03,.01,.02,.03,.04,.05)
    raise ValueError(f'Unknown grasp insertion mode: {mode}')


def visible_body_report(local_points,closing_axis,camera_axis,max_width_m):
    """Rank visible surround grips; never infer the hidden body's dimensions."""
    points=np.asarray(local_points,dtype=float)
    axes=np.asarray([closing_axis,camera_axis],dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all() or
            axes.shape!=(2,3) or not np.isfinite(axes).all() or
            np.min(np.linalg.norm(axes,axis=1))<=0. or not np.isfinite(max_width_m) or max_width_m<=0.):
        raise ValueError('Visible-body ranking requires finite observed points, axes and width')
    span=np.quantile(points[:,0],[.02,.98])
    aperture=float(2.*np.max(abs(span)))
    axes/=np.linalg.norm(axes,axis=1)[:,None]
    alignment=abs(float(np.dot(*axes)))
    return dict(preferred=bool(aperture<=max_width_m and span[0]<0.<span[1] and alignment<.25),
        quantile_span_m=span.tolist(),observed_symmetric_aperture_m=aperture,
        closing_camera_alignment=alignment,
        scope='Visible-surface ranking only; no hidden-body or physical-grasp proof')


def grasp_ranking_key(model_score,stability_score,mode='stability',insertion_backoff_m=0.,visible_body_fit=False,
        pad_patch_score=0.,visible_normal_contradiction=False,bilateral_visible_patch=False,
        bilateral_outward_normal_evidence=False):
    if not np.isfinite([model_score,stability_score,insertion_backoff_m,pad_patch_score]).all():
        raise ValueError('Grasp ranking requires finite scores')
    if mode=='stability':
        return (float(stability_score),)
    if mode=='visible-body':
        return (float(bool(visible_body_fit)),float(stability_score))
    if mode=='contact-patch':
        return (float(not visible_normal_contradiction),float(bool(visible_body_fit)),
            float(pad_patch_score),float(stability_score),float(model_score))
    if mode=='model':
        return (float(model_score),float(stability_score))
    if mode=='learned':
        return (-abs(float(insertion_backoff_m)),float(model_score),float(stability_score))
    if mode=='observed-antipodal':
        return (float(not visible_normal_contradiction),float(bool(bilateral_outward_normal_evidence)),
            float(bool(bilateral_visible_patch)),-abs(float(insertion_backoff_m)),
            float(model_score),float(stability_score))
    raise ValueError(f'Unknown grasp ranking mode: {mode}')


def observed_pad_patch(local_points,geometry,*,camera_axis_local=None):
    """Rank visible edge support within each pad, not inferred hidden contact."""
    points=np.asarray(local_points,dtype=float)
    half=np.asarray(geometry['pad_half_extents_m'],dtype=float)
    span=np.asarray(geometry['closing_span_m'],dtype=float)
    center=float(geometry['pad_center_z_m'])
    aperture=float(geometry.get('contact_aperture_m',2.*np.max(abs(span))))
    if (points.ndim!=2 or points.shape[1]!=3 or half.shape!=(3,) or span.shape!=(2,) or
            not all(np.isfinite(value).all() for value in (points,half,span)) or
            not np.isfinite([center,aperture]).all() or aperture<0. or np.min(half)<=0. or span[1]<span[0]):
        raise ValueError('Pad-patch ranking requires finite points and positive physical pad geometry')
    camera=None
    if camera_axis_local is not None:
        camera=np.asarray(camera_axis_local,dtype=float)
        if camera.shape!=(3,) or not np.isfinite(camera).all() or np.linalg.norm(camera)<=0.:
            raise ValueError('Pad surface ranking needs a finite nonzero camera axis')
        camera=camera/np.linalg.norm(camera)
    visible=points[(abs(points[:,1])<=half[1])&(abs(points[:,2]-center)<=half[2]-.002)]
    reports=[]
    # A partial visible slice can lie entirely beside one jaw. Its extrema
    # are not the physical opposing pad faces of the symmetric mechanism.
    faces=np.asarray([-.5,.5])*aperture
    for side,edge in zip((-1.,1.),faces):
        band=visible[abs(visible[:,0]-edge)<=half[0]]
        if len(band)<3:
            reports.append(dict(available=False,point_count=len(band),score=0.))
            continue
        face=band[:,1:]-[0.,center]
        middle=np.median(face,axis=0)
        margin=np.maximum(half[1:]-abs(middle),0.)
        extent=np.diff(np.quantile(face,[.05,.95],axis=0),axis=0)[0]
        coverage=float(np.prod(np.clip(extent/(2*half[1:]),0.,1.)))
        centrality=float(np.min(margin/half[1:]))
        surface=dict(available=False,visible_normal_contradiction=False)
        if camera is not None and len(band)>=12:
            centered=band-band.mean(0)
            values,vectors=np.linalg.eigh(centered.T@centered/max(1,len(band)-1))
            normal=vectors[:,0]
            if normal@camera>0.:normal=-normal
            residual=float(np.quantile(abs(centered@normal),.9))
            spread=float(np.sqrt(max(0.,values[1])))
            facing=float(-normal@camera);outward=float(side*normal[0])
            confident=residual<=.0015 and spread>=.001 and facing>=.25
            surface=dict(available=True,normal_local=normal.tolist(),plane_residual_p90_m=residual,
                secondary_spread_m=spread,camera_facing_cosine=facing,outward_cosine=outward,
                confident=bool(confident),visible_normal_contradiction=bool(confident and outward<-.25))
        reports.append(dict(available=True,point_count=len(band),median_yz_m=middle.tolist(),
            boundary_margin_yz_m=margin.tolist(),visible_extent_yz_m=extent.tolist(),
            visible_face_coverage=coverage,centrality=centrality,score=centrality*np.sqrt(coverage),
            surface_normal=surface))
    return dict(available=all(row['available'] for row in reports),
        bilateral_outward_normal_evidence=all(
            row.get('surface_normal',{}).get('confident',False) and
            row['surface_normal'].get('outward_cosine',-1.)>=.5 for row in reports),
        score=float(min(row['score'] for row in reports)),per_jaw=reports,
        physical_inner_faces_x_m=faces.tolist(),observed_closing_span_m=span.tolist(),
        visible_normal_contradiction=any(row.get('surface_normal',{}).get(
            'visible_normal_contradiction',False) for row in reports),
        scope='Visible surface heuristic only; no hidden body, friction or physical grasp proof')


def same_failed_contact(pose,previous,translation_m=.005,angular_rad=np.deg2rad(5.)):
    if np.sum((pose[:3,3]-previous[:3,3])**2)>=translation_m**2:
        return False
    relative=previous[:3,:3].T@pose[:3,:3]
    # Parallel jaws have a 180-degree symmetry about their approach axis.
    trace=max(float(np.trace(relative)),float(-relative[0,0]-relative[1,1]+relative[2,2]))
    return bool(trace>=1.+2.*np.cos(angular_rad))


def contact_visibility_report(span,closing_axis,camera_axis):
    """Do not accept a visible in-plane patch lying wholly on one jaw side."""
    span=np.asarray(span);alignment=abs(float(np.dot(closing_axis,camera_axis)))
    in_plane=alignment<.25
    two_sided=bool(span[0]<0.<span[1])
    return dict(passed=bool(not in_plane or two_sided),
        closing_camera_axis_alignment=alignment,two_sided_contact_observed=two_sided,
        hidden_opposite_side_possible=bool(not in_plane))


def gravity_stability_utility(model_score,observed_center_local,world_up_local):
    center=np.asarray(observed_center_local,dtype=np.float64)
    up=np.asarray(world_up_local,dtype=np.float64)
    up/=np.linalg.norm(up)
    offset=center-np.asarray([0.,0.,GRASPGEN_DEPTH_M])
    # For the same perceived instance, mass*g is common across candidates.
    # Its gravity torque ranking is therefore the perpendicular lever arm.
    # A partial surface median is only a proxy, not ground-truth COM or proof.
    lever=float(np.linalg.norm(np.cross(offset,up)))
    cost=float(np.log1p(lever/PAD_CONTACT_RADIUS_M)
        +np.log1p(abs(center[0])/PAD_CONTACT_RADIUS_M)
        +.5*np.log1p(abs(center[1])/PAD_CONTACT_RADIUS_M))
    return float(model_score)-cost,lever


def observed_seating_clearance(local_points,world_up_local,pad_center_z_m,base_rise_m):
    """Height heuristic for a visible centre pivoting below its pinch location."""
    points=np.asarray(local_points,dtype=float);up=np.asarray(world_up_local,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or not len(points) or up.shape!=(3,) or
            not np.isfinite(points).all() or not np.isfinite(up).all() or np.linalg.norm(up)<=0. or
            not np.isfinite([pad_center_z_m,base_rise_m]).all() or base_rise_m<=0.):
        raise ValueError('Finite observed geometry, gravity and positive base lift required')
    up=up/np.linalg.norm(up)
    offset=np.median(points,axis=0)-[0.,0.,pad_center_z_m]
    drop=max(0.,float(np.linalg.norm(offset)+offset@up))
    return dict(planned_lift_rise_m=float(base_rise_m+drop),base_rise_m=float(base_rise_m),
        estimated_pivot_drop_m=drop,observed_center_from_pinch_m=offset.tolist(),
        scope='Partial visible centre proxy, not a measured COM or stable grip certificate')


def observed_opening_enclosure(local_points, maximum_width_m):
    """Visible parcel extent is a lower bound, never a hidden-surface estimate."""
    points=np.asarray(local_points,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or not len(points) or
            not np.isfinite(points).all() or not np.isfinite(maximum_width_m) or maximum_width_m<=0.):
        raise ValueError('Finite observed parcel points and physical opening required')
    low,high=float(points[:,0].min()),float(points[:,0].max())
    return dict(passed=bool(low>=-maximum_width_m/2 and high<=maximum_width_m/2),
        visible_closing_axis_extent_m=[low,high],maximum_opening_m=float(maximum_width_m),
        unseen_extent_bounded=False,
        scope='Full visible parcel between parallel jaws at unchanged raw pose; no corner-pinch or object-push assumption')


def observed_sweep_support(local_points, jaw_gaps, pad_z_centers, pad_half_extents):
    """Positive observed support in the real closing envelope, not width/force closure."""
    points = np.asarray(local_points, dtype=float)
    half = np.asarray(pad_half_extents, dtype=float)
    gaps = np.asarray(jaw_gaps, dtype=float)
    centers = np.asarray(pad_z_centers, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or half.shape != (3,)
            or not len(gaps) or not len(centers) or not all(np.isfinite(x).all()
            for x in (points, half, gaps, centers)) or np.any(half <= 0.)):
        raise ValueError('Finite observed cloud and calibrated pad sweep required')
    inside = ((abs(points[:, 0]) <= max(gaps)/2 + half[0]) &
              (abs(points[:, 1]) <= half[1]) &
              (points[:, 2] >= min(centers)-half[2]) &
              (points[:, 2] <= max(centers)+half[2]))
    count = int(inside.sum())
    return dict(supported=count > 0, observed_points=count,
        reason='observed_closing_envelope_support' if count else 'no_observed_closing_envelope_support',
        hidden_contact_verified=False, bilateral_contact_verified=False,
        scope='Observed geometry eligibility only; no width, force, hidden surface or stable-grip proof')


def observed_pad_contact(local_points,jaw_angles,jaw_gaps,pad_z_centers,pad_half_extents,max_width_m,
        *,aperture_model='fixed-center'):
    """Check contact depth at the aperture implied by the CURRENT proposal."""
    if aperture_model not in ('fixed-center','span'):
        raise ValueError('Unknown contact-aperture model')
    points=np.asarray(local_points)
    half=np.asarray(pad_half_extents)
    angles=np.asarray(jaw_angles);gaps=np.asarray(jaw_gaps);centers=np.asarray(pad_z_centers)
    # First bound the possible contact sweep using real pad geometry, rather
    # than a fixed model ROI that can extend beyond the fingers at wide grips.
    broad=(abs(points[:,1])<=half[1])&(points[:,2]>=min(pad_z_centers)-half[2])&(
        points[:,2]<=max(pad_z_centers)+half[2])
    if np.count_nonzero(broad)<12:
        return None
    # Every later slice is a subset of this fixed envelope. Crop once rather
    # than rescan the whole instance at each aperture root-finding iteration.
    points=points[broad]
    span=np.quantile(points[:,0],[.02,.98]);width=float(span[1]-span[0])
    if not 0<=width<=max_width_m:
        return None
    def aperture(span):
        # Jaws close symmetrically about the proposed pose, not about the
        # median of a partial visible patch. Span alone assumes recentering.
        return float(2.*np.max(abs(span)) if aperture_model=='fixed-center' else np.ptp(span))
    estimate=float(np.interp(aperture(span),gaps[::-1],angles[::-1]))
    evaluations=0
    def evaluate(angle):
        nonlocal evaluations
        evaluations+=1
        center_z=float(np.interp(angle,angles,centers))
        contact=abs(points[:,2]-center_z)<=half[2]-.002
        count=int(np.count_nonzero(contact))
        if count<12:return None
        span=np.quantile(points[contact,0],[.02,.98])
        contact_width=float(span[1]-span[0])
        contact_aperture=aperture(span)
        gap=float(np.interp(angle,angles,gaps))
        return dict(observed_width_m=contact_width,expected_contact_angle_rad=float(angle),
            contact_aperture_m=contact_aperture,aperture_model=aperture_model,
            width_source='observed_partial_surface_quantiles',closed_width_verified=False,
            two_sided_observed_span=bool(span[0]<0.<span[1]),unseen_extent_bounded=False,
            requires_contact_feedback=True,
            observed_center_offset_m=float(np.mean(span)),
            pad_center_z_m=center_z,pad_half_extents_m=half.tolist(),
            closing_span_m=span.tolist(),contact_points=count,pad_tip_overlap_m=.002,
            aperture_depth_residual_m=float(contact_aperture-gap),broad_width_m=width)
    def finish(result):
        if result is None or not 0.<=result['observed_width_m']<=max_width_m:return None
        if not 0.<=result['contact_aperture_m']<=max_width_m:return None
        if abs(result['aperture_depth_residual_m'])>.001:return None
        result['aperture_depth_evaluations']=evaluations
        return result
    initial=evaluate(estimate)
    if initial is not None and abs(initial['aperture_depth_residual_m'])<=.001:
        return finish(initial)
    # Pad depth changes with opening. Solve against the visible slice at that
    # opening, not against the larger union of all possible pad depths.
    nodes=sorted(set([float(angles[0]),estimate,float(angles[-1])]))
    samples=[(angle,evaluate(angle)) for angle in nodes]
    def brackets(samples):
        valid=[(angle,row) for angle,row in samples if row is not None]
        return [(left,right) for left,right in zip(valid,valid[1:])
            if left[1]['aperture_depth_residual_m']*right[1]['aperture_depth_residual_m']<=0.]
    intervals=brackets(samples)
    if not intervals:
        samples=[(float(angle),evaluate(float(angle))) for angle in np.linspace(angles[0],angles[-1],9)]
        intervals=brackets(samples)
    for left,right in sorted(intervals,key=lambda pair:abs((pair[0][0]+pair[1][0])/2-estimate)):
        for endpoint in (left,right):
            result=finish(endpoint[1])
            if result is not None:return result
        for _ in range(16):
            middle=(left[0]+right[0])/2;row=evaluate(middle)
            if row is None:break
            result=finish(row)
            if result is not None:return result
            if left[1]['aperture_depth_residual_m']*row['aperture_depth_residual_m']<=0.:
                right=(middle,row)
            else:
                left=(middle,row)
    return None
