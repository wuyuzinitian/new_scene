"""Physical-contact acceptance, not a source of learned grasp candidates."""
import numpy as np


def moving_friction_coefficient(materials,*,pair_combination=False):
    """A moving grasp must not rely on the larger static-friction coefficient."""
    values=np.asarray([[float(row['static_friction']),float(row['dynamic_friction'])]
        for row in materials],dtype=float)
    if values.ndim!=2 or values.shape[1]!=2 or not len(values) or not np.isfinite(values).all() or np.min(values)<=0.:
        raise ValueError('Moving contact needs finite positive static and dynamic material coefficients')
    if pair_combination:
        if len(values)<2 or any(row.get('friction_combine_mode')!='max' for row in materials):
            raise ValueError('Pair friction requires actual max-combine material evidence')
        return float(np.maximum(values[0],values[1:]).min())
    return float(values.min())


def pad_contact_location_diagnostic(contact_points,frames,half_extents):
    """Locate averaged sensor contacts; an in-box mean does not prove pad-only contact."""
    points=np.asarray(contact_points,dtype=float)
    frames=np.asarray(frames,dtype=float);half=np.asarray(half_extents,dtype=float)
    if (points.shape!=(2,3) or frames.shape!=(2,4,4) or half.shape!=(2,3) or
            not np.isfinite(frames).all() or not np.isfinite(half).all() or np.min(half)<=0.):
        raise ValueError('Expected two measured pad frames, positive boxes and contact positions')
    if (not np.allclose(frames[:,3,:],[0.,0.,0.,1.]) or
            not np.allclose(frames[:,:3,:3].transpose(0,2,1)@frames[:,:3,:3],np.eye(3),atol=1e-6) or
            not np.allclose(np.linalg.det(frames[:,:3,:3]),1.,atol=1e-6)):
        raise ValueError('Measured pad frames must be rigid transforms')
    rows=[]
    for point,frame,bounds in zip(points,frames,half):
        if not np.isfinite(point).all():
            rows.append(dict(available=False));continue
        local=(point-frame[:3,3])@frame[:3,:3]
        excess=np.maximum(abs(local)-bounds,0.)
        rows.append(dict(available=True,contact_mean_pad_local_m=local.tolist(),
            half_extents_m=bounds.tolist(),outside_box_distance_m=float(np.linalg.norm(excess)),
            boundary_margin_m=(bounds-abs(local)).tolist()))
    return dict(used_for_acceptance=False,per_jaw=rows,
        pad_collision_frames_world=frames.tolist(),
        scope='Whole inner-finger averaged contacts, not per-collider pad contact proof')


def friction_contact_diagnostic(normal_forces,friction_forces,contact_points,coefficient):
    """Two-point Coulomb check only; never a substitute for physical lift proof."""
    if not np.isfinite(coefficient) or coefficient<=0.:
        raise ValueError('Diagnostic friction coefficient must be positive')
    normal=np.asarray(normal_forces,dtype=float);friction=np.asarray(friction_forces,dtype=float)
    points=np.asarray(contact_points,dtype=float)
    result=dict(used_for_acceptance=False,full_6d_wrench_closure_proven=False,
        coefficient_assumption=float(coefficient),point_friction_antipodal_possible=False)
    if any(value.shape!=(2,3) for value in (normal,friction,points)):
        raise ValueError('Expected two contact vectors and positions')
    if not all(np.isfinite(value).all() for value in (normal,friction,points)):
        return {**result,'available':False,'reason':'missing_or_nonfinite_contact_sample'}
    norms=np.linalg.norm(normal,axis=1);axis=points[0]-points[1];distance=float(np.linalg.norm(axis))
    if min(norms)<=.1 or distance<=1e-5:
        return {**result,'available':False,'reason':'no_distinct_bilateral_contact'}
    axis/=distance
    cosine=np.asarray([np.dot(normal[0],axis),-np.dot(normal[1],axis)])/norms
    required=[float(np.sqrt(max(0.,1.-c*c))/c) if c>0. else None for c in cosine]
    threshold=1./np.sqrt(1.+coefficient**2)
    total=normal+friction;mid=points.mean(0)
    return {**result,'available':True,
        'point_friction_antipodal_possible':bool(np.all(cosine>=threshold)),
        'required_mu_per_contact':required,'contact_line_normal_cosine':cosine.tolist(),
        'normal_opposition_cosine':float(-np.dot(normal[0],normal[1])/np.prod(norms)),
        'normal_force_norm_n':norms.tolist(),'friction_force_norm_n':np.linalg.norm(friction,axis=1).tolist(),
        'total_contact_force_w_n':total.tolist(),'sum_contact_force_w_n':total.sum(0).tolist(),
        'contact_pair_moment_about_midpoint_nm':np.cross(points-mid,total).sum(0).tolist(),
        'scope':'Average contact positions and configured Coulomb coefficient; no torsional-patch or external-load proof'}


def bilateral_target_contact_report(force_history,*,minimum_force_n=.1):
    """Jaw analogue of suction SurfaceGripper closed-state: both pads touch the target."""
    if not np.isfinite(minimum_force_n) or minimum_force_n<=0.:
        raise ValueError('Bilateral contact needs a positive force threshold')
    history=np.asarray(force_history,dtype=np.float64)
    if history.ndim!=3 or history.shape[-2:]!=(2,3) or not len(history):
        return dict(passed=False,target_force_norm_n=[0.,0.],minimum_force_norm_n=0.,
            required_force_norm_n=float(minimum_force_n),
            criterion='Both jaws report selected-parcel contact force')
    forces=history[-5:].mean(axis=0)
    norms=np.linalg.norm(forces,axis=1)
    if norms.shape!=(2,) or not np.isfinite(norms).all():
        return dict(passed=False,target_force_norm_n=norms.tolist(),
            minimum_force_norm_n=float('nan'),required_force_norm_n=float(minimum_force_n),
            criterion='Both jaws report selected-parcel contact force')
    return dict(passed=bool(np.min(norms)>=minimum_force_n),
        target_force_norm_n=norms.tolist(),minimum_force_norm_n=float(np.min(norms)),
        required_force_norm_n=float(minimum_force_n),
        criterion='Both jaws report selected-parcel contact force')


def opposing_contact_report(force_history,pad_centers):
    forces=np.asarray(force_history,dtype=np.float64)[-5:].mean(axis=0)
    norms=np.linalg.norm(forces,axis=1)
    centers=np.asarray(pad_centers,dtype=np.float64)
    axis=centers[0]-centers[1]
    axis/=max(float(np.linalg.norm(axis)),1e-12)
    compression=np.asarray([np.dot(forces[0],axis),-np.dot(forces[1],axis)])
    opposition=float(-np.dot(forces[0],forces[1])/max(float(np.prod(norms)),1e-12))
    return dict(passed=bool(np.min(compression)>.1 and opposition>.5),
        target_force_norm_n=norms.tolist(),outward_compression_n=compression.tolist(),
        opposing_normal_cosine=opposition,
        criterion='Both selected-parcel contacts compress between jaws; opposed normals within60 degrees')


def preload_contact_report(force_history,pad_centers,policy='opposed-normal',friction_diagnostic=None):
    normal=opposing_contact_report(force_history,pad_centers)
    if policy=='opposed-normal':
        return {**normal,'contact_policy':policy}
    if policy!='friction-cone':
        raise ValueError(f'Unknown contact policy: {policy}')
    diagnostic=friction_diagnostic or {}
    return {**normal,'passed':bool(diagnostic.get('available') and diagnostic.get('point_friction_antipodal_possible')),
        'normal_only_passed':normal['passed'],'contact_policy':policy,'friction_geometry':diagnostic,
        'used_for_preload_eligibility':True,
        'criterion':'Selected-parcel contact line inside configured friction cones; actual lift/hold still required'}
