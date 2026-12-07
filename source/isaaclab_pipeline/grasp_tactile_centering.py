"""One bounded observed-span correction, gated by real gripper contact feedback."""
import numpy as np
from .grasp_asset import PAD_CONTACT_RADIUS_M
from .grasp_limits import MAX_GRASP_WIDTH_M,validate_grasp_width


def recenter_seated_contact(pose,points,lookup,camera_axis,max_grasp_width_m):
    """Recenter a seated retry from fresh visible span, then solve fixed jaws."""
    from .grasp_candidates import observed_pad_contact
    maximum=validate_grasp_width(max_grasp_width_m)
    pose=np.asarray(pose,dtype=float);points=np.asarray(points,dtype=float)
    camera_axis=np.asarray(camera_axis,dtype=float)
    if (pose.shape!=(4,4) or points.ndim!=2 or points.shape[1]!=3 or
            camera_axis.shape!=(3,) or not all(np.isfinite(v).all() for v in (pose,points,camera_axis)) or
            not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1.e-6) or
            not np.isclose(np.linalg.det(pose[:3,:3]),1.,atol=1.e-6) or
            not np.isclose(np.linalg.norm(camera_axis),1.,atol=1.e-6)):
        raise ValueError('Seating recentering requires finite observed points and proper frames')
    def reject(reason):return dict(available=False,reason=reason)
    if abs(float(pose[:3,0]@camera_axis))>=.25:
        return reject('Closing axis does not expose a reliable two-sided image-plane span')
    local=(points-pose[:3,3])@pose[:3,:3]
    span_geometry=observed_pad_contact(local,*lookup,maximum,aperture_model='span')
    if span_geometry is None:return reject('No approved observed span at the seated depth')
    span=np.asarray(span_geometry['closing_span_m'])
    if not span[0]<-PAD_CONTACT_RADIUS_M or not span[1]>PAD_CONTACT_RADIUS_M:
        return reject('Insufficient observed support on both sides of the seated centre')
    offset=float(np.clip(np.mean(span),-PAD_CONTACT_RADIUS_M,PAD_CONTACT_RADIUS_M))
    if abs(offset)<1.e-6:return reject('No useful seated-centre correction')
    corrected=pose.copy();corrected[:3,3]+=offset*pose[:3,0]
    geometry=observed_pad_contact((points-corrected[:3,3])@corrected[:3,:3],*lookup,maximum)
    if geometry is None:return reject('Actual fixed-centre jaws still fail after bounded recentering')
    return dict(available=True,pose=corrected,geometry=geometry,
        closing_axis_translation_m=offset,maximum_translation_m=PAD_CONTACT_RADIUS_M,
        source_observed_span_m=span,final_aperture_model='fixed-center',
        scope='Fresh RGB-D only; complete collision, loaded preflight and physical contact checks still required')


def contact_centering_proposal(choice,closure,control,robot_rotation_world,
        mode='span-center',pad_half_extents=None,max_grasp_width_m=MAX_GRASP_WIDTH_M):
    maximum_width=validate_grasp_width(max_grasp_width_m)
    if mode not in ('span-center','pad-seat'):
        raise ValueError('Unknown tactile refinement mode')
    def reject(reason):
        return dict(available=False,reason=reason)
    if control.get('accepted') is not False:
        return reject('Only rejected preload can request centering')
    samples=control.get('trace',[])[-3:]
    if len(samples)!=3:
        return reject('Missing stable contact feedback')
    forces=np.asarray([sample['forces_w'] for sample in samples],dtype=float)
    if forces.shape!=(3,2,3) or not np.isfinite(forces).all():
        return reject('Invalid selected-parcel force vectors')
    contacts=np.linalg.norm(forces,axis=2)>.1
    sides=[side for side in (0,1) if np.all(contacts[:,side]) and not np.any(contacts[:,1-side])]
    bilateral=bool(np.all(contacts))
    if len(sides)!=1 and not (mode=='pad-seat' and bilateral):
        return reject('Feedback is not stable unilateral contact')
    if bilateral:
        sides=[0,1]
    span=np.asarray(choice['predicted_pad_contact']['closing_span_m'],dtype=float)
    pose=np.asarray(choice['pose'],dtype=float)
    pads=np.asarray(closure['physical_pad_centers_world_m'],dtype=float)
    rotation=np.asarray(robot_rotation_world,dtype=float)
    if (span.shape!=(2,) or pose.shape!=(4,4) or pads.shape!=(2,3) or rotation.shape!=(3,3) or
            not all(np.isfinite(value).all() for value in (span,pose,pads,rotation))):
        return reject('Missing finite observed geometry or gripper frames')
    if not span[0]<0.<span[1] or span[1]-span[0]>maximum_width:
        return reject('No approved two-sided observed contact span')
    if (not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6) or
            not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-6) or
            np.linalg.det(rotation)<0. or np.linalg.det(pose[:3,:3])<0.):
        return reject('Invalid frame rotation')
    offset=float(np.mean(span));extra={}
    if mode=='span-center':
        # Stay within one real pad contact radius; jaw opening/angle unchanged.
        shift=float(np.clip(offset,-PAD_CONTACT_RADIUS_M,PAD_CONTACT_RADIUS_M))
        direction=pads[sides[0]]-pads.mean(0)
        length=float(np.linalg.norm(direction))
        delta=shift*pose[:3,0]
        if length<1e-6 or np.dot(rotation@delta,direction/length)<=.95*abs(shift):
            return reject('Observed correction does not move toward the contacting jaw')
    else:
        half=np.asarray(pad_half_extents,dtype=float)
        if half.shape!=(3,) or not np.isfinite(half).all() or np.min(half)<=.002:
            raise ValueError('Seating requires actual positive pad geometry')
        try:
            points=np.asarray([[sample['contact_positions_world_m'][side] for side in sides]
                for sample in samples],dtype=float)
        except (KeyError,TypeError,IndexError,ValueError):
            return reject('Missing measured contact positions for seating')
        if points.shape!=(3,len(sides),3) or not np.isfinite(points).all():
            return reject('Invalid measured contact positions for seating')
        offsets=(points.mean(0)-pads[sides])@rotation@pose[:3,:3]
        # Seat the patch along the pad face, never across the closing axis.
        local_delta=offsets.mean(0)
        local_delta[0]=0.
        bounds=np.maximum(half-.002,0.)
        local_delta=np.clip(local_delta,-bounds,bounds)
        if bilateral:
            residual=offsets[:,1:]-local_delta[1:]
            if (np.any(abs(residual)>bounds[1:]) or
                    np.any(np.linalg.norm(residual,axis=1)>=np.linalg.norm(offsets[:,1:],axis=1))):
                return reject('No shared pad-face translation improves both measured contacts')
        delta=pose[:3,:3]@local_delta
        extra=dict(contact_position_world_m=points.mean(0)[0] if not bilateral else points.mean(0),
            pad_center_world_m=pads[sides[0]] if not bilateral else pads[sides],
            observed_contact_sides=sides,contact_geometry='bilateral_rejected_preload' if bilateral else 'unilateral',
            local_pad_translation_m=local_delta,pad_translation_bounds_m=bounds)
    distance=float(np.linalg.norm(delta))
    if distance<=.005:
        return reject('Observed offset remains in the existing failed-pose neighborhood')
    corrected=pose.copy();corrected[:3,3]+=delta
    return dict(available=True,reason='Observed geometry and rejected contact support bounded refinement',
        refinement_mode=mode,
        pose=corrected,source_executed_pose=pose,source_learned_pose=choice['learned_pose'],
        score=float(choice['score']),source_candidate=int(choice['candidate']),
        source_predictions=choice['perception_predictions'],
        translation_robot_m=delta,translation_m=distance,observed_center_offset_m=offset,
        contact_side=None if bilateral else sides[0],normal_force_samples_w=forces,
        source='Observed point-cloud span and measured gripper contact; no object truth pose',
        fresh_observation_and_all_planning_checks_required=True,**extra)
