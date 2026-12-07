"""Observed edge-access requests and bounded collision-state support screens."""
import numpy as np
from scipy.spatial import ConvexHull

from .geometry import quat_wxyz_to_matrix,matrix_to_quat_wxyz


MAX_EDGE_OVERHANG_M=.035
EDGE_STOP_OVERHANG_M=.032
EDGE_GOAL_OVERHANG_M=.025
EDGE_CENTER_MARGIN_M=.030


def observed_upper_plane(points,support_normal):
    """Fit the upper visible surface, not the mixed silhouette side patch."""
    points=np.asarray(points,dtype=float);normal=np.asarray(support_normal,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<32 or normal.shape!=(3,) or
            not np.isfinite(points).all() or not np.isfinite(normal).all() or
            not np.isclose(np.linalg.norm(normal),1.)):
        raise ValueError('Finite observed cloud and unit support normal required')
    height=points@normal
    for quantile in (.5,.65,.8):
        upper=points[height>=np.quantile(height,quantile)]
        if len(upper)<32:continue
        center=upper.mean(0);_,spread,axes=np.linalg.svd(upper-center,full_matrices=False)
        estimate=axes[-1]
        if estimate@normal<0.:estimate=-estimate
        residual=float(np.quantile(abs((upper-center)@estimate),.9))
        if (estimate@normal>=np.cos(np.deg2rad(30.)) and residual<=.002 and
                spread[-2]/np.sqrt(len(upper))>=.005):
            return dict(normal=estimate,center=center,point_count=len(upper),residual_p90_m=residual,
                upper_height_quantile=quantile,source='Upper observed RGB-D points only')
    return None


def edge_workspace_bounds(workspace,support,gravity_up):
    frame=calibrated_edge_frame(support,gravity_up)
    low=np.asarray(workspace['min'],dtype=float);high=np.asarray(workspace['max'],dtype=float)
    if low.shape!=(3,) or high.shape!=(3,) or not np.isfinite([low,high]).all() or np.any(low>=high):
        raise ValueError('Finite workspace required')
    direction=frame['outward']
    return dict(min=(low+np.minimum(direction,0.)*MAX_EDGE_OVERHANG_M).tolist(),
        max=(high+np.maximum(direction,0.)*MAX_EDGE_OVERHANG_M).tolist())


def calibrated_edge_frame(support,gravity_up,robot_origin=(0.,0.,0.)):
    rotation=quat_wxyz_to_matrix(support['quaternion_wxyz'])
    center=np.asarray(support['center'],dtype=float)
    dimensions=np.asarray(support['dimensions'],dtype=float)
    up=np.asarray(gravity_up,dtype=float);origin=np.asarray(robot_origin,dtype=float)
    if (any(value.shape!=(3,) for value in (center,dimensions,up,origin)) or
            not all(np.isfinite(value).all() for value in (center,dimensions,up,origin,rotation))
            or np.any(dimensions<=0.) or np.linalg.norm(up)<1e-9):
        raise ValueError('Finite calibrated support, gravity and robot origin required')
    up=up/np.linalg.norm(up)
    if float(rotation[:,2]@up)<.5:
        raise ValueError('Edge access requires an upward-facing support')
    local_origin=rotation.T@(origin-center)
    if abs(local_origin[1])<1e-6:
        raise ValueError('Robot-side support edge is ambiguous')
    side=float(np.sign(local_origin[1]))
    outward=side*rotation[:,1]
    top=center+rotation[:,2]*dimensions[2]/2
    return dict(center=center,rotation=rotation,dimensions=dimensions,up=up,side=side,
        outward=outward,top=top,edge_projection=float(outward@center+dimensions[1]/2))


def edge_access_request(points,support,workspace,gravity_up,robot_origin=(0.,0.,0.),*,goal_overhang_m=EDGE_GOAL_OVERHANG_M,
        stroke_limit_m=None):
    """The goal uses observed parcel extent and a calibrated edge, never GT pose."""
    points=np.asarray(points,dtype=float)
    low=np.asarray(workspace['min'],dtype=float);high=np.asarray(workspace['max'],dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<32 or low.shape!=(3,)
            or high.shape!=(3,) or not all(np.isfinite(a).all() for a in (points,low,high))
            or np.any(low>=high)):
        raise ValueError('Finite observed cloud and calibrated workspace required')
    if not np.isfinite(goal_overhang_m) or not .01<=goal_overhang_m<=EDGE_GOAL_OVERHANG_M:
        raise ValueError('Observed edge goal must lie between10 and25mm')
    if stroke_limit_m is not None and (not np.isfinite(stroke_limit_m) or not .01<=stroke_limit_m<=.10):
        raise ValueError('Partial observed stroke must stay within10..100mm')
    frame=calibrated_edge_frame(support,gravity_up,robot_origin)
    front=float(np.quantile(points@frame['outward'],.98))
    shift=frame['edge_projection']-front+float(goal_overhang_m)
    if shift<=.005 or (shift>.10 and stroke_limit_m is None):
        return None
    outward=frame['outward']
    distance=shift if stroke_limit_m is None else min(shift,float(stroke_limit_m))
    return dict(direction_robot=outward,requested_object_shift_m=distance,
        estimated_remaining_shift_m=shift,stroke_limit_m=stroke_limit_m,partial_observed_stroke=distance<shift,
        observed_front_projection_m=front,calibrated_edge_projection_m=frame['edge_projection'],
        goal_observed_overhang_m=float(goal_overhang_m),maximum_overhang_m=MAX_EDGE_OVERHANG_M,
        support_center_margin_m=EDGE_CENTER_MARGIN_M,support_normal_robot=frame['rotation'][:,2],
        support_top_robot_m=frame['top'],
        workspace_bounds_robot_m=dict(min=(low+np.minimum(outward,0.)*MAX_EDGE_OVERHANG_M).tolist(),
            max=(high+np.maximum(outward,0.)*MAX_EDGE_OVERHANG_M).tolist()),
        source='RGB-D extent, calibrated support and robot origin only',
        parcel_truth_used_for_action=False)


def edge_support_screen(target,support,gravity_up,direction,distance,robot_origin=(0.,0.,0.),*,
        allow_end_overhang=False,source_vertices_local=None):
    """Necessary static support screen, not a dynamic stability certificate."""
    frame=calibrated_edge_frame(support,gravity_up,robot_origin)
    direction=np.asarray(direction,dtype=float);center=np.asarray(target['center'],dtype=float)
    dimensions=np.asarray(target['dimensions'],dtype=float)
    rotation=quat_wxyz_to_matrix(target['quaternion_wxyz'])
    if (any(a.shape!=(3,) for a in (direction,center,dimensions)) or
            not all(np.isfinite(a).all() for a in (direction,center,dimensions))
            or np.any(dimensions<=0.) or not np.isfinite(distance) or not 0.<=distance<=.10
            or not np.isclose(np.linalg.norm(direction),1.)
            or not np.allclose(direction,frame['outward'],atol=1e-6)):
        raise ValueError('Bounded calibrated robot-side translation required')
    travel=np.linspace(0.,distance,max(2,int(np.ceil(distance/.002))+1))
    local=(center[None]+travel[:,None]*direction-frame['center'])@frame['rotation']
    board=frame['dimensions']/2
    up_local=frame['rotation'].T@frame['up']
    foot=local+(board[2]-local[:,2,None])*up_local[None]/up_local[2]
    # The support rectangle and proxy footprint must both contain the vertical
    # gravity projection. Proxy centre is only a simulation COM approximation.
    support_margin=board[:2]-abs(foot[:,:2])
    signs=np.asarray([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
    vertices=signs*(dimensions/2)
    if source_vertices_local is not None:
        vertices=np.asarray(source_vertices_local,dtype=float)
        if (vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<4 or
                not np.isfinite(vertices).all() or np.any(abs(vertices)>dimensions/2+1.e-5)):
            raise ValueError('Source support hull must lie within the actual parcel frame bounds')
    corners=vertices@rotation.T@frame['rotation']
    hull=ConvexHull(corners[:,:2])
    footprint_margin=-((foot[:,:2]-local[:,:2])@hull.equations[:,:2].T+hull.equations[:,2])
    outward_center=frame['side']*local[:,1]
    overhang=outward_center+(frame['side']*corners[:,1]).max()-board[1]
    end_overhang=np.maximum(local[:,0]+corners[:,0].max(),-local[:,0]-corners[:,0].min())-board[0]
    # Containment is not a support criterion: a bounded overhang is supported
    # when the gravity projection lies inside BOTH convex support regions.
    end_limit=MAX_EDGE_OVERHANG_M if allow_end_overhang else -.005
    conditions=dict(
        support_center_margin=bool(np.all(support_margin>=EDGE_CENTER_MARGIN_M)),
        proxy_footprint_margin=bool(np.all(footprint_margin>=EDGE_CENTER_MARGIN_M)),
        board_ends=bool(np.all(end_overhang<=end_limit)),
        opposite_side=bool(np.all(outward_center+(frame['side']*corners[:,1]).min()>=-board[1]+.005)),
        bounded_robot_side_overhang=bool(np.all(overhang<=MAX_EDGE_OVERHANG_M)))
    return dict(passed=all(conditions.values()),conditions=conditions,samples=len(travel),
        minimum_center_margin_m=float(support_margin.min()),maximum_overhang_m=float(overhang.max()),
        minimum_projected_footprint_margin_m=float(footprint_margin.min()),
        minimum_support_intersection_margin_m=float(min(support_margin.min(),footprint_margin.min())),
        maximum_board_end_overhang_m=float(end_overhang.max()),allowed_board_end_overhang_m=end_limit,
        support_policy='bounded-end-overhang' if allow_end_overhang else 'contained-ends',
        footprint_screen=('Exact projected source convex hull' if source_vertices_local is not None else
            'Exact convex projected OBB polygon, not its axis-aligned envelope'),
        source_convex_hull_used=source_vertices_local is not None,
        final_overhang_m=float(overhang[-1]),required_center_margin_m=EDGE_CENTER_MARGIN_M,
        allowed_overhang_m=MAX_EDGE_OVERHANG_M,static_screen_only=True,
        center_of_mass_assumption='Proxy centre with30mm support margin; uncalibrated simulation assumption',
        scope='Collision-state acceptance only, never an action source or dynamic tipping certificate')


def observed_edge_push_proposals(points,support,workspace,gravity_up,hand_geometry,*,
        stroke_limit_m=.05,pre_distances_m=(.02,.04),contact_height_m=None,goal_overhang_m=EDGE_GOAL_OVERHANG_M,
        face_rolls_deg=(0.,),height_quantiles=(.15,.5,.85)):
    """A partial side push toward the calibrated edge, not a synthetic grasp."""
    from .grasp_reposition import observed_push_proposals
    request=edge_access_request(points,support,workspace,gravity_up,stroke_limit_m=stroke_limit_m,
        goal_overhang_m=goal_overhang_m)
    if request is None:return []
    rows=observed_push_proposals(points,request['support_normal_robot'],hand_geometry,
        request['workspace_bounds_robot_m'],distance_m=request['requested_object_shift_m'],
        directions_robot=[request['direction_robot']],pitches_deg=(0.,-30.,30.,-60.,60.),
        face_rolls_deg=face_rolls_deg,
        face_quantiles=(.5,.15,.85),height_quantiles=height_quantiles,
        pre_distances_m=pre_distances_m,
        contact_plane_point_robot=(None if contact_height_m is None else request['support_top_robot_m']),
        contact_height_m=contact_height_m)
    for row in rows:row['edge_access']=request
    return rows


def live_side_push_support(task,target,support,gravity_up,direction):
    """Recheck actual support after side contact, without imposing top-drag tilt."""
    from .grasp_reposition import push_collision_state
    boxes=task.boxes()
    current=next(box for box in boxes if box['index']==target['index'])
    proxy,_=push_collision_state(current,task.collision_boxes(boxes))
    vertices=side_push_support_vertices(task,target['index'])
    report=edge_support_screen(proxy if vertices is None else current,support,gravity_up,direction,0.,
        allow_end_overhang=True,source_vertices_local=vertices)
    report.update(motion_stop_overhang_m=EDGE_STOP_OVERHANG_M,
        orientation_policy='Actual projected support polygon; side push permits supported rotation',
        object_truth_used_only_for_collision_and_guard=True)
    report['passed']=bool(report['passed'] and report['maximum_overhang_m']<EDGE_STOP_OVERHANG_M)
    return report


def side_push_support_vertices(task,index):
    """Use only the asset-verified hull already bound to this task's model."""
    refiner=getattr(task,'pad_refiner',None)
    return None if refiner is None else refiner.hulls[index].vertices


def observed_top_drag_proposals(points,support,workspace,gravity_up,tip_geometry,*,goal_overhang_m=.015,stroke_limit_m=None):
    """Closed-tip press and tangent drag, proposed solely from observed top depth."""
    request=edge_access_request(points,support,workspace,gravity_up,goal_overhang_m=goal_overhang_m,stroke_limit_m=stroke_limit_m)
    if request is None:return []
    points=np.asarray(points,dtype=float);normal=request['support_normal_robot'];direction=request['direction_robot']
    normal=normal/np.linalg.norm(normal);transverse=np.cross(normal,direction)
    contact=np.asarray(tip_geometry['contact_point_grasp_m'],dtype=float)
    if contact.shape!=(3,) or not np.isfinite(contact).all():raise ValueError('Actual closed-tip geometry required')
    tips=np.asarray(tip_geometry.get('contact_points_grasp_m',[contact]),dtype=float)
    if tips.ndim!=2 or tips.shape[1]!=3 or not len(tips) or not np.isfinite(tips).all():
        raise ValueError('Finite actual distal contact points required')
    # Choose an inboard patch of the observed top, not the hidden lower face.
    projected=np.column_stack((points@direction,points@transverse))
    desired=np.median(projected,axis=0)-[.015,0.]
    pad_side=tip_geometry.get('contact_mode')=='pad-side'
    loaded_tips=tip_geometry.get('contact_mode')=='loaded-tips'
    upper_surface=pad_side or loaded_tips
    upper_plane=observed_upper_plane(points,normal) if upper_surface else None
    if upper_surface and upper_plane is None:return []
    if pad_side:
        desired[0]=float(np.quantile(projected[:,0],.995))-tip_geometry['inboard_patch_distance_m']
    rows=[]
    patches=[(0.,0.),(0.,-.010),(0.,.010)]
    if len(tips)>1 and not upper_surface:
        extra=[(along,side) for along in (-.03,-.015,0.,.015,.03)
            for side in (-.03,-.015,0.,.015,.03) if (along,side) not in patches]
        patches+=sorted(extra,key=lambda pair:pair[0]**2+pair[1]**2)
    for longitudinal,lateral in patches:
        center=desired+[longitudinal,lateral]
        distances=np.linalg.norm(projected-center,axis=1)
        local=points[distances<=.015]
        if len(local)<12:continue
        tangent=direction*center[0]+transverse*center[1]
        face=tangent+normal*float(np.quantile(local@normal,.9))
        contact_normal=normal
        if len(tips)>1:
            # The carton need not lie parallel to the chute. Estimate its
            # visible local top plane before requiring two coplanar contacts.
            mean=upper_plane['center'] if upper_surface else local.mean(axis=0)
            if upper_surface:contact_normal=upper_plane['normal']
            else:
                _,_,axes=np.linalg.svd(local-mean,full_matrices=False)
                contact_normal=axes[-1]
            if contact_normal@normal<0.:contact_normal=-contact_normal
            if contact_normal@normal<np.cos(np.deg2rad(30.)):continue
            residual=(np.asarray([upper_plane['residual_p90_m']]) if upper_surface else
                np.abs((local-mean)@contact_normal))
            if float(np.quantile(residual,.9))>.002:continue
            face=face+normal*((mean-face)@contact_normal/(normal@contact_normal))
        along=direction-contact_normal*(direction@contact_normal)
        along/=np.linalg.norm(along);across=np.cross(contact_normal,along)
        rolls=((0.,np.pi/6,-np.pi/6,np.pi/4,-np.pi/4,np.pi/3,-np.pi/3,np.pi) if pad_side else
            (np.arange(16)*np.pi/8 if len(tips)>1 and not loaded_tips else (0.,np.pi/2,np.pi,3*np.pi/2)))
        for roll in rolls:
            if pad_side:
                z=-along*np.cos(roll)+across*np.sin(roll)
                y=contact_normal;x=np.cross(y,z)
            else:
                x=along*np.cos(roll)+across*np.sin(roll)
                z=-contact_normal;y=np.cross(z,x)
            rotation=np.column_stack((x,y,z))
            observed_tips=[];heights=[]
            for tip in tips:
                predicted=face+rotation@(tip-contact)
                distances=np.linalg.norm(projected-[predicted@direction,predicted@transverse],axis=1)
                patch=points[distances<=.015]
                if len(patch)<12:break
                heights.append(float(np.quantile(patch@contact_normal,.9)))
                observed_tips.append(predicted)
            else:
                # A rigid pair cannot load two top patches at different heights.
                # Do not infer hidden support under an unobserved fingertip.
                if max(heights)-min(heights)>.003:continue
                correction=contact_normal*(max(heights)-face@contact_normal)
                contact_face=face+correction
                observed_tips=np.asarray(observed_tips)+correction
                origin=contact_face-rotation@contact
                pressed=origin-contact_normal*.002
                for clearance in ((.05,.03,.02,.01) if len(tips)>1 else (.05,)):
                    rows.append(dict(direction_robot=direction,quaternion_wxyz=matrix_to_quat_wxyz(rotation),
                        pre_position_robot_m=origin+contact_normal*clearance,start_position_robot_m=origin+contact_normal*.010,
                        pre_clearance_m=clearance,press_position_robot_m=pressed,
                        end_position_robot_m=pressed+direction*request['requested_object_shift_m'],
                        contact_point_robot_m=contact_face,contact_point_grasp_m=contact,roll_rad=float(roll),
                        observed_tip_points_robot_m=observed_tips,observed_tip_height_spread_m=max(heights)-min(heights),
                        lateral_patch_offset_m=float(lateral),longitudinal_patch_offset_m=float(longitudinal),
                        patch_family=('central' if (longitudinal,lateral) in
                            ((0.,0.),(0.,-.010),(0.,.010)) else 'expanded_visible'),
                        press_depth_m=.002,entry_clearance_m=.010,
                        requested_object_shift_m=request['requested_object_shift_m'],
                        support_normal_robot=normal,contact_normal_robot=contact_normal,edge_access=request,
                        contact_mode=tip_geometry.get('contact_mode','tips'),
                        allowed_contact_links=list(tip_geometry['allowed_contact_links']),
                        source='Observed RGB-D top patches and calibrated edge; guarded nonprehensile drag',
                        physical_object_pose_used_for_proposal=False))
    # Cover different top patches before equivalent rolls consume the bounded
    # physical retry budget. No candidate or IK branch is discarded here.
    return sorted(rows,key=lambda row:(row['patch_family']!='central',
        abs(row['roll_rad']) if pad_side else row['roll_rad']))
