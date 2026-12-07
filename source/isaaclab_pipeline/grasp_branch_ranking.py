"""Task-space ranking of existing analytic branches; no endpoint or limit edits."""
import numpy as np


def motion_branch_key(pregrasp,contact,speed_limits,acceleration_limits):
    """Cheap ranking proxy only; dynamics and collision remain authoritative."""
    path=np.vstack([pregrasp,np.asarray(contact)[1:]])
    speed=np.asarray(speed_limits,dtype=float);acceleration=np.asarray(acceleration_limits,dtype=float)
    if (path.ndim!=2 or len(path)<2 or speed.shape!=(path.shape[1],)
            or acceleration.shape!=speed.shape or not np.isfinite(path).all()
            or not np.isfinite(speed).all() or not np.isfinite(acceleration).all()
            or np.any(speed<=0.) or np.any(acceleration<=0.)):
        raise ValueError('Finite branch paths and positive joint limits required')
    travel=np.sum(abs(np.diff(path,axis=0)),axis=0)
    triangular=travel<=speed**2/acceleration
    bound=np.where(triangular,2*np.sqrt(travel/acceleration),travel/speed+speed/acceleration)
    reversal=float(np.sum(travel-abs(path[-1]-path[0])))
    return float(bound.max()),float(travel[-3:].sum()),reversal


def order_tcp_paths(points):
    points=np.asarray(points,dtype=float)
    if points.ndim!=3 or points.shape[2]!=3 or points.shape[1]<2 or not np.isfinite(points).all():
        raise ValueError('Finite branch x sample x xyz paths required')
    lengths=np.linalg.norm(np.diff(points,axis=1),axis=2).sum(axis=1)
    return np.argsort(lengths,kind='stable'),lengths


def rank_direct_branches(planner,names,start,goals):
    from curobo.types.state import JointState
    from .curobo_planner import nearest_equivalent_angle
    with planner._motion_gen_lock:
        reference=planner.joint_state(names,start).position[0].detach().cpu().numpy().astype(float)
        goals=np.asarray(goals,dtype=float)[:,[names.index(name) for name in planner.joint_names]]
        adjusted=np.asarray([[nearest_equivalent_angle(value,reference[j],*planner.joint_limits[name])
            for j,(name,value) in enumerate(zip(planner.joint_names,goal))] for goal in goals])
        phase=np.linspace(0.,1.,65);phase=phase**3*(10.-15.*phase+6.*phase**2)
        paths=reference[None,None,:]+phase[None,:,None]*(adjusted[:,None,:]-reference[None,None,:])
        state=JointState.from_position(planner.tensor_args.to_device(paths.reshape(-1,len(reference))),
            joint_names=list(planner.joint_names))
        points=planner.motion_gen.compute_kinematics(state).ee_pose.position.detach().cpu().numpy()
    order,lengths=order_tcp_paths(points.reshape(len(goals),len(phase),3))
    return order,dict(kind='graspnet_pregrasp_branch_tcp_ranking',
        sampled_path_lengths_m=lengths.tolist(),branch_order=order.tolist(),
        endpoint_positions_modified=False,collision_check_still_required=True)


def remap_branch_diagnostics(records,order):
    mapped=[]
    for original in records or []:
        row=dict(original)
        for name in ('candidate_index','selected_candidate_index'):
            if name in row:row[name]=int(order[int(row[name])])
        mapped.append(row)
    return mapped
