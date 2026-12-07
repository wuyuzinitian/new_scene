"""Unpromoted exact-static-proof experiment; runtime never imports this module."""
from dataclasses import fields

import numpy as np

from isaaclab_pipeline.curobo_planner import _collision_digest, _serialized_motion_gen
from isaaclab_pipeline.contact_escape import validate_contact_escape


def _inputs(planner, names, positions, moving, contacts):
    try:
        return _known_inputs(planner,names,positions,moving,contacts)
    except (AttributeError,TypeError,ValueError):
        return None


def _known_inputs(planner, names, positions, moving, contacts):
    if (planner.robot_family!='piper' or planner._attached_payload_box is not None
            or planner.motion_gen.rollout_fn.cuda_graph_instance):
        return None
    rollout = planner.motion_gen.rollout_fn
    from curobo.rollout.dynamics_model.tensor_step import TensorStepPositionTeleport
    model=rollout.dynamics_model
    if (not model.teleport_mode or model.horizon!=1
            or not isinstance(model._rollout_step_fn,TensorStepPositionTeleport)):
        return None
    cost = rollout.primitive_collision_constraint
    if (not cost.enabled or not cost.classify or cost.use_sweep
            or rollout.constraint_cfg.primitive_collision_cfg is None):
        return None
    checker = planner.motion_gen.world_collision
    meshes = getattr(checker,'_env_mesh_names',None)
    if meshes and any(name for group in meshes for name in group):
        return None
    native_names = checker._env_obbs_names[0]
    if not (set(moving)|set(contacts)).issubset(set(native_names)):
        return None
    values = np.ascontiguousarray(positions,dtype=np.float64)
    if values.ndim!=2 or values.shape[1]!=len(names) or not len(values) or not np.isfinite(values).all():
        return None
    arrays = [t.detach().cpu().numpy().copy() for t in checker._cube_tensor_list]
    # Moving geometry is proved afresh, not part of the static certificate.
    for index,name in enumerate(native_names):
        if name in moving:
            for array in arrays:
                array[0,index]=0
    constraints = {}
    for name in ('bound_constraint','primitive_collision_constraint','robot_self_collision_constraint'):
        term = getattr(rollout,name)
        weight = term.weight.detach().cpu().numpy()
        if not np.isfinite(weight).all() or np.any(weight<0.):
            return None
        constraints[name] = dict(enabled=term.enabled,dt=getattr(term,'_dt',None),
            config={field.name:getattr(term,field.name) for field in fields(term)
                    if field.name!='world_coll_checker'})
    return _collision_digest(dict(policy='experimental_static_approach_v1',
        moving=sorted(set(moving)),contacts=sorted(set(contacts)),names=list(names),positions=values,
        native_names=checker._env_obbs_names,native_arrays=arrays,
        cpu_static={name:{key:box[key] for key in ('center','dimensions','quaternion_wxyz')}
                    for name,box in planner._collision_cuboids.items() if name not in moving},
        kinematics=planner.motion_gen.kinematics.kinematics_config,constraints=constraints,
        constraint_presence=(rollout.constraint_cfg.primitive_collision_cfg is not None,
                             rollout.constraint_cfg.self_collision_cfg is not None)))


def _flags(planner):
    checker=planner.motion_gen.world_collision
    flags=checker._cube_tensor_list[2][0].detach().cpu().numpy()
    return [(name,bool(flags[i])) for i,name in enumerate(checker._env_obbs_names[0]) if name]


@_serialized_motion_gen
def prepare_static_approach(planner,names,positions,moving,contacts):
    """Certify the exact nominal source; every static/self/bounds check runs."""
    previous=_flags(planner)
    planner.set_obstacle_states([(name,False) for name,_ in previous if name in set(moving)|set(contacts)])
    try:
        signature=_inputs(planner,names,positions,moving,contacts)
        if signature is None or not all(planner.check_states(names,positions)):
            return None
        from curobo.types.state import JointState
        order=[names.index(name) for name in planner.joint_names]
        state=JointState.from_position(planner.tensor_args.to_device(
            np.ascontiguousarray(np.asarray(positions)[:,order])).contiguous(),
            joint_names=list(planner.joint_names))
        spheres=planner.motion_gen.compute_kinematics(state).robot_spheres.detach().clone()
        cpu=spheres.cpu().numpy().copy()
        cpu.setflags(write=False)
        return dict(signature=signature,spheres=spheres,cpu_spheres=cpu,
            links=planner.motion_gen.kinematics.kinematics_config.link_sphere_idx_map.detach().cpu().numpy().copy(),
            static_self_bounds_passed=True)
    finally:
        planner.set_obstacle_states(previous)


@_serialized_motion_gen
def check_with_static_approach(planner,names,positions,moving,contacts,released,certificate):
    """Return None on any stale input; the caller must then run the full check."""
    previous=_flags(planner)
    if not certificate or not certificate.get('static_self_bounds_passed') or released not in moving:
        return None
    planner.set_obstacle_states([(name,False) for name,_ in previous if name in set(moving)|set(contacts)])
    try:
        signature=_inputs(planner,names,positions,moving,contacts)
        if signature is None or signature!=certificate['signature']:
            return None
        # Native current-world collision cost, same classifier/margins/weights;
        # the exact static/self/bounds part was proved separately above.
        planner.set_obstacle_states([(name,enabled and name in moving)
                                     for name,enabled in previous])
        primitive=planner.motion_gen.rollout_fn.primitive_collision_constraint
        cost=primitive.forward(certificate['spheres'].unsqueeze(1),env_query_idx=None)
        if bool((cost==0.).all().item()):
            return {'passed':True,'sample_count':len(positions),'other_obstacles_and_self_checked':True}
        planner.set_obstacle_states([(released,False)])
        cost=primitive.forward(certificate['spheres'].unsqueeze(1),env_query_idx=None)
        if not bool((cost==0.).all().item()):
            return {'passed':False,'reason':'other_obstacle_or_self_collision'}
        checker=planner.motion_gen.world_collision
        index=checker._env_obbs_names[0].index(released)
        dimensions,inverse=[t[0,index].detach().cpu().numpy().copy() for t in checker._cube_tensor_list[:2]]
        links=certificate['links']
        return validate_contact_escape(certificate['cpu_spheres'],links,
            [dict(name=released,dimensions=dimensions,inverse_pose=inverse)],
            {int(value) for value in np.unique(links)})
    finally:
        planner.set_obstacle_states(previous)
