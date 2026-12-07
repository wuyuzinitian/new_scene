"""cuRobo PRM fallback with the same strict executable-source checks."""
import numpy as np
from .curobo_planner import PlannedTrajectory
from .dynamics_client import source_cubic_collision_samples


def graph_joint_path(planner,names,start,goal):
    names=tuple(names)
    with planner._motion_gen_lock:
        if not planner.check_state(names,start)[0] or not planner.check_state(names,goal)[0]:
            return PlannedTrajectory(False,'GRAPH_INVALID_ENDPOINT',names)
        first=planner.joint_state(names,start);last=planner.joint_state(names,goal)
        # Locked finger transforms and attached payloads can change without a
        # full MotionGen world rebuild. Old PRM edges are not valid in that
        # new configuration space; do not carry them into an independent query.
        planner.motion_gen.graph_planner.reset_buffer()
        result=planner.motion_gen.graph_search(first.position,last.position,interpolation_steps=96)
        if not bool(result.success[0]):
            return PlannedTrajectory(False,'CUROBO_GRAPH_NO_PATH',names)
        values=result.interpolated_plan.position.detach().cpu().numpy()
        count=int(result.path_buffer_last_tstep[0])
        order=[planner.joint_names.index(name) for name in names]
        positions=np.asarray(values[0,:count][:,order],dtype=float).copy()
        if positions.shape!=(count,len(names)) or count<2 or not np.isfinite(positions).all():
            raise RuntimeError('Invalid cuRobo graph source shape')
        if not np.allclose(positions[[0,-1]],np.asarray([start,goal]),rtol=0.,atol=1e-5):
            return PlannedTrajectory(False,'GRAPH_ENDPOINT_MISMATCH',names)
        positions[0]=start;positions[-1]=goal
        if not planner.check_source_joint_limits(names,positions)['passed']:
            return PlannedTrajectory(False,'GRAPH_SOURCE_JOINT_LIMIT',names)
        samples=source_cubic_collision_samples(positions,interpolation='natural')
        if not all(planner.check_states(names,samples)):
            return PlannedTrajectory(False,'GRAPH_SOURCE_CUBIC_COLLISION',names)
        return PlannedTrajectory(True,'CUROBO_GRAPH_STRICT_SOURCE_CLEAR',names,
            positions=positions,selected_goal=np.asarray(goal,dtype=float),interpolation_dt=.02)
