"""Execute a checked one-parcel contact and short-lift trial in IsaacLab."""

import json
import time

import numpy as np

from .preview import ARM_JOINTS, FINGER_SPEED_RAD_S
from .motion_limits import ARM_ACCELERATION_RAD_S2, quintic_motion_ticks
from .route_probe import FIXED_PARCEL_LOAD_GAP_M, SourceClearance
from . import return_route
from .phase_clock import EffortPhaseClock


RELAXED_FAST_SIM = ARM_ACCELERATION_RAD_S2 > 5.
LOW_LIFT_SLIP_M = .015 if RELAXED_FAST_SIM else .0105
MAX_GRIP_SLIP_M = .035 if RELAXED_FAST_SIM else .030
FAST_LIFT_SLIP_M_S = .30
CLOSED_FINGER_RAD = .7
STABLE_PAD_FORCE_N = 5.
CLOSING_DISPLACEMENT_LIMIT_M = .035 if RELAXED_FAST_SIM else .030
PREGRASP_TRACKING_RAD = .065 if RELAXED_FAST_SIM else .04
PREGRASP_SETTLE_ENTRY_RAD = .11 if RELAXED_FAST_SIM else .08
RUNNING_TRACKING_RAD = .22 if RELAXED_FAST_SIM else .18
CLOSING_TRACKING_RAD = .12 if RELAXED_FAST_SIM else .10
PREGRASP_SETTLE_S = .20
FAST_PREGRASP_HANDOFF_SPEED_RAD_S = .35 if RELAXED_FAST_SIM else .20
RELEASE_OPEN_MARGIN_M = .003 if RELAXED_FAST_SIM else .005
CONTACT_GUARD_N = 5.
EMPTY_FINGER_CONTACT_N = 12. if RELAXED_FAST_SIM else CONTACT_GUARD_N
GRIP_FINGER_LINKS = frozenset(('rq_left_inner_finger', 'rq_right_inner_finger'))
INNER_KNUCKLE_LINKS = frozenset(('rq_left_inner_knuckle', 'rq_right_inner_knuckle'))


def finger_setpoint(start, target, elapsed):
    travel = FINGER_SPEED_RAD_S * elapsed
    return start + float(np.clip(target - start, -travel, travel))


def progressive_grip_target(aperture):
    return float(np.clip(aperture + .10, 0., CLOSED_FINGER_RAD))


def needs_progressive_grip(plan):
    return bool(plan and (plan.get('core_opening_fallback')
                          or plan.get('estimated_pad_coverage', 1.) < .75))


def can_realign_approach(start, nominal, goal, rejection, screen):
    delta = np.max(np.abs(start - nominal))
    if not 1e-6 < delta <= .01 or rejection['self_unresolved']:
        return False
    if any('observed_target_core' not in issue['pair'] for issue in rejection['world_unresolved']):
        return False
    return (screen(return_route.direct_samples(nominal, goal)) is None
            and screen(return_route.direct_samples(start, nominal)) is None)


def release_in_belt(local, belt_half, drop_m, hand_open):
    return bool(hand_open and drop_m > .01 and .025 < local[2] < .15
                and np.all(np.abs(local[:2]) < belt_half - .02))


def needs_ramped_release(pad_forces_n):
    if pad_forces_n is None:
        return False
    low, high = sorted(pad_forces_n)
    return bool(high - low >= 10. and low < .8 * high)


def in_feed_recovery_band(current, origin, center, axes, half, radius, *, max_planar_drift_m=.045):
    local = axes @ (current - center)
    offset = axes @ (current - origin)
    return bool(np.all(np.abs(local[:2]) + radius < half[:2])
                and np.linalg.norm(offset[:2]) <= max_planar_drift_m and -.02 <= offset[2] <= .075)


def low_slip_streak(previous, slip_m, *, recoverable):
    return previous + 1 if recoverable and slip_m > LOW_LIFT_SLIP_M else 0


def low_lift_slip_confirmed(streak, dt, slip_m, previous_slip_m):
    if streak >= max(2, int(np.ceil(.025 / dt))):
        return True
    return streak >= 2 and slip_m - previous_slip_m >= FAST_LIFT_SLIP_M_S * dt


def may_settle_pregrasp(label, tracking, fast_handoff_speed=0.):
    return (label == 'to_pregrasp' and tracking <= PREGRASP_SETTLE_ENTRY_RAD
            and (tracking > PREGRASP_TRACKING_RAD
                 or fast_handoff_speed > FAST_PREGRASP_HANDOFF_SPEED_RAD_S))


def approach_realign_contact_exceeded(names, forces):
    return any(force > (EMPTY_FINGER_CONTACT_N if name in GRIP_FINGER_LINKS else CONTACT_GUARD_N)
               for name, force in zip(names, forces))


def unexpected_grip_links(names, forces, *, lifting=False, transporting=False):
    allowed = GRIP_FINGER_LINKS | INNER_KNUCKLE_LINKS if lifting or transporting else GRIP_FINGER_LINKS
    return [name for name, force in zip(names, forces)
            if force > CONTACT_GUARD_N and name not in allowed]


def pad_force_components(sample, closing_axis_world):
    sample = np.asarray(sample)
    normal = sample @ closing_axis_world
    tangent = np.linalg.norm(sample - normal[..., None] * closing_axis_world, axis=-1)
    return dict(signed_axial_n=np.median(normal, axis=0).tolist(),
                tangential_n=np.median(tangent, axis=0).tolist())


def release_inset_shift(center, envelope, belt_dims):
    # Keep the same belt-edge allowance and aim a little inside it.
    bounds = belt_dims[:2] * .5 - .020 - envelope[:2] - .003
    if np.any(bounds <= 0.):
        return None
    shift = np.clip(center[:2], -bounds, bounds) - center[:2]
    return shift if np.max(np.abs(shift)) <= .015 else None


def release_hold_clear(checker, joints, limits):
    # The unloaded wrist can drift slightly while the jaws open.
    for drift in (0., .012, -.012):
        sample = np.asarray(joints).copy()
        sample[3] += drift
        sample = np.clip(sample, limits[:, 0], limits[:, 1])
        if checker.screen(sample, self_only=True, first_conflict=True)['self_unresolved']:
            return False
    return True


def release_wrist_targets(planned, actual, limits):
    offset = float(np.clip(actual[3] - planned[3], -.08, .08))
    for scale in (.5, .25, .75):
        target = planned.copy()
        target[3] -= scale * offset
        if np.all(target >= limits[:, 0]) and np.all(target <= limits[:, 1]):
            yield target


def release_tracking_targets(planned, actual, limits):
    drift = actual - planned
    for scale in (.5, .25, .75, 1.):
        goal = planned - scale * drift
        if np.all(goal >= limits[:, 0]) and np.all(goal <= limits[:, 1]):
            yield goal


def grip_window_ready(forces, apertures):
    if len(forces) < 5:
        return False
    recent = np.linalg.norm(forces[-5:], axis=2)
    if np.min(recent) >= STABLE_PAD_FORCE_N and np.ptp(apertures[-5:]) <= .002:
        return True
    if len(forces) < 9:
        return False
    recent = np.linalg.norm(forces[-9:], axis=2)
    paired = np.min(recent, axis=1) >= STABLE_PAD_FORCE_N
    aperture = np.asarray(apertures[-9:])
    return bool(paired[-1] and paired.sum() >= 8 and np.ptp(aperture) <= .008
                and abs(np.median(aperture[-3:]) - np.median(aperture[:3])) <= .002)


def grip_window_converging(forces, apertures):
    if len(apertures) < 9 or np.min(np.linalg.norm(forces[-5:], axis=2)) < STABLE_PAD_FORCE_N:
        return False
    aperture = np.asarray(apertures[-9:])
    changes = np.diff(aperture)
    quiet = (np.max(changes) <= .0002 and
             np.sum(np.abs(changes[4:])) <= np.sum(np.abs(changes[:4])) + .0002)
    # A small rebound does not invalidate net closing while both pads still carry force.
    bounded_rebound = (np.max(changes) <= .003 and np.ptp(aperture) <= .020 and
                       np.median(aperture[-3:]) < np.median(aperture[:3]))
    return bool(quiet or bounded_rebound)


def weak_at_closed_stop(forces, apertures):
    if len(apertures) < 5 or min(apertures[-5:]) < CLOSED_FINGER_RAD - .020:
        return False
    paired = np.min(np.linalg.norm(forces[-5:], axis=2), axis=1) >= STABLE_PAD_FORCE_N
    return int(np.count_nonzero(paired)) <= 1


def allocate_effort(mass, desired, limits):
    """Keep the requested acceleration on free axes as effort limits engage."""
    active = []
    remaining = list(range(len(limits)))
    applied = desired.copy()
    while remaining:
        axis = max(remaining, key=lambda i: abs(applied[i]) / limits[i])
        if abs(applied[axis]) <= limits[axis]:
            break
        active.append(axis)
        remaining.remove(axis)
        applied[axis] = np.copysign(limits[axis], applied[axis])
        change = np.linalg.solve(mass[np.ix_(active, active)], applied[active] - desired[active])
        applied[remaining] = desired[remaining] + mass[np.ix_(remaining, active)] @ change
    return applied


def create_sensors(target='/World/P1SampleParcel'):
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab_pipeline.grasp_asset import PAD_BODY_LINKS

    pads = [ContactSensor(ContactSensorCfg(
        prim_path=f'/World/ER7/{name}', filter_prim_paths_expr=[target],
        update_period=0., history_length=1)) for name in PAD_BODY_LINKS]
    arm = ContactSensor(ContactSensorCfg(
        prim_path='/World/ER7/(link_[1-6]|rq_.*)', update_period=0., history_length=1))
    parcel = ContactSensor(ContactSensorCfg(prim_path=target, update_period=0., history_length=1))
    return pads, arm, parcel


def run(path, rank, directory, out, sim, robot, parcel, sensors, *, render, dynamics_control=False,
        transport_plan=None, event_handoff=False, blend_transport=False, extra_obstacles=(),
        on_first_motion=None, on_pick_view_clear=None, pickup_camera_plane=None, adaptive_lift=False,
        adaptive_transport=False, on_row_feed_step=None, feed_motion_plane=None, guard_return_margin=False,
        recover_low_slip=False, on_release_plan_update=None, regrasp_start=False, effort_screen=None):
    import torch
    from isaaclab_pipeline.grasp_asset import DRIVE_JOINT
    from isaaclab_pipeline.grasp_contact import bilateral_target_contact_report

    plan = json.loads(path.read_text())
    row = next((r for r in plan['passed'] if r['rank'] == rank), None)
    if row is None:
        raise ValueError(f'Rank {rank} was not cleared by the static candidate probe')
    checker = SourceClearance(directory, extra_obstacles)
    return_checker = None
    return_base_checker = None
    loaded = json.loads(transport_plan.read_text()) if transport_plan else None
    if loaded is not None and (not loaded['passed'] or loaded['rank'] != rank):
        raise ValueError('Transport plan must use the selected grasp and pass geometric screening')
    arm_ids, _ = robot.find_joints(list(ARM_JOINTS), preserve_order=True)
    hand_ids, _ = robot.find_joints(DRIVE_JOINT)
    dt = sim.get_physics_dt()
    trace = []
    pad_sensors, arm_sensor, parcel_sensor = sensors
    effort_caps = robot.data.joint_effort_limits[:, arm_ids].clone()
    held_mass = 0.
    grip_pad_forces = None
    sent_capture = False

    def step_row_feed(joints, aperture, payload):
        if on_row_feed_step is not None:
            normal, threshold = feed_motion_plane if feed_motion_plane is not None else pickup_camera_plane
            clear = checker.wholly_beyond_plane(joints, aperture, payload, normal, threshold + .025)
            on_row_feed_step(clear, lambda: checker.wholly_beyond_plane(
                joints, aperture, payload, *pickup_camera_plane))
    if dynamics_control:
        zero = torch.zeros_like(effort_caps)
        robot.write_joint_stiffness_to_sim(zero, joint_ids=arm_ids)
        robot.write_joint_damping_to_sim(zero, joint_ids=arm_ids)

    def measured():
        return robot.data.joint_pos[0, arm_ids].cpu().numpy().copy()

    def tick():
        robot.write_data_to_sim()
        sim.step(render=render)
        robot.update(dt)
        parcel.update(dt)
        for sensor in (*pad_sensors, arm_sensor, parcel_sensor):
            sensor.update(dt)

    def velocity():
        return float(torch.linalg.norm(parcel.data.root_lin_vel_w[0]))

    def position():
        return parcel.data.root_pos_w[0].cpu().numpy().copy()

    def aperture_rad():
        return float(robot.data.joint_pos[0, hand_ids[0]])

    def command(q, qd, qdd, *, support_wrist=False, isolate_saturation=False):
        if not dynamics_control:
            robot.set_joint_position_target(q, joint_ids=arm_ids)
            robot.set_joint_velocity_target(qd, joint_ids=arm_ids)
            return None
        physx = robot.root_physx_view
        mass = physx.get_generalized_mass_matrices()[:, arm_ids][:, :, arm_ids]
        gravity = physx.get_gravity_compensation_forces()[:, arm_ids]
        bias = physx.get_coriolis_and_centrifugal_compensation_forces()[:, arm_ids]
        if held_mass:
            current = measured()
            translational, angular, rotation = payload_jacobian(current)
            jac = torch.as_tensor(translational, dtype=q.dtype)
            angular = torch.as_tensor(angular, dtype=q.dtype)
            rotation = torch.as_tensor(rotation, dtype=q.dtype)
            inertia = rotation @ payload_inertia_per_kg @ rotation.T
            mass = mass + held_mass * (jac.T @ jac + angular.T @ inertia @ angular)
            gravity = gravity + held_mass * (jac.T @ torch.as_tensor(base_axes[:, 2] * 9.81, dtype=q.dtype))
        # Acceleration-space feedback scales the wrist correction with inertia.
        correction = 196. * (q - robot.data.joint_pos[:, arm_ids])
        correction += 28. * (qd - robot.data.joint_vel[:, arm_ids])
        torque = (mass @ (qdd + correction)[..., None]).squeeze(-1) + gravity + bias
        if held_mass or support_wrist:
            # The small nominal J6 inertia otherwise gives very little
            # feedback effort against off-center, compliant pad forces.
            torque[:, -1] += 4. * (q[:, -1] - robot.data.joint_pos[:, arm_ids[-1]])
            torque[:, -1] += .10 * (qd[:, -1] - robot.data.joint_vel[:, arm_ids[-1]])
        if not torch.isfinite(torque).all():
            raise RuntimeError('Nonfinite ER7 drive effort')
        target = torch.clamp(torque, -effort_caps, effort_caps)
        if (held_mass or isolate_saturation) and torch.any(target != torque):
            # Let saturated joints fall behind without sending that acceleration
            # error through the inertia matrix to the unconstrained joints.
            target = torch.from_numpy(allocate_effort(
                mass[0].cpu().numpy(), torque[0].cpu().numpy(), effort_caps[0].cpu().numpy()
            ))[None]
        robot.set_joint_effort_target(target, joint_ids=arm_ids)
        return target[0].cpu().numpy()

    def screen_path(samples, closed_aperture, payload, target_core=None, *, clearance=None, baseline=None,
                    target_padding=0., returning=False):
        if adaptive_transport and payload is not None and clearance is None and target_core is None:
            for q in samples:
                check = checker.screen(q, aperture=closed_aperture, payload=payload, first_conflict=True,
                                       placement_gap_m=FIXED_PARCEL_LOAD_GAP_M)
                if check['self_unresolved'] or check['world_unresolved']:
                    return check
            return None
        return return_route.screen_path(
            samples, closed_aperture, payload, target_core,
            checker if clearance is None else clearance,
            checker if baseline is None else baseline, target_padding, returning=returning)

    def arm_segment(label, goal, *, payload=None, closed_aperture=0., grip_reference=None,
                    intermediate=False, release_endpoint=False, checked_blend=None, end_payload=None,
                    allow_realign=True):
        nonlocal sent_capture, return_checker, return_base_checker, closing_target
        start = measured()
        target_before = position() if label in ('to_pregrasp', 'approach', 'approach_realign') else None
        parcel_start = position() if grip_reference is not None else None
        parcel_orientation_start = parcel.data.root_quat_w[0].cpu().numpy().copy() if grip_reference is not None else None
        goal = np.asarray(goal)
        geometry_grasp = loaded is not None and loaded.get('candidate_source') == 'rgbd_opposed_top'
        if checked_blend is None:
            delta = np.max(np.abs(goal - start))
            landed = [box['name'] for box in extra_obstacles if box['name'].startswith('p1_delivered_')]
            returning = (loaded is not None and label == 'to_pregrasp'
                         and (bool(landed) or ARM_ACCELERATION_RAD_S2 > 5.))
            if returning and return_checker is None:
                # The just-released parcel uses the envelope checked before
                # opening; add drift allowance around the other landed parcels.
                return_checker, return_base_checker = return_route.return_checkers(
                    directory, extra_obstacles, checker, guard_return_margin)
            retry_approach = regrasp_start and label == 'to_pregrasp'
            protect_target = label == 'to_pregrasp' and loaded is not None
            target_core = (tuple(map(np.asarray, loaded['approach_target_core']))
                           if (label in ('approach', 'approach_realign') or protect_target)
                           and loaded and 'approach_target_core' in loaded else None)
            target_padding = return_route.REGRASP_TARGET_PADDING_M if retry_approach and target_core is not None else 0.
            samples = return_route.direct_samples(start, goal)
            if label == 'lift' and loaded is not None and grip_reference is not None:
                # Only permit pad contact with RGB-D neighbors during the short lift.
                check = None
                for q in samples:
                    state = checker.screen(q, aperture=closed_aperture, first_conflict=True,
                                           allow_lift_pad_contact=True)
                    if state['self_unresolved'] or state['world_unresolved']:
                        check = state
                        break
            else:
                check = screen_path(samples, closed_aperture, payload, target_core,
                                    clearance=return_checker if returning else None,
                                    baseline=return_base_checker if returning else None,
                                    target_padding=target_padding, returning=label == 'to_pregrasp' and loaded is not None)
            if check is not None:
                if label == 'approach' and allow_realign and target_core is not None:
                    nominal = np.asarray(row['pregrasp_joints_rad'])
                    if can_realign_approach(start, nominal, goal, check,
                                           lambda samples: screen_path(samples, 0., None, target_core)):
                        trace.append(dict(stage='approach_start_realign_check', initial_rejection=check,
                                          initial_error_rad=float(np.max(np.abs(start - nominal)))))
                        if arm_segment('approach_realign', nominal):
                            return arm_segment(label, goal, allow_realign=False)
                if returning or protect_target:
                    started = time.perf_counter()
                    from .analytic_ik import AnalyticER7

                    solver = AnalyticER7(directory / 'er7_910_robotiq_sim.urdf')
                    blend, offsets, depart_mode = return_route.clear_return_blend(
                        start, goal, dt, solver, fk, base_axes[:, 2],
                        checker if return_checker is None else return_checker,
                        checker if return_base_checker is None else return_base_checker, target_core,
                        target_padding=target_padding, deadline=started + return_route.RETURN_SEARCH_BUDGET_S)
                    trace.append(dict(stage='regrasp_route_check' if retry_approach else 'return_route_check',
                                      direct_rejection=check,
                                      start_joints_rad=start.tolist(),
                                      blend_lift_offsets_m=offsets, departure_mode=depart_mode,
                                      planning_wall_s=time.perf_counter() - started))
                    if blend is not None:
                        return arm_segment(label, goal, checked_blend=blend)
                trace.append(dict(stage=label, rejected=check, start_joints_rad=start.tolist()))
                return False
            ticks = quintic_motion_ticks(delta, dt)
            if loaded is not None:
                ticks = max(ticks, int(round(loaded.get(f'{label}_duration_s', 0.) / dt)))

            def sample(u):
                fraction = u**3 * (10. - 15. * u + 6. * u * u)
                slope = 30. * u**2 * (1. - u)**2 / (ticks * dt)
                curvature = 60. * u * (1. - u) * (1. - 2. * u) / (ticks * dt)**2
                displacement = goal - start
                return start + fraction * displacement, slope * displacement, curvature * displacement
        else:
            ticks, _, sample = checked_blend
        started = time.perf_counter()
        if label == 'to_pregrasp' and on_first_motion is not None:
            on_first_motion(started)
        peaks = np.zeros(len(ARM_JOINTS))
        peak_reference_acceleration = 0.
        peak_contact = np.zeros(len(arm_sensor.body_names))
        fast_approach = ARM_ACCELERATION_RAD_S2 > 5. and label in ('approach', 'approach_realign')
        adaptive = ((adaptive_lift and label == 'lift')
                    or (adaptive_transport and (payload is not None or label == 'to_pregrasp' or fast_approach)))
        support_wrist = label == 'approach_realign' or (label == 'approach' and geometry_grasp)
        initial_slip = 0. if grip_reference is None else float(np.linalg.norm(parcel_in_tool() - grip_reference))
        peak_slip = initial_slip
        previous_slip = initial_slip
        low_slip_ticks = 0
        watch_low_slip = recover_low_slip and label == 'lift' and parcel_start is not None
        peak_non_pad_contact = None
        pad_reference = grip_pad_forces if grip_reference is not None else None
        clock = (EffortPhaseClock(dt, ticks, initial_slip_m=initial_slip, initial_pad_forces_n=pad_reference,
                                  effort_warning_ratio=.90 if payload is not None or fast_approach else .995,
                                  terminal_brake=ARM_ACCELERATION_RAD_S2 > 5. and label == 'to_pregrasp')
                 if adaptive else None)
        total_ticks = ticks if clock is None else ticks * 4 + 1
        for tick_index in range(total_ticks):
            if clock is None:
                reference, velocity_ref, acceleration_ref = sample((tick_index + 1) / ticks)
            else:
                reference, velocity_ref, acceleration_ref = clock.step(sample)
            peak_reference_acceleration = max(peak_reference_acceleration, np.max(np.abs(acceleration_ref)))
            elapsed = (tick_index + 1) * dt
            q = torch.as_tensor(reference, dtype=torch.float32)
            qd = torch.as_tensor(velocity_ref, dtype=torch.float32)
            qdd = torch.as_tensor(acceleration_ref, dtype=torch.float32)
            effort = command(q[None], qd[None], qdd[None], support_wrist=support_wrist,
                             isolate_saturation=adaptive and (label == 'to_pregrasp' or fast_approach))
            tick()
            if effort is None:
                effort = robot.data.applied_torque[0, arm_ids].cpu().numpy()
            peaks = np.maximum(peaks, np.abs(effort))
            forces = np.linalg.norm(arm_sensor.data.net_forces_w[0].cpu().numpy(), axis=-1)
            peak_contact = np.maximum(peak_contact, forces)
            target_slip = 0.
            slip_vector = None
            pad_forces = None
            if grip_reference is not None:
                slip_vector = parcel_in_tool() - grip_reference
                target_slip = float(np.linalg.norm(slip_vector))
                peak_slip = max(peak_slip, target_slip)
                # The target-filtered forces on the pads cancel their reactions on the parcel.
                non_pad = parcel_sensor.data.net_forces_w[0, 0].clone()
                pad_vectors = [sensor.data.force_matrix_w[0, 0, 0] for sensor in pad_sensors]
                for vector in pad_vectors:
                    non_pad += vector
                if clock is not None and pad_reference is not None:
                    pad_forces = [float(torch.linalg.vector_norm(vector)) for vector in pad_vectors]
                    if needs_progressive_grip(loaded) and min(pad_forces) >= STABLE_PAD_FORCE_N:
                        target = progressive_grip_target(aperture_rad())
                        if target > closing_target + .005:
                            closing_target = target
                            robot.set_joint_position_target(torch.tensor([[target]]), joint_ids=hand_ids)
                contact_n = float(torch.linalg.norm(non_pad))
                if peak_non_pad_contact is None or contact_n > peak_non_pad_contact['force_n']:
                    peak_non_pad_contact = dict(force_n=contact_n, segment_sim_s=elapsed,
                                                slip_m=target_slip, force_world_n=non_pad.tolist())
            error = measured() - reference
            max_error = float(np.max(np.abs(error)))
            if clock is not None:
                clock.observe(effort, effort_caps[0].cpu().numpy(), error, grip_slip_m=target_slip,
                              pad_forces_n=pad_forces)
            early_slip = False
            if watch_low_slip:
                eligible = (target_slip > LOW_LIFT_SLIP_M and max_error <= .10 and
                            near_feed_origin(position(), parcel_start) and
                            all(force <= 5. or name in ('rq_left_inner_finger', 'rq_right_inner_finger')
                                for name, force in zip(arm_sensor.body_names, peak_contact)))
                low_slip_ticks = low_slip_streak(low_slip_ticks, target_slip, recoverable=eligible)
                early_slip = low_lift_slip_confirmed(low_slip_ticks, dt, target_slip, previous_slip)
                previous_slip = target_slip
            unexpected = (unexpected_grip_links(arm_sensor.body_names, forces, lifting=label == 'lift',
                                                transporting=label.startswith('transport_'))
                          if grip_reference is not None else [])
            need_stop = max_error > RUNNING_TRACKING_RAD or target_slip > MAX_GRIP_SLIP_M or early_slip or bool(unexpected)
            if label == 'approach_realign':
                need_stop |= approach_realign_contact_exceeded(arm_sensor.body_names, forces)
            if need_stop:
                rotation_rad = None
                if parcel_orientation_start is not None:
                    dot = abs(float(parcel_orientation_start @ parcel.data.root_quat_w[0].cpu().numpy()))
                    rotation_rad = float(2 * np.arccos(np.clip(dot, 0., 1.)))
                trace.append(dict(stage=label, interrupted_at_sim_s=elapsed,
                                  actual_joints_rad=measured().tolist(),
                                  reference_joints_rad=reference.tolist(),
                                  max_joint_error_rad=max_error,
                                  early_low_lift_slip=early_slip,
                                  peak_reference_acceleration_rad_s2=float(peak_reference_acceleration),
                                  unexpected_grip_links=unexpected,
                                  joint_errors_rad=error.tolist(),
                                  minimum_phase_rate=None if clock is None else clock.minimum_rate,
                                  grip_warning_at_nominal_s=None if clock is None else clock.grip_warning_at_s,
                                  pad_warning_at_nominal_s=None if clock is None else clock.pad_warning_at_s,
                                  minimum_pad_force_ratio=clock.minimum_pad_force_ratio
                                  if clock is not None and pad_reference is not None else None,
                                  pad_forces_n=pad_forces,
                                  peak_parcel_non_pad_contact=peak_non_pad_contact,
                                  parcel_relative_slip_m=target_slip,
                                  initial_slip_m=initial_slip, peak_slip_m=peak_slip,
                                  parcel_relative_slip_xyz_m=None if slip_vector is None else slip_vector.tolist(),
                                  parcel_height_delta_m=None if parcel_start is None else float(
                                      position()[2] - parcel_start[2]),
                                  parcel_world_rotation_rad=rotation_rad,
                                  peak_effort_nm=peaks.tolist(),
                                  peak_contact_force_n=dict(zip(arm_sensor.body_names, peak_contact.tolist()))))
                return False
            if payload is not None:
                step_row_feed(measured(), closed_aperture, payload)
            if (on_pick_view_clear is not None and not sent_capture and payload is not None and
                    tick_index % 6 == 0 and checker.wholly_beyond_plane(
                        measured(), closed_aperture, payload, *pickup_camera_plane)):
                sent_capture = True
                on_pick_view_clear(label, elapsed)
            if clock is not None and clock.time >= clock.nominal_s:
                break
        if clock is not None and clock.time < clock.nominal_s:
            trace.append(dict(stage=label, interrupted_at_sim_s=elapsed, error='phase_timeout'))
            return False
        actual = measured()
        tracking = float(np.max(np.abs(actual - goal)))
        settle_trace = {}
        check_handoff_speed = (loaded is not None and event_handoff and label == 'to_pregrasp'
                               and ARM_ACCELERATION_RAD_S2 > 5.)
        def handoff_speed():
            return float(torch.max(torch.abs(robot.data.joint_vel[0, arm_ids]))) if check_handoff_speed else 0.

        speed = handoff_speed()
        if check_handoff_speed:
            settle_trace['pregrasp_speed_before_settle_rad_s'] = speed
        if loaded is not None and event_handoff and may_settle_pregrasp(label, tracking, speed):
            settle_trace['pregrasp_tracking_before_settle_rad'] = tracking
            core = loaded.get('approach_target_core')
            target_core = None if core is None else tuple(map(np.asarray, core))
            clearance = return_checker or checker
            baseline = return_base_checker or checker
            rejection = screen_path(return_route.direct_samples(actual, goal), aperture_rad(), None,
                                    target_core, clearance=clearance, baseline=baseline)
            if rejection is None:
                hold = torch.as_tensor(goal[None], dtype=torch.float32)
                zero = torch.zeros_like(hold)
                for step in range(1, max(1, round(PREGRASP_SETTLE_S / dt)) + 1):
                    command(hold, zero, zero, isolate_saturation=adaptive)
                    tick()
                    actual = measured()
                    tracking = float(np.max(np.abs(actual - goal)))
                    speed = handoff_speed()
                    current_forces = np.linalg.norm(arm_sensor.data.net_forces_w[0].cpu().numpy(), axis=-1)
                    peak_contact = np.maximum(peak_contact, current_forces)
                    if tracking > PREGRASP_SETTLE_ENTRY_RAD:
                        settle_trace['pregrasp_settle_interrupted'] = True
                        break
                    if tracking <= PREGRASP_TRACKING_RAD and speed <= FAST_PREGRASP_HANDOFF_SPEED_RAD_S:
                        rejection = screen_path((actual,), aperture_rad(), None, target_core,
                                                clearance=clearance, baseline=baseline)
                        break
                settle_trace['pregrasp_settle_sim_s'] = step * dt
            if rejection is not None:
                settle_trace['pregrasp_settle_rejected'] = rejection
        if check_handoff_speed:
            settle_trace['pregrasp_handoff_speed_rad_s'] = speed
        trace.append(dict(stage=label, commanded_motion_s=elapsed, stepping_wall_s=time.perf_counter() - started,
                          minimum_phase_rate=None if clock is None else clock.minimum_rate,
                          grip_warning_at_nominal_s=None if clock is None else clock.grip_warning_at_s,
                          pad_warning_at_nominal_s=None if clock is None else clock.pad_warning_at_s,
                          minimum_pad_force_ratio=clock.minimum_pad_force_ratio
                          if clock is not None and pad_reference is not None else None,
                          peak_reference_acceleration_rad_s2=float(peak_reference_acceleration),
                          max_final_joint_error_rad=tracking, start_joints_rad=start.tolist(),
                          initial_slip_m=initial_slip, peak_slip_m=peak_slip, final_slip_m=target_slip,
                          peak_parcel_non_pad_contact=peak_non_pad_contact,
                          goal_joints_rad=goal.tolist(), actual_joints_rad=actual.tolist(),
                          peak_drive_effort_estimate_nm=peaks.tolist(),
                          peak_contact_force_n=dict(zip(arm_sensor.body_names, peak_contact.tolist())),
                          **settle_trace))
        if target_before is not None:
            displacement = position() - target_before
            trace[-1]['target_displacement_world_m'] = displacement.tolist()
            trace[-1]['target_displacement_m'] = float(np.linalg.norm(displacement))
        if end_payload is not None:
            check = checker.screen(actual, aperture=closed_aperture, payload=end_payload)
            trace[-1]['lift_state_check'] = check
            return not (check['self_unresolved'] or check['world_unresolved'])
        if intermediate:
            # The running tracking/contact guards already passed. The next segment
            # must screen its entire path from this measured state, including this endpoint.
            return True
        if release_endpoint:
            check = checker.screen(actual, aperture=closed_aperture, payload=payload)
            trace[-1]['release_state_check'] = check
            return not (check['self_unresolved'] or check['world_unresolved'])
        return (tracking <= PREGRASP_TRACKING_RAD
                and speed <= FAST_PREGRASP_HANDOFF_SPEED_RAD_S
                and not settle_trace.get('pregrasp_settle_interrupted')
                and 'pregrasp_settle_rejected' not in settle_trace)

    if loaded is not None:
        from .reachability import ArmIK

        arm_kinematics = ArmIK(directory / 'er7_910_robotiq_sim.urdf')
        fk = arm_kinematics.fk
        fixture = json.loads((directory / 'asset_preflight.json').read_text())
        base_axes = np.asarray(fixture['robot_axes_world'])
        base_position = np.asarray(fixture['robot_base_m'])

        def parcel_in_tool():
            tool = fk(measured())
            return tool[:3, :3].T @ (base_axes @ (position() - base_position) - tool[:3, 3])

        relative_payload = np.asarray(loaded['tool_from_payload'])
        side_squared = np.square(loaded['estimated_payload_dimensions_m'])
        payload_inertia_per_kg = torch.as_tensor(
            np.diag((side_squared.sum() - side_squared) / 12.), dtype=torch.float32)
        feed_axes = np.asarray(fixture['feed_axes_world'])
        feed_center = np.asarray(fixture['feed_center_m'])
        feed_half = .5 * np.asarray(fixture['feed_dimensions_m'])
        payload_radius = .5 * np.linalg.norm(loaded['estimated_payload_dimensions_m'])

        def near_feed_origin(current, origin, **kwargs):
            return in_feed_recovery_band(current, origin, feed_center, feed_axes, feed_half, payload_radius,
                                         **kwargs)

        def payload_jacobian(q):
            return arm_kinematics.offset_jacobian(q, relative_payload)

    def transport(aperture, grip_reference):
        nonlocal held_mass
        payload = (np.asarray(loaded['tool_from_payload']), np.asarray(loaded['estimated_payload_dimensions_m']))
        waypoints = loaded['waypoints_rad']
        blend = None

        if adaptive_transport:
            endpoint = checker.screen(waypoints[-1], aperture=aperture, payload=payload)
            if endpoint['self_unresolved'] or endpoint['world_unresolved']:
                from .transport_probe import prepare

                planning = time.perf_counter()
                deadline = planning + .80
                target_pose = fk(row['contact_joints_rad']) @ payload[0]
                heights = (loaded['release_clearance_m'], .075,
                           .085 if loaded.get('release_height_limit_m', .09) > .09 else .065)
                reroute = dict(passed=False)
                for height in dict.fromkeys(heights):
                    if time.perf_counter() >= deadline:
                        break
                    reroute = prepare(directory, row, None, aperture, extra_obstacles, height,
                                      extended_release=True, checker=checker, deadline=deadline,
                                      measured_lift_start=(measured(), loaded['planned_lift_m']),
                                      target_estimate=(target_pose, payload[1]))
                    if reroute['passed']:
                        for key in tuple(loaded):
                            if key.startswith('transport_'):
                                del loaded[key]
                        for name in ('waypoints_rad', 'planned_release_load_pose', 'release_clearance_m'):
                            loaded[name] = reroute[name]
                        waypoints = loaded['waypoints_rad']
                        if on_release_plan_update is not None:
                            on_release_plan_update(loaded)
                        break
                chosen = reroute['passed']
                trace.append(dict(stage='release_aperture_replan', planning_wall_s=time.perf_counter() - planning,
                                  previous_endpoint=endpoint, accepted=chosen,
                                  planned_release_load_pose=loaded['planned_release_load_pose'],
                                  release_clearance_m=loaded['release_clearance_m']))
                if not chosen:
                    return 'release_aperture_path_unavailable'

        def reconnect_from_lift(goal):
            from .analytic_ik import AnalyticER7
            from .online_probe import effort_one_shot
            from .transport_blend import make_blend

            start = measured()
            pose = fk(start)
            urdf = directory / 'er7_910_robotiq_sim.urdf'
            solver = AnalyticER7(urdf)
            begin = time.perf_counter()
            screens = []
            minimum_s = loaded.get('transport_1_duration_s', 0.)
            for rise in (.035, .065, .095):
                above = pose.copy()
                above[:3, 3] += base_axes[:, 2] * rise
                solutions, valid = solver.solve(above[None], seed=start)
                for via in sorted(solutions[0, valid[0]], key=lambda q: np.linalg.norm(q - start)):
                    if np.max(np.abs(via - start)) > .30:
                        continue
                    points = [start, via, np.asarray(goal)]
                    retry = make_blend(points, dt, solver.limits.T, minimum_s=minimum_s)
                    if retry is None:
                        continue
                    _, speed_u, sample = retry
                    params = np.linspace(0., 1., max(2, 1 + int(np.ceil(speed_u / .02))))
                    if screen_path((sample(u)[0] for u in params), aperture, payload) is None:
                        effort_plan = out / 'transport_reconnect_effort_input.json'
                        request = dict(loaded, aperture_rad=aperture,
                                       reconnect_joints_rad=[q.tolist() for q in points],
                                       reconnect_minimum_s=minimum_s)
                        effort_plan.write_text(json.dumps(request, allow_nan=False) + '\n')
                        check, = (effort_screen or effort_one_shot)(urdf, path, dt, effort_plan)
                        screens.append(dict(rise_m=rise, **check))
                        if not check['passed']:
                            continue
                        trace.append(dict(stage='lift_transport_reconnect_check', planned_rise_m=rise,
                                          planning_wall_s=time.perf_counter() - begin, effort_screens=screens))
                        return make_blend(points, dt, solver.limits.T, minimum_s=check['motion_s'])
            trace.append(dict(stage='lift_transport_reconnect_check', planned_rise_m=None,
                              planning_wall_s=time.perf_counter() - begin, effort_screens=screens))
            return None

        if blend_transport and loaded.get('transport_blended_allowed', True):
            from .transport_blend import make_blend

            planning = time.perf_counter()
            limits = robot.data.joint_pos_limits[0, arm_ids].cpu().numpy()
            blend = make_blend([measured(), *waypoints], dt, limits,
                               minimum_s=loaded.get('transport_blended_duration_s', 0.))
            rejected = None
            if blend is not None:
                _, speed_u, sample = blend
                checks = np.linspace(0., 1., max(2, 1 + int(np.ceil(speed_u / .02))))
                rejected = screen_path((sample(u)[0] for u in checks), aperture, payload)
                if rejected is not None:
                    blend = None
            trace.append(dict(stage='transport_blend_check', accepted=blend is not None,
                              rejected=rejected, planning_wall_s=time.perf_counter() - planning))
        if blend is not None:
            if not arm_segment('transport_blended', waypoints[-1], payload=payload, closed_aperture=aperture,
                               grip_reference=grip_reference, release_endpoint=True, checked_blend=blend):
                return 'transport_interrupted'
        else:
            for i, goal in enumerate(waypoints):
                final_segment = i + 1 == len(waypoints)
                if not arm_segment(f'transport_{i + 1}', goal, payload=payload,
                                   closed_aperture=aperture, grip_reference=grip_reference,
                                   intermediate=not final_segment, release_endpoint=final_segment):
                    reconnect = reconnect_from_lift(goal) if i == 0 and 'rejected' in trace[-1] else None
                    if reconnect is None or not arm_segment(
                            'transport_lift_reconnect', goal, payload=payload, closed_aperture=aperture,
                            grip_reference=grip_reference, intermediate=not final_segment,
                            release_endpoint=final_segment, checked_blend=reconnect):
                        return 'transport_interrupted'
        place = fixture['placement_belt']
        axes = np.asarray(place['axes_world'])
        dims = np.asarray(place['dimensions_m'])

        def release_state(q):
            estimated = fk(q) @ payload[0]
            center = base_position + base_axes.T @ estimated[:3, 3]
            local = axes @ (center - place['center_m'])
            envelope = np.abs(axes @ base_axes.T @ estimated[:3, :3]) @ (payload[1] * .5)
            return local, local[2] - envelope[2] - dims[2] * .5, bool(
                np.all(np.abs(local[:2]) + envelope[:2] < dims[:2] / 2 - .02)), envelope

        q = measured()
        local_estimate, height, inside, envelope = release_state(q)
        height_limit = float(loaded.get('release_height_limit_m', .09))
        parked = np.asarray(loaded['planned_release_load_pose']).copy()
        parked[:3, 3] -= base_axes[:, 2] * loaded['release_clearance_m']
        arm_limits = robot.data.joint_pos_limits[0, arm_ids].cpu().numpy()

        def clears_parked(q):
            return checker.clears_open_release(q, parked, payload[1] + 2. * RELEASE_OPEN_MARGIN_M)

        def clear_release(q):
            return clears_parked(q) and release_hold_clear(checker, q, arm_limits)

        clear_to_open = not adaptive_transport or clear_release(q)
        if adaptive_transport and height < height_limit + .025 and not (
                inside and clear_to_open and .003 < height < height_limit):
            from .analytic_ik import AnalyticER7

            planned_q = np.asarray(waypoints[-1])
            planned_pose = fk(planned_q)
            nominal = min(float(loaded['release_clearance_m']), height_limit - .010)
            heights = list(dict.fromkeys([nominal, height_limit - .012, height_limit - .006]))
            solver = AnalyticER7(directory / 'er7_910_robotiq_sim.urdf')
            _, planned_height, _, _ = release_state(planned_q)
            goals = [planned_q]
            shift = None if inside else release_inset_shift(local_estimate, envelope, dims)
            planar = () if shift is None else (base_axes @ axes[:2].T @ shift,)
            for offset_xy in (*planar, np.zeros(3)):
                for target_height in heights:
                    if not np.any(offset_xy) and abs(target_height - planned_height) < .0005:
                        continue
                    corrected = planned_pose.copy()
                    corrected[:3, 3] += offset_xy + base_axes[:, 2] * (target_height - planned_height)
                    solutions, valid = solver.solve(corrected[None], seed=q)
                    for solution in sorted(solutions[0, valid[0]], key=lambda j: np.linalg.norm(j - q)):
                        if not any(np.max(np.abs(solution - other)) < 1e-5 for other in goals):
                            goals.append(solution)
            if planar:
                offset = q - planned_q
                goals.sort(key=lambda j: not release_state(j + offset)[2])
            if inside and .003 < height < height_limit and not clear_to_open:
                # Prefer a reachable correction that leaves clearance even if
                # the current tracking offset persists through the short trim.
                offset = q - planned_q
                goals.sort(key=lambda j: not clear_release(j + offset))
            tracking_offset = q - planned_q
            corrections = [(goal, False) for goal in goals]
            if not release_hold_clear(checker, q, arm_limits):
                corrections = [(goal, True) for goal in release_wrist_targets(planned_q, q, arm_limits)] + corrections
            elif not clears_parked(q):
                corrections = [(goal, True) for goal in release_tracking_targets(
                    planned_q, q, arm_limits)] + corrections
            attempts = 0
            for goal, wrist_compensated in corrections:
                delta = np.max(np.abs(goal - q))
                # A compensated target is a closed-jaw command, not an open-jaw
                # pose. The opening gate below still uses the measured endpoint.
                candidate_release = goal + tracking_offset if wrist_compensated else goal
                goal_local, goal_height, goal_inside, _ = release_state(candidate_release)
                if not (.002 < delta < .18 and np.all(candidate_release >= arm_limits[:, 0])
                        and np.all(candidate_release <= arm_limits[:, 1])
                        and goal_inside and .003 < goal_height < height_limit and clear_release(candidate_release)):
                    continue
                if screen_path(np.linspace(q, goal, 1 + int(np.ceil(delta / .02))), aperture, payload):
                    continue
                trim_stage = 'release_wrist_trim' if wrist_compensated else 'release_height_trim'
                if not arm_segment(trim_stage, goal, payload=payload, closed_aperture=aperture,
                                   grip_reference=grip_reference, release_endpoint=True):
                    return 'release_trim_interrupted'
                attempts += 1
                q = measured()
                local_estimate, height, inside, envelope = release_state(q)
                clear_to_open = clear_release(q)
                trace[-1].update(trim_attempt=attempts, measured_bottom_clearance_m=float(height),
                                 wrist_compensated=wrist_compensated,
                                 target_bottom_clearance_m=float(goal_height),
                                 target_belt_xy_m=goal_local[:2].tolist(),
                                 measured_inside_belt=inside,
                                 measured_open_clearance=bool(clear_to_open))
                if not (inside and clear_to_open and .003 < height < height_limit):
                    settle_start = time.perf_counter()
                    hold = torch.as_tensor(goal[None], dtype=torch.float32)
                    zero = torch.zeros_like(hold)
                    for settle in range(1, round(.25 / dt) + 1):
                        command(hold, zero, zero)
                        tick()
                        q = measured()
                        check = checker.screen(q, aperture=aperture, payload=payload)
                        slip = float(np.linalg.norm(parcel_in_tool() - grip_reference))
                        contact_forces = np.linalg.norm(arm_sensor.data.net_forces_w[0].cpu().numpy(), axis=-1)
                        unexpected_contact = any(force > 5. for name, force in
                                                 zip(arm_sensor.body_names, contact_forces)
                                                 if name not in ('rq_left_inner_finger', 'rq_right_inner_finger'))
                        if (check['self_unresolved'] or check['world_unresolved'] or slip > MAX_GRIP_SLIP_M
                                or np.max(np.abs(q - goal)) > RUNNING_TRACKING_RAD or unexpected_contact):
                            trace.append(dict(stage='release_trim_tracking', interrupted_at_sim_s=settle * dt,
                                              parcel_relative_slip_m=slip, collision=check,
                                              unexpected_contact=bool(unexpected_contact)))
                            return 'release_trim_interrupted'
                        step_row_feed(q, aperture, payload)
                        local_estimate, height, inside, envelope = release_state(q)
                        clear_to_open = clear_release(q)
                        if inside and clear_to_open and .003 < height < height_limit:
                            break
                    trace.append(dict(stage='release_trim_tracking', stage_sim_s=settle * dt,
                                      stepping_wall_s=time.perf_counter() - settle_start,
                                      max_final_joint_error_rad=float(np.max(np.abs(q - goal))),
                                      measured_open_clearance=bool(clear_to_open),
                                      measured_bottom_clearance_m=float(height)))
                if (inside and clear_to_open and .003 < height < height_limit) or attempts == 2:
                    break
        release_valid = inside and clear_to_open and .003 < height < height_limit
        trace.append(dict(stage='measured_release_envelope', passed=bool(release_valid),
                          bottom_clearance_m=float(height), release_height_limit_m=height_limit,
                          clears_planned_departure_obstacle=bool(not adaptive_transport or clears_parked(q)),
                          clears_open_hold=bool(not adaptive_transport or release_hold_clear(checker, q, arm_limits)),
                          open_margin_m=RELEASE_OPEN_MARGIN_M, measured_joints_rad=q.tolist(),
                          inside_belt=inside,
                          center_belt_m=local_estimate.tolist()))
        if not release_valid:
            return 'release_envelope_rejected'
        before = position()
        hold = torch.as_tensor(measured()[None], dtype=torch.float32)
        zero = torch.zeros_like(hold)
        opening_start = aperture_rad()
        release_ramp = event_handoff and needs_ramped_release(grip_pad_forces)
        if not release_ramp:
            robot.set_joint_position_target(torch.tensor([[0.]]), joint_ids=hand_ids)
        release_start = time.perf_counter()
        limit = np.asarray(place['dimensions_m'][:2]) * .5
        consecutive = 0
        on_belt = False
        settle_ticks = round(.85 / dt)
        required_belt_samples = 5
        finish_ticks = required_belt_samples - 1 if event_handoff else 0
        for step in range(1, settle_ticks + finish_ticks + 1):
            if release_ramp:
                target = finger_setpoint(opening_start, 0., step * dt)
                robot.set_joint_position_target(torch.tensor([[target]]), joint_ids=hand_ids)
            command(hold, zero, zero)
            tick()
            step_row_feed(measured(), aperture_rad(), payload)
            hand_open = aperture_rad() < .04
            if hand_open:
                held_mass = 0.
            final = position()
            local = axes @ (final - place['center_m'])
            descended = float(before[2] - final[2])
            on_belt = release_in_belt(local, limit, descended, hand_open)
            consecutive = consecutive + 1 if on_belt else 0
            if event_handoff and (consecutive >= required_belt_samples or (step >= settle_ticks and not on_belt)):
                break
        if event_handoff and consecutive < required_belt_samples:
            on_belt = False
        trace.append(dict(stage='release_and_settle', verified_on_belt=bool(on_belt),
                          final_joints_rad=measured().tolist(),
                          parcel_world_m=final.tolist(), drop_m=descended, speed_m_s=velocity(),
                          stage_sim_s=step * dt, on_belt_samples=consecutive,
                          extra_settle_sim_s=max(0, step - settle_ticks) * dt,
                          hand_open=hand_open, ramped_opening=release_ramp,
                          verification_stepping_wall_s=time.perf_counter() - release_start))
        return 'physical_delivery_verified' if on_belt else 'release_not_verified'

    def recover_slip_on_feed(origin):
        failure = trace[-1]
        if ((failure.get('parcel_relative_slip_m', 0.) <= MAX_GRIP_SLIP_M and not failure.get('early_low_lift_slip'))
                or failure.get('max_joint_error_rad', np.inf) > .10
                or any(value > 5. for name, value in failure.get('peak_contact_force_n', {}).items()
                       if name not in ('rq_left_inner_finger', 'rq_right_inner_finger'))):
            return False
        return reopen_over_feed(origin, 'low_lift_slip_recovery')

    def reopen_over_feed(origin, stage, *, max_planar_drift_m=.045):
        nonlocal held_mass
        if not near_feed_origin(position(), origin, max_planar_drift_m=max_planar_drift_m):
            trace.append(dict(stage=stage, verified_back_on_feed=False,
                              reason='not_above_source_zone',
                              feed_displacement_m=(feed_axes @ (position() - origin)).tolist()))
            return False
        q = measured()
        for opening in np.linspace(aperture_rad(), 0., 8):
            check = checker.screen(q, aperture=opening)
            if check['self_unresolved'] or check['world_unresolved']:
                trace.append(dict(stage=stage, verified_back_on_feed=False,
                                  reason='open_sweep_blocked', collision=check))
                return False
        hold = torch.as_tensor(q[None], dtype=torch.float32)
        zero = torch.zeros_like(hold)
        initial_opening = aperture_rad()
        robot.set_joint_position_target(torch.tensor([[initial_opening]]), joint_ids=hand_ids)
        stable = 0
        stop_reason = None
        max_hold_error = 0.
        for step in range(1, round(1.35 / dt) + 1):
            opening_target = finger_setpoint(initial_opening, 0., step * dt)
            robot.set_joint_position_target(torch.tensor([[opening_target]]), joint_ids=hand_ids)
            command(hold, zero, zero)
            tick()
            opened = aperture_rad() < .04
            if opened:
                held_mass = 0.
            current = position()
            belt_local = feed_axes @ (current - feed_center)
            source_offset = feed_axes @ (current - origin)
            max_hold_error = max(max_hold_error, float(np.max(np.abs(measured() - q))))
            if max_hold_error > .10:
                stop_reason = 'reopen_tracking_error'
                break
            if not near_feed_origin(current, origin, max_planar_drift_m=max_planar_drift_m):
                stop_reason = 'parcel_left_recovery_zone'
                break
            still = (opened and velocity() < .003 and abs(source_offset[2]) < .035
                     and np.all(np.abs(belt_local[:2]) + payload_radius < feed_half[:2]))
            stable = stable + 1 if still else 0
            if stable >= 5:
                break
        trace.append(dict(stage=stage, stage_sim_s=step * dt,
                          verified_back_on_feed=stable >= 5, speed_m_s=velocity(), hand_open=opened,
                          reason=stop_reason, max_hold_error_rad=max_hold_error,
                          final_joints_rad=measured().tolist(),
                          final_feed_displacement_m=source_offset.tolist()))
        return stable >= 5

    execution_start = time.perf_counter()
    initial = position()
    initial_speed = velocity()
    closing_target = CLOSED_FINGER_RAD
    reason = 'sample_not_stationary'
    if initial_speed < .003 and arm_segment('to_pregrasp', row['pregrasp_joints_rad']):
        if arm_segment('approach', row['contact_joints_rad']):
            travel = float(np.linalg.norm(position() - initial))
            if travel <= .015:
                progressive_grip = needs_progressive_grip(loaded)
                closing_target = CLOSED_FINGER_RAD
                if not progressive_grip:
                    robot.set_joint_position_target(torch.tensor([[closing_target]]), joint_ids=hand_ids)
                forces = []
                apertures = []
                stable_contact = False
                hold = torch.tensor([row['contact_joints_rad']], dtype=torch.float32)
                zero = torch.zeros_like(hold)
                close_start = time.perf_counter()
                closing_origin = position()
                close_goal = np.asarray(row['contact_joints_rad'])
                close_error = 0.
                closing_displacement = 0.
                pushed = False
                joint_errors = np.zeros(len(ARM_JOINTS))
                close_ticks = round(.6 / dt)
                max_close_ticks = close_ticks + (round(.15 / dt) if event_handoff else 0)
                for step in range(1, max_close_ticks + 1):
                    if progressive_grip:
                        closing_target = progressive_grip_target(aperture_rad())
                        robot.set_joint_position_target(torch.tensor([[closing_target]]), joint_ids=hand_ids)
                    if dynamics_control:
                        command(hold, zero, zero, support_wrist=True)
                    tick()
                    forces.append([sensor.data.force_matrix_w[0, 0, 0].cpu().numpy().copy()
                                   for sensor in pad_sensors])
                    apertures.append(aperture_rad())
                    joint_errors = measured() - close_goal
                    close_error = max(close_error, float(np.max(np.abs(joint_errors))))
                    if close_error > CLOSING_TRACKING_RAD:
                        break
                    if event_handoff:
                        closing_displacement = float(np.linalg.norm(position() - closing_origin))
                        if loaded is not None and closing_displacement > CLOSING_DISPLACEMENT_LIMIT_M:
                            pushed = True
                            break
                        stable_contact = grip_window_ready(forces, apertures)
                        if stable_contact:
                            break
                        if step >= close_ticks and not (
                                grip_window_converging(forces, apertures)
                                and closing_displacement <= .015):
                            break
                contact = bilateral_target_contact_report(forces)
                force_components = None
                if loaded is not None:
                    closing_axis_world = base_axes.T @ fk(measured())[:3, 0]
                    force_components = pad_force_components(forces[-5:], closing_axis_world)
                weak_closed_grip = event_handoff and not stable_contact and weak_at_closed_stop(forces, apertures)
                trace.append(dict(stage='contact', aperture_rad=aperture_rad(),
                                  stage_sim_s=step * dt, contact_event=bool(stable_contact),
                                  progressive_grip=progressive_grip, closing_target_rad=closing_target,
                                  target_displacement_m=float(np.linalg.norm(position() - closing_origin)),
                                  closing_displacement_guard=pushed,
                                  weak_closed_grip=weak_closed_grip,
                                  max_joint_error_rad=close_error,
                                  final_joint_errors_rad=joint_errors.tolist(),
                                  extra_settle_sim_s=max(0, step - close_ticks) * dt,
                                  final_apertures_rad=apertures[-9:],
                                  final_forces_n=np.linalg.norm(forces[-9:], axis=2).tolist(),
                                  stepping_wall_s=time.perf_counter() - close_start,
                                  bilateral=contact, pad_force_components=force_components,
                                  peak_force_n=np.linalg.norm(forces, axis=2).max(0).tolist()))
                reason = 'contact_not_settled' if contact['passed'] else 'no_bilateral_contact'
                if close_error > CLOSING_TRACKING_RAD:
                    reason = 'closing_tracking_error'
                    if (loaded is not None and recover_low_slip
                            and reopen_over_feed(closing_origin, 'closing_tracking_recovery')):
                        reason = 'closing_tracking_recovered'
                elif pushed:
                    reason = 'parcel_pushed_during_closing'
                    if recover_low_slip and reopen_over_feed(
                            closing_origin, 'closing_displacement_recovery', max_planar_drift_m=.100):
                        reason = 'closing_displacement_recovered'
                elif contact['passed'] and (not event_handoff or stable_contact):
                    grip_pad_forces = np.median(np.linalg.norm(forces[-5:], axis=2), axis=0)
                    before_lift = position()
                    reason = 'lift_path_rejected'
                    lift_goal = loaded['lift_joints_rad'] if loaded else row['pregrasp_joints_rad']
                    aperture = float(robot.data.joint_pos[0, hand_ids[0]])
                    if loaded is not None:
                        held_mass = float(np.clip(np.prod(loaded['estimated_payload_dimensions_m']) * 180.,
                                                  .15, 2.5))
                        trace[-1]['estimated_payload_mass_kg'] = held_mass
                    grip_reference = parcel_in_tool() if loaded is not None else None
                    if arm_segment('lift', lift_goal, closed_aperture=aperture,
                                   end_payload=(np.asarray(loaded['tool_from_payload']),
                                                np.asarray(loaded['estimated_payload_dimensions_m']))
                                   if loaded is not None else None,
                                   grip_reference=grip_reference):
                        dz = float(position()[2] - before_lift[2])
                        trace.append(dict(stage='lift_observation', parcel_height_delta_m=dz))
                        reason = 'lift_verified' if dz >= .025 else 'no_physical_lift'
                        if loaded is not None and reason == 'lift_verified':
                            reason = transport(aperture, grip_reference)
                    elif loaded is not None and recover_low_slip and recover_slip_on_feed(before_lift):
                        reason = 'low_lift_slip_recovered'
                elif (loaded is not None and recover_low_slip and (not contact['passed'] or weak_closed_grip)
                      and reopen_over_feed(closing_origin, 'empty_grip_recovery', max_planar_drift_m=.100)):
                    reason = 'empty_grip_recovered'
                elif (reason == 'contact_not_settled' and loaded is not None and recover_low_slip
                      and not weak_closed_grip and reopen_over_feed(closing_origin, 'unstable_grip_recovery')):
                    reason = 'unstable_grip_recovered'
            else:
                reason = 'parcel_moved_during_approach'
                trace.append(dict(stage='target_movement', displacement_m=travel))
                if (recover_low_slip and loaded is not None and loaded.get('core_opening_fallback')
                        and reopen_over_feed(initial, 'approach_displacement_recovery')):
                    reason = 'approach_displacement_recovered'
        else:
            reason = 'approach_rejected'
    elif trace:
        reason = 'pregrasp_rejected'
    report = dict(rank=rank, result=reason, initial_center_world_m=initial.tolist(),
                  initial_sample_speed_m_s=initial_speed, stages=trace,
                  dynamics_control=dynamics_control, reference_acceleration_cap_rad_s2=ARM_ACCELERATION_RAD_S2,
                  effort_caps_nm=effort_caps[0].cpu().numpy().tolist(),
                  event_handoff=event_handoff,
                  blend_transport=blend_transport,
                  execution_wall_s=time.perf_counter() - execution_start,
                  measured_stage_sim_s=sum(r.get('stage_sim_s', r.get('commanded_motion_s',
                                               r.get('interrupted_at_sim_s', 0.)))
                                           + r.get('pregrasp_settle_sim_s', 0.) for r in trace),
                  sim_joint_limits_rad=robot.data.joint_pos_limits[0, arm_ids].cpu().numpy().tolist(),
                  scope=('Single gravity-driven delivery trial; no payload latch.' if loaded else
                         'Single physical contact/lift trial; no payload latch, no transport or release.'))
    (out / 'contact_probe.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report), flush=True)
    return report
