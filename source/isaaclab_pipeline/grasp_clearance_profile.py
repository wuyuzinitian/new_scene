"""Explicit simulation clearance experiments; never change actuator limits."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GraspClearanceProfile:
    name: str
    sphere_buffer_m: float
    target_gap_m: float
    exit_gap_m: float

    def report(self):
        return dict(asdict(self), simulation_only=True, hardware_validated=False,
                    collision_checks_enabled=True, actuator_limits_unchanged=True)


def clearance_profile(name='strict'):
    if name == 'strict':
        return GraspClearanceProfile(name, .003, .0005, .005)
    if name == 'simulation-relaxed':
        return GraspClearanceProfile(name, .0001, .0001, .0005)
    if name == 'simulation-zero-gap':
        return GraspClearanceProfile(name, 0., 0., 0.)
    raise ValueError(f'Unknown grasp clearance profile: {name}')


def source_gap(refiner):
    policy = getattr(refiner, 'clearance_profile', clearance_profile())
    return max(policy.sphere_buffer_m, refiner.neighbor_gap_m)


def exit_gap(refiner, requested):
    policy = getattr(refiner, 'clearance_profile', clearance_profile())
    return min(requested, policy.exit_gap_m) if policy.name in ('simulation-relaxed','simulation-zero-gap') else requested
