"""Explicit simulation-only removal of the six arm's factory position bounds."""
import hashlib
import math
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

DEMO_ENV = 'GRASP_DEMO_IGNORE_ARM_POSITION_LIMITS'
# PhysX/cuRobo require finite revolute intervals. This is a numerical guard,
# not a claim about Piper's mechanical range or cable routing.
DEMO_POSITION_BOUND_RAD = 200.0 * math.pi
ARM_JOINTS = tuple(f'joint{i}' for i in range(1, 7))


def demo_enabled():
    value = os.environ.get(DEMO_ENV, '0')
    if value not in ('0', '1'):
        raise ValueError(f'{DEMO_ENV} must be 0 or 1')
    return value == '1'


def demo_urdf(source):
    """Derive a separate asset; never overwrite the factory-limited assembly."""
    source = Path(source)
    if not demo_enabled():
        return source
    contents = source.read_bytes()
    root = ET.fromstring(contents)
    for name in ARM_JOINTS:
        joint = root.find(f"joint[@name='{name}']")
        if joint is None or joint.get('type') != 'revolute':
            raise ValueError(f'Missing revolute arm joint: {name}')
        limit = joint.find('limit')
        if limit is None:
            raise ValueError(f'Missing velocity/effort limits: {name}')
        limit.set('lower', str(-DEMO_POSITION_BOUND_RAD))
        limit.set('upper', str(DEMO_POSITION_BOUND_RAD))
        # Safety-controller position bounds must not silently restore hard stops.
        safety = joint.find('safety_controller')
        if safety is not None:
            joint.remove(safety)
    data = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    if '_SIM_DEMO_' in source.stem and data == contents:
        return source
    digest = hashlib.sha256(data).hexdigest()[:16]
    destination = source.with_name(f'{source.stem}_SIM_DEMO_{digest}.urdf')
    if not destination.exists():
        with tempfile.NamedTemporaryFile(dir=source.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
        temporary.replace(destination)
    return destination


def demo_metadata():
    return dict(enabled=demo_enabled(), simulation_only=True,
        factory_arm_position_limits_disabled=demo_enabled(),
        numerical_position_bound_rad=DEMO_POSITION_BOUND_RAD if demo_enabled() else None,
        speed_acceleration_effort_limits_unchanged=True,
        warning='Demo joint range is not valid for real hardware' if demo_enabled() else None)
