"""Independent Piper + review adapter + articulated Robotiq 2F-140 assembly."""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT/'robot_assets'
VENDOR = Path('/data1/external_repos/robotiq_ros/grippers/robotiq_description')
ADAPTER = ROOT.parent/'mechanical_design/piper_robotiq_2f140_adapter_v0/exports'
MOUNT_Z = .220
ADAPTER_BODY_M = .010
COUPLING_HEIGHT_M = .0169
DEFAULT_MOUNT = 'straight'
RIGHT_ANGLE_MOUNT = 'right-angle-y-minus90'
SUPPORTED_MOUNTS = (DEFAULT_MOUNT,RIGHT_ANGLE_MOUNT)


def asset_urdf_path(mount=DEFAULT_MOUNT):
    if mount not in SUPPORTED_MOUNTS:
        raise ValueError('Unknown physical gripper mount')
    directory=ASSETS if mount==DEFAULT_MOUNT else ASSETS/'mount_variants'/mount
    return directory/'piper_robotiq_2f140.urdf'


from .grasp_demo_limits import demo_urdf
from .grasp_base_mount import mounted_urdf
GRASPGEN_DEPTH_M = .195
GRIPPER_GRASP_FORCE_CAP_N = 125.
GRIPPER_SIM_TORQUE_CAP_NM = 14.
PAD_CONTACT_RADIUS_M = .015
PAD_MIN_CONTACT_RADIUS_M = .005
DRIVE_JOINT = 'rq_finger_joint'
GRIPPER_JOINTS = [DRIVE_JOINT, 'rq_right_outer_knuckle_joint',
    'rq_left_inner_knuckle_joint', 'rq_right_inner_knuckle_joint',
    'rq_left_inner_finger_joint', 'rq_right_inner_finger_joint']
MIMIC_MULTIPLIERS = np.asarray([1., -1., -1., -1., 1., 1.])
PAD_LINKS = ('rq_left_inner_finger_pad', 'rq_right_inner_finger_pad')
PAD_BODY_LINKS = ('rq_left_inner_finger', 'rq_right_inner_finger')


def recorded_hand_configuration(values):
    """Normalize only float tail errors for one-time diagnostic initialization."""
    original=np.asarray(values,dtype=float)
    if original.shape!=(len(GRIPPER_JOINTS),) or not np.isfinite(original).all():
        raise ValueError('Expected finite recorded gripper joint configuration')
    root=ET.parse(URDF).getroot()
    limits=[root.find(f'joint[@name="{name}"]/limit') for name in GRIPPER_JOINTS]
    lower=np.asarray([float(row.get('lower')) for row in limits])
    upper=np.asarray([float(row.get('upper')) for row in limits])
    initialized=np.clip(original,lower,upper)
    change=float(np.max(abs(initialized-original)))
    if change>1e-6:
        raise ValueError('Recorded hand exceeds joint limits beyond float-tail tolerance')
    return initialized,dict(source_recorded_joints_rad=original,initialized_joints_rad=initialized,
        maximum_adjustment_rad=change,tolerance_rad=1e-6,
        scope='One-time diagnostic initialization only; runtime joint limits unchanged')


def origin_transform(node):
    t = np.eye(4)
    if node is not None:
        t[:3, 3] = np.fromstring(node.get('xyz', '0 0 0'), sep=' ')
        t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(node.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return t


def link_poses(root, joints=None):
    values = dict(joints or {})
    children = {j.find('child').get('link') for j in root.findall('joint')}
    bases = {n.get('name') for n in root.findall('link')} - children
    if len(bases) != 1:
        raise ValueError(f'Expected one rooted robot, got {bases}')
    poses = {next(iter(bases)): np.eye(4)}
    pending = list(root.findall('joint'))
    while pending:
        progress = False
        for joint in pending[:]:
            parent = joint.find('parent').get('link')
            if parent not in poses:
                continue
            t = origin_transform(joint.find('origin'))
            mimic = joint.find('mimic')
            value = values.get(joint.get('name'), 0.)
            if mimic is not None:
                value = values.get(mimic.get('joint'), 0.)*float(mimic.get('multiplier', 1.))+float(mimic.get('offset', 0.))
            if joint.get('type') in ('revolute', 'continuous'):
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                rotation = np.eye(4); rotation[:3, :3] = Rotation.from_rotvec(axis*value).as_matrix()
                t = t@rotation
            poses[joint.find('child').get('link')] = poses[parent]@t
            pending.remove(joint); progress = True
        if not progress:
            raise ValueError('URDF joint tree is disconnected')
    return poses


def flange_yaw_urdf(source):
    """Rotate only the straight hand about flange +Z, with a matching TCP map."""
    angle=os.environ.get('GRASP_FLANGE_YAW_DEG','0')
    if angle=='0':return Path(source)
    if angle!='90':raise ValueError('GRASP_FLANGE_YAW_DEG must be 0 or 90')
    source=Path(source)
    manifest=json.loads((source.parent/'assembly_manifest.json').read_text())
    if manifest.get('mount_configuration','straight')!='straight':
        raise ValueError('Flange yaw requires the coaxial straight tool mount')
    root=ET.parse(source).getroot()
    joint=root.find('joint[@name="rq_robotiq_base_joint"]')
    origin=joint.find('origin')
    current=origin_transform(origin)
    # Rotate around the flange normal in the coaxial coupling frame. The
    # adapter/coupling geometry and hand's learned local frame stay unchanged.
    rotation=Rotation.from_euler('z',math.pi/2).as_matrix()@current[:3,:3]
    origin.set('rpy',' '.join(map(str,Rotation.from_matrix(rotation).as_euler('xyz'))))
    directory=source.parent/'tool_yaw_variants'/'plus90'
    directory.mkdir(parents=True,exist_ok=True)
    destination=directory/source.name
    data=ET.tostring(root,encoding='utf-8',xml_declaration=True)
    if not destination.exists() or destination.read_bytes()!=data:destination.write_bytes(data)
    poses=link_poses(root)
    manifest.update(robot_urdf=str(destination),flange_yaw_delta_deg=90.,
        flange_yaw_source_urdf=str(source),
        flange_to_graspgen_base=(np.linalg.inv(poses['link6'])@poses['graspgen_base']).tolist())
    encoded=json.dumps(manifest,indent=2)+'\n'
    path=directory/'assembly_manifest.json'
    if not path.exists() or path.read_text()!=encoded:path.write_text(encoded)
    return destination


URDF = demo_urdf(mounted_urdf(flange_yaw_urdf(
    asset_urdf_path(os.environ.get('GRASP_TOOL_MOUNT',DEFAULT_MOUNT)))))


@lru_cache(maxsize=1)
def jaw_force_geometry():
    root=ET.parse(URDF).getroot();angles=np.linspace(0.,.7,128);gaps=[]
    for angle in angles:
        frames=link_poses(root,{DRIVE_JOINT:angle})
        gaps.append(np.linalg.norm(frames[PAD_LINKS[0]][:3,3]-frames[PAD_LINKS[1]][:3,3])-.0075)
    return angles,np.gradient(gaps,angles)


@lru_cache(maxsize=2)
def _force_model_parameters(force_model):
    if force_model=='legacy-combined':
        return .5,GRIPPER_SIM_TORQUE_CAP_NM
    if force_model=='catalog-per-jaw':
        _,derivative=jaw_force_geometry()
        return 1.,GRIPPER_GRASP_FORCE_CAP_N*float(np.max(abs(derivative)))
    raise ValueError('Unknown gripper force model')


def grasp_force_profile(force_model='legacy-combined'):
    multiplier,limit=_force_model_parameters(force_model)
    return dict(model=force_model,force_semantics='per_jaw' if multiplier==1. else 'two_jaw_sum',
        maximum_requested_force_n=125.,minimum_requested_force_n=10. if multiplier==1. else 0.,
        maximum_two_jaw_sum_n=250. if multiplier==1. else 125.,
        virtual_joint_torque_limit_nm=limit,virtual_work_multiplier=multiplier,
        motor_shaft_torque_rating_verified=False,
        torque_scope='URDF generalized finger joint, not manufacturer motor-shaft torque',
        runtime_overrides_legacy_urdf_effort=force_model=='catalog-per-jaw')


def grasp_force_torque_limit(angle,requested_force_n=GRIPPER_GRASP_FORCE_CAP_N,force_model='legacy-combined'):
    multiplier,limit=_force_model_parameters(force_model)
    if not np.isfinite(angle):
        raise ValueError('Gripper angle must be finite')
    if not np.isfinite(requested_force_n) or not 0.<requested_force_n<=GRIPPER_GRASP_FORCE_CAP_N:
        raise ValueError('Requested hand force must remain within the existing125N ceiling')
    if force_model=='catalog-per-jaw' and requested_force_n<10.:
        raise ValueError('Catalogue per-jaw request must be at least10N')
    angles,derivative=jaw_force_geometry()
    return min(limit,multiplier*requested_force_n*abs(float(np.interp(angle,angles,derivative))))


def configure_pad_contacts(stage,robot_path):
    from pxr import Usd,UsdPhysics,PhysxSchema
    colliders=[]
    for body in PAD_BODY_LINKS:
        # The pinned importer instances collision branches even when its
        # generic converter setting says otherwise. Only edit these two.
        branch=stage.GetPrimAtPath(f'{robot_path}/{body}/collisions')
        if not branch.IsValid():
            raise RuntimeError(f'Missing pad collision branch: {body}')
        branch.SetInstanceable(False)
        colliders.extend(prim for prim in Usd.PrimRange(branch) if prim.HasAPI(UsdPhysics.CollisionAPI))
    # Fixed-joint merging renames each source pad box to mesh_1/box. The
    # other collider on each body is the source STL mesh, not a pad.
    pads=[prim for prim in colliders if prim.GetTypeName()=='Cube']
    if len(pads)!=2:
        raise RuntimeError('Expected two editable pad colliders; found '+str(
            [str(prim.GetPath()) for prim in colliders]))
    records=[]
    for prim in pads:
        api=PhysxSchema.PhysxCollisionAPI.Apply(prim)
        api.CreateTorsionalPatchRadiusAttr(PAD_CONTACT_RADIUS_M)
        api.CreateMinTorsionalPatchRadiusAttr(PAD_MIN_CONTACT_RADIUS_M)
        records.append(dict(prim=str(prim.GetPath()),torsional_patch_radius_m=PAD_CONTACT_RADIUS_M,
            min_torsional_patch_radius_m=PAD_MIN_CONTACT_RADIUS_M,source='Finite silicone-pad contact area simulation assumption',
            real_hardware_contact_calibrated=False))
    return records


def fixed(root, name, parent, child, xyz, rpy=(0, 0, 0)):
    joint = ET.SubElement(root, 'joint', name=name, type='fixed')
    ET.SubElement(joint, 'parent', link=parent); ET.SubElement(joint, 'child', link=child)
    ET.SubElement(joint, 'origin', xyz=' '.join(map(str, xyz)), rpy=' '.join(map(str, rpy)))


def inertial(link, mass, center, matrix):
    n = ET.SubElement(link, 'inertial')
    ET.SubElement(n, 'origin', xyz=' '.join(map(str, center)), rpy='0 0 0')
    ET.SubElement(n, 'mass', value=str(mass))
    ET.SubElement(n, 'inertia', **{name:str(matrix[i,j]) for name,i,j in (
        ('ixx',0,0),('ixy',0,1),('ixz',0,2),('iyy',1,1),('iyz',1,2),('izz',2,2))})


def build(mount=None):
    import trimesh
    import xacro
    mount=mount or os.environ.get('GRASP_TOOL_MOUNT',DEFAULT_MOUNT)
    if mount not in SUPPORTED_MOUNTS:
        raise ValueError('Unknown physical gripper mount')
    destination=asset_urdf_path(mount)
    destination.parent.mkdir(parents=True,exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    vendor = ASSETS/'robotiq_description'
    if not vendor.exists():
        shutil.copytree(VENDOR, vendor, ignore=shutil.ignore_patterns('__pycache__'))
        for path in (vendor/'urdf').glob('*.xacro'):
            path.write_text(path.read_text().replace('$(find robotiq_description)', str(vendor)))
    adapter = ASSETS/'adapter_m.stl'
    if not adapter.exists():
        shutil.copy2(ADAPTER/'adapter_m.stl', adapter)
    assembly = ET.Element('robot', name='piper_robotiq_2f140')
    base_frame=ET.SubElement(assembly, 'link', name='base_footprint')
    inertial(base_frame,1e-6,(0,0,0),np.diag([1e-9]*3))
    source = ET.parse(ROOT/'piper_urdf/source/piper_girpper_D435.urdf').getroot()
    for child in source:
        if child.tag == 'link' and child.get('name') in {'base_link', *(f'link{i}' for i in range(1, 7))}:
            link = deepcopy(child)
            mesh_path = (ROOT/'piper_urdf/source/meshes'/f'{link.get("name")}.stl').resolve().as_uri()
            for mesh in link.iter('mesh'):
                mesh.set('filename', mesh_path)
            assembly.append(link)
        elif child.tag == 'joint' and child.get('name') in {f'joint{i}' for i in range(1, 7)}:
            joint = deepcopy(child); joint.find('limit').set('effort', '16.0')
            assembly.append(joint)
    fixed(assembly, 'piper_mount_joint', 'base_footprint', 'base_link', (0, 0, MOUNT_Z))
    link = ET.SubElement(assembly, 'link', name='adapter_link')
    if mount=='straight':
        mesh = trimesh.load_mesh(adapter)
        mass = json.loads((ADAPTER/'validation_report.json').read_text())['estimated_plate_mass_kg']
        adapter_boxes=[]
        coupling_position=(0,0,ADAPTER_BODY_M);coupling_rpy=(0,0,0)
    else:
        # A real two-plate bracket envelope, not a rotation of model predictions.
        # Separate collision boxes retain the open inside corner in PhysX.
        adapter_boxes=[((.075,.070,.006),(.0025,0,.003)),
                       ((.006,.070,.070),(.037,0,.041))]
        pieces=[]
        for size,center in adapter_boxes:
            part=trimesh.creation.box(size);part.apply_translation(center);pieces.append(part)
        mesh=trimesh.util.concatenate(pieces)
        mass=mesh.volume*2700.
        coupling_position=(.040,0,.041);coupling_rpy=(0,math.pi/2,0)
    inertia = mesh.moment_inertia*(mass/mesh.volume)
    inertial(link, mass, mesh.center_mass, inertia)
    for kind in ('visual', 'collision'):
        for shape in adapter_boxes or [None]:
            n = ET.SubElement(link, kind)
            g = ET.SubElement(n, 'geometry')
            if shape is None:
                ET.SubElement(g, 'mesh', filename=adapter.as_uri())
            else:
                size,center=shape
                ET.SubElement(n,'origin',xyz=' '.join(map(str,center)),rpy='0 0 0')
                ET.SubElement(g,'box',size=' '.join(map(str,size)))
            if kind == 'visual':
                material = ET.SubElement(n, 'material', name='adapter_teal')
                ET.SubElement(material, 'color', rgba='0.15 0.55 0.61 1')
    fixed(assembly, 'adapter_fixed', 'link6', 'adapter_link', (0, 0, 0))
    coupling = ET.SubElement(assembly, 'link', name='coupling_link')
    inertial(coupling, .10, (0, 0, COUPLING_HEIGHT_M/2), np.diag([.00004, .00004, .00007]))
    for kind in ('visual', 'collision'):
        n = ET.SubElement(coupling, kind)
        ET.SubElement(n, 'origin', xyz=f'0 0 {COUPLING_HEIGHT_M/2}')
        geometry = ET.SubElement(n, 'geometry')
        ET.SubElement(geometry, 'cylinder', radius='.0375', length=str(COUPLING_HEIGHT_M))
    fixed(assembly, 'coupling_fixed', 'adapter_link', 'coupling_link',coupling_position,coupling_rpy)
    wrapper = f'''<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="rq">
    <xacro:include filename="{vendor}/urdf/robotiq_2f_140_macro.urdf.xacro"/>
    <link name="coupling_link"/>
    <xacro:robotiq_gripper name="robotiq140" prefix="rq_" parent="coupling_link" include_ros2_control="false">
      <origin xyz="0 0 {COUPLING_HEIGHT_M}" rpy="0 0 0"/>
    </xacro:robotiq_gripper></robot>'''
    xml = xacro.parse(wrapper)
    xacro.process_doc(xml)
    gripper = ET.fromstring(xml.toxml())
    # The public URDF link masses do not sum to the catalogue's ~1 kg tool.
    # Match the nominal assembly mass; distribution remains an explicit
    # modelling assumption until identified CAD/measurement is available.
    hand_links=[n for n in gripper if n.tag=='link' and n.get('name')!='coupling_link']
    for n in hand_links:
        if n.find('inertial') is None:
            inertial(n, .005, (0,0,0), np.diag([1e-6]*3))
    source_hand_mass=sum(float(n.find('inertial/mass').get('value')) for n in hand_links)
    hand_mass_scale=.90/source_hand_mass
    for n in hand_links:
        n.find('inertial/mass').set('value',str(float(n.find('inertial/mass').get('value'))*hand_mass_scale))
        tensor=n.find('inertial/inertia')
        for key in tensor.attrib:
            tensor.set(key,str(float(tensor.get(key))*hand_mass_scale))
    for child in gripper:
        if child.tag == 'link' and child.get('name') == 'coupling_link':
            continue
        for node in child.iter('mesh'):
            name = node.get('filename')
            if name.startswith('package://robotiq_description/'):
                node.set('filename', (vendor/name.removeprefix('package://robotiq_description/')).as_uri())
        if child.tag == 'joint' and child.find('limit') is not None:
            # Example URDF's 1000 Nm is not a physical gripper specification.
            child.find('limit').set('effort', str(GRIPPER_SIM_TORQUE_CAP_NM))
            child.find('limit').set('velocity', '2.0')
        if child.tag == 'link' and child.find('inertial') is None:
            inertial(child, .005, (0,0,0), np.diag([1e-6]*3))
        assembly.append(child)
    # GraspGen predicts the gripper BASE frame, not a suction contact point.
    base_frame=ET.SubElement(assembly, 'link', name='graspgen_base')
    inertial(base_frame,1e-6,(0,0,0),np.diag([1e-9]*3))
    fixed(assembly, 'graspgen_base_fixed', 'rq_robotiq_140_base_link', 'graspgen_base',
          (0,0,0), (0,0,math.pi/2))
    tcp_frame=ET.SubElement(assembly, 'link', name='grasp_tcp')
    inertial(tcp_frame,1e-6,(0,0,0),np.diag([1e-9]*3))
    fixed(assembly, 'grasp_tcp_fixed', 'graspgen_base', 'grasp_tcp', (0,0,GRASPGEN_DEPTH_M))
    ET.indent(assembly)
    ET.ElementTree(assembly).write(destination, encoding='utf-8', xml_declaration=True)
    poses = link_poses(assembly)
    pad = [poses[n][:3,3] for n in PAD_LINKS]
    local_pads = [(np.linalg.inv(poses['graspgen_base'])@np.r_[x,1.])[:3] for x in pad]
    assert abs(local_pads[0][1]-local_pads[1][1]) < 1e-8
    assert abs(local_pads[0][2]-local_pads[1][2]) < 1e-8
    opening = float(np.linalg.norm(pad[0]-pad[1]))
    report = dict(robot_urdf=str(destination), arm_source='pinned Piper arm joints/meshes; no suction tool',
        mount_configuration=mount,
        adapter_source=str(ADAPTER) if mount=='straight' else 'parameterized_two_plate_right_angle_envelope',
        adapter_mass_kg=mass, adapter_cad_status='DRAFT_NOT_HARDWARE_APPROVED',
        adapter_density_kg_m3=2700. if adapter_boxes else None,
        adapter_geometry_verified=False,adapter_boxes_m=adapter_boxes,
        coupling_geometry='simplified envelope', coupling_mass_kg=.10,
        coupling_mass_verified=False, gripper_source_commit='be8aa38abb2f84e85adb9d6862092b9dfc0124c5',
        gripper_including_coupling_nominal_mass_kg=1.,hand_mass_kg=.9,
        source_hand_mass_kg=source_hand_mass,hand_inertia_uniform_scale=hand_mass_scale,
        mass_distribution_verified=False,
        graspgen_source_commit='2dd8852e1be60f5f9d277fafcc621835cdf59110',
        mount_height_m=MOUNT_Z, finger_joint=DRIVE_JOINT,
        finger_motor_torque_assumption_nm=GRIPPER_SIM_TORQUE_CAP_NM,
        grasp_force_cap_n=GRIPPER_GRASP_FORCE_CAP_N,
        force_control_note='Simulation virtual-work cap; 125 N conservatively interpreted as combined jaw force; not a measured motor rating',
        source_example_1000nm_not_used=True, pad_links=list(PAD_LINKS), pad_center_open_separation_m=opening,
        flange_to_graspgen_base=(np.linalg.inv(poses['link6'])@poses['graspgen_base']).tolist(),
        graspgen_to_tcp=(np.linalg.inv(poses['graspgen_base'])@poses['grasp_tcp']).tolist(),
        pad_centers_graspgen_frame_m=[x.tolist() for x in local_pads],
        surface_gripper=False, hidden_attachment_constraint=False,
        hardware_fit_and_load_not_approved=True)
    assert not any('suction' in n.get('name','').lower() for n in assembly)
    assert len([j for j in assembly.findall('joint') if j.get('name') in GRIPPER_JOINTS]) == 6
    assert len({link.get('name') for link in assembly.findall('link')}) == len(assembly.findall('link'))
    (destination.parent/'assembly_manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    return destination


def ensure_piper_grasp_urdf():
    if not URDF.exists():
        raise FileNotFoundError('Build the independent gripper asset with graspgen Python first: '
                                'python -m isaaclab_pipeline.grasp_asset')
    expected=os.environ.get('GRASP_TOOL_MOUNT',DEFAULT_MOUNT)
    manifest=json.loads((URDF.parent/'assembly_manifest.json').read_text())
    if manifest.get('mount_configuration','straight')!=expected:
        raise ValueError('Stale gripper asset for selected mount; rebuild with python -m isaaclab_pipeline.grasp_asset')
    return URDF


def configure_mimic_constraints(stage, robot_path):
    """Author actual PhysX gearing; do not leave the passive finger joints free."""
    from pxr import PhysxSchema, Sdf
    joints = {prim.GetName(): prim for prim in stage.Traverse()
              if str(prim.GetPath()).startswith(robot_path+'/')
              and prim.GetTypeName() == 'PhysicsRevoluteJoint'}
    drive = joints[DRIVE_JOINT]
    records = []
    for name, multiplier in zip(GRIPPER_JOINTS[1:], MIMIC_MULTIPLIERS[1:]):
        prim = joints[name]
        axis = 'rot'+str(prim.GetAttribute('physics:axis').Get())
        reference_axis = 'rot'+str(drive.GetAttribute('physics:axis').Get())
        previous_schemas=list(prim.GetAppliedSchemas())
        api = PhysxSchema.PhysxMimicJointAPI.Apply(prim, axis)
        api.CreateReferenceJointRel().SetTargets([Sdf.Path(drive.GetPath())])
        api.CreateReferenceJointAxisAttr().Set(reference_axis)
        api.CreateGearingAttr().Set(float(-multiplier))
        api.CreateOffsetAttr().Set(0.)
        records.append(dict(joint=name, reference=DRIVE_JOINT, gearing=float(-multiplier),
                            prior_schemas=previous_schemas,axis=axis))
    return records


def verify_articulation_solver(stage,root,velocity_iterations):
    from pxr import Usd,UsdPhysics,PhysxSchema,UsdGeom
    prims=[prim for prim in Usd.PrimRange(stage.GetPrimAtPath(root))
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(prims)!=1:raise ValueError('Expected exactly one native robot articulation')
    api=PhysxSchema.PhysxArticulationAPI(prims[0])
    position=int(api.GetSolverPositionIterationCountAttr().Get())
    velocity=int(api.GetSolverVelocityIterationCountAttr().Get())
    if position!=64 or velocity!=velocity_iterations:
        raise ValueError('Actual native solver iterations differ from requested values')
    meters=float(UsdGeom.GetStageMetersPerUnit(stage))
    if not np.isclose(meters,1.,rtol=0.,atol=1.e-9):
        raise ValueError('Grasp dynamics and RGB-D pipeline require a metre-unit physics stage')
    return dict(prim=str(prims[0].GetPath()),position_iterations=position,velocity_iterations=velocity,
        stage_meters_per_unit=meters,
        scope='Numerical TGS iteration experiment; force, velocity, acceleration and collision limits unchanged')


def physical_pad_collision_boxes(robot):
    """Recover actual pad boxes from measured merged-body poses and source URDF."""
    ids=robot.find_bodies(list(PAD_BODY_LINKS),preserve_order=True)[0]
    positions=robot.data.body_pos_w[0,ids].cpu().numpy()
    quats=robot.data.body_quat_w[0,ids].cpu().numpy()
    rotations=Rotation.from_quat(quats[:,[1,2,3,0]]).as_matrix()
    root=ET.parse(URDF).getroot()
    frames=[];half_extents=[]
    for index,side in enumerate(('left','right')):
        body=np.eye(4);body[:3,:3]=rotations[index];body[:3,3]=positions[index]
        joint=origin_transform(root.find(f'joint[@name="rq_{side}_inner_finger_pad_joint"]/origin'))
        collision=root.find(f'link[@name="rq_{side}_inner_finger_pad"]/collision')
        frames.append(body@joint@origin_transform(collision.find('origin')))
        half_extents.append(np.fromstring(collision.find('geometry/box').get('size'),sep=' ')/2)
    return np.asarray(frames),np.asarray(half_extents)


def physical_pad_centers(robot):
    return physical_pad_collision_boxes(robot)[0][:,:3,3]


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mount',choices=SUPPORTED_MOUNTS,default=None)
    build(parser.parse_args().mount)
