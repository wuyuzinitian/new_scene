"""Offline evidence audit; partial task runs never certify eight-item closure."""
import argparse
import json
from pathlib import Path
import numpy as np
from .grasp_contact import friction_contact_diagnostic
from .grasp_materials import sensed_finger_friction_bound
from .piper_asset import PIPER_ARM_JOINT_NAMES
from .grasp_limits import LEGACY_GRASP_WIDTH_M,validate_grasp_width


def landing_contact_evidence_errors(record):
    try:
        samples=np.asarray(record['landing_support_samples_time_xyz'],dtype=float)
        if record.get('landing_contact_source')!='physx_parcel_to_main_belt_contact':
            return ['Missing physical main-belt contact source']
        if (samples.shape!=(3,4) or not np.isfinite(samples).all() or
                not np.all(samples[:,3]>.1) or
                not np.all((np.diff(samples[:,0])>0.)&(np.diff(samples[:,0])<=.011)) or
                abs(samples[-1,0]-float(record['landing_sim_s']))>1e-6):
            return ['Invalid measured main-belt support samples']
    except (KeyError,TypeError,ValueError) as error:
        return [f'Incomplete physical belt landing evidence: {error}']
    return []


def planning_boundary_matches(expected,observed):
    expected=np.asarray(expected,dtype=np.float64);observed=np.asarray(observed,dtype=np.float64)
    if (expected.shape!=(6,) or observed.shape!=(6,) or
            not np.isfinite(expected).all() or not np.isfinite(observed).all()):
        return False
    # Pinned cuRobo rounds its JointState through float32 before returning
    # float64 interpolation sources. Accept exactly that conversion, not drift.
    return bool(np.array_equal(expected,observed) or
        np.array_equal(expected.astype(np.float32).astype(np.float64),observed))


def loaded_preflight_evidence_errors(directory,choice):
    directory=Path(directory)
    try:
        path=directory/'loaded_transfer_preflight.json'
        if Path(choice['loaded_transfer_preflight']).resolve()!=path.resolve():
            return ['Selected loaded preflight belongs to a different cycle']
        report=json.loads(path.read_text())
        if (any(report.get(key) is not True for key in ('passed','prediction_only',
                'checked_before_physical_grip','lift_checked','transport_checked')) or
                report.get('target')!=choice['target']['name'] or
                report.get('lift_collision_proof',{}).get('passed') is not True):
            return ['Missing complete predicted lift/transport collision evidence']
        with np.load(directory/'loaded_transfer_preflight.npz',allow_pickle=False) as data:
            lift=data['lift_positions'];transport=data['transport_positions']
            if (any(rows.ndim!=2 or len(rows)<2 or rows.shape[1]!=6 or not np.isfinite(rows).all()
                    for rows in (lift,transport)) or
                    tuple(data['joint_names'].tolist())!=tuple(PIPER_ARM_JOINT_NAMES) or
                    not planning_boundary_matches(lift[-1],transport[0])):
                return ['Predicted loaded source curves are invalid or disconnected']
            start=np.asarray(report['start_joints_rad'],dtype=float)
            with np.load(directory/'contact_plan.npz',allow_pickle=False) as executed:
                contact=executed['source']
            if (start.shape!=(6,) or not np.isfinite(start).all() or
                    contact.ndim!=2 or not len(contact) or contact.shape[1]!=6 or
                    not planning_boundary_matches(start,lift[0]) or
                    not planning_boundary_matches(start,contact[-1])):
                return ['Predicted transfer does not bind the executed contact endpoint']
        opening=json.loads((directory/'preflight_release_opening_sweep.json').read_text())
        routes=json.loads((directory/'preflight_transport_alternatives.json').read_text())
        if (opening.get('world_and_self_checked') is not True or opening.get('retained_goals',0)<1 or
                not any(row.get('passed') is True and row.get('timing_passed') is True for row in routes)):
            return ['Missing timed transport or release-opening preflight evidence']
    except (OSError,KeyError,TypeError,ValueError,IndexError) as error:
        return [f'Incomplete loaded preflight evidence: {error}']
    return []


def cone_preload_evidence_errors(closure,control,materials,parcel_material=None):
    """Recompute experimental preload eligibility from raw selected-body samples."""
    try:
        geometry=closure['preload_contact']['friction_geometry']
        coefficient=float(geometry['coefficient_assumption'])
        if len(materials)!=2 or len({m['prim'] for m in materials})!=2:
            return ['Missing distinct pad material evidence']
        material_mu=np.asarray([[float(m['static_friction']),float(m['dynamic_friction'])] for m in materials])
        if not np.isfinite(material_mu).all() or np.min(material_mu)<=0.:
            return ['Invalid pad material coefficient']
        bound=float(np.min(material_mu))
        if parcel_material is not None:
            bound=sensed_finger_friction_bound(parcel_material,materials)
        if not np.isfinite(bound) or not np.isfinite(coefficient) or not 0.<coefficient<=bound+1e-6:
            return ['Friction coefficient exceeds recorded pad material']
        if (control.get('accepted') is not True or control.get('contact_policy')!='friction-cone' or
                closure['preload_contact'].get('passed') is not True or control.get('hold_force_n')!=125.):
            return ['Missing accepted friction-cone preload control']
        samples=control['trace'][-3:]
        if len(samples)!=3:
            return ['Missing three holding-force contact samples']
        times=np.asarray([s['time_s'] for s in samples],dtype=float)
        if not np.isfinite(times).all() or not np.all((np.diff(times)>0.)&(np.diff(times)<=.011)):
            return ['Invalid holding-force sample timing']
        for sample in samples:
            if sample['requested_force_n']!=125.:
                return ['Preload sample was not taken at holding force']
            report=friction_contact_diagnostic(sample['forces_w'],sample['friction_forces_world_n'],
                sample['contact_positions_world_m'],coefficient)
            if not report.get('available') or not report['point_friction_antipodal_possible']:
                return ['Raw contact geometry does not satisfy friction cones']
        history=np.asarray(closure['target_only_force_history_w'],dtype=float)
        if (history.ndim!=3 or history.shape[1:]!=(2,3) or len(history)<3 or
                not np.isfinite(history).all() or not np.allclose(history[-3:],
                    np.asarray([s['forces_w'] for s in samples]),rtol=0.,atol=1e-6)):
            return ['Closure and raw control force evidence differ']
    except (KeyError,TypeError,ValueError,IndexError) as error:
        return [f'Incomplete friction-cone preload evidence: {error}']
    return []


def validate_run(directory,expected_picks=8,scene_parcels=8):
    directory=Path(directory);errors=[]
    def read(path):
        try:
            return json.loads((directory/path).read_text())
        except (OSError,ValueError) as error:
            errors.append(f'{path}: {error}');return {}
    summary=read('run_summary.json');smoke=read('scene_smoke.json')
    try:
        maximum_width=validate_grasp_width(smoke.get('max_grasp_width_m',LEGACY_GRASP_WIDTH_M))
    except (TypeError,ValueError):
        maximum_width=LEGACY_GRASP_WIDTH_M
        errors.append('Invalid recorded aperture limit')
    if summary.get('task_closed_loop') is not True:
        errors.append('Task did not report success')
    if summary.get('requested_picks')!=expected_picks or summary.get('scene_parcel_count')!=scene_parcels:
        errors.append('Requested/scene counts do not match audit scope')
    rows=summary.get('picks',[])
    if len(rows)!=expected_picks or len({r.get('target') for r in rows})!=expected_picks:
        errors.append('Missing or duplicated selected parcels')
    if not summary.get('physical_grip_only') or summary.get('h5_used') is not False or summary.get('suction_used') is not False:
        errors.append('Missing physical-grip/no-h5/no-suction declarations')
    if smoke.get('parcel_count')!=scene_parcels or smoke.get('surface_gripper_prims')!=[]:
        errors.append('Scene identity or forbidden attachment audit failed')
    if abs(smoke.get('urdf_mass_kg',0)-smoke.get('physx_mass_kg',100))>.01:
        errors.append('Physical robot and timing-model mass differ')
    deliveries=summary.get('conveyor_deliveries',[])
    for delivery in deliveries:
        errors.extend(f"delivery {delivery.get('index')}: {error}" for error in landing_contact_evidence_errors(delivery))
    if summary.get('conveyor_failures'):
        errors.append('One or more released parcels failed physical belt landing')
    if len(deliveries)!=expected_picks or len({r.get('index') for r in deliveries})!=expected_picks:
        errors.append('Missing or duplicated downstream delivery proof')
    for row in rows:
        cycle=row.get('cycle',-1);attempt=row.get('attempt',0)
        path=Path(f'cycle_{cycle:03d}'+(f'_attempt_{attempt:02d}' if attempt else ''))
        if row.get('status')!='released_on_conveyor':
            errors.append(f'{path}: not successfully released');continue
        closure=read(path/'closure.json');lift=read(path/'physical_lift.json')
        release=read(path/'release_contact.json');choice=read(path/'selected_grasp.json')
        errors.extend(f'{path}: {error}' for error in loaded_preflight_evidence_errors(directory/path,choice))
        policy=closure.get('contact_policy','opposed-normal')
        if policy=='friction-cone':
            control=read(path/'closure_control.json');materials=read('pad_material_bindings.json')
            errors.extend(f'{path}: {error}' for error in cone_preload_evidence_errors(
                closure,control,materials,read('contact_material.json')))
        elif policy!='opposed-normal':
            errors.append(f'{path}: unknown contact policy')
        elif not closure.get('opposing_contact',{}).get('passed'):
            errors.append(f'{path}: no opposing selected-parcel contact proof')
        if not 0<=closure.get('actual_net_aperture_m',float('inf'))<=maximum_width+.000001:
            errors.append(f'{path}: recorded {maximum_width*1000:g}mm aperture limit exceeded')
        rise=lift.get('rise_m',0)
        if not np.isfinite(rise) or rise<.10 or lift.get('physx_attachment_constraint_used') is not False:
            errors.append(f'{path}: no real100mm lift/no-attachment proof')
        forces=np.asarray(release.get('target_force_history_w',[]))
        if forces.ndim!=3 or len(forces)==0 or forces.shape[1:]!=(2,3) or not np.isfinite(forces).all() or np.linalg.norm(forces[-5:],axis=-1).max()>.5:
            errors.append(f'{path}: no clear-fingers release proof')
        stages=['lift',*lift.get('additional_lift_stages',[]),'transport']
        recorded_extra={p.name.removesuffix('_hold_trace.npz') for p in (directory/path).glob('lift*_hold_trace.npz')}-{'lift'}
        if recorded_extra!=set(lift.get('additional_lift_stages',[])):
            errors.append(f'{path}: additional lift trace/declaration mismatch')
        for stage in stages:
            try:
                hold=np.load(directory/path/f'{stage}_hold_trace.npz',allow_pickle=False)['trace']
                if (hold.ndim!=2 or len(hold)==0 or hold.shape[1]<3 or not np.isfinite(hold).all() or
                        hold[:,1].max()>.035 or hold[:,2].max()>.35):
                    errors.append(f'{path}/{stage}: physical hold deviation exceeded')
            except (OSError,ValueError,KeyError) as error:
                errors.append(f'{path}/{stage}: missing hold trace ({error})')
        if choice.get('target',{}).get('name')!=row.get('target'):
            errors.append(f'{path}: selected and delivered target differ')
        if choice.get('target',{}).get('index') not in {r.get('index') for r in deliveries}:
            errors.append(f'{path}: selected target has no downstream delivery')
    return dict(passed=not errors,expected_picks=expected_picks,scene_parcels=scene_parcels,
        scope='full_original_eight' if expected_picks==scene_parcels==8 else 'partial_or_isolation',
        errors=errors,directory=str(directory.resolve()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--expected-picks',type=int,default=8)
    parser.add_argument('--scene-parcels',type=int,default=8)
    args=parser.parse_args()
    report=validate_run(args.directory,args.expected_picks,args.scene_parcels)
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__=='__main__':
    main()
