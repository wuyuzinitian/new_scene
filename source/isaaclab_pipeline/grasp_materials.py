"""Branch-local, uncalibrated contact presets and actual USD binding evidence."""

import math

MATERIAL_MODELS=('legacy','separated','separated-moderate','separated-pad','separated-low-drag')
PAD_CONTACT_MODELS=('rigid','spring-100k')


def pad_contact_preset(model):
    if model not in PAD_CONTACT_MODELS:
        raise ValueError('Unknown pad contact model')
    return dict(stiffness_n_m=100000. if model=='spring-100k' else 0.,
        damping_n_s_m=300. if model=='spring-100k' else 0.,acceleration_spring=False)


def pad_contact_evidence(model,pads,rigid_colliders):
    expected=pad_contact_preset(model)
    if len(pads)!=2 or len({row['prim'] for row in pads})!=2:
        raise ValueError('Pad compliance needs two distinct verified rubber colliders')
    for row in pads:
        if row.get('acceleration_spring') is not False:
            raise ValueError('Pad contact must use force, not acceleration spring units')
        for key in ('stiffness_n_m','damping_n_s_m'):
            if not math.isfinite(float(row[key])) or not math.isclose(float(row[key]),expected[key],abs_tol=1.e-5):
                raise ValueError('Actual pad compliance differs from requested model')
    if not rigid_colliders:
        raise ValueError('Missing rigid parcel/chute/metal material evidence')
    for row in rigid_colliders:
        if row.get('stiffness_n_m')!=0. or row.get('damping_n_s_m')!=0.:
            raise ValueError('Non-pad collider unexpectedly uses compliant contact')
    return dict(model=model,calibrated=False,**expected,
        maximum_allowed_penetration_m=.00375,
        single_contact_static_125n_deflection_m=(125./expected['stiffness_n_m']
            if expected['stiffness_n_m'] else None),
        scope='Passive force spring on pad cubes only; static estimate is not measured deformation')


def material_preset(model):
    if model not in MATERIAL_MODELS:
        raise ValueError('Unknown grasp contact material model')
    parcel={'legacy':(1.2,1.05),'separated':(.35,.30),
        'separated-moderate':(.6,.45),'separated-pad':(.6,.45),'separated-low-drag':(.6,.35)}[model]
    result=dict(parcel=parcel,finger=(1.2,1.05))
    if model=='separated-pad':
        result['metal']=(.6,.45)
    return result


def material_binding_evidence(model,parcel_bindings,pad_bindings,metal_bindings=None):
    """Fail closed if inherited USD bindings differ from the requested preset."""
    preset=material_preset(model)
    groups=[('parcel',parcel_bindings),('finger',pad_bindings)]
    if 'metal' in preset:
        groups.append(('metal',metal_bindings))
    for group,rows in groups:
        if not rows:
            raise ValueError('Missing actual material bindings: '+group)
        for row in rows:
            if row.get('friction_combine_mode')!='max':
                raise ValueError('Unexpected actual USD friction combine mode')
            for key,expected in zip(('static_friction','dynamic_friction'),preset[group]):
                value=float(row[key])
                if not math.isfinite(value) or not math.isclose(value,expected,rel_tol=0.,abs_tol=1.e-6):
                    raise ValueError('Actual USD material differs from preset: '+group+' '+key)
    parcel=parcel_bindings[0];finger=pad_bindings[0]
    return dict(calibrated=False,combine_mode='max',
        parcel_chute={key:parcel[key] for key in ('static_friction','dynamic_friction')},
        finger_parcel={key:max(parcel[key],finger[key])
            for key in ('static_friction','dynamic_friction')},
        scope='Verified actual bindings; simulation assumption, not hardware calibration')


def sensed_finger_friction_bound(parcel_material,pad_bindings):
    """Whole-body contact sensors cannot silently assume rubber-only contact."""
    from .grasp_contact import moving_friction_coefficient
    fingers=list(pad_bindings)
    if parcel_material.get('material_model')=='separated-pad':
        metals=parcel_material.get('metal_bindings')
        material_binding_evidence('separated-pad',parcel_material.get('bindings'),pad_bindings,metals)
        if len({row['prim'] for row in metals})!=len(metals):
            raise ValueError('Duplicate metal collider material evidence')
        fingers.extend(metals)
    return moving_friction_coefficient([parcel_material]+fingers,pair_combination=True)


def configure_contact_materials(stage,root,count,pad_contacts,model='legacy',*,pad_contact_model='rigid'):
    import isaaclab.sim as sim_utils
    from pxr import Usd,UsdShade,UsdPhysics,PhysxSchema

    preset=material_preset(model)
    compliance=pad_contact_preset(pad_contact_model)
    targets=dict(parcel=[root+'/feed_slope']+[root+f'/Parcel_{i:02d}' for i in range(count)],
        finger=[root+'/Robot/'+name for name in ('rq_left_inner_finger','rq_right_inner_finger')])
    if model=='separated-pad':
        pad_paths={record['prim'] for record in pad_contacts}
        colliders=[str(prim.GetPath()) for path in targets['finger']
            for prim in Usd.PrimRange(stage.GetPrimAtPath(path),Usd.TraverseInstanceProxies())
            if prim.HasAPI(UsdPhysics.CollisionAPI) and
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False]
        if len(pad_paths)!=2 or not pad_paths.issubset(colliders):
            raise ValueError('Separate rubber material requires two known active pad colliders')
        targets['metal']=[path for path in colliders if path not in pad_paths]
        targets['finger']=sorted(pad_paths)
        if not targets['metal']:
            raise ValueError('Missing separate metal finger colliders')
    for group,coefficients in preset.items():
        path='/World/PhysicsMaterials/GraspContact_'+group
        cfg=sim_utils.RigidBodyMaterialCfg(static_friction=coefficients[0],
            dynamic_friction=coefficients[1],restitution=0.,friction_combine_mode='max')
        cfg.func(path,cfg)
        for target in targets[group]:
            if not stage.GetPrimAtPath(target).IsValid():
                raise ValueError('Missing material target: '+target)
            sim_utils.bind_physics_material(target,path)

    if pad_contact_model!='rigid':
        path='/World/PhysicsMaterials/GraspContact_rubber_compliant'
        cfg=sim_utils.RigidBodyMaterialCfg(static_friction=preset['finger'][0],
            dynamic_friction=preset['finger'][1],restitution=0.,friction_combine_mode='max',
            compliant_contact_stiffness=compliance['stiffness_n_m'],
            compliant_contact_damping=compliance['damping_n_s_m'])
        material=cfg.func(path,cfg)
        PhysxSchema.PhysxMaterialAPI(material).CreateCompliantContactAccelerationSpringAttr(False)
        for record in pad_contacts:
            sim_utils.bind_physics_material(record['prim'],path)

    def inspect_collider(path):
        bound,_=UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial('physics')
        if not bound:
            raise ValueError('Missing physical material binding: '+path)
        prim=bound.GetPrim();api=UsdPhysics.MaterialAPI(prim)
        physx=PhysxSchema.PhysxMaterialAPI(prim)
        return dict(prim=path,material=str(bound.GetPath()),
            static_friction=float(api.GetStaticFrictionAttr().Get()),
            dynamic_friction=float(api.GetDynamicFrictionAttr().Get()),
            friction_combine_mode=str(physx.GetFrictionCombineModeAttr().Get()),
            stiffness_n_m=float(physx.GetCompliantContactStiffnessAttr().Get()),
            damping_n_s_m=float(physx.GetCompliantContactDampingAttr().Get()),
            acceleration_spring=bool(physx.GetCompliantContactAccelerationSpringAttr().Get()))

    def inspect(path):
        colliders=[prim for prim in Usd.PrimRange(stage.GetPrimAtPath(path),Usd.TraverseInstanceProxies())
            if prim.HasAPI(UsdPhysics.CollisionAPI) and
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False]
        if not colliders:
            raise ValueError('No active collision material targets: '+path)
        rows=[inspect_collider(str(prim.GetPath())) for prim in colliders]
        keys=('static_friction','dynamic_friction','friction_combine_mode')
        if any(any(row[key]!=rows[0][key] for key in keys) for row in rows):
            raise ValueError('Nonuniform collision materials within proxy: '+path)
        return dict(rows[0],prim=path,collider_bindings=rows)

    parcel_bindings=[inspect(path) for path in targets['parcel']]
    pads=[inspect(record['prim']) for record in pad_contacts]
    metals=[inspect(path) for path in targets.get('metal',[])]
    pad_paths={record['prim'] for record in pad_contacts}
    rigid_rows=[record for row in parcel_bindings for record in row['collider_bindings']]
    for name in ('rq_left_inner_finger','rq_right_inner_finger'):
        path=root+'/Robot/'+name
        rigid_rows.extend(inspect_collider(str(prim.GetPath())) for prim in Usd.PrimRange(
            stage.GetPrimAtPath(path),Usd.TraverseInstanceProxies())
            if prim.HasAPI(UsdPhysics.CollisionAPI) and str(prim.GetPath()) not in pad_paths and
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False)
    compliance_report=pad_contact_evidence(pad_contact_model,pads,rigid_rows)
    pairs=material_binding_evidence(model,parcel_bindings,pads,metals)
    contact=dict(parcel_bindings[0],material_model=model,targets=targets['parcel'],
        bindings=parcel_bindings,source='Actual USD physics material bindings',
        effective_contact_pairs=pairs,
        pad_contact_model=compliance_report,rigid_collider_bindings=rigid_rows,
        calibrated=False,assumption='Simulation-only coefficients; not hardware calibration',
        metal_bindings=metals,
        finger_proxy=('High friction on two rubber pad cubes only; separate metal material, all uncalibrated'
            if model=='separated-pad' else
            'High-friction whole inner-finger proxy, not independently calibrated rubber/metal'))
    return contact,pads
