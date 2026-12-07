"""Surface-aligned parcel collision fidelity, authored only in the USD session."""


SURFACE_ALIGNED_PARAMETERS = {
    'shrink_wrap': True,
    'error_percentage': 1.0,
    'max_convex_hulls': 64,
    'voxel_resolution': 2000000,
}


def configure_surface_aligned_collisions(stage, parcel_roots):
    from pxr import PhysxSchema, Usd, UsdPhysics

    rows = []
    session = stage.GetSessionLayer()
    with Usd.EditContext(stage, session):
        for root in parcel_roots:
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    continue
                mesh = UsdPhysics.MeshCollisionAPI(prim)
                if mesh.GetApproximationAttr().Get() != 'convexDecomposition':
                    continue
                api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
                before = {key: getter().Get() for key, getter in (
                    ('shrink_wrap', api.GetShrinkWrapAttr),
                    ('error_percentage', api.GetErrorPercentageAttr),
                    ('max_convex_hulls', api.GetMaxConvexHullsAttr),
                    ('voxel_resolution', api.GetVoxelResolutionAttr))}
                for key, creator in (
                    ('shrink_wrap', api.CreateShrinkWrapAttr),
                    ('error_percentage', api.CreateErrorPercentageAttr),
                    ('max_convex_hulls', api.CreateMaxConvexHullsAttr),
                    ('voxel_resolution', api.CreateVoxelResolutionAttr)):
                    creator().Set(SURFACE_ALIGNED_PARAMETERS[key])
                rows.append({'prim': str(prim.GetPath()), 'before': before,
                             'after': dict(SURFACE_ALIGNED_PARAMETERS)})
    if not rows:
        raise RuntimeError('No parcel convex-decomposition colliders were configured')
    return {'mode': 'surface-aligned', 'scope': 'simulation_surface_alignment',
            'session_layer': session.identifier, 'shared_assets_modified': False,
            'collision_meshes': rows}
