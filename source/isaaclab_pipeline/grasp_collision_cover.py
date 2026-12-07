"""Conservative slab-box cover of an entire convex mesh, for collision only."""
import numpy as np
import hashlib
import json
import os
from pathlib import Path
import tempfile
from scipy.spatial import ConvexHull,QhullError
from .geometry import quat_wxyz_to_matrix,matrix_to_quat_wxyz


def _convex_hull(points):
    try:
        return ConvexHull(points)
    except QhullError as error:
        raise ValueError('Cannot form a volumetric convex collision hull') from error


def convex_slab_cover(vertices,slices=6,padding_m=1e-6):
    points=np.asarray(vertices,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<4 or not np.isfinite(points).all() or
            not isinstance(slices,int) or slices<1 or not np.isfinite(padding_m) or padding_m<0.):
        raise ValueError('Expected finite 3D vertices, positive slice count and nonnegative padding')
    hull=_convex_hull(points);vertices=points[hull.vertices]
    axis=int(np.argmax(np.ptp(vertices,axis=0)))
    cuts=np.linspace(vertices[:,axis].min(),vertices[:,axis].max(),slices+1)
    triangles=hull.simplices
    edges=np.unique(np.sort(np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],
        triangles[:,[2,0]]]),axis=1),axis=0)
    start,end=points[edges[:,0]],points[edges[:,1]]
    delta=end-start;nonparallel=abs(delta[:,axis])>1e-14
    result=[]
    for low,high in zip(cuts[:-1],cuts[1:]):
        candidates=[vertices[(vertices[:,axis]>=low)&(vertices[:,axis]<=high)]]
        # Slab/polytope intersection vertices are original hull vertices or
        # edge/plane intersections. Bounding all of them covers the FULL volume.
        for cut in (low,high):
            fraction=np.zeros(len(edges));fraction[nonparallel]=(cut-start[nonparallel,axis])/delta[nonparallel,axis]
            valid=nonparallel&(fraction>=0.)&(fraction<=1.)
            candidates.append(start[valid]+fraction[valid,None]*delta[valid])
        clipped=np.concatenate(candidates)
        if not len(clipped):
            raise RuntimeError('Convex slab unexpectedly empty')
        lower=clipped.min(0)-padding_m;upper=clipped.max(0)+padding_m
        result.append(dict(center=((lower+upper)/2).tolist(),dimensions=(upper-lower).tolist()))
    return dict(protocol='convex_hull_slab_box_cover_v1',axis=axis,slices=slices,padding_m=padding_m,
        scope='Covers entire source convex hull, not just observed vertices or mesh surface',parts=result)


def convex_box_cover(vertices,max_parts=16,padding_m=1e-6):
    points=np.asarray(vertices,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<4 or not np.isfinite(points).all() or
            not isinstance(max_parts,int) or max_parts<1 or not np.isfinite(padding_m) or padding_m<0.):
        raise ValueError('Invalid convex box-cover input')
    hull=_convex_hull(points);leaves=[(points[hull.vertices],hull.equations)]
    def overhang(values,planes):
        lower=values.min(0);upper=values.max(0)
        corners=np.asarray([[x,y,z] for x in (lower[0],upper[0])
            for y in (lower[1],upper[1]) for z in (lower[2],upper[2])])
        distances=corners@planes[:,:3].T+planes[:,3]
        _,plane=np.unravel_index(np.argmax(distances),distances.shape)
        # Prioritize length error at narrow corners, not only empty volume.
        axis=int(np.argmax(abs(planes[plane,:3])*np.ptp(values,axis=0)))
        return max(0.,float(distances.max())),axis
    while len(leaves)<max_parts:
        errors=[overhang(values,planes) for values,planes in leaves]
        index=int(np.argmax([error[0] for error in errors]))
        if errors[index][0]<=1e-10:
            break
        values,_=leaves.pop(index);hull=_convex_hull(values)
        axis=errors[index][1]
        cut=float((values[:,axis].min()+values[:,axis].max())/2)
        triangles=hull.simplices
        edges=np.unique(np.sort(np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],
            triangles[:,[2,0]]]),axis=1),axis=0)
        start,end=values[edges[:,0]],values[edges[:,1]];delta=end-start
        valid=abs(delta[:,axis])>1e-14
        fraction=np.zeros(len(edges));fraction[valid]=(cut-start[valid,axis])/delta[valid,axis]
        valid&=(fraction>=0.)&(fraction<=1.)
        intersections=start[valid]+fraction[valid,None]*delta[valid]
        for keep in (values[:,axis]<=cut,values[:,axis]>=cut):
            child=np.unique(np.vstack([values[keep],intersections]),axis=0)
            child_hull=_convex_hull(child)
            leaves.append((child[child_hull.vertices],child_hull.equations))
    parts=[]
    for values,_ in leaves:
        lower=values.min(0)-padding_m;upper=values.max(0)+padding_m
        parts.append(dict(center=((upper+lower)/2).tolist(),dimensions=(upper-lower).tolist()))
    return dict(protocol='convex_hull_recursive_box_cover_v2',max_parts=max_parts,
        padding_m=padding_m,scope='Complete convex volume covered by recursive exact edge-plane clipping',parts=parts)


def oriented_box_cover(vertices,padding_m=1e-6):
    """A single conservative box in source-body coordinates; not an exact mesh."""
    from threadpoolctl import threadpool_limits
    # These fits use many tiny matrices; multithreaded BLAS is much slower and
    # otherwise competes with the simulator. Restore its limits after fitting.
    with threadpool_limits(limits=1,user_api='blas'):
        return _oriented_box_cover(vertices,padding_m)


def cached_oriented_box_cover(vertices,cache_dir,padding_m=1e-6):
    """Reuse an unchanged source fit, verifying full vertex containment on hits."""
    import trimesh
    points=np.ascontiguousarray(vertices,dtype=np.float64)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<4 or
            not np.isfinite(points).all() or not np.isfinite(padding_m) or padding_m<0.):
        raise ValueError('Invalid oriented box-cover input')
    identity=dict(protocol='source_bound_oriented_cover_cache_v1',shape=list(points.shape),
        vertices_sha256=hashlib.sha256(points.tobytes()).hexdigest(),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        trimesh_version=trimesh.__version__,padding_m=float(padding_m))
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    path=Path(cache_dir)/f'{key}.json'
    try:
        entry=json.loads(path.read_text())
        cover=entry['cover']
        digest=hashlib.sha256(json.dumps(cover,sort_keys=True).encode()).hexdigest()
        rotation=np.asarray(cover['rotation'],dtype=float)
        center=np.asarray(cover['center'],dtype=float)
        dimensions=np.asarray(cover['dimensions'],dtype=float)
        if (entry['identity']==identity and entry['cover_sha256']==digest and
                cover['protocol']=='convex_oriented_box_cover_v1' and
                rotation.shape==(3,3) and center.shape==(3,) and dimensions.shape==(3,) and
                np.isfinite(rotation).all() and np.isfinite(center).all() and
                np.isfinite(dimensions).all() and np.all(dimensions>0.) and
                np.allclose(rotation.T@rotation,np.eye(3),atol=1e-8) and
                np.linalg.det(rotation)>.999999 and
                np.all(abs((points-center)@rotation)<=dimensions/2+1e-10)):
            return cover
    except (OSError,ValueError,KeyError,TypeError):
        pass
    cover=oriented_box_cover(points,padding_m)
    entry=dict(identity=identity,cover=cover,
        cover_sha256=hashlib.sha256(json.dumps(cover,sort_keys=True).encode()).hexdigest())
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as stream:
            temporary=Path(stream.name)
            json.dump(entry,stream,sort_keys=True)
        os.replace(temporary,path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return cover


def _oriented_box_cover(vertices,padding_m):
    import trimesh
    points=np.asarray(vertices,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<4 or not np.isfinite(points).all() or
            not np.isfinite(padding_m) or padding_m<0.):
        raise ValueError('Invalid oriented box-cover input')
    hull=_convex_hull(points)
    to_origin,_=trimesh.bounds.oriented_bounds(points[hull.vertices])
    rotation=np.linalg.inv(to_origin)[:3,:3]
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-8) or np.linalg.det(rotation)<.999999:
        raise RuntimeError('Invalid oriented-box rotation')
    projected=points@rotation
    low,high=projected.min(0),projected.max(0)
    original_low,original_high=points.min(0),points.max(0)
    if np.prod(high-low)>np.prod(original_high-original_low):
        rotation=np.eye(3);low,high=original_low,original_high
    center=rotation@((low+high)/2)
    dimensions=high-low+2.*padding_m
    if not np.all(abs((points-center)@rotation)<=dimensions/2+1e-10):
        raise RuntimeError('Source vertex escaped oriented box')
    return dict(protocol='convex_oriented_box_cover_v1',center=center.tolist(),
        fitter='trimesh.bounds.oriented_bounds',fitter_version=trimesh.__version__,
        rotation=rotation.tolist(),dimensions=dimensions.tolist(),padding_m=padding_m,
        source_aabb_volume_m3=float(np.prod(original_high-original_low)),
        fitted_volume_m3=float(np.prod(dimensions)),
        scope='A convex box containing all source vertices and their full convex hull')


def parcel_collision_boxes(boxes,covers,target_index=None):
    """Preserve target identity; only compound mode keeps its original box."""
    if covers is None:
        return list(boxes)
    result=[]
    for box in boxes:
        cover=covers[box['index']]
        if cover.get('protocol')=='convex_oriented_box_cover_v1':
            rotation=quat_wxyz_to_matrix(box['quaternion_wxyz'])
            result.append(dict(box,center=(rotation@cover['center']+box['center']).tolist(),
                quaternion_wxyz=matrix_to_quat_wxyz(rotation@np.asarray(cover['rotation'])).tolist(),
                dimensions=cover['dimensions'],source_object=box['name']))
            continue
        if box['index']==target_index:
            result.append(box)
            continue
        rotation=quat_wxyz_to_matrix(box['quaternion_wxyz'])
        for index,part in enumerate(cover['parts']):
            result.append(dict(name=f"{box['name']}__convex_{index:02d}",
                center=(rotation@part['center']+box['center']).tolist(),
                quaternion_wxyz=box['quaternion_wxyz'],dimensions=part['dimensions'],
                source_object=box['name'],index=box['index']))
    return result
