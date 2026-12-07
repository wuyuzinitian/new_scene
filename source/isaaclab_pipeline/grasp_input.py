"""Recorded object inputs and opt-in original single-object GraspGen inference."""
from pathlib import Path
import time

import numpy as np
import torch

INPUT_MODES=('budget-batch','official-filtered-batch','official-full','official-full-fast')


def stable_sample_cloud(points, count, seed):
    """Seeded point priorities do not shift when mask membership changes."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or count < 1:
        raise ValueError('Nonempty 3D cloud and positive sample count required')
    bits = np.ascontiguousarray(points).view(np.uint32).astype(np.uint64)
    key = (bits[:, 0] * np.uint64(0x9E3779B185EBCA87)
           ^ bits[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F)
           ^ bits[:, 2] * np.uint64(0x165667B19E3779F9)
           ^ np.uint64(int(seed) % (1 << 64)))
    key = (key ^ (key >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    key = (key ^ (key >> 27)) * np.uint64(0x94D049BB133111EB)
    key ^= key >> 31
    order = np.lexsort((bits[:, 2], bits[:, 1], bits[:, 0], key))
    return points[np.resize(order, count)]


def official_filter_cloud(cloud):
    """Original two L1 filters on the dense camera cloud before budget sampling."""
    from .grasp_point_filter import point_cloud_outlier_removal
    points=np.asarray(cloud,dtype=np.float32)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Finite camera-frame metre cloud required')
    tensor=torch.as_tensor(points)
    started=time.perf_counter()
    for _ in range(2):
        if len(tensor)<21:raise ValueError('Official outlier filter requires more than20 observed points')
        tensor,_=point_cloud_outlier_removal(tensor)
    if len(tensor)<21:raise ValueError('Official filtering left insufficient object support')
    return tensor.numpy().copy(),dict(raw_observed_points=len(points),filtered_points=len(tensor),
        filter_wall_s=time.perf_counter()-started,model_wall_s=0.,filter_backend='kdtree_cpu',
        filter_frame='camera',filter_passes=2,sampling_after_filter=True)


def load_recorded_inputs(directory):
    directory=Path(directory)
    path=directory/'graspgen_input_points_camera_m.npz'
    if path.is_file():
        with np.load(path,allow_pickle=False) as data:
            keys=sorted(data.files,key=lambda key:int(key.removeprefix('instance_')))
            return [data[key].copy() for key in keys]
    points=np.load(directory/'graspgen_input_points_camera_m.npy',allow_pickle=False)
    return [points] if points.ndim==2 else list(points)


def official_full_instance(sampler,cloud,count,seed,*,filter_points=None,filter_backend='reference'):
    """Same two original filters and single sampler primitive as the demo."""
    if filter_points is None:
        if filter_backend=='reference':
            from grasp_gen.utils.point_cloud_utils import point_cloud_outlier_removal
        elif filter_backend=='kdtree':
            from .grasp_point_filter import point_cloud_outlier_removal
        else:raise ValueError('Unknown original point-filter backend')
        filter_points=point_cloud_outlier_removal
    points=np.asarray(cloud,dtype=np.float32)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all() or count<1:
        raise ValueError('Finite metre cloud and positive raw grasp count required')
    device=next(sampler.model.parameters()).device
    if device.type=='cuda' and filter_backend=='reference':
        free,_=torch.cuda.mem_get_info(device)
        if len(points)**2*8>free-2*1024**3:
            raise RuntimeError('Official dense outlier filter exceeds available memory; use budget-batch')
    tensor=torch.as_tensor(points,device=device)
    def synchronize():
        if device.type=='cuda':torch.cuda.synchronize(device)
    synchronize();started=time.perf_counter()
    for _ in range(2):
        if len(tensor)<21:raise ValueError('Official outlier filter requires more than20 observed points')
        tensor,_=filter_points(tensor)
    if len(tensor)<21:raise ValueError('Official filtering left insufficient object support')
    synchronize();filter_wall=time.perf_counter()-started
    torch.manual_seed(int(seed));started=time.perf_counter()
    poses,scores,_=sampler.sample(tensor,threshold=-1.,num_grasps=int(count),remove_outliers=False)
    synchronize();model_wall=time.perf_counter()-started
    return (poses,scores),tensor.detach().cpu().numpy(),dict(
        raw_observed_points=len(points),filtered_points=len(tensor),filter_wall_s=filter_wall,
        model_wall_s=model_wall,filter_backend=filter_backend)
