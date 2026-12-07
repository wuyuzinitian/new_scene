"""Exact L1 neighbor search for the original GraspGen outlier criterion."""
import numpy as np
import os
from scipy.spatial import cKDTree
import torch


def point_cloud_outlier_removal(points,threshold=.014,K=20,*,diagnostics=None):
    tensor=torch.as_tensor(points).float()
    if (tensor.ndim!=2 or tensor.shape[1]!=3 or not torch.isfinite(tensor).all()
            or not isinstance(K,int) or K<1 or len(tensor)<=K or
            not np.isfinite(threshold) or threshold<=0.):
        raise ValueError('Finite cloud, positive threshold and more than K points required')
    cpu=tensor.detach().cpu().numpy()
    workers=int(os.environ.get('GRASP_POINT_FILTER_WORKERS','1'))
    if workers<1:raise ValueError('GRASP_POINT_FILTER_WORKERS must be positive')
    if len(cpu)<4096:workers=1
    _,indices=cKDTree(cpu).query(cpu,k=K+1,p=1,eps=0.,workers=workers)
    # Dropping one zero distance excludes self. If many coincident points
    # hide self in a tie, dropping another zero yields the same K distances.
    neighbors=torch.as_tensor(indices[:,1:],device=tensor.device)
    means=(tensor[:,None,:]-tensor[neighbors]).abs().sum(-1).mean(1)
    # Float64 tree ordering and CUDA reductions may differ at an exact
    # threshold. Re-evaluate those rows with the original dense primitive.
    uncertainty=64*torch.finfo(torch.float32).eps*torch.maximum(means.abs(),means.new_tensor(threshold))
    ambiguous=torch.nonzero(abs(means-threshold)<=uncertainty,as_tuple=True)[0]
    if len(ambiguous):
        distances=torch.cdist(tensor[ambiguous],tensor,p=1)
        distances[torch.arange(len(ambiguous),device=tensor.device),ambiguous]=float('inf')
        means[ambiguous]=torch.topk(distances,K,dim=1,largest=False).values.mean(1)
    mask=means<threshold
    if diagnostics is not None:
        diagnostics.update(points=len(tensor),exact_dense_boundary_rows=len(ambiguous),
            retained=int(mask.sum()),metric='L1',neighbors=K,threshold_m=float(threshold),
            approximate_search=False,query_workers=workers)
    return tensor[mask],tensor[~mask]
