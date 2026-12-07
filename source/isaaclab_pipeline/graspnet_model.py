"""Persistent official GraspNet baseline with unmodified native decoder outputs."""
from pathlib import Path
import sys

import numpy as np


class GraspNetModel:
    def __init__(self,repo,checkpoint):
        import torch
        self.repo=Path(repo).resolve();self.checkpoint=Path(checkpoint).resolve()
        for part in ('models','pointnet2','knn'):
            sys.path.insert(0,str(self.repo/part))
        for part in ('pointnet2','knn'):
            builds=sorted((self.repo/part/'build').glob('lib.*'))
            if not builds:raise FileNotFoundError(f'Compile {part} under this Python before inference')
            sys.path.insert(0,str(builds[-1]))
        sys.path.insert(0,str(self.repo))
        from graspnet import GraspNet,pred_decode
        self.decode=pred_decode
        self.net=GraspNet(input_feature_dim=0,num_view=300,num_angle=12,num_depth=4,
            cylinder_radius=.05,hmin=-.02,hmax_list=[.01,.02,.03,.04],is_training=False).cuda()
        state=torch.load(self.checkpoint,map_location='cpu',weights_only=False)
        self.net.load_state_dict(state['model_state_dict'],strict=True);self.net.eval()

    def predict(self,points,rng=None):
        import torch
        points=np.asarray(points,dtype=np.float32)
        if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
            raise ValueError('Finite nonempty camera-frame metre points required')
        rng=np.random if rng is None else rng
        if len(points)>=20000:indices=rng.choice(len(points),20000,replace=False)
        else:indices=np.r_[np.arange(len(points)),rng.choice(len(points),20000-len(points),replace=True)]
        with torch.inference_mode():
            output=self.net(dict(point_clouds=torch.as_tensor(points[None,indices],device='cuda')))
            rows=self.decode(output)[0].cpu().numpy()
        poses=np.repeat(np.eye(4)[None],len(rows),axis=0)
        poses[:,:3,:3]=rows[:,4:13].reshape(-1,3,3);poses[:,:3,3]=rows[:,13:16]
        return poses,rows[:,0],rows[:,1],rows[:,3],len(indices),rows[:,13:16].copy()
