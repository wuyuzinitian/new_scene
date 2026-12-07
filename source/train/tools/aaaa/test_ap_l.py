
""" 
test ap for diffusion_scution_net
Author: HDT

"""

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


import sys
FILE_PATH = os.path.abspath(__file__)
FILE_DIR = os.path.dirname(FILE_PATH)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(FILE_PATH)))
REPO_DIR = os.path.dirname(ROOT_DIR)
sys.path.append(ROOT_DIR)

import math
import h5py
import open3d as o3d
import numpy as np
import torch
import torch.nn as nn
import time
import copy
import open3d as o3d
import random
import h5py
import json

from torchvision import transforms
from torch.utils.data import DataLoader

from models.model import dsnet, load_checkpoint
from models.data.dataset_plus import DiffusionSuctionNetDataset
from models.data.pointcloud_transforms import PointCloudShuffle, ToTensor
try:
    from suction_nms import nms_suction
except ImportError:
    def nms_suction(suction_group, *args, **kwargs):
        return suction_group




# --------------------------------------------------------------------------------------------需要修改的参数
def parse_range_pair(value, default):
    if not value:
        return default
    parts = [int(part.strip()) for part in value.split(',')]
    if len(parts) != 2:
        raise ValueError(f"Expected 'start,end' range, got: {value}")
    return parts


OUTPUT_DIR = os.environ.get('DIFFUSION_SUCTION_OUTPUT_DIR', os.path.join(FILE_DIR, 'eval_full'))
CKPT_ROOT = os.environ.get(
    'DIFFUSION_SUCTION_CKPT_ROOT',
    os.path.join(ROOT_DIR, 'logs', 'aaaa', 'train'),
)
CHECKPOINT_PATH = os.environ.get('DIFFUSION_SUCTION_CHECKPOINT', os.path.join(CKPT_ROOT, "checkpoint.tar"))
TEST_CYCLE_RANGE = parse_range_pair(os.environ.get('DIFFUSION_SUCTION_TEST_CYCLE_RANGE'), [480,490])
TEST_SCENE_RANGE = parse_range_pair(os.environ.get('DIFFUSION_SUCTION_TEST_SCENE_RANGE'), [1,51])
DATASET_DIR = os.environ.get(
    'DIFFUSION_SUCTION_DATASET_DIR',
    os.path.join(REPO_DIR, 'data', 'h5_dataset_change_full', 'train'),
)
EVAL_NOISE_STD = float(os.environ.get('DIFFUSION_SUCTION_EVAL_NOISE_STD', '0.0'))
OUTPUT_FORMAT = os.environ.get('DIFFUSION_SUCTION_OUTPUT_FORMAT', 'suctionnet').lower()
SEED = int(os.environ.get('DIFFUSION_SUCTION_SEED', '20260707'))
# --------------------------------------------------------------------------------------------需要修改的参数

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)



# --------------------------------------------------------------------------------------------默认参数
topk = 2000
BATCH_SIZE = 1
if not os.path.exists(OUTPUT_DIR): os.mkdir(OUTPUT_DIR)
transforms = transforms.Compose(
    [
        PointCloudShuffle(),
        ToTensor()
    ]
)
test_dataset = DiffusionSuctionNetDataset(DATASET_DIR, TEST_CYCLE_RANGE, TEST_SCENE_RANGE, transforms=transforms,collect_names=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
# --------------------------------------------------------------------------------------------默认参数



# --------------------------------------------------------------------------------------------模型加载
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
net = dsnet(  True, False)
net.to(device)
net, _, start_epoch = load_checkpoint(CHECKPOINT_PATH, net,device)
# --------------------------------------------------------------------------------------------模型加载





def eval_one_epoch(loader):
    net.eval()  # 

    for batch_idx, batch_samples in enumerate(loader):
       # ---------------------------------------------------------------data 
        if EVAL_NOISE_STD > 0:
            xyz_noise = torch.from_numpy(np.random.standard_normal(batch_samples['points'].shape)).float()
            input_points = batch_samples['points'] + xyz_noise * EVAL_NOISE_STD
        else:
            input_points = batch_samples['points']
        labels = {
            'suction_or': batch_samples['suction_or'].to(device),
            'suction_seal_scores': batch_samples['suction_seal_scores'].to(device),
            'suction_wrench_scores': batch_samples['suction_wrench_scores'].to(device),
            'suction_feasibility_scores': batch_samples['suction_feasibility_scores'].to(device),
            'individual_object_size_lable': batch_samples['individual_object_size_lable'].to(device),
        }
        inputs = {
            'point_clouds': input_points.to(device),
            'labels': labels
        }
        # ---------------------------------------------------------------data 



        # -------------------------------------------------------------------------预测
        with torch.no_grad():
            time_start = time.time()
            pred_results, _ = net(inputs)
            if getattr(net, 'score_space', 'legacy_raw') == 'normalized_v1':
                pred_results = torch.clamp(net.denormalize_scores(pred_results), 0.0, 1.0)
            elif getattr(net, 'score_space', 'legacy_raw') != 'legacy_raw':
                raise ValueError(f"Unsupported checkpoint score_space={net.score_space}")
            print("Forward time:", time.time()-time_start)

            pred_suction_seal_scores = pred_results[0][:,0].cpu().numpy()
            pred_suction_wrench_scores = pred_results[0][:,1].cpu().numpy()
            pred_suction_feasibility_scores = pred_results[0][:,2].cpu().numpy()
            pred_individual_object_size_lable = pred_results[0][:,3].cpu().numpy()
            
            all_scroe = pred_suction_seal_scores*pred_suction_wrench_scores*pred_suction_feasibility_scores*pred_individual_object_size_lable
     

            suction_points = input_points[0].cpu().numpy()
            suction_normals = batch_samples['suction_or'][0].cpu().numpy()
            if OUTPUT_FORMAT == 'diffusion':
                suction_group = np.concatenate([all_scroe[..., np.newaxis], suction_normals, suction_points], axis=-1)
            elif OUTPUT_FORMAT == 'suctionnet':
                suction_group = np.concatenate([all_scroe[..., np.newaxis], suction_points, suction_normals], axis=-1)
            else:
                raise ValueError(f"Unsupported DIFFUSION_SUCTION_OUTPUT_FORMAT={OUTPUT_FORMAT}")
            suction_group_nms = nms_suction(suction_group, 0.02, 181.0 / 180 * np.pi)
            suction_group_nms = np.array(suction_group_nms)

        output_file_name = batch_samples['name']
        output_file_name_ = 'cycle_{:0>4}_'.format(output_file_name[0].item())+"scene_"+"{:0>3}".format(output_file_name[1].item())
        save_path = os.path.join(OUTPUT_DIR, output_file_name_ + '.npz')
        np.savez(save_path, suction_group_nms)
        # exit()


if __name__ == "__main__":
    eval_one_epoch(test_loader)
