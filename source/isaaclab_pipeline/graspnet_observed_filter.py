"""Official GraspNet measured-point collision filter; never uses simulator truth."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def observed_collision_mask(repo,points,poses,widths,depths,*,detector_type=None):
    if detector_type is None:
        path=Path(repo)/'utils/collision_detector.py'
        spec=importlib.util.spec_from_file_location('_official_graspnet_collision',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        detector_type=module.ModelFreeCollisionDetector
    detector=detector_type(np.asarray(points),voxel_size=.01)
    group=SimpleNamespace(translations=poses[:,:3,3],rotation_matrices=poses[:,:3,:3],
        widths=np.asarray(widths),depths=np.asarray(depths),heights=np.full(len(poses),.02))
    return np.asarray(detector.detect(group,approach_dist=.05,collision_thresh=.01),dtype=bool)
