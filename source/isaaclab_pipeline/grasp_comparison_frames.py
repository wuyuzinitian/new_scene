"""Explicit baseline-frame adapters for offline model comparison only."""
import numpy as np


def robotiq_open_pad_tip_depth(urdf):
    """Actual open-pad front plane in the existing GraspGen base frame."""
    import xml.etree.ElementTree as ET
    from .grasp_asset import link_poses,origin_transform,PAD_LINKS
    root=ET.parse(urdf).getroot();frames=link_poses(root)
    inverse=np.linalg.inv(frames['graspgen_base']);depths=[]
    for name in PAD_LINKS:
        collision=root.find(f'link[@name="{name}"]/collision')
        transform=inverse@frames[name]@origin_transform(collision.find('origin'))
        half=np.fromstring(collision.find('geometry/box').get('size'),sep=' ')/2
        depths.append(float(transform[2,3]+np.abs(transform[2,:3])@half))
    if not np.isfinite(depths).all() or not np.isclose(depths[0],depths[1],atol=1e-6):
        raise ValueError('Actual open-pad front planes must agree')
    return float(np.mean(depths))


def restore_graspnet_scale(poses,widths,depths,contacts,scale):
    """Invert an explicit virtual scene scale; never resize physical actors."""
    if not np.isfinite(scale) or not 0.<scale<=1.:
        raise ValueError('Virtual GraspNet input scale must be in (0,1]')
    result=np.asarray(poses).copy();result[:,:3,3]/=scale
    return result,np.asarray(widths)/scale,np.asarray(depths)/scale,np.asarray(contacts)/scale


def to_robotiq_frame(poses, model, depths=None, tcp_depth_m=.195):
    """Preserve approach, closing axis and predicted fingertip reference plane.

    Contact-GraspNet defines its baseline 103.4 mm ahead of the Panda origin.
    GraspNet uses +X approach, +Y closing and a per-grasp fingertip depth.
    This is a tool substitution, not proof of equivalent contact mechanics.
    """
    poses=np.asarray(poses,dtype=float)
    if poses.ndim!=3 or poses.shape[1:]!=(4,4) or not np.isfinite(poses).all():
        raise ValueError('Expected finite Nx4x4 poses')
    if (not np.allclose(poses[:,3],[0,0,0,1],atol=1e-6) or
            not np.allclose(poses[:,:3,:3].transpose(0,2,1)@poses[:,:3,:3],np.eye(3),atol=1e-5) or
            not np.allclose(np.linalg.det(poses[:,:3,:3]),1.,atol=1e-5)):
        raise ValueError('Non-rigid model poses')
    result=poses.copy()
    if model=='graspgen':return result
    if model=='contact-graspnet-pytorch':
        result[:,:3,3]+=(.1034-tcp_depth_m)*poses[:,:3,2]
    elif model=='graspnet-baseline':
        depths=np.asarray(depths,dtype=float)
        if depths.shape!=(len(poses),) or not np.isfinite(depths).all() or np.any(depths<0):
            raise ValueError('GraspNet needs one nonnegative depth per pose')
        result[:,:3,:3]=poses[:,:3,:3][:,:,[1,2,0]]
        result[:,:3,3]+=(depths-tcp_depth_m)[:,None]*poses[:,:3,0]
    else:raise ValueError('Unknown comparison model')
    return result
