"""Observed-region camera clearance from calibration and URDF FK, not scene truth."""
from itertools import product
import numpy as np
from scipy.spatial import ConvexHull

from .geometry import quat_wxyz_to_matrix,pose_matrix,camera_to_robot_extrinsic
from .grasp_asset import GRIPPER_JOINTS
from .piper_asset import PIPER_ARM_JOINT_NAMES


class ObservedRegionCameraGuard:
    def __init__(self,points_robot,camera_to_robot,intrinsics,image_size):
        points=np.asarray(points_robot,dtype=float);self.transform=np.asarray(camera_to_robot,dtype=float)
        self.k=np.asarray(intrinsics,dtype=float);size=np.asarray(image_size,dtype=int)
        if (points.ndim!=2 or points.shape[1]!=3 or len(points)<4 or self.transform.shape!=(4,4)
                or self.k.shape!=(3,3) or size.shape!=(2,) or np.any(size<=0)
                or not all(np.isfinite(x).all() for x in (points,self.transform,self.k))
                or not np.allclose(self.transform[3],[0.,0.,0.,1.],atol=1e-8,rtol=0.)
                or not np.allclose(self.transform[:3,:3].T@self.transform[:3,:3],np.eye(3),atol=1e-6,rtol=0.)
                or np.linalg.det(self.transform[:3,:3])<0. or self.k[0,0]<=0. or self.k[1,1]<=0.):
            raise ValueError('Camera clearance requires finite observed points and calibrated optical frame')
        points=self.to_camera(points)
        if np.any(points[:,2]<=1e-5):raise ValueError('Observed camera region crosses optical origin')
        pixels=self.project(points);self.maximum_depth_m=float(points[:,2].max())
        hull=ConvexHull(pixels)
        self.region_polygon=pixels[hull.vertices]
        low=np.maximum(0.,pixels.min(0)-8.);high=np.minimum(size[::-1],pixels.max(0)+8.)
        x,y=np.meshgrid(np.arange(np.floor(low[0]/8)*8+4.,high[0],8.),
            np.arange(np.floor(low[1]/8)*8+4.,high[1],8.))
        samples=np.column_stack((x.ravel(),y.ravel()))
        self.samples=samples[np.all(samples@hull.equations[:,:2].T+hull.equations[:,2]<=8.,axis=1)]
        if len(self.samples)<4:raise ValueError('Observed camera region has insufficient projected coverage')

    def to_camera(self,points):
        return (points-self.transform[:3,3])@self.transform[:3,:3]

    def project(self,points):
        pixels=points@self.k.T
        return pixels[:,:2]/pixels[:,2,None]

    def evaluate(self,boxes):
        covered=np.zeros(len(self.samples),dtype=bool);occluders=[]
        signs=np.asarray(list(product((-1.,1.),repeat=3)))
        for box in boxes:
            dimensions=np.asarray(box['dimensions'],dtype=float);center=np.asarray(box['center'],dtype=float)
            rotation=quat_wxyz_to_matrix(box['quaternion_wxyz'])
            if (dimensions.shape!=(3,) or center.shape!=(3,) or np.any(dimensions<=0.)
                    or not np.isfinite(dimensions).all() or not np.isfinite(center).all()):
                raise ValueError('Invalid URDF self box')
            corners=self.to_camera((signs*(dimensions/2+.005))@rotation.T+center)
            if corners[:,2].max()<=0. or corners[:,2].min()>self.maximum_depth_m+.005:continue
            if corners[:,2].min()<=1e-5:
                covered[:]=True;occluders.append(box['name']);continue
            projected=self.project(corners)
            if (np.any(projected.max(0)<self.samples.min(0)) or
                    np.any(projected.min(0)>self.samples.max(0))):continue
            hull=ConvexHull(projected)
            inside=np.all(self.samples@hull.equations[:,:2].T+hull.equations[:,2]<=0.,axis=1)
            if inside.any():covered|=inside;occluders.append(box['name'])
        fraction=float(covered.mean())
        return dict(passed=fraction<=.05,projected_robot_coverage_fraction=fraction,
            maximum_coverage_fraction=.05,region_samples=len(self.samples),occluding_links=occluders,
            source='Observed swept RGB-D region, camera calibration and URDF FK only; no PhysX ray queries',
            scope='Robot projection clearance screen, not full object visibility or edge-exposure proof')


def make_reposition_camera_guard(task,observation,proposal):
    camera=task.scene['rgbd_camera'];robot=task.robot
    extrinsic=camera_to_robot_extrinsic(camera.data.pos_w[0].cpu().numpy(),camera.data.quat_w_ros[0].cpu().numpy(),
        robot.data.root_pos_w[0].cpu().numpy(),robot.data.root_quat_w[0].cpu().numpy())
    quaternion=np.asarray(extrinsic['quaternion_xyzw'])[[3,0,1,2]]
    points=np.asarray(observation['points'])
    swept=np.vstack((points,points+np.asarray(proposal['direction_robot'])*proposal['requested_object_shift_m']))
    guard=ObservedRegionCameraGuard(swept,pose_matrix(extrinsic['translation_m'],quaternion),
        camera.data.intrinsic_matrices[0].cpu().numpy(),camera.data.output['rgb'].shape[1:3])
    def endpoint(joints):
        reports=[]
        actual_hand=robot.data.joint_pos[0,task.hand_ids].cpu().numpy().copy()
        for angles in (actual_hand,np.zeros(len(GRIPPER_JOINTS))):
            values=dict(zip(PIPER_ARM_JOINT_NAMES,np.asarray(joints)))
            values.update(zip(GRIPPER_JOINTS,angles))
            reports.append(guard.evaluate(task.self_geometry.boxes(values)))
        return dict(passed=all(row['passed'] for row in reports),
            score=max(row['projected_robot_coverage_fraction'] for row in reports),closed_and_open_hand_checks=reports,
            region_polygon_px=guard.region_polygon,source='Source observation swept through commanded stroke; no parcel truth')
    return endpoint
