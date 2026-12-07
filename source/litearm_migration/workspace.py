"""New conveyor geometry expressed through the existing task interfaces."""
import xml.etree.ElementTree as ET
from functools import lru_cache
import os
import numpy as np

from .assets import OUTPUT, frames, transform
from .scene import BASE_POSITION


RELEASE_SIDE_MARGIN_M = .04
REBOUND_RELEASE_SIDE_MARGIN_M = .035


def belt_geometry(name):
    path = OUTPUT / 'urdf/conveyor_scene.urdf'
    stat = path.stat()
    pose, dimensions = _belt_geometry(str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size, name)
    return pose.copy(), dimensions.copy()


@lru_cache(maxsize=8)
def _belt_geometry(path, inode, modified_ns, size_bytes, name):
    # Only static asset geometry is cached; caller-owned arrays remain mutable.
    root = ET.parse(path).getroot()
    visual = root.find(f'link[@name="{name}"]/visual')
    pose = frames(root)[name] @ transform(visual.find('origin'))
    dimensions = np.fromstring(visual.find('geometry/box').get('size'), sep=' ')
    return pose, dimensions


def pickup_corners_world():
    pose, size = belt_geometry('conveyor_belt')
    corners = np.asarray([[x, y, size[2]/2] for x in (-size[0]/2, size[0]/2)
                          for y in (-size[1]/2, size[1]/2)]) @ pose[:3, :3].T + pose[:3, 3]
    low, high = corners.min(0), corners.max(0)
    low[2] -= .02
    high[2] += .50
    return np.asarray([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                       for z in (low[2], high[2])])


def belt_frame():
    pose, size = belt_geometry('placement_belt')
    result = pose.copy()
    result[:3, 3] -= pose[:3, 0] * size[0]/2
    result[2, 3] = 0.
    return result


def release_center_is_safe(center, dimensions, half, belt_top_z, belt_width):
    center, dimensions, half = (np.asarray(v, dtype=float) for v in (center, dimensions, half))
    if (any(v.shape != (3,) or not np.isfinite(v).all() for v in (center, dimensions, half))
            or np.any(dimensions <= 0) or np.any(half <= 0) or not np.isfinite(belt_top_z)):
        return False
    return all(value >= 0. for value in release_clearances(center, half, belt_top_z).values())


def release_clearances(center, half, belt_top_z):
    pose = belt_frame()
    local = pose[:3, :3].T @ (np.asarray(center)-pose[:3, 3])
    local_half = abs(pose[:3, :3].T) @ np.asarray(half)
    _, size = belt_geometry('placement_belt')
    # Use the planned orientation's world envelope, not an arbitrary-rotation sphere.
    return dict(inlet_m=float((local[0] - local_half[0]) - .10),
                outlet_m=float(size[0] - (local[0] + local_half[0])),
                side_m=float(size[1]/2 - (abs(local[1]) + local_half[1] + RELEASE_SIDE_MARGIN_M)),
                bottom_m=float((local[2] - local_half[2]) - belt_top_z))


def rebound_release_margin_passes(clearances):
    """Permit slightly less side clearance only when rebinding an existing route."""
    if os.environ.get('LITEARM_REBOUND_RELEASE_SIDE_MARGIN') != '1':
        return False
    inlet, outlet, side, bottom = (clearances[key] for key in ('inlet_m', 'outlet_m', 'side_m', 'bottom_m'))
    return bool(np.isfinite([inlet, outlet, side, bottom]).all()
                and min(inlet, outlet, bottom) >= 0.
                and -RELEASE_SIDE_MARGIN_M + REBOUND_RELEASE_SIDE_MARGIN_M <= side < 0.)


def release_centers_world(dimensions, half, belt_top_z, belt_width, *, downstream=False):
    pose = belt_frame()
    stations = (.30, .34, .38, .42, .54, .66, .78, .90) if downstream else (.30, .34, .38, .42)
    points = [pose[:3, :3] @ np.array([x, y, belt_top_z+half[2]+clearance]) + pose[:3, 3]
              for x in stations for y in (-.16, -.12, -.08, 0., .08)
              for clearance in (.035, .075)]
    return [p for p in points if release_center_is_safe(p, dimensions, half, belt_top_z, belt_width)]


def placement_centers(dimensions, half, belt_top_z, belt_width, search_mode):
    return release_centers_world(dimensions, half, belt_top_z, belt_width,
        downstream=search_mode == 'grid')


def release_position_valid(position):
    pose = belt_frame()
    _, size = belt_geometry('placement_belt')
    local = pose[:3, :3].T @ (np.asarray(position)-pose[:3, 3])
    return bool(0. < local[0] < size[0] and abs(local[1]) < size[1]/2 and local[2] > .18)


def pickup_plane():
    pose, size = belt_geometry('conveyor_belt')
    normal = pose[:3, 2]
    point = pose[:3, 3] + normal*size[2]/2
    return float(np.dot(normal, point)/normal[2]), float(np.arctan2(normal[0], normal[2]))


def install_constants():
    from isaaclab_pipeline import scene2_conveyor as source
    from .runtime_assets import static_boxes
    surface, size = belt_geometry('placement_belt')
    top = surface[2, 3] + size[2]/2
    bounds = pickup_corners_world()
    source.SCENE2_BELT_TOP_Z_M = float(top)
    source.SCENE2_BELT_WIDTH_M = float(belt_geometry('conveyor_belt')[1][1])
    source.SCENE2_SLOPE_HIGH_X_M = float(bounds[:, 0].min())
    source.SCENE2_SLOPE_LOW_X_M = float(bounds[:, 0].max())
    plane_height, plane_angle = pickup_plane()
    source.SCENE2_SLOPE_ANGLE_RAD = plane_angle
    source.SCENE2_ROBOT_BASE_W = np.asarray(BASE_POSITION)
    source.SCENE2_ROBOT_ROTATION_W = np.eye(3)
    source.SCENE2_PICKUP_MIN_B = bounds.min(0) - BASE_POSITION
    source.SCENE2_PICKUP_MAX_B = bounds.max(0) - BASE_POSITION
    source.SCENE2_CAMERA_ROI_MIN_XY_B_M = source.SCENE2_PICKUP_MIN_B[:2]
    source.SCENE2_CAMERA_ROI_MAX_XY_B_M = source.SCENE2_PICKUP_MAX_B[:2]
    source.SCENE2_TRANSFER_ZONE_W = np.array([surface[0, 3], -.30, top])
    source.SCENE2_TRANSFER_MIN_B = np.array([surface[0, 3]-size[1]/2, -size[0]/2, top])-BASE_POSITION
    source.SCENE2_TRANSFER_MAX_B = np.array([surface[0, 3]+size[1]/2, size[0]/2, top+.6])-BASE_POSITION
    source.scene2_static_cuboids_robot = static_boxes
    source.scene2_robot_base_position = lambda *args, **kwargs: np.asarray(BASE_POSITION)
    from isaaclab_pipeline import grasp_capture_visibility as visibility
    original_clear = visibility.clear_of_pickup_view
    original_bounds = visibility.observed_pickup_bounds
    def clear(points, camera, slope_x, half_width, belt_top, slope_angle, **kwargs):
        return original_clear(points, camera, slope_x, half_width, plane_height, plane_angle, **kwargs)
    def observed(points, camera, belt_top, slope_angle):
        return original_bounds(points, camera, plane_height, plane_angle)
    visibility.clear_of_pickup_view = clear
    visibility.observed_pickup_bounds = observed
    return source
