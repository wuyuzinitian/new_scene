"""Render actual URDF visual meshes without starting physics or perception."""
from pathlib import Path
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from isaaclab_pipeline.piper_asset import ensure_piper_scene2_urdf, PIPER_TOOL_DIR


def origin_transform(node):
    transform = np.eye(4)
    if node is not None:
        transform[:3, 3] = np.fromstring(node.get('xyz', '0 0 0'), sep=' ')
        transform[:3, :3] = Rotation.from_euler(
            'xyz', np.fromstring(node.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return transform


def main():
    root = ET.parse(ensure_piper_scene2_urdf()).getroot()
    # Bent, static display pose only; not a motion-plan or collision approval.
    angles = dict(zip((f'joint{i}' for i in range(1, 7)), [0., 1.0, -1.5, 0., .5, 0.]))
    poses = {'base_footprint': np.eye(4)}
    pending = list(root.findall('joint'))
    while pending:
        advanced = False
        for joint in pending[:]:
            parent = joint.find('parent').get('link')
            if parent not in poses:
                continue
            transform = origin_transform(joint.find('origin'))
            if joint.get('type') in ('revolute', 'continuous'):
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                rotation = np.eye(4)
                rotation[:3, :3] = Rotation.from_rotvec(axis * angles[joint.get('name')]).as_matrix()
                transform = transform @ rotation
            poses[joint.find('child').get('link')] = poses[parent] @ transform
            pending.remove(joint)
            advanced = True
        if not advanced:
            raise ValueError('Disconnected URDF tree')
    meshes = []
    for link in root.findall('link'):
        for visual in link.findall('visual'):
            element = visual.find('geometry/mesh')
            if element is None:
                continue
            filename = unquote(urlparse(element.get('filename')).path)
            mesh = trimesh.load_mesh(filename)
            mesh.apply_transform(poses[link.get('name')] @ origin_transform(visual.find('origin')))
            name = Path(filename).name
            color = '#3c4349' if 'rubber' in name else '#bca060' if 'rod' in name else '#b5bcc4'
            meshes.append((mesh, color, link.get('name')))
    fig = plt.figure(figsize=(16, 9), facecolor='white')
    for index, closeup in enumerate([False, True]):
        ax = fig.add_subplot(1, 2, index+1, projection='3d')
        selected = [m for m in meshes if not closeup or m[2] in ('link5', 'link6', 'ee_link')]
        for mesh, color, _ in selected:
            ax.add_collection3d(Poly3DCollection(mesh.triangles, facecolors=color,
                                                edgecolor='none', shade=True,
                                                lightsource=matplotlib.colors.LightSource(azdeg=225, altdeg=45)))
        vertices = np.concatenate([m.vertices for m, _, _ in selected])
        center = (vertices.min(0) + vertices.max(0)) / 2
        radius = np.max(np.ptp(vertices, axis=0)) * .56
        ax.set(xlim=(center[0]-radius, center[0]+radius),
               ylim=(center[1]-radius, center[1]+radius),
               zlim=(center[2]-radius, center[2]+radius))
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=20, azim=-65)
        ax.set_axis_off()
        ax.set_title('Piper complete assembly' if not closeup else 'Flange - bracket - rod - HPE4 cup', fontsize=16)
    fig.suptitle(
        'Bracket outer face to suction lip: 130 mm | visible shaft after outer nut: 42 mm',
        fontsize=18,
    )
    fig.tight_layout()
    output = PIPER_TOOL_DIR / 'piper_complete_assembly.png'
    fig.savefig(output, dpi=160, facecolor='white')
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
