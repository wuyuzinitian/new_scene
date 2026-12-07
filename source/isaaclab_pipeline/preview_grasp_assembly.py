"""Static actual-mesh assembly review, independent of scene/grasp generation."""
import importlib.util
from pathlib import Path
from urllib.parse import unquote,urlparse
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from isaaclab_pipeline.grasp_asset import ROOT,URDF,DRIVE_JOINT,link_poses,origin_transform


def main():
    helper=ROOT.parent/'mechanical_design/piper_robotiq_2f140_adapter_v0/build_adapter.py'
    spec=importlib.util.spec_from_file_location('adapter_render',helper)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    root=ET.parse(URDF).getroot()
    joints=dict(zip((f'joint{i}' for i in range(1,7)),[0.,1.,-1.5,0.,.5,0.]))
    joints[DRIVE_JOINT]=.25
    poses=link_poses(root,joints);meshes=[]
    scene=trimesh.Scene()
    for link in root.findall('link'):
        name=link.get('name')
        for i,visual in enumerate(link.findall('visual')):
            g=visual.find('geometry');element=g.find('mesh')
            if element is not None:
                mesh=trimesh.load_mesh(unquote(urlparse(element.get('filename')).path))
                mesh.apply_scale(np.fromstring(element.get('scale','1 1 1'),sep=' '))
            elif g.find('box') is not None:
                mesh=trimesh.creation.box(np.fromstring(g.find('box').get('size'),sep=' '))
            elif g.find('cylinder') is not None:
                c=g.find('cylinder');mesh=trimesh.creation.cylinder(float(c.get('radius')),float(c.get('length')))
            else:
                raise ValueError(f'Unsupported visual geometry {name}')
            mesh.apply_transform(poses[name]@origin_transform(visual.find('origin')))
            color='#258d9b' if name=='adapter_link' else '#777f86' if name=='coupling_link' else '#242b31' if name.startswith('rq_') else '#b1b7bd'
            mesh.visual.face_colors=np.tile(np.asarray(matplotlib.colors.to_rgba(color))*255,
                                            (len(mesh.faces),1)).astype(np.uint8)
            scene.add_geometry(mesh.copy(),geom_name=f'{name}_{i}')
            mesh.apply_scale(1000.)
            meshes.append((name,mesh,color))
    fig=plt.figure(figsize=(15,8),layout='constrained')
    for i,close in enumerate((False,True),1):
        ax=fig.add_subplot(1,2,i)
        selected=[(m,c) for n,m,c in meshes if not close or n.startswith('rq_') or n in ('adapter_link','coupling_link','link6')]
        ax.imshow(module.vtk_image(selected));ax.set_axis_off()
        ax.set_title('Wrist / adapter / coupling / real articulated 2F-140' if close else 'Complete Piper + Robotiq assembly',fontsize=13)
    fig.suptitle('Independent grasp branch | static pose only, not a successful pick',fontsize=16)
    fig.supxlabel('Teal: review adapter. Coupling envelope/mass are simulation assumptions; no old suction rod.',fontsize=11)
    out=ROOT/'robot_assets/piper_robotiq_assembly_preview.png'
    fig.savefig(out,dpi=160);plt.close(fig)
    scene.export(ROOT/'robot_assets/piper_robotiq_assembly_preview.glb')
    assert .2<float(np.max(scene.extents))<2., 'Assembly export must be metre scale'
    print(out)


if __name__=='__main__':
    main()
