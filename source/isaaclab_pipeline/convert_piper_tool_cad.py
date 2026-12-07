"""Convert supplied millimetre CAD into the Piper tool frame, in metres.

Run in an isolated CAD environment with cadquery, trimesh, scipy and lxml.
The 3MF build-plate translation is intentionally not an assembly placement.
"""
from pathlib import Path
import hashlib
import json
import xml.parsers.expat  # Load the interpreter's expat before OpenCascade's libraries.

import cadquery as cq
import numpy as np
import trimesh
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "piper_urdf" / "tool"


def convert():
    step = ROOT / "HPE4-50-MG02.stp"
    bracket = ROOT / "\u96f6\u4ef62.3MF"
    OUT.mkdir(parents=True, exist_ok=True)
    shape = cq.importers.importStep(str(step)).val()
    vertices, faces = shape.tessellate(0.08, 0.25)
    vertices = np.asarray([v.toTuple() for v in vertices])
    faces = np.asarray(faces)
    # User assembly dimension: bracket outer face to cup lip = 130 mm.
    # Face X=25, lip X=155; 81 mm CAD cup leaves 49 mm exposed rod.
    cup_vertices = np.column_stack((155.0 - vertices[:, 1], vertices[:, 0], vertices[:, 2])) * .001
    cup = trimesh.Trimesh(cup_vertices, faces, process=True)
    metal = vertices[faces, 1].mean(axis=1) >= 64.0
    for name, selected in [("hpe4_rubber", ~metal), ("hpe4_fitting", metal)]:
        mesh = trimesh.Trimesh(cup_vertices, faces[selected], process=True)
        mesh.export(OUT / f"{name}.stl")
    cup.convex_hull.export(OUT / "hpe4_collision.stl")

    scene = trimesh.load(str(bracket))
    if len(scene.geometry) != 1:
        raise ValueError("Expected one bracket part in the supplied 3MF")
    adapter = next(iter(scene.geometry.values())).copy()
    original_bracket_bounds = adapter.bounds.copy()
    v = adapter.vertices.copy()
    # Six mounting holes lie on original Z=0; the suction hole centre is
    # (0,-25,25). Keep the source mounting face on the wrist flange plane.
    adapter.vertices = np.column_stack((-v[:, 1], v[:, 0], v[:, 2] - 25.0)) * .001
    adapter.export(OUT / "adapter_visual.stl")
    # The bracket is clamped between two nuts.  Only the 42 mm section after
    # the cup-side nut reads as exposed rod; the threaded core through the
    # bracket and nuts is retained solely to make one connected rigid mesh.
    def axial_cylinder(radius, x_min, x_max, sections=64):
        part = trimesh.creation.cylinder(
            radius=radius, height=x_max - x_min, sections=sections
        )
        transform = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
        transform[:3, 3] = [(x_min + x_max) / 2, 0., 0.]
        part.apply_transform(transform)
        return part

    inner_nut = axial_cylinder(.01385, .012, .019, sections=6)
    threaded_core = axial_cylinder(.0085, .012, .074)
    outer_nut = axial_cylinder(.01385, .025, .032, sections=6)
    exposed_rod = axial_cylinder(.010, .032, .074)
    rod = trimesh.util.concatenate(
        [inner_nut, threaded_core, outer_nut, exposed_rod]
    )
    rod.export(OUT / 'extension_rod.stl')

    from scipy.spatial import ConvexHull, cKDTree
    hull = ConvexHull(cup.vertices)
    bounds = cup.bounds
    axes = [np.arange(lo + .006, hi - .005, .010) for lo, hi in bounds.T]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    inside = np.all(grid @ hull.equations[:, :3].T + hull.equations[:, 3] <= 1e-8, axis=1)
    centers = list(grid[inside])
    for x in np.linspace(.012, .074, 13):
        for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
            centers.append([x, .005*np.cos(angle), .005*np.sin(angle)])
    # Two conservative plate boxes preserve the L-shaped empty space.
    plate_boxes = [([.003, 0., -.022], [.044, .038, .006]),
                   ([.022, 0., 0.], [.006, .038, .050])]
    for center, size in plate_boxes:
        axes = [np.linspace(c-s/2+.003, c+s/2-.003, max(1, int(np.ceil(s/.008))))
                for c, s in zip(center, size)]
        centers.extend(np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3))
    samples = np.concatenate((cup.vertices, cup.triangles_center))
    distance, _ = cKDTree(centers).query(samples)
    missing = samples[distance > .0105]
    if len(missing):
        extra = np.clip(missing, bounds[0] + .006, bounds[1] - .006)
        _, ids = np.unique(np.round(extra / .002).astype(int), axis=0, return_index=True)
        centers.extend(extra[ids])
    centers = np.unique(np.round(centers, 7), axis=0)
    sphere_path = ROOT / "isaaclab_pipeline/config/piper_suction_spheres.yml"
    sphere_config = yaml.safe_load(sphere_path.read_text())
    sphere_config['collision_spheres']['ee_link'] = [
        {'center': p.tolist(), 'radius': .008} for p in centers]
    sphere_path.write_text(yaml.safe_dump(sphere_config, sort_keys=False))

    generated = sorted(OUT.glob("*.stl"))
    metadata = {
        "source_units": "millimetre", "mesh_units": "metre",
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [step, bracket]},
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in generated},
        "source_cup_tessellated_bounds_mm": [vertices.min(0).tolist(), vertices.max(0).tolist()],
        "source_bracket_bounds_mm": original_bracket_bounds.tolist(),
        "cup_bounds_ee_m": cup.bounds.tolist(), "adapter_bounds_ee_m": adapter.bounds.tolist(),
        "flange_to_ee_translation_m": [0., 0., .025],
        "tcp_ee_m": [.155, 0., 0.], "suction_axis_ee": [1., 0., 0.],
        "bracket_outer_face_to_lip_m": .130,
        "extension_rod": {"face_to_cup_rear_m": .049,
                          "visible_shaft_length_m": .042,
                          "shaft_diameter_m": .020,
                          "nut_thickness_m": .007,
                          "nut_across_flats_m": .02399,
                          "bracket_clamped_between_nuts": True,
                          "source_total_length_m": .122,
                          "bounds_ee_m": rod.bounds.tolist(),
                          "joint_model": "130 mm bracket-face-to-lip assembly; bracket clamped between two simplified nuts; hidden thread and spring travel omitted"},
        "tool_collision_sphere_count": len(centers),
        "adapter_collision_boxes_ee": plate_boxes,
        "bracket_mount_center_source_mm": [0., 0., 0.],
        "bracket_suction_hole_center_source_mm": [0., -25., 25.],
        "cad_tessellation_tolerance_mm": .08,
        "mass_properties": "Simulation mass remains an assumption, not a manufacturer specification",
    }
    (OUT / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(12, 6))
    for index, azimuth in enumerate([-55, 35]):
        ax = fig.add_subplot(1, 2, index + 1, projection="3d")
        for mesh, color in [(adapter, "#8b969d"), (rod, "#c6a256"), (cup, "#3a4247")]:
            ax.add_collection3d(Poly3DCollection(mesh.triangles * 1000, facecolor=color, edgecolor="none", alpha=1))
        ax.scatter([155], [0], [0], color="red", s=20)
        ax.set(xlim=(-30, 240), ylim=(-60, 60), zlim=(-60, 60), xlabel="Tool X (mm)", ylabel="Y", zlabel="Z")
        ax.set_box_aspect((2.25, 1, 1))
        ax.view_init(elev=20, azim=azimuth)
    fig.tight_layout()
    fig.savefig(OUT / "assembly_preview.png", dpi=150)
    plt.close(fig)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    convert()
