"""Read-only attribution of failed native proxy checks; not collision authority."""
import copy
import numpy as np
from .contact_escape import obstacle_sphere_penetrations


def proxy_collision_report(planner, names, joints):
    with planner._motion_gen_lock:
        ordered=np.asarray(joints,dtype=float)[[names.index(name) for name in planner.joint_names]]
        state=planner.motion_gen.kinematics.get_state(planner.tensor_args.to_device(ordered[None]))
        spheres=state.get_link_spheres().detach().cpu().numpy()
        config=planner.motion_gen.kinematics.kinematics_config
        links=config.link_sphere_idx_map.detach().cpu().numpy()
        labels={int(value):name for name,value in config.link_name_to_idx_map.items()}
        checker=planner.motion_gen.world_collision
        sizes,poses,enabled=[value[0].detach().cpu().numpy() for value in checker._cube_tensor_list]
        hits=[]
        for index,obstacle in enumerate(checker._env_obbs_names[0]):
            if not obstacle or not enabled[index]:continue
            depths=obstacle_sphere_penetrations(spheres,poses[index],sizes[index])[0]
            for link in np.unique(links[depths>0.]):
                depth=float(np.max(depths[links==link]))
                hits.append(dict(obstacle=obstacle,link=labels.get(int(link),str(link)),
                    proxy_penetration_m=depth))
        return dict(native_proxy_world_hits=sorted(hits,key=lambda row:-row['proxy_penetration_m'])[:8],
            source_hull_refinement_enabled=getattr(planner,'grasp_pad_refiner',None) is not None,
            last_source_hull_rejections=copy.deepcopy(getattr(
                getattr(planner,'grasp_pad_refiner',None),'last_rejections',[])),
            diagnostic_only=True,proxy_overlap_is_not_exact_mesh_collision=True,
            acceptance_unchanged=True)
