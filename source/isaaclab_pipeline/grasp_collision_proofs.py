"""Piper proof reuse with the jaw contact scope and source-hull policy bound."""
import copy


def default_contact_links(config):
    names=config.link_name_to_idx_map
    if 'graspgen_base' not in names:return ('ee_suction_link',)
    return tuple(name for name in ('graspgen_base','rq_left_inner_finger','rq_right_inner_finger',
        'rq_left_inner_finger_pad','rq_right_inner_finger_pad') if name in names)


def loaded_contact_key(planner,names,positions,target,links):
    if not getattr(planner,'reuse_loaded_collision_proofs',False):return None
    refiner=getattr(planner,'grasp_pad_refiner',None)
    policy=dict(type='jaw_attached_transfer_contact_escape_obb_v1',target=target,
        contact_link_names=sorted(set(links)),source_hull=None)
    if refiner is not None:
        try:
            policy['source_hull']=dict(minimum_gap_m=refiner.minimum_gap_m,
                neighbor_gap_m=refiner.neighbor_gap_m,refine_neighbors=refiner.refine_neighbors,
                rigid_link_policy=getattr(refiner,'rigid_link_refinement_policy',None),
                loaded_payload_policy=getattr(refiner,'loaded_payload_refinement_policy',None),
                loaded_hand_policy=getattr(refiner,'loaded_hand_refinement_policy',None),
                target=refiner.target,scene_targets=refiner.scene_targets,
                hulls={str(index):vars(hull) for index,hull in refiner.hulls.items()})
        except AttributeError:return None
    return planner._collision_proof_key(names,positions,policy)


def read_loaded_contact_proof(planner,key):
    proof=getattr(planner,'_jaw_loaded_collision_proofs',{}).get(key) if key is not None else None
    if proof is None:return None
    return dict(copy.deepcopy(proof),loaded_curve_proof_reused=True,proof_signature=key,
        proof_contact_scope='exact_named_jaw_links')


def remember_loaded_contact_proof(planner,key,report):
    if key is None or report.get('passed') is not True:return
    cache=getattr(planner,'_jaw_loaded_collision_proofs',None)
    if cache is None:cache=planner._jaw_loaded_collision_proofs={}
    if len(cache)>=16:cache.pop(next(iter(cache)))
    cache[key]=copy.deepcopy(report)
