"""Evaluate every large-tool self-collision pair with cuRobo's native fast kernel."""
import torch


CHECKS_PER_THREAD=8


def pair_shards(matrix,sphere_count,checks_per_thread=CHECKS_PER_THREAD):
    if matrix.shape!=(sphere_count,sphere_count) or sphere_count>=1024:
        raise ValueError('Unsupported self-collision matrix')
    if not torch.equal(matrix,matrix.T) or torch.any(torch.diag(matrix)!=0):
        raise ValueError('Expected symmetric off-diagonal self-collision pairs')
    pairs=torch.triu(matrix!=0,diagonal=1).nonzero().to(dtype=torch.int16)
    threads=((sphere_count+31)//32)*32
    capacity=threads*checks_per_thread
    result=[]
    for offset in range(0,len(pairs),capacity):
        rows=pairs[offset:offset+capacity]
        locations=torch.full((capacity,2),-1,dtype=torch.int16,device=matrix.device)
        locations[:len(rows)]=rows
        result.append(locations.flatten())
    return result


class _ShardedDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx,robot_spheres,cost):
        from curobo.curobolib.geom import get_self_collision_distance
        cost.update_batch_size(robot_spheres)
        shape=tuple(robot_spheres.shape)
        config=cost.self_collision_kin_config
        cache=getattr(cost,'_grasp_complete_pair_shards',None)
        signature=(config.collision_matrix.data_ptr(),int(config.collision_matrix._version),shape[-2])
        if cache is None or cache[0]!=signature:
            cache=(signature,pair_shards(config.collision_matrix,shape[-2]))
            cost._grasp_complete_pair_shards=cache
        scratch=getattr(cost,'_grasp_shard_scratch',None)
        if scratch is None or scratch[0]!=shape:
            scratch=(shape,torch.zeros_like(cost._out_distance),torch.zeros_like(cost._out_vec),
                torch.zeros_like(cost._sparse_sphere_idx))
            cost._grasp_shard_scratch=scratch
        _,distance,gradient,sparse=scratch
        cost._out_distance.zero_();cost._out_vec.zero_()
        for locations in cache[1]:
            distance.zero_();gradient.zero_();sparse.zero_()
            get_self_collision_distance(distance,gradient,sparse,robot_spheres,config.offset,
                cost.weight,config.collision_matrix,locations,locations.numel(),shape[0]*shape[1],
                shape[2],bool(ctx.needs_input_grad[0]),CHECKS_PER_THREAD,True)
            better=distance>cost._out_distance
            cost._out_vec.copy_(torch.where(better[...,None,None],gradient,cost._out_vec))
            cost._out_distance.copy_(torch.maximum(distance,cost._out_distance))
        ctx.return_loss=cost.return_loss
        ctx.save_for_backward(cost._out_vec)
        return cost._out_distance.clone()

    @staticmethod
    def backward(ctx,incoming):
        gradient=None
        if ctx.needs_input_grad[0]:
            gradient=ctx.saved_tensors[0]
            if ctx.return_loss:gradient=gradient*incoming[...,None,None]
        return gradient,None


def sharded_self_collision(cost,robot_spheres):
    distance=_ShardedDistance.apply(robot_spheres,cost)
    return torch.where(distance>0,distance+1.,distance) if cost.classify else distance
