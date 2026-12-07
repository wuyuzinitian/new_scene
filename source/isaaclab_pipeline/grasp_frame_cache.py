"""Single-capture observation reuse for the serial GraspGen JSONL worker."""
import hashlib
import json
from pathlib import Path


MODEL_ONLY_FIELDS=frozenset(('id','out_dir','seed','num_grasps','max_candidates',
    'max_grasp_width_m','instance_rank','reuse_frame_observation','grasp_input_mode','first_instance_batch_only',
    'stable_point_sampling'))


def observation_key(request):
    values={key:value for key,value in request.items() if key not in MODEL_ONLY_FIELDS}
    for name in ('rgb','depth_npy'):
        path=Path(request[name]).resolve();stat=path.stat()
        values[name]=dict(path=str(path),size=stat.st_size,mtime_ns=stat.st_mtime_ns,
            ctime_ns=stat.st_ctime_ns,inode=stat.st_ino,device=stat.st_dev)
    encoded=json.dumps(values,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


class LastObservationCache:
    def __init__(self):
        self.key=None;self.value=None

    def prepare(self,request,build):
        enabled=request.get('reuse_frame_observation',True)
        if not isinstance(enabled,bool):
            raise ValueError('reuse_frame_observation must be a JSON boolean')
        key=observation_key(request)
        if enabled and self.key==key:
            return self.value,True,key
        self.key=None;self.value=None
        value=build(request)
        if observation_key(request)!=key:
            raise RuntimeError('RGB-D observation changed while preprocessing; request a fresh capture')
        if enabled:
            self.key=key;self.value=value
        return value,False,key
