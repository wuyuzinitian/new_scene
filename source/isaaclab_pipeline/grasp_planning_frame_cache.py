"""Single-flight planning preparation, separate from perception observation caching."""
from collections import OrderedDict
from concurrent.futures import Future
import copy
import hashlib
from pathlib import Path
import threading
from zipfile import ZipFile

import numpy as np


def signature(value):
    def encode(item):
        if isinstance(item,np.ndarray):
            array=np.ascontiguousarray(item)
            return ('array',array.dtype.str,array.shape,array.tobytes())
        if isinstance(item,np.generic):return item.item()
        if isinstance(item,dict):return tuple((key,encode(item[key])) for key in sorted(item))
        if isinstance(item,(list,tuple)):return tuple(encode(x) for x in item)
        if isinstance(item,(set,frozenset)):return tuple(sorted(encode(x) for x in item))
        if item is None or isinstance(item,(str,bool,int,float)):return item
        raise TypeError('Unsupported frame-cache dependency')
    return hashlib.sha256(repr(encode(value)).encode()).hexdigest()


def _freeze(value):
    if isinstance(value,np.ndarray):value.setflags(write=False)
    elif isinstance(value,dict):
        for item in value.values():_freeze(item)
    elif isinstance(value,(list,tuple)):
        for item in value:_freeze(item)
    return value


def _view(value):
    if isinstance(value,np.ndarray):return value
    if isinstance(value,dict):return {key:_view(item) for key,item in value.items()}
    if isinstance(value,list):return [_view(item) for item in value]
    if isinstance(value,tuple):return tuple(_view(item) for item in value)
    return value


class FramePreparation:
    def __init__(self,identity,poses,scores,masks,observation):
        self.identity=identity
        self.poses,self.scores,self.masks,self.observation=_freeze((poses,scores,masks,observation))
        self.lock=threading.RLock();self.values=OrderedDict();self.pending={}
        self.stats=dict(frame_loads=1,frame_hits=0)

    def memo(self,kind,key,compute,*,mutable=False):
        token=(kind,key)
        with self.lock:
            if token in self.values:
                self.stats[kind+'_hits']=self.stats.get(kind+'_hits',0)+1
                self.values.move_to_end(token);value=self.values[token]
                return copy.deepcopy(value) if mutable else _view(value)
            future=self.pending.get(token);owner=future is None
            if owner:future=self.pending[token]=Future()
        if not owner:
            value=future.result()
            with self.lock:self.stats[kind+'_joined']=self.stats.get(kind+'_joined',0)+1
            return copy.deepcopy(value) if mutable else _view(value)
        try:
            value=compute()
            saved=copy.deepcopy(value) if mutable else _freeze(value)
            with self.lock:
                self.values[token]=saved;self.pending.pop(token,None)
                self.stats[kind+'_builds']=self.stats.get(kind+'_builds',0)+1
                while len(self.values)>1024:self.values.popitem(last=False)
                future.set_result(saved)
            return copy.deepcopy(saved) if mutable else _view(saved)
        except BaseException as error:
            with self.lock:self.pending.pop(token,None);future.set_exception(error)
            raise

    def statistics(self):
        with self.lock:return dict(self.stats)


_LOCK=threading.RLock()
_FRAMES=OrderedDict()


def _file_identity(path):
    stat=path.stat()
    # Timestamp resolution can coalesce rapid in-place writes. Read only NPZ
    # directory checksums, not/decompress the dense point cloud and masks again.
    with ZipFile(path) as archive:
        members=tuple((info.filename,info.CRC,info.file_size,info.compress_size)
            for info in archive.infolist())
    return (str(path.resolve()),stat.st_dev,stat.st_ino,stat.st_size,
        stat.st_mtime_ns,stat.st_ctime_ns,members)


def load_frame(predictions):
    path=Path(predictions);observed=path.parent/'observed_instances.npz'
    identity=(_file_identity(path),_file_identity(observed))
    with _LOCK:
        if identity in _FRAMES:
            frame=_FRAMES[identity];_FRAMES.move_to_end(identity)
            with frame.lock:frame.stats['frame_hits']+=1
            return frame
        with np.load(path,allow_pickle=False) as data:
            poses=data['poses_robot_m'].copy();scores=data['scores'].copy()
            masks=data['candidate_mask_indices'].copy() if 'candidate_mask_indices' in data else None
        with np.load(observed,allow_pickle=False) as data:
            observation={key:data[key].copy() for key in ('masks','pixels','points_robot_m','points_camera_m')}
            if masks is None:masks=np.full(len(poses),int(data['target_mask_index']),dtype=np.int64)
        if identity!=(_file_identity(path),_file_identity(observed)):
            raise RuntimeError('RGB-D prediction files changed during frame preparation')
        frame=FramePreparation(identity,poses,scores,masks,observation)
        _FRAMES[identity]=frame
        while len(_FRAMES)>3:_FRAMES.popitem(last=False)
        return frame
