"""Inspect active native contact buffers, never unused/stale buffer capacity."""
import numpy as np


def detailed_contact_tracking_required(contact_wrench_audit,pad_contact_model):
    from .grasp_materials import pad_contact_preset
    pad_contact_preset(pad_contact_model)
    return bool(contact_wrench_audit or pad_contact_model!='rigid')


def active_contact_separation(separations,counts,starts):
    separation=np.asarray(separations,dtype=float).reshape(-1)
    counts=np.asarray(counts);starts=np.asarray(starts)
    if (counts.shape!=starts.shape or counts.ndim!=2 or
            not np.issubdtype(counts.dtype,np.integer) or
            not np.issubdtype(starts.dtype,np.integer) or
            np.any(counts<0) or np.any(starts<0)):
        raise ValueError('Invalid native contact range buffers')
    active=[]
    for count,start in zip(counts.flat,starts.flat):
        if not count:continue
        stop=int(start)+int(count)
        if stop>len(separation):raise ValueError('Native contact range exceeds buffer capacity')
        active.extend(separation[int(start):stop])
    values=np.asarray(active)
    if not np.isfinite(values).all():raise ValueError('Nonfinite active native contact separation')
    minimum=float(values.min()) if len(values) else None
    return dict(active_contacts=len(values),minimum_separation_m=minimum,
        maximum_penetration_m=max(0.,-minimum) if minimum is not None else 0.)


def observe_finger_separation(scene,dt):
    rows=[]
    for side in ('left','right'):
        buffers=scene[f'{side}_parcel_contacts'].contact_physx_view.get_contact_data(dt=dt)
        arrays=[buffer.cpu().numpy() for buffer in (buffers[3],buffers[4],buffers[5])]
        rows.append(dict(side=side,**active_contact_separation(*arrays)))
    return dict(per_finger=rows,active_contacts=sum(row['active_contacts'] for row in rows),
        maximum_penetration_m=max(row['maximum_penetration_m'] for row in rows),
        scope='Native whole-inner-finger to parcel contact separation, not pad-only deformation')
