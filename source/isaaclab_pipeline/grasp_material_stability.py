"""Passive settling diagnostics, never a substitute for physical grasp validation."""
import numpy as np


def passive_stability_report(settled_positions,positions,velocities):
    reference=np.asarray(settled_positions,dtype=float)
    p=np.asarray(positions,dtype=float);v=np.asarray(velocities,dtype=float)
    if (reference.ndim!=2 or reference.shape[1]!=3 or p.ndim!=3 or
            p.shape[1:]!=reference.shape or p.shape[0]<2 or v.shape!=(*p.shape[:2],6) or
            not all(np.isfinite(x).all() for x in (reference,p,v))):
        raise ValueError('Invalid passive settling measurements')
    drift=np.linalg.norm(p-p[0],axis=2).max(axis=0)
    linear=np.linalg.norm(v[:,:,:3],axis=2).max(axis=0)
    angular=np.linalg.norm(v[:,:,3:],axis=2).max(axis=0)
    rows=[dict(index=i,post_settle_translation_m=float(np.linalg.norm(p[-1,i]-reference[i])),
        tail_drift_m=float(drift[i]),tail_peak_linear_m_s=float(linear[i]),
        tail_peak_angular_rad_s=float(angular[i]),
        stable=bool(drift[i]<=.010 and linear[i]<=.005 and angular[i]<=.05))
        for i in range(len(reference))]
    return dict(diagnostic_only=True,sorting_task_verified=False,calibrated=False,
        thresholds_assumed=dict(tail_drift_m=.010,peak_linear_m_s=.005,peak_angular_rad_s=.05),
        samples=len(p),all_passively_stable=all(row['stable'] for row in rows),parcels=rows)
