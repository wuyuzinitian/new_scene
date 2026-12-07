"""Bounded departure proposals; every returned curve still needs collision proof."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .contact_escape import initial_contact_exit_depths, obstacle_sphere_penetrations


def fixed_face_gradients(samples, links, inverse_pose, dimensions, epsilon):
    samples, links = np.asarray(samples), np.asarray(links)
    inverse, half = np.asarray(inverse_pose), np.asarray(dimensions[:3])*.5
    if (samples.ndim != 3 or samples.shape[2] != 4 or samples.shape[1] != len(links)
            or samples.shape[0] < 3 or samples.shape[0] % 2 != 1
            or not np.isfinite(samples).all() or not np.isfinite(epsilon) or epsilon <= 0.):
        raise ValueError('Invalid symmetric sphere perturbations')
    initial, nearby = samples[:1], samples[1:]
    n = len(nearby)//2
    depths = obstacle_sphere_penetrations(initial, inverse, dimensions)[0]
    rotation = Rotation.from_quat(inverse[[4,5,6,3]]).as_matrix()
    gradients = []
    for link in np.unique(links[depths > 0.]):
        _, face = initial_contact_exit_depths(initial, links, link, inverse, dimensions)
        active = (links == link) & (initial[0,:,3] > 0.)
        values = nearby[:,active]
        local = values[...,:3] @ rotation.T + inverse[:3]
        radii = values[...,3,None]
        faces = np.concatenate([(half+radii-local).max(axis=1),
                                (half+radii+local).max(axis=1)], axis=1)
        gradients.append((faces[:n,face]-faces[n:,face])/(2*epsilon))
    return np.asarray(gradients).reshape(-1,n)


def gradient_departure_candidates(start, goal, limits, gradients, count=64):
    start, goal, limits, gradients = [np.asarray(a, dtype=float)
                                     for a in (start, goal, limits, gradients)]
    n = len(start)
    if (start.shape != (n,) or goal.shape != (n,) or limits.shape != (n,2)
            or gradients.ndim != 2 or gradients.shape[1] != n or count < 2
            or any(not np.isfinite(a).all() for a in (start,goal,limits,gradients))
            or np.any(limits[:,0] >= limits[:,1])):
        raise ValueError('Invalid release-gradient proposal input')
    if not len(gradients) or np.any(start < limits[:,0]) or np.any(start > limits[:,1]):
        return []
    if np.any(goal < limits[:,0]) or np.any(goal > limits[:,1]):
        return []
    u = np.linspace(0.,1.,count)[:,None]
    candidates = []
    for degree in (3,5):
        multiplier = 1. if degree == 3 else 2.
        low, high = (limits[:,0]-start)/multiplier, (limits[:,1]-start)/multiplier
        for weight in (.1,.2,1./3.,.5):
            desired = (goal-start)*weight
            for separation in (0.,.005,.015,.03):
                result = minimize(lambda v: .5*np.sum((v-desired)**2), np.clip(desired,low,high),
                    jac=lambda v: v-desired, bounds=list(zip(low,high)), method='SLSQP',
                    constraints=[dict(type='ineq', fun=lambda v: -gradients@v-separation,
                                      jac=lambda v: -gradients)],
                    options=dict(maxiter=30,ftol=1.e-10))
                if not result.success or not np.isfinite(result.x).all():
                    continue
                control = start+result.x
                if degree == 3:
                    rows = (1-u)**3*start+3*(1-u)**2*u*control+(3*(1-u)*u*u+u**3)*goal
                else:
                    rows = ((1-u)**5*start+5*(1-u)**4*u*control+10*(1-u)**3*u*u*(start+2*result.x)
                            +(10*(1-u)**2*u**3+5*(1-u)*u**4+u**5)*goal)
                candidates.append(dict(degree=degree,weight=weight,separation=separation,
                                       positions=rows,control_delta=result.x))
    return candidates
