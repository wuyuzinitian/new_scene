import numpy as np
from isaaclab_pipeline.grasp_capture_visibility import clear_of_pickup_view
from isaaclab_pipeline.grasp_capture_visibility import observed_pickup_bounds


def test_oblique_camera_detects_occlusion_and_clearance():
    corners=np.array([[x,y,z] for x in (-.02,.02) for y in (-.02,.02) for z in (-.02,.02)])
    camera=np.array([-.5,0.,1.])
    args=(camera,(-.6,0.),.2,0.,0.)
    assert not clear_of_pickup_view(corners+[-.3,0.,.1],*args)
    assert clear_of_pickup_view(corners+[.4,0.,.1],*args)
    # The box is outside the footprint in XY but projects into it.
    assert not clear_of_pickup_view(corners+[-.65,0.,.5],[-1.,0.,1.],(-.6,0.),.2,0.,0.)


def test_invalid_geometry_never_authorizes_capture():
    assert not clear_of_pickup_view(np.full((8,3),np.nan),[0,0,1],(-1,0),.2,0.,0.)


def test_observed_envelope_keeps_held_occlusion_but_excludes_empty_slope():
    corners=np.array([[x,y,z] for x in (-.02,.02) for y in (-.02,.02) for z in (-.02,.02)])
    camera=np.array([0.,0.,1.])
    scene=corners+[-.4,0.,.1]
    bounds=observed_pickup_bounds(scene,camera,0.,0.)
    args=(camera,(-.6,0.),.2,0.,0.)
    assert not clear_of_pickup_view(scene,*args,observed_bounds=bounds)
    empty_region=corners+[-.1,0.,.1]
    assert not clear_of_pickup_view(empty_region,*args)
    assert clear_of_pickup_view(empty_region,*args,observed_bounds=bounds)
    assert observed_pickup_bounds(scene*np.nan,camera,0.,0.) is None


def test_observed_envelope_contains_every_projected_point_on_slope():
    points=np.random.default_rng(42).uniform([-.6,-.2,.2],[-.3,.2,.4],(100,3))
    camera=np.array([-.5,-.45,.82]);angle=np.deg2rad(15.)
    bounds=observed_pickup_bounds(points,camera,.1,angle)
    normal=np.array([np.tan(angle),0.,1.]);rays=points-camera
    projected=camera+((.1-camera@normal)/(rays@normal))[:,None]*rays
    assert np.all(projected[:,:2]>=bounds[0]) and np.all(projected[:,:2]<=bounds[1])
