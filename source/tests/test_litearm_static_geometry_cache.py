from types import SimpleNamespace
import numpy as np
import pytest

from litearm_migration import fixed_mount as mount


@pytest.fixture
def geometry(tmp_path, monkeypatch):
    mesh = tmp_path/'base.stl'
    mesh.write_bytes(b'first')
    urdf = tmp_path/'litearm_robotiq.urdf'
    urdf.write_text(f'<robot><link name="base_link"><collision><geometry>'
                    f'<mesh filename="{mesh}"/></geometry></collision></link></robot>')
    calls = []
    def load(path, **kwargs):
        calls.append(path)
        return SimpleNamespace(vertices=np.array([[-1., -2., -3.], [1., 2., 3.]]))
    monkeypatch.setattr(mount, 'OUTPUT', tmp_path)
    monkeypatch.setattr(mount.trimesh, 'load_mesh', load)
    monkeypatch.setattr(mount, 'world_from_base', lambda: np.eye(4))
    mount._mesh_path.cache_clear()
    mount._mesh_bounds.cache_clear()
    yield mesh, urdf, calls
    mount._mesh_path.cache_clear()
    mount._mesh_bounds.cache_clear()


def test_geometry_reused_without_aliasing(geometry):
    _, _, calls = geometry
    center, _, half = mount.base_box()
    np.testing.assert_array_equal(half, [1, 2, 3])
    center[:] = 100
    half[:] = 100
    again, _, half = mount.base_box()
    np.testing.assert_array_equal(again, [0, 0, 0])
    np.testing.assert_array_equal(half, [1, 2, 3])
    assert len(calls) == 1


def test_mesh_change_invalidates(geometry):
    mesh, _, calls = geometry
    mount.base_box()
    mesh.write_bytes(b'changed mesh')
    mount.base_box()
    assert len(calls) == 2


def test_urdf_mesh_change_invalidates(geometry):
    mesh, urdf, calls = geometry
    mount.base_box()
    other = mesh.with_name('other.stl')
    other.write_bytes(b'other')
    urdf.write_text(urdf.read_text().replace(str(mesh), str(other)))
    mount.base_box()
    assert len(calls) == 2
    assert calls[-1] == str(other)


def test_world_pose_still_checked_each_call(geometry):
    box = dict(name='obstacle', center=[10., 0., 0.],
               dimensions=[1., 1., 1.], quaternion_wxyz=[1., 0., 0., 0.])
    mount.validate_world([box])
    box['center'] = [0., 0., 0.]
    with pytest.raises(ValueError, match='intersects'):
        mount.validate_world([box])
    assert len(geometry[2]) == 1


def test_separating_face_skips_cross_axes(geometry, monkeypatch):
    def unexpected_cross(*args):
        raise AssertionError('A face axis already separates this obstacle')

    monkeypatch.setattr(mount.np, 'cross', unexpected_cross)
    mount.validate_world([dict(name='separated', center=[10., 0., 0.],
        dimensions=[1., 1., 1.], quaternion_wxyz=[1., 0., 0., 0.])])


def test_mount_rotation_not_cached(geometry, monkeypatch):
    mount.base_box()
    frame = np.eye(4)
    frame[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    monkeypatch.setattr(mount, 'world_from_base', lambda: frame)
    np.testing.assert_array_equal(mount.base_box()[1], frame[:3, :3])
