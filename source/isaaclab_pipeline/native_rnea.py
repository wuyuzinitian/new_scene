"""Optional content-checked adapter for batch calls to the installed Pinocchio."""
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


DIRECTORY = Path(__file__).resolve().parent / 'third_party/piper_dynamics_batch'


def native_rnea_files():
    return [DIRECTORY / 'rnea_batch.cpp',
            *sorted(DIRECTORY.glob('build.json')),
            *sorted(DIRECTORY.glob('_piper_dynamics_batch*.so'))]


def _load_native_rnea(directory, pin_version, numpy_version):
    try:
        manifest = json.loads((directory / 'build.json').read_text())
        name = manifest['binary']
        if (not isinstance(name, str) or Path(name).name != name
                or not name.startswith('_piper_dynamics_batch.') or not name.endswith('.so')):
            raise ValueError('invalid native batch filename')
        if (manifest['python_cache_tag'] != sys.implementation.cache_tag
                or manifest['pinocchio_version'] != pin_version
                or manifest['numpy_version'] != numpy_version):
            raise ValueError('native batch ABI/package versions differ; rebuild')
        binary, source = directory / name, directory / 'rnea_batch.cpp'
        for path, expected in ((binary, manifest['binary_sha256']),
                               (source, manifest['source_sha256'])):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError('native batch source/binary digest mismatch; rebuild')
        spec = importlib.util.spec_from_file_location('_piper_dynamics_batch', binary)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.inverse_dynamics_batch, 'pinocchio_native_batch'
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        # Only the optional implementation is unavailable. Scalar Pinocchio
        # still checks every original sample with the same physical model.
        return None, f'python_scalar: {type(exc).__name__}: {exc}'


@lru_cache(maxsize=1)
def load_native_rnea(pin_version, numpy_version):
    return _load_native_rnea(DIRECTORY, pin_version, numpy_version)
