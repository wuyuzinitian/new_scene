"""Use the V2 dynamics protocol and solver with the seven-axis model."""
import hashlib
import subprocess

from isaaclab_pipeline import dynamics_client as source
from .runtime_assets import DYNAMICS_URDF, URDF
from .assets import ROOT


def model_signature():
    digest = hashlib.sha256()
    for path in (URDF, DYNAMICS_URDF, ROOT / 'isaaclab_pipeline/dynamic_retiming.py',
                 ROOT / 'litearm_migration/runtime_overlay.py',
                 ROOT / 'isaaclab_pipeline/dynamics_client.py',
                 ROOT / 'isaaclab_pipeline/dynamics_worker.py'):
        digest.update(path.read_bytes())
    return digest.hexdigest()


class LiteArmDynamicsClient(source.DynamicsClient):
    def __init__(self):
        source.dynamics_model_signature = model_signature
        super().__init__()

    def _start_worker(self):
        self.process = subprocess.Popen([self._python, '-m', 'litearm_migration.dynamics_service'],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


if __name__ == '__main__':
    from .runtime_overlay import install
    install()
    from isaaclab_pipeline import dynamics_worker
    dynamics_worker.URDF = DYNAMICS_URDF
    dynamics_worker.main()
