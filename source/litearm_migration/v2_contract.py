"""Fail if the stable V2 runtime was edited while adapting the new robot."""
import hashlib
import json
from pathlib import Path
from .assets import ROOT

SNAPSHOT = Path('/data2/grasp_migration_snapshots/v2')
IMMUTABLE_PREFIXES = ('isaaclab_pipeline/', 'scripts/', 'train/', 'models/')


def verify(root=ROOT, snapshot=SNAPSHOT):
    checked, changes = [], []
    for row in (snapshot / 'SHA256SUMS').read_text().splitlines():
        expected, name = row.split(maxsplit=1)
        name = name.removeprefix('./')
        if not name.startswith(IMMUTABLE_PREFIXES):
            continue
        path = root / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        checked.append(name)
        if actual != expected:
            changes.append(name)
    if not checked or changes:
        raise RuntimeError(f'V2 protected runtime differs: {changes}')
    return dict(reference=str(snapshot), files_checked=len(checked), unchanged=True,
        scope=list(IMMUTABLE_PREFIXES), extra_adapter_files_not_in_snapshot_are_allowed=True)


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
