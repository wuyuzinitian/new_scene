"""JSON serialization shared by task adapters and the vendored runtime."""
import json
from pathlib import Path
import numpy as np


def write_json(path, value):
    def encode(item):
        if isinstance(item,Path):
            return str(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    Path(path).write_text(json.dumps(value, default=encode, indent=2) + '\n')
