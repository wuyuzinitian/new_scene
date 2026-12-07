"""Use each pregrasp branch as the numerical IK reference for its contact line."""
import numpy as np


def references(rows, spans):
    if len(rows) != len(spans):
        raise ValueError('Contact rows and spans must match')
    result = []
    cursor = 0
    for row, (first, last) in zip(rows, spans):
        pre = np.asarray(row['pre'], dtype=float)
        if first != cursor or last < first or pre.shape != (7,) or not np.isfinite(pre).all():
            raise ValueError('Expected contiguous contact spans and seven finite pregrasp joints')
        result.extend([pre]*int(last-first))
        cursor = last
    return np.asarray(result, dtype=float).reshape(-1, 7)
