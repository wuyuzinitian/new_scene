import numpy as np
import pytest

from litearm_migration.contact_seed import references


def test_contact_seed_is_branch_local_not_release_joints():
    rows = [dict(pre=np.arange(7)), dict(pre=-np.arange(7))]
    result = references(rows, [(0, 2), (2, 5)])
    assert result.shape == (5, 7)
    np.testing.assert_array_equal(result[:2], np.tile(np.arange(7), (2, 1)))
    np.testing.assert_array_equal(result[2:], np.tile(-np.arange(7), (3, 1)))
    result[0, 0] = 42
    assert rows[0]['pre'][0] == 0


def test_contact_spans_cannot_be_silently_misaligned():
    with pytest.raises(ValueError):
        references([dict(pre=np.zeros(7))], [(1, 3)])
    assert references([], []).shape == (0, 7)
