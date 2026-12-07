from types import SimpleNamespace

import pytest

from isaaclab_pipeline.grasp_alignment_profile import apply_handoff_profile,SOURCE_HANDOFF_ENV


def test_source_profile_applies_all_handoff_settings():
    env={};report={}
    apply_handoff_profile(SimpleNamespace(piper_profile='source'),report,env)
    assert env==SOURCE_HANDOFF_ENV
    assert report['handoff_policy']['source_policy_matches']


def test_source_rejects_hidden_mixed_profiles_without_partial_mutation():
    env={'GRASP_PARALLEL_OPENING':'0'}
    with pytest.raises(ValueError,match='experiment'):
        apply_handoff_profile(SimpleNamespace(piper_profile='source'),{},env)
    assert env=={'GRASP_PARALLEL_OPENING':'0'}


def test_experiment_preserves_explicit_ablation_without_defaults():
    env={'GRASP_PARALLEL_OPENING':'0'};report={}
    apply_handoff_profile(SimpleNamespace(piper_profile='experiment'),report,env)
    assert env=={'GRASP_PARALLEL_OPENING':'0'}
    assert not report['handoff_policy']['source_policy_matches']
