from litearm_migration.release_tracking import wait_for_endpoint


def outcome(samples, limit=100):
    stream = iter(samples)
    calls = []
    report = wait_for_endpoint(lambda: next(stream), lambda: calls.append(True), .002, .04, limit)
    assert len(calls) == report['settle_steps']
    return report


def test_ready_release_does_not_wait():
    assert outcome([(.01, True)]) == dict(passed=True, initial_joint_error_rad=.01,
        final_joint_error_rad=.01, measured_footprint_inside=True, settle_steps=0)


def test_small_tracking_and_footprint_error_can_settle():
    report = outcome([(.06, False), (.03, False), (.02, True)])
    assert report['passed'] and report['settle_steps'] == 2


def test_archived_large_error_does_not_command_blind_motion():
    report = outcome([(.62258, False)])
    assert not report['passed'] and report['settle_steps'] == 0


def test_bad_footprint_and_nonfinite_measurement_cannot_release():
    assert not outcome([(.01, False), (.01, False)], 1)['passed']
    assert not outcome([(float('inf'), True)])['passed']
