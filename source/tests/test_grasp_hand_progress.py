from isaaclab_pipeline.grasp_hand_progress import HandProgressWatchdog


def test_stagnant_hand_is_not_granted_an_extension():
    watchdog=HandProgressWatchdog(.2,0.,.6)
    assert not watchdog.expired(.59,.2)
    assert watchdog.expired(.6,.2)


def test_moving_hand_can_finish_after_nominal_timeout_but_never_wait_forever():
    watchdog=HandProgressWatchdog(.25,0.,.6)
    for tick in range(101):
        assert not watchdog.expired(tick*.01,.25-.0024*tick)
    assert watchdog.expired(1.2,.0051)


def test_extension_ends_when_encoder_progress_stops():
    watchdog=HandProgressWatchdog(.2,0.,.6)
    assert not watchdog.expired(.55,.02)
    assert not watchdog.expired(.6,.02)
    assert watchdog.expired(.71,.02)
