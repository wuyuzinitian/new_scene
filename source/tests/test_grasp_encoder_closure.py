import unittest
from isaaclab_pipeline.grasp_encoder_closure import EncoderClosure


class EncoderClosureContract(unittest.TestCase):
    def test_stopped_motion_before_endpoint_is_obstruction_not_grasp_proof(self):
        monitor=EncoderClosure(0.)
        for time in (.02,.03,.04,.05):monitor.observe(time,.3,0.)
        self.assertTrue(monitor.accepted)
        self.assertIn('not grasp proof',monitor.reason)

    def test_empty_closure_is_not_accepted(self):
        monitor=EncoderClosure(0.);monitor.observe(.4,.7,0.)
        self.assertTrue(monitor.done);self.assertFalse(monitor.accepted)

    def test_stationary_start_does_not_look_like_an_object(self):
        monitor=EncoderClosure(0.)
        for time in (.02,.03,.04,.8):monitor.observe(time,0.,0.)
        self.assertFalse(monitor.accepted);self.assertTrue(monitor.done)

    def test_movement_resets_obstruction_confirmation(self):
        monitor=EncoderClosure(0.);monitor.observe(.02,.3,0.);monitor.observe(.04,.31,.5)
        monitor.observe(.05,.32,0.);monitor.observe(.07,.32,0.)
        self.assertFalse(monitor.done)
        monitor.observe(.08,.32,0.);self.assertTrue(monitor.accepted)

    def test_invalid_encoder_fails_closed(self):
        monitor=EncoderClosure(0.);monitor.observe(.02,float('nan'),0.)
        self.assertTrue(monitor.done);self.assertFalse(monitor.accepted)

    def test_velocity_spikes_do_not_override_stationary_encoder_window(self):
        monitor=EncoderClosure(0.)
        for time,angle in ((.02,.20499),(.03,.20497),(.04,.20496),(.05,.20497)):
            monitor.observe(time,angle,.8)
        self.assertTrue(monitor.accepted)

    def test_sustained_encoder_movement_is_not_an_obstruction(self):
        monitor=EncoderClosure(0.)
        for i in range(1,11):monitor.observe(i*.01,.1+i*.001,0.)
        self.assertFalse(monitor.done)

    def test_invalid_initial_state_is_not_silently_used(self):
        with self.assertRaises(ValueError):EncoderClosure(float('nan'))
