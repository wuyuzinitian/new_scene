import unittest

from scripts.audit_grasp_closing_envelope import observed_closing_bound


class ClosingEnvelopeAuditTests(unittest.TestCase):
    def test_off_centre_visible_patch_uses_symmetric_aperture_not_span(self):
        geometry=dict(observed_width_m=.002,contact_aperture_m=.09)
        self.assertAlmostEqual(observed_closing_bound(geometry,[0.,.7],[.14,0.]),.25)

    def test_full_open_and_closed_endpoints(self):
        for aperture,angle in ((.14,0.),(0.,.7)):
            self.assertAlmostEqual(observed_closing_bound(
                dict(contact_aperture_m=aperture),[0.,.7],[.14,0.]),angle)

    def test_invalid_lookup_or_aperture_rejected_instead_of_clamped(self):
        for aperture,angles,gaps in ((float('nan'),[0.,.7],[.14,0.]),
                (.15,[0.,.7],[.14,0.]),(.1,[.7,0.],[.14,0.]),
                (.1,[0.,.7],[0.,.14])):
            with self.assertRaises(ValueError):
                observed_closing_bound(dict(contact_aperture_m=aperture),angles,gaps)
