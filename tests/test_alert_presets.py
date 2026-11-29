"""Sensitivity presets and the per-path post-to-chat switches."""

import unittest

from choppy_detector_gui.alert_presets import SENSITIVITY_PRESETS, apply_preset, detect_preset
from choppy_detector_gui.settings import DEFAULT_ALERT_CONFIG


class AlertPresetTests(unittest.TestCase):
    def test_defaults_are_normal(self):
        self.assertEqual(detect_preset(DEFAULT_ALERT_CONFIG), "normal")

    def test_apply_and_detect_round_trip(self):
        for name in SENSITIVITY_PRESETS:
            cfg = apply_preset(dict(DEFAULT_ALERT_CONFIG), name)
            self.assertEqual(detect_preset(cfg), name)

    def test_hand_edit_is_custom(self):
        cfg = dict(DEFAULT_ALERT_CONFIG, dropout_burst_min_count=17)
        self.assertEqual(detect_preset(cfg), "custom")

    def test_live_switches_block_paths(self):
        import live_analysis

        now = [1000.0]
        det = live_analysis.BalancedChoppyDetector(
            enable_twitch=False, clock=lambda: now[0],
            alert_config={"post_standard_alerts": False, "post_fast_alerts": False},
        )
        for i in range(6):
            det.record_detection(90.0, "test", True, current_time=now[0] + i)
        should, *_rest = det.should_send_alert(current_time=now[0] + 6)
        self.assertFalse(should)
        det.alert_config.update({"post_standard_alerts": True})
        should, _c, _s, _cd, path, _b = det.should_send_alert(current_time=now[0] + 6)
        self.assertTrue(should)
        self.assertEqual(path, "standard_window")


if __name__ == "__main__":
    unittest.main()
