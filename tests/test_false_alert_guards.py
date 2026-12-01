"""Guards added after the BRB-loop false alerts (Offline Alerts samples)."""

import unittest

import numpy as np

from choppy_detector_gui.obs_settings_binding import is_form_dirty, read_form_values
from choppy_detector_gui.settings import AppSettings, ObsWebSocketSettings, parse_scene_list
from test_detector_regression import load_detector, make_detector

SR = 44100


def tone(seconds, level=0.1):
    t = np.arange(int(SR * seconds)) / SR
    return (level * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def detector_with_baseline(rms=0.07):
    module = load_detector()
    detector = make_detector(module)
    detector.sample_rate = SR
    detector.baseline_stats["rms_history"].extend([rms] * 100)
    detector.baseline_stats["established_baseline"] = True
    return detector


class EnvelopeDipTests(unittest.TestCase):
    def test_single_short_blip_is_not_an_envelope_break(self):
        audio = tone(1.0)
        audio[22050:22050 + int(SR * 0.007)] = 0.0  # 7 ms, like the looping BRB media
        choppy, _ = detector_with_baseline().envelope_discontinuity_detector(audio)
        self.assertFalse(choppy)

    def test_repeated_short_dropouts_still_break_the_envelope(self):
        audio = tone(1.0)
        for start in (8000, 20000, 32000):
            audio[start:start + int(SR * 0.007)] = 0.0
        choppy, _ = detector_with_baseline().envelope_discontinuity_detector(audio)
        self.assertTrue(choppy)


class GapEdgeTests(unittest.TestCase):
    def test_hard_cut_gap_has_hard_edge(self):
        audio = tone(1.0)
        audio[10000:10000 + int(SR * 0.6)] = 0.0
        self.assertTrue(detector_with_baseline()._long_gap_has_hard_edge(audio, 500))

    def test_faded_gap_has_no_hard_edge(self):
        audio = tone(1.0)
        fade = int(SR * 0.08)
        audio[10000 - fade:10000] *= np.linspace(1.0, 0.0, fade, dtype=np.float32) ** 4
        audio[10000:10000 + int(SR * 0.6)] = 0.0
        rise = 10000 + int(SR * 0.6)
        audio[rise:rise + fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32) ** 4
        self.assertFalse(detector_with_baseline()._long_gap_has_hard_edge(audio, 500))


class DetectionPauseTests(unittest.TestCase):
    def test_pause_and_resume_report_changes_and_arm_warmup(self):
        detector = detector_with_baseline()
        self.assertTrue(detector.set_detection_paused("OBS scene 'BRB'"))
        self.assertFalse(detector.set_detection_paused("OBS scene 'BRB'"))
        before = detector.stream_warmup_until
        self.assertTrue(detector.set_detection_paused(""))
        self.assertEqual(detector.detection_paused_reason, "")
        self.assertGreater(detector.stream_warmup_until, before)


class SettingsTests(unittest.TestCase):
    def test_old_default_depth_is_upgraded_but_custom_values_are_kept(self):
        settings = AppSettings.from_dict({
            "advanced_thresholds": {"modulation_burst_min_depth": 0.44, "modulation_mid_silence_min_depth": 0.6},
        })
        self.assertEqual(settings.advanced_thresholds["modulation_burst_min_depth"], 0.90)
        self.assertEqual(settings.advanced_thresholds["modulation_mid_silence_min_depth"], 0.6)
        self.assertEqual(settings.settings_version, 2)

    def test_upgraded_settings_are_not_migrated_again(self):
        settings = AppSettings.from_dict({
            "settings_version": 2,
            "advanced_thresholds": {"modulation_burst_min_depth": 0.44},
        })
        self.assertEqual(settings.advanced_thresholds["modulation_burst_min_depth"], 0.44)

    def test_pause_scenes_round_trip_and_mark_form_dirty(self):
        self.assertEqual(parse_scene_list(" finding signal, BRB ,brb,, "), ["finding signal", "BRB"])
        settings = AppSettings.from_dict({"obs_websocket": {"pause_detection_scenes": ["finding signal"]}})
        self.assertEqual(AppSettings.from_dict(settings.to_dict()).obs_websocket.pause_detection_scenes, ["finding signal"])
        values = read_form_values(
            enabled=False, host="127.0.0.1", port=4455, password="", auto_refresh_enabled=False,
            auto_refresh_min_severity="severe", auto_refresh_cooldown_sec=300, refresh_off_on_delay_ms=500,
            baseline_rebuild_on_scene_exit_enabled=False, baseline_rebuild_scene_value="Any Scene",
            baseline_rebuild_min_dwell_sec=5, baseline_rebuild_delay_sec=2, baseline_rebuild_cooldown_sec=120,
            scene_value="All Scenes", source_values=[], pause_scenes_value="BRB",
        )
        self.assertTrue(is_form_dirty(ObsWebSocketSettings(), values))


if __name__ == "__main__":
    unittest.main()
