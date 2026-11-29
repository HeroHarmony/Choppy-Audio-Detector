import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from choppy_detector_gui.runtime import DetectorRuntime
from choppy_detector_gui.settings import AppSettings


class RuntimeConfigTests(unittest.TestCase):
    def make_runtime(self):
        settings = AppSettings(
            twitch_enabled=False,
            twitch_channel="testchannel",
            twitch_bot_username="testbot",
            twitch_oauth_token="fake-test-token",
        )
        return DetectorRuntime(settings, file_logger=Mock())

    def test_start_passes_independent_settings_without_changing_globals(self):
        runtime = self.make_runtime()
        runtime.settings.advanced_alert_config["production_window_ms"] = 2000
        runtime.settings.advanced_alert_config["production_step_ms"] = 125
        runtime.settings.alert_cooldown_ms = 90000
        fake_module = SimpleNamespace(
            BalancedChoppyDetector=Mock(return_value=SimpleNamespace(running=False)),
            ALERT_CONFIG={"sentinel": "alert"},
            THRESHOLDS={"sentinel": "threshold"},
            APPROACHES={"sentinel": "method"},
            configure_production_timing=Mock(),
        )
        with (
            patch.dict(sys.modules, {"live_analysis": fake_module}),
            patch.object(runtime, "selected_device", return_value=None),
            patch("choppy_detector_gui.runtime.threading.Thread") as thread_factory,
        ):
            self.assertTrue(runtime.start())
            thread_factory.return_value.start.assert_called_once()

        passed = fake_module.BalancedChoppyDetector.call_args.kwargs
        self.assertEqual(passed["alert_config"]["production_window_ms"], 2000)
        self.assertEqual(passed["alert_config"]["production_step_ms"], 125)
        self.assertEqual(passed["alert_config"]["alert_cooldown_ms"], 90000)
        self.assertIsNot(passed["alert_config"], runtime.settings.advanced_alert_config)
        self.assertIsNot(passed["thresholds"], runtime.settings.advanced_thresholds)
        self.assertIsNot(passed["approaches"], runtime.settings.detection_methods)
        runtime.settings.advanced_alert_config["production_window_ms"] = 4000
        runtime.settings.advanced_thresholds["min_audio_level"] = 0.1
        runtime.settings.detection_methods["silence_gaps"] = False
        self.assertEqual(passed["alert_config"]["production_window_ms"], 2000)
        self.assertNotEqual(passed["thresholds"]["min_audio_level"], 0.1)
        self.assertTrue(passed["approaches"]["silence_gaps"])
        fake_module.configure_production_timing.assert_not_called()
        self.assertEqual(fake_module.ALERT_CONFIG, {"sentinel": "alert"})
        self.assertEqual(fake_module.THRESHOLDS, {"sentinel": "threshold"})
        self.assertEqual(fake_module.APPROACHES, {"sentinel": "method"})

    def test_status_uses_running_detector_configuration(self):
        runtime = self.make_runtime()
        runtime.settings.advanced_alert_config.update(
            confidence_threshold=99, detections_for_alert=9, detection_window_seconds=5
        )
        runtime.detector = SimpleNamespace(
            running=True,
            lock=threading.Lock(),
            alert_config={
                "confidence_threshold": 75,
                "detections_for_alert": 3,
                "detection_window_seconds": 180,
                "fast_alert_min_confidence": 80,
                "fast_alert_window_seconds": 20,
                "fast_alert_burst_detections": 2,
                "alert_cooldown_ms": 10000,
            },
            detection_history=[
                {"timestamp": 90, "confidence": 80, "primary_hit": True},
                {"timestamp": 85, "confidence": 77, "primary_hit": False},
                {"timestamp": 80, "confidence": 70, "primary_hit": True},
            ],
            last_alert_time=95,
        )
        with (
            patch.object(runtime, "device_summary", return_value="test device"),
            patch("choppy_detector_gui.runtime.time.time", return_value=100),
        ):
            snapshot = runtime.status_snapshot()
        self.assertEqual(snapshot["recent_high_conf"], 2)
        self.assertEqual(snapshot["detections_for_alert"], 3)
        self.assertEqual(snapshot["detection_window_seconds"], 180)
        self.assertEqual(snapshot["fast_hits"], 1)
        self.assertEqual(snapshot["cooldown_remaining_seconds"], 5)

    def test_status_falls_back_to_settings_for_legacy_detector(self):
        runtime = self.make_runtime()
        runtime.settings.advanced_alert_config["detections_for_alert"] = 7
        runtime.detector = SimpleNamespace(running=True, lock=threading.Lock())
        with patch.object(runtime, "device_summary", return_value="test device"):
            snapshot = runtime.status_snapshot()
        self.assertEqual(snapshot["detections_for_alert"], 7)
        self.assertEqual(snapshot["baseline_clean_lock_seconds"], 10)


if __name__ == "__main__":
    unittest.main()
