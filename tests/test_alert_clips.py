import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from choppy_detector_gui.runtime import DetectorRuntime
from choppy_detector_gui.settings import AppSettings


class FakeDetector:
    def __init__(self):
        self.running = True
        self.lock = threading.RLock()
        self.clip_enabled = None

    def set_clip_capture_enabled(self, enabled):
        self.clip_enabled = enabled

    def capture_recent_audio_clip(self, seconds=30.0):
        return {
            "audio": np.zeros(4800, dtype=np.float32),
            "sample_rate": 48000,
            "baseline": {},
            "runtime": {"last_audio_callback_time": 0.0, "device": "Test", "channel_index": 0},
        }


class AlertClipTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clip_dir = Path(self.tmp.name)
        patcher = patch("choppy_detector_gui.runtime.default_clip_directory", return_value=self.clip_dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        settings = AppSettings(twitch_enabled=False, twitch_channel="c", twitch_bot_username="b", twitch_oauth_token="t")
        self.events = []
        self.runtime = DetectorRuntime(settings, file_logger=Mock(), event_handler=lambda t, p: self.events.append((t, p)))
        self.runtime.detector = FakeDetector()
        self.runtime.device_summary = lambda: "Test"
        self.runtime.obs_scene_provider = lambda: "BRB Finding Signal"

    def fire(self, **alert):
        payload = {"severity": "minor", "is_first_alert": False, "path": "dropout_sustained", **alert}
        with patch("choppy_detector_gui.runtime.threading.Thread") as thread_cls:
            thread_cls.side_effect = lambda target, kwargs, **_: SimpleNamespace(start=lambda: target(**kwargs))
            self.runtime.emit("alert.triggered", **payload)

    def test_off_by_default_saves_nothing(self):
        self.fire()
        self.assertEqual(list((self.clip_dir / "alerts").glob("*.wav")), [])

    def test_alert_saves_clip_with_scene_even_with_twitch_off(self):
        self.runtime.set_save_clip_on_alert(True)
        self.assertTrue(self.runtime.detector.clip_enabled)
        self.fire()
        wavs = list((self.clip_dir / "alerts").glob("*.wav"))
        self.assertEqual(len(wavs), 1)
        self.assertIn("_alert_minor_ongoing_BRB-Finding-Signal", wavs[0].name)
        meta = json.loads(wavs[0].with_suffix(".meta.json").read_text())
        self.assertEqual(meta["obs_scene"], "BRB Finding Signal")
        self.assertEqual(meta["alert"]["path"], "dropout_sustained")
        self.assertEqual(self.runtime.last_clip_path, wavs[0])
        self.assertIn("clip.captured", [t for t, _ in self.events])

    def test_alert_clips_respect_cooldown(self):
        self.runtime.set_save_clip_on_alert(True)
        self.fire()
        self.fire()
        self.assertEqual(len(list((self.clip_dir / "alerts").glob("*.wav"))), 1)

    def test_prune_keeps_newest_alert_clips_only(self):
        self.runtime.settings.max_alert_clips = 10
        for i in range(12):
            (self.clip_dir / f"2026010{i:02d}_alert_minor_first.wav").write_bytes(b"x")
        (self.clip_dir / "manual_clip_user.wav").write_bytes(b"x")
        self.runtime._prune_alert_clips(self.clip_dir)
        self.assertEqual(len(list(self.clip_dir.glob("*_alert_*.wav"))), 10)
        self.assertTrue((self.clip_dir / "manual_clip_user.wav").exists())


if __name__ == "__main__":
    unittest.main()
