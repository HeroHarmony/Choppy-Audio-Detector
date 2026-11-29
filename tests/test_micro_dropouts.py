"""Log-only micro-dropout finder: finds brief cuts, ignores natural quiet, never alerts."""

from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from choppy_detector_gui.playground_analysis import (
    LoadedWavFile,
    analyze_wav_file,
    find_micro_dropouts,
    load_marker_sidecar_payload,
    save_marker_sidecar_payload,
    summarize_micro_dropout_markers,
)
from choppy_detector_gui.settings import AppSettings

SR = 44100


def crowd_noise(seconds, level=0.08, seed=1):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(SR * seconds)) * level).astype(np.float32)


def cut_with_fade(audio, start_s, length_ms, *, to_zero_after_ms=None):
    """SRT-style dropout: hard cut, exponential fade toward silence, instant return."""
    out = audio.copy()
    a = int(start_s * SR)
    n = int(length_ms / 1000 * SR)
    fade = np.exp(-np.arange(n) / (SR * 0.012)).astype(np.float32) * 0.03
    out[a : a + n] = out[a : a + n] / max(1e-9, float(np.max(np.abs(out[a : a + n])))) * fade
    if to_zero_after_ms is not None:
        z = a + int(to_zero_after_ms / 1000 * SR)
        out[z : a + n] = 0.0
    return out


class MicroDropoutTests(unittest.TestCase):
    def test_finds_brief_cuts_with_times(self):
        audio = crowd_noise(10)
        audio = cut_with_fade(audio, 3.0, 120)
        audio = cut_with_fade(audio, 6.5, 250, to_zero_after_ms=100)
        found = find_micro_dropouts(audio, SR)
        self.assertEqual(len(found), 2, found)
        self.assertAlmostEqual(found[0].start_ms, 3000, delta=30)
        self.assertAlmostEqual(found[0].duration_ms, 120, delta=30)
        self.assertAlmostEqual(found[1].start_ms, 6500, delta=30)
        self.assertLessEqual(found[1].floor_dbfs, -60.0)

    def test_steady_audio_has_none(self):
        self.assertEqual(find_micro_dropouts(crowd_noise(10), SR), [])

    def test_quieter_passage_is_not_a_dropout(self):
        audio = crowd_noise(10)
        audio[int(4 * SR) : int(4.2 * SR)] *= 0.05  # -26 dB duck, still well above -60 dBFS
        self.assertEqual(find_micro_dropouts(audio, SR), [])

    def test_long_silence_is_left_to_the_main_detector(self):
        audio = crowd_noise(10)
        audio[int(4 * SR) : int(5.5 * SR)] = 0.0
        self.assertEqual(find_micro_dropouts(audio, SR), [])

    def test_marker_matching(self):
        audio = cut_with_fade(crowd_noise(10), 3.0, 120)
        found = find_micro_dropouts(audio, SR)
        # The user hears it and clicks ~300 ms later.
        self.assertEqual(
            summarize_micro_dropout_markers(found, [3400, 8000], marker_window_ms=450, marker_latency_ms=270),
            (1, 1),
        )

    def test_dropouts_do_not_change_detector_decisions(self):
        audio = crowd_noise(12)
        for t in (3.0, 5.0, 7.0, 9.0):
            audio = cut_with_fade(audio, t, 150)
        loaded = LoadedWavFile(
            path="synthetic.wav", sample_rate=SR, channel_count=1,
            frame_count=len(audio), duration_ms=round(len(audio) / SR * 1000),
            samples=audio.reshape(-1, 1),
        )
        settings = AppSettings(twitch_enabled=False, twitch_channel="t", twitch_bot_username="t",
                               twitch_oauth_token="fake-test-token")
        with redirect_stdout(io.StringIO()):
            result = analyze_wav_file(loaded, settings, channel_index=0, window_ms=1000, step_ms=50, warmup_ms=0)
        self.assertEqual(len(result.micro_dropouts), 4)
        # Brief single drops stay below the alert path.
        self.assertEqual(result.deduped_detection_count, 0)

    def test_sidecar_round_trip_keeps_dropouts_when_not_passed(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "x.wav"
            wav.write_bytes(b"")
            loaded = LoadedWavFile(path=str(wav), sample_rate=SR, channel_count=1, frame_count=0,
                                   duration_ms=10000, samples=np.zeros((0, 1), dtype=np.float32))
            save_marker_sidecar_payload(loaded, markers_ms=[100], detected_standard_ms=[],
                                        detected_fast_ms=[], detected_dropout_ms=[3000, 6500])
            # A later save that doesn't know about dropouts (e.g. adding a user marker).
            save_marker_sidecar_payload(loaded, markers_ms=[100, 200], detected_standard_ms=[],
                                        detected_fast_ms=[])
            payload = load_marker_sidecar_payload(str(wav))
            self.assertEqual(payload["detected_dropout_ms"], [3000, 6500])
            raw = json.loads((Path(tmp) / "x.wav.markers.json").read_text())
            self.assertEqual(raw["detected_markers"]["dropout_ms"], [3000, 6500])


if __name__ == "__main__":
    unittest.main()


class DropoutRateAlertTests(unittest.TestCase):
    def test_burst_alerts_but_scattered_drops_do_not(self):
        from choppy_detector_gui.micro_dropouts import DropoutRateConfig, DropoutRateTracker

        cfg = DropoutRateConfig.from_alert_config({})
        tracker = DropoutRateTracker(cfg)
        # One drop every 4 s for a minute: 15/min, never 15 within 20 s.
        for i in range(15):
            tracker.add(i * 4.0)
            self.assertIsNone(tracker.check(i * 4.0))
        burst = DropoutRateTracker(cfg)
        fired = None
        for i in range(20):
            burst.add(100 + i * 0.5)
            fired = fired or burst.check(100 + i * 0.5)
        self.assertIsNotNone(fired)
        self.assertEqual(fired.path, "dropout_burst")

    def test_sustained_rate_gives_soft_alert(self):
        from choppy_detector_gui.micro_dropouts import DropoutRateConfig, DropoutRateTracker

        tracker = DropoutRateTracker(DropoutRateConfig.from_alert_config({}))
        trigger = None
        for i in range(50):  # one every 3.5 s, ~17/min, for ~3 minutes
            tracker.add(i * 3.5)
            trigger = tracker.check(i * 3.5) or trigger
        self.assertIsNotNone(trigger)
        self.assertEqual((trigger.path, trigger.severity), ("dropout_sustained", "minor"))

    def test_disabled_in_settings(self):
        from choppy_detector_gui.micro_dropouts import DropoutRateConfig, DropoutRateTracker

        cfg = DropoutRateConfig.from_alert_config(
            {"enable_dropout_rate_alerts": False, "enable_dropout_sustained_alerts": False}
        )
        tracker = DropoutRateTracker(cfg)
        for i in range(40):
            tracker.add(i * 0.2)
        self.assertIsNone(tracker.check(8.0))

    def test_streaming_finder_matches_offline(self):
        from choppy_detector_gui.micro_dropouts import StreamingMicroDropoutFinder

        audio = crowd_noise(14)
        for t in (3.0, 5.2, 7.9, 10.1):
            audio = cut_with_fade(audio, t, 130)
        offline = [d.start_ms for d in find_micro_dropouts(audio, SR)]
        finder = StreamingMicroDropoutFinder(SR)
        live = []
        for i in range(0, len(audio), 1000):
            live.extend(round(s * 1000 / SR) for s, _ in finder.feed(audio[i : i + 1000]))
        settled = [t for t in offline if t < 14000 - 2300]
        self.assertEqual(len(live), len(settled))
        for a, b in zip(live, settled):
            self.assertAlmostEqual(a, b, delta=10)

    def test_live_detector_sends_one_burst_alert(self):
        import live_analysis

        now = [1000.0]
        detector = live_analysis.BalancedChoppyDetector(enable_twitch=False, clock=lambda: now[0])
        detector.sample_rate = SR
        queued = []
        detector.queue_twitch_alert = lambda count, span, first, severity=None: queued.append(
            (count, severity)
        ) or True
        audio = crowd_noise(16)
        for k in range(24):
            audio = cut_with_fade(audio, 1.0 + k * 0.5, 80)
        with redirect_stdout(io.StringIO()):
            for i in range(0, len(audio), 2205):
                now[0] += 2205 / SR
                detector._dropout_pending.append(audio[i : i + 2205])
                detector._process_dropout_rate(now[0])
        self.assertEqual(len(queued), 1, queued)
        self.assertGreaterEqual(queued[0][0], 15)
        self.assertIn(queued[0][1], {"moderate", "severe"})

    def test_template_severity_override(self):
        from choppy_detector_gui.alert_templates import AlertTemplates

        text = AlertTemplates().render(
            detection_count=50, time_span_minutes=3.0, is_first_alert=True,
            confidence_threshold=66, device_name="x", severity="minor",
        )
        self.assertTrue(text.startswith("[MINOR]"), text)
        # Without an override the count decides, as before.
        self.assertTrue(
            AlertTemplates().render(detection_count=12, time_span_minutes=1, is_first_alert=True,
                                    confidence_threshold=66, device_name="x").startswith("[SEVERE]")
        )
