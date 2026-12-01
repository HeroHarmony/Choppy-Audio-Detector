"""Replay correctness checks using the shared live detector decision path."""

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import io
import threading
import unittest

import numpy as np

import live_analysis
from choppy_detector_gui.playground_analysis import (
    LoadedWavFile,
    PlaygroundAnalysisResult,
    PlaygroundTelemetryRow,
    _project_loop_alert,
    _simulate_prod_alert_run,
    analyze_wav_file,
    apply_baseline_profile_to_detector,
)
from choppy_detector_gui.settings import AppSettings


def settings_for_test():
    return AppSettings(
        twitch_enabled=False,
        twitch_channel="testchannel",
        twitch_bot_username="testbot",
        twitch_oauth_token="fake-test-token",
    )


def wav(samples, sample_rate=44100):
    samples = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
    return LoadedWavFile(
        path="synthetic.wav", sample_rate=sample_rate, channel_count=1,
        frame_count=len(samples), duration_ms=round(len(samples) / sample_rate * 1000),
        samples=samples,
    )


def accepted_row(end_ms, *, primary_hit=True):
    return PlaygroundTelemetryRow(
        index=1, start_ms=end_ms - 1000, end_ms=end_ms, rms_dbfs=-20,
        confidence_pct=80, high_confidence=True, primary_hit=primary_hit,
        deduped_detection=True, suppressed_by_warmup=False, methods="test", reasons="test",
        silence_ratio=0, gap_count=0, max_gap_ms=0, envelope_score=0,
        modulation_strength=0, modulation_freq_hz=0, modulation_depth=0,
        modulation_peak_concentration=0,
    )


def result_for_rows(rows, duration_ms=10000):
    loaded = wav(np.zeros(1))
    loaded.duration_ms = duration_ms
    return PlaygroundAnalysisResult(
        file=loaded, channel_index=0, window_ms=1000, step_ms=50, warmup_ms=0,
        rows=rows, deduped_detection_count=len(rows), high_confidence_count=len(rows),
        warmup_suppressed_count=0, max_confidence_pct=80, average_confidence_pct=80,
        baseline_rms=0.1, baseline_sample_count=8, baseline_established=True,
        baseline_source="imported",
    )


class PlaygroundReplayTests(unittest.TestCase):
    def analyze(self, loaded, settings=None, **kwargs):
        with redirect_stdout(io.StringIO()):
            return analyze_wav_file(
                loaded, settings or settings_for_test(), channel_index=0,
                window_ms=kwargs.pop("window_ms", 1000),
                step_ms=kwargs.pop("step_ms", 50),
                warmup_ms=kwargs.pop("warmup_ms", 0), **kwargs,
            )

    def test_baseline_uses_audio_elapsed_time_without_waiting_in_real_time(self):
        sample_rate = 44100
        time = np.arange(sample_rate * 13) / sample_rate
        loaded = wav(0.12 * np.sin(2 * np.pi * 440 * time), sample_rate)
        result = self.analyze(loaded)
        self.assertTrue(result.baseline_established)
        self.assertGreaterEqual(result.baseline_sample_count, 80)
        self.assertAlmostEqual(result.baseline_rms, 0.12 / np.sqrt(2), places=5)

    def test_warmup_windows_do_not_train_the_baseline(self):
        loaded = wav(np.full(44100 * 3, 0.1))
        settings = settings_for_test()
        settings.detection_methods = {key: False for key in settings.detection_methods}
        result = self.analyze(loaded, settings, warmup_ms=2000, step_ms=250)
        self.assertEqual(result.warmup_suppressed_count, 4)
        self.assertEqual(result.baseline_sample_count, 5)
        self.assertTrue(all(row.confidence_pct == 0 for row in result.rows[:4]))
        self.assertTrue(all(row.suppressed_by_warmup for row in result.rows[:4]))
        self.assertFalse(result.rows[4].suppressed_by_warmup)

    def test_playground_settings_do_not_mutate_live_settings_or_globals(self):
        global_before = deepcopy((live_analysis.ALERT_CONFIG, live_analysis.THRESHOLDS, live_analysis.APPROACHES))
        running = live_analysis.BalancedChoppyDetector(enable_twitch=False)
        live_before = deepcopy((running.alert_config, running.thresholds, running.approaches))
        settings = settings_for_test()
        settings.advanced_thresholds["min_audio_level"] = 0.25
        settings.advanced_alert_config["confidence_threshold"] = 99
        settings.detection_methods["silence_gaps"] = False
        self.analyze(wav(np.zeros(44100)), settings)
        self.assertEqual(global_before, (live_analysis.ALERT_CONFIG, live_analysis.THRESHOLDS, live_analysis.APPROACHES))
        self.assertEqual(live_before, (running.alert_config, running.thresholds, running.approaches))

    def test_replay_matches_direct_live_decisions_including_cooldown(self):
        for sample_rate in (44100, 48000):
            with self.subTest(sample_rate=sample_rate):
                time = np.arange(sample_rate * 5) / sample_rate
                # 25 Hz on/off gating, like real packet-loss flutter (depth ~1).
                # Smooth tremolo measures below the 0.90 modulation depth
                # defaults and no longer promotes.
                samples = (0.12 * np.sin(2 * np.pi * 440 * time)
                           * (np.sin(2 * np.pi * 25 * time) > 0))
                loaded = wav(samples, sample_rate)
                settings = settings_for_test()
                baseline = {"baseline": {"rms": 0.1, "established": 1}}
                replay = self.analyze(loaded, settings, baseline_profile=baseline, warmup_ms=1500)
                direct = live_analysis.BalancedChoppyDetector(
                    enable_twitch=False, alert_config=settings.advanced_alert_config,
                    thresholds=settings.advanced_thresholds, approaches=settings.detection_methods,
                )
                direct.sample_rate = sample_rate
                direct.stream_warmup_until = 1001.5
                apply_baseline_profile_to_detector(direct, baseline)
                accepted = 0
                cooldown_skipped = 0
                for row in replay.rows:
                    start = round(row.start_ms * sample_rate / 1000)
                    end = round(row.end_ms * sample_rate / 1000)
                    with redirect_stdout(io.StringIO()):
                        decision = direct.process_audio_window(loaded.samples[start:end, 0], 1000 + end / sample_rate)
                    self.assertEqual(row.confidence_pct, round(decision["confidence"] * 100, 1))
                    self.assertEqual(row.deduped_detection, decision["accepted"])
                    self.assertEqual(row.primary_hit, decision["primary_hit"])
                    self.assertEqual(row.methods, ", ".join(decision["methods"]))
                    accepted += int(decision["accepted"])
                    cooldown_skipped += int(decision["skipped_reason"] == "cooldown")
                self.assertGreater(accepted, 0)
                self.assertGreater(cooldown_skipped, 0)
                self.assertEqual(replay.deduped_detection_count, accepted)

    def test_cancellation_prevents_processing(self):
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            self.analyze(wav(np.zeros(44100)), cancel_event=cancelled)


class PlaygroundAlertSimulationTests(unittest.TestCase):
    def test_modulation_only_hits_do_not_trigger_fast_alert(self):
        settings = settings_for_test()
        settings.advanced_alert_config.update(detections_for_alert=3, fast_alert_burst_detections=2)
        rows = [accepted_row(1000, primary_hit=False), accepted_row(2000, primary_hit=False)]
        simulation, _, _ = _simulate_prod_alert_run(result_for_rows(rows), settings)
        self.assertFalse(simulation.trigger)
        self.assertEqual(simulation.max_fast_count, 0)
        rows.append(accepted_row(3000, primary_hit=False))
        simulation, _, _ = _simulate_prod_alert_run(result_for_rows(rows), settings)
        self.assertTrue(simulation.trigger)
        self.assertEqual(simulation.mode, "standard")
        self.assertEqual(simulation.first_standard_alert_ms, 3000)
        self.assertEqual(simulation.first_counted_ms, 1000)

    def test_standard_wins_when_both_paths_first_qualify_together(self):
        settings = settings_for_test()
        settings.advanced_alert_config.update(detections_for_alert=2, fast_alert_burst_detections=2)
        result = result_for_rows([accepted_row(1000), accepted_row(2000)])
        simulation, _, _ = _simulate_prod_alert_run(result, settings)
        projection = _project_loop_alert(result, settings)
        self.assertEqual(simulation.mode, "standard")
        self.assertEqual(projection.mode, "standard")
        self.assertEqual(projection.first_alert_ms, 2000)

    def test_clean_episode_reset_does_not_erase_detection_history(self):
        settings = settings_for_test()
        settings.advanced_alert_config.update(
            detections_for_alert=2, detection_window_seconds=180,
            clean_audio_reset_seconds=60, fast_alert_burst_detections=100,
        )
        result = result_for_rows([accepted_row(1000), accepted_row(91000)], duration_ms=120000)
        simulation, _, _ = _simulate_prod_alert_run(result, settings)
        self.assertTrue(simulation.trigger)
        self.assertEqual(simulation.first_standard_alert_ms, 91000)

    def test_hit_exactly_at_window_boundary_is_expired(self):
        settings = settings_for_test()
        settings.advanced_alert_config.update(
            detections_for_alert=2, detection_window_seconds=100,
            fast_alert_burst_detections=100,
        )
        result = result_for_rows([accepted_row(1000), accepted_row(101000)], duration_ms=200000)
        simulation, _, _ = _simulate_prod_alert_run(result, settings)
        self.assertFalse(simulation.trigger)
        self.assertEqual(simulation.max_standard_count, 1)

    def test_loop_projection_respects_primary_hit(self):
        settings = settings_for_test()
        settings.advanced_alert_config.update(
            detections_for_alert=100, detection_window_seconds=5,
            fast_alert_burst_detections=2, fast_alert_window_seconds=20,
        )
        result = result_for_rows([accepted_row(1000, primary_hit=False), accepted_row(2000, primary_hit=False)])
        self.assertFalse(_project_loop_alert(result, settings).trigger)
        result.rows = [replace(row, primary_hit=True) for row in result.rows]
        self.assertTrue(_project_loop_alert(result, settings).trigger)


if __name__ == "__main__":
    unittest.main()
