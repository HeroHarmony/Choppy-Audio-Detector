"""Deterministic detector comparisons against the pre-optimization implementation.

The JSON reference was generated from commit e19aee2 using the same synthetic
samples and callback/polling schedule below. Normal tests need neither Git nor
audio/network access. Regenerate only deliberately, with:
    python tests/test_detector_regression.py --generate-reference
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REFERENCE_COMMIT = "e19aee2"
REFERENCE_PATH = Path(__file__).parent / "fixtures" / "detector_reference.json"


def load_detector(source: str | None = None):
    """Load detector code with inert external services and a synthetic config."""
    config = types.ModuleType("config")
    config.ALERT_COOLDOWN_MS = 60000
    config.TWITCH_CHANNEL = "regression_test"
    config.TWITCH_BOT_USERNAME = "regression_test"
    config.TWITCH_OAUTH_TOKEN = ""
    twitch = types.ModuleType("twitch_chat")

    class NoNetworkBot:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Regression tests must never initialize Twitch")

    twitch.TwitchBot = NoNetworkBot
    sounddevice = types.ModuleType("sounddevice")
    module = types.ModuleType("_offline_detector_regression")
    module.__file__ = str(ROOT / "live_analysis.py")
    if source is None:
        source = (ROOT / "live_analysis.py").read_text(encoding="utf-8")
    with patch.dict(sys.modules, {"config": config, "twitch_chat": twitch, "sounddevice": sounddevice}):
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def samples(kind: str, sample_rate: int, seconds: float) -> np.ndarray:
    t = np.arange(int(round(sample_rate * seconds)), dtype=np.float64) / sample_rate
    bed = 0.12 * np.sin(2 * np.pi * 440 * t) + 0.025 * np.sin(2 * np.pi * 733 * t)
    if kind == "silence":
        result = np.zeros_like(t)
    elif kind == "noise":
        result = np.random.default_rng(20261110).normal(0.0, 0.08, len(t))
    elif kind == "sine":
        result = bed
    elif kind == "flutter":
        result = bed * (0.55 + 0.45 * np.sin(2 * np.pi * 25 * t))
    elif kind == "dropout":
        result = bed * ((t % 0.7) >= 0.25)
    elif kind == "packet_loss":
        result = bed * ((t % 0.15) >= 0.05)
    else:
        raise ValueError(kind)
    return np.asarray(result, dtype=np.float32)


# Tuning changes made after the reference commit. The reference checks that
# optimizations did not change decisions, so these keep their reference values
# here; tests/test_sample_corpus.py covers the tuning on real recordings.
REFERENCE_THRESHOLDS = {
    "modulation_burst_min_depth": 0.44,
    "modulation_mid_silence_min_depth": 0.44,
}


def make_detector(module, clock=None, alert_config=None):
    kwargs = {"enable_twitch": False}
    if "thresholds" in inspect.signature(module.BalancedChoppyDetector).parameters:
        kwargs["thresholds"] = {**module.THRESHOLDS, **REFERENCE_THRESHOLDS}
    parameters = inspect.signature(module.BalancedChoppyDetector).parameters
    if "clock" in parameters:
        kwargs["clock"] = clock
    if alert_config:
        # The reference used module-level configuration. The optimized detector
        # accepts an independent snapshot instead.
        if "alert_config" in parameters:
            kwargs["alert_config"] = {**module.ALERT_CONFIG, **alert_config}
        else:
            module.ALERT_CONFIG.update(alert_config)
    return module.BalancedChoppyDetector(**kwargs)


def feature_results(source: str | None = None):
    module = load_detector(source)
    results = {}
    for sample_rate in (44100, 48000):
        for seconds in (1, 2):
            for kind in ("silence", "noise", "sine", "flutter", "dropout", "packet_loss"):
                detector = make_detector(module)
                detector.sample_rate = sample_rate
                detector.baseline_stats["rms_history"].extend([0.1] * 100)
                detector.baseline_stats["established_baseline"] = True
                detector._analysis_window_ms = seconds * 1000
                audio = samples(kind, sample_rate, seconds)
                features = detector.analyze_audio(audio)
                confidence, reasons = detector.assess_glitch_confidence(features)
                results[f"{sample_rate}_{seconds}_{kind}"] = plain({
                    "features": features,
                    "confidence": confidence,
                    "reasons": reasons,
                })
    return results


class ReplayFinished(BaseException):
    """Stop the loop without being mistaken for a detector exception."""


class ScriptedClock:
    """Feed 4096-sample capture blocks on fixed 50 ms polling timestamps."""
    origin = 1000.0

    def __init__(self, audio, sample_rate=44100, poll_seconds=0.05):
        self.audio = audio
        self.sample_rate = sample_rate
        self.poll_seconds = poll_seconds
        self.tick = 0
        self.cursor = 0
        self.detector = None

    def time(self):
        return self.origin + self.tick * self.poll_seconds

    def monotonic(self):
        return self.time()

    def sleep(self, _seconds):
        self.tick += 1
        elapsed = self.tick * self.poll_seconds
        if elapsed > len(self.audio) / self.sample_rate:
            raise ReplayFinished()
        available = min(len(self.audio), int(elapsed * self.sample_rate) // 4096 * 4096)
        if available > self.cursor:
            self.detector.audio_buffer.extend(self.audio[self.cursor:available])
            self.cursor = available
            self.detector.last_audio_callback_time = self.origin + available / self.sample_rate


SEQUENCES = {
    "baseline_flutter_and_dropouts": {
        "segments": [("sine", 13), ("flutter", 6), ("sine", 3), ("packet_loss", 5), ("sine", 3)],
        "warmup_seconds": 1.5,
        "frozen_baseline": False,
        "alerts": {},
    },
    "warmup_dedup_and_episode_reset": {
        "segments": [("flutter", 7), ("sine", 7), ("flutter", 7), ("sine", 2)],
        "warmup_seconds": 3.0,
        "frozen_baseline": True,
        "alerts": {"alert_cooldown_ms": 2000, "clean_audio_reset_seconds": 3},
    },
    "clean_and_uncorroborated_dropouts": {
        "segments": [("sine", 12), ("dropout", 6), ("silence", 3), ("sine", 3)],
        "warmup_seconds": 1.5,
        "frozen_baseline": False,
        "alerts": {},
    },
}


def replay(name: str, source: str | None = None):
    scenario = SEQUENCES[name]
    module = load_detector(source)
    audio = np.concatenate([samples(kind, 44100, duration) for kind, duration in scenario["segments"]])
    clock = ScriptedClock(audio)
    module.time = clock
    module.time_module = clock
    detector = make_detector(module, clock.time, scenario["alerts"])
    clock.detector = detector
    detector.running = True
    detector.last_audio_callback_time = clock.time()
    detector.stream_warmup_until = clock.time() + scenario["warmup_seconds"]
    detector.device_info = {"name": "synthetic regression input"}
    if scenario["frozen_baseline"]:
        detector.baseline_stats["rms_history"].extend([0.1] * 100)
        detector.baseline_stats["established_baseline"] = True
    events = []
    queued = []
    analyzed_at = []

    def event_callback(event_type, **payload):
        if event_type == "alert.triggered":
            # Informational event added after the reference was recorded
            # (drives alert clips); the decisions it reports are checked via queued.
            return
        events.append({"at": round(clock.time() - clock.origin, 6), "type": event_type, "payload": plain(payload)})

    def queue_alert(count, span, first):
        queued.append({"at": round(clock.time() - clock.origin, 6), "count": count, "span_minutes": span, "first": first})
        return True

    analyze = detector.analyze_audio

    def capture_analysis(audio, **kwargs):
        analyzed_at.append(round(clock.time() - clock.origin, 6))
        return analyze(audio, **kwargs)

    detector.event_callback = event_callback
    detector.queue_twitch_alert = queue_alert
    detector.analyze_audio = capture_analysis
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            detector.detection_loop()
        except ReplayFinished:
            pass
    if detector.detection_loop_errors:
        raise AssertionError(detector.last_detection_traceback)
    return plain({
        "analyzed_at": analyzed_at,
        "events": events,
        "queued_alerts": queued,
        "detections": list(detector.detection_history),
        "total_detections": detector.total_detections,
        "episode_started": detector.current_episode_started,
        "baseline": {
            "established": detector.baseline_stats["established_baseline"],
            "sample_count": len(detector.baseline_stats["rms_history"]),
            "rms": float(detector.get_baseline_rms()),
        },
    })


class DetectorRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))

    def assert_equivalent(self, expected, actual, path="result"):
        if isinstance(expected, dict):
            self.assertEqual(set(expected), set(actual), path)
            for key, value in expected.items():
                self.assert_equivalent(value, actual[key], f"{path}.{key}")
        elif isinstance(expected, list):
            self.assertEqual(len(expected), len(actual), path)
            for index, value in enumerate(expected):
                self.assert_equivalent(value, actual[index], f"{path}[{index}]")
        elif isinstance(expected, float):
            # Allow only FFT/platform-level roundoff; flags, reasons, event
            # counts, and the complete polling/detection schedule stay exact.
            self.assertAlmostEqual(expected, actual, delta=max(1e-12, abs(expected) * 1e-12), msg=path)
        else:
            self.assertEqual(expected, actual, path)

    def test_feature_results_match_preoptimization_reference(self):
        self.assert_equivalent(self.reference["features"], feature_results())

    def test_full_loop_decisions_match_preoptimization_reference(self):
        for name in SEQUENCES:
            with self.subTest(sequence=name):
                self.assert_equivalent(self.reference["sequences"][name], replay(name), name)


if __name__ == "__main__":
    if "--generate-reference" in sys.argv:
        source = subprocess.check_output(["git", "show", f"{REFERENCE_COMMIT}:live_analysis.py"], cwd=ROOT, text=True)
        reference = {
            "source_commit": REFERENCE_COMMIT,
            "numpy_version": np.__version__,
            "note": "Synthetic deterministic reference; no hardware, Twitch, or real recordings.",
            "features": feature_results(source),
            "sequences": {name: replay(name, source) for name in SEQUENCES},
        }
        REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        REFERENCE_PATH.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote {REFERENCE_PATH}")
    else:
        unittest.main()
