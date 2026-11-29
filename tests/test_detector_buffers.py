"""Check buffer integration and configured window readiness without devices."""
import contextlib
import io
import unittest
import numpy as np

from test_detector_regression import load_detector, make_detector, ScriptedClock, ReplayFinished, samples


class DetectorBufferTests(unittest.TestCase):
    def test_short_window_is_processed_and_long_window_keeps_original_startup(self):
        for window_ms in (100, 500, 1000, 2000):
            with self.subTest(window_ms=window_ms):
                module = load_detector()
                clock = ScriptedClock(samples('sine', 44100, 2.5))
                module.time = module.time_module = clock
                detector = make_detector(module, clock.time, {'production_window_ms': window_ms})
                clock.detector = detector
                detector.running = True
                detector.last_audio_callback_time = clock.time()
                lengths = []
                analyze = detector.analyze_audio

                def capture(audio, **kwargs):
                    lengths.append(len(audio))
                    return analyze(audio, **kwargs)

                detector.analyze_audio = capture
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        detector.detection_loop()
                    except ReplayFinished:
                        pass
                self.assertEqual(detector.detection_loop_errors, 0)
                self.assertTrue(lengths)
                self.assertLessEqual(lengths[0], int(44100 * max(1, window_ms / 1000)))
                if window_ms >= 1000:
                    self.assertLess(lengths[0], 50000)  # Original starts with ~1s, even for a 2s buffer.
                else:
                    self.assertEqual(lengths[0], int(44100 * window_ms / 1000))

    def test_callback_selected_channel_and_capture_snapshot_ownership(self):
        module = load_detector()
        detector = module.BalancedChoppyDetector(
            enable_twitch=False, input_channel_index=1, clip_capture_enabled=True,
            clip_capture_buffer_seconds=5, clock=lambda: 1000.0,
        )
        detector.sample_rate = 100
        detector.configure_audio_stream = lambda: None
        from choppy_detector_gui.audio_buffer import AudioRingBuffer
        detector.audio_buffer = AudioRingBuffer(100)
        detector.clip_audio_buffer = AudioRingBuffer(500)
        audio = np.column_stack((np.zeros(700), np.arange(700))).astype(np.float32)
        for block in np.array_split(audio, 7):
            detector.audio_callback(block, len(block), None, None)
        self.assertEqual(detector.audio_callback_errors, 0)
        np.testing.assert_array_equal(detector.audio_buffer.snapshot(), audio[-100:, 1])
        clip = detector.capture_recent_audio_clip(3)
        np.testing.assert_array_equal(clip['audio'], audio[-300:, 1])
        detector.audio_callback(np.zeros((100, 2), dtype=np.float32), 100, None, None)
        np.testing.assert_array_equal(clip['audio'], audio[-300:, 1])
        detector.set_clip_capture_enabled(False)
        self.assertIsNone(detector.capture_recent_audio_clip(3))
        self.assertEqual(len(detector.clip_audio_buffer), 0)


if __name__ == '__main__':
    unittest.main()
