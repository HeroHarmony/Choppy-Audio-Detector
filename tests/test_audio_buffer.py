import unittest
from collections import deque

import numpy as np

from choppy_detector_gui.audio_buffer import AudioRingBuffer


class AudioRingBufferTests(unittest.TestCase):
    def assert_samples(self, buffer, expected, count=None):
        actual = buffer.snapshot(count)
        self.assertEqual(actual.dtype, np.dtype(np.float32))
        self.assertTrue(actual.flags.owndata)
        np.testing.assert_array_equal(actual, np.asarray(expected, dtype=np.float32))

    def test_partial_full_wrapped_and_oversized_writes(self):
        buffer = AudioRingBuffer(5)
        self.assert_samples(buffer, [])
        buffer.extend(np.arange(3))
        self.assertEqual(len(buffer), 3)
        self.assert_samples(buffer, [0, 1, 2])
        buffer.extend(np.arange(3, 7))
        self.assertEqual(len(buffer), 5)
        self.assert_samples(buffer, [2, 3, 4, 5, 6])
        self.assert_samples(buffer, [5, 6], 2)
        self.assert_samples(buffer, [], 0)
        self.assert_samples(buffer, [2, 3, 4, 5, 6], 100)
        buffer.extend(np.arange(10, 20))
        self.assert_samples(buffer, [15, 16, 17, 18, 19])
        buffer.extend(np.array([20]))
        self.assert_samples(buffer, [16, 17, 18, 19, 20])

    def test_strided_channel_view_and_float32_conversion(self):
        channels = np.arange(40, dtype=np.float64).reshape(10, 4) / 3
        selected_channel = channels[:, 2]
        self.assertFalse(selected_channel.flags.c_contiguous)
        buffer = AudioRingBuffer(8)
        buffer.extend(selected_channel)
        self.assert_samples(buffer, selected_channel[-8:])

    def test_random_chunks_match_deque_and_newest_tails(self):
        rng = np.random.default_rng(20261110)
        for capacity in (0, 1, 7, 64, 44100):
            with self.subTest(capacity=capacity):
                buffer = AudioRingBuffer(capacity)
                reference = deque(maxlen=capacity)
                for _ in range(100):
                    count = int(rng.integers(0, max(2, capacity * 2)))
                    values = rng.normal(size=count).astype(np.float32)
                    buffer.extend(values)
                    reference.extend(values)
                    expected = list(reference)
                    self.assertEqual(len(buffer), len(reference))
                    self.assert_samples(buffer, expected)
                    for requested in (0, 1, capacity // 2, capacity + 1):
                        tail = expected[-requested:] if requested else []
                        self.assert_samples(buffer, tail, requested)

    def test_clear_and_snapshots_have_independent_storage(self):
        buffer = AudioRingBuffer(5)
        original = np.arange(4, dtype=np.float32)
        buffer.extend(original)
        snapshot = buffer.snapshot()
        original[:] = -1
        self.assert_samples(buffer, [0, 1, 2, 3])
        snapshot[:] = -2
        self.assert_samples(buffer, [0, 1, 2, 3])
        buffer.extend(np.arange(4, 7, dtype=np.float32))
        wrapped_snapshot = buffer.snapshot()
        buffer.clear()
        self.assertEqual(len(buffer), 0)
        self.assertEqual(buffer.maxlen, 5)
        self.assert_samples(buffer, [])
        buffer.extend(np.array([10], dtype=np.float32))
        self.assert_samples(buffer, [10])
        np.testing.assert_array_equal(wrapped_snapshot, [2, 3, 4, 5, 6])

    def test_invalid_sizes_and_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            AudioRingBuffer(-1)
        with self.assertRaises(TypeError):
            AudioRingBuffer(1.5)
        buffer = AudioRingBuffer(5)
        with self.assertRaises(ValueError):
            buffer.snapshot(-1)
        with self.assertRaises(TypeError):
            buffer.snapshot(1.5)
        with self.assertRaises(ValueError):
            buffer.extend(np.zeros((2, 2)))


if __name__ == "__main__":
    unittest.main()
