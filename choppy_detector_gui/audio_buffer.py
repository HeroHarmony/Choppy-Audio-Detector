"""Fixed-capacity audio storage with owned, chronological snapshots."""

from __future__ import annotations

import operator

import numpy as np


class AudioRingBuffer:
    """Keep the newest mono float32 samples without per-sample Python objects.

    This class does not synchronize readers and writers. The caller must hold
    its audio lock when extending, clearing, or taking a snapshot. Snapshots
    own their memory and can safely be processed after releasing that lock.
    """

    def __init__(self, maxlen: int):
        self._capacity = operator.index(maxlen)
        if self._capacity < 0:
            raise ValueError("maxlen must be non-negative")
        self._samples = np.empty(self._capacity, dtype=np.float32)
        self._size = 0
        self._write_index = 0

    @property
    def maxlen(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return self._size

    def clear(self) -> None:
        self._size = 0
        self._write_index = 0

    def extend(self, samples: np.ndarray) -> None:
        values = np.asarray(samples, dtype=np.float32)
        if values.ndim != 1:
            raise ValueError("audio samples must be one-dimensional")
        count = len(values)
        if count == 0 or self._capacity == 0:
            return

        if count >= self._capacity:
            self._samples[:] = values[-self._capacity:]
            self._size = self._capacity
            self._write_index = 0
            return

        first_count = min(count, self._capacity - self._write_index)
        self._samples[self._write_index:self._write_index + first_count] = values[:first_count]
        if first_count < count:
            self._samples[:count - first_count] = values[first_count:]
        self._write_index = (self._write_index + count) % self._capacity
        self._size = min(self._capacity, self._size + count)

    def snapshot(self, count: int | None = None) -> np.ndarray:
        """Copy up to ``count`` newest samples in oldest-to-newest order."""
        if count is None:
            count = self._size
        else:
            count = operator.index(count)
            if count < 0:
                raise ValueError("snapshot count must be non-negative")
            count = min(count, self._size)
        if count == 0:
            return np.empty(0, dtype=np.float32)

        start = (self._write_index - count) % self._capacity
        first_count = min(count, self._capacity - start)
        if first_count == count:
            return self._samples[start:start + count].copy()
        result = np.empty(count, dtype=np.float32)
        result[:first_count] = self._samples[start:]
        result[first_count:] = self._samples[:count - first_count]
        return result
