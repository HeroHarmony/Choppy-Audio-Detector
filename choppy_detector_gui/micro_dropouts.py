"""Micro-dropout finding and dropout-rate alerting.

Single brief dropouts are logged only. A chat alert is raised only when they come
in a rapid burst (the "helicopter" sound) or stay frequent for minutes. Shared by
the live detector and the Playground so both make the same call.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


@dataclass
class MicroDropout:
    start_ms: int
    duration_ms: int
    depth_db: float  # how far below the surrounding level the dropout sits (average)
    floor_dbfs: float  # quietest level reached inside the dropout


# Micro-dropout finder tuning (offline analysis only). Tuned on the 2026-11-22 Santa
# Parade clips (brief SRT dropouts: hard cut, smooth fade to near-silence, instant
# return) and checked against the older glitchy/clean samples.
MICRO_DROPOUT_FRAME_MS = 5
MICRO_DROPOUT_DEPTH_DB = 24.0  # frames this far below the surrounding level count as "dropped"
MICRO_DROPOUT_MIN_MS = 40
MICRO_DROPOUT_MAX_MS = 600  # longer silences are left to the main detector / natural pauses
MICRO_DROPOUT_EDGE_MS = 60  # normal level must return within this long after the dropout
MICRO_DROPOUT_ONSET_MS = 45  # ...and be present this close before it (a cut, not a fade-out)
MICRO_DROPOUT_EDGE_DB = 12.0
MICRO_DROPOUT_FLOOR_DBFS = -60.0  # must reach near-silence, not just a quieter passage
MICRO_DROPOUT_REFERENCE_MIN_DBFS = -45.0  # ignore stretches that are already quiet
MICRO_DROPOUT_REFERENCE_SPAN_S = 2.0
MICRO_DROPOUT_MIN_FADE_FRACTION = 0.8  # level falls or holds (fade/digital zero), not a noisy floor


def find_micro_dropouts(samples: np.ndarray, sample_rate: int) -> list[MicroDropout]:
    """Find brief, abrupt audio dropouts for measurement only.

    The level must fall at least MICRO_DROPOUT_DEPTH_DB below the surrounding level,
    reach MICRO_DROPOUT_FLOOR_DBFS, stay between MIN and MAX ms, fade or hold
    smoothly (codec concealment / digital zero rather than room noise), and have
    normal audio right before and after it.
    """
    mono = np.asarray(samples, dtype=np.float64).reshape(-1)
    frame = max(1, int(round(sample_rate * MICRO_DROPOUT_FRAME_MS / 1000.0)))
    frame_count = len(mono) // frame
    if frame_count < 4:
        return []
    frames = mono[: frame_count * frame].reshape(frame_count, frame)
    level_db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-9)

    # Surrounding level: 70th percentile over +-REFERENCE_SPAN_S, so the dropout
    # itself barely pulls it down. Computed every 4th frame, in chunks for long files.
    half = max(1, int(MICRO_DROPOUT_REFERENCE_SPAN_S * 1000.0 / MICRO_DROPOUT_FRAME_MS))
    padded = np.pad(level_db, (half, half), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)[::4]
    reference_sub = np.empty(len(windows), dtype=np.float64)
    chunk = 2048
    for begin in range(0, len(windows), chunk):
        reference_sub[begin : begin + chunk] = np.percentile(windows[begin : begin + chunk], 70, axis=1)
    reference = np.repeat(reference_sub, 4)[:frame_count]

    low = (level_db < reference - MICRO_DROPOUT_DEPTH_DB) & (reference > MICRO_DROPOUT_REFERENCE_MIN_DBFS)
    edge = max(1, MICRO_DROPOUT_EDGE_MS // MICRO_DROPOUT_FRAME_MS)
    onset = max(1, MICRO_DROPOUT_ONSET_MS // MICRO_DROPOUT_FRAME_MS)
    found: list[MicroDropout] = []
    i = 0
    while i < frame_count:
        if not low[i]:
            i += 1
            continue
        j = i
        while j < frame_count and low[j]:
            j += 1
        # Bridge one-frame blips inside a dropout.
        while j + 1 < frame_count and j + 4 < frame_count and not low[j] and low[j + 1 : j + 4].any():
            j += 1
            while j < frame_count and low[j]:
                j += 1
        duration_ms = (j - i) * MICRO_DROPOUT_FRAME_MS
        if MICRO_DROPOUT_MIN_MS <= duration_ms <= MICRO_DROPOUT_MAX_MS:
            run = level_db[i:j]
            before = level_db[max(0, i - onset) : i]
            after = level_db[j : j + edge]
            abrupt_in = before.size > 0 and float(before.max()) >= reference[i] - MICRO_DROPOUT_EDGE_DB
            abrupt_out = (
                after.size > 0
                and float(after.max()) >= reference[min(j, frame_count - 1)] - MICRO_DROPOUT_EDGE_DB
            )
            deep_enough = float(run.min()) <= MICRO_DROPOUT_FLOOR_DBFS
            fade_fraction = float(np.mean(np.diff(run) <= 0.5)) if run.size > 1 else 1.0
            if abrupt_in and abrupt_out and deep_enough and fade_fraction >= MICRO_DROPOUT_MIN_FADE_FRACTION:
                frame_ms = frame * 1000.0 / float(sample_rate)  # exact (220 samples != 5.000 ms)
                found.append(
                    MicroDropout(
                        start_ms=int(round(i * frame_ms)),
                        duration_ms=int(round((j - i) * frame_ms)),
                        depth_db=float(round(float(np.mean(reference[i:j] - run)), 1)),
                        floor_dbfs=float(round(max(-120.0, float(run.min())), 1)),
                    )
                )
        i = j
    return found


def summarize_micro_dropout_markers(
    dropouts: list[MicroDropout],
    markers_ms: list[int],
    *,
    marker_window_ms: int,
    marker_latency_ms: int,
) -> tuple[int, int]:
    """Return (markers with a dropout nearby, dropouts with a marker nearby)."""
    lead = max(0, int(marker_latency_ms)) + max(0, int(marker_window_ms))
    trail = max(0, int(marker_window_ms))
    markers_hit = 0
    matched: set[int] = set()
    for marker in markers_ms:
        hits = [
            idx
            for idx, d in enumerate(dropouts)
            if d.start_ms <= marker + trail and d.start_ms + d.duration_ms >= marker - lead
        ]
        if hits:
            markers_hit += 1
            matched.update(hits)
    return markers_hit, len(matched)


# ---------------------------------------------------------------------------
# Dropout-rate alerting
# ---------------------------------------------------------------------------

# Defaults (also listed in settings.DEFAULT_ALERT_CONFIG / live_analysis.ALERT_CONFIG).
# Tuned 2026-11-28: every glitchy/helicopter sample peaks at 18-61 drops per 20 s,
# while the Santa Parade clips peak at 12 and clean samples at 1.
DEFAULT_DROPOUT_RATE_CONFIG: dict[str, Any] = {
    "enable_dropout_rate_alerts": True,
    "dropout_burst_window_seconds": 20.0,
    "dropout_burst_min_count": 15,  # 15 in 20 s = 45 per minute
    "enable_dropout_sustained_alerts": True,
    "dropout_sustained_window_seconds": 180.0,
    "dropout_sustained_min_count": 45,  # 45 in 3 min = 15 per minute, kept up
}


@dataclass(frozen=True)
class DropoutRateConfig:
    burst_enabled: bool
    burst_window_s: float
    burst_min_count: int
    sustained_enabled: bool
    sustained_window_s: float
    sustained_min_count: int

    @classmethod
    def from_alert_config(cls, alert_config: Mapping[str, Any] | None) -> "DropoutRateConfig":
        cfg = dict(DEFAULT_DROPOUT_RATE_CONFIG)
        if isinstance(alert_config, Mapping):
            for key in cfg:
                if key in alert_config:
                    cfg[key] = alert_config[key]
        return cls(
            burst_enabled=bool(cfg["enable_dropout_rate_alerts"]),
            burst_window_s=max(1.0, float(cfg["dropout_burst_window_seconds"])),
            burst_min_count=max(2, int(cfg["dropout_burst_min_count"])),
            sustained_enabled=bool(cfg["enable_dropout_sustained_alerts"]),
            sustained_window_s=max(10.0, float(cfg["dropout_sustained_window_seconds"])),
            sustained_min_count=max(2, int(cfg["dropout_sustained_min_count"])),
        )

    @property
    def any_enabled(self) -> bool:
        return self.burst_enabled or self.sustained_enabled


@dataclass(frozen=True)
class DropoutRateTrigger:
    path: str  # "dropout_burst" or "dropout_sustained"
    count: int
    window_seconds: float
    severity: str  # "minor" | "moderate" | "severe"


class DropoutRateTracker:
    """Rolling count of micro-dropout times (seconds, any monotonic clock)."""

    def __init__(self, config: DropoutRateConfig):
        self.config = config
        self._times: deque[float] = deque()

    def add(self, event_time_s: float) -> None:
        self._times.append(float(event_time_s))

    def count_in(self, window_s: float, now_s: float) -> int:
        cutoff = now_s - window_s
        return sum(1 for t in self._times if cutoff < t <= now_s)

    def check(self, now_s: float) -> DropoutRateTrigger | None:
        cfg = self.config
        keep = max(cfg.burst_window_s, cfg.sustained_window_s)
        while self._times and self._times[0] <= now_s - keep:
            self._times.popleft()
        if cfg.burst_enabled:
            burst = self.count_in(cfg.burst_window_s, now_s)
            if burst >= cfg.burst_min_count:
                severity = "severe" if burst >= 2 * cfg.burst_min_count else "moderate"
                return DropoutRateTrigger("dropout_burst", burst, cfg.burst_window_s, severity)
        if cfg.sustained_enabled:
            sustained = self.count_in(cfg.sustained_window_s, now_s)
            if sustained >= cfg.sustained_min_count:
                return DropoutRateTrigger("dropout_sustained", sustained, cfg.sustained_window_s, "minor")
        return None


def simulate_dropout_rate_alerts(
    dropouts: list[MicroDropout],
    alert_config: Mapping[str, Any] | None,
) -> tuple[list[tuple[int, DropoutRateTrigger]], int]:
    """Offline: when would dropout-rate checks fire (ignoring the shared cooldown)?

    Returns (every (time_ms, trigger) where a check would fire, peak burst count).
    Checks are made as each dropout ends, as the live path does (it learns about a
    dropout a few seconds later, once the audio after it has arrived).
    """
    cfg = DropoutRateConfig.from_alert_config(alert_config)
    tracker = DropoutRateTracker(cfg)
    fired: list[tuple[int, DropoutRateTrigger]] = []
    peak = 0
    for d in sorted(dropouts, key=lambda x: x.start_ms):
        tracker.add(d.start_ms / 1000.0)
        now_s = (d.start_ms + d.duration_ms) / 1000.0
        peak = max(peak, tracker.count_in(cfg.burst_window_s, now_s))
        if not cfg.any_enabled:
            continue
        trigger = tracker.check(now_s)
        if trigger is not None:
            fired.append((int(round(now_s * 1000.0)), trigger))
    return fired, peak


class StreamingMicroDropoutFinder:
    """Run find_micro_dropouts on live audio.

    Keeps the last few seconds of audio and rescans about once a second. A dropout
    is reported once there are REFERENCE_SPAN_S seconds of audio on both sides of
    it, so it is judged exactly as the offline finder would. That makes live
    reports roughly 2.5-3.5 s late, which is fine for a rate alert.
    """

    def __init__(self, sample_rate: int, *, scan_every_s: float = 1.0):
        self.sample_rate = int(sample_rate)
        self.margin_s = MICRO_DROPOUT_REFERENCE_SPAN_S + MICRO_DROPOUT_EDGE_MS / 1000.0
        self.keep_s = 2.0 * self.margin_s + MICRO_DROPOUT_MAX_MS / 1000.0 + scan_every_s + 0.5
        self.scan_every_samples = max(1, int(scan_every_s * self.sample_rate))
        self._buffer = np.zeros(0, dtype=np.float32)
        self._total_samples = 0  # samples ever fed
        self._since_scan = 0
        self._last_reported_end = -1  # absolute sample index

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._total_samples = 0
        self._since_scan = 0
        self._last_reported_end = -1

    def feed(self, samples: np.ndarray) -> list[tuple[int, MicroDropout]]:
        """Add audio; return newly settled dropouts as (absolute start sample, dropout)."""
        chunk = np.asarray(samples, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return []
        self._buffer = np.concatenate([self._buffer, chunk])
        self._total_samples += int(chunk.size)
        self._since_scan += int(chunk.size)
        keep = int(self.keep_s * self.sample_rate)
        if self._buffer.size > keep:
            # Trim on the same frame grid the offline finder uses (frames counted from
            # the first sample, reference sampled every 4th frame), so live and
            # Playground judge borderline dropouts the same way.
            grid = 4 * max(1, int(round(self.sample_rate * MICRO_DROPOUT_FRAME_MS / 1000.0)))
            start_abs = self._total_samples - keep
            start_abs -= start_abs % grid
            self._buffer = self._buffer[start_abs - (self._total_samples - self._buffer.size) :]
        if self._since_scan < self.scan_every_samples:
            return []
        self._since_scan = 0
        buffer_start_abs = self._total_samples - int(self._buffer.size)
        margin = int(self.margin_s * self.sample_rate)
        settled_until = self._buffer.size - margin
        # Near the start of a stream there is no audio before, so only the
        # right-hand margin applies there (matches the offline finder's edge padding).
        settled_from = 0 if buffer_start_abs == 0 else margin
        new: list[tuple[int, MicroDropout]] = []
        for d in find_micro_dropouts(self._buffer, self.sample_rate):
            start = int(d.start_ms * self.sample_rate / 1000)
            end = int((d.start_ms + d.duration_ms) * self.sample_rate / 1000)
            if start < settled_from or end > settled_until:
                continue
            start_abs = buffer_start_abs + start
            if start_abs <= self._last_reported_end:
                continue
            self._last_reported_end = buffer_start_abs + end
            new.append((start_abs, d))
        return new
