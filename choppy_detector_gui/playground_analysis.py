"""Offline WAV analysis helpers for the Playground tab."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import json
import struct
import threading
import wave

import numpy as np

from .micro_dropouts import (  # noqa: F401  (re-exported for callers and tests)
    MicroDropout,
    find_micro_dropouts,
    simulate_dropout_rate_alerts,
    summarize_micro_dropout_markers,
)
from .settings import (
    AppSettings,
    DEFAULT_ALERT_CONFIG,
    DEFAULT_APPROACHES,
    DEFAULT_THRESHOLDS,
)


@dataclass
class LoadedWavFile:
    path: str
    sample_rate: int
    channel_count: int
    frame_count: int
    duration_ms: int
    samples: np.ndarray


@dataclass
class PlaygroundTelemetryRow:
    index: int
    start_ms: int
    end_ms: int
    rms_dbfs: float
    confidence_pct: float
    high_confidence: bool
    primary_hit: bool
    deduped_detection: bool
    suppressed_by_warmup: bool
    methods: str
    reasons: str
    silence_ratio: float
    gap_count: int
    max_gap_ms: float
    envelope_score: float
    modulation_strength: float
    modulation_freq_hz: float
    modulation_depth: float
    modulation_peak_concentration: float


@dataclass
class PlaygroundAnalysisResult:
    file: LoadedWavFile
    channel_index: int
    window_ms: int
    step_ms: int
    warmup_ms: int
    rows: list[PlaygroundTelemetryRow]
    deduped_detection_count: int
    high_confidence_count: int
    warmup_suppressed_count: int
    max_confidence_pct: float
    average_confidence_pct: float
    baseline_rms: float
    baseline_sample_count: int
    baseline_established: bool
    baseline_source: str
    # Log-only: found by find_micro_dropouts() after the detector replay. These never
    # feed the detector, alert simulation, chat alerts or restarts.
    micro_dropouts: list["MicroDropout"] = field(default_factory=list)


@dataclass
class MarkerAlignmentSummary:
    marker_count: int
    marker_window_ms: int
    marker_hits: int
    marker_misses: int
    outside_marker_hits: int


@dataclass
class BurstInterval:
    start_ms: int
    end_ms: int


@dataclass
class BurstAlignmentSummary:
    human_burst_count: int
    detector_burst_count: int
    human_bursts_covered: int
    human_bursts_missed: int
    detector_bursts_overlapping_human: int
    detector_bursts_outside_human: int


@dataclass
class LoopAlertProjection:
    trigger: bool
    mode: str
    first_alert_ms: int
    loop_duration_ms: int
    qualifying_events_per_loop: int


@dataclass
class ProdAlertSimulation:
    trigger: bool
    mode: str
    first_counted_ms: int
    first_fast_alert_ms: int
    first_standard_alert_ms: int
    counted_detection_count: int
    dedup_suppressed_count: int
    max_fast_count: int
    max_standard_count: int
    blocker_summary: str


def _project_loop_alert(result: PlaygroundAnalysisResult, settings: AppSettings) -> LoopAlertProjection:
    events_template = sorted(
        (
            int(row.end_ms),
            float(row.confidence_pct),
            bool(row.primary_hit),
        )
        for row in result.rows
        if row.deduped_detection and row.high_confidence and not row.suppressed_by_warmup
    )
    if not events_template:
        return LoopAlertProjection(
            trigger=False,
            mode="none",
            first_alert_ms=-1,
            loop_duration_ms=max(1, int(result.file.duration_ms)),
            qualifying_events_per_loop=0,
        )

    alert = settings.advanced_alert_config if isinstance(settings.advanced_alert_config, dict) else {}
    confidence_threshold = float(alert.get("confidence_threshold", 70.0))
    detection_window_ms = int(round(float(alert.get("detection_window_seconds", 120.0)) * 1000.0))
    detections_for_alert = max(1, int(alert.get("detections_for_alert", 6)))
    fast_min_conf = float(alert.get("fast_alert_min_confidence", 75.0))
    fast_window_ms = int(round(float(alert.get("fast_alert_window_seconds", 15.0)) * 1000.0))
    fast_burst_required = max(1, int(alert.get("fast_alert_burst_detections", 4)))

    post_standard = bool(alert.get("post_standard_alerts", True))
    post_fast = bool(alert.get("post_fast_alerts", True))
    loop_duration_ms = max(1, int(result.file.duration_ms))
    horizon_ms = min(
        3_600_000,
        max(loop_duration_ms * 20, detection_window_ms * 4, fast_window_ms * 10),
    )
    max_loops = max(1, int(math.ceil(horizon_ms / loop_duration_ms)) + 1)

    repeated_events: list[tuple[int, float, bool]] = []
    for loop_idx in range(max_loops):
        loop_offset = loop_idx * loop_duration_ms
        for end_ms, conf_pct, primary_hit in events_template:
            event_time_ms = end_ms + loop_offset
            if event_time_ms > horizon_ms:
                break
            repeated_events.append((event_time_ms, conf_pct, primary_hit))
        if repeated_events and repeated_events[-1][0] > horizon_ms:
            break

    standard_hits: deque[int] = deque()
    fast_hits: deque[int] = deque()
    for event_time_ms, conf_pct, primary_hit in repeated_events:
        if conf_pct >= fast_min_conf and primary_hit:
            fast_hits.append(event_time_ms)
        while fast_hits and (event_time_ms - fast_hits[0]) >= fast_window_ms:
            fast_hits.popleft()

        if conf_pct >= confidence_threshold:
            standard_hits.append(event_time_ms)
        while standard_hits and (event_time_ms - standard_hits[0]) >= detection_window_ms:
            standard_hits.popleft()

        # The live detector checks the standard path before the fast path.
        if post_standard and len(standard_hits) >= detections_for_alert:
            return LoopAlertProjection(
                trigger=True,
                mode="standard",
                first_alert_ms=event_time_ms,
                loop_duration_ms=loop_duration_ms,
                qualifying_events_per_loop=sum(1 for _, c, _ in events_template if c >= confidence_threshold),
            )
        if post_fast and len(fast_hits) >= fast_burst_required:
            return LoopAlertProjection(
                trigger=True,
                mode="fast",
                first_alert_ms=event_time_ms,
                loop_duration_ms=loop_duration_ms,
                qualifying_events_per_loop=sum(1 for _, c, _ in events_template if c >= confidence_threshold),
            )

    return LoopAlertProjection(
        trigger=False,
        mode="none",
        first_alert_ms=-1,
        loop_duration_ms=loop_duration_ms,
        qualifying_events_per_loop=sum(1 for _, c, _ in events_template if c >= confidence_threshold),
    )


def _simulate_prod_alert_run(
    result: PlaygroundAnalysisResult,
    settings: AppSettings,
) -> tuple[ProdAlertSimulation, list[PlaygroundTelemetryRow], list[PlaygroundTelemetryRow]]:
    alert = settings.advanced_alert_config if isinstance(settings.advanced_alert_config, dict) else {}
    confidence_threshold = float(alert.get("confidence_threshold", 70.0))
    detection_window_ms = int(round(float(alert.get("detection_window_seconds", 120.0)) * 1000.0))
    detections_for_alert = max(1, int(alert.get("detections_for_alert", 6)))
    fast_min_conf = float(alert.get("fast_alert_min_confidence", 75.0))
    fast_window_ms = int(round(float(alert.get("fast_alert_window_seconds", 15.0)) * 1000.0))
    fast_burst_required = max(1, int(alert.get("fast_alert_burst_detections", 4)))

    high_conf_rows = [
        row for row in result.rows if row.high_confidence and not row.suppressed_by_warmup
    ]
    counted_rows = [
        row for row in result.rows
        if row.deduped_detection and row.high_confidence and not row.suppressed_by_warmup
    ]
    dedup_suppressed_rows = [
        row for row in result.rows
        if row.high_confidence and not row.deduped_detection and not row.suppressed_by_warmup
    ]

    standard_hits: deque[int] = deque()
    fast_hits: deque[int] = deque()
    max_standard_count = 0
    max_fast_count = 0
    first_counted_ms = counted_rows[0].end_ms if counted_rows else -1
    first_fast_alert_ms = -1
    first_standard_alert_ms = -1

    for row in counted_rows:
        event_time_ms = int(row.end_ms)
        conf_pct = float(row.confidence_pct)
        if conf_pct >= fast_min_conf and row.primary_hit:
            fast_hits.append(event_time_ms)
            while fast_hits and (event_time_ms - fast_hits[0]) >= fast_window_ms:
                fast_hits.popleft()
            max_fast_count = max(max_fast_count, len(fast_hits))
            if first_fast_alert_ms < 0 and len(fast_hits) >= fast_burst_required:
                first_fast_alert_ms = event_time_ms

        if conf_pct >= confidence_threshold:
            standard_hits.append(event_time_ms)
            while standard_hits and (event_time_ms - standard_hits[0]) >= detection_window_ms:
                standard_hits.popleft()
            max_standard_count = max(max_standard_count, len(standard_hits))
            if first_standard_alert_ms < 0 and len(standard_hits) >= detections_for_alert:
                first_standard_alert_ms = event_time_ms

    # Paths switched off on the Settings tab never post.
    if not bool(alert.get("post_fast_alerts", True)):
        first_fast_alert_ms = -1
    if not bool(alert.get("post_standard_alerts", True)):
        first_standard_alert_ms = -1
    if first_fast_alert_ms >= 0 and (first_standard_alert_ms < 0 or first_fast_alert_ms < first_standard_alert_ms):
        trigger = True
        mode = "fast"
    elif first_standard_alert_ms >= 0:
        trigger = True
        mode = "standard"
    else:
        trigger = False
        mode = "none"

    if trigger:
        blocker_summary = "none"
    elif not high_conf_rows:
        blocker_summary = "no_high_conf_windows"
    elif not counted_rows:
        if dedup_suppressed_rows:
            blocker_summary = "all_high_conf_windows_dedup_suppressed"
        else:
            blocker_summary = "all_high_conf_windows_warmup_suppressed"
    else:
        blocker_parts: list[str] = []
        if first_fast_alert_ms < 0:
            blocker_parts.append(f"fast_peak_{max_fast_count}_of_{fast_burst_required}")
        if first_standard_alert_ms < 0:
            blocker_parts.append(f"standard_peak_{max_standard_count}_of_{detections_for_alert}")
        if dedup_suppressed_rows:
            blocker_parts.append(f"dedup_suppressed_{len(dedup_suppressed_rows)}")
        blocker_summary = ",".join(blocker_parts) if blocker_parts else "below_alert_threshold"

    return (
        ProdAlertSimulation(
            trigger=trigger,
            mode=mode,
            first_counted_ms=first_counted_ms,
            first_fast_alert_ms=first_fast_alert_ms,
            first_standard_alert_ms=first_standard_alert_ms,
            counted_detection_count=len(counted_rows),
            dedup_suppressed_count=len(dedup_suppressed_rows),
            max_fast_count=max_fast_count,
            max_standard_count=max_standard_count,
            blocker_summary=blocker_summary,
        ),
        counted_rows,
        dedup_suppressed_rows,
    )


def _format_event_windows(rows: list[PlaygroundTelemetryRow], *, limit: int = 60) -> str:
    if not rows:
        return "none"
    return ";".join(
        f"{row.start_ms}-{row.end_ms}@{row.confidence_pct:.1f}%|{row.methods or '-'}"
        for row in rows[:limit]
    )


def _format_event_clusters(rows: list[PlaygroundTelemetryRow], *, gap_ms: int = 1000, limit: int = 60) -> str:
    if not rows:
        return "none"
    ordered = sorted(rows, key=lambda row: row.start_ms)
    cluster_items: list[str] = []
    cluster_start = ordered[0].start_ms
    cluster_end = ordered[0].end_ms
    cluster_count = 1
    cluster_peak = float(ordered[0].confidence_pct)
    cluster_methods: set[str] = {ordered[0].methods or "-"}
    for row in ordered[1:]:
        if row.start_ms - cluster_end <= gap_ms:
            cluster_end = max(cluster_end, row.end_ms)
            cluster_count += 1
            cluster_peak = max(cluster_peak, float(row.confidence_pct))
            cluster_methods.add(row.methods or "-")
            continue
        cluster_items.append(
            f"{cluster_start}-{cluster_end}|n:{cluster_count}|peak:{cluster_peak:.1f}|methods:{'+'.join(sorted(cluster_methods))}"
        )
        cluster_start = row.start_ms
        cluster_end = row.end_ms
        cluster_count = 1
        cluster_peak = float(row.confidence_pct)
        cluster_methods = {row.methods or "-"}
    cluster_items.append(
        f"{cluster_start}-{cluster_end}|n:{cluster_count}|peak:{cluster_peak:.1f}|methods:{'+'.join(sorted(cluster_methods))}"
    )
    return ";".join(cluster_items[:limit]) or "none"


def _summarize_reason_counts(rows: list[PlaygroundTelemetryRow], *, limit: int = 12) -> str:
    counts: dict[str, int] = {}
    for row in rows:
        for raw_reason in str(row.reasons or "").split(";"):
            reason = raw_reason.strip()
            if not reason:
                continue
            counts[reason] = counts.get(reason, 0) + 1
    if not counts:
        return "none"
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ",".join(f"{reason}:{count}" for reason, count in ranked[:limit])


def write_compact_report(
    result: PlaygroundAnalysisResult,
    settings: AppSettings,
    *,
    reports_dir: Path,
    expected_glitch: bool,
    report_stem: str | None = None,
    extended_report: bool = False,
    markers_ms: list[int] | None = None,
    marker_window_ms: int = 450,
    marker_latency_ms: int = 270,
) -> Path:
    report_text = build_compact_report(
        result,
        settings,
        expected_glitch=expected_glitch,
        extended_report=extended_report,
        markers_ms=markers_ms,
        marker_window_ms=marker_window_ms,
        marker_latency_ms=marker_latency_ms,
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = report_stem.strip() if isinstance(report_stem, str) else ""
    if not stem:
        stem = Path(result.file.path).stem
    timestamp_prefix = datetime.now().strftime("%Y%m%d_%H%M")
    report_prefix = f"w{int(result.window_ms)}_s{int(result.step_ms)}"
    report_path = reports_dir / f"{timestamp_prefix}_{report_prefix}_{stem}.report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    return report_path


def _ordered_keys(current: dict[str, object], defaults: dict[str, object]) -> list[str]:
    primary = list(defaults.keys())
    extras = sorted(k for k in current.keys() if k not in defaults)
    return primary + extras


def _format_setting_value(value: object) -> str:
    if isinstance(value, bool):
        return "On" if value else "Off"
    if isinstance(value, float):
        if math.isfinite(value):
            return f"{value:.10g}"
        return "0"
    if value is None:
        return ""
    return str(value)


def _build_pasteable_settings_block(settings: AppSettings) -> list[str]:
    alert_cfg = settings.advanced_alert_config if isinstance(settings.advanced_alert_config, dict) else {}
    thresholds = settings.advanced_thresholds if isinstance(settings.advanced_thresholds, dict) else {}
    methods = settings.detection_methods if isinstance(settings.detection_methods, dict) else {}

    lines: list[str] = []
    lines.append("# Alert Config")
    for key in _ordered_keys(alert_cfg, DEFAULT_ALERT_CONFIG):
        if key not in alert_cfg:
            continue
        lines.append(f"{key}={_format_setting_value(alert_cfg.get(key))}")

    lines.append("")
    lines.append("# Thresholds")
    for key in _ordered_keys(thresholds, DEFAULT_THRESHOLDS):
        if key not in thresholds:
            continue
        lines.append(f"{key}={_format_setting_value(thresholds.get(key))}")

    lines.append("")
    lines.append("# Detection Methods")
    for key in _ordered_keys(methods, DEFAULT_APPROACHES):
        if key not in methods:
            continue
        lines.append(f"{key}={_format_setting_value(bool(methods.get(key)))}")
    return lines


def build_compact_report(
    result: PlaygroundAnalysisResult,
    settings: AppSettings,
    *,
    expected_glitch: bool,
    extended_report: bool = False,
    markers_ms: list[int] | None = None,
    marker_window_ms: int = 450,
    marker_latency_ms: int = 270,
) -> str:
    extended_report = True
    rows = result.rows
    high_conf_rows = [r for r in rows if r.high_confidence]
    dedup_rows = [r for r in rows if r.deduped_detection]
    method_counts_high: dict[str, int] = {}
    method_counts_all: dict[str, int] = {}
    for row in rows:
        if not row.methods:
            continue
        for method in row.methods.split(","):
            key = method.strip()
            if not key:
                continue
            method_counts_all[key] = method_counts_all.get(key, 0) + 1
            if row.high_confidence:
                method_counts_high[key] = method_counts_high.get(key, 0) + 1
    method_counts_text = ",".join(f"{k}:{method_counts_high[k]}" for k in sorted(method_counts_high)) or "none"
    method_windows_all_text = ",".join(f"{k}:{method_counts_all[k]}" for k in sorted(method_counts_all)) or "none"
    dedup_window_text = ";".join(
        f"{r.start_ms}-{r.end_ms}@{r.confidence_pct:.1f}%|{r.methods or '-'}" for r in dedup_rows
    ) or "none"
    top_rows = sorted(rows, key=lambda r: r.confidence_pct, reverse=True)[:15]
    top_windows_text = ";".join(
        f"{r.start_ms}@{r.confidence_pct:.1f}%|{r.methods or '-'}" for r in top_rows if r.confidence_pct > 0.0
    ) or "none"
    low_rows = sorted(rows, key=lambda r: r.confidence_pct)[:10]
    low_windows_text = ";".join(
        f"{r.start_ms}@{r.confidence_pct:.1f}%|{r.methods or '-'}" for r in low_rows
    ) or "none"

    thresholds = settings.advanced_thresholds
    methods = settings.detection_methods
    active_methods = ",".join(key for key in sorted(methods) if methods.get(key)) or "none"
    detected_glitch = result.deduped_detection_count > 0
    if expected_glitch and detected_glitch:
        outcome = "TP"
    elif (not expected_glitch) and (not detected_glitch):
        outcome = "TN"
    elif (not expected_glitch) and detected_glitch:
        outcome = "FP"
    else:
        outcome = "FN"
    loop_projection = _project_loop_alert(result, settings)
    prod_simulation, counted_rows, dedup_suppressed_rows = _simulate_prod_alert_run(result, settings)
    loop_projection_pass = (
        loop_projection.trigger if expected_glitch else (not loop_projection.trigger)
    )
    alert_cfg = settings.advanced_alert_config if isinstance(settings.advanced_alert_config, dict) else {}
    confidence_threshold = float(alert_cfg.get("confidence_threshold", 70.0))
    detections_for_alert = max(1, int(alert_cfg.get("detections_for_alert", 6)))
    detection_window_ms = int(round(float(alert_cfg.get("detection_window_seconds", 120.0)) * 1000.0))
    fast_min_conf = float(alert_cfg.get("fast_alert_min_confidence", 75.0))
    fast_window_ms = int(round(float(alert_cfg.get("fast_alert_window_seconds", 15.0)) * 1000.0))
    fast_burst_required = max(1, int(alert_cfg.get("fast_alert_burst_detections", 4)))
    clean_reset_ms = int(round(float(alert_cfg.get("clean_audio_reset_seconds", 60.0)) * 1000.0))

    confidence_values = np.array([float(r.confidence_pct) for r in rows], dtype=np.float64)
    nonzero_conf = int(np.sum(confidence_values > 0.0))
    conf_p50 = float(np.percentile(confidence_values, 50)) if len(confidence_values) else 0.0
    conf_p75 = float(np.percentile(confidence_values, 75)) if len(confidence_values) else 0.0
    conf_p90 = float(np.percentile(confidence_values, 90)) if len(confidence_values) else 0.0
    conf_p95 = float(np.percentile(confidence_values, 95)) if len(confidence_values) else 0.0
    conf_p99 = float(np.percentile(confidence_values, 99)) if len(confidence_values) else 0.0

    duration_sec = max(0.001, result.file.duration_ms / 1000.0)
    high_conf_per_min = (result.high_confidence_count / duration_sec) * 60.0
    dedup_per_min = (result.deduped_detection_count / duration_sec) * 60.0

    silence_values = np.array([float(r.silence_ratio) for r in rows], dtype=np.float64)
    gap_counts = np.array([float(r.gap_count) for r in rows], dtype=np.float64)
    gap_max_values = np.array([float(r.max_gap_ms) for r in rows], dtype=np.float64)
    envelope_values = np.array([float(r.envelope_score) for r in rows], dtype=np.float64)
    modulation_strength_values = np.array([float(r.modulation_strength) for r in rows], dtype=np.float64)
    modulation_depth_values = np.array([float(r.modulation_depth) for r in rows], dtype=np.float64)
    modulation_conc_values = np.array([float(r.modulation_peak_concentration) for r in rows], dtype=np.float64)

    def pct(values: np.ndarray, q: float) -> float:
        if values.size == 0:
            return 0.0
        return float(np.percentile(values, q))

    def mean(values: np.ndarray) -> float:
        if values.size == 0:
            return 0.0
        return float(np.mean(values))

    primary_hit_windows = sum(1 for r in rows if r.primary_hit)
    warmup_hit_windows = sum(1 for r in rows if r.suppressed_by_warmup)

    dedup_gap_text = "none"
    if len(dedup_rows) >= 2:
        starts = [r.start_ms for r in dedup_rows]
        gaps = [starts[i] - starts[i - 1] for i in range(1, len(starts))]
        dedup_gap_text = ",".join(str(g) for g in gaps[:20])

    expected_text = "glitch" if expected_glitch else "no glitch"
    detected_text = "glitch" if detected_glitch else "no glitch"
    outcome_text = {
        "TP": "expected glitch and detector found glitch",
        "TN": "expected no glitch and detector stayed clean",
        "FP": "expected no glitch but detector found glitch",
        "FN": "expected glitch but detector stayed clean",
    }.get(outcome, "unknown")
    loop_text = (
        f"would trigger alert in looped playback ({loop_projection.mode})"
        if loop_projection_pass
        else "would not trigger alert in looped playback"
    )
    prod_text = (
        f"would trigger live alert ({prod_simulation.mode})"
        if prod_simulation.trigger
        else "would not trigger live alert"
    )

    micro_dropouts = list(getattr(result, "micro_dropouts", []) or [])
    micro_per_min = (len(micro_dropouts) / duration_sec) * 60.0
    micro_longest_ms = max((d.duration_ms for d in micro_dropouts), default=0)
    dropout_triggers, dropout_peak_burst = simulate_dropout_rate_alerts(micro_dropouts, alert_cfg)
    dropout_rate_cfg = alert_cfg
    burst_window_s = float(dropout_rate_cfg.get("dropout_burst_window_seconds", 20.0))
    burst_min = int(dropout_rate_cfg.get("dropout_burst_min_count", 15))
    if dropout_triggers:
        first_ms, first_trigger = dropout_triggers[0]
        dropout_alert_text = (
            f"would alert chat ({first_trigger.path.replace('dropout_', '')}, "
            f"{first_trigger.severity}) at {first_ms / 1000.0:.1f}s"
        )
    else:
        dropout_alert_text = "would not alert"

    lines = [
        "CHOPPY_PLAYGROUND_REPORT v3",
        "Human Summary",
        f"Expected outcome: {expected_text}.",
        f"Detector outcome: {outcome} ({outcome_text}; detected {detected_text}).",
        f"Loop projection: {loop_text}.",
        (
            f"Live simulation: {prod_text}; counted detections={prod_simulation.counted_detection_count}, "
            f"dedup_suppressed={prod_simulation.dedup_suppressed_count}, blockers={prod_simulation.blocker_summary}."
        ),
        (
            f"Micro-dropouts: {len(micro_dropouts)} ({micro_per_min:.1f}/min), longest {micro_longest_ms} ms. "
            f"Dropout-rate alert: {dropout_alert_text}; peak {dropout_peak_burst} in {burst_window_s:.0f}s "
            f"(alerts at {burst_min})."
        ),
        "",
        f"sample={Path(result.file.path).name}",
        (
            f"audio=duration_ms:{result.file.duration_ms},sample_rate:{result.file.sample_rate},"
            f"channels:{result.file.channel_count},analysis_channel:{result.channel_index + 1}"
        ),
        (
            f"windowing=window_ms:{result.window_ms},step_ms:{result.step_ms},"
            f"warmup_ignore_ms:{result.warmup_ms}"
        ),
        (
            f"summary=windows:{len(rows)},high_conf:{result.high_confidence_count},"
            f"dedup_hits:{result.deduped_detection_count},warmup_suppressed:{result.warmup_suppressed_count},"
            f"max_conf_pct:{result.max_confidence_pct:.1f},avg_conf_pct:{result.average_confidence_pct:.1f}"
        ),
        (
            f"baseline=rms:{result.baseline_rms:.6f},sample_count:{result.baseline_sample_count},"
            f"established:{1 if result.baseline_established else 0}"
        ),
        f"baseline_source={result.baseline_source}",
        (
            f"rates=high_conf_per_min:{high_conf_per_min:.2f},dedup_per_min:{dedup_per_min:.2f},"
            f"primary_hit_windows:{primary_hit_windows},warmup_hit_windows:{warmup_hit_windows}"
        ),
        (
            f"confidence_dist=nonzero:{nonzero_conf},p50:{conf_p50:.1f},p75:{conf_p75:.1f},"
            f"p90:{conf_p90:.1f},p95:{conf_p95:.1f},p99:{conf_p99:.1f},max:{result.max_confidence_pct:.1f}"
        ),
        (
            f"expectation=expected_glitch:{1 if expected_glitch else 0},"
            f"detected_glitch:{1 if detected_glitch else 0},outcome:{outcome}"
        ),
        (
            "loop_alert_projection="
            f"trigger:{1 if loop_projection.trigger else 0},"
            f"mode:{loop_projection.mode},"
            f"first_alert_ms:{loop_projection.first_alert_ms},"
            f"events_per_loop:{loop_projection.qualifying_events_per_loop},"
            f"loop_duration_ms:{loop_projection.loop_duration_ms},"
            f"judgement:{'pass' if loop_projection_pass else 'fail'}"
        ),
        (
            "prod_alert_simulation="
            f"trigger:{1 if prod_simulation.trigger else 0},"
            f"mode:{prod_simulation.mode},"
            f"first_counted_ms:{prod_simulation.first_counted_ms},"
            f"first_fast_alert_ms:{prod_simulation.first_fast_alert_ms},"
            f"first_standard_alert_ms:{prod_simulation.first_standard_alert_ms},"
            f"counted_detections:{prod_simulation.counted_detection_count},"
            f"dedup_suppressed:{prod_simulation.dedup_suppressed_count},"
            f"max_fast_count:{prod_simulation.max_fast_count},"
            f"max_standard_count:{prod_simulation.max_standard_count},"
            f"blockers:{prod_simulation.blocker_summary}"
        ),
        f"active_methods={active_methods}",
        f"method_hits_high_conf={method_counts_text}",
        f"method_hits_all_windows={method_windows_all_text}",
        (
            f"feature_silence=silence_avg:{mean(silence_values):.4f},silence_p95:{pct(silence_values, 95):.4f},"
            f"silence_max:{float(np.max(silence_values)) if silence_values.size else 0.0:.4f},"
            f"gap_count_avg:{mean(gap_counts):.3f},gap_count_p95:{pct(gap_counts, 95):.3f},"
            f"gap_max_ms_p95:{pct(gap_max_values, 95):.1f},gap_max_ms_max:{float(np.max(gap_max_values)) if gap_max_values.size else 0.0:.1f}"
        ),
        (
            f"feature_envelope_mod=envelope_avg:{mean(envelope_values):.3f},envelope_p95:{pct(envelope_values, 95):.3f},"
            f"envelope_max:{float(np.max(envelope_values)) if envelope_values.size else 0.0:.3f},"
            f"mod_strength_p95:{pct(modulation_strength_values, 95):.3f},mod_strength_max:{float(np.max(modulation_strength_values)) if modulation_strength_values.size else 0.0:.3f},"
            f"mod_depth_p95:{pct(modulation_depth_values, 95):.3f},mod_depth_max:{float(np.max(modulation_depth_values)) if modulation_depth_values.size else 0.0:.3f},"
            f"mod_conc_p95:{pct(modulation_conc_values, 95):.3f},mod_conc_max:{float(np.max(modulation_conc_values)) if modulation_conc_values.size else 0.0:.3f}"
        ),
        f"dedup_gap_ms={dedup_gap_text}",
        f"dedup_windows={dedup_window_text}",
        f"top_windows={top_windows_text}",
        f"low_windows={low_windows_text}",
    ]

    normalized_markers = sorted({max(0, int(round(v))) for v in (markers_ms or [])})
    marker_points_text = "none"
    if normalized_markers:
        max_points = 120
        shown = normalized_markers[:max_points]
        marker_points_text = ",".join(str(v) for v in shown)
        if len(normalized_markers) > max_points:
            marker_points_text = f"{marker_points_text},...(+{len(normalized_markers) - max_points})"
    lines.append(
        "markers="
        f"provided:{1 if normalized_markers else 0},"
        f"count:{len(normalized_markers)},"
        f"latency_ms:{max(0, int(marker_latency_ms))},"
        f"match_window_ms:{max(0, int(marker_window_ms))}"
    )
    lines.append(f"marker_points_ms={marker_points_text}")

    micro_marker_hits, micro_matched = summarize_micro_dropout_markers(
        micro_dropouts,
        normalized_markers,
        marker_window_ms=marker_window_ms,
        marker_latency_ms=marker_latency_ms,
    )
    lines.append(
        "micro_dropouts="
        f"log_only:1,count:{len(micro_dropouts)},per_min:{micro_per_min:.2f},"
        f"longest_ms:{micro_longest_ms},"
        f"markers_with_dropout:{micro_marker_hits}/{len(normalized_markers)},"
        f"dropouts_near_marker:{micro_matched}/{len(micro_dropouts)}"
    )
    lines.append(
        "dropout_rate_alert="
        f"trigger:{1 if dropout_triggers else 0},"
        f"first_ms:{dropout_triggers[0][0] if dropout_triggers else -1},"
        f"path:{dropout_triggers[0][1].path if dropout_triggers else 'none'},"
        f"peak_burst_count:{dropout_peak_burst},"
        f"burst_window_s:{burst_window_s:g},burst_min_count:{burst_min},"
        f"note:live_reports_about_3s_later"
    )
    micro_points = ";".join(
        f"{d.start_ms}+{d.duration_ms}ms@-{d.depth_db:.0f}dB" for d in micro_dropouts[:200]
    )
    if len(micro_dropouts) > 200:
        micro_points += f";...(+{len(micro_dropouts) - 200})"
    lines.append(f"micro_dropout_points={micro_points or 'none'}")

    marker_summary = summarize_marker_alignment(
        rows=rows,
        markers_ms=normalized_markers,
        marker_window_ms=marker_window_ms,
    )
    if marker_summary is None:
        lines.append("marker_alignment=not_provided")
    else:
        hit_rate = (
            (marker_summary.marker_hits / marker_summary.marker_count) * 100.0
            if marker_summary.marker_count > 0
            else 0.0
        )
        lines.append(
            "marker_alignment="
            f"marker_count:{marker_summary.marker_count},"
            f"marker_window_ms:{marker_summary.marker_window_ms},"
            f"marker_hits:{marker_summary.marker_hits},"
            f"marker_misses:{marker_summary.marker_misses},"
            f"outside_marker_hits:{marker_summary.outside_marker_hits},"
            f"hit_rate_pct:{hit_rate:.1f}"
        )
        burst_summary, human_bursts, detector_bursts = summarize_burst_alignment(
            rows=rows,
            markers_ms=normalized_markers,
            marker_window_ms=marker_window_ms,
        )
        human_recall_pct = (
            (burst_summary.human_bursts_covered / burst_summary.human_burst_count) * 100.0
            if burst_summary.human_burst_count > 0
            else 0.0
        )
        detector_precision_pct = (
            (burst_summary.detector_bursts_overlapping_human / burst_summary.detector_burst_count) * 100.0
            if burst_summary.detector_burst_count > 0
            else 0.0
        )
        lines.append(
            "burst_alignment="
            f"human_bursts:{burst_summary.human_burst_count},"
            f"detector_bursts:{burst_summary.detector_burst_count},"
            f"human_covered:{burst_summary.human_bursts_covered},"
            f"human_missed:{burst_summary.human_bursts_missed},"
            f"detector_overlap:{burst_summary.detector_bursts_overlapping_human},"
            f"detector_outside:{burst_summary.detector_bursts_outside_human},"
            f"human_recall_pct:{human_recall_pct:.1f},"
            f"detector_precision_pct:{detector_precision_pct:.1f}"
        )
        lines.append(f"human_bursts_ms={format_burst_intervals(human_bursts)}")
        lines.append(f"detector_bursts_ms={format_burst_intervals(detector_bursts)}")

    if extended_report:
        near_threshold_rows = [
            r for r in rows if (65.0 <= float(r.confidence_pct) < 75.0)
        ]
        near_threshold_text = ";".join(
            f"{r.start_ms}-{r.end_ms}@{r.confidence_pct:.1f}%|{r.methods or '-'}"
            for r in near_threshold_rows[:300]
        ) or "none"
        high_conf_windows_text = ";".join(
            f"{r.start_ms}-{r.end_ms}@{r.confidence_pct:.1f}%|{r.methods or '-'}"
            for r in high_conf_rows[:500]
        ) or "none"

        # Group adjacent near/high windows into coarse burst clusters.
        cluster_source = sorted(
            [r for r in rows if float(r.confidence_pct) >= 65.0],
            key=lambda r: r.start_ms,
        )
        cluster_items: list[str] = []
        if cluster_source:
            cluster_start = cluster_source[0].start_ms
            cluster_end = cluster_source[0].end_ms
            cluster_count = 1
            cluster_peak = float(cluster_source[0].confidence_pct)
            cluster_silence_sum = float(cluster_source[0].silence_ratio)
            for row in cluster_source[1:]:
                if row.start_ms - cluster_end <= 1000:
                    cluster_end = max(cluster_end, row.end_ms)
                    cluster_count += 1
                    cluster_peak = max(cluster_peak, float(row.confidence_pct))
                    cluster_silence_sum += float(row.silence_ratio)
                    continue
                cluster_items.append(
                    f"{cluster_start}-{cluster_end}|n:{cluster_count}|peak:{cluster_peak:.1f}|sil_avg:{(cluster_silence_sum / max(1, cluster_count)):.3f}"
                )
                cluster_start = row.start_ms
                cluster_end = row.end_ms
                cluster_count = 1
                cluster_peak = float(row.confidence_pct)
                cluster_silence_sum = float(row.silence_ratio)
            cluster_items.append(
                f"{cluster_start}-{cluster_end}|n:{cluster_count}|peak:{cluster_peak:.1f}|sil_avg:{(cluster_silence_sum / max(1, cluster_count)):.3f}"
            )
        cluster_summary_text = ";".join(cluster_items[:200]) or "none"

        method_transitions: dict[str, int] = {}
        prev_method_key: str | None = None
        for row in rows:
            method_key = row.methods or "-"
            if prev_method_key is not None:
                key = f"{prev_method_key}->{method_key}"
                method_transitions[key] = method_transitions.get(key, 0) + 1
            prev_method_key = method_key
        transition_text = ",".join(
            f"{k}:{method_transitions[k]}"
            for k in sorted(method_transitions, key=lambda x: method_transitions[x], reverse=True)[:25]
        ) or "none"

        top_negative_rows = sorted(
            [r for r in rows if not r.high_confidence and float(r.confidence_pct) > 0.0],
            key=lambda r: r.confidence_pct,
            reverse=True,
        )[:25]
        top_negative_text = ";".join(
            f"{r.start_ms}-{r.end_ms}@{r.confidence_pct:.1f}%|{r.methods or '-'}"
            for r in top_negative_rows
        ) or "none"

        def range_text(values: np.ndarray) -> str:
            if values.size == 0:
                return "min:0,p50:0,p90:0,p99:0,max:0"
            return (
                f"min:{float(np.min(values)):.4f},"
                f"p50:{float(np.percentile(values, 50)):.4f},"
                f"p90:{float(np.percentile(values, 90)):.4f},"
                f"p99:{float(np.percentile(values, 99)):.4f},"
                f"max:{float(np.max(values)):.4f}"
            )

        method_presence = {
            "silence_gaps": sum(1 for r in rows if "silence_gaps" in (r.methods or "")),
            "silence_gaps_persistent": sum(1 for r in rows if "silence_gaps_persistent" in (r.methods or "")),
            "envelope_discontinuity": sum(1 for r in rows if "envelope_discontinuity" in (r.methods or "")),
            "amplitude_modulation": sum(1 for r in rows if "amplitude_modulation" in (r.methods or "")),
            "compact_silence_cluster": sum(1 for r in rows if "compact_silence_cluster" in (r.methods or "")),
            "modulation_mid_silence_cluster": sum(1 for r in rows if "modulation_mid_silence_cluster" in (r.methods or "")),
            "modulation_burst_cluster": sum(1 for r in rows if "modulation_burst_cluster" in (r.methods or "")),
            "subtle_sparse_cluster": sum(1 for r in rows if "subtle_sparse_cluster" in (r.methods or "")),
            "subtle_modulation_cluster": sum(1 for r in rows if "subtle_modulation_cluster" in (r.methods or "")),
            "burst_episode_cluster": sum(1 for r in rows if "burst_episode_cluster" in (r.methods or "")),
        }
        promotion_audit = (
            f"persistent_rows:{method_presence['silence_gaps_persistent']},"
            f"silence_rows:{method_presence['silence_gaps']},"
            f"envelope_rows:{method_presence['envelope_discontinuity']},"
            f"mod_rows:{method_presence['amplitude_modulation']},"
            f"compact_silence_rows:{method_presence['compact_silence_cluster']},"
            f"modulation_mid_silence_rows:{method_presence['modulation_mid_silence_cluster']},"
            f"modulation_burst_rows:{method_presence['modulation_burst_cluster']},"
            f"subtle_sparse_rows:{method_presence['subtle_sparse_cluster']},"
            f"subtle_rows:{method_presence['subtle_modulation_cluster']},"
            f"burst_episode_rows:{method_presence['burst_episode_cluster']}"
        )
        alert_cfg = settings.advanced_alert_config if isinstance(settings.advanced_alert_config, dict) else {}

        lines.extend(
            [
                "extended=1",
                f"high_conf_windows={high_conf_windows_text}",
                f"near_threshold_windows={near_threshold_text}",
                f"cluster_summary={cluster_summary_text}",
                f"method_transition_counts={transition_text}",
                f"top_negative_windows={top_negative_text}",
                (
                    "raw_feature_ranges="
                    f"silence[{range_text(silence_values)}],"
                    f"gap_count[{range_text(gap_counts)}],"
                    f"gap_max_ms[{range_text(gap_max_values)}],"
                    f"envelope[{range_text(envelope_values)}],"
                    f"mod_strength[{range_text(modulation_strength_values)}],"
                    f"mod_depth[{range_text(modulation_depth_values)}],"
                    f"mod_conc[{range_text(modulation_conc_values)}]"
                ),
                f"promotion_audit={promotion_audit}",
                (
                    "promotion_toggles="
                    f"subtle_modulation:{1 if bool(alert_cfg.get('enable_subtle_modulation_promotion', False)) else 0},"
                    f"burst_episode:{1 if bool(alert_cfg.get('enable_burst_episode_promotion', False)) else 0}"
                ),
                f"counted_detection_windows={_format_event_windows(counted_rows)}",
                f"dedup_suppressed_windows={_format_event_windows(dedup_suppressed_rows)}",
                f"counted_cluster_summary={_format_event_clusters(counted_rows)}",
                f"dedup_suppressed_cluster_summary={_format_event_clusters(dedup_suppressed_rows)}",
                f"counted_reason_summary={_summarize_reason_counts(counted_rows)}",
                f"dedup_suppressed_reason_summary={_summarize_reason_counts(dedup_suppressed_rows)}",
            ]
        )
    else:
        lines.append("extended=0")

    lines.extend([
        "",
        "PASTEABLE_SETTINGS",
    ])
    lines.extend(_build_pasteable_settings_block(settings))

    return "\n".join(lines) + "\n"


def _decode_pcm_frames(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        return (data - 128.0) / 128.0
    if sample_width == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        return data / 32768.0
    if sample_width == 3:
        data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            data[:, 0].astype(np.int32)
            | (data[:, 1].astype(np.int32) << 8)
            | (data[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        return (signed.astype(np.float32) / 8388608.0).astype(np.float32)
    if sample_width == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32)
        return data / 2147483648.0
    raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")


def _decode_float_frames(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
    if sample_width == 8:
        return np.frombuffer(raw, dtype="<f8").astype(np.float32, copy=False)
    raise ValueError(f"Unsupported float WAV sample width: {sample_width} bytes")


def _parse_fmt_chunk(fmt_data: bytes) -> dict[str, int]:
    if len(fmt_data) < 16:
        raise ValueError("Invalid WAV fmt chunk")
    (
        format_tag,
        channel_count,
        sample_rate,
        _byte_rate,
        block_align,
        bits_per_sample,
    ) = struct.unpack("<HHIIHH", fmt_data[:16])
    subformat_tag = 0
    if format_tag == 0xFFFE and len(fmt_data) >= 40:
        # WAVE_FORMAT_EXTENSIBLE: decode first DWORD of GUID when it follows
        # the canonical WAVEFORMATEX GUID tail.
        subformat_guid = fmt_data[24:40]
        guid_tail = b"\x00\x00\x10\x00\x80\x00\x00\xAA\x00\x38\x9B\x71"
        if len(subformat_guid) == 16 and subformat_guid.endswith(guid_tail):
            subformat_tag = int(struct.unpack("<I", subformat_guid[:4])[0] & 0xFFFF)
    return {
        "format_tag": int(format_tag),
        "subformat_tag": int(subformat_tag),
        "channel_count": int(channel_count),
        "sample_rate": int(sample_rate),
        "block_align": int(block_align),
        "bits_per_sample": int(bits_per_sample),
    }


def _read_wav_riff_fallback(path: Path) -> tuple[int, int, int, int, bytes, int]:
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] not in {b"RIFF", b"RF64"} or header[8:12] != b"WAVE":
            raise ValueError("Not a valid RIFF/WAVE file")

        fmt_info: dict[str, int] | None = None
        data_chunk: bytes | None = None
        while True:
            chunk_header = f.read(8)
            if len(chunk_header) < 8:
                break
            chunk_id, chunk_size = struct.unpack("<4sI", chunk_header)
            chunk_data = f.read(chunk_size)
            if chunk_size % 2:
                f.read(1)
            if chunk_id == b"fmt ":
                fmt_info = _parse_fmt_chunk(chunk_data)
            elif chunk_id == b"data":
                data_chunk = chunk_data
                if fmt_info is not None:
                    break

    if fmt_info is None:
        raise ValueError("WAV fmt chunk not found")
    if data_chunk is None:
        raise ValueError("WAV data chunk not found")

    format_tag = int(fmt_info["format_tag"])
    subformat_tag = int(fmt_info["subformat_tag"])
    channel_count = int(fmt_info["channel_count"])
    sample_rate = int(fmt_info["sample_rate"])
    block_align = max(1, int(fmt_info["block_align"]))
    bits_per_sample = int(fmt_info["bits_per_sample"])
    sample_width = max(1, bits_per_sample // 8)
    frame_count = int(len(data_chunk) // block_align)

    # 1 = PCM int, 3 = IEEE float. Extensible maps through subformat_tag.
    normalized_tag = format_tag
    if normalized_tag == 0xFFFE:
        normalized_tag = subformat_tag
    if normalized_tag not in {1, 3}:
        raise ValueError(f"Unsupported WAV format tag: {format_tag} (subformat: {subformat_tag})")
    return sample_rate, channel_count, frame_count, sample_width, data_chunk, normalized_tag


def load_wav_file(path: str) -> LoadedWavFile:
    wav_path = Path(path).expanduser()
    try:
        with wave.open(str(wav_path), "rb") as wav_file:
            if wav_file.getcomptype() != "NONE":
                raise ValueError(
                    f"Unsupported WAV compression '{wav_file.getcomptype()}'. Use PCM WAV files."
                )
            sample_rate = int(wav_file.getframerate())
            channel_count = int(wav_file.getnchannels())
            frame_count = int(wav_file.getnframes())
            sample_width = int(wav_file.getsampwidth())
            raw = wav_file.readframes(frame_count)
            decoded = _decode_pcm_frames(raw, sample_width)
    except wave.Error as exc:
        sample_rate, channel_count, frame_count, sample_width, raw, format_tag = _read_wav_riff_fallback(wav_path)
        if format_tag == 3:
            decoded = _decode_float_frames(raw, sample_width)
        else:
            decoded = _decode_pcm_frames(raw, sample_width)
        if decoded.size == 0:
            raise ValueError(str(exc)) from exc

    if channel_count > 1:
        decoded = decoded.reshape(-1, channel_count)
    else:
        decoded = decoded.reshape(-1, 1)

    duration_ms = int(round((frame_count / float(sample_rate or 1)) * 1000.0))
    return LoadedWavFile(
        path=str(wav_path),
        sample_rate=sample_rate,
        channel_count=channel_count,
        frame_count=frame_count,
        duration_ms=duration_ms,
        samples=decoded.astype(np.float32, copy=False),
    )


def analyze_wav_file(
    loaded: LoadedWavFile,
    settings: AppSettings,
    *,
    channel_index: int,
    window_ms: int,
    step_ms: int,
    warmup_ms: int,
    baseline_profile: dict | None = None,
    cancel_event: threading.Event | None = None,
) -> PlaygroundAnalysisResult:
    """Replay completed windows through the same decision engine as live audio.

    Audio time drives baseline learning, promotions, warmup and cooldowns. Window
    starts remain available for plotting, but a decision cannot occur before the
    window ends. Each replay owns its settings and never changes a live detector.
    """
    import live_analysis

    # Keep zero available as the detector's "not started" timestamp sentinel.
    epoch = 1000.0
    replay_time = epoch
    alert_config = dict(settings.advanced_alert_config)
    alert_config["alert_cooldown_ms"] = settings.alert_cooldown_ms
    detector = live_analysis.BalancedChoppyDetector(
        enable_twitch=False,
        alert_config=alert_config,
        thresholds=settings.advanced_thresholds,
        approaches=settings.detection_methods,
        clock=lambda: replay_time,
    )
    detector.sample_rate = int(loaded.sample_rate)
    detector.stream_warmup_until = epoch + max(0, int(warmup_ms)) / 1000.0
    baseline_source = "learned"
    if apply_baseline_profile_to_detector(detector, baseline_profile):
        baseline_source = "imported"

    channel_idx = max(0, min(int(channel_index), loaded.channel_count - 1))
    mono = loaded.samples[:, channel_idx]
    total_samples = int(len(mono))
    if total_samples <= 0:
        raise ValueError("WAV file has no audio samples")

    window_samples = max(256, int(round(loaded.sample_rate * (window_ms / 1000.0))))
    step_samples = max(64, int(round(loaded.sample_rate * (step_ms / 1000.0))))
    window_samples = min(window_samples, total_samples)
    step_samples = min(step_samples, window_samples)

    rows: list[PlaygroundTelemetryRow] = []
    high_confidence_count = 0
    warmup_suppressed_count = 0
    deduped_detection_count = 0
    confidences: list[float] = []

    max_start = max(0, total_samples - window_samples)
    for start in range(0, max_start + 1, step_samples):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Playground analysis canceled.")
        end = start + window_samples
        window = mono[start:end]
        start_ms = int(round((start / loaded.sample_rate) * 1000.0))
        end_ms = int(round((end / loaded.sample_rate) * 1000.0))
        replay_time = epoch + end / loaded.sample_rate
        decision = detector.process_audio_window(window, replay_time)
        results = decision["results"]
        confidence = float(decision["confidence"])
        confidence_pct = float(round(confidence * 100.0, 1))
        high_confidence = bool(results) and confidence >= 0.75
        suppressed_by_warmup = decision["skipped_reason"] == "warmup"
        deduped_detection = bool(decision["accepted"])
        high_confidence_count += int(high_confidence)
        # Warmup windows are not scored; this counts skipped windows, not
        # hypothetical glitches that would require mutating detector state.
        warmup_suppressed_count += int(suppressed_by_warmup)
        deduped_detection_count += int(deduped_detection)
        confidences.append(confidence_pct)

        rms = float(np.sqrt(np.mean(window**2)))
        rms_dbfs = max(-120.0, min(0.0, 20.0 * math.log10(rms + 1e-12)))
        silence = results.get("silence_gaps", {})
        gaps = silence.get("gaps", [])
        max_gap_ms = max((float(gap.get("duration_ms", 0.0)) for gap in gaps), default=0.0)
        envelope = results.get("envelope_discontinuity", {})
        modulation = results.get("amplitude_modulation", {})
        rows.append(
            PlaygroundTelemetryRow(
                index=len(rows) + 1,
                start_ms=start_ms,
                end_ms=end_ms,
                rms_dbfs=float(round(rms_dbfs, 2)),
                confidence_pct=confidence_pct,
                high_confidence=high_confidence,
                primary_hit=bool(decision["primary_hit"]),
                deduped_detection=deduped_detection,
                suppressed_by_warmup=suppressed_by_warmup,
                methods=", ".join(decision["methods"]),
                reasons=str(decision["reasons"] or decision["skipped_reason"] or ""),
                silence_ratio=float(round(float(silence.get("score", 0.0) or 0.0), 4)),
                gap_count=len(gaps),
                max_gap_ms=float(round(max_gap_ms, 1)),
                envelope_score=float(round(float(envelope.get("score", 0.0) or 0.0), 3)),
                modulation_strength=float(round(float(modulation.get("score", 0.0) or 0.0), 3)),
                modulation_freq_hz=float(round(float(modulation.get("peak_freq_hz", 0.0) or 0.0), 2)),
                modulation_depth=float(round(float(modulation.get("depth", 0.0) or 0.0), 3)),
                modulation_peak_concentration=float(
                    round(float(modulation.get("peak_concentration", 0.0) or 0.0), 3)
                ),
            )
        )

    baseline_history = list(detector.baseline_stats.get("rms_history", []))
    baseline_rms = float(np.median(baseline_history)) if baseline_history else float(detector.get_baseline_rms())
    return PlaygroundAnalysisResult(
        file=loaded,
        channel_index=channel_idx,
        window_ms=int(window_ms),
        step_ms=int(step_ms),
        warmup_ms=int(warmup_ms),
        rows=rows,
        deduped_detection_count=deduped_detection_count,
        high_confidence_count=high_confidence_count,
        warmup_suppressed_count=warmup_suppressed_count,
        max_confidence_pct=float(round(max(confidences, default=0.0), 1)),
        average_confidence_pct=float(round(sum(confidences) / len(confidences), 1)) if confidences else 0.0,
        baseline_rms=baseline_rms,
        baseline_sample_count=len(baseline_history),
        baseline_established=bool(detector.baseline_stats.get("established_baseline")),
        baseline_source=baseline_source,
        micro_dropouts=find_micro_dropouts(mono, int(loaded.sample_rate)),
    )


def apply_baseline_profile_to_detector(detector, baseline_profile: dict | None) -> bool:
    if not isinstance(baseline_profile, dict):
        return False
    baseline = baseline_profile.get("baseline")
    if not isinstance(baseline, dict):
        return False

    rms_history_raw = baseline.get("rms_history")
    normalized_history: list[float] = []
    if isinstance(rms_history_raw, list):
        for item in rms_history_raw:
            try:
                value = float(item)
            except Exception:
                continue
            if math.isfinite(value) and value > 0.0:
                normalized_history.append(value)
    normalized_history = normalized_history[-50:]

    try:
        established = bool(int(baseline.get("established", 0)))
    except Exception:
        established = False

    baseline_rms = baseline.get("rms")
    if not normalized_history and baseline_rms is not None:
        try:
            fallback_rms = float(baseline_rms)
        except Exception:
            fallback_rms = 0.0
        if math.isfinite(fallback_rms) and fallback_rms > 0.0:
            normalized_history = [fallback_rms] * 8

    if not normalized_history:
        return False

    with detector.lock:
        detector.baseline_stats["rms_history"].clear()
        detector.baseline_stats["rms_history"].extend(normalized_history)
        detector.baseline_stats["established_baseline"] = established
        detector.baseline_stats["learning_started_at"] = 0.0
        detector.baseline_stats["last_blocked_at"] = 0.0
    return True


def summarize_marker_alignment(
    *,
    rows: list[PlaygroundTelemetryRow],
    markers_ms: list[int] | None,
    marker_window_ms: int,
) -> MarkerAlignmentSummary | None:
    if not markers_ms:
        return None
    normalized = sorted({max(0, int(round(v))) for v in markers_ms})
    if not normalized:
        return None
    window = max(0, int(marker_window_ms))
    dedup_rows = [r for r in rows if r.deduped_detection]

    marker_hits = 0
    for marker in normalized:
        if any((row.start_ms - window) <= marker <= (row.end_ms + window) for row in dedup_rows):
            marker_hits += 1
    marker_misses = max(0, len(normalized) - marker_hits)

    outside_marker_hits = 0
    for row in dedup_rows:
        overlaps_any_marker = any(
            (row.start_ms - window) <= marker <= (row.end_ms + window)
            for marker in normalized
        )
        if not overlaps_any_marker:
            outside_marker_hits += 1
    return MarkerAlignmentSummary(
        marker_count=len(normalized),
        marker_window_ms=window,
        marker_hits=marker_hits,
        marker_misses=marker_misses,
        outside_marker_hits=outside_marker_hits,
    )


def summarize_burst_alignment(
    *,
    rows: list[PlaygroundTelemetryRow],
    markers_ms: list[int],
    marker_window_ms: int,
) -> tuple[BurstAlignmentSummary, list[BurstInterval], list[BurstInterval]]:
    marker_intervals = [
        BurstInterval(
            start_ms=max(0, marker - marker_window_ms),
            end_ms=max(0, marker + marker_window_ms),
        )
        for marker in markers_ms
    ]
    human_bursts = merge_burst_intervals(marker_intervals, bridge_ms=max(0, int(marker_window_ms)))

    detector_intervals = [
        BurstInterval(start_ms=int(row.start_ms), end_ms=int(row.end_ms))
        for row in rows
        if row.deduped_detection
    ]
    detector_bursts = merge_burst_intervals(detector_intervals, bridge_ms=1000)

    human_bursts_covered = sum(
        1 for hb in human_bursts if any(intervals_overlap(hb, db) for db in detector_bursts)
    )
    human_bursts_missed = max(0, len(human_bursts) - human_bursts_covered)

    detector_bursts_overlapping_human = sum(
        1 for db in detector_bursts if any(intervals_overlap(db, hb) for hb in human_bursts)
    )
    detector_bursts_outside_human = max(0, len(detector_bursts) - detector_bursts_overlapping_human)

    return (
        BurstAlignmentSummary(
            human_burst_count=len(human_bursts),
            detector_burst_count=len(detector_bursts),
            human_bursts_covered=human_bursts_covered,
            human_bursts_missed=human_bursts_missed,
            detector_bursts_overlapping_human=detector_bursts_overlapping_human,
            detector_bursts_outside_human=detector_bursts_outside_human,
        ),
        human_bursts,
        detector_bursts,
    )


def merge_burst_intervals(
    intervals: list[BurstInterval],
    *,
    bridge_ms: int,
) -> list[BurstInterval]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda it: (it.start_ms, it.end_ms))
    merged: list[BurstInterval] = [BurstInterval(start_ms=ordered[0].start_ms, end_ms=ordered[0].end_ms)]
    for current in ordered[1:]:
        tail = merged[-1]
        if current.start_ms <= (tail.end_ms + max(0, int(bridge_ms))):
            tail.end_ms = max(tail.end_ms, current.end_ms)
            continue
        merged.append(BurstInterval(start_ms=current.start_ms, end_ms=current.end_ms))
    return merged


def intervals_overlap(a: BurstInterval, b: BurstInterval) -> bool:
    return a.start_ms <= b.end_ms and b.start_ms <= a.end_ms


def format_burst_intervals(intervals: list[BurstInterval], *, max_items: int = 80) -> str:
    if not intervals:
        return "none"
    shown = intervals[:max_items]
    text = ";".join(f"{int(it.start_ms)}-{int(it.end_ms)}" for it in shown)
    if len(intervals) > max_items:
        text = f"{text};...(+{len(intervals) - max_items})"
    return text


def marker_sidecar_path(wav_path: str | Path) -> Path:
    path = Path(wav_path).expanduser()
    return path.with_suffix(path.suffix + ".markers.json")


def baseline_sidecar_path(wav_path: str | Path) -> Path:
    path = Path(wav_path).expanduser()
    return path.with_suffix(path.suffix + ".baseline.json")


def _normalize_marker_points(values: object) -> list[int]:
    if not isinstance(values, list):
        return []
    normalized: list[int] = []
    for item in values:
        try:
            value = int(round(float(item)))
        except Exception:
            continue
        if value >= 0:
            normalized.append(value)
    return sorted(set(normalized))


def _normalize_marker_detail_payload(values: object) -> dict[int, dict[str, str]]:
    if not isinstance(values, dict):
        return {}
    normalized: dict[int, dict[str, str]] = {}
    for raw_key, raw_value in values.items():
        try:
            marker_ms = int(round(float(raw_key)))
        except Exception:
            continue
        if marker_ms < 0 or not isinstance(raw_value, dict):
            continue
        severity = str(raw_value.get("severity", "")).strip()
        glitch_type = str(raw_value.get("type", "")).strip()
        shape = str(raw_value.get("shape", "")).strip()
        notes = str(raw_value.get("notes", "")).strip()
        normalized[marker_ms] = {
            "severity": severity,
            "type": glitch_type,
            "shape": shape,
            "notes": notes,
        }
    return normalized


def _normalize_detected_review_payload(values: object) -> dict[str, dict[int, dict[str, str]]]:
    if not isinstance(values, dict):
        return {"standard": {}, "fast": {}}

    def _normalize_mode(mode_key: str) -> dict[int, dict[str, str]]:
        mode_payload = values.get(mode_key)
        if not isinstance(mode_payload, dict):
            return {}
        normalized: dict[int, dict[str, str]] = {}
        for raw_key, raw_value in mode_payload.items():
            try:
                marker_ms = int(round(float(raw_key)))
            except Exception:
                continue
            if marker_ms < 0 or not isinstance(raw_value, dict):
                continue
            review = str(raw_value.get("review", "")).strip()
            severity = str(raw_value.get("severity", "")).strip()
            glitch_type = str(raw_value.get("type", "")).strip()
            shape = str(raw_value.get("shape", "")).strip()
            notes = str(raw_value.get("notes", "")).strip()
            normalized[marker_ms] = {
                "review": review,
                "severity": severity,
                "type": glitch_type,
                "shape": shape,
                "notes": notes,
            }
        return normalized

    return {
        "standard": _normalize_mode("standard"),
        "fast": _normalize_mode("fast"),
    }


def _stringify_marker_map(values: dict[int, dict[str, str]]) -> dict[str, dict[str, str]]:
    output: dict[str, dict[str, str]] = {}
    for marker_ms in sorted(values):
        payload = values.get(marker_ms, {})
        if not isinstance(payload, dict):
            continue
        output[str(int(marker_ms))] = {
            "severity": str(payload.get("severity", "")).strip(),
            "type": str(payload.get("type", "")).strip(),
            "shape": str(payload.get("shape", "")).strip(),
            "notes": str(payload.get("notes", "")).strip(),
        }
    return output


def _stringify_detected_review_map(values: dict[str, dict[int, dict[str, str]]]) -> dict[str, dict[str, dict[str, str]]]:
    output: dict[str, dict[str, dict[str, str]]] = {"standard": {}, "fast": {}}
    for mode_key in ("standard", "fast"):
        mode_values = values.get(mode_key, {})
        if not isinstance(mode_values, dict):
            continue
        for marker_ms in sorted(mode_values):
            payload = mode_values.get(marker_ms, {})
            if not isinstance(payload, dict):
                continue
            output[mode_key][str(int(marker_ms))] = {
                "review": str(payload.get("review", "")).strip(),
                "severity": str(payload.get("severity", "")).strip(),
                "type": str(payload.get("type", "")).strip(),
                "shape": str(payload.get("shape", "")).strip(),
                "notes": str(payload.get("notes", "")).strip(),
            }
    return output


def load_marker_sidecar_payload(wav_path: str | Path) -> dict[str, object]:
    sidecar = marker_sidecar_path(wav_path)
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {
            "markers_ms": [],
            "detected_standard_ms": [],
            "detected_fast_ms": [],
            "detected_dropout_ms": [],
            "detected_dropout_alert_ms": [],
            "user_marker_details": {},
            "detected_marker_reviews": {"standard": {}, "fast": {}},
        }
    except Exception:
        return {
            "markers_ms": [],
            "detected_standard_ms": [],
            "detected_fast_ms": [],
            "detected_dropout_ms": [],
            "detected_dropout_alert_ms": [],
            "user_marker_details": {},
            "detected_marker_reviews": {"standard": {}, "fast": {}},
        }
    if not isinstance(payload, dict):
        return {
            "markers_ms": [],
            "detected_standard_ms": [],
            "detected_fast_ms": [],
            "detected_dropout_ms": [],
            "detected_dropout_alert_ms": [],
            "user_marker_details": {},
            "detected_marker_reviews": {"standard": {}, "fast": {}},
        }

    manual_markers = _normalize_marker_points(payload.get("markers_ms"))
    detected_payload = payload.get("detected_markers")
    if isinstance(detected_payload, dict):
        detected_standard = _normalize_marker_points(detected_payload.get("standard_ms"))
        detected_fast = _normalize_marker_points(detected_payload.get("fast_ms"))
        detected_dropout = _normalize_marker_points(detected_payload.get("dropout_ms"))
        detected_dropout_alert = _normalize_marker_points(detected_payload.get("dropout_alert_ms"))
    else:
        detected_standard = []
        detected_fast = []
        detected_dropout = []
        detected_dropout_alert = []

    user_marker_details = _normalize_marker_detail_payload(payload.get("user_marker_details"))
    detected_marker_reviews = _normalize_detected_review_payload(payload.get("detected_marker_reviews"))

    return {
        "markers_ms": manual_markers,
        "detected_standard_ms": detected_standard,
        "detected_fast_ms": detected_fast,
        "detected_dropout_ms": detected_dropout,
        "detected_dropout_alert_ms": detected_dropout_alert,
        "user_marker_details": user_marker_details,
        "detected_marker_reviews": detected_marker_reviews,
    }


def load_marker_sidecar(wav_path: str | Path) -> list[int]:
    return list(load_marker_sidecar_payload(wav_path).get("markers_ms", []))


def save_marker_sidecar(
    loaded: LoadedWavFile,
    markers_ms: list[int],
) -> Path:
    existing = load_marker_sidecar_payload(loaded.path)
    return save_marker_sidecar_payload(
        loaded,
        markers_ms=markers_ms,
        detected_standard_ms=list(existing.get("detected_standard_ms", [])),
        detected_fast_ms=list(existing.get("detected_fast_ms", [])),
        user_marker_details=dict(existing.get("user_marker_details", {})),
        detected_marker_reviews=dict(existing.get("detected_marker_reviews", {"standard": {}, "fast": {}})),
    )


def save_marker_sidecar_payload(
    loaded: LoadedWavFile,
    *,
    markers_ms: list[int],
    detected_standard_ms: list[int],
    detected_fast_ms: list[int],
    user_marker_details: dict[int, dict[str, str]] | None = None,
    detected_marker_reviews: dict[str, dict[int, dict[str, str]]] | None = None,
    detected_dropout_ms: list[int] | None = None,
    detected_dropout_alert_ms: list[int] | None = None,
) -> Path:
    sidecar = marker_sidecar_path(loaded.path)
    if detected_dropout_ms is None or detected_dropout_alert_ms is None:
        # Callers that don't deal with micro-dropouts keep whatever was saved before.
        existing_payload = load_marker_sidecar_payload(loaded.path)
        if detected_dropout_ms is None:
            detected_dropout_ms = list(existing_payload.get("detected_dropout_ms", []))
        if detected_dropout_alert_ms is None:
            detected_dropout_alert_ms = list(existing_payload.get("detected_dropout_alert_ms", []))
    detected_dropout = _normalize_marker_points(detected_dropout_ms)
    detected_dropout_alert = _normalize_marker_points(detected_dropout_alert_ms)
    cleaned = _normalize_marker_points(markers_ms)
    detected_standard = _normalize_marker_points(detected_standard_ms)
    detected_fast = _normalize_marker_points(detected_fast_ms)
    normalized_user_details = _normalize_marker_detail_payload(user_marker_details or {})
    normalized_detected_reviews = _normalize_detected_review_payload(detected_marker_reviews or {})

    # Keep only detail/review entries that still exist in current marker lanes.
    normalized_user_details = {
        marker_ms: payload
        for marker_ms, payload in normalized_user_details.items()
        if marker_ms in cleaned
    }
    detected_standard_set = set(detected_standard)
    detected_fast_set = set(detected_fast)
    normalized_detected_reviews["standard"] = {
        marker_ms: payload
        for marker_ms, payload in normalized_detected_reviews.get("standard", {}).items()
        if marker_ms in detected_standard_set
    }
    normalized_detected_reviews["fast"] = {
        marker_ms: payload
        for marker_ms, payload in normalized_detected_reviews.get("fast", {}).items()
        if marker_ms in detected_fast_set
    }
    payload = {
        "version": 3,
        "wav_file": Path(loaded.path).name,
        "duration_ms": int(loaded.duration_ms),
        "sample_rate": int(loaded.sample_rate),
        "channel_count": int(loaded.channel_count),
        "markers_ms": cleaned,
        "detected_markers": {
            "standard_ms": detected_standard,
            "fast_ms": detected_fast,
            "dropout_ms": detected_dropout,
            "dropout_alert_ms": detected_dropout_alert,
        },
        "user_marker_details": _stringify_marker_map(normalized_user_details),
        "detected_marker_reviews": _stringify_detected_review_map(normalized_detected_reviews),
    }
    sidecar.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return sidecar


def load_baseline_sidecar(wav_path: str | Path) -> dict | None:
    sidecar = baseline_sidecar_path(wav_path)
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    baseline = payload.get("baseline")
    if not isinstance(baseline, dict):
        return None
    return payload


def save_baseline_sidecar(wav_path: str | Path, payload: dict) -> Path:
    sidecar = baseline_sidecar_path(wav_path)
    sidecar.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return sidecar


def write_mono_wav_file(path: str | Path, samples: np.ndarray, sample_rate: int) -> Path:
    wav_path = Path(path).expanduser()
    pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
    if pcm.size == 0:
        raise ValueError("No audio samples to write")
    pcm = np.clip(pcm, -1.0, 1.0)
    pcm_i16 = np.round(pcm * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(max(1, sample_rate)))
        wav.writeframes(pcm_i16.tobytes())
    return wav_path
