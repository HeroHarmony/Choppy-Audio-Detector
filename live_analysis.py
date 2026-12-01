#!/usr/bin/env python3
"""
Balanced Choppy Audio Detector
Focused on detecting streaming-related audio glitches while ignoring normal audio dynamics
"""

import numpy as np
import sounddevice as sd
import threading
import time
import time as time_module
import argparse
from collections import deque
from datetime import datetime
from queue import Empty, Full, Queue
import warnings
import logging
import math
import traceback
warnings.filterwarnings('ignore')

from choppy_detector_gui.audio_buffer import AudioRingBuffer
from choppy_detector_gui.alert_templates import AlertTemplates, severity_for_detection_count
from choppy_detector_gui.micro_dropouts import (
    DropoutRateConfig,
    DropoutRateTracker,
    StreamingMicroDropoutFinder,
)
from choppy_detector_gui.audio_devices import (
    get_hostapi_name,
    infer_obs_monitoring_device,
    list_audio_devices as list_all_audio_devices,
    list_input_devices,
)

# Import Twitch bot (assuming it's in the same directory)
try:
    from twitch_chat import TwitchBot
    TWITCH_AVAILABLE = True
except ImportError:
    print("[WARN] twitch_chat.py not found - running without Twitch integration")
    TWITCH_AVAILABLE = False

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_ALERT_COOLDOWN_MS = 60000


def resolve_alert_cooldown_ms():
    """Load optional ALERT_COOLDOWN_MS from config.py with safe fallback."""
    try:
        from config import ALERT_COOLDOWN_MS  # Optional setting
    except ImportError:
        return DEFAULT_ALERT_COOLDOWN_MS

    try:
        cooldown_ms = int(ALERT_COOLDOWN_MS)
    except (TypeError, ValueError):
        print(
            f"[WARN] Invalid ALERT_COOLDOWN_MS value ({ALERT_COOLDOWN_MS!r}); "
            f"using default {DEFAULT_ALERT_COOLDOWN_MS}"
        )
        return DEFAULT_ALERT_COOLDOWN_MS

    if cooldown_ms <= 0:
        print(
            f"[WARN] ALERT_COOLDOWN_MS must be > 0 ({cooldown_ms}); "
            f"using default {DEFAULT_ALERT_COOLDOWN_MS}"
        )
        return DEFAULT_ALERT_COOLDOWN_MS

    return cooldown_ms

# Configuration
SAMPLE_RATE = 44100
CHUNK_SIZE = 4096  # Larger chunks for stability
DEFAULT_PRODUCTION_WINDOW_MS = 1000
DEFAULT_PRODUCTION_STEP_MS = 50
BUFFER_DURATION = float(DEFAULT_PRODUCTION_WINDOW_MS) / 1000.0
BUFFER_SIZE = int(SAMPLE_RATE * BUFFER_DURATION)
DETECTION_LOOP_INTERVAL_SEC = float(DEFAULT_PRODUCTION_STEP_MS) / 1000.0


def production_window_ms() -> int:
    """Canonical live detection window used by runtime analysis."""
    return max(100, int(round(float(BUFFER_DURATION) * 1000.0)))


def production_step_ms() -> int:
    """Canonical live detection step used by runtime analysis."""
    return max(10, int(round(float(DETECTION_LOOP_INTERVAL_SEC) * 1000.0)))


def configure_production_timing(window_ms: int | float, step_ms: int | float) -> None:
    """Apply runtime production timing in one place for live detector behavior."""
    global BUFFER_DURATION, BUFFER_SIZE, DETECTION_LOOP_INTERVAL_SEC

    normalized_window_ms = max(100, int(round(float(window_ms or DEFAULT_PRODUCTION_WINDOW_MS))))
    normalized_step_ms = max(10, int(round(float(step_ms or DEFAULT_PRODUCTION_STEP_MS))))
    BUFFER_DURATION = normalized_window_ms / 1000.0
    DETECTION_LOOP_INTERVAL_SEC = normalized_step_ms / 1000.0
    BUFFER_SIZE = int(SAMPLE_RATE * BUFFER_DURATION)

# Detection approaches - focused on streaming glitches
APPROACHES = {
    'silence_gaps': True,          # Dropouts/gaps from streaming
    'amplitude_jumps': False,       # Sudden level changes
    'envelope_discontinuity': True, # Audio cuts/breaks
    'amplitude_modulation': True,   # Fast flutter/"helicopter" texture
    'temporal_consistency': False,  # Disabled - too sensitive for normal audio
    'energy_variance': False,      # Disabled - normal music has high variance
    'zero_crossings': False,       # Disabled - not reliable for glitch detection
    'spectral_rolloff': False,     # Disabled - varies too much in normal audio
    'spectral_centroid': False,    # Disabled - music naturally varies
}

# Alert configuration
ALERT_CONFIG = {
    'detections_for_alert': 4,      # Number of detections needed to trigger alert
    'alert_cooldown_ms': resolve_alert_cooldown_ms(),  # Minimum time between alerts (milliseconds)
    'detection_window_seconds': 180, # Time window to count detections in
    'confidence_threshold': 66,     # Minimum confidence for counting detection
    'stream_start_warmup_ignore_seconds': 1.5, # Ignore startup/reopen transients for this long
    'baseline_clean_lock_seconds': 10.0, # Clean-audio dwell required before baseline lock
    'baseline_min_rms_samples': 80, # Minimum qualifying RMS samples before baseline lock
    'baseline_rms_cv_max': 0.85,    # Maximum RMS coefficient-of-variation at lock
    'clean_audio_reset_seconds': 180, # Seconds of clean audio to reset episode
    'event_dedup_seconds': 0.6,     # Suppress duplicate hits from one burst
    'fast_alert_burst_detections': 2,    # Fast path for obvious glitches
    'fast_alert_window_seconds': 20,     # Time window for fast path
    'fast_alert_min_confidence': 68,     # Confidence required for fast path
    'log_possible_glitches': True,       # Show occasional low-confidence hints
    'possible_log_min_confidence': 0.70, # Only log stronger low-confidence hits
    'possible_log_interval_seconds': 10.0,# Throttle repeated "possible" logs
    'enable_subtle_modulation_promotion': False,  # Experimental subtle ambient promotion path
    'enable_burst_episode_promotion': True,      # Experimental sparse burst-episode promotion path
    'max_alert_age_seconds': 15.0,       # Drop stale queued alerts
    'max_alert_send_window_seconds': 8.0,# Give up on sending if retries exceed this window
    'twitch_send_failures_for_pause': 3, # Consecutive send failures before pausing
    'twitch_send_pause_seconds': 60.0,   # Circuit-breaker pause window
    'post_standard_alerts': True,              # Standard window path may post to chat
    'post_fast_alerts': True,                  # Fast-burst path may post to chat
    'enable_dropout_rate_alerts': True,        # Alert when brief dropouts come in a burst
    'dropout_burst_window_seconds': 20.0,      # Burst window
    'dropout_burst_min_count': 15,             # Dropouts in the burst window to alert (45/min)
    'enable_dropout_sustained_alerts': True,   # Softer alert when dropouts stay frequent
    'dropout_sustained_window_seconds': 180.0, # Sustained window
    'dropout_sustained_min_count': 45,         # Dropouts in the sustained window (15/min)
}

STREAM_START_WARMUP_IGNORE_SECONDS = 3.0
BASELINE_MIN_RMS_SAMPLES = 80
BASELINE_CLEAN_LOCK_SECONDS = 10.0

# More reasonable thresholds for streaming glitch detection
THRESHOLDS = {
    'silence_ratio': 0.70,         # Tuned baseline: stricter silence gating
    'amplitude_jump': 2.5,         # Much higher - only flag dramatic jumps
    'envelope_discontinuity': 2.0, # Higher threshold
    'modulation_freq_min_hz': 15.0,  # Ignore normal speech cadence (<15Hz)
    'modulation_freq_max_hz': 36.0,  # Focus on rapid glitchy flutter
    'modulation_strength': 6.3,      # Tuned baseline for modulation corroboration
    'modulation_depth': 0.42,        # Required envelope flutter depth
    'modulation_peak_concentration': 0.20,  # Require narrow, strong modulation peak
    'gap_duration_ms': 180,        # Tuned baseline: longer gaps only
    'min_audio_level': 0.005,      # Minimum RMS to even analyze
    'max_normal_gaps': 2,          # Max gaps allowed in normal audio
    'suspicious_gap_count': 7,     # Tuned baseline: higher gap count required
    'silence_guardrail_cap': 0.76,  # Max confidence for uncorroborated silence-only hits
    'silence_extreme_ratio': 0.92,  # Extreme silence ratio escape hatch
    'silence_extreme_gap_ms': 800,  # Extreme max-gap escape hatch
    'silence_extreme_gap_count_offset': 2,  # Extra gaps above suspicious count for escape hatch
    'silence_require_modulation_hit': True,  # Require modulation detector hit for silence corroboration
    'silence_persistence_require_modulation_hit': True,  # Require modulation hit for persistence promotion
    'burst_promotion_require_modulation_hit': True,  # Require modulation hit for burst-cluster promotion
    'long_window_sparse_promotion_require_modulation_hit': True,  # Require modulation hit for long-window sparse promotion
    'burst_promotion_uncorroborated_cap': 0.78,  # Tuned cap for uncorroborated burst promotion
    'long_window_sparse_uncorroborated_cap': 0.78,  # Tuned cap for uncorroborated long-window sparse promotion
    'burst_episode_window_seconds': 8.0,  # Rolling horizon for sparse burst-episode evidence
    'burst_episode_hits_required': 5,  # Distinct burst hits needed in episode horizon
    'burst_episode_min_conf': 0.68,  # Lower bound for near-threshold burst candidates
    'burst_episode_max_conf': 0.75,  # Upper bound (exclusive) for near-threshold burst candidates
    'burst_episode_min_gap_ms': 500,  # Minimum max-gap signal for burst-episode candidate
    'burst_episode_max_density_per_second': 2,  # Reject dense continuous patterns (speech/ambience)
    'burst_episode_promotion_conf': 0.76,  # Promoted confidence when burst-episode evidence passes
    'burst_episode_max_span_seconds': 3.0,  # Require promoted burst episodes to remain time-compact
    'burst_episode_guard_window_seconds': 20.0,  # Guard horizon for burst-episode candidate volume
    'burst_episode_guard_max_candidates': 10,  # Max candidates allowed within guard horizon
    'compact_silence_cluster_min_conf': 0.68,  # Lower bound for compact silence-burst candidates
    'compact_silence_cluster_max_conf': 0.75,  # Upper bound (exclusive) for compact silence-burst candidates
    'compact_silence_cluster_min_silence_ratio': 0.70,  # Minimum silence ratio for compact silence-burst candidates
    'compact_silence_cluster_max_silence_ratio': 0.82,  # Maximum silence ratio for compact silence-burst candidates
    'compact_silence_cluster_min_gap_ms': 500,  # Minimum max-gap size for compact silence-burst candidates
    'compact_silence_cluster_max_gap_count': 1,  # Maximum allowed detected silence gaps in candidate window
    'compact_silence_cluster_min_mod_strength': 3.8,  # Minimum raw modulation strength for compact silence corroboration
    'compact_silence_cluster_min_mod_depth': 0.90,  # Minimum raw modulation depth for compact silence corroboration
    'compact_silence_cluster_min_mod_concentration': 0.10,  # Minimum raw modulation peak concentration for compact silence corroboration
    'compact_silence_cluster_mod_halo_seconds': 1.0,  # Nearby raw modulation feature horizon for compact silence corroboration
    'compact_silence_cluster_recent_mod_window_seconds': 12.0,  # Broader recent modulation-feature horizon
    'compact_silence_cluster_recent_mod_min_hits': 2,  # Minimum recent modulation-feature hits needed
    'compact_silence_cluster_recent_mod_max_hits': 12,  # Max recent modulation-feature hits before pattern is too dense
    'compact_silence_cluster_recent_silence_window_seconds': 20.0,  # Recent silence-burst horizon
    'compact_silence_cluster_recent_silence_max_hits': 20,  # Max recent silence-burst hits before blocking
    'compact_silence_cluster_hits_required': 2,  # Distinct hits required before promotion
    'compact_silence_cluster_max_span_seconds': 2.0,  # Max promoted cluster span
    'compact_silence_cluster_guard_window_seconds': 20.0,  # Guard horizon for candidate volume
    'compact_silence_cluster_guard_max_candidates': 24,  # Max candidates allowed in guard horizon
    'compact_silence_cluster_promotion_conf': 0.76,  # Promoted confidence for compact silence bursts
    'subtle_sparse_min_conf': 0.68,  # Lower bound for short-window subtle sparse candidates
    'subtle_sparse_max_conf': 0.75,  # Upper bound (exclusive) for short-window subtle sparse candidates
    'subtle_sparse_min_silence_ratio': 0.65,  # Minimum local silence ratio for subtle sparse candidates
    'subtle_sparse_max_silence_ratio': 0.82,  # Maximum local silence ratio for subtle sparse candidates
    'subtle_sparse_min_gap_ms': 500,  # Minimum max-gap signal for subtle sparse candidates
    'subtle_sparse_recent_mod_window_seconds': 1.5,  # Nearby modulation corroboration horizon
    'subtle_sparse_hits_required': 2,  # Distinct hits required for subtle sparse promotion
    'subtle_sparse_max_span_seconds': 0.8,  # Require subtle sparse promoted cluster to stay compact
    'subtle_sparse_guard_window_seconds': 45.0,  # Guard horizon for subtle sparse candidate volume
    'subtle_sparse_guard_max_candidates': 4,  # Max subtle sparse candidates allowed in guard horizon
    'subtle_sparse_promotion_conf': 0.76,  # Promoted confidence for subtle sparse pattern
    'modulation_mid_silence_min_strength': 6.0,  # Minimum modulation strength for mid-silence modulation promotion
    'modulation_mid_silence_min_depth': 0.90,  # Minimum modulation depth for mid-silence modulation promotion
    'modulation_mid_silence_min_concentration': 0.20,  # Minimum modulation concentration for mid-silence modulation promotion
    'modulation_mid_silence_min_silence_ratio': 0.22,  # Minimum silence ratio required for mid-silence modulation promotion
    'modulation_mid_silence_max_silence_ratio': 0.55,  # Maximum silence ratio allowed for mid-silence modulation promotion
    'modulation_mid_silence_max_gap_count': 0,  # Maximum silence-gap count for mid-silence modulation promotion
    'modulation_mid_silence_promotion_conf': 0.76,  # Promoted confidence for mid-silence modulation pattern
    'modulation_mid_silence_min_freq_hz': 17.0,  # Ignore band-edge (15-17 Hz) peaks for mid-silence promotion
    'modulation_burst_min_strength': 8.5,  # Minimum modulation strength for repeated modulation-burst promotion
    'modulation_burst_min_depth': 0.90,  # Minimum modulation depth for repeated modulation-burst promotion
    'modulation_burst_min_concentration': 0.20,  # Minimum modulation concentration for repeated modulation-burst promotion
    'modulation_burst_max_silence_ratio': 0.35,  # Max silence ratio for repeated modulation-burst candidates
    'modulation_burst_max_gap_count': 1,  # Max silence-gap count for repeated modulation-burst candidates
    'modulation_burst_window_seconds': 2.8,  # Rolling horizon for modulation-burst accumulation
    'modulation_burst_hits_required': 3,  # Distinct hits required for modulation-burst promotion
    'modulation_burst_spacing_seconds': 0.18,  # Minimum spacing between modulation-burst hits
    'modulation_burst_guard_window_seconds': 20.0,  # Guard horizon for modulation-burst candidate volume
    'modulation_burst_guard_max_candidates': 10,  # Max modulation-burst candidates allowed in guard horizon
    'modulation_burst_promotion_conf': 0.76,  # Promoted confidence for modulation-burst pattern
    'envelope_min_dip_ms': 15.0,  # A lone envelope dip shorter than this is ignored (inaudible blip)
    'silence_gap_min_edge_ratio': 0.18,  # Long-gap promotion needs a cut edge at >= this fraction of baseline
}

def list_audio_devices():
    """List available audio input devices"""
    input_devices = list_input_devices()
    
    print("\nAvailable audio input devices:")
    print("-" * 50)
    print("OBS Monitoring Device is an output/render device.")
    print("This script records from input/capture devices, so virtual cables often look inverted:")
    print("  OBS 'CABLE Input' -> script 'CABLE Output'")
    print()
    for device in input_devices:
        status = " (default)" if device.is_default else ""
        print(f"  {device.selection_index}: {device.name}{status}")
        print(f"     PortAudio Index: {device.portaudio_index}, Host API: {device.hostapi_name}")
        print(f"     Channels: {device.max_input_channels}, Sample Rate: {device.default_samplerate}")
        if device.obs_monitoring_hint:
            print(f"     OBS Monitoring Device likely appears as: {device.obs_monitoring_hint}")

    output_devices = [device for device in list_all_audio_devices(include_output_only=True) if not device.is_monitorable]
    if output_devices:
        print()
        print("Output/render devices shown for routing reference only:")
        for device in output_devices:
            status = " (default)" if device.is_default else ""
            print(f"  - {device.name}{status}")
            print(f"     PortAudio Index: {device.portaudio_index}, Host API: {device.hostapi_name}")
            print(f"     Output Channels: {device.max_output_channels}, Sample Rate: {device.default_samplerate}")
    
    return [(device.portaudio_index, {
        'name': device.name,
        'hostapi': None,
        'max_input_channels': device.max_input_channels,
        'default_samplerate': device.default_samplerate,
    }) for device in input_devices]

def select_audio_device(device_id=None):
    """Select audio device interactively or by ID"""
    input_devices = list_audio_devices()
    
    if not input_devices:
        print("[ERROR] No audio input devices found!")
        return None
    
    if device_id is not None:
        if 0 <= device_id < len(input_devices):
            selected = input_devices[device_id]
            print(f"\nUsing device {device_id}: {selected[1]['name']}")
            return selected[0]  # Return the actual device index
        else:
            print(f"[ERROR] Invalid device ID {device_id}. Must be 0-{len(input_devices)-1}")
            return None
    
    # Interactive selection
    print(f"\nEnter device number (0-{len(input_devices)-1}, default=0): ", end="")
    try:
        choice = input().strip()
        if choice == "":
            choice = 0
        else:
            choice = int(choice)
            
        if 0 <= choice < len(input_devices):
            selected = input_devices[choice]
            print(f"Selected: {selected[1]['name']}")
            return selected[0]  # Return the actual device index
        else:
            print("Invalid choice. Using default device.")
            return input_devices[0][0]
            
    except (ValueError, KeyboardInterrupt):
        print("Invalid input. Using default device.")
        return input_devices[0][0]

class BalancedChoppyDetector:
    def __init__(
        self,
        enable_twitch=True,
        audio_device=None,
        input_channel_index=0,
        twitch_channel=None,
        twitch_bot_username=None,
        twitch_oauth_token=None,
        clip_capture_enabled=False,
        clip_capture_buffer_seconds=35.0,
        event_callback=None,
        alert_templates=None,
        file_logger=None,
        alert_config=None,
        thresholds=None,
        approaches=None,
        clock=None,
    ):
        self._clock = clock or time_module.time
        self.alert_config = dict(ALERT_CONFIG)
        self.alert_config.update(alert_config or {})
        self.thresholds = dict(THRESHOLDS)
        self.thresholds.update(thresholds or {})
        self.approaches = dict(APPROACHES)
        self.approaches.update(approaches or {})
        self.window_ms = max(100, int(round(float(
            self.alert_config.get("production_window_ms", production_window_ms())
        ))))
        self.window_seconds = self.window_ms / 1000.0
        self.analysis_step_seconds = max(10, int(round(float(
            self.alert_config.get("production_step_ms", production_step_ms())
        )))) / 1000.0
        self._reset_window_state()
        self.volume_report_interval_sec = 10
        self._volume_report_started = False
        self._last_volume_report_time = 0.0
        self._last_audio_level_event_time = 0.0
        self.last_audio_level_rms_dbfs = -120.0
        self.last_audio_level_peak_dbfs = -120.0
        self.last_audio_level_timestamp = 0.0
        self.sample_rate = int(SAMPLE_RATE)
        self.stream_channels = 1
        self.device_info = None
        self.audio_buffer = AudioRingBuffer(int(self.sample_rate * self.window_seconds))
        self.clip_capture_enabled = bool(clip_capture_enabled)
        self.clip_capture_buffer_seconds = max(5.0, float(clip_capture_buffer_seconds or 35.0))
        self.clip_audio_buffer = AudioRingBuffer(int(self.sample_rate * self.clip_capture_buffer_seconds))
        self.running = False
        self.lock = threading.Lock()
        self.audio_device = audio_device
        self.input_channel_index = max(0, int(input_channel_index or 0))
        self.twitch_channel = twitch_channel
        self.twitch_bot_username = twitch_bot_username
        self.twitch_oauth_token = twitch_oauth_token
        self.event_callback = event_callback
        self.alert_templates = alert_templates or AlertTemplates()
        self.file_logger = file_logger
        self.baseline_stats = {
            'rms_history': deque(maxlen=300),
            'established_baseline': False,
            'learning_started_at': 0.0,
            'last_blocked_at': 0.0,
            'last_progress_log_at': 0.0,
            'last_quiet_log_at': 0.0,
            'last_unstable_log_at': 0.0,
        }
        
        # Twitch integration
        self.twitch_enabled = enable_twitch and TWITCH_AVAILABLE
        self.twitch_bot = None
        if self.twitch_enabled:
            self.twitch_bot = TwitchBot(
                channel=self.twitch_channel,
                username=self.twitch_bot_username,
                token=self.twitch_oauth_token,
            )
        self._audio_callback_started = False
            
        # Alert tracking - simplified
        self.detection_history = deque(maxlen=200)  # Store recent detections
        self.last_alert_time = 0
        self.total_detections = 0
        self.total_alerts_sent = 0
        self.last_clean_time = self._clock()  # Track when audio was last clean
        self.current_episode_started = False  # Track if we're in a glitch episode
        self.last_detection_event_time = 0.0  # De-dup rapid repeats from same burst
        # Dropout-rate alerts: brief dropouts are counted; only bursts reach chat.
        self.dropout_rate_config = DropoutRateConfig.from_alert_config(self.alert_config)
        self.dropout_tracker = DropoutRateTracker(self.dropout_rate_config)
        self._dropout_finder = None
        self._dropout_pending = []
        self.total_micro_dropouts = 0
        self._last_dropout_rate_alert_time = -1e9
        self.last_detection_signature = ""
        self.last_dedup_log_time = 0.0
        self.last_possible_glitch_log_time = 0.0
        self.last_possible_glitch_log_reason = ""
        self.recent_analysis_windows = 0
        self.recent_low_conf_hits = 0
        self.last_audio_callback_time = 0.0
        self.last_audio_callback_status = ""
        self.audio_callback_errors = 0
        self.last_stale_audio_warning_time = 0.0
        self.audio_stale_active = False
        self.audio_stale_started_at = 0.0
        self.stream_restart_requested = False
        self.stream_restart_requested_at = 0.0
        self.stream_restart_stale_seconds = 0.0
        self.detection_loop_errors = 0
        self.last_detection_error_time = 0.0
        self.last_detection_traceback = ""
        self.detection_thread = None
        self.stream_warmup_ignore_seconds = float(
            self.alert_config.get('stream_start_warmup_ignore_seconds', STREAM_START_WARMUP_IGNORE_SECONDS)
        )
        self.stream_warmup_until = 0.0
        # Set from outside (e.g. the GUI while OBS shows a BRB scene). While
        # set, nothing is scored, so no detections or alerts can accumulate.
        self.detection_paused_reason = ""
        self.alert_queue = Queue(maxsize=32)
        self.alert_sender_thread = None
        self.twitch_connection_thread = None
        self.alert_queue_drops = 0
        self._pending_alert_by_key = {}
        self._twitch_send_fail_streak = 0
        self._twitch_send_paused_until = 0.0

    def _baseline_clean_lock_seconds(self) -> float:
        return max(2.0, float(self.alert_config.get('baseline_clean_lock_seconds', BASELINE_CLEAN_LOCK_SECONDS)))

    def _baseline_min_rms_samples(self) -> int:
        return max(5, int(self.alert_config.get('baseline_min_rms_samples', BASELINE_MIN_RMS_SAMPLES)))

    def _baseline_rms_cv_max(self) -> float:
        return max(0.05, float(self.alert_config.get('baseline_rms_cv_max', 1.0)))

    def emit_event(self, event_type, **payload):
        if self.event_callback:
            try:
                self.event_callback(event_type, **payload)
            except Exception:
                pass

    def log_file_event(self, level, event, message="", **fields):
        if self.file_logger:
            try:
                self.file_logger.log(level, event, message, **fields)
            except Exception:
                pass

    def _timestamp(self):
        return datetime.now().strftime("%H:%M:%S")

    def configure_audio_stream(self):
        """Use the selected device's native defaults when possible."""
        self.sample_rate = int(SAMPLE_RATE)
        self.stream_channels = 1
        self.device_info = None

        if self.audio_device is None:
            self.audio_buffer = AudioRingBuffer(int(self.sample_rate * self.window_seconds))
            self.clip_audio_buffer = AudioRingBuffer(int(self.sample_rate * self.clip_capture_buffer_seconds))
            return

        try:
            device_info = sd.query_devices(self.audio_device)
            self.device_info = device_info

            default_samplerate = device_info.get('default_samplerate')
            if default_samplerate:
                self.sample_rate = int(round(float(default_samplerate)))

            max_input_channels = int(device_info.get('max_input_channels', 0) or 0)
            if max_input_channels <= 0:
                raise ValueError("Selected device reports no input channels")

            self.input_channel_index = min(self.input_channel_index, max_input_channels - 1)
            self.stream_channels = max(1, self.input_channel_index + 1)
            self.audio_buffer = AudioRingBuffer(int(self.sample_rate * self.window_seconds))
            self.clip_audio_buffer = AudioRingBuffer(int(self.sample_rate * self.clip_capture_buffer_seconds))
        except Exception as e:
            print(
                f"[{self._timestamp()}] [WARN] Could not load selected device defaults: {e}. "
                f"Falling back to {SAMPLE_RATE} Hz mono."
            )
            self.sample_rate = int(SAMPLE_RATE)
            self.input_channel_index = 0
            self.stream_channels = 1
            self.audio_buffer = AudioRingBuffer(int(self.sample_rate * self.window_seconds))
            self.clip_audio_buffer = AudioRingBuffer(int(self.sample_rate * self.clip_capture_buffer_seconds))

    def set_clip_capture_enabled(self, enabled: bool) -> None:
        with self.lock:
            self.clip_capture_enabled = bool(enabled)
            if not self.clip_capture_enabled:
                self.clip_audio_buffer.clear()

    def capture_recent_audio_clip(self, seconds: float = 30.0) -> dict[str, object] | None:
        with self.lock:
            if not self.clip_capture_enabled:
                return None
            sample_rate = int(max(1, self.sample_rate))
            requested_seconds = max(1.0, float(seconds or 30.0))
            requested_samples = max(1, int(round(requested_seconds * sample_rate)))
            available_samples = len(self.clip_audio_buffer)
            if available_samples <= 0:
                return None
            capture = self.clip_audio_buffer.snapshot(requested_samples)
            baseline_rms = float(self.get_baseline_rms())
            return {
                "audio": capture,
                "sample_rate": sample_rate,
                "clip_seconds_requested": requested_seconds,
                "clip_seconds_actual": float(len(capture) / sample_rate),
                "baseline": {
                    "rms": baseline_rms,
                    "sample_count": int(len(self.baseline_stats.get('rms_history', []))),
                    "established": bool(self.baseline_stats.get('established_baseline', False)),
                    "learning_started_at": float(self.baseline_stats.get('learning_started_at', 0.0) or 0.0),
                },
                "runtime": {
                    "audio_stale_active": bool(self.audio_stale_active),
                    "stream_restart_requested": bool(self.stream_restart_requested),
                    "last_audio_callback_time": float(self.last_audio_callback_time or 0.0),
                    "device": self.device_info.get('name') if isinstance(self.device_info, dict) else self.audio_device,
                    "channel_index": int(self.input_channel_index),
                },
            }

    def clip_capture_state(self) -> dict[str, object]:
        with self.lock:
            sample_rate = int(max(1, self.sample_rate))
            samples = int(len(self.clip_audio_buffer))
            callback_age = (
                max(0.0, self._clock() - float(self.last_audio_callback_time or 0.0))
                if self.last_audio_callback_time > 0
                else None
            )
            return {
                "enabled": bool(self.clip_capture_enabled),
                "sample_rate": sample_rate,
                "buffer_samples": samples,
                "buffer_seconds": float(samples / sample_rate),
                "callback_started": bool(self._audio_callback_started),
                "callback_age_seconds": callback_age,
                "audio_stale_active": bool(self.audio_stale_active),
            }

    def latest_audio_levels(self) -> dict[str, object]:
        with self.lock:
            return {
                "peak_dbfs": float(self.last_audio_level_peak_dbfs),
                "rms_dbfs": float(self.last_audio_level_rms_dbfs),
                "timestamp": float(self.last_audio_level_timestamp or 0.0),
            }

    def _start_detection_thread(self):
        if self.detection_thread and self.detection_thread.is_alive():
            return

        self.detection_thread = threading.Thread(
            target=self.detection_loop,
            name="detection-loop",
            daemon=True,
        )
        self.detection_thread.start()

    def _start_alert_sender(self):
        if not self.twitch_enabled or not self.twitch_bot:
            return

        if self.alert_sender_thread and self.alert_sender_thread.is_alive():
            return

        self.alert_sender_thread = threading.Thread(
            target=self.alert_sender_loop,
            name="twitch-alert-sender",
            daemon=True,
        )
        self.alert_sender_thread.start()

    def _start_twitch_connection_thread(self):
        if not self.twitch_enabled or not self.twitch_bot:
            return

        if self.twitch_connection_thread and self.twitch_connection_thread.is_alive():
            return

        self.twitch_connection_thread = threading.Thread(
            target=self.connect_to_twitch,
            name="twitch-connection",
            daemon=True,
        )
        self.twitch_connection_thread.start()

    def queue_twitch_alert(self, detection_count, time_span_minutes, is_first_alert, severity=None):
        """Queue alert delivery so network work never blocks detection."""
        if not self.twitch_enabled or not self.twitch_bot:
            return False

        key = "first" if is_first_alert else "ongoing"
        now_ts = self._clock()
        existing = self._pending_alert_by_key.get(key)
        if existing is not None:
            # Coalesce while pending: keep the newest/highest-severity snapshot.
            existing['detection_count'] = max(int(existing.get('detection_count', 0)), int(detection_count))
            existing['time_span_minutes'] = max(float(existing.get('time_span_minutes', 0.0)), float(time_span_minutes))
            existing['queued_at'] = now_ts
            self.emit_event(
                "alert.coalesced",
                key=key,
                detection_count=existing['detection_count'],
                time_span_minutes=existing['time_span_minutes'],
            )
            self.log_file_event(
                "info",
                "alert.coalesced",
                key=key,
                detection_count=existing['detection_count'],
                time_span_minutes=round(existing['time_span_minutes'], 2),
            )
            return True

        try:
            payload = {
                'detection_count': detection_count,
                'time_span_minutes': time_span_minutes,
                'is_first_alert': is_first_alert,
                'queued_at': now_ts,
                'coalesce_key': key,
                'severity': severity,
            }
            self.alert_queue.put_nowait(payload)
            self._pending_alert_by_key[key] = payload
            return True
        except Full:
            self.alert_queue_drops += 1
            print(
                f"[{self._timestamp()}] [WARN] Twitch alert queue full; "
                f"dropping alert #{self.alert_queue_drops}"
            )
            return False

    def alert_sender_loop(self):
        """Deliver queued Twitch alerts in the background."""
        while self.running or not self.alert_queue.empty():
            try:
                payload = self.alert_queue.get(timeout=0.5)
            except Empty:
                continue

            try:
                coalesce_key = payload.get('coalesce_key')
                if coalesce_key:
                    pending = self._pending_alert_by_key.get(coalesce_key)
                    if pending is payload:
                        self._pending_alert_by_key.pop(coalesce_key, None)
                queued_at = float(payload.get('queued_at', self._clock()))
                age_seconds = max(0.0, self._clock() - queued_at)
                max_alert_age_seconds = float(self.alert_config.get('max_alert_age_seconds', 15.0))
                if age_seconds > max_alert_age_seconds:
                    print(
                        f"[{self._timestamp()}] [WARN] Dropping stale Twitch alert "
                        f"(age={age_seconds:.1f}s > {max_alert_age_seconds:.1f}s)"
                    )
                    self.emit_event(
                        "alert.dropped_stale",
                        age_seconds=round(age_seconds, 2),
                        max_age_seconds=max_alert_age_seconds,
                    )
                    self.log_file_event(
                        "warn",
                        "alert.dropped_stale",
                        age_seconds=round(age_seconds, 2),
                        max_age_seconds=max_alert_age_seconds,
                    )
                    continue
                self.send_twitch_alert(
                    payload['detection_count'],
                    payload['time_span_minutes'],
                    payload['is_first_alert'],
                    queued_at=queued_at,
                    severity=payload.get('severity'),
                )
            except Exception as e:
                print(f"[{self._timestamp()}] [ERROR] Alert sender failure: {e}")
                print(traceback.format_exc().rstrip())
            finally:
                self.alert_queue.task_done()
        
    def establish_baseline(self, audio, current_time=None):
        """Learn what normal audio levels look like"""
        if self.baseline_stats['established_baseline']:
            # Freeze baseline after initial lock to avoid long-session drift.
            return
        now = self._clock() if current_time is None else current_time
        clean_lock_seconds = self._baseline_clean_lock_seconds()
        min_samples = self._baseline_min_rms_samples()
        baseline_cv_max = self._baseline_rms_cv_max()
        high_conf_recent_cutoff = now - clean_lock_seconds
        recent_high_conf = any(
            det['timestamp'] > high_conf_recent_cutoff
            and float(det.get('confidence', 0.0) or 0.0) >= float(self.alert_config['confidence_threshold'])
            for det in self.detection_history
        )
        if recent_high_conf:
            if self.baseline_stats['rms_history']:
                self.baseline_stats['rms_history'].clear()
                self.baseline_stats['learning_started_at'] = 0.0
                if (now - float(self.baseline_stats.get('last_blocked_at') or 0.0)) >= 10.0:
                    print(
                        f"[{datetime.now().strftime('%H:%M:%S')}] "
                        "Baseline learning reset due to recent high-confidence detection."
                    )
                    self.emit_event("baseline.learning_reset", reason="recent_high_conf_detection")
                    self.log_file_event("info", "baseline.learning_reset", reason="recent_high_conf_detection")
                    self.baseline_stats['last_blocked_at'] = now
            return
        rms = np.sqrt(np.mean(audio**2))
        if rms > self.thresholds['min_audio_level']:
            self.baseline_stats['rms_history'].append(float(rms))
            if not self.baseline_stats['learning_started_at']:
                self.baseline_stats['learning_started_at'] = now
            if (now - float(self.baseline_stats.get('last_progress_log_at') or 0.0)) >= 5.0:
                print(
                    f"[{self._timestamp()}] Baseline learning: "
                    f"{len(self.baseline_stats['rms_history'])}/{min_samples} samples "
                    f"(clean lock target {clean_lock_seconds:.0f}s)"
                )
                self.baseline_stats['last_progress_log_at'] = now
        else:
            if (now - float(self.baseline_stats.get('last_quiet_log_at') or 0.0)) >= 10.0:
                print(
                    f"[{self._timestamp()}] Baseline waiting for audible input: "
                    f"{self._format_volume(float(rms))} < min_audio_level={self.thresholds['min_audio_level']}"
                )
                self.baseline_stats['last_quiet_log_at'] = now

        # Check if we now have enough samples to lock in a baseline
        learning_elapsed = (
            now - float(self.baseline_stats['learning_started_at'])
            if self.baseline_stats['learning_started_at']
            else 0.0
        )
        history_values = np.asarray(self.baseline_stats['rms_history'], dtype=np.float64)
        hist_mean = float(np.mean(history_values)) if history_values.size > 0 else 0.0
        hist_std = float(np.std(history_values)) if history_values.size > 0 else 0.0
        hist_cv = hist_std / (hist_mean + 1e-12) if hist_mean > 0.0 else 999.0
        stability_ok = hist_cv <= baseline_cv_max

        if (
            not self.baseline_stats['established_baseline']
            and len(self.baseline_stats['rms_history']) >= min_samples
            and learning_elapsed >= clean_lock_seconds
            and stability_ok
        ):
            self.baseline_stats['established_baseline'] = True
            self.baseline_stats['last_progress_log_at'] = now
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] Baseline audio profile established "
                f"({clean_lock_seconds:.0f}s clean window, cv={hist_cv:.3f})."
            )
            self.emit_event(
                "baseline.established",
                sample_count=len(self.baseline_stats['rms_history']),
                clean_window_seconds=clean_lock_seconds,
                rms_cv=round(hist_cv, 4),
            )
            self.log_file_event(
                "info",
                "baseline.established",
                sample_count=len(self.baseline_stats['rms_history']),
                clean_window_seconds=clean_lock_seconds,
                rms_cv=round(hist_cv, 4),
            )
        elif (
            not self.baseline_stats['established_baseline']
            and len(self.baseline_stats['rms_history']) >= min_samples
            and learning_elapsed >= clean_lock_seconds
            and not stability_ok
            and (now - float(self.baseline_stats.get('last_unstable_log_at') or 0.0)) >= 5.0
        ):
            print(
                f"[{self._timestamp()}] Baseline waiting for stability: "
                f"cv={hist_cv:.3f} > max={baseline_cv_max:.3f}"
            )
            self.baseline_stats['last_unstable_log_at'] = now
            
    def get_baseline_rms(self):
        """Get typical RMS level"""
        if len(self.baseline_stats['rms_history']) < 5:
            return 0.1  # Default assumption
        return np.median(list(self.baseline_stats['rms_history']))

    def rebuild_baseline(self, *, reason: str = "manual") -> None:
        """Reset baseline learning so a fresh clean-gated profile can be learned."""
        clean_lock_seconds = self._baseline_clean_lock_seconds()
        with self.lock:
            self.baseline_stats['rms_history'].clear()
            self.baseline_stats['established_baseline'] = False
            self.baseline_stats['learning_started_at'] = 0.0
            self.baseline_stats['last_blocked_at'] = 0.0
            self.baseline_stats['last_progress_log_at'] = 0.0
            self.baseline_stats['last_quiet_log_at'] = 0.0
            self.baseline_stats['last_unstable_log_at'] = 0.0
            self.stream_warmup_until = self._clock() + self.stream_warmup_ignore_seconds
        print(
            f"[{self._timestamp()}] Baseline rebuild requested ({reason}). "
            f"Learning will relock after {clean_lock_seconds:.0f}s clean audio."
        )
        self.emit_event(
            "baseline.rebuild_requested",
            reason=reason,
            clean_window_seconds=clean_lock_seconds,
        )
        self.log_file_event(
            "info",
            "baseline.rebuild_requested",
            reason=reason,
            clean_window_seconds=clean_lock_seconds,
        )
    
    def _format_volume(self, rms: float) -> str:
        """Format RMS as both raw value and dBFS (assuming audio is -1..1 float)."""
        dbfs = 20.0 * math.log10(rms + 1e-12)
        return f"RMS={rms:.6f} ({dbfs:.1f} dBFS)"

    def silence_gaps_detector(self, audio):
        """Detect actual dropouts/gaps in streaming audio (not normal speech pauses)"""
        if len(audio) == 0:
            return False, 0.0, []
            
        rms = np.sqrt(np.mean(audio**2))
        
        # Use adaptive threshold based on recent audio levels
        baseline_rms = self.get_baseline_rms()
        silence_threshold = max(0.002, baseline_rms * 0.03)  # 3% of typical level (stricter)
        
        silent_samples = np.abs(audio) < silence_threshold
        silence_ratio = np.sum(silent_samples) / len(audio)
        
        # Find actual gaps (consecutive silent samples)
        gaps = self.find_silence_gaps(audio, silence_threshold)
        significant_gaps = [gap for gap in gaps if gap['duration_ms'] > self.thresholds['gap_duration_ms']]
        
        # More sophisticated detection logic
        has_many_gaps = len(significant_gaps) >= self.thresholds['suspicious_gap_count']
        has_very_long_gaps = any(gap['duration_ms'] > 200 for gap in significant_gaps)
        extreme_silence = silence_ratio > self.thresholds['silence_ratio']
        
        # Only flag if we have clear signs of streaming problems
        choppy = (has_many_gaps or has_very_long_gaps or extreme_silence) and rms > self.thresholds['min_audio_level']
        
        return choppy, silence_ratio, significant_gaps

    def find_silence_gaps(self, audio, threshold):
        """Find gaps/dropouts in audio with duration info"""
        silent = np.abs(audio) < threshold
        
        # Find runs of silence
        diff = np.diff(np.concatenate(([False], silent, [False])).astype(int))
        gap_starts = np.where(diff == 1)[0]
        gap_ends = np.where(diff == -1)[0]
        
        gaps = []
        for start, end in zip(gap_starts, gap_ends):
            duration_samples = end - start
            duration_ms = (duration_samples / self.sample_rate) * 1000
            gaps.append({
                'start': start,
                'end': end,
                'duration_ms': duration_ms
            })
        
        return gaps

    def amplitude_jumps_detector(self, audio):
        """Detect sudden dramatic amplitude changes (not normal dynamics)"""
        if len(audio) < 2048:
            return False, 0.0, []
            
        # Use larger windows to avoid flagging normal audio dynamics
        window_size = 2048
        step = window_size // 2
        amplitudes = []
        
        for i in range(0, len(audio) - window_size, step):
            window = audio[i:i + window_size]
            amp = np.sqrt(np.mean(window**2))
            amplitudes.append(amp)
        
        if len(amplitudes) < 3:
            return False, 0.0, []
            
        amplitudes = np.array(amplitudes)
        
        # Filter out very quiet sections
        baseline_rms = self.get_baseline_rms()
        valid_amps = amplitudes[amplitudes > baseline_rms * 0.1]
        
        if len(valid_amps) < 2:
            return False, 0.0, []
        
        # Look for dramatic jumps relative to the audio's own levels
        median_amp = np.median(valid_amps)
        if median_amp == 0:
            return False, 0.0, []
            
        # Calculate relative jumps
        amp_ratios = amplitudes / (median_amp + 1e-10)
        
        # Find dramatic jumps up or down
        jumps = []
        for i in range(1, len(amp_ratios)):
            if amplitudes[i-1] > self.thresholds['min_audio_level'] or amplitudes[i] > self.thresholds['min_audio_level']:
                jump_ratio = abs(amp_ratios[i] - amp_ratios[i-1])
                if jump_ratio > self.thresholds['amplitude_jump']:
                    jumps.append({
                        'position': i,
                        'ratio': jump_ratio,
                        'from_amp': amplitudes[i-1],
                        'to_amp': amplitudes[i]
                    })
        
        max_jump = max([j['ratio'] for j in jumps], default=0.0)
        choppy = len(jumps) > 0
        
        return choppy, max_jump, jumps

    def envelope_discontinuity_detector(self, audio):
        """Detect sudden breaks/cuts in audio envelope"""
        if len(audio) < 2048:
            return False, 0.0
            
        # Calculate envelope using moving RMS
        window_size = 256
        windows = np.lib.stride_tricks.sliding_window_view(audio, window_size)[:-1:window_size // 4]
        envelope = np.sqrt(np.mean(windows**2, axis=1))
        
        if len(envelope) < 4:
            return False, 0.0
        
        envelope = np.array(envelope)
        
        # Only analyze if we have meaningful audio levels
        baseline_rms = self.get_baseline_rms()
        if np.max(envelope) < baseline_rms * 0.1:
            return False, 0.0
        
        # Look for sudden drops to near-silence followed by audio resuming
        discontinuities = []
        
        for i in range(1, len(envelope) - 1):
            prev_amp = envelope[i-1]
            curr_amp = envelope[i]
            next_amp = envelope[i+1]
            
            # Check for drop-to-silence-then-resume pattern
            if (prev_amp > baseline_rms * 0.2 and 
                curr_amp < baseline_rms * 0.05 and 
                next_amp > baseline_rms * 0.2):
                
                drop_ratio = prev_amp / (curr_amp + 1e-10)
                if drop_ratio > self.thresholds['envelope_discontinuity']:
                    discontinuities.append(drop_ratio)
        
        max_discontinuity = max(discontinuities, default=0.0)
        choppy = len(discontinuities) > 0

        if choppy:
            # A single sub-15 ms blip (e.g. a looping media file's splice point)
            # is inaudible; real dropout bursts contain a longer dip or several.
            low = envelope < baseline_rms * 0.05
            edges = np.diff(np.concatenate(([0], low.astype(np.int8), [0])))
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0]
            hop = window_size // 4
            interior = [
                ((end - start) * hop + window_size - hop) / self.sample_rate * 1000.0
                for start, end in zip(starts, ends)
                if start > 0 and end < len(envelope)
            ]
            min_dip_ms = float(self.thresholds.get('envelope_min_dip_ms', 15.0))
            if len(interior) < 2 and max(interior, default=0.0) < min_dip_ms:
                choppy = False

        return choppy, max_discontinuity

    def amplitude_modulation_detector(self, audio):
        """Detect rapid envelope flutter often heard as robotic/helicopter artifacts."""
        if len(audio) < 4096:
            return False, 0.0, 0.0, 0.0, 0.0

        baseline_rms = self.get_baseline_rms()
        rms = np.sqrt(np.mean(audio**2))
        if rms < max(self.thresholds['min_audio_level'], baseline_rms * 0.12):
            return False, 0.0, 0.0, 0.0, 0.0

        # Build a smooth amplitude envelope.
        window_size = 512
        hop = 128
        windows = np.lib.stride_tricks.sliding_window_view(audio, window_size)[:-1:hop]
        envelope = np.sqrt(np.mean(windows**2, axis=1))

        if len(envelope) < 16:
            return False, 0.0, 0.0, 0.0, 0.0

        envelope = np.array(envelope, dtype=np.float64)
        env_p10 = float(np.percentile(envelope, 10))
        env_p90 = float(np.percentile(envelope, 90))
        modulation_depth = (env_p90 - env_p10) / (env_p90 + 1e-10)

        centered = envelope - np.mean(envelope)
        if np.max(np.abs(centered)) < 1e-8:
            return False, 0.0, 0.0, modulation_depth, 0.0

        env_sr = self.sample_rate / hop
        spectrum = np.abs(np.fft.rfft(centered))
        freqs = np.fft.rfftfreq(len(centered), d=1.0 / env_sr)

        band_mask = (
            (freqs >= self.thresholds['modulation_freq_min_hz']) &
            (freqs <= self.thresholds['modulation_freq_max_hz'])
        )
        if not np.any(band_mask):
            return False, 0.0, 0.0, modulation_depth, 0.0

        band_power = spectrum[band_mask]
        band_freqs = freqs[band_mask]
        peak_idx = int(np.argmax(band_power))
        peak_power = float(band_power[peak_idx])
        peak_freq_hz = float(band_freqs[peak_idx])
        floor_power = float(np.median(band_power) + 1e-10)
        modulation_strength = peak_power / floor_power
        band_total_power = float(np.sum(band_power) + 1e-10)
        peak_concentration = peak_power / band_total_power

        choppy = (
            modulation_strength >= self.thresholds['modulation_strength'] and
            modulation_depth >= self.thresholds['modulation_depth'] and
            peak_concentration >= self.thresholds['modulation_peak_concentration']
        )
        return choppy, modulation_strength, peak_freq_hz, modulation_depth, peak_concentration

    def analyze_audio(self, audio, current_time=None):
        """Run enabled detection methods with focus on streaming glitches"""
        results = {}
        
        # Skip analysis if audio is too quiet
        rms = np.sqrt(np.mean(audio**2))
        if rms < self.thresholds['min_audio_level']:
            return {}
        
        # Update baseline stats
        self.establish_baseline(audio, current_time=current_time)
        
        # Run enabled methods
        if self.approaches['silence_gaps']:
            choppy, score, gaps = self.silence_gaps_detector(audio)
            # In longer windows, bursty glitches can be diluted. Also test
            # half-windows and keep the strongest silence-gap signal.
            if len(audio) >= int(self.sample_rate * 1.5):
                half = len(audio) // 2
                for chunk in (audio[:half], audio[half:]):
                    if len(chunk) < max(256, int(self.sample_rate * 0.5)):
                        continue
                    sub_choppy, sub_score, sub_gaps = self.silence_gaps_detector(chunk)
                    current_max_gap = max((g["duration_ms"] for g in gaps), default=0.0)
                    sub_max_gap = max((g["duration_ms"] for g in sub_gaps), default=0.0)
                    if (
                        (sub_choppy and not choppy)
                        or (sub_score > score + 0.03)
                        or (sub_max_gap > current_max_gap + 40.0)
                        or (len(sub_gaps) > len(gaps) and sub_score >= score)
                    ):
                        choppy, score, gaps = sub_choppy, sub_score, sub_gaps
            results['silence_gaps'] = {
                'choppy': choppy, 
                'score': score, 
                'gaps': gaps,
                'description': f"Silence ratio: {score:.1%}, {len(gaps)} gaps detected"
            }
            
        if self.approaches['amplitude_jumps']:
            choppy, score, jumps = self.amplitude_jumps_detector(audio)
            results['amplitude_jumps'] = {
                'choppy': choppy, 
                'score': score, 
                'jumps': jumps,
                'description': f"Max jump: {score:.1f}x, {len(jumps)} jumps detected"
            }
            
        if self.approaches['envelope_discontinuity']:
            choppy, score = self.envelope_discontinuity_detector(audio)
            results['envelope_discontinuity'] = {
                'choppy': choppy, 
                'score': score,
                'description': f"Discontinuity score: {score:.1f}"
            }

        if self.approaches['amplitude_modulation']:
            choppy, score, peak_freq_hz, depth, peak_concentration = self.amplitude_modulation_detector(audio)
            results['amplitude_modulation'] = {
                'choppy': choppy,
                'score': score,
                'peak_freq_hz': peak_freq_hz,
                'depth': depth,
                'peak_concentration': peak_concentration,
                'description': (
                    f"Envelope modulation: {score:.1f}x at {peak_freq_hz:.1f}Hz, "
                    f"depth={depth:.2f}, conc={peak_concentration:.2f}"
                )
            }
        
        return results

    def assess_glitch_confidence(self, results):
        """Assess confidence that this is a real streaming glitch"""
        if not results:
            return 0.0, "No analysis data"
        
        confidence = 0.0
        reasons = []
        
        # Check each detection type
        for method, result in results.items():
            if result['choppy']:
                if method == 'silence_gaps':
                    # More strict evaluation for silence gaps
                    gap_count = len(result.get('gaps', []))
                    silence_ratio = result['score']
                    window_ms = int(getattr(self, "_analysis_window_ms", self.window_ms) or self.window_ms)
                    max_gap_ms = max(
                        (float(gap.get('duration_ms', 0.0)) for gap in result.get('gaps', [])),
                        default=0.0,
                    )
                    mod = results.get('amplitude_modulation', {}) if isinstance(results, dict) else {}
                    mod_is_choppy = bool(mod.get('choppy', False))
                    mod_strength = float(mod.get('score', 0.0) or 0.0)
                    mod_depth = float(mod.get('depth', 0.0) or 0.0)
                    mod_peak_concentration = float(mod.get('peak_concentration', 0.0) or 0.0)
                    require_mod_hit = bool(self.thresholds.get('silence_require_modulation_hit', True))
                    mod_corroborated_strong = (
                        (mod_is_choppy or not require_mod_hit) and
                        mod_strength >= 5.0 and
                        mod_depth >= 0.55 and
                        mod_peak_concentration >= 0.20
                    )
                    mod_corroborated_medium = (
                        (mod_is_choppy or not require_mod_hit) and
                        mod_strength >= 4.6 and
                        mod_depth >= 0.50 and
                        mod_peak_concentration >= 0.095
                    )
                    
                    if silence_ratio > 0.8:  # Extreme silence
                        if gap_count >= self.thresholds['suspicious_gap_count'] or mod_corroborated_strong:
                            if (
                                window_ms >= 1600
                                and not mod_corroborated_strong
                                and max_gap_ms < 500.0
                            ):
                                confidence += 0.72
                                reasons.append(
                                    f"High silence in long window ({silence_ratio:.1%}) without strong corroboration"
                                )
                            else:
                                confidence += 0.9
                                reasons.append(f"Extreme silence ({silence_ratio:.1%})")
                        else:
                            confidence += 0.70
                            reasons.append(f"High silence without corroboration ({silence_ratio:.1%})")
                    elif max_gap_ms >= 500.0:
                        if gap_count >= self.thresholds['suspicious_gap_count'] or mod_corroborated_strong:
                            confidence += 0.85
                            reasons.append(f"Severe long audio gap ({max_gap_ms:.0f}ms)")
                        elif mod_corroborated_medium and silence_ratio <= 0.80:
                            confidence += 0.76
                            reasons.append(
                                f"Long audio gap ({max_gap_ms:.0f}ms) corroborated by modulation texture"
                            )
                        else:
                            confidence += 0.70
                            reasons.append(f"Isolated long audio gap ({max_gap_ms:.0f}ms)")
                    elif gap_count >= self.thresholds['suspicious_gap_count']:
                        if (
                            window_ms >= 1600
                            and max_gap_ms < 350.0
                            and not mod_corroborated_strong
                        ):
                            confidence += 0.70
                            reasons.append(f"{gap_count} significant gaps in long window")
                        elif max_gap_ms >= 250.0 or mod_corroborated_strong:
                            confidence += 0.8
                            reasons.append(f"{gap_count} significant gaps detected")
                        else:
                            confidence += 0.72
                            reasons.append(f"{gap_count} short-to-medium gaps detected")
                    elif max_gap_ms >= 250.0:
                        confidence += 0.62
                        reasons.append(f"Very long audio gap ({max_gap_ms:.0f}ms)")
                    elif max_gap_ms > 200.0:
                        confidence += 0.55
                        reasons.append("Long audio gap detected")
                    elif silence_ratio >= (self.thresholds['silence_ratio'] + 0.03):
                        if mod_corroborated_strong:
                            confidence += 0.75
                            reasons.append(
                                f"Sustained high silence ({silence_ratio:.1%}) with modulation stress"
                            )
                        elif mod_corroborated_medium and silence_ratio <= 0.75:
                            confidence += 0.75
                            reasons.append(
                                f"Sustained high silence ({silence_ratio:.1%}) with mild modulation corroboration"
                            )
                        else:
                            confidence += 0.58
                            reasons.append(f"Sustained high silence ({silence_ratio:.1%})")
                    elif gap_count > 0 and silence_ratio > 0.4:
                        confidence += 0.5
                        reasons.append(f"{gap_count} gaps with high silence")
                    else:
                        confidence += 0.3
                        reasons.append("Possible audio gaps")
                        
                elif method == 'amplitude_jumps':
                    # Medium confidence - could be normal dynamics
                    jump_count = len(result.get('jumps', []))
                    if result['score'] > 5.0:  # Very dramatic jump
                        confidence += 0.6
                        reasons.append(f"Dramatic amplitude jump ({result['score']:.1f}x)")
                    elif jump_count > 2:
                        confidence += 0.4
                        reasons.append(f"Multiple amplitude jumps")
                    else:
                        confidence += 0.2
                        reasons.append("Amplitude instability")
                        
                elif method == 'envelope_discontinuity':
                    # Envelope breaks are an important glitch signal in your samples.
                    # Keep them meaningful, while still below the old aggressive levels.
                    if result['score'] > 12.0:
                        confidence += 0.78
                        reasons.append("Strong audio envelope break detected")
                    elif result['score'] > 3.0:
                        confidence += 0.68
                        reasons.append("Audio envelope break detected")
                    else:
                        confidence += 0.58
                        reasons.append("Envelope discontinuity")
                elif method == 'amplitude_modulation':
                    # Very conservative: supporting evidence only.
                    if (
                        result['score'] > 11.0 and
                        result.get('depth', 0.0) > 0.50 and
                        result.get('peak_concentration', 0.0) > 0.24
                    ):
                        confidence += 0.2
                        reasons.append(
                            f"Rapid modulation texture ({result.get('peak_freq_hz', 0.0):.1f}Hz)"
                        )
                    elif (
                        result['score'] > 9.5 and
                        result.get('depth', 0.0) > 0.45 and
                        result.get('peak_concentration', 0.0) > 0.22
                    ):
                        confidence += 0.1
                        reasons.append("Possible modulation texture")
        
        # Boost confidence if multiple methods agree
        strong_detections = sum(
            1
            for name in ('silence_gaps', 'envelope_discontinuity')
            if results.get(name, {}).get('choppy', False)
        )
        if strong_detections >= 2:
            confidence = min(confidence * 1.3, 1.0)
            reasons.append("Multiple primary detection methods agree")

        strong_method_hit = any(
            results.get(name, {}).get('choppy', False)
            for name in ('silence_gaps', 'envelope_discontinuity')
        )
        if results.get('amplitude_modulation', {}).get('choppy', False) and strong_method_hit:
            confidence = min(confidence + 0.10, 1.0)
            reasons.append("Modulation pattern corroborates primary detector")

        # Guardrail: prevent silence-only scoring from reaching high-confidence
        # without corroboration, except for truly extreme patterns.
        silence_result = results.get('silence_gaps', {}) if isinstance(results, dict) else {}
        if isinstance(silence_result, dict) and silence_result.get('choppy', False):
            window_ms = int(getattr(self, "_analysis_window_ms", self.window_ms) or self.window_ms)
            envelope_hit = bool(results.get('envelope_discontinuity', {}).get('choppy', False))
            gap_count = len(silence_result.get('gaps', []))
            silence_ratio = float(silence_result.get('score', 0.0) or 0.0)
            max_gap_ms = max(
                (float(gap.get('duration_ms', 0.0) or 0.0) for gap in silence_result.get('gaps', [])),
                default=0.0,
            )
            mod = results.get('amplitude_modulation', {}) if isinstance(results, dict) else {}
            mod_strength = float(mod.get('score', 0.0) or 0.0)
            mod_depth = float(mod.get('depth', 0.0) or 0.0)
            mod_peak_concentration = float(mod.get('peak_concentration', 0.0) or 0.0)
            mod_is_choppy = bool(mod.get('choppy', False))
            require_mod_hit = bool(self.thresholds.get('silence_require_modulation_hit', True))
            mod_medium = (
                (mod_is_choppy or not require_mod_hit) and
                mod_strength >= 4.6 and
                mod_depth >= 0.50 and
                mod_peak_concentration >= 0.095
            )
            severe_uncorroborated = (
                silence_ratio >= float(self.thresholds.get('silence_extreme_ratio', 0.92))
                and max_gap_ms >= float(self.thresholds.get('silence_extreme_gap_ms', 800.0))
                and gap_count >= max(
                    int(self.thresholds['suspicious_gap_count']) + int(self.thresholds.get('silence_extreme_gap_count_offset', 2)),
                    6,
                )
            )
            if not envelope_hit and not mod_medium and not severe_uncorroborated:
                guardrail_cap = float(self.thresholds.get('silence_guardrail_cap', 0.72))
                if confidence > guardrail_cap:
                    confidence = guardrail_cap
                    if window_ms >= 1600:
                        reasons.append("Long-window silence-only guardrail applied")
                    else:
                        reasons.append("Silence-only guardrail applied")

        return min(confidence, 1.0), "; ".join(reasons)
        
    def connect_to_twitch(self):
        """Initialize Twitch connection"""
        if not self.twitch_enabled or not self.twitch_bot:
            return False
            
        try:
            self.emit_event(
                "twitch.connecting",
                channel=getattr(self.twitch_bot, "channel", ""),
                username=getattr(self.twitch_bot, "username", ""),
            )
            self.log_file_event(
                "info",
                "twitch.connecting",
                channel=getattr(self.twitch_bot, "channel", ""),
                username=getattr(self.twitch_bot, "username", ""),
            )
            if self.twitch_bot.connect(deadline_monotonic=time_module.monotonic() + 20.0):
                print("Connected to Twitch chat")
                self.emit_event("twitch.connected")
                self.log_file_event("info", "twitch.connected")
                return True
            else:
                print("[ERROR] Failed to connect to Twitch chat")
                error = getattr(self.twitch_bot, "last_error", "") or "Unknown Twitch connection failure"
                response = getattr(self.twitch_bot, "last_response", "")
                self.emit_event("twitch.connection_failed", error=error, response=response)
                self.log_file_event("error", "twitch.connection_failed", error=error, response=response)
                return False
        except Exception as e:
            print(f"[ERROR] Twitch connection error: {e}")
            self.emit_event("twitch.connection_error", error=str(e))
            self.log_file_event("error", "twitch.connection_error", error=str(e))
            return False

    def send_twitch_alert(self, detection_count, time_span_minutes, is_first_alert, queued_at=None, severity=None):
        """Send alert to Twitch chat"""
        if not self.twitch_enabled or not self.twitch_bot:
            return False

        try:
            now_ts = self._clock()
            if now_ts < self._twitch_send_paused_until:
                remaining = self._twitch_send_paused_until - now_ts
                self.emit_event("twitch.send_paused", seconds_remaining=round(remaining, 2))
                self.log_file_event(
                    "warn",
                    "twitch.send_paused",
                    seconds_remaining=round(remaining, 2),
                )
                return False

            device_name = (
                self.device_info.get('name')
                if isinstance(self.device_info, dict)
                else str(self.audio_device)
            )
            message = self.alert_templates.render(
                detection_count=detection_count,
                time_span_minutes=time_span_minutes,
                is_first_alert=is_first_alert,
                confidence_threshold=self.alert_config['confidence_threshold'],
                device_name=device_name,
                severity=severity,
            )

            if queued_at is not None:
                age_seconds = max(0.0, self._clock() - float(queued_at))
                max_alert_age_seconds = float(self.alert_config.get('max_alert_age_seconds', 15.0))
                if age_seconds > max_alert_age_seconds:
                    print(
                        f"[{self._timestamp()}] [WARN] Skipping stale Twitch alert before send "
                        f"(age={age_seconds:.1f}s > {max_alert_age_seconds:.1f}s)"
                    )
                    self.emit_event(
                        "alert.dropped_stale",
                        age_seconds=round(age_seconds, 2),
                        max_age_seconds=max_alert_age_seconds,
                    )
                    self.log_file_event(
                        "warn",
                        "alert.dropped_stale",
                        age_seconds=round(age_seconds, 2),
                        max_age_seconds=max_alert_age_seconds,
                    )
                    return False

            # Send to chat with a hard cutoff so stale alerts do not linger in retries.
            max_alert_send_window_seconds = float(self.alert_config.get('max_alert_send_window_seconds', 8.0))
            success = self.twitch_bot.send_message(
                message,
                max_total_seconds=max_alert_send_window_seconds,
            )
            if success:
                self._twitch_send_fail_streak = 0
                if self._twitch_send_paused_until > 0:
                    self._twitch_send_paused_until = 0.0
                    self.emit_event("twitch.send_resumed")
                    self.log_file_event("info", "twitch.send_resumed")
                self.total_alerts_sent += 1
                print(f"Twitch alert sent: {message}")
                self.emit_event("alert.sent", message=message)
                self.log_file_event("info", "alert.sent", message=message)
            else:
                self._twitch_send_fail_streak += 1
                print("[ERROR] Failed to send Twitch alert")
                self.emit_event("alert.failed", message=message)
                self.log_file_event("error", "alert.failed", message=message)
                fail_limit = int(self.alert_config.get('twitch_send_failures_for_pause', 3))
                pause_seconds = float(self.alert_config.get('twitch_send_pause_seconds', 60.0))
                if self._twitch_send_fail_streak >= fail_limit:
                    self._twitch_send_paused_until = self._clock() + pause_seconds
                    self.emit_event(
                        "twitch.send_circuit_open",
                        fail_streak=self._twitch_send_fail_streak,
                        pause_seconds=pause_seconds,
                    )
                    self.log_file_event(
                        "warn",
                        "twitch.send_circuit_open",
                        fail_streak=self._twitch_send_fail_streak,
                        pause_seconds=pause_seconds,
                    )
                    self._twitch_send_fail_streak = 0

            return success

        except Exception as e:
            self._twitch_send_fail_streak += 1
            print(f"[ERROR] Error sending Twitch alert: {e}")
            self.emit_event("alert.error", error=str(e))
            self.log_file_event("error", "alert.error", error=str(e))
            return False

    def should_send_alert(self, current_time=None):
        """Check if we should send a Twitch alert based on recent detections"""
        current_time = self._clock() if current_time is None else current_time

        # Check cooldown
        time_since_last_alert = current_time - self.last_alert_time
        cooldown_seconds = self.alert_config['alert_cooldown_ms'] / 1000.0
        if time_since_last_alert < cooldown_seconds:
            cooldown_remaining = cooldown_seconds - time_since_last_alert
            return False, 0, 0, cooldown_remaining, "cooldown", 0

        # Count recent high-confidence detections
        cutoff_time = current_time - self.alert_config['detection_window_seconds']
        recent_detections = [
            det for det in self.detection_history
            if det['timestamp'] > cutoff_time and det['confidence'] >= self.alert_config['confidence_threshold']
        ]

        detection_count = len(recent_detections)
        time_span_minutes = self.alert_config['detection_window_seconds'] / 60

        post_standard = bool(self.alert_config.get('post_standard_alerts', True))
        post_fast = bool(self.alert_config.get('post_fast_alerts', True))
        if post_standard and detection_count >= self.alert_config['detections_for_alert']:
            return True, detection_count, time_span_minutes, 0, "standard_window", 0

        # Fast-burst path: trigger quickly when several strong primary detections
        # happen in a short period.
        burst_cutoff_time = current_time - self.alert_config['fast_alert_window_seconds']
        burst_detections = [
            det for det in self.detection_history
            if (
                det['timestamp'] > burst_cutoff_time and
                det['confidence'] >= self.alert_config['fast_alert_min_confidence'] and
                det.get('primary_hit', False)
            )
        ]
        burst_count = len(burst_detections)
        burst_time_span_minutes = self.alert_config['fast_alert_window_seconds'] / 60
        if post_fast and burst_count >= self.alert_config['fast_alert_burst_detections']:
            return True, burst_count, burst_time_span_minutes, 0, "fast_burst", burst_count

        return False, detection_count, time_span_minutes, 0, "threshold_pending", burst_count

    def record_detection(self, confidence, reasons, primary_hit, current_time=None):
        """Record a detection for alert tracking"""
        self.detection_history.append({
            'timestamp': self._clock() if current_time is None else current_time,
            'confidence': confidence,
            'reasons': reasons,
            'primary_hit': primary_hit,
        })
        self.total_detections += 1

    def check_episode_reset(self, current_time):
        """Check if we should reset the current episode - use same logic as detection counter"""
        if not self.current_episode_started:
            return
            
        # Use the EXACT same logic as the detection counter
        cutoff_time = current_time - self.alert_config['clean_audio_reset_seconds']
        recent_detections = [
            det for det in self.detection_history
            if det['timestamp'] > cutoff_time and det['confidence'] >= self.alert_config['confidence_threshold']
        ]
        
        # If no recent high-confidence detections, reset episode
        if len(recent_detections) == 0:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] No high-confidence detections in last {self.alert_config['clean_audio_reset_seconds']}s - episode reset")
            self.current_episode_started = False

    def audio_callback(self, indata, frames, time, status):
        """Callback for audio input"""
        try:
            if status:
                self.last_audio_callback_status = str(status)
                print(f"[{self._timestamp()}] Audio callback status: {status}")

            with self.lock:
                if indata.ndim > 1:
                    channel_idx = min(self.input_channel_index, indata.shape[1] - 1)
                    audio_data = indata[:, channel_idx]
                else:
                    audio_data = indata
                self.audio_buffer.extend(audio_data)
                if self.dropout_rate_config.any_enabled:
                    self._dropout_pending.append(np.array(audio_data, dtype=np.float32, copy=True))
                if self.clip_capture_enabled:
                    self.clip_audio_buffer.extend(np.asarray(audio_data, dtype=np.float32))

            current_time = self._clock()
            self.last_audio_callback_time = current_time
            if self.audio_stale_active:
                stale_seconds = max(0.0, current_time - self.audio_stale_started_at)
                self.audio_stale_active = False
                self.audio_stale_started_at = 0.0
                self.last_stale_audio_warning_time = current_time
                self.stream_restart_requested = False
                self.stream_restart_requested_at = 0.0
                self.stream_restart_stale_seconds = 0.0
                print(f"[{self._timestamp()}] Audio callback recovered after {stale_seconds:.1f}s")
                self.emit_event("audio.recovered", seconds=stale_seconds)
                self.log_file_event("info", "audio.recovered", seconds=f"{stale_seconds:.1f}", device=self.audio_device)
            if not self._audio_callback_started:
                self._audio_callback_started = True
                self.emit_event("audio.callback_started")
                self.log_file_event("info", "audio.callback_started", device=self.audio_device)
            if current_time - self._last_audio_level_event_time >= 0.05:
                rms_level = float(np.sqrt(np.mean(audio_data**2)))
                peak_level = float(np.max(np.abs(audio_data))) if len(audio_data) > 0 else 0.0
                rms_dbfs = 20.0 * math.log10(rms_level + 1e-12)
                peak_dbfs = 20.0 * math.log10(peak_level + 1e-12)
                self.last_audio_level_rms_dbfs = float(rms_dbfs)
                self.last_audio_level_peak_dbfs = float(peak_dbfs)
                self.last_audio_level_timestamp = float(current_time)
                self.emit_event(
                    "audio.level",
                    rms=rms_level,
                    peak=peak_level,
                    rms_dbfs=rms_dbfs,
                    peak_dbfs=peak_dbfs,
                    dbfs=rms_dbfs,
                )
                self._last_audio_level_event_time = current_time
        except Exception as e:
            self.audio_callback_errors += 1
            print(f"[{self._timestamp()}] [ERROR] Audio callback failure #{self.audio_callback_errors}: {e}")
            print(traceback.format_exc().rstrip())
            self.emit_event("audio.callback_error", error=str(e), count=self.audio_callback_errors)
            self.log_file_event("error", "audio.callback_error", error=str(e), count=self.audio_callback_errors)

    def _reset_window_state(self):
        """Reset the live/replay temporal evidence when a processing loop starts."""
        self._last_window_detection_time = 0.0
        self._silence_persistence_hits = deque(maxlen=32)
        self._burst_cluster_hits = deque(maxlen=64)
        self._long_window_sparse_burst_hits = deque(maxlen=64)
        self._burst_episode_hits = deque(maxlen=128)
        self._burst_episode_candidate_hits = deque(maxlen=256)
        self._compact_silence_cluster_hits = deque(maxlen=64)
        self._compact_silence_cluster_candidate_hits = deque(maxlen=128)
        self._compact_silence_recent_silence_hits = deque(maxlen=256)
        self._compact_silence_modulation_feature_hits = deque(maxlen=128)
        self._subtle_sparse_hits = deque(maxlen=32)
        self._subtle_sparse_candidate_hits = deque(maxlen=128)
        self._modulation_burst_hits = deque(maxlen=64)
        self._modulation_burst_candidate_hits = deque(maxlen=128)
        self._recent_modulation_hits = deque(maxlen=64)
        self._subtle_modulation_hits = deque(maxlen=96)

    def set_detection_paused(self, reason=""):
        """Pause or resume scoring. Returns True when the state changed."""
        reason = str(reason or "").strip()
        with self.lock:
            was_paused = bool(self.detection_paused_reason)
            self.detection_paused_reason = reason
            if was_paused and not reason:
                # Skip the scene-switch transient and start promotion state fresh.
                self.stream_warmup_until = self._clock() + self.stream_warmup_ignore_seconds
                self._reset_window_state()
        return was_paused != bool(reason)

    def _long_gap_has_hard_edge(self, audio, min_gap_ms):
        """True when a long gap starts or ends with a cut, not a fade.

        Streaming dropouts cut audio from normal level to silence within a few
        ms. Natural pauses and media loops fade below the silence threshold, so
        the 10 ms just outside the gap is already far below the baseline.
        """
        ratio = float(self.thresholds.get('silence_gap_min_edge_ratio', 0.18))
        if ratio <= 0:
            return True
        baseline_rms = self.get_baseline_rms()
        threshold = max(0.002, baseline_rms * 0.03)
        edge = max(1, int(self.sample_rate * 0.010))
        min_samples = int(self.sample_rate * float(min_gap_ms) / 1000.0)
        silent = np.abs(audio) < threshold
        diff = np.diff(np.concatenate(([0], silent.astype(np.int8), [0])))
        for start, end in zip(np.where(diff == 1)[0], np.where(diff == -1)[0]):
            if end - start < min_samples:
                continue
            for lo, hi in ((start - edge, start), (end, end + edge)):
                if lo < 0 or hi > len(audio):
                    continue
                if np.sqrt(np.mean(audio[lo:hi] ** 2)) >= baseline_rms * ratio:
                    return True
        return False

    def process_audio_window(self, audio, current_time):
        """Run the shared stateful decision path on one window and timestamp.

        The caller owns scheduling. Repeated windows and the existing 500 ms
        cooldown are preserved; this method performs no network delivery.
        """
        decision = {
            "results": {}, "confidence": 0.0, "reasons": "", "methods": [],
            "primary_hit": False, "accepted": False, "duplicate": False,
            "skipped_reason": None,
        }
        if current_time - self._last_window_detection_time < 0.5:
            decision["skipped_reason"] = "cooldown"
            return decision
        if current_time < self.stream_warmup_until:
            decision["skipped_reason"] = "warmup"
            return decision
        # Analyze audio
        results = self.analyze_audio(audio, current_time=current_time)

        # Assess confidence
        self._analysis_window_ms = int(round((len(audio) / float(self.sample_rate or 1)) * 1000.0))
        confidence, reasons = self.assess_glitch_confidence(results)
        silence_result = results.get('silence_gaps', {}) if isinstance(results, dict) else {}
        silence_choppy = bool(silence_result.get('choppy', False))
        silence_ratio = float(silence_result.get('score', 0.0) or 0.0)
        silence_gaps = silence_result.get('gaps', []) if isinstance(silence_result, dict) else []
        silence_gap_count = len(silence_gaps)
        silence_max_gap_ms = max(
            (float(gap.get('duration_ms', 0.0) or 0.0) for gap in silence_gaps),
            default=0.0,
        )
        mod_result = results.get('amplitude_modulation', {}) if isinstance(results, dict) else {}
        mod_strength = float(mod_result.get('score', 0.0) or 0.0)
        mod_depth = float(mod_result.get('depth', 0.0) or 0.0)
        mod_peak_concentration = float(mod_result.get('peak_concentration', 0.0) or 0.0)
        mod_peak_freq_hz = float(mod_result.get('peak_freq_hz', 0.0) or 0.0)
        mod_hit_required_for_persistence = bool(
            self.thresholds.get('silence_persistence_require_modulation_hit', True)
        )
        envelope_hit = bool(results.get('envelope_discontinuity', {}).get('choppy', False))
        modulation_hit = bool(results.get('amplitude_modulation', {}).get('choppy', False))
        persistence_promoted = False
        burst_episode_promoted = False
        subtle_sparse_promoted = False
        modulation_mid_silence_promoted = False
        modulation_burst_promoted = False
        subtle_modulation_promoted = False
        severe_silence_ratio = max(float(self.thresholds['silence_ratio']) + 0.08, 0.68)
        severe_gap_pattern = (
            silence_ratio >= severe_silence_ratio
            and silence_max_gap_ms >= 250.0
            and silence_gap_count >= 2
        )
        extreme_gap_pattern = silence_ratio >= 0.85 and silence_max_gap_ms >= 500.0
        modulation_gap_pattern = (
            silence_max_gap_ms >= 500.0
            and float(results.get('amplitude_modulation', {}).get('score', 0.0) or 0.0) >= 4.8
            and float(results.get('amplitude_modulation', {}).get('depth', 0.0) or 0.0) >= 0.50
            and float(results.get('amplitude_modulation', {}).get('peak_concentration', 0.0) or 0.0) >= 0.16
        )
        if modulation_hit:
            self._recent_modulation_hits.append(current_time)
        recent_mod_window_seconds = max(
            0.1, float(self.thresholds.get('subtle_sparse_recent_mod_window_seconds', 1.5))
        )
        while self._recent_modulation_hits and (
            current_time - self._recent_modulation_hits[0]
        ) > recent_mod_window_seconds:
            self._recent_modulation_hits.popleft()
        persistence_block_long_window = (
            int(getattr(self, "_analysis_window_ms", self.window_ms) or self.window_ms) >= 1600
            and not modulation_hit
            and (
                silence_ratio >= 0.88 and silence_gap_count >= 2
                or confidence >= 0.70
            )
        )
        mod_corroborated_for_persistence = (
            (modulation_hit or not mod_hit_required_for_persistence)
            and
            mod_strength >= 4.8
            and mod_depth >= 0.50
            and mod_peak_concentration >= 0.12
        )
        persistence_candidate = (
            silence_choppy
            and not envelope_hit
            and 0.55 <= confidence < 0.75
            and not persistence_block_long_window
            and mod_corroborated_for_persistence
            and (severe_gap_pattern or extreme_gap_pattern or modulation_gap_pattern)
        )
        while self._silence_persistence_hits and (current_time - self._silence_persistence_hits[0]) > 2.5:
            self._silence_persistence_hits.popleft()
        if persistence_candidate:
            if not self._silence_persistence_hits or (current_time - self._silence_persistence_hits[-1]) >= 0.45:
                self._silence_persistence_hits.append(current_time)
        if len(self._silence_persistence_hits) >= 3:
            if modulation_hit:
                confidence = max(confidence, 0.80)
                reasons = f"{reasons}; Persistent severe silence-gap pattern corroborated by modulation"
            else:
                confidence = max(confidence, 0.78)
                reasons = f"{reasons}; Persistent severe silence-gap pattern"
            persistence_promoted = True

        # Cluster lift: repeated near-threshold burst windows (common in real glitch bursts).
        burst_candidate = (
            silence_choppy
            and not envelope_hit
            and 0.64 <= confidence < 0.75
            and 0.52 <= silence_ratio <= 0.85
            and silence_gap_count <= 2
            and mod_strength >= 4.3
            and mod_depth >= 0.45
        )
        burst_require_mod_hit = bool(self.thresholds.get('burst_promotion_require_modulation_hit', True))
        burst_is_corroborated = modulation_hit or not burst_require_mod_hit
        while self._burst_cluster_hits and (current_time - self._burst_cluster_hits[0]) > 2.2:
            self._burst_cluster_hits.popleft()
        if burst_candidate and burst_is_corroborated:
            if not self._burst_cluster_hits or (current_time - self._burst_cluster_hits[-1]) >= 0.12:
                self._burst_cluster_hits.append(current_time)
        if len(self._burst_cluster_hits) >= 3:
            if burst_is_corroborated:
                confidence = max(confidence, 0.77)
                reasons = f"{reasons}; Repeated near-threshold burst cluster"
            else:
                confidence = min(
                    max(confidence, 0.74),
                    float(self.thresholds.get('burst_promotion_uncorroborated_cap', 0.74)),
                )
                reasons = f"{reasons}; Uncorroborated burst cluster capped"

        # 2000ms micro-lift for sparse-gap burst clusters.
        # Target: recover long-window bursty glitches (Sample 7 style) without
        # reintroducing long-window speech false positives.
        long_window_sparse_candidate = (
            int(getattr(self, "_analysis_window_ms", self.window_ms) or self.window_ms) >= 1600
            and silence_choppy
            and not envelope_hit
            and 0.66 <= confidence < 0.75
            and 0.52 <= silence_ratio <= 0.85
            and silence_max_gap_ms >= 600.0
            and mod_strength >= 4.0
            and mod_depth >= 0.45
            and mod_peak_concentration >= 0.05
        )
        long_window_sparse_require_mod_hit = bool(
            self.thresholds.get('long_window_sparse_promotion_require_modulation_hit', True)
        )
        long_window_sparse_corroborated = modulation_hit or not long_window_sparse_require_mod_hit
        while self._long_window_sparse_burst_hits and (current_time - self._long_window_sparse_burst_hits[0]) > 2.8:
            self._long_window_sparse_burst_hits.popleft()
        if long_window_sparse_candidate and long_window_sparse_corroborated:
            if (
                not self._long_window_sparse_burst_hits
                or (current_time - self._long_window_sparse_burst_hits[-1]) >= 0.15
            ):
                self._long_window_sparse_burst_hits.append(current_time)
        if len(self._long_window_sparse_burst_hits) >= 2:
            if long_window_sparse_corroborated:
                confidence = max(confidence, 0.76)
                reasons = f"{reasons}; Long-window sparse-gap burst cluster"
            else:
                confidence = min(
                    max(confidence, 0.74),
                    float(self.thresholds.get('long_window_sparse_uncorroborated_cap', 0.74)),
                )
                reasons = f"{reasons}; Uncorroborated long-window sparse cluster capped"

        current_window_ms = int(
            getattr(self, "_analysis_window_ms", self.window_ms) or self.window_ms
        )
        compact_silence_cluster_min_conf = float(
            self.thresholds.get('compact_silence_cluster_min_conf', 0.68)
        )
        compact_silence_cluster_max_conf = float(
            self.thresholds.get('compact_silence_cluster_max_conf', 0.75)
        )
        compact_silence_cluster_min_silence_ratio = float(
            self.thresholds.get('compact_silence_cluster_min_silence_ratio', 0.70)
        )
        compact_silence_cluster_max_silence_ratio = float(
            self.thresholds.get('compact_silence_cluster_max_silence_ratio', 0.82)
        )
        compact_silence_cluster_min_gap_ms = float(
            self.thresholds.get('compact_silence_cluster_min_gap_ms', 500.0)
        )
        compact_silence_cluster_max_gap_count = max(
            0, int(self.thresholds.get('compact_silence_cluster_max_gap_count', 1))
        )
        compact_silence_cluster_min_mod_strength = float(
            self.thresholds.get('compact_silence_cluster_min_mod_strength', 3.8)
        )
        compact_silence_cluster_min_mod_depth = float(
            self.thresholds.get('compact_silence_cluster_min_mod_depth', 0.90)
        )
        compact_silence_cluster_min_mod_concentration = float(
            self.thresholds.get('compact_silence_cluster_min_mod_concentration', 0.10)
        )
        compact_silence_cluster_mod_halo_seconds = max(
            0.1, float(self.thresholds.get('compact_silence_cluster_mod_halo_seconds', 1.0))
        )
        compact_silence_cluster_recent_mod_window_seconds = max(
            compact_silence_cluster_mod_halo_seconds,
            float(self.thresholds.get('compact_silence_cluster_recent_mod_window_seconds', 12.0))
        )
        compact_silence_cluster_recent_mod_min_hits = max(
            1, int(self.thresholds.get('compact_silence_cluster_recent_mod_min_hits', 2))
        )
        compact_silence_cluster_recent_mod_max_hits = max(
            compact_silence_cluster_recent_mod_min_hits,
            int(self.thresholds.get('compact_silence_cluster_recent_mod_max_hits', 12))
        )
        compact_silence_cluster_recent_silence_window_seconds = max(
            0.5, float(self.thresholds.get('compact_silence_cluster_recent_silence_window_seconds', 20.0))
        )
        compact_silence_cluster_recent_silence_max_hits = max(
            1, int(self.thresholds.get('compact_silence_cluster_recent_silence_max_hits', 20))
        )
        compact_silence_cluster_hits_required = max(
            2, int(self.thresholds.get('compact_silence_cluster_hits_required', 2))
        )
        compact_silence_cluster_max_span_seconds = max(
            0.1, float(self.thresholds.get('compact_silence_cluster_max_span_seconds', 2.0))
        )
        compact_silence_cluster_guard_window_seconds = max(
            5.0, float(self.thresholds.get('compact_silence_cluster_guard_window_seconds', 20.0))
        )
        compact_silence_cluster_guard_max_candidates = max(
            2, int(self.thresholds.get('compact_silence_cluster_guard_max_candidates', 24))
        )
        compact_silence_cluster_promotion_conf = float(
            self.thresholds.get('compact_silence_cluster_promotion_conf', 0.76)
        )
        compact_modulation_window_hit = (
            mod_strength >= compact_silence_cluster_min_mod_strength
            and mod_depth >= compact_silence_cluster_min_mod_depth
            and mod_peak_concentration >= compact_silence_cluster_min_mod_concentration
        )
        if compact_modulation_window_hit:
            self._compact_silence_modulation_feature_hits.append(current_time)
        while self._compact_silence_modulation_feature_hits and (
            current_time - self._compact_silence_modulation_feature_hits[0]
        ) > compact_silence_cluster_guard_window_seconds:
            self._compact_silence_modulation_feature_hits.popleft()
        compact_recent_modulation_count = sum(
            1
            for mod_time in self._compact_silence_modulation_feature_hits
            if (current_time - mod_time) <= compact_silence_cluster_recent_mod_window_seconds
        )
        compact_modulation_corroborated = any(
            abs(current_time - mod_time) <= compact_silence_cluster_mod_halo_seconds
            for mod_time in self._compact_silence_modulation_feature_hits
        )
        compact_silence_cluster_base_candidate = (
            current_window_ms < 1600
            and silence_choppy
            and self._long_gap_has_hard_edge(audio, compact_silence_cluster_min_gap_ms)
            and not envelope_hit
            and compact_silence_cluster_min_conf <= confidence < compact_silence_cluster_max_conf
            and compact_silence_cluster_min_silence_ratio <= silence_ratio <= compact_silence_cluster_max_silence_ratio
            and silence_max_gap_ms >= compact_silence_cluster_min_gap_ms
            and silence_gap_count <= compact_silence_cluster_max_gap_count
        )
        while self._compact_silence_recent_silence_hits and (
            current_time - self._compact_silence_recent_silence_hits[0]
        ) > compact_silence_cluster_recent_silence_window_seconds:
            self._compact_silence_recent_silence_hits.popleft()
        if compact_silence_cluster_base_candidate:
            if (
                not self._compact_silence_recent_silence_hits
                or (current_time - self._compact_silence_recent_silence_hits[-1]) >= 0.15
            ):
                self._compact_silence_recent_silence_hits.append(current_time)
        compact_recent_silence_count = len(self._compact_silence_recent_silence_hits)
        compact_recent_modulation_ok = (
            compact_silence_cluster_recent_mod_min_hits
            <= compact_recent_modulation_count
            <= compact_silence_cluster_recent_mod_max_hits
        )
        compact_recent_silence_ok = (
            compact_recent_silence_count <= compact_silence_cluster_recent_silence_max_hits
        )
        compact_silence_cluster_candidate = (
            compact_silence_cluster_base_candidate
            and compact_recent_silence_ok
            and (compact_modulation_corroborated or compact_recent_modulation_ok)
        )
        while self._compact_silence_cluster_hits and (
            current_time - self._compact_silence_cluster_hits[0]
        ) > compact_silence_cluster_guard_window_seconds:
            self._compact_silence_cluster_hits.popleft()
        while self._compact_silence_cluster_candidate_hits and (
            current_time - self._compact_silence_cluster_candidate_hits[0]
        ) > compact_silence_cluster_guard_window_seconds:
            self._compact_silence_cluster_candidate_hits.popleft()
        if compact_silence_cluster_candidate:
            if (
                not self._compact_silence_cluster_candidate_hits
                or (current_time - self._compact_silence_cluster_candidate_hits[-1]) >= 0.15
            ):
                self._compact_silence_cluster_candidate_hits.append(current_time)
            if (
                not self._compact_silence_cluster_hits
                or (current_time - self._compact_silence_cluster_hits[-1]) >= 0.15
            ):
                self._compact_silence_cluster_hits.append(current_time)
        if len(self._compact_silence_cluster_candidate_hits) > compact_silence_cluster_guard_max_candidates:
            self._compact_silence_cluster_hits.clear()
        compact_silence_cluster_hit_count = len(self._compact_silence_cluster_hits)
        compact_silence_cluster_span_seconds = (
            (self._compact_silence_cluster_hits[-1] - self._compact_silence_cluster_hits[0])
            if compact_silence_cluster_hit_count >= 2
            else 0.0
        )
        compact_silence_cluster_promoted = False
        if (
            compact_silence_cluster_candidate
            and compact_recent_modulation_ok
            and compact_recent_silence_ok
            and len(self._compact_silence_cluster_candidate_hits) <= compact_silence_cluster_guard_max_candidates
            and compact_silence_cluster_hit_count >= compact_silence_cluster_hits_required
            and compact_silence_cluster_span_seconds <= compact_silence_cluster_max_span_seconds
        ):
            confidence = max(confidence, compact_silence_cluster_promotion_conf)
            reasons = f"{reasons}; Compact repeated silence-gap burst"
            compact_silence_cluster_promoted = True

        modulation_mid_silence_min_strength = float(
            self.thresholds.get('modulation_mid_silence_min_strength', 6.0)
        )
        modulation_mid_silence_min_depth = float(
            self.thresholds.get('modulation_mid_silence_min_depth', 0.90)
        )
        modulation_mid_silence_min_concentration = float(
            self.thresholds.get('modulation_mid_silence_min_concentration', 0.20)
        )
        modulation_mid_silence_min_silence_ratio = float(
            self.thresholds.get('modulation_mid_silence_min_silence_ratio', 0.22)
        )
        modulation_mid_silence_max_silence_ratio = float(
            self.thresholds.get('modulation_mid_silence_max_silence_ratio', 0.55)
        )
        modulation_mid_silence_max_gap_count = max(
            0, int(self.thresholds.get('modulation_mid_silence_max_gap_count', 0))
        )
        modulation_mid_silence_promotion_conf = float(
            self.thresholds.get('modulation_mid_silence_promotion_conf', 0.76)
        )
        # A peak in the lowest in-band bins is mostly slower, natural rhythm leaking in
        # (game ambience, music, breathing), not dropout flutter.
        modulation_mid_silence_min_freq_hz = float(
            self.thresholds.get('modulation_mid_silence_min_freq_hz', 0.0)
        )
        modulation_mid_silence_candidate = (
            current_window_ms < 1600
            and not silence_choppy
            and not envelope_hit
            and modulation_hit
            and modulation_mid_silence_min_silence_ratio <= silence_ratio <= modulation_mid_silence_max_silence_ratio
            and silence_gap_count <= modulation_mid_silence_max_gap_count
            and mod_strength >= modulation_mid_silence_min_strength
            and mod_depth >= modulation_mid_silence_min_depth
            and mod_peak_concentration >= modulation_mid_silence_min_concentration
            and mod_peak_freq_hz >= modulation_mid_silence_min_freq_hz
        )
        if modulation_mid_silence_candidate:
            confidence = max(confidence, modulation_mid_silence_promotion_conf)
            reasons = f"{reasons}; Mid-silence modulation burst"
            modulation_mid_silence_promoted = True

        modulation_burst_min_strength = float(
            self.thresholds.get('modulation_burst_min_strength', 8.5)
        )
        modulation_burst_min_depth = float(
            self.thresholds.get('modulation_burst_min_depth', 0.90)
        )
        modulation_burst_min_concentration = float(
            self.thresholds.get('modulation_burst_min_concentration', 0.20)
        )
        modulation_burst_max_silence_ratio = float(
            self.thresholds.get('modulation_burst_max_silence_ratio', 0.35)
        )
        modulation_burst_max_gap_count = max(
            0, int(self.thresholds.get('modulation_burst_max_gap_count', 1))
        )
        modulation_burst_window_seconds = max(
            0.2, float(self.thresholds.get('modulation_burst_window_seconds', 2.8))
        )
        modulation_burst_hits_required = max(
            2, int(self.thresholds.get('modulation_burst_hits_required', 3))
        )
        modulation_burst_spacing_seconds = max(
            0.05, float(self.thresholds.get('modulation_burst_spacing_seconds', 0.18))
        )
        modulation_burst_guard_window_seconds = max(
            modulation_burst_window_seconds,
            float(self.thresholds.get('modulation_burst_guard_window_seconds', 20.0))
        )
        modulation_burst_guard_max_candidates = max(
            modulation_burst_hits_required,
            int(self.thresholds.get('modulation_burst_guard_max_candidates', 10))
        )
        modulation_burst_promotion_conf = float(
            self.thresholds.get('modulation_burst_promotion_conf', 0.76)
        )
        modulation_burst_candidate = (
            current_window_ms < 1600
            and not silence_choppy
            and not envelope_hit
            and modulation_hit
            and silence_ratio <= modulation_burst_max_silence_ratio
            and silence_gap_count <= modulation_burst_max_gap_count
            and mod_strength >= modulation_burst_min_strength
            and mod_depth >= modulation_burst_min_depth
            and mod_peak_concentration >= modulation_burst_min_concentration
        )
        while self._modulation_burst_hits and (
            current_time - self._modulation_burst_hits[0]
        ) > modulation_burst_window_seconds:
            self._modulation_burst_hits.popleft()
        while self._modulation_burst_candidate_hits and (
            current_time - self._modulation_burst_candidate_hits[0]
        ) > modulation_burst_guard_window_seconds:
            self._modulation_burst_candidate_hits.popleft()
        if modulation_burst_candidate:
            if (
                not self._modulation_burst_candidate_hits
                or (current_time - self._modulation_burst_candidate_hits[-1]) >= modulation_burst_spacing_seconds
            ):
                self._modulation_burst_candidate_hits.append(current_time)
            if (
                not self._modulation_burst_hits
                or (current_time - self._modulation_burst_hits[-1]) >= modulation_burst_spacing_seconds
            ):
                self._modulation_burst_hits.append(current_time)
        if len(self._modulation_burst_candidate_hits) > modulation_burst_guard_max_candidates:
            self._modulation_burst_hits.clear()
        if (
            modulation_burst_candidate
            and len(self._modulation_burst_candidate_hits) <= modulation_burst_guard_max_candidates
            and len(self._modulation_burst_hits) >= modulation_burst_hits_required
        ):
            confidence = max(confidence, modulation_burst_promotion_conf)
            reasons = f"{reasons}; Repeated strong modulation burst"
            modulation_burst_promoted = True

        subtle_sparse_min_conf = float(self.thresholds.get('subtle_sparse_min_conf', 0.68))
        subtle_sparse_max_conf = float(self.thresholds.get('subtle_sparse_max_conf', 0.75))
        subtle_sparse_min_silence_ratio = float(self.thresholds.get('subtle_sparse_min_silence_ratio', 0.65))
        subtle_sparse_max_silence_ratio = float(self.thresholds.get('subtle_sparse_max_silence_ratio', 0.82))
        subtle_sparse_min_gap_ms = float(self.thresholds.get('subtle_sparse_min_gap_ms', 500.0))
        subtle_sparse_hits_required = max(1, int(self.thresholds.get('subtle_sparse_hits_required', 2)))
        subtle_sparse_max_span_seconds = max(
            0.05, float(self.thresholds.get('subtle_sparse_max_span_seconds', 0.8))
        )
        subtle_sparse_guard_window_seconds = max(
            5.0, float(self.thresholds.get('subtle_sparse_guard_window_seconds', 45.0))
        )
        subtle_sparse_guard_max_candidates = max(
            1, int(self.thresholds.get('subtle_sparse_guard_max_candidates', 4))
        )
        subtle_sparse_promotion_conf = float(
            self.thresholds.get('subtle_sparse_promotion_conf', 0.76)
        )
        subtle_sparse_candidate = (
            current_window_ms < 1600
            and silence_choppy
            and not envelope_hit
            and subtle_sparse_min_conf <= confidence < subtle_sparse_max_conf
            and subtle_sparse_min_silence_ratio <= silence_ratio <= subtle_sparse_max_silence_ratio
            and silence_max_gap_ms >= subtle_sparse_min_gap_ms
            and bool(self._recent_modulation_hits)
        )
        while self._subtle_sparse_hits and (
            current_time - self._subtle_sparse_hits[0]
        ) > subtle_sparse_guard_window_seconds:
            self._subtle_sparse_hits.popleft()
        while self._subtle_sparse_candidate_hits and (
            current_time - self._subtle_sparse_candidate_hits[0]
        ) > subtle_sparse_guard_window_seconds:
            self._subtle_sparse_candidate_hits.popleft()
        if subtle_sparse_candidate:
            if (
                not self._subtle_sparse_candidate_hits
                or (current_time - self._subtle_sparse_candidate_hits[-1]) >= 0.18
            ):
                self._subtle_sparse_candidate_hits.append(current_time)
            if not self._subtle_sparse_hits or (current_time - self._subtle_sparse_hits[-1]) >= 0.18:
                self._subtle_sparse_hits.append(current_time)
        if len(self._subtle_sparse_candidate_hits) > subtle_sparse_guard_max_candidates:
            self._subtle_sparse_hits.clear()
        subtle_sparse_hit_count = len(self._subtle_sparse_hits)
        subtle_sparse_span_seconds = (
            (self._subtle_sparse_hits[-1] - self._subtle_sparse_hits[0]) if subtle_sparse_hit_count >= 2 else 0.0
        )
        if (
            subtle_sparse_candidate
            and len(self._subtle_sparse_candidate_hits) <= subtle_sparse_guard_max_candidates
            and subtle_sparse_hit_count >= subtle_sparse_hits_required
            and subtle_sparse_span_seconds <= subtle_sparse_max_span_seconds
        ):
            confidence = max(confidence, subtle_sparse_promotion_conf)
            reasons = f"{reasons}; Subtle sparse low-ambient pattern"
            subtle_sparse_promoted = True

        if bool(self.alert_config.get('enable_burst_episode_promotion', False)):
            episode_min_conf = float(self.thresholds.get('burst_episode_min_conf', 0.68))
            episode_max_conf = float(self.thresholds.get('burst_episode_max_conf', 0.75))
            episode_min_gap_ms = float(self.thresholds.get('burst_episode_min_gap_ms', 500.0))
            episode_window_seconds = max(1.0, float(self.thresholds.get('burst_episode_window_seconds', 8.0)))
            episode_hits_required = max(2, int(self.thresholds.get('burst_episode_hits_required', 5)))
            episode_max_density = max(
                0.05, float(self.thresholds.get('burst_episode_max_density_per_second', 0.55))
            )
            episode_promotion_conf = float(self.thresholds.get('burst_episode_promotion_conf', 0.76))
            episode_max_span_seconds = max(
                0.1, float(self.thresholds.get('burst_episode_max_span_seconds', 3.0))
            )
            episode_guard_window_seconds = max(
                5.0, float(self.thresholds.get('burst_episode_guard_window_seconds', 20.0))
            )
            episode_guard_max_candidates = max(
                4, int(self.thresholds.get('burst_episode_guard_max_candidates', 10))
            )
            episode_candidate = (
                current_window_ms >= 1600
                and
                silence_choppy
                and not envelope_hit
                and episode_min_conf <= confidence < episode_max_conf
                and silence_max_gap_ms >= episode_min_gap_ms
            )
            while self._burst_episode_hits and (current_time - self._burst_episode_hits[0]) > episode_window_seconds:
                self._burst_episode_hits.popleft()
            while self._burst_episode_candidate_hits and (
                current_time - self._burst_episode_candidate_hits[0]
            ) > episode_guard_window_seconds:
                self._burst_episode_candidate_hits.popleft()
            if episode_candidate:
                if (
                    not self._burst_episode_candidate_hits
                    or (current_time - self._burst_episode_candidate_hits[-1]) >= 0.18
                ):
                    self._burst_episode_candidate_hits.append(current_time)
                if not self._burst_episode_hits or (current_time - self._burst_episode_hits[-1]) >= 0.18:
                    self._burst_episode_hits.append(current_time)
            if len(self._burst_episode_candidate_hits) > episode_guard_max_candidates:
                self._burst_episode_hits.clear()
            hit_count = len(self._burst_episode_hits)
            burst_span_seconds = (
                (self._burst_episode_hits[-1] - self._burst_episode_hits[0]) if hit_count >= 2 else 0.0
            )
            density_per_second = hit_count / max(episode_window_seconds, 0.001)
            if (
                episode_candidate
                and len(self._burst_episode_candidate_hits) <= episode_guard_max_candidates
                and hit_count >= episode_hits_required
                and burst_span_seconds <= episode_max_span_seconds
                and density_per_second <= episode_max_density
            ):
                confidence = max(confidence, episode_promotion_conf)
                reasons = f"{reasons}; Sparse burst-episode pattern"
                burst_episode_promoted = True

        if bool(self.alert_config.get('enable_subtle_modulation_promotion', False)):
            # Subtle low-ambient path:
            # Recover gradual/ambient glitch texture where hard gap detectors stay below threshold.
            current_window_ms = int(
                getattr(self, "_analysis_window_ms", self.window_ms) or self.window_ms
            )
            if current_window_ms >= 1600:
                subtle_strength_min = 5.2
                subtle_depth_min = 0.50
                subtle_concentration_min = 0.10
                subtle_hits_required = 2
                subtle_window_seconds = 3.2
                subtle_spacing_seconds = 0.18
            else:
                subtle_strength_min = 5.8
                subtle_depth_min = 0.50
                subtle_concentration_min = 0.16
                subtle_hits_required = 3
                subtle_window_seconds = 3.0
                subtle_spacing_seconds = 0.12

            subtle_candidate = (
                not silence_choppy
                and not envelope_hit
                and 0.08 <= silence_ratio <= 0.55
                and mod_strength >= subtle_strength_min
                and mod_depth >= subtle_depth_min
                and mod_peak_concentration >= subtle_concentration_min
            )
            while self._subtle_modulation_hits and (current_time - self._subtle_modulation_hits[0]) > subtle_window_seconds:
                self._subtle_modulation_hits.popleft()
            if subtle_candidate:
                if (
                    not self._subtle_modulation_hits
                    or (current_time - self._subtle_modulation_hits[-1]) >= subtle_spacing_seconds
                ):
                    self._subtle_modulation_hits.append(current_time)
            if len(self._subtle_modulation_hits) >= subtle_hits_required:
                confidence = max(confidence, 0.76)
                if reasons:
                    reasons = f"{reasons}; Subtle low-ambient modulation cluster"
                else:
                    reasons = "Subtle low-ambient modulation cluster"
                subtle_modulation_promoted = True

        # De-duplicate repeated windows from the same glitch burst.
        active_methods = tuple(sorted(method for method, result in results.items() if result.get('choppy')))
        if persistence_promoted:
            active_methods = tuple(sorted(set(active_methods) | {"silence_gaps_persistent"}))
        if subtle_sparse_promoted:
            active_methods = tuple(sorted(set(active_methods) | {"subtle_sparse_cluster"}))
        if compact_silence_cluster_promoted:
            active_methods = tuple(sorted(set(active_methods) | {"compact_silence_cluster"}))
        if modulation_mid_silence_promoted:
            active_methods = tuple(sorted(set(active_methods) | {"modulation_mid_silence_cluster"}))
        if modulation_burst_promoted:
            active_methods = tuple(sorted(set(active_methods) | {"modulation_burst_cluster"}))
        if burst_episode_promoted:
            active_methods = tuple(sorted(set(active_methods) | {"burst_episode_cluster"}))
        if subtle_modulation_promoted:
            active_methods = tuple(sorted(set(active_methods) | {"subtle_modulation_cluster"}))
        current_signature = "|".join(active_methods)
        decision.update(
            results=results, confidence=confidence, reasons=reasons,
            methods=list(active_methods),
            primary_hit=any(results.get(name, {}).get("choppy", False)
                            for name in ("silence_gaps", "envelope_discontinuity")),
        )
        self.recent_analysis_windows += 1
        if results and 0 < confidence < 0.75:
            self.recent_low_conf_hits += 1

        if not results or confidence < 0.75:
            if (
                results and
                confidence > 0 and
                self.alert_config['log_possible_glitches'] and
                confidence >= self.alert_config['possible_log_min_confidence']
            ):
                reason_key = reasons
                should_log = (
                    reason_key != self.last_possible_glitch_log_reason or
                    (current_time - self.last_possible_glitch_log_time) >= self.alert_config['possible_log_interval_seconds']
                )
                if should_log:
                    print(f"[{self._timestamp()}] Possible glitch (confidence: {confidence:.1%}) - {reasons}")
                    self.last_possible_glitch_log_time = current_time
                    self.last_possible_glitch_log_reason = reason_key
            return decision

        time_since_event = current_time - self.last_detection_event_time
        if (
            time_since_event < self.alert_config['event_dedup_seconds'] and
            current_signature == self.last_detection_signature
        ):
            if current_time - self.last_dedup_log_time >= 5:
                remaining = self.alert_config['event_dedup_seconds'] - time_since_event
                print(f"    Duplicate glitch window suppressed ({remaining:.1f}s dedup remaining)")
                self.last_dedup_log_time = current_time
            self._last_window_detection_time = current_time
            decision["duplicate"] = True
            return decision
        self.last_detection_event_time = current_time
        self.last_detection_signature = current_signature

        # Check for episode reset before recording the new detection
        self.check_episode_reset(current_time)

        primary_hit = any(
            results.get(name, {}).get('choppy', False)
            for name in ('silence_gaps', 'envelope_discontinuity')
        )
        self.record_detection(confidence * 100, reasons, primary_hit, current_time=current_time)

        active_methods = [
            method for method, result in results.items() if result.get('choppy')
        ]
        if persistence_promoted:
            active_methods = sorted(set(active_methods) | {"silence_gaps_persistent"})
        if subtle_sparse_promoted:
            active_methods = sorted(set(active_methods) | {"subtle_sparse_cluster"})
        if compact_silence_cluster_promoted:
            active_methods = sorted(set(active_methods) | {"compact_silence_cluster"})
        if burst_episode_promoted:
            active_methods = sorted(set(active_methods) | {"burst_episode_cluster"})
        if subtle_modulation_promoted:
            active_methods = sorted(set(active_methods) | {"subtle_modulation_cluster"})
        decision["event_methods"] = active_methods
        decision["accepted"] = True
        self._last_window_detection_time = current_time
        return decision

    def _publish_detection(self, decision, current_time):
        results = decision["results"]
        confidence = decision["confidence"]
        reasons = decision["reasons"]
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"\n[{timestamp}] STREAMING GLITCH DETECTED!")
        print(f"  Confidence: {confidence:.1%}")
        print(f"  Reasons: {reasons}")
        device_name = (
            self.device_info.get('name')
            if isinstance(self.device_info, dict)
            else str(self.audio_device)
        )
        active_methods = decision["event_methods"]
        should_alert, detection_count, time_span, cooldown_remaining, alert_path, burst_count = self.should_send_alert(current_time=current_time)
        self.emit_event(
            "glitch.detected",
            confidence=round(confidence * 100, 1),
            reasons=reasons,
            methods=active_methods,
            device=device_name,
            detection_count=detection_count,
            severity=severity_for_detection_count(int(detection_count)).strip("[]").lower(),
        )
        self.log_file_event(
            "warn",
            "glitch.detected",
            confidence=round(confidence * 100, 1),
            reasons=reasons,
            methods=",".join(active_methods),
            device=device_name,
        )

        for method, result in results.items():
            if result['choppy']:
                print(f"    {method}: {result.get('description', result['score'])}")

        if should_alert:
            if alert_path == "standard_window":
                print(
                    f"    Alert path: standard window "
                    f"({detection_count}/{self.alert_config['detections_for_alert']} in "
                    f"{self.alert_config['detection_window_seconds']}s)"
                )
            elif alert_path == "fast_burst":
                print(
                    f"    Alert path: fast burst "
                    f"({burst_count}/{self.alert_config['fast_alert_burst_detections']} in "
                    f"{self.alert_config['fast_alert_window_seconds']}s, "
                    f">= {self.alert_config['fast_alert_min_confidence']}%)"
                )
            is_first_alert = not self.current_episode_started
            # Fired whether or not chat posting is on, so local features
            # (like saving an alert clip) work when nothing is streaming.
            self.emit_event(
                "alert.triggered",
                path=alert_path,
                detection_count=detection_count,
                time_span_minutes=time_span,
                is_first_alert=is_first_alert,
                severity=severity_for_detection_count(int(detection_count)).strip("[]").lower(),
                confidence=round(confidence * 100, 1),
                reasons=reasons,
                methods=active_methods,
            )
            if self.queue_twitch_alert(detection_count, time_span, is_first_alert):
                self.last_alert_time = current_time
                self.current_episode_started = True
                print("    Twitch alert queued")
                self.emit_event(
                    "alert.queued",
                    detection_count=detection_count,
                    time_span_minutes=time_span,
                    is_first_alert=is_first_alert,
                )
                self.log_file_event(
                    "info",
                    "alert.queued",
                    detection_count=detection_count,
                    time_span_minutes=f"{time_span:.1f}",
                    is_first_alert=is_first_alert,
                )
        else:
            if cooldown_remaining > 0:
                cooldown_minutes = cooldown_remaining / 60.0
                print(f"    Alert cooldown active (~{cooldown_minutes:.1f} min remaining)")
            else:
                print(
                    f"    Recent detections: {detection_count}/{self.alert_config['detections_for_alert']} "
                    f"(need {self.alert_config['detections_for_alert']} for alert)"
                )
                print(
                    f"    Fast-burst detections: {burst_count}/{self.alert_config['fast_alert_burst_detections']} "
                    f"(window {self.alert_config['fast_alert_window_seconds']}s)"
                )


    def _reset_dropout_finder(self):
        with self.lock:
            self._dropout_pending = []
        self._dropout_finder = None

    def _process_dropout_rate(self, current_time):
        """Find brief dropouts in new audio; alert chat only on a burst or sustained rate."""
        if not self.dropout_rate_config.any_enabled:
            return
        with self.lock:
            pending = self._dropout_pending
            self._dropout_pending = []
        if not pending:
            return
        if self._dropout_finder is None or self._dropout_finder.sample_rate != int(self.sample_rate):
            self._dropout_finder = StreamingMicroDropoutFinder(int(self.sample_rate))
        new_dropouts = self._dropout_finder.feed(np.concatenate(pending))
        if not new_dropouts:
            return
        for _start_sample, dropout in new_dropouts:
            # The finder reports a dropout a few seconds after it happened; count it
            # now so the rolling windows stay on one clock.
            self.dropout_tracker.add(current_time)
            self.total_micro_dropouts += 1
            self.log_file_event(
                "info",
                "dropout.micro",
                duration_ms=dropout.duration_ms,
                depth_db=dropout.depth_db,
            )
        trigger = self.dropout_tracker.check(current_time)
        if trigger is None:
            return
        cooldown_seconds = self.alert_config['alert_cooldown_ms'] / 1000.0
        if current_time - self.last_alert_time < cooldown_seconds:
            return
        if current_time - self._last_dropout_rate_alert_time < cooldown_seconds:
            # Also throttles the console/event when chat delivery is off.
            return
        self._last_dropout_rate_alert_time = current_time
        per_minute = trigger.count * 60.0 / trigger.window_seconds
        label = "burst" if trigger.path == "dropout_burst" else "sustained"
        print(
            f"\n[{self._timestamp()}] DROPOUT {label.upper()}: {trigger.count} brief dropouts in "
            f"{trigger.window_seconds:.0f}s (~{per_minute:.0f}/min)"
        )
        self.emit_event(
            "dropouts.rate_alert",
            path=trigger.path,
            count=trigger.count,
            window_seconds=trigger.window_seconds,
            per_minute=round(per_minute, 1),
            severity=trigger.severity,
        )
        self.log_file_event(
            "warn",
            "dropouts.rate_alert",
            path=trigger.path,
            count=trigger.count,
            window_seconds=trigger.window_seconds,
            severity=trigger.severity,
        )
        is_first_alert = not self.current_episode_started
        self.emit_event(
            "alert.triggered",
            path=trigger.path,
            detection_count=trigger.count,
            time_span_minutes=trigger.window_seconds / 60.0,
            is_first_alert=is_first_alert,
            severity=trigger.severity,
            per_minute=round(per_minute, 1),
        )
        if self.queue_twitch_alert(
            trigger.count,
            trigger.window_seconds / 60.0,
            is_first_alert,
            severity=trigger.severity,
        ):
            self.last_alert_time = current_time
            self.current_episode_started = True
            print("    Twitch alert queued (dropout rate)")
            self.emit_event(
                "alert.queued",
                detection_count=trigger.count,
                time_span_minutes=trigger.window_seconds / 60.0,
                is_first_alert=is_first_alert,
                path=trigger.path,
            )
            self.log_file_event(
                "info",
                "alert.queued",
                detection_count=trigger.count,
                time_span_minutes=f"{trigger.window_seconds / 60.0:.1f}",
                is_first_alert=is_first_alert,
                path=trigger.path,
            )

    def detection_loop(self):
        """Main detection loop with reasonable timing"""
        self._reset_window_state()
        
        print("Listening for streaming audio glitches...")
        print("Building baseline audio profile...")
        
        while self.running:
            try:
                time.sleep(self.analysis_step_seconds)

                current_time = self._clock()
                if current_time - self._last_window_detection_time < 0.5:
                    continue

                with self.lock:
                    if len(self.audio_buffer) < min(self.sample_rate, self.audio_buffer.maxlen):
                        continue

                    audio = self.audio_buffer.snapshot()

                time_since_callback = (
                    current_time - self.last_audio_callback_time
                    if self.last_audio_callback_time > 0
                    else None
                )

                # --- Volume heartbeat ---
                rms_level = float(np.sqrt(np.mean(audio**2)))

                if not self._volume_report_started:
                    print(
                        f"[{self._timestamp()}] Detection running. "
                        f"{self._format_volume(rms_level)} | min_analyze={self.thresholds['min_audio_level']} "
                        f"| high_conf_total={self.total_detections}"
                    )
                    self._volume_report_started = True
                    self._last_volume_report_time = current_time

                elif (current_time - self._last_volume_report_time) >= self.volume_report_interval_sec:
                    status = "OK" if rms_level >= self.thresholds['min_audio_level'] else "quiet"
                    freshness = (
                        f"live={time_since_callback:.1f}s"
                        if time_since_callback is not None
                        else "live=unknown"
                    )
                    print(
                        f"[{self._timestamp()}] Audio level: "
                        f"{self._format_volume(rms_level)} [{status}] "
                        f"| {freshness} "
                        f"| windows={self.recent_analysis_windows} "
                        f"| low_conf={self.recent_low_conf_hits} "
                        f"| high_conf_total={self.total_detections}"
                    )
                    self._last_volume_report_time = current_time
                    self.recent_analysis_windows = 0
                    self.recent_low_conf_hits = 0

                stale_warn_threshold_sec = 5.0
                stale_restart_threshold_sec = 12.0
                stale_warn_repeat_sec = 10.0
                if (
                    time_since_callback is not None and
                    time_since_callback >= stale_warn_threshold_sec and
                    (current_time - self.last_stale_audio_warning_time) >= stale_warn_repeat_sec
                ):
                    device_label = (
                        self.device_info.get('name')
                        if isinstance(self.device_info, dict)
                        else self.audio_device
                    )
                    if not self.audio_stale_active:
                        self.audio_stale_active = True
                        self.audio_stale_started_at = current_time - time_since_callback
                    print(
                        f"[{self._timestamp()}] [WARN] No fresh audio callback data for "
                        f"{time_since_callback:.1f}s; stream may be stalled. "
                        f"Device={device_label!r}, format={self.sample_rate}Hz/{self.stream_channels}ch"
                    )
                    self.emit_event(
                        "audio.stale",
                        seconds=time_since_callback,
                        device=str(device_label),
                    )
                    self.log_file_event(
                        "warn",
                        "audio.stale",
                        seconds=f"{time_since_callback:.1f}",
                        device=device_label,
                    )
                    self.last_stale_audio_warning_time = current_time
                if (
                    time_since_callback is not None
                    and time_since_callback >= stale_restart_threshold_sec
                    and not self.stream_restart_requested
                ):
                    self.stream_restart_requested = True
                    self.stream_restart_requested_at = current_time
                    self.stream_restart_stale_seconds = float(time_since_callback)
                    print(
                        f"[{self._timestamp()}] [WARN] Audio callback stale for {time_since_callback:.1f}s; "
                        "requesting input stream restart."
                    )
                    self.emit_event(
                        "audio.stream_restarting",
                        reason="stale_callback",
                        seconds=time_since_callback,
                    )
                    self.log_file_event(
                        "warn",
                        "audio.stream_restarting",
                        reason="stale_callback",
                        seconds=f"{time_since_callback:.1f}",
                        device=self.audio_device,
                    )

                if self.stream_restart_requested:
                    # Wait for stream recycle instead of scoring stale/frozen audio.
                    self._reset_dropout_finder()
                    continue
                if current_time < self.stream_warmup_until:
                    # Ignore startup/reopen transients for a short period.
                    self._reset_dropout_finder()
                    continue
                if self.detection_paused_reason:
                    self._reset_dropout_finder()
                    continue

                self._process_dropout_rate(current_time)

                decision = self.process_audio_window(audio, current_time)
                if decision["accepted"]:
                    self._publish_detection(decision, current_time)
            except Exception as e:
                self.detection_loop_errors += 1
                self.last_detection_error_time = self._clock()
                self.last_detection_traceback = traceback.format_exc()
                print(f"[{self._timestamp()}] [ERROR] Detection loop failure #{self.detection_loop_errors}: {e}")
                print(self.last_detection_traceback.rstrip())
                self.emit_event(
                    "detector.error",
                    error=str(e),
                    count=self.detection_loop_errors,
                )
                self.log_file_event(
                    "error",
                    "detector.error",
                    error=str(e),
                    count=self.detection_loop_errors,
                )
                time.sleep(1.0)

    def start_detection(self):
        """Start balanced detection with optional Twitch integration"""
        print("Balanced Choppy Audio Detector with Twitch Integration")
        print("Focused on detecting streaming-related audio glitches")
        self.emit_event("monitoring.starting")
        self.log_file_event("info", "monitoring.starting", device=self.audio_device)
        
        if self.twitch_enabled:
            print("Attempting to connect to Twitch in background...")
            self._start_twitch_connection_thread()
        else:
            print("Running without Twitch integration")
            
        print("Press Ctrl+C to stop")
        print()
        
        print("Active detection methods:")
        for method, active in self.approaches.items():
            print(f"  [{'ON' if active else 'OFF'}] {method}")
        print()
        
        print("Alert Configuration:")
        print(f"  Detections needed for alert: {self.alert_config['detections_for_alert']}")
        print(f"  Detection window: {self.alert_config['detection_window_seconds']}s")
        print(
            f"  Fast-burst alert: {self.alert_config['fast_alert_burst_detections']} detections in "
            f"{self.alert_config['fast_alert_window_seconds']}s at >= {self.alert_config['fast_alert_min_confidence']}%"
        )
        print(f"  Alert cooldown: ~{self.alert_config['alert_cooldown_ms'] / 60000.0:.1f} min")
        print(f"  Confidence threshold: {self.alert_config['confidence_threshold']}%")
        print(f"  De-dup window: {self.alert_config['event_dedup_seconds']}s")
        print(f"  Episode reset after: {self.alert_config['clean_audio_reset_seconds']}s clean audio")
        print(f"  Stream-start warm-up ignore: {self.stream_warmup_ignore_seconds:.1f}s")
        print(f"  Log low-confidence possible glitches: {self.alert_config['log_possible_glitches']}")
        print()

        self.configure_audio_stream()
        if self.device_info is not None:
            hostapi_name = get_hostapi_name(self.device_info.get('hostapi'))
            print("Selected Audio Device:")
            print(f"  Name: {self.device_info.get('name')}")
            print(f"  Host API: {hostapi_name}")
            print(f"  Stream Format: {self.sample_rate} Hz, {self.stream_channels} channel")
            print(
                f"  Device Capabilities: {self.device_info.get('max_input_channels')} input channels, "
                f"default {self.device_info.get('default_samplerate')} Hz"
            )
            print()
        
        self.running = True
        self.last_audio_callback_time = self._clock()

        self._start_detection_thread()
        self._start_alert_sender()

        try:
            while self.running:
                try:
                    with sd.InputStream(
                        device=self.audio_device,
                        samplerate=self.sample_rate,
                        channels=self.stream_channels,
                        blocksize=CHUNK_SIZE,
                        callback=self.audio_callback
                    ):
                        print(f"[{self._timestamp()}] Audio input stream opened")
                        self.stream_warmup_until = self._clock() + self.stream_warmup_ignore_seconds
                        print(
                            f"[{self._timestamp()}] Ignoring detections for "
                            f"{self.stream_warmup_ignore_seconds:.1f}s after stream open."
                        )
                        self.emit_event(
                            "audio.stream_opened",
                            device=self.device_info.get('name') if isinstance(self.device_info, dict) else self.audio_device,
                            sample_rate=self.sample_rate,
                            channels=self.stream_channels,
                            channel_index=self.input_channel_index,
                        )
                        self.log_file_event("info", "audio.stream_opened", device=self.audio_device)
                        while self.running:
                            if self.stream_restart_requested:
                                stale_seconds = float(self.stream_restart_stale_seconds or 0.0)
                                print(
                                    f"[{self._timestamp()}] Restarting audio input stream after "
                                    f"{stale_seconds:.1f}s stale callback data."
                                )
                                self.log_file_event(
                                    "warn",
                                    "audio.stream_restart_requested",
                                    reason="stale_callback",
                                    stale_seconds=f"{stale_seconds:.1f}",
                                    device=self.audio_device,
                                )
                                with self.lock:
                                    self.audio_buffer = AudioRingBuffer(int(self.sample_rate * self.window_seconds))
                                self.stream_restart_requested = False
                                self.stream_restart_requested_at = 0.0
                                self.stream_restart_stale_seconds = 0.0
                                break
                            if self.detection_thread and not self.detection_thread.is_alive():
                                print(f"[{self._timestamp()}] [WARN] Detection loop thread stopped; restarting")
                                self._start_detection_thread()
                            time.sleep(0.5)
                except KeyboardInterrupt:
                    print("\n\nStopping detection...")
                    self.running = False
                except Exception as e:
                    print(f"[{self._timestamp()}] [ERROR] Audio input stream failure: {e}")
                    print(traceback.format_exc().rstrip())
                    self.emit_event("audio.stream_error", error=str(e))
                    self.log_file_event("error", "audio.stream_error", error=str(e), device=self.audio_device)
                    if not self.running:
                        break
                    print(f"[{self._timestamp()}] Restarting audio input stream in 2 seconds...")
                    time.sleep(2.0)
        finally:
            self.running = False
            if self.alert_sender_thread and self.alert_sender_thread.is_alive():
                self.alert_sender_thread.join(timeout=3.0)
            if self.detection_thread and self.detection_thread.is_alive():
                self.detection_thread.join(timeout=3.0)

            print("\nFinal Statistics:")
            print(f"  Total detections: {self.total_detections}")
            print(f"  Alerts sent: {self.total_alerts_sent}")
            print(f"  Detection loop errors: {self.detection_loop_errors}")
            print(f"  Audio callback errors: {self.audio_callback_errors}")

            if self.twitch_bot:
                self.twitch_bot.disconnect()
            self.emit_event("monitoring.stopped")
            self.log_file_event("info", "monitoring.stopped")

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Balanced Choppy Audio Detector with Twitch Integration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python detector.py                           # Interactive mode
  python detector.py --no-twitch              # Disable Twitch alerts
  python detector.py --audio-device 2         # Use audio device #2
  python detector.py --twitch --audio-device 1 # Enable Twitch, use device #1
        """
    )
    
    parser.add_argument(
        '--twitch', 
        action='store_true', 
        help='Enable Twitch chat alerts'
    )
    
    parser.add_argument(
        '--no-twitch', 
        action='store_true', 
        help='Disable Twitch chat alerts'
    )
    
    parser.add_argument(
        '--audio-device', 
        type=int, 
        metavar='N',
        help='Audio device number to use (see --list-devices)'
    )

    parser.add_argument(
        '--audio-channel',
        '--channel',
        dest='audio_channel',
        type=int,
        metavar='N',
        help='Input audio channel index to analyze (default: 0)'
    )
    
    parser.add_argument(
        '--list-devices', 
        action='store_true', 
        help='List available audio devices and exit'
    )

    parser.add_argument(
        '--twitch-channel',
        type=str,
        help='Twitch channel name (without #)'
    )

    parser.add_argument(
        '--twitch-bot-username',
        type=str,
        help='Twitch bot username override'
    )

    parser.add_argument(
        '--twitch-oauth-token',
        type=str,
        help='Twitch OAuth token override'
    )
    
    return parser.parse_args()

def main():
    print("Balanced Choppy Audio Detector with Twitch Integration")
    print("=" * 60)
    print("Designed to detect streaming audio glitches and alert Twitch chat")
    print()
    
    # Parse command line arguments
    args = parse_arguments()
    
    # Handle --list-devices
    if args.list_devices:
        list_audio_devices()
        return
    
    # Validate conflicting arguments
    if args.twitch and args.no_twitch:
        print("[ERROR] Cannot specify both --twitch and --no-twitch")
        return
    
    # Determine Twitch setting
    enable_twitch = None
    if args.twitch:
        enable_twitch = True
    elif args.no_twitch:
        enable_twitch = False
    else:
        # Interactive mode - ask user
        if TWITCH_AVAILABLE:
            twitch_choice = input("Enable Twitch chat alerts? (y/n, default=y): ").strip().lower()
            enable_twitch = twitch_choice != 'n'
        else:
            enable_twitch = False
            print("[WARN] Twitch integration not available (missing twitch_chat.py or config)")
    
    # Determine audio device
    audio_device = None
    if args.audio_device is not None:
        audio_device = select_audio_device(args.audio_device)
        if audio_device is None:
            return  # Error already printed
    else:
        # Interactive mode - ask user
        audio_device = select_audio_device()
        if audio_device is None:
            return
    
    detector = BalancedChoppyDetector(
        enable_twitch=enable_twitch,
        audio_device=audio_device,
        input_channel_index=max(0, int(args.audio_channel or 0)),
        twitch_channel=(str(args.twitch_channel).strip().lstrip("#") if args.twitch_channel else None),
        twitch_bot_username=(str(args.twitch_bot_username).strip() if args.twitch_bot_username else None),
        twitch_oauth_token=(str(args.twitch_oauth_token).strip() if args.twitch_oauth_token else None),
    )
    
    try:
        detector.start_detection()
    except Exception as e:
        print(f"Error: {e}")
    finally:
        print("Detection stopped.")

if __name__ == "__main__":
    main()
