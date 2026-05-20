#!/usr/bin/env python3
"""PySide6 GUI for Choppy Audio Detector."""

from __future__ import annotations

import argparse
from collections import deque
import math
import numbers
from pathlib import Path
import re
import sys
import threading
import time
from datetime import datetime, timedelta

try:
    from PySide6.QtCore import QObject, QSize, QTimer, Signal, Qt
    from PySide6.QtGui import QColor, QPixmap
    from PySide6.QtWidgets import (
        QAbstractItemView,
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDoubleSpinBox,
        QFileDialog,
        QGridLayout,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QListView,
        QMainWindow,
        QMessageBox,
        QPlainTextEdit,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSplashScreen,
        QSpinBox,
        QStyledItemDelegate,
        QStyle,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    raise SystemExit(
        "PySide6 is required for the GUI. Install dependencies with: pip install -r requirements.txt"
    ) from exc

from choppy_detector_gui.alert_templates import severity_for_detection_count
from choppy_detector_gui.advanced_controller import (
    apply_advanced_to_controls as apply_advanced_controls_controller,
    count_non_default_advanced_settings as count_non_default_advanced_settings_controller,
    collect_advanced_from_controls as collect_advanced_from_controls_controller,
    reset_advanced_defaults as reset_advanced_defaults_controller,
)
from choppy_detector_gui.command_service_controller import sync_command_service
from choppy_detector_gui.file_logging import AppFileLogger
from choppy_detector_gui.gui.tabs.advanced_tab import build_advanced_tab as build_advanced_tab_ui
from choppy_detector_gui.gui.tabs.console_tab import build_console_tab as build_console_tab_ui
from choppy_detector_gui.gui.tabs.main_tab import build_main_tab as build_main_tab_ui
from choppy_detector_gui.gui.tabs.playground_tab import build_playground_tab as build_playground_tab_ui
from choppy_detector_gui.gui.tabs.responses_tab import build_responses_tab as build_responses_tab_ui
from choppy_detector_gui.gui.tabs.settings_tab import build_settings_tab as build_settings_tab_ui
from choppy_detector_gui.gui.tabs.support_tab import build_support_tab as build_support_tab_ui
from choppy_detector_gui.gui.tabs.websocket_tab import build_websocket_tab as build_websocket_tab_ui
from choppy_detector_gui.obs_workflow_service import (
    attempt_obs_auto_connect as attempt_obs_auto_connect_service,
    connect_obs as connect_obs_service,
    disconnect_obs as disconnect_obs_service,
    maybe_trigger_obs_auto_refresh as maybe_trigger_obs_auto_refresh_service,
    queue_obs_refresh_request as queue_obs_refresh_request_service,
    refresh_obs_source_now as refresh_obs_source_now_service,
    start_obs_auto_connect as start_obs_auto_connect_service,
    test_obs_connection as test_obs_connection_service,
)
from choppy_detector_gui.obs_event_policy import decide_obs_event
from choppy_detector_gui.obs_websocket_service import ObsWebSocketService
from choppy_detector_gui.responses_controller import (
    apply_templates_to_controls,
    build_preview_text,
    collect_templates_from_controls,
    reset_template_to_default as reset_template_to_default_controller,
)
from choppy_detector_gui.settings_controller import (
    apply_settings_to_controls as apply_settings_controls_controller,
)
from choppy_detector_gui.settings_save_service import save_all_settings as save_all_settings_service
from choppy_detector_gui.tab_dirty_service import handle_tab_changed as handle_tab_changed_service
from choppy_detector_gui.runtime_event_presenter import RuntimeEventPresenter
from choppy_detector_gui.runtime_event_pipeline import RuntimeEventPipeline
from choppy_detector_gui.runtime_event_router import RuntimeEventContext
from choppy_detector_gui.status_badge_presenter import StatusBadgePresenter
from choppy_detector_gui.twitch_status_coordinator import TwitchStatusCoordinator
from choppy_detector_gui.runtime import DetectorRuntime
from choppy_detector_gui.playground_analysis import (
    LoadedWavFile,
    analyze_wav_file,
    load_baseline_sidecar,
    load_marker_sidecar_payload,
    load_wav_file,
    save_baseline_sidecar,
    save_marker_sidecar_payload,
    write_mono_wav_file,
    write_compact_report,
)
from choppy_detector_gui.settings import (
    AppSettings,
    load_settings,
    save_settings,
)
from choppy_detector_gui.twitch_command_service import TwitchCommandService
from choppy_detector_gui.websocket_settings_controller import (
    apply_obs_settings_to_controls as apply_obs_settings_to_controls_controller,
    collect_obs_from_controls as collect_obs_from_controls_controller,
    update_obs_bundle_network_notice as update_obs_bundle_network_notice_controller,
)

try:
    import numpy as np
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except Exception:
    SOUNDDEVICE_AVAILABLE = False

DARK_THEME_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #3f3f3f;
    color: #ececec;
}
QGroupBox {
    border: 1px solid #5a5a5a;
    border-radius: 6px;
    margin-top: 8px;
    padding-top: 8px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #161616;
    color: #ededed;
    border: 1px solid #505050;
    selection-background-color: #2a82da;
}
QPushButton, QToolButton {
    background-color: #666;
    color: #eee;
    border: 1px solid #7a7a7a;
    border-radius: 5px;
    padding: 4px 8px;
}
QPushButton:hover, QToolButton:hover {
    background-color: #757575;
}
QPushButton:disabled, QToolButton:disabled {
    color: #a0a0a0;
    background-color: #535353;
}
QTabWidget::pane {
    border: 1px solid #565656;
}
QTabBar::tab {
    background: #4c4c4c;
    color: #ececec;
    border: 1px solid #5f5f5f;
    border-bottom: none;
    padding: 6px 14px;
    min-width: 72px;
}
QTabBar::tab:selected {
    background: #2a82da;
    color: #ffffff;
}
QTabBar::tab:hover:!selected {
    background: #5b5b5b;
}
QCheckBox {
    spacing: 6px;
}
QScrollBar:vertical {
    background: #2d2d2d;
    width: 12px;
}
QScrollBar::handle:vertical {
    background: #6a6a6a;
    min-height: 20px;
}
QProgressBar {
    background-color: #2a2a2a;
    color: #ececec;
    border: 1px solid #5a5a5a;
    border-radius: 3px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #2a82da;
}
QTableView, QTableWidget {
    background-color: #3f3f3f;
    alternate-background-color: #4a4a4a;
    color: #ececec;
    gridline-color: #5a5a5a;
    selection-background-color: #2a82da;
    selection-color: #ffffff;
}
QHeaderView::section {
    background-color: #4d4d4d;
    color: #ececec;
    border: 1px solid #5a5a5a;
    padding: 3px 6px;
}
QTableCornerButton::section {
    background-color: #4d4d4d;
    border: 1px solid #5a5a5a;
}
"""

OBS_AUTO_CONNECT_RETRY_DELAY_MS = 60_000
OBS_AUTO_CONNECT_MAX_ATTEMPTS = 5


class RuntimeSignals(QObject):
    event = Signal(str, object)
    obs_event = Signal(str, object)
    playground_analysis_done = Signal(object)
    playground_analysis_failed = Signal(str)


class MainWindow(QMainWindow):
    def __init__(self, launch_options: argparse.Namespace | None = None):
        super().__init__()
        self.setWindowTitle("Choppy Audio Detector")
        self.resize(860, 620)
        self.setMinimumSize(740, 540)

        self.settings = load_settings()
        self.auto_start_requested = False
        self.apply_launch_options(launch_options)
        self.file_logger = AppFileLogger(self.settings.log_settings)
        self.signals = RuntimeSignals()
        self.signals.event.connect(self.handle_runtime_event)
        self.signals.obs_event.connect(self.handle_obs_event)
        self.signals.playground_analysis_done.connect(self._on_playground_analysis_done)
        self.signals.playground_analysis_failed.connect(self._on_playground_analysis_failed)
        self.runtime = DetectorRuntime(
            self.settings,
            event_handler=lambda event_type, payload: self.signals.event.emit(event_type, payload),
            file_logger=self.file_logger,
        )
        self.command_service = TwitchCommandService(
            self.settings,
            self.runtime,
            event_handler=lambda event_type, payload: self.signals.event.emit(event_type, payload),
            file_logger=self.file_logger,
        )
        self.runtime_event_presenter = RuntimeEventPresenter(self)
        self.twitch_status = TwitchStatusCoordinator()
        self.runtime_event_pipeline = RuntimeEventPipeline(
            twitch_status=self.twitch_status,
            set_twitch_status_badge=self.set_twitch_status_badge,
            is_alerts_enabled=lambda: bool(self.settings.twitch_enabled),
            is_chat_enabled=lambda: bool(self.settings.chat_commands.chat_commands_enabled),
            context_provider=self._runtime_event_context,
            presenter=self.runtime_event_presenter,
            queue_obs_refresh_request=self.queue_obs_refresh_request,
        )
        self.obs_service = ObsWebSocketService()
        self._loading_devices = False
        self._last_audio_level_seen_at: datetime | None = None
        self._monitoring_started_at: datetime | None = None
        self._audio_watchdog_warned = False
        self._monitoring_ui_active = False
        self._meter_preview_stream = None
        self._meter_preview_lock = threading.Lock()
        self._meter_preview_peak_dbfs = -120.0
        self._meter_preview_rms_dbfs = -120.0
        self._meter_preview_last_update = datetime.min
        self._display_peak_dbfs = -120.0
        self._display_rms_dbfs = -120.0
        self._display_level_last_update_at = time.monotonic()
        self._obs_last_auto_refresh_at = 0.0
        self._obs_scene_watch_last_scene = ""
        self._obs_scene_watch_entered_at = 0.0
        self._obs_scene_watch_pending_rebuild_at = 0.0
        self._obs_scene_watch_pending_from_scene = ""
        self._obs_scene_watch_pending_to_scene = ""
        self._obs_scene_watch_last_rebuild_at = 0.0
        self._obs_auto_connect_attempt = 0
        self._obs_auto_connect_retry_timer = QTimer(self)
        self._obs_auto_connect_retry_timer.setSingleShot(True)
        self._obs_auto_connect_retry_timer.timeout.connect(self.attempt_obs_auto_connect)
        self._recent_event_entries: deque[tuple[datetime, str]] = deque()
        self._console_entries: deque[tuple[datetime, str]] = deque()
        self._log_window_cleanup_timer = QTimer(self)
        self._log_window_cleanup_timer.timeout.connect(self.prune_log_windows)
        self._log_window_cleanup_timer.start(60_000)

        self.auto_restart_timer = QTimer(self)
        self.auto_restart_timer.timeout.connect(self.auto_restart)
        self.audio_watchdog_timer = QTimer(self)
        self.audio_watchdog_timer.timeout.connect(self.check_audio_watchdog)
        self.audio_watchdog_timer.start(1000)
        self.obs_scene_watch_timer = QTimer(self)
        self.obs_scene_watch_timer.timeout.connect(self.check_obs_scene_rebuild_automation)
        self.obs_scene_watch_timer.start(1000)
        self.obs_health_timer = QTimer(self)
        self.obs_health_timer.timeout.connect(self.check_obs_connection_health)
        self.obs_health_timer.start(3000)
        self.meter_preview_timer = QTimer(self)
        self.meter_preview_timer.timeout.connect(self.refresh_meter_preview_ui)
        self.update_meter_refresh_timer()
        self.playground_playback_timer = QTimer(self)
        self.playground_playback_timer.timeout.connect(self.refresh_playground_playback_status)
        self.playground_live_timer = QTimer(self)
        self.playground_live_timer.timeout.connect(self.refresh_live_playground_status)
        self._playground_audio_file = None
        self._playground_loaded_files: list[LoadedWavFile] = []
        self._playground_is_playing = False
        self._playground_started_at_monotonic = 0.0
        self._playground_play_duration_seconds = 0.0
        self._playground_live_stream = None
        self._playground_live_running = False
        self._playground_live_sample_rate = 0
        self._playground_live_channel_index = 0
        self._playground_live_started_at_monotonic = 0.0
        self._playground_preview_start_offset_ms = 0
        self._playground_live_chunks: list[np.ndarray] = []
        self._playground_live_lock = threading.Lock()
        self._playground_live_peak_dbfs = -120.0
        self._playground_live_rms_dbfs = -120.0
        self._playground_analysis_running = False
        self._playground_analysis_thread: threading.Thread | None = None
        self._playground_analysis_cancel_event = threading.Event()
        self._playground_analysis_cancel_requested = False
        self._playground_analysis_run_id = 0
        self._playground_preview_active_path: str | None = None
        self._playground_preview_active_channel_index: int = 0
        self._playground_markers_by_path: dict[str, list[int]] = {}
        self._playground_warning_markers_by_path: dict[str, dict[str, list[int]]] = {}
        self._playground_user_marker_details_by_path: dict[str, dict[int, dict[str, str]]] = {}
        self._playground_detected_marker_reviews_by_path: dict[str, dict[str, dict[int, dict[str, str]]]] = {}
        self._playground_baseline_profiles_by_path: dict[str, dict] = {}
        self._playground_marker_flash_phase = False
        self._playground_display_peak_dbfs = -120.0
        self._playground_display_rms_dbfs = -120.0
        self._playground_display_last_update_at = time.monotonic()
        self._playground_live_paused_monitoring = False
        self._playground_live_baseline_profile: dict | None = None
        self._obs_target_sources: list[str] = []

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.global_audio_status_badge = QLabel("Audio: Idle")
        self.global_twitch_status_badge = QLabel("Twitch: Idle")
        self.global_obs_status_badge = QLabel("OBS: Disconnected")
        self.statusBar().setStyleSheet("QStatusBar::item { border: none; }")
        self.statusBar().addPermanentWidget(self.global_audio_status_badge)
        self.statusBar().addPermanentWidget(self.global_twitch_status_badge)
        self.statusBar().addPermanentWidget(self.global_obs_status_badge)
        self.audio_badge_presenter = StatusBadgePresenter(self.global_audio_status_badge, prefix="Audio")
        self.twitch_badge_presenter = StatusBadgePresenter(self.global_twitch_status_badge, prefix="Twitch")
        self.obs_badge_presenter = StatusBadgePresenter(self.global_obs_status_badge, prefix="OBS")
        self.set_audio_status_badge("Idle", "#8f8f8f")
        build_main_tab_ui(self)
        build_responses_tab_ui(self)
        build_settings_tab_ui(self)
        build_advanced_tab_ui(self)
        build_websocket_tab_ui(self)
        build_playground_tab_ui(self)
        build_console_tab_ui(self)
        build_support_tab_ui(self)
        self._last_tab_index = self.tabs.currentIndex()
        self.tabs.currentChanged.connect(self.handle_tab_changed)
        self.refresh_devices()
        apply_templates_to_controls(self)
        apply_settings_controls_controller(self)
        apply_obs_settings_to_controls_controller(self)
        apply_advanced_controls_controller(self)
        self.refresh_channel_options()
        self.update_meter_refresh_timer()
        self.update_twitch_status_from_settings()
        self.update_obs_controls_enabled()
        self.apply_theme()
        self.update_auto_restart_timer()
        self.update_command_service()
        self.restart_meter_preview()
        self.update_playground_controls()
        self.append_console("GUI started.")
        if self.settings.obs_websocket.enabled and self.settings.obs_websocket.auto_connect_on_launch:
            QTimer.singleShot(250, self.start_obs_auto_connect)
        if self.auto_start_requested or self.settings.auto_start_monitoring:
            QTimer.singleShot(120, self.start_monitoring)

    def apply_launch_options(self, options: argparse.Namespace | None) -> None:
        if options is None:
            return
        if getattr(options, "audio_device", None) is not None:
            self.settings.selected_device_id = int(options.audio_device)
        if getattr(options, "audio_channel", None) is not None:
            self.settings.selected_channel_index = max(0, int(options.audio_channel))
            self.auto_start_requested = True
        if getattr(options, "twitch", False):
            self.settings.twitch_enabled = True
        if getattr(options, "no_twitch", False):
            self.settings.twitch_enabled = False
        if getattr(options, "twitch_channel", None):
            self.settings.twitch_channel = str(options.twitch_channel).strip().lstrip("#")
        if getattr(options, "twitch_bot_username", None):
            self.settings.twitch_bot_username = str(options.twitch_bot_username).strip()
        if getattr(options, "twitch_oauth_token", None):
            self.settings.twitch_oauth_token = str(options.twitch_oauth_token).strip()
        save_settings(self.settings)

    def _advanced_row(
        self,
        key: str,
        desc: str,
        value_type: str,
        min_v: float,
        max_v: float,
        step: float,
        default_value,
    ) -> QWidget:
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(8)
        left = QWidget()
        left_layout = QHBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        title = QLabel(key)
        title.setStyleSheet("font-weight: 600;")
        left_layout.addWidget(title)

        if value_type == "int":
            input_widget = QSpinBox()
            input_widget.setRange(int(min_v), int(max_v))
            input_widget.setSingleStep(int(step))
        elif value_type == "float":
            input_widget = QDoubleSpinBox()
            input_widget.setRange(float(min_v), float(max_v))
            input_widget.setSingleStep(float(step))
            input_widget.setDecimals(4 if step < 0.01 else 2)
        else:
            input_widget = QCheckBox()
        input_widget.setMinimumWidth(180)
        self.advanced_widgets[f"value:{key}"] = input_widget
        left_layout.addWidget(input_widget)
        left_layout.addStretch(1)

        desc_label = QLabel(f"{desc} (Default: {self._format_default_value(default_value)})")
        desc_label.setWordWrap(True)
        desc_label.setStyleSheet("color: #bdbdbd;")
        row_layout.addWidget(left, 3)
        row_layout.addWidget(desc_label, 5)
        return row_widget

    def _format_default_value(self, value) -> str:
        if isinstance(value, bool):
            return "On" if value else "Off"
        if isinstance(value, float):
            return f"{value:g}"
        return str(value)

    def alert_config_schema(self):
        return (
            ("production_window_ms", "Live detection analysis window size in milliseconds.", "int", 100, 4000, 50),
            ("production_step_ms", "Live detection step/cadence in milliseconds.", "int", 10, 1000, 10),
            ("detections_for_alert", "Detections required before an alert can fire.", "int", 1, 100, 1),
            ("alert_cooldown_ms", "Minimum time between alerts in milliseconds.", "int", 1000, 3600000, 1000),
            ("detection_window_seconds", "Window for counting detections toward an alert.", "int", 5, 600, 1),
            ("confidence_threshold", "Minimum confidence percent to count a detection.", "int", 1, 100, 1),
            ("stream_start_warmup_ignore_seconds", "Ignore detections for this many seconds after stream start/reopen.", "float", 0.0, 30.0, 0.1),
            ("baseline_clean_lock_seconds", "Clean-audio seconds required before baseline locks.", "float", 2.0, 120.0, 0.5),
            ("baseline_min_rms_samples", "Minimum qualifying RMS samples required before baseline locks.", "int", 10, 1000, 1),
            ("baseline_rms_cv_max", "Maximum RMS variation (CV) allowed at lock time.", "float", 0.05, 5.0, 0.01),
            ("clean_audio_reset_seconds", "Seconds of clean audio before episode resets.", "int", 5, 600, 1),
            ("event_dedup_seconds", "Suppress duplicate events from one burst.", "float", 0.0, 10.0, 0.1),
            ("fast_alert_burst_detections", "Fast alert count in short window.", "int", 1, 50, 1),
            ("fast_alert_window_seconds", "Short window for fast alert path.", "int", 1, 300, 1),
            ("fast_alert_min_confidence", "Minimum confidence for fast alert path.", "int", 1, 100, 1),
            ("log_possible_glitches", "Log lower-confidence possible glitches.", "bool", 0, 1, 1),
            ("possible_log_min_confidence", "Minimum confidence for possible glitch logging.", "float", 0.0, 1.0, 0.01),
            ("possible_log_interval_seconds", "Minimum seconds between possible glitch logs.", "float", 0.0, 60.0, 0.5),
            (
                "enable_subtle_modulation_promotion",
                "Enable experimental subtle low-ambient promotion path.",
                "bool",
                0,
                1,
                1,
            ),
            (
                "enable_burst_episode_promotion",
                "Enable experimental sparse burst-episode promotion path (long-window analysis only).",
                "bool",
                0,
                1,
                1,
            ),
            ("max_alert_age_seconds", "Drop queued alerts older than this age.", "float", 1.0, 120.0, 0.5),
            ("max_alert_send_window_seconds", "Max send+retry window before giving up.", "float", 0.5, 60.0, 0.5),
            ("twitch_send_failures_for_pause", "Consecutive send failures before pausing alerts.", "int", 1, 20, 1),
            ("twitch_send_pause_seconds", "Pause duration when circuit breaker opens.", "float", 1.0, 600.0, 1.0),
        )

    def threshold_schema(self):
        return (
            ("silence_ratio", "Silence ratio needed to consider silence-gaps suspicious.", "float", 0.0, 1.0, 0.01),
            ("amplitude_jump", "Relative jump threshold for amplitude jump detector.", "float", 0.0, 20.0, 0.1),
            ("envelope_discontinuity", "Envelope discontinuity threshold.", "float", 0.0, 20.0, 0.1),
            ("modulation_freq_min_hz", "Lower envelope modulation frequency bound.", "float", 0.0, 200.0, 0.5),
            ("modulation_freq_max_hz", "Upper envelope modulation frequency bound.", "float", 0.0, 200.0, 0.5),
            ("modulation_strength", "Peak-versus-floor modulation strength threshold.", "float", 0.0, 50.0, 0.1),
            ("modulation_depth", "Required envelope modulation depth.", "float", 0.0, 1.0, 0.01),
            ("modulation_peak_concentration", "Required concentration of modulation peak energy.", "float", 0.0, 1.0, 0.01),
            ("gap_duration_ms", "Minimum silence gap duration in ms.", "int", 1, 2000, 1),
            ("min_audio_level", "Minimum RMS needed before analysis runs.", "float", 0.0, 1.0, 0.0005),
            ("max_normal_gaps", "Normal gaps allowed before suspicious.", "int", 0, 20, 1),
            ("suspicious_gap_count", "Significant gap count considered suspicious.", "int", 1, 30, 1),
            ("silence_guardrail_cap", "Max confidence for silence-only windows without corroboration.", "float", 0.0, 1.0, 0.01),
            ("silence_extreme_ratio", "Silence ratio escape-hatch for extreme uncorroborated dropouts.", "float", 0.0, 1.0, 0.01),
            ("silence_extreme_gap_ms", "Max-gap escape-hatch threshold in milliseconds.", "int", 100, 4000, 10),
            ("silence_extreme_gap_count_offset", "Extra gaps above suspicious count for escape hatch.", "int", 0, 20, 1),
            ("silence_require_modulation_hit", "Require modulation detector hit for silence corroboration.", "bool", 0, 1, 1),
            ("silence_persistence_require_modulation_hit", "Require modulation hit for persistence promotion.", "bool", 0, 1, 1),
            ("burst_promotion_require_modulation_hit", "Require modulation hit for burst-cluster promotion.", "bool", 0, 1, 1),
            ("long_window_sparse_promotion_require_modulation_hit", "Require modulation hit for long-window sparse promotion.", "bool", 0, 1, 1),
            ("burst_promotion_uncorroborated_cap", "Cap for uncorroborated burst-cluster promotion confidence.", "float", 0.0, 1.0, 0.01),
            ("long_window_sparse_uncorroborated_cap", "Cap for uncorroborated long-window sparse promotion confidence.", "float", 0.0, 1.0, 0.01),
            ("burst_episode_window_seconds", "Rolling horizon for sparse burst-episode accumulation.", "float", 1.0, 60.0, 0.1),
            ("burst_episode_hits_required", "Burst-episode hits required before promotion.", "int", 2, 40, 1),
            ("burst_episode_min_conf", "Minimum near-threshold confidence for burst-episode candidates.", "float", 0.0, 1.0, 0.01),
            ("burst_episode_max_conf", "Maximum near-threshold confidence (exclusive) for burst-episode candidates.", "float", 0.0, 1.0, 0.01),
            ("burst_episode_min_gap_ms", "Minimum max-gap size for burst-episode candidates.", "int", 50, 3000, 10),
            ("burst_episode_max_density_per_second", "Maximum burst-episode hit density per second.", "float", 0.05, 5.0, 0.01),
            ("burst_episode_promotion_conf", "Confidence assigned when burst-episode promotion triggers.", "float", 0.0, 1.0, 0.01),
            ("burst_episode_max_span_seconds", "Maximum allowed time span for a promoted burst-episode cluster.", "float", 0.2, 10.0, 0.1),
            ("burst_episode_guard_window_seconds", "Guard horizon for burst-episode candidate volume.", "float", 5.0, 120.0, 0.5),
            ("burst_episode_guard_max_candidates", "Max burst-episode candidates allowed in guard horizon.", "int", 4, 200, 1),
            ("compact_silence_cluster_min_conf", "Minimum near-threshold confidence for compact silence-burst candidates.", "float", 0.0, 1.0, 0.01),
            ("compact_silence_cluster_max_conf", "Maximum near-threshold confidence (exclusive) for compact silence-burst candidates.", "float", 0.0, 1.0, 0.01),
            ("compact_silence_cluster_min_silence_ratio", "Minimum silence ratio for compact silence-burst candidates.", "float", 0.0, 1.0, 0.01),
            ("compact_silence_cluster_max_silence_ratio", "Maximum silence ratio for compact silence-burst candidates.", "float", 0.0, 1.0, 0.01),
            ("compact_silence_cluster_min_gap_ms", "Minimum max-gap size for compact silence-burst candidates.", "int", 50, 3000, 10),
            ("compact_silence_cluster_max_gap_count", "Maximum silence gaps allowed in a compact silence-burst candidate window.", "int", 0, 10, 1),
            ("compact_silence_cluster_min_mod_strength", "Minimum raw modulation strength for compact silence-burst corroboration.", "float", 0.0, 20.0, 0.1),
            ("compact_silence_cluster_min_mod_depth", "Minimum raw modulation depth for compact silence-burst corroboration.", "float", 0.0, 1.0, 0.01),
            ("compact_silence_cluster_min_mod_concentration", "Minimum raw modulation peak concentration for compact silence-burst corroboration.", "float", 0.0, 1.0, 0.01),
            ("compact_silence_cluster_mod_halo_seconds", "Nearby raw modulation feature horizon for compact silence-burst corroboration.", "float", 0.1, 10.0, 0.1),
            ("compact_silence_cluster_recent_mod_window_seconds", "Broader recent modulation-feature horizon for compact silence-burst corroboration.", "float", 0.5, 60.0, 0.1),
            ("compact_silence_cluster_recent_mod_min_hits", "Minimum recent modulation-feature hits needed for compact silence-burst promotion.", "int", 1, 50, 1),
            ("compact_silence_cluster_recent_mod_max_hits", "Maximum recent modulation-feature hits allowed before compact silence-burst promotion is treated as too speech-dense.", "int", 1, 100, 1),
            ("compact_silence_cluster_recent_silence_window_seconds", "Recent silence-burst guard horizon for compact silence promotion.", "float", 0.5, 60.0, 0.1),
            ("compact_silence_cluster_recent_silence_max_hits", "Maximum recent silence-burst candidate hits allowed before compact silence promotion is blocked.", "int", 1, 100, 1),
            ("compact_silence_cluster_hits_required", "Distinct hits required for compact silence-burst promotion.", "int", 2, 20, 1),
            ("compact_silence_cluster_max_span_seconds", "Maximum allowed time span for a compact silence-burst promoted cluster.", "float", 0.1, 10.0, 0.1),
            ("compact_silence_cluster_guard_window_seconds", "Guard horizon for compact silence-burst candidate volume.", "float", 5.0, 120.0, 0.5),
            ("compact_silence_cluster_guard_max_candidates", "Max compact silence-burst candidates allowed in guard horizon.", "int", 2, 100, 1),
            ("compact_silence_cluster_promotion_conf", "Confidence assigned when compact silence-burst promotion triggers.", "float", 0.0, 1.0, 0.01),
            ("subtle_sparse_min_conf", "Minimum near-threshold confidence for subtle sparse candidates.", "float", 0.0, 1.0, 0.01),
            ("subtle_sparse_max_conf", "Maximum near-threshold confidence (exclusive) for subtle sparse candidates.", "float", 0.0, 1.0, 0.01),
            ("subtle_sparse_min_silence_ratio", "Minimum local silence ratio for subtle sparse candidates.", "float", 0.0, 1.0, 0.01),
            ("subtle_sparse_max_silence_ratio", "Maximum local silence ratio for subtle sparse candidates.", "float", 0.0, 1.0, 0.01),
            ("subtle_sparse_min_gap_ms", "Minimum max-gap size for subtle sparse candidates.", "int", 50, 3000, 10),
            ("subtle_sparse_recent_mod_window_seconds", "Nearby modulation corroboration horizon for subtle sparse candidates.", "float", 0.1, 10.0, 0.1),
            ("subtle_sparse_hits_required", "Distinct hits required for subtle sparse promotion.", "int", 1, 20, 1),
            ("subtle_sparse_max_span_seconds", "Maximum allowed time span for a subtle sparse promoted cluster.", "float", 0.1, 10.0, 0.1),
            ("subtle_sparse_guard_window_seconds", "Guard horizon for subtle sparse candidate volume.", "float", 5.0, 300.0, 0.5),
            ("subtle_sparse_guard_max_candidates", "Max subtle sparse candidates allowed in guard horizon.", "int", 1, 50, 1),
            ("subtle_sparse_promotion_conf", "Confidence assigned when subtle sparse promotion triggers.", "float", 0.0, 1.0, 0.01),
            ("modulation_mid_silence_min_strength", "Minimum modulation strength for mid-silence modulation promotion.", "float", 0.0, 30.0, 0.1),
            ("modulation_mid_silence_min_depth", "Minimum modulation depth for mid-silence modulation promotion.", "float", 0.0, 1.0, 0.01),
            ("modulation_mid_silence_min_concentration", "Minimum modulation peak concentration for mid-silence modulation promotion.", "float", 0.0, 1.0, 0.01),
            ("modulation_mid_silence_min_silence_ratio", "Minimum local silence ratio required for mid-silence modulation promotion.", "float", 0.0, 1.0, 0.01),
            ("modulation_mid_silence_max_silence_ratio", "Maximum local silence ratio allowed for mid-silence modulation promotion.", "float", 0.0, 1.0, 0.01),
            ("modulation_mid_silence_max_gap_count", "Maximum silence-gap count allowed for mid-silence modulation promotion.", "int", 0, 10, 1),
            ("modulation_mid_silence_promotion_conf", "Confidence assigned when mid-silence modulation promotion triggers.", "float", 0.0, 1.0, 0.01),
            ("modulation_burst_min_strength", "Minimum modulation strength for repeated modulation-burst candidates.", "float", 0.0, 30.0, 0.1),
            ("modulation_burst_min_depth", "Minimum modulation depth for repeated modulation-burst candidates.", "float", 0.0, 1.0, 0.01),
            ("modulation_burst_min_concentration", "Minimum modulation peak concentration for repeated modulation-burst candidates.", "float", 0.0, 1.0, 0.01),
            ("modulation_burst_max_silence_ratio", "Maximum local silence ratio allowed for repeated modulation-burst candidates.", "float", 0.0, 1.0, 0.01),
            ("modulation_burst_max_gap_count", "Maximum silence-gap count allowed for repeated modulation-burst candidates.", "int", 0, 10, 1),
            ("modulation_burst_window_seconds", "Rolling horizon for repeated modulation-burst accumulation.", "float", 0.2, 30.0, 0.1),
            ("modulation_burst_hits_required", "Distinct hits required for repeated modulation-burst promotion.", "int", 2, 20, 1),
            ("modulation_burst_spacing_seconds", "Minimum spacing between repeated modulation-burst hits.", "float", 0.05, 5.0, 0.01),
            ("modulation_burst_guard_window_seconds", "Guard horizon for repeated modulation-burst candidate volume.", "float", 1.0, 120.0, 0.5),
            ("modulation_burst_guard_max_candidates", "Maximum modulation-burst candidates allowed in the guard horizon.", "int", 1, 100, 1),
            ("modulation_burst_promotion_conf", "Confidence assigned when repeated modulation-burst promotion triggers.", "float", 0.0, 1.0, 0.01),
        )

    def methods_schema(self):
        return (
            ("silence_gaps", "Detects dropouts and long silence breaks."),
            ("amplitude_jumps", "Detects abrupt amplitude swings."),
            ("envelope_discontinuity", "Detects sudden envelope breaks."),
            ("amplitude_modulation", "Detects rapid robotic/flutter modulation texture."),
            ("temporal_consistency", "Detects unstable temporal loudness consistency."),
            ("energy_variance", "Detects unusual energy variance."),
            ("zero_crossings", "Detects zero-crossing pattern anomalies."),
            ("spectral_rolloff", "Detects spectral rolloff instability."),
            ("spectral_centroid", "Detects spectral centroid instability."),
        )

    def apply_theme(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        app.setStyleSheet(DARK_THEME_STYLESHEET if self.settings.dark_mode_enabled else "")

    def update_meter_refresh_timer(self) -> None:
        interval_ms = self._preview_timer_interval_ms()
        self.meter_preview_timer.start(interval_ms)
        playback_timer = getattr(self, "playground_playback_timer", None)
        if (
            getattr(self, "_playground_is_playing", False)
            and playback_timer is not None
            and playback_timer.isActive()
        ):
            playback_timer.start(interval_ms)
        live_timer = getattr(self, "playground_live_timer", None)
        if (
            getattr(self, "_playground_live_running", False)
            and live_timer is not None
            and live_timer.isActive()
        ):
            live_timer.start(interval_ms)

    def set_twitch_status_badge(self, label: str, color_hex: str) -> None:
        self.twitch_badge_presenter.apply(label, color_hex)

    def set_audio_status_badge(self, label: str, color_hex: str) -> None:
        self.audio_badge_presenter.apply(label, color_hex)

    def _preview_timer_interval_ms(self) -> int:
        fps = max(5, min(60, int(self.settings.preview_meter_fps)))
        return max(10, int(round(1000.0 / fps)))

    def _is_chat_commands_connected(self) -> bool:
        bot = getattr(self.command_service, "bot", None)
        return bool(
            self.command_service.running
            and bot is not None
            and bool(getattr(bot, "connected", False))
        )

    def _is_alert_twitch_connected(self) -> bool:
        detector = self.runtime.detector
        if detector is None:
            return False
        twitch_bot = getattr(detector, "twitch_bot", None)
        return bool(getattr(detector, "twitch_enabled", False) and twitch_bot and getattr(twitch_bot, "connected", False))

    def update_twitch_status_from_settings(self) -> None:
        label, color = self.twitch_status.sync_from_settings(
            alerts_enabled=bool(self.settings.twitch_enabled),
            chat_enabled=bool(self.settings.chat_commands.chat_commands_enabled),
            chat_connected=self._is_chat_commands_connected(),
            chat_running=bool(self.command_service.running),
            alert_connected=self._is_alert_twitch_connected(),
        )
        self.set_twitch_status_badge(label, color)

    def refresh_devices(self) -> None:
        self._loading_devices = True
        self.device_combo.clear()
        devices = self.runtime.list_devices()
        for device in devices:
            self.device_combo.addItem(device.display_name, device.selection_index)
        if devices:
            selected = self.settings.selected_device_id
            if (
                selected is None
                or not 0 <= selected < len(devices)
                or not devices[selected].is_monitorable
            ):
                selected = next(
                    (device.selection_index for device in devices if device.is_monitorable),
                    0,
                )
            self.device_combo.setCurrentIndex(selected)
            self.settings.selected_device_id = selected
        self._loading_devices = False
        self.refresh_channel_options()
        self.update_device_controls()
        self.restart_meter_preview()
        self.update_playground_controls()

    def device_selection_changed(self) -> None:
        if self._loading_devices:
            return
        selection = self.device_combo.currentData()
        if selection is None:
            return
        selected_device = self.selected_combo_device()
        self.update_device_controls()
        if selected_device and not selected_device.is_monitorable:
            self.append_event(
                f"{selected_device.full_label} is output-only. Select an input/capture or loopback device to monitor audio."
            )
            return
        self.refresh_channel_options()
        self.restart_meter_preview()
        self.update_playground_controls()
        if self.runtime.is_running:
            ok, message = self.runtime.switch_device(int(selection), source="gui")
            if not ok:
                QMessageBox.warning(self, "Device switch failed", message)
        else:
            self.settings.selected_device_id = int(selection)
            save_settings(self.settings)
            self.append_event(f"Selected device {self.device_combo.currentText()}")

    def channel_selection_changed(self) -> None:
        if self._loading_devices:
            return
        channel_index = self.channel_combo.currentData()
        if channel_index is None:
            return
        self.settings.selected_channel_index = int(channel_index)
        save_settings(self.settings)
        self.restart_meter_preview()
        self.update_playground_controls()
        if self.runtime.is_running:
            self.restart_monitoring()

    def start_monitoring(self) -> None:
        selected_device = self.selected_combo_device()
        if selected_device and not selected_device.is_monitorable:
            QMessageBox.warning(
                self,
                "Output-only device",
                (
                    f"{selected_device.full_label} is an output/render device and cannot be monitored directly.\n\n"
                    "Select an input/capture device, or route this output through a loopback/virtual cable device "
                    "and select that capture endpoint."
                ),
            )
            self.update_device_controls()
            return
        self.save_main_settings()
        # Avoid concurrent input streams on the same device while monitoring.
        # Some Core Audio devices (e.g., Continuity/iPhone mic) can starve
        # one stream's callbacks when two InputStreams run at once.
        self.stop_meter_preview()
        self._last_audio_level_seen_at = None
        self._monitoring_started_at = datetime.now()
        self._audio_watchdog_warned = False
        self._monitoring_ui_active = True
        self.update_device_controls()
        self.status_label.setText("Starting")
        started = self.runtime.start(source="gui")
        if not started:
            self._monitoring_ui_active = False
            self.update_device_controls()
            self.status_label.setText("Stopped")
            return
        # While monitoring, meter updates come from runtime audio callbacks.
        # Keep-preview mode only affects display behavior, not opening a second stream.

    def stop_monitoring(self) -> None:
        self._monitoring_ui_active = False
        self.update_device_controls()
        self.runtime.stop(source="gui")
        self.status_label.setText("Stopped")
        self._monitoring_started_at = None
        self._audio_watchdog_warned = False
        self.restart_meter_preview()

    def restart_monitoring(self) -> None:
        selected_device = self.selected_combo_device()
        if selected_device and not selected_device.is_monitorable:
            QMessageBox.warning(
                self,
                "Output-only device",
                "Select a monitorable input/capture device before restarting detection.",
            )
            self.update_device_controls()
            return
        self.save_main_settings()
        self.stop_meter_preview()
        self._last_audio_level_seen_at = None
        self._monitoring_started_at = datetime.now()
        self._audio_watchdog_warned = False
        self._monitoring_ui_active = True
        self.update_device_controls()
        self.status_label.setText("Restarting")
        restarted = self.runtime.restart(source="gui")
        if not restarted:
            self._monitoring_ui_active = False
            self.update_device_controls()
            self.status_label.setText("Stopped")
            return
        # Do not spawn a second preview capture stream while monitoring.

    def relearn_baseline(self) -> None:
        ok, message = self.runtime.rebuild_baseline(source="gui")
        if ok:
            self.append_console("Baseline relearn requested from Main tab.")
        else:
            QMessageBox.information(self, "Relearn Baseline", message)
        self.update_device_controls()

    def selected_combo_device(self):
        selection = self.device_combo.currentData()
        if selection is None:
            return None
        for device in self.runtime.list_devices():
            if device.selection_index == int(selection):
                return device
        return None

    def update_device_controls(self) -> None:
        device = self.selected_combo_device()
        is_monitorable = bool(device and device.is_monitorable)
        monitoring_active = self._monitoring_ui_active or self.runtime.is_running
        self.start_button.setEnabled(is_monitorable and not monitoring_active)
        self.restart_button.setEnabled(is_monitorable)
        self.stop_button.setEnabled(monitoring_active)
        self.rebuild_baseline_button.setEnabled(monitoring_active)
        if device and not device.is_monitorable:
            self.device_hint_label.setText(
                "⚠ Selected device is output-only. On macOS, route output through BlackHole/Loopback and select the matching input/capture endpoint."
            )
            self.device_hint_label.setStyleSheet("color: #f0c04a; font-weight: 600;")
            self.device_hint_label.show()
        else:
            self.device_hint_label.clear()
            self.device_hint_label.setStyleSheet("color: #bdbdbd;")
            self.device_hint_label.hide()

    def auto_restart(self) -> None:
        if self.runtime.is_running:
            self.append_console("Scheduled restart triggered.")
            self.runtime.restart(source="scheduled")

    def save_main_settings(self) -> None:
        self.settings.twitch_enabled = self.twitch_enabled.isChecked()
        self.settings.chat_commands.chat_commands_enabled = self.chat_commands_enabled.isChecked()
        selection = self.device_combo.currentData()
        if selection is not None:
            self.settings.selected_device_id = int(selection)
        channel_index = self.channel_combo.currentData()
        if channel_index is not None:
            self.settings.selected_channel_index = int(channel_index)
        save_settings(self.settings)
        self.update_command_service()
        self.update_twitch_status_from_settings()

    def _playground_dialog_start_dir(self) -> str:
        configured = str(self.settings.playground_last_dir or "").strip()
        if configured:
            configured_path = Path(configured).expanduser()
            if configured_path.is_dir():
                return str(configured_path)
        tool_dir = Path(__file__).resolve().parent
        if tool_dir.is_dir():
            return str(tool_dir)
        active = self._playground_audio_file
        if active is not None:
            parent = Path(active.path).expanduser().parent
            if parent.is_dir():
                return str(parent)
        return str(Path.home())

    def _remember_playground_last_dir(self, paths: list[str]) -> None:
        for raw in paths:
            candidate = str(raw or "").strip()
            if not candidate:
                continue
            parent = Path(candidate).expanduser().parent
            if not parent.is_dir():
                continue
            normalized = str(parent)
            if normalized == str(self.settings.playground_last_dir or "").strip():
                return
            self.settings.playground_last_dir = normalized
            save_settings(self.settings)
            return

    def browse_playground_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select WAV file",
            self._playground_dialog_start_dir(),
            "WAV files (*.wav);;All files (*)",
        )
        if not path:
            return
        self._remember_playground_last_dir([path])
        self.load_playground_files([path])

    def browse_playground_files_batch(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select WAV files",
            self._playground_dialog_start_dir(),
            "WAV files (*.wav);;All files (*)",
        )
        if not paths:
            return
        self._remember_playground_last_dir(list(paths))
        self.load_playground_files(paths)

    def load_playground_file_clicked(self) -> None:
        path = self.playground_file_path.text().strip()
        if not path:
            QMessageBox.information(self, "Playground", "Choose a WAV file first.")
            return
        parts = [piece.strip() for piece in re.split(r"[|,]", path) if piece.strip()]
        if not parts:
            QMessageBox.information(self, "Playground", "Choose a WAV file first.")
            return
        self.load_playground_files(parts)

    def load_playground_file(self, path: str) -> None:
        self.load_playground_files([path])

    def load_playground_files(self, paths: list[str]) -> None:
        self.stop_playground_audio()
        self._playground_preview_start_offset_ms = 0
        unique_paths: list[str] = []
        for raw in paths:
            normalized = str(raw).strip()
            if not normalized:
                continue
            if normalized not in unique_paths:
                unique_paths.append(normalized)
        if not unique_paths:
            return

        loaded_files: list[LoadedWavFile] = []
        failures: list[tuple[str, str]] = []
        for path in unique_paths:
            try:
                loaded_files.append(load_wav_file(path))
            except Exception as exc:
                failures.append((path, str(exc)))

        if not loaded_files:
            self._playground_audio_file = None
            self._playground_loaded_files = []
            self._playground_markers_by_path = {}
            self._playground_warning_markers_by_path = {}
            self._playground_user_marker_details_by_path = {}
            self._playground_detected_marker_reviews_by_path = {}
            self._playground_baseline_profiles_by_path = {}
            self._sync_playground_progress_for_loaded(None)
            self.update_playground_controls()
            error_lines = "\n".join(f"{p}: {err}" for p, err in failures[:5])
            QMessageBox.warning(self, "WAV load failed", error_lines or "No WAV files were loaded.")
            return

        self._playground_loaded_files = loaded_files
        self._playground_audio_file = loaded_files[0]
        self._remember_playground_last_dir([loaded_files[0].path])
        self._playground_markers_by_path = {}
        self._playground_warning_markers_by_path = {}
        self._playground_user_marker_details_by_path = {}
        self._playground_detected_marker_reviews_by_path = {}
        self._playground_baseline_profiles_by_path = {}
        for loaded in loaded_files:
            marker_payload = load_marker_sidecar_payload(loaded.path)
            self._set_playground_markers(loaded.path, list(marker_payload.get("markers_ms", [])))
            self._set_playground_warning_markers(
                loaded.path,
                standard_markers_ms=list(marker_payload.get("detected_standard_ms", [])),
                fast_markers_ms=list(marker_payload.get("detected_fast_ms", [])),
            )
            self._set_playground_user_marker_details(
                loaded.path,
                details_by_marker_ms=dict(marker_payload.get("user_marker_details", {})),
            )
            self._set_playground_detected_marker_reviews(
                loaded.path,
                reviews_by_mode=dict(marker_payload.get("detected_marker_reviews", {})),
            )
            baseline_payload = load_baseline_sidecar(loaded.path)
            if baseline_payload is not None:
                self._playground_baseline_profiles_by_path[loaded.path] = baseline_payload
        self._sync_playground_progress_for_loaded(self._playground_audio_file)
        self.playground_file_path.setText(" | ".join(file.path for file in loaded_files))

        max_channel_count = max(file.channel_count for file in loaded_files)
        self.playground_channel_spin.setRange(1, max(1, max_channel_count))
        self.playground_channel_spin.setValue(min(self.playground_channel_spin.value(), max_channel_count))

        if len(loaded_files) == 1:
            loaded = loaded_files[0]
            self.playground_file_info.setPlainText(
                f"{loaded.path} | {loaded.sample_rate} Hz | {loaded.channel_count} channel(s) | "
                f"{loaded.duration_ms / 1000.0:.2f}s"
            )
        else:
            total_sec = sum(file.duration_ms for file in loaded_files) / 1000.0
            sample_rates = sorted({file.sample_rate for file in loaded_files})
            channel_counts = sorted({file.channel_count for file in loaded_files})
            preview_names = ", ".join(Path(file.path).name for file in loaded_files[:3])
            if len(loaded_files) > 3:
                preview_names = f"{preview_names}, ..."
            self.playground_file_info.setPlainText(
                f"{len(loaded_files)} files loaded | Total duration: {total_sec:.2f}s | "
                f"Sample rates: {sample_rates} | Channels: {channel_counts}\n"
                f"{preview_names}"
            )

        tagged_count = sum(
            1 for file in loaded_files if self.infer_expected_outcome_from_filename(file.path) is not None
        )
        if tagged_count > 0 and self.playground_preview_on_done.isChecked():
            self.playground_preview_on_done.setChecked(False)
            self.append_console(
                "Playground preview-on-done disabled because expected-outcome tag(s) were found in filename(s)."
            )

        marker_loaded_count = sum(
            1 for file in loaded_files if len(self._playground_markers_by_path.get(file.path, [])) > 0
        )
        baseline_loaded_count = len(self._playground_baseline_profiles_by_path)
        if len(loaded_files) == 1:
            summary = "File loaded."
            if marker_loaded_count > 0:
                summary = f"{summary} Markers loaded."
            if baseline_loaded_count > 0:
                summary = f"{summary} Baseline profile loaded."
            summary = f"{summary} Run analysis to inspect telemetry."
            self.playground_analysis_summary.setPlainText(summary)
        else:
            summary = f"{len(loaded_files)} files loaded."
            if marker_loaded_count > 0:
                summary = f"{summary} Markers loaded for {marker_loaded_count}/{len(loaded_files)} files."
            if baseline_loaded_count > 0:
                summary = f"{summary} Baseline profiles loaded for {baseline_loaded_count}/{len(loaded_files)} files."
            summary = f"{summary} Run batch analysis to inspect telemetry and save reports."
            self.playground_analysis_summary.setPlainText(summary)
        self.playground_table.setRowCount(0)
        self.update_playground_table_height()
        self.update_playground_marker_status()
        self.append_console(
            f"Playground loaded {len(loaded_files)} WAV file(s): "
            + ", ".join(Path(file.path).name for file in loaded_files)
        )
        if baseline_loaded_count:
            self.append_console(
                f"Playground loaded baseline profile sidecar(s): {baseline_loaded_count}"
            )
        if failures:
            error_lines = "\n".join(f"{Path(p).name}: {err}" for p, err in failures[:5])
            QMessageBox.warning(
                self,
                "Some files failed to load",
                f"{len(failures)} file(s) failed and were skipped:\n{error_lines}",
            )
        self.update_playground_controls()

    def _playground_prod_timing(self) -> tuple[int, int]:
        configured = self.settings.advanced_alert_config if isinstance(self.settings.advanced_alert_config, dict) else {}
        window_ms = int(configured.get("production_window_ms", 1000))
        step_ms = int(configured.get("production_step_ms", 50))
        return max(100, window_ms), max(10, step_ms)

    def _playground_comparison_timing(self) -> tuple[int, int]:
        """Legacy baseline timing kept for A/B comparison in Playground."""
        return 2000, 200

    def _snapshot_runtime_baseline_profile(self) -> dict | None:
        with self.runtime.lock:
            detector = self.runtime.detector
            running = bool(detector and getattr(detector, "running", False))
            if detector is None or not running:
                return None
            with detector.lock:
                rms_history = [
                    float(v)
                    for v in list((detector.baseline_stats or {}).get("rms_history", []))
                    if isinstance(v, numbers.Real) and math.isfinite(float(v)) and float(v) > 0.0
                ]
                established = bool((detector.baseline_stats or {}).get("established_baseline", False))
                baseline_rms = float(detector.get_baseline_rms())
                audio_device = detector.audio_device
                input_channel_index = int(detector.input_channel_index)
                sample_rate = int(detector.sample_rate)

        return {
            "version": 1,
            "captured_at": datetime.now().isoformat(timespec="seconds"),
            "source": "main_runtime",
            "device": self.runtime.device_summary(),
            "audio_device_index": audio_device,
            "input_channel_index": input_channel_index,
            "sample_rate": sample_rate,
            "production_window_ms": int(self.settings.advanced_alert_config.get("production_window_ms", 1000)),
            "production_step_ms": int(self.settings.advanced_alert_config.get("production_step_ms", 50)),
            "baseline": {
                "rms": baseline_rms,
                "sample_count": int(len(rms_history)),
                "established": 1 if established else 0,
                "rms_history": rms_history[-50:],
            },
        }

    def _resume_main_monitoring_after_live_capture(self) -> None:
        if not self._playground_live_paused_monitoring:
            return
        self._playground_live_paused_monitoring = False
        if self.runtime.is_running:
            return
        self.start_monitoring()

    def _playground_current_markers(self) -> list[int]:
        marker_path = self._playground_marker_context_path()
        if marker_path is None:
            return []
        return list(self._playground_markers_by_path.get(marker_path, []))

    def _playground_current_warning_markers(self) -> tuple[list[int], list[int]]:
        marker_path = self._playground_marker_context_path()
        if marker_path is None:
            return [], []
        payload = self._playground_warning_markers_by_path.get(marker_path, {})
        if not isinstance(payload, dict):
            return [], []
        return list(payload.get("standard", [])), list(payload.get("fast", []))

    def _playground_current_user_marker_details(self) -> dict[int, dict[str, str]]:
        marker_path = self._playground_marker_context_path()
        if marker_path is None:
            return {}
        payload = self._playground_user_marker_details_by_path.get(marker_path, {})
        if not isinstance(payload, dict):
            return {}
        normalized: dict[int, dict[str, str]] = {}
        for marker_ms, detail in payload.items():
            try:
                marker_int = int(marker_ms)
            except Exception:
                continue
            if marker_int < 0 or not isinstance(detail, dict):
                continue
            normalized[marker_int] = {
                "severity": str(detail.get("severity", "")).strip(),
                "type": str(detail.get("type", "")).strip(),
                "shape": str(detail.get("shape", "")).strip(),
                "notes": str(detail.get("notes", "")).strip(),
            }
        return normalized

    def _playground_current_detected_marker_reviews(self) -> dict[str, dict[int, dict[str, str]]]:
        marker_path = self._playground_marker_context_path()
        if marker_path is None:
            return {"standard": {}, "fast": {}}
        payload = self._playground_detected_marker_reviews_by_path.get(marker_path, {})
        if not isinstance(payload, dict):
            return {"standard": {}, "fast": {}}

        normalized: dict[str, dict[int, dict[str, str]]] = {"standard": {}, "fast": {}}
        for mode_key in ("standard", "fast"):
            mode_payload = payload.get(mode_key, {})
            if not isinstance(mode_payload, dict):
                continue
            for marker_ms, detail in mode_payload.items():
                try:
                    marker_int = int(marker_ms)
                except Exception:
                    continue
                if marker_int < 0 or not isinstance(detail, dict):
                    continue
                normalized[mode_key][marker_int] = {
                    "review": str(detail.get("review", "")).strip(),
                    "severity": str(detail.get("severity", "")).strip(),
                    "type": str(detail.get("type", "")).strip(),
                    "shape": str(detail.get("shape", "")).strip(),
                    "notes": str(detail.get("notes", "")).strip(),
                }
        return normalized

    def _playground_batch_mode(self) -> bool:
        return len(self._playground_loaded_files) > 1

    def _playground_marker_context_path(self) -> str | None:
        if self._playground_is_playing and self._playground_preview_active_path:
            return self._playground_preview_active_path
        loaded = self._playground_audio_file
        if loaded is None:
            return None
        return loaded.path

    def _playground_find_loaded_by_path(self, path: str) -> LoadedWavFile | None:
        for loaded in self._playground_loaded_files:
            if loaded.path == path:
                return loaded
        return None

    def _set_playground_markers(self, path: str, markers_ms: list[int]) -> None:
        cleaned = sorted({max(0, int(round(v))) for v in markers_ms})
        self._playground_markers_by_path[path] = cleaned
        existing_details = self._playground_user_marker_details_by_path.get(path, {})
        if isinstance(existing_details, dict):
            allowed = set(cleaned)
            filtered_details: dict[int, dict[str, str]] = {}
            for marker_ms, detail in existing_details.items():
                try:
                    marker_int = int(marker_ms)
                except Exception:
                    continue
                if marker_int in allowed and isinstance(detail, dict):
                    filtered_details[marker_int] = detail
            self._playground_user_marker_details_by_path[path] = filtered_details
        marker_path = self._playground_marker_context_path()
        if marker_path is not None and marker_path == path and not self._playground_batch_mode():
            self.playground_progress.set_markers_ms(cleaned)
        self.update_playground_marker_status()

    def _set_playground_user_marker_details(
        self,
        path: str,
        *,
        details_by_marker_ms: dict[int, dict[str, str]],
    ) -> None:
        markers_for_path = set(self._playground_markers_by_path.get(path, []))
        cleaned: dict[int, dict[str, str]] = {}
        if isinstance(details_by_marker_ms, dict):
            for marker_ms, detail in details_by_marker_ms.items():
                try:
                    marker_int = int(marker_ms)
                except Exception:
                    continue
                if marker_int not in markers_for_path or not isinstance(detail, dict):
                    continue
                cleaned[marker_int] = {
                    "severity": str(detail.get("severity", "")).strip(),
                    "type": str(detail.get("type", "")).strip(),
                    "shape": str(detail.get("shape", "")).strip(),
                    "notes": str(detail.get("notes", "")).strip(),
                }
        self._playground_user_marker_details_by_path[path] = cleaned

    def _set_playground_warning_markers(
        self,
        path: str,
        *,
        standard_markers_ms: list[int],
        fast_markers_ms: list[int],
    ) -> None:
        standard_cleaned = sorted({max(0, int(round(v))) for v in standard_markers_ms})
        fast_cleaned = sorted({max(0, int(round(v))) for v in fast_markers_ms})
        self._playground_warning_markers_by_path[path] = {
            "standard": standard_cleaned,
            "fast": fast_cleaned,
        }
        existing_reviews = self._playground_detected_marker_reviews_by_path.get(path, {})
        if isinstance(existing_reviews, dict):
            standard_allowed = set(standard_cleaned)
            fast_allowed = set(fast_cleaned)
            standard_existing = existing_reviews.get("standard", {})
            fast_existing = existing_reviews.get("fast", {})
            filtered_standard: dict[int, dict[str, str]] = {}
            filtered_fast: dict[int, dict[str, str]] = {}
            if isinstance(standard_existing, dict):
                for marker_ms, detail in standard_existing.items():
                    try:
                        marker_int = int(marker_ms)
                    except Exception:
                        continue
                    if marker_int in standard_allowed and isinstance(detail, dict):
                        filtered_standard[marker_int] = detail
            if isinstance(fast_existing, dict):
                for marker_ms, detail in fast_existing.items():
                    try:
                        marker_int = int(marker_ms)
                    except Exception:
                        continue
                    if marker_int in fast_allowed and isinstance(detail, dict):
                        filtered_fast[marker_int] = detail
            self._playground_detected_marker_reviews_by_path[path] = {
                "standard": filtered_standard,
                "fast": filtered_fast,
            }
        marker_path = self._playground_marker_context_path()
        if marker_path is not None and marker_path == path and not self._playground_batch_mode():
            self.playground_progress.set_detection_markers_ms(
                standard_markers_ms=standard_cleaned,
                fast_markers_ms=fast_cleaned,
            )

    def _set_playground_detected_marker_reviews(
        self,
        path: str,
        *,
        reviews_by_mode: dict[str, dict[int, dict[str, str]]],
    ) -> None:
        warning_payload = self._playground_warning_markers_by_path.get(path, {})
        standard_allowed = set(warning_payload.get("standard", [])) if isinstance(warning_payload, dict) else set()
        fast_allowed = set(warning_payload.get("fast", [])) if isinstance(warning_payload, dict) else set()
        cleaned = {"standard": {}, "fast": {}}
        if isinstance(reviews_by_mode, dict):
            for mode_key, allowed in (("standard", standard_allowed), ("fast", fast_allowed)):
                mode_payload = reviews_by_mode.get(mode_key, {})
                if not isinstance(mode_payload, dict):
                    continue
                for marker_ms, detail in mode_payload.items():
                    try:
                        marker_int = int(marker_ms)
                    except Exception:
                        continue
                    if marker_int not in allowed or not isinstance(detail, dict):
                        continue
                    cleaned[mode_key][marker_int] = {
                        "review": str(detail.get("review", "")).strip(),
                        "severity": str(detail.get("severity", "")).strip(),
                        "type": str(detail.get("type", "")).strip(),
                        "shape": str(detail.get("shape", "")).strip(),
                        "notes": str(detail.get("notes", "")).strip(),
                    }
        self._playground_detected_marker_reviews_by_path[path] = cleaned

    def _derive_playground_warning_markers(self, result) -> tuple[list[int], list[int]]:
        alert = self.settings.advanced_alert_config if isinstance(self.settings.advanced_alert_config, dict) else {}
        confidence_threshold = float(alert.get("confidence_threshold", 70.0))
        detection_window_ms = int(round(float(alert.get("detection_window_seconds", 120.0)) * 1000.0))
        detections_for_alert = max(1, int(alert.get("detections_for_alert", 6)))
        fast_min_conf = float(alert.get("fast_alert_min_confidence", 75.0))
        fast_window_ms = int(round(float(alert.get("fast_alert_window_seconds", 15.0)) * 1000.0))
        fast_burst_required = max(1, int(alert.get("fast_alert_burst_detections", 4)))
        alert_cooldown_ms = max(1, int(alert.get("alert_cooldown_ms", 60_000)))

        counted_rows = [
            row
            for row in result.rows
            if row.deduped_detection and row.high_confidence and not row.suppressed_by_warmup
        ]
        standard_hits: deque[int] = deque()
        fast_hits: deque[int] = deque()
        standard_warning_markers: list[int] = []
        fast_warning_markers: list[int] = []
        last_alert_ms = -10_000_000

        for row in counted_rows:
            event_time_ms = int(row.start_ms)
            conf_pct = float(row.confidence_pct)

            if conf_pct >= confidence_threshold:
                standard_hits.append(event_time_ms)
                while standard_hits and (event_time_ms - standard_hits[0]) > detection_window_ms:
                    standard_hits.popleft()

            if conf_pct >= fast_min_conf and bool(row.primary_hit):
                fast_hits.append(event_time_ms)
                while fast_hits and (event_time_ms - fast_hits[0]) > fast_window_ms:
                    fast_hits.popleft()

            if (event_time_ms - last_alert_ms) < alert_cooldown_ms:
                continue

            if len(standard_hits) >= detections_for_alert:
                standard_warning_markers.append(event_time_ms)
                last_alert_ms = event_time_ms
                continue

            if len(fast_hits) >= fast_burst_required:
                fast_warning_markers.append(event_time_ms)
                last_alert_ms = event_time_ms

        return sorted(set(standard_warning_markers)), sorted(set(fast_warning_markers))

    def _sync_playground_progress_for_loaded(self, loaded: LoadedWavFile | None) -> None:
        if loaded is None:
            self.playground_progress.set_duration_ms(1)
            self.playground_progress.set_position_ms(0)
            self.playground_progress.set_markers_ms([])
            self.playground_progress.set_detection_markers_ms(
                standard_markers_ms=[],
                fast_markers_ms=[],
            )
            self.playground_progress.set_marker_alert(active_marker_ms=None, flash_on=False)
            self._set_playground_seek_time_display(0)
            self._reset_playground_preview_meters()
            return
        self.playground_progress.set_duration_ms(int(max(1, loaded.duration_ms)))
        if self._playground_batch_mode():
            self.playground_progress.set_markers_ms([])
            self.playground_progress.set_detection_markers_ms(
                standard_markers_ms=[],
                fast_markers_ms=[],
            )
        else:
            self.playground_progress.set_markers_ms(list(self._playground_markers_by_path.get(loaded.path, [])))
            warning_standard, warning_fast = self._playground_current_warning_markers()
            self.playground_progress.set_detection_markers_ms(
                standard_markers_ms=warning_standard,
                fast_markers_ms=warning_fast,
            )
        self._set_playground_seek_time_display(int(self._playground_preview_start_offset_ms))
        if not self._playground_is_playing:
            self._reset_playground_preview_meters()

    def remove_playground_marker_at(self, marker_ms: int) -> None:
        if self._playground_batch_mode():
            return
        marker_path = self._playground_marker_context_path()
        if marker_path is None:
            return
        loaded = self._playground_find_loaded_by_path(marker_path)
        if loaded is None:
            return
        markers = list(self._playground_markers_by_path.get(marker_path, []))
        try:
            markers.remove(int(marker_ms))
        except ValueError:
            return
        self._set_playground_markers(marker_path, markers)
        self._save_playground_markers_for_loaded()
        self.append_console(f"Playground marker removed at {int(marker_ms)}ms ({Path(loaded.path).name})")

    def update_playground_marker_status(self) -> None:
        if not self._playground_loaded_files:
            self.playground_marker_status.setText("Markers: 0")
            return
        if self._playground_batch_mode():
            files_with_markers = sum(
                1 for file in self._playground_loaded_files
                if len(self._playground_markers_by_path.get(file.path, [])) > 0
            )
            total_markers = sum(
                len(self._playground_markers_by_path.get(file.path, []))
                for file in self._playground_loaded_files
            )
            self.playground_marker_status.setText(
                f"Markers: {total_markers} | {files_with_markers}/{len(self._playground_loaded_files)} files"
            )
            return
        markers = self._playground_current_markers()
        self.playground_marker_status.setText(f"Markers: {len(markers)}")

    def update_playground_table_height(self) -> None:
        row_count = int(self.playground_table.rowCount())
        header_height = int(self.playground_table.horizontalHeader().height())
        frame_height = int(self.playground_table.frameWidth()) * 2
        rows_height = 0
        for row in range(row_count):
            rows_height += int(self.playground_table.rowHeight(row))
        min_height = 180
        target = max(min_height, header_height + frame_height + rows_height + 8)
        self.playground_table.setMinimumHeight(target)
        self.playground_table.setMaximumHeight(target)

    def _save_playground_markers_for_loaded(self) -> None:
        marker_path = self._playground_marker_context_path()
        if marker_path is None:
            return
        loaded = self._playground_find_loaded_by_path(marker_path)
        if loaded is None:
            return
        markers = list(self._playground_markers_by_path.get(marker_path, []))
        warning_payload = self._playground_warning_markers_by_path.get(marker_path, {})
        user_details = self._playground_user_marker_details_by_path.get(marker_path, {})
        detected_reviews = self._playground_detected_marker_reviews_by_path.get(
            marker_path, {"standard": {}, "fast": {}}
        )
        save_marker_sidecar_payload(
            loaded,
            markers_ms=markers,
            detected_standard_ms=list(warning_payload.get("standard", [])),
            detected_fast_ms=list(warning_payload.get("fast", [])),
            user_marker_details=dict(user_details if isinstance(user_details, dict) else {}),
            detected_marker_reviews=dict(
                detected_reviews if isinstance(detected_reviews, dict) else {"standard": {}, "fast": {}}
            ),
        )

    def add_playground_marker(self) -> None:
        if self._playground_batch_mode():
            QMessageBox.information(
                self,
                "Playground marker",
                "Marker editing is disabled while multiple files are loaded for batch analysis.",
            )
            return
        marker_path = self._playground_marker_context_path()
        if marker_path is None:
            QMessageBox.information(self, "Playground marker", "Load a WAV file first.")
            return
        if not self._playground_is_playing:
            QMessageBox.information(self, "Playground marker", "Start preview playback before adding markers.")
            return
        loaded = self._playground_find_loaded_by_path(marker_path)
        if loaded is None:
            QMessageBox.information(self, "Playground marker", "No active loaded WAV context for marker save.")
            return
        elapsed_ms = int(round(max(0.0, time.monotonic() - self._playground_started_at_monotonic) * 1000.0))
        latency_ms = int(self.playground_marker_latency_ms_spin.value())
        marker_ms = max(0, min(int(loaded.duration_ms), elapsed_ms - latency_ms))
        markers = list(self._playground_markers_by_path.get(marker_path, []))
        markers.append(marker_ms)
        self._set_playground_markers(marker_path, markers)
        self._save_playground_markers_for_loaded()
        self.append_console(f"Playground marker added at {marker_ms}ms ({Path(loaded.path).name})")

    def clear_playground_markers(self) -> None:
        if self._playground_batch_mode():
            QMessageBox.information(
                self,
                "Playground marker",
                "Marker editing is disabled while multiple files are loaded for batch analysis.",
            )
            return
        marker_path = self._playground_marker_context_path()
        if marker_path is None:
            return
        loaded = self._playground_find_loaded_by_path(marker_path)
        if loaded is None:
            return
        self._set_playground_markers(marker_path, [])
        self._save_playground_markers_for_loaded()
        self.append_console(f"Playground markers cleared for {Path(loaded.path).name}")

    def open_playground_marker_manager(self) -> None:
        if self._playground_batch_mode():
            QMessageBox.information(
                self,
                "Marker manager",
                "Marker manager is available only when a single WAV file is loaded.",
            )
            return
        marker_path = self._playground_marker_context_path()
        if marker_path is None:
            QMessageBox.information(self, "Marker manager", "Load a WAV file first.")
            return
        loaded = self._playground_find_loaded_by_path(marker_path)
        if loaded is None:
            QMessageBox.information(self, "Marker manager", "No active loaded WAV context.")
            return

        user_markers = sorted(set(self._playground_markers_by_path.get(marker_path, [])))
        warning_payload = self._playground_warning_markers_by_path.get(marker_path, {})
        detected_standard = sorted(set(warning_payload.get("standard", []))) if isinstance(warning_payload, dict) else []
        detected_fast = sorted(set(warning_payload.get("fast", []))) if isinstance(warning_payload, dict) else []
        user_details = dict(self._playground_user_marker_details_by_path.get(marker_path, {}))
        detected_reviews = dict(
            self._playground_detected_marker_reviews_by_path.get(marker_path, {"standard": {}, "fast": {}})
        )
        detected_standard_reviews = dict(detected_reviews.get("standard", {})) if isinstance(detected_reviews, dict) else {}
        detected_fast_reviews = dict(detected_reviews.get("fast", {})) if isinstance(detected_reviews, dict) else {}

        entries: list[dict[str, object]] = []
        for marker_ms in user_markers:
            entries.append(
                {
                    "source_kind": "user",
                    "source_label": "User",
                    "mode": "user",
                    "marker_ms": int(marker_ms),
                    "detail": dict(user_details.get(int(marker_ms), {})),
                }
            )
        for marker_ms in detected_standard:
            entries.append(
                {
                    "source_kind": "detected",
                    "source_label": "Detected (standard)",
                    "mode": "standard",
                    "marker_ms": int(marker_ms),
                    "detail": dict(detected_standard_reviews.get(int(marker_ms), {})),
                }
            )
        for marker_ms in detected_fast:
            entries.append(
                {
                    "source_kind": "detected",
                    "source_label": "Detected (fast)",
                    "mode": "fast",
                    "marker_ms": int(marker_ms),
                    "detail": dict(detected_fast_reviews.get(int(marker_ms), {})),
                }
            )

        source_order = {"user": 0, "standard": 1, "fast": 2}
        entries.sort(key=lambda it: (int(it["marker_ms"]), source_order.get(str(it["mode"]), 9)))

        dialog = QDialog(self)
        dialog.setWindowTitle(f"Manage Markers - {Path(loaded.path).name}")
        dialog.setModal(True)
        dialog.resize(980, 520)
        layout = QVBoxLayout(dialog)
        layout.addWidget(
            QLabel(
                "Review marker labels. Detected rows can be marked as false positives and optionally promoted to user markers."
            )
        )

        table = QTableWidget(len(entries), 8, dialog)
        table.setHorizontalHeaderLabels(
            ["Source", "Time", "Severity ⓘ", "Type ⓘ", "Shape ⓘ", "Review ⓘ", "Notes", "Promote ⓘ"]
        )
        header_tooltips = {
            2: "Severity for this marker: low, medium, or high impact glitch.",
            3: "Closest glitch type: cut/drop, texture/flutter, quiet/muffled, or unsure.",
            4: "Approximate pattern length: single, burst, or sustained.",
            5: "Detected-marker review: confirmed, false_positive, or unsure.",
            7: "For detected markers only: copy this marker into user markers on save.",
        }
        for col_idx, tooltip_text in header_tooltips.items():
            header_item = table.horizontalHeaderItem(col_idx)
            if header_item is not None:
                header_item.setToolTip(tooltip_text)
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        table.setSortingEnabled(False)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )

        severity_options = ["", "low", "medium", "high"]
        type_options = ["", "cut/drop", "texture/flutter", "quiet/muffled", "unsure"]
        shape_options = ["", "single", "burst", "sustained"]
        review_options = ["", "confirmed", "false_positive", "unsure"]
        combo_input_height = max(20, min(24, table.fontMetrics().height() + 6))
        row_height = combo_input_height + 8

        row_models: list[dict[str, object]] = []

        class _CompactComboItemDelegate(QStyledItemDelegate):
            def sizeHint(self, option, index):
                hinted = super().sizeHint(option, index)
                text_height = option.fontMetrics.height() + 4
                return QSize(hinted.width(), max(18, min(22, text_height)))

        def _type_tooltip(selected_type: str) -> str:
            selected = str(selected_type or "").strip()
            selected_line = f"Selected: {selected or '(none)'}"
            return (
                f"{selected_line}\n\n"
                "Type guide (choose closest match):\n"
                "• cut/drop: abrupt cutout, jump, or hard discontinuity in audio.\n"
                "• texture/flutter: robotic, buzzy, warbly, helicopter-like texture.\n"
                "• quiet/muffled: sudden dullness, reduced presence, or low-volume veil.\n"
                "• unsure: glitch is heard, but type is unclear.\n\n"
                "Tip: Use Notes for extra detail (for example 'only on sibilants' or 'during music peaks')."
            )

        def _severity_tooltip(selected_severity: str) -> str:
            selected = str(selected_severity or "").strip()
            selected_line = f"Selected: {selected or '(none)'}"
            return (
                f"{selected_line}\n\n"
                "Severity guide:\n"
                "• low: brief/minor artifact; easy to miss, low impact.\n"
                "• medium: clearly audible glitch; noticeable quality drop.\n"
                "• high: severe or disruptive glitch; major listening impact.\n\n"
                "Tip: Judge impact on listener experience, not only raw loudness."
            )

        def _shape_tooltip(selected_shape: str) -> str:
            selected = str(selected_shape or "").strip()
            selected_line = f"Selected: {selected or '(none)'}"
            return (
                f"{selected_line}\n\n"
                "Shape guide:\n"
                "• single: one isolated hit/click/drop moment.\n"
                "• burst: several quick hits clustered together.\n"
                "• sustained: continuous or lingering degradation.\n\n"
                "Tip: Pick the closest temporal pattern even if boundaries are fuzzy."
            )

        def _review_tooltip(selected_review: str) -> str:
            selected = str(selected_review or "").strip()
            selected_line = f"Selected: {selected or '(none)'}"
            return (
                f"{selected_line}\n\n"
                "Review guide:\n"
                "• confirmed: valid glitch detection.\n"
                "• false_positive: detector flagged it, but not a true glitch.\n"
                "• unsure: needs more listening/context before deciding.\n\n"
                "Tip: Use false_positive to improve future detector tuning."
            )

        def _build_combo(options: list[str], value: str) -> QComboBox:
            combo = QComboBox()
            combo.setStyleSheet("QComboBox { combobox-popup: 0; }")
            popup_view = QListView(combo)
            popup_view.setWordWrap(False)
            popup_view.setUniformItemSizes(True)
            popup_view.setSpacing(0)
            popup_view.setItemDelegate(_CompactComboItemDelegate(popup_view))
            popup_view.setStyleSheet(
                "QListView::item { height: 19px; padding: 0px 6px; margin: 0px; }"
            )
            combo.setView(popup_view)
            for opt in options:
                combo.addItem(opt)
            combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            combo.setFixedHeight(combo_input_height)
            combo.setMaxVisibleItems(10)
            idx = combo.findText(str(value or ""))
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            return combo

        for row_idx, entry in enumerate(entries):
            source_kind = str(entry.get("source_kind", "user"))
            marker_ms = int(entry.get("marker_ms", 0))
            detail = dict(entry.get("detail", {}))

            source_item = QTableWidgetItem(str(entry.get("source_label", "")))
            source_item.setFlags(source_item.flags() & ~Qt.ItemIsEditable)
            table.setItem(row_idx, 0, source_item)

            time_item = QTableWidgetItem(self._format_playground_time_hms_ms(marker_ms))
            time_item.setFlags(time_item.flags() & ~Qt.ItemIsEditable)
            time_item.setData(Qt.UserRole, marker_ms)
            time_item.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
            time_item.setToolTip("Click to play marker preview (2s).")
            table.setItem(row_idx, 1, time_item)

            severity_combo = _build_combo(severity_options, str(detail.get("severity", "")))
            type_combo = _build_combo(type_options, str(detail.get("type", "")))
            shape_combo = _build_combo(shape_options, str(detail.get("shape", "")))
            review_combo = _build_combo(review_options, str(detail.get("review", "")))
            notes_item = QTableWidgetItem(str(detail.get("notes", "")))
            promote_check = QCheckBox()
            promote_check.setChecked(False)
            severity_combo.setToolTip(_severity_tooltip(severity_combo.currentText()))
            severity_combo.currentTextChanged.connect(
                lambda text, combo=severity_combo: combo.setToolTip(_severity_tooltip(text))
            )
            type_combo.setToolTip(_type_tooltip(type_combo.currentText()))
            type_combo.currentTextChanged.connect(
                lambda text, combo=type_combo: combo.setToolTip(_type_tooltip(text))
            )
            shape_combo.setToolTip(_shape_tooltip(shape_combo.currentText()))
            shape_combo.currentTextChanged.connect(
                lambda text, combo=shape_combo: combo.setToolTip(_shape_tooltip(text))
            )
            review_combo.setToolTip(_review_tooltip(review_combo.currentText()))
            review_combo.currentTextChanged.connect(
                lambda text, combo=review_combo: combo.setToolTip(_review_tooltip(text))
            )

            if source_kind == "user":
                promote_check.setEnabled(False)
            else:
                review_combo.setEnabled(True)
                promote_check.setEnabled(True)

            table.setCellWidget(row_idx, 2, severity_combo)
            table.setCellWidget(row_idx, 3, type_combo)
            table.setCellWidget(row_idx, 4, shape_combo)
            table.setCellWidget(row_idx, 5, review_combo)
            table.setItem(row_idx, 6, notes_item)
            table.setCellWidget(row_idx, 7, promote_check)

            row_models.append(
                {
                    "entry": entry,
                    "severity": severity_combo,
                    "type": type_combo,
                    "shape": shape_combo,
                    "review": review_combo,
                    "promote": promote_check,
                }
            )

        table.resizeColumnsToContents()
        table.setColumnWidth(0, max(150, table.columnWidth(0)))
        table.setColumnWidth(1, max(120, table.columnWidth(1)))
        table.setColumnWidth(2, max(120, table.columnWidth(2)))
        table.setColumnWidth(3, max(200, table.columnWidth(3)))
        table.setColumnWidth(4, max(120, table.columnWidth(4)))
        table.setColumnWidth(5, max(150, table.columnWidth(5)))
        table.setColumnWidth(6, max(220, table.columnWidth(6)))
        table.setColumnWidth(7, max(85, table.columnWidth(7)))
        table.setColumnWidth(0, max(120, table.columnWidth(0) - 20))
        # Compact the four marker-input columns by 50px each.
        table.setColumnWidth(2, max(90, table.columnWidth(2) - 50))
        table.setColumnWidth(3, max(150, table.columnWidth(3) - 50))
        table.setColumnWidth(4, max(90, table.columnWidth(4) - 50))
        table.setColumnWidth(5, max(110, table.columnWidth(5) - 50))
        header = table.horizontalHeader()
        for fixed_col in (0, 1, 2, 3, 4, 5, 7):
            header.setSectionResizeMode(fixed_col, QHeaderView.Fixed)
        header.setSectionResizeMode(6, QHeaderView.Stretch)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for row_idx in range(table.rowCount()):
            table.setRowHeight(row_idx, row_height)

        def _fit_combo_popup(
            combo: QComboBox,
            *,
            min_width: int = 110,
            max_width: int = 220,
            extra_padding: int = 24,
        ) -> None:
            longest = 0
            for idx in range(combo.count()):
                longest = max(longest, combo.fontMetrics().horizontalAdvance(combo.itemText(idx)))
            popup_width = max(int(min_width), int(longest + extra_padding))
            popup_width = min(popup_width, int(max_width))
            popup_view = combo.view()
            if popup_view is not None:
                popup_view.setFixedWidth(popup_width)

        for model in row_models:
            severity_combo = model["severity"]
            type_combo = model["type"]
            shape_combo = model["shape"]
            review_combo = model["review"]
            if isinstance(severity_combo, QComboBox):
                _fit_combo_popup(severity_combo, min_width=110, max_width=160)
            if isinstance(type_combo, QComboBox):
                _fit_combo_popup(type_combo, min_width=125, max_width=180)
            if isinstance(shape_combo, QComboBox):
                _fit_combo_popup(shape_combo, min_width=110, max_width=160)
            if isinstance(review_combo, QComboBox):
                _fit_combo_popup(review_combo, min_width=120, max_width=175)

        active_preview_row: int | None = None
        preview_reset_timer = QTimer(dialog)
        preview_reset_timer.setSingleShot(True)

        def _set_time_cell_preview_state(row_index: int, *, playing: bool) -> None:
            time_item = table.item(row_index, 1)
            if time_item is None:
                return
            if playing:
                time_item.setIcon(self.style().standardIcon(QStyle.SP_MediaStop))
                time_item.setToolTip("Click to stop marker preview.")
            else:
                time_item.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
                time_item.setToolTip("Click to play marker preview (2s).")

        def _clear_active_preview_state() -> None:
            nonlocal active_preview_row
            if active_preview_row is not None:
                _set_time_cell_preview_state(active_preview_row, playing=False)
            active_preview_row = None
            preview_reset_timer.stop()

        def _stop_marker_preview() -> None:
            if SOUNDDEVICE_AVAILABLE:
                try:
                    sd.stop()
                except Exception:
                    pass
            _clear_active_preview_state()

        def _jump_to_row(row_index: int, _column: int) -> None:
            if row_index < 0 or row_index >= table.rowCount():
                return
            marker_item = table.item(row_index, 1)
            if marker_item is None:
                return
            marker_ms = int(marker_item.data(Qt.UserRole) or 0)
            self.seek_playground_preview(marker_ms)

        def _play_marker_preview(row_index: int, column_index: int) -> None:
            nonlocal active_preview_row
            if column_index != 1:
                return
            if row_index < 0 or row_index >= table.rowCount():
                return
            if active_preview_row is not None and active_preview_row == row_index:
                _stop_marker_preview()
                return
            marker_item = table.item(row_index, 1)
            if marker_item is None:
                return
            marker_ms = int(marker_item.data(Qt.UserRole) or 0)
            _stop_marker_preview()
            self.seek_playground_preview(marker_ms)
            if not SOUNDDEVICE_AVAILABLE:
                return

            channel_idx = max(0, min(self.playground_channel_spin.value() - 1, loaded.channel_count - 1))
            audio = loaded.samples[:, channel_idx]
            if int(audio.size) <= 0:
                return

            preview_preroll_ms = 300
            preview_postroll_ms = 1700
            snippet_start_ms = max(0, marker_ms - preview_preroll_ms)
            snippet_end_ms = min(int(loaded.duration_ms), marker_ms + preview_postroll_ms)
            if snippet_end_ms <= snippet_start_ms:
                return

            start_sample = int(round((snippet_start_ms / 1000.0) * float(loaded.sample_rate)))
            end_sample = int(round((snippet_end_ms / 1000.0) * float(loaded.sample_rate)))
            start_sample = max(0, min(start_sample, int(audio.shape[0])))
            end_sample = max(start_sample + 1, min(end_sample, int(audio.shape[0])))
            snippet = audio[start_sample:end_sample]
            if int(snippet.size) <= 0:
                return

            try:
                sd.stop()
            except Exception:
                pass
            try:
                sd.play(snippet, samplerate=loaded.sample_rate, blocking=False)
            except Exception:
                return
            active_preview_row = row_index
            _set_time_cell_preview_state(row_index, playing=True)
            snippet_duration_ms = int(round((int(snippet.size) / float(loaded.sample_rate)) * 1000.0))
            preview_reset_timer.start(max(120, snippet_duration_ms + 80))

        table.cellDoubleClicked.connect(_jump_to_row)
        table.cellClicked.connect(_play_marker_preview)
        preview_reset_timer.timeout.connect(_clear_active_preview_state)
        dialog.finished.connect(lambda _code: _stop_marker_preview())
        layout.addWidget(table, stretch=1)

        button_box = QDialogButtonBox(dialog)
        save_btn = button_box.addButton("Save Labels", QDialogButtonBox.AcceptRole)
        cancel_btn = button_box.addButton(QDialogButtonBox.Cancel)
        layout.addWidget(button_box)

        def _on_save() -> None:
            new_user_markers = set(user_markers)
            new_user_details: dict[int, dict[str, str]] = {}
            new_detected_reviews: dict[str, dict[int, dict[str, str]]] = {"standard": {}, "fast": {}}

            for row_idx, model in enumerate(row_models):
                entry = dict(model.get("entry", {}))
                marker_ms = int(entry.get("marker_ms", 0))
                source_kind = str(entry.get("source_kind", "user"))
                mode = str(entry.get("mode", "user"))
                severity = str(model["severity"].currentText()).strip()
                glitch_type = str(model["type"].currentText()).strip()
                shape = str(model["shape"].currentText()).strip()
                review = str(model["review"].currentText()).strip()
                notes_item = table.item(row_idx, 6)
                notes = str(notes_item.text()).strip() if notes_item is not None else ""
                promote = bool(model["promote"].isChecked())

                if source_kind == "user":
                    new_user_details[marker_ms] = {
                        "severity": severity,
                        "type": glitch_type,
                        "shape": shape,
                        "notes": notes,
                    }
                    continue

                if mode not in ("standard", "fast"):
                    continue
                new_detected_reviews[mode][marker_ms] = {
                    "review": review,
                    "severity": severity,
                    "type": glitch_type,
                    "shape": shape,
                    "notes": notes,
                }
                if promote:
                    new_user_markers.add(marker_ms)
                    new_user_details[marker_ms] = {
                        "severity": severity,
                        "type": glitch_type,
                        "shape": shape,
                        "notes": notes,
                    }

            self._set_playground_markers(marker_path, sorted(new_user_markers))
            self._set_playground_user_marker_details(
                marker_path,
                details_by_marker_ms=new_user_details,
            )
            self._set_playground_detected_marker_reviews(
                marker_path,
                reviews_by_mode=new_detected_reviews,
            )
            self._save_playground_markers_for_loaded()
            self.append_console(
                f"Marker labels saved for {Path(marker_path).name}: "
                f"user={len(new_user_markers)}, detected-standard={len(detected_standard)}, "
                f"detected-fast={len(detected_fast)}"
            )
            dialog.accept()

        save_btn.clicked.connect(_on_save)
        cancel_btn.clicked.connect(lambda: dialog.reject())
        dialog.exec()

    def update_playground_controls(self) -> None:
        file_count = len(self._playground_loaded_files)
        has_file = file_count > 0
        batch_mode = file_count > 1
        live_running = self._playground_live_running
        analysis_running = self._playground_analysis_running
        can_seek = has_file and (not batch_mode)
        compare_window_ms, compare_step_ms = self._playground_comparison_timing()
        controls_locked = live_running or analysis_running
        self.playground_browse_button.setEnabled(not controls_locked)
        self.playground_load_button.setEnabled(not controls_locked)
        self.playground_file_path.setEnabled(not controls_locked)
        self.playground_preview_on_done.setEnabled(has_file and not controls_locked)
        self.playground_also_prod_timing.setEnabled(has_file and not controls_locked)
        self.playground_also_prod_timing.setToolTip(
            "When enabled and current timing is not "
            f"{compare_window_ms}/{compare_step_ms},\n"
            "generate an additional report using legacy comparison timing."
        )
        if analysis_running:
            self.playground_analyze_button.setText("Cancel Analysis")
            self.playground_analyze_button.setToolTip("Cancel the in-progress offline analysis and skip report generation.")
            self.playground_analyze_button.setEnabled(True)
        else:
            self.playground_analyze_button.setText("Analyze Batch" if batch_mode else "Analyze File")
            self.playground_analyze_button.setToolTip(
                "Run offline detector analysis on loaded WAV files and save full diagnostic report(s)."
                if batch_mode
                else "Run offline detector analysis on the loaded WAV file and save a full diagnostic report."
            )
            self.playground_analyze_button.setEnabled(has_file and not controls_locked)
        self.playground_preview_button.setEnabled(
            has_file and (not batch_mode) and SOUNDDEVICE_AVAILABLE and not controls_locked
        )
        self.playground_preview_reset_button.setEnabled(can_seek and not controls_locked)
        self.playground_seek_time.setEnabled(can_seek and not controls_locked)
        self.playground_progress.setEnabled(can_seek and not controls_locked)
        if batch_mode:
            self.playground_progress.setToolTip(
                "Batch mode loaded.\n"
                "Markers remain available to analysis, but marker editing and preview seeking are disabled."
            )
        else:
            self.playground_progress.setToolTip(
                "Playback progress for WAV mode.\n"
                "Click the bar to seek preview.\n"
                "Top markers: auto warnings (red=standard path, amber=fast-burst path).\n"
                "Bottom markers: your manual markers (click to remove)."
            )
        self.playground_add_marker_button.setEnabled(
            has_file and (not batch_mode) and not controls_locked and self._playground_is_playing
        )
        self.playground_clear_markers_button.setEnabled(
            has_file and (not batch_mode) and not controls_locked and len(self._playground_current_markers()) > 0
        )
        self.playground_manage_markers_button.setEnabled(
            has_file and (not batch_mode) and not controls_locked
        )
        if self._playground_is_playing:
            self.playground_preview_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))
            self.playground_preview_button.setToolTip("Pause/stop preview playback.")
        else:
            self.playground_preview_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
            self.playground_preview_button.setToolTip("Start preview playback.")
        self.playground_preview_reset_button.setIcon(self.style().standardIcon(QStyle.SP_MediaSkipBackward))
        selected_device = self.selected_combo_device()
        can_start_live = bool(
            SOUNDDEVICE_AVAILABLE
            and not controls_locked
            and not self._playground_is_playing
            and selected_device
            and selected_device.is_monitorable
        )
        self.playground_live_start_button.setEnabled(can_start_live)
        self.playground_live_stop_button.setEnabled(SOUNDDEVICE_AVAILABLE and live_running)
        if not SOUNDDEVICE_AVAILABLE:
            self.playground_live_status.setText("Live report unavailable (sounddevice missing)")
            self._reset_playground_preview_meters()
        self.playground_peak_meter.setEnabled((has_file or live_running) and not analysis_running)
        self.update_playground_marker_status()

    def _smooth_playground_levels(self, peak_dbfs: float, rms_dbfs: float) -> tuple[float, float]:
        if not self.settings.smooth_preview_meter:
            self._playground_display_peak_dbfs = max(-120.0, min(0.0, float(peak_dbfs)))
            self._playground_display_rms_dbfs = max(-120.0, min(0.0, float(rms_dbfs)))
            self._playground_display_last_update_at = time.monotonic()
            return self._playground_display_peak_dbfs, self._playground_display_rms_dbfs

        now = time.monotonic()
        dt = max(0.001, now - self._playground_display_last_update_at)
        self._playground_display_last_update_at = now

        attack_tau = 0.07
        release_tau = 0.24

        def step(current: float, target: float) -> float:
            tau = attack_tau if target > current else release_tau
            alpha = 1.0 - math.exp(-dt / max(0.001, tau))
            value = current + (target - current) * alpha
            return max(-120.0, min(0.0, value))

        self._playground_display_peak_dbfs = step(self._playground_display_peak_dbfs, peak_dbfs)
        self._playground_display_rms_dbfs = step(self._playground_display_rms_dbfs, rms_dbfs)
        return self._playground_display_peak_dbfs, self._playground_display_rms_dbfs

    def _set_playground_preview_meters(self, peak_dbfs: float, rms_dbfs: float, *, force: bool = False) -> None:
        peak_clamped = max(-120.0, min(0.0, float(peak_dbfs)))
        rms_clamped = max(-120.0, min(0.0, float(rms_dbfs)))
        if force:
            self._playground_display_peak_dbfs = peak_clamped
            self._playground_display_rms_dbfs = rms_clamped
            self._playground_display_last_update_at = time.monotonic()
            display_peak = peak_clamped
        else:
            display_peak, _ = self._smooth_playground_levels(peak_clamped, rms_clamped)
        self.playground_peak_meter.set_level_dbfs(display_peak, peak_source=True)

    def _reset_playground_preview_meters(self) -> None:
        self._set_playground_preview_meters(-120.0, -120.0, force=True)

    def _update_playground_preview_meters_from_position(self, current_ms: int) -> None:
        preview_path = self._playground_preview_active_path
        if not preview_path:
            self._reset_playground_preview_meters()
            return
        loaded = self._playground_find_loaded_by_path(preview_path)
        if loaded is None or loaded.sample_rate <= 0:
            self._reset_playground_preview_meters()
            return
        channel_idx = max(0, min(int(self._playground_preview_active_channel_index), loaded.channel_count - 1))
        audio = loaded.samples[:, channel_idx]
        if audio.size <= 0:
            self._reset_playground_preview_meters()
            return
        sample_idx = int(round((max(0, current_ms) / 1000.0) * float(loaded.sample_rate)))
        half_window = max(64, int(round(float(loaded.sample_rate) * 0.06)))
        start = max(0, sample_idx - half_window)
        end = min(int(audio.size), sample_idx + half_window)
        if end <= start:
            self._reset_playground_preview_meters()
            return
        segment = audio[start:end]
        rms = float(np.sqrt(np.mean(segment**2)))
        peak = float(np.max(np.abs(segment))) if int(segment.size) > 0 else 0.0
        rms_dbfs = 20.0 * math.log10(rms + 1e-12)
        peak_dbfs = 20.0 * math.log10(peak + 1e-12)
        self._set_playground_preview_meters(peak_dbfs, rms_dbfs)

    def _format_playground_time_hms(self, position_ms: int) -> str:
        total_seconds = max(0, int(position_ms) // 1000)
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _format_playground_time_hms_ms(self, position_ms: int) -> str:
        total_ms = max(0, int(position_ms))
        total_seconds = total_ms // 1000
        millis = total_ms % 1000
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"

    def _set_playground_seek_time_display(self, position_ms: int) -> None:
        if not hasattr(self, "playground_seek_time"):
            return
        text = self._format_playground_time_hms(position_ms)
        if self.playground_seek_time.text() == text:
            return
        self.playground_seek_time.blockSignals(True)
        self.playground_seek_time.setText(text)
        self.playground_seek_time.blockSignals(False)

    def _parse_playground_seek_time_text(self, text: str) -> int | None:
        cleaned = str(text or "").strip()
        match = re.fullmatch(r"(\d{2}):(\d{2}):(\d{2})", cleaned)
        if not match:
            return None
        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = int(match.group(3))
        if minutes > 59 or seconds > 59:
            return None
        return ((hours * 60 + minutes) * 60 + seconds) * 1000

    def apply_playground_seek_time(self) -> None:
        loaded = self._playground_audio_file
        if loaded is None:
            return
        parsed_ms = self._parse_playground_seek_time_text(self.playground_seek_time.text())
        if parsed_ms is None:
            if self._playground_is_playing:
                elapsed_ms = int(round(max(0.0, time.monotonic() - self._playground_started_at_monotonic) * 1000.0))
                self._set_playground_seek_time_display(elapsed_ms)
            else:
                self._set_playground_seek_time_display(int(self._playground_preview_start_offset_ms))
            return
        self.seek_playground_preview(parsed_ms)

    def reset_playground_preview_position(self) -> None:
        self.seek_playground_preview(0)

    def toggle_playground_preview(self) -> None:
        if self._playground_is_playing:
            self.stop_playground_audio(reset_position=False)
            return
        self.play_playground_audio()

    def play_playground_audio(self) -> None:
        if not SOUNDDEVICE_AVAILABLE:
            QMessageBox.warning(self, "Playback unavailable", "sounddevice is not available.")
            return
        loaded = self._playground_audio_file
        if loaded is None:
            QMessageBox.information(self, "Playground", "Load a WAV file first.")
            return
        channel_idx = max(0, min(self.playground_channel_spin.value() - 1, loaded.channel_count - 1))
        self._play_playground_loaded_file(
            loaded,
            channel_idx,
            start_ms=int(self._playground_preview_start_offset_ms),
            show_error=True,
        )

    def stop_playground_audio(self, *, reset_position: bool = True) -> None:
        paused_position_ms = int(self._playground_preview_start_offset_ms)
        if self._playground_is_playing:
            elapsed = max(0.0, time.monotonic() - self._playground_started_at_monotonic)
            paused_position_ms = int(round(elapsed * 1000.0))
            loaded = None
            if self._playground_preview_active_path:
                loaded = self._playground_find_loaded_by_path(self._playground_preview_active_path)
            if loaded is not None:
                paused_position_ms = max(0, min(paused_position_ms, int(max(0, loaded.duration_ms))))
        if SOUNDDEVICE_AVAILABLE:
            try:
                sd.stop()
            except Exception:
                pass
        self._playground_is_playing = False
        self._playground_preview_active_path = None
        self._playground_preview_active_channel_index = 0
        self.playground_playback_timer.stop()
        if reset_position:
            self._playground_preview_start_offset_ms = 0
            self.playground_progress.set_position_ms(0)
            self._set_playground_seek_time_display(0)
            self._reset_playground_preview_meters()
        else:
            self._playground_preview_start_offset_ms = paused_position_ms
            self.playground_progress.set_position_ms(paused_position_ms)
            self._set_playground_seek_time_display(paused_position_ms)
            self._update_playground_preview_meters_from_position(paused_position_ms)
        self.playground_progress.set_marker_alert(active_marker_ms=None, flash_on=False)
        self.update_playground_controls()

    def refresh_playground_playback_status(self) -> None:
        if not self._playground_is_playing:
            return
        elapsed = max(0.0, time.monotonic() - self._playground_started_at_monotonic)
        current_ms = int(round(elapsed * 1000.0))
        self.playground_progress.set_position_ms(current_ms)
        self._set_playground_seek_time_display(current_ms)
        self._update_playground_preview_meters_from_position(current_ms)
        nearest_marker = None
        nearest_distance = 10_000_000
        for marker_ms in self._playground_current_markers():
            distance = abs(current_ms - marker_ms)
            if distance <= 150 and distance < nearest_distance:
                nearest_distance = distance
                nearest_marker = marker_ms
        flash_on = False
        if nearest_marker is not None:
            self._playground_marker_flash_phase = not self._playground_marker_flash_phase
            flash_on = self._playground_marker_flash_phase
        self.playground_progress.set_marker_alert(active_marker_ms=nearest_marker, flash_on=flash_on)
        if elapsed >= self._playground_play_duration_seconds:
            self.stop_playground_audio()

    def run_playground_analysis(self) -> None:
        if self._playground_live_running:
            QMessageBox.information(self, "Playground", "Stop the live report before running file analysis.")
            return
        if self._playground_analysis_running:
            self.cancel_playground_analysis()
            return
        loaded_files = list(self._playground_loaded_files)
        if not loaded_files:
            QMessageBox.information(self, "Playground", "Load a WAV file first.")
            return

        window_ms = int(self.playground_window_ms_spin.value())
        step_ms = int(self.playground_step_ms_spin.value())
        warmup_ms = int(self.playground_warmup_ms_spin.value())
        channel_idx = max(0, self.playground_channel_spin.value() - 1)
        compare_window_ms, compare_step_ms = self._playground_comparison_timing()
        also_prod_timing = bool(self.playground_also_prod_timing.isChecked())
        run_prod_timing = also_prod_timing and (
            window_ms != compare_window_ms or step_ms != compare_step_ms
        )

        batch_mode = len(loaded_files) > 1
        self.playground_analysis_summary.setPlainText(
            "Running batch analysis..." if batch_mode else "Running analysis..."
        )
        self._playground_analysis_run_id += 1
        run_id = self._playground_analysis_run_id
        self._playground_analysis_cancel_event.clear()
        self._playground_analysis_cancel_requested = False
        self._playground_analysis_running = True
        self.playground_table.setSortingEnabled(False)
        self.update_playground_controls()
        worker_payload = {
            "run_id": run_id,
            "loaded_files": loaded_files,
            "window_ms": window_ms,
            "step_ms": step_ms,
            "warmup_ms": warmup_ms,
            "channel_idx": channel_idx,
            "run_prod_timing": bool(run_prod_timing),
            "compare_window_ms": compare_window_ms,
            "compare_step_ms": compare_step_ms,
            "baseline_profiles": dict(self._playground_baseline_profiles_by_path),
            "markers_by_path": {k: list(v) for k, v in self._playground_markers_by_path.items()},
        }
        self._playground_analysis_thread = threading.Thread(
            target=self._run_playground_analysis_worker,
            args=(worker_payload,),
            name="playground-analysis-worker",
            daemon=True,
        )
        self._playground_analysis_thread.start()

    def cancel_playground_analysis(self) -> None:
        if not self._playground_analysis_running:
            return
        self._playground_analysis_cancel_requested = True
        self._playground_analysis_cancel_event.set()
        self.playground_analysis_summary.setPlainText("Cancelling analysis...")
        self.update_playground_controls()

    def _run_playground_analysis_worker(self, payload: dict[str, object]) -> None:
        try:
            run_id = int(payload.get("run_id", 0))
            loaded_files = list(payload.get("loaded_files", []))
            window_ms = int(payload.get("window_ms", 1000))
            step_ms = int(payload.get("step_ms", 50))
            warmup_ms = int(payload.get("warmup_ms", 700))
            channel_idx = int(payload.get("channel_idx", 0))
            run_prod_timing = bool(payload.get("run_prod_timing", False))
            compare_window_ms = int(payload.get("compare_window_ms", 2000))
            compare_step_ms = int(payload.get("compare_step_ms", 200))
            baseline_profiles = dict(payload.get("baseline_profiles", {}))
            markers_by_path = dict(payload.get("markers_by_path", {}))

            analysis_rows: list[dict[str, object]] = []
            for loaded in loaded_files:
                if self._playground_analysis_cancel_event.is_set():
                    self.signals.playground_analysis_done.emit(
                        {"run_id": run_id, "cancelled": True, "rows": []}
                    )
                    return
                if not isinstance(loaded, LoadedWavFile):
                    continue
                effective_channel_idx = max(0, min(channel_idx, loaded.channel_count - 1))
                result = analyze_wav_file(
                    loaded,
                    self.settings,
                    channel_index=effective_channel_idx,
                    window_ms=window_ms,
                    step_ms=step_ms,
                    warmup_ms=warmup_ms,
                    baseline_profile=baseline_profiles.get(loaded.path),
                    cancel_event=self._playground_analysis_cancel_event,
                )
                prod_result = None
                if run_prod_timing:
                    if self._playground_analysis_cancel_event.is_set():
                        self.signals.playground_analysis_done.emit(
                            {"run_id": run_id, "cancelled": True, "rows": []}
                        )
                        return
                    prod_result = analyze_wav_file(
                        loaded,
                        self.settings,
                        channel_index=effective_channel_idx,
                        window_ms=compare_window_ms,
                        step_ms=compare_step_ms,
                        warmup_ms=warmup_ms,
                        baseline_profile=baseline_profiles.get(loaded.path),
                        cancel_event=self._playground_analysis_cancel_event,
                    )
                inferred = self.infer_expected_outcome_from_filename(loaded.path)
                analysis_rows.append(
                    {
                        "loaded": loaded,
                        "result": result,
                        "prod_result": prod_result,
                        "effective_channel_idx": effective_channel_idx,
                        "inferred_expected": inferred[0] if inferred is not None else None,
                        "inferred_source": inferred[1] if inferred is not None else None,
                        "markers_ms": list(markers_by_path.get(loaded.path, [])),
                    }
                )
            self.signals.playground_analysis_done.emit(
                {"run_id": run_id, "cancelled": False, "rows": analysis_rows}
            )
        except InterruptedError:
            run_id = int(payload.get("run_id", 0))
            self.signals.playground_analysis_done.emit(
                {"run_id": run_id, "cancelled": True, "rows": []}
            )
        except Exception as exc:
            self.signals.playground_analysis_failed.emit(str(exc))

    def _on_playground_analysis_failed(self, message: str) -> None:
        self._playground_analysis_running = False
        self._playground_analysis_thread = None
        self._playground_analysis_cancel_event.clear()
        self._playground_analysis_cancel_requested = False
        self.update_playground_controls()
        QMessageBox.warning(self, "Analysis failed", message)

    def _on_playground_analysis_done(self, analysis_rows_obj: object) -> None:
        run_id = self._playground_analysis_run_id
        cancelled = False
        if isinstance(analysis_rows_obj, dict):
            run_id = int(analysis_rows_obj.get("run_id", self._playground_analysis_run_id))
            cancelled = bool(analysis_rows_obj.get("cancelled", False))
            analysis_rows = list(analysis_rows_obj.get("rows", []))
        else:
            analysis_rows = list(analysis_rows_obj) if isinstance(analysis_rows_obj, list) else []
        if run_id != self._playground_analysis_run_id:
            return
        self._playground_analysis_running = False
        self._playground_analysis_thread = None
        self._playground_analysis_cancel_event.clear()
        self._playground_analysis_cancel_requested = False
        self.update_playground_controls()
        if cancelled:
            self.playground_analysis_summary.setPlainText("Analysis canceled. No reports created.")
            return
        if not analysis_rows:
            QMessageBox.warning(self, "Analysis failed", "No analysis rows were produced.")
            return
        if len(analysis_rows) > 1:
            self.finalize_batch_playground_analysis(
                analysis_rows,
                allow_preview=bool(self.playground_preview_on_done.isChecked()),
            )
            return

        row = analysis_rows[0]
        result = row["result"]
        assert result is not None
        inferred_expected = row["inferred_expected"]
        inferred_source = row["inferred_source"]
        marker_inferred = self.infer_expected_outcome_from_markers(list(row.get("markers_ms", [])))
        if marker_inferred is not None:
            inferred_expected, inferred_source = marker_inferred
        if inferred_expected is None:
            expected_glitch = self.prompt_playground_expected_outcome(
                allow_preview=bool(self.playground_preview_on_done.isChecked())
            )
        else:
            expected_glitch = bool(inferred_expected)
            if bool(self.playground_preview_on_done.isChecked()) and inferred_source != "markers":
                self._play_playground_loaded_file(row["loaded"], int(row["effective_channel_idx"]))
            if inferred_source is not None:
                self.append_console(
                    f"Playground expected outcome auto-set from "
                    f"{'marker(s)' if inferred_source == 'markers' else 'filename tag'}: "
                    f"{'glitch' if expected_glitch else 'clean'} ({inferred_source})"
                )

        report_stem = Path(result.file.path).stem
        self.render_playground_result(
            result,
            expected_glitch=expected_glitch,
            report_stem=report_stem,
            source_label="file",
            markers_ms=list(row.get("markers_ms", [])),
            update_ui=True,
        )
        prod_result = row["prod_result"]
        if prod_result is not None:
            prod_report_path, _, _ = self.render_playground_result(
                prod_result,
                expected_glitch=expected_glitch,
                report_stem=report_stem,
                source_label="file-legacy",
                markers_ms=list(row.get("markers_ms", [])),
                record_warning_markers=False,
                update_ui=False,
            )
            self.playground_analysis_summary.setPlainText(
                f"{self.playground_analysis_summary.toPlainText()} | Legacy report: {prod_report_path}"
            )

    def _play_playground_loaded_file(
        self,
        loaded: LoadedWavFile,
        channel_idx: int,
        *,
        start_ms: int = 0,
        show_error: bool = False,
    ) -> bool:
        if not SOUNDDEVICE_AVAILABLE:
            return False
        effective_channel_idx = max(0, min(int(channel_idx), loaded.channel_count - 1))
        audio = loaded.samples[:, effective_channel_idx]
        if audio.size <= 0:
            return False
        clamped_start_ms = max(0, min(int(start_ms), int(max(0, loaded.duration_ms))))
        start_sample = int(round((clamped_start_ms / 1000.0) * float(loaded.sample_rate)))
        start_sample = max(0, min(start_sample, int(audio.shape[0])))
        playback_audio = audio[start_sample:]
        if playback_audio.size <= 0:
            if int(audio.shape[0]) <= 0:
                return False
            start_sample = int(audio.shape[0]) - 1
            clamped_start_ms = int(round((start_sample / float(loaded.sample_rate)) * 1000.0))
            playback_audio = audio[start_sample:]
        if SOUNDDEVICE_AVAILABLE:
            try:
                sd.stop()
            except Exception:
                pass
        try:
            sd.play(playback_audio, samplerate=loaded.sample_rate, blocking=False)
        except Exception as exc:
            self._playground_is_playing = False
            self.playground_playback_timer.stop()
            self.update_playground_controls()
            if show_error:
                QMessageBox.warning(self, "Playback failed", str(exc))
            return False
        self._playground_is_playing = True
        self._playground_preview_active_path = loaded.path
        self._playground_preview_active_channel_index = effective_channel_idx
        self._playground_preview_start_offset_ms = clamped_start_ms
        self._playground_started_at_monotonic = time.monotonic() - (clamped_start_ms / 1000.0)
        self._playground_play_duration_seconds = max(0.001, loaded.duration_ms / 1000.0)
        self._playground_marker_flash_phase = False
        self._sync_playground_progress_for_loaded(loaded)
        self.playground_progress.set_position_ms(clamped_start_ms)
        self._set_playground_seek_time_display(clamped_start_ms)
        self.playground_progress.set_marker_alert(active_marker_ms=None, flash_on=False)
        self._update_playground_preview_meters_from_position(clamped_start_ms)
        self.playground_playback_timer.start(self._preview_timer_interval_ms())
        self.update_playground_controls()
        return True

    def seek_playground_preview(self, position_ms: int) -> None:
        loaded = None
        effective_channel_idx = 0
        if self._playground_is_playing and self._playground_preview_active_path:
            loaded = self._playground_find_loaded_by_path(self._playground_preview_active_path)
            effective_channel_idx = int(self._playground_preview_active_channel_index)
        if loaded is None:
            loaded = self._playground_audio_file
            if loaded is None:
                return
            effective_channel_idx = max(0, min(self.playground_channel_spin.value() - 1, loaded.channel_count - 1))
        clamped_ms = max(0, min(int(position_ms), int(max(0, loaded.duration_ms))))
        self._playground_preview_start_offset_ms = clamped_ms
        self.playground_progress.set_position_ms(clamped_ms)
        self._set_playground_seek_time_display(clamped_ms)
        self.playground_progress.set_marker_alert(active_marker_ms=None, flash_on=False)
        self._update_playground_preview_meters_from_position(clamped_ms)
        if self._playground_is_playing:
            self._play_playground_loaded_file(
                loaded,
                effective_channel_idx,
                start_ms=clamped_ms,
            )

    def toggle_playground_loaded_file_preview(self, loaded: LoadedWavFile, channel_idx: int) -> None:
        effective_channel_idx = max(0, min(int(channel_idx), loaded.channel_count - 1))
        if (
            self._playground_is_playing
            and self._playground_preview_active_path == loaded.path
            and self._playground_preview_active_channel_index == effective_channel_idx
        ):
            self.stop_playground_audio()
            return
        self._play_playground_loaded_file(loaded, effective_channel_idx)

    def finalize_batch_playground_analysis(
        self,
        analysis_rows: list[dict[str, object]],
        *,
        allow_preview: bool,
    ) -> None:
        if not analysis_rows:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Finalize Batch Outcomes")
        dialog.setModal(True)
        dialog.resize(980, 520)
        layout = QVBoxLayout(dialog)
        layout.addWidget(
            QLabel(
                "Batch analysis finished. Select expected outcomes for any unlabeled files, "
                "then click Finalize Reports."
            )
        )

        scroll = QScrollArea(dialog)
        scroll.setWidgetResizable(True)
        container = QWidget()
        grid = QGridLayout(container)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setAlignment(Qt.AlignTop)
        grid.addWidget(QLabel("File"), 0, 0)
        grid.addWidget(QLabel("Expected"), 0, 1)
        grid.addWidget(QLabel("Preview"), 0, 2)

        pending_selectors: list[tuple[str, QComboBox]] = []
        preview_rows: list[tuple[QPushButton, LoadedWavFile, int]] = []
        for idx, row in enumerate(analysis_rows, start=1):
            loaded = row["loaded"]
            assert isinstance(loaded, LoadedWavFile)
            file_name = Path(loaded.path).name
            file_label = QLabel(file_name)
            file_label.setToolTip(loaded.path)
            file_label.setWordWrap(True)
            grid.addWidget(file_label, idx, 0)

            inferred_expected = row["inferred_expected"]
            inferred_source = row["inferred_source"]
            marker_inferred = self.infer_expected_outcome_from_markers(list(row.get("markers_ms", [])))
            if marker_inferred is not None:
                inferred_expected, inferred_source = marker_inferred
                row["inferred_expected"] = inferred_expected
                row["inferred_source"] = inferred_source
            if inferred_expected is None:
                selector = QComboBox()
                selector.addItem("Choose...", None)
                selector.addItem("No glitch detected", False)
                selector.addItem("Glitch detected", True)
                grid.addWidget(selector, idx, 1)
                pending_selectors.append((loaded.path, selector))
            else:
                expected_text = "Glitch detected" if bool(inferred_expected) else "No glitch detected"
                auto_label = QLabel(f"Auto ({inferred_source}): {expected_text}")
                grid.addWidget(auto_label, idx, 1)
                self.append_console(
                    f"Batch expected outcome auto-set from "
                    f"{'marker(s)' if inferred_source == 'markers' else 'filename tag'}: "
                    f"{'glitch' if bool(inferred_expected) else 'clean'} "
                    f"({inferred_source}) for {file_name}"
                )

            effective_channel_idx = int(row["effective_channel_idx"])
            preview_button = QPushButton("Preview")
            preview_rows.append((preview_button, loaded, effective_channel_idx))
            grid.addWidget(preview_button, idx, 2)

        grid.setRowStretch(len(analysis_rows) + 1, 1)

        def refresh_preview_buttons() -> None:
            for button, loaded, effective_channel_idx in preview_rows:
                is_active = (
                    self._playground_is_playing
                    and self._playground_preview_active_path == loaded.path
                    and self._playground_preview_active_channel_index == effective_channel_idx
                )
                button.setText("Stop" if is_active else "Preview")

        for preview_button, loaded, effective_channel_idx in preview_rows:
            preview_button.clicked.connect(
                lambda _checked=False, lf=loaded, cidx=effective_channel_idx: (
                    self.toggle_playground_loaded_file_preview(lf, cidx),
                    refresh_preview_buttons(),
                )
            )

        scroll.setWidget(container)
        layout.addWidget(scroll, stretch=1)

        button_box = QDialogButtonBox(dialog)
        finalize_btn = button_box.addButton("Finalize Reports", QDialogButtonBox.AcceptRole)
        cancel_btn = button_box.addButton(QDialogButtonBox.Cancel)
        layout.addWidget(button_box)

        def finalize_clicked() -> None:
            for loaded_path, selector in pending_selectors:
                value = selector.currentData()
                if value is None:
                    QMessageBox.warning(
                        dialog,
                        "Expected outcomes incomplete",
                        f"There are still outcomes to identify. Missing: {Path(loaded_path).name}",
                    )
                    return
            for row in analysis_rows:
                inferred_expected = row["inferred_expected"]
                if inferred_expected is not None:
                    row["expected_glitch"] = bool(inferred_expected)
                    continue
                loaded = row["loaded"]
                assert isinstance(loaded, LoadedWavFile)
                chosen = None
                for loaded_path, selector in pending_selectors:
                    if loaded_path == loaded.path:
                        chosen = selector.currentData()
                        break
                row["expected_glitch"] = bool(chosen)
            dialog.accept()

        finalize_btn.clicked.connect(finalize_clicked)
        cancel_btn.clicked.connect(lambda: dialog.reject())
        dialog.finished.connect(lambda _code: self.stop_playground_audio())
        dialog.finished.connect(lambda _code: refresh_preview_buttons())

        if allow_preview and SOUNDDEVICE_AVAILABLE:
            first = analysis_rows[0]
            loaded = first["loaded"]
            assert isinstance(loaded, LoadedWavFile)
            self._play_playground_loaded_file(loaded, int(first["effective_channel_idx"]))
            refresh_preview_buttons()

        if dialog.exec() != QDialog.Accepted:
            self.playground_analysis_summary.setPlainText("Batch analysis canceled before report finalization.")
            return

        primary_report_paths: list[str] = []
        prod_report_paths: list[str] = []
        true_pos = 0
        true_neg = 0
        false_pos = 0
        false_neg = 0
        first_rendered = False
        for row in analysis_rows:
            expected_glitch = bool(row.get("expected_glitch", False))
            result = row["result"]
            assert result is not None
            report_stem = Path(result.file.path).stem
            report_path, eval_label, _ = self.render_playground_result(
                result,
                expected_glitch=expected_glitch,
                report_stem=report_stem,
                source_label="batch-file",
                markers_ms=list(row.get("markers_ms", [])),
                update_ui=not first_rendered,
            )
            first_rendered = True
            primary_report_paths.append(str(report_path))
            if eval_label == "TP":
                true_pos += 1
            elif eval_label == "TN":
                true_neg += 1
            elif eval_label == "FP":
                false_pos += 1
            elif eval_label == "FN":
                false_neg += 1

            prod_result = row["prod_result"]
            if prod_result is not None:
                prod_report_path, _, _ = self.render_playground_result(
                    prod_result,
                    expected_glitch=expected_glitch,
                    report_stem=report_stem,
                    source_label="batch-file-legacy",
                    markers_ms=list(row.get("markers_ms", [])),
                    record_warning_markers=False,
                    update_ui=False,
                )
                prod_report_paths.append(str(prod_report_path))

        summary = (
            f"Batch complete: {len(analysis_rows)} files | "
            f"TP: {true_pos} TN: {true_neg} FP: {false_pos} FN: {false_neg} | "
            f"Reports: {len(primary_report_paths)}"
        )
        if prod_report_paths:
            summary = f"{summary} | Legacy reports: {len(prod_report_paths)}"
        self.playground_analysis_summary.setPlainText(summary)

    def start_live_playground_report(self) -> None:
        if not SOUNDDEVICE_AVAILABLE:
            QMessageBox.warning(self, "Live report unavailable", "sounddevice is not available.")
            return
        if self._playground_live_running:
            return
        if self._playground_is_playing:
            self.stop_playground_audio()
        selected_device = self.selected_combo_device()
        if selected_device is None or not selected_device.is_monitorable:
            QMessageBox.warning(self, "Live report", "Select a monitorable input/capture device first.")
            return

        self._playground_live_paused_monitoring = bool(self.runtime.is_running)
        self._playground_live_baseline_profile = None
        if self._playground_live_paused_monitoring:
            self._playground_live_baseline_profile = self._snapshot_runtime_baseline_profile()
            self.stop_monitoring()
            self.append_console("Main monitoring paused for playground live recording.")

        channel_index = self.channel_combo.currentData()
        channel_idx = int(channel_index if channel_index is not None else self.settings.selected_channel_index)
        channel_idx = max(0, channel_idx)
        channels = channel_idx + 1
        sample_rate = int(round(float(selected_device.default_samplerate or 44100)))

        with self._playground_live_lock:
            self._playground_live_chunks = []
        self._playground_live_peak_dbfs = -120.0
        self._playground_live_rms_dbfs = -120.0
        self._reset_playground_preview_meters()
        self._playground_live_sample_rate = sample_rate
        self._playground_live_channel_index = channel_idx
        self._playground_live_started_at_monotonic = time.monotonic()

        try:
            self._playground_live_stream = sd.InputStream(
                device=selected_device.portaudio_index,
                samplerate=sample_rate,
                channels=channels,
                blocksize=1024,
                callback=self._playground_live_callback,
            )
            self._playground_live_stream.start()
        except Exception as exc:
            self._playground_live_stream = None
            self._resume_main_monitoring_after_live_capture()
            QMessageBox.warning(self, "Live report start failed", str(exc))
            return

        self._playground_live_running = True
        self.playground_live_timer.start(self._preview_timer_interval_ms())
        self.playground_live_status.setText("Recording live...")
        self.append_console(
            f"Playground live report started on {selected_device.full_label} "
            f"(channel {channel_idx + 1}, {sample_rate} Hz)"
        )
        self.update_playground_controls()

    def _playground_live_callback(self, indata, frames, time_info, status) -> None:
        if not self._playground_live_running:
            return
        if status:
            return
        try:
            if indata.ndim > 1:
                idx = min(self._playground_live_channel_index, indata.shape[1] - 1)
                audio_data = indata[:, idx]
            else:
                audio_data = indata
            chunk = np.array(audio_data, dtype=np.float32, copy=True)
            if int(chunk.size) > 0:
                rms = float(np.sqrt(np.mean(chunk**2)))
                peak = float(np.max(np.abs(chunk)))
                rms_dbfs = max(-120.0, min(0.0, 20.0 * math.log10(rms + 1e-12)))
                peak_dbfs = max(-120.0, min(0.0, 20.0 * math.log10(peak + 1e-12)))
            else:
                rms_dbfs = -120.0
                peak_dbfs = -120.0
            with self._playground_live_lock:
                self._playground_live_chunks.append(chunk)
                self._playground_live_peak_dbfs = peak_dbfs
                self._playground_live_rms_dbfs = rms_dbfs
        except Exception:
            return

    def refresh_live_playground_status(self) -> None:
        if not self._playground_live_running:
            return
        elapsed = max(0.0, time.monotonic() - self._playground_live_started_at_monotonic)
        self.playground_live_status.setText(f"Recording live... {elapsed:.1f}s")
        with self._playground_live_lock:
            peak_dbfs = float(self._playground_live_peak_dbfs)
            rms_dbfs = float(self._playground_live_rms_dbfs)
        self._set_playground_preview_meters(peak_dbfs, rms_dbfs)

    def stop_live_playground_report(self, *, save_report: bool = True, resume_main_monitoring: bool = True) -> None:
        if not self._playground_live_running:
            return
        self._playground_live_running = False
        self.playground_live_timer.stop()
        stream = self._playground_live_stream
        self._playground_live_stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

        with self._playground_live_lock:
            chunks = list(self._playground_live_chunks)
            self._playground_live_chunks = []
            self._playground_live_peak_dbfs = -120.0
            self._playground_live_rms_dbfs = -120.0
        self.update_playground_controls()
        self.playground_live_status.setText("Live report idle")
        self._reset_playground_preview_meters()

        if not save_report:
            if resume_main_monitoring:
                self._resume_main_monitoring_after_live_capture()
            return

        if not chunks:
            if resume_main_monitoring:
                self._resume_main_monitoring_after_live_capture()
            QMessageBox.information(self, "Live report", "No audio captured.")
            return

        captured = np.concatenate(chunks).astype(np.float32, copy=False)
        if captured.size == 0:
            if resume_main_monitoring:
                self._resume_main_monitoring_after_live_capture()
            QMessageBox.information(self, "Live report", "No audio captured.")
            return

        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"live_capture_{timestamp}.wav"
            wav_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Live Recording WAV",
                default_name,
                "WAV files (*.wav);;All files (*)",
            )
            if not wav_path:
                self.append_console("Live recording canceled before save.")
                return
            if not str(wav_path).lower().endswith(".wav"):
                wav_path = f"{wav_path}.wav"

            saved_wav = write_mono_wav_file(
                wav_path,
                captured,
                int(self._playground_live_sample_rate or 44100),
            )
            baseline_payload = self._playground_live_baseline_profile
            baseline_sidecar = None
            if isinstance(baseline_payload, dict):
                baseline_sidecar = save_baseline_sidecar(saved_wav, baseline_payload)
            self.append_console(f"Live recording saved: {saved_wav}")
            if baseline_sidecar is not None:
                self.append_console(f"Live baseline profile saved: {baseline_sidecar}")
            self.load_playground_files([str(saved_wav)])
            analyze_now = QMessageBox.question(
                self,
                "Analyze Live Recording",
                "Live recording and baseline profile saved.\n\nAnalyze this new recording now and generate a report?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if analyze_now == QMessageBox.Yes:
                self.playground_analysis_summary.setPlainText(
                    "Live recording saved. Starting analysis..."
                )
                QTimer.singleShot(0, self.run_playground_analysis)
            else:
                self.playground_analysis_summary.setPlainText(
                    "Live recording saved. Add markers if needed, then run Analyze File."
                )
        except Exception as exc:
            QMessageBox.warning(self, "Live report save failed", str(exc))
        finally:
            self._playground_live_baseline_profile = None
            if resume_main_monitoring:
                self._resume_main_monitoring_after_live_capture()

    def infer_expected_outcome_from_filename(self, path_text: str) -> tuple[bool, str] | None:
        filename = Path(path_text).name
        lowered = filename.lower()

        if re.search(r"\[(?:\s*no[\s_-]*glitch\s*)\]", lowered):
            return False, "[no glitch]"
        if re.search(r"\[(?:\s*continuous[\s_-]*glitch(?:y)?\s*)\]", lowered):
            return True, "[continuous glitchy]"
        if re.search(r"\[(?:\s*glitch(?:y)?\s*)\]", lowered):
            return True, "[glitch]"
        return None

    def infer_expected_outcome_from_markers(self, markers_ms: list[int] | None) -> tuple[bool, str] | None:
        if not markers_ms:
            return None
        return True, "markers"

    def resolve_playground_expected_outcome(
        self,
        file_path: str,
        *,
        allow_preview: bool,
    ) -> tuple[bool, str | None]:
        inferred = self.infer_expected_outcome_from_filename(file_path)
        if inferred is not None:
            if allow_preview and SOUNDDEVICE_AVAILABLE and self._playground_audio_file is not None:
                self.stop_playground_audio()
                self.play_playground_audio()
            return inferred[0], inferred[1]
        return self.prompt_playground_expected_outcome(allow_preview=allow_preview), None

    def prompt_playground_expected_outcome(self, *, allow_preview: bool) -> bool:
        started_preview = False
        if allow_preview and SOUNDDEVICE_AVAILABLE and self._playground_audio_file is not None:
            self.stop_playground_audio()
            self.play_playground_audio()
            started_preview = self._playground_is_playing

        box = QMessageBox(self)
        box.setWindowTitle("Expected Outcome")
        box.setIcon(QMessageBox.Question)
        box.setText("Analysis has finished. What is the expected output?")
        no_btn = box.addButton("No glitch detected", QMessageBox.AcceptRole)
        yes_btn = box.addButton("Glitch detected", QMessageBox.AcceptRole)
        box.exec()
        chosen = box.clickedButton()

        if started_preview and self._playground_is_playing:
            self.stop_playground_audio()

        return bool(chosen == yes_btn)

    def render_playground_result(
        self,
        result,
        *,
        expected_glitch: bool,
        report_stem: str,
        source_label: str,
        markers_ms: list[int] | None = None,
        record_warning_markers: bool = True,
        update_ui: bool = True,
    ) -> tuple[Path, str, bool]:
        rows = result.rows
        if record_warning_markers:
            standard_warning_markers, fast_warning_markers = self._derive_playground_warning_markers(result)
            self._set_playground_warning_markers(
                result.file.path,
                standard_markers_ms=standard_warning_markers,
                fast_markers_ms=fast_warning_markers,
            )
            manual_markers = (
                list(markers_ms)
                if markers_ms is not None
                else list(self._playground_markers_by_path.get(result.file.path, []))
            )
            warning_payload = self._playground_warning_markers_by_path.get(result.file.path, {})
            user_details = self._playground_user_marker_details_by_path.get(result.file.path, {})
            detected_reviews = self._playground_detected_marker_reviews_by_path.get(
                result.file.path, {"standard": {}, "fast": {}}
            )
            save_marker_sidecar_payload(
                result.file,
                markers_ms=manual_markers,
                detected_standard_ms=list(warning_payload.get("standard", [])),
                detected_fast_ms=list(warning_payload.get("fast", [])),
                user_marker_details=dict(user_details if isinstance(user_details, dict) else {}),
                detected_marker_reviews=dict(
                    detected_reviews if isinstance(detected_reviews, dict) else {"standard": {}, "fast": {}}
                ),
            )
        if update_ui:
            self.playground_table.setRowCount(len(rows))
            for row_index, row in enumerate(rows):
                values = [
                    str(row.index),
                    str(row.start_ms),
                    str(row.end_ms),
                    f"{row.rms_dbfs:.2f}",
                    f"{row.confidence_pct:.1f}",
                    "Y" if row.high_confidence else "",
                    "Y" if row.primary_hit else "",
                    "Y" if row.deduped_detection else "",
                    "Y" if row.suppressed_by_warmup else "",
                    row.methods,
                    f"{row.silence_ratio:.3f}",
                    str(row.gap_count),
                    f"{row.max_gap_ms:.1f}",
                    f"{row.envelope_score:.3f}",
                    f"{row.modulation_strength:.3f}",
                    f"{row.modulation_freq_hz:.2f}",
                    f"{row.modulation_depth:.3f}",
                    f"{row.modulation_peak_concentration:.3f}",
                    row.reasons,
                ]
                for col, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    self.playground_table.setItem(row_index, col, item)

            self.playground_table.resizeColumnsToContents()
            self.playground_table.resizeRowsToContents()
            self.update_playground_table_height()
        report_path = write_compact_report(
            result,
            self.settings,
            reports_dir=Path.cwd() / "Reports",
            expected_glitch=expected_glitch,
            report_stem=report_stem,
            markers_ms=markers_ms,
            marker_window_ms=int(self.playground_marker_match_ms_spin.value()),
            marker_latency_ms=int(self.playground_marker_latency_ms_spin.value()),
        )
        detected_glitch = result.deduped_detection_count > 0
        if expected_glitch and detected_glitch:
            eval_label = "TP"
        elif (not expected_glitch) and (not detected_glitch):
            eval_label = "TN"
        elif (not expected_glitch) and detected_glitch:
            eval_label = "FP"
        else:
            eval_label = "FN"
        if update_ui:
            self.playground_analysis_summary.setPlainText(
                f"Source: {source_label} | Windows: {len(rows)} | High-conf windows: {result.high_confidence_count} | "
                f"Dedup detections: {result.deduped_detection_count} | "
                f"Warm-up suppressed: {result.warmup_suppressed_count} | "
                f"Max conf: {result.max_confidence_pct:.1f}% | Avg conf: {result.average_confidence_pct:.1f}% | "
                f"Baseline: {result.baseline_source} | Outcome: {eval_label} | Report: {report_path}"
            )
        self.append_console(
            f"Playground {source_label} analysis complete: {result.file.path} "
            f"(channel {result.channel_index + 1}, window={result.window_ms}ms, step={result.step_ms}ms)"
        )
        self.append_console(
            f"Playground expectation check: expected={'glitch' if expected_glitch else 'clean'}, "
            f"detected={'glitch' if detected_glitch else 'clean'} ({eval_label})"
        )
        self.append_console(f"Playground report saved: {report_path}")
        return report_path, eval_label, detected_glitch

    def save_templates(self) -> None:
        templates = collect_templates_from_controls(self)
        errors = templates.validate_all()
        if errors:
            QMessageBox.warning(self, "Template validation failed", "\n".join(errors))
            return
        self.settings.alert_templates = templates
        rebuild_template = self.template_rebuild_response.text().strip()
        self.settings.chat_commands.rebuild_response_template = (
            rebuild_template or "Rebuilding baseline profile."
        )
        rebuild_done_template = self.template_rebuild_completed_response.text().strip()
        self.settings.chat_commands.rebuild_completed_response_template = (
            rebuild_done_template or "Baseline profile created."
        )
        save_settings(self.settings)
        self.update_command_service()
        self.append_console("Response templates saved.")

    def preview_templates(self) -> None:
        preview_text, _ = build_preview_text(self)
        self.template_preview.setPlainText(preview_text)

    def reset_template_to_default(self, template_key: str) -> None:
        reset_template_to_default_controller(self, template_key)

    def copy_template_token(self, token: str) -> None:
        QApplication.clipboard().setText(token)
        self.append_console(f"Copied token {token}")

    def save_all_settings(self) -> None:
        save_all_settings_service(self)

    def update_obs_bundle_network_notice(self) -> None:
        update_obs_bundle_network_notice_controller(self)

    def save_obs_settings(self) -> None:
        collect_obs_from_controls_controller(self)
        save_settings(self.settings)
        self.append_console("WebSocket settings saved.")
        self.update_obs_controls_enabled()

    def handle_tab_changed(self, new_index: int) -> None:
        handle_tab_changed_service(self, new_index, self._confirm_save_prompt)

    def _confirm_save_prompt(self, title: str, message: str) -> bool:
        answer = QMessageBox.question(
            self,
            title,
            message,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        return bool(answer == QMessageBox.Yes)

    def set_obs_status(self, label: str, color_hex: str) -> None:
        self.obs_status.setText(label)
        self.obs_status.setStyleSheet(f"color: {color_hex}; font-weight: 700;")
        self.obs_badge_presenter.apply(label, color_hex)

    def start_obs_auto_connect(self) -> None:
        start_obs_auto_connect_service(self, max_attempts=OBS_AUTO_CONNECT_MAX_ATTEMPTS)

    def attempt_obs_auto_connect(self) -> None:
        attempt_obs_auto_connect_service(self, max_attempts=OBS_AUTO_CONNECT_MAX_ATTEMPTS)

    def cancel_obs_auto_connect_retry(self) -> None:
        self._obs_auto_connect_retry_timer.stop()
        self._obs_auto_connect_attempt = 0

    def connect_obs(self) -> None:
        connect_obs_service(self)

    def test_obs_connection(self) -> None:
        test_obs_connection_service(self)

    def disconnect_obs(self) -> None:
        disconnect_obs_service(self)

    def refresh_obs_scenes(self) -> None:
        selected_before = self.obs_target_scene.currentText().strip() or self.settings.obs_websocket.target_scene
        watched_before = (
            self.obs_baseline_scene.currentText().strip()
            or self.settings.obs_websocket.baseline_rebuild_scene
            or "Any Scene"
        )
        self.obs_target_scene.blockSignals(True)
        self.obs_baseline_scene.blockSignals(True)
        self.obs_target_scene.clear()
        self.obs_target_scene.addItem("All Scenes")
        self.obs_baseline_scene.clear()
        self.obs_baseline_scene.addItem("Any Scene")
        scenes = self.obs_service.list_scenes()
        if scenes:
            self.obs_target_scene.addItems(scenes)
            self.obs_baseline_scene.addItems(scenes)
            idx = self.obs_target_scene.findText(selected_before)
            self.obs_target_scene.setCurrentIndex(0 if idx < 0 else idx)
            watched_idx = self.obs_baseline_scene.findText(watched_before)
            self.obs_baseline_scene.setCurrentIndex(0 if watched_idx < 0 else watched_idx)
        else:
            if watched_before and watched_before not in {"Any Scene", ""}:
                self.obs_baseline_scene.addItem(watched_before)
                self.obs_baseline_scene.setCurrentIndex(self.obs_baseline_scene.count() - 1)
        self.obs_target_scene.blockSignals(False)
        self.obs_baseline_scene.blockSignals(False)

    def refresh_obs_sources(self) -> None:
        selected_before = self.obs_target_source.currentText().strip() or self.settings.obs_websocket.target_source
        selected_scene = self.obs_target_scene.currentText().strip()
        self.refresh_obs_scenes()
        self.obs_target_source.blockSignals(True)
        self.obs_target_source.clear()
        sources = self.obs_service.list_sources()
        if sources:
            self.obs_target_source.addItems(sources)
            idx = self.obs_target_source.findText(selected_before)
            self.obs_target_source.setCurrentIndex(max(0, idx))
            self.set_obs_status("Connected", "#3fcf5e")
            if selected_before and idx < 0:
                self.append_console(f"Saved OBS source '{selected_before}' no longer exists. Select a new source.")
        else:
            if selected_before:
                self.obs_target_source.addItem(selected_before)
                self.obs_target_source.setCurrentIndex(0)
        if selected_scene and selected_scene != "All Scenes" and self.obs_target_scene.findText(selected_scene) < 0:
            self.append_console(f"Saved OBS scene '{selected_scene}' no longer exists. Using scene-agnostic mode.")
        self.obs_target_source.blockSignals(False)
        self.update_obs_controls_enabled()

    def refresh_obs_source_now(self) -> None:
        refresh_obs_source_now_service(self)

    def queue_obs_refresh_request(self, source: str, action: str = "refresh") -> None:
        queue_obs_refresh_request_service(self, source=source, action=action)

    def obs_target_sources(self) -> list[str]:
        return list(self._obs_target_sources)

    def set_obs_target_sources(self, sources: list[str]) -> None:
        normalized: list[str] = []
        for value in sources:
            source = str(value or "").strip()
            if source and source not in normalized:
                normalized.append(source)
        self._obs_target_sources = normalized
        if hasattr(self, "obs_target_badges_layout"):
            while self.obs_target_badges_layout.count():
                item = self.obs_target_badges_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
            for source in self._obs_target_sources:
                badge = QWidget()
                badge.setStyleSheet("background:#4d4d4d; border:1px solid #6a6a6a; border-radius:10px;")
                badge_layout = QHBoxLayout(badge)
                badge_layout.setContentsMargins(8, 2, 4, 2)
                badge_layout.setSpacing(6)
                label = QLabel(source)
                remove_button = QPushButton("x")
                remove_button.setFixedWidth(22)
                remove_button.clicked.connect(lambda _checked=False, s=source: self.remove_obs_target_source(s))
                badge_layout.addWidget(label)
                badge_layout.addWidget(remove_button)
                self.obs_target_badges_layout.addWidget(badge)
            self.obs_target_badges_layout.addStretch(1)
        self.update_obs_controls_enabled()

    def add_obs_target_source_from_combo(self) -> None:
        source = self.obs_target_source.currentText().strip()
        if not source:
            self._show_obs_source_required_message()
            return
        sources = self.obs_target_sources()
        if source not in sources:
            sources.append(source)
            self.set_obs_target_sources(sources)

    def remove_obs_target_source(self, source: str) -> None:
        self.set_obs_target_sources([value for value in self._obs_target_sources if value != source])

    def _show_obs_disabled_message(self) -> None:
        QMessageBox.information(self, "OBS WebSocket Disabled", "Enable OBS WebSocket integration first.")

    def _show_obs_source_required_message(self) -> None:
        QMessageBox.warning(self, "No Source Selected", "Choose at least one OBS target source first.")

    def set_obs_busy(self, busy: bool) -> None:
        self.obs_connect_button.setEnabled(not busy)
        self.obs_disconnect_button.setEnabled(not busy)
        self.obs_test_button.setEnabled(not busy)
        self.obs_refresh_now_button.setEnabled(not busy and bool(self.obs_target_sources()))
        self.obs_refresh_sources_button.setEnabled(not busy)
        self.obs_refresh_scenes_button.setEnabled(not busy)
        self.obs_add_target_button.setEnabled(not busy and bool(self.obs_target_source.currentText().strip()))

    def update_obs_controls_enabled(self) -> None:
        enabled = self.obs_enabled.isChecked()
        if not enabled:
            self.cancel_obs_auto_connect_retry()
            self._reset_obs_scene_watch_state()
        if not enabled and self.obs_service.is_connected:
            self.obs_service.disconnect()
            self.append_console("OBS WebSocket integration disabled: disconnected existing OBS session.")
        widgets = (
            self.obs_host,
            self.obs_port,
            self.obs_password,
            self.obs_connect_button,
            self.obs_disconnect_button,
            self.obs_test_button,
            self.obs_target_source,
            self.obs_add_target_button,
            self.obs_target_scene,
            self.obs_refresh_sources_button,
            self.obs_refresh_scenes_button,
            self.obs_refresh_now_button,
            self.obs_auto_refresh_enabled,
            self.obs_auto_refresh_min_severity,
            self.obs_auto_refresh_cooldown_sec,
            self.obs_refresh_off_on_delay_ms,
            self.obs_baseline_rebuild_enabled,
            self.obs_baseline_scene,
            self.obs_baseline_min_dwell_sec,
            self.obs_baseline_exit_delay_sec,
            self.obs_baseline_cooldown_sec,
            self.obs_save_button,
        )
        for widget in widgets:
            widget.setEnabled(enabled)
        if not enabled:
            self.set_obs_status("Disabled", "#8f8f8f")
            return
        if self.obs_service.is_connected:
            self.set_obs_status("Connected", "#3fcf5e")
        else:
            self.set_obs_status("Disconnected", "#ff9c4a")
        # Refresh button should require a selected source.
        if enabled:
            self.obs_refresh_now_button.setEnabled(bool(self.obs_target_sources()))
            self.obs_add_target_button.setEnabled(bool(self.obs_target_source.currentText().strip()))

    def _reset_obs_scene_watch_state(self) -> None:
        self._obs_scene_watch_last_scene = ""
        self._obs_scene_watch_entered_at = 0.0
        self._obs_scene_watch_pending_rebuild_at = 0.0
        self._obs_scene_watch_pending_from_scene = ""
        self._obs_scene_watch_pending_to_scene = ""
        self._obs_scene_watch_last_rebuild_at = 0.0

    def _schedule_obs_scene_rebuild(
        self,
        *,
        from_scene: str,
        to_scene: str,
        when_monotonic: float,
    ) -> None:
        self._obs_scene_watch_pending_rebuild_at = when_monotonic
        self._obs_scene_watch_pending_from_scene = from_scene
        self._obs_scene_watch_pending_to_scene = to_scene
        delay_seconds = max(0.0, when_monotonic - time.monotonic())
        self.append_console(
            f"OBS scene automation armed: baseline relearn in {delay_seconds:.1f}s "
            f"(exited '{from_scene}' -> '{to_scene}')."
        )

    def check_obs_scene_rebuild_automation(self) -> None:
        settings = self.settings.obs_websocket
        if (
            not settings.enabled
            or not settings.baseline_rebuild_on_scene_exit_enabled
            or not self.obs_service.is_connected
            or not self.runtime.is_running
        ):
            self._reset_obs_scene_watch_state()
            return

        now = time.monotonic()
        current_scene = self.obs_service.current_program_scene().strip()
        if not current_scene:
            return

        if not self._obs_scene_watch_last_scene:
            self._obs_scene_watch_last_scene = current_scene
            self._obs_scene_watch_entered_at = now
        elif current_scene != self._obs_scene_watch_last_scene:
            previous_scene = self._obs_scene_watch_last_scene
            dwell_sec = max(0.0, now - self._obs_scene_watch_entered_at)
            self._obs_scene_watch_last_scene = current_scene
            self._obs_scene_watch_entered_at = now
            watched_scene = settings.baseline_rebuild_scene.strip()
            matches_scene = not watched_scene or watched_scene == previous_scene
            meets_dwell = dwell_sec >= float(settings.baseline_rebuild_min_dwell_sec)
            cooldown_elapsed = now - float(self._obs_scene_watch_last_rebuild_at or 0.0)
            cooldown_ready = (
                self._obs_scene_watch_last_rebuild_at <= 0
                or cooldown_elapsed >= float(settings.baseline_rebuild_cooldown_sec)
            )
            if matches_scene and meets_dwell and cooldown_ready:
                trigger_at = now + float(settings.baseline_rebuild_delay_sec)
                self._schedule_obs_scene_rebuild(
                    from_scene=previous_scene,
                    to_scene=current_scene,
                    when_monotonic=trigger_at,
                )

        pending_at = float(self._obs_scene_watch_pending_rebuild_at or 0.0)
        if pending_at > 0.0 and now >= pending_at:
            from_scene = self._obs_scene_watch_pending_from_scene
            to_scene = self._obs_scene_watch_pending_to_scene
            self._obs_scene_watch_pending_rebuild_at = 0.0
            self._obs_scene_watch_pending_from_scene = ""
            self._obs_scene_watch_pending_to_scene = ""
            ok, message = self.runtime.rebuild_baseline(source="obs_scene_exit")
            if ok:
                self._obs_scene_watch_last_rebuild_at = now
                self.append_console(
                    f"OBS scene automation executed baseline relearn after scene exit "
                    f"('{from_scene}' -> '{to_scene}')."
                )
            else:
                self.append_console(f"OBS scene automation skipped baseline relearn: {message}")

    def check_obs_connection_health(self) -> None:
        if not self.settings.obs_websocket.enabled:
            return
        if not self.obs_service.is_connected:
            self.update_obs_controls_enabled()
            return
        ok, message = self.obs_service.poll_connection_health()
        if ok:
            return
        detail = str(message or self.obs_service.last_error or "Connection lost.").strip()
        self.set_obs_status("Disconnected", "#ff9c4a")
        self.append_console(f"OBS connection lost: {detail}")
        self.update_obs_controls_enabled()

    def _run_obs_task(self, action: str, fn, context: dict[str, object] | None = None) -> None:
        def worker() -> None:
            try:
                ok, message = fn()
            except Exception as exc:
                ok, message = False, str(exc)
            payload: dict[str, object] = {"ok": ok, "message": message}
            if context:
                payload.update(context)
            self.signals.obs_event.emit(action, payload)

        threading.Thread(target=worker, name=f"obs-{action}-worker", daemon=True).start()

    def handle_obs_event(self, action: str, payload: object) -> None:
        data = payload if isinstance(payload, dict) else {}
        ok = bool(data.get("ok", False))
        message = str(data.get("message", ""))
        self.set_obs_busy(False)
        decision = decide_obs_event(
            action=action,
            ok=ok,
            message=message,
            attempt=int(data.get("attempt") or self._obs_auto_connect_attempt or 1),
            max_attempts=int(data.get("max_attempts") or OBS_AUTO_CONNECT_MAX_ATTEMPTS),
            retry_enabled=bool(self.settings.obs_websocket.auto_connect_retry_enabled),
            retry_delay_ms=OBS_AUTO_CONNECT_RETRY_DELAY_MS,
        )

        if decision.cancel_auto_connect_retry:
            self.cancel_obs_auto_connect_retry()
        if decision.schedule_auto_connect_retry_ms:
            self._obs_auto_connect_retry_timer.start(decision.schedule_auto_connect_retry_ms)

        self.set_obs_status(decision.status_label, decision.status_color)
        for line in decision.console_messages:
            self.append_console(line)
        for line in decision.event_messages:
            self.append_event(line)

        if decision.dialog is not None:
            if decision.dialog.level == "warning":
                QMessageBox.warning(self, decision.dialog.title, decision.dialog.message)
            else:
                QMessageBox.information(self, decision.dialog.title, decision.dialog.message)
        if decision.refresh_sources:
            self.refresh_obs_sources()
        if decision.update_controls:
            self.update_obs_controls_enabled()

    def save_advanced_settings(self) -> None:
        collect_advanced_from_controls_controller(self)
        save_settings(self.settings)
        self.append_console("Advanced settings saved.")

    def reset_advanced_defaults(self) -> None:
        changed_count = count_non_default_advanced_settings_controller(self)
        plural = "setting is" if changed_count == 1 else "settings are"
        confirmation = QMessageBox.question(
            self,
            "Reset Advanced Defaults",
            (
                "Are you sure?\n\n"
                f"{changed_count} {plural} different from defaults and will be reverted."
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirmation != QMessageBox.Yes:
            return
        reset_advanced_defaults_controller(self)
        apply_advanced_controls_controller(self)
        save_settings(self.settings)
        self.append_console("Advanced settings reset to defaults.")

    def _advanced_schema_lookup(self) -> dict[str, tuple[str, object]]:
        lookup: dict[str, tuple[str, object]] = {}
        for key, *_ in self.alert_config_schema():
            lookup[key] = ("value", self.advanced_widgets.get(f"value:{key}"))
        for key, *_ in self.threshold_schema():
            lookup[key] = ("value", self.advanced_widgets.get(f"value:{key}"))
        for key, _ in self.methods_schema():
            lookup[key] = ("method", self.advanced_widgets.get(f"method:{key}"))
        return lookup

    def _current_advanced_clipboard_values(self) -> dict[str, object]:
        current: dict[str, object] = {}
        for key, *_ in self.alert_config_schema():
            widget = self.advanced_widgets.get(f"value:{key}")
            if widget is None:
                continue
            current[key] = self._get_advanced_widget_value(widget, self.settings.advanced_alert_config.get(key))
        for key, *_ in self.threshold_schema():
            widget = self.advanced_widgets.get(f"value:{key}")
            if widget is None:
                continue
            current[key] = self._get_advanced_widget_value(widget, self.settings.advanced_thresholds.get(key))
        for key, _ in self.methods_schema():
            widget = self.advanced_widgets.get(f"method:{key}")
            if widget is None:
                continue
            current[key] = bool(widget.isChecked())
        return current

    def _coerce_advanced_clipboard_value(self, key: str, raw_value: str):
        value_type = None
        for candidate_key, *_schema in self.alert_config_schema():
            if candidate_key == key:
                value_type = _schema[1]
                break
        if value_type is None:
            for candidate_key, *_schema in self.threshold_schema():
                if candidate_key == key:
                    value_type = _schema[1]
                    break
        if value_type is None:
            for candidate_key, _ in self.methods_schema():
                if candidate_key == key:
                    value_type = "bool"
                    break
        cleaned = str(raw_value).strip()
        if value_type == "int":
            return int(round(float(cleaned)))
        if value_type == "float":
            return float(cleaned)
        lowered = cleaned.lower()
        if lowered in {"1", "true", "on", "yes", "enabled"}:
            return True
        if lowered in {"0", "false", "off", "no", "disabled"}:
            return False
        raise ValueError(f"Unsupported boolean value for {key}: {raw_value}")

    def _parse_advanced_clipboard_text(self, text: str) -> tuple[dict[str, object], list[str]]:
        known_keys = set(self._advanced_schema_lookup().keys())
        updates: dict[str, object] = {}
        ignored: list[str] = []

        def parse_chunk(chunk: str) -> None:
            token = chunk.strip()
            if not token:
                return
            token = token.split("#", 1)[0].strip()
            if not token:
                return
            delimiter = "=" if "=" in token else (":" if ":" in token else None)
            if delimiter is None:
                return
            key, value = token.split(delimiter, 1)
            key = key.strip()
            value = value.strip()
            if key in known_keys:
                try:
                    updates[key] = self._coerce_advanced_clipboard_value(key, value)
                except ValueError:
                    ignored.append(key)
                return
            nested_delimiter = "=" if "=" in value else (":" if ":" in value else None)
            if nested_delimiter is not None:
                parse_chunk(value)

        for line in str(text or "").splitlines():
            cleaned_line = line.strip()
            if not cleaned_line:
                continue
            for chunk in re.split(r"[;,]", cleaned_line):
                parse_chunk(chunk)
        return updates, ignored

    def copy_advanced_settings_to_clipboard(self) -> None:
        lines = ["# Alert Config"]
        for key, *_ in self.alert_config_schema():
            widget = self.advanced_widgets.get(f"value:{key}")
            if widget is None:
                continue
            value = self._get_advanced_widget_value(widget, self.settings.advanced_alert_config.get(key))
            lines.append(f"{key}={self._format_default_value(value)}")
        lines.append("")
        lines.append("# Thresholds")
        for key, *_ in self.threshold_schema():
            widget = self.advanced_widgets.get(f"value:{key}")
            if widget is None:
                continue
            value = self._get_advanced_widget_value(widget, self.settings.advanced_thresholds.get(key))
            lines.append(f"{key}={self._format_default_value(value)}")
        lines.append("")
        lines.append("# Detection Methods")
        for key, _ in self.methods_schema():
            widget = self.advanced_widgets.get(f"method:{key}")
            if widget is None:
                continue
            lines.append(f"{key}={'On' if bool(widget.isChecked()) else 'Off'}")
        clipboard = QApplication.clipboard()
        if clipboard is None:
            QMessageBox.warning(self, "Clipboard unavailable", "The system clipboard is not available.")
            return
        clipboard.setText("\n".join(lines))
        self.append_console("Advanced settings copied to clipboard.")

    def paste_advanced_settings_from_clipboard(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is None:
            QMessageBox.warning(self, "Clipboard unavailable", "The system clipboard is not available.")
            return
        text = clipboard.text()
        updates, ignored = self._parse_advanced_clipboard_text(text)
        if not updates:
            QMessageBox.information(
                self,
                "Paste from Clipboard",
                "No matching advanced settings were found on the clipboard.",
            )
            return
        current_values = self._current_advanced_clipboard_values()
        changed_updates = {
            key: value for key, value in updates.items()
            if current_values.get(key) != value
        }
        pasted_count = len(updates)
        change_count = len(changed_updates)
        if change_count == 0:
            QMessageBox.information(
                self,
                "Paste from Clipboard",
                (
                    f"Found {pasted_count} matching advanced setting"
                    f"{'s' if pasted_count != 1 else ''}, but none would change."
                ),
            )
            return
        confirmation = QMessageBox.question(
            self,
            "Confirm Advanced Paste",
            (
                f"Are you sure you want to paste {pasted_count} setting"
                f"{'s' if pasted_count != 1 else ''}?\n"
                f"{change_count} will be altered.\n\n"
                "Continue?"
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirmation != QMessageBox.Yes:
            self.append_console("Advanced settings paste canceled.")
            return
        lookup = self._advanced_schema_lookup()
        applied = 0
        for key, value in changed_updates.items():
            widget_type, widget = lookup.get(key, (None, None))
            if widget is None:
                continue
            if widget_type == "method" and isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            else:
                self._set_advanced_widget_value(widget, value)
            applied += 1
        collect_advanced_from_controls_controller(self)
        save_settings(self.settings)
        message = (
            f"Pasted {pasted_count} advanced setting{'s' if pasted_count != 1 else ''} from clipboard. "
            f"{applied} applied change{'s' if applied != 1 else ''}."
        )
        if ignored:
            message += f" Ignored invalid values for: {', '.join(sorted(set(ignored)))}."
        self.append_console(message)

    def _set_advanced_widget_value(self, widget: QWidget, value) -> None:
        if isinstance(widget, QSpinBox):
            widget.setValue(int(value))
        elif isinstance(widget, QDoubleSpinBox):
            widget.setValue(float(value))
        elif isinstance(widget, QCheckBox):
            widget.setChecked(bool(value))

    def _get_advanced_widget_value(self, widget: QWidget, default_value):
        if isinstance(widget, QSpinBox):
            return int(widget.value())
        if isinstance(widget, QDoubleSpinBox):
            return float(widget.value())
        if isinstance(widget, QCheckBox):
            return bool(widget.isChecked())
        return default_value

    def update_auto_restart_timer(self) -> None:
        self.auto_restart_timer.stop()
        interval_ms = self.settings.auto_restart_minutes * 60 * 1000
        self.auto_restart_timer.start(interval_ms)

    def update_command_service(self) -> None:
        sync_command_service(
            settings=self.settings,
            command_service=self.command_service,
            twitch_status=self.twitch_status,
            set_badge=self.set_twitch_status_badge,
            append_console=self.append_console,
        )

    def handle_runtime_event(self, event_type: str, payload: object) -> None:
        self.runtime_event_pipeline.handle(event_type, payload)

    def _runtime_event_context(self) -> RuntimeEventContext:
        return RuntimeEventContext(
            obs_enabled=self.obs_enabled.isChecked(),
            obs_connected=self.obs_service.is_connected,
            selected_source=(self.obs_target_sources()[0] if self.obs_target_sources() else self.obs_target_source.currentText().strip()),
            saved_source=(self.settings.obs_websocket.target_sources[0] if self.settings.obs_websocket.target_sources else self.settings.obs_websocket.target_source.strip()),
            runtime_running=self.runtime.is_running,
            keep_preview_while_monitoring=self.settings.keep_preview_while_monitoring,
        )

    def maybe_trigger_obs_auto_refresh(self, glitch_data: dict[str, object]) -> None:
        maybe_trigger_obs_auto_refresh_service(self, glitch_data)

    def derive_glitch_severity(self, glitch_data: dict[str, object]) -> str:
        raw = str(glitch_data.get("severity", "")).strip().lower()
        if raw in {"minor", "moderate", "severe"}:
            return raw
        detection_count = glitch_data.get("detection_count")
        try:
            count = int(detection_count)
            if count >= 0:
                template_severity = severity_for_detection_count(count).strip("[]").lower()
                if template_severity in {"minor", "moderate", "severe"}:
                    return template_severity
        except Exception:
            pass
        confidence = glitch_data.get("confidence")
        try:
            score = float(confidence)
            if not math.isfinite(score):
                raise ValueError("non-finite confidence")
        except Exception:
            return "minor"

        if score >= 90.0:
            return "severe"
        if score >= 75.0:
            return "moderate"
        return "minor"

    def severity_meets_threshold(self, event_severity: str, threshold: str) -> bool:
        rank = {"minor": 1, "moderate": 2, "severe": 3}
        return rank.get(event_severity, 1) >= rank.get(threshold, 3)

    def format_event(self, event_type: str, data: dict[str, object]) -> str:
        if event_type == "glitch.detected":
            return f"Glitch detected: {data.get('confidence')}% - {data.get('reasons')}"
        if event_type == "device.changed":
            return f"Device changed: {data.get('old_device')} -> {data.get('new_device')}"
        if event_type == "monitoring.started":
            return f"Monitoring runtime started: {data.get('device')}"
        if event_type == "chat_commands.accepted":
            return f"Chat command accepted: {data.get('user')} -> {data.get('action')}"
        if event_type == "chat_commands.rejected":
            return f"Chat command rejected: {data.get('user')} ({data.get('reason')})"
        if event_type in {"twitch.connecting", "chat_commands.connecting"}:
            return f"{event_type}: connecting as {data.get('username')} to {data.get('channel')}"
        if event_type == "chat_commands.reconnecting":
            attempt = data.get("attempt")
            if attempt is not None:
                return f"chat_commands.reconnecting: attempt {attempt} as {data.get('username')} to {data.get('channel')}"
            return f"chat_commands.reconnecting: {data.get('username')} to {data.get('channel')}"
        if event_type == "chat_commands.reconnect_scheduled":
            return (
                f"chat_commands.reconnect_scheduled: retrying in {data.get('delay_seconds')}s "
                f"(attempt {data.get('attempt')})"
            )
        if event_type == "audio.stream_opened":
            return (
                f"Audio stream opened: {data.get('device')} "
                f"({data.get('sample_rate')} Hz, {data.get('channels')} channel, using ch {int(data.get('channel_index', 0)) + 1})"
            )
        if event_type == "baseline.rebuild_requested":
            source = str(data.get("source") or data.get("reason") or "unknown")
            return f"Baseline relearn requested ({source})."
        if event_type == "baseline.rebuild_completed":
            source = str(data.get("source") or "unknown")
            user = str(data.get("user") or "unknown")
            return f"Baseline relearn completed ({source}, user={user})."
        if event_type == "baseline.rebuild_aborted":
            source = str(data.get("source") or "unknown")
            user = str(data.get("user") or "unknown")
            reason = str(data.get("reason") or "unknown")
            return f"Baseline relearn aborted ({source}, user={user}, reason={reason})."
        if event_type == "baseline.rebuild_failed":
            return f"Baseline relearn failed: {data.get('error')}"
        if event_type == "clip.captured":
            user = str(data.get("user") or "unknown")
            seconds = data.get("seconds")
            return f"Clip captured by {user}: {data.get('wav_path')} ({seconds}s)"
        if event_type == "clip.capture_failed":
            user = str(data.get("user") or "unknown")
            return f"Clip capture failed for {user}: {data.get('error') or data.get('reason')}"
        if event_type == "audio.callback_started":
            return "Audio callbacks started."
        if "error" in data:
            return f"{event_type}: {data.get('error')}"
        return event_type

    def check_audio_watchdog(self) -> None:
        if not self.runtime.is_running or self._audio_watchdog_warned:
            return
        if self._monitoring_started_at is None:
            return
        if (datetime.now() - self._monitoring_started_at).total_seconds() < 4:
            return
        if self._last_audio_level_seen_at is None:
            self.append_console(
                "No audio level callbacks received yet. On macOS, check Microphone permission for the app that launched Python."
            )
            self._audio_watchdog_warned = True
            return
        seconds_since_level = (datetime.now() - self._last_audio_level_seen_at).total_seconds()
        if seconds_since_level > 5:
            self.append_console(
                "Audio stream is running, but no recent meter updates were received. Check the selected input and macOS microphone permission."
            )
            self._audio_watchdog_warned = True

    def append_event(self, message: str) -> None:
        self._append_log_message(self.recent_events, self._recent_event_entries, message)

    def append_console(self, message: str) -> None:
        self._append_log_message(self.console_output, self._console_entries, message)

    def clear_console_messages(self) -> None:
        self._console_entries.clear()
        self.console_output.clear()

    def _append_log_message(
        self,
        widget: QPlainTextEdit,
        entries: deque[tuple[datetime, str]],
        message: str,
    ) -> None:
        now = datetime.now()
        entries.append((now, message))
        if self._prune_log_entries(entries, now=now):
            self._render_log_entries(widget, entries)
            return
        widget.appendPlainText(self.timestamped(message, now=now))

    def prune_log_windows(self) -> None:
        now = datetime.now()
        if self._prune_log_entries(self._recent_event_entries, now=now):
            self._render_log_entries(self.recent_events, self._recent_event_entries)
        if self._prune_log_entries(self._console_entries, now=now):
            self._render_log_entries(self.console_output, self._console_entries)

    def _prune_log_entries(self, entries: deque[tuple[datetime, str]], now: datetime) -> bool:
        if not entries:
            return False
        retention_minutes = max(1, int(self.settings.log_settings.log_window_retention_minutes))
        cutoff = now - timedelta(minutes=retention_minutes)
        removed = False
        while entries and entries[0][0] < cutoff:
            entries.popleft()
            removed = True
        return removed

    def _render_log_entries(self, widget: QPlainTextEdit, entries: deque[tuple[datetime, str]]) -> None:
        if not entries:
            widget.clear()
            return
        widget.setPlainText("\n".join(self.timestamped(message, now=entry_time) for entry_time, message in entries))
        scrollbar = widget.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def timestamped(self, message: str, now: datetime | None = None) -> str:
        at = now or datetime.now()
        return f"[{at.strftime('%H:%M:%S')}] {message}"

    def closeEvent(self, event) -> None:
        self.obs_scene_watch_timer.stop()
        self.stop_live_playground_report(save_report=False, resume_main_monitoring=False)
        self.stop_playground_audio()
        self.stop_meter_preview()
        self.command_service.stop()
        self.cancel_obs_auto_connect_retry()
        self.obs_service.disconnect()
        self.runtime.stop(source="gui-close")
        super().closeEvent(event)

    def refresh_channel_options(self) -> None:
        device = self.selected_combo_device()
        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        if device and device.is_monitorable and device.max_input_channels > 0:
            for index in range(int(device.max_input_channels)):
                self.channel_combo.addItem(f"Channel {index + 1}", index)
            selected = min(
                max(0, int(self.settings.selected_channel_index)),
                int(device.max_input_channels) - 1,
            )
            self.channel_combo.setCurrentIndex(selected)
            self.settings.selected_channel_index = selected
        self.channel_combo.blockSignals(False)

    def restart_meter_preview(self) -> None:
        self.stop_meter_preview()
        if (self.runtime.is_running and not self.settings.keep_preview_while_monitoring) or not SOUNDDEVICE_AVAILABLE:
            self.update_meter_display_mode()
            return
        device = self.selected_combo_device()
        if not device or not device.is_monitorable:
            self.update_meter_display_mode()
            return
        channels = max(1, int(self.settings.selected_channel_index) + 1)
        try:
            samplerate = int(round(float(device.default_samplerate or 44100)))
            self._meter_preview_stream = sd.InputStream(
                device=device.portaudio_index,
                samplerate=samplerate,
                channels=channels,
                blocksize=1024,
                callback=self._meter_preview_callback,
            )
            self._meter_preview_stream.start()
            self.update_meter_display_mode()
        except Exception as exc:
            self.append_console(f"Meter preview unavailable: {exc}")
            self._meter_preview_stream = None
            self.update_meter_display_mode()

    def stop_meter_preview(self) -> None:
        stream = self._meter_preview_stream
        self._meter_preview_stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _meter_preview_callback(self, indata, frames, time_info, status) -> None:
        if status:
            return
        try:
            if indata.ndim > 1:
                idx = min(self.settings.selected_channel_index, indata.shape[1] - 1)
                audio_data = indata[:, idx]
            else:
                audio_data = indata
            rms = float(np.sqrt(np.mean(audio_data**2)))
            peak = float(np.max(np.abs(audio_data))) if len(audio_data) > 0 else 0.0
            rms_dbfs = 20.0 * np.log10(rms + 1e-12)
            peak_dbfs = 20.0 * np.log10(peak + 1e-12)
            with self._meter_preview_lock:
                self._meter_preview_peak_dbfs = max(-120.0, min(0.0, peak_dbfs))
                self._meter_preview_rms_dbfs = max(-120.0, min(0.0, rms_dbfs))
                self._meter_preview_last_update = datetime.now()
        except Exception:
            return

    def _smooth_display_levels(self, peak_dbfs: float, rms_dbfs: float) -> tuple[float, float]:
        if not self.settings.smooth_preview_meter:
            self._display_peak_dbfs = max(-120.0, min(0.0, float(peak_dbfs)))
            self._display_rms_dbfs = max(-120.0, min(0.0, float(rms_dbfs)))
            self._display_level_last_update_at = time.monotonic()
            return self._display_peak_dbfs, self._display_rms_dbfs

        now = time.monotonic()
        dt = max(0.001, now - self._display_level_last_update_at)
        self._display_level_last_update_at = now

        # Ballistics tuned for smoother motion: quick attack, slower release.
        attack_tau = 0.07
        release_tau = 0.24

        def step(current: float, target: float) -> float:
            tau = attack_tau if target >= current else release_tau
            alpha = 1.0 - np.exp(-dt / tau)
            next_value = current + (target - current) * float(alpha)
            return max(-120.0, min(0.0, float(next_value)))

        self._display_peak_dbfs = step(self._display_peak_dbfs, peak_dbfs)
        self._display_rms_dbfs = step(self._display_rms_dbfs, rms_dbfs)
        return self._display_peak_dbfs, self._display_rms_dbfs

    def refresh_meter_preview_ui(self) -> None:
        if self.runtime.is_running:
            levels = self.runtime.latest_audio_levels()
            self.update_meter_display_mode()
            if levels is None:
                return
            peak_dbfs = float(levels.get("peak_dbfs", -120.0))
            rms_dbfs = float(levels.get("rms_dbfs", -120.0))
            smooth_peak_dbfs, smooth_rms_dbfs = self._smooth_display_levels(peak_dbfs, rms_dbfs)
            self.peak_meter.set_level_dbfs(smooth_peak_dbfs, peak_source=True)
            self.rms_meter.set_level_dbfs(smooth_rms_dbfs, peak_source=False)
            self.level_text.setText(f"Peak {peak_dbfs:.1f} dBFS | RMS {rms_dbfs:.1f} dBFS")
            return
        if self._meter_preview_stream is None:
            self.update_meter_display_mode()
            return
        with self._meter_preview_lock:
            peak_dbfs = self._meter_preview_peak_dbfs
            rms_dbfs = self._meter_preview_rms_dbfs
            seen_at = self._meter_preview_last_update
        if seen_at == datetime.min:
            return
        self.update_meter_display_mode()
        smooth_peak_dbfs, smooth_rms_dbfs = self._smooth_display_levels(peak_dbfs, rms_dbfs)
        self.peak_meter.set_level_dbfs(smooth_peak_dbfs, peak_source=True)
        self.rms_meter.set_level_dbfs(smooth_rms_dbfs, peak_source=False)
        self.level_text.setText(f"Peak {peak_dbfs:.1f} dBFS | RMS {rms_dbfs:.1f} dBFS")

    def update_meter_display_mode(self) -> None:
        self.peak_meter.setEnabled(True)
        self.rms_meter.setEnabled(True)

    def ensure_meter_preview_stream(self) -> None:
        """Keep preview stream alive when experimental mode is enabled."""
        stream = self._meter_preview_stream
        if stream is None:
            self.restart_meter_preview()
            return
        try:
            if not stream.active:
                self.restart_meter_preview()
        except Exception:
            self.restart_meter_preview()


def main() -> int:
    args = parse_gui_arguments()
    if args.list_devices:
        import live_analysis

        live_analysis.list_audio_devices()
        return 0
    if args.twitch and args.no_twitch:
        print("[ERROR] Cannot specify both --twitch and --no-twitch")
        return 1
    app = QApplication(sys.argv)
    splash_pixmap = QPixmap(420, 180)
    splash_pixmap.fill(QColor("#1f1f1f"))
    splash = QSplashScreen(splash_pixmap)
    splash.showMessage(
        "Choppy loading...\nDeveloped by HeroHarmony",
        Qt.AlignCenter,
        QColor("#f2f2f2"),
    )
    splash.show()
    app.processEvents()
    window = MainWindow(launch_options=args)
    window.show()
    splash.finish(window)
    return app.exec()


def parse_gui_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Choppy Audio Detector GUI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app_gui.py --audio-device 2
  python app_gui.py --audio-device 2 --audio-channel 1
  python app_gui.py --no-twitch
  python app_gui.py --list-devices
        """,
    )
    parser.add_argument("--list-devices", action="store_true", help="List available audio input devices and exit")
    parser.add_argument("--audio-device", type=int, metavar="N", help="Select audio input device by GUI index")
    parser.add_argument(
        "--audio-channel",
        "--channel",
        dest="audio_channel",
        type=int,
        metavar="N",
        help="Select input audio channel index and auto-start",
    )
    parser.add_argument("--twitch", action="store_true", help="Enable Twitch chat alerts")
    parser.add_argument("--no-twitch", action="store_true", help="Disable Twitch chat alerts")
    parser.add_argument("--twitch-channel", type=str, help="Twitch channel name (without #)")
    parser.add_argument("--twitch-bot-username", type=str, help="Twitch bot username")
    parser.add_argument("--twitch-oauth-token", type=str, help="Twitch OAuth token")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
