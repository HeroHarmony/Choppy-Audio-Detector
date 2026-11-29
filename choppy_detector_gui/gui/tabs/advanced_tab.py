"""Advanced settings tab UI builder.

Everything here is tuning for testing. The tab starts hidden behind a reveal
button; sections are grouped by purpose and the experimental detection paths
start folded. A filter box finds a field by name or description.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from choppy_detector_gui.gui.widgets.collapsible_section import CollapsibleSection
from choppy_detector_gui.settings import DEFAULT_ALERT_CONFIG, DEFAULT_APPROACHES, DEFAULT_THRESHOLDS

SECTION_TITLE_STYLE = "font-size: 19px;"

# (section title, keys, starts expanded). Alert-config and threshold keys share
# one namespace in the schema, so a key list can mix them.
CORE_SECTIONS: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    (
        "Alert Timing",
        (
            "post_fast_alerts",
            "post_standard_alerts",
            "confidence_threshold",
            "detections_for_alert",
            "detection_window_seconds",
            "fast_alert_burst_detections",
            "fast_alert_window_seconds",
            "fast_alert_min_confidence",
            "alert_cooldown_ms",
            "event_dedup_seconds",
            "clean_audio_reset_seconds",
            "stream_start_warmup_ignore_seconds",
            "production_window_ms",
            "production_step_ms",
        ),
        True,
    ),
    (
        "Chat Delivery and Retries",
        (
            "max_alert_age_seconds",
            "max_alert_send_window_seconds",
            "twitch_send_failures_for_pause",
            "twitch_send_pause_seconds",
        ),
        True,
    ),
    (
        "Dropout Alerts",
        (
            "enable_dropout_rate_alerts",
            "dropout_burst_window_seconds",
            "dropout_burst_min_count",
            "enable_dropout_sustained_alerts",
            "dropout_sustained_window_seconds",
            "dropout_sustained_min_count",
        ),
        True,
    ),
    (
        "Baseline Learning",
        ("baseline_clean_lock_seconds", "baseline_min_rms_samples", "baseline_rms_cv_max"),
        True,
    ),
)

CORE_THRESHOLD_KEYS: tuple[str, ...] = (
    "min_audio_level",
    "silence_ratio",
    "gap_duration_ms",
    "max_normal_gaps",
    "suspicious_gap_count",
    "silence_guardrail_cap",
    "silence_extreme_ratio",
    "silence_extreme_gap_ms",
    "silence_extreme_gap_count_offset",
    "silence_require_modulation_hit",
    "silence_persistence_require_modulation_hit",
    "envelope_discontinuity",
    "amplitude_jump",
    "modulation_freq_min_hz",
    "modulation_freq_max_hz",
    "modulation_strength",
    "modulation_depth",
    "modulation_peak_concentration",
)

CONSOLE_HINT_KEYS: tuple[str, ...] = (
    "log_possible_glitches",
    "possible_log_min_confidence",
    "possible_log_interval_seconds",
)

# Experimental promotion paths, matched by key prefix (first match wins).
EXPERIMENTAL_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Burst Episode",
        (
            "enable_burst_episode_promotion",
            "burst_episode_",
            "burst_promotion_",
            "long_window_sparse_",
        ),
    ),
    ("Compact Silence Cluster", ("compact_silence_cluster_",)),
    ("Subtle Sparse", ("enable_subtle_modulation_promotion", "subtle_sparse_")),
    ("Mid-Silence Modulation", ("modulation_mid_silence_",)),
    ("Modulation Burst", ("modulation_burst_",)),
)


def build_advanced_tab(window) -> None:
    tab = QWidget()
    window.advanced_tab = tab
    layout = QVBoxLayout(tab)
    layout.setSpacing(10)
    layout.setContentsMargins(8, 8, 8, 8)

    window.advanced_widgets = {}
    window.advanced_filter_rows = []  # (search text, row widget, section)
    window.advanced_sections = []

    # --- Reveal gate ----------------------------------------------------------
    gate = QWidget()
    gate_layout = QVBoxLayout(gate)
    gate_layout.setContentsMargins(0, 24, 0, 0)
    gate_title = QLabel("Advanced settings")
    gate_title.setStyleSheet("font-size: 19px; font-weight: 600;")
    gate_text = QLabel(
        "These are detector tuning values for testing. Most people never need them: "
        "alert sensitivity and which alerts post to chat are on the Settings tab. "
        "Changing values here can cause missed or false alerts."
    )
    gate_text.setWordWrap(True)
    gate_text.setStyleSheet("color: #bdbdbd;")
    window.show_advanced_btn = QPushButton("Show advanced settings")
    window.show_advanced_btn.setFixedWidth(240)
    gate_layout.addWidget(gate_title)
    gate_layout.addWidget(gate_text)
    gate_layout.addSpacing(8)
    gate_layout.addWidget(window.show_advanced_btn)
    gate_layout.addStretch(1)
    layout.addWidget(gate, 1)

    body = QWidget()
    body_layout = QVBoxLayout(body)
    body_layout.setContentsMargins(0, 0, 0, 0)
    body_layout.setSpacing(8)
    body.setVisible(False)
    layout.addWidget(body, 1)
    window.advanced_body = body

    def reveal() -> None:
        gate.setVisible(False)
        body.setVisible(True)

    window.show_advanced_btn.clicked.connect(reveal)

    # --- Filter + hide --------------------------------------------------------
    top_row = QHBoxLayout()
    window.advanced_filter = QLineEdit()
    window.advanced_filter.setPlaceholderText("Filter settings by name or description…")
    window.advanced_filter.setClearButtonEnabled(True)
    top_row.addWidget(window.advanced_filter, 1)
    hide_btn = QPushButton("Hide")

    def hide_body() -> None:
        body.setVisible(False)
        gate.setVisible(True)

    hide_btn.clicked.connect(hide_body)
    top_row.addWidget(hide_btn)
    body_layout.addLayout(top_row)

    content = QWidget()
    content_layout = QVBoxLayout(content)
    content_layout.setContentsMargins(0, 0, 0, 0)
    content_layout.setSpacing(4)

    alert_schema = {row[0]: row for row in window.alert_config_schema()}
    threshold_schema = {row[0]: row for row in window.threshold_schema()}
    used: set[str] = set()

    def add_schema_row(section: CollapsibleSection, key: str) -> None:
        if key in alert_schema:
            spec, default = alert_schema[key], DEFAULT_ALERT_CONFIG.get(key)
        elif key in threshold_schema:
            spec, default = threshold_schema[key], DEFAULT_THRESHOLDS.get(key)
        else:
            return
        _, desc, value_type, min_v, max_v, step = spec
        row = window._advanced_row(key, desc, value_type, min_v, max_v, step, default)
        section.add_widget(row)
        window.advanced_filter_rows.append((f"{key} {desc}".lower(), row, section))
        used.add(key)

    def new_section(title: str, expanded: bool, parent_layout=content_layout) -> CollapsibleSection:
        section = CollapsibleSection(title, expanded=expanded, title_style=SECTION_TITLE_STYLE)
        parent_layout.addWidget(section)
        window.advanced_sections.append(section)
        return section

    # 1. App and logging (moved from Settings; saved with the Settings fields).
    app_section = new_section("App and Logging", True)
    window.auto_restart_minutes = QSpinBox()
    window.auto_restart_minutes.setRange(5, 1440)
    window.auto_restart_minutes.setSuffix(" min")
    window.logs_enabled = QCheckBox()
    window.log_window_retention_minutes = QSpinBox()
    window.log_window_retention_minutes.setRange(1, 10080)
    window.log_window_retention_minutes.setSuffix(" min")
    window.log_directory = QLineEdit()
    window.log_directory.setPlaceholderText("Leave blank for the default folder")
    window.keep_preview_while_monitoring = QCheckBox()
    window.smooth_preview_meter = QCheckBox()
    window.preview_meter_fps = QSpinBox()
    window.preview_meter_fps.setRange(5, 60)
    window.enable_clip_capture_buffer = QCheckBox()
    for title, widget, desc in (
        ("Auto-restart monitoring", window.auto_restart_minutes, "Restart the audio monitor on this schedule."),
        ("Write log files", window.logs_enabled, "Save detector events to log files."),
        ("Log window retention", window.log_window_retention_minutes, "How long log windows are kept."),
        ("Log directory", window.log_directory, "Where log files are written."),
        ("Keep preview running", window.keep_preview_while_monitoring, "Keep the level meter preview running while monitoring."),
        ("Smooth meter animation", window.smooth_preview_meter, "Smooth the level meter animation."),
        ("Meter FPS", window.preview_meter_fps, "Level meter refresh rate."),
        ("Clip capture buffer", window.enable_clip_capture_buffer, "Keep a rolling buffer for the !choppy clip command."),
    ):
        row = _plain_row(title, widget, desc)
        app_section.add_widget(row)
        window.advanced_filter_rows.append((f"{title} {desc}".lower(), row, app_section))
    for key in CONSOLE_HINT_KEYS:
        add_schema_row(app_section, key)

    # 2-5. Alert timing, chat delivery, dropout alerts, baseline.
    for title, keys, expanded in CORE_SECTIONS:
        section = new_section(title, expanded)
        for key in keys:
            add_schema_row(section, key)

    # 6. Detection methods.
    methods_section = new_section("Detection Methods", True)
    for key, desc in window.methods_schema():
        checkbox = QCheckBox()
        window.advanced_widgets[f"method:{key}"] = checkbox
        default_value = bool(DEFAULT_APPROACHES.get(key, False))
        row = _plain_row(key, checkbox, f"{desc} (Default: {window._format_default_value(default_value)})")
        methods_section.add_widget(row)
        window.advanced_filter_rows.append((f"{key} {desc}".lower(), row, methods_section))

    # 7. Core detector thresholds.
    core_section = new_section("Core Detector Thresholds", False)
    for key in CORE_THRESHOLD_KEYS:
        add_schema_row(core_section, key)

    # 8. Experimental paths: one folded subgroup each.
    experimental = new_section("Experimental Detection Paths", False)
    remaining = [k for k in list(alert_schema) + list(threshold_schema) if k not in used]
    for title, prefixes in EXPERIMENTAL_GROUPS:
        sub = CollapsibleSection(title, expanded=False)
        window.advanced_sections.append(sub)
        experimental.add_widget(sub)
        for key in list(remaining):
            if any(key == p or (p.endswith("_") and key.startswith(p)) for p in prefixes):
                add_schema_row(sub, key)
                remaining.remove(key)

    # Anything not placed above still gets a home, so no setting disappears.
    leftovers = [k for k in remaining if k not in used]
    if leftovers:
        other = new_section("Other", False)
        for key in leftovers:
            add_schema_row(other, key)

    content_layout.addStretch(1)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll.setStyleSheet(
        "QScrollArea { border: none; background: transparent; }"
        "QScrollArea > QWidget > QWidget { background: transparent; }"
    )
    scroll.setWidget(content)
    body_layout.addWidget(scroll, 1)

    window.advanced_filter.textChanged.connect(lambda text: _apply_filter(window, text))

    actions = QHBoxLayout()
    window.reset_advanced_defaults_btn = QPushButton("Reset Defaults")
    window.reset_advanced_defaults_btn.clicked.connect(window.reset_advanced_defaults)
    window.save_advanced_btn = QPushButton("Save Advanced Settings")
    window.save_advanced_btn.clicked.connect(window.save_advanced_settings)
    window.copy_advanced_clipboard_btn = QPushButton("Copy to Clipboard")
    window.copy_advanced_clipboard_btn.clicked.connect(window.copy_advanced_settings_to_clipboard)
    window.paste_advanced_clipboard_btn = QPushButton("Paste from Clipboard")
    window.paste_advanced_clipboard_btn.clicked.connect(window.paste_advanced_settings_from_clipboard)
    actions.addWidget(window.reset_advanced_defaults_btn)
    actions.addWidget(window.save_advanced_btn)
    actions.addWidget(window.copy_advanced_clipboard_btn)
    actions.addWidget(window.paste_advanced_clipboard_btn)
    actions.addStretch(1)
    body_layout.addLayout(actions)

    window.advanced_paste_shortcut = QShortcut(QKeySequence.Paste, tab)
    window.advanced_paste_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
    window.advanced_paste_shortcut.activated.connect(window.paste_advanced_settings_from_clipboard)

    window.tabs.addTab(tab, "Advanced")


def _plain_row(title: str, widget: QWidget, desc: str) -> QWidget:
    row_widget = QWidget()
    row_layout = QHBoxLayout(row_widget)
    row_layout.setContentsMargins(0, 0, 0, 0)
    row_layout.setSpacing(8)
    left = QWidget()
    left_layout = QHBoxLayout(left)
    left_layout.setContentsMargins(0, 0, 0, 0)
    left_layout.setSpacing(8)
    label = QLabel(title)
    label.setStyleSheet("font-weight: 600;")
    left_layout.addWidget(label)
    if not isinstance(widget, QCheckBox):
        widget.setMinimumWidth(180)
    left_layout.addWidget(widget)
    left_layout.addStretch(1)
    desc_label = QLabel(desc)
    desc_label.setWordWrap(True)
    desc_label.setStyleSheet("color: #bdbdbd;")
    row_layout.addWidget(left, 3)
    row_layout.addWidget(desc_label, 5)
    return row_widget


def _apply_filter(window, text: str) -> None:
    needle = text.strip().lower()
    sections = window.advanced_sections
    if not needle:
        for _, row, _ in window.advanced_filter_rows:
            row.setVisible(True)
        for section in sections:
            section.setVisible(True)
        return
    visible_sections: set[int] = set()
    for haystack, row, section in window.advanced_filter_rows:
        match = needle in haystack
        row.setVisible(match)
        if match:
            visible_sections.add(id(section))
    # Show every section on the path to a match (subgroups live inside "Experimental").
    for section in sections:
        has_match = id(section) in visible_sections or any(
            id(child) in visible_sections
            for child in section.findChildren(CollapsibleSection)
        )
        section.setVisible(has_match)
        if has_match:
            section.set_expanded(True)
