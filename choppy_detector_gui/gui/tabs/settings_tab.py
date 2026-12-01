"""Settings tab UI builder."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from choppy_detector_gui.alert_presets import POST_TO_CHAT_KEYS, PRESET_LABELS
from choppy_detector_gui.gui.widgets.collapsible_section import CollapsibleSection


def build_settings_tab(window) -> None:
    tab = QWidget()
    window.settings_tab = tab
    layout = QVBoxLayout(tab)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    layout.addWidget(scroll, 1)

    content = QWidget()
    scroll.setWidget(content)
    content_layout = QVBoxLayout(content)
    content_layout.setContentsMargins(8, 8, 8, 8)
    content_layout.setSpacing(8)
    columns = QHBoxLayout()
    group_title_style = "QGroupBox { font-size: 19px; font-weight: 600; }"

    # --- Alerts: the two things most people change -------------------------------
    alerts_group = QGroupBox("Alerts")
    alerts_group.setStyleSheet(group_title_style)
    alerts_layout = QVBoxLayout(alerts_group)
    alerts_layout.setSpacing(8)
    sensitivity_row = QHBoxLayout()
    sensitivity_row.addWidget(QLabel("Sensitivity"))
    window.alert_sensitivity = QComboBox()
    for key in ("low", "normal", "high", "custom"):
        window.alert_sensitivity.addItem(PRESET_LABELS[key], key)
    window.alert_sensitivity.setMinimumWidth(160)
    sensitivity_row.addWidget(window.alert_sensitivity)
    sensitivity_row.addStretch(1)
    alerts_layout.addLayout(sensitivity_row)
    window.alert_sensitivity_hint = QLabel("")
    window.alert_sensitivity_hint.setWordWrap(True)
    window.alert_sensitivity_hint.setStyleSheet("color: #bdbdbd;")
    alerts_layout.addWidget(window.alert_sensitivity_hint)

    post_label = QLabel("Post to chat when:")
    post_label.setStyleSheet("font-weight: 600; margin-top: 6px;")
    alerts_layout.addWidget(post_label)
    window.post_to_chat_checkboxes = {}
    for key, label in POST_TO_CHAT_KEYS:
        checkbox = QCheckBox(label)
        window.post_to_chat_checkboxes[key] = checkbox
        alerts_layout.addWidget(checkbox)
    post_hint = QLabel("Unticked alerts still show in the app and logs; they just don't post. Single brief dropouts never post.")
    post_hint.setWordWrap(True)
    post_hint.setStyleSheet("color: #bdbdbd;")
    alerts_layout.addWidget(post_hint)

    cooldown_row = QHBoxLayout()
    cooldown_row.addWidget(QLabel("Minimum time between chat alerts"))
    window.alert_cooldown_minutes = QDoubleSpinBox()
    window.alert_cooldown_minutes.setRange(0.5, 60.0)
    window.alert_cooldown_minutes.setSingleStep(0.5)
    window.alert_cooldown_minutes.setDecimals(1)
    window.alert_cooldown_minutes.setSuffix(" min")
    cooldown_row.addWidget(window.alert_cooldown_minutes)
    cooldown_row.addStretch(1)
    alerts_layout.addLayout(cooldown_row)

    # --- Startup and appearance ---------------------------------------------------
    general_group = QGroupBox("Startup and Appearance")
    general_group.setStyleSheet(group_title_style)
    general_form = QFormLayout(general_group)
    window.auto_start_monitoring = QCheckBox("Start monitoring when the app opens")
    general_form.addRow(window.auto_start_monitoring)
    window.obs_auto_connect_on_launch = QCheckBox("Connect to OBS when the app opens")
    general_form.addRow(window.obs_auto_connect_on_launch)
    window.obs_auto_connect_retry_enabled = QCheckBox("Retry the OBS connection (5 tries, 60 s apart)")
    general_form.addRow(window.obs_auto_connect_retry_enabled)
    window.dark_mode_enabled = QCheckBox("Dark mode")
    general_form.addRow(window.dark_mode_enabled)

    # --- Alert clips -----------------------------------------------------------------
    clips_group = QGroupBox("Alert Clips")
    clips_group.setStyleSheet(group_title_style)
    clips_layout = QVBoxLayout(clips_group)
    clips_layout.setSpacing(8)
    window.save_clip_on_alert = QCheckBox("Save an audio clip every time an alert fires")
    clips_layout.addWidget(window.save_clip_on_alert)
    clips_hint = QLabel(
        "Saves the last 30 s of what the app heard, plus the OBS scene if connected. "
        "Works whether or not OBS is streaming and whether or not the alert posts to chat. "
        "Keeps the newest clips and removes the oldest past the limit."
    )
    clips_hint.setWordWrap(True)
    clips_hint.setStyleSheet("color: #bdbdbd;")
    clips_layout.addWidget(clips_hint)
    clips_limit_row = QHBoxLayout()
    clips_limit_row.addWidget(QLabel("Keep at most"))
    window.max_alert_clips = QSpinBox()
    window.max_alert_clips.setRange(10, 5000)
    window.max_alert_clips.setSingleStep(10)
    window.max_alert_clips.setSuffix(" clips")
    clips_limit_row.addWidget(window.max_alert_clips)
    clips_limit_row.addStretch(1)
    clips_layout.addLayout(clips_limit_row)
    clips_buttons = QHBoxLayout()
    window.open_clips_folder_button = QPushButton("Open Clips Folder")
    window.open_clips_folder_button.clicked.connect(window.open_clips_folder)
    clips_buttons.addWidget(window.open_clips_folder_button)
    clips_buttons.addStretch(1)
    clips_layout.addLayout(clips_buttons)

    twitch_group = QGroupBox("Twitch Connection")
    twitch_group.setStyleSheet(group_title_style)
    twitch_layout = QVBoxLayout(twitch_group)
    twitch_layout.setSpacing(8)
    window.twitch_channel = QLineEdit()
    window.twitch_channel.setPlaceholderText("Channel name, without #")
    window.twitch_channel.setMinimumWidth(250)
    twitch_layout.addWidget(QLabel("Twitch channel"))
    twitch_layout.addWidget(window.twitch_channel)

    window.twitch_bot_username = QLineEdit()
    window.twitch_bot_username.setPlaceholderText("Bot username")
    window.twitch_bot_username.setMinimumWidth(250)
    twitch_layout.addWidget(QLabel("Twitch bot username"))
    twitch_layout.addWidget(window.twitch_bot_username)

    window.twitch_oauth_token = QLineEdit()
    window.twitch_oauth_token.setPlaceholderText("oauth:...")
    window.twitch_oauth_token.setEchoMode(QLineEdit.Password)
    window.twitch_oauth_token.setMinimumWidth(250)
    twitch_layout.addWidget(QLabel("Twitch OAuth token"))
    twitch_layout.addWidget(window.twitch_oauth_token)
    oauth_link = QLabel(
        '<a href="https://twitchtokengenerator.com/">Get Twitch OAuth token / client ID</a>'
    )
    oauth_link.setOpenExternalLinks(True)
    oauth_link.setTextFormat(Qt.RichText)
    oauth_link.setTextInteractionFlags(Qt.TextBrowserInteraction)
    oauth_link.setStyleSheet("color: #7db8ff;")
    twitch_layout.addWidget(oauth_link)

    commands_section = CollapsibleSection(
        "Chat Commands and Permissions", expanded=False, title_style="font-size: 19px;"
    )
    window.chat_commands_section = commands_section
    commands_body = QWidget()
    commands_form = QFormLayout(commands_body)
    commands_form.setContentsMargins(0, 0, 0, 0)
    commands_section.add_widget(commands_body)
    window.start_command = QLineEdit()
    window.stop_command = QLineEdit()
    window.restart_command = QLineEdit()
    window.status_command = QLineEdit()
    window.list_devices_command = QLineEdit()
    window.fix_command = QLineEdit()
    window.rebuild_command = QLineEdit()
    window.clip_command = QLineEdit()
    window.switch_device_command_prefix = QLineEdit()
    for cmd_input in (
        window.start_command,
        window.stop_command,
        window.restart_command,
        window.status_command,
        window.list_devices_command,
        window.fix_command,
        window.rebuild_command,
        window.clip_command,
        window.switch_device_command_prefix,
    ):
        cmd_input.setMinimumWidth(150)
    commands_form.addRow("Start command", window.start_command)
    commands_form.addRow("Stop command", window.stop_command)
    commands_form.addRow("Restart command", window.restart_command)
    commands_form.addRow("Status command", window.status_command)
    commands_form.addRow("List devices command", window.list_devices_command)
    commands_form.addRow("Refresh OBS Source", window.fix_command)
    commands_form.addRow("Rebuild baseline", window.rebuild_command)
    commands_form.addRow("Capture clip", window.clip_command)
    commands_form.addRow("Switch device prefix", window.switch_device_command_prefix)

    window.allow_broadcaster_commands = QCheckBox("Allow broadcaster")
    window.allow_moderator_commands = QCheckBox("Allow moderators")
    permission_row = QWidget()
    permission_row_layout = QHBoxLayout(permission_row)
    permission_row_layout.setContentsMargins(0, 0, 0, 0)
    permission_row_layout.setSpacing(12)
    permission_row_layout.addWidget(window.allow_broadcaster_commands)
    permission_row_layout.addWidget(window.allow_moderator_commands)
    permission_row_layout.addStretch(1)
    commands_form.addRow("Role bypass", permission_row)

    window.allowed_chat_users = QPlainTextEdit()
    window.allowed_chat_users.setPlaceholderText("One Twitch username per line")
    window.allowed_chat_users.setFixedHeight(120)
    window.allowed_chat_users.setMinimumWidth(0)
    allowed_users_col = QWidget()
    allowed_users_col_layout = QVBoxLayout(allowed_users_col)
    allowed_users_col_layout.setContentsMargins(0, 0, 0, 0)
    allowed_users_col_layout.setSpacing(4)
    allowed_users_col_layout.addWidget(window.allowed_chat_users)
    allowed_users_hint = QLabel("One Twitch username per line.")
    allowed_users_hint.setStyleSheet("color: #bdbdbd;")
    allowed_users_col_layout.addWidget(allowed_users_hint)
    commands_form.addRow("Allowed users", allowed_users_col)

    window.send_command_responses = QCheckBox("Send to chat")
    commands_form.addRow("Command responses", window.send_command_responses)

    left_col = QVBoxLayout()
    left_col.addWidget(alerts_group)
    left_col.addWidget(clips_group)
    left_col.addWidget(general_group)
    left_col.addStretch(1)

    right_col = QVBoxLayout()
    right_col.addWidget(twitch_group)
    right_col.addWidget(commands_section)
    right_col.addStretch(1)

    columns.addLayout(left_col, 1)
    columns.addLayout(right_col, 1)
    content_layout.addLayout(columns, 1)
    window.save_settings_button = QPushButton("Save Settings")
    window.save_settings_button.clicked.connect(window.save_all_settings)
    content_layout.addWidget(window.save_settings_button)
    window.tabs.addTab(tab, "Settings")
