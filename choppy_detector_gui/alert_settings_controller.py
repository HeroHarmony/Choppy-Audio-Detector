"""Settings-tab Alerts controls, kept in sync with the Advanced widgets.

The Advanced widgets stay the single source of truth for these alert_config
keys (they are what gets saved). The Settings controls write into them, and are
refreshed from them whenever the Advanced values change.
"""

from __future__ import annotations

from choppy_detector_gui.alert_presets import (
    POST_TO_CHAT_KEYS,
    PRESET_DESCRIPTIONS,
    PRESET_KEYS,
    SENSITIVITY_PRESETS,
    detect_preset,
)


def _adv(window, key):
    return window.advanced_widgets.get(f"value:{key}")


def _current_alert_values(window) -> dict:
    values = {}
    for key in PRESET_KEYS:
        widget = _adv(window, key)
        if widget is not None:
            values[key] = window._get_advanced_widget_value(widget, 0)
    return values


def refresh_alert_controls(window) -> None:
    if getattr(window, "_syncing_alert_controls", False):
        return
    window._syncing_alert_controls = True
    try:
        preset = detect_preset(_current_alert_values(window))
        combo = window.alert_sensitivity
        combo.blockSignals(True)
        combo.setCurrentIndex(max(0, combo.findData(preset)))
        combo.blockSignals(False)
        window.alert_sensitivity_hint.setText(PRESET_DESCRIPTIONS.get(preset, ""))
        for key, _label in POST_TO_CHAT_KEYS:
            widget = _adv(window, key)
            checkbox = window.post_to_chat_checkboxes[key]
            if widget is not None:
                checkbox.blockSignals(True)
                checkbox.setChecked(bool(widget.isChecked()))
                checkbox.blockSignals(False)
        cooldown_widget = _adv(window, "alert_cooldown_ms")
        if cooldown_widget is not None:
            window.alert_cooldown_minutes.blockSignals(True)
            window.alert_cooldown_minutes.setValue(int(cooldown_widget.value()) / 60000.0)
            window.alert_cooldown_minutes.blockSignals(False)
    finally:
        window._syncing_alert_controls = False


def _on_sensitivity_changed(window) -> None:
    preset = window.alert_sensitivity.currentData()
    values = SENSITIVITY_PRESETS.get(preset)
    if values:
        for key, value in values.items():
            widget = _adv(window, key)
            if widget is not None:
                widget.setValue(int(value))
    refresh_alert_controls(window)


def _on_post_toggled(window, key: str, checked: bool) -> None:
    widget = _adv(window, key)
    if widget is not None:
        widget.setChecked(bool(checked))


def _on_cooldown_changed(window, minutes: float) -> None:
    widget = _adv(window, "alert_cooldown_ms")
    if widget is not None:
        widget.setValue(int(round(float(minutes) * 60000)))


def wire_alert_controls(window) -> None:
    window.alert_sensitivity.currentIndexChanged.connect(lambda _i: _on_sensitivity_changed(window))
    for key, _label in POST_TO_CHAT_KEYS:
        window.post_to_chat_checkboxes[key].toggled.connect(
            lambda checked, k=key: _on_post_toggled(window, k, checked)
        )
    window.alert_cooldown_minutes.valueChanged.connect(lambda v: _on_cooldown_changed(window, v))
    # Advanced edits flow back to the Settings controls.
    watched = list(PRESET_KEYS) + [k for k, _ in POST_TO_CHAT_KEYS] + ["alert_cooldown_ms"]
    for key in watched:
        widget = _adv(window, key)
        if widget is None:
            continue
        signal = getattr(widget, "valueChanged", None) or getattr(widget, "toggled", None)
        if signal is not None:
            signal.connect(lambda *_args: refresh_alert_controls(window))
