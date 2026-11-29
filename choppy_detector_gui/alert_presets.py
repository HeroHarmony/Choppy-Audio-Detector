"""Sensitivity presets for the Settings tab.

A preset only changes how many hits it takes before the bot posts. The detector
itself (thresholds, methods) is untouched, so presets stay inside what the
sample set was tuned on.
"""

from __future__ import annotations

from typing import Any, Mapping

PRESET_KEYS = ("detections_for_alert", "fast_alert_burst_detections", "dropout_burst_min_count")

SENSITIVITY_PRESETS: dict[str, dict[str, int]] = {
    # Tuned 2026-11-29 on all samples: every glitchy sample alerts at every level,
    # clean samples never do; High additionally catches Santa 18 (11 drops in 20 s).
    # A lower detections_for_alert (3) made clean Sample 3 alert, so it stays 4.
    "low": {"detections_for_alert": 6, "fast_alert_burst_detections": 3, "dropout_burst_min_count": 18},
    "normal": {"detections_for_alert": 4, "fast_alert_burst_detections": 2, "dropout_burst_min_count": 15},
    "high": {"detections_for_alert": 4, "fast_alert_burst_detections": 2, "dropout_burst_min_count": 10},
}

PRESET_LABELS = {"low": "Low", "normal": "Normal", "high": "High", "custom": "Custom"}

PRESET_DESCRIPTIONS = {
    "low": "Posts only for clear, repeated trouble (6 glitches in 3 min, 3 strong ones in 20 s, or 18 dropouts in 20 s).",
    "normal": "Recommended (4 glitches in 3 min, 2 strong ones in 20 s, or 15 dropouts in 20 s).",
    "high": "Posts sooner on dropouts (10 in 20 s); glitch counts as Normal.",
    "custom": "Values were changed on the Advanced tab. Pick a level to replace them.",
}

# Settings-tab switches for which alert types post to chat (alert_config keys).
POST_TO_CHAT_KEYS = (
    ("post_fast_alerts", "A fast glitch burst (orange)"),
    ("post_standard_alerts", "Steady glitches over a few minutes (red)"),
    ("enable_dropout_rate_alerts", "A dropout burst, the helicopter sound (purple)"),
    ("enable_dropout_sustained_alerts", "Dropouts that keep coming for minutes (softer [MINOR] alert)"),
)


def detect_preset(alert_config: Mapping[str, Any] | None) -> str:
    cfg = dict(alert_config or {})
    for name, values in SENSITIVITY_PRESETS.items():
        if all(int(cfg.get(key, -1)) == int(value) for key, value in values.items()):
            return name
    return "custom"


def apply_preset(alert_config: dict[str, Any], name: str) -> dict[str, Any]:
    values = SENSITIVITY_PRESETS.get(name)
    if values:
        alert_config.update(values)
    return alert_config
