"""Presentation constants/helpers for Playground marker manager dialog."""

from __future__ import annotations

SEVERITY_OPTIONS = ["", "low", "medium", "high"]
TYPE_OPTIONS = ["", "cut/drop", "texture/flutter", "quiet/muffled", "unsure"]
SHAPE_OPTIONS = ["", "single", "burst", "sustained"]
REVIEW_OPTIONS = ["", "confirmed", "false_positive", "unsure"]

HEADER_LABELS = [
    "Source",
    "Time",
    "Severity ⓘ",
    "Type ⓘ",
    "Shape ⓘ",
    "Review ⓘ",
    "Notes",
    "Promote ⓘ",
]

HEADER_TOOLTIPS = {
    2: "Severity for this marker: low, medium, or high impact glitch.",
    3: "Closest glitch type: cut/drop, texture/flutter, quiet/muffled, or unsure.",
    4: "Approximate pattern length: single, burst, or sustained.",
    5: "Detected-marker review: confirmed, false_positive, or unsure.",
    7: "For detected markers only: copy this marker into user markers on save.",
}


def type_tooltip(selected_type: str) -> str:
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


def severity_tooltip(selected_severity: str) -> str:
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


def shape_tooltip(selected_shape: str) -> str:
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


def review_tooltip(selected_review: str) -> str:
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

