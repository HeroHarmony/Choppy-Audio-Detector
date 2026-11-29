"""Service helpers for Playground marker manager data mapping."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MarkerManagerEntry:
    source_kind: str
    source_label: str
    mode: str
    marker_ms: int
    detail: dict[str, str]


@dataclass
class MarkerManagerSavePayload:
    user_markers: list[int]
    user_details: dict[int, dict[str, str]]
    detected_reviews: dict[str, dict[int, dict[str, str]]]


def build_marker_manager_entries(
    *,
    user_markers: list[int],
    detected_standard: list[int],
    detected_fast: list[int],
    user_details: dict[int, dict[str, str]],
    detected_reviews: dict[str, dict[int, dict[str, str]]],
) -> list[MarkerManagerEntry]:
    entries: list[MarkerManagerEntry] = []
    for marker_ms in sorted(set(int(v) for v in user_markers)):
        entries.append(
            MarkerManagerEntry(
                source_kind="user",
                source_label="User",
                mode="user",
                marker_ms=int(marker_ms),
                detail=dict(user_details.get(int(marker_ms), {})),
            )
        )
    standard_reviews = dict(detected_reviews.get("standard", {}))
    fast_reviews = dict(detected_reviews.get("fast", {}))
    for marker_ms in sorted(set(int(v) for v in detected_standard)):
        entries.append(
            MarkerManagerEntry(
                source_kind="detected",
                source_label="Detected (standard)",
                mode="standard",
                marker_ms=int(marker_ms),
                detail=dict(standard_reviews.get(int(marker_ms), {})),
            )
        )
    for marker_ms in sorted(set(int(v) for v in detected_fast)):
        entries.append(
            MarkerManagerEntry(
                source_kind="detected",
                source_label="Detected (fast)",
                mode="fast",
                marker_ms=int(marker_ms),
                detail=dict(fast_reviews.get(int(marker_ms), {})),
            )
        )

    source_order = {"user": 0, "standard": 1, "fast": 2}
    entries.sort(key=lambda it: (int(it.marker_ms), source_order.get(str(it.mode), 9)))
    return entries


def build_marker_manager_save_payload(
    *,
    base_user_markers: list[int],
    entries: list[MarkerManagerEntry],
    row_values: list[dict[str, object]],
) -> MarkerManagerSavePayload:
    new_user_markers = set(int(v) for v in base_user_markers)
    user_details: dict[int, dict[str, str]] = {}
    detected_reviews: dict[str, dict[int, dict[str, str]]] = {"standard": {}, "fast": {}}

    for entry, value in zip(entries, row_values):
        marker_ms = int(entry.marker_ms)
        severity = str(value.get("severity", "")).strip()
        glitch_type = str(value.get("type", "")).strip()
        shape = str(value.get("shape", "")).strip()
        review = str(value.get("review", "")).strip()
        notes = str(value.get("notes", "")).strip()
        promote = bool(value.get("promote", False))

        if entry.source_kind == "user":
            user_details[marker_ms] = {
                "severity": severity,
                "type": glitch_type,
                "shape": shape,
                "notes": notes,
            }
            continue

        if entry.mode in ("standard", "fast"):
            detected_reviews[entry.mode][marker_ms] = {
                "review": review,
                "severity": severity,
                "type": glitch_type,
                "shape": shape,
                "notes": notes,
            }
        if promote:
            new_user_markers.add(marker_ms)
            user_details[marker_ms] = {
                "severity": severity,
                "type": glitch_type,
                "shape": shape,
                "notes": notes,
            }

    return MarkerManagerSavePayload(
        user_markers=sorted(new_user_markers),
        user_details=user_details,
        detected_reviews=detected_reviews,
    )

