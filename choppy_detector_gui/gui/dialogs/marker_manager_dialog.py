"""Marker manager dialog UI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QSize, QTimer, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QListView,
    QSizePolicy,
    QStyledItemDelegate,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from choppy_detector_gui.marker_manager_presenter import (
    HEADER_LABELS,
    HEADER_TOOLTIPS,
    REVIEW_OPTIONS,
    SEVERITY_OPTIONS,
    SHAPE_OPTIONS,
    TYPE_OPTIONS,
    review_tooltip,
    severity_tooltip,
    shape_tooltip,
    type_tooltip,
)
from choppy_detector_gui.marker_manager_service import MarkerManagerEntry


@dataclass
class MarkerManagerDialogResult:
    row_values: list[dict[str, object]]


def run_marker_manager_dialog(
    *,
    parent,
    wav_path: str,
    entries: list[MarkerManagerEntry],
    format_time: Callable[[int], str],
    on_seek_marker: Callable[[int], None],
    on_start_preview: Callable[[int], int],
    on_stop_preview: Callable[[], None],
) -> MarkerManagerDialogResult | None:
    dialog = QDialog(parent)
    dialog.setWindowTitle(f"Manage Markers - {Path(wav_path).name}")
    dialog.setModal(True)
    dialog.resize(980, 520)
    layout = QVBoxLayout(dialog)
    layout.addWidget(
        QLabel(
            "Review marker labels. Detected rows can be marked as false positives and optionally promoted to user markers."
        )
    )

    table = QTableWidget(len(entries), 8, dialog)
    table.setHorizontalHeaderLabels(HEADER_LABELS)
    for col_idx, tooltip_text in HEADER_TOOLTIPS.items():
        header_item = table.horizontalHeaderItem(col_idx)
        if header_item is not None:
            header_item.setToolTip(tooltip_text)
    table.verticalHeader().setVisible(False)
    table.setAlternatingRowColors(True)
    table.setSortingEnabled(False)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
    combo_input_height = max(20, min(24, table.fontMetrics().height() + 6))
    row_height = combo_input_height + 8

    class _CompactComboItemDelegate(QStyledItemDelegate):
        def sizeHint(self, option, index):
            hinted = super().sizeHint(option, index)
            text_height = option.fontMetrics.height() + 4
            return QSize(hinted.width(), max(18, min(22, text_height)))

    def _build_combo(options: list[str], value: str) -> QComboBox:
        combo = QComboBox()
        combo.setStyleSheet("QComboBox { combobox-popup: 0; }")
        popup_view = QListView(combo)
        popup_view.setWordWrap(False)
        popup_view.setUniformItemSizes(True)
        popup_view.setSpacing(0)
        popup_view.setItemDelegate(_CompactComboItemDelegate(popup_view))
        popup_view.setStyleSheet("QListView::item { height: 19px; padding: 0px 6px; margin: 0px; }")
        combo.setView(popup_view)
        for opt in options:
            combo.addItem(opt)
        combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        combo.setFixedHeight(combo_input_height)
        combo.setMaxVisibleItems(10)
        idx = combo.findText(str(value or ""))
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        return combo

    row_models: list[dict[str, object]] = []

    for row_idx, entry in enumerate(entries):
        source_item = QTableWidgetItem(str(entry.source_label))
        source_item.setFlags(source_item.flags() & ~Qt.ItemIsEditable)
        table.setItem(row_idx, 0, source_item)

        time_item = QTableWidgetItem(format_time(int(entry.marker_ms)))
        time_item.setFlags(time_item.flags() & ~Qt.ItemIsEditable)
        time_item.setData(Qt.UserRole, int(entry.marker_ms))
        time_item.setIcon(parent.style().standardIcon(QStyle.SP_MediaPlay))
        time_item.setToolTip("Click to play marker preview (2s).")
        table.setItem(row_idx, 1, time_item)

        detail = dict(entry.detail or {})
        severity_combo = _build_combo(SEVERITY_OPTIONS, str(detail.get("severity", "")))
        type_combo = _build_combo(TYPE_OPTIONS, str(detail.get("type", "")))
        shape_combo = _build_combo(SHAPE_OPTIONS, str(detail.get("shape", "")))
        review_combo = _build_combo(REVIEW_OPTIONS, str(detail.get("review", "")))
        notes_item = QTableWidgetItem(str(detail.get("notes", "")))
        promote_check = QCheckBox()
        promote_check.setChecked(False)

        severity_combo.setToolTip(severity_tooltip(severity_combo.currentText()))
        severity_combo.currentTextChanged.connect(
            lambda text, combo=severity_combo: combo.setToolTip(severity_tooltip(text))
        )
        type_combo.setToolTip(type_tooltip(type_combo.currentText()))
        type_combo.currentTextChanged.connect(
            lambda text, combo=type_combo: combo.setToolTip(type_tooltip(text))
        )
        shape_combo.setToolTip(shape_tooltip(shape_combo.currentText()))
        shape_combo.currentTextChanged.connect(
            lambda text, combo=shape_combo: combo.setToolTip(shape_tooltip(text))
        )
        review_combo.setToolTip(review_tooltip(review_combo.currentText()))
        review_combo.currentTextChanged.connect(
            lambda text, combo=review_combo: combo.setToolTip(review_tooltip(text))
        )

        if entry.source_kind == "user":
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
                "severity": severity_combo,
                "type": type_combo,
                "shape": shape_combo,
                "review": review_combo,
                "promote": promote_check,
            }
        )

    table.resizeColumnsToContents()
    table.setColumnWidth(0, max(120, max(150, table.columnWidth(0)) - 20))
    table.setColumnWidth(1, max(120, table.columnWidth(1)))
    table.setColumnWidth(2, max(90, max(120, table.columnWidth(2)) - 50))
    table.setColumnWidth(3, max(150, max(200, table.columnWidth(3)) - 50))
    table.setColumnWidth(4, max(90, max(120, table.columnWidth(4)) - 50))
    table.setColumnWidth(5, max(110, max(150, table.columnWidth(5)) - 50))
    table.setColumnWidth(6, max(220, table.columnWidth(6)))
    table.setColumnWidth(7, max(85, table.columnWidth(7)))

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
            time_item.setIcon(parent.style().standardIcon(QStyle.SP_MediaStop))
            time_item.setToolTip("Click to stop marker preview.")
        else:
            time_item.setIcon(parent.style().standardIcon(QStyle.SP_MediaPlay))
            time_item.setToolTip("Click to play marker preview (2s).")

    def _clear_active_preview_state() -> None:
        nonlocal active_preview_row
        if active_preview_row is not None:
            _set_time_cell_preview_state(active_preview_row, playing=False)
        active_preview_row = None
        preview_reset_timer.stop()

    def _stop_marker_preview() -> None:
        on_stop_preview()
        _clear_active_preview_state()

    def _jump_to_row(row_index: int, _column: int) -> None:
        if row_index < 0 or row_index >= table.rowCount():
            return
        marker_item = table.item(row_index, 1)
        if marker_item is None:
            return
        marker_ms = int(marker_item.data(Qt.UserRole) or 0)
        on_seek_marker(marker_ms)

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
        on_seek_marker(marker_ms)
        duration_ms = int(on_start_preview(marker_ms))
        if duration_ms <= 0:
            return
        active_preview_row = row_index
        _set_time_cell_preview_state(row_index, playing=True)
        preview_reset_timer.start(max(120, duration_ms + 80))

    table.cellDoubleClicked.connect(_jump_to_row)
    table.cellClicked.connect(_play_marker_preview)
    preview_reset_timer.timeout.connect(_clear_active_preview_state)
    dialog.finished.connect(lambda _code: _stop_marker_preview())
    layout.addWidget(table, stretch=1)

    button_box = QDialogButtonBox(dialog)
    save_btn = button_box.addButton("Save Labels", QDialogButtonBox.AcceptRole)
    cancel_btn = button_box.addButton(QDialogButtonBox.Cancel)
    layout.addWidget(button_box)

    result_holder: dict[str, object] = {"result": None}

    def _on_save() -> None:
        row_values: list[dict[str, object]] = []
        for row_idx, model in enumerate(row_models):
            notes_item = table.item(row_idx, 6)
            row_values.append(
                {
                    "severity": str(model["severity"].currentText()).strip(),
                    "type": str(model["type"].currentText()).strip(),
                    "shape": str(model["shape"].currentText()).strip(),
                    "review": str(model["review"].currentText()).strip(),
                    "notes": str(notes_item.text()).strip() if notes_item is not None else "",
                    "promote": bool(model["promote"].isChecked()),
                }
            )
        result_holder["result"] = MarkerManagerDialogResult(row_values=row_values)
        dialog.accept()

    save_btn.clicked.connect(_on_save)
    cancel_btn.clicked.connect(lambda: dialog.reject())
    if dialog.exec() != QDialog.Accepted:
        return None
    result = result_holder.get("result")
    return result if isinstance(result, MarkerManagerDialogResult) else None
