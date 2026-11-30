"""归一化面板：录入内参/目标、历史管理（可直接编辑）、归一化结果与 CSV 导入导出。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..normalize import (
    BAND_PICK_ALL,
    BAND_PICK_LABELS,
    ORIGIN_UNKNOWN,
    band_pick_label,
    coerce_band_pick,
    origin_label,
)
from . import icons, theme
from .tablefmt import NumberDelegate, full_precision
from .widgets import ElidedLabel

HISTORY_HEADERS = ["类型", "名称", "分组", "泳道数", "口径", "条带", "来源文件"]
HISTORY_KIND_COLUMN = 0
HISTORY_PICK_COLUMN = 5
ORIGIN_TIP = (
    "这组数字是按哪套背景口径测出来的：\n"
    "· ROI 基线 —— ROI 定量（ImageJ 式橡皮筋基线）\n"
    "· 局部背景 —— 自动检测（环形中值局部背景）\n"
    "两套口径不可互相比较，同一分组里混用时归一化会拒绝配对。"
)
BAND_PICK_TIP = (
    "一个泳道里有上下两条带时，这条记录取哪一条：\n"
    "· 合并全部 —— 两条加起来\n"
    "· 只取上面那条 / 只取下面那条 —— 按图像位置取，不按谁更亮\n"
    "双击可改；改的是聚合方式，不需要重新定量。\n"
    "从 CSV 导入的记录只有合计值、没有逐条带明细，改不了。"
)
RESULT_HEADERS = ["分组", "泳道", "目标值", "内参值", "归一化", "Fold Change", "备注"]
RESULT_NOTE_COLUMN = 6

# 跨口径的行：比值被核心层拒绝计算了，这不是"仅供参考"，是"这行不能用"
CROSS_ORIGIN_BG = QColor(72, 30, 32)
CROSS_ORIGIN_FG = QColor("#ff8a80")
NOTE_FG = QColor(theme.WARN)
FOLD_FG = QColor(theme.ACCENT_HOVER)

KIND_LC_LABEL = "内参 LC"
KIND_TARGET_LABEL = "目标蛋白"
DEFAULT_RESULT_HINT = "尚无归一化结果。加入同组的内参与目标后自动计算。"
DEFAULT_SOURCE_HINT = "当前膜：尚未定量（先框选 ROI 或点「自动检测」）"


def kind_to_label(kind: str) -> str:
    return KIND_LC_LABEL if kind == "loading_control" else KIND_TARGET_LABEL


def label_to_kind(label: str) -> str:
    return "loading_control" if "内参" in label or "LC" in label.upper() else "target"


def label_to_band_pick(label: str) -> str:
    """下拉里的中文回到核心层的取值；认不出就按“合并全部”。"""
    for value, text in BAND_PICK_LABELS.items():
        if text == label:
            return value
    return BAND_PICK_ALL


def is_cross_origin(row) -> bool:
    """两侧背景口径都已知且不同——核心层会拒绝给出比值。"""
    known = {
        getattr(row, "loading_control_origin", ORIGIN_UNKNOWN),
        getattr(row, "target_origin", ORIGIN_UNKNOWN),
    } - {ORIGIN_UNKNOWN}
    return len(known) > 1


class _ComboDelegate(QStyledItemDelegate):
    """双击弹下拉的单元格：候选项固定，选完把文案写回模型。"""

    labels: list[str] = []

    def createEditor(self, parent, option, index):  # noqa: N802 - Qt API
        combo = QComboBox(parent)
        combo.addItems(self.labels)
        return combo

    def setEditorData(self, editor, index):  # noqa: N802 - Qt API
        current = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        editor.setCurrentIndex(self.labels.index(current) if current in self.labels else 0)

    def setModelData(self, editor, model, index):  # noqa: N802 - Qt API
        model.setData(index, editor.currentText(), Qt.ItemDataRole.EditRole)


class KindDelegate(_ComboDelegate):
    """历史表“类型”列：只能选内参 / 目标蛋白。"""

    labels = [KIND_LC_LABEL, KIND_TARGET_LABEL]

    def setEditorData(self, editor, index):  # noqa: N802 - Qt API
        current = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        editor.setCurrentIndex(1 if label_to_kind(current) == "target" else 0)


class BandPickDelegate(_ComboDelegate):
    """历史表“条带”列：合并全部 / 只取上面那条 / 只取下面那条。"""

    labels = list(BAND_PICK_LABELS.values())


def _make_table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.ResizeToContents
    )
    table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.ResizeToContents
    )
    table.horizontalHeader().setStretchLastSection(True)
    return table


def _numeric_item(value: float | int | None, tooltip: str = "") -> QTableWidgetItem:
    item = QTableWidgetItem()
    if value is None:
        item.setText("—")
    else:
        item.setData(Qt.ItemDataRole.EditRole, value)
    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    tips = [tooltip] if tooltip else []
    if isinstance(value, float):
        tips.append(f"精确值：{full_precision(value)}")
    if tips:
        item.setToolTip("\n".join(tips))
    return item


def _short_note(note: str) -> str:
    """备注列里的短判词：完整原因在下方警告栏与 tooltip 里，单元格只放结论。"""
    text = str(note or "")
    if len(text) <= 14:
        return text
    head = text.split("（", 1)[0].strip()
    if 4 <= len(head) <= 14:
        return head
    return text[:13] + "…"


def _side_tip(role: str, name: str, row, prefix: str) -> str:
    """结果表里某一侧的溯源提示：口径 + 条带策略 + 这个泳道实际采用的条带。"""
    origin = origin_label(getattr(row, f"{prefix}_origin", ORIGIN_UNKNOWN))
    pick = band_pick_label(getattr(row, f"{prefix}_band_pick", BAND_PICK_ALL))
    bands = tuple(getattr(row, f"{prefix}_bands", ()) or ())
    used = "、".join(f"B{b}" for b in bands) if bands else "—"
    return f"{role}：{name}\n口径：{origin}\n条带策略：{pick}\n本泳道采用：{used}"


def _text_item(text: str, tooltip: str = "", editable: bool = False) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    if tooltip:
        item.setToolTip(tooltip)
    if not editable:
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return item


class NormalizePanel(QWidget):
    addRequested = Signal()
    deleteHistoryRequested = Signal(list)
    historyEdited = Signal(int, str, str, str)  # row, kind, name, group
    historyBandPickChanged = Signal(int, str)  # row, band_pick
    bandPickChanged = Signal(str)  # 录入区的条带策略
    exportLcRequested = Signal()
    importLcRequested = Signal()
    exportNormalizedRequested = Signal()
    controlLaneChanged = Signal(int)
    nextMembraneRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._updating = False
        self._last_suggested = ""
        self._last_rows: list = []
        self._guide_action_payload = ""

        guide_strip = QFrame()
        guide_strip.setObjectName("guideStrip")
        guide_layout = QHBoxLayout(guide_strip)
        guide_layout.setContentsMargins(8, 5, 8, 5)
        guide_layout.setSpacing(6)
        self._guide_label = ElidedLabel(
            "1. 录内参膜 → 2. 录目标膜（同分组）→ 自动计算 Fold Change"
        )
        self._guide_btn = QPushButton("")
        self._guide_btn.setObjectName("accentButton")
        self._guide_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._guide_btn.hide()
        self._guide_btn.clicked.connect(self._on_guide_action)
        guide_layout.addWidget(self._guide_label, 1)
        guide_layout.addWidget(self._guide_btn)

        entry_box = QGroupBox("① 录入当前膜")
        self._source_chip = ElidedLabel(DEFAULT_SOURCE_HINT)
        self._source_chip.setObjectName("sourceChip")

        self._lc_radio = QPushButton(KIND_LC_LABEL)
        self._lc_radio.setObjectName("segLeft")
        self._lc_radio.setCheckable(True)
        self._lc_radio.setChecked(True)
        self._target_radio = QPushButton(KIND_TARGET_LABEL)
        self._target_radio.setObjectName("segRight")
        self._target_radio.setCheckable(True)
        group = QButtonGroup(self)
        group.setExclusive(True)
        group.addButton(self._lc_radio)
        group.addButton(self._target_radio)

        kind_row = QHBoxLayout()
        kind_row.setSpacing(0)
        kind_label = QLabel("类型")
        kind_label.setObjectName("dimHint")
        kind_row.addWidget(kind_label)
        kind_row.addSpacing(8)
        kind_row.addWidget(self._lc_radio, 1)
        kind_row.addWidget(self._target_radio, 1)

        self._protein_edit = QLineEdit("Actin")
        self._protein_edit.setPlaceholderText("Actin / GAPDH / PAD4")
        self._group_edit = QLineEdit("默认")
        self._group_edit.setPlaceholderText("同组自动配对")

        fields_grid = QGridLayout()
        fields_grid.setContentsMargins(0, 0, 0, 0)
        fields_grid.setHorizontalSpacing(6)
        fields_grid.setVerticalSpacing(6)
        p_label = QLabel("蛋白")
        p_label.setObjectName("dimHint")
        g_label = QLabel("分组")
        g_label.setObjectName("dimHint")
        fields_grid.addWidget(p_label, 0, 0)
        fields_grid.addWidget(self._protein_edit, 0, 1)
        fields_grid.addWidget(g_label, 0, 2)
        fields_grid.addWidget(self._group_edit, 0, 3)
        fields_grid.setColumnStretch(1, 3)
        fields_grid.setColumnStretch(3, 2)

        # 双条带按位置取，不按强弱：想要的那个修饰态分子量不变，亮度会变
        self._pick_combo = QComboBox()
        for value, label in BAND_PICK_LABELS.items():
            self._pick_combo.addItem(label, value)
        self._pick_combo.setToolTip(BAND_PICK_TIP)
        self._pick_combo.currentIndexChanged.connect(self._on_pick_combo_changed)

        add_button = QPushButton("加入配对列表")
        add_button.setObjectName("accentButton")
        add_button.setToolTip("把当前定量结果按上面的类型 / 蛋白名 / 分组存入历史（输入框内按回车同样生效）")
        add_button.clicked.connect(self.addRequested)
        self._add_button = add_button
        self._protein_edit.returnPressed.connect(self.addRequested)
        self._group_edit.returnPressed.connect(self.addRequested)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        pick_label = QLabel("条带")
        pick_label.setObjectName("dimHint")
        action_row.addWidget(pick_label)
        action_row.addWidget(self._pick_combo, 1)
        action_row.addWidget(add_button)

        entry_layout = QVBoxLayout(entry_box)
        entry_layout.setSpacing(6)
        entry_layout.addWidget(self._source_chip)
        entry_layout.addLayout(kind_row)
        entry_layout.addLayout(fields_grid)
        entry_layout.addLayout(action_row)

        history_box = QGroupBox("② 已录入膜（双击可改）")
        history_box.setToolTip(
            "每一行是一次定量的结果。类型 / 名称 / 分组 / 条带这四列双击就能改，"
            "改完只重新聚合，不重新定量。"
        )
        self.history_table = _make_table(HISTORY_HEADERS)
        self.history_table.setMinimumHeight(72)
        self.history_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.history_table.setItemDelegateForColumn(
            HISTORY_KIND_COLUMN, KindDelegate(self.history_table)
        )
        self.history_table.setItemDelegateForColumn(
            HISTORY_PICK_COLUMN, BandPickDelegate(self.history_table)
        )
        self.history_table.horizontalHeader().setSectionResizeMode(
            HISTORY_PICK_COLUMN, QHeaderView.ResizeMode.ResizeToContents
        )
        self.history_table.itemChanged.connect(self._on_history_item_changed)
        history_buttons = QHBoxLayout()
        history_buttons.setSpacing(5)
        delete_button = QPushButton("删除")
        delete_button.setObjectName("compactButton")
        delete_button.setIcon(icons.icon("trash", theme.TEXT_DIM, 13))
        delete_button.setToolTip("删除选中的历史记录（表格聚焦时可直接按 Delete，可撤销）")
        export_lc_button = QPushButton("导出内参")
        export_lc_button.setObjectName("compactButton")
        import_lc_button = QPushButton("导入内参")
        import_lc_button.setObjectName("compactButton")
        delete_button.clicked.connect(self._request_delete)
        export_lc_button.clicked.connect(self.exportLcRequested)
        import_lc_button.clicked.connect(self.importLcRequested)
        history_buttons.addWidget(delete_button)
        history_buttons.addStretch(1)
        history_buttons.addWidget(import_lc_button)
        history_buttons.addWidget(export_lc_button)
        history_layout = QVBoxLayout(history_box)
        history_layout.setSpacing(6)
        history_layout.addWidget(self.history_table, 1)
        history_layout.addLayout(history_buttons)
        delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.history_table)
        delete_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        delete_shortcut.activated.connect(self._request_delete)

        result_box = QGroupBox("③ 归一化结果（目标 ÷ 内参）")
        self._control_spin = QSpinBox()
        self._control_spin.setRange(1, 24)
        self._control_spin.setValue(1)
        self._control_spin.setToolTip("fold change 的分母泳道（该泳道 fold change = 1）")
        self._control_spin.valueChanged.connect(self.controlLaneChanged)
        control_row = QHBoxLayout()
        control_row.setSpacing(5)
        ctrl_label = QLabel("基准泳道")
        ctrl_label.setObjectName("dimHint")
        copy_norm_button = QPushButton("复制")
        copy_norm_button.setObjectName("compactButton")
        copy_norm_button.setIcon(icons.icon("copy", theme.TEXT_DIM, 13))
        copy_norm_button.setToolTip("复制全部归一化结果为 TSV，可直接粘贴到 Prism / Excel")
        copy_norm_button.clicked.connect(self.copy_results)
        export_norm_button = QPushButton("导出 CSV")
        export_norm_button.setObjectName("compactButton")
        export_norm_button.setIcon(icons.icon("export_data", theme.TEXT_DIM, 13))
        export_norm_button.clicked.connect(self.exportNormalizedRequested)
        control_row.addWidget(ctrl_label)
        control_row.addWidget(self._control_spin)
        control_row.addStretch(1)
        control_row.addWidget(copy_norm_button)
        control_row.addWidget(export_norm_button)

        self.result_table = _make_table(RESULT_HEADERS)
        self.result_table.setMinimumHeight(88)
        self.result_table.setItemDelegate(NumberDelegate(self.result_table))
        result_header = self.result_table.horizontalHeader()
        result_header.setStretchLastSection(False)
        result_header.setSectionResizeMode(
            RESULT_NOTE_COLUMN, QHeaderView.ResizeMode.ResizeToContents
        )
        self._result_hint = ElidedLabel(DEFAULT_RESULT_HINT)
        self._result_hint.setObjectName("dimHint")
        result_layout = QVBoxLayout(result_box)
        result_layout.setSpacing(6)
        result_layout.addLayout(control_row)
        result_layout.addWidget(self._result_hint)
        result_layout.addWidget(self.result_table, 1)

        tables_splitter = QSplitter(Qt.Orientation.Vertical)
        tables_splitter.setChildrenCollapsible(False)
        tables_splitter.addWidget(history_box)
        tables_splitter.addWidget(result_box)
        tables_splitter.setStretchFactor(0, 2)
        tables_splitter.setStretchFactor(1, 3)
        tables_splitter.setSizes([145, 235])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        layout.addWidget(guide_strip)
        layout.addWidget(entry_box)
        layout.addWidget(tables_splitter, 1)

    # ------------------------------------------------------------------ 取值 / 设值

    def set_current_source_info(
        self, title: str, lane_count: int, origin_text: str, ready: bool
    ) -> None:
        if not ready:
            self._source_chip.setText(DEFAULT_SOURCE_HINT)
            self._source_chip.setStyleSheet("")
            return
        name = title or "当前图像"
        origin_part = f" · {origin_text}" if origin_text else ""
        self._source_chip.setText(f"当前膜：{name} · {lane_count} 个泳道{origin_part}")
        self._source_chip.setStyleSheet(
            f"color: {theme.TEXT}; border-color: {theme.ACCENT_DIM};"
        )

    def set_workflow_status(
        self, text: str, action_label: str = "", action_payload: str = ""
    ) -> None:
        """更新顶部双膜配对进度提示与承接动作按钮。"""
        self._guide_label.setText(text)
        self._guide_action_payload = str(action_payload or "")
        if action_label and self._guide_action_payload:
            self._guide_btn.setText(action_label)
            self._guide_btn.show()
        else:
            self._guide_btn.hide()

    def set_add_emphasized(self, emphasized: bool) -> None:
        """从结果页带入数据准备加入历史时，高亮「加入配对列表」完成确认。"""
        self._add_button.setObjectName("primaryButton" if emphasized else "accentButton")
        theme.repolish(self._add_button)

    def _on_guide_action(self) -> None:
        if self._guide_action_payload:
            self.nextMembraneRequested.emit(self._guide_action_payload)

    def suggest_protein_name(self, name: str) -> None:
        """若用户未手改过蛋白名，填入从文件名提取的建议名。"""
        clean = str(name or "").strip()
        if not clean:
            return
        current = self._protein_edit.text().strip()
        if current in ("", "Actin", self._last_suggested):
            self._protein_edit.setText(clean)
        self._last_suggested = clean

    def focus_protein_input(self) -> None:
        self._protein_edit.setFocus()
        self._protein_edit.selectAll()

    def kind(self) -> str:
        return "loading_control" if self._lc_radio.isChecked() else "target"

    def set_kind(self, kind: str) -> None:
        if kind == "target":
            self._target_radio.setChecked(True)
        else:
            self._lc_radio.setChecked(True)

    def protein_name(self) -> str:
        return self._protein_edit.text().strip()

    def set_protein_name(self, name: str) -> None:
        self._protein_edit.setText(name)

    def group_name(self) -> str:
        return self._group_edit.text().strip() or "默认"

    def set_group_name(self, name: str) -> None:
        self._group_edit.setText(name)

    def control_lane(self) -> int:
        return int(self._control_spin.value())

    def set_control_lane(self, lane: int) -> None:
        self._control_spin.setValue(int(lane))

    def band_pick(self) -> str:
        return str(self._pick_combo.currentData() or BAND_PICK_ALL)

    def set_band_pick(self, pick: str) -> None:
        index = self._pick_combo.findData(coerce_band_pick(pick, strict=False))
        if index >= 0:
            self._pick_combo.setCurrentIndex(index)

    def _on_pick_combo_changed(self, _index: int) -> None:
        if not self._updating:
            self.bandPickChanged.emit(self.band_pick())

    # ------------------------------------------------------------------ 表格刷新

    def set_history(
        self,
        entries: list,
        origins: list | None = None,
        pick_tips: list | None = None,
    ) -> None:
        """origins 与 entries 一一对应，是每条记录的背景口径标签（可缺省）。"""
        origins = list(origins or [])
        pick_tips = list(pick_tips or [])
        self._updating = True
        try:
            self.history_table.setRowCount(len(entries))
            for row, entry in enumerate(entries):
                source = Path(entry.source).name if entry.source else ""
                origin = origins[row] if row < len(origins) else "—"
                extra = pick_tips[row] if row < len(pick_tips) else ""
                pick_tip = BAND_PICK_TIP + (f"\n⚠ {extra}" if extra else "")
                self.history_table.setItem(
                    row, 0, _text_item(kind_to_label(entry.kind), "双击修改类型", editable=True)
                )
                self.history_table.setItem(
                    row, 1, _text_item(entry.name, "双击修改名称", editable=True)
                )
                self.history_table.setItem(
                    row, 2, _text_item(entry.group, "双击修改分组", editable=True)
                )
                self.history_table.setItem(row, 3, _numeric_item(int(entry.lane_count)))
                self.history_table.setItem(row, 4, _text_item(origin, ORIGIN_TIP))
                pick_item = _text_item(
                    band_pick_label(getattr(entry, "band_pick", BAND_PICK_ALL)),
                    pick_tip,
                    editable=True,
                )
                if extra:
                    pick_item.setForeground(NOTE_FG)
                self.history_table.setItem(row, HISTORY_PICK_COLUMN, pick_item)
                self.history_table.setItem(row, 6, _text_item(source, entry.source))
        finally:
            self._updating = False

    def set_rows(self, rows: list) -> None:
        """填归一化结果表。"""
        self._last_rows = list(rows or [])
        self.result_table.setRowCount(len(self._last_rows))
        has_any_note = False
        for row_index, row in enumerate(self._last_rows):
            note = getattr(row, "note", "") or ""
            if note:
                has_any_note = True
            cross = is_cross_origin(row)
            self.result_table.setItem(
                row_index, 0, _text_item(("⛔ " + row.group) if cross else row.group, note)
            )
            self.result_table.setItem(row_index, 1, _numeric_item(int(row.lane), note))
            self.result_table.setItem(
                row_index,
                2,
                _numeric_item(
                    None if row.target is None else float(row.target),
                    note or _side_tip("目标", row.target_name, row, "target"),
                ),
            )
            self.result_table.setItem(
                row_index,
                3,
                _numeric_item(
                    None if row.loading_control is None else float(row.loading_control),
                    note or _side_tip("内参", row.loading_control_name, row, "loading_control"),
                ),
            )
            normalized = None if row.normalized is None else round(float(row.normalized), 4)
            self.result_table.setItem(row_index, 4, _numeric_item(normalized, note))
            fold = None if row.fold_change is None else round(float(row.fold_change), 4)
            fold_item = _numeric_item(fold, note)
            if not cross and fold is not None:
                font = fold_item.font()
                font.setBold(True)
                fold_item.setFont(font)
                fold_item.setForeground(FOLD_FG)
            self.result_table.setItem(row_index, 5, fold_item)
            note_item = _text_item(_short_note(note), note)
            self.result_table.setItem(row_index, RESULT_NOTE_COLUMN, note_item)
            self._paint_row(row_index, cross, bool(note))
        # 全表健康无备注时隐藏备注列，按内容宽度完整露出 Fold Change 表头
        self.result_table.setColumnHidden(RESULT_NOTE_COLUMN, not has_any_note)
        result_header = self.result_table.horizontalHeader()
        result_header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)

    def _paint_row(self, row_index: int, cross_origin: bool, has_note: bool) -> None:
        for column in range(self.result_table.columnCount()):
            item = self.result_table.item(row_index, column)
            if item is None:
                continue
            if cross_origin:
                item.setBackground(CROSS_ORIGIN_BG)
                item.setForeground(CROSS_ORIGIN_FG)
            elif has_note and column == RESULT_NOTE_COLUMN:
                item.setForeground(NOTE_FG)

    def cross_origin_rows(self) -> list[int]:
        """整行标红的行号，供测试与自检使用。"""
        return [
            row
            for row in range(self.result_table.rowCount())
            if (item := self.result_table.item(row, RESULT_NOTE_COLUMN)) is not None
            and item.background().color() == CROSS_ORIGIN_BG
        ]

    def set_diagnosis(self, text: str | None) -> None:
        """结果下方的提示：没结果时说原因，有结果但有泳道没配上时给警告。"""
        self._result_hint.setText(text or DEFAULT_RESULT_HINT)
        self._result_hint.setVisible(bool(text) or self.result_table.rowCount() == 0)

    def copy_results(self) -> None:
        if not self._last_rows:
            return
        lines = ["\t".join(RESULT_HEADERS)]
        for row in self._last_rows:
            vals = [
                str(row.group),
                str(int(row.lane)),
                "" if row.target is None else str(float(row.target)),
                "" if row.loading_control is None else str(float(row.loading_control)),
                "" if row.normalized is None else str(round(float(row.normalized), 6)),
                "" if row.fold_change is None else str(round(float(row.fold_change), 6)),
                str(getattr(row, "note", "") or ""),
            ]
            lines.append("\t".join(vals))
        QGuiApplication.clipboard().setText("\n".join(lines))

    # ------------------------------------------------------------------ 编辑 / 删除

    def _on_history_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating:
            return
        if item.column() == HISTORY_PICK_COLUMN:
            self.historyBandPickChanged.emit(
                item.row(), label_to_band_pick(item.text())
            )
            return
        if item.column() > 2:
            return
        row = item.row()
        kind_item = self.history_table.item(row, 0)
        name_item = self.history_table.item(row, 1)
        group_item = self.history_table.item(row, 2)
        if kind_item is None or name_item is None or group_item is None:
            return
        self.historyEdited.emit(
            row,
            label_to_kind(kind_item.text()),
            name_item.text(),
            group_item.text(),
        )

    def _request_delete(self) -> None:
        rows = sorted(
            {index.row() for index in self.history_table.selectionModel().selectedRows()}
        )
        if rows:
            self.deleteHistoryRequested.emit(rows)
