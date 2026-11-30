"""顶部轻量化分步流程引导栏与纯状态推导逻辑。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from . import icons, theme
from .widgets import ElidedLabel

STEP_SPECS: tuple[tuple[int, str, str], ...] = (
    (1, "1 导图", "1"),
    (2, "2 框选", "2"),
    (3, "3 核对", "3"),
    (4, "4 导出", "4"),
)

STEP_TITLES: dict[int, str] = {
    1: "导入膜图",
    2: "框选条带",
    3: "核对结果",
    4: "导出 / 归一化",
}


@dataclass(frozen=True)
class WorkflowAction:
    """引导栏右侧渲染的一个直达操作按钮。"""

    id: str
    label: str
    style: Literal["primary", "accent", "compact"] = "compact"
    tooltip: str = ""
    icon: str = ""


@dataclass(frozen=True)
class WorkflowState:
    """给定当前界面上下文推导出的流程阶段、单句提示与直达动作。"""

    stage: int
    step_title: str
    instruction: str
    actions: tuple[WorkflowAction, ...] = ()
    toolbar_primary: str | None = None


def _short_tab_name(title: str, limit: int = 12) -> str:
    clean = str(title or "").strip() or "下一张膜"
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1] + "…"


def compute_workflow_state(
    *,
    has_image: bool,
    has_roi: bool,
    has_result: bool,
    busy: bool = False,
    tool_name: str = "roi",
    tilt_guide_angle: float | None = None,
    result_stale: bool = False,
    band_count: int = 0,
    lane_count: int = 0,
    results_dirty: bool = False,
    active_panel: str = "adjust",
    current_in_history: bool = False,
    has_session_entries: bool = False,
    session_lc_name: str = "",
    session_target_name: str = "",
    has_lc_in_current_group: bool = False,
    has_target_in_current_group: bool = False,
    has_paired_norm: bool = False,
    paired_group_count: int = 0,
    paired_row_count: int = 0,
    other_unrecorded_tab_title: str = "",
) -> WorkflowState:
    """根据当前分析状态输出清晰的 4 步引导信息，零副作用、便于单测。"""
    # ------------------------------------------------------------ 阶段 1：导图
    if not has_image:
        if has_paired_norm:
            return WorkflowState(
                stage=1,
                step_title=STEP_TITLES[1],
                instruction=(
                    f"已有 {max(1, paired_group_count)} 组归一化配对（{paired_row_count} 行）保留在历史中，"
                    "可直接导出或打开新膜"
                ),
                actions=(
                    WorkflowAction(
                        "export_data",
                        "导出数据",
                        "primary",
                        "导出归一化与跨膜汇总表（Ctrl+E）",
                        "export_data",
                    ),
                    WorkflowAction(
                        "open",
                        "打开图片…",
                        "accent",
                        "打开新的 WB 图片（Ctrl+O）",
                        "open",
                    ),
                ),
                toolbar_primary="export_data",
            )
        if has_session_entries and session_lc_name and not has_paired_norm:
            return WorkflowState(
                stage=1,
                step_title=STEP_TITLES[1],
                instruction=(
                    f"内参「{session_lc_name}」已保留在历史中 · 下一步：打开目标蛋白膜继续定量配对"
                ),
                actions=(
                    WorkflowAction(
                        "open",
                        "打开目标蛋白膜…",
                        "primary",
                        "打开目标蛋白图片继续双膜归一化（Ctrl+O）",
                        "open",
                    ),
                    WorkflowAction(
                        "demo",
                        "载入示例膜试手",
                        "compact",
                        "打开内置 Actin + 目标蛋白 16 位示例双膜",
                        "demo",
                    ),
                ),
                toolbar_primary="open",
            )
        if has_session_entries and session_target_name and not has_paired_norm:
            return WorkflowState(
                stage=1,
                step_title=STEP_TITLES[1],
                instruction=(
                    f"目标「{session_target_name}」已保留在历史中 · 下一步：打开内参膜继续定量配对"
                ),
                actions=(
                    WorkflowAction(
                        "open",
                        "打开内参膜…",
                        "primary",
                        "打开内参图片继续双膜归一化（Ctrl+O）",
                        "open",
                    ),
                    WorkflowAction(
                        "demo",
                        "载入示例膜试手",
                        "compact",
                        "打开内置 Actin + 目标蛋白 16 位示例双膜",
                        "demo",
                    ),
                ),
                toolbar_primary="open",
            )
        return WorkflowState(
            stage=1,
            step_title=STEP_TITLES[1],
            instruction="打开 1 张或多张 WB 图片（支持拖拽/多选），或载入内置双膜示例快速试手",
            actions=(
                WorkflowAction(
                    "open",
                    "打开图片…",
                    "primary",
                    "选择一张或多张 WB 图片（Ctrl+O）",
                    "open",
                ),
                WorkflowAction(
                    "demo",
                    "载入示例膜试手",
                    "accent",
                    "生成内置 16 位 Actin 内参 + 目标蛋白示例膜，零配置走通全流程",
                    "demo",
                ),
            ),
            toolbar_primary="open",
        )

    # ------------------------------------------------------------ 阶段 2：框选
    if not has_result:
        if busy:
            return WorkflowState(
                stage=2,
                step_title=STEP_TITLES[2],
                instruction="正在计算泳道剖面与条带灰度，请稍候…",
                actions=(),
                toolbar_primary=None,
            )
        if tilt_guide_angle is not None:
            return WorkflowState(
                stage=2,
                step_title=STEP_TITLES[2],
                instruction=(
                    f"已测出倾角参考线（{tilt_guide_angle:+.2f}°）：确认画布虚线与条带平行后，点击右侧旋正"
                ),
                actions=(
                    WorkflowAction(
                        "apply_tilt_h",
                        "旋正为水平",
                        "primary",
                        "按测出的倾角将膜旋正为水平",
                    ),
                    WorkflowAction(
                        "clear_tilt",
                        "忽略",
                        "compact",
                        "清除参考线，暂不旋转",
                    ),
                ),
                toolbar_primary=None,
            )
        if tool_name == "ruler":
            return WorkflowState(
                stage=2,
                step_title=STEP_TITLES[2],
                instruction="标尺对齐：沿条带行按住左键拖出一条直线，松手即可一键旋正",
                actions=(
                    WorkflowAction(
                        "tool_roi",
                        "返回框选 ROI",
                        "accent",
                        "切换回「框选 ROI」工具（快捷键 1）",
                        "roi",
                    ),
                ),
                toolbar_primary=None,
            )
        if tool_name == "band":
            return WorkflowState(
                stage=2,
                step_title=STEP_TITLES[2],
                instruction="补画条带：在漏检条带处拖出绿色矩形手动补测",
                actions=(
                    WorkflowAction(
                        "tool_roi",
                        "切回框选 ROI",
                        "accent",
                        "切换回「框选 ROI」工具（快捷键 1）",
                        "roi",
                    ),
                ),
                toolbar_primary=None,
            )
        if has_roi:
            return WorkflowState(
                stage=2,
                step_title=STEP_TITLES[2],
                instruction="已绘制 ROI 区域：点击右侧「ROI 定量」测出灰度，或在图上重新拖出 ROI 框",
                actions=(
                    WorkflowAction(
                        "quantify",
                        "ROI 定量",
                        "primary",
                        "对当前 ROI 内各泳道执行基线扣除定量（Ctrl+R）",
                        "quantify",
                    ),
                    WorkflowAction(
                        "auto_detect",
                        "自动检测",
                        "compact",
                        "整图自动寻找条带（Ctrl+D）",
                        "auto_detect",
                    ),
                ),
                toolbar_primary="quant",
            )
        if tool_name != "roi":
            return WorkflowState(
                stage=2,
                step_title=STEP_TITLES[2],
                instruction="先切到「框选 ROI」工具，再在图上按住左键框出整行条带",
                actions=(
                    WorkflowAction(
                        "tool_roi",
                        "框选 ROI",
                        "primary",
                        "切换到「框选 ROI」工具（快捷键 1）",
                        "roi",
                    ),
                    WorkflowAction(
                        "tool_ruler",
                        "图歪了？校直",
                        "compact",
                        "用标尺工具沿着倾斜条带拖线旋正（快捷键 2）",
                        "ruler",
                    ),
                    WorkflowAction(
                        "auto_detect",
                        "自动检测",
                        "compact",
                        "在整张图上自动识别条带（Ctrl+D）",
                        "auto_detect",
                    ),
                ),
                toolbar_primary=None,
            )
        prefix = (
            f"已有内参「{session_lc_name or '内参'}」· 请在当前目标膜上"
            if (has_lc_in_current_group and not has_target_in_current_group)
            else "在图上"
        )
        return WorkflowState(
            stage=2,
            step_title=STEP_TITLES[2],
            instruction=f"{prefix}按住左键拖出青色 ROI 框住整行条带，松手即自动分道并定量",
            actions=(
                WorkflowAction(
                    "tool_ruler",
                    "图歪了？校直",
                    "compact",
                    "条带倾斜时先用标尺拖线一键旋正（快捷键 2）",
                    "ruler",
                ),
                WorkflowAction(
                    "auto_detect",
                    "自动检测",
                    "compact",
                    "不画 ROI，直接在整图自动识别条带（Ctrl+D）",
                    "auto_detect",
                ),
            ),
            toolbar_primary=None,
        )

    # ------------------------------------------------------------ 阶段 3 vs 4 分界
    stage4_ready = (current_in_history or not results_dirty) and not busy and not result_stale
    if not stage4_ready:
        if busy:
            return WorkflowState(
                stage=3,
                step_title=STEP_TITLES[3],
                instruction="正在重新计算条带灰度与泳道划分，请稍候…",
                actions=(),
                toolbar_primary=None,
            )
        if tilt_guide_angle is not None:
            return WorkflowState(
                stage=3,
                step_title=STEP_TITLES[3],
                instruction=(
                    f"已测出倾角参考线（{tilt_guide_angle:+.2f}°）：确认画布虚线与条带平行后，点击右侧旋正"
                ),
                actions=(
                    WorkflowAction(
                        "apply_tilt_h",
                        "旋正为水平",
                        "primary",
                        "按测出的倾角将膜旋正为水平",
                    ),
                    WorkflowAction(
                        "clear_tilt",
                        "忽略",
                        "compact",
                        "清除参考线，暂不旋转",
                    ),
                ),
                toolbar_primary=None,
            )
        if result_stale:
            return WorkflowState(
                stage=3,
                step_title=STEP_TITLES[3],
                instruction="ROI 或分隔线已改动，等待自动刷新或点击右侧「刷新定量」立即更新",
                actions=(
                    WorkflowAction(
                        "quantify",
                        "刷新定量",
                        "primary",
                        "按最新 ROI 与泳道分隔线重新计算灰度（Ctrl+R）",
                        "quantify",
                    ),
                ),
                toolbar_primary="quant",
            )
        if tool_name == "ruler":
            return WorkflowState(
                stage=3,
                step_title=STEP_TITLES[3],
                instruction="标尺对齐：沿条带拖一条线即可测角旋正；不需要旋转可切回「调整」",
                actions=(
                    WorkflowAction(
                        "tool_adjust",
                        "退出标尺",
                        "accent",
                        "回到「调整」模式修改 ROI 或分隔线（快捷键 4）",
                        "adjust",
                    ),
                ),
                toolbar_primary=None,
            )
        if tool_name == "band":
            return WorkflowState(
                stage=3,
                step_title=STEP_TITLES[3],
                instruction="补画条带：在漏检处拖出绿色矩形框；完成后切回「调整」继续核对",
                actions=(
                    WorkflowAction(
                        "tool_adjust",
                        "完成补画",
                        "accent",
                        "回到「调整」模式（快捷键 4）",
                        "adjust",
                    ),
                ),
                toolbar_primary=None,
            )
        if has_lc_in_current_group and not has_target_in_current_group:
            lc = session_lc_name or "内参"
            actions = [
                WorkflowAction(
                    "send_target",
                    "记为目标并配对",
                    "primary",
                    "将当前定量结果送入归一化并选为「目标蛋白」完成配对",
                    "arrow_right",
                ),
                WorkflowAction(
                    "export_data",
                    "直接导出",
                    "compact",
                    "只导出当前膜的原始灰度 CSV（Ctrl+E）",
                    "export_data",
                ),
            ]
            if active_panel != "results":
                actions.append(
                    WorkflowAction("show_results", "查看结果", "compact", "展开右侧结果表")
                )
            return WorkflowState(
                stage=3,
                step_title=STEP_TITLES[3],
                instruction=(
                    f"已定量 {band_count} 条带 / {lane_count} 泳道（已有内参「{lc}」）："
                    "核对无误后点右侧「记为目标并配对」"
                ),
                actions=tuple(actions[:3]),
                toolbar_primary="export_data",
            )

        actions_s3: list[WorkflowAction] = []
        if active_panel != "results":
            actions_s3.append(
                WorkflowAction("show_results", "查看结果表", "compact", "在右侧打开「2 结果」页核对数值")
            )
        actions_s3.append(
            WorkflowAction(
                "send_lc",
                "记为内参 →",
                "accent",
                "若要做双膜归一化，先将当前膜设为内参（Loading Control）",
                "arrow_right",
            )
        )
        actions_s3.append(
            WorkflowAction(
                "export_data",
                "导出数据",
                "primary",
                "单膜分析完成可直接导出原始灰度 CSV（Ctrl+E）",
                "export_data",
            )
        )
        return WorkflowState(
            stage=3,
            step_title=STEP_TITLES[3],
            instruction=(
                f"已定量 {band_count} 条带 / {lane_count} 泳道 · 拖橙线微调分道（选中按 Delete 删误检），"
                "核对后可直接导出或记为内参"
            ),
            actions=tuple(actions_s3[:3]),
            toolbar_primary="export_data",
        )

    # ------------------------------------------------------------ 阶段 4：导出 / 归一化
    if has_paired_norm:
        tail = (
            WorkflowAction(
                "copy_norm",
                "复制 Fold Change",
                "compact",
                "复制全部归一化与 Fold Change 结果为 TSV，可直接粘贴到 Prism / Excel",
                "copy",
            )
            if active_panel == "normalize"
            else WorkflowAction(
                "show_normalize",
                "查看归一化",
                "accent",
                "查看配对后的归一化比值与 Fold Change 表",
            )
        )
        return WorkflowState(
            stage=4,
            step_title=STEP_TITLES[4],
            instruction=(
                f"归一化完成（共 {max(1, paired_group_count)} 组 / {paired_row_count} 行 Fold Change），"
                "可直接复制或导出结果与展示图"
            ),
            actions=(
                WorkflowAction(
                    "export_data",
                    "导出数据",
                    "primary",
                    "导出原始灰度、归一化结果与跨膜汇总 CSV（Ctrl+E）",
                    "export_data",
                ),
                tail,
            ),
            toolbar_primary="export_data",
        )

    if has_lc_in_current_group and not has_target_in_current_group:
        lc = session_lc_name or "内参"
        if other_unrecorded_tab_title:
            short = _short_tab_name(other_unrecorded_tab_title)
            return WorkflowState(
                stage=4,
                step_title=STEP_TITLES[4],
                instruction=(
                    f"已录入内参「{lc}」· 下一步：切换到「{other_unrecorded_tab_title}」框选目标蛋白条带"
                ),
                actions=(
                    WorkflowAction(
                        "switch_next_tab",
                        f"切到 {short}",
                        "primary",
                        f"切换到标签「{other_unrecorded_tab_title}」框选目标蛋白条带",
                        "arrow_right",
                    ),
                    WorkflowAction(
                        "open",
                        "打开其他膜…",
                        "compact",
                        "打开另一张目标蛋白 WB 图片（Ctrl+O）",
                        "open",
                    ),
                ),
                toolbar_primary="open",
            )
        return WorkflowState(
            stage=4,
            step_title=STEP_TITLES[4],
            instruction=f"已录入内参「{lc}」· 下一步：打开目标蛋白膜并框选 ROI 即可自动配对",
            actions=(
                WorkflowAction(
                    "open",
                    "打开目标蛋白膜…",
                    "primary",
                    "打开目标蛋白图片（Ctrl+O），当前内参历史会自动保留",
                    "open",
                ),
                WorkflowAction(
                    "show_normalize",
                    "查看历史",
                    "compact",
                    "在右侧「3 归一化」查看已录入内参",
                ),
            ),
            toolbar_primary="open",
        )

    if has_target_in_current_group and not has_lc_in_current_group:
        target = session_target_name or "目标蛋白"
        if other_unrecorded_tab_title:
            short = _short_tab_name(other_unrecorded_tab_title)
            return WorkflowState(
                stage=4,
                step_title=STEP_TITLES[4],
                instruction=(
                    f"已录入目标「{target}」· 下一步：切换到「{other_unrecorded_tab_title}」框选内参条带"
                ),
                actions=(
                    WorkflowAction(
                        "switch_next_tab",
                        f"切到 {short}",
                        "primary",
                        f"切换到标签「{other_unrecorded_tab_title}」定量内参",
                        "arrow_right",
                    ),
                    WorkflowAction(
                        "open",
                        "打开内参膜…",
                        "compact",
                        "打开内参图片（Ctrl+O）",
                        "open",
                    ),
                ),
                toolbar_primary="open",
            )
        return WorkflowState(
            stage=4,
            step_title=STEP_TITLES[4],
            instruction=f"已录入目标「{target}」· 下一步：打开内参膜（如 Actin/GAPDH）完成配对",
            actions=(
                WorkflowAction(
                    "open",
                    "打开内参膜…",
                    "primary",
                    "打开内参图片（Ctrl+O）",
                    "open",
                ),
                WorkflowAction(
                    "show_normalize",
                    "查看历史",
                    "compact",
                    "在右侧「3 归一化」查看已录入目标蛋白",
                ),
            ),
            toolbar_primary="open",
        )

    return WorkflowState(
        stage=4,
        step_title=STEP_TITLES[4],
        instruction="当前膜数据已导出 · 可继续打开下一张膜，或导出展示图 / 进入归一化",
        actions=(
            WorkflowAction(
                "open",
                "打开下一张膜…",
                "accent",
                "打开下一张 WB 图片（Ctrl+O）",
                "open",
            ),
            WorkflowAction(
                "export_figure",
                "导出图",
                "compact",
                "导出发表级展示图（Ctrl+Shift+E）",
                "export_figure",
            ),
            WorkflowAction(
                "show_normalize",
                "进入归一化",
                "compact",
                "打开「3 归一化」录入多膜并计算 Fold Change",
            ),
        ),
        toolbar_primary="open",
    )


class WorkflowGuideBar(QFrame):
    """主窗口工作区顶部的 4 步进度与操作引导栏（支持折叠与自适应宽度）。"""

    actionTriggered = Signal(str)
    stepClicked = Signal(int)
    collapsedChanged = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("workflowBar")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._collapsed = False
        self._state = compute_workflow_state(
            has_image=False,
            has_roi=False,
            has_result=False,
        )
        self._action_ids: list[str] = []

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 4, 10, 4)
        root.setSpacing(6)

        self._expanded_box = QWidget(self)
        exp_layout = QHBoxLayout(self._expanded_box)
        exp_layout.setContentsMargins(0, 0, 0, 0)
        exp_layout.setSpacing(6)

        self._step_buttons: list[tuple[int, str, str, QPushButton]] = []
        steps_row = QHBoxLayout()
        steps_row.setContentsMargins(0, 0, 0, 0)
        steps_row.setSpacing(4)
        for step_num, full_label, compact_label in STEP_SPECS:
            btn = QPushButton(full_label, self._expanded_box)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            btn.setProperty("stepState", "todo")
            btn.setToolTip(f"第 {step_num} 步：{STEP_TITLES[step_num]}（点击定位对应面板/工具）")
            btn.clicked.connect(lambda _checked=False, s=step_num: self.stepClicked.emit(s))
            self._step_buttons.append((step_num, full_label, compact_label, btn))
            steps_row.addWidget(btn)
        exp_layout.addLayout(steps_row)

        divider = QFrame(self._expanded_box)
        divider.setFrameShape(QFrame.Shape.VLine)
        divider.setFixedWidth(1)
        divider.setStyleSheet(f"color: {theme.BORDER};")
        exp_layout.addWidget(divider)

        self._instruction = ElidedLabel("", self._expanded_box)
        self._instruction.setObjectName("dimHint")
        exp_layout.addWidget(self._instruction, 1)

        self._action_buttons: list[QPushButton] = []
        for slot in range(3):
            btn = QPushButton("", self._expanded_box)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            btn.hide()
            btn.clicked.connect(lambda _checked=False, idx=slot: self._on_action_clicked(idx))
            self._action_buttons.append(btn)
            exp_layout.addWidget(btn)

        self._collapse_btn = QPushButton("收起", self._expanded_box)
        self._collapse_btn.setObjectName("compactButton")
        self._collapse_btn.setIcon(icons.icon("chevron_up", theme.TEXT_DIM, 12))
        self._collapse_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._collapse_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._collapse_btn.setToolTip("收起引导栏以留出更多空间（可在「视图 → 显示流程引导栏」重新打开）")
        self._collapse_btn.clicked.connect(lambda: self.set_collapsed(True))
        exp_layout.addWidget(self._collapse_btn)

        self._collapsed_box = QWidget(self)
        col_layout = QHBoxLayout(self._collapsed_box)
        col_layout.setContentsMargins(0, 0, 0, 0)
        col_layout.setSpacing(6)
        self._collapsed_summary = ElidedLabel("", self._collapsed_box)
        self._collapsed_summary.setObjectName("dimHint")
        self._expand_btn = QPushButton("展开引导", self._collapsed_box)
        self._expand_btn.setObjectName("compactButton")
        self._expand_btn.setIcon(icons.icon("compass", theme.ACCENT, 13))
        self._expand_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._expand_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._expand_btn.setToolTip("展开顶部 4 步流程引导栏")
        self._expand_btn.clicked.connect(lambda: self.set_collapsed(False))
        col_layout.addWidget(self._collapsed_summary, 1)
        col_layout.addWidget(self._expand_btn)
        self._collapsed_box.hide()

        root.addWidget(self._expanded_box, 1)
        root.addWidget(self._collapsed_box, 1)

        self.set_state(self._state)

    # ------------------------------------------------------------------ 公共接口

    def state(self) -> WorkflowState:
        return self._state

    def stage(self) -> int:
        return int(self._state.stage)

    def instruction_text(self) -> str:
        return self._instruction.text()

    def action_ids(self) -> list[str]:
        return list(self._action_ids)

    def is_collapsed(self) -> bool:
        return bool(self._collapsed)

    def set_collapsed(self, collapsed: bool, *, emit: bool = True) -> None:
        collapsed = bool(collapsed)
        if collapsed == self._collapsed:
            return
        self._collapsed = collapsed
        self._expanded_box.setVisible(not collapsed)
        self._collapsed_box.setVisible(collapsed)
        margin_v = 2 if collapsed else 4
        if self.layout() is not None:
            self.layout().setContentsMargins(10, margin_v, 10, margin_v)
        self.updateGeometry()
        if emit:
            self.collapsedChanged.emit(collapsed)

    def set_state(self, state: WorkflowState) -> None:
        self._state = state
        stage = max(1, min(4, int(state.stage)))

        self._instruction.setText(state.instruction)
        self._instruction.setStyleSheet(
            f"color: {theme.TEXT};" if stage in (3, 4) else ""
        )
        self._collapsed_summary.setText(
            f"流程引导 · 步骤 {stage}/4「{state.step_title}」— {state.instruction}"
        )

        self._action_ids = []
        actions = list(state.actions)[:3]
        for idx, btn in enumerate(self._action_buttons):
            if idx >= len(actions):
                btn.hide()
                continue
            action = actions[idx]
            self._action_ids.append(action.id)
            btn.setText(action.label)
            btn.setToolTip(action.tooltip or action.label)
            if action.style == "primary":
                btn.setObjectName("primaryButton")
                icon_color = "#071b29"
            elif action.style == "accent":
                btn.setObjectName("accentButton")
                icon_color = theme.ACCENT_HOVER
            else:
                btn.setObjectName("compactButton")
                icon_color = theme.TEXT_DIM
            if action.icon:
                btn.setIcon(icons.icon(action.icon, icon_color, 13))
            else:
                btn.setIcon(QIcon())
            theme.repolish(btn)
            btn.show()

        self._sync_step_pills()
        self.updateGeometry()

    # ------------------------------------------------------------------ 内部细节

    def _on_action_clicked(self, slot: int) -> None:
        if 0 <= slot < len(self._action_ids):
            self.actionTriggered.emit(self._action_ids[slot])

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._sync_step_pills()

    def _sync_step_pills(self) -> None:
        stage = max(1, min(4, int(self._state.stage)))
        narrow = self.width() > 0 and self.width() < 880
        for step_num, full_label, compact_label, btn in self._step_buttons:
            if step_num < stage:
                state_name = "done"
            elif step_num == stage:
                state_name = "current"
            else:
                state_name = "todo"
            if btn.property("stepState") != state_name:
                btn.setProperty("stepState", state_name)
                theme.repolish(btn)
            if state_name == "done":
                btn.setIcon(icons.icon("check", theme.OK, 11))
            else:
                btn.setIcon(QIcon())
            if narrow and state_name != "current":
                btn.setText("" if state_name == "done" else compact_label)
            else:
                btn.setText(full_label)


__all__ = [
    "STEP_TITLES",
    "WorkflowAction",
    "WorkflowGuideBar",
    "WorkflowState",
    "compute_workflow_state",
]
