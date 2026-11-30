"""Fusion 深色科研工作室主题：QPalette + QSS，青蓝色系现代配色。"""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

ACCENT = "#38bdf8"
ACCENT_HOVER = "#7dd3fc"
ACCENT_PRESSED = "#0284c7"
ACCENT_DIM = "#1d6f96"
BG_WINDOW = "#161b24"
BG_PANEL = "#1b212c"
BG_CARD = "#1f2633"
BG_BASE = "#0f1217"
BG_ALT = "#141922"
BG_RAISED = "#262f3e"
BORDER = "#2c3546"
BORDER_LIGHT = "#3c485e"
TEXT = "#eef2f6"
TEXT_DIM = "#94a3b8"
TEXT_BRIGHT = "#f8fafc"
TEXT_DISABLED = "#4b5563"
TEXT_FAINT = "#64748b"
WARN = "#fbbf24"
ERROR = "#fb7185"
OK = "#34d399"

# ---------------------------------------------------------------- 画布 / 图表配色
# 画布（canvas.py）与剖面图（profile_panel.py）共用此唯一颜色源。
CANVAS_BG = BG_BASE
ROI_LINE = "#38bdf8"
ROI_FILL_RGBA = (56, 189, 248, 10)
HANDLE_BORDER = "#0b1724"
SEPARATOR = "#f59e0b"
SEPARATOR_HOVER = "#fbbf24"
SEPARATOR_FOCUS = "#fde047"
RULER = "#ec4899"
BAND_DRAW = "#34d399"
RESULT_BOX = "#10b981"
RESULT_BOX_SAT = "#f59e0b"
RESULT_BOX_WEAK = "#94a3b8"  # 低于检出限：压暗，不抢高信噪比条带的注意力
SELECT = ACCENT
SELECT_FILL_RGBA = (56, 189, 248, 42)
GUIDE_RGBA = (148, 163, 184, 95)
BASELINE = WARN
LANE_LABEL = "#cbd5e1"
PLOT_REGION_RGBA = ((56, 189, 248, 22), (255, 255, 255, 7))
PLOT_FILL_RGBA = (56, 189, 248, 72)

FONT_FAMILIES = (
    "Microsoft YaHei UI",
    "Microsoft YaHei",
    "Segoe UI",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "PingFang SC",
    "SimHei",
    "sans-serif",
)
FONT_POINT_SIZE = 9.5


def _palette() -> QPalette:
    palette = QPalette()
    groups = (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive)
    roles = {
        QPalette.ColorRole.Window: BG_WINDOW,
        QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: BG_BASE,
        QPalette.ColorRole.AlternateBase: BG_ALT,
        QPalette.ColorRole.ToolTipBase: BG_RAISED,
        QPalette.ColorRole.ToolTipText: TEXT,
        QPalette.ColorRole.Text: TEXT,
        QPalette.ColorRole.PlaceholderText: TEXT_FAINT,
        QPalette.ColorRole.Button: BG_PANEL,
        QPalette.ColorRole.ButtonText: TEXT,
        QPalette.ColorRole.BrightText: ERROR,
        QPalette.ColorRole.Highlight: ACCENT,
        QPalette.ColorRole.HighlightedText: "#071b29",
        QPalette.ColorRole.Link: ACCENT,
        QPalette.ColorRole.Light: BORDER_LIGHT,
        QPalette.ColorRole.Midlight: BORDER,
        QPalette.ColorRole.Mid: BORDER,
        QPalette.ColorRole.Dark: BG_BASE,
        QPalette.ColorRole.Shadow: "#000000",
    }
    for group in groups:
        for role, color in roles.items():
            palette.setColor(group, role, QColor(color))
    disabled = QPalette.ColorGroup.Disabled
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(disabled, role, QColor(TEXT_DISABLED))
    palette.setColor(disabled, QPalette.ColorRole.Highlight, QColor(ACCENT_DIM))
    palette.setColor(disabled, QPalette.ColorRole.Base, QColor(BG_WINDOW))
    return palette


_QSS = f"""
QWidget {{
    outline: none;
}}
QMainWindow::separator {{
    background: {BORDER};
    width: 2px;
    height: 2px;
}}
QMainWindow::separator:hover {{
    background: {ACCENT_DIM};
}}

QToolBar {{
    background: {BG_PANEL};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 4px 8px;
    spacing: 3px;
}}
QToolBar::separator {{
    background: {BORDER};
    width: 1px;
    margin: 5px 5px;
}}
QToolButton {{
    background: transparent;
    color: {TEXT};
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 8px;
}}
QToolButton:hover {{
    background: {BG_RAISED};
    border-color: {BORDER_LIGHT};
}}
QToolButton:pressed {{
    background: {BG_BASE};
}}
QToolButton:checked {{
    background: rgba(56, 189, 248, 0.16);
    border-color: {ACCENT_DIM};
    color: {ACCENT};
    font-weight: 600;
}}
QToolButton:disabled {{
    color: {TEXT_DISABLED};
}}
QToolButton#primaryButton, QPushButton#primaryButton {{
    background: {ACCENT};
    color: #071b29;
    font-weight: 600;
    border: 1px solid {ACCENT};
    border-radius: 6px;
    padding: 5px 12px;
}}
QToolButton#primaryButton:hover, QPushButton#primaryButton:hover {{
    background: {ACCENT_HOVER};
    border-color: {ACCENT_HOVER};
}}
QToolButton#primaryButton:pressed, QPushButton#primaryButton:pressed {{
    background: {ACCENT_PRESSED};
    border-color: {ACCENT_PRESSED};
}}
QToolButton#primaryButton:disabled, QPushButton#primaryButton:disabled {{
    background: {BG_RAISED};
    border-color: {BORDER};
    color: {TEXT_DISABLED};
}}

QPushButton {{
    background: {BG_RAISED};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 4px 11px;
    min-height: 18px;
}}
QPushButton:hover {{
    border-color: {ACCENT_DIM};
    background: #2f3a4c;
}}
QPushButton:pressed {{
    background: {BG_BASE};
}}
QPushButton:disabled {{
    color: {TEXT_DISABLED};
    background: {BG_PANEL};
    border-color: {BORDER};
}}
QPushButton:default {{
    border-color: {ACCENT_DIM};
}}
QPushButton:focus {{
    border: 1px solid {ACCENT};
}}
QToolButton:focus {{
    border: 1px solid {ACCENT_DIM};
}}
QPushButton#accentButton {{
    background: rgba(56, 189, 248, 0.14);
    color: {ACCENT_HOVER};
    border: 1px solid {ACCENT_DIM};
    font-weight: 600;
}}
QPushButton#accentButton:hover {{
    background: rgba(56, 189, 248, 0.24);
    border-color: {ACCENT};
    color: {TEXT_BRIGHT};
}}
QPushButton#accentButton:pressed {{
    background: rgba(56, 189, 248, 0.32);
}}
QPushButton#accentButton:disabled {{
    background: {BG_PANEL};
    border-color: {BORDER};
    color: {TEXT_DISABLED};
}}
QPushButton#compactButton {{
    background: {BG_RAISED};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 3px 9px;
    min-height: 16px;
}}
QPushButton#compactButton:hover {{
    border-color: {ACCENT_DIM};
    background: #2f3a4c;
}}
QPushButton#compactButton:disabled {{
    color: {TEXT_DISABLED};
    background: {BG_PANEL};
}}

QPushButton#segLeft {{
    background: {BG_BASE};
    color: {TEXT_DIM};
    border: 1px solid {BORDER};
    border-right: none;
    border-top-left-radius: 6px;
    border-bottom-left-radius: 6px;
    border-top-right-radius: 0;
    border-bottom-right-radius: 0;
    padding: 4px 10px;
}}
QPushButton#segRight {{
    background: {BG_BASE};
    color: {TEXT_DIM};
    border: 1px solid {BORDER};
    border-top-left-radius: 0;
    border-bottom-left-radius: 0;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
    padding: 4px 10px;
}}
QPushButton#segLeft:checked, QPushButton#segRight:checked {{
    background: rgba(56, 189, 248, 0.18);
    color: {ACCENT_HOVER};
    border-color: {ACCENT_DIM};
    font-weight: 600;
}}
QPushButton#segLeft:hover:!checked, QPushButton#segRight:hover:!checked {{
    color: {TEXT};
    background: {BG_RAISED};
}}

QSlider::handle:horizontal:focus {{
    background: {ACCENT_HOVER};
    border: 2px solid {ACCENT};
}}

QTabWidget::pane {{
    border: none;
    border-top: 1px solid {BORDER};
    background: {BG_WINDOW};
}}
QTabBar::tab {{
    background: transparent;
    color: {TEXT_DIM};
    border: none;
    border-bottom: 2px solid transparent;
    padding: 7px 14px;
    margin-right: 2px;
    font-weight: 500;
}}
QTabBar::tab:hover {{
    color: {TEXT};
}}
QTabBar::tab:selected {{
    color: {ACCENT};
    border-bottom: 2px solid {ACCENT};
    font-weight: 600;
}}

/* 文档标签栏：浏览器式页签，顶部亮条指示激活标签 */
QTabBar#docTabBar {{
    background: {BG_PANEL};
    border: none;
    border-bottom: 1px solid {BORDER};
}}
QTabBar#docTabBar::tab {{
    background: transparent;
    color: {TEXT_DIM};
    border: 1px solid transparent;
    border-top: 2px solid transparent;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 5px 10px;
    margin: 4px 2px 0 3px;
    min-width: 72px;
    max-width: 190px;
}}
QTabBar#docTabBar::tab:hover {{
    color: {TEXT};
    background: {BG_CARD};
}}
QTabBar#docTabBar::tab:selected {{
    background: {BG_WINDOW};
    color: {TEXT_BRIGHT};
    border-color: {BORDER};
    border-top: 2px solid {ACCENT};
    border-bottom: 1px solid {BG_WINDOW};
    font-weight: 600;
}}
QTabBar#docTabBar::close-button {{
    subcontrol-position: right;
    padding: 2px;
    border-radius: 3px;
}}
QTabBar#docTabBar::close-button:hover {{
    background: {BG_RAISED};
}}
QTabBar#docTabBar::scroller {{
    width: 24px;
}}

QGroupBox {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 8px;
    padding: 8px 10px 7px 10px;
    font-weight: 600;
    color: {TEXT};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    top: 1px;
    padding: 1px 7px;
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 4px;
    color: {ACCENT};
}}

QTableWidget, QTableView {{
    background: {BG_BASE};
    alternate-background-color: {BG_ALT};
    gridline-color: #1c222e;
    border: 1px solid {BORDER};
    border-radius: 6px;
    selection-background-color: rgba(56, 189, 248, 0.25);
    selection-color: {TEXT_BRIGHT};
}}
QHeaderView::section {{
    background: {BG_PANEL};
    color: {TEXT_DIM};
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    padding: 5px 7px;
    font-weight: 600;
}}
QHeaderView::section:hover {{
    color: {TEXT};
    background: {BG_CARD};
}}
QTableCornerButton::section {{
    background: {BG_PANEL};
    border: none;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_LIGHT};
    border-radius: 4px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: {ACCENT_DIM};
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 9px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER_LIGHT};
    border-radius: 4px;
    min-width: 24px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {ACCENT_DIM};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {BG_BASE};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 4px 7px;
    selection-background-color: {ACCENT_DIM};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background: {BG_PANEL};
    color: {TEXT_DISABLED};
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox QAbstractItemView {{
    background: {BG_RAISED};
    color: {TEXT};
    border: 1px solid {BORDER_LIGHT};
    selection-background-color: rgba(56, 189, 248, 0.25);
}}

QSlider::groove:horizontal {{
    height: 4px;
    background: {BG_BASE};
    border: 1px solid {BORDER};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT_DIM};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {ACCENT};
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: {ACCENT_HOVER};
}}

QCheckBox, QRadioButton {{
    color: {TEXT};
    spacing: 6px;
}}
QCheckBox:disabled, QRadioButton:disabled {{
    color: {TEXT_DISABLED};
}}

QDockWidget {{
    color: {TEXT};
}}
QDockWidget::title {{
    background: {BG_PANEL};
    padding: 6px 10px;
    border-bottom: 1px solid {BORDER};
    font-weight: 600;
}}
QDockWidget::close-button, QDockWidget::float-button {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 0;
}}
QDockWidget::close-button:hover, QDockWidget::float-button:hover {{
    background: {BG_RAISED};
    border-color: {BORDER_LIGHT};
}}

QMenuBar {{
    background: {BG_PANEL};
    color: {TEXT};
    border-bottom: 1px solid {BORDER};
}}
QMenuBar::item {{
    padding: 5px 10px;
    background: transparent;
}}
QMenuBar::item:selected {{
    background: {BG_RAISED};
    border-radius: 4px;
}}
QMenu {{
    background: {BG_RAISED};
    color: {TEXT};
    border: 1px solid {BORDER_LIGHT};
    border-radius: 6px;
    padding: 4px;
}}
QMenu::item {{
    padding: 5px 22px 5px 12px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background: rgba(56, 189, 248, 0.22);
}}
QMenu::item:disabled {{
    color: {TEXT_DISABLED};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 8px;
}}

QStatusBar {{
    background: {BG_PANEL};
    color: {TEXT_DIM};
    border-top: 1px solid {BORDER};
}}
QStatusBar QLabel {{
    color: {TEXT_DIM};
    padding: 0 4px;
}}
QStatusBar QPushButton {{
    padding: 2px 10px;
    min-height: 14px;
}}

QProgressBar {{
    background: {BG_BASE};
    border: 1px solid {BORDER};
    border-radius: 4px;
    max-height: 10px;
}}
QProgressBar::chunk {{
    background: {ACCENT};
    border-radius: 3px;
}}

QToolTip {{
    background: {BG_RAISED};
    color: {TEXT};
    border: 1px solid {ACCENT_DIM};
    border-radius: 4px;
    padding: 5px 8px;
}}

QSplitter::handle {{
    background: {BORDER};
}}
QSplitter::handle:hover {{
    background: {ACCENT_DIM};
}}

QLabel#dimHint {{
    color: {TEXT_DIM};
    font-weight: 400;
}}

QLabel#sourceChip {{
    background: {BG_BASE};
    color: {TEXT_DIM};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 4px 8px;
    font-weight: 400;
}}

QFrame#kpiStrip {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}

#rulerPopup {{
    background: rgba(27, 33, 44, 238);
    border: 1px solid {ACCENT_DIM};
    border-radius: 8px;
}}

QFrame#canvasHud {{
    background: rgba(15, 18, 23, 215);
    border: 1px solid {BORDER_LIGHT};
    border-radius: 8px;
}}
QFrame#canvasHud QToolButton, QFrame#canvasHud QPushButton {{
    background: transparent;
    color: {TEXT_DIM};
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 3px 6px;
    min-height: 16px;
}}
QFrame#canvasHud QToolButton:hover, QFrame#canvasHud QPushButton:hover {{
    background: {BG_RAISED};
    color: {TEXT_BRIGHT};
    border-color: {BORDER_LIGHT};
}}
QFrame#canvasHud QToolButton:checked {{
    background: rgba(56, 189, 248, 0.18);
    color: {ACCENT};
    border-color: {ACCENT_DIM};
}}

QFrame#workflowBar {{
    background: {BG_PANEL};
    border: none;
    border-bottom: 1px solid {BORDER};
}}
QPushButton[stepState="current"] {{
    background: rgba(56, 189, 248, 0.16);
    color: {ACCENT_HOVER};
    border: 1px solid {ACCENT_DIM};
    border-radius: 10px;
    padding: 2px 9px;
    font-weight: 600;
    min-height: 16px;
}}
QPushButton[stepState="done"] {{
    background: rgba(52, 211, 153, 0.12);
    color: {OK};
    border: 1px solid #1f6f58;
    border-radius: 10px;
    padding: 2px 8px;
    min-height: 16px;
}}
QPushButton[stepState="todo"] {{
    background: transparent;
    color: {TEXT_FAINT};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 2px 8px;
    min-height: 16px;
}}
QPushButton[stepState="current"]:hover,
QPushButton[stepState="done"]:hover,
QPushButton[stepState="todo"]:hover {{
    border-color: {ACCENT};
    color: {TEXT_BRIGHT};
}}
QFrame#welcomeCard {{
    background: {BG_CARD};
    border: 1px dashed {BORDER_LIGHT};
    border-radius: 12px;
}}
QLabel#welcomeStepPill {{
    background: {BG_BASE};
    color: {TEXT_DIM};
    border: 1px solid {BORDER};
    border-radius: 9px;
    padding: 3px 8px;
}}
QPushButton#recentChip {{
    background: {BG_BASE};
    color: {TEXT_DIM};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 3px 8px;
    min-height: 16px;
}}
QPushButton#recentChip:hover {{
    border-color: {ACCENT_DIM};
    color: {TEXT};
    background: {BG_RAISED};
}}
QFrame#emptyStateCard {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
QFrame#guideStrip {{
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid {ACCENT_DIM};
    border-radius: 6px;
}}
"""


def app_font(point_size: float | None = None) -> QFont:
    """带回退族的界面字体：雅黑缺失时不至于掉成方框。

    ``point_size`` 给了就用它（界面设置里的"字体大小"），否则用主题默认值。
    """
    font = QFont(FONT_FAMILIES[0])
    font.setFamilies(list(FONT_FAMILIES))
    font.setPointSizeF(
        FONT_POINT_SIZE if point_size is None else max(1.0, float(point_size))
    )
    return font


def repolish(widget) -> None:
    """动态切换 objectName / 属性后重新应用 QSS，同时保住用户调大过的字号。"""
    font = widget.font()
    pt = float(font.pointSizeF())
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    if pt > 0 and abs(float(widget.font().pointSizeF()) - pt) > 1e-4:
        updated = widget.font()
        updated.setPointSizeF(pt)
        widget.setFont(updated)


def apply_theme(app: QApplication) -> None:
    """应用 Fusion 深色主题与统一 QSS。"""
    app.setStyle("Fusion")
    app.setPalette(_palette())
    app.setFont(app_font())
    app.setStyleSheet(_QSS)
