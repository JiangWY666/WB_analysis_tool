"""纯 Qt 矢量图标库：基于 24×24 几何网格以 2× DPR 抗锯齿绘制，替代系统老旧位图与易缺字符号。"""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from . import theme

_DPR = 2.0


def _pen(color: QColor, width: float = 1.75, dashed: bool = False) -> QPen:
    pen = QPen(color, width, Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


def _draw_glyph(p: QPainter, name: str, color: QColor) -> None:
    """在 24×24 逻辑坐标系中绘制指定名称的矢量图标。"""
    p.setPen(_pen(color))
    p.setBrush(Qt.BrushStyle.NoBrush)

    if name == "open":
        path = QPainterPath()
        path.moveTo(3, 6.5)
        path.lineTo(9.2, 6.5)
        path.lineTo(11.4, 9.0)
        path.lineTo(20.5, 9.0)
        path.lineTo(20.5, 18.0)
        path.quadTo(20.5, 19.5, 19.0, 19.5)
        path.lineTo(4.5, 19.5)
        path.quadTo(3.0, 19.5, 3.0, 18.0)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(3.0, 11.2), QPointF(20.5, 11.2))
    elif name == "close":
        p.drawRoundedRect(QRectF(3.5, 3.5, 17.0, 17.0), 4.0, 4.0)
        p.drawLine(QPointF(8.8, 8.8), QPointF(15.2, 15.2))
        p.drawLine(QPointF(15.2, 8.8), QPointF(8.8, 15.2))
    elif name == "roi":
        # 四角 L 形取景框 + 内部虚线，表达框选区域
        p.setPen(_pen(color, 1.5, dashed=True))
        p.drawRect(QRectF(5.5, 5.5, 13.0, 13.0))
        p.setPen(_pen(color, 2.0))
        for cx, cy, sx, sy in (
            (4.0, 4.0, 1, 1),
            (20.0, 4.0, -1, 1),
            (4.0, 20.0, 1, -1),
            (20.0, 20.0, -1, -1),
        ):
            p.drawLine(QPointF(cx, cy), QPointF(cx + sx * 3.8, cy))
            p.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * 3.8))
    elif name == "ruler":
        p.save()
        p.translate(12.0, 12.0)
        p.rotate(-38.0)
        p.drawRoundedRect(QRectF(-9.5, -3.2, 19.0, 6.4), 1.4, 1.4)
        for tx in (-6.0, -3.0, 0.0, 3.0, 6.0):
            tick = 2.6 if tx == 0.0 else 1.8
            p.drawLine(QPointF(tx, -3.2), QPointF(tx, -3.2 + tick))
        p.restore()
    elif name == "band":
        p.drawRoundedRect(QRectF(4.0, 6.0, 16.0, 12.0), 2.2, 2.2)
        p.drawLine(QPointF(12.0, 9.0), QPointF(12.0, 15.0))
        p.drawLine(QPointF(9.0, 12.0), QPointF(15.0, 12.0))
    elif name == "adjust":
        for y, knob_x in ((6.5, 9.0), (12.0, 15.5), (17.5, 10.5)):
            p.drawLine(QPointF(4.0, y), QPointF(20.0, y))
            p.setBrush(color)
            p.drawEllipse(QPointF(knob_x, y), 2.1, 2.1)
            p.setBrush(Qt.BrushStyle.NoBrush)
    elif name == "auto_detect":
        # 四角星 + 扫描线框
        star = QPainterPath()
        star.moveTo(12.0, 3.5)
        star.quadTo(12.5, 10.5, 19.5, 11.0)
        star.quadTo(12.5, 11.5, 12.0, 18.5)
        star.quadTo(11.5, 11.5, 4.5, 11.0)
        star.quadTo(11.5, 10.5, 12.0, 3.5)
        star.closeSubpath()
        p.drawPath(star)
        p.drawLine(QPointF(17.5, 17.0), QPointF(19.5, 19.0))
        p.drawLine(QPointF(19.5, 17.0), QPointF(17.5, 19.0))
    elif name == "quantify":
        # 柱状定量条带图
        p.setPen(_pen(color, 1.9))
        p.drawLine(QPointF(4.0, 19.5), QPointF(20.0, 19.5))
        p.setBrush(color)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(5.5, 11.5, 3.0, 6.2), 0.9, 0.9)
        p.drawRoundedRect(QRectF(10.5, 5.0, 3.0, 12.7), 0.9, 0.9)
        p.drawRoundedRect(QRectF(15.5, 8.5, 3.0, 9.2), 0.9, 0.9)
    elif name == "export_data":
        # 表格 + 右下导出箭头
        p.drawRoundedRect(QRectF(4.0, 4.0, 14.0, 15.0), 2.0, 2.0)
        p.drawLine(QPointF(4.0, 9.0), QPointF(18.0, 9.0))
        p.drawLine(QPointF(9.5, 9.0), QPointF(9.5, 19.0))
        p.drawLine(QPointF(13.5, 14.5), QPointF(20.5, 14.5))
        p.drawLine(QPointF(18.0, 12.0), QPointF(20.5, 14.5))
        p.drawLine(QPointF(18.0, 17.0), QPointF(20.5, 14.5))
    elif name == "export_figure":
        p.drawRoundedRect(QRectF(3.5, 4.5, 17.0, 15.0), 2.2, 2.2)
        p.drawEllipse(QPointF(8.3, 9.3), 1.4, 1.4)
        poly = QPainterPath()
        poly.moveTo(5.0, 17.0)
        poly.lineTo(10.0, 12.2)
        poly.lineTo(13.2, 15.0)
        poly.lineTo(16.2, 11.5)
        poly.lineTo(19.0, 17.0)
        p.drawPath(poly)
    elif name == "fit":
        for cx, cy, sx, sy in (
            (4.5, 4.5, 1, 1),
            (19.5, 4.5, -1, 1),
            (4.5, 19.5, 1, -1),
            (19.5, 19.5, -1, -1),
        ):
            p.drawLine(QPointF(cx, cy), QPointF(cx + sx * 4.5, cy))
            p.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * 4.5))
    elif name == "zoom_100":
        p.drawRoundedRect(QRectF(3.0, 5.5, 18.0, 13.0), 2.5, 2.5)
        p.drawLine(QPointF(7.5, 9.0), QPointF(7.5, 15.0))
        p.drawLine(QPointF(6.2, 10.2), QPointF(7.5, 9.0))
        p.setBrush(color)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(12.0, 10.3), 1.0, 1.0)
        p.drawEllipse(QPointF(12.0, 13.7), 1.0, 1.0)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(_pen(color))
        p.drawLine(QPointF(16.5, 9.0), QPointF(16.5, 15.0))
        p.drawLine(QPointF(15.2, 10.2), QPointF(16.5, 9.0))
    elif name == "zoom_in":
        p.drawEllipse(QPointF(11.0, 11.0), 6.5, 6.5)
        p.drawLine(QPointF(15.8, 15.8), QPointF(20.0, 20.0))
        p.drawLine(QPointF(11.0, 8.3), QPointF(11.0, 13.7))
        p.drawLine(QPointF(8.3, 11.0), QPointF(13.7, 11.0))
    elif name == "zoom_out":
        p.drawEllipse(QPointF(11.0, 11.0), 6.5, 6.5)
        p.drawLine(QPointF(15.8, 15.8), QPointF(20.0, 20.0))
        p.drawLine(QPointF(8.3, 11.0), QPointF(13.7, 11.0))
    elif name == "reset":
        arc = QPainterPath()
        arc.moveTo(5.0, 10.5)
        arc.arcTo(QRectF(4.5, 4.5, 15.0, 15.0), 165.0, -295.0)
        p.drawPath(arc)
        p.drawLine(QPointF(4.6, 6.0), QPointF(4.8, 10.6))
        p.drawLine(QPointF(4.8, 10.6), QPointF(9.3, 10.2))
    elif name == "copy":
        p.drawRoundedRect(QRectF(8.5, 8.5, 11.0, 11.5), 2.0, 2.0)
        bg = QPainterPath()
        bg.moveTo(6.0, 15.5)
        bg.lineTo(5.5, 15.5)
        bg.quadTo(4.0, 15.5, 4.0, 14.0)
        bg.lineTo(4.0, 5.5)
        bg.quadTo(4.0, 4.0, 5.5, 4.0)
        bg.lineTo(14.0, 4.0)
        bg.quadTo(15.5, 4.0, 15.5, 5.5)
        bg.lineTo(15.5, 6.2)
        p.drawPath(bg)
    elif name == "trash":
        p.drawLine(QPointF(4.5, 6.5), QPointF(19.5, 6.5))
        p.drawRoundedRect(QRectF(9.0, 3.8, 6.0, 2.7), 1.0, 1.0)
        p.drawRoundedRect(QRectF(6.5, 6.5, 11.0, 13.5), 1.8, 1.8)
        p.drawLine(QPointF(10.0, 10.0), QPointF(10.0, 16.5))
        p.drawLine(QPointF(14.0, 10.0), QPointF(14.0, 16.5))
    elif name == "arrow_right":
        p.drawLine(QPointF(4.5, 12.0), QPointF(19.0, 12.0))
        p.drawLine(QPointF(14.0, 7.0), QPointF(19.5, 12.0))
        p.drawLine(QPointF(14.0, 17.0), QPointF(19.5, 12.0))
    elif name == "settings":
        for y, knob_x in ((7.0, 9.0), (12.0, 15.0), (17.0, 11.0)):
            p.drawLine(QPointF(4.0, y), QPointF(20.0, y))
            p.setBrush(color)
            p.drawEllipse(QPointF(knob_x, y), 1.9, 1.9)
            p.setBrush(Qt.BrushStyle.NoBrush)
    elif name == "eye":
        eye = QPainterPath()
        eye.moveTo(2.5, 12.0)
        eye.quadTo(12.0, 4.5, 21.5, 12.0)
        eye.quadTo(12.0, 19.5, 2.5, 12.0)
        p.drawPath(eye)
        p.drawEllipse(QPointF(12.0, 12.0), 2.8, 2.8)
    elif name == "eye_off":
        eye = QPainterPath()
        eye.moveTo(3.0, 12.0)
        eye.quadTo(12.0, 5.2, 21.0, 12.0)
        eye.quadTo(12.0, 18.8, 3.0, 12.0)
        p.drawPath(eye)
        p.drawLine(QPointF(4.5, 4.5), QPointF(19.5, 19.5))
    elif name == "grid":
        p.drawRoundedRect(QRectF(4.0, 4.0, 16.0, 16.0), 2.0, 2.0)
        p.setPen(_pen(color, 1.5, dashed=True))
        p.drawLine(QPointF(12.0, 4.5), QPointF(12.0, 19.5))
        p.drawLine(QPointF(4.5, 12.0), QPointF(19.5, 12.0))
    elif name == "diag_error":
        p.drawEllipse(QPointF(12.0, 12.0), 8.5, 8.5)
        p.drawLine(QPointF(9.0, 9.0), QPointF(15.0, 15.0))
        p.drawLine(QPointF(15.0, 9.0), QPointF(9.0, 15.0))
    elif name == "diag_warning":
        tri = QPainterPath()
        tri.moveTo(12.0, 3.5)
        tri.lineTo(21.0, 19.5)
        tri.lineTo(3.0, 19.5)
        tri.closeSubpath()
        p.drawPath(tri)
        p.drawLine(QPointF(12.0, 9.2), QPointF(12.0, 13.8))
        p.setBrush(color)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(12.0, 16.7), 1.1, 1.1)
    elif name == "diag_info":
        p.drawEllipse(QPointF(12.0, 12.0), 8.5, 8.5)
        p.drawLine(QPointF(12.0, 11.2), QPointF(12.0, 16.2))
        p.setBrush(color)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(12.0, 8.0), 1.1, 1.1)
    elif name == "diag_ok":
        p.drawEllipse(QPointF(12.0, 12.0), 8.5, 8.5)
        p.drawLine(QPointF(8.2, 12.2), QPointF(11.0, 15.0))
        p.drawLine(QPointF(11.0, 15.0), QPointF(16.2, 9.2))
    elif name == "diag_muted":
        p.setPen(_pen(color, 1.6, dashed=True))
        p.drawEllipse(QPointF(12.0, 12.0), 7.5, 7.5)
    elif name == "chevron_down":
        p.drawLine(QPointF(6.5, 9.5), QPointF(12.0, 15.0))
        p.drawLine(QPointF(12.0, 15.0), QPointF(17.5, 9.5))
    elif name == "chevron_up":
        p.drawLine(QPointF(6.5, 14.5), QPointF(12.0, 9.0))
        p.drawLine(QPointF(12.0, 9.0), QPointF(17.5, 14.5))
    elif name == "drop_image":
        p.setPen(_pen(color, 1.6))
        p.drawRoundedRect(QRectF(3.5, 4.5, 17.0, 15.0), 2.5, 2.5)
        # 模拟膜上的三条 WB 条带
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        for bx, bh in ((6.2, 2.4), (10.5, 3.2), (14.8, 1.8)):
            p.drawRoundedRect(QRectF(bx, 11.0 - bh / 2.0, 3.0, bh), 0.7, 0.7)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(_pen(color, 1.4, dashed=True))
        p.drawLine(QPointF(5.5, 16.0), QPointF(18.5, 16.0))
    elif name == "check":
        p.setPen(_pen(color, 2.1))
        p.drawLine(QPointF(5.0, 12.5), QPointF(10.0, 17.5))
        p.drawLine(QPointF(10.0, 17.5), QPointF(19.0, 7.0))
    elif name == "demo":
        p.drawRoundedRect(QRectF(3.5, 4.5, 17.0, 15.0), 3.0, 3.0)
        tri = QPainterPath()
        tri.moveTo(9.8, 8.2)
        tri.lineTo(16.2, 12.0)
        tri.lineTo(9.8, 15.8)
        tri.closeSubpath()
        p.setBrush(color)
        p.setPen(_pen(color, 1.3))
        p.drawPath(tri)
        p.setBrush(Qt.BrushStyle.NoBrush)
    elif name == "compass":
        p.drawEllipse(QPointF(12.0, 12.0), 8.5, 8.5)
        needle = QPainterPath()
        needle.moveTo(15.6, 8.4)
        needle.lineTo(13.2, 13.2)
        needle.lineTo(8.4, 15.6)
        needle.lineTo(10.8, 10.8)
        needle.closeSubpath()
        p.drawPath(needle)


@lru_cache(maxsize=256)
def badge_pixmap(name: str, color: str, size: int = 16) -> QPixmap:
    """按 2× DPR 渲染一张抗锯齿单色矢量图。"""
    side = max(8, int(size))
    px = int(round(side * _DPR))
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(_DPR)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.scale(side / 24.0, side / 24.0)
    _draw_glyph(painter, name, QColor(color))
    painter.end()
    return pixmap


def icon(
    name: str,
    color: str | None = None,
    size: int = 16,
    *,
    active_color: str | None = None,
    disabled_color: str | None = None,
) -> QIcon:
    """构建包含 Normal / On(Checked) / Disabled 三态的矢量 QIcon。"""
    normal = color or theme.TEXT
    on = active_color or theme.ACCENT
    disabled = disabled_color or theme.TEXT_DISABLED
    out = QIcon()
    out.addPixmap(badge_pixmap(name, normal, size), QIcon.Mode.Normal, QIcon.State.Off)
    out.addPixmap(badge_pixmap(name, on, size), QIcon.Mode.Normal, QIcon.State.On)
    out.addPixmap(badge_pixmap(name, on, size), QIcon.Mode.Active, QIcon.State.On)
    out.addPixmap(
        badge_pixmap(name, disabled, size), QIcon.Mode.Disabled, QIcon.State.Off
    )
    out.addPixmap(
        badge_pixmap(name, disabled, size), QIcon.Mode.Disabled, QIcon.State.On
    )
    return out


__all__ = ["badge_pixmap", "icon"]
