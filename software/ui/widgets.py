# -*- coding: utf-8 -*-
"""widgets.py — 自定义控件：卡片、输入项、分段选择器、概率仪表、贡献条。"""
from __future__ import annotations

import math
from typing import List, Tuple

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .theme import COLORS


class Card(QFrame):
    """白底圆角卡片，带标题。"""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(14, 10, 14, 12)
        self._layout.setSpacing(10)
        if title:
            lab = QLabel(title)
            lab.setObjectName("cardTitle")
            self._layout.addWidget(lab)

    def body(self) -> QVBoxLayout:
        return self._layout


class SegmentedControl(QWidget):
    """两个（或更多）互斥选项的分段按钮。"""

    changed = Signal(int)

    def __init__(self, options: List[str], current: int = 0, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        for i, text in enumerate(options):
            btn = QPushButton(text)
            btn.setObjectName("segment")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setMinimumHeight(34)
            self._group.addButton(btn, i)
            lay.addWidget(btn, 1)
        self._group.button(current).setChecked(True)
        self._group.idClicked.connect(self.changed.emit)

    def value(self) -> int:
        return self._group.checkedId()

    def set_value(self, idx: int) -> None:
        btn = self._group.button(idx)
        if btn:
            btn.setChecked(True)


class Field(QWidget):
    """标签 + 输入框 + 单位。"""

    def __init__(self, label: str, placeholder: str, unit: str = "", parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        lab = QLabel(label)
        lab.setObjectName("fieldLabel")
        lay.addWidget(lab)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.setMinimumHeight(34)
        self.edit.setClearButtonEnabled(True)
        row.addWidget(self.edit, 1)
        if unit:
            u = QLabel(unit)
            u.setObjectName("unit")
            u.setFixedWidth(58)
            row.addWidget(u)
        lay.addLayout(row)

    def text(self) -> str:
        return self.edit.text().strip()

    def set_text(self, value: str) -> None:
        self.edit.setText(value)

    def clear(self) -> None:
        self.edit.clear()


class ProbGauge(QWidget):
    """半环形概率仪表：0–100%，标注决策切点。"""

    def __init__(self, cutoff: float, parent=None):
        super().__init__(parent)
        self._value = None          # None 表示未计算
        self._cutoff = cutoff
        self.setMinimumHeight(196)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_value(self, prob):
        self._value = prob
        self.update()

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()

        r = min((w - 150) / 2.0, 108.0)
        cx = w / 2.0
        cy = 40 + r
        rect = QRectF(cx - r, cy - r, 2 * r, 2 * r)

        pen_w = 16.0
        # 轨道
        pen = QPen(QColor(COLORS["track"]), pen_w)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(rect, 0, 180 * 16)

        # 数值弧
        if self._value is not None:
            frac = max(0.0, min(1.0, self._value))
            color = COLORS["high"] if self._value >= self._cutoff else COLORS["low"]
            pen = QPen(QColor(color), pen_w)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.drawArc(rect, 180 * 16, -int(180 * 16 * frac))

        # 切点刻度（先白底再描深色，保证压在色弧上仍可见）
        ang = math.radians(180 - 180 * self._cutoff)
        cos_a, sin_a = math.cos(ang), math.sin(ang)
        for width, color in ((3.4, "#FFFFFF"), (1.4, COLORS["text_muted"])):
            p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.FlatCap))
            p.drawLine(int(cx + (r - 12) * cos_a), int(cy - (r - 12) * sin_a),
                       int(cx + (r + 12) * cos_a), int(cy - (r + 12) * sin_a))

        # 端点与切点标注
        p.setPen(QColor(COLORS["text_muted"]))
        p.setFont(QFont("Microsoft YaHei UI", 8))
        p.drawText(QRectF(cx - r - 20, cy + 10, 40, 16), Qt.AlignCenter, "0%")
        p.drawText(QRectF(cx + r - 20, cy + 10, 40, 16), Qt.AlignCenter, "100%")

        # 中央数值
        block_top = cy - r * 0.60
        if self._value is None:
            p.setPen(QColor(COLORS["text_muted"]))
            p.setFont(QFont("Microsoft YaHei UI", 22, QFont.DemiBold))
            p.drawText(QRectF(cx - 120, block_top + 14, 240, 40), Qt.AlignCenter, "—")
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(QRectF(cx - 120, block_top + 56, 240, 20), Qt.AlignCenter,
                       "click Calculate")
        else:
            p.setPen(QColor(COLORS["text"]))
            p.setFont(QFont("Microsoft YaHei UI", 26, QFont.Bold))
            p.drawText(QRectF(cx - 140, block_top, 280, 46), Qt.AlignCenter,
                       f"{self._value * 100:.1f}%")
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.setPen(QColor(COLORS["text_muted"]))
            p.drawText(QRectF(cx - 140, block_top + 44, 280, 18), Qt.AlignCenter, "calibrated probability")
        p.end()


class ContributionChart(QWidget):
    """水平背离条：显示单个指标置于参考水平时概率的变化（百分点）。"""

    ROW_H = 24
    LABEL_W = 80
    VALUE_W = 46

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: List[Tuple[str, float, str]] = []
        self.setMinimumHeight(100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_items(self, items: List[Tuple[str, float, str]]):
        self._items = items
        self.setFixedHeight(max(1, len(items)) * self.ROW_H + 8)
        self.update()

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w = self.width()
        if not self._items:
            p.setPen(QColor(COLORS["text_muted"]))
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(QRectF(0, 0, w, 40), Qt.AlignCenter, "No result yet")
            p.end()
            return

        left = self.LABEL_W
        right = w - self.VALUE_W
        bar_w = max(60, right - left)
        cx = left + bar_w / 2.0
        scale = max(4.0, max(abs(d) for _, d, _ in self._items))

        # 整列零轴，便于判断左右方向
        p.setPen(QPen(QColor("#CBD5E1"), 1.0))
        p.drawLine(int(cx), 4, int(cx), len(self._items) * self.ROW_H + 2)

        f = QFont("Microsoft YaHei UI", 9)
        for i, (label, delta, ref) in enumerate(self._items):
            y = i * self.ROW_H + 6
            p.setFont(f)
            p.setPen(QColor(COLORS["text_soft"]))
            p.drawText(QRectF(0, y - 2, self.LABEL_W - 8, 20), Qt.AlignLeft | Qt.AlignVCenter, label)

            # 零线
            p.setPen(QPen(QColor("#E2E8F0"), 1.0))
            p.drawLine(int(cx), int(y + 4), int(cx), int(y + 16))

            half = (bar_w / 2.0) - 4
            length = min(half, abs(delta) / scale * half)
            if length >= 1.2:
                color = QColor(COLORS["high"] if delta > 0 else COLORS["low"])
                color.setAlpha(215)
                p.setPen(Qt.NoPen)
                p.setBrush(color)
                if delta > 0:
                    bar = QRectF(cx, y + 5, length, 10)
                else:
                    bar = QRectF(cx - length, y + 5, length, 10)
                path = QPainterPath()
                path.addRoundedRect(bar, 4, 4)
                p.drawPath(path)

            p.setPen(QColor(COLORS["high"] if delta > 0 else (COLORS["low"] if delta < 0 else COLORS["text_muted"])))
            f2 = QFont("Microsoft YaHei UI", 9, QFont.DemiBold)
            p.setFont(f2)
            p.drawText(QRectF(right, y - 2, self.VALUE_W, 20), Qt.AlignRight | Qt.AlignVCenter,
                       f"{delta:+.1f}")
            p.setFont(f)
        p.end()
