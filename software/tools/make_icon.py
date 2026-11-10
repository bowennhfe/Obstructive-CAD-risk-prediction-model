# -*- coding: utf-8 -*-
"""
make_icon.py — 生成应用图标 assets/app.ico（多尺寸，PNG 压缩格式）。

用法：python tools/make_icon.py
"""
from __future__ import annotations

import os
import struct

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
SIZES = [16, 24, 32, 48, 64, 128, 256]


def render(size: int) -> QImage:
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing, True)

    # 圆角方形底
    r = size * 0.22
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, size, size), r, r)
    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor("#3C7BF0"))
    grad.setColorAt(1.0, QColor("#1E4FC4"))
    p.fillPath(path, grad)

    # 心电波形
    w = size
    pen = QPen(QColor("#FFFFFF"), max(1.2, size * 0.075))
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    pts = [(-0.02, 0.52), (0.22, 0.52), (0.33, 0.30), (0.45, 0.74), (0.56, 0.18),
           (0.66, 0.52), (1.02, 0.52)]
    wave = QPainterPath()
    wave.moveTo(QPointF(pts[0][0] * w, pts[0][1] * w))
    for x, y in pts[1:]:
        wave.lineTo(QPointF(x * w, y * w))
    p.drawPath(wave)
    p.end()
    return img


def render_check(size: int = 16) -> QImage:
    """White tick on transparent background, used by the checkbox style sheet."""
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor("#FFFFFF"), max(1.6, size * 0.16))
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    path = QPainterPath()
    path.moveTo(size * 0.23, size * 0.52)
    path.lineTo(size * 0.42, size * 0.71)
    path.lineTo(size * 0.78, size * 0.30)
    p.drawPath(path)
    p.end()
    return img


def main():
    app = QGuiApplication([])  # noqa: F841  QPainter 需要 GUI 上下文
    out_dir = os.path.join(APP, "assets")
    os.makedirs(out_dir, exist_ok=True)

    blobs = []
    for s in SIZES:
        tmp = os.path.join(out_dir, f"_tmp_{s}.png")
        render(s).save(tmp, "PNG")
        with open(tmp, "rb") as f:
            blobs.append((s, f.read()))
        os.remove(tmp)

    ico_path = os.path.join(out_dir, "app.ico")
    header = struct.pack("<HHH", 0, 1, len(blobs))
    offset = 6 + 16 * len(blobs)
    entries, data = b"", b""
    for s, blob in blobs:
        dim = 0 if s >= 256 else s
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(blob), offset)
        offset += len(blob)
        data += blob
    with open(ico_path, "wb") as f:
        f.write(header + entries + data)
    check_path = os.path.join(out_dir, "check.png")
    render_check(16).save(check_path, "PNG")
    print(f"check written: {check_path}")
    print(f"icon written: {ico_path} ({os.path.getsize(ico_path)} bytes, {len(blobs)} sizes)")


if __name__ == "__main__":
    main()
