# -*- coding: utf-8 -*-
"""screenshot.py — Render UI screenshots (window placed off the visible desktop).

Usage:
    python tools/screenshot.py [output dir] [--scale S] [--dpi D]

With --scale the widget is re-rendered into a QImage through QPainter at S times the
logical size, which produces crisp text at print resolution without needing a larger
window (used for the 600-dpi panel reproduced in the manuscript).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, APP)

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QFont, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from ui.main_window import MainWindow  # noqa: E402
from ui.theme import stylesheet  # noqa: E402

SCALE = 1.0
DPI = 96


def shoot(win, app, path):
    app.processEvents()
    if SCALE == 1.0:
        win.grab().save(path)
        print("saved", path)
        return
    w, h = win.width(), win.height()
    img = QImage(int(round(w * SCALE)), int(round(h * SCALE)), QImage.Format_ARGB32)
    img.fill(Qt.white)
    p = QPainter(img)
    p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing
                     | QPainter.SmoothPixmapTransform)
    p.scale(SCALE, SCALE)
    win.render(p, QPoint(0, 0))
    p.end()
    img.setDotsPerMeterX(int(round(DPI / 0.0254)))
    img.setDotsPerMeterY(int(round(DPI / 0.0254)))
    img.save(path)
    print("saved", path, f"{img.width()}x{img.height()} @ {DPI} dpi")


def main():
    global SCALE, DPI
    args = [a for a in sys.argv[1:]]
    if "--scale" in args:
        i = args.index("--scale")
        SCALE = float(args[i + 1])
        del args[i:i + 2]
    if "--dpi" in args:
        i = args.index("--dpi")
        DPI = int(args[i + 1])
        del args[i:i + 2]
    out = os.path.abspath(args[0]) if args else os.path.join(APP, "screenshots")
    os.makedirs(out, exist_ok=True)

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(stylesheet())
    app.setFont(QFont("Microsoft YaHei UI", 10))

    win = MainWindow()
    win.move(-4200, -4200)
    win.show()
    app.processEvents()
    win.resize(1248, 800)
    app.processEvents()
    app.processEvents()

    shoot(win, app, os.path.join(out, "01_idle.png"))

    win._fill_demo()
    shoot(win, app, os.path.join(out, "02_high_risk.png"))

    win.f_age.set_text("45")
    win.f_sbp.set_text("118")
    win.f_dbp.set_text("74")
    win.f_hdl.set_text("1.70")
    win.f_uric.set_text("240")
    win.f_fib.set_text("2.40")
    win.seg_gender.set_value(1)
    win.seg_dm.set_value(0)
    win.seg_smoke.set_value(0)
    win._update_derived()
    win._calculate()
    shoot(win, app, os.path.join(out, "03_low_risk.png"))

    win.f_age.set_text("")
    win.f_sbp.set_text("")
    win.f_dbp.set_text("")
    win.f_hdl.set_text("")
    win.chk_impute.setChecked(True)
    win._update_derived()
    win._calculate()
    shoot(win, app, os.path.join(out, "04_imputation.png"))

    win.chk_impute.setChecked(False)
    win.f_age.set_text("58")
    win.f_sbp.set_text("70")
    win.f_dbp.set_text("95")
    win.f_hdl.set_text("1.10")
    win._calculate()
    shoot(win, app, os.path.join(out, "05_validation.png"))

    win.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
