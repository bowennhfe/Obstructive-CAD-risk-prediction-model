# -*- coding: utf-8 -*-
"""screenshot_tiff.py — one print-resolution screenshot of the main window, saved as TIFF.

The window is laid out off-screen at its normal logical size, then rendered into a QImage at
``--scale`` times that size, so text is resampled by the font engine rather than upscaled from
a screen grab.  The bitmap is written as an LZW-compressed TIFF carrying the requested
resolution tag, which is what journals ask for.

Usage:
    python tools/screenshot_tiff.py [output.tif] [--scale S] [--dpi D] [--state demo|idle|low]

Defaults: <app>/Screenshot_interface_600dpi.tif, scale 3.0 (1248 x 800 -> 3744 x 2400 px),
600 dpi (6.24 x 4.00 in).  Needs Pillow only for the TIFF container.
"""
from __future__ import annotations

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, APP)

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QFont, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from ui.main_window import MainWindow  # noqa: E402
from ui.theme import stylesheet  # noqa: E402

W, H = 1248, 800
SCALE = 3.0
DPI = 600
STATE = "demo"


def render(win, app) -> QImage:
    app.processEvents()
    img = QImage(int(round(win.width() * SCALE)), int(round(win.height() * SCALE)),
                 QImage.Format_ARGB32)
    img.fill(Qt.white)
    p = QPainter(img)
    p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing
                     | QPainter.SmoothPixmapTransform)
    p.scale(SCALE, SCALE)
    win.render(p, QPoint(0, 0))
    p.end()
    return img


def main() -> int:
    global SCALE, DPI, STATE
    args = sys.argv[1:]
    for flag in ("--scale", "--dpi", "--state"):
        if flag in args:
            i = args.index(flag)
            val = args[i + 1]
            del args[i:i + 2]
            if flag == "--scale":
                SCALE = float(val)
            elif flag == "--dpi":
                DPI = int(val)
            else:
                STATE = val
    out = os.path.abspath(args[0]) if args else os.path.join(APP, "Screenshot_interface_600dpi.tif")

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(stylesheet())
    app.setFont(QFont("Microsoft YaHei UI", 10))

    win = MainWindow()
    win.move(-4200, -4200)
    win.show()
    app.processEvents()
    win.resize(W, H)
    app.processEvents()

    if STATE == "demo":                 # worked example: 63-yr-old male smoker
        win._fill_demo()
    elif STATE == "low":                # low-risk example
        win.f_age.set_text("45")
        win.f_sbp.set_text("118")
        win.f_dbp.set_text("74")
        win.f_hdl.set_text("1.70")
        win.f_uric.set_text("240")
        win.f_fib.set_text("2.40")
        win.seg_gender.set_value(1)
        win._update_derived()
        win._calculate()
    app.processEvents()

    img = render(win, app)
    win.close()

    tmp = os.path.join(tempfile.gettempdir(), "_shot_600dpi.png")
    img.save(tmp)

    from PIL import Image
    with Image.open(tmp) as im:
        im = im.convert("RGB")
        im.save(out, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI))
    os.remove(tmp)
    print(f"saved {out}  {img.width()}x{img.height()} px @ {DPI} dpi "
          f"({img.width() / DPI:.2f} x {img.height() / DPI:.2f} in)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
