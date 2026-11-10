# -*- coding: utf-8 -*-
"""
main.py — 程序入口。

运行：python main.py
自检：python main.py --selftest     （不弹窗，写出 _selftest.txt）
打包：python build_exe.py
"""
from __future__ import annotations

import os
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if not getattr(sys, "frozen", False):
    sys.path.insert(0, APP_DIR)

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QFont, QIcon  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.inference import Patient, predict  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402
from ui.theme import stylesheet  # noqa: E402


def run_selftest() -> int:
    """打包后验证推理链路是否随 exe 正常分发（不创建窗口）。"""
    p = Patient(age=63, sbp=146, dbp=88, hdl=1.05, uric=389, fibrinogen=3.79,
                female=False, diabetes=False, smoking=True)
    pred = predict(p)
    lines = [
        f"raw={pred.raw_probability:.6f}",
        f"calibrated={pred.probability:.6f}",
        f"high_risk={pred.high_risk}",
        f"map={p.map:.4f}",
        f"ppi={p.ppi:.6f}",
        f"top={pred.contributions[0][0]}:{pred.contributions[0][1]:+.2f}",
    ]
    out_dir = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else APP_DIR
    path = os.path.join(out_dir, "_selftest.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return 0


def main() -> int:
    if "--selftest" in sys.argv:
        return run_selftest()

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("CAD-RADS Risk Calculator")
    app.setStyle("Fusion")
    app.setStyleSheet(stylesheet())
    app.setFont(QFont("Microsoft YaHei UI", 10))

    icon_path = os.path.join(APP_DIR, "assets", "app.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    win = MainWindow()
    if os.path.exists(icon_path):
        win.setWindowIcon(QIcon(icon_path))
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
