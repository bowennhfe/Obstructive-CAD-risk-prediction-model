# -*- coding: utf-8 -*-
"""
build_exe.py — Build the portable Windows package.

Usage: python build_exe.py

Outputs (in dist/):
  CAD-RADS_Risk_Calculator.exe                  single-file executable, no Python needed
  CAD-RADS_Risk_Calculator_v2.0_win64.zip       exe + quick start, ready to send by e-mail

Note: the one-file build unpacks the Qt runtime to a temporary folder on start-up,
so the first launch takes roughly 2-4 seconds.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "CAD-RADS_Risk_Calculator"
VERSION = "2.0"
ZIP_NAME = f"{NAME}_v{VERSION}_win64.zip"

QUICKSTART = """\
CAD-RADS Risk Calculator (v2.0) - quick start
=============================================

WHAT THIS IS
  A single-file Windows program that estimates the probability of obstructive
  coronary artery disease (CAD-RADS >= 3) from nine routine clinical variables,
  using an L2-regularized logistic regression trained on a derivation cohort
  of 649 patients.

HOW TO RUN
  1. Copy the .exe anywhere you like (Desktop, USB drive, network share).
     No installation and no Python are required.
  2. Double-click it. Windows 10/11, 64-bit.
  3. Enter age, sex, diabetes, current smoking, systolic and diastolic pressure,
     HDL-C, uric acid and plasma fibrinogen; press "Calculate risk".
  4. "Save record" appends one line to records\\predictions_YYYYMMDD.csv
     next to the .exe (opens directly in Excel).

IF WINDOWS WARNS
  "Windows protected your PC" -> More info -> Run anyway.
  Some antivirus tools flag unsigned PyInstaller executables; this is a false
  positive. You can build from source instead (see README.md).

HOW TO READ THE OUTPUT
  The displayed number is the CALIBRATED probability. The decision cut-off is
  41.8% (calibrated); at or above it the case is labelled high risk.
  Variable contributions are single-variable ablations in percentage points,
  not causal effects and not SHAP values.

SCOPE
  Research decision aid for patients already referred for coronary CTA.
  Not for population screening and not a criterion for ordering CTA.
  It does not read images: CTA is only the reference standard for the outcome.

中文速览
  单文件 exe，双击即用，无需安装 Python。输入 9 项变量后点击 Calculate risk，
  显示校准后概率；切点 41.8%，达到或超过即判为高风险。
  仅用于已转诊 CTA 人群的研究性辅助，不能替代影像判读与临床判断。
  若系统提示"已保护你的电脑"，点"更多信息 → 仍要运行"。
"""


def main() -> int:
    os.chdir(HERE)
    icon = os.path.join(HERE, "assets", "app.ico")
    dist = os.path.join(HERE, "dist")
    args = [
        sys.executable, "-m", "PyInstaller",
        os.path.join(HERE, "main.py"),
        "--name", NAME,
        "--onefile",
        "--windowed",
        "--noconfirm",
        "--clean",
        "--distpath", dist,
        "--workpath", os.path.join(HERE, "build"),
        "--specpath", os.path.join(HERE, "build"),
        "--add-data", f"{os.path.join(HERE, 'assets')};assets",
        "--exclude-module", "PySide6.QtWebEngineCore",
        "--exclude-module", "PySide6.QtWebEngineWidgets",
        "--exclude-module", "PySide6.Qt3DCore",
        "--exclude-module", "PySide6.QtCharts",
        "--exclude-module", "PySide6.QtDataVisualization",
        "--exclude-module", "PySide6.QtQuick",
        "--exclude-module", "PySide6.QtQml",
        "--exclude-module", "PySide6.QtMultimedia",
        "--exclude-module", "PySide6.QtBluetooth",
        "--exclude-module", "PySide6.QtNetworkAuth",
        "--exclude-module", "tkinter",
        "--exclude-module", "matplotlib",
        "--exclude-module", "pandas",
        "--exclude-module", "sklearn",
        "--exclude-module", "scipy",
    ]
    if os.path.exists(icon):
        args += ["--icon", icon]

    print("building:", NAME)
    rc = subprocess.call(args)
    if rc != 0:
        print("BUILD FAILED", rc)
        return rc

    exe = os.path.join(dist, f"{NAME}.exe")
    print(f"\nOK -> {exe}  ({os.path.getsize(exe) / 1024 / 1024:.1f} MB)")

    # --- packaged self-test (no window) -------------------------------------
    # The windowed one-file bootloader exits before the child writes the file,
    # so poll for the output instead of relying on the exit code.
    test_file = os.path.join(dist, "_selftest.txt")
    if os.path.exists(test_file):
        os.remove(test_file)
    subprocess.Popen([exe, "--selftest"])
    for _ in range(60):
        if os.path.exists(test_file):
            break
        time.sleep(0.5)
    if os.path.exists(test_file):
        with open(test_file, encoding="utf-8") as f:
            print("selftest:\n" + f.read().strip())
        os.remove(test_file)
    else:
        print("selftest FAILED: _selftest.txt was not produced")
        return 1

    # --- portable zip -------------------------------------------------------
    qs = os.path.join(dist, "QUICKSTART.txt")
    with open(qs, "w", encoding="utf-8-sig") as f:
        f.write(QUICKSTART)
    zip_path = os.path.join(dist, ZIP_NAME)
    if os.path.exists(zip_path):
        os.remove(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(exe, f"{NAME}.exe")
        z.write(qs, "QUICKSTART.txt")
        readme = os.path.join(HERE, "README.md")
        if os.path.exists(readme):
            z.write(readme, "README.md")
    print(f"ZIP -> {zip_path}  ({os.path.getsize(zip_path) / 1024 / 1024:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
