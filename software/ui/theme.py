# -*- coding: utf-8 -*-
"""theme.py — 统一的配色与样式表（浅色医疗风格）。"""
from __future__ import annotations

COLORS = {
    "bg": "#F4F6FA",
    "card": "#FFFFFF",
    "border": "#E3E8F0",
    "border_strong": "#CBD5E1",
    "text": "#1B2431",
    "text_soft": "#5B6779",
    "text_muted": "#8A94A6",
    "accent": "#2F6BEB",
    "accent_soft": "#EAF0FE",
    "high": "#C93A2E",
    "high_soft": "#FBEAE8",
    "low": "#137A5B",
    "low_soft": "#E7F4EF",
    "warn": "#A9660A",
    "warn_soft": "#FDF3E3",
    "track": "#E9EDF4",
}

FONT_FAMILY = '"Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif'


def stylesheet() -> str:
    c = COLORS
    return f"""
* {{
    font-family: {FONT_FAMILY};
    outline: none;
}}
QWidget#root {{
    background: {c['bg']};
}}
QWidget#header {{
    background: {c['card']};
    border-bottom: 1px solid {c['border']};
}}
QLabel#appTitle {{
    color: {c['text']};
    font-size: 19px;
    font-weight: 700;
}}
QLabel#appSubtitle {{
    color: {c['text_muted']};
    font-size: 12px;
}}
QFrame#card {{
    background: {c['card']};
    border: 1px solid {c['border']};
    border-radius: 12px;
}}
QLabel#cardTitle {{
    color: {c['text']};
    font-size: 13px;
    font-weight: 700;
}}
QLabel#fieldLabel {{
    color: {c['text_soft']};
    font-size: 12px;
}}
QLabel#unit {{
    color: {c['text_muted']};
    font-size: 12px;
}}
QLabel#derived {{
    color: {c['text_soft']};
    font-size: 12px;
    background: {c['accent_soft']};
    border-radius: 6px;
    padding: 8px 10px;
}}
QLabel#hint {{
    color: {c['text_muted']};
    font-size: 11px;
}}
QLabel#bigProb {{
    color: {c['text']};
    font-size: 44px;
    font-weight: 700;
}}
QLineEdit {{
    background: #FFFFFF;
    border: 1px solid {c['border_strong']};
    border-radius: 8px;
    padding: 6px 10px;
    color: {c['text']};
    font-size: 13px;
    selection-background-color: {c['accent']};
}}
QLineEdit:focus {{
    border: 1px solid {c['accent']};
}}
QLineEdit:disabled {{
    background: #F7F9FC;
    color: {c['text_muted']};
}}
QPushButton {{
    background: #FFFFFF;
    border: 1px solid {c['border_strong']};
    border-radius: 8px;
    padding: 8px 18px;
    color: {c['text']};
    font-size: 13px;
}}
QPushButton:hover {{
    border-color: {c['accent']};
    color: {c['accent']};
}}
QPushButton:pressed {{
    background: {c['accent_soft']};
}}
QPushButton#primary {{
    background: {c['accent']};
    border: 1px solid {c['accent']};
    color: #FFFFFF;
    font-weight: 700;
}}
QPushButton#primary:hover {{
    background: #245BD0;
    border-color: #245BD0;
    color: #FFFFFF;
}}
QPushButton#link {{
    border: none;
    background: transparent;
    color: {c['accent']};
    padding: 6px 8px;
}}
QPushButton#link:hover {{
    color: #1B4CBF;
}}
QPushButton#segment {{
    border: 1px solid {c['border_strong']};
    background: #FFFFFF;
    border-radius: 8px;
    padding: 6px 0px;
    color: {c['text_soft']};
    font-size: 13px;
}}
QPushButton#segment:hover {{
    border-color: {c['accent']};
}}
QPushButton#segment:checked {{
    background: {c['accent_soft']};
    border: 1px solid {c['accent']};
    color: {c['accent']};
    font-weight: 700;
}}
QLabel#recoHigh {{
    background: {c['high_soft']};
    border: 1px solid #F0C9C4;
    border-radius: 10px;
    padding: 9px 14px;
    color: {c['high']};
}}
QLabel#recoLow {{
    background: {c['low_soft']};
    border: 1px solid #BFE0D2;
    border-radius: 10px;
    padding: 9px 14px;
    color: {c['low']};
}}
QLabel#recoIdle {{
    background: #F7F9FC;
    border: 1px dashed {c['border_strong']};
    border-radius: 10px;
    padding: 9px 14px;
    color: {c['text_muted']};
}}
QLabel#chipHigh {{
    background: {c['high_soft']};
    color: {c['high']};
    border: 1px solid #F0C9C4;
    border-radius: 13px;
    padding: 4px 14px;
    font-size: 13px;
    font-weight: 700;
}}
QLabel#chipLow {{
    background: {c['low_soft']};
    color: {c['low']};
    border: 1px solid #BFE0D2;
    border-radius: 13px;
    padding: 4px 14px;
    font-size: 13px;
    font-weight: 700;
}}
QLabel#chipIdle {{
    background: {c['track']};
    color: {c['text_muted']};
    border: 1px solid {c['border']};
    border-radius: 13px;
    padding: 4px 14px;
    font-size: 13px;
}}
QLabel#bannerError {{
    background: #FBE3E0;
    color: {c['high']};
    border: 1px solid #F0C9C4;
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 12px;
    font-weight: 600;
}}
QLabel#bannerWarn {{
    background: #FCEFD8;
    color: {c['warn']};
    border: 1px solid #EBD5AE;
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 12px;
}}
QCheckBox {{
    color: {c['text_soft']};
    font-size: 12px;
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {c['border_strong']};
    border-radius: 4px;
    background: #FFFFFF;
}}
QCheckBox::indicator:hover {{
    border-color: {c['accent']};
}}
QCheckBox::indicator:checked {{
    background: {c['accent']};
    border: 1px solid {c['accent']};
}}
QLabel#perfLine {{
    background: #F7F9FC;
    border: 1px solid {c['border']};
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 10.5px;
}}
QLabel#logo {{
    background: transparent;
}}
QLabel#metricKey {{
    color: {c['text_muted']};
    font-size: 12px;
}}
QLabel#metricVal {{
    color: {c['text']};
    font-size: 13px;
    font-weight: 600;
}}
QLabel#sectionLabel {{
    color: {c['text_soft']};
    font-size: 12px;
    font-weight: 700;
}}
QLabel#footer {{
    color: {c['text_muted']};
    font-size: 11px;
}}
QWidget#footer {{
    background: {c['card']};
    border-top: 1px solid {c['border']};
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: #CFD7E3;
    border-radius: 4px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: #B4BECD;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QDialog {{
    background: {c['bg']};
}}
QTextBrowser {{
    background: {c['card']};
    border: 1px solid {c['border']};
    border-radius: 10px;
    padding: 8px;
    color: {c['text']};
    font-size: 12px;
}}
"""
