from __future__ import annotations

STUDIO_STYLE = """
QWidget {
    background: #080a0f;
    color: #e6ebf4;
    font-family: 'Times New Roman';
    font-size: 13px;
}
QMainWindow {
    background: #07090d;
}
QFrame#TopBar {
    background: #0e1218;
    border: 1px solid #1e2634;
    border-radius: 10px;
}
QFrame#Panel {
    background: #0e1218;
    border: 1px solid #1f2735;
    border-radius: 10px;
}
QFrame#PreviewFrame {
    background: #0d1117;
    border: 1px solid #2b3445;
    border-radius: 8px;
}
QFrame#PreviewFrame[recording="true"] {
    border: 1px solid #c93238;
}
QFrame#ViewportFrame {
    background: #05070b;
    border: 1.5px solid #1e2634;
    border-radius: 10px;
}
QFrame#ViewportFrame[recording="true"] {
    border: 1.5px solid #d93038;
}
QFrame#ActionCard {
    background: #131822;
    border: 1px solid #242e3f;
    border-radius: 7px;
}
QFrame#ActionCard[selected="true"] {
    background: #172133;
    border: 1.5px solid #1d7ef5;
}
QFrame#ActionCard[active="true"] {
    background: #152822;
    border: 1.5px solid #22c55e;
}
QLabel#Brand {
    color: #f4f7fc;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 2px;
    background: transparent;
}
QLabel#Section {
    color: #e2e8f4;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1.2px;
    background: transparent;
}
QLabel#Muted {
    color: #8796ab;
    font-size: 11px;
    background: transparent;
}
QLabel#Value {
    color: #eef3fb;
    font-family: 'Times New Roman';
    font-size: 13px;
    font-weight: 700;
    background: transparent;
}
QLabel#AccentValue {
    color: #4cc2ff;
    font-family: 'Times New Roman';
    font-size: 12px;
    font-weight: 600;
    background: transparent;
}
QLabel#HintRed {
    color: #e45358;
    font-size: 12px;
    font-weight: 600;
    background: transparent;
}
QLabel#RecBadge {
    color: #ef3a42;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 1px;
    background: rgba(15, 10, 12, 180);
    padding: 4px 10px;
    border-radius: 6px;
}
QLabel#HudPill {
    color: #cfe1f8;
    font-family: 'Times New Roman';
    font-size: 12px;
    background: rgba(10, 14, 21, 195);
    border: 1px solid #263246;
    border-radius: 6px;
    padding: 4px 8px;
}
QPushButton#NavBtn {
    background: #121722;
    color: #a7b6ca;
    border: 1px solid #242e3f;
    border-radius: 6px;
    padding: 6px 13px;
    font-weight: 700;
    font-size: 12px;
}
QPushButton#NavBtn:hover {
    color: #ffffff;
    border-color: #3f8eff;
}
QPushButton#NavBtn:checked {
    background: #1872ea;
    border-color: #5ca4ff;
    color: #ffffff;
}
QFrame#InfoCard {
    background: #10151f;
    border: 1px solid #232d3f;
    border-radius: 10px;
}
QFrame#TeamCard {
    background: #111724;
    border: 1px solid #253247;
    border-radius: 10px;
}
QFrame#TeamCard[lead="true"] {
    background: #121c2e;
    border: 1.5px solid #2b82f6;
}
QPushButton {
    background: #18202c;
    color: #e4eaf4;
    border: 1px solid #2e3a4d;
    border-radius: 6px;
    padding: 6px 11px;
    font-weight: 600;
}
QPushButton:hover {
    background: #232f42;
    border-color: #4a90e2;
}
QPushButton:checked {
    background: #1976ee;
    border-color: #4ea1ff;
    color: #ffffff;
}
QPushButton:disabled {
    color: #556173;
    background: #11161f;
    border-color: #1c2432;
}
QPushButton#Primary {
    background: #166ce0;
    border-color: #2f88ff;
    color: #ffffff;
    font-weight: 700;
}
QPushButton#Primary:hover {
    background: #217cf5;
}
QPushButton#ExecuteBtn {
    background: #151b24;
    border: 1.5px solid #d4dde9;
    color: #f4f7fb;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 1.5px;
    padding: 10px 14px;
    border-radius: 6px;
}
QPushButton#ExecuteBtn:hover {
    background: #1d7ef5;
    border-color: #5ea9ff;
}
QPushButton#ExecuteBtn[running="true"] {
    background: #b92b33;
    border-color: #ef5359;
}
QPushButton#RecBtn {
    background: #1e2634;
    border: 1px solid #354257;
    color: #e4eaf4;
    font-weight: 700;
}
QPushButton#RecBtn:checked {
    background: #c82830;
    border-color: #ff525a;
    color: #ffffff;
}
QPushButton#Danger {
    background: #8e232d;
    border-color: #c23c48;
    color: #ffffff;
    font-weight: 700;
}
QPushButton#Danger:hover {
    background: #ad2c38;
}
QPushButton#HudTool {
    background: rgba(14, 18, 26, 200);
    color: #cbd5e1;
    border: 1px solid #2b3648;
    border-radius: 5px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#HudTool:hover {
    border-color: #4aa3ff;
    color: #ffffff;
}
QPushButton#HudTool:checked {
    background: rgba(25, 118, 238, 210);
    border-color: #60aeff;
    color: #ffffff;
}
QPushButton#FlatLink {
    background: transparent;
    border: none;
    color: #8898ae;
    font-weight: 700;
    padding: 2px 6px;
}
QPushButton#FlatLink:hover {
    color: #ff5b62;
}
QTabWidget::pane {
    border: none;
    background: transparent;
}
QTabBar::tab {
    background: #121722;
    color: #8a99af;
    border: 1px solid #212a3a;
    border-bottom: none;
    padding: 7px 10px;
    margin-right: 3px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.5px;
    min-width: 78px;
}
QTabBar::tab:selected {
    background: #1976ee;
    color: #ffffff;
    border-color: #3b93ff;
}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background: #0a0e15;
    border: 1px solid #2a3648;
    border-radius: 6px;
    padding: 5px 8px;
    color: #edf2fa;
}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border-color: #2f88ff;
}
QSlider::groove:horizontal {
    height: 10px;
    background: #232a36;
    border: 1px solid #303a4b;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #1c78f2;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #e5ebf5;
    border: 1px solid #8ea2bd;
    width: 12px;
    margin: -3px 0;
    border-radius: 3px;
}
QSlider::handle:horizontal:hover {
    background: #ffffff;
    border-color: #4aa3ff;
}
QScrollArea {
    border: none;
    background: transparent;
}
QScrollBar:vertical {
    background: #0a0d13;
    width: 7px;
    border-radius: 3px;
}
QScrollBar::handle:vertical {
    background: #2b3648;
    border-radius: 3px;
    min-height: 24px;
}
QTableWidget {
    background: #0a0e15;
    gridline-color: #1f2836;
    border: 1px solid #263245;
    border-radius: 6px;
}
QHeaderView::section {
    background: #131a26;
    color: #c5d1e2;
    padding: 5px;
    border: 1px solid #1f2836;
    font-weight: 700;
}
"""
