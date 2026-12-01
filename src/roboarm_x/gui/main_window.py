from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from roboarm_x.ai.ollama_client import OllamaClient
from roboarm_x.config.robot_specs import (
    JointSpec,
    RobotSpec,
    custom_n_dof,
    industrial_6dof,
    redundant_7dof,
    scara_4dof,
    two_link_arm,
)
from roboarm_x.gui.labs_panel import ControlLabWidget, IKPathLabWidget
from roboarm_x.gui.pages import AboutProjectPage, DeveloperTeamPage, resolve_logo_path
from roboarm_x.gui.sequencer import MotionSequencerPanel, friendly_joint_label
from roboarm_x.gui.theme import STUDIO_STYLE
from roboarm_x.hardware.pybullet_backend import PyBulletBackend
from roboarm_x.mathematics.kinematics import forward_kinematics
from roboarm_x.mathematics.trajectory import quintic_trajectory
from roboarm_x.robotics.robot_model import RobotModel
from roboarm_x.robotics.robot_store import RobotSpecStore
from roboarm_x.visualization.gl_viewport import RobotViewport3D


def named(widget, name: str):
    widget.setObjectName(name)
    return widget


@dataclass(slots=True)
class _PlaybackFrame:
    targets: list[float]
    gripper_open: bool
    step_index: int | None


class JumpSlider(QSlider):
    """Horizontal slider that seeks smoothly on click as well as drag."""

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.orientation() == Qt.Horizontal:
            span = max(1, self.width() - 12)
            ratio = max(0.0, min(1.0, (event.position().x() - 6.0) / span))
            val = round(self.minimum() + ratio * (self.maximum() - self.minimum()))
            self.setValue(val)
        super().mousePressEvent(event)


class AiWorker(QThread):
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, command: str, robot: RobotModel) -> None:
        super().__init__()
        self.command = command
        self.robot = robot

    def run(self) -> None:
        try:
            self.completed.emit(OllamaClient().interpret_command(self.command, self.robot))
        except Exception as exc:
            self.failed.emit(str(exc))


class RobotDesignerDialog(QDialog):
    """Editable per-joint robot designer with strict RobotSpec validation."""

    HEADERS = [
        "Joint name", "Type", "Axis X", "Axis Y", "Axis Z",
        "Lower", "Upper", "Link (m)", "Mass (kg)", "Max vel", "Max force",
    ]

    def __init__(self, source: RobotSpec, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ROBOARM X | Robot Designer")
        self.resize(1120, 520)
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("ROBOT NAME"))
        self.name_input = QLineEdit(source.name)
        top.addWidget(self.name_input, 1)
        top.addWidget(QLabel("DEGREES OF FREEDOM"))
        self.dof_input = QSpinBox()
        self.dof_input.setRange(1, 12)
        self.dof_input.setValue(source.dof)
        top.addWidget(self.dof_input)
        self.gripper_check = QCheckBox("Dual-jaw gripper")
        self.gripper_check.setChecked(source.has_dual_jaw_gripper)
        top.addWidget(self.gripper_check)
        layout.addLayout(top)
        self.table = QTableWidget(source.dof, len(self.HEADERS))
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(330)
        layout.addWidget(self.table)
        note = QLabel(
            "Revolute limits use radians. Prismatic limits use metres. "
            "Joint axes are normalised when the design is validated."
        )
        note.setObjectName("Muted")
        layout.addWidget(note)
        buttons = QDialogButtonBox()
        buttons.addButton(QDialogButtonBox.Cancel)
        apply_button = buttons.addButton("Apply to simulator", QDialogButtonBox.ButtonRole.ActionRole)
        save_button = buttons.addButton("Save design…", QDialogButtonBox.ButtonRole.ActionRole)
        load_button = buttons.addButton("Load design…", QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)
        apply_button.clicked.connect(self._validate_and_accept)
        save_button.clicked.connect(self._save_design)
        load_button.clicked.connect(self._load_design)
        layout.addWidget(buttons)
        self._populate(source.joints)
        self.dof_input.valueChanged.connect(self._resize_rows)
        self.result_spec: RobotSpec | None = None

    def _default_joint(self, index: int) -> JointSpec:
        axes = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
        return JointSpec(
            name=f"joint_{index + 1}",
            kind="revolute",
            axis=axes[index % 3],
            lower=-math.pi,
            upper=math.pi,
            link_length=0.22,
            mass=1.0,
            max_velocity=2.0,
            max_force=80.0,
        )

    def _put(self, row: int, col: int, value) -> None:
        self.table.setItem(row, col, QTableWidgetItem(str(value)))

    def _populate(self, joints) -> None:
        self.table.setRowCount(len(joints))
        for row, joint in enumerate(joints):
            values = [
                joint.name, None, *joint.axis, joint.lower, joint.upper,
                joint.link_length, joint.mass, joint.max_velocity, joint.max_force,
            ]
            for col, value in enumerate(values):
                if col == 1:
                    selector = QComboBox()
                    selector.addItems(["revolute", "prismatic"])
                    selector.setCurrentText(joint.kind)
                    self.table.setCellWidget(row, col, selector)
                else:
                    self._put(row, col, value)

    def _read_existing_row(self, row: int) -> JointSpec:
        def value(column: int) -> str:
            item = self.table.item(row, column)
            return item.text().strip() if item else ""

        kind_widget = self.table.cellWidget(row, 1)
        kind = kind_widget.currentText() if isinstance(kind_widget, QComboBox) else "revolute"
        return JointSpec(
            name=value(0),
            kind=kind,
            axis=(float(value(2)), float(value(3)), float(value(4))),
            lower=float(value(5)),
            upper=float(value(6)),
            link_length=float(value(7)),
            mass=float(value(8)),
            max_velocity=float(value(9)),
            max_force=float(value(10)),
        )

    def _resize_rows(self, count: int) -> None:
        old_rows = []
        for row in range(self.table.rowCount()):
            try:
                old_rows.append(self._read_existing_row(row))
            except (ValueError, TypeError):
                old_rows.append(self._default_joint(row))
        new_rows = [
            old_rows[index] if index < len(old_rows) else self._default_joint(index)
            for index in range(count)
        ]
        self._populate(new_rows)

    def _collect_spec(self) -> RobotSpec:
        joints = tuple(self._read_existing_row(row) for row in range(self.table.rowCount()))
        return RobotSpec(
            name=self.name_input.text().strip(),
            description="User-designed serial manipulator.",
            joints=joints,
            has_dual_jaw_gripper=self.gripper_check.isChecked(),
        )

    def _validate_and_accept(self) -> None:
        try:
            self.result_spec = self._collect_spec()
        except Exception as exc:
            QMessageBox.warning(self, "Invalid robot design", str(exc))
            return
        self.accept()

    def _save_design(self) -> None:
        try:
            spec = self._collect_spec()
        except Exception as exc:
            QMessageBox.warning(self, "Invalid robot design", str(exc))
            return
        destination, _ = QFileDialog.getSaveFileName(
            self, "Save robot design", f"{spec.name.lower().replace(' ', '_')}.json", "Robot design (*.json)"
        )
        if destination:
            RobotSpecStore.save(spec, destination)
            self.result_spec = spec
            QMessageBox.information(self, "Robot design saved", f"Saved robot design to:\n{destination}")

    def _load_design(self) -> None:
        source, _ = QFileDialog.getOpenFileName(self, "Load robot design", "", "Robot design (*.json)")
        if not source:
            return
        try:
            spec = RobotSpecStore.load(source)
            self.name_input.setText(spec.name)
            self.gripper_check.setChecked(spec.has_dual_jaw_gripper)
            self.dof_input.blockSignals(True)
            self.dof_input.setValue(spec.dof)
            self.dof_input.blockSignals(False)
            self._populate(spec.joints)
            self.result_spec = spec
        except Exception as exc:
            QMessageBox.warning(self, "Could not load robot design", str(exc))


def _default_studio_pose(spec: RobotSpec) -> list[float]:
    """Return an iconic articulated ready pose for each robot topology."""
    if spec.name == "Industrial 6-DOF":
        raw = [
            math.radians(-22.0),
            math.radians(-116.0),
            math.radians(118.0),
            0.0,
            math.radians(42.0),
            0.0,
        ]
    elif spec.name == "Redundant 7-DOF":
        raw = [
            math.radians(20.0),
            math.radians(-80.0),
            math.radians(68.0),
            0.0,
            math.radians(40.0),
            0.0,
            0.0,
        ]
    elif spec.name == "Planar 2-Link Arm":
        raw = [math.radians(25.0), math.radians(-48.0)]
    elif spec.name == "SCARA 4-DOF":
        raw = [math.radians(25.0), math.radians(-45.0), 0.06, 0.0]
    else:
        raw = []
        for idx, j in enumerate(spec.joints):
            if j.kind == "prismatic":
                raw.append(0.5 * (j.lower + j.upper))
            elif idx == 0:
                raw.append(0.35)
            elif idx == 1:
                raw.append(-0.85)
            elif idx == 2:
                raw.append(0.65)
            else:
                raw.append(0.0)
    return [
        float(max(j.lower, min(j.upper, val)))
        for j, val in zip(spec.joints, raw)
    ]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ROBOARM X | 3D Robotics Control & Simulation Studio")
        self.resize(1480, 900)
        self.setMinimumSize(1180, 740)
        self.setStyleSheet(STUDIO_STYLE)

        self._specs = {
            "Industrial 6-DOF": industrial_6dof,
            "Redundant 7-DOF": redundant_7dof,
            "Planar 2-Link": two_link_arm,
            "SCARA 4-DOF": scara_4dof,
        }
        self.robot = RobotModel(industrial_6dof())
        self.backend = PyBulletBackend(self.robot)
        self.backend.connect()

        self._joint_sliders: list[JumpSlider] = []
        self._joint_value_labels: list[QLabel] = []
        self._preview_targets: list[float] = _default_studio_pose(self.robot.spec)
        self._preview_gripper_open: bool = True
        self._live_sync: bool = True
        self._recording: bool = False
        self._estop_active: bool = False
        self._ai_worker: AiWorker | None = None

        self._playback_queue: list[_PlaybackFrame] = []
        self._playback_loop_active: bool = False
        self._ui_frame_counter: int = 0

        self._build_ui()
        self._initialize_robot_state()

        # Rock-solid 60 Hz physics + GPU OpenGL loop (~16 ms)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(16)

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(8)

        # ── Top Studio Navbar (Logo, Brand, Sections, Model, Safety) ──────────────
        header = named(QFrame(), "TopBar")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 7, 12, 7)
        header_layout.setSpacing(8)

        logo_path = resolve_logo_path()
        if logo_path is not None:
            self.setWindowIcon(QIcon(str(logo_path)))
            logo_lbl = QLabel()
            logo_lbl.setPixmap(
                QPixmap(str(logo_path)).scaled(42, 28, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
            logo_lbl.setStyleSheet("background: transparent;")
            header_layout.addWidget(logo_lbl)

        brand = named(QLabel("ROBOARM X"), "Brand")
        header_layout.addWidget(brand)

        header_layout.addSpacing(6)
        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_buttons: list[QPushButton] = []
        for page_idx, label in ((0, "Home"), (1, "About Project"), (2, "Developer Team")):
            nav_btn = named(QPushButton(label), "NavBtn")
            nav_btn.setCheckable(True)
            nav_btn.setChecked(page_idx == 0)
            nav_btn.clicked.connect(lambda _=False, idx=page_idx: self._switch_page(idx))
            self._nav_group.addButton(nav_btn, page_idx)
            self._nav_buttons.append(nav_btn)
            header_layout.addWidget(nav_btn)

        header_layout.addSpacing(8)
        self.robot_selector = QComboBox()
        self.robot_selector.addItems((*self._specs.keys(), "Custom N-DOF"))
        self.robot_selector.setMinimumWidth(155)
        self.robot_selector.currentTextChanged.connect(self._change_robot)
        header_layout.addWidget(self.robot_selector)

        self.custom_dof = QSpinBox()
        self.custom_dof.setRange(1, 12)
        self.custom_dof.setValue(5)
        self.custom_dof.setPrefix("DOF ")
        self.custom_dof.setVisible(False)
        self.custom_dof.valueChanged.connect(self._change_custom_dof)
        header_layout.addWidget(self.custom_dof)

        designer_btn = QPushButton("Designer")
        designer_btn.setToolTip("Open per-joint Robot Designer")
        designer_btn.clicked.connect(self._open_robot_designer)
        header_layout.addWidget(designer_btn)

        header_layout.addStretch(1)

        self.active_title = QLabel("Industrial 6-DOF  •  6 AXES")
        self.active_title.setStyleSheet("color: #dbe4f2; font-weight: 700; letter-spacing: 0.4px; background: transparent;")
        header_layout.addWidget(self.active_title)

        header_layout.addStretch(1)

        home_btn = QPushButton("Home Pose")
        home_btn.clicked.connect(self._go_home_pose)
        zero_btn = QPushButton("Zero Pose")
        zero_btn.clicked.connect(self._reset_pose)
        self.estop_button = named(QPushButton("E-STOP"), "Danger")
        self.estop_button.clicked.connect(self._toggle_estop)
        header_layout.addWidget(home_btn)
        header_layout.addWidget(zero_btn)
        header_layout.addWidget(self.estop_button)
        root_layout.addWidget(header)

        # ── Main Stacked Pages (Home 3D Studio | About Project | Developer Team) ─
        self.pages_stack = QStackedWidget()
        studio_page = QWidget()
        studio_layout = QVBoxLayout(studio_page)
        studio_layout.setContentsMargins(0, 0, 0, 0)
        studio_layout.setSpacing(8)

        # Main 3-Column Studio Splitter (Viewport | Preview/Labs | Actions)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)

        # Column 1: Live 3D OpenGL Viewport Frame
        self.viewport_frame = named(QFrame(), "ViewportFrame")
        self.viewport_frame.setProperty("recording", "false")
        vp_layout = QVBoxLayout(self.viewport_frame)
        vp_layout.setContentsMargins(6, 6, 6, 6)
        vp_layout.setSpacing(4)

        # Top slim HUD inside viewport frame
        vp_top = QHBoxLayout()
        vp_top.setContentsMargins(4, 2, 4, 2)
        self.ee_hud = named(QLabel("EE (+0.00, +0.00, +0.00) m  •  60 FPS"), "HudPill")
        self.ee_hud.setMinimumWidth(290)
        vp_top.addWidget(self.ee_hud)
        vp_top.addStretch(1)
        self.mode_badge = named(QLabel("LIVE PHYSICS"), "RecBadge")
        self.mode_badge.setStyleSheet(
            "color: #38bdf8; font-size: 11px; font-weight: 800; letter-spacing: 1px; "
            "background: rgba(12, 18, 28, 190); padding: 4px 10px; border-radius: 5px;"
        )
        vp_top.addWidget(self.mode_badge)
        vp_layout.addLayout(vp_top)

        # Hardware-Accelerated OpenGL 4.1 3D Viewport
        self.viewport_3d = RobotViewport3D(self.robot.spec)
        self.viewport_3d.setMinimumSize(460, 440)
        self.viewport_3d.target_picked.connect(self._on_scene_target_picked)
        vp_layout.addWidget(self.viewport_3d, 1)

        # Bottom slim HUD toolbar inside viewport frame (matching robotic arm.jpeg!)
        vp_bot = QHBoxLayout()
        vp_bot.setContentsMargins(4, 2, 4, 2)
        vp_bot.setSpacing(4)
        self.status_label = QLabel("● Online")
        self.status_label.setStyleSheet("color: #3be0a9; font-size: 11px; font-weight: 700; background: transparent;")
        vp_bot.addWidget(self.status_label)
        vp_bot.addStretch(1)

        # Camera directional nudge arrows (just like bottom-left in robotic arm.jpeg)
        for symbol, dyaw, dpitch in (("◀", -15.0, 0.0), ("▶", 15.0, 0.0), ("▲", 0.0, 10.0), ("▼", 0.0, -10.0)):
            btn = named(QPushButton(symbol), "HudTool")
            btn.setFixedWidth(24)
            btn.setStyleSheet("padding: 4px 2px; font-size: 10px;")
            btn.clicked.connect(lambda _=False, y=dyaw, p=dpitch: self.viewport_3d.nudge_camera(y, p))
            vp_bot.addWidget(btn)

        for label, preset in (("3/4", "iso"), ("Front", "front"), ("Side", "side"), ("Top", "top")):
            btn = named(QPushButton(label), "HudTool")
            btn.setStyleSheet("padding: 4px 6px; font-size: 10px;")
            btn.clicked.connect(lambda _=False, p=preset: self.viewport_3d.set_camera_preset(p))
            vp_bot.addWidget(btn)

        for name, attr, initial in (
            ("Grid", "show_grid", True),
            ("Axes", "show_axes", True),
            ("Trail", "show_trail", True),
            ("Ghost", "show_ghost", True),
        ):
            tbtn = named(QPushButton(name), "HudTool")
            tbtn.setCheckable(True)
            tbtn.setChecked(initial)
            tbtn.setStyleSheet("padding: 4px 6px; font-size: 10px;")
            tbtn.toggled.connect(lambda chk, a=attr: self._toggle_viewport_layer(a, chk))
            vp_bot.addWidget(tbtn)

        reset_cube_btn = named(QPushButton("Cube"), "HudTool")
        reset_cube_btn.setToolTip("Reset orange pickup block & clear trail")
        reset_cube_btn.setStyleSheet("padding: 4px 6px; font-size: 10px;")
        reset_cube_btn.clicked.connect(self._reset_demo_block)
        vp_bot.addWidget(reset_cube_btn)

        vp_layout.addLayout(vp_bot)
        splitter.addWidget(self.viewport_frame)

        # Column 2: Center PREVIEW / IK & PATH / CONTROL Panel
        center_panel = named(QFrame(), "Panel")
        center_panel.setMinimumWidth(365)
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(8, 8, 8, 8)
        center_layout.setSpacing(6)

        self.center_tabs = QTabWidget()
        self.center_tabs.addTab(self._build_preview_tab(), "PREVIEW")

        self.ik_lab = IKPathLabWidget(self.robot.spec)
        self.ik_lab.set_backend(self.backend)
        self.ik_lab.ik_targets_solved.connect(self._on_ik_solved)
        self.ik_lab.path_preview_ready.connect(self._on_path_preview)
        self.ik_lab.path_execute_requested.connect(self._on_path_execute)
        self.ik_lab.path_to_actions_requested.connect(self._on_path_to_actions)
        self.ik_lab.click_pick_toggled.connect(self._on_click_pick_toggled)
        self.center_tabs.addTab(self.ik_lab, "IK && PATH")

        self.control_lab = ControlLabWidget(self.robot.spec)
        self.control_lab.set_backend(self.backend)
        self.control_lab.workspace_toggled.connect(self._on_workspace_toggled)
        self.control_lab.sync_robot_pose.connect(self._apply_direct_joint_targets)
        self.center_tabs.addTab(self.control_lab, "CONTROL")

        center_layout.addWidget(self.center_tabs, 1)
        splitter.addWidget(center_panel)

        # Column 3: Right ACTIONS Sequencer + Compact Telemetry
        right_col = QWidget()
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        self.sequencer = MotionSequencerPanel(self.robot.spec)
        self.sequencer.setMinimumWidth(375)
        self.sequencer.record_toggled.connect(self._on_record_toggled)
        self.sequencer.add_action_requested.connect(self._on_add_action)
        self.sequencer.action_selected.connect(self._on_action_selected)
        self.sequencer.execute_requested.connect(self._execute_sequence)
        self.sequencer.stop_requested.connect(self._stop_playback)
        right_layout.addWidget(self.sequencer, 1)

        # Fixed-height compact telemetry readout (prevents layout thrashing at 60 FPS!)
        telemetry_box = named(QFrame(), "Panel")
        telemetry_box.setFixedHeight(78)
        tel_layout = QVBoxLayout(telemetry_box)
        tel_layout.setContentsMargins(10, 6, 10, 6)
        tel_layout.setSpacing(3)
        tel_layout.addWidget(named(QLabel("LIVE JOINT TELEMETRY"), "Section"))
        self.telemetry_label = named(QLabel("—"), "AccentValue")
        self.telemetry_label.setFixedHeight(38)
        self.telemetry_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        tel_layout.addWidget(self.telemetry_label)
        right_layout.addWidget(telemetry_box)

        splitter.addWidget(right_col)
        splitter.setSizes([710, 385, 385])
        studio_layout.addWidget(splitter, 1)

        # ── Bottom Compact Local AI Copilot Bar ──────────────────────────────────
        copilot = named(QFrame(), "Panel")
        copilot.setFixedHeight(48)
        copilot_layout = QHBoxLayout(copilot)
        copilot_layout.setContentsMargins(12, 6, 12, 6)
        copilot_layout.setSpacing(8)
        copilot_layout.addWidget(named(QLabel("LOCAL AI COPILOT"), "Section"))
        self.ai_input = QLineEdit()
        self.ai_input.setPlaceholderText("e.g. Set joint 2 to -45 degrees, open the gripper, reset…")
        self.ai_input.returnPressed.connect(self._submit_ai)
        self.ai_button = named(QPushButton("Interpret (Ollama)"), "Primary")
        self.ai_button.clicked.connect(self._submit_ai)
        self.ai_status = named(QLabel("Ollama qwen2.5:3b  •  Deterministic limit gate"), "Muted")
        self.ai_status.setMinimumWidth(240)
        copilot_layout.addWidget(self.ai_input, 1)
        copilot_layout.addWidget(self.ai_button)
        copilot_layout.addWidget(self.ai_status)
        studio_layout.addWidget(copilot)

        self.about_page = AboutProjectPage()
        self.about_page.open_studio_requested.connect(lambda: self._switch_page(0))
        self.team_page = DeveloperTeamPage()
        self.team_page.open_studio_requested.connect(lambda: self._switch_page(0))

        self.pages_stack.addWidget(studio_page)
        self.pages_stack.addWidget(self.about_page)
        self.pages_stack.addWidget(self.team_page)
        root_layout.addWidget(self.pages_stack, 1)

        self.setCentralWidget(root)

    def _switch_page(self, index: int) -> None:
        self.pages_stack.setCurrentIndex(index)
        if 0 <= index < len(self._nav_buttons):
            self._nav_buttons[index].setChecked(True)

    def _build_preview_tab(self) -> QWidget:
        wrapper = QWidget()
        wrapper.setStyleSheet("background: transparent;")
        outer = QVBoxLayout(wrapper)
        outer.setContentsMargins(2, 4, 2, 2)
        outer.setSpacing(8)

        self.preview_frame = named(QFrame(), "PreviewFrame")
        self.preview_frame.setProperty("recording", "false")
        pf_layout = QVBoxLayout(self.preview_frame)
        pf_layout.setContentsMargins(12, 10, 12, 10)
        pf_layout.setSpacing(8)

        hdr = QHBoxLayout()
        title = QLabel("PREVIEW")
        title.setStyleSheet("font-size: 16px; font-weight: 800; letter-spacing: 1.5px; color: #f4f7fc; background: transparent;")
        hdr.addStretch(1)
        hdr.addWidget(title)
        hdr.addStretch(1)
        self.live_sync_check = QCheckBox("LIVE SYNC")
        self.live_sync_check.setChecked(True)
        self.live_sync_check.setToolTip("When checked, dragging sliders drives the 3D arm immediately.")
        self.live_sync_check.setStyleSheet("background: transparent; color: #5cc8ff; font-weight: 700; font-size: 10px;")
        self.live_sync_check.toggled.connect(self._on_live_sync_toggled)
        hdr.addWidget(self.live_sync_check)
        pf_layout.addLayout(hdr)

        self.joint_scroll = QScrollArea()
        self.joint_scroll.setWidgetResizable(True)
        self.joint_content = QWidget()
        self.joint_content.setStyleSheet("background: transparent;")
        self.joint_layout = QVBoxLayout(self.joint_content)
        self.joint_layout.setContentsMargins(2, 2, 6, 2)
        self.joint_layout.setSpacing(8)
        self.joint_scroll.setWidget(self.joint_content)
        pf_layout.addWidget(self.joint_scroll, 1)

        # GRIP segmented toggle + UPDATE button (matching robotic arm.jpeg!)
        grip_title = QLabel("GRIP")
        grip_title.setAlignment(Qt.AlignCenter)
        grip_title.setStyleSheet("font-size: 12px; font-weight: 800; letter-spacing: 1px; color: #dbe4f2; background: transparent;")
        pf_layout.addWidget(grip_title)

        grip_row = QHBoxLayout()
        grip_row.setSpacing(0)
        self.gripper_open = QPushButton("OPEN")
        self.gripper_open.setCheckable(True)
        self.gripper_open.setChecked(True)
        self.gripper_open.clicked.connect(lambda: self._set_gripper_ui(True))
        self.gripper_close = QPushButton("CLOSE")
        self.gripper_close.setCheckable(True)
        self.gripper_close.clicked.connect(lambda: self._set_gripper_ui(False))
        grip_row.addWidget(self.gripper_open)
        grip_row.addWidget(self.gripper_close)
        pf_layout.addLayout(grip_row)

        self.update_action_btn = QPushButton("UPDATE")
        self.update_action_btn.setStyleSheet(
            "background: #141922; border: 1.5px solid #cbd5e1; color: #f4f7fc; "
            "font-weight: 800; letter-spacing: 1.4px; padding: 9px;"
        )
        self.update_action_btn.clicked.connect(self._update_selected_or_apply)
        pf_layout.addWidget(self.update_action_btn)

        outer.addWidget(self.preview_frame, 1)

        hint = named(
            QLabel(
                "Select an ACTION, then change PREVIEW slider values to assign them "
                "with UPDATE — or drag sliders in LIVE SYNC for instant 3D control."
            ),
            "HintRed",
        )
        hint.setWordWrap(True)
        hint.setAlignment(Qt.AlignCenter)
        outer.addWidget(hint)
        return wrapper

    def _initialize_robot_state(self) -> None:
        pose = _default_studio_pose(self.robot.spec)
        self._preview_targets = list(pose)
        self._preview_gripper_open = self.robot.spec.has_dual_jaw_gripper
        self.backend.set_joint_positions_direct(pose)
        self.backend.set_gripper(opened=self._preview_gripper_open)
        self._build_joint_controls()
        self._sync_sliders_to_targets(pose)
        self.viewport_3d.set_robot_spec(self.robot.spec)
        self.viewport_3d.set_robot_state(
            pose,
            gripper_opening=1.0 if self._preview_gripper_open else 0.0,
            demo_objects=self.backend.get_demo_objects(),
        )
        self.sequencer.set_spec(self.robot.spec, pose)
        self.ik_lab.set_spec(self.robot.spec)
        self.ik_lab.update_fk(pose)
        self.ik_lab.sync_target_from_current()
        self.control_lab.set_spec(self.robot.spec)
        self.control_lab.update_analysis(pose)
        self.active_title.setText(f"{self.robot.spec.name}  •  {self.robot.dof} AXES")

    def _clear_joint_controls(self) -> None:
        while self.joint_layout.count():
            item = self.joint_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
            elif item.layout() is not None:
                self._clear_sublayout(item.layout())
        self._joint_sliders.clear()
        self._joint_value_labels.clear()

    def _clear_sublayout(self, sub) -> None:
        while sub.count():
            item = sub.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
            elif item.layout() is not None:
                self._clear_sublayout(item.layout())

    def _build_joint_controls(self) -> None:
        self._clear_joint_controls()
        for index, joint in enumerate(self.robot.spec.joints):
            block = QVBoxLayout()
            block.setSpacing(2)

            top_row = QHBoxLayout()
            lbl = QLabel(friendly_joint_label(self.robot.spec, index))
            lbl.setStyleSheet("color: #9ba8bd; font-size: 10px; font-weight: 700; letter-spacing: 0.6px; background: transparent;")
            top_row.addWidget(lbl)
            top_row.addStretch(1)
            val_lbl = named(QLabel("0.0°"), "Value")
            top_row.addWidget(val_lbl)
            top_row.addStretch(1)
            zero_mini = QPushButton("0")
            zero_mini.setFixedSize(20, 18)
            zero_mini.setToolTip("Zero this joint")
            zero_mini.setStyleSheet("font-size: 9px; padding: 0px; border-radius: 4px;")
            zero_mini.clicked.connect(lambda _=False, j_idx=index: self._zero_single_joint(j_idx))
            top_row.addWidget(zero_mini)
            block.addLayout(top_row)

            slider = JumpSlider(Qt.Horizontal)
            if joint.kind == "revolute":
                minimum = round(math.degrees(joint.lower) * 2)
                maximum = round(math.degrees(joint.upper) * 2)
                lo_txt, hi_txt = f"{math.degrees(joint.lower):.0f}°", f"{math.degrees(joint.upper):.0f}°"
            else:
                minimum = round(joint.lower * 1000)
                maximum = round(joint.upper * 1000)
                lo_txt, hi_txt = f"{joint.lower * 1000:.0f}", f"{joint.upper * 1000:.0f}mm"
            slider.setRange(minimum, maximum)
            slider.setValue(0)
            slider.valueChanged.connect(lambda val, j_idx=index: self._slider_changed(j_idx, val))
            block.addWidget(slider)

            limits_row = QHBoxLayout()
            l1 = QLabel(lo_txt)
            l1.setStyleSheet("color: #5e6b7e; font-size: 9px; background: transparent;")
            l2 = QLabel(hi_txt)
            l2.setStyleSheet("color: #5e6b7e; font-size: 9px; background: transparent;")
            limits_row.addWidget(l1)
            limits_row.addStretch(1)
            limits_row.addWidget(l2)
            block.addLayout(limits_row)

            self.joint_layout.addLayout(block)
            self._joint_sliders.append(slider)
            self._joint_value_labels.append(val_lbl)
        self.joint_layout.addStretch(1)

        has_gripper = self.robot.spec.has_dual_jaw_gripper
        self.gripper_open.setEnabled(has_gripper)
        self.gripper_close.setEnabled(has_gripper)

    def _sync_sliders_to_targets(self, targets: list[float] | tuple[float, ...]) -> None:
        for idx, (joint, slider, val_lbl) in enumerate(
            zip(self.robot.spec.joints, self._joint_sliders, self._joint_value_labels)
        ):
            val = float(targets[idx])
            slider_val = round(math.degrees(val) * 2) if joint.kind == "revolute" else round(val * 1000)
            slider.blockSignals(True)
            slider.setValue(slider_val)
            slider.blockSignals(False)
            if joint.kind == "revolute":
                val_lbl.setText(f"{math.degrees(val):6.1f}°")
            else:
                val_lbl.setText(f"{val * 1000:5.1f} mm")

    def _zero_single_joint(self, index: int) -> None:
        if 0 <= index < len(self._joint_sliders):
            joint = self.robot.spec.joints[index]
            zero_val = max(joint.lower, min(joint.upper, 0.0))
            slider_val = round(math.degrees(zero_val) * 2) if joint.kind == "revolute" else round(zero_val * 1000)
            self._joint_sliders[index].setValue(slider_val)

    def _slider_changed(self, index: int, value: int) -> None:
        self._stop_playback()
        joint = self.robot.spec.joints[index]
        target = math.radians(value / 2.0) if joint.kind == "revolute" else value / 1000.0
        target = float(max(joint.lower, min(joint.upper, target)))
        self._preview_targets[index] = target
        if joint.kind == "revolute":
            self._joint_value_labels[index].setText(f"{math.degrees(target):6.1f}°")
        else:
            self._joint_value_labels[index].setText(f"{target * 1000:5.1f} mm")

        if self._live_sync and not self._estop_active:
            try:
                self.backend.set_joint_targets(self._preview_targets, position_gain=0.82, velocity_scale=3.8, force_scale=3.0)
            except (ValueError, IndexError) as exc:
                self.ai_status.setText(str(exc))
        self.viewport_3d.update()

    def _set_gripper_ui(self, opened: bool) -> None:
        self._preview_gripper_open = bool(opened)
        self.gripper_open.blockSignals(True)
        self.gripper_close.blockSignals(True)
        self.gripper_open.setChecked(opened)
        self.gripper_close.setChecked(not opened)
        self.gripper_open.blockSignals(False)
        self.gripper_close.blockSignals(False)
        if self._live_sync and not self._estop_active:
            self.backend.set_gripper(opened)

    def _on_live_sync_toggled(self, checked: bool) -> None:
        self._live_sync = checked
        if checked and not self._estop_active:
            self.backend.set_joint_targets(self._preview_targets, position_gain=0.82, velocity_scale=3.8, force_scale=3.0)
            self.backend.set_gripper(self._preview_gripper_open)

    def _update_selected_or_apply(self) -> None:
        updated = self.sequencer.update_selected_pose(self._preview_targets, self._preview_gripper_open)
        if not self._estop_active:
            self.backend.set_joint_targets(self._preview_targets, position_gain=0.82, velocity_scale=3.8, force_scale=3.0)
            self.backend.set_gripper(self._preview_gripper_open)
        if updated:
            self.ai_status.setText("Updated selected ACTION keyframe from PREVIEW.")
        else:
            self.ai_status.setText("Applied PREVIEW pose to simulator.")

    def _on_record_toggled(self, active: bool) -> None:
        self._recording = active
        for widget in (self.viewport_frame, self.preview_frame):
            widget.setProperty("recording", "true" if active else "false")
            widget.style().unpolish(widget)
            widget.style().polish(widget)
        self._refresh_mode_badge()

    def _refresh_mode_badge(self) -> None:
        if self._estop_active:
            self.mode_badge.setText("● E-STOP LATCHED")
            self.mode_badge.setStyleSheet(
                "color: #ff5762; font-size: 11px; font-weight: 800; letter-spacing: 1px; "
                "background: rgba(35, 10, 14, 210); padding: 4px 10px; border-radius: 5px;"
            )
        elif self._recording:
            self.mode_badge.setText("RECORDING MOTION")
            self.mode_badge.setStyleSheet(
                "color: #ef3a42; font-size: 13px; font-weight: 800; letter-spacing: 1px; "
                "background: rgba(20, 8, 10, 210); padding: 4px 10px; border-radius: 5px;"
            )
        elif self._playback_queue:
            self.mode_badge.setText("● EXECUTING SEQUENCE")
            self.mode_badge.setStyleSheet(
                "color: #22e39a; font-size: 11px; font-weight: 800; letter-spacing: 1px; "
                "background: rgba(8, 25, 18, 210); padding: 4px 10px; border-radius: 5px;"
            )
        else:
            self.mode_badge.setText("LIVE PHYSICS")
            self.mode_badge.setStyleSheet(
                "color: #38bdf8; font-size: 11px; font-weight: 800; letter-spacing: 1px; "
                "background: rgba(12, 18, 28, 190); padding: 4px 10px; border-radius: 5px;"
            )

    def _on_add_action(self) -> None:
        self.sequencer.add_pose_step(self._preview_targets, self._preview_gripper_open, duration_ms=1000)

    def _on_action_selected(self, index: int) -> None:
        if not (0 <= index < len(self.sequencer.steps)):
            return
        step = self.sequencer.steps[index]
        if step.kind != "pose":
            return
        self._preview_targets = list(step.targets)
        self._sync_sliders_to_targets(self._preview_targets)
        self._set_gripper_ui(step.gripper_open)
        if self._live_sync and not self._estop_active:
            self.backend.set_joint_targets(self._preview_targets, position_gain=0.82, velocity_scale=3.8, force_scale=3.0)
            self.backend.set_gripper(step.gripper_open)

    def _execute_sequence(self) -> None:
        if self._estop_active:
            self.ai_status.setText("Cannot execute sequence while E-STOP is active.")
            return
        steps = self.sequencer.steps
        if not steps:
            return
        self._playback_queue.clear()
        self._playback_loop_active = self.sequencer.loop_check.isChecked()
        current = [s.position for s in self.backend.read_joint_states()]
        current_grip = self._preview_gripper_open

        for idx, step in enumerate(steps):
            frames = max(4, round(step.duration_ms / 16.666))
            if step.kind == "wait":
                for _ in range(frames):
                    self._playback_queue.append(_PlaybackFrame(list(current), current_grip, idx))
            else:
                goal = list(step.targets)
                trajs = [quintic_trajectory(a, b, max(0.05, step.duration_ms / 1000.0), frames)[1] for a, b in zip(current, goal)]
                for f in range(frames):
                    frame_q = [float(tr[f]) for tr in trajs]
                    self._playback_queue.append(_PlaybackFrame(frame_q, step.gripper_open, idx))
                current = goal
                current_grip = step.gripper_open

        if self._playback_queue:
            self.sequencer.set_executing(True, 0)
            self._refresh_mode_badge()

    def _stop_playback(self) -> None:
        if self._playback_queue or self._playback_loop_active:
            self._playback_queue.clear()
            self._playback_loop_active = False
            self.sequencer.set_executing(False, None)
            self._refresh_mode_badge()

    def _on_ik_solved(self, q_targets: list[float], reachable: bool, target_xyz: tuple[float, float, float]) -> None:
        self._stop_playback()
        self.viewport_3d.set_ik_target(target_xyz, reachable)
        self._preview_targets = list(q_targets)
        self._sync_sliders_to_targets(self._preview_targets)
        if not self._estop_active:
            self.backend.set_joint_targets(self._preview_targets, position_gain=0.82, velocity_scale=3.8, force_scale=3.0)

    def _on_scene_target_picked(self, x: float, y: float, z: float) -> None:
        self.ik_lab.set_target_xyz(x, y, z)

    def _on_click_pick_toggled(self, enabled: bool) -> None:
        self.viewport_3d.click_to_target = enabled

    def _on_path_preview(self, xyz_path: np.ndarray, q_path: np.ndarray) -> None:
        self.viewport_3d.set_planned_path(xyz_path)
        self.control_lab.set_planned_joint_path(q_path)

    def _on_path_execute(self, q_path: np.ndarray, duration_s: float) -> None:
        if self._estop_active or len(q_path) < 2:
            return
        self._stop_playback()
        total_frames = max(12, round(duration_s * 60.0))
        src_idx = np.linspace(0, len(q_path) - 1, total_frames)
        for s in src_idx:
            i0 = int(math.floor(s))
            i1 = min(len(q_path) - 1, i0 + 1)
            frac = s - i0
            q_interp = ((1.0 - frac) * q_path[i0] + frac * q_path[i1]).tolist()
            self._playback_queue.append(_PlaybackFrame(q_interp, self._preview_gripper_open, None))
        self.sequencer.set_executing(True, None)
        self._refresh_mode_badge()

    def _on_path_to_actions(self, q_path: np.ndarray, duration_s: float) -> None:
        if len(q_path) < 2:
            return
        keyframe_indices = np.linspace(0, len(q_path) - 1, min(8, len(q_path)), dtype=int)
        seg_ms = max(150, round((duration_s * 1000.0) / max(1, len(keyframe_indices) - 1)))
        for idx in keyframe_indices[1:]:
            self.sequencer.add_pose_step(q_path[int(idx)].tolist(), self._preview_gripper_open, duration_ms=seg_ms)
        self.ai_status.setText(f"Added {len(keyframe_indices) - 1} path keyframes to ACTIONS.")

    def _on_workspace_toggled(self, points) -> None:
        self.viewport_3d.show_workspace = points is not None
        self.viewport_3d.set_workspace_points(points)

    def _apply_direct_joint_targets(self, q_targets: list[float]) -> None:
        if self._estop_active:
            return
        self._preview_targets = list(q_targets)
        self._sync_sliders_to_targets(q_targets)
        self.backend.set_joint_targets(q_targets, position_gain=0.82, velocity_scale=3.8, force_scale=3.0)

    def _toggle_viewport_layer(self, attr: str, enabled: bool) -> None:
        setattr(self.viewport_3d, attr, bool(enabled))
        self.viewport_3d.update()

    def _reset_demo_block(self) -> None:
        self.backend.reset_demo_objects()
        self.viewport_3d.clear_trail()

    def _open_robot_designer(self) -> None:
        dialog = RobotDesignerDialog(self.robot.spec, self)
        if dialog.exec() == QDialog.Accepted and dialog.result_spec is not None:
            self.robot_selector.blockSignals(True)
            self.robot_selector.setCurrentText("Custom N-DOF")
            self.robot_selector.blockSignals(False)
            self.custom_dof.blockSignals(True)
            self.custom_dof.setValue(dialog.result_spec.dof)
            self.custom_dof.blockSignals(False)
            try:
                self._replace_robot(dialog.result_spec)
                self.ai_status.setText("Custom robot design validated and loaded into 3D studio.")
            except Exception as exc:
                QMessageBox.critical(self, "Robot load failed", str(exc))

    def _change_robot(self, name: str) -> None:
        self.custom_dof.setVisible(name == "Custom N-DOF")
        if name == "Custom N-DOF":
            self._change_custom_dof(self.custom_dof.value())
            return
        if name not in self._specs:
            return
        self._replace_robot(self._specs[name]())

    def _change_custom_dof(self, dof: int) -> None:
        if self.robot_selector.currentText() == "Custom N-DOF":
            self._replace_robot(custom_n_dof(dof))

    def _replace_robot(self, spec: RobotSpec) -> None:
        self._stop_playback()
        self._timer.stop()
        self.backend.disconnect()
        self.robot = RobotModel(spec)
        self.backend = PyBulletBackend(self.robot)
        self.backend.connect()
        self.ik_lab.set_backend(self.backend)
        self.control_lab.set_backend(self.backend)
        self._estop_active = False
        self.estop_button.setText("E-STOP")
        self._initialize_robot_state()
        self._refresh_mode_badge()
        self._timer.start(16)
        self.status_label.setText(f"● {spec.dof}-DOF Online")
        self.status_label.setStyleSheet("color: #3be0a9; font-size: 11px; font-weight: 700; background: transparent;")

    def _tick(self) -> None:
        if not self.backend.connected:
            return

        if self._playback_queue and not self._estop_active:
            frame = self._playback_queue.pop(0)
            self._preview_targets = list(frame.targets)
            self.backend.set_joint_targets(frame.targets, position_gain=0.88, velocity_scale=4.0, force_scale=3.0)
            if frame.gripper_open != self._preview_gripper_open:
                self._set_gripper_ui(frame.gripper_open)
            self.backend.set_gripper(frame.gripper_open)
            self._sync_sliders_to_targets(frame.targets)
            if frame.step_index is not None:
                self.sequencer.set_executing(True, frame.step_index)
            if not self._playback_queue:
                if self._playback_loop_active:
                    self._execute_sequence()
                else:
                    self.sequencer.set_executing(False, None)
                    self._refresh_mode_badge()

        # 4 PyBullet substeps at 1/240s = exact 1x real-time 60Hz (<0.3ms!)
        self.backend.step(4)
        states = self.backend.read_joint_states()
        positions = [state.position for state in states]
        grip_open = self.backend.read_gripper_opening()

        # Instant GPU OpenGL update (0-lag ghost when preview differs from physics state!)
        self.viewport_3d.set_robot_state(
            positions,
            gripper_opening=grip_open,
            ghost_positions=self._preview_targets,
            demo_objects=self.backend.get_demo_objects(),
        )

        # Throttle text/FK/analysis label refreshes to 15 Hz so Qt never thrashes layout
        self._ui_frame_counter += 1
        if self._ui_frame_counter % 4 == 0:
            ee_mat = forward_kinematics(self.robot.spec, positions)
            x, y, z = float(ee_mat[0, 3]), float(ee_mat[1, 3]), float(ee_mat[2, 3])
            fps = min(120.0, self.viewport_3d.current_fps)
            self.ee_hud.setText(f"EE ({x:+.2f}, {y:+.2f}, {z:+.2f}) m  •  {fps:.0f} FPS")

            parts: list[str] = []
            for idx, (joint, state) in enumerate(zip(self.robot.spec.joints, states)):
                if joint.kind == "revolute":
                    parts.append(f"J{idx + 1}: {math.degrees(state.position):+6.1f}°")
                else:
                    parts.append(f"J{idx + 1}: {state.position * 1000:5.1f}mm")
            if len(parts) > 3:
                mid = (len(parts) + 1) // 2
                self.telemetry_label.setText("   ".join(parts[:mid]) + "\n" + "   ".join(parts[mid:]))
            else:
                self.telemetry_label.setText("   ".join(parts))

            active_tab = self.center_tabs.currentIndex()
            if active_tab == 1:
                self.ik_lab.update_fk(positions)
            elif active_tab == 2:
                self.control_lab.update_analysis(positions)

    def _go_home_pose(self) -> None:
        if self._estop_active:
            return
        self._stop_playback()
        pose = _default_studio_pose(self.robot.spec)
        self._preview_targets = list(pose)
        self._sync_sliders_to_targets(pose)
        self.backend.set_joint_targets(pose, position_gain=0.82, velocity_scale=3.8, force_scale=3.0)
        self._set_gripper_ui(self.robot.spec.has_dual_jaw_gripper)
        self.backend.set_gripper(self._preview_gripper_open)

    def _reset_pose(self) -> None:
        if self._estop_active:
            return
        self._stop_playback()
        targets = [0.0] * self.robot.dof
        self._preview_targets = list(targets)
        self.backend.set_joint_targets(targets, position_gain=0.82, velocity_scale=3.8, force_scale=3.0)
        self._sync_sliders_to_targets(targets)
        self._set_gripper_ui(False)
        self.backend.set_gripper(opened=False)

    def _toggle_estop(self) -> None:
        if not self._estop_active:
            self._stop_playback()
            self.backend.emergency_stop()
            self._estop_active = True
            self.estop_button.setText("RESUME")
            self.status_label.setText("● E-STOP")
            self.status_label.setStyleSheet("color: #ff667a; font-size: 11px; font-weight: 700; background: transparent;")
        else:
            self.backend.resume()
            self._estop_active = False
            self.estop_button.setText("E-STOP")
            self.status_label.setText(f"● {self.robot.dof}-DOF Online")
            self.status_label.setStyleSheet("color: #3be0a9; font-size: 11px; font-weight: 700; background: transparent;")
        self._refresh_mode_badge()

    def _submit_ai(self) -> None:
        if self._ai_worker is not None and self._ai_worker.isRunning():
            return
        command = self.ai_input.text().strip()
        if not command:
            return
        self.ai_button.setEnabled(False)
        self.robot_selector.setEnabled(False)
        self.custom_dof.setEnabled(False)
        self.ai_status.setText("Querying local Ollama and validating safety gate…")
        self._ai_worker = AiWorker(command, self.robot)
        self._ai_worker.completed.connect(self._apply_ai_command)
        self._ai_worker.failed.connect(self._ai_failed)
        self._ai_worker.finished.connect(self._ai_finished)
        self._ai_worker.start()

    def _apply_ai_command(self, command: dict) -> None:
        if self._estop_active:
            self.ai_status.setText("Command rejected: emergency stop is active.")
            return
        action = command["action"]
        if action == "set_joint":
            targets = list(self.robot.joint_targets)
            targets[command["joint"]] = command["value"]
            self._preview_targets = targets
            self.backend.set_joint_targets(targets, position_gain=0.82, velocity_scale=3.8, force_scale=3.0)
            joint = self.robot.spec.joints[command["joint"]]
            slider_value = (
                round(math.degrees(command["value"]) * 2)
                if joint.kind == "revolute"
                else round(command["value"] * 1000)
            )
            self._joint_sliders[command["joint"]].blockSignals(True)
            self._joint_sliders[command["joint"]].setValue(slider_value)
            self._joint_sliders[command["joint"]].blockSignals(False)
            self._sync_sliders_to_targets(targets)
            self.ai_status.setText(f"Validated and applied target for {joint.name}.")
        elif action == "gripper":
            opened = command["state"] == "open"
            self._set_gripper_ui(opened)
            self.backend.set_gripper(opened)
            self.ai_status.setText(f"Validated gripper command: {command['state']}.")
        elif action == "reset":
            self._reset_pose()
            self.ai_status.setText("Validated reset command applied.")

    def _ai_failed(self, message: str) -> None:
        self.ai_status.setText(message)

    def _ai_finished(self) -> None:
        self.ai_button.setEnabled(True)
        self.robot_selector.setEnabled(True)
        self.custom_dof.setEnabled(self.robot_selector.currentText() == "Custom N-DOF")

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self.viewport_3d.cleanup_gl()
        self.backend.disconnect()
        event.accept()
