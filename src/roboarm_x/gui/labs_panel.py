from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

matplotlib.rcParams["font.family"] = "Times New Roman"
matplotlib.rcParams["font.serif"] = ["Times New Roman", "Times", "serif"]
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from roboarm_x.config.robot_specs import RobotSpec
from roboarm_x.controllers.simulator import TrackingExperimentResult, run_closed_loop_tracking
from roboarm_x.mathematics.kinematics import (
    forward_kinematics,
    geometric_jacobian,
    inverse_kinematics_2link,
    numerical_inverse_kinematics,
    numerical_inverse_kinematics_pose,
)
from roboarm_x.mathematics.robot_analysis import analyse_singularity, sample_workspace
from roboarm_x.mathematics.transforms import homogeneous_transform
from roboarm_x.physics.collision import PyBulletCollisionChecker
from roboarm_x.planning.cartesian import (
    cartesian_circle_path,
    cartesian_line_path,
    solve_cartesian_path,
)
from roboarm_x.planning.joint_space import QuinticJointPlanner
from roboarm_x.planning.rrt import RRTPlanner
from roboarm_x.planning.rrt_star import RRTStarPlanner


class IKPathLabWidget(QScrollArea):
    """Forward/Inverse kinematics, reachability check, and Cartesian/RRT path generator."""

    ik_targets_solved = Signal(list, bool, tuple)      # (joint_targets, reachable, target_xyz)
    path_preview_ready = Signal(object, object)        # (points_xyz_Nx3, joint_waypoints_NxDOF)
    path_execute_requested = Signal(object, float)     # (joint_waypoints_NxDOF, duration_s)
    path_to_actions_requested = Signal(object, float)  # (joint_waypoints_NxDOF, duration_s)
    click_pick_toggled = Signal(bool)

    def __init__(self, spec: RobotSpec, parent=None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._spec = spec
        self._current_q: list[float] = [0.0] * spec.dof
        self._last_joint_path: np.ndarray | None = None
        self._last_xyz_path: np.ndarray | None = None
        self._backend = None

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 8, 10)
        layout.setSpacing(10)

        # 1. Live Forward Kinematics & 4x4 Homogeneous Matrix
        fk_box = QFrame()
        fk_box.setObjectName("PreviewFrame")
        fk_layout = QVBoxLayout(fk_box)
        fk_layout.setContentsMargins(10, 8, 10, 8)
        fk_layout.setSpacing(6)
        fk_layout.addWidget(self._section("FORWARD KINEMATICS  •  4×4 MATRIX"))
        self.ee_summary = QLabel("EE: X 0.000  Y 0.000  Z 0.000 m")
        self.ee_summary.setObjectName("AccentValue")
        fk_layout.addWidget(self.ee_summary)
        fk_mat_frame = QFrame()
        fk_mat_frame.setStyleSheet(
            "background: #080b10; border: 1px solid #1e2736; border-radius: 5px; padding: 4px;"
        )
        fk_grid = QGridLayout(fk_mat_frame)
        fk_grid.setContentsMargins(6, 4, 6, 4)
        fk_grid.setHorizontalSpacing(8)
        fk_grid.setVerticalSpacing(2)
        self._fk_cells: list[list[QLabel]] = []
        for r in range(4):
            row_cells: list[QLabel] = []
            for c in range(4):
                cell = QLabel("+0.000")
                cell.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                cell.setStyleSheet(
                    "font-family: 'Times New Roman'; font-size: 11px; "
                    "color: #c7d5e8; border: none; background: transparent;"
                )
                fk_grid.addWidget(cell, r, c)
                row_cells.append(cell)
            self._fk_cells.append(row_cells)
        fk_layout.addWidget(fk_mat_frame)
        layout.addWidget(fk_box)

        # 2. Inverse Kinematics Solver
        ik_box = QFrame()
        ik_box.setObjectName("PreviewFrame")
        ik_layout = QVBoxLayout(ik_box)
        ik_layout.setContentsMargins(10, 8, 10, 8)
        ik_layout.setSpacing(7)
        ik_hdr = QHBoxLayout()
        ik_hdr.addWidget(self._section("INVERSE KINEMATICS TARGET"))
        ik_hdr.addStretch(1)
        use_curr_btn = QPushButton("Use EE")
        use_curr_btn.clicked.connect(self.sync_target_from_current)
        ik_hdr.addWidget(use_curr_btn)
        ik_layout.addLayout(ik_hdr)

        xyz_grid = QGridLayout()
        xyz_grid.setSpacing(6)
        self.tx = self._coord_spin(0.45)
        self.ty = self._coord_spin(0.00)
        self.tz = self._coord_spin(0.32)
        for col, (lbl, spin) in enumerate((("X (m)", self.tx), ("Y (m)", self.ty), ("Z (m)", self.tz))):
            l = QLabel(lbl)
            l.setObjectName("Muted")
            xyz_grid.addWidget(l, 0, col)
            xyz_grid.addWidget(spin, 1, col)
            spin.valueChanged.connect(self._on_target_spin_changed)
        ik_layout.addLayout(xyz_grid)

        mode_row = QHBoxLayout()
        self.ik_mode = QComboBox()
        self.ik_mode.addItems(["Auto (Analytical 2R / DLS)", "Numerical Position IK", "Full 6D Pose IK"])
        self.elbow_up_check = QCheckBox("Elbow Up")
        self.elbow_up_check.setChecked(True)
        self.elbow_up_check.setStyleSheet("background: transparent;")
        mode_row.addWidget(self.ik_mode, 1)
        mode_row.addWidget(self.elbow_up_check)
        ik_layout.addLayout(mode_row)

        opts_row = QHBoxLayout()
        self.live_track_check = QCheckBox("Live Track Target")
        self.live_track_check.setStyleSheet("background: transparent;")
        self.click_pick_check = QCheckBox("Click 3D Scene")
        self.click_pick_check.setStyleSheet("background: transparent;")
        self.click_pick_check.toggled.connect(self.click_pick_toggled.emit)
        opts_row.addWidget(self.live_track_check)
        opts_row.addWidget(self.click_pick_check)
        opts_row.addStretch(1)
        ik_layout.addLayout(opts_row)

        self.reach_status = QLabel("● Ready — enter XYZ target or click 3D scene")
        self.reach_status.setObjectName("Muted")
        ik_layout.addWidget(self.reach_status)

        solve_btn = QPushButton("SOLVE && MOVE TO TARGET")
        solve_btn.setObjectName("Primary")
        solve_btn.clicked.connect(self.solve_and_emit)
        ik_layout.addWidget(solve_btn)
        layout.addWidget(ik_box)

        # 3. Path & Sampling Motion Planner
        path_box = QFrame()
        path_box.setObjectName("PreviewFrame")
        path_layout = QVBoxLayout(path_box)
        path_layout.setContentsMargins(10, 8, 10, 8)
        path_layout.setSpacing(7)
        path_layout.addWidget(self._section("TRAJECTORY & RRT* PATH PLANNER"))

        p_grid = QGridLayout()
        p_grid.setSpacing(6)
        self.path_kind = QComboBox()
        self.path_kind.addItems(
            ["Straight Line (Current → Target)", "Circular Path", "Quintic Joint Space", "RRT (Collision-Free)", "RRT* (Optimal)"]
        )
        p_grid.addWidget(QLabel("Path Type"), 0, 0)
        p_grid.addWidget(self.path_kind, 0, 1, 1, 3)

        self.radius_spin = QDoubleSpinBox()
        self.radius_spin.setRange(0.03, 0.50)
        self.radius_spin.setSingleStep(0.02)
        self.radius_spin.setValue(0.14)

        self.plane_combo = QComboBox()
        self.plane_combo.addItems(["XY", "XZ", "YZ"])

        self.duration_spin = QDoubleSpinBox()
        self.duration_spin.setRange(0.4, 20.0)
        self.duration_spin.setSingleStep(0.5)
        self.duration_spin.setValue(3.0)

        self.samples_spin = QSpinBox()
        self.samples_spin.setRange(12, 240)
        self.samples_spin.setValue(72)

        p_grid.addWidget(QLabel("Radius (m)"), 1, 0)
        p_grid.addWidget(self.radius_spin, 1, 1)
        p_grid.addWidget(QLabel("Plane"), 1, 2)
        p_grid.addWidget(self.plane_combo, 1, 3)
        p_grid.addWidget(QLabel("Duration (s)"), 2, 0)
        p_grid.addWidget(self.duration_spin, 2, 1)
        p_grid.addWidget(QLabel("Samples"), 2, 2)
        p_grid.addWidget(self.samples_spin, 2, 3)
        path_layout.addLayout(p_grid)

        self.path_status = QLabel("No path generated yet.")
        self.path_status.setObjectName("Muted")
        self.path_status.setWordWrap(True)
        path_layout.addWidget(self.path_status)

        btn_row = QHBoxLayout()
        preview_path_btn = QPushButton("Preview 3D")
        preview_path_btn.clicked.connect(self.generate_path_preview)
        run_path_btn = QPushButton("Run Path")
        run_path_btn.setObjectName("Primary")
        run_path_btn.clicked.connect(self.run_generated_path)
        to_actions_btn = QPushButton("+ Actions")
        to_actions_btn.clicked.connect(self.export_path_to_actions)
        btn_row.addWidget(preview_path_btn)
        btn_row.addWidget(run_path_btn)
        btn_row.addWidget(to_actions_btn)
        path_layout.addLayout(btn_row)

        layout.addWidget(path_box)
        layout.addStretch(1)
        self.setWidget(container)

    def _section(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("Section")
        return lbl

    def _coord_spin(self, val: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(-1.5, 1.5)
        spin.setSingleStep(0.02)
        spin.setDecimals(3)
        spin.setValue(val)
        return spin

    def set_backend(self, backend) -> None:
        self._backend = backend

    def set_spec(self, spec: RobotSpec) -> None:
        self._spec = spec
        self._current_q = [0.0] * spec.dof
        self._last_joint_path = None
        self._last_xyz_path = None
        self.elbow_up_check.setVisible(spec.dof == 2)
        self.update_fk(self._current_q)
        self.sync_target_from_current()

    def update_fk(self, q: list[float]) -> None:
        if len(q) != self._spec.dof:
            return
        self._current_q = list(q)
        mat = forward_kinematics(self._spec, q)
        x, y, z = float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3])
        self.ee_summary.setText(f"EE:  X {x:+.3f} m   Y {y:+.3f} m   Z {z:+.3f} m")
        for r in range(4):
            for c in range(4):
                self._fk_cells[r][c].setText(f"{mat[r, c]:+.3f}")

    def sync_target_from_current(self) -> None:
        mat = forward_kinematics(self._spec, self._current_q)
        for spin, val in zip((self.tx, self.ty, self.tz), mat[:3, 3]):
            spin.blockSignals(True)
            spin.setValue(float(val))
            spin.blockSignals(False)

    def set_target_xyz(self, x: float, y: float, z: float) -> None:
        for spin, val in zip((self.tx, self.ty, self.tz), (x, y, z)):
            spin.blockSignals(True)
            spin.setValue(float(val))
            spin.blockSignals(False)
        self.solve_and_emit()

    def _on_target_spin_changed(self) -> None:
        if self.live_track_check.isChecked():
            self.solve_and_emit()

    def _solve_ik_for(self, target_xyz: tuple[float, float, float]) -> tuple[list[float], bool, float]:
        mode = self.ik_mode.currentText()
        spec = self._spec
        is_planar_2r = (
            spec.dof == 2
            and all(j.kind == "revolute" for j in spec.joints)
            and all(np.allclose(j.axis, (0.0, 0.0, 1.0), atol=1e-6) for j in spec.joints)
        )
        if mode.startswith("Auto") and is_planar_2r and abs(target_xyz[2] - 0.22) <= 0.05:
            l1, l2 = spec.joints[0].link_length, spec.joints[1].link_length
            try:
                q1, q2 = inverse_kinematics_2link(
                    target_xyz[0], target_xyz[1], l1, l2, elbow_up=self.elbow_up_check.isChecked()
                )
                in_limits = (
                    spec.joints[0].lower <= q1 <= spec.joints[0].upper
                    and spec.joints[1].lower <= q2 <= spec.joints[1].upper
                )
                if in_limits:
                    err = float(np.linalg.norm(
                        np.array(target_xyz[:2]) - forward_kinematics(spec, [q1, q2])[:2, 3]
                    ))
                    return [q1, q2], True, err
            except ValueError:
                pass

        if mode == "Full 6D Pose IK":
            current_rot = forward_kinematics(spec, self._current_q)[:3, :3]
            target_t = homogeneous_transform(rotation=current_rot, translation=target_xyz)
            res = numerical_inverse_kinematics_pose(
                spec, target_t, initial_positions=self._current_q, max_iterations=400
            )
            return list(res.positions), res.success, res.position_error

        res = numerical_inverse_kinematics(
            spec, target_xyz, initial_positions=self._current_q, tolerance=5e-4, max_iterations=300
        )
        reachable = res.position_error <= 0.012
        return list(res.positions), reachable, res.position_error

    def solve_and_emit(self) -> None:
        xyz = (self.tx.value(), self.ty.value(), self.tz.value())
        q_sol, reachable, err = self._solve_ik_for(xyz)
        if reachable:
            self.reach_status.setText(f"● REACHABLE  (err {err * 1000:.2f} mm)")
            self.reach_status.setStyleSheet("color: #22d39b; font-weight: 700; font-size: 11px; background: transparent;")
        else:
            self.reach_status.setText(f"● OUT OF WORKSPACE / CLAMPED  (err {err * 1000:.1f} mm)")
            self.reach_status.setStyleSheet("color: #f4585d; font-weight: 700; font-size: 11px; background: transparent;")
        self.ik_targets_solved.emit(q_sol, reachable, xyz)

    def _build_path(self) -> tuple[np.ndarray, np.ndarray, str] | None:
        kind = self.path_kind.currentText()
        samples = self.samples_spin.value()
        current_xyz = forward_kinematics(self._spec, self._current_q)[:3, 3]
        target_xyz = np.array([self.tx.value(), self.ty.value(), self.tz.value()], dtype=float)

        if kind.startswith("Straight Line"):
            pts = cartesian_line_path(current_xyz, target_xyz, sample_count=samples)
            res = solve_cartesian_path(self._spec, pts, initial_positions=self._current_q)
            status = (
                f"Line path: {samples} pts, max err {res.max_position_error * 1000:.1f} mm "
                f"({'All reachable' if res.all_reachable else 'Partially clamped'})"
            )
            return res.achieved_positions, res.joint_waypoints, status

        if kind.startswith("Circular"):
            pts = cartesian_circle_path(
                target_xyz,
                radius=self.radius_spin.value(),
                plane=self.plane_combo.currentText(),
                sample_count=samples,
            )
            res = solve_cartesian_path(self._spec, pts, initial_positions=self._current_q)
            status = (
                f"Circle ({self.plane_combo.currentText()}, r={self.radius_spin.value():.2f}m): "
                f"max err {res.max_position_error * 1000:.1f} mm"
            )
            return res.achieved_positions, res.joint_waypoints, status

        goal_q, reachable, _ = self._solve_ik_for(tuple(target_xyz))
        start_q = np.asarray(self._current_q, dtype=float)
        goal_arr = np.asarray(goal_q, dtype=float)

        if kind.startswith("Quintic"):
            q_path = QuinticJointPlanner(self.duration_spin.value(), samples).plan(start_q, goal_arr)
            xyz_path = np.asarray([forward_kinematics(self._spec, q)[:3, 3] for q in q_path], dtype=float)
            return xyz_path, q_path, f"Quintic joint path: {len(q_path)} samples, C² smooth."

        bounds = [(j.lower, j.upper) for j in self._spec.joints]
        collision_fn = None
        if self._backend is not None and hasattr(self._backend, "is_collision_free"):
            checker = PyBulletCollisionChecker(self._backend)
            if checker(start_q) and checker(goal_arr):
                collision_fn = checker
        planner_cls = RRTStarPlanner if kind.startswith("RRT*") else RRTPlanner
        planner = planner_cls(
            bounds=bounds,
            collision_free=collision_fn,
            step_size=0.35,
            edge_resolution=0.08,
            max_iterations=1800,
            goal_bias=0.22,
        )
        raw_path = planner.plan(start_q, goal_arr)
        # Densify RRT/RRT* piecewise-linear path cleanly to `samples` steps for smooth 60fps execution
        dense_list: list[np.ndarray] = []
        seg_count = max(1, len(raw_path) - 1)
        per_seg = max(4, samples // seg_count)
        for a, b in zip(raw_path[:-1], raw_path[1:]):
            for t in np.linspace(0.0, 1.0, per_seg, endpoint=False):
                dense_list.append(a + t * (b - a))
        dense_list.append(raw_path[-1])
        q_path = np.asarray(dense_list, dtype=float)
        xyz_path = np.asarray([forward_kinematics(self._spec, q)[:3, 3] for q in q_path], dtype=float)
        col_note = "PyBullet collision-checked" if collision_fn else "kinematic bounds-checked"
        return (
            xyz_path,
            q_path,
            f"{'RRT*' if planner_cls is RRTStarPlanner else 'RRT'} ({col_note}): "
            f"{len(raw_path)} nodes, cost {planner.last_path_cost:.2f} rad ({'OK' if reachable else 'clamped'})",
        )

    def generate_path_preview(self) -> bool:
        try:
            built = self._build_path()
            if built is None:
                return False
            xyz_path, q_path, msg = built
            self._last_xyz_path = xyz_path
            self._last_joint_path = q_path
            self.path_status.setText(msg)
            self.path_preview_ready.emit(xyz_path, q_path)
            return True
        except Exception as exc:
            self.path_status.setText(f"Path error: {exc}")
            return False

    def run_generated_path(self) -> None:
        if self.generate_path_preview() and self._last_joint_path is not None:
            self.path_execute_requested.emit(self._last_joint_path, self.duration_spin.value())

    def export_path_to_actions(self) -> None:
        if self.generate_path_preview() and self._last_joint_path is not None:
            self.path_to_actions_requested.emit(self._last_joint_path, self.duration_spin.value())


class ControlLabWidget(QScrollArea):
    """P/PI/PD/PID/Computed-Torque controller switcher, Matplotlib error plotter & dynamics lab."""

    workspace_toggled = Signal(object)  # np.ndarray Nx3 or None
    sync_robot_pose = Signal(list)

    def __init__(self, spec: RobotSpec, parent=None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._spec = spec
        self._backend = None
        self._current_q: list[float] = [0.0] * spec.dof
        self._planned_q_path: np.ndarray | None = None
        self._last_result: TrackingExperimentResult | None = None
        self._workspace_visible = False

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 8, 10)
        layout.setSpacing(10)

        # 1. Controller Selection & Tuning
        ctrl_box = QFrame()
        ctrl_box.setObjectName("PreviewFrame")
        ctrl_layout = QVBoxLayout(ctrl_box)
        ctrl_layout.setContentsMargins(10, 8, 10, 8)
        ctrl_layout.setSpacing(7)
        ctrl_layout.addWidget(self._section("CONTROLLER & SPEED CLAMPING"))

        grid = QGridLayout()
        grid.setSpacing(6)
        self.ctrl_combo = QComboBox()
        self.ctrl_combo.addItems(["PID", "P", "PI", "PD", "Computed Torque"])
        self.ctrl_combo.currentTextChanged.connect(self._on_controller_changed)
        grid.addWidget(QLabel("Controller"), 0, 0)
        grid.addWidget(self.ctrl_combo, 0, 1, 1, 3)

        self.kp_spin = self._gain_spin(4.5, 0.0, 50.0, 0.5)
        self.ki_spin = self._gain_spin(0.4, 0.0, 20.0, 0.1)
        self.kd_spin = self._gain_spin(0.25, 0.0, 10.0, 0.05)
        self.speed_spin = self._gain_spin(1.0, 0.1, 2.0, 0.1)

        grid.addWidget(QLabel("Kp"), 1, 0)
        grid.addWidget(self.kp_spin, 1, 1)
        grid.addWidget(QLabel("Ki"), 1, 2)
        grid.addWidget(self.ki_spin, 1, 3)
        grid.addWidget(QLabel("Kd"), 2, 0)
        grid.addWidget(self.kd_spin, 2, 1)
        grid.addWidget(QLabel("Speed Scale"), 2, 2)
        grid.addWidget(self.speed_spin, 2, 3)
        ctrl_layout.addLayout(grid)

        src_row = QHBoxLayout()
        self.exp_source = QComboBox()
        self.exp_source.addItems(["Step Response", "Active IK Path"])
        src_row.addWidget(self.exp_source, 1)
        run_btn = QPushButton("RUN && PLOT")
        run_btn.setObjectName("Primary")
        run_btn.clicked.connect(self.run_experiment)
        export_btn = QPushButton("CSV")
        export_btn.setToolTip("Export error log to CSV")
        export_btn.clicked.connect(self._export_csv)
        src_row.addWidget(run_btn)
        src_row.addWidget(export_btn)
        ctrl_layout.addLayout(src_row)

        self.metrics_label = QLabel("Run a controller experiment to log & plot tracking error.")
        self.metrics_label.setObjectName("AccentValue")
        self.metrics_label.setWordWrap(True)
        ctrl_layout.addWidget(self.metrics_label)
        layout.addWidget(ctrl_box)

        # 2. Embedded Dark-Theme Matplotlib Error Plot
        plot_box = QFrame()
        plot_box.setObjectName("PreviewFrame")
        plot_layout = QVBoxLayout(plot_box)
        plot_layout.setContentsMargins(8, 8, 8, 8)
        plot_layout.addWidget(self._section("MATPLOTLIB TRACKING ERROR PLOT"))

        self.figure = Figure(figsize=(3.0, 2.5), dpi=100, facecolor="#0a0e15")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.canvas.setMinimumHeight(235)
        self.canvas.setMinimumWidth(240)
        self._init_empty_plot()
        plot_layout.addWidget(self.canvas)
        layout.addWidget(plot_box)

        # 3. Singularity, Dynamics & Workspace Cloud
        dyn_box = QFrame()
        dyn_box.setObjectName("PreviewFrame")
        dyn_layout = QVBoxLayout(dyn_box)
        dyn_layout.setContentsMargins(10, 8, 10, 8)
        dyn_layout.setSpacing(6)
        dyn_layout.addWidget(self._section("SINGULARITY & DYNAMICS"))
        self.singularity_label = QLabel("Condition #: —   |   Min σ: —")
        self.singularity_label.setObjectName("Value")
        self.singularity_label.setWordWrap(True)
        self.dynamics_label = QLabel("Gravity ||g(q)||: — Nm")
        self.dynamics_label.setObjectName("Muted")
        dyn_layout.addWidget(self.singularity_label)
        dyn_layout.addWidget(self.dynamics_label)

        ws_btn = QPushButton("Toggle 3D Workspace Cloud (2k pts)")
        ws_btn.setCheckable(True)
        ws_btn.toggled.connect(self._toggle_workspace_cloud)
        self.ws_btn = ws_btn
        dyn_layout.addWidget(ws_btn)
        layout.addWidget(dyn_box)

        layout.addStretch(1)
        self.setWidget(container)

    def _section(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("Section")
        return lbl

    def _gain_spin(self, val: float, lo: float, hi: float, step: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(2)
        s.setValue(val)
        return s

    def set_backend(self, backend) -> None:
        self._backend = backend

    def set_spec(self, spec: RobotSpec) -> None:
        self._spec = spec
        self._current_q = [0.0] * spec.dof
        self._planned_q_path = None
        self._last_result = None
        if self._workspace_visible:
            self.ws_btn.setChecked(False)
        self._init_empty_plot()
        self.update_analysis(self._current_q)

    def set_planned_joint_path(self, q_path: np.ndarray | None) -> None:
        self._planned_q_path = q_path

    def update_analysis(self, q: list[float]) -> None:
        if len(q) != self._spec.dof:
            return
        self._current_q = list(q)
        jac = geometric_jacobian(self._spec, q)
        metrics = analyse_singularity(jac[:3, :])
        cond_str = "∞ (SINGULAR)" if math.isinf(metrics.condition_number) else f"{metrics.condition_number:.2f}"
        min_sv = min(metrics.singular_values) if metrics.singular_values else 0.0
        self.singularity_label.setText(
            f"Rank: {metrics.rank}/3   |   Cond #: {cond_str}   |   σ_min: {min_sv:.4f}"
        )
        if self._backend is not None and self._backend.connected and hasattr(self._backend, "gravity_compensation"):
            try:
                g = np.asarray(self._backend.gravity_compensation(), dtype=float)
                self.dynamics_label.setText(
                    f"PyBullet Gravity Comp ||g(q)||: {float(np.linalg.norm(g)):.2f} N·m"
                )
            except Exception:
                pass

    def _on_controller_changed(self, text: str) -> None:
        self.ki_spin.setEnabled(text in ("PI", "PID"))
        self.kd_spin.setEnabled(text in ("PD", "PID", "Computed Torque"))

    def _init_empty_plot(self) -> None:
        self.figure.clear()
        ax1 = self.figure.add_subplot(211, facecolor="#0d131d")
        ax2 = self.figure.add_subplot(212, facecolor="#0d131d")
        for ax, title, ylabel in (
            (ax1, "Tracking Error vs Time", "Error"),
            (ax2, "Joint Response", "Angle (deg)"),
        ):
            ax.set_title(title, color="#dce5f2", fontsize=9, fontweight="bold")
            ax.set_ylabel(ylabel, color="#9aa8bd", fontsize=8)
            ax.tick_params(colors="#8a98ad", labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#253042")
            ax.grid(True, color="#1a2230", linestyle="--", linewidth=0.6)
        ax2.set_xlabel("Time (s)", color="#9aa8bd", fontsize=8)
        self.figure.tight_layout(pad=1.1)
        self.canvas.draw()

    def run_experiment(self) -> None:
        spec = self._spec
        if (
            self.exp_source.currentIndex() == 1
            and self._planned_q_path is not None
            and len(self._planned_q_path) >= 2
            and self._planned_q_path.shape[1] == spec.dof
        ):
            target_traj = self._planned_q_path
            q_init = target_traj[0].copy()
        else:
            q_init = np.zeros(spec.dof, dtype=float)
            goal = np.array(
                [min(j.upper * 0.6, max(j.lower * 0.6, 0.65 if idx % 2 == 0 else -0.55)) for idx, j in enumerate(spec.joints)],
                dtype=float,
            )
            target_traj = np.repeat(goal[None, :], 120, axis=0)

        res = run_closed_loop_tracking(
            spec=spec,
            controller_kind=self.ctrl_combo.currentText(),
            target_trajectory=target_traj,
            initial_positions=q_init,
            dt=1.0 / 60.0,
            kp=self.kp_spin.value(),
            ki=self.ki_spin.value(),
            kd=self.kd_spin.value(),
            speed_clamp_ratio=self.speed_spin.value(),
            backend=None,  # keep GUI physics loop clean & deterministic during experiment
        )
        self._last_result = res
        self.metrics_label.setText(
            f"{res.controller_name}: RMS Joint Err {res.rms_joint_error:.4f} rad  |  "
            f"RMS Cart Err {res.rms_cartesian_error * 1000:.2f} mm"
        )
        self._plot_result(res)
        self.sync_robot_pose.emit(res.actual_positions[-1].tolist())

    def _plot_result(self, res: TrackingExperimentResult) -> None:
        self.figure.clear()
        ax1 = self.figure.add_subplot(211, facecolor="#0d131d")
        ax2 = self.figure.add_subplot(212, facecolor="#0d131d")

        ax1.plot(res.times, res.joint_errors, color="#38bdf8", linewidth=1.6, label="Joint ||e|| (rad)")
        ax1.plot(res.times, res.cartesian_errors, color="#22c55e", linewidth=1.4, label="EE ||e|| (m)")
        ax1.set_title(f"{res.controller_name} Tracking Error", color="#e5edf7", fontsize=9, fontweight="bold")
        ax1.set_ylabel("Error", color="#9aa8bd", fontsize=8)
        ax1.legend(loc="upper right", fontsize=7, facecolor="#0e141e", edgecolor="#2a364a", labelcolor="#dbe4f3")

        joint_idx = 1 if self._spec.dof > 1 else 0
        scale = 180.0 / math.pi if self._spec.joints[joint_idx].kind == "revolute" else 1000.0
        unit = "deg" if self._spec.joints[joint_idx].kind == "revolute" else "mm"
        ax2.plot(res.times, res.target_positions[:, joint_idx] * scale, "--", color="#f59e0b", linewidth=1.3, label="Reference")
        ax2.plot(res.times, res.actual_positions[:, joint_idx] * scale, color="#3b82f6", linewidth=1.7, label="Actual")
        ax2.set_title(f"Joint {joint_idx + 1} Tracking", color="#e5edf7", fontsize=9, fontweight="bold")
        ax2.set_xlabel("Time (s)", color="#9aa8bd", fontsize=8)
        ax2.set_ylabel(unit, color="#9aa8bd", fontsize=8)
        ax2.legend(loc="lower right", fontsize=7, facecolor="#0e141e", edgecolor="#2a364a", labelcolor="#dbe4f3")

        for ax in (ax1, ax2):
            ax.tick_params(colors="#8a98ad", labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#253042")
            ax.grid(True, color="#1a2230", linestyle="--", linewidth=0.6)
        self.figure.tight_layout(pad=1.0)
        self.canvas.draw()

    def _export_csv(self) -> None:
        if self._last_result is None:
            QMessageBox.information(self, "No data", "Run a controller experiment first.")
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Export tracking error CSV", "tracking_log.csv", "CSV (*.csv)")
        if not dest:
            return
        res = self._last_result
        with Path(dest).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["time_s", "joint_error_rad", "cartesian_error_m"])
            for t, je, ce in zip(res.times, res.joint_errors, res.cartesian_errors):
                writer.writerow([f"{t:.5f}", f"{je:.6f}", f"{ce:.6f}"])

    def _toggle_workspace_cloud(self, checked: bool) -> None:
        self._workspace_visible = checked
        if checked:
            pts = sample_workspace(self._spec, sample_count=2000, seed=7)
            self.workspace_toggled.emit(pts)
        else:
            self.workspace_toggled.emit(None)
