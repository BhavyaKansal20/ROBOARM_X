from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from roboarm_x.config.robot_specs import RobotSpec


@dataclass
class ActionStep:
    """Single keyframe pose or dwell wait in the motion sequencer."""

    kind: str  # "pose" or "wait"
    label: str
    targets: tuple[float, ...]
    gripper_open: bool
    duration_ms: int = 1000


def friendly_joint_label(spec: RobotSpec, index: int) -> str:
    if spec.name == "Industrial 6-DOF" and index < 6:
        return ("TORSO", "SHOULDER", "ELBOW", "WRIST ROT.", "WRIST BEND.", "FLANGE")[index]
    return spec.joints[index].name.replace("_", " ").upper()


class ActionCardWidget(QFrame):
    selected = Signal(int)
    deleted = Signal(int)
    duration_changed = Signal(int, int)

    def __init__(self, index: int, step: ActionStep, spec: RobotSpec, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("ActionCard")
        self.index = index
        self.setProperty("selected", "false")
        self.setProperty("active", "false")
        self.setCursor(Qt.PointingHandCursor)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        top = QHBoxLayout()
        title = QLabel(step.label.upper())
        title.setStyleSheet("color: #8f9db2; font-size: 11px; font-weight: 700; letter-spacing: 0.8px; background: transparent;")
        top.addWidget(title)
        top.addStretch(1)
        remove_btn = QPushButton("×")
        remove_btn.setObjectName("FlatLink")
        remove_btn.setFixedSize(22, 20)
        remove_btn.setToolTip("Delete action")
        remove_btn.clicked.connect(lambda: self.deleted.emit(self.index))
        top.addWidget(remove_btn)
        root.addLayout(top)

        body = QHBoxLayout()
        body.setSpacing(10)

        if step.kind == "wait":
            wait_lbl = QLabel("HOLD POSITION / DWELL")
            wait_lbl.setStyleSheet("color: #f5b942; font-weight: 700; font-size: 11px; background: transparent;")
            body.addWidget(wait_lbl, 1)
        else:
            grid = QGridLayout()
            grid.setHorizontalSpacing(10)
            grid.setVerticalSpacing(3)
            shown = min(len(step.targets), spec.dof)
            cols = 2 if shown > 3 else 1
            rows_per_col = math.ceil(shown / cols)
            for j in range(shown):
                col = j // rows_per_col
                row = j % rows_per_col
                joint = spec.joints[j]
                val_str = (
                    f"{round(math.degrees(step.targets[j]))}°"
                    if joint.kind == "revolute"
                    else f"{step.targets[j] * 1000:.0f}mm"
                )
                lbl_name = QLabel(friendly_joint_label(spec, j))
                lbl_name.setStyleSheet("color: #9aa7bc; font-size: 10px; font-weight: 600; background: transparent;")
                lbl_val = QLabel(val_str)
                lbl_val.setStyleSheet(
                    "color: #f1f5fb; background: #0b0e14; border: 1px solid #263142; "
                    "border-radius: 3px; padding: 1px 5px; font-family: 'Times New Roman'; font-size: 11px;"
                )
                lbl_val.setAlignment(Qt.AlignCenter)
                lbl_val.setMinimumWidth(44)
                grid.addWidget(lbl_name, row, col * 2)
                grid.addWidget(lbl_val, row, col * 2 + 1)

            if spec.has_dual_jaw_gripper:
                grip_lbl = QLabel("GRIP")
                grip_lbl.setStyleSheet("color: #9aa7bc; font-size: 10px; font-weight: 600; background: transparent;")
                grip_val = QLabel("OPEN" if step.gripper_open else "CLOSED")
                grip_val.setStyleSheet(
                    f"color: {'#4cc2ff' if step.gripper_open else '#cbd5e1'}; background: #0b0e14; "
                    "border: 1px solid #263142; border-radius: 3px; padding: 1px 5px; "
                    "font-family: 'Times New Roman'; font-size: 11px;"
                )
                grip_val.setAlignment(Qt.AlignCenter)
                grid.addWidget(grip_lbl, rows_per_col, 0)
                grid.addWidget(grip_val, rows_per_col, 1)

            body.addLayout(grid, 1)

        dur_box = QVBoxLayout()
        dur_box.setSpacing(2)
        dur_title = QLabel("TRANSITION\nDURATION")
        dur_title.setAlignment(Qt.AlignCenter)
        dur_title.setStyleSheet("color: #8f9db2; font-size: 9px; font-weight: 700; background: transparent;")
        dur_spin = QSpinBox()
        dur_spin.setRange(50, 15000)
        dur_spin.setSingleStep(100)
        dur_spin.setValue(step.duration_ms)
        dur_spin.setAlignment(Qt.AlignCenter)
        dur_spin.setFixedWidth(72)
        dur_spin.valueChanged.connect(lambda val: self.duration_changed.emit(self.index, int(val)))
        ms_lbl = QLabel("in ms.")
        ms_lbl.setAlignment(Qt.AlignCenter)
        ms_lbl.setStyleSheet("color: #708096; font-size: 9px; background: transparent;")
        dur_box.addWidget(dur_title)
        dur_box.addWidget(dur_spin)
        dur_box.addWidget(ms_lbl)
        body.addLayout(dur_box)
        root.addLayout(body)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", "true" if selected else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def set_active(self, active: bool) -> None:
        self.setProperty("active", "true" if active else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.selected.emit(self.index)
        super().mousePressEvent(event)


class MotionSequencerPanel(QFrame):
    """ACTIONS keyframe timeline & smooth quintic playback panel (inspired by robotic arm.jpeg)."""

    action_selected = Signal(int)
    record_toggled = Signal(bool)
    add_action_requested = Signal()
    execute_requested = Signal()
    stop_requested = Signal()

    def __init__(self, spec: RobotSpec, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Panel")
        self._spec = spec
        self._steps: list[ActionStep] = []
        self._cards: list[ActionCardWidget] = []
        self._selected_index: int | None = None
        self._executing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(6)
        title = QLabel("ACTIONS")
        title.setObjectName("Section")
        title.setStyleSheet("font-size: 16px; font-weight: 800; letter-spacing: 1.5px; color: #f4f7fc; background: transparent;")
        header.addWidget(title)
        header.addStretch(1)

        self.rec_btn = QPushButton("REC.")
        self.rec_btn.setObjectName("RecBtn")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setToolTip("Toggle motion recording mode")
        self.rec_btn.toggled.connect(self.record_toggled.emit)
        header.addWidget(self.rec_btn)

        self.wait_btn = QPushButton("+ WAIT")
        self.wait_btn.clicked.connect(self.add_wait_step)
        header.addWidget(self.wait_btn)

        self.add_btn = QPushButton("+ ACTION")
        self.add_btn.clicked.connect(self.add_action_requested.emit)
        header.addWidget(self.add_btn)
        layout.addLayout(header)

        io_row = QHBoxLayout()
        io_row.setSpacing(6)
        save_btn = QPushButton("Save Seq…")
        save_btn.clicked.connect(self._save_sequence)
        load_btn = QPushButton("Load Seq…")
        load_btn.clicked.connect(self._load_sequence)
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self.clear_all)
        self.loop_check = QCheckBox("Loop")
        self.loop_check.setStyleSheet("background: transparent;")
        io_row.addWidget(save_btn)
        io_row.addWidget(load_btn)
        io_row.addWidget(clear_btn)
        io_row.addStretch(1)
        io_row.addWidget(self.loop_check)
        layout.addLayout(io_row)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.list_container = QWidget()
        self.list_container.setStyleSheet("background: transparent;")
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(0, 0, 4, 0)
        self.list_layout.setSpacing(8)
        self.list_layout.addStretch(1)
        self.scroll.setWidget(self.list_container)
        layout.addWidget(self.scroll, 1)

        self.execute_btn = QPushButton("EXECUTE")
        self.execute_btn.setObjectName("ExecuteBtn")
        self.execute_btn.setProperty("running", "false")
        self.execute_btn.clicked.connect(self._on_execute_clicked)
        layout.addWidget(self.execute_btn)

    @property
    def steps(self) -> list[ActionStep]:
        return self._steps

    @property
    def selected_index(self) -> int | None:
        return self._selected_index

    def set_spec(self, spec: RobotSpec, initial_pose: tuple[float, ...] | list[float]) -> None:
        self._spec = spec
        self._steps = [
            ActionStep(
                kind="pose",
                label="ORIGIN",
                targets=tuple(float(v) for v in initial_pose),
                gripper_open=False,
                duration_ms=1000,
            )
        ]
        self._selected_index = 0
        self._rebuild_cards()

    def add_pose_step(
        self,
        targets: tuple[float, ...] | list[float],
        gripper_open: bool,
        duration_ms: int = 1000,
        label: str | None = None,
    ) -> int:
        idx = len(self._steps)
        step_label = label or ("ORIGIN" if idx == 0 else f"ACTION {idx}")
        self._steps.append(
            ActionStep(
                kind="pose",
                label=step_label,
                targets=tuple(float(v) for v in targets),
                gripper_open=bool(gripper_open),
                duration_ms=int(duration_ms),
            )
        )
        self._selected_index = idx
        self._rebuild_cards()
        return idx

    def add_wait_step(self, duration_ms: int = 600) -> int:
        last_targets = self._steps[-1].targets if self._steps else (0.0,) * self._spec.dof
        last_grip = self._steps[-1].gripper_open if self._steps else False
        idx = len(self._steps)
        self._steps.append(
            ActionStep(
                kind="wait",
                label=f"WAIT {idx}",
                targets=last_targets,
                gripper_open=last_grip,
                duration_ms=int(duration_ms),
            )
        )
        self._selected_index = idx
        self._rebuild_cards()
        return idx

    def update_selected_pose(self, targets: tuple[float, ...] | list[float], gripper_open: bool) -> bool:
        if self._selected_index is None or not (0 <= self._selected_index < len(self._steps)):
            return False
        step = self._steps[self._selected_index]
        if step.kind == "wait":
            return False
        step.targets = tuple(float(v) for v in targets)
        step.gripper_open = bool(gripper_open)
        self._rebuild_cards()
        return True

    def clear_all(self) -> None:
        if not self._steps:
            return
        first = self._steps[0]
        self._steps = [first]
        self._selected_index = 0
        self._rebuild_cards()

    def set_executing(self, running: bool, active_index: int | None = None) -> None:
        self._executing = running
        self.execute_btn.setText("STOP SEQUENCE" if running else "EXECUTE")
        self.execute_btn.setProperty("running", "true" if running else "false")
        self.execute_btn.style().unpolish(self.execute_btn)
        self.execute_btn.style().polish(self.execute_btn)
        for idx, card in enumerate(self._cards):
            card.set_active(running and active_index == idx)

    def _on_execute_clicked(self) -> None:
        if self._executing:
            self.stop_requested.emit()
        else:
            self.execute_requested.emit()

    def _select_card(self, idx: int) -> None:
        self._selected_index = idx
        for i, card in enumerate(self._cards):
            card.set_selected(i == idx)
        self.action_selected.emit(idx)

    def _delete_card(self, idx: int) -> None:
        if len(self._steps) <= 1:
            return
        self._steps.pop(idx)
        if self._selected_index is not None:
            self._selected_index = min(self._selected_index, len(self._steps) - 1)
        self._rebuild_cards()

    def _duration_changed(self, idx: int, val: int) -> None:
        if 0 <= idx < len(self._steps):
            self._steps[idx].duration_ms = int(val)

    def _rebuild_cards(self) -> None:
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._cards.clear()

        for idx, step in enumerate(self._steps):
            card = ActionCardWidget(idx, step, self._spec)
            card.set_selected(idx == self._selected_index)
            card.selected.connect(self._select_card)
            card.deleted.connect(self._delete_card)
            card.duration_changed.connect(self._duration_changed)
            self._cards.append(card)
            self.list_layout.addWidget(card)
        self.list_layout.addStretch(1)

    def _save_sequence(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save motion sequence", f"{self._spec.name.lower().replace(' ', '_')}_sequence.json", "Sequence (*.json)"
        )
        if not path:
            return
        payload = {
            "robot_name": self._spec.name,
            "dof": self._spec.dof,
            "steps": [asdict(step) for step in self._steps],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_sequence(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load motion sequence", "", "Sequence (*.json)")
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if int(payload.get("dof", -1)) != self._spec.dof:
                raise ValueError(f"Sequence DOF ({payload.get('dof')}) does not match active robot ({self._spec.dof}).")
            loaded = [
                ActionStep(
                    kind=item["kind"],
                    label=item["label"],
                    targets=tuple(float(v) for v in item["targets"]),
                    gripper_open=bool(item["gripper_open"]),
                    duration_ms=int(item["duration_ms"]),
                )
                for item in payload["steps"]
            ]
            if not loaded:
                raise ValueError("Sequence file contains no steps.")
            self._steps = loaded
            self._selected_index = 0
            self._rebuild_cards()
            self.action_selected.emit(0)
        except Exception as exc:
            QMessageBox.warning(self, "Could not load sequence", str(exc))
