from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


def resolve_logo_path() -> Path | None:
    """Locate the transparent ROBOARM X logo cleanly whether installed or editable."""
    here = Path(__file__).resolve()
    candidates = (
        here.parents[1] / "assets" / "logo.png",
        here.parents[2] / "logo.png",
        here.parents[3] / "src" / "logo.png",
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _card(title: str, body_html: str) -> QFrame:
    box = QFrame()
    box.setObjectName("InfoCard")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(6)
    heading = QLabel(title)
    heading.setStyleSheet(
        "color: #60aeff; font-size: 15px; font-weight: 700; background: transparent;"
    )
    body = QLabel(body_html)
    body.setWordWrap(True)
    body.setTextFormat(Qt.RichText)
    body.setOpenExternalLinks(True)
    body.setStyleSheet(
        "color: #d6e0ef; font-size: 13px; line-height: 1.45; background: transparent;"
    )
    layout.addWidget(heading)
    layout.addWidget(body)
    return box


class AboutProjectPage(QScrollArea):
    """Comprehensive overview of ROBOARM X architecture, math, physics, and OOP pillars."""

    open_studio_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(24, 18, 24, 24)
        layout.setSpacing(14)

        # Hero Banner
        hero = QFrame()
        hero.setObjectName("InfoCard")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(20, 16, 20, 16)
        hero_layout.setSpacing(18)

        logo_path = resolve_logo_path()
        if logo_path is not None:
            logo_lbl = QLabel()
            pix = QPixmap(str(logo_path)).scaled(
                104, 68, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            logo_lbl.setPixmap(pix)
            logo_lbl.setStyleSheet("background: transparent;")
            hero_layout.addWidget(logo_lbl)

        hero_text = QVBoxLayout()
        hero_text.setSpacing(4)
        title = QLabel("ROBOARM X — Robotic Arm Control and Simulation System")
        title.setStyleSheet("color: #f4f7fc; font-size: 20px; font-weight: 700; background: transparent;")
        subtitle = QLabel(
            "An intelligent 3D robotic-arm simulation, kinematics, motion-planning, and control platform "
            "built in Python using OOP principles, PyBullet rigid-body physics, and OpenGL 4.1."
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #9cb0c9; font-size: 13px; background: transparent;")
        hero_text.addWidget(title)
        hero_text.addWidget(subtitle)
        hero_layout.addLayout(hero_text, 1)

        launch_btn = QPushButton("Open 3D Studio")
        launch_btn.setObjectName("Primary")
        launch_btn.clicked.connect(self.open_studio_requested.emit)
        hero_layout.addWidget(launch_btn)
        layout.addWidget(hero)

        grid = QGridLayout()
        grid.setSpacing(12)

        grid.addWidget(
            _card(
                "1. Need of the Project",
                "<p>Physical multi-axis robotic manipulators are expensive to procure and hazardous to test "
                "while kinematics, trajectory profiles, or control gains are still under development.</p>"
                "<p><b>ROBOARM X</b> provides a safe, deterministic, real-time 3D engineering sandbox where "
                "students and researchers can verify joint limits, workspace reachability, collision avoidance, "
                "PID/Computed-Torque dynamics, and natural-language command validation before deploying to hardware.</p>",
            ),
            0,
            0,
        )

        grid.addWidget(
            _card(
                "2. Functional Capabilities",
                "<ul>"
                "<li><b>Multi-Topology 3D Manipulators:</b> Industrial 6-DOF, Redundant 7-DOF, Planar 2-Link, "
                "SCARA 4-DOF, Custom 1–12 DOF, and an interactive JSON-backed Robot Designer.</li>"
                "<li><b>Kinematics &amp; Jacobians:</b> Live 4×4 homogeneous transforms, standard DH chains, "
                "geometric Jacobians, analytical 2R IK, damped-least-squares position IK, and full 6D pose IK.</li>"
                "<li><b>Trajectory &amp; Sampling Planners:</b> Straight-line &amp; circular Cartesian paths, "
                "quintic C² joint trajectories, plus PyBullet collision-checked RRT &amp; RRT*.</li>"
                "<li><b>Controllers &amp; Plotting:</b> Switchable P, PI, PD, PID, and Computed-Torque controllers "
                "with joint speed/angle clamping, CSV logging, and live Matplotlib tracking-error charts.</li>"
                "</ul>",
            ),
            0,
            1,
        )

        grid.addWidget(
            _card(
                "3. Object-Oriented Programming Architecture",
                "<ul>"
                "<li><b>Classes &amp; Composition:</b> <i>RobotModel</i> owns validated <i>RobotLink</i> and "
                "polymorphic <i>Joint</i> components alongside immutable <i>RobotSpec</i>/<i>JointSpec</i> dataclasses.</li>"
                "<li><b>Encapsulation:</b> Private joint states and target vectors enforce finite numeric checks "
                "and joint limits atomically before sending any command to hardware or physics.</li>"
                "<li><b>Abstraction &amp; Inheritance:</b> <i>RobotComponent → RobotLink</i>; "
                "<i>Joint → RevoluteJoint / PrismaticJoint</i>; <i>RobotBackend → SimulationBackend → PyBulletBackend</i>; "
                "<i>Controller → PIDController → P/PI/PD</i> &amp; <i>ComputedTorqueController</i>; "
                "<i>MotionPlanner → QuinticJointPlanner / RRTPlanner → RRTStarPlanner</i>.</li>"
                "<li><b>Polymorphism:</b> The GUI and experiment runners operate identically across "
                "<i>PyBulletBackend</i>, <i>MockRobotBackend</i>, interchangeable controllers, and planners.</li>"
                "</ul>",
            ),
            1,
            0,
        )

        grid.addWidget(
            _card(
                "4. GPU 3D Engine, Motion Sequencer & Local AI Safety",
                "<ul>"
                "<li><b>Apple Metal OpenGL 4.1 Renderer:</b> Hardware-accelerated 3D CAD meshes with 4× MSAA, "
                "anodized blue/white link housings, 14-tooth meshing dual-jaw gripper, and anti-aliased perspective grid.</li>"
                "<li><b>Actions Keyframe Sequencer:</b> Record poses (<i>REC.</i>), insert timed waits, tune transition "
                "durations in milliseconds, save/load sequences, and play smooth quintic trajectories.</li>"
                "<li><b>Local AI Copilot:</b> Connects strictly to local Ollama (<i>qwen2.5:3b</i>); outputs are "
                "filtered through a deterministic <i>CommandValidator</i> before touching robot targets.</li>"
                "<li><b>Safety Scope:</b> The E-STOP button implements a simulator software hold; physical actuators "
                "always require certified hardware interlocks.</li>"
                "</ul>",
            ),
            1,
            1,
        )

        layout.addLayout(grid)
        layout.addStretch(1)
        self.setWidget(container)


class DeveloperTeamPage(QScrollArea):
    """Developer team directory, roles from the OOP project writeup, and maintainer links."""

    open_studio_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(24, 18, 24, 24)
        layout.setSpacing(14)

        # Header
        hdr = QFrame()
        hdr.setObjectName("InfoCard")
        hdr_layout = QHBoxLayout(hdr)
        hdr_layout.setContentsMargins(20, 14, 20, 14)
        hdr_layout.setSpacing(16)

        logo_path = resolve_logo_path()
        if logo_path is not None:
            logo_lbl = QLabel()
            logo_lbl.setPixmap(
                QPixmap(str(logo_path)).scaled(88, 58, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
            logo_lbl.setStyleSheet("background: transparent;")
            hdr_layout.addWidget(logo_lbl)

        title_col = QVBoxLayout()
        t = QLabel("Developer Team — ROBOARM X Project Team")
        t.setStyleSheet("color: #f4f7fc; font-size: 20px; font-weight: 700; background: transparent;")
        s = QLabel(
            "Object-Oriented Programming Using Python  •  Lab Instructor: Ms. Vubhuti Sharma  •  "
            "GitHub: github.com/BhavyaKansal20/ROBOARM_X"
        )
        s.setStyleSheet("color: #9cb0c9; font-size: 13px; background: transparent;")
        title_col.addWidget(t)
        title_col.addWidget(s)
        hdr_layout.addLayout(title_col, 1)

        back_btn = QPushButton("Open 3D Studio")
        back_btn.setObjectName("Primary")
        back_btn.clicked.connect(self.open_studio_requested.emit)
        hdr_layout.addWidget(back_btn)
        layout.addWidget(hdr)

        members = [
            (
                "Bhavya Kansal",
                "Roll No: 1025250279  •  Technical Lead & Creator (Founder, MultiModex AI)",
                True,
                "<p><b>Assigned Role:</b> Core Python OOP architecture, all robotics modeling and kinematics "
                "(FK, analytical 2R &amp; numerical DLS/6D IK, geometric Jacobian, singularity &amp; workspace analysis), "
                "PyBullet physics &amp; dynamics integration, PID/Computed-Torque controllers, RRT/RRT* trajectory planning, "
                "OpenGL 4.1 3D CAD rendering engine, local AI safety gate, system testing, and hardware-interface planning.</p>"
                "<p><b>Links:</b> "
                "<a style='color:#60aeff;' href='https://bhavyakansal.dev'>Portfolio (bhavyakansal.dev)</a> &nbsp;·&nbsp; "
                "<a style='color:#60aeff;' href='https://github.com/BhavyaKansal20'>GitHub (@BhavyaKansal20)</a></p>",
            ),
            (
                "Tanish Jindal",
                "Roll No: 1025250165  •  GUI & Testing Support",
                False,
                "<p><b>Assigned Role:</b> Desktop GUI widget organization and layout alignment across control panels, "
                "sliders, and action cards; executing guided interactive test steps across robot configurations; "
                "and reporting input validation or display rendering issues.</p>",
            ),
            (
                "Saksham Singla",
                "Roll No: 1025250219  •  Testing & Records Support",
                False,
                "<p><b>Assigned Role:</b> Executing verification checklists for joint limits, workspace reachability, "
                "and unreachable-target handling; capturing runtime verification screenshots across 3D simulation views; "
                "and organizing observed telemetry and controller outputs.</p>",
            ),
            (
                "Gadiraju Vishnu Raju",
                "Roll No: 1025250276  •  Documentation & Demo Support",
                False,
                "<p><b>Assigned Role:</b> Preparing environment setup and usage instructions, running the end-to-end "
                "live demonstration checklist, recording experiment observations, and formatting final technical "
                "documentation and presentation deliverables.</p>",
            ),
        ]

        grid = QGridLayout()
        grid.setSpacing(12)
        for idx, (name, role_line, is_lead, html) in enumerate(members):
            card = QFrame()
            card.setObjectName("TeamCard")
            card.setProperty("lead", "true" if is_lead else "false")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(16, 14, 16, 14)
            cl.setSpacing(5)
            n_lbl = QLabel(name)
            n_lbl.setStyleSheet("color: #f4f7fc; font-size: 16px; font-weight: 700; background: transparent;")
            r_lbl = QLabel(role_line)
            r_lbl.setStyleSheet(
                f"color: {'#4cc2ff' if is_lead else '#9cb0c9'}; font-size: 12px; font-weight: 700; background: transparent;"
            )
            b_lbl = QLabel(html)
            b_lbl.setWordWrap(True)
            b_lbl.setTextFormat(Qt.RichText)
            b_lbl.setOpenExternalLinks(True)
            b_lbl.setStyleSheet("color: #d6e0ef; font-size: 13px; background: transparent;")
            cl.addWidget(n_lbl)
            cl.addWidget(r_lbl)
            cl.addWidget(b_lbl)
            grid.addWidget(card, idx // 2, idx % 2)
        layout.addLayout(grid)

        mentor_card = _card(
            "Academic Supervision & Licensing",
            "<p><b>Lab Instructor:</b> Ms. Vubhuti Sharma — Object-Oriented Programming Using Python Lab.</p>"
            "<p><b>Repository &amp; Documentation:</b> Maintained by Bhavya Kansal under the project repository "
            "<a style='color:#60aeff;' href='https://github.com/BhavyaKansal20/ROBOARM_X'>BhavyaKansal20/ROBOARM_X</a>, "
            "with complete case study notes exported in <i>Project_CaseStudy.pdf</i>.</p>",
        )
        layout.addWidget(mentor_card)
        layout.addStretch(1)
        self.setWidget(container)
