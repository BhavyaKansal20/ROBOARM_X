<div align="center">
  <img src="src/logo.png" alt="ROBOARM X Logo" width="155"/>
  <h1>ROBOARM X — 3D Robotics Simulation, Kinematics &amp; Control Studio</h1>
  <p><strong>Hardware-Accelerated OpenGL 4.1 &amp; PyBullet Desktop Engineering Platform</strong></p>

  [![Live Web Studio](https://img.shields.io/badge/Hugging%20Face-Live%203D%20Demo-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/spaces/BhavyaKansal20/ROBOARM_X)
  [![GitHub](https://img.shields.io/badge/GitHub-ROBOARM__X-181717?style=for-the-badge&logo=github)](https://github.com/BhavyaKansal20/ROBOARM_X)
  [![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
  [![Physics](https://img.shields.io/badge/Physics-PyBullet%203.2-orange?style=for-the-badge)](https://pybullet.org)
  [![Renderer](https://img.shields.io/badge/3D%20GPU-WebGL%202%20%2F%20OpenGL%204.1-blue?style=for-the-badge)](src/roboarm_x/web/static/studio.js)
  [![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
</div>

---

**ROBOARM X** is a real-time 3D robotic-arm simulation, motion-planning, and closed-loop control studio designed around a single shared object-oriented model (`RobotModel`) and hardware-agnostic backend interface (`RobotBackend`). Conceived and engineered by **Bhavya Kansal** (Technical Lead) alongside the **ROBOARM X Project Team**, the platform combines **Apple Metal-backed OpenGL 4.1 CAD rendering** (plus a **60 FPS Three.js WebGL 2 Browser Studio** hosted live on Hugging Face Spaces), **PyBullet rigid-body physics**, **analytical & numerical IK**, **RRT/RRT\* collision-free planning**, **live error telemetry**, and a **safety-gated local AI copilot**.

---

## Live Resources & Documentation

* 🌐 **Live 3D Web Studio (Hugging Face Spaces):** [https://huggingface.co/spaces/BhavyaKansal20/ROBOARM_X](https://huggingface.co/spaces/BhavyaKansal20/ROBOARM_X) ([Direct Fullscreen App](https://bhavyakansal20-roboarm-x.static.hf.space))
* 💻 **GitHub Repository:** [https://github.com/BhavyaKansal20/ROBOARM_X](https://github.com/BhavyaKansal20/ROBOARM_X)
* 📄 **Complete Case Study & PPT Guide (PDF):** [Project_CaseStudy.pdf](Project_CaseStudy.pdf)
* 🏛 **Architecture & OOP Viva Map:** [docs/architecture.md](docs/architecture.md) · [docs/oop_viva.md](docs/oop_viva.md) · [docs/mathematics.md](docs/mathematics.md)
* 👨‍💻 **Technical Lead:** **Bhavya Kansal** — AI Engineer, Robotics & Systems Lead ([Portfolio](https://bhavyakansal.dev) · [GitHub](https://github.com/BhavyaKansal20))

---

## Visual Studio Showcase

<div align="center">
  <img src="docs/images/studio_home.png" alt="ROBOARM X 3D Studio Home" width="92%"/>
  <br/>
  <sub><b>3D Studio Home</b> — Procedural cobalt-blue &amp; pearl-white 6-DOF manipulator with 14-tooth meshing geared gripper, anti-aliased perspective grid, live Preview sliders, and Actions motion sequencer.</sub>
</div>

<br/>

| IK &amp; Circular Path Planner | Control Lab &amp; Matplotlib Error Plot |
|---|---|
| <img src="docs/images/studio_ik_path.png" alt="IK and Path Lab"/> | <img src="docs/images/studio_control.png" alt="Control Lab"/> |

---

## Flagship Architecture & Capabilities

| Pillar | Capability | Technical Engine |
|---|---|---|
| **GPU 3D Viewport** | Zero-lag 53–60 FPS studio rendering (0.64 ms/tick vs 155 ms CPU TinyRenderer) | **OpenGL 4.1 Core Profile** (4× MSAA, Blinn-Phong + Fresnel shader, `fwidth()` grid) |
| **Procedural CAD Arm** | Articulated bolted base, servo hubs, tapered links &amp; 14-tooth geared claw | `mesh_factory.py` synced live with URDF &amp; PyBullet gripper state |
| **Physics &amp; Dynamics** | 240 Hz DIRECT rigid-body simulation, mass matrix, gravity &amp; Coriolis | **PyBullet** (`PyBulletBackend`, `PyBulletDynamicsAnalyzer`, `PyBulletCollisionChecker`) |
| **Kinematics &amp; IK** | 4×4 SE(3) FK, 6×DOF Jacobian, analytical 2R IK, DLS &amp; full 6D pose IK | `kinematics.py`, `transforms.py`, `robot_analysis.py` (SVD singularity &amp; null-space) |
| **Trajectory &amp; RRT\*** | C² quintic blends, Cartesian straight-line &amp; circle paths, RRT / RRT\* | `QuinticJointPlanner`, `cartesian.py`, `RRTPlanner`, `RRTStarPlanner` |
| **Closed-Loop Control** | Switchable P, PI, PD, PID &amp; Computed Torque with speed/angle clamping | `controllers/`, `simulator.py`, live **Matplotlib** tracking error plots + CSV export |
| **Actions Sequencer** | `REC.` motion recording, `+ WAIT`, `+ ACTION`, ms durations &amp; quintic playback | `MotionSequencerPanel` with JSON sequence save/load &amp; loop execution |
| **Robot Topologies** | 6-DOF Industrial, 7-DOF Redundant, 2-Link Planar, SCARA 4-DOF, Custom 1–12 DOF | `robot_specs.py`, `RobotBuilder`, `RobotDesignerDialog`, `RobotSpecStore` JSON |
| **Local AI Safety Gate** | Natural-language commands parsed locally with deterministic bounds gate | **Ollama** (`qwen2.5:3b` @ `127.0.0.1:11434`) + `CommandValidator` + E-STOP lock |

---

## Programmatic Python API

ROBOARM X services share one validated `RobotSpec` / `RobotModel` contract and can be scripted directly in Python:

### 1. Forward &amp; Inverse Kinematics (`kinematics.py`)
```python
from roboarm_x.config.robot_specs import industrial_6dof
from roboarm_x.mathematics.kinematics import forward_kinematics, numerical_inverse_kinematics

spec = industrial_6dof()
pose = forward_kinematics(spec, [0.2, -1.1, 1.0, 0.0, 0.4, 0.0])
ik = numerical_inverse_kinematics(spec, pose[:3, 3])
print("Success:", ik.success, "Error (m):", ik.position_error)
```

### 2. Cartesian Circular Path Generation (`planning/cartesian.py`)
```python
from roboarm_x.config.robot_specs import two_link_arm
from roboarm_x.planning.cartesian import cartesian_circle_path, solve_cartesian_path

spec = two_link_arm()
waypoints = cartesian_circle_path(center_xyz=(0.35, 0.0, 0.22), radius=0.08, plane="XY", sample_count=60)
result = solve_cartesian_path(spec, waypoints)
print("All reachable:", result.all_reachable, "Max error (mm):", result.max_position_error * 1000)
```

### 3. Closed-Loop PID / Computed-Torque Tracking (`controllers/simulator.py`)
```python
import numpy as np
from roboarm_x.config.robot_specs import two_link_arm
from roboarm_x.controllers.simulator import run_closed_loop_tracking

spec = two_link_arm()
target_traj = np.repeat([[0.45, -0.50]], 120, axis=0)
log = run_closed_loop_tracking(spec, controller_kind="PID", target_trajectory=target_traj, kp=5.0, ki=0.5, kd=0.35)
print("RMS Joint Error (rad):", log.rms_joint_error)
```

### 4. Collision-Checked RRT\* Planning (`planning/rrt_star.py`)
```python
from roboarm_x.config.robot_specs import industrial_6dof
from roboarm_x.hardware.pybullet_backend import PyBulletBackend
from roboarm_x.physics.collision import PyBulletCollisionChecker
from roboarm_x.planning.rrt_star import RRTStarPlanner
from roboarm_x.robotics.robot_model import RobotModel

robot = RobotModel(industrial_6dof())
backend = PyBulletBackend(robot)
backend.connect()
planner = RRTStarPlanner(bounds=[(j.lower, j.upper) for j in robot.spec.joints], collision_free=PyBulletCollisionChecker(backend))
path = planner.plan([0.0] * 6, [0.4, -0.9, 0.8, 0.0, 0.3, 0.0])
backend.disconnect()
```

---

## Technology Stack

* **GUI &amp; Graphics:** PySide6 6.12+, OpenGL 4.1 Core Profile (Metal-backed on Apple Silicon), Matplotlib 3.11+
* **Physics &amp; Kinematics:** PyBullet 3.2.8+ (DIRECT-mode rigid-body simulation &amp; URDF dynamics), NumPy 2.x, SciPy 1.13+
* **Local AI:** Ollama HTTP API (`127.0.0.1:11434`, default `qwen2.5:3b`) with deterministic JSON schema &amp; range validator
* **Quality &amp; Testing:** `pytest` (55 automated unit &amp; integration tests), `ruff`, `scripts/diagnose.py`

---

## Local Setup (macOS Apple Silicon)

### 1. Prerequisites &amp; Conda Environment
```bash
xcode-select --install
conda create -n roboarm-x python=3.12 -y
conda activate roboarm-x
python -m pip install --upgrade pip setuptools wheel
```

### 2. Clone &amp; Install ROBOARM X
```bash
git clone https://github.com/BhavyaKansal20/ROBOARM_X.git
cd ROBOARM_X
python -m pip install -e ".[dev,web]"
```

### 3. Verify Environment &amp; Launch Studio
```bash
python scripts/diagnose.py
pytest -q
roboarm-x        # Native OpenGL 4.1 Desktop Studio
roboarm-x-web    # Local 60 FPS FastAPI + PyBullet Web Studio
```

### 4. Optional Local AI Copilot (Ollama)
```bash
ollama pull qwen2.5:3b
export ROBOARM_OLLAMA_MODEL="qwen2.5:3b"
```
All simulation, kinematics, trajectory, controller, and sequencer workflows work 100% offline without Ollama running.

---

## Developer Team

Built for **Object-Oriented Programming Using Python** under the supervision of **Miss Vibhuti Sharma**:

| Member | Roll Number | Role |
|---|---|---|
| **Bhavya Kansal** | 1025250279 | Technical Lead — OOP architecture, robotics math/IK/dynamics, OpenGL 4.1 3D engine, GUI, AI safety gate &amp; testing |
| **Tanish Jindal** | 1025250165 | GUI &amp; Testing Support — UI widget layout checks and interactive validation |
| **Saksham Singla** | 1025250219 | Testing &amp; Records Support — Joint limit/reachability verification and screenshot logs |
| **Gadiraju Vishnu Raju** | 1025250276 | Documentation &amp; Demo Support — Setup instructions, demo checklist, and observation reports |

---

## Safety &amp; Scope

The **E-STOP** button in ROBOARM X is a **simulator software hold**, not a certified hardware safety relay. Real physical manipulators require independent emergency-stop circuits, validated motor drivers, limit switches, and hardware interlocks before any actuator power is connected.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for full details.

* **Permitted:** Free academic, research, personal, and commercial use with attribution and copyright notice preserved.
* **Community Standards:** See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [SECURITY.md](SECURITY.md).

Copyright © 2026 **Bhavya Kansal &amp; ROBOARM X Project Team**.
