from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict
import math
from pathlib import Path
import re
import threading
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field

from roboarm_x.ai.command_validator import CommandValidationError, CommandValidator
from roboarm_x.ai.ollama_client import OllamaClient, OllamaError
from roboarm_x.config.robot_specs import (
    JointSpec,
    RobotSpec,
    custom_n_dof,
    industrial_6dof,
    redundant_7dof,
    scara_4dof,
    two_link_arm,
)
from roboarm_x.controllers.simulator import run_closed_loop_tracking
from roboarm_x.hardware.mock_backend import MockRobotBackend
from roboarm_x.hardware.pybullet_backend import PyBulletBackend
from roboarm_x.mathematics.kinematics import (
    forward_kinematics,
    geometric_jacobian,
    inverse_kinematics_2link,
    numerical_inverse_kinematics,
    numerical_inverse_kinematics_pose,
)
from roboarm_x.mathematics.robot_analysis import analyse_singularity, sample_workspace
from roboarm_x.mathematics.transforms import homogeneous_transform, rotation_matrix
from roboarm_x.physics.collision import PyBulletCollisionChecker
from roboarm_x.planning.cartesian import (
    cartesian_circle_path,
    cartesian_line_path,
    solve_cartesian_path,
)
from roboarm_x.planning.joint_space import QuinticJointPlanner
from roboarm_x.planning.rrt import RRTPlanner
from roboarm_x.planning.rrt_star import RRTStarPlanner
from roboarm_x.robotics.robot_model import RobotModel

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"


def _resolve_logo() -> Path | None:
    candidates = (
        WEB_DIR.parent / "assets" / "logo.png",
        WEB_DIR.parents[2] / "src" / "logo.png",
        WEB_DIR.parent / "gui" / "logo.png",
    )
    for p in candidates:
        if p.is_file():
            return p
    return None


PRESET_BUILDERS = {
    "Industrial 6-DOF": industrial_6dof,
    "Redundant 7-DOF": redundant_7dof,
    "Planar 2-Link": two_link_arm,
    "SCARA 4-DOF": scara_4dof,
}


def default_studio_pose(spec: RobotSpec) -> list[float]:
    if spec.name == "Industrial 6-DOF":
        raw = [math.radians(-22.0), math.radians(-116.0), math.radians(118.0), 0.0, math.radians(42.0), 0.0]
    elif spec.name == "Redundant 7-DOF":
        raw = [math.radians(-20.0), math.radians(-110.0), math.radians(112.0), 0.0, math.radians(40.0), 0.0, 0.0]
    elif spec.name == "Planar 2-Link Arm":
        raw = [math.radians(25.0), math.radians(-48.0)]
    elif spec.name == "SCARA 4-DOF":
        raw = [math.radians(25.0), math.radians(-45.0), 0.06, 0.0]
    else:
        raw = [
            0.5 * (j.lower + j.upper)
            if j.kind == "prismatic"
            else (0.35 if i == 0 else -0.85 if i == 1 else 0.65 if i == 2 else 0.0)
            for i, j in enumerate(spec.joints)
        ]
    return [float(max(j.lower, min(j.upper, v))) for j, v in zip(spec.joints, raw)]


def serialize_spec(spec: RobotSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "description": spec.description,
        "dof": spec.dof,
        "has_dual_jaw_gripper": spec.has_dual_jaw_gripper,
        "joints": [asdict(j) for j in spec.joints],
        "default_pose": default_studio_pose(spec),
    }


def _compute_fk_details(spec: RobotSpec, q: list[float]) -> dict[str, Any]:
    transform = homogeneous_transform(translation=(0.0, 0.0, 0.22))
    link_matrices: list[list[list[float]]] = []
    for joint, value in zip(spec.joints, q):
        if joint.kind == "revolute":
            transform = transform @ homogeneous_transform(rotation_matrix(joint.axis, float(value)))
        else:
            transform = transform @ homogeneous_transform(translation=np.asarray(joint.axis, dtype=float) * float(value))
        link_matrices.append([[float(x) for x in row] for row in transform])
        transform = transform @ homogeneous_transform(translation=(joint.link_length, 0.0, 0.0))

    jac = geometric_jacobian(spec, q)
    sing = analyse_singularity(jac[:3, :])
    return {
        "ee_matrix": [[float(x) for x in row] for row in transform],
        "ee_xyz": [float(transform[0, 3]), float(transform[1, 3]), float(transform[2, 3])],
        "link_matrices": link_matrices,
        "singularity": {
            "rank": sing.rank,
            "condition_number": None if math.isinf(sing.condition_number) else float(sing.condition_number),
            "is_singular": sing.is_singular,
            "min_singular_value": float(min(sing.singular_values)) if sing.singular_values else 0.0,
        },
    }


class _SimulationSession:
    def __init__(self, spec: RobotSpec) -> None:
        self.lock = threading.Lock()
        self.robot = RobotModel(spec)
        self.backend_kind = "pybullet"
        try:
            self.backend = PyBulletBackend(self.robot)
            self.backend.connect()
        except Exception:
            self.backend_kind = "mock"
            self.backend = MockRobotBackend(self.robot)
            self.backend.connect()

        pose = default_studio_pose(spec)
        self.set_direct_pose(pose, opened=spec.has_dual_jaw_gripper)

    def set_direct_pose(self, pose: list[float], opened: bool) -> None:
        if hasattr(self.backend, "set_joint_positions_direct"):
            self.backend.set_joint_positions_direct(pose)
        else:
            self.backend.set_joint_targets(pose)
            self.backend.step(20)
        self.backend.set_gripper(opened)

    def reset_spec(self, spec: RobotSpec) -> None:
        self.backend.disconnect()
        self.robot = RobotModel(spec)
        self.backend_kind = "pybullet"
        try:
            self.backend = PyBulletBackend(self.robot)
            self.backend.connect()
        except Exception:
            self.backend_kind = "mock"
            self.backend = MockRobotBackend(self.robot)
            self.backend.connect()
        self.set_direct_pose(default_studio_pose(spec), opened=spec.has_dual_jaw_gripper)

    def close(self) -> None:
        try:
            self.backend.disconnect()
        except Exception:
            pass


class _SessionManager:
    def __init__(self, max_sessions: int = 20) -> None:
        self._lock = threading.Lock()
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, _SimulationSession] = OrderedDict()

    def get(self, session_id: str) -> _SimulationSession:
        key = (session_id or "default")[:64]
        with self._lock:
            if key in self._sessions:
                self._sessions.move_to_end(key)
                return self._sessions[key]
            if len(self._sessions) >= self._max_sessions:
                _, oldest = self._sessions.popitem(last=False)
                oldest.close()
            session = _SimulationSession(industrial_6dof())
            self._sessions[key] = session
            return session

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)


_sessions = _SessionManager()


# ── Pydantic Request Models ──────────────────────────────────────────────────

class SelectRobotRequest(BaseModel):
    preset: str = "Industrial 6-DOF"
    custom_dof: int = Field(default=5, ge=1, le=12)
    custom_spec: dict[str, Any] | None = None


class PhysicsSyncRequest(BaseModel):
    targets: list[float]
    gripper_open: bool = True
    direct: bool = False
    steps: int = Field(default=4, ge=1, le=20)
    estop: bool = False


class FKRequest(BaseModel):
    positions: list[float]


class IKRequest(BaseModel):
    target_xyz: list[float]
    initial_positions: list[float] | None = None
    mode: str = "auto"  # "auto" | "dls" | "pose6d"
    elbow_up: bool = True


class PathRequest(BaseModel):
    kind: str = "circle"  # "line" | "circle" | "quintic" | "rrt" | "rrt_star"
    current_positions: list[float]
    target_xyz: list[float]
    radius: float = Field(default=0.14, gt=0.01, le=0.8)
    plane: str = "XY"
    duration_s: float = Field(default=3.0, gt=0.2, le=30.0)
    samples: int = Field(default=64, ge=8, le=240)


class ControlExperimentRequest(BaseModel):
    controller: str = "PID"  # P | PI | PD | PID | Computed Torque
    kp: float = Field(default=4.5, ge=0.0, le=100.0)
    ki: float = Field(default=0.4, ge=0.0, le=50.0)
    kd: float = Field(default=0.25, ge=0.0, le=50.0)
    speed_scale: float = Field(default=1.0, gt=0.05, le=2.0)
    target_trajectory: list[list[float]] | None = None


class AiCommandRequest(BaseModel):
    text: str


def _parse_rule_based_command(text: str) -> dict[str, Any]:
    """Deterministic natural-language parser fallback when Ollama daemon is unavailable."""
    cleaned = text.strip().lower()
    if any(word in cleaned for word in ("reset", "zero")):
        return {"action": "reset"}
    if "open" in cleaned and "grip" in cleaned:
        return {"action": "gripper", "state": "open"}
    if "close" in cleaned and "grip" in cleaned:
        return {"action": "gripper", "state": "closed"}
    match = re.search(
        r"(?:joint|j)\s*(\d+)\s*(?:to|at|=)?\s*([-+]?\d+(?:\.\d+)?)\s*(deg|degree|degrees|rad|radian|radians|mm|millimetre|millimetres|m|metre|metres)?",
        cleaned,
    )
    if match:
        joint_num = int(match.group(1))
        val = float(match.group(2))
        unit_raw = match.group(3) or "degrees"
        if unit_raw.startswith("deg"):
            unit = "degrees"
        elif unit_raw.startswith("rad"):
            unit = "radians"
        elif unit_raw.startswith("mm") or unit_raw.startswith("mill"):
            unit = "millimetres"
        else:
            unit = "metres"
        return {"action": "set_joint", "joint": joint_num, "value": val, "unit": unit}
    raise CommandValidationError(
        "Unsupported command. Try 'Set joint 2 to -45 degrees', 'open gripper', 'close gripper', or 'reset'."
    )


# ── FastAPI App ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="ROBOARM X — 3D Robotics Simulation & Control API",
    version="0.1.0",
    description="Real-time PyBullet physics, kinematics, RRT* planning, and closed-loop PID API.",
)


@app.get("/assets/logo.png", include_in_schema=False)
def logo_asset():
    logo = _resolve_logo()
    if logo is None:
        raise HTTPException(status_code=404, detail="Logo asset not found.")
    return FileResponse(str(logo))


@app.get("/api/health")
def health(x_session_id: str = Header(default="default")) -> dict[str, Any]:
    session = _sessions.get(x_session_id)
    return {
        "status": "ok",
        "backend": session.backend_kind,
        "robot": session.robot.spec.name,
        "dof": session.robot.dof,
        "active_sessions": _sessions.count(),
    }


@app.get("/api/robots")
def list_robots(x_session_id: str = Header(default="default")) -> dict[str, Any]:
    session = _sessions.get(x_session_id)
    presets = {name: serialize_spec(builder()) for name, builder in PRESET_BUILDERS.items()}
    return {
        "presets": presets,
        "active": serialize_spec(session.robot.spec),
        "backend": session.backend_kind,
    }


@app.post("/api/robots/select")
def select_robot(req: SelectRobotRequest, x_session_id: str = Header(default="default")) -> dict[str, Any]:
    try:
        if req.custom_spec is not None:
            joints = tuple(
                JointSpec(
                    name=j["name"],
                    kind=j["kind"],
                    axis=tuple(float(v) for v in j["axis"]),
                    lower=float(j["lower"]),
                    upper=float(j["upper"]),
                    link_length=float(j["link_length"]),
                    max_velocity=float(j.get("max_velocity", 2.0)),
                    max_force=float(j.get("max_force", 80.0)),
                    mass=float(j.get("mass", 1.0)),
                )
                for j in req.custom_spec["joints"]
            )
            spec = RobotSpec(
                name=str(req.custom_spec["name"]),
                description=str(req.custom_spec.get("description", "Custom user-designed robot.")),
                joints=joints,
                has_dual_jaw_gripper=bool(req.custom_spec.get("has_dual_jaw_gripper", True)),
            )
        elif req.preset == "Custom N-DOF":
            spec = custom_n_dof(req.custom_dof)
        elif req.preset in PRESET_BUILDERS:
            spec = PRESET_BUILDERS[req.preset]()
        else:
            raise ValueError(f"Unknown robot preset: {req.preset}")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    session = _sessions.get(x_session_id)
    with session.lock:
        session.reset_spec(spec)
        pose = list(session.robot.joint_positions)
        fk = _compute_fk_details(spec, pose)
        objs = session.backend.get_demo_objects() if hasattr(session.backend, "get_demo_objects") else []
        return {
            "spec": serialize_spec(spec),
            "positions": pose,
            "gripper_opening": 1.0 if spec.has_dual_jaw_gripper else 0.0,
            "demo_objects": objs,
            "fk": fk,
            "backend": session.backend_kind,
        }


@app.post("/api/physics/sync")
def physics_sync(req: PhysicsSyncRequest, x_session_id: str = Header(default="default")) -> dict[str, Any]:
    session = _sessions.get(x_session_id)
    with session.lock:
        try:
            if req.estop:
                session.backend.emergency_stop()
            else:
                if getattr(session.backend, "_emergency_stopped", False) or getattr(session.backend, "_stopped", False):
                    session.backend.resume()
                if req.direct and hasattr(session.backend, "set_joint_positions_direct"):
                    session.backend.set_joint_positions_direct(req.targets)
                else:
                    session.backend.set_joint_targets(req.targets)
                session.backend.set_gripper(req.gripper_open)
                session.backend.step(req.steps)
        except (ValueError, IndexError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        states = session.backend.read_joint_states()
        positions = [s.position for s in states]
        fk = _compute_fk_details(session.robot.spec, positions)
        grip = session.backend.read_gripper_opening() if hasattr(session.backend, "read_gripper_opening") else (1.0 if req.gripper_open else 0.0)
        objs = session.backend.get_demo_objects() if hasattr(session.backend, "get_demo_objects") else []
        gravity_norm = None
        if hasattr(session.backend, "gravity_compensation"):
            try:
                gravity_norm = float(np.linalg.norm(session.backend.gravity_compensation()))
            except Exception:
                gravity_norm = None

        return {
            "positions": positions,
            "velocities": [s.velocity for s in states],
            "efforts": [s.effort for s in states],
            "gripper_opening": float(grip),
            "demo_objects": objs,
            "fk": fk,
            "gravity_norm": gravity_norm,
        }


@app.post("/api/physics/reset_block")
def reset_block(x_session_id: str = Header(default="default")) -> dict[str, Any]:
    session = _sessions.get(x_session_id)
    with session.lock:
        if hasattr(session.backend, "reset_demo_objects"):
            session.backend.reset_demo_objects()
        objs = session.backend.get_demo_objects() if hasattr(session.backend, "get_demo_objects") else []
        return {"demo_objects": objs}


@app.post("/api/fk")
def compute_fk(req: FKRequest, x_session_id: str = Header(default="default")) -> dict[str, Any]:
    session = _sessions.get(x_session_id)
    with session.lock:
        spec = session.robot.spec
        if len(req.positions) != spec.dof:
            raise HTTPException(status_code=400, detail=f"Expected {spec.dof} joint values.")
        try:
            return _compute_fk_details(spec, req.positions)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ik")
def solve_ik(req: IKRequest, x_session_id: str = Header(default="default")) -> dict[str, Any]:
    session = _sessions.get(x_session_id)
    with session.lock:
        spec = session.robot.spec
        if len(req.target_xyz) != 3:
            raise HTTPException(status_code=400, detail="target_xyz must have 3 coordinates.")
        q_init = (
            req.initial_positions
            if req.initial_positions is not None and len(req.initial_positions) == spec.dof
            else list(session.robot.joint_positions)
        )
        tx, ty, tz = float(req.target_xyz[0]), float(req.target_xyz[1]), float(req.target_xyz[2])
        is_planar_2r = (
            spec.dof == 2
            and all(j.kind == "revolute" for j in spec.joints)
            and all(np.allclose(j.axis, (0.0, 0.0, 1.0), atol=1e-6) for j in spec.joints)
        )
        try:
            if req.mode == "auto" and is_planar_2r and abs(tz - 0.22) <= 0.05:
                l1, l2 = spec.joints[0].link_length, spec.joints[1].link_length
                try:
                    q1, q2 = inverse_kinematics_2link(tx, ty, l1, l2, elbow_up=req.elbow_up)
                    if spec.joints[0].lower <= q1 <= spec.joints[0].upper and spec.joints[1].lower <= q2 <= spec.joints[1].upper:
                        err = float(np.linalg.norm(np.array([tx, ty]) - forward_kinematics(spec, [q1, q2])[:2, 3]))
                        return {
                            "positions": [q1, q2],
                            "reachable": True,
                            "position_error": err,
                            "orientation_error": 0.0,
                            "iterations": 1,
                        }
                except ValueError:
                    pass

            if req.mode == "pose6d":
                cur_rot = forward_kinematics(spec, q_init)[:3, :3]
                target_t = homogeneous_transform(rotation=cur_rot, translation=(tx, ty, tz))
                res = numerical_inverse_kinematics_pose(spec, target_t, initial_positions=q_init, max_iterations=400)
                return {
                    "positions": list(res.positions),
                    "reachable": bool(res.success),
                    "position_error": float(res.position_error),
                    "orientation_error": float(res.orientation_error),
                    "iterations": int(res.iterations),
                }

            res = numerical_inverse_kinematics(
                spec, (tx, ty, tz), initial_positions=q_init, tolerance=5e-4, max_iterations=300
            )
            return {
                "positions": list(res.positions),
                "reachable": bool(res.position_error <= 0.012),
                "position_error": float(res.position_error),
                "orientation_error": 0.0,
                "iterations": int(res.iterations),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/path")
def generate_path(req: PathRequest, x_session_id: str = Header(default="default")) -> dict[str, Any]:
    session = _sessions.get(x_session_id)
    with session.lock:
        spec = session.robot.spec
        if len(req.current_positions) != spec.dof or len(req.target_xyz) != 3:
            raise HTTPException(status_code=400, detail="Invalid current_positions or target_xyz dimensions.")
        start_q = np.asarray(req.current_positions, dtype=float)
        target_xyz = np.asarray(req.target_xyz, dtype=float)
        cur_xyz = forward_kinematics(spec, start_q)[:3, 3]

        try:
            if req.kind == "line":
                pts = cartesian_line_path(cur_xyz, target_xyz, sample_count=req.samples)
                res = solve_cartesian_path(spec, pts, initial_positions=start_q)
                return {
                    "joint_waypoints": res.joint_waypoints.tolist(),
                    "xyz_path": res.achieved_positions.tolist(),
                    "max_position_error": float(res.max_position_error),
                    "all_reachable": bool(res.all_reachable),
                    "status": f"Straight Line ({req.samples} pts): max err {res.max_position_error * 1000:.1f} mm",
                }
            if req.kind == "circle":
                pts = cartesian_circle_path(target_xyz, radius=req.radius, plane=req.plane, sample_count=req.samples)
                res = solve_cartesian_path(spec, pts, initial_positions=start_q)
                return {
                    "joint_waypoints": res.joint_waypoints.tolist(),
                    "xyz_path": res.achieved_positions.tolist(),
                    "max_position_error": float(res.max_position_error),
                    "all_reachable": bool(res.all_reachable),
                    "status": f"Circular ({req.plane}, r={req.radius:.2f} m): max err {res.max_position_error * 1000:.1f} mm",
                }

            ik = numerical_inverse_kinematics(spec, target_xyz, initial_positions=start_q, tolerance=5e-4, max_iterations=300)
            goal_q = np.asarray(ik.positions, dtype=float)
            if req.kind == "quintic":
                q_path = QuinticJointPlanner(req.duration_s, req.samples).plan(start_q, goal_q)
                xyz_path = [forward_kinematics(spec, q)[:3, 3].tolist() for q in q_path]
                return {
                    "joint_waypoints": q_path.tolist(),
                    "xyz_path": xyz_path,
                    "max_position_error": float(ik.position_error),
                    "all_reachable": bool(ik.position_error <= 0.012),
                    "status": f"Quintic Joint Path ({len(q_path)} samples, C² smooth)",
                }

            bounds = [(j.lower, j.upper) for j in spec.joints]
            collision_fn = None
            if hasattr(session.backend, "is_collision_free"):
                checker = PyBulletCollisionChecker(session.backend)
                if checker(start_q) and checker(goal_q):
                    collision_fn = checker
            planner_cls = RRTStarPlanner if req.kind == "rrt_star" else RRTPlanner
            planner = planner_cls(
                bounds=bounds,
                collision_free=collision_fn,
                step_size=0.35,
                edge_resolution=0.08,
                max_iterations=1800,
                goal_bias=0.22,
            )
            raw_path = planner.plan(start_q, goal_q)
            dense: list[np.ndarray] = []
            per_seg = max(4, req.samples // max(1, len(raw_path) - 1))
            for a, b in zip(raw_path[:-1], raw_path[1:]):
                for t in np.linspace(0.0, 1.0, per_seg, endpoint=False):
                    dense.append(a + t * (b - a))
            dense.append(raw_path[-1])
            q_path = np.asarray(dense, dtype=float)
            xyz_path = [forward_kinematics(spec, q)[:3, 3].tolist() for q in q_path]
            tag = "PyBullet collision-checked" if collision_fn else "kinematic bounds-checked"
            return {
                "joint_waypoints": q_path.tolist(),
                "xyz_path": xyz_path,
                "max_position_error": float(ik.position_error),
                "all_reachable": bool(ik.position_error <= 0.012),
                "status": f"{'RRT*' if planner_cls is RRTStarPlanner else 'RRT'} ({tag}): {len(raw_path)} nodes, cost {planner.last_path_cost:.2f} rad",
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/control/experiment")
def control_experiment(req: ControlExperimentRequest, x_session_id: str = Header(default="default")) -> dict[str, Any]:
    session = _sessions.get(x_session_id)
    with session.lock:
        spec = session.robot.spec
        if req.target_trajectory is not None and len(req.target_trajectory) >= 2:
            target_traj = np.asarray(req.target_trajectory, dtype=float)
            q_init = target_traj[0].copy()
        else:
            q_init = np.zeros(spec.dof, dtype=float)
            goal = np.array(
                [min(j.upper * 0.6, max(j.lower * 0.6, 0.65 if idx % 2 == 0 else -0.55)) for idx, j in enumerate(spec.joints)],
                dtype=float,
            )
            target_traj = np.repeat(goal[None, :], 120, axis=0)
        try:
            res = run_closed_loop_tracking(
                spec=spec,
                controller_kind=req.controller,
                target_trajectory=target_traj,
                initial_positions=q_init,
                dt=1.0 / 60.0,
                kp=req.kp,
                ki=req.ki,
                kd=req.kd,
                speed_clamp_ratio=req.speed_scale,
                backend=None,
            )
            return {
                "controller": res.controller_name,
                "times": res.times.tolist(),
                "joint_errors": res.joint_errors.tolist(),
                "cartesian_errors": res.cartesian_errors.tolist(),
                "target_positions": res.target_positions.tolist(),
                "actual_positions": res.actual_positions.tolist(),
                "rms_joint_error": float(res.rms_joint_error),
                "max_joint_error": float(res.max_joint_error),
                "rms_cartesian_error": float(res.rms_cartesian_error),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/workspace")
def workspace_cloud(x_session_id: str = Header(default="default")) -> dict[str, Any]:
    session = _sessions.get(x_session_id)
    with session.lock:
        pts = sample_workspace(session.robot.spec, sample_count=1600, seed=7)
        return {"points": pts.tolist()}


@app.post("/api/ai/command")
def ai_command(req: AiCommandRequest, x_session_id: str = Header(default="default")) -> dict[str, Any]:
    session = _sessions.get(x_session_id)
    with session.lock:
        client = OllamaClient()
        if client.is_available():
            try:
                cmd = client.interpret_command(req.text, session.robot)
                return {"command": cmd, "source": "ollama"}
            except OllamaError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            raw = _parse_rule_based_command(req.text)
            validated = CommandValidator.validate(raw, session.robot)
            return {"command": validated, "source": "deterministic_parser"}
        except CommandValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


def main() -> int:
    import uvicorn

    uvicorn.run("roboarm_x.web.server:app", host="0.0.0.0", port=7860, reload=False)
    return 0


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="root_static")


if __name__ == "__main__":
    raise SystemExit(main())
