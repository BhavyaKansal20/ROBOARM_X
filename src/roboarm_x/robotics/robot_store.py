from __future__ import annotations

import json
from pathlib import Path

from roboarm_x.config.robot_specs import JointSpec, RobotSpec


class RobotSpecStore:
    """JSON persistence for robot designs; files are portable and human-readable."""

    @staticmethod
    def save(spec: RobotSpec, destination: str | Path) -> Path:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "schema_version": 1,
            "name": spec.name,
            "description": spec.description,
            "has_dual_jaw_gripper": spec.has_dual_jaw_gripper,
            "joints": [
                {
                    "name": joint.name,
                    "kind": joint.kind,
                    "axis": list(joint.axis),
                    "lower": joint.lower,
                    "upper": joint.upper,
                    "link_length": joint.link_length,
                    "max_velocity": joint.max_velocity,
                    "max_force": joint.max_force,
                    "mass": joint.mass,
                }
                for joint in spec.joints
            ],
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    @staticmethod
    def load(source: str | Path) -> RobotSpec:
        data = json.loads(Path(source).read_text(encoding="utf-8"))
        if data.get("schema_version") != 1:
            raise ValueError("Unsupported robot design schema version.")
        joints = tuple(
            JointSpec(
                name=item["name"],
                kind=item["kind"],
                axis=tuple(float(value) for value in item["axis"]),
                lower=float(item["lower"]),
                upper=float(item["upper"]),
                link_length=float(item["link_length"]),
                max_velocity=float(item["max_velocity"]),
                max_force=float(item["max_force"]),
                mass=float(item["mass"]),
            )
            for item in data["joints"]
        )
        return RobotSpec(
            name=data["name"],
            description=data.get("description", ""),
            joints=joints,
            has_dual_jaw_gripper=bool(data.get("has_dual_jaw_gripper", True)),
        )
