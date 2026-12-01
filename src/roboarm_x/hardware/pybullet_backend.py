
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from roboarm_x.hardware.robot_backend import SimulationBackend
from roboarm_x.robotics.robot_model import JointState
from roboarm_x.robotics.urdf_generator import build_robot_urdf


class PyBulletBackend(SimulationBackend):
    """PyBullet DIRECT-mode simulator; rendering uses its TinyRenderer backend."""

    def __init__(self, robot, time_step: float = 1.0 / 240.0) -> None:
        super().__init__(robot)

        try:
            import pybullet as bullet
            import pybullet_data
        except ImportError as exc:
            raise RuntimeError(
                "PyBullet is not installed. Follow the macOS setup instructions in README.md."
            ) from exc

        self._p = bullet
        self._pybullet_data = pybullet_data
        self._time_step = time_step
        self._client_id: int | None = None
        self._robot_id: int | None = None
        self._arm_joint_ids: list[int] = []
        self._gripper_joint_ids: list[int] = []
        self._movable_joint_ids: list[int] = []
        self._temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        self._urdf_path: Path | None = None
        self._emergency_stopped = False
        self._last_target = list(robot.joint_targets)
        self._gripper_opened = False
        self._torque_mode = False
        self._tool_link_index: int | None = None
        self._grasp_constraints: dict[int, int] = {}
        self._demo_objects: list[tuple[int, tuple[float, float, float], tuple[float, float, float]]] = []

    def connect(self) -> None:
        if self.connected:
            return

        client_id = self._p.connect(self._p.DIRECT)

        if client_id < 0:
            raise RuntimeError("PyBullet could not create a simulation client.")

        self._client_id = client_id

        self._p.setAdditionalSearchPath(
            self._pybullet_data.getDataPath(),
            physicsClientId=client_id,
        )

        self._p.setTimeStep(
            self._time_step,
            physicsClientId=client_id,
        )

        self._p.setGravity(
            0,
            0,
            -9.81,
            physicsClientId=client_id,
        )

        self._p.setPhysicsEngineParameter(
            fixedTimeStep=self._time_step,
            numSolverIterations=80,
            enableFileCaching=0,
            physicsClientId=client_id,
        )

        self._p.loadURDF(
            "plane.urdf",
            physicsClientId=client_id,
        )

        self._temporary_directory = tempfile.TemporaryDirectory(
            prefix="roboarm_x_"
        )

        self._urdf_path = build_robot_urdf(
            self.robot.spec,
            Path(self._temporary_directory.name) / "robot.urdf",
        )

        self._robot_id = self._p.loadURDF(
            str(self._urdf_path),
            basePosition=(0.0, 0.0, 0.02),
            useFixedBase=True,
            flags=(
                self._p.URDF_USE_INERTIA_FROM_FILE
                | self._p.URDF_USE_SELF_COLLISION
                | self._p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT
            ),
            physicsClientId=client_id,
        )

        self._discover_joints()
        self._connected = True
        self._emergency_stopped = False

        self.set_joint_targets(self.robot.joint_targets)
        self.set_gripper(opened=False)
        self._add_demo_objects()

    def _discover_joints(self) -> None:
        assert self._client_id is not None
        assert self._robot_id is not None

        self._arm_joint_ids.clear()
        self._gripper_joint_ids.clear()
        self._movable_joint_ids.clear()
        self._tool_link_index = None

        for joint_id in range(
            self._p.getNumJoints(
                self._robot_id,
                physicsClientId=self._client_id,
            )
        ):
            info = self._p.getJointInfo(
                self._robot_id,
                joint_id,
                physicsClientId=self._client_id,
            )

            joint_name = info[1].decode("utf-8")
            link_name = info[12].decode("utf-8")
            joint_type = info[2]

            if link_name == "tool_flange" or joint_name == "tool_mount":
                self._tool_link_index = joint_id

            if joint_type in (
                self._p.JOINT_REVOLUTE,
                self._p.JOINT_PRISMATIC,
            ):
                self._movable_joint_ids.append(joint_id)

                if joint_name.startswith("gripper_"):
                    self._gripper_joint_ids.append(joint_id)
                else:
                    self._arm_joint_ids.append(joint_id)

        if len(self._arm_joint_ids) != self.robot.dof:
            raise RuntimeError(
                f"URDF loaded {len(self._arm_joint_ids)} arm joints; "
                f"expected {self.robot.dof}."
            )

    def _add_demo_objects(self) -> None:
        assert self._client_id is not None

        self._demo_objects.clear()
        half_extents = (0.045, 0.045, 0.045)
        color = (0.95, 0.48, 0.12)
        visual = self._p.createVisualShape(
            self._p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=(*color, 1.0),
            physicsClientId=self._client_id,
        )

        collision = self._p.createCollisionShape(
            self._p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self._client_id,
        )

        body_id = self._p.createMultiBody(
            baseMass=0.15,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=(0.48, -0.25, 0.055),
            physicsClientId=self._client_id,
        )
        self._p.changeDynamics(
            body_id,
            -1,
            lateralFriction=1.2,
            spinningFriction=0.2,
            rollingFriction=0.05,
            physicsClientId=self._client_id,
        )
        self._demo_objects.append((body_id, half_extents, color))

    def _release_grasp_constraints(self) -> None:
        if self._client_id is None:
            self._grasp_constraints.clear()
            return
        for cid in self._grasp_constraints.values():
            try:
                self._p.removeConstraint(cid, physicsClientId=self._client_id)
            except Exception:
                pass
        self._grasp_constraints.clear()

    def _try_attach_demo_object(self) -> None:
        if (
            not self.connected
            or self._client_id is None
            or self._robot_id is None
            or self._tool_link_index is None
            or self._gripper_opened
            or not self._demo_objects
        ):
            return
        link_state = self._p.getLinkState(
            self._robot_id,
            self._tool_link_index,
            computeForwardKinematics=True,
            physicsClientId=self._client_id,
        )
        pos = link_state[4]
        orn = link_state[5]
        rot = np.asarray(self._p.getMatrixFromQuaternion(orn), dtype=float).reshape(3, 3)
        pinch = np.asarray(pos, dtype=float) + rot @ np.array([0.115, 0.0, 0.0], dtype=float)
        for body_id, _, _ in self._demo_objects:
            if body_id in self._grasp_constraints:
                continue
            obj_pos, _ = self._p.getBasePositionAndOrientation(body_id, physicsClientId=self._client_id)
            if float(np.linalg.norm(pinch - np.asarray(obj_pos, dtype=float))) <= 0.125:
                cid = self._p.createConstraint(
                    parentBodyUniqueId=self._robot_id,
                    parentLinkIndex=self._tool_link_index,
                    childBodyUniqueId=body_id,
                    childLinkIndex=-1,
                    jointType=self._p.JOINT_FIXED,
                    jointAxis=(0.0, 0.0, 0.0),
                    parentFramePosition=(0.115, 0.0, 0.0),
                    childFramePosition=(0.0, 0.0, 0.0),
                    physicsClientId=self._client_id,
                )
                self._p.changeConstraint(cid, maxForce=250.0, physicsClientId=self._client_id)
                self._grasp_constraints[body_id] = int(cid)

    def _sync_held_objects_to_tool(self) -> None:
        if (
            not self.connected
            or self._client_id is None
            or self._robot_id is None
            or self._tool_link_index is None
            or not self._grasp_constraints
        ):
            return
        link_state = self._p.getLinkState(
            self._robot_id,
            self._tool_link_index,
            computeForwardKinematics=True,
            physicsClientId=self._client_id,
        )
        pos, orn = link_state[4], link_state[5]
        rot = np.asarray(self._p.getMatrixFromQuaternion(orn), dtype=float).reshape(3, 3)
        pinch = np.asarray(pos, dtype=float) + rot @ np.array([0.115, 0.0, 0.0], dtype=float)
        pinch[2] = max(0.045, float(pinch[2]))
        for body_id in list(self._grasp_constraints):
            self._p.resetBasePositionAndOrientation(
                body_id,
                tuple(float(v) for v in pinch),
                orn,
                physicsClientId=self._client_id,
            )
            self._p.resetBaseVelocity(
                body_id,
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                physicsClientId=self._client_id,
            )

    def get_demo_objects(self) -> list[dict]:
        """Return live world poses and geometry metadata for scene objects."""
        if not self.connected or self._client_id is None:
            return []
        objects: list[dict] = []
        for body_id, half_extents, color in self._demo_objects:
            pos, orn = self._p.getBasePositionAndOrientation(
                body_id,
                physicsClientId=self._client_id,
            )
            objects.append(
                {
                    "id": body_id,
                    "position": tuple(float(v) for v in pos),
                    "orientation_xyzw": tuple(float(v) for v in orn),
                    "half_extents": half_extents,
                    "color": color,
                    "held": body_id in self._grasp_constraints,
                }
            )
        return objects

    def reset_demo_objects(self) -> None:
        """Reset interactive scene blocks back to their spawn positions."""
        self._release_grasp_constraints()
        if not self.connected or self._client_id is None:
            return
        for body_id, _, _ in self._demo_objects:
            self._p.resetBasePositionAndOrientation(
                body_id,
                (0.48, -0.25, 0.055),
                (0.0, 0.0, 0.0, 1.0),
                physicsClientId=self._client_id,
            )
            self._p.resetBaseVelocity(
                body_id,
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                physicsClientId=self._client_id,
            )

    def disconnect(self) -> None:
        self._release_grasp_constraints()
        if self._client_id is not None:
            self._p.disconnect(
                physicsClientId=self._client_id
            )

        if self._temporary_directory is not None:
            self._temporary_directory.cleanup()

        self._client_id = None
        self._robot_id = None
        self._temporary_directory = None
        self._urdf_path = None
        self._demo_objects.clear()
        self._torque_mode = False
        self._connected = False

    def step(self, steps: int = 1) -> None:
        if not self.connected or self._client_id is None:
            return

        if not self._gripper_opened:
            self._try_attach_demo_object()

        for _ in range(max(1, int(steps))):
            self._p.stepSimulation(
                physicsClientId=self._client_id
            )

        states = self.read_joint_states()

        clamped = [
            max(j.lower, min(j.upper, float(state.position)))
            for j, state in zip(self.robot.spec.joints, states)
        ]
        self.robot.update_positions(clamped)

    def set_joint_targets(
        self,
        targets: tuple[float, ...] | list[float],
        position_gain: float = 0.72,
        velocity_scale: float = 2.6,
        force_scale: float = 2.5,
    ) -> None:
        self.robot.set_joint_targets(targets)
        self._last_target = list(self.robot.joint_targets)

        if (
            not self.connected
            or self._client_id is None
            or self._emergency_stopped
        ):
            return

        self._torque_mode = False
        for index, joint_id in enumerate(self._arm_joint_ids):
            joint = self.robot.spec.joints[index]

            self._p.setJointMotorControl2(
                bodyUniqueId=self._robot_id,
                jointIndex=joint_id,
                controlMode=self._p.POSITION_CONTROL,
                targetPosition=self._last_target[index],
                force=joint.max_force * force_scale,
                maxVelocity=joint.max_velocity * velocity_scale,
                positionGain=position_gain,
                velocityGain=1.0,
                physicsClientId=self._client_id,
            )

    def set_joint_positions_direct(
        self,
        positions: tuple[float, ...] | list[float],
    ) -> None:
        """Directly synchronize joint angles without motor lag (for playback/preview)."""
        self.robot.set_joint_targets(positions)
        self._last_target = list(self.robot.joint_targets)
        self.robot.update_positions(self._last_target)

        if not self.connected or self._client_id is None or self._robot_id is None:
            return

        self._torque_mode = False
        for index, joint_id in enumerate(self._arm_joint_ids):
            joint = self.robot.spec.joints[index]
            pos = self._last_target[index]
            self._p.resetJointState(
                self._robot_id,
                joint_id,
                float(pos),
                targetVelocity=0.0,
                physicsClientId=self._client_id,
            )
            self._p.setJointMotorControl2(
                bodyUniqueId=self._robot_id,
                jointIndex=joint_id,
                controlMode=self._p.POSITION_CONTROL,
                targetPosition=float(pos),
                force=joint.max_force * 2.5,
                maxVelocity=joint.max_velocity * 2.6,
                positionGain=0.72,
                velocityGain=1.0,
                physicsClientId=self._client_id,
            )
        self._sync_held_objects_to_tool()

    def set_joint_torques(self, torques: tuple[float, ...] | list[float]) -> None:
        """Apply raw joint torques/forces for closed-loop controller experiments."""
        if not self.connected or self._client_id is None or self._robot_id is None:
            return
        if self._emergency_stopped:
            return
        if len(torques) != self.robot.dof:
            raise ValueError(f"Expected {self.robot.dof} torques, received {len(torques)}.")
        if not self._torque_mode:
            for joint_id in self._arm_joint_ids:
                self._p.setJointMotorControl2(
                    bodyUniqueId=self._robot_id,
                    jointIndex=joint_id,
                    controlMode=self._p.VELOCITY_CONTROL,
                    force=0.0,
                    physicsClientId=self._client_id,
                )
            self._torque_mode = True
        for index, (joint_id, torque) in enumerate(zip(self._arm_joint_ids, torques)):
            max_f = self.robot.spec.joints[index].max_force
            clamped = float(max(-max_f, min(max_f, float(torque))))
            self._p.setJointMotorControl2(
                bodyUniqueId=self._robot_id,
                jointIndex=joint_id,
                controlMode=self._p.TORQUE_CONTROL,
                force=clamped,
                physicsClientId=self._client_id,
            )

    def read_joint_states(self) -> tuple[JointState, ...]:
        if (
            not self.connected
            or self._client_id is None
            or self._robot_id is None
        ):
            return tuple(
                JointState(
                    joint.name,
                    position,
                    0.0,
                    0.0,
                )
                for joint, position in zip(
                    self.robot.spec.joints,
                    self.robot.joint_positions,
                )
            )

        result = self._p.getJointStates(
            self._robot_id,
            self._arm_joint_ids,
            physicsClientId=self._client_id,
        )

        return tuple(
            JointState(
                joint.name,
                max(joint.lower, min(joint.upper, float(state[0]))),
                float(state[1]),
                float(state[3]),
            )
            for joint, state in zip(
                self.robot.spec.joints,
                result,
            )
        )

    def render(
        self,
        width: int,
        height: int,
    ) -> np.ndarray:
        if not self.connected or self._client_id is None:
            return np.zeros(
                (height, width, 4),
                dtype=np.uint8,
            )

        width = max(1, int(width))
        height = max(1, int(height))

        view = self._p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=(0.23, 0.0, 0.38),
            distance=1.65,
            yaw=42,
            pitch=-24,
            roll=0,
            upAxisIndex=2,
        )

        projection = self._p.computeProjectionMatrixFOV(
            fov=48.0,
            aspect=width / height,
            nearVal=0.05,
            farVal=5.0,
        )

        image = self._p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view,
            projectionMatrix=projection,
            renderer=self._p.ER_TINY_RENDERER,
            physicsClientId=self._client_id,
        )

        rgba = np.asarray(
            image[2],
            dtype=np.uint8,
        ).reshape(
            height,
            width,
            4,
        )

        return np.ascontiguousarray(rgba)

    def set_gripper(self, opened: bool) -> None:
        self._gripper_opened = bool(opened)
        if self._gripper_opened:
            self._release_grasp_constraints()
        if not self.connected or self._client_id is None:
            return

        target = 0.025 if opened else 0.0

        for joint_id in self._gripper_joint_ids:
            self._p.setJointMotorControl2(
                bodyUniqueId=self._robot_id,
                jointIndex=joint_id,
                controlMode=self._p.POSITION_CONTROL,
                targetPosition=target,
                force=60.0,
                maxVelocity=0.20,
                positionGain=0.65,
                physicsClientId=self._client_id,
            )
        if not self._gripper_opened:
            self._try_attach_demo_object()

    @property
    def gripper_open(self) -> bool:
        return self._gripper_opened

    def read_gripper_opening(self) -> float:
        """Return normalized gripper opening in [0.0, 1.0]."""
        if not self.connected or self._client_id is None or self._robot_id is None:
            return 1.0 if self._gripper_opened else 0.0
        if not self._gripper_joint_ids:
            return 0.0
        states = self._p.getJointStates(
            self._robot_id,
            self._gripper_joint_ids,
            physicsClientId=self._client_id,
        )
        avg = sum(float(state[0]) for state in states) / len(states)
        return float(max(0.0, min(1.0, avg / 0.025)))

    def is_collision_free(
        self,
        joint_positions: tuple[float, ...] | list[float],
    ) -> bool:
        """Temporarily evaluate a joint configuration against the loaded collision world."""

        if (
            not self.connected
            or self._client_id is None
            or self._robot_id is None
        ):
            raise RuntimeError(
                "Collision checking requires a connected PyBullet backend."
            )

        values = np.asarray(
            joint_positions,
            dtype=float,
        )

        if values.shape != (self.robot.dof,) or not np.all(np.isfinite(values)):
            raise ValueError(
                f"Expected {self.robot.dof} finite joint positions."
            )

        for value, joint in zip(
            values,
            self.robot.spec.joints,
        ):
            if not joint.lower <= value <= joint.upper:
                return False

        saved = self._p.getJointStates(
            self._robot_id,
            self._movable_joint_ids,
            physicsClientId=self._client_id,
        )

        try:
            for joint_id, value in zip(
                self._arm_joint_ids,
                values,
            ):
                self._p.resetJointState(
                    self._robot_id,
                    joint_id,
                    float(value),
                    targetVelocity=0.0,
                    physicsClientId=self._client_id,
                )

            self._p.performCollisionDetection(
                physicsClientId=self._client_id
            )

            contacts = self._p.getContactPoints(
                bodyA=self._robot_id,
                physicsClientId=self._client_id,
            )

            return not any(
                float(contact[8]) < -1e-6
                for contact in contacts
            )

        finally:
            for joint_id, state in zip(
                self._movable_joint_ids,
                saved,
            ):
                self._p.resetJointState(
                    self._robot_id,
                    joint_id,
                    float(state[0]),
                    targetVelocity=float(state[1]),
                    physicsClientId=self._client_id,
                )

            self._p.performCollisionDetection(
                physicsClientId=self._client_id
            )

    def _all_joint_state_vectors(
        self,
    ) -> tuple[list[float], list[float]]:
        if (
            not self.connected
            or self._client_id is None
            or self._robot_id is None
        ):
            raise RuntimeError(
                "Dynamics are only available while the PyBullet backend is connected."
            )

        states = self._p.getJointStates(
            self._robot_id,
            self._movable_joint_ids,
            physicsClientId=self._client_id,
        )

        positions = [
            float(state[0])
            for state in states
        ]

        velocities = [
            float(state[1])
            for state in states
        ]

        return positions, velocities

    def mass_matrix(self) -> np.ndarray:
        """Return the arm's joint-space mass matrix, excluding gripper joints."""

        if self._client_id is None or self._robot_id is None:
            raise RuntimeError(
                "PyBullet backend is not connected."
            )

        positions, _ = self._all_joint_state_vectors()

        matrix = np.asarray(
            self._p.calculateMassMatrix(
                self._robot_id,
                positions,
                physicsClientId=self._client_id,
            ),
            dtype=float,
        )

        return matrix[
            :self.robot.dof,
            :self.robot.dof,
        ].copy()

    def inverse_dynamics(
        self,
        accelerations: tuple[float, ...] | list[float],
        velocities: tuple[float, ...] | list[float] | None = None,
    ) -> np.ndarray:
        """Compute arm torques/forces for requested joint accelerations."""

        acceleration_vector = np.asarray(
            accelerations,
            dtype=float,
        )

        if (
            acceleration_vector.shape != (self.robot.dof,)
            or not np.all(np.isfinite(acceleration_vector))
        ):
            raise ValueError(
                f"Expected {self.robot.dof} finite joint accelerations."
            )

        positions, current_velocities = self._all_joint_state_vectors()

        if velocities is not None:
            arm_velocities = np.asarray(
                velocities,
                dtype=float,
            )

            if (
                arm_velocities.shape != (self.robot.dof,)
                or not np.all(np.isfinite(arm_velocities))
            ):
                raise ValueError(
                    f"Expected {self.robot.dof} finite joint velocities."
                )

            for index, joint_id in enumerate(self._arm_joint_ids):
                current_velocities[
                    self._movable_joint_ids.index(joint_id)
                ] = float(arm_velocities[index])

        all_accelerations = [
            0.0
            for _ in self._movable_joint_ids
        ]

        for index, joint_id in enumerate(self._arm_joint_ids):
            all_accelerations[
                self._movable_joint_ids.index(joint_id)
            ] = float(acceleration_vector[index])

        torques = self._p.calculateInverseDynamics(
            self._robot_id,
            positions,
            current_velocities,
            all_accelerations,
            physicsClientId=self._client_id,
        )

        return np.asarray(
            [
                torques[
                    self._movable_joint_ids.index(joint_id)
                ]
                for joint_id in self._arm_joint_ids
            ],
            dtype=float,
        )

    def gravity_compensation(self) -> np.ndarray:
        return self.inverse_dynamics(
            [0.0] * self.robot.dof,
            [0.0] * self.robot.dof,
        )

    def coriolis_centrifugal(self) -> np.ndarray:
        _, velocities = self._all_joint_state_vectors()

        arm_velocities = [
            velocities[
                self._movable_joint_ids.index(joint_id)
            ]
            for joint_id in self._arm_joint_ids
        ]

        dynamic = self.inverse_dynamics(
            [0.0] * self.robot.dof,
            arm_velocities,
        )

        gravity = self.gravity_compensation()

        return dynamic - gravity

    def emergency_stop(self) -> None:
        self._emergency_stopped = True

        if not self.connected or self._client_id is None:
            return

        states = self.read_joint_states()

        self._last_target = [
            state.position
            for state in states
        ]

        self.robot.set_joint_targets(
            self._last_target
        )

        for joint_id, state in zip(
            self._arm_joint_ids,
            states,
        ):
            self._p.setJointMotorControl2(
                bodyUniqueId=self._robot_id,
                jointIndex=joint_id,
                controlMode=self._p.POSITION_CONTROL,
                targetPosition=state.position,
                force=self.robot.spec.joints[
                    self._arm_joint_ids.index(joint_id)
                ].max_force,
                physicsClientId=self._client_id,
            )

    def resume(self) -> None:
        self._emergency_stopped = False

        if self.connected:
            self.set_joint_targets(
                self._last_target
            )
