# ROBOARM X — Architecture and OOP Design

## Core object model

`RobotModel` uses composition: it owns a collection of `RobotLink` objects and polymorphic `Joint` objects. A robot is not implemented as a deep inheritance tree because physical relationships such as links, joints, sensors and tools are naturally composition relationships.

### Abstraction and inheritance

- `RobotComponent` is an abstract base for physical components.
- `RobotLink` inherits `RobotComponent` and adds link length.
- `Joint` is abstract. `RevoluteJoint` and `PrismaticJoint` implement its motion type.
- `RobotBackend` is the command/state abstraction for simulation and real hardware.
- `SimulationBackend` extends the backend contract with rendering.
- `PyBulletBackend` and `MockRobotBackend` implement backend behaviour for simulation and testing.
- `Controller` is abstract; `PIDController` implements the control algorithm.
- `MotionPlanner` is abstract; `QuinticJointPlanner` implements joint-space planning.

### Encapsulation

`RobotModel` stores robot state privately. Public setters validate joint indices, finite values and per-joint limits before changing target values. `RobotSpec` and `JointSpec` are immutable dataclasses so a model configuration cannot be silently mutated after construction.

### Polymorphism

The same backend client can call `connect`, `set_joint_targets`, `read_joint_states`, `set_gripper` and `emergency_stop` without knowing whether the implementation is PyBullet or a mock/hardware adapter. Joint consumers use the `Joint` interface instead of branching on concrete class names.

## Runtime flow

1. A UI control or validated AI command requests a target change.
2. `RobotModel` validates the target against its joint type and limits.
3. `RobotBackend` receives the validated target.
4. The simulation backend applies motor targets to the physics engine.
5. The application reads joint states and refreshes telemetry/rendering.

The AI subsystem is not a control authority. `OllamaClient` proposes a constrained JSON action; `CommandValidator` checks schema, units, joint range and allowed action; the application then uses the same validated robot/backend command path as the UI.

## Threading

The desktop UI uses a Qt timer for simulation stepping and viewport refresh. Ollama requests execute in a `QThread` so a slow local language model does not freeze the interface. The model selector is locked while a command is being interpreted to prevent a result from being applied to a different robot configuration.

## Backend boundary

The backend contract deliberately excludes rendering. `SimulationBackend` adds a render method, while hardware backends will expose robot state and commands without pretending that a serial device can render a 3D view. Rendering belongs to the simulation/visualisation layer.
