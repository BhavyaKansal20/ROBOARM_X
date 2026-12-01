# ROBOARM X — OOP Viva and Faculty Demonstration Map

This document maps each required OOP concept to code that actually exists in the repository.

## 1. Classes and objects

Examples:

- `RobotModel`: runtime model created from a `RobotSpec`.
- `RobotLink`: one physical link in the manipulator.
- `RevoluteJoint` / `PrismaticJoint`: individual robot joints.
- `PyBulletBackend` / `MockRobotBackend`: concrete objects that execute the backend contract.
- `PIDController`, `RRTPlanner`, `OllamaClient`: objects responsible for control, planning and local AI interpretation.

A `RobotModel` instance is created from a robot configuration such as `industrial_6dof()` or `redundant_7dof()`.

## 2. Encapsulation

`RobotModel` stores its robot configuration, joint objects, enabled state and joint positions/targets as private attributes. External code uses public methods such as:

```python
robot.set_joint_target(0, 0.35)
robot.set_joint_targets([0.1, 0.2, 0.0, 0.0, 0.0, 0.0])
```

These methods validate index, finite numeric values, vector size and configured joint limits before changing the target. `JointSpec` and `RobotSpec` are frozen dataclasses so a live robot definition is immutable after construction.

## 3. Abstraction

Abstract base classes define contracts without tying application logic to one implementation:

- `RobotComponent` defines common physical-component properties.
- `Joint` defines the interface for joint behaviour.
- `RobotBackend` defines robot connection, command and state methods.
- `SimulationBackend` adds a rendering contract for simulation backends only.
- `Controller` and `MotionPlanner` define control and path-planning interfaces.

For example, a planner can be selected through its common `plan(start, goal)` interface without the caller needing to know whether it is a quintic, RRT or RRT* planner.

## 4. Inheritance

### Hierarchical inheritance

`Joint` is the parent abstraction for `RevoluteJoint` and `PrismaticJoint`. Both share the same validation and target/position state, but implement different motion semantics.

`PIDController` is also a parent for `PController`, `PIController` and `PDController`, which reuse the same discrete controller implementation with selected gains disabled.

### Multilevel inheritance

`RobotBackend` → `SimulationBackend` → `PyBulletBackend` demonstrates multilevel inheritance. The first level defines a common robot interface, the second adds visual rendering, and the concrete simulator implements both.

### Why multiple inheritance is not forced

A robot arm contains links, joints and tools; it is not simultaneously a link and a joint. Composition represents those relationships more accurately than multiple inheritance. Multiple inheritance is not added merely to tick an academic box.

## 5. Polymorphism

`RobotBackend` implementations expose the same interface. For example, application code can call:

```python
backend.connect()
backend.set_joint_targets(targets)
states = backend.read_joint_states()
backend.emergency_stop()
```

The caller does not need to branch on whether the backend is `PyBulletBackend` or `MockRobotBackend`. Likewise, any `MotionPlanner` can be called through `plan(start, goal)`.

## 6. Composition

A `RobotModel` is composed of:

- A `RobotSpec` describing the design.
- A collection of `Joint` objects.
- A collection of `RobotLink` objects.

This is a has-a relationship and reflects how a physical manipulator is assembled.

## Suggested live viva sequence

1. Instantiate `RobotModel(industrial_6dof())` and show that its DOF is six.
2. Show that the first joint is a `RevoluteJoint` and that the SCARA third joint is a `PrismaticJoint`.
3. Attempt an out-of-range joint target and show the validation error.
4. Instantiate `MockRobotBackend`, connect it, set targets and read states.
5. Explain that `PyBulletBackend` implements the same command/state contract but adds 3D physics and rendering.
6. Run a quintic trajectory or RRT plan and explain how a caller uses the abstract `MotionPlanner` interface.
7. Show the `RobotDesignerDialog` and save/load a robot JSON definition.

## Claims to avoid in the viva

- Do not say that the software E-STOP is a certified physical safety system.
- Do not claim that real motors or a physical gripper have been tested.
- Do not claim that a 3D model is a validated industrial robot merely because the simulation is articulated.
- Do not report control accuracy, planner performance or AI accuracy until the relevant experiment has been run and the raw results saved.
