# ROBOARM X — Mathematical Foundation

## Homogeneous transformations

A rigid transformation combines rotation and translation:

\[
T = \begin{bmatrix}R & p\\0 & 1\end{bmatrix}
\]

where \(R\in SO(3)\) is a rotation matrix and \(p\in\mathbb{R}^3\) is a translation vector.

## Standard Denavit–Hartenberg transformation

\[
A_i =
\begin{bmatrix}
\cos\theta_i & -\sin\theta_i\cos\alpha_i & \sin\theta_i\sin\alpha_i & a_i\cos\theta_i\\
\sin\theta_i & \cos\theta_i\cos\alpha_i & -\cos\theta_i\sin\alpha_i & a_i\sin\theta_i\\
0 & \sin\alpha_i & \cos\alpha_i & d_i\\
0&0&0&1
\end{bmatrix}
\]

## Forward kinematics

\[
T_0^n(q)=A_1(q_1)A_2(q_2)\cdots A_n(q_n)
\]

`forward_kinematics_dh` implements the DH matrix chain. `forward_kinematics` separately computes the current configured serial model using its base offset, joint axes, revolute/prismatic motion and link lengths. The configured-model FK is the one used for the generic robot specifications.

## Differential kinematics

\[
\dot{x}=J(q)\dot{q}
\]

The 6 x DOF geometric Jacobian is implemented from each configured joint's world-frame axis and origin. `numerical_inverse_kinematics` solves end-effector **position** targets; `numerical_inverse_kinematics_pose` solves full position-and-orientation targets using weighted damped least squares and joint-limit clamping. A damped least-squares update is implemented as:

\[
\Delta q=J^T(JJ^T+\lambda^2I)^{-1}e
\]

`analyse_singularity` calculates the singular values, effective rank and condition number. `null_space_projector` and `null_space_velocity` provide damped redundancy primitives. `sample_workspace` estimates the reachable position cloud by sampling valid joint configurations. Their visual lab pages and systematic experimental validation are subsequent increments.

## Quintic trajectory

For normalized time \(u=t/T\), with \(0\le u\le1\):

\[
s(u)=10u^3-15u^4+6u^5
\]

\[
q(t)=q_0+(q_f-q_0)s(t/T)
\]

This profile has zero endpoint velocity and acceleration. `quintic_trajectory` returns position, velocity and acceleration samples. `QuinticJointPlanner` applies the profile independently to each joint.

## PID control

\[
u(t)=K_pe(t)+K_i\int_0^t e(\tau)d\tau+K_d\frac{de(t)}{dt}
\]

The discrete controller includes integral clamping, output saturation and a filtered derivative. Controller gains must be tuned against actual simulation scenarios; no performance claims are assumed in advance.

## Robot dynamics

The PyBullet backend exposes the simulator's mass matrix and inverse-dynamics calculation. It also computes gravity compensation by evaluating inverse dynamics at zero velocity and acceleration, and the Coriolis/centrifugal contribution by subtracting the gravity term from the zero-acceleration dynamic torque. `PyBulletDynamicsAnalyzer` packages these values into an immutable `DynamicsSnapshot`.

The computed-torque controller uses:

\[
\tau=M(q)\left(\ddot q_d+K_p(q_d-q)+K_d(\dot q_d-\dot q)\right)+C(q,\dot q)+g(q)
\]

This module must be evaluated against controlled simulation scenarios before any control-performance claims are reported.

## Sampling-based planning

`RRTPlanner` and `RRTStarPlanner` operate in bounded joint space. They receive a collision predicate, validate each sampled edge at a configurable resolution, and optionally shortcut the resulting path. The PyBullet collision adapter provides a scene-based predicate. A full experiment harness will compare path cost, planning time, success rate and collision margin across repeated seeded scenarios.
