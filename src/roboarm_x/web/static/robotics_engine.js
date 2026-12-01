// Client-side Robotics Kinematics, Path Planning, Control & AI Validator Engine
// Used automatically when ROBOARM X Web Studio is hosted as a static site (Hugging Face Static Space / GitHub Pages / Vercel).

const PI = Math.PI;

export const PRESET_SPECS = {
  'Industrial 6-DOF': {
    name: 'Industrial 6-DOF',
    description: 'Six-axis articulated industrial-style manipulator with a dual-jaw gripper.',
    dof: 6,
    has_dual_jaw_gripper: true,
    joints: [
      { name: 'joint_1', kind: 'revolute', axis: [0, 0, 1], lower: -PI, upper: PI, link_length: 0.30, max_velocity: 2.2, max_force: 130, mass: 4.5 },
      { name: 'joint_2', kind: 'revolute', axis: [0, 1, 0], lower: -2.35, upper: 2.35, link_length: 0.27, max_velocity: 2.2, max_force: 130, mass: 3.92 },
      { name: 'joint_3', kind: 'revolute', axis: [0, 1, 0], lower: -2.35, upper: 2.35, link_length: 0.23, max_velocity: 2.2, max_force: 130, mass: 3.34 },
      { name: 'joint_4', kind: 'revolute', axis: [1, 0, 0], lower: -PI, upper: PI, link_length: 0.16, max_velocity: 3.0, max_force: 65, mass: 2.76 },
      { name: 'joint_5', kind: 'revolute', axis: [0, 1, 0], lower: -2.35, upper: 2.35, link_length: 0.13, max_velocity: 3.0, max_force: 65, mass: 2.18 },
      { name: 'joint_6', kind: 'revolute', axis: [1, 0, 0], lower: -PI, upper: PI, link_length: 0.10, max_velocity: 3.0, max_force: 65, mass: 1.60 },
    ],
    default_pose: [-22 * PI / 180, -116 * PI / 180, 118 * PI / 180, 0, 42 * PI / 180, 0],
  },
  'Redundant 7-DOF': {
    name: 'Redundant 7-DOF',
    description: 'Seven-axis redundant manipulator for null-space and advanced planning experiments.',
    dof: 7,
    has_dual_jaw_gripper: true,
    joints: [
      { name: 'joint_1', kind: 'revolute', axis: [0, 0, 1], lower: -PI, upper: PI, link_length: 0.28, max_velocity: 2.3, max_force: 125, mass: 4.2 },
      { name: 'joint_2', kind: 'revolute', axis: [0, 1, 0], lower: -2.35, upper: 2.35, link_length: 0.25, max_velocity: 2.3, max_force: 125, mass: 3.7 },
      { name: 'joint_3', kind: 'revolute', axis: [0, 1, 0], lower: -2.35, upper: 2.35, link_length: 0.22, max_velocity: 2.3, max_force: 125, mass: 3.2 },
      { name: 'joint_4', kind: 'revolute', axis: [1, 0, 0], lower: -PI, upper: PI, link_length: 0.17, max_velocity: 3.0, max_force: 60, mass: 2.7 },
      { name: 'joint_5', kind: 'revolute', axis: [0, 1, 0], lower: -2.35, upper: 2.35, link_length: 0.14, max_velocity: 3.0, max_force: 60, mass: 2.2 },
      { name: 'joint_6', kind: 'revolute', axis: [1, 0, 0], lower: -PI, upper: PI, link_length: 0.11, max_velocity: 3.0, max_force: 60, mass: 1.7 },
      { name: 'joint_7', kind: 'revolute', axis: [0, 0, 1], lower: -PI, upper: PI, link_length: 0.09, max_velocity: 3.0, max_force: 60, mass: 1.2 },
    ],
    default_pose: [-20 * PI / 180, -110 * PI / 180, 112 * PI / 180, 0, 40 * PI / 180, 0, 0],
  },
  'Planar 2-Link': {
    name: 'Planar 2-Link Arm',
    description: 'Compact two-link teaching arm for planar kinematics demonstrations.',
    dof: 2,
    has_dual_jaw_gripper: true,
    joints: [
      { name: 'joint_1', kind: 'revolute', axis: [0, 0, 1], lower: -PI, upper: PI, link_length: 0.35, max_velocity: 2.0, max_force: 40, mass: 1.2 },
      { name: 'joint_2', kind: 'revolute', axis: [0, 0, 1], lower: -PI, upper: PI, link_length: 0.30, max_velocity: 2.0, max_force: 30, mass: 0.9 },
    ],
    default_pose: [25 * PI / 180, -48 * PI / 180],
  },
  'SCARA 4-DOF': {
    name: 'SCARA 4-DOF',
    description: 'SCARA-style R-R-P-R configuration for pick-and-place studies.',
    dof: 4,
    has_dual_jaw_gripper: true,
    joints: [
      { name: 'joint_1', kind: 'revolute', axis: [0, 0, 1], lower: -PI, upper: PI, link_length: 0.30, max_velocity: 2.0, max_force: 80, mass: 2.0 },
      { name: 'joint_2', kind: 'revolute', axis: [0, 0, 1], lower: -2.4, upper: 2.4, link_length: 0.25, max_velocity: 2.0, max_force: 55, mass: 1.5 },
      { name: 'joint_3', kind: 'prismatic', axis: [0, 0, -1], lower: 0.0, upper: 0.20, link_length: 0.18, max_velocity: 0.25, max_force: 90, mass: 1.0 },
      { name: 'joint_4', kind: 'revolute', axis: [0, 0, 1], lower: -PI, upper: PI, link_length: 0.12, max_velocity: 3.0, max_force: 25, mass: 0.6 },
    ],
    default_pose: [25 * PI / 180, -45 * PI / 180, 0.06, 0],
  },
};

export function makeCustomSpec(dof) {
  const axes = [[0, 0, 1], [0, 1, 0], [1, 0, 0]];
  const joints = [];
  const default_pose = [];
  for (let i = 0; i < dof; i++) {
    joints.push({
      name: `joint_${i + 1}`,
      kind: 'revolute',
      axis: axes[i % 3],
      lower: -PI,
      upper: PI,
      link_length: 0.22,
      max_velocity: 2.5,
      max_force: 80,
      mass: 1.0,
    });
    default_pose.push(i === 0 ? 0.35 : i === 1 ? -0.85 : i === 2 ? 0.65 : 0.0);
  }
  return {
    name: `Custom ${dof}-DOF`,
    description: `User-configured ${dof}-joint serial manipulator.`,
    dof,
    has_dual_jaw_gripper: true,
    joints,
    default_pose,
  };
}

// 3x3 & 4x4 Linear Algebra Helpers
function rotMatrix(axis, angle) {
  const len = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  const x = axis[0] / len, y = axis[1] / len, z = axis[2] / len;
  const c = Math.cos(angle), s = Math.sin(angle), oc = 1 - c;
  return [
    c + x * x * oc, x * y * oc - z * s, x * z * oc + y * s,
    y * x * oc + z * s, c + y * y * oc, y * z * oc - x * s,
    z * x * oc - y * s, z * y * oc + x * s, c + z * z * oc,
  ];
}

function mul4(a, b) {
  const out = new Array(16).fill(0);
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      out[r * 4 + c] = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c];
    }
  }
  return out;
}

function makeTransform(rot3 = null, tx = 0, ty = 0, tz = 0) {
  const r = rot3 || [1, 0, 0, 0, 1, 0, 0, 0, 1];
  return [
    r[0], r[1], r[2], tx,
    r[3], r[4], r[5], ty,
    r[6], r[7], r[8], tz,
    0, 0, 0, 1,
  ];
}

export function forwardKinematics(spec, q) {
  let T = makeTransform(null, 0, 0, 0.22);
  const origins = [];
  const axesWorld = [];
  for (let i = 0; i < spec.dof; i++) {
    const j = spec.joints[i];
    const v = q[i] || 0;
    origins.push([T[3], T[7], T[11]]);
    const ax = j.axis;
    const aw = [
      T[0] * ax[0] + T[1] * ax[1] + T[2] * ax[2],
      T[4] * ax[0] + T[5] * ax[1] + T[6] * ax[2],
      T[8] * ax[0] + T[9] * ax[1] + T[10] * ax[2],
    ];
    const an = Math.hypot(aw[0], aw[1], aw[2]) || 1;
    axesWorld.push([aw[0] / an, aw[1] / an, aw[2] / an]);

    if (j.kind === 'revolute') T = mul4(T, makeTransform(rotMatrix(ax, v)));
    else T = mul4(T, makeTransform(null, ax[0] * v, ax[1] * v, ax[2] * v));
    T = mul4(T, makeTransform(null, j.link_length, 0, 0));
  }
  const ee = [T[3], T[7], T[11]];
  // 3xDOF Linear Jacobian
  const J = [[], [], []];
  for (let i = 0; i < spec.dof; i++) {
    const j = spec.joints[i];
    const a = axesWorld[i];
    if (j.kind === 'revolute') {
      const dx = ee[0] - origins[i][0], dy = ee[1] - origins[i][1], dz = ee[2] - origins[i][2];
      J[0].push(a[1] * dz - a[2] * dy);
      J[1].push(a[2] * dx - a[0] * dz);
      J[2].push(a[0] * dy - a[1] * dx);
    } else {
      J[0].push(a[0]);
      J[1].push(a[1]);
      J[2].push(a[2]);
    }
  }
  return { T, ee, J };
}

function solve3x3(A, b) {
  const M = A.map((row, idx) => [...row, b[idx]]);
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    [M[col], M[piv]] = [M[piv], M[col]];
    const div = Math.abs(M[col][col]) < 1e-12 ? 1e-12 : M[col][col];
    for (let c = col; c < 4; c++) M[col][c] /= div;
    for (let r = 0; r < 3; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let c = col; c < 4; c++) M[r][c] -= f * M[col][c];
    }
  }
  return [M[0][3], M[1][3], M[2][3]];
}

function singularityMetrics(J) {
  // Eigenvalues of symmetric 3x3 J*J^T via Jacobi rotations
  const G = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const dof = J[0].length;
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      let s = 0;
      for (let k = 0; k < dof; k++) s += J[r][k] * J[c][k];
      G[r][c] = s;
    }
  }
  for (let it = 0; it < 20; it++) {
    for (let p = 0; p < 3; p++) {
      for (let q = p + 1; q < 3; q++) {
        if (Math.abs(G[p][q]) < 1e-10) continue;
        const tau = (G[q][q] - G[p][p]) / (2 * G[p][q]);
        const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t), s = t * c;
        const app = G[p][p], aqq = G[q][q], apq = G[p][q];
        G[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
        G[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
        G[p][q] = G[q][p] = 0;
        for (let k = 0; k < 3; k++) {
          if (k === p || k === q) continue;
          const gkp = G[k][p], gkq = G[k][q];
          G[k][p] = G[p][k] = c * gkp - s * gkq;
          G[k][q] = G[q][k] = s * gkp + c * gkq;
        }
      }
    }
  }
  const sv = [Math.sqrt(Math.max(0, G[0][0])), Math.sqrt(Math.max(0, G[1][1])), Math.sqrt(Math.max(0, G[2][2]))].sort((a, b) => b - a);
  const rank = sv.filter((v) => v > 1e-4).length;
  const minSv = sv[2];
  return {
    rank,
    condition_number: minSv <= 1e-4 ? null : sv[0] / minSv,
    is_singular: rank < 3,
    min_singular_value: minSv,
  };
}

export function solveIK(spec, targetXyz, qInit, mode = 'auto', elbowUp = true) {
  const [tx, ty, tz] = targetXyz;
  const isPlanar2R = spec.dof === 2 && spec.joints.every((j) => j.kind === 'revolute' && Math.abs(j.axis[2]) > 0.99);
  if (mode === 'auto' && isPlanar2R && Math.abs(tz - 0.22) <= 0.05) {
    const L1 = spec.joints[0].link_length, L2 = spec.joints[1].link_length;
    const c2 = (tx * tx + ty * ty - L1 * L1 - L2 * L2) / (2 * L1 * L2);
    if (c2 >= -1 && c2 <= 1) {
      const s2Mag = Math.sqrt(Math.max(0, 1 - c2 * c2));
      const s2 = elbowUp ? s2Mag : -s2Mag;
      const q2 = Math.atan2(s2, c2);
      const q1 = Math.atan2(ty, tx) - Math.atan2(L2 * s2, L1 + L2 * c2);
      if (q1 >= spec.joints[0].lower && q1 <= spec.joints[0].upper && q2 >= spec.joints[1].lower && q2 <= spec.joints[1].upper) {
        const fk = forwardKinematics(spec, [q1, q2]);
        const err = Math.hypot(tx - fk.ee[0], ty - fk.ee[1]);
        return { positions: [q1, q2], reachable: true, position_error: err, orientation_error: 0, iterations: 1 };
      }
    }
  }

  let q = qInit ? [...qInit] : new Array(spec.dof).fill(0);
  const lam2 = 0.04 * 0.04;
  for (let it = 0; it < 260; it++) {
    const { ee, J } = forwardKinematics(spec, q);
    const ex = tx - ee[0], ey = ty - ee[1], ez = tz - ee[2];
    const err = Math.hypot(ex, ey, ez);
    if (err <= 5e-4) return { positions: q, reachable: true, position_error: err, orientation_error: 0, iterations: it };

    const A = [[lam2, 0, 0], [0, lam2, 0], [0, 0, lam2]];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        for (let k = 0; k < spec.dof; k++) A[r][c] += J[r][k] * J[c][k];
      }
    }
    const y = solve3x3(A, [ex, ey, ez]);
    for (let k = 0; k < spec.dof; k++) {
      const dq = Math.max(-0.2, Math.min(0.2, J[0][k] * y[0] + J[1][k] * y[1] + J[2][k] * y[2]));
      q[k] = Math.max(spec.joints[k].lower, Math.min(spec.joints[k].upper, q[k] + 0.72 * dq));
    }
  }
  const finalErr = Math.hypot(tx - forwardKinematics(spec, q).ee[0], ty - forwardKinematics(spec, q).ee[1], tz - forwardKinematics(spec, q).ee[2]);
  return { positions: q, reachable: finalErr <= 0.012, position_error: finalErr, orientation_error: 0, iterations: 260 };
}

function dist(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}

export function generatePathLocal(spec, req) {
  const startQ = [...req.current_positions];
  const curEe = forwardKinematics(spec, startQ).ee;
  const tgt = req.target_xyz;
  const samples = req.samples;

  if (req.kind === 'line' || req.kind === 'circle') {
    const pts = [];
    for (let i = 0; i < samples; i++) {
      const tau = i / Math.max(1, samples - 1);
      if (req.kind === 'line') {
        const s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5;
        pts.push([curEe[0] + s * (tgt[0] - curEe[0]), curEe[1] + s * (tgt[1] - curEe[1]), curEe[2] + s * (tgt[2] - curEe[2])]);
      } else {
        const ang = tau * PI * 2;
        const u = req.radius * Math.cos(ang), v = req.radius * Math.sin(ang);
        if (req.plane === 'XY') pts.push([tgt[0] + u, tgt[1] + v, tgt[2]]);
        else if (req.plane === 'XZ') pts.push([tgt[0] + u, tgt[1], tgt[2] + v]);
        else pts.push([tgt[0], tgt[1] + u, tgt[2] + v]);
      }
    }
    let qCur = [...startQ];
    let maxErr = 0;
    const joint_waypoints = [];
    const xyz_path = [];
    for (const p of pts) {
      const ik = solveIK(spec, p, qCur, 'auto', true);
      qCur = ik.positions;
      const ach = forwardKinematics(spec, qCur).ee;
      maxErr = Math.max(maxErr, Math.hypot(p[0] - ach[0], p[1] - ach[1], p[2] - ach[2]));
      joint_waypoints.push(qCur);
      xyz_path.push(ach);
    }
    return {
      joint_waypoints,
      xyz_path,
      max_position_error: maxErr,
      all_reachable: maxErr <= 0.012,
      status: `${req.kind === 'line' ? 'Straight Line' : `Circle (${req.plane}, r=${req.radius.toFixed(2)}m)`}: max err ${(maxErr * 1000).toFixed(1)} mm`,
    };
  }

  const goalIk = solveIK(spec, tgt, startQ, 'auto', true);
  const goalQ = goalIk.positions;
  if (req.kind === 'quintic') {
    const joint_waypoints = [];
    const xyz_path = [];
    for (let i = 0; i < samples; i++) {
      const u = i / Math.max(1, samples - 1);
      const s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5;
      const q = startQ.map((a, k) => a + (goalQ[k] - a) * s);
      joint_waypoints.push(q);
      xyz_path.push(forwardKinematics(spec, q).ee);
    }
    return { joint_waypoints, xyz_path, max_position_error: goalIk.position_error, all_reachable: goalIk.reachable, status: `Quintic Joint Path (${samples} samples, C\u00B2 smooth)` };
  }

  // RRT / RRT* Tree Planning in Bounded Joint Space
  const nodes = [startQ];
  const parents = [-1];
  const costs = [0];
  let bestGoalIdx = -1;
  let bestCost = Infinity;
  const step = 0.32;
  for (let it = 0; it < 600; it++) {
    const sample = Math.random() < 0.25 ? [...goalQ] : spec.joints.map((j) => j.lower + Math.random() * (j.upper - j.lower));
    let nearestIdx = 0, nearestD = Infinity;
    for (let i = 0; i < nodes.length; i++) {
      const d = dist(nodes[i], sample);
      if (d < nearestD) { nearestD = d; nearestIdx = i; }
    }
    if (nearestD < 1e-6) continue;
    const scale = Math.min(step, nearestD) / nearestD;
    const cand = nodes[nearestIdx].map((v, k) => v + (sample[k] - v) * scale);
    let parentIdx = nearestIdx;
    let parentCost = costs[nearestIdx] + dist(nodes[nearestIdx], cand);
    if (req.kind === 'rrt_star') {
      for (let i = 0; i < nodes.length; i++) {
        const d = dist(nodes[i], cand);
        if (d <= 0.55 && costs[i] + d < parentCost) {
          parentIdx = i;
          parentCost = costs[i] + d;
        }
      }
    }
    nodes.push(cand);
    parents.push(parentIdx);
    costs.push(parentCost);
    const cIdx = nodes.length - 1;
    const dg = dist(cand, goalQ);
    if (dg <= step) {
      if (req.kind === 'rrt') {
        bestGoalIdx = cIdx;
        break;
      } else if (parentCost + dg < bestCost) {
        bestCost = parentCost + dg;
        bestGoalIdx = cIdx;
      }
    }
  }
  const raw = [];
  let curIdx = bestGoalIdx >= 0 ? bestGoalIdx : nodes.length - 1;
  while (curIdx >= 0) { raw.unshift(nodes[curIdx]); curIdx = parents[curIdx]; }
  raw.push(goalQ);

  const joint_waypoints = [];
  const xyz_path = [];
  for (let i = 0; i < samples; i++) {
    const s = (i / Math.max(1, samples - 1)) * (raw.length - 1);
    const i0 = Math.floor(s), i1 = Math.min(raw.length - 1, i0 + 1), f = s - i0;
    const q = raw[i0].map((v, k) => v * (1 - f) + raw[i1][k] * f);
    joint_waypoints.push(q);
    xyz_path.push(forwardKinematics(spec, q).ee);
  }
  return {
    joint_waypoints,
    xyz_path,
    max_position_error: goalIk.position_error,
    all_reachable: goalIk.reachable,
    status: `${req.kind === 'rrt_star' ? 'RRT*' : 'RRT'} Joint Planner: ${raw.length} nodes (${samples} samples)`,
  };
}

export function runControlExperimentLocal(spec, req) {
  const dof = spec.dof;
  const targets = req.target_trajectory && req.target_trajectory.length >= 2
    ? req.target_trajectory
    : Array.from({ length: 120 }, () => spec.joints.map((j, i) => Math.min(j.upper * 0.6, Math.max(j.lower * 0.6, i % 2 === 0 ? 0.65 : -0.55))));
  const steps = targets.length;
  const dt = 1 / 60;
  let q = req.target_trajectory ? [...targets[0]] : new Array(dof).fill(0);
  let qd = new Array(dof).fill(0);
  const integ = new Array(dof).fill(0);
  const prevErr = new Array(dof).fill(0);
  const filtD = new Array(dof).fill(0);

  const times = [], joint_errors = [], cartesian_errors = [], actual_positions = [];
  for (let s = 0; s < steps; s++) {
    const qRef = targets[s];
    actual_positions.push([...q]);
    let jeSq = 0;
    for (let j = 0; j < dof; j++) jeSq += (qRef[j] - q[j]) ** 2;
    joint_errors.push(Math.sqrt(jeSq));
    const eeRef = forwardKinematics(spec, qRef).ee;
    const eeAct = forwardKinematics(spec, q).ee;
    cartesian_errors.push(Math.hypot(eeRef[0] - eeAct[0], eeRef[1] - eeAct[1], eeRef[2] - eeAct[2]));
    times.push(s * dt);

    if (req.controller === 'Computed Torque') {
      const kp = Math.max(1, req.kp * 6), kd = Math.max(0.5, req.kd * 12);
      for (let j = 0; j < dof; j++) {
        const jnt = spec.joints[j];
        const inert = Math.max(0.25, jnt.mass * (jnt.link_length ** 2 + 0.04));
        const tau = Math.max(-jnt.max_force, Math.min(jnt.max_force, inert * (kp * (qRef[j] - q[j]) - kd * qd[j]) + 0.15 * qd[j]));
        const qdd = (tau - 0.15 * qd[j]) / inert;
        const maxV = jnt.max_velocity * req.speed_scale;
        qd[j] = Math.max(-maxV, Math.min(maxV, qd[j] + qdd * dt));
        q[j] = Math.max(jnt.lower, Math.min(jnt.upper, q[j] + qd[j] * dt));
      }
    } else {
      const ki = (req.controller === 'PI' || req.controller === 'PID') ? req.ki : 0;
      const kd = (req.controller === 'PD' || req.controller === 'PID') ? req.kd : 0;
      for (let j = 0; j < dof; j++) {
        const jnt = spec.joints[j];
        const e = qRef[j] - q[j];
        integ[j] = Math.max(-20, Math.min(20, integ[j] + e * dt));
        const d = s === 0 ? 0 : (e - prevErr[j]) / dt;
        filtD[j] = 0.15 * d + 0.85 * filtD[j];
        prevErr[j] = e;
        const u = req.kp * e + ki * integ[j] + kd * filtD[j];
        const maxV = jnt.max_velocity * req.speed_scale;
        qd[j] = Math.max(-maxV, Math.min(maxV, u));
        q[j] = Math.max(jnt.lower, Math.min(jnt.upper, q[j] + qd[j] * dt));
      }
    }
  }
  const rmsJ = Math.sqrt(joint_errors.reduce((a, v) => a + v * v, 0) / steps);
  const rmsC = Math.sqrt(cartesian_errors.reduce((a, v) => a + v * v, 0) / steps);
  return {
    controller: req.controller,
    times,
    joint_errors,
    cartesian_errors,
    target_positions: targets,
    actual_positions,
    rms_joint_error: rmsJ,
    max_joint_error: Math.max(...joint_errors),
    rms_cartesian_error: rmsC,
  };
}

export function sampleWorkspaceLocal(spec, count = 2000) {
  const points = [];
  for (let i = 0; i < count; i++) {
    const q = spec.joints.map((j) => j.lower + Math.random() * (j.upper - j.lower));
    points.push(forwardKinematics(spec, q).ee);
  }
  return points;
}

export function validateCustomSpec(raw) {
  const name = String(raw.name || '').trim();
  if (!name) throw new Error('Robot name must not be empty.');
  const rawJoints = Array.isArray(raw.joints) ? raw.joints : [];
  if (rawJoints.length < 1 || rawJoints.length > 12) {
    throw new Error('Robot must have between 1 and 12 joints.');
  }
  const seen = new Set();
  const joints = rawJoints.map((j, idx) => {
    const jName = String(j.name || `joint_${idx + 1}`).trim();
    if (!jName || seen.has(jName)) throw new Error(`Invalid or duplicate joint name: "${jName}".`);
    seen.add(jName);
    const kind = j.kind === 'prismatic' ? 'prismatic' : 'revolute';
    const ax = Array.isArray(j.axis) ? j.axis.map(Number) : [0, 0, 1];
    const axLen = Math.hypot(ax[0] || 0, ax[1] || 0, ax[2] || 0);
    if (!Number.isFinite(axLen) || axLen < 1e-6) throw new Error(`Joint "${jName}" needs a non-zero axis.`);
    const lower = Number(j.lower);
    const upper = Number(j.upper);
    const link_length = Number(j.link_length);
    const mass = Number(j.mass);
    const max_velocity = Number(j.max_velocity);
    const max_force = Number(j.max_force);
    if (![lower, upper, link_length, mass, max_velocity, max_force].every(Number.isFinite)) {
      throw new Error(`Joint "${jName}" contains invalid numeric values.`);
    }
    if (lower >= upper) throw new Error(`Joint "${jName}" lower limit must be < upper limit.`);
    if (link_length <= 0 || mass <= 0 || max_velocity <= 0 || max_force <= 0) {
      throw new Error(`Joint "${jName}" length, mass, max velocity, and max force must be > 0.`);
    }
    return {
      name: jName,
      kind,
      axis: [ax[0] / axLen, ax[1] / axLen, ax[2] / axLen],
      lower,
      upper,
      link_length,
      mass,
      max_velocity,
      max_force,
    };
  });
  const default_pose = joints.map((j, i) => {
    const pref = i === 0 ? 0.35 : i === 1 ? -0.85 : i === 2 ? 0.65 : 0.0;
    return Math.max(j.lower, Math.min(j.upper, pref));
  });
  return {
    name,
    description: String(raw.description || 'User-designed serial manipulator.'),
    dof: joints.length,
    has_dual_jaw_gripper: Boolean(raw.has_dual_jaw_gripper),
    joints,
    default_pose,
  };
}

export function gravityNormEstimate(spec, q) {
  let T = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.22, 0, 0, 0, 1];
  const axes = [];
  const jPos = [];
  const coms = [];
  for (let i = 0; i < spec.dof; i++) {
    const j = spec.joints[i];
    const v = q[i] || 0;
    const Rj = rotMatrix(j.axis, j.kind === 'revolute' ? v : 0);
    const disp = j.kind === 'prismatic' ? [j.axis[0] * v, j.axis[1] * v, j.axis[2] * v] : [0, 0, 0];
    T = mul4(T, [Rj[0], Rj[1], Rj[2], disp[0], Rj[3], Rj[4], Rj[5], disp[1], Rj[6], Rj[7], Rj[8], disp[2], 0, 0, 0, 1]);
    axes.push([
      T[0] * j.axis[0] + T[1] * j.axis[1] + T[2] * j.axis[2],
      T[4] * j.axis[0] + T[5] * j.axis[1] + T[6] * j.axis[2],
      T[8] * j.axis[0] + T[9] * j.axis[1] + T[10] * j.axis[2],
    ]);
    jPos.push([T[3], T[7], T[11]]);
    const com = [
      T[0] * (j.link_length * 0.5) + T[3],
      T[4] * (j.link_length * 0.5) + T[7],
      T[8] * (j.link_length * 0.5) + T[11],
    ];
    coms.push({ m: j.mass, p: com });
    T = mul4(T, [1, 0, 0, j.link_length, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  }
  let gSq = 0;
  for (let i = 0; i < spec.dof; i++) {
    const j = spec.joints[i];
    let tau = 0;
    for (let k = i; k < spec.dof; k++) {
      const fz = coms[k].m * 9.81;
      if (j.kind === 'prismatic') {
        tau += axes[i][2] * fz;
      } else {
        const rx = coms[k].p[0] - jPos[i][0];
        const ry = coms[k].p[1] - jPos[i][1];
        const rz = coms[k].p[2] - jPos[i][2];
        // z-component of (axis x r) * fz
        const jz = axes[i][0] * ry - axes[i][1] * rx;
        tau += jz * fz;
      }
    }
    gSq += tau * tau;
  }
  return Math.sqrt(gSq);
}

// ── 60 Hz Rigid-Body + Pinch-Grasp Physics World for Demo Block ───────────────
function mat4ToQuat(m) {
  const m00 = m[0], m01 = m[1], m02 = m[2];
  const m10 = m[4], m11 = m[5], m12 = m[6];
  const m20 = m[8], m21 = m[9], m22 = m[10];
  const tr = m00 + m11 + m22;
  let x, y, z, w;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1.0) * 2;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  const len = Math.hypot(x, y, z, w) || 1;
  return [x / len, y / len, z / len, w / len];
}

function qMul(a, b) {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

function qConj(q) {
  return [-q[0], -q[1], -q[2], q[3]];
}

function qSlerpUpright(q, alpha) {
  // Project yaw around Z so box rests flat on floor
  const yaw = Math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2]));
  const target = [0, 0, Math.sin(yaw * 0.5), Math.cos(yaw * 0.5)];
  const dot = q[0] * target[0] + q[1] * target[1] + q[2] * target[2] + q[3] * target[3];
  const sign = dot < 0 ? -1 : 1;
  const out = [
    q[0] + (target[0] * sign - q[0]) * alpha,
    q[1] + (target[1] * sign - q[1]) * alpha,
    q[2] + (target[2] * sign - q[2]) * alpha,
    q[3] + (target[3] * sign - q[3]) * alpha,
  ];
  const n = Math.hypot(...out) || 1;
  return out.map((v) => v / n);
}

export class CubePhysicsWorld {
  constructor() {
    this.reset();
  }

  reset() {
    this.pos = [0.48, -0.25, 0.045];
    this.vel = [0, 0, 0];
    this.quat = [0, 0, 0, 1];
    this.held = false;
    this.localOffset = [0.118, 0, 0];
    this.localQuat = [0, 0, 0, 1];
    this.lastPinch = null;
  }

  _fkMatrix4(spec, q) {
    let T = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.22, 0, 0, 0, 1];
    for (let i = 0; i < spec.dof; i++) {
      const j = spec.joints[i];
      const v = q[i] || 0;
      const Rj = rotMatrix(j.axis, j.kind === 'revolute' ? v : 0);
      const disp = j.kind === 'prismatic' ? [j.axis[0] * v, j.axis[1] * v, j.axis[2] * v] : [0, 0, 0];
      T = mul4(T, [Rj[0], Rj[1], Rj[2], disp[0], Rj[3], Rj[4], Rj[5], disp[1], Rj[6], Rj[7], Rj[8], disp[2], 0, 0, 0, 1]);
      T = mul4(T, [1, 0, 0, j.link_length, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    }
    return T;
  }

  step(spec, q, gripperOpening, dt = 1 / 60) {
    if (!spec) return this.getState();
    const T = this._fkMatrix4(spec, q);
    const px = T[0] * 0.118 + T[3];
    const py = T[4] * 0.118 + T[7];
    const pz = T[8] * 0.118 + T[11];
    const pinch = [px, py, pz];
    const pinchVel = this.lastPinch && dt > 1e-4
      ? [(px - this.lastPinch[0]) / dt, (py - this.lastPinch[1]) / dt, (pz - this.lastPinch[2]) / dt]
      : [0, 0, 0];
    this.lastPinch = pinch;

    const eeQuat = mat4ToQuat(T);
    const dx = this.pos[0] - px;
    const dy = this.pos[1] - py;
    const dz = this.pos[2] - pz;
    // Transform offset into EE local coordinates
    const lx = T[0] * (this.pos[0] - T[3]) + T[4] * (this.pos[1] - T[7]) + T[8] * (this.pos[2] - T[11]);
    const ly = T[1] * (this.pos[0] - T[3]) + T[5] * (this.pos[1] - T[7]) + T[9] * (this.pos[2] - T[11]);
    const lz = T[2] * (this.pos[0] - T[3]) + T[6] * (this.pos[1] - T[7]) + T[10] * (this.pos[2] - T[11]);
    const dist = Math.hypot(dx, dy, dz);

    const canHold = spec.has_dual_jaw_gripper && gripperOpening <= 0.45;
    const mustRelease = !spec.has_dual_jaw_gripper || gripperOpening >= 0.55;

    if (!this.held && canHold) {
      const inPocket = lx >= 0.030 && lx <= 0.215 && Math.abs(ly) <= 0.095 && Math.abs(lz) <= 0.095;
      if (dist <= 0.130 || inPocket) {
        this.held = true;
        this.localOffset = [
          Math.max(0.105, Math.min(0.145, lx)),
          Math.max(-0.015, Math.min(0.015, ly * 0.35)),
          Math.max(-0.015, Math.min(0.015, lz * 0.35)),
        ];
        this.localQuat = qMul(qConj(eeQuat), this.quat);
        this.vel = [0, 0, 0];
      }
    } else if (this.held && mustRelease) {
      this.held = false;
      this.vel = [pinchVel[0] * 0.4, pinchVel[1] * 0.4, pinchVel[2] * 0.4];
    }

    if (this.held) {
      const ox = this.localOffset[0], oy = this.localOffset[1], oz = this.localOffset[2];
      // Smoothly center cube inside the closed jaws
      this.localOffset[0] += (0.118 - ox) * 0.18;
      this.localOffset[1] += (0.0 - oy) * 0.25;
      this.localOffset[2] += (0.0 - oz) * 0.25;
      this.pos = [
        T[0] * ox + T[1] * oy + T[2] * oz + T[3],
        T[4] * ox + T[5] * oy + T[6] * oz + T[7],
        Math.max(0.045, T[8] * ox + T[9] * oy + T[10] * oz + T[11]),
      ];
      this.quat = qMul(eeQuat, this.localQuat);
      this.vel = [0, 0, 0];
    } else {
      // Unheld bump contact with closed gripper or wrist
      if (dist > 1e-5 && dist < 0.072) {
        const push = (0.072 - dist) * 0.55;
        this.pos[0] += (dx / dist) * push;
        this.pos[1] += (dy / dist) * push;
        this.vel[0] += (dx / dist) * 0.35;
        this.vel[1] += (dy / dist) * 0.35;
      }
      const sub = 4;
      const h = Math.min(0.05, dt) / sub;
      for (let s = 0; s < sub; s++) {
        this.vel[2] -= 9.81 * h;
        this.pos[0] += this.vel[0] * h;
        this.pos[1] += this.vel[1] * h;
        this.pos[2] += this.vel[2] * h;
        if (this.pos[2] <= 0.045) {
          this.pos[2] = 0.045;
          if (this.vel[2] < -0.15) this.vel[2] = -this.vel[2] * 0.12;
          else this.vel[2] = 0;
          this.vel[0] *= 0.84;
          this.vel[1] *= 0.84;
          this.quat = qSlerpUpright(this.quat, 0.24);
        }
      }
      // Keep inside visible table bounds
      this.pos[0] = Math.max(-2.2, Math.min(2.2, this.pos[0]));
      this.pos[1] = Math.max(-2.2, Math.min(2.2, this.pos[1]));
    }
    return this.getState();
  }

  getState() {
    return [
      {
        position: [...this.pos],
        orientation_xyzw: [...this.quat],
        half_extents: [0.045, 0.045, 0.045],
        color: [0.95, 0.48, 0.12],
        held: this.held,
      },
    ];
  }
}

export function parseAndValidateAiLocal(text, spec) {
  const cleaned = text.trim().toLowerCase();
  if (cleaned.includes('reset') || cleaned.includes('zero')) return { command: { action: 'reset' }, source: 'client_validator' };
  if (cleaned.includes('open') && cleaned.includes('grip')) {
    if (!spec.has_dual_jaw_gripper) throw new Error('The selected robot has no gripper.');
    return { command: { action: 'gripper', state: 'open' }, source: 'client_validator' };
  }
  if (cleaned.includes('close') && cleaned.includes('grip')) {
    if (!spec.has_dual_jaw_gripper) throw new Error('The selected robot has no gripper.');
    return { command: { action: 'gripper', state: 'closed' }, source: 'client_validator' };
  }
  const m = cleaned.match(/(?:joint|j)\s*(\d+)\s*(?:to|at|=)?\s*([-+]?\d+(?:\.\d+)?)\s*(deg|degree|degrees|rad|radian|radians|mm|millimetre|millimetres|m|metre|metres)?/);
  if (!m) throw new Error("Unsupported command. Try 'Set joint 2 to -45 degrees', 'open gripper', or 'reset'.");
  const jNum = parseInt(m[1], 10);
  if (jNum < 1 || jNum > spec.dof) throw new Error(`Joint number must be between 1 and ${spec.dof}.`);
  const idx = jNum - 1;
  const joint = spec.joints[idx];
  const rawVal = parseFloat(m[2]);
  const unit = m[3] || 'degrees';
  let val = rawVal;
  if (joint.kind === 'revolute') {
    if (unit.startsWith('mm') || unit === 'm' || unit.startsWith('met')) throw new Error('Revolute joints require degrees or radians.');
    if (unit.startsWith('deg')) val = rawVal * PI / 180;
  } else {
    if (unit.startsWith('deg') || unit.startsWith('rad')) throw new Error('Prismatic joints require metres or millimetres.');
    if (unit.startsWith('mm') || unit.startsWith('mill')) val = rawVal / 1000;
  }
  if (val < joint.lower || val > joint.upper) throw new Error(`Requested value is outside ${joint.name}'s joint limits.`);
  return { command: { action: 'set_joint', joint: idx, value: val }, source: 'client_validator' };
}

export function singularityFromSpec(spec, q) {
  const { J } = forwardKinematics(spec, q);
  return singularityMetrics(J);
}
