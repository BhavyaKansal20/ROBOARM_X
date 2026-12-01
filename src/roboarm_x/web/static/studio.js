import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  PRESET_SPECS,
  makeCustomSpec,
  validateCustomSpec,
  solveIK,
  generatePathLocal,
  runControlExperimentLocal,
  sampleWorkspaceLocal,
  parseAndValidateAiLocal,
  singularityFromSpec,
  gravityNormEstimate,
  CubePhysicsWorld,
} from './robotics_engine.js';

const SESSION_ID = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2));
let hasPythonBackend = null; // null = probe once, true = FastAPI+PyBullet, false = Pure WebGL Static Engine
const localPhysics = new CubePhysicsWorld();
let cubeHeld = false;

async function detectBackend() {
  if (hasPythonBackend !== null) return hasPythonBackend;
  try {
    const r = await fetch('./api/health', { headers: { 'X-Session-Id': SESSION_ID } });
    if (r.ok) {
      const text = (await r.text()).trim();
      if (text.startsWith('{')) {
        const d = JSON.parse(text);
        hasPythonBackend = Boolean(d && d.status === 'ok');
        return hasPythonBackend;
      }
    }
  } catch (_) {}
  hasPythonBackend = false;
  return false;
}

function localApiDispatch(path, body) {
  if (path === '/api/robots/select') {
    let spec;
    if (body.custom_spec) {
      spec = validateCustomSpec(body.custom_spec);
    } else if (body.preset === 'Custom N-DOF') {
      spec = makeCustomSpec(body.custom_dof || 5);
    } else {
      spec = PRESET_SPECS[body.preset] || PRESET_SPECS['Industrial 6-DOF'];
    }
    localPhysics.reset();
    return {
      spec,
      positions: [...spec.default_pose],
      gripper_opening: spec.has_dual_jaw_gripper ? 1.0 : 0.0,
      demo_objects: localPhysics.getState(),
      backend: 'webgl-static',
    };
  }
  if (path === '/api/physics/sync') {
    const s = activeSpec ? singularityFromSpec(activeSpec, body.targets) : null;
    const gNorm = activeSpec ? gravityNormEstimate(activeSpec, body.targets) : null;
    const gripOpenVal = body.gripper_open ? 1.0 : 0.0;
    const objs = activeSpec ? localPhysics.step(activeSpec, body.targets, gripOpenVal, 1 / 60) : localPhysics.getState();
    return {
      positions: [...body.targets],
      gripper_opening: gripOpenVal,
      demo_objects: objs,
      fk: { singularity: s },
      gravity_norm: gNorm,
    };
  }
  if (path === '/api/physics/reset_block') {
    localPhysics.reset();
    return { demo_objects: localPhysics.getState() };
  }
  if (path === '/api/ik') {
    return solveIK(activeSpec, body.target_xyz, body.initial_positions, body.mode, body.elbow_up);
  }
  if (path === '/api/path') {
    return generatePathLocal(activeSpec, body);
  }
  if (path === '/api/control/experiment') {
    return runControlExperimentLocal(activeSpec, body);
  }
  if (path === '/api/workspace') {
    return { points: sampleWorkspaceLocal(activeSpec, 2000) };
  }
  if (path === '/api/ai/command') {
    return parseAndValidateAiLocal(body.text, activeSpec);
  }
  throw new Error(`Unsupported local endpoint: ${path}`);
}

async function api(path, body = null) {
  const useBackend = await detectBackend();
  if (!useBackend) {
    return localApiDispatch(path, body || {});
  }
  const rel = path.startsWith('/') ? `.${path}` : path;
  const opts = {
    method: body === null ? 'GET' : 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Session-Id': SESSION_ID },
  };
  if (body !== null) opts.body = JSON.stringify(body);
  const res = await fetch(rel, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

// ── State ─────────────────────────────────────────────────────────────────────
let activeSpec = null;
let previewTargets = [];
let actualPositions = [];
let previewGripperOpen = true;
let gripperOpening = 1.0;
let liveSync = true;
let estopActive = false;
let recording = false;

let actionSteps = [];
let selectedActionIdx = 0;
let playbackQueue = [];
let playbackRunning = false;

let syncInFlight = false;
let syncPending = false;
let lastCtrlResult = null;
let lastPlannedJointPath = null;
let workspaceVisible = false;

// ── Three.js Scene Setup (+Z Up Matching PyBullet & Kinematics) ───────────────
const canvasHost = document.getElementById('canvasHost');
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x05070b, 1.0);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
canvasHost.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1.33, 0.04, 24);
camera.up.set(0, 0, 1);
camera.position.set(1.208, -1.331, 0.944);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.12;
controls.target.set(0.27, -0.04, 0.30);
controls.minDistance = 0.45;
controls.maxDistance = 4.5;
controls.maxPolarAngle = Math.PI * 0.56;
controls.update();

// Studio Lighting (Matching _MESH_FS three-point robotics rig)
scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.95));
const keyLight = new THREE.DirectionalLight(0xf6f9ff, 2.25);
keyLight.position.set(2.4, -2.2, 3.8);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0x73adff, 0.90);
fillLight.position.set(-2.6, 2.0, 1.6);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xa6ccff, 0.60);
rimLight.position.set(0.2, 2.8, 1.2);
scene.add(rimLight);

// Exact Perspective Anti-Aliased Shader Grid Matching gl_viewport.py (_GRID_VS / _GRID_FS)
const gridMaterial = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  side: THREE.DoubleSide,
  vertexShader: `
    varying vec3 vWorld;
    void main() {
      vec4 world = modelMatrix * vec4(position, 1.0);
      vWorld = world.xyz;
      gl_Position = projectionMatrix * viewMatrix * world;
    }
  `,
  fragmentShader: `
    varying vec3 vWorld;
    float gridFactor(vec2 coord, float spacing, float widthPx) {
      vec2 scaled = coord / spacing;
      vec2 grid = abs(fract(scaled - 0.5) - 0.5) / max(fwidth(scaled), vec2(1e-5));
      float line = min(grid.x, grid.y);
      return 1.0 - min(line / widthPx, 1.0);
    }
    void main() {
      float r = length(vWorld.xy);
      float horizonFade = 1.0 - smoothstep(1.6, 4.6, r);
      if (horizonFade <= 0.002) discard;

      float major = gridFactor(vWorld.xy, 0.18, 1.45);
      float minor = gridFactor(vWorld.xy, 0.045, 1.0) * 0.22;

      float shadow = smoothstep(0.08, 0.30, r);
      vec3 lineCol = vec3(0.84, 0.88, 0.94);
      float alpha = max(major * 0.80, minor * 0.38) * horizonFade * mix(0.28, 1.0, shadow);

      vec2 axisD = abs(vWorld.xy) / max(fwidth(vWorld.xy), vec2(1e-5));
      if (axisD.y < 1.5 && vWorld.x >= 0.0 && vWorld.x < 1.8) {
        lineCol = mix(lineCol, vec3(0.98, 0.32, 0.34), 0.72);
        alpha = max(alpha, 0.84 * horizonFade);
      } else if (axisD.x < 1.5 && vWorld.y >= 0.0 && vWorld.y < 1.8) {
        lineCol = mix(lineCol, vec3(0.24, 0.90, 0.52), 0.72);
        alpha = max(alpha, 0.84 * horizonFade);
      }

      if (alpha <= 0.003) discard;
      gl_FragColor = vec4(lineCol, alpha);
    }
  `,
});
const gridMain = new THREE.Mesh(new THREE.PlaneGeometry(11, 11), gridMaterial);
gridMain.position.z = 0.0;
scene.add(gridMain);

// Materials (Signature Cobalt Blue, Pearl White, Gunmetal, Silver)
const matBlue = new THREE.MeshStandardMaterial({ color: 0x1978f5, roughness: 0.34, metalness: 0.16 });
const matBlueDeep = new THREE.MeshStandardMaterial({ color: 0x1056b5, roughness: 0.38, metalness: 0.22 });
const matWhite = new THREE.MeshStandardMaterial({ color: 0xe9eef6, roughness: 0.38, metalness: 0.08 });
const matSilver = new THREE.MeshStandardMaterial({ color: 0xa4b0bf, roughness: 0.25, metalness: 0.72 });
const matGunmetal = new THREE.MeshStandardMaterial({ color: 0x262d38, roughness: 0.45, metalness: 0.55 });
const matGhost = new THREE.MeshStandardMaterial({
  color: 0x38bdf8, transparent: true, opacity: 0.26, depthWrite: false, roughness: 0.4,
});

// Dynamic Robot & Overlays Groups
const robotGroup = new THREE.Group();
const ghostGroup = new THREE.Group();
scene.add(robotGroup);
scene.add(ghostGroup);

let linkGroups = [];
let ghostLinkGroups = [];
let gripperRig = null;

// Signature Machined Two-Tone Amber + Gunmetal-Band Pickup Cube (mesh_factory.py)
const demoCube = new THREE.Group();
const cubeBodyMesh = new THREE.Mesh(
  new THREE.BoxGeometry(0.09, 0.09, 0.09),
  new THREE.MeshStandardMaterial({ color: 0xf28522, roughness: 0.34, metalness: 0.14 })
);
const cubeBandMesh = new THREE.Mesh(
  new THREE.BoxGeometry(0.0912, 0.0912, 0.015),
  new THREE.MeshStandardMaterial({ color: 0x242a34, roughness: 0.45, metalness: 0.40 })
);
demoCube.add(cubeBodyMesh, cubeBandMesh);
demoCube.position.set(0.48, -0.25, 0.045);
scene.add(demoCube);

const ikSphere = new THREE.Mesh(
  new THREE.SphereGeometry(0.025, 20, 16),
  new THREE.MeshStandardMaterial({ color: 0x22e39a, emissive: 0x0f5132, roughness: 0.25 })
);
ikSphere.visible = false;
scene.add(ikSphere);

function makeAxisTriad(length = 0.38) {
  const geom = new THREE.BufferGeometry();
  const verts = new Float32Array([
    0, 0, 0, length, 0, 0,
    0, 0, 0, 0, length, 0,
    0, 0, 0, 0, 0, length,
  ]);
  const cols = new Float32Array([
    1.0, 0.28, 0.32, 1.0, 0.28, 0.32,
    0.24, 0.92, 0.48, 0.24, 0.92, 0.48,
    0.26, 0.62, 1.0, 0.26, 0.62, 1.0,
  ]);
  geom.setAttribute('position', new THREE.BufferAttribute(verts, 3));
  geom.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  return new THREE.LineSegments(geom, new THREE.LineBasicMaterial({ vertexColors: true }));
}

const baseAxes = makeAxisTriad(0.42);
baseAxes.position.set(0, 0, 0.005);
const eeAxes = makeAxisTriad(0.15);
scene.add(baseAxes);
scene.add(eeAxes);

function setLinePoints(obj, points) {
  if (obj.geometry) obj.geometry.dispose();
  obj.geometry = new THREE.BufferGeometry().setFromPoints(points.length ? points : [new THREE.Vector3(), new THREE.Vector3()]);
}

const dropLine = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0x4cc2ff, transparent: true, opacity: 0.88 })
);
scene.add(dropLine);

const groundCrosshair = new THREE.LineSegments(
  new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(-0.04, 0, 0.003), new THREE.Vector3(0.04, 0, 0.003),
    new THREE.Vector3(0, -0.04, 0.003), new THREE.Vector3(0, 0.04, 0.003),
  ]),
  new THREE.LineBasicMaterial({ color: 0x52e0ff, transparent: true, opacity: 0.95 })
);
scene.add(groundCrosshair);

const trailPoints = [];
const trailLine = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0x38bdf8 })
);
trailLine.visible = false;
scene.add(trailLine);

const pathLine = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0x22e39a })
);
pathLine.visible = false;
scene.add(pathLine);

const wsPoints = new THREE.Points(
  new THREE.BufferGeometry(),
  new THREE.PointsMaterial({ color: 0x5aa8ff, size: 0.015, transparent: true, opacity: 0.55 })
);
wsPoints.visible = false;
scene.add(wsPoints);

let showTrail = true;
let showGhost = true;

// ── Procedural 3D Robot Mesh Builder ─────────────────────────────────────────
function createSpurGearMesh(pitchR = 0.0205, thickness = 0.010, teeth = 14, phase = 0) {
  const shape = new THREE.Shape();
  const rOuter = pitchR * 1.18;
  const rRoot = pitchR * 0.81;
  const step = (Math.PI * 2) / teeth;
  for (let k = 0; k < teeth; k++) {
    const a0 = phase + k * step;
    const pts = [
      [a0 + 0.00 * step, rRoot],
      [a0 + 0.16 * step, rRoot],
      [a0 + 0.24 * step, rOuter],
      [a0 + 0.46 * step, rOuter],
      [a0 + 0.54 * step, rRoot],
      [a0 + 0.85 * step, rRoot],
    ];
    pts.forEach(([a, r], idx) => {
      const x = r * Math.cos(a);
      const y = r * Math.sin(a);
      if (k === 0 && idx === 0) shape.moveTo(x, y);
      else shape.lineTo(x, y);
    });
  }
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, { depth: thickness, bevelEnabled: false });
  geo.translate(0, 0, -thickness * 0.5);
  const mesh = new THREE.Mesh(geo, matWhite);
  const hub = new THREE.Mesh(new THREE.CylinderGeometry(pitchR * 0.42, pitchR * 0.42, thickness + 0.004, 18), matSilver);
  hub.rotation.x = Math.PI / 2;
  mesh.add(hub);
  const bolt = new THREE.Mesh(new THREE.CylinderGeometry(pitchR * 0.20, pitchR * 0.20, thickness + 0.007, 12), matGunmetal);
  bolt.rotation.x = Math.PI / 2;
  mesh.add(bolt);
  return mesh;
}

function createCurvedJawMesh(sideSign) {
  const s = sideSign;
  const shape = new THREE.Shape();
  const pts = [
    [-0.008, -0.006 * s],
    [0.032, 0.012 * s],
    [0.072, 0.016 * s],
    [0.112, 0.006 * s],
    [0.120, -0.005 * s],
    [0.106, -0.013 * s],
    [0.074, -0.002 * s],
    [0.038, -0.003 * s],
    [0.008, -0.014 * s],
  ];
  shape.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) shape.lineTo(pts[i][0], pts[i][1]);
  shape.closePath();
  const geo = new THREE.ExtrudeGeometry(shape, { depth: 0.016, bevelEnabled: false });
  geo.translate(0, 0, -0.008);
  const jaw = new THREE.Mesh(geo, matWhite);
  const linkBar = new THREE.Mesh(new THREE.BoxGeometry(0.062, 0.006, 0.024), matSilver);
  linkBar.position.set(0.025, 0.010 * s, 0);
  jaw.add(linkBar);
  return jaw;
}

function buildBasePedestal(targetGroup, overrideMat = null) {
  const mWhite = overrideMat || matWhite;
  const mBlue = overrideMat || matBlue;
  const mSilver = overrideMat || matSilver;
  const mDark = overrideMat || matGunmetal;

  const rim = new THREE.Mesh(new THREE.CylinderGeometry(0.112, 0.112, 0.008, 36), mDark);
  rim.rotation.x = Math.PI / 2;
  rim.position.z = 0.004;
  targetGroup.add(rim);

  const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.106, 0.108, 0.020, 36), mWhite);
  flange.rotation.x = Math.PI / 2;
  flange.position.z = 0.018;
  targetGroup.add(flange);

  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.088, 0.088, 0.066, 36), mWhite);
  body.rotation.x = Math.PI / 2;
  body.position.z = 0.060;
  targetGroup.add(body);

  if (!overrideMat) {
    for (let i = 0; i < 10; i++) {
      const a = (i / 10) * Math.PI * 2;
      const bolt = new THREE.Mesh(new THREE.CylinderGeometry(0.0055, 0.0055, 0.010, 10), mDark);
      bolt.rotation.x = Math.PI / 2;
      bolt.position.set(0.097 * Math.cos(a), 0.097 * Math.sin(a), 0.028);
      targetGroup.add(bolt);
    }
  }

  const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.083, 0.088, 0.010, 36), mSilver);
  collar.rotation.x = Math.PI / 2;
  collar.position.z = 0.095;
  targetGroup.add(collar);

  const turret = new THREE.Mesh(new THREE.CylinderGeometry(0.078, 0.082, 0.065, 36), mBlue);
  turret.rotation.x = Math.PI / 2;
  turret.position.z = 0.128;
  targetGroup.add(turret);

  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.052, 0.060, 28), mSilver);
  neck.rotation.x = Math.PI / 2;
  neck.position.z = 0.190;
  targetGroup.add(neck);
}

function buildRobotVisuals(spec) {
  robotGroup.clear();
  ghostGroup.clear();
  linkGroups = [];
  ghostLinkGroups = [];
  gripperRig = null;

  buildBasePedestal(robotGroup);
  buildBasePedestal(ghostGroup, matGhost);

  spec.joints.forEach((joint, idx) => {
    const L = joint.link_length;
    const taper = spec.dof > 1 ? 1.0 - 0.48 * (idx / (spec.dof - 1)) : 0.9;
    const hubR = Math.max(0.024, 0.048 * taper);
    const hubW = Math.max(0.044, 0.088 * taper);

    const makeLink = (isGhost) => {
      const g = new THREE.Group();
      const mB = isGhost ? matGhost : matBlue;
      const mW = isGhost ? matGhost : matWhite;
      const mS = isGhost ? matGhost : matSilver;
      const mD = isGhost ? matGhost : matGunmetal;

      const axisVec = new THREE.Vector3(...joint.axis).normalize();
      const qAxis = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), axisVec);

      const drum = new THREE.Mesh(new THREE.CylinderGeometry(hubR, hubR, hubW, 28), mB);
      drum.quaternion.copy(qAxis);
      g.add(drum);

      const cap = new THREE.Mesh(new THREE.CylinderGeometry(hubR * 0.64, hubR * 0.64, hubW + 0.006, 24), mS);
      cap.quaternion.copy(qAxis);
      g.add(cap);

      const axle = new THREE.Mesh(new THREE.CylinderGeometry(hubR * 0.34, hubR * 0.34, hubW + 0.011, 16), mD);
      axle.quaternion.copy(qAxis);
      g.add(axle);

      if (joint.kind === 'prismatic') {
        const sleeveLen = Math.min(L * 0.42, 0.12);
        const sleeve = new THREE.Mesh(new THREE.BoxGeometry(sleeveLen, hubR * 1.4, hubR * 1.4), mB);
        sleeve.position.x = sleeveLen * 0.5;
        g.add(sleeve);

        const rodLen = Math.max(0.02, L - sleeveLen * 0.5);
        const rod = new THREE.Mesh(new THREE.CylinderGeometry(hubR * 0.36, hubR * 0.38, rodLen, 20), mS);
        rod.rotation.z = Math.PI / 2;
        rod.position.x = sleeveLen * 0.5 + rodLen * 0.5;
        g.add(rod);
      } else {
        const w0 = Math.max(0.036, 0.078 * taper);
        const beam = new THREE.Mesh(new THREE.BoxGeometry(Math.max(0.02, L - 0.008), w0, w0 * 0.92), mB);
        beam.position.x = L * 0.5;
        g.add(beam);

        if (!isGhost && L > 0.095) {
          const inlay = new THREE.Mesh(new THREE.BoxGeometry(L * 0.58, w0 * 1.04, w0 * 0.44), mW);
          inlay.position.x = L * 0.5;
          g.add(inlay);
          const stripe = new THREE.Mesh(new THREE.BoxGeometry(L * 0.42, w0 * 1.07, w0 * 0.14), matBlueDeep);
          stripe.position.x = L * 0.5;
          g.add(stripe);
        }
        const collar = new THREE.Mesh(new THREE.CylinderGeometry(w0 * 0.46, w0 * 0.46, 0.016, 24), mS);
        collar.rotation.z = Math.PI / 2;
        collar.position.x = Math.max(0.008, L - 0.008);
        g.add(collar);
      }

      if (idx === spec.dof - 1) {
        const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.038, 0.018, 28), mW);
        flange.rotation.z = Math.PI / 2;
        flange.position.x = L + 0.009;
        g.add(flange);
      }
      return g;
    };

    const lg = makeLink(false);
    robotGroup.add(lg);
    linkGroups.push(lg);

    const gg = makeLink(true);
    ghostGroup.add(gg);
    ghostLinkGroups.push(gg);
  });

  if (spec.has_dual_jaw_gripper) {
    const root = new THREE.Group();
    const yoke = new THREE.Mesh(new THREE.BoxGeometry(0.024, 0.076, 0.030), matWhite);
    yoke.position.set(0.030, 0, 0);
    root.add(yoke);
    const carrier = new THREE.Mesh(new THREE.BoxGeometry(0.044, 0.056, 0.014), matSilver);
    carrier.position.set(0.048, 0, 0);
    root.add(carrier);

    const gearOff = 0.0205;
    const gearLeft = createSpurGearMesh(gearOff, 0.010, 14, 0);
    gearLeft.position.set(0.052, -gearOff, 0);
    root.add(gearLeft);

    const gearRight = createSpurGearMesh(gearOff, 0.010, 14, Math.PI / 14);
    gearRight.position.set(0.052, +gearOff, 0);
    root.add(gearRight);

    const jawLeft = createCurvedJawMesh(-1);
    jawLeft.position.set(0.052, -gearOff, 0);
    root.add(jawLeft);

    const jawRight = createCurvedJawMesh(+1);
    jawRight.position.set(0.052, +gearOff, 0);
    root.add(jawRight);

    robotGroup.add(root);
    gripperRig = { root, gearLeft, gearRight, jawLeft, jawRight };
  }
}

// ── Client-Side Instant FK (Zero Hand Lag!) ───────────────────────────────────
function computeLocalFK(spec, q) {
  let mat = new THREE.Matrix4().makeTranslation(0, 0, 0.22);
  const linkMats = [];
  for (let i = 0; i < spec.dof; i++) {
    const j = spec.joints[i];
    const v = q[i] || 0;
    const axis = new THREE.Vector3(...j.axis).normalize();
    const motion = new THREE.Matrix4();
    if (j.kind === 'revolute') {
      motion.makeRotationAxis(axis, v);
    } else {
      motion.makeTranslation(axis.x * v, axis.y * v, axis.z * v);
    }
    mat = mat.clone().multiply(motion);
    linkMats.push(mat.clone());
    mat = mat.clone().multiply(new THREE.Matrix4().makeTranslation(j.link_length, 0, 0));
  }
  return { linkMats, eeMat: mat };
}

function applyPoseToGroup(groups, spec, q, isMain = true) {
  if (!spec || groups.length !== spec.dof) return null;
  const { linkMats, eeMat } = computeLocalFK(spec, q);
  for (let i = 0; i < spec.dof; i++) {
    groups[i].matrixAutoUpdate = false;
    groups[i].matrix.copy(linkMats[i]);
  }
  if (isMain) {
    if (gripperRig) {
      gripperRig.root.matrixAutoUpdate = false;
      gripperRig.root.matrix.copy(eeMat);
      const gAng = -0.14 + 0.56 * gripperOpening;
      const jAng = -0.08 + 0.44 * gripperOpening;
      gripperRig.gearLeft.rotation.z = -gAng;
      gripperRig.gearRight.rotation.z = +gAng;
      gripperRig.jawLeft.rotation.z = -jAng;
      gripperRig.jawRight.rotation.z = +jAng;
    }
    eeAxes.matrixAutoUpdate = false;
    eeAxes.matrix.copy(eeMat);

    const eePos = new THREE.Vector3().setFromMatrixPosition(eeMat);
    setLinePoints(dropLine, [eePos, new THREE.Vector3(eePos.x, eePos.y, 0.002)]);
    groundCrosshair.position.set(eePos.x, eePos.y, 0.0);

    if (showTrail) {
      if (!trailPoints.length || eePos.distanceTo(trailPoints[trailPoints.length - 1]) > 0.01) {
        trailPoints.push(eePos.clone());
        if (trailPoints.length > 180) trailPoints.shift();
        if (trailPoints.length >= 2) {
          trailLine.visible = true;
          setLinePoints(trailLine, trailPoints);
        }
      }
    }
    updateFkDisplay(eeMat, eePos);
  }
  return eeMat;
}

function updateFkDisplay(eeMat, eePos) {
  document.getElementById('fkSummary').textContent =
    `EE: X ${eePos.x >= 0 ? '+' : ''}${eePos.x.toFixed(3)} m  Y ${eePos.y >= 0 ? '+' : ''}${eePos.y.toFixed(3)} m  Z ${eePos.z >= 0 ? '+' : ''}${eePos.z.toFixed(3)} m`;
  const el = eeMat.elements; // column-major
  const grid = document.getElementById('fkMatrixGrid');
  grid.innerHTML = '';
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const val = el[c * 4 + r];
      const cell = document.createElement('span');
      cell.textContent = (val >= 0 ? '+' : '') + val.toFixed(3);
      grid.appendChild(cell);
    }
  }
}

// ── UI Sliders & Controls ─────────────────────────────────────────────────────
function friendlyJointLabel(spec, idx) {
  if (spec.name === 'Industrial 6-DOF' && idx < 6) {
    return ['TORSO', 'SHOULDER', 'ELBOW', 'WRIST ROT.', 'WRIST BEND.', 'FLANGE'][idx];
  }
  return spec.joints[idx].name.replace(/_/g, ' ').toUpperCase();
}

function formatJointValue(joint, radOrM) {
  if (joint.kind === 'revolute') return `${(radOrM * 180 / Math.PI).toFixed(1)}\u00B0`;
  return `${(radOrM * 1000).toFixed(1)} mm`;
}

function formatShortJointValue(joint, radOrM) {
  if (joint.kind === 'revolute') return `${Math.round(radOrM * 180 / Math.PI)}\u00B0`;
  return `${Math.round(radOrM * 1000)}mm`;
}

function buildSliders(spec) {
  const host = document.getElementById('jointSliders');
  host.innerHTML = '';
  spec.joints.forEach((joint, idx) => {
    const row = document.createElement('div');
    row.className = 'joint-row';

    const top = document.createElement('div');
    top.className = 'joint-row-top';
    const nameEl = document.createElement('span');
    nameEl.className = 'joint-name';
    nameEl.textContent = friendlyJointLabel(spec, idx);
    const valEl = document.createElement('span');
    valEl.className = 'joint-val';
    valEl.id = `jval-${idx}`;
    valEl.textContent = formatJointValue(joint, previewTargets[idx]);
    const zeroBtn = document.createElement('button');
    zeroBtn.className = 'joint-zero';
    zeroBtn.textContent = '0';
    zeroBtn.onclick = () => {
      const z = Math.max(joint.lower, Math.min(joint.upper, 0));
      setJointTargetAt(idx, z);
    };
    top.append(nameEl, valEl, zeroBtn);

    const slider = document.createElement('input');
    slider.type = 'range';
    slider.className = 'joint-slider';
    slider.id = `jslider-${idx}`;
    if (joint.kind === 'revolute') {
      slider.min = String(Math.round(joint.lower * 180 / Math.PI * 2));
      slider.max = String(Math.round(joint.upper * 180 / Math.PI * 2));
      slider.value = String(Math.round(previewTargets[idx] * 180 / Math.PI * 2));
    } else {
      slider.min = String(Math.round(joint.lower * 1000));
      slider.max = String(Math.round(joint.upper * 1000));
      slider.value = String(Math.round(previewTargets[idx] * 1000));
    }
    slider.addEventListener('input', () => {
      stopPlayback();
      const raw = Number(slider.value);
      const val = joint.kind === 'revolute' ? (raw / 2) * Math.PI / 180 : raw / 1000;
      setJointTargetAt(idx, val, false);
    });
    slider.addEventListener('change', () => {
      if (recording) document.getElementById('addActionBtn').click();
    });

    const lim = document.createElement('div');
    lim.className = 'joint-limits';
    const lo = joint.kind === 'revolute' ? `${Math.round(joint.lower * 180 / Math.PI)}\u00B0` : `${Math.round(joint.lower * 1000)}`;
    const hi = joint.kind === 'revolute' ? `${Math.round(joint.upper * 180 / Math.PI)}\u00B0` : `${Math.round(joint.upper * 1000)}mm`;
    lim.innerHTML = `<span>${lo}</span><span>${hi}</span>`;

    row.append(top, slider, lim);
    host.appendChild(row);
  });

  document.getElementById('gripOpenBtn').disabled = !spec.has_dual_jaw_gripper;
  document.getElementById('gripCloseBtn').disabled = !spec.has_dual_jaw_gripper;
}

function syncSlidersFromArray(arr) {
  if (!activeSpec) return;
  activeSpec.joints.forEach((joint, idx) => {
    const val = arr[idx] ?? 0;
    const slider = document.getElementById(`jslider-${idx}`);
    const lbl = document.getElementById(`jval-${idx}`);
    if (slider) {
      slider.value = joint.kind === 'revolute'
        ? String(Math.round(val * 180 / Math.PI * 2))
        : String(Math.round(val * 1000));
    }
    if (lbl) lbl.textContent = formatJointValue(joint, val);
  });
}

function setJointTargetAt(idx, value, updateSlider = true) {
  const j = activeSpec.joints[idx];
  const clamped = Math.max(j.lower, Math.min(j.upper, value));
  previewTargets[idx] = clamped;
  if (updateSlider) syncSlidersFromArray(previewTargets);
  else {
    const lbl = document.getElementById(`jval-${idx}`);
    if (lbl) lbl.textContent = formatJointValue(j, clamped);
  }
  if (liveSync && !estopActive) {
    actualPositions[idx] = clamped;
    requestPhysicsSync(false);
  }
}

function updateTelemetryText() {
  if (!activeSpec) return;
  const parts = activeSpec.joints.map((j, idx) => {
    const v = actualPositions[idx] || 0;
    return j.kind === 'revolute'
      ? `J${idx + 1}: ${(v * 180 / Math.PI >= 0 ? '+' : '')}${(v * 180 / Math.PI).toFixed(1)}\u00B0`
      : `J${idx + 1}: ${(v * 1000).toFixed(1)}mm`;
  });
  if (parts.length > 3) {
    const mid = Math.ceil(parts.length / 2);
    document.getElementById('telemetryReadout').innerHTML = `${parts.slice(0, mid).join(' &nbsp; ')}<br/>${parts.slice(mid).join(' &nbsp; ')}`;
  } else {
    document.getElementById('telemetryReadout').textContent = parts.join('   ');
  }
}

function applyDemoObjects(demoObjects) {
  if (demoObjects && demoObjects.length > 0) {
    const obj = demoObjects[0];
    demoCube.position.set(...obj.position);
    demoCube.quaternion.set(...obj.orientation_xyzw);
    const heldNow = Boolean(obj.held);
    if (heldNow !== cubeHeld) {
      cubeHeld = heldNow;
      refreshModeBadge();
    }
    refreshStatusLabel();
  }
}

function refreshStatusLabel() {
  const st = document.getElementById('backendStatus');
  if (!st) return;
  if (estopActive) {
    st.textContent = '\u25CF E-STOP';
    st.classList.add('estop');
    return;
  }
  st.classList.remove('estop');
  st.textContent = hasPythonBackend ? '\u25CF PyBullet Live' : '\u25CF WebGL Live';
}

// ── PyBullet Sync (Throttled Coalesced Async) ─────────────────────────────────
async function requestPhysicsSync(direct = false, steps = 4) {
  if (syncInFlight) {
    syncPending = true;
    return;
  }
  syncInFlight = true;
  try {
    const res = await api('/api/physics/sync', {
      targets: previewTargets,
      gripper_open: previewGripperOpen,
      direct,
      steps,
      estop: estopActive,
    });
    if (!liveSync || estopActive) {
      actualPositions = res.positions;
    }
    gripperOpening = res.gripper_opening;
    applyDemoObjects(res.demo_objects);
    if (res.fk?.singularity) {
      const s = res.fk.singularity;
      const cond = s.condition_number === null ? '\u221E (SINGULAR)' : s.condition_number.toFixed(2);
      document.getElementById('singularityReadout').textContent =
        `Rank: ${s.rank}/3 | Cond #: ${cond} | \u03C3_min: ${s.min_singular_value.toFixed(4)}`;
    }
    if (res.gravity_norm !== null && res.gravity_norm !== undefined) {
      document.getElementById('gravityReadout').textContent =
        `${hasPythonBackend ? 'PyBullet' : 'Analytical'} Gravity Comp ||g(q)||: ${res.gravity_norm.toFixed(2)} N\u00B7m`;
    }
  } catch (e) {
    // Non-fatal sync jitter
  } finally {
    syncInFlight = false;
    if (syncPending) {
      syncPending = false;
      requestPhysicsSync(false);
    }
  }
}

// ── Actions Sequencer ─────────────────────────────────────────────────────────
function renderActions() {
  const host = document.getElementById('actionsList');
  host.innerHTML = '';
  actionSteps.forEach((step, idx) => {
    const card = document.createElement('div');
    card.className = 'action-card'
      + (idx === selectedActionIdx ? ' selected' : '')
      + (step._playing ? ' playing' : '');

    const top = document.createElement('div');
    top.className = 'action-card-top';
    top.innerHTML = `<span>${step.label.toUpperCase()}</span>`;
    const delBtn = document.createElement('button');
    delBtn.className = 'action-del';
    delBtn.textContent = '\u00D7';
    delBtn.onclick = (e) => {
      e.stopPropagation();
      if (actionSteps.length <= 1) return;
      actionSteps.splice(idx, 1);
      selectedActionIdx = Math.min(selectedActionIdx, actionSteps.length - 1);
      renderActions();
    };
    top.appendChild(delBtn);

    const body = document.createElement('div');
    body.className = 'action-card-body';

    if (step.kind === 'wait') {
      const w = document.createElement('div');
      w.style.cssText = 'color:#f5b942;font-weight:700;font-size:11px;';
      w.textContent = 'HOLD POSITION / DWELL';
      body.appendChild(w);
    } else {
      const vals = document.createElement('div');
      vals.className = 'action-vals';
      activeSpec.joints.forEach((j, ji) => {
        vals.innerHTML += `<span class="k">${friendlyJointLabel(activeSpec, ji)}</span><span class="v">${formatShortJointValue(j, step.targets[ji] ?? 0)}</span>`;
      });
      if (activeSpec.has_dual_jaw_gripper) {
        vals.innerHTML += `<span class="k">GRIP</span><span class="v" style="color:${step.gripper_open ? '#4cc2ff' : '#cbd5e1'}">${step.gripper_open ? 'OPEN' : 'CLOSED'}</span>`;
      }
      body.appendChild(vals);
    }

    const durBox = document.createElement('div');
    durBox.className = 'dur-box';
    const durLbl = document.createElement('span');
    durLbl.innerHTML = 'TRANSITION<br/>DURATION';
    const durIn = document.createElement('input');
    durIn.type = 'number';
    durIn.min = '50';
    durIn.max = '15000';
    durIn.step = '100';
    durIn.value = String(step.duration_ms);
    durIn.onclick = (e) => e.stopPropagation();
    durIn.onchange = () => {
      step.duration_ms = Math.max(50, Math.min(15000, Number(durIn.value) || 1000));
    };
    const durUnit = document.createElement('span');
    durUnit.textContent = 'in ms.';
    durBox.append(durLbl, durIn, durUnit);

    body.appendChild(durBox);
    card.append(top, body);
    card.onclick = () => {
      selectedActionIdx = idx;
      if (step.kind === 'pose') {
        previewTargets = [...step.targets];
        setGripperState(step.gripper_open, false);
        syncSlidersFromArray(previewTargets);
        if (liveSync && !estopActive) {
          actualPositions = [...previewTargets];
          requestPhysicsSync(false);
        }
      }
      renderActions();
    };
    host.appendChild(card);
  });
}

function quinticBlend(u) {
  return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5;
}

let playbackTotalFrames = 0;

function enqueueSequenceExecution() {
  if (estopActive || !actionSteps.length) return;
  playbackQueue = [];
  let cur = [...actualPositions];
  let curGrip = previewGripperOpen;
  actionSteps.forEach((step, sIdx) => {
    const frames = Math.max(4, Math.round(step.duration_ms / 16.666));
    if (step.kind === 'wait') {
      for (let f = 0; f < frames; f++) {
        playbackQueue.push({ targets: [...cur], gripper_open: curGrip, stepIndex: sIdx });
      }
    } else {
      for (let f = 0; f < frames; f++) {
        const s = quinticBlend((f + 1) / frames);
        const q = cur.map((a, j) => a + (step.targets[j] - a) * s);
        playbackQueue.push({ targets: q, gripper_open: step.gripper_open, stepIndex: sIdx });
      }
      cur = [...step.targets];
      curGrip = step.gripper_open;
    }
  });
  playbackTotalFrames = playbackQueue.length;
  playbackRunning = playbackQueue.length > 0;
  updatePlaybackUi();
}

function stopPlayback() {
  playbackQueue = [];
  playbackTotalFrames = 0;
  playbackRunning = false;
  actionSteps.forEach((s) => { s._playing = false; });
  const fill = document.getElementById('seqProgressFill');
  if (fill) fill.style.width = '0%';
  updatePlaybackUi();
  renderActions();
}

function updatePlaybackUi() {
  const btn = document.getElementById('executeSeqBtn');
  btn.textContent = playbackRunning ? 'STOP SEQUENCE' : 'EXECUTE';
  btn.classList.toggle('running', playbackRunning);
  refreshModeBadge();
}

function refreshModeBadge() {
  const badge = document.getElementById('modeBadge');
  badge.classList.remove('recording', 'playing', 'holding');
  if (estopActive) {
    badge.textContent = '\u25CF E-STOP LATCHED';
    badge.classList.add('recording');
  } else if (recording) {
    badge.textContent = 'RECORDING MOTION';
    badge.classList.add('recording');
  } else if (playbackRunning) {
    badge.textContent = cubeHeld ? '\u25CF EXECUTING \u2022 HOLDING BOX' : '\u25CF EXECUTING SEQUENCE';
    badge.classList.add('playing');
  } else if (cubeHeld) {
    badge.textContent = '\u25CF LIVE \u2022 HOLDING BOX';
    badge.classList.add('holding');
  } else {
    badge.textContent = 'LIVE PHYSICS';
  }
}

function setGripperState(opened, syncBackend = true) {
  previewGripperOpen = Boolean(opened);
  gripperOpening = previewGripperOpen ? 1.0 : 0.0;
  document.getElementById('gripOpenBtn').classList.toggle('active', previewGripperOpen);
  document.getElementById('gripCloseBtn').classList.toggle('active', !previewGripperOpen);
  if (syncBackend && liveSync && !estopActive) requestPhysicsSync(false);
}

// ── Robot Loading & Selection ─────────────────────────────────────────────────
async function loadRobot(preset, customDof = 5, customSpec = null) {
  stopPlayback();
  const payload = customSpec
    ? { preset: 'Custom N-DOF', custom_dof: customSpec.joints.length, custom_spec: customSpec }
    : { preset, custom_dof: customDof };
  const res = await api('/api/robots/select', payload);
  activeSpec = res.spec;
  previewTargets = [...res.positions];
  actualPositions = [...res.positions];
  trailPoints.length = 0;
  trailLine.visible = false;
  pathLine.visible = false;
  ikSphere.visible = false;
  wsPoints.visible = false;
  workspaceVisible = false;
  lastPlannedJointPath = null;

  buildRobotVisuals(activeSpec);
  setGripperState(activeSpec.has_dual_jaw_gripper, false);
  buildSliders(activeSpec);
  applyDemoObjects(res.demo_objects);

  actionSteps = [{
    kind: 'pose',
    label: 'ORIGIN',
    targets: [...previewTargets],
    gripper_open: false,
    duration_ms: 1000,
  }];
  selectedActionIdx = 0;
  renderActions();

  document.getElementById('activeRobotTitle').textContent = `${activeSpec.name} \u2022 ${activeSpec.dof} AXES`;
  document.getElementById('elbowUpCheck').style.display = activeSpec.dof === 2 ? 'inline-flex' : 'none';
  refreshStatusLabel();
  const sing = singularityFromSpec(activeSpec, actualPositions);
  if (sing) {
    const cond = sing.condition_number === null ? '\u221E (SINGULAR)' : sing.condition_number.toFixed(2);
    document.getElementById('singularityReadout').textContent =
      `Rank: ${sing.rank}/3 | Cond #: ${cond} | \u03C3_min: ${sing.min_singular_value.toFixed(4)}`;
  }
  const gNorm = gravityNormEstimate(activeSpec, actualPositions);
  document.getElementById('gravityReadout').textContent =
    `${hasPythonBackend ? 'PyBullet' : 'Analytical'} Gravity Comp ||g(q)||: ${gNorm.toFixed(2)} N\u00B7m`;

  const { eeMat } = computeLocalFK(activeSpec, actualPositions);
  const p = new THREE.Vector3().setFromMatrixPosition(eeMat);
  document.getElementById('ikX').value = p.x.toFixed(3);
  document.getElementById('ikY').value = p.y.toFixed(3);
  document.getElementById('ikZ').value = p.z.toFixed(3);
  drawControlChart(null);
}

// ── Control Lab Canvas Plotter (Times New Roman) ──────────────────────────────
function drawControlChart(res) {
  const canvas = document.getElementById('ctrlChartCanvas');
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = '#0a0e15';
  ctx.fillRect(0, 0, w, h);

  const drawSubplot = (yTop, boxH, title, series) => {
    const padL = 38, padR = 12, padT = yTop + 18, padB = yTop + boxH - 18;
    const pw = w - padL - padR;
    const ph = padB - padT;
    ctx.fillStyle = '#0d131d';
    ctx.fillRect(padL, padT, pw, ph);
    ctx.strokeStyle = '#253042';
    ctx.strokeRect(padL, padT, pw, ph);

    ctx.fillStyle = '#e5edf7';
    ctx.font = 'bold 11px "Times New Roman", serif';
    ctx.textAlign = 'center';
    ctx.fillText(title, padL + pw / 2, yTop + 13);

    if (!series || !series.length || !series[0].vals.length) {
      ctx.fillStyle = '#64748b';
      ctx.font = '11px "Times New Roman", serif';
      ctx.fillText('Click RUN & PLOT to simulate', padL + pw / 2, padT + ph / 2);
      return;
    }

    let minY = Infinity, maxY = -Infinity;
    series.forEach((s) => s.vals.forEach((v) => {
      if (v < minY) minY = v;
      if (v > maxY) maxY = v;
    }));
    if (Math.abs(maxY - minY) < 1e-6) { maxY += 1; minY -= 1; }

    // Grid & Y labels
    ctx.strokeStyle = '#1b2434';
    ctx.fillStyle = '#8a98ad';
    ctx.font = '10px "Times New Roman", serif';
    ctx.textAlign = 'right';
    for (let g = 0; g <= 2; g++) {
      const frac = g / 2;
      const py = padB - frac * ph;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + pw, py);
      ctx.stroke();
      const val = minY + frac * (maxY - minY);
      ctx.fillText(val.toFixed(1), padL - 4, py + 3);
    }

    series.forEach((s) => {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.dash ? 1.4 : 1.8;
      ctx.setLineDash(s.dash ? [4, 3] : []);
      ctx.beginPath();
      s.vals.forEach((v, idx) => {
        const px = padL + (idx / Math.max(1, s.vals.length - 1)) * pw;
        const py = padB - ((v - minY) / (maxY - minY)) * ph;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    });
    ctx.setLineDash([]);

    // Legend
    let lx = padL + pw - 6;
    ctx.textAlign = 'right';
    ctx.font = '10px "Times New Roman", serif';
    series.slice().reverse().forEach((s) => {
      ctx.fillStyle = s.color;
      ctx.fillText(s.label, lx, padT + 11);
      lx -= ctx.measureText(s.label).width + 10;
    });
  };

  if (!res) {
    drawSubplot(2, 110, 'Tracking Error vs Time', null);
    drawSubplot(118, 110, 'Joint Response', null);
    return;
  }

  const jIdx = activeSpec && activeSpec.dof > 1 ? 1 : 0;
  const scale = activeSpec && activeSpec.joints[jIdx].kind === 'revolute' ? 180 / Math.PI : 1000;
  drawSubplot(2, 110, `${res.controller} Tracking Error`, [
    { label: 'Joint ||e|| (rad)', vals: res.joint_errors, color: '#38bdf8' },
    { label: 'EE ||e|| (m)', vals: res.cartesian_errors, color: '#22c55e' },
  ]);
  drawSubplot(118, 110, `Joint ${jIdx + 1} Tracking`, [
    { label: 'Reference', vals: res.target_positions.map((r) => r[jIdx] * scale), color: '#f59e0b', dash: true },
    { label: 'Actual', vals: res.actual_positions.map((r) => r[jIdx] * scale), color: '#3b82f6' },
  ]);
}

// ── Event Wiring ──────────────────────────────────────────────────────────────
document.querySelectorAll('.nav-btn').forEach((btn) => {
  btn.onclick = () => {
    const p = btn.dataset.page;
    document.querySelectorAll('.nav-btn').forEach((b) => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.page').forEach((pg) => pg.classList.toggle('active', pg.id === `page-${p}`));
    if (p === 'home') resizeRenderer();
  };
});

document.querySelectorAll('[data-jump-home]').forEach((btn) => {
  btn.onclick = () => document.querySelector('.nav-btn[data-page="home"]').click();
});

document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.onclick = () => {
    const t = btn.dataset.tab;
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.tab-pane').forEach((pn) => pn.classList.toggle('active', pn.id === `tab-${t}`));
  };
});

document.getElementById('robotSelector').onchange = (e) => {
  const val = e.target.value;
  const dofEl = document.getElementById('customDofInput');
  dofEl.classList.toggle('hidden', val !== 'Custom N-DOF');
  loadRobot(val, Number(dofEl.value) || 5);
};
document.getElementById('customDofInput').onchange = (e) => {
  if (document.getElementById('robotSelector').value === 'Custom N-DOF') {
    loadRobot('Custom N-DOF', Number(e.target.value) || 5);
  }
};

document.getElementById('homePoseBtn').onclick = () => {
  if (estopActive || !activeSpec) return;
  stopPlayback();
  previewTargets = [...activeSpec.default_pose];
  actualPositions = [...previewTargets];
  setGripperState(activeSpec.has_dual_jaw_gripper, false);
  syncSlidersFromArray(previewTargets);
  requestPhysicsSync(false);
};

document.getElementById('zeroPoseBtn').onclick = () => {
  if (estopActive || !activeSpec) return;
  stopPlayback();
  previewTargets = new Array(activeSpec.dof).fill(0);
  actualPositions = [...previewTargets];
  setGripperState(false, false);
  syncSlidersFromArray(previewTargets);
  requestPhysicsSync(false);
};

document.getElementById('estopBtn').onclick = () => {
  estopActive = !estopActive;
  if (estopActive) stopPlayback();
  const btn = document.getElementById('estopBtn');
  btn.textContent = estopActive ? 'RESUME' : 'E-STOP';
  btn.classList.toggle('estop-active', estopActive);
  refreshStatusLabel();
  refreshModeBadge();
  requestPhysicsSync(false);
};

document.getElementById('liveSyncCheck').onchange = (e) => {
  liveSync = e.target.checked;
  if (liveSync && !estopActive) {
    actualPositions = [...previewTargets];
    requestPhysicsSync(false);
  }
};
document.getElementById('gripOpenBtn').onclick = () => {
  setGripperState(true);
  if (recording) document.getElementById('addActionBtn').click();
};
document.getElementById('gripCloseBtn').onclick = () => {
  setGripperState(false);
  if (recording) document.getElementById('addActionBtn').click();
};
document.getElementById('updateActionBtn').onclick = () => {
  if (selectedActionIdx >= 0 && selectedActionIdx < actionSteps.length && actionSteps[selectedActionIdx].kind === 'pose') {
    actionSteps[selectedActionIdx].targets = [...previewTargets];
    actionSteps[selectedActionIdx].gripper_open = previewGripperOpen;
    renderActions();
  }
  if (!estopActive) {
    actualPositions = [...previewTargets];
    requestPhysicsSync(true, 6);
  }
};

document.getElementById('recBtn').onclick = () => {
  recording = !recording;
  document.getElementById('recBtn').classList.toggle('active', recording);
  document.getElementById('viewportFrame').classList.toggle('recording', recording);
  document.getElementById('previewBox').classList.toggle('recording', recording);
  refreshModeBadge();
};
document.getElementById('addActionBtn').onclick = () => {
  actionSteps.push({
    kind: 'pose',
    label: `ACTION ${actionSteps.length}`,
    targets: [...previewTargets],
    gripper_open: previewGripperOpen,
    duration_ms: 1000,
  });
  selectedActionIdx = actionSteps.length - 1;
  renderActions();
};
document.getElementById('addWaitBtn').onclick = () => {
  actionSteps.push({
    kind: 'wait',
    label: `WAIT ${actionSteps.length}`,
    targets: [...previewTargets],
    gripper_open: previewGripperOpen,
    duration_ms: 600,
  });
  selectedActionIdx = actionSteps.length - 1;
  renderActions();
};
document.getElementById('clearSeqBtn').onclick = () => {
  actionSteps = actionSteps.slice(0, 1);
  selectedActionIdx = 0;
  renderActions();
};
document.getElementById('pickDemoBtn').onclick = async () => {
  if (estopActive || !activeSpec) return;
  stopPlayback();
  const c = demoCube.position;
  const tx = Number(c.x.toFixed(3));
  const ty = Number(c.y.toFixed(3));
  const cz = Math.max(0.045, c.z);
  const placeX = tx > 0.1 ? 0.36 : 0.48;
  const placeY = ty < 0.0 ? 0.28 : -0.25;

  const solvePose = async (xyz, seed) => {
    const r = await api('/api/ik', {
      target_xyz: xyz,
      initial_positions: seed,
      mode: 'dls',
      elbow_up: true,
    });
    return r.positions;
  };

  try {
    const qApproach = await solvePose([tx - 0.04, ty, cz + 0.24], actualPositions);
    const qGrasp = await solvePose([tx - 0.055, ty, cz + 0.105], qApproach);
    const qLift = await solvePose([tx - 0.04, ty, cz + 0.34], qGrasp);
    const qCarry = await solvePose([placeX, placeY, 0.30], qLift);
    const qPlace = await solvePose([placeX - 0.02, placeY, 0.15], qCarry);
    const qHome = [...activeSpec.default_pose];

    actionSteps = [
      { kind: 'pose', label: 'ORIGIN (OPEN)', targets: [...actualPositions], gripper_open: true, duration_ms: 450 },
      { kind: 'pose', label: 'APPROACH CUBE', targets: qApproach, gripper_open: true, duration_ms: 850 },
      { kind: 'pose', label: 'LOWER TO CUBE', targets: qGrasp, gripper_open: true, duration_ms: 850 },
      { kind: 'pose', label: 'GRASP BOX', targets: qGrasp, gripper_open: false, duration_ms: 550 },
      { kind: 'pose', label: 'LIFT BOX', targets: qLift, gripper_open: false, duration_ms: 900 },
      { kind: 'pose', label: 'CARRY ACROSS', targets: qCarry, gripper_open: false, duration_ms: 1100 },
      { kind: 'pose', label: 'LOWER TO TABLE', targets: qPlace, gripper_open: false, duration_ms: 850 },
      { kind: 'pose', label: 'RELEASE BOX', targets: qPlace, gripper_open: true, duration_ms: 550 },
      { kind: 'pose', label: 'RETURN HOME', targets: qHome, gripper_open: true, duration_ms: 950 },
    ];
    selectedActionIdx = 0;
    renderActions();
    enqueueSequenceExecution();
  } catch (err) {
    document.getElementById('aiStatus').textContent = `Pick demo skipped: ${err.message}`;
  }
};
document.getElementById('executeSeqBtn').onclick = () => {
  if (playbackRunning) stopPlayback();
  else enqueueSequenceExecution();
};

document.getElementById('saveSeqBtn').onclick = () => {
  const blob = new Blob([JSON.stringify({ robot_name: activeSpec.name, dof: activeSpec.dof, steps: actionSteps }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${activeSpec.name.toLowerCase().replace(/\s+/g, '_')}_sequence.json`;
  a.click();
};
document.getElementById('loadSeqBtn').onclick = () => document.getElementById('loadSeqFile').click();
document.getElementById('loadSeqFile').onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text());
    if (Number(parsed.dof) !== activeSpec.dof) throw new Error(`Sequence DOF (${parsed.dof}) != active robot (${activeSpec.dof})`);
    actionSteps = parsed.steps;
    selectedActionIdx = 0;
    renderActions();
  } catch (err) {
    alert(err.message);
  }
};

// Camera Presets, Nudges & Scene Toggles (Exact gl_viewport.py match)
function setCameraPreset(preset) {
  if (preset === 'iso') { camera.position.set(1.208, -1.331, 0.944); controls.target.set(0.27, -0.04, 0.30); }
  else if (preset === 'front') { camera.position.set(1.85, 0.0, 0.68); controls.target.set(0.22, 0, 0.34); }
  else if (preset === 'side') { camera.position.set(0.24, -1.70, 0.68); controls.target.set(0.24, 0, 0.34); }
  else if (preset === 'top') { camera.position.set(0.24, -0.02, 1.95); controls.target.set(0.24, 0, 0.15); }
  controls.update();
}
document.querySelectorAll('[data-preset]').forEach((b) => { b.onclick = () => setCameraPreset(b.dataset.preset); });
document.querySelectorAll('[data-nudge]').forEach((b) => {
  b.onclick = () => {
    const offset = camera.position.clone().sub(controls.target);
    const dir = b.dataset.nudge;
    if (dir === 'left' || dir === 'right') {
      offset.applyAxisAngle(new THREE.Vector3(0, 0, 1), dir === 'left' ? -0.25 : 0.25);
    } else {
      const right = new THREE.Vector3().crossVectors(offset, new THREE.Vector3(0, 0, 1)).normalize();
      offset.applyAxisAngle(right, dir === 'up' ? -0.18 : 0.18);
    }
    camera.position.copy(controls.target).add(offset);
    controls.update();
  };
});

document.getElementById('toggleGridBtn').onclick = (e) => {
  gridMain.visible = !gridMain.visible;
  e.target.classList.toggle('active', gridMain.visible);
};
document.getElementById('toggleAxesBtn').onclick = (e) => {
  const vis = !baseAxes.visible;
  baseAxes.visible = eeAxes.visible = groundCrosshair.visible = vis;
  e.target.classList.toggle('active', vis);
};
document.getElementById('toggleTrailBtn').onclick = (e) => {
  showTrail = !showTrail;
  trailLine.visible = showTrail && trailPoints.length >= 2;
  e.target.classList.toggle('active', showTrail);
};
document.getElementById('toggleGhostBtn').onclick = (e) => {
  showGhost = !showGhost;
  ghostGroup.visible = showGhost;
  e.target.classList.toggle('active', showGhost);
};
document.getElementById('resetCubeBtn').onclick = async () => {
  trailPoints.length = 0;
  trailLine.visible = false;
  cubeHeld = false;
  const res = await api('/api/physics/reset_block', {});
  applyDemoObjects(res.demo_objects);
};

// ── IK & Path Lab Actions ─────────────────────────────────────────────────────
async function solveCurrentIk() {
  const xyz = [Number(document.getElementById('ikX').value), Number(document.getElementById('ikY').value), Number(document.getElementById('ikZ').value)];
  const res = await api('/api/ik', {
    target_xyz: xyz,
    initial_positions: actualPositions,
    mode: document.getElementById('ikMode').value,
    elbow_up: document.getElementById('elbowUpCheck').checked,
  });
  ikSphere.visible = true;
  ikSphere.position.set(...xyz);
  ikSphere.material.color.setHex(res.reachable ? 0x22e39a : 0xf4585d);

  const st = document.getElementById('ikReachStatus');
  st.style.color = res.reachable ? '#22d39b' : '#f4585d';
  st.textContent = res.reachable
    ? `\u25CF REACHABLE (err ${(res.position_error * 1000).toFixed(2)} mm)`
    : `\u25CF OUT OF WORKSPACE / CLAMPED (err ${(res.position_error * 1000).toFixed(1)} mm)`;

  stopPlayback();
  previewTargets = [...res.positions];
  syncSlidersFromArray(previewTargets);
  if (!estopActive) {
    actualPositions = [...previewTargets];
    requestPhysicsSync(true, 6);
  }
}

document.getElementById('solveIkBtn').onclick = solveCurrentIk;
document.getElementById('useEeBtn').onclick = () => {
  const { eeMat } = computeLocalFK(activeSpec, actualPositions);
  const p = new THREE.Vector3().setFromMatrixPosition(eeMat);
  document.getElementById('ikX').value = p.x.toFixed(3);
  document.getElementById('ikY').value = p.y.toFixed(3);
  document.getElementById('ikZ').value = p.z.toFixed(3);
};
document.getElementById('cubeTargetBtn').onclick = () => {
  const c = demoCube.position;
  document.getElementById('ikX').value = (c.x - 0.055).toFixed(3);
  document.getElementById('ikY').value = c.y.toFixed(3);
  document.getElementById('ikZ').value = (Math.max(0.045, c.z) + 0.105).toFixed(3);
  solveCurrentIk();
};
['ikX', 'ikY', 'ikZ'].forEach((id) => {
  document.getElementById(id).addEventListener('change', () => {
    if (document.getElementById('liveTrackCheck').checked) solveCurrentIk();
  });
});

// Click 3D Plane to Pick IK Target
const raycaster = new THREE.Raycaster();
renderer.domElement.addEventListener('pointerdown', (e) => {
  if (!document.getElementById('clickSceneCheck').checked) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(
    ((e.clientX - rect.left) / rect.width) * 2 - 1,
    -((e.clientY - rect.top) / rect.height) * 2 + 1
  );
  raycaster.setFromCamera(ndc, camera);
  const zPlane = Number(document.getElementById('ikZ').value) || 0.24;
  const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -zPlane);
  const hit = new THREE.Vector3();
  if (raycaster.ray.intersectPlane(plane, hit)) {
    document.getElementById('ikX').value = hit.x.toFixed(3);
    document.getElementById('ikY').value = hit.y.toFixed(3);
    solveCurrentIk();
  }
});

async function buildPath() {
  const res = await api('/api/path', {
    kind: document.getElementById('pathKind').value,
    current_positions: actualPositions,
    target_xyz: [Number(document.getElementById('ikX').value), Number(document.getElementById('ikY').value), Number(document.getElementById('ikZ').value)],
    radius: Number(document.getElementById('pathRadius').value),
    plane: document.getElementById('pathPlane').value,
    duration_s: Number(document.getElementById('pathDuration').value),
    samples: Number(document.getElementById('pathSamples').value),
  });
  document.getElementById('pathStatus').textContent = res.status;
  lastPlannedJointPath = res.joint_waypoints;
  pathLine.visible = res.xyz_path.length >= 2;
  setLinePoints(pathLine, res.xyz_path.map((p) => new THREE.Vector3(...p)));
  return res;
}

document.getElementById('previewPathBtn').onclick = () => buildPath().catch((e) => { document.getElementById('pathStatus').textContent = e.message; });
document.getElementById('runPathBtn').onclick = async () => {
  try {
    const res = await buildPath();
    if (estopActive || !res.joint_waypoints.length) return;
    stopPlayback();
    const totalFrames = Math.max(12, Math.round(Number(document.getElementById('pathDuration').value) * 60));
    const wp = res.joint_waypoints;
    for (let f = 0; f < totalFrames; f++) {
      const s = (f / Math.max(1, totalFrames - 1)) * (wp.length - 1);
      const i0 = Math.floor(s), i1 = Math.min(wp.length - 1, i0 + 1), frac = s - i0;
      const q = wp[i0].map((v, j) => v * (1 - frac) + wp[i1][j] * frac);
      playbackQueue.push({ targets: q, gripper_open: previewGripperOpen, stepIndex: null });
    }
    playbackRunning = true;
    updatePlaybackUi();
  } catch (e) {
    document.getElementById('pathStatus').textContent = e.message;
  }
};
document.getElementById('pathToActionsBtn').onclick = async () => {
  try {
    const res = await buildPath();
    const wp = res.joint_waypoints;
    const count = Math.min(8, wp.length);
    const dur = Math.max(150, Math.round((Number(document.getElementById('pathDuration').value) * 1000) / Math.max(1, count - 1)));
    for (let k = 1; k < count; k++) {
      const idx = Math.round((k / (count - 1)) * (wp.length - 1));
      actionSteps.push({
        kind: 'pose',
        label: `ACTION ${actionSteps.length}`,
        targets: [...wp[idx]],
        gripper_open: previewGripperOpen,
        duration_ms: dur,
      });
    }
    renderActions();
  } catch (e) {
    document.getElementById('pathStatus').textContent = e.message;
  }
};

// ── Control Lab Actions ───────────────────────────────────────────────────────
document.getElementById('runCtrlBtn').onclick = async () => {
  const usePath = document.getElementById('ctrlSource').value === 'path' && lastPlannedJointPath;
  const res = await api('/api/control/experiment', {
    controller: document.getElementById('ctrlKind').value,
    kp: Number(document.getElementById('ctrlKp').value),
    ki: Number(document.getElementById('ctrlKi').value),
    kd: Number(document.getElementById('ctrlKd').value),
    speed_scale: Number(document.getElementById('ctrlSpeed').value),
    target_trajectory: usePath ? lastPlannedJointPath : null,
  });
  lastCtrlResult = res;
  document.getElementById('ctrlMetrics').textContent =
    `${res.controller}: RMS Joint Err ${res.rms_joint_error.toFixed(4)} rad | RMS Cart Err ${(res.rms_cartesian_error * 1000).toFixed(2)} mm`;
  drawControlChart(res);
  if (!estopActive && res.actual_positions.length) {
    previewTargets = [...res.actual_positions[res.actual_positions.length - 1]];
    actualPositions = [...previewTargets];
    syncSlidersFromArray(previewTargets);
    requestPhysicsSync(false);
  }
};

document.getElementById('exportCsvBtn').onclick = () => {
  if (!lastCtrlResult) return alert('Run a controller experiment first.');
  const rows = ['time_s,joint_error_rad,cartesian_error_m'];
  lastCtrlResult.times.forEach((t, i) => rows.push(`${t.toFixed(5)},${lastCtrlResult.joint_errors[i].toFixed(6)},${lastCtrlResult.cartesian_errors[i].toFixed(6)}`));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.join('\n')], { type: 'text/csv' }));
  a.download = 'tracking_log.csv';
  a.click();
};

document.getElementById('workspaceBtn').onclick = async () => {
  workspaceVisible = !workspaceVisible;
  if (workspaceVisible) {
    const res = await api('/api/workspace', {});
    setLinePoints(wsPoints, res.points.map((p) => new THREE.Vector3(...p)));
  }
  wsPoints.visible = workspaceVisible;
  document.getElementById('workspaceBtn').classList.toggle('active', workspaceVisible);
};

// ── AI Safety Copilot ─────────────────────────────────────────────────────────
async function submitAiCommand() {
  const input = document.getElementById('aiInput');
  const status = document.getElementById('aiStatus');
  const txt = input.value.trim();
  if (!txt) return;
  if (estopActive) { status.textContent = 'Command rejected: E-STOP is active.'; return; }
  try {
    const res = await api('/api/ai/command', { text: txt });
    const cmd = res.command;
    if (cmd.action === 'set_joint') {
      setJointTargetAt(cmd.joint, cmd.value);
      status.textContent = `Validated (${res.source}): joint ${cmd.joint + 1} updated.`;
    } else if (cmd.action === 'gripper') {
      setGripperState(cmd.state === 'open');
      status.textContent = `Validated (${res.source}): gripper ${cmd.state}.`;
    } else if (cmd.action === 'reset') {
      document.getElementById('zeroPoseBtn').click();
      status.textContent = `Validated (${res.source}): zero pose applied.`;
    }
  } catch (err) {
    status.textContent = err.message;
  }
}
document.getElementById('aiSubmitBtn').onclick = submitAiCommand;
document.getElementById('aiInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') submitAiCommand(); });

// ── Per-Joint Robot Designer Modal (Matching Desktop RobotDesignerDialog) ──────
function designerDefaultJoint(idx) {
  const axes = [[0, 0, 1], [0, 1, 0], [1, 0, 0]];
  const ax = axes[idx % 3];
  return {
    name: `joint_${idx + 1}`,
    kind: 'revolute',
    axis: ax,
    lower: -Math.PI,
    upper: Math.PI,
    link_length: 0.22,
    mass: 1.0,
    max_velocity: 2.0,
    max_force: 80.0,
  };
}

function renderDesignerRows(joints) {
  const tbody = document.getElementById('designerTbody');
  tbody.innerHTML = '';
  joints.forEach((j, idx) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td style="color:#8fa1bc;text-align:center;">${idx + 1}</td>
      <td><input data-col="name" type="text" value="${j.name}"></td>
      <td><select data-col="kind"><option value="revolute"${j.kind === 'revolute' ? ' selected' : ''}>revolute</option><option value="prismatic"${j.kind === 'prismatic' ? ' selected' : ''}>prismatic</option></select></td>
      <td><input data-col="ax" type="number" step="0.1" value="${j.axis[0]}"></td>
      <td><input data-col="ay" type="number" step="0.1" value="${j.axis[1]}"></td>
      <td><input data-col="az" type="number" step="0.1" value="${j.axis[2]}"></td>
      <td><input data-col="lower" type="number" step="0.1" value="${Number(j.lower).toFixed(4)}"></td>
      <td><input data-col="upper" type="number" step="0.1" value="${Number(j.upper).toFixed(4)}"></td>
      <td><input data-col="len" type="number" step="0.02" value="${j.link_length}"></td>
      <td><input data-col="mass" type="number" step="0.1" value="${j.mass}"></td>
      <td><input data-col="vel" type="number" step="0.2" value="${j.max_velocity}"></td>
      <td><input data-col="force" type="number" step="5" value="${j.max_force}"></td>
    `;
    tbody.appendChild(tr);
  });
}

function readDesignerRows() {
  const rows = Array.from(document.querySelectorAll('#designerTbody tr'));
  return rows.map((tr, idx) => {
    const g = (col) => tr.querySelector(`[data-col="${col}"]`).value;
    return {
      name: g('name').trim() || `joint_${idx + 1}`,
      kind: g('kind'),
      axis: [Number(g('ax')), Number(g('ay')), Number(g('az'))],
      lower: Number(g('lower')),
      upper: Number(g('upper')),
      link_length: Number(g('len')),
      mass: Number(g('mass')),
      max_velocity: Number(g('vel')),
      max_force: Number(g('force')),
    };
  });
}

function openDesignerModal() {
  if (!activeSpec) return;
  document.getElementById('designerError').textContent = '';
  document.getElementById('designerName').value = activeSpec.name;
  document.getElementById('designerDof').value = String(activeSpec.dof);
  document.getElementById('designerGripper').checked = Boolean(activeSpec.has_dual_jaw_gripper);
  renderDesignerRows(activeSpec.joints);
  document.getElementById('designerModal').classList.remove('hidden');
}

function closeDesignerModal() {
  document.getElementById('designerModal').classList.add('hidden');
}

document.getElementById('designerBtn').onclick = openDesignerModal;
document.getElementById('designerCloseX').onclick = closeDesignerModal;
document.getElementById('designerCancelBtn').onclick = closeDesignerModal;
document.getElementById('designerDof').onchange = (e) => {
  const count = Math.max(1, Math.min(12, parseInt(e.target.value, 10) || 5));
  e.target.value = String(count);
  const current = readDesignerRows();
  const next = Array.from({ length: count }, (_, idx) => (idx < current.length ? current[idx] : designerDefaultJoint(idx)));
  renderDesignerRows(next);
};

document.getElementById('designerApplyBtn').onclick = async () => {
  const errEl = document.getElementById('designerError');
  errEl.textContent = '';
  try {
    const raw = {
      name: document.getElementById('designerName').value,
      description: 'User-designed serial manipulator.',
      has_dual_jaw_gripper: document.getElementById('designerGripper').checked,
      joints: readDesignerRows(),
    };
    const validated = validateCustomSpec(raw);
    document.getElementById('robotSelector').value = 'Custom N-DOF';
    document.getElementById('customDofInput').classList.remove('hidden');
    document.getElementById('customDofInput').value = String(validated.dof);
    await loadRobot('Custom N-DOF', validated.dof, validated);
    document.getElementById('aiStatus').textContent = 'Custom robot design validated and loaded into 3D studio.';
    closeDesignerModal();
  } catch (err) {
    errEl.textContent = err.message;
  }
};

document.getElementById('designerSaveBtn').onclick = () => {
  const errEl = document.getElementById('designerError');
  errEl.textContent = '';
  try {
    const validated = validateCustomSpec({
      name: document.getElementById('designerName').value,
      description: 'User-designed serial manipulator.',
      has_dual_jaw_gripper: document.getElementById('designerGripper').checked,
      joints: readDesignerRows(),
    });
    const blob = new Blob([JSON.stringify(validated, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${validated.name.toLowerCase().replace(/\s+/g, '_')}.json`;
    a.click();
  } catch (err) {
    errEl.textContent = err.message;
  }
};

document.getElementById('designerLoadBtn').onclick = () => document.getElementById('designerLoadFile').click();
document.getElementById('designerLoadFile').onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const errEl = document.getElementById('designerError');
  errEl.textContent = '';
  try {
    const spec = validateCustomSpec(JSON.parse(await file.text()));
    document.getElementById('designerName').value = spec.name;
    document.getElementById('designerDof').value = String(spec.dof);
    document.getElementById('designerGripper').checked = Boolean(spec.has_dual_jaw_gripper);
    renderDesignerRows(spec.joints);
  } catch (err) {
    errEl.textContent = err.message;
  }
};

// ── 60-120 FPS Animation & Resize Loop ────────────────────────────────────────
function resizeRenderer() {
  const w = Math.max(300, canvasHost.clientWidth);
  const h = Math.max(260, canvasHost.clientHeight);
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = '100%';
  renderer.domElement.style.height = '100%';
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resizeRenderer);
new ResizeObserver(resizeRenderer).observe(canvasHost);

let fpsFrames = 0;
let fpsLast = performance.now();
let lastFrameMs = performance.now();
let currentFps = 60;
let uiFrame = 0;

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, Math.max(0.004, (now - lastFrameMs) / 1000));
  lastFrameMs = now;

  if (playbackQueue.length > 0 && !estopActive) {
    const frame = playbackQueue.shift();
    previewTargets = [...frame.targets];
    actualPositions = [...frame.targets];
    setGripperState(frame.gripper_open, false);
    syncSlidersFromArray(frame.targets);
    if (uiFrame % 4 === 0 && hasPythonBackend) requestPhysicsSync(false);

    actionSteps.forEach((s, idx) => { s._playing = (idx === frame.stepIndex); });
    if (uiFrame % 6 === 0) renderActions();

    const fill = document.getElementById('seqProgressFill');
    if (fill && playbackTotalFrames > 0) {
      const done = playbackTotalFrames - playbackQueue.length;
      fill.style.width = `${Math.min(100, (done / playbackTotalFrames) * 100).toFixed(1)}%`;
    }

    if (playbackQueue.length === 0) {
      if (document.getElementById('loopSeqCheck').checked) {
        enqueueSequenceExecution();
      } else {
        stopPlayback();
        requestPhysicsSync(false);
      }
    }
  }

  let eeMat = null;
  if (activeSpec) {
    eeMat = applyPoseToGroup(linkGroups, activeSpec, actualPositions, true);
    const maxDiff = previewTargets.reduce((m, v, i) => Math.max(m, Math.abs(v - (actualPositions[i] || 0))), 0);
    ghostGroup.visible = showGhost && maxDiff > 0.015;
    if (ghostGroup.visible) applyPoseToGroup(ghostLinkGroups, activeSpec, previewTargets, false);

    // Continuous 60 Hz cube dynamics & pinch-grasp carry
    if (hasPythonBackend === false) {
      const objs = localPhysics.step(activeSpec, actualPositions, gripperOpening, dt);
      applyDemoObjects(objs);
    } else if (hasPythonBackend === true && (cubeHeld || demoCube.position.z > 0.058)) {
      if (uiFrame % 3 === 0) requestPhysicsSync(false);
    }
  }

  controls.update();
  renderer.render(scene, camera);

  fpsFrames++;
  if (now - fpsLast >= 400) {
    currentFps = Math.round((fpsFrames * 1000) / (now - fpsLast));
    fpsFrames = 0;
    fpsLast = now;
  }

  uiFrame++;
  if (uiFrame % 4 === 0 && eeMat) {
    const p = new THREE.Vector3().setFromMatrixPosition(eeMat);
    document.getElementById('eeHud').textContent =
      `EE (${p.x >= 0 ? '+' : ''}${p.x.toFixed(2)}, ${p.y >= 0 ? '+' : ''}${p.y.toFixed(2)}, ${p.z >= 0 ? '+' : ''}${p.z.toFixed(2)}) m \u2022 ${currentFps} FPS`;
    updateTelemetryText();
  }
}

// Boot Studio
(async () => {
  resizeRenderer();
  await detectBackend();
  await loadRobot('Industrial 6-DOF');
  requestAnimationFrame(animate);
})();
