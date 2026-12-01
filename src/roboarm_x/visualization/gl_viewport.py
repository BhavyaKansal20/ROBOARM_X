from __future__ import annotations

import math
import time
from collections.abc import Iterable

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMatrix4x4, QMouseEvent, QQuaternion, QVector3D, QVector4D, QWheelEvent
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from roboarm_x.config.robot_specs import RobotSpec
from roboarm_x.mathematics.transforms import homogeneous_transform, rotation_matrix
from roboarm_x.visualization.mesh_factory import (
    MeshData,
    RobotVisualMeshes,
    build_box_mesh,
    build_robot_meshes,
    build_sphere_mesh,
)

GL_TRIANGLES = 0x0004
GL_LINES = 0x0001
GL_LINE_STRIP = 0x0003
GL_POINTS = 0x0000
GL_FLOAT = 0x1406
GL_DEPTH_TEST = 0x0B71
GL_CULL_FACE = 0x0B44
GL_BLEND = 0x0BE2
GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_COLOR_BUFFER_BIT = 0x4000
GL_DEPTH_BUFFER_BIT = 0x0100
GL_PROGRAM_POINT_SIZE = 0x8642


_MESH_VS = """#version 410 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_color;

uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat3 u_normal_mat;

out vec3 v_world_pos;
out vec3 v_world_normal;
out vec3 v_color;

void main() {
    vec4 world = u_model * vec4(a_pos, 1.0);
    v_world_pos = world.xyz;
    v_world_normal = normalize(u_normal_mat * a_normal);
    v_color = a_color;
    gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""

_MESH_FS = """#version 410 core
in vec3 v_world_pos;
in vec3 v_world_normal;
in vec3 v_color;

uniform vec3 u_cam_pos;
uniform vec4 u_tint;       // rgb = tint color, a = alpha (< 1.0 for ghost overlay)
uniform float u_tint_mix;  // 0.0 = vertex color, 1.0 = full u_tint.rgb

out vec4 frag_color;

void main() {
    vec3 N = normalize(v_world_normal);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 base = mix(v_color, u_tint.rgb, u_tint_mix);

    // Three-point robotics studio lighting
    vec3 L1 = normalize(vec3(2.4, -2.2, 3.8));   // crisp overhead key light
    vec3 L2 = normalize(vec3(-2.6, 2.0, 1.6));   // cool studio fill light
    vec3 L3 = normalize(vec3(0.2, 2.8, 1.2));    // subtle back rim light

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0);
    float diff3 = max(dot(N, L3), 0.0);
    float hemi = 0.5 + 0.5 * N.z;

    vec3 H1 = normalize(L1 + V);
    vec3 H2 = normalize(L2 + V);
    float spec1 = pow(max(dot(N, H1), 0.0), 54.0);
    float spec2 = pow(max(dot(N, H2), 0.0), 28.0);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);

    vec3 ambient = base * mix(vec3(0.14, 0.17, 0.22), vec3(0.27, 0.30, 0.36), hemi);
    vec3 lighting = ambient
        + base * vec3(0.92, 0.94, 0.98) * diff1 * 0.78
        + base * vec3(0.45, 0.68, 1.00) * diff2 * 0.30
        + base * vec3(0.65, 0.80, 1.00) * diff3 * 0.20
        + vec3(0.95, 0.97, 1.00) * spec1 * 0.36
        + vec3(0.35, 0.65, 1.00) * spec2 * 0.14
        + vec3(0.35, 0.72, 1.00) * fresnel * 0.16;

    // Gentle Reinhard-like highlight shoulder so white plastic stays detailed
    vec3 toned = lighting / (lighting + vec3(0.85)) * 1.68;
    frag_color = vec4(clamp(toned, 0.0, 1.0), u_tint.a);
}
"""

_GRID_VS = """#version 410 core
layout(location = 0) in vec3 a_pos;

uniform mat4 u_vp;

out vec3 v_world;

void main() {
    v_world = a_pos;
    gl_Position = u_vp * vec4(a_pos, 1.0);
}
"""

_GRID_FS = """#version 410 core
in vec3 v_world;

uniform float u_grid_visible;

out vec4 frag_color;

float grid_factor(vec2 coord, float spacing, float width_px) {
    vec2 scaled = coord / spacing;
    vec2 grid = abs(fract(scaled - 0.5) - 0.5) / max(fwidth(scaled), vec2(1e-5));
    float line = min(grid.x, grid.y);
    return 1.0 - min(line / width_px, 1.0);
}

void main() {
    if (u_grid_visible < 0.5) discard;
    float r = length(v_world.xy);
    float horizon_fade = 1.0 - smoothstep(1.4, 4.4, r);
    if (horizon_fade <= 0.002) discard;

    float major = grid_factor(v_world.xy, 0.18, 1.45);
    float minor = grid_factor(v_world.xy, 0.045, 1.0) * 0.18;

    // Subtle soft contact shadow under the pedestal
    float shadow = smoothstep(0.08, 0.30, r);
    vec3 line_col = vec3(0.84, 0.88, 0.94);
    float alpha = max(major * 0.78, minor * 0.35) * horizon_fade * mix(0.28, 1.0, shadow);

    // Faint origin cross-hair highlight on X and Y axes
    vec2 axis_d = abs(v_world.xy) / max(fwidth(v_world.xy), vec2(1e-5));
    if (axis_d.y < 1.3 && v_world.x >= 0.0 && v_world.x < 1.6) {
        line_col = mix(line_col, vec3(0.95, 0.36, 0.36), 0.55);
    } else if (axis_d.x < 1.3 && v_world.y >= 0.0 && v_world.y < 1.6) {
        line_col = mix(line_col, vec3(0.28, 0.82, 0.55), 0.55);
    }

    if (alpha <= 0.003) discard;
    frag_color = vec4(line_col, alpha);
}
"""

_LINE_VS = """#version 410 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_color;

uniform mat4 u_vp;
uniform float u_point_size;

out vec3 v_color;

void main() {
    v_color = a_color;
    gl_Position = u_vp * vec4(a_pos, 1.0);
    gl_PointSize = u_point_size;
}
"""

_LINE_FS = """#version 410 core
in vec3 v_color;

uniform float u_alpha;
uniform float u_is_points;

out vec4 frag_color;

void main() {
    float alpha = u_alpha;
    if (u_is_points > 0.5) {
        vec2 c = gl_PointCoord - vec2(0.5);
        float d = dot(c, c);
        if (d > 0.25) discard;
        alpha *= smoothstep(0.25, 0.08, d);
    }
    frag_color = vec4(v_color, alpha);
}
"""


def _np_to_qmat(matrix: np.ndarray) -> QMatrix4x4:
    return QMatrix4x4([float(v) for v in matrix.ravel()])


def _quat_xyzw_to_mat4(pos: tuple[float, float, float], quat_xyzw: tuple[float, float, float, float]) -> QMatrix4x4:
    m = QMatrix4x4()
    m.translate(float(pos[0]), float(pos[1]), float(pos[2]))
    q = QQuaternion(float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]))
    m.rotate(q)
    return m


class _MeshGPU:
    """Owns a VAO/VBO pair for a MeshData object."""

    def __init__(self, mesh: MeshData) -> None:
        self.vertex_count = mesh.vertex_count
        self.vao = QOpenGLVertexArrayObject()
        self.vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self._data = mesh.packed_interleaved()
        self._uploaded = False

    def upload(self, program: QOpenGLShaderProgram) -> None:
        if self._uploaded or self.vertex_count == 0:
            return
        self.vao.create()
        self.vao.bind()
        self.vbo.create()
        self.vbo.bind()
        self.vbo.allocate(self._data.tobytes(), self._data.nbytes)
        stride = 9 * 4
        program.enableAttributeArray(0)
        program.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
        program.enableAttributeArray(1)
        program.setAttributeBuffer(1, GL_FLOAT, 3 * 4, 3, stride)
        program.enableAttributeArray(2)
        program.setAttributeBuffer(2, GL_FLOAT, 6 * 4, 3, stride)
        self.vbo.release()
        self.vao.release()
        self._uploaded = True

    def draw(self, gl) -> None:
        if not self._uploaded or self.vertex_count == 0:
            return
        self.vao.bind()
        gl.glDrawArrays(GL_TRIANGLES, 0, self.vertex_count)
        self.vao.release()

    def destroy(self) -> None:
        if self._uploaded:
            self.vbo.destroy()
            self.vao.destroy()
            self._uploaded = False


class _DynamicLineGPU:
    """Lightweight dynamic VAO/VBO for 3D paths, trails, axes, and point clouds."""

    def __init__(self) -> None:
        self.vao = QOpenGLVertexArrayObject()
        self.vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.vertex_count = 0
        self._initialized = False
        self._capacity = 0

    def ensure_init(self, program: QOpenGLShaderProgram) -> None:
        if self._initialized:
            return
        self.vao.create()
        self.vao.bind()
        self.vbo.create()
        self.vbo.bind()
        self.vbo.setUsagePattern(QOpenGLBuffer.DynamicDraw)
        stride = 6 * 4
        program.enableAttributeArray(0)
        program.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
        program.enableAttributeArray(1)
        program.setAttributeBuffer(1, GL_FLOAT, 3 * 4, 3, stride)
        self.vbo.release()
        self.vao.release()
        self._initialized = True

    def update(self, vertices_pos_col: np.ndarray) -> None:
        arr = np.ascontiguousarray(vertices_pos_col, dtype=np.float32)
        self.vertex_count = int(arr.shape[0]) if arr.ndim == 2 else 0
        if not self._initialized or self.vertex_count == 0:
            return
        self.vbo.bind()
        nbytes = arr.nbytes
        if nbytes > self._capacity:
            self.vbo.allocate(arr.tobytes(), nbytes)
            self._capacity = nbytes
        else:
            self.vbo.write(0, arr.tobytes(), nbytes)
        self.vbo.release()

    def draw(self, gl, mode: int) -> None:
        if not self._initialized or self.vertex_count == 0:
            return
        self.vao.bind()
        gl.glDrawArrays(mode, 0, self.vertex_count)
        self.vao.release()

    def destroy(self) -> None:
        if self._initialized:
            self.vbo.destroy()
            self.vao.destroy()
            self._initialized = False


class RobotViewport3D(QOpenGLWidget):
    """Hardware-accelerated 60+ FPS OpenGL 4.1 3D viewport for ROBOARM X."""

    target_picked = Signal(float, float, float)

    def __init__(self, spec: RobotSpec, parent=None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(False)

        self._spec = spec
        self._joint_positions: list[float] = [0.0] * spec.dof
        self._ghost_positions: list[float] | None = None
        self._gripper_opening: float = 0.0
        self._demo_objects: list[dict] = []

        # Visual overlays
        self.show_grid = True
        self.show_axes = True
        self.show_trail = True
        self.show_ghost = True
        self.show_workspace = False
        self.click_to_target = False

        self._ik_target_xyz: tuple[float, float, float] | None = None
        self._ik_target_reachable: bool = True
        self._planned_path: np.ndarray | None = None
        self._workspace_points: np.ndarray | None = None
        self._trail_points: list[np.ndarray] = []
        self._max_trail_points = 180

        # Smooth damped orbit camera matching the dramatic 3/4 view in robotic arm.jpeg
        self._yaw = 54.0
        self._pitch = 22.0
        self._distance = 1.72
        self._cam_target = np.array([0.27, -0.04, 0.30], dtype=float)
        self._goal_yaw = self._yaw
        self._goal_pitch = self._pitch
        self._goal_distance = self._distance
        self._goal_target = self._cam_target.copy()
        self._last_mouse_pos = None
        self._drag_mode: str | None = None

        # FPS measurement
        self._frame_times: list[float] = []
        self.current_fps: float = 60.0

        # GPU resources initialized in initializeGL
        self._gl_ready = False
        self._mesh_prog: QOpenGLShaderProgram | None = None
        self._grid_prog: QOpenGLShaderProgram | None = None
        self._line_prog: QOpenGLShaderProgram | None = None

        self._base_gpu: _MeshGPU | None = None
        self._link_gpus: list[_MeshGPU] = []
        self._gripper_gpus: dict[str, _MeshGPU] = {}
        self._gripper_meta: tuple[float, float, float] = (0.0205, 0.052, 0.0205)
        self._box_gpu: _MeshGPU | None = None
        self._target_green_gpu: _MeshGPU | None = None
        self._target_red_gpu: _MeshGPU | None = None
        self._grid_vao: QOpenGLVertexArrayObject | None = None
        self._grid_vbo: QOpenGLBuffer | None = None

        self._axes_gpu = _DynamicLineGPU()
        self._trail_gpu = _DynamicLineGPU()
        self._path_gpu = _DynamicLineGPU()
        self._workspace_gpu = _DynamicLineGPU()
        self._workspace_dirty = False
        self._path_dirty = False

        self._pending_meshes: RobotVisualMeshes = build_robot_meshes(spec)
        self._meshes_dirty = True

    def set_robot_spec(self, spec: RobotSpec) -> None:
        self._spec = spec
        self._joint_positions = [0.0] * spec.dof
        self._ghost_positions = None
        self._trail_points.clear()
        self._planned_path = None
        self._workspace_points = None
        self._path_dirty = True
        self._workspace_dirty = True
        self._pending_meshes = build_robot_meshes(spec)
        self._meshes_dirty = True
        self.update()

    def set_robot_state(
        self,
        joint_positions: Iterable[float],
        gripper_opening: float = 0.0,
        ghost_positions: Iterable[float] | None = None,
        demo_objects: list[dict] | None = None,
    ) -> None:
        self._joint_positions = [float(v) for v in joint_positions]
        self._gripper_opening = float(max(0.0, min(1.0, gripper_opening)))
        self._ghost_positions = None if ghost_positions is None else [float(v) for v in ghost_positions]
        if demo_objects is not None:
            self._demo_objects = demo_objects
        if self.show_trail and len(self._joint_positions) == self._spec.dof:
            _, ee = self._compute_fk_chain(self._joint_positions)
            ee_pos = ee[:3, 3]
            if not self._trail_points or float(np.linalg.norm(ee_pos - self._trail_points[-1])) > 0.008:
                self._trail_points.append(ee_pos.copy())
                if len(self._trail_points) > self._max_trail_points:
                    self._trail_points.pop(0)
        self.update()

    def clear_trail(self) -> None:
        self._trail_points.clear()
        self.update()

    def set_ik_target(self, xyz: tuple[float, float, float] | None, reachable: bool = True) -> None:
        self._ik_target_xyz = None if xyz is None else (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        self._ik_target_reachable = bool(reachable)
        self.update()

    def set_planned_path(self, points_xyz: np.ndarray | None) -> None:
        self._planned_path = None if points_xyz is None else np.asarray(points_xyz, dtype=np.float32)
        self._path_dirty = True
        self.update()

    def set_workspace_points(self, points_xyz: np.ndarray | None) -> None:
        self._workspace_points = None if points_xyz is None else np.asarray(points_xyz, dtype=np.float32)
        self._workspace_dirty = True
        self.update()

    def set_camera_preset(self, preset: str) -> None:
        key = preset.lower().strip()
        if key == "iso":
            self._goal_yaw, self._goal_pitch, self._goal_distance = 54.0, 22.0, 1.72
            self._goal_target = np.array([0.27, -0.04, 0.30], dtype=float)
        elif key == "front":
            self._goal_yaw, self._goal_pitch, self._goal_distance = 0.0, 12.0, 1.65
            self._goal_target = np.array([0.22, 0.0, 0.36], dtype=float)
        elif key == "side":
            self._goal_yaw, self._goal_pitch, self._goal_distance = 90.0, 14.0, 1.65
            self._goal_target = np.array([0.24, 0.0, 0.36], dtype=float)
        elif key == "top":
            self._goal_yaw, self._goal_pitch, self._goal_distance = 0.0, 86.0, 1.80
            self._goal_target = np.array([0.24, 0.0, 0.15], dtype=float)
        self.update()

    def nudge_camera(self, dyaw: float = 0.0, dpitch: float = 0.0, ddist: float = 0.0) -> None:
        self._goal_yaw = (self._goal_yaw + dyaw) % 360.0
        self._goal_pitch = float(max(-15.0, min(88.0, self._goal_pitch + dpitch)))
        self._goal_distance = float(max(0.45, min(4.2, self._goal_distance + ddist)))
        self.update()

    def initializeGL(self) -> None:
        gl = self.context().functions()
        gl.glEnable(GL_DEPTH_TEST)
        gl.glEnable(GL_CULL_FACE)
        gl.glEnable(GL_BLEND)
        gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        gl.glEnable(GL_PROGRAM_POINT_SIZE)

        self._mesh_prog = QOpenGLShaderProgram(self)
        self._mesh_prog.addShaderFromSourceCode(QOpenGLShader.Vertex, _MESH_VS)
        self._mesh_prog.addShaderFromSourceCode(QOpenGLShader.Fragment, _MESH_FS)
        self._mesh_prog.link()

        self._grid_prog = QOpenGLShaderProgram(self)
        self._grid_prog.addShaderFromSourceCode(QOpenGLShader.Vertex, _GRID_VS)
        self._grid_prog.addShaderFromSourceCode(QOpenGLShader.Fragment, _GRID_FS)
        self._grid_prog.link()

        self._line_prog = QOpenGLShaderProgram(self)
        self._line_prog.addShaderFromSourceCode(QOpenGLShader.Vertex, _LINE_VS)
        self._line_prog.addShaderFromSourceCode(QOpenGLShader.Fragment, _LINE_FS)
        self._line_prog.link()

        # Ground floor quad at z = 0
        self._grid_vao = QOpenGLVertexArrayObject(self)
        self._grid_vao.create()
        self._grid_vao.bind()
        e = 5.5
        floor_verts = np.array(
            [-e, -e, 0.0, e, -e, 0.0, e, e, 0.0, -e, -e, 0.0, e, e, 0.0, -e, e, 0.0],
            dtype=np.float32,
        )
        self._grid_vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self._grid_vbo.create()
        self._grid_vbo.bind()
        self._grid_vbo.allocate(floor_verts.tobytes(), floor_verts.nbytes)
        self._grid_prog.bind()
        self._grid_prog.enableAttributeArray(0)
        self._grid_prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, 12)
        self._grid_vbo.release()
        self._grid_vao.release()
        self._grid_prog.release()

        self._box_gpu = _MeshGPU(build_box_mesh())
        self._box_gpu.upload(self._mesh_prog)
        self._target_green_gpu = _MeshGPU(build_sphere_mesh(0.026, (0.16, 0.92, 0.58)))
        self._target_green_gpu.upload(self._mesh_prog)
        self._target_red_gpu = _MeshGPU(build_sphere_mesh(0.026, (0.98, 0.25, 0.30)))
        self._target_red_gpu.upload(self._mesh_prog)

        self._axes_gpu.ensure_init(self._line_prog)
        self._trail_gpu.ensure_init(self._line_prog)
        self._path_gpu.ensure_init(self._line_prog)
        self._workspace_gpu.ensure_init(self._line_prog)

        self._gl_ready = True
        self._upload_pending_robot_meshes()

    def _destroy_robot_gpus(self) -> None:
        if self._base_gpu is not None:
            self._base_gpu.destroy()
            self._base_gpu = None
        for gpu in self._link_gpus:
            gpu.destroy()
        self._link_gpus.clear()
        for gpu in self._gripper_gpus.values():
            gpu.destroy()
        self._gripper_gpus.clear()

    def _upload_pending_robot_meshes(self) -> None:
        if not self._gl_ready or not self._meshes_dirty or self._mesh_prog is None:
            return
        self._destroy_robot_gpus()
        meshes = self._pending_meshes
        self._base_gpu = _MeshGPU(meshes.base)
        self._base_gpu.upload(self._mesh_prog)
        self._link_gpus = []
        for link_mesh in meshes.links:
            gpu = _MeshGPU(link_mesh)
            gpu.upload(self._mesh_prog)
            self._link_gpus.append(gpu)
        if meshes.gripper is not None:
            g = meshes.gripper
            self._gripper_meta = (g.gear_pivot_offset, g.jaw_pivot_x, g.jaw_pivot_y)
            for name, m in (
                ("chassis", g.chassis),
                ("gear_left", g.gear_left),
                ("gear_right", g.gear_right),
                ("jaw_left", g.jaw_left),
                ("jaw_right", g.jaw_right),
            ):
                gpu = _MeshGPU(m)
                gpu.upload(self._mesh_prog)
                self._gripper_gpus[name] = gpu
        self._meshes_dirty = False

    def _step_camera_damping(self) -> bool:
        blend = 0.34
        dyaw = ((self._goal_yaw - self._yaw + 180.0) % 360.0) - 180.0
        dpitch = self._goal_pitch - self._pitch
        ddist = self._goal_distance - self._distance
        dtarget = self._goal_target - self._cam_target
        moving = (
            abs(dyaw) > 0.02
            or abs(dpitch) > 0.02
            or abs(ddist) > 0.001
            or float(np.linalg.norm(dtarget)) > 0.001
        )
        if moving:
            self._yaw = (self._yaw + dyaw * blend) % 360.0
            self._pitch += dpitch * blend
            self._distance += ddist * blend
            self._cam_target += dtarget * blend
        else:
            self._yaw = self._goal_yaw
            self._pitch = self._goal_pitch
            self._distance = self._goal_distance
            self._cam_target = self._goal_target.copy()
        return moving

    def _camera_matrices(self) -> tuple[QMatrix4x4, QMatrix4x4, QVector3D]:
        yaw_r = math.radians(self._yaw)
        pitch_r = math.radians(self._pitch)
        eye = np.array(
            [
                self._cam_target[0] + self._distance * math.cos(pitch_r) * math.cos(yaw_r),
                self._cam_target[1] - self._distance * math.cos(pitch_r) * math.sin(yaw_r),
                self._cam_target[2] + self._distance * math.sin(pitch_r),
            ],
            dtype=float,
        )
        view = QMatrix4x4()
        view.lookAt(
            QVector3D(float(eye[0]), float(eye[1]), float(eye[2])),
            QVector3D(float(self._cam_target[0]), float(self._cam_target[1]), float(self._cam_target[2])),
            QVector3D(0.0, 0.0, 1.0),
        )
        proj = QMatrix4x4()
        w = max(1, self.width())
        h = max(1, self.height())
        proj.perspective(42.0, w / h, 0.04, 24.0)
        return proj, view, QVector3D(float(eye[0]), float(eye[1]), float(eye[2]))

    def _compute_fk_chain(self, joint_values: list[float]) -> tuple[list[np.ndarray], np.ndarray]:
        link_frames: list[np.ndarray] = []
        transform = homogeneous_transform(translation=(0.0, 0.0, 0.22))
        for joint, value in zip(self._spec.joints, joint_values):
            if joint.kind == "revolute":
                transform = transform @ homogeneous_transform(rotation_matrix(joint.axis, float(value)))
            else:
                transform = transform @ homogeneous_transform(translation=np.asarray(joint.axis, dtype=float) * float(value))
            link_frames.append(transform.copy())
            transform = transform @ homogeneous_transform(translation=(joint.link_length, 0.0, 0.0))
        return link_frames, transform

    @staticmethod
    def _set_float(prog: QOpenGLShaderProgram, name: str, value: float) -> None:
        loc = prog.uniformLocation(name)
        if loc >= 0:
            prog.setUniformValue1f(loc, float(value))

    def _draw_mesh(
        self,
        gl,
        gpu: _MeshGPU | None,
        model: QMatrix4x4,
        vp: QMatrix4x4,
        tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        tint_mix: float = 0.0,
    ) -> None:
        if gpu is None or gpu.vertex_count == 0 or self._mesh_prog is None:
            return
        self._mesh_prog.setUniformValue("u_mvp", vp * model)
        self._mesh_prog.setUniformValue("u_model", model)
        self._mesh_prog.setUniformValue("u_normal_mat", model.normalMatrix())
        self._mesh_prog.setUniformValue("u_tint", QVector4D(*tint))
        self._set_float(self._mesh_prog, "u_tint_mix", float(tint_mix))
        gpu.draw(gl)

    def _draw_robot_assembly(
        self,
        gl,
        vp: QMatrix4x4,
        joint_values: list[float],
        gripper_opening: float,
        is_ghost: bool = False,
    ) -> np.ndarray:
        tint = (0.25, 0.85, 1.0, 0.24) if is_ghost else (1.0, 1.0, 1.0, 1.0)
        tint_mix = 0.65 if is_ghost else 0.0

        self._draw_mesh(gl, self._base_gpu, QMatrix4x4(), vp, tint=tint, tint_mix=tint_mix)

        link_frames, ee_frame = self._compute_fk_chain(joint_values)
        for frame, link_gpu in zip(link_frames, self._link_gpus):
            self._draw_mesh(gl, link_gpu, _np_to_qmat(frame), vp, tint=tint, tint_mix=tint_mix)

        if self._gripper_gpus and not is_ghost:
            ee_qmat = _np_to_qmat(ee_frame)
            self._draw_mesh(gl, self._gripper_gpus.get("chassis"), ee_qmat, vp, tint=tint, tint_mix=tint_mix)

            gear_off, jaw_x, jaw_y = self._gripper_meta
            # 0.0 = closed (+5 deg inward), 1.0 = open (-26 deg outward)
            gear_angle = math.degrees(-0.14 + 0.56 * gripper_opening)
            jaw_angle = math.degrees(-0.08 + 0.44 * gripper_opening)

            for side, sign, g_ang, j_ang in (
                ("left", -1.0, -gear_angle, -jaw_angle),
                ("right", +1.0, +gear_angle, +jaw_angle),
            ):
                g_mat = QMatrix4x4(ee_qmat)
                g_mat.translate(jaw_x, sign * gear_off, 0.0)
                g_mat.rotate(g_ang, 0.0, 0.0, 1.0)
                self._draw_mesh(gl, self._gripper_gpus.get(f"gear_{side}"), g_mat, vp, tint=tint, tint_mix=tint_mix)

                j_mat = QMatrix4x4(ee_qmat)
                j_mat.translate(jaw_x, sign * jaw_y, 0.0)
                j_mat.rotate(j_ang, 0.0, 0.0, 1.0)
                self._draw_mesh(gl, self._gripper_gpus.get(f"jaw_{side}"), j_mat, vp, tint=tint, tint_mix=tint_mix)

        return ee_frame

    def paintGL(self) -> None:
        now = time.perf_counter()
        self._frame_times.append(now)
        if len(self._frame_times) > 30:
            self._frame_times.pop(0)
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            if span > 1e-4:
                self.current_fps = (len(self._frame_times) - 1) / span

        if self._meshes_dirty:
            self._upload_pending_robot_meshes()

        cam_moving = self._step_camera_damping()

        gl = self.context().functions()
        gl.glClearColor(0.022, 0.027, 0.041, 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        proj, view, cam_pos = self._camera_matrices()
        vp = proj * view

        # 1. Perspective anti-aliased floor grid
        if self.show_grid and self._grid_prog is not None and self._grid_vao is not None:
            gl.glDepthMask(False)
            gl.glDisable(GL_CULL_FACE)
            self._grid_prog.bind()
            self._grid_prog.setUniformValue("u_vp", vp)
            self._set_float(self._grid_prog, "u_grid_visible", 1.0)
            self._grid_vao.bind()
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)
            self._grid_vao.release()
            self._grid_prog.release()
            gl.glEnable(GL_CULL_FACE)
            gl.glDepthMask(True)

        # 2. Solid 3D Robot, Demo Block, and Target Marker
        if self._mesh_prog is not None:
            self._mesh_prog.bind()
            self._mesh_prog.setUniformValue("u_cam_pos", cam_pos)

            # Demo pickup cubes from PyBullet
            for obj in self._demo_objects:
                model = _quat_xyzw_to_mat4(obj["position"], obj["orientation_xyzw"])
                self._draw_mesh(gl, self._box_gpu, model, vp)

            # IK Target gizmo sphere
            if self._ik_target_xyz is not None:
                t_mat = QMatrix4x4()
                t_mat.translate(*self._ik_target_xyz)
                sphere_gpu = self._target_green_gpu if self._ik_target_reachable else self._target_red_gpu
                self._draw_mesh(gl, sphere_gpu, t_mat, vp)

            # Main Robot Assembly
            if len(self._joint_positions) == self._spec.dof:
                ee_frame = self._draw_robot_assembly(
                    gl, vp, self._joint_positions, self._gripper_opening, is_ghost=False
                )
            else:
                ee_frame = np.eye(4, dtype=float)

            # Translucent Ghost Preview Pose (when previewing an Action or lagging behind target)
            if (
                self.show_ghost
                and self._ghost_positions is not None
                and len(self._ghost_positions) == self._spec.dof
            ):
                diff = max(abs(a - b) for a, b in zip(self._ghost_positions, self._joint_positions))
                if diff > 0.015:
                    gl.glDepthMask(False)
                    self._draw_robot_assembly(
                        gl, vp, self._ghost_positions, self._gripper_opening, is_ghost=True
                    )
                    gl.glDepthMask(True)

            self._mesh_prog.release()

        # 3. 3D Vector Overlays (Drop-line, Coordinate Axes, Motion Trail, Planned Path, Workspace Cloud)
        if self._line_prog is not None:
            self._line_prog.bind()
            self._line_prog.setUniformValue("u_vp", vp)

            # Build axes + drop-line dynamically
            line_rows: list[list[float]] = []
            ee_pos = ee_frame[:3, 3]
            # Subtle vertical laser drop-line from EE to ground plane
            line_rows.append([float(ee_pos[0]), float(ee_pos[1]), float(ee_pos[2]), 0.30, 0.85, 1.0])
            line_rows.append([float(ee_pos[0]), float(ee_pos[1]), 0.002, 0.15, 0.45, 0.70])
            # Ground crosshair under EE
            cx, cy = float(ee_pos[0]), float(ee_pos[1])
            line_rows.extend(
                [
                    [cx - 0.035, cy, 0.003, 0.35, 0.90, 1.0],
                    [cx + 0.035, cy, 0.003, 0.35, 0.90, 1.0],
                    [cx, cy - 0.035, 0.003, 0.35, 0.90, 1.0],
                    [cx, cy + 0.035, 0.003, 0.35, 0.90, 1.0],
                ]
            )
            if self.show_axes:
                axis_len = 0.14
                for origin, rot in ((np.zeros(3), np.eye(3)), (ee_pos, ee_frame[:3, :3])):
                    for col_idx, rgb in enumerate(((1.0, 0.28, 0.32), (0.24, 0.92, 0.48), (0.26, 0.62, 1.0))):
                        tip = origin + rot[:, col_idx] * axis_len
                        line_rows.append([float(origin[0]), float(origin[1]), float(origin[2]), *rgb])
                        line_rows.append([float(tip[0]), float(tip[1]), float(tip[2]), *rgb])

            if line_rows:
                self._axes_gpu.update(np.asarray(line_rows, dtype=np.float32))
                self._set_float(self._line_prog, "u_alpha", 0.92)
                self._set_float(self._line_prog, "u_is_points", 0.0)
                self._set_float(self._line_prog, "u_point_size", 1.0)
                self._axes_gpu.draw(gl, GL_LINES)

            if self.show_trail and len(self._trail_points) >= 2:
                n = len(self._trail_points)
                pts = np.asarray(self._trail_points, dtype=np.float32)
                cols = np.zeros((n, 3), dtype=np.float32)
                t = np.linspace(0.25, 1.0, n, dtype=np.float32)
                cols[:, 0] = 0.12 * t
                cols[:, 1] = 0.78 * t
                cols[:, 2] = 1.0 * t
                self._trail_gpu.update(np.hstack((pts, cols)))
                self._set_float(self._line_prog, "u_alpha", 0.85)
                self._set_float(self._line_prog, "u_is_points", 0.0)
                self._trail_gpu.draw(gl, GL_LINE_STRIP)

            if self._path_dirty:
                if self._planned_path is not None and len(self._planned_path) >= 2:
                    n = len(self._planned_path)
                    cols = np.repeat(np.array([[0.22, 0.95, 0.58]], dtype=np.float32), n, axis=0)
                    self._path_gpu.update(np.hstack((self._planned_path, cols)))
                else:
                    self._path_gpu.vertex_count = 0
                self._path_dirty = False

            if self._planned_path is not None and len(self._planned_path) >= 2:
                self._set_float(self._line_prog, "u_alpha", 0.95)
                self._set_float(self._line_prog, "u_is_points", 0.0)
                self._path_gpu.draw(gl, GL_LINE_STRIP)

            if self._workspace_dirty:
                if self._workspace_points is not None and len(self._workspace_points) > 0:
                    n = len(self._workspace_points)
                    cols = np.repeat(np.array([[0.32, 0.68, 1.0]], dtype=np.float32), n, axis=0)
                    self._workspace_gpu.update(np.hstack((self._workspace_points, cols)))
                else:
                    self._workspace_gpu.vertex_count = 0
                self._workspace_dirty = False

            if self.show_workspace and self._workspace_gpu.vertex_count > 0:
                self._set_float(self._line_prog, "u_alpha", 0.48)
                self._set_float(self._line_prog, "u_is_points", 1.0)
                self._set_float(self._line_prog, "u_point_size", 5.5)
                self._workspace_gpu.draw(gl, GL_POINTS)

            self._line_prog.release()

        if cam_moving:
            self.update()

    def _raycast_z_plane(self, pos_x: float, pos_y: float, z_plane: float) -> tuple[float, float, float] | None:
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        ndc_x = (2.0 * pos_x) / w - 1.0
        ndc_y = 1.0 - (2.0 * pos_y) / h
        proj, view, _ = self._camera_matrices()
        inv_vp, invertible = (proj * view).inverted()
        if not invertible:
            return None
        near = inv_vp.map(QVector3D(ndc_x, ndc_y, -1.0))
        far = inv_vp.map(QVector3D(ndc_x, ndc_y, 1.0))
        dz = far.z() - near.z()
        if abs(dz) < 1e-6:
            return None
        t = (z_plane - near.z()) / dz
        if t <= 0.0:
            return None
        hit = near + (far - near) * t
        return (float(hit.x()), float(hit.y()), float(z_plane))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.LeftButton
            and (self.click_to_target or bool(event.modifiers() & Qt.AltModifier))
        ):
            z_plane = self._ik_target_xyz[2] if self._ik_target_xyz is not None else 0.24
            hit = self._raycast_z_plane(event.position().x(), event.position().y(), z_plane)
            if hit is not None:
                self.target_picked.emit(*hit)
            return

        self._last_mouse_pos = event.position()
        if event.button() == Qt.LeftButton and not (event.modifiers() & Qt.ShiftModifier):
            self._drag_mode = "orbit"
        elif event.button() in (Qt.RightButton, Qt.MiddleButton) or (
            event.button() == Qt.LeftButton and bool(event.modifiers() & Qt.ShiftModifier)
        ):
            self._drag_mode = "pan"
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_mouse_pos is None or self._drag_mode is None:
            return
        dx = event.position().x() - self._last_mouse_pos.x()
        dy = event.position().y() - self._last_mouse_pos.y()
        self._last_mouse_pos = event.position()

        if self._drag_mode == "orbit":
            self._goal_yaw = (self._goal_yaw - dx * 0.42) % 360.0
            self._goal_pitch = float(max(-15.0, min(88.0, self._goal_pitch + dy * 0.36)))
        elif self._drag_mode == "pan":
            yaw_r = math.radians(self._goal_yaw)
            right = np.array([math.sin(yaw_r), math.cos(yaw_r), 0.0], dtype=float)
            scale = self._goal_distance * 0.0014
            self._goal_target -= right * (dx * scale)
            self._goal_target[2] = float(max(-0.2, min(1.2, self._goal_target[2] + dy * scale)))
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_mode = None
        self._last_mouse_pos = None
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.set_camera_preset("iso")
        event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            factor = math.pow(0.999, delta)
            self._goal_distance = float(max(0.45, min(4.2, self._goal_distance * factor)))
            self.update()
        event.accept()

    def cleanup_gl(self) -> None:
        if not self._gl_ready:
            return
        self.makeCurrent()
        self._destroy_robot_gpus()
        for gpu in (self._box_gpu, self._target_green_gpu, self._target_red_gpu):
            if gpu is not None:
                gpu.destroy()
        for line_gpu in (self._axes_gpu, self._trail_gpu, self._path_gpu, self._workspace_gpu):
            line_gpu.destroy()
        if self._grid_vbo is not None:
            self._grid_vbo.destroy()
        if self._grid_vao is not None:
            self._grid_vao.destroy()
        self.doneCurrent()
        self._gl_ready = False

    def closeEvent(self, event) -> None:
        self.cleanup_gl()
        super().closeEvent(event)
