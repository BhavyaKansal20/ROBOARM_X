from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from roboarm_x.config.robot_specs import JointSpec, RobotSpec

# Signature Cobalt Blue + Pearl White + Anodized Gunmetal palette
COBALT_BLUE = (0.10, 0.48, 0.96)
COBALT_DEEP = (0.06, 0.30, 0.68)
PEARL_WHITE = (0.91, 0.93, 0.96)
SILVER_METAL = (0.64, 0.69, 0.76)
GUNMETAL = (0.16, 0.19, 0.24)
AMBER_BLOCK = (0.95, 0.49, 0.14)


@dataclass(frozen=True, slots=True)
class MeshData:
    """Interleaved-ready flat triangle vertex arrays for fast OpenGL VBO upload."""

    positions: np.ndarray  # (N, 3) float32
    normals: np.ndarray    # (N, 3) float32
    colors: np.ndarray     # (N, 3) float32

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    def packed_interleaved(self) -> np.ndarray:
        """Return contiguous float32 array with layout [px, py, pz, nx, ny, nz, r, g, b]."""
        if self.vertex_count == 0:
            return np.zeros((0, 9), dtype=np.float32)
        packed = np.empty((self.vertex_count, 9), dtype=np.float32)
        packed[:, 0:3] = self.positions
        packed[:, 3:6] = self.normals
        packed[:, 6:9] = self.colors
        return np.ascontiguousarray(packed)


@dataclass(frozen=True, slots=True)
class GripperMeshes:
    chassis: MeshData
    gear_left: MeshData
    gear_right: MeshData
    jaw_left: MeshData
    jaw_right: MeshData
    gear_pivot_offset: float
    jaw_pivot_x: float
    jaw_pivot_y: float


@dataclass(frozen=True, slots=True)
class RobotVisualMeshes:
    base: MeshData
    links: tuple[MeshData, ...]
    gripper: GripperMeshes | None


def _rotation_from_z_to(axis: tuple[float, float, float]) -> np.ndarray:
    """Compute a 3x3 rotation matrix mapping +Z onto the normalized target axis."""
    target = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(target))
    if norm < 1e-12:
        return np.eye(3, dtype=float)
    z_axis = target / norm
    if abs(z_axis[2]) > 0.9999:
        if z_axis[2] > 0:
            return np.eye(3, dtype=float)
        return np.diag([1.0, -1.0, -1.0])
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(ref, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


class _MeshBuilder:
    def __init__(self) -> None:
        self._pos: list[np.ndarray] = []
        self._nrm: list[np.ndarray] = []
        self._col: list[np.ndarray] = []

    def add_triangle(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        p2: np.ndarray,
        color: tuple[float, float, float],
        n0: np.ndarray | None = None,
        n1: np.ndarray | None = None,
        n2: np.ndarray | None = None,
    ) -> None:
        if n0 is None or n1 is None or n2 is None:
            face_n = np.cross(p1 - p0, p2 - p0)
            length = float(np.linalg.norm(face_n))
            if length < 1e-12:
                return
            face_n /= length
            n0 = n1 = n2 = face_n
        else:
            # Ensure triangle winding aligns with provided vertex normal average
            avg_n = n0 + n1 + n2
            if float(np.dot(np.cross(p1 - p0, p2 - p0), avg_n)) < 0.0:
                p1, p2 = p2, p1
                n1, n2 = n2, n1
        self._pos.extend((p0, p1, p2))
        self._nrm.extend((n0, n1, n2))
        col = np.asarray(color, dtype=np.float32)
        self._col.extend((col, col, col))

    def add_quad(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        p2: np.ndarray,
        p3: np.ndarray,
        color: tuple[float, float, float],
        n0: np.ndarray | None = None,
        n1: np.ndarray | None = None,
        n2: np.ndarray | None = None,
        n3: np.ndarray | None = None,
    ) -> None:
        self.add_triangle(p0, p1, p2, color, n0, n1, n2)
        self.add_triangle(p0, p2, p3, color, n0, n2, n3)

    def add_box(
        self,
        size: tuple[float, float, float],
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        color: tuple[float, float, float] = PEARL_WHITE,
        rotation: np.ndarray | None = None,
    ) -> None:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        rot = np.eye(3, dtype=float) if rotation is None else rotation
        c = np.asarray(center, dtype=float)

        def pt(x: float, y: float, z: float) -> np.ndarray:
            return c + rot @ np.array([x, y, z], dtype=float)

        faces = [
            ((+hx, -hy, -hz), (+hx, +hy, -hz), (+hx, +hy, +hz), (+hx, -hy, +hz)),  # +X
            ((-hx, +hy, -hz), (-hx, -hy, -hz), (-hx, -hy, +hz), (-hx, +hy, +hz)),  # -X
            ((-hx, +hy, -hz), (+hx, +hy, -hz), (+hx, +hy, +hz), (-hx, +hy, +hz)),  # +Y
            ((+hx, -hy, -hz), (-hx, -hy, -hz), (-hx, -hy, +hz), (+hx, -hy, +hz)),  # -Y
            ((-hx, -hy, +hz), (+hx, -hy, +hz), (+hx, +hy, +hz), (-hx, +hy, +hz)),  # +Z
            ((-hx, +hy, -hz), (+hx, +hy, -hz), (+hx, -hy, -hz), (-hx, -hy, -hz)),  # -Z
        ]
        normals = [
            (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)
        ]
        for (a, b, d, e), n_local in zip(faces, normals):
            n_world = rot @ np.asarray(n_local, dtype=float)
            p0, p1, p2, p3 = pt(*a), pt(*b), pt(*d), pt(*e)
            # Verify outward normal matches n_world
            if float(np.dot(np.cross(p1 - p0, p2 - p0), n_world)) < 0:
                self.add_quad(p0, p3, p2, p1, color)
            else:
                self.add_quad(p0, p1, p2, p3, color)

    def add_cylinder(
        self,
        radius_bottom: float,
        radius_top: float,
        length: float,
        axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        color: tuple[float, float, float] = COBALT_BLUE,
        cap_color: tuple[float, float, float] | None = None,
        segments: int = 32,
    ) -> None:
        rot = _rotation_from_z_to(axis)
        c = np.asarray(center, dtype=float)
        half = length * 0.5
        cap_col = color if cap_color is None else cap_color

        angles = np.linspace(0.0, 2.0 * math.pi, segments + 1)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        slope_r = radius_bottom - radius_top
        n_len = math.hypot(length, slope_r) or 1.0
        nz = slope_r / n_len
        nr = length / n_len

        bot_center = c + rot @ np.array([0.0, 0.0, -half])
        top_center = c + rot @ np.array([0.0, 0.0, +half])
        n_bot = rot @ np.array([0.0, 0.0, -1.0])
        n_top = rot @ np.array([0.0, 0.0, +1.0])

        for i in range(segments):
            ca0, sa0 = cos_a[i], sin_a[i]
            ca1, sa1 = cos_a[i + 1], sin_a[i + 1]
            p00 = c + rot @ np.array([radius_bottom * ca0, radius_bottom * sa0, -half])
            p10 = c + rot @ np.array([radius_bottom * ca1, radius_bottom * sa1, -half])
            p01 = c + rot @ np.array([radius_top * ca0, radius_top * sa0, +half])
            p11 = c + rot @ np.array([radius_top * ca1, radius_top * sa1, +half])

            n0 = rot @ np.array([nr * ca0, nr * sa0, nz])
            n1 = rot @ np.array([nr * ca1, nr * sa1, nz])
            self.add_quad(p00, p10, p11, p01, color, n0, n1, n1, n0)

            # Bottom cap
            if radius_bottom > 1e-6:
                self.add_triangle(bot_center, p10, p00, cap_col, n_bot, n_bot, n_bot)
            # Top cap
            if radius_top > 1e-6:
                self.add_triangle(top_center, p01, p11, cap_col, n_top, n_top, n_top)

    def add_rounded_beam_x(
        self,
        x0: float,
        x1: float,
        half_y0: float,
        half_z0: float,
        half_y1: float,
        half_z1: float,
        color: tuple[float, float, float] = COBALT_BLUE,
        cap_color: tuple[float, float, float] | None = None,
        corner_steps: int = 5,
    ) -> None:
        """Extrude a smooth superellipse/rounded-rectangle beam along +X from x0 to x1."""
        # Build superellipse profile (squircle exponent ~ 3.2 looks like CNC/molded robotics shell)
        n_pts = max(16, corner_steps * 4)
        thetas = np.linspace(0.0, 2.0 * math.pi, n_pts + 1)
        exp = 0.52  # |cos|^exp gives smooth rounded corners

        def ring(x: float, ry: float, rz: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
            pts = []
            nrms = []
            for th in thetas:
                ct, st = math.cos(th), math.sin(th)
                y = math.copysign(abs(ct) ** exp, ct) * ry
                z = math.copysign(abs(st) ** exp, st) * rz
                pts.append(np.array([x, y, z], dtype=float))
                # Approximate smooth radial normal scaled by inverse radii
                ny = y / max(ry * ry, 1e-6)
                nz = z / max(rz * rz, 1e-6)
                v = np.array([0.0, ny, nz], dtype=float)
                v_norm = float(np.linalg.norm(v))
                nrms.append(v / v_norm if v_norm > 1e-9 else np.array([0.0, 1.0, 0.0]))
            return pts, nrms

        pts0, nrm0 = ring(x0, half_y0, half_z0)
        pts1, nrm1 = ring(x1, half_y1, half_z1)
        cap_col = color if cap_color is None else cap_color
        c0 = np.array([x0, 0.0, 0.0], dtype=float)
        c1 = np.array([x1, 0.0, 0.0], dtype=float)
        nx_neg = np.array([-1.0, 0.0, 0.0], dtype=float)
        nx_pos = np.array([+1.0, 0.0, 0.0], dtype=float)

        for i in range(n_pts):
            self.add_quad(
                pts0[i], pts1[i], pts1[i + 1], pts0[i + 1],
                color,
                nrm0[i], nrm1[i], nrm1[i + 1], nrm0[i + 1],
            )
            self.add_triangle(c0, pts0[i + 1], pts0[i], cap_col, nx_neg, nx_neg, nx_neg)
            self.add_triangle(c1, pts1[i], pts1[i + 1], cap_col, nx_pos, nx_pos, nx_pos)

    def add_sphere(
        self,
        radius: float,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        color: tuple[float, float, float] = PEARL_WHITE,
        lat_segments: int = 12,
        lon_segments: int = 24,
    ) -> None:
        c = np.asarray(center, dtype=float)
        for i in range(lat_segments):
            phi0 = math.pi * (i / lat_segments - 0.5)
            phi1 = math.pi * ((i + 1) / lat_segments - 0.5)
            for j in range(lon_segments):
                th0 = 2.0 * math.pi * (j / lon_segments)
                th1 = 2.0 * math.pi * ((j + 1) / lon_segments)

                def vert(phi: float, th: float) -> tuple[np.ndarray, np.ndarray]:
                    n = np.array(
                        [math.cos(phi) * math.cos(th), math.cos(phi) * math.sin(th), math.sin(phi)],
                        dtype=float,
                    )
                    return c + radius * n, n

                p00, n00 = vert(phi0, th0)
                p10, n10 = vert(phi0, th1)
                p01, n01 = vert(phi1, th0)
                p11, n11 = vert(phi1, th1)
                self.add_quad(p00, p10, p11, p01, color, n00, n10, n11, n01)

    def add_extruded_polygon_z(
        self,
        outline_xy: list[tuple[float, float]],
        z0: float,
        z1: float,
        color: tuple[float, float, float],
        cap_color: tuple[float, float, float] | None = None,
    ) -> None:
        """Extrude a closed CCW 2D polygon along Z from z0 to z1."""
        n = len(outline_xy)
        if n < 3:
            return
        cap_col = color if cap_color is None else cap_color
        pts_xy = np.asarray(outline_xy, dtype=float)
        # Ensure CCW orientation via signed area
        area = 0.5 * sum(
            pts_xy[i, 0] * pts_xy[(i + 1) % n, 1] - pts_xy[(i + 1) % n, 0] * pts_xy[i, 1]
            for i in range(n)
        )
        if area < 0:
            pts_xy = pts_xy[::-1]
        cx, cy = float(np.mean(pts_xy[:, 0])), float(np.mean(pts_xy[:, 1]))
        bot_c = np.array([cx, cy, z0], dtype=float)
        top_c = np.array([cx, cy, z1], dtype=float)
        n_bot = np.array([0.0, 0.0, -1.0], dtype=float)
        n_top = np.array([0.0, 0.0, +1.0], dtype=float)

        for i in range(n):
            j = (i + 1) % n
            x0, y0 = float(pts_xy[i, 0]), float(pts_xy[i, 1])
            x1, y1 = float(pts_xy[j, 0]), float(pts_xy[j, 1])
            p00 = np.array([x0, y0, z0])
            p10 = np.array([x1, y1, z0])
            p01 = np.array([x0, y0, z1])
            p11 = np.array([x1, y1, z1])
            self.add_quad(p00, p10, p11, p01, color)
            self.add_triangle(bot_c, p10, p00, cap_col, n_bot, n_bot, n_bot)
            self.add_triangle(top_c, p01, p11, cap_col, n_top, n_top, n_top)

    def build(self) -> MeshData:
        if not self._pos:
            empty = np.zeros((0, 3), dtype=np.float32)
            return MeshData(empty, empty, empty)
        return MeshData(
            positions=np.asarray(self._pos, dtype=np.float32),
            normals=np.asarray(self._nrm, dtype=np.float32),
            colors=np.asarray(self._col, dtype=np.float32),
        )


def build_base_pedestal_mesh() -> MeshData:
    """Build the white bolted pedestal + cobalt blue rotary turret matching the studio arm."""
    b = _MeshBuilder()
    # Bottom contact rim (gunmetal shadow trim at z = 0.0 .. 0.008)
    b.add_cylinder(0.112, 0.112, 0.008, center=(0.0, 0.0, 0.004), color=GUNMETAL, segments=36)
    # Pearl white bolted cylindrical mounting base (z = 0.008 .. 0.088)
    b.add_cylinder(0.108, 0.106, 0.018, center=(0.0, 0.0, 0.017), color=PEARL_WHITE, segments=36)
    b.add_cylinder(0.088, 0.088, 0.064, center=(0.0, 0.0, 0.058), color=PEARL_WHITE, segments=36)
    # Top chamfered silver collar
    b.add_cylinder(0.088, 0.083, 0.010, center=(0.0, 0.0, 0.095), color=SILVER_METAL, segments=36)
    # 10 recessed bolt heads around base flange perimeter
    for idx in range(10):
        ang = 2.0 * math.pi * idx / 10.0
        bx = 0.097 * math.cos(ang)
        by = 0.097 * math.sin(ang)
        b.add_cylinder(0.0055, 0.0055, 0.008, center=(bx, by, 0.027), color=GUNMETAL, segments=10)

    # Cobalt-blue turret housing rising toward joint_1 at z = 0.22
    b.add_cylinder(0.082, 0.080, 0.055, center=(0.0, 0.0, 0.127), color=COBALT_BLUE, cap_color=COBALT_DEEP, segments=36)
    b.add_cylinder(0.072, 0.065, 0.035, center=(0.0, 0.0, 0.172), color=COBALT_BLUE, cap_color=COBALT_DEEP, segments=32)
    # Center spindle neck up to z = 0.22
    b.add_cylinder(0.048, 0.044, 0.036, center=(0.0, 0.0, 0.202), color=SILVER_METAL, segments=28)
    return b.build()


def build_link_mesh(joint: JointSpec, index: int, total_dof: int) -> MeshData:
    """Build a sculpted CAD link + joint servo housing spanning 0 -> link_length along +X."""
    b = _MeshBuilder()
    length = float(joint.link_length)
    taper = 1.0 - 0.48 * (index / max(1, total_dof - 1)) if total_dof > 1 else 0.9
    hub_radius = max(0.024, 0.050 * taper)
    hub_width = max(0.044, 0.092 * taper)

    # 1. Servo drum / bearing housing aligned directly along the joint axis at local (0, 0, 0)
    b.add_cylinder(
        hub_radius,
        hub_radius,
        hub_width,
        axis=joint.axis,
        center=(0.0, 0.0, 0.0),
        color=COBALT_BLUE,
        cap_color=PEARL_WHITE,
        segments=28,
    )
    # Machined silver inner ring + gunmetal axle bolt caps on both ends of joint axis
    b.add_cylinder(
        hub_radius * 0.62,
        hub_radius * 0.62,
        hub_width + 0.006,
        axis=joint.axis,
        center=(0.0, 0.0, 0.0),
        color=SILVER_METAL,
        cap_color=SILVER_METAL,
        segments=24,
    )
    b.add_cylinder(
        hub_radius * 0.34,
        hub_radius * 0.34,
        hub_width + 0.011,
        axis=joint.axis,
        center=(0.0, 0.0, 0.0),
        color=GUNMETAL,
        cap_color=GUNMETAL,
        segments=16,
    )

    # 2. Link body extending along +X from x = 0 to x = length
    if joint.kind == "prismatic":
        # Linear slide housing + polished chrome guide rail
        sleeve_len = min(length * 0.42, 0.12)
        b.add_rounded_beam_x(
            0.0,
            sleeve_len,
            hub_radius * 0.72,
            hub_radius * 0.72,
            hub_radius * 0.66,
            hub_radius * 0.66,
            color=COBALT_BLUE,
            cap_color=COBALT_DEEP,
        )
        b.add_cylinder(
            hub_radius * 0.38,
            hub_radius * 0.36,
            max(0.02, length - sleeve_len * 0.5),
            axis=(1.0, 0.0, 0.0),
            center=(sleeve_len * 0.5 + (length - sleeve_len * 0.5) * 0.5, 0.0, 0.0),
            color=SILVER_METAL,
            cap_color=PEARL_WHITE,
            segments=24,
        )
    else:
        ry0 = max(0.020, 0.044 * taper)
        rz0 = max(0.020, 0.042 * taper)
        ry1 = max(0.017, ry0 * 0.80)
        rz1 = max(0.017, rz0 * 0.82)
        beam_end = max(0.02, length - 0.008)
        b.add_rounded_beam_x(
            0.004,
            beam_end,
            ry0,
            rz0,
            ry1,
            rz1,
            color=COBALT_BLUE,
            cap_color=COBALT_DEEP,
        )
        # Pearl-white sculpted side inlay panels along the arm link (signature blue/white look!)
        if length > 0.095:
            panel_len = length * 0.58
            panel_x = length * 0.50
            b.add_box(
                (panel_len, ry0 * 1.88, rz0 * 0.78),
                center=(panel_x, 0.0, 0.0),
                color=PEARL_WHITE,
            )
            # Subtle cobalt center accent stripe inside side panel
            b.add_box(
                (panel_len * 0.72, ry0 * 1.94, rz0 * 0.24),
                center=(panel_x, 0.0, 0.0),
                color=COBALT_DEEP,
            )
        # End knuckle / wrist collar at x = length
        b.add_cylinder(
            ry1 * 0.92,
            ry1 * 0.92,
            0.016,
            axis=(1.0, 0.0, 0.0),
            center=(max(0.008, length - 0.008), 0.0, 0.0),
            color=SILVER_METAL,
            cap_color=PEARL_WHITE,
            segments=24,
        )

    # 3. If final arm link, add a clean mounting flange at x = length
    if index == total_dof - 1:
        b.add_cylinder(
            0.036,
            0.038,
            0.018,
            axis=(1.0, 0.0, 0.0),
            center=(length + 0.009, 0.0, 0.0),
            color=PEARL_WHITE,
            cap_color=SILVER_METAL,
            segments=28,
        )
        b.add_cylinder(
            0.028,
            0.028,
            0.008,
            axis=(1.0, 0.0, 0.0),
            center=(length + 0.020, 0.0, 0.0),
            color=GUNMETAL,
            segments=24,
        )
    return b.build()


def _build_spur_gear_mesh(
    pitch_radius: float = 0.020,
    thickness: float = 0.008,
    num_teeth: int = 14,
    phase_offset: float = 0.0,
) -> MeshData:
    """Generate a crisp 3D involute-style spur gear centered at origin around Z axis."""
    b = _MeshBuilder()
    addendum = pitch_radius * 0.17
    dedendum = pitch_radius * 0.19
    r_outer = pitch_radius + addendum
    r_root = max(0.005, pitch_radius - dedendum)

    outline: list[tuple[float, float]] = []
    step = 2.0 * math.pi / num_teeth
    for k in range(num_teeth):
        a0 = phase_offset + k * step
        angles = (
            (a0 + 0.00 * step, r_root),
            (a0 + 0.16 * step, r_root),
            (a0 + 0.24 * step, r_outer),
            (a0 + 0.46 * step, r_outer),
            (a0 + 0.54 * step, r_root),
            (a0 + 0.85 * step, r_root),
        )
        for ang, rad in angles:
            outline.append((rad * math.cos(ang), rad * math.sin(ang)))

    b.add_extruded_polygon_z(outline, -thickness * 0.5, thickness * 0.5, PEARL_WHITE, cap_color=PEARL_WHITE)
    # Raised central hub & dark axle screw
    b.add_cylinder(
        pitch_radius * 0.42,
        pitch_radius * 0.42,
        thickness + 0.004,
        axis=(0.0, 0.0, 1.0),
        center=(0.0, 0.0, 0.0),
        color=SILVER_METAL,
        segments=18,
    )
    b.add_cylinder(
        pitch_radius * 0.20,
        pitch_radius * 0.20,
        thickness + 0.007,
        axis=(0.0, 0.0, 1.0),
        center=(0.0, 0.0, 0.0),
        color=GUNMETAL,
        segments=12,
    )
    return b.build()


def _build_curved_jaw_mesh(side_sign: float) -> MeshData:
    """Build a sculpted curved gripper jaw finger pivoting at its local origin (0, 0, 0).

    side_sign = -1.0 for left jaw (-Y), +1.0 for right jaw (+Y).
    Jaw extends along +X while curving gracefully inward at the tip.
    """
    b = _MeshBuilder()
    s = float(side_sign)
    # Contoured 2D claw profile in XY extruded along Z (matching robotic arm.jpeg!)
    profile = [
        (-0.008, -0.006 * s),
        (0.032, 0.012 * s),
        (0.072, 0.016 * s),
        (0.112, 0.006 * s),
        (0.120, -0.005 * s),
        (0.106, -0.013 * s),
        (0.074, -0.002 * s),
        (0.038, -0.003 * s),
        (0.008, -0.014 * s),
    ]
    b.add_extruded_polygon_z(profile, -0.0085, 0.0085, PEARL_WHITE, cap_color=PEARL_WHITE)
    # Inner dark grip pad near jaw tip
    pad_profile = [
        (0.088, -0.005 * s),
        (0.115, -0.007 * s),
        (0.109, -0.015 * s),
        (0.084, -0.011 * s),
    ]
    b.add_extruded_polygon_z(pad_profile, -0.0072, 0.0072, GUNMETAL, cap_color=GUNMETAL)
    # Secondary parallel stabilizer link bar (adds authentic 4-bar linkage detail!)
    b.add_box(
        (0.062, 0.006, 0.005),
        center=(0.025, 0.010 * s, 0.011),
        color=SILVER_METAL,
    )
    b.add_box(
        (0.062, 0.006, 0.005),
        center=(0.025, 0.010 * s, -0.011),
        color=SILVER_METAL,
    )
    return b.build()


def build_gripper_meshes() -> GripperMeshes:
    """Build the animated geared dual-jaw gripper matching robotic arm.jpeg."""
    chassis = _MeshBuilder()
    # Mounting yoke plate extending from tool flange (x = 0.022 .. 0.064)
    chassis.add_box((0.024, 0.076, 0.030), center=(0.030, 0.0, 0.0), color=PEARL_WHITE)
    # Tapered gear carrier bridge
    chassis.add_box((0.044, 0.056, 0.014), center=(0.048, 0.0, 0.0), color=SILVER_METAL)
    # Pivot pin bosses on top/bottom plate
    gear_offset = 0.0205
    for sy in (-gear_offset, +gear_offset):
        chassis.add_cylinder(
            0.007, 0.007, 0.036,
            axis=(0.0, 0.0, 1.0),
            center=(0.052, sy, 0.0),
            color=GUNMETAL,
            segments=14,
        )

    num_teeth = 14
    gear_left = _build_spur_gear_mesh(pitch_radius=gear_offset, thickness=0.010, num_teeth=num_teeth, phase_offset=0.0)
    gear_right = _build_spur_gear_mesh(
        pitch_radius=gear_offset,
        thickness=0.010,
        num_teeth=num_teeth,
        phase_offset=math.pi / num_teeth,
    )
    jaw_left = _build_curved_jaw_mesh(-1.0)
    jaw_right = _build_curved_jaw_mesh(+1.0)

    return GripperMeshes(
        chassis=chassis.build(),
        gear_left=gear_left,
        gear_right=gear_right,
        jaw_left=jaw_left,
        jaw_right=jaw_right,
        gear_pivot_offset=gear_offset,
        jaw_pivot_x=0.052,
        jaw_pivot_y=gear_offset,
    )


def build_robot_meshes(spec: RobotSpec) -> RobotVisualMeshes:
    """Generate complete CAD visual meshes for any configured or custom RobotSpec."""
    base = build_base_pedestal_mesh()
    links = tuple(build_link_mesh(joint, idx, spec.dof) for idx, joint in enumerate(spec.joints))
    gripper = build_gripper_meshes() if spec.has_dual_jaw_gripper else None
    return RobotVisualMeshes(base=base, links=links, gripper=gripper)


def build_box_mesh(
    half_extents: tuple[float, float, float] = (0.045, 0.045, 0.045),
    color: tuple[float, float, float] = AMBER_BLOCK,
) -> MeshData:
    """Build a chamfered pickup block mesh with crisp trim edges."""
    b = _MeshBuilder()
    sx, sy, sz = half_extents[0] * 2.0, half_extents[1] * 2.0, half_extents[2] * 2.0
    b.add_box((sx, sy, sz), center=(0.0, 0.0, 0.0), color=color)
    # Subtle dark bevel corner band for industrial visibility
    b.add_box((sx * 1.01, sy * 1.01, sz * 0.16), center=(0.0, 0.0, 0.0), color=GUNMETAL)
    return b.build()


def build_sphere_mesh(
    radius: float = 0.025,
    color: tuple[float, float, float] = (0.20, 0.92, 0.64),
) -> MeshData:
    b = _MeshBuilder()
    b.add_sphere(radius=radius, color=color, lat_segments=14, lon_segments=26)
    return b.build()
