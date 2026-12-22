"""GPU-accelerated CMO + Tacview dual-view 3D renderer (ModernGL + Pillow HUD compositor)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bvr_evasion.physics import (
    SEEKER_MEMORY,
    SEEKER_MIDCOURSE,
    SEEKER_NAMES,
    SEEKER_SEDUCED,
    SEEKER_STT,
    TerrainMap,
    fighter_basis,
)

# ---------- Shaders (GLSL 330 core, Z-up world coordinates in km) ----------

TERRAIN_VS = """
#version 330
uniform mat4 u_mvp;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_color;
out vec3 v_color;
out vec3 v_normal;
out vec3 v_pos;
void main() {
    v_color = in_color;
    v_normal = in_normal;
    v_pos = in_pos;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

TERRAIN_FS = """
#version 330
uniform vec3 u_cam_pos;
uniform vec3 u_fog_color;
in vec3 v_color;
in vec3 v_normal;
in vec3 v_pos;
out vec4 f_color;
void main() {
    vec3 sun = normalize(vec3(0.55, 0.35, 0.76));
    float diff = max(dot(normalize(v_normal), sun), 0.0);
    vec3 lit = v_color * (0.48 + 0.62 * diff);
    float dist = length(v_pos - u_cam_pos);
    float fog = clamp((dist - 16.0) / 48.0, 0.0, 0.88);
    f_color = vec4(mix(lit, u_fog_color, fog), 1.0);
}
"""

MESH_VS = """
#version 330
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform float u_inflate;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_normal;
void main() {
    vec3 p = in_pos + in_normal * u_inflate;
    v_normal = mat3(u_model) * in_normal;
    gl_Position = u_mvp * u_model * vec4(p, 1.0);
}
"""

MESH_FS = """
#version 330
uniform vec3 u_color;
uniform float u_flat;
in vec3 v_normal;
out vec4 f_color;
void main() {
    if (u_flat > 0.5) {
        f_color = vec4(u_color, 1.0);
    } else {
        vec3 sun = normalize(vec3(0.55, 0.35, 0.76));
        float diff = max(dot(normalize(v_normal), sun), 0.0);
        vec3 lit = u_color * (0.58 + 0.52 * diff);
        f_color = vec4(lit, 1.0);
    }
}
"""

COLOR_VS = """
#version 330
uniform mat4 u_mvp;
in vec3 in_pos;
in vec4 in_color;
out vec4 v_color;
void main() {
    v_color = in_color;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

COLOR_FS = """
#version 330
in vec4 v_color;
out vec4 f_color;
void main() {
    f_color = v_color;
}
"""

SKY_COLOR = (0.76, 0.84, 0.93)  # Soft pale-blue Tacview horizon haze

SEEKER_RGB: dict[int, tuple[float, float, float]] = {
    SEEKER_MIDCOURSE: (0.98, 0.70, 0.14),  # Amber
    SEEKER_STT: (0.95, 0.16, 0.24),        # Red (Pitbull / Active STT)
    SEEKER_MEMORY: (0.14, 0.86, 0.96),     # Cyan (Notched Memory Coast)
    SEEKER_SEDUCED: (1.00, 0.86, 0.18),    # Gold (Chaff Seduced)
}

SEEKER_HEX: dict[int, str] = {
    SEEKER_MIDCOURSE: "#FBB324",
    SEEKER_STT: "#FF3B4E",
    SEEKER_MEMORY: "#26DCFF",
    SEEKER_SEDUCED: "#FFE033",
}


# ---------- Camera & Matrix Math (Z-up ENU) ----------

def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    fn = float(np.linalg.norm(f))
    f = f / max(fn, 1e-6)
    s = np.cross(f, up)
    sn = float(np.linalg.norm(s))
    if sn < 1e-6:
        s = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        s = s / sn
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _project_point(mvp: np.ndarray, pt_km: np.ndarray, width: int, height: int) -> tuple[float, float] | None:
    v = np.array([pt_km[0], pt_km[1], pt_km[2], 1.0], dtype=np.float32)
    clip = mvp @ v
    if clip[3] <= 0.05:
        return None
    ndc = clip[:3] / clip[3]
    if abs(ndc[0]) > 1.05 or abs(ndc[1]) > 1.05 or ndc[2] < -1.0 or ndc[2] > 1.0:
        return None
    sx = (ndc[0] * 0.5 + 0.5) * width
    sy = (1.0 - (ndc[1] * 0.5 + 0.5)) * height
    return float(sx), float(sy)


def _model_matrix(pos_km: np.ndarray, fwd: np.ndarray, right: np.ndarray, up: np.ndarray, scale: float) -> np.ndarray:
    """Column-major-ready 4x4 transform mapping mesh local (+X=fwd, +Y=right, +Z=up) to ENU."""
    m = np.eye(4, dtype=np.float32)
    m[:3, 0] = fwd * scale
    m[:3, 1] = right * scale
    m[:3, 2] = up * scale
    m[:3, 3] = pos_km
    return m


# ---------- Low-Poly 3D Mesh Builders (local +X=nose, +Y=right wing, +Z=up) ----------

def _triangles_with_normals(tris: list[tuple[tuple[float, float, float], ...]]) -> np.ndarray:
    """Convert list of vertex-triplet triangles into interleaved [pos(3), normal(3)] float32."""
    data = []
    for a, b, c in tris:
        va = np.array(a, dtype=np.float32)
        vb = np.array(b, dtype=np.float32)
        vc = np.array(c, dtype=np.float32)
        n = np.cross(vb - va, vc - va)
        nn = float(np.linalg.norm(n))
        n = (n / nn) if nn > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        for v in (va, vb, vc):
            data.extend([v[0], v[1], v[2], n[0], n[1], n[2]])
    return np.array(data, dtype=np.float32)


def _mirror_y(tri: tuple[tuple[float, float, float], ...]) -> tuple[tuple[float, float, float], ...]:
    a, b, c = tri
    return ((a[0], -a[1], a[2]), (c[0], -c[1], c[2]), (b[0], -b[1], b[2]))


def _build_fighter_mesh(mesh_type: str) -> np.ndarray:
    """Build crisp low-poly Tacview fighter silhouette (~1.0 unit long)."""
    tris: list[tuple[tuple[float, float, float], ...]] = []
    nose = (0.62, 0.0, 0.0)
    tail = (-0.52, 0.0, 0.0)
    mid_top = (0.18, 0.0, 0.10)
    mid_bot = (0.05, 0.0, -0.06)
    fuse_r = (-0.42, 0.10, 0.02)
    fuse_rb = (-0.42, 0.10, -0.05)
    fuse_f = (0.18, 0.11, 0.01)
    fuse_fb = (0.18, 0.10, -0.05)

    # Half fuselage (mirrored)
    half = [
        (nose, fuse_f, mid_top),
        (nose, mid_bot, fuse_fb),
        (nose, fuse_fb, fuse_f),
        (mid_top, fuse_f, fuse_r),
        (mid_top, fuse_r, tail),
        (mid_bot, fuse_rb, fuse_fb),
        (mid_bot, tail, fuse_rb),
        (fuse_f, fuse_fb, fuse_rb),
        (fuse_f, fuse_rb, fuse_r),
        (tail, fuse_r, fuse_rb),
    ]
    # Main wings
    if mesh_type == "stealth":
        w_root_f, w_root_b = (0.20, 0.10, 0.0), (-0.28, 0.10, 0.0)
        w_tip_f, w_tip_b = (-0.12, 0.56, 0.0), (-0.28, 0.56, 0.0)
    elif mesh_type == "twin_tail":
        w_root_f, w_root_b = (0.22, 0.11, 0.01), (-0.30, 0.11, 0.01)
        w_tip_f, w_tip_b = (-0.18, 0.62, 0.01), (-0.34, 0.62, 0.01)
    else:  # f16
        w_root_f, w_root_b = (0.16, 0.10, 0.0), (-0.28, 0.10, 0.0)
        w_tip_f, w_tip_b = (-0.16, 0.50, 0.0), (-0.28, 0.50, 0.0)

    half.extend([
        (w_root_f, w_tip_f, w_tip_b),
        (w_root_f, w_tip_b, w_root_b),
        (w_root_f, w_tip_b, w_tip_f),
        (w_root_f, w_root_b, w_tip_b),
    ])

    # Horizontal stabs
    s_rf, s_rb = (-0.30, 0.09, 0.0), (-0.50, 0.09, 0.0)
    s_tf, s_tb = (-0.42, 0.30, 0.0), (-0.53, 0.28, 0.0)
    half.extend([
        (s_rf, s_tf, s_tb),
        (s_rf, s_tb, s_rb),
        (s_rf, s_tb, s_tf),
        (s_rf, s_rb, s_tb),
    ])

    # Vertical tail(s)
    if mesh_type in ("twin_tail", "stealth"):
        cant = 0.08 if mesh_type == "stealth" else 0.03
        v1 = (-0.22, 0.09, 0.02)
        v2 = (-0.44, 0.09, 0.02)
        v3 = (-0.48, 0.09 + cant, 0.22)
        v4 = (-0.38, 0.09 + cant, 0.22)
        half.extend([(v1, v4, v3), (v1, v3, v2), (v1, v3, v4), (v1, v2, v3)])
    else:
        v1 = (-0.20, 0.0, 0.03)
        v2 = (-0.48, 0.0, 0.02)
        v3 = (-0.50, 0.0, 0.26)
        v4 = (-0.36, 0.0, 0.26)
        tris.extend([(v1, v4, v3), (v1, v3, v2), (v1, v3, v4), (v1, v2, v3)])

    for t in half:
        tris.append(t)
        tris.append(_mirror_y(t))

    return _triangles_with_normals(tris)


def _build_missile_mesh() -> np.ndarray:
    """Build slender finned AMRAAM-class missile mesh (~0.85 unit long)."""
    tris: list[tuple[tuple[float, float, float], ...]] = []
    nose = (0.48, 0.0, 0.0)
    tail_c = (-0.42, 0.0, 0.0)
    r = 0.045
    n_seg = 6
    for i in range(n_seg):
        a0 = 2.0 * math.pi * i / n_seg
        a1 = 2.0 * math.pi * (i + 1) / n_seg
        p0f = (0.28, r * math.cos(a0), r * math.sin(a0))
        p1f = (0.28, r * math.cos(a1), r * math.sin(a1))
        p0b = (-0.42, r * math.cos(a0), r * math.sin(a0))
        p1b = (-0.42, r * math.cos(a1), r * math.sin(a1))
        tris.append((nose, p1f, p0f))
        tris.append((p0f, p1f, p1b))
        tris.append((p0f, p1b, p0b))
        tris.append((tail_c, p0b, p1b))

    # 4 cruciform tail fins
    for a in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5):
        cy, cz = math.cos(a), math.sin(a)
        f1 = (-0.22, r * cy, r * cz)
        f2 = (-0.42, r * cy, r * cz)
        f3 = (-0.44, 0.14 * cy, 0.14 * cz)
        f4 = (-0.34, 0.14 * cy, 0.14 * cz)
        tris.extend([(f1, f4, f3), (f1, f3, f2), (f1, f3, f4), (f1, f2, f3)])

    return _triangles_with_normals(tris)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _terrain_color(z_m: np.ndarray) -> np.ndarray:
    """Map terrain elevation (m) to muted olive/tan/snow Tacview palette."""
    t = np.clip(z_m / 1800.0, 0.0, 1.0)
    rgb = np.zeros((*z_m.shape, 3), dtype=np.float32)
    low = np.array([0.36, 0.44, 0.30], dtype=np.float32)   # olive valley
    mid = np.array([0.56, 0.57, 0.40], dtype=np.float32)   # sage slope
    high = np.array([0.70, 0.63, 0.47], dtype=np.float32)  # tan ridge
    snow = np.array([0.90, 0.92, 0.94], dtype=np.float32)  # high peak

    m1 = t < 0.35
    m2 = (t >= 0.35) & (t < 0.70)
    m3 = t >= 0.70

    a1 = (t[m1] / 0.35)[:, None]
    rgb[m1] = low * (1.0 - a1) + mid * a1
    a2 = ((t[m2] - 0.35) / 0.35)[:, None]
    rgb[m2] = mid * (1.0 - a2) + high * a2
    a3 = ((t[m3] - 0.70) / 0.30)[:, None]
    rgb[m3] = high * (1.0 - a3) + snow * a3
    return rgb


class CMOTacviewRenderer:
    """Dual-view Command: Modern Operations + Tacview 3D renderer."""

    def __init__(
        self,
        width: int = 1080,
        height: int = 600,
        ctx: moderngl.Context | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.owns_ctx = ctx is None
        self.ctx = moderngl.create_standalone_context() if ctx is None else ctx
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        self.prog_terrain = self.ctx.program(vertex_shader=TERRAIN_VS, fragment_shader=TERRAIN_FS)
        self.prog_mesh = self.ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS)
        self.prog_color = self.ctx.program(vertex_shader=COLOR_VS, fragment_shader=COLOR_FS)

        # Static unit meshes
        self.meshes: dict[str, tuple[moderngl.Buffer, moderngl.VertexArray, int]] = {}
        for name, data in (
            ("f16", _build_fighter_mesh("f16")),
            ("twin_tail", _build_fighter_mesh("twin_tail")),
            ("stealth", _build_fighter_mesh("stealth")),
            ("missile", _build_missile_mesh()),
        ):
            vbo = self.ctx.buffer(data.tobytes())
            vao = self.ctx.vertex_array(self.prog_mesh, [(vbo, "3f 3f", "in_pos", "in_normal")])
            self.meshes[name] = (vbo, vao, len(data) // 6)

        self._terrain_seed: int | None = None
        self._terrain_vbo: moderngl.Buffer | None = None
        self._terrain_vao: moderngl.VertexArray | None = None
        self._terrain_ibo: moderngl.Buffer | None = None
        self._grid_vbo: moderngl.Buffer | None = None
        self._grid_vao: moderngl.VertexArray | None = None
        self._map_cache: Image.Image | None = None
        self._map_bounds_km = 24.0
        self._map_size = (0, 0)

        self._fbo_cache: dict[tuple[int, int], tuple[moderngl.Framebuffer, moderngl.Texture, moderngl.Renderbuffer]] = {}
        self.font_xs = _load_font(10, bold=False)
        self.font_sm = _load_font(11, bold=False)
        self.font_sb = _load_font(11, bold=True)
        self.font_md = _load_font(13, bold=True)
        self.font_lg = _load_font(15, bold=True)

        # Orbit offset controlled by live viewer
        self.orbit_yaw_offset = 0.0
        self.orbit_pitch_offset = 0.0
        self.zoom_scale = 1.0
        self._cam_target: np.ndarray | None = None
        self._cam_dist: float | None = None
        self._cam_mode_prev: int | None = None

    def reset_camera_smoothing(self) -> None:
        self._cam_target = None
        self._cam_dist = None
        self._cam_mode_prev = None

    def release(self) -> None:
        for fbo, tex, rb in self._fbo_cache.values():
            fbo.release()
            tex.release()
            rb.release()
        self._fbo_cache.clear()
        for vbo, vao, _ in self.meshes.values():
            vao.release()
            vbo.release()
        if self._terrain_vao:
            self._terrain_vao.release()
        if self._terrain_vbo:
            self._terrain_vbo.release()
        if self._terrain_ibo:
            self._terrain_ibo.release()
        if self._grid_vao:
            self._grid_vao.release()
        if self._grid_vbo:
            self._grid_vbo.release()
        if self.owns_ctx:
            self.ctx.release()

    def _get_fbo(self, w: int, h: int) -> moderngl.Framebuffer:
        key = (w, h)
        if key not in self._fbo_cache:
            tex = self.ctx.texture((w, h), 4)
            rb = self.ctx.depth_renderbuffer((w, h))
            fbo = self.ctx.framebuffer(color_attachments=[tex], depth_attachment=rb)
            self._fbo_cache[key] = (fbo, tex, rb)
        return self._fbo_cache[key][0]

    def ensure_terrain(self, terrain: TerrainMap, map_w: int, map_h: int) -> None:
        if self._terrain_seed != terrain.seed:
            self._build_terrain_gpu(terrain)
            self._terrain_seed = terrain.seed
            self._map_cache = None
        if self._map_cache is None or self._map_size != (map_w, map_h):
            self._map_cache = self._build_cmo_map_bg(terrain, map_w, map_h)
            self._map_size = (map_w, map_h)

    def _build_terrain_gpu(self, terrain: TerrainMap) -> None:
        if self._terrain_vao:
            self._terrain_vao.release()
            self._terrain_vbo.release()
            self._terrain_ibo.release()
        if self._grid_vao:
            self._grid_vao.release()
            self._grid_vbo.release()

        n = 96
        span_km = self._map_bounds_km
        xs = np.linspace(-span_km, span_km, n, dtype=np.float32)
        ys = np.linspace(-span_km, span_km, n, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        zz_m = terrain.height(xx * 1000.0, yy * 1000.0).astype(np.float32)
        zz = zz_m * 0.001

        step_km = (2.0 * span_km) / (n - 1)
        dzdy, dzdx = np.gradient(zz, step_km, step_km)
        nx = -dzdx
        ny = -dzdy
        nz = np.ones_like(zz)
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        normals = np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1)
        colors = _terrain_color(zz_m)

        verts = np.concatenate([np.stack([xx, yy, zz], axis=-1), normals, colors], axis=-1).astype(np.float32)
        indices = []
        for r in range(n - 1):
            for c in range(n - 1):
                i0 = r * n + c
                i1 = i0 + 1
                i2 = i0 + n
                i3 = i2 + 1
                indices.extend([i0, i1, i3, i0, i3, i2])
        idx_arr = np.array(indices, dtype=np.uint32)

        self._terrain_vbo = self.ctx.buffer(verts.tobytes())
        self._terrain_ibo = self.ctx.buffer(idx_arr.tobytes())
        self._terrain_vao = self.ctx.vertex_array(
            self.prog_terrain,
            [(self._terrain_vbo, "3f 3f 3f", "in_pos", "in_normal", "in_color")],
            index_buffer=self._terrain_ibo,
        )

        # Subtle Tacview terrain coordinate grid lines every 4 km
        g_verts = []
        grid_col = (0.20, 0.25, 0.18, 0.28)
        for g in range(-20, 21, 4):
            pts_x = np.linspace(-span_km, span_km, 49)
            zs_x = terrain.height(pts_x * 1000.0, np.full_like(pts_x, g * 1000.0)) * 0.001 + 0.03
            for k in range(len(pts_x) - 1):
                g_verts.extend([pts_x[k], g, zs_x[k], *grid_col, pts_x[k + 1], g, zs_x[k + 1], *grid_col])
            pts_y = np.linspace(-span_km, span_km, 49)
            zs_y = terrain.height(np.full_like(pts_y, g * 1000.0), pts_y * 1000.0) * 0.001 + 0.03
            for k in range(len(pts_y) - 1):
                g_verts.extend([g, pts_y[k], zs_y[k], *grid_col, g, pts_y[k + 1], zs_y[k + 1], *grid_col])

        self._grid_vbo = self.ctx.buffer(np.array(g_verts, dtype=np.float32).tobytes())
        self._grid_vao = self.ctx.vertex_array(self.prog_color, [(self._grid_vbo, "3f 4f", "in_pos", "in_color")])

    def _build_cmo_map_bg(self, terrain: TerrainMap, w: int, h: int) -> Image.Image:
        """Render shaded satellite/topographic CMO map background."""
        span = self._map_bounds_km * 1000.0
        cx_frac, cy_frac = 0.62, 0.36
        xs = (np.linspace(0.0, 1.0, w, dtype=np.float32) - cx_frac) * (2.0 * span)
        ys = (cy_frac - np.linspace(0.0, 1.0, h, dtype=np.float32)) * (2.0 * span)  # North up
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        zz = terrain.height(xx, yy).astype(np.float32)

        step = (2.0 * span) / max(w - 1, 1)
        dzdy, dzdx = np.gradient(zz, -step, step)
        shade = np.clip(0.72 + (0.6 * (-dzdx) + 0.5 * (-dzdy)) * 1.4, 0.35, 1.18)

        t = np.clip(zz / 1800.0, 0.0, 1.0)
        low = np.array([38, 66, 48], dtype=np.float32)
        mid = np.array([68, 86, 56], dtype=np.float32)
        high = np.array([104, 92, 66], dtype=np.float32)
        peak = np.array([148, 146, 138], dtype=np.float32)
        rgb = np.zeros((h, w, 3), dtype=np.float32)

        m1 = t < 0.4
        m2 = (t >= 0.4) & (t < 0.78)
        m3 = t >= 0.78
        rgb[m1] = low + (mid - low) * (t[m1] / 0.4)[:, None]
        rgb[m2] = mid + (high - mid) * ((t[m2] - 0.4) / 0.38)[:, None]
        rgb[m3] = high + (peak - high) * ((t[m3] - 0.78) / 0.22)[:, None]
        rgb = np.clip(rgb * shade[:, :, None], 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb, mode="RGB")

        # Subtle lat/lon graticule lines & border
        draw = ImageDraw.Draw(img, "RGBA")
        for frac in (0.2, 0.4, 0.6, 0.8):
            gx = int(w * frac)
            gy = int(h * frac)
            draw.line([(gx, 0), (gx, h)], fill=(255, 255, 255, 22), width=1)
            draw.line([(0, gy), (w, gy)], fill=(255, 255, 255, 22), width=1)
        return img

    def _compute_camera(
        self,
        frame: dict[str, Any],
        cam_mode: int,
        aspect: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        blue = frame["blue"]
        red = frame["red"]
        b_pos = np.asarray(blue["pos"], dtype=np.float32) * 0.001
        r_pos = np.asarray(red["pos"], dtype=np.float32) * 0.001

        snap = (
            self._cam_target is None
            or self._cam_mode_prev != cam_mode
            or float(frame["t"]) <= 0.10
        )
        alpha = 0.18

        if cam_mode == 3:
            # Fighter chase cam
            fwd, _, l_hat = fighter_basis(blue["heading"], blue["pitch"], blue["bank"] * 0.35)
            raw_target = b_pos + fwd.astype(np.float32) * 2.4
            if blue.get("rwr_threats"):
                tp = np.asarray(blue["rwr_threats"][0]["pos"], dtype=np.float32) * 0.001
                raw_target = 0.70 * raw_target + 0.30 * tp
            target = raw_target if snap else (1.0 - alpha) * self._cam_target + alpha * raw_target
            eye = b_pos - fwd.astype(np.float32) * (2.6 * self.zoom_scale) + np.array([0.0, 0.0, 0.75 * self.zoom_scale], dtype=np.float32)
        elif cam_mode == 4 and frame["missiles"]:
            # Terminal missile cam
            msl = frame["missiles"][0]
            mp = np.asarray(msl["pos"], dtype=np.float32) * 0.001
            mv = np.asarray(msl["vel"], dtype=np.float32)
            mvn = max(float(np.linalg.norm(mv)), 1e-3)
            mf = mv / mvn
            raw_target = 0.45 * mp + 0.55 * b_pos
            target = raw_target if snap else (1.0 - alpha) * self._cam_target + alpha * raw_target
            eye = mp - mf * (2.0 * self.zoom_scale) + np.array([0.0, 0.0, 0.55 * self.zoom_scale], dtype=np.float32)
        else:
            # Auto-framing 3D orbit (fits both jets + active missiles)
            pts = [b_pos, r_pos] + [np.asarray(m["pos"], dtype=np.float32) * 0.001 for m in frame["missiles"]]
            pts_arr = np.stack(pts, axis=0)
            raw_target = pts_arr.mean(axis=0)
            raw_target[2] = max(2.0, float(raw_target[2]) * 0.85)
            spread = float(np.max(np.linalg.norm(pts_arr - raw_target, axis=1)))
            raw_dist = max(6.5, min(26.0, spread * 1.65 + 4.0)) * self.zoom_scale
            if snap or self._cam_dist is None:
                target = raw_target
                dist = raw_dist
            else:
                target = (1.0 - alpha) * self._cam_target + alpha * raw_target
                dist = (1.0 - alpha) * self._cam_dist + alpha * raw_dist
            self._cam_dist = dist
            yaw = math.radians(-115.0 + float(frame["t"]) * 3.2) + self.orbit_yaw_offset
            pitch = float(np.clip(math.radians(22.0) + self.orbit_pitch_offset, math.radians(6.0), math.radians(78.0)))
            eye = target + np.array(
                [
                    dist * math.cos(pitch) * math.cos(yaw),
                    dist * math.cos(pitch) * math.sin(yaw),
                    dist * math.sin(pitch),
                ],
                dtype=np.float32,
            )

        self._cam_target = target.copy()
        self._cam_mode_prev = cam_mode

        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        view = _look_at(eye, target, up)
        proj = _perspective(48.0, aspect, 0.15, 140.0)
        return eye, proj @ view, target

    def _draw_dynamic_buffers(
        self,
        mvp: np.ndarray,
        tri_verts: list[float],
        line_verts: list[float],
        line_width: float = 1.5,
    ) -> None:
        self.prog_color["u_mvp"].write(mvp.T.tobytes())
        if tri_verts:
            arr = np.array(tri_verts, dtype=np.float32)
            vbo = self.ctx.buffer(arr.tobytes())
            vao = self.ctx.vertex_array(self.prog_color, [(vbo, "3f 4f", "in_pos", "in_color")])
            vao.render(moderngl.TRIANGLES)
            vao.release()
            vbo.release()
        if line_verts:
            arr = np.array(line_verts, dtype=np.float32)
            vbo = self.ctx.buffer(arr.tobytes())
            vao = self.ctx.vertex_array(self.prog_color, [(vbo, "3f 4f", "in_pos", "in_color")])
            self.ctx.line_width = line_width
            vao.render(moderngl.LINES)
            vao.release()
            vbo.release()

    def _append_ribbon(
        self,
        tri_verts: list[float],
        line_verts: list[float],
        points: list[tuple[np.ndarray, np.ndarray]],
        half_width: float,
        rgba: tuple[float, float, float, float],
        edge_rgba: tuple[float, float, float, float],
        terrain: TerrainMap,
        drop_every: int = 16,
    ) -> None:
        n = len(points)
        if n < 2:
            return
        for i in range(n - 1):
            p0, w0 = points[i]
            p1, w1 = points[i + 1]
            fade0 = 0.15 + 0.85 * (i / max(1, n - 1))
            fade1 = 0.15 + 0.85 * ((i + 1) / max(1, n - 1))
            c0 = (rgba[0], rgba[1], rgba[2], rgba[3] * fade0)
            c1 = (rgba[0], rgba[1], rgba[2], rgba[3] * fade1)
            a0 = p0 - w0 * half_width
            b0 = p0 + w0 * half_width
            a1 = p1 - w1 * half_width
            b1 = p1 + w1 * half_width
            # Double-sided bank-twisted quad
            for va, ca, vb, cb, vc, cc in (
                (a0, c0, b0, c0, b1, c1),
                (a0, c0, b1, c1, a1, c1),
            ):
                tri_verts.extend([*va, *ca, *vb, *cb, *vc, *cc])
            # Center spine & ground projection shadow
            ec = (edge_rgba[0], edge_rgba[1], edge_rgba[2], edge_rgba[3] * fade1)
            line_verts.extend([*p0, *ec, *p1, *ec])
            gz0 = float(terrain.height(p0[0] * 1000.0, p0[1] * 1000.0)) * 0.001 + 0.04
            gz1 = float(terrain.height(p1[0] * 1000.0, p1[1] * 1000.0)) * 0.001 + 0.04
            sc = (0.12, 0.12, 0.12, 0.25 * fade1)
            line_verts.extend([p0[0], p0[1], gz0, *sc, p1[0], p1[1], gz1, *sc])

            if i % drop_every == 0 or i == n - 2:
                dc = (0.95, 0.96, 0.98, 0.34 * fade1)
                line_verts.extend([p1[0], p1[1], gz1, *dc, p1[0], p1[1], p1[2], *dc])

    def _append_cone(
        self,
        tri_verts: list[float],
        line_verts: list[float],
        apex: np.ndarray,
        fwd: np.ndarray,
        length: float,
        half_angle_deg: float,
        rgb: tuple[float, float, float],
        alpha: float = 0.16,
        segments: int = 16,
    ) -> None:
        rad = length * math.tan(math.radians(half_angle_deg))
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(fwd[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = np.cross(fwd, ref)
        u /= max(float(np.linalg.norm(u)), 1e-6)
        v = np.cross(fwd, u)
        base_c = apex + fwd * length
        ring = [
            base_c + (math.cos(2.0 * math.pi * i / segments) * u + math.sin(2.0 * math.pi * i / segments) * v) * rad
            for i in range(segments)
        ]
        ca = (rgb[0], rgb[1], rgb[2], alpha * 1.1)
        cb = (rgb[0], rgb[1], rgb[2], alpha * 0.35)
        cl = (rgb[0], rgb[1], rgb[2], min(0.85, alpha * 3.0))
        for i in range(segments):
            p0 = ring[i]
            p1 = ring[(i + 1) % segments]
            tri_verts.extend([*apex, *ca, *p0, *cb, *p1, *cb])
            line_verts.extend([*p0, *cl, *p1, *cl])
            if i % 4 == 0:
                line_verts.extend([*apex, *cl, *p0, *cl])

    def _append_chaff(
        self,
        tri_verts: list[float],
        pos_km: np.ndarray,
        radius_km: float,
        alpha: float,
    ) -> None:
        col = (1.0, 0.92, 0.45, alpha)
        r = radius_km
        axes = [
            np.array([r, 0, 0], dtype=np.float32),
            np.array([-r, 0, 0], dtype=np.float32),
            np.array([0, r, 0], dtype=np.float32),
            np.array([0, -r, 0], dtype=np.float32),
            np.array([0, 0, r], dtype=np.float32),
            np.array([0, 0, -r], dtype=np.float32),
        ]
        px, py, pz, pxn, pyn, pzn = axes
        octa = [
            (pz, px, py), (pz, py, pxn), (pz, pxn, pyn), (pz, pyn, px),
            (pzn, py, px), (pzn, pxn, py), (pzn, pyn, pxn), (pzn, px, pyn),
        ]
        for a, b, c in octa:
            tri_verts.extend([*(pos_km + a), *col, *(pos_km + b), *col, *(pos_km + c), *col])

    def _render_3d_viewport(
        self,
        trajectory: dict[str, Any],
        frame_idx: int,
        terrain: TerrainMap,
        vp_w: int,
        vp_h: int,
        cam_mode: int,
    ) -> tuple[Image.Image, list[dict[str, Any]]]:
        """Render the GPU 3D Tacview viewport and return `(PIL.Image, projected_labels)`."""
        fbo = self._get_fbo(vp_w, vp_h)
        fbo.use()
        self.ctx.viewport = (0, 0, vp_w, vp_h)
        self.ctx.clear(*SKY_COLOR, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)

        frame = trajectory["frames"][frame_idx]
        eye, mvp, _ = self._compute_camera(frame, cam_mode, vp_w / max(1.0, vp_h))

        # 1. Terrain mesh + subtle coordinate grid
        if self._terrain_vao is not None:
            self.prog_terrain["u_mvp"].write(mvp.T.tobytes())
            self.prog_terrain["u_cam_pos"].value = tuple(float(c) for c in eye)
            self.prog_terrain["u_fog_color"].value = SKY_COLOR
            self._terrain_vao.render()
        if self._grid_vao is not None:
            self.prog_color["u_mvp"].write(mvp.T.tobytes())
            self.ctx.line_width = 1.0
            self._grid_vao.render(moderngl.LINES)

        # 2. Build dynamic ribbons, drop-lines, seeker cones, DL beams, plumes, chaff
        tri_verts: list[float] = []
        line_verts: list[float] = []

        # Aircraft bank-twisted ribbons (0.10 s resolution + gentle wing-vector smoothing)
        hist_start = max(0, frame_idx - 320)
        step_h = 2
        for side, col, ecol in (
            ("blue", (0.14, 0.42, 1.0, 0.46), (0.72, 0.88, 1.0, 0.90)),
            ("red", (0.90, 0.16, 0.42, 0.46), (1.0, 0.72, 0.82, 0.90)),
        ):
            pts = []
            for hi in range(hist_start, frame_idx + 1, step_h):
                jf = trajectory["frames"][hi][side]
                if not jf["alive"] and hi > hist_start and not trajectory["frames"][hi - 1][side]["alive"]:
                    continue
                _, w_hat, _ = fighter_basis(jf["heading"], jf["pitch"], jf["bank"])
                pts.append((np.asarray(jf["pos"], dtype=np.float32) * 0.001, w_hat.astype(np.float32)))
            if len(pts) >= 3:
                smoothed = [pts[0]]
                for k in range(1, len(pts) - 1):
                    w_avg = 0.25 * pts[k - 1][1] + 0.50 * pts[k][1] + 0.25 * pts[k + 1][1]
                    wn = float(np.linalg.norm(w_avg))
                    if wn > 1e-5:
                        w_avg = w_avg / wn
                    else:
                        w_avg = pts[k][1]
                    smoothed.append((pts[k][0], w_avg))
                smoothed.append(pts[-1])
                pts = smoothed
            self._append_ribbon(tri_verts, line_verts, pts, 0.19, col, ecol, terrain, drop_every=14)

        # Missile ribbons + plumes + seeker cones + datalink beams
        msl_hist: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for hi in range(max(0, frame_idx - 260), frame_idx + 1, 3):
            for mf in trajectory["frames"][hi]["missiles"]:
                p = np.asarray(mf["pos"], dtype=np.float32) * 0.001
                v = np.asarray(mf["vel"], dtype=np.float32)
                vn = max(float(np.linalg.norm(v)), 1e-3)
                vf = v / vn
                right = np.cross(vf, np.array([0.0, 0.0, 1.0], dtype=np.float32))
                rn = float(np.linalg.norm(right))
                right = right / rn if rn > 1e-3 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                msl_hist.setdefault(int(mf["uid"]), []).append((p, right))

        for m in frame["missiles"]:
            uid = int(m["uid"])
            mp = np.asarray(m["pos"], dtype=np.float32) * 0.001
            mv = np.asarray(m["vel"], dtype=np.float32)
            mfwd = mv / max(float(np.linalg.norm(mv)), 1e-3)
            mcol = (0.18, 0.56, 1.0, 0.38) if m["side"] == "blue" else (0.95, 0.24, 0.44, 0.42)
            mecol = (0.80, 0.92, 1.0, 0.85) if m["side"] == "blue" else (1.0, 0.78, 0.82, 0.88)
            self._append_ribbon(tri_verts, line_verts, msl_hist.get(uid, []), 0.065, mcol, mecol, terrain, drop_every=8)

            # Seeker cone (amber mid-course / red Pitbull STT / cyan memory / gold chaff)
            s_rgb = SEEKER_RGB.get(int(m["seeker_state"]), (1.0, 0.3, 0.3))
            cone_len = 2.6 if m["seeker_state"] == SEEKER_STT else 2.0
            self._append_cone(tri_verts, line_verts, mp, mfwd, cone_len, 22.0, s_rgb, alpha=0.14)

            # Booster plume flame
            if m["motor_burn"]:
                p_back = mp - mfwd * 0.85
                self._append_chaff(tri_verts, p_back, 0.09, 0.90)

            # Dashed datalink beam from shooter -> missile
            if m["dl_alive"]:
                sh = frame["blue"] if m["side"] == "blue" else frame["red"]
                sp = np.asarray(sh["pos"], dtype=np.float32) * 0.001
                dl_col = (0.35, 0.85, 1.0, 0.75) if m["side"] == "blue" else (1.0, 0.65, 0.20, 0.75)
                n_dash = 14
                for d_i in range(0, n_dash, 2):
                    t0 = d_i / n_dash
                    t1 = (d_i + 1) / n_dash
                    a = sp + (mp - sp) * t0
                    b = sp + (mp - sp) * t1
                    line_verts.extend([*a, *dl_col, *b, *dl_col])

        # Subtle radar gimbal cone on Blue fighter when alive
        bf = frame["blue"]
        if bf["alive"] and bf["radar_locked"]:
            bp = np.asarray(bf["pos"], dtype=np.float32) * 0.001
            bfwd, _, _ = fighter_basis(bf["heading"], bf["pitch"], bf["bank"])
            self._append_cone(tri_verts, line_verts, bp, bfwd.astype(np.float32), 4.2, 24.0, (0.20, 0.75, 1.0), alpha=0.06)

        # Expanding chaff clouds
        for ch in frame["chaff"]:
            cp = np.asarray(ch["pos"], dtype=np.float32) * 0.001
            age = float(ch["age"])
            rad = 0.09 + 0.14 * min(1.0, age / 1.5)
            alpha = max(0.08, 0.58 * math.exp(-age / 3.2))
            self._append_chaff(tri_verts, cp, rad, alpha)

        # 3. Solid silhouette meshes with crisp white Tacview outline
        self.prog_mesh["u_mvp"].write(mvp.T.tobytes())
        labels: list[dict[str, Any]] = []

        for side, rgb, mesh_key, cs in (
            ("blue", (0.11, 0.38, 1.0), trajectory.get("blue_mesh", "f16"), trajectory.get("blue_callsign", "VIPER-1")),
            ("red", (0.89, 0.12, 0.38), trajectory.get("red_mesh", "twin_tail"), trajectory.get("red_callsign", "BANDIT-1")),
        ):
            jf = frame[side]
            if not jf["alive"]:
                continue
            pos_km = np.asarray(jf["pos"], dtype=np.float32) * 0.001
            f_hat, w_hat, l_hat = fighter_basis(jf["heading"], jf["pitch"], jf["bank"])
            dist_cam = float(np.linalg.norm(pos_km - eye))
            scale = max(0.45, dist_cam * 0.052)
            model = _model_matrix(pos_km, f_hat.astype(np.float32), w_hat.astype(np.float32), l_hat.astype(np.float32), scale)
            self.prog_mesh["u_model"].write(model.T.tobytes())
            _, vao, _ = self.meshes[mesh_key]

            # Pass 1: white silhouette halo behind solid mesh (no depth write!)
            self.prog_mesh["u_inflate"].value = 0.048
            self.prog_mesh["u_flat"].value = 1.0
            self.prog_mesh["u_color"].value = (1.0, 1.0, 1.0)
            self.ctx.depth_mask = False
            vao.render()

            # Pass 2: crisp flat-shaded aircraft color cleanly on top
            self.ctx.depth_mask = True
            self.prog_mesh["u_inflate"].value = 0.0
            self.prog_mesh["u_flat"].value = 0.0
            self.prog_mesh["u_color"].value = rgb
            vao.render()

            scr = _project_point(mvp, pos_km, vp_w, vp_h)
            if scr is not None:
                blind_tag = " [BLIND]" if jf["rwr_blind"] else ""
                labels.append(
                    {
                        "x": scr[0],
                        "y": scr[1],
                        "color": "#3B82FF" if side == "blue" else "#F43F7A",
                        "lines": [
                            f"{cs} ({jf['profile']}){blind_tag}",
                            f"M {jf['mach']:.2f} | {jf['pos'][2]:.0f}m | {jf['nz']:.1f}G",
                        ],
                    }
                )

        for m in frame["missiles"]:
            pos_km = np.asarray(m["pos"], dtype=np.float32) * 0.001
            mv = np.asarray(m["vel"], dtype=np.float32)
            mfwd = mv / max(float(np.linalg.norm(mv)), 1e-3)
            right = np.cross(mfwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            rn = float(np.linalg.norm(right))
            right = right / rn if rn > 1e-3 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            up = np.cross(right, mfwd)
            dist_cam = float(np.linalg.norm(pos_km - eye))
            scale = max(0.32, dist_cam * 0.038)
            model = _model_matrix(pos_km, mfwd, right, up, scale)
            self.prog_mesh["u_model"].write(model.T.tobytes())
            _, vao, _ = self.meshes["missile"]

            self.prog_mesh["u_inflate"].value = 0.045
            self.prog_mesh["u_flat"].value = 1.0
            self.prog_mesh["u_color"].value = (1.0, 1.0, 1.0)
            self.ctx.depth_mask = False
            vao.render()

            self.ctx.depth_mask = True
            self.prog_mesh["u_inflate"].value = 0.0
            self.prog_mesh["u_flat"].value = 0.0
            self.prog_mesh["u_color"].value = (0.15, 0.55, 1.0) if m["side"] == "blue" else (0.95, 0.14, 0.34)
            vao.render()

            scr = _project_point(mvp, pos_km, vp_w, vp_h)
            if scr is not None:
                st = SEEKER_NAMES.get(int(m["seeker_state"]), "?")
                labels.append(
                    {
                        "x": scr[0],
                        "y": scr[1],
                        "color": SEEKER_HEX.get(int(m["seeker_state"]), "#FF4444"),
                        "lines": [f"{m['profile']} M{m['mach']:.2f}", st],
                    }
                )

        # 4. Draw translucent ribbons/cones/chaff after opaque meshes
        self.ctx.depth_mask = False
        self._draw_dynamic_buffers(mvp, tri_verts, line_verts, line_width=1.4)
        self.ctx.depth_mask = True

        raw = fbo.read(components=3)
        img = Image.frombytes("RGB", (vp_w, vp_h), raw).transpose(Image.FLIP_TOP_BOTTOM)
        return img, labels

    def _draw_tacview_labels(self, img: Image.Image, labels: list[dict[str, Any]], ox: int = 0, oy: int = 0) -> None:
        draw = ImageDraw.Draw(img, "RGBA")
        w, h = img.size
        compact = w < 600
        placed: list[tuple[int, int, int, int]] = []
        for idx, lb in enumerate(labels):
            ax, ay = int(ox + lb["x"]), int(oy + lb["y"])
            lines = lb["lines"][:1] if (compact and idx >= 2) else lb["lines"]
            font_use = _load_font(9, bold=True) if compact else self.font_sb
            font_sub = _load_font(9, bold=False) if compact else self.font_sm
            tw = max(draw.textlength(s, font=font_use if li == 0 else font_sub) for li, s in enumerate(lines)) + 8
            line_h = 11 if compact else 14
            th = len(lines) * line_h + 5

            candidates = [
                (ax + 16, ay - th - 14),
                (ax - int(tw) - 16, ay - th - 14),
                (ax + 16, ay + 14),
                (ax - int(tw) - 16, ay + 14),
                (ax + 24, ay - th // 2),
                (ax - int(tw) - 24, ay - th // 2),
                (ax - int(tw) // 2, ay - th - 26),
                (ax - int(tw) // 2, ay + 24),
            ]
            bx, by = candidates[idx % len(candidates)]
            bx = max(ox + 4, min(w - int(tw) - 4, bx))
            by = max(oy + 4, min(h - int(th) - 4, by))
            for cx, cy in candidates:
                cx = max(ox + 4, min(w - int(tw) - 4, cx))
                cy = max(oy + 4, min(h - int(th) - 4, cy))
                clash = any(not (cx + tw + 2 < px0 or cx > px1 + 2 or cy + th + 2 < py0 or cy > py1 + 2) for px0, py0, px1, py1 in placed)
                if not clash:
                    bx, by = cx, cy
                    break
            placed.append((bx, by, bx + int(tw), by + int(th)))

            draw.line([(ax, ay), (bx + int(tw) // 2, by + th // 2)], fill=(255, 255, 255, 200), width=1)
            draw.rectangle([bx, by, bx + tw, by + th], fill=(248, 250, 253, 224), outline=lb["color"], width=2)
            for li, text in enumerate(lines):
                draw.text((bx + 4, by + 2 + li * line_h), text, fill="#111827", font=font_use if li == 0 else font_sub)

    def _draw_cmo_map(
        self,
        canvas: Image.Image,
        trajectory: dict[str, Any],
        frame_idx: int,
        map_w: int,
        map_h: int,
    ) -> None:
        assert self._map_cache is not None
        m_img = self._map_cache.copy()
        draw = ImageDraw.Draw(m_img, "RGBA")
        span = self._map_bounds_km * 1000.0

        def _to_px(pos: np.ndarray) -> tuple[float, float]:
            sx = (0.62 + float(pos[0]) / (2.0 * span)) * map_w
            sy = (0.36 - float(pos[1]) / (2.0 * span)) * map_h
            return sx, sy

        frame = trajectory["frames"][frame_idx]
        # Range rings centered on Blue fighter
        bf = frame["blue"]
        bx, by = _to_px(bf["pos"])
        for r_km in (5.0, 10.0, 15.0):
            rr = r_km * 1000.0 / (2.0 * span) * map_w
            draw.ellipse([bx - rr, by - rr, bx + rr, by + rr], outline=(160, 220, 255, 65), width=1)
            draw.text((bx + rr * 0.72, by - rr * 0.72), f"{int(r_km)}km", fill=(200, 235, 255, 130), font=self.font_sm)

        # Past tracks
        for side, col in (("blue", (80, 155, 255, 185)), ("red", (255, 80, 120, 185))):
            pts = [_to_px(trajectory["frames"][hi][side]["pos"]) for hi in range(0, frame_idx + 1, 6)]
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=2)

        # NATO-style units & callsign blocks
        for side, fill, label in (
            ("blue", "#2B7BFF", trajectory.get("blue_callsign", "VIPER-1")),
            ("red", "#F43F5E", trajectory.get("red_callsign", "BANDIT-1")),
        ):
            jf = frame[side]
            if not jf["alive"]:
                continue
            sx, sy = _to_px(jf["pos"])
            hdg = jf["heading"]
            vx = math.cos(hdg) * 18.0
            vy = -math.sin(hdg) * 18.0
            draw.line([(sx, sy), (sx + vx, sy + vy)], fill=fill, width=2)
            # Half-circle/diamond tactical symbol
            if side == "blue":
                draw.rectangle([sx - 6, sy - 6, sx + 6, sy + 6], outline="#FFFFFF", fill=fill, width=1)
            else:
                draw.polygon([(sx, sy - 8), (sx + 7, sy), (sx, sy + 8), (sx - 7, sy)], outline="#FFFFFF", fill=fill)
            crs = (90.0 - math.degrees(hdg)) % 360.0
            kts = jf["speed"] * 1.94384
            draw.text((sx + 9, sy - 14), f"{label}", fill="#FFFFFF", font=self.font_sb)
            draw.text((sx + 9, sy - 1), f"{crs:03.0f}deg {kts:.0f}kts", fill="#DCE6F2", font=self.font_sm)

        # Missiles & DL beams
        for m in frame["missiles"]:
            mx, my = _to_px(m["pos"])
            hx, hy = _to_px(m["pos"] + m["vel"] * 1.8)
            col = SEEKER_HEX.get(int(m["seeker_state"]), "#FF4444")
            if m["dl_alive"]:
                sh = frame["blue"] if m["side"] == "blue" else frame["red"]
                sx, sy = _to_px(sh["pos"])
                draw.line([(sx, sy), (mx, my)], fill=(255, 220, 120, 110), width=1)
            draw.line([(mx, my), (hx, hy)], fill=col, width=2)
            draw.ellipse([mx - 3, my - 3, mx + 3, my + 3], fill=col, outline="#FFFFFF")

        # Scale bar bottom-right of map
        bar_px = 5000.0 / (2.0 * span) * map_w
        sbx = map_w - bar_px - 14
        sby = map_h - 18
        draw.line([(sbx, sby), (sbx + bar_px, sby)], fill="#FFFFFF", width=2)
        draw.line([(sbx, sby - 5), (sbx, sby + 2)], fill="#FFFFFF", width=2)
        draw.line([(sbx + bar_px, sby - 5), (sbx + bar_px, sby + 2)], fill="#FFFFFF", width=2)
        draw.text((sbx + bar_px * 0.5 - 14, sby - 16), "5 km", fill="#FFFFFF", font=self.font_sm)

        # Top CMO status ribbon
        t = float(frame["t"])
        draw.rectangle([0, 0, map_w, 26], fill=(22, 26, 30, 215))
        header = f"BVR TACTICAL DISPLAY  |  T+{t:05.2f}s  |  {trajectory.get('title', '')}"
        draw.text((10, 6), header[:72], fill="#E5E7EB", font=self.font_sb)

        canvas.paste(m_img, (0, 0))

    def _draw_rwr_scope(self, draw: ImageDraw.ImageDraw, cx: int, cy: int, rad: int, bf: dict[str, Any]) -> None:
        """Draw circular green ALR-56-style RWR threat scope."""
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill="#061409", outline="#32D74B", width=2)
        for f in (0.35, 0.70):
            rr = int(rad * f)
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline="#1C5C2A", width=1)
        draw.line([(cx - rad, cy), (cx + rad, cy)], fill="#1C5C2A", width=1)
        draw.line([(cx, cy - rad), (cx, cy + rad)], fill="#1C5C2A", width=1)

        if bf["rwr_blind"]:
            draw.text((cx - 32, cy - 8), "RWR BLIND", fill="#FF453A", font=self.font_sb)
            return

        bp = np.asarray(bf["pos"], dtype=np.float64)
        hdg = float(bf["heading"])
        for th in bf.get("rwr_threats", []):
            rel = np.asarray(th["pos"], dtype=np.float64) - bp
            rng = max(1.0, float(np.linalg.norm(rel)))
            ang = math.atan2(rel[1], rel[0]) - hdg
            # Forward = up on RWR scope
            frac = min(0.90, max(0.18, rng / 18000.0))
            tx = cx - math.sin(ang) * rad * frac
            ty = cy - math.cos(ang) * rad * frac
            sym = "M" if th["pitbull"] else "12"
            col = "#FF453A" if th["pitbull"] else "#32D74B"
            draw.ellipse([tx - 7, ty - 7, tx + 7, ty + 7], outline=col, width=1)
            draw.text((tx - 4, ty - 6), sym[0], fill=col, font=self.font_sb)

    def _draw_cmo_sidebar(
        self,
        canvas: Image.Image,
        trajectory: dict[str, Any],
        frame_idx: int,
        x0: int,
        side_w: int,
        full_h: int,
    ) -> None:
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.rectangle([x0, 0, x0 + side_w, full_h], fill="#24282E")
        draw.line([(x0, 0), (x0, full_h)], fill="#3E4550", width=1)

        frame = trajectory["frames"][frame_idx]
        bf = frame["blue"]
        t = float(frame["t"])
        crs = (90.0 - math.degrees(bf["heading"])) % 360.0
        kts = bf["speed"] * 1.94384

        y = 10
        draw.rectangle([x0 + 8, y, x0 + side_w - 8, y + 40], fill="#1A1D22", outline="#444C56")
        draw.text((x0 + 16, y + 6), "UNIT STATUS", fill="#9CA3AF", font=self.font_sm)
        draw.text((x0 + 16, y + 20), f"{trajectory.get('blue_callsign', 'VIPER-1')}  [{bf['profile']}]", fill="#60A5FA", font=self.font_md)
        y += 48

        rows = [
            ("Course", f"{crs:03.0f} deg"),
            ("TAS", f"{kts:.0f} kts (M {bf['mach']:.2f})"),
            ("ASL Alt", f"{bf['pos'][2]:.0f} m"),
            ("Bank / G", f"{math.degrees(bf['bank']):+.0f} deg / {bf['nz']:.1f} G"),
            ("Chaff", f"{bf['chaff_left']} / 6"),
            ("Missiles", f"{bf['ammo_left']} x {bf['missile_profile']}"),
            ("Radar", "STT LOCK" if bf["radar_locked"] else "SEARCH"),
        ]
        for label, val in rows:
            draw.text((x0 + 14, y), label, fill="#9CA3AF", font=self.font_sm)
            draw.text((x0 + 88, y), val, fill="#F3F4F6", font=self.font_sb)
            y += 19

        # RWR Blind warning banner
        y += 4
        if bf["rwr_blind"]:
            draw.rectangle([x0 + 8, y, x0 + side_w - 8, y + 24], fill="#7F1D1D", outline="#EF4444", width=1)
            draw.text((x0 + 16, y + 5), f"RWR BLIND (STALE {bf['rwr_age']:.1f}s)", fill="#FECACA", font=self.font_sb)
        else:
            draw.rectangle([x0 + 8, y, x0 + side_w - 8, y + 24], fill="#14321D", outline="#22C55E", width=1)
            draw.text((x0 + 16, y + 5), "RWR COVERAGE: NOMINAL", fill="#86EFAC", font=self.font_sb)
        y += 32

        # Threat missile status box
        enemy_msls = [m for m in frame["missiles"] if m["side"] == "red"]
        draw.rectangle([x0 + 8, y, x0 + side_w - 8, y + 68], fill="#1A1D22", outline="#444C56")
        draw.text((x0 + 16, y + 5), "PRIMARY THREAT", fill="#9CA3AF", font=self.font_sm)
        if enemy_msls:
            em = enemy_msls[0]
            rng_km = float(np.linalg.norm(em["pos"] - bf["pos"])) / 1000.0
            scol = SEEKER_HEX.get(int(em["seeker_state"]), "#FF4444")
            draw.text((x0 + 16, y + 21), f"{em['profile']}  M {em['mach']:.2f}", fill="#FFFFFF", font=self.font_sb)
            draw.text((x0 + 16, y + 36), f"RNG {rng_km:.1f} km  Vrad {em['v_rad']:+.0f} m/s", fill="#D1D5DB", font=self.font_sm)
            draw.text((x0 + 16, y + 50), SEEKER_NAMES.get(int(em["seeker_state"]), "?"), fill=scol, font=self.font_sb)
        else:
            draw.text((x0 + 16, y + 28), "NO ACTIVE THREAT", fill="#86EFAC", font=self.font_sb)
        y += 78

        # Circular ALR-56 RWR Threat Scope
        rwr_rad = min(56, (side_w - 40) // 2)
        self._draw_rwr_scope(draw, x0 + side_w // 2, y + rwr_rad + 2, rwr_rad, bf)
        y += rwr_rad * 2 + 16

        # Combat Event Log ticker
        draw.text((x0 + 12, y), "EVENT LOG", fill="#9CA3AF", font=self.font_sm)
        y += 15
        recent = [(et, msg) for et, msg in trajectory.get("events", []) if et <= t + 1e-6][-6:]
        for et, msg in recent:
            draw.text((x0 + 12, y), f"{et:04.1f}s {msg[:29]}", fill="#CBD5E1", font=self.font_xs)
            y += 14
            if y > full_h - 24:
                break

        # Final outcome pill
        if frame_idx >= len(trajectory["frames"]) - 2 and trajectory.get("outcome"):
            out_txt = trajectory["outcome"].upper().replace("_", " ")
            bg = "#14532D" if "SURVIV" in out_txt or out_txt == "WIN" else "#7F1D1D"
            draw.rectangle([x0 + 8, full_h - 28, x0 + side_w - 8, full_h - 6], fill=bg, outline="#FFFFFF", width=1)
            draw.text((x0 + 18, full_h - 23), f"RESULT: {out_txt}", fill="#FFFFFF", font=self.font_sb)

    def render_frame(
        self,
        trajectory: dict[str, Any],
        frame_idx: int,
        terrain: TerrainMap,
        cam_mode: int = 1,
    ) -> Image.Image:
        """Render a full composited CMO + Tacview frame as a PIL RGB image."""
        frame_idx = int(np.clip(frame_idx, 0, len(trajectory["frames"]) - 1))
        side_w = 240 if self.width >= 900 else 200
        main_w = self.width - side_w
        self.ensure_terrain(terrain, main_w, self.height)

        canvas = Image.new("RGB", (self.width, self.height), (24, 28, 34))
        if cam_mode == 1:
            # CMO Top-Down Map + bottom-left Tacview 3D PiP
            self._draw_cmo_map(canvas, trajectory, frame_idx, main_w, self.height)
            pip_w = int(main_w * 0.48)
            pip_h = int(self.height * 0.45)
            pip_x, pip_y = 10, self.height - pip_h - 10
            img3d, labels = self._render_3d_viewport(trajectory, frame_idx, terrain, pip_w, pip_h, cam_mode=2)
            self._draw_tacview_labels(img3d, labels)
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([pip_x - 2, pip_y - 20, pip_x + pip_w + 2, pip_y + pip_h + 2], fill="#1F242B", outline="#E5E7EB", width=2)
            draw.text((pip_x + 6, pip_y - 16), "3D Tactical View", fill="#F3F4F6", font=self.font_sb)
            canvas.paste(img3d, (pip_x, pip_y))
        else:
            # Full Tacview 3D viewport
            img3d, labels = self._render_3d_viewport(trajectory, frame_idx, terrain, main_w, self.height, cam_mode=cam_mode)
            self._draw_tacview_labels(img3d, labels)
            canvas.paste(img3d, (0, 0))
            draw = ImageDraw.Draw(canvas, "RGBA")
            draw.rectangle([0, 0, main_w, 26], fill=(22, 26, 30, 190))
            t = float(trajectory["frames"][frame_idx]["t"])
            cam_names = {2: "ORBIT", 3: "CHASE", 4: "MISSILE"}
            draw.text((10, 6), f"3D TACTICAL [{cam_names.get(cam_mode, '3D')}]  |  T+{t:05.2f}s  |  {trajectory.get('title', '')}", fill="#F3F4F6", font=self.font_sb)

        self._draw_cmo_sidebar(canvas, trajectory, frame_idx, main_w, side_w, self.height)
        return canvas


def render_gif(
    renderer: CMOTacviewRenderer,
    trajectory: dict[str, Any],
    terrain: TerrainMap,
    output_path: str | Path,
    cam_mode: int = 1,
    fps: int = 12,
    frame_stride: int = 4,
) -> Path:
    """Render a trajectory into an optimized quantized GIF."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_pil = []
    n = len(trajectory["frames"])
    for idx in range(0, n, frame_stride):
        im = renderer.render_frame(trajectory, idx, terrain, cam_mode=cam_mode)
        frames_pil.append(im.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
    # Hold final result briefly
    if frames_pil:
        frames_pil.extend([frames_pil[-1]] * 6)
    duration_ms = int(round(1000.0 / fps))
    frames_pil[0].save(
        out,
        save_all=True,
        append_images=frames_pil[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out


def render_side_by_side_gif(
    renderer: CMOTacviewRenderer,
    traj_left: dict[str, Any],
    traj_right: dict[str, Any],
    terrain: TerrainMap,
    output_path: str | Path,
    title_left: str = "UNTRAINED (EPISODE 1)",
    title_right: str = "TRAINED PPO AGENT",
    cam_mode: int = 2,
    fps: int = 12,
    frame_stride: int = 5,
    panel_size: tuple[int, int] = (540, 340),
) -> Path:
    """Render two episodes side-by-side into a single GitHub-ready comparison GIF."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pw, ph = panel_size
    n_max = max(len(traj_left["frames"]), len(traj_right["frames"]))
    frames_out = []
    font = _load_font(13, bold=True)

    for idx in range(0, n_max, frame_stride):
        il = renderer.render_frame(traj_left, min(idx, len(traj_left["frames"]) - 1), terrain, cam_mode=cam_mode).resize((pw, ph), Image.Resampling.LANCZOS)
        ir = renderer.render_frame(traj_right, min(idx, len(traj_right["frames"]) - 1), terrain, cam_mode=cam_mode).resize((pw, ph), Image.Resampling.LANCZOS)
        comp = Image.new("RGB", (pw * 2 + 4, ph + 28), (18, 22, 28))
        draw = ImageDraw.Draw(comp)
        draw.text((12, 6), title_left, fill="#F87171", font=font)
        draw.text((pw + 16, 6), title_right, fill="#34D399", font=font)
        comp.paste(il, (0, 28))
        comp.paste(ir, (pw + 4, 28))
        frames_out.append(comp.quantize(colors=128, method=Image.Quantize.FASTOCTREE))

    if frames_out:
        frames_out.extend([frames_out[-1]] * 8)
    frames_out[0].save(
        out,
        save_all=True,
        append_images=frames_out[1:],
        duration=int(round(1000.0 / fps)),
        loop=0,
        optimize=True,
    )
    return out
