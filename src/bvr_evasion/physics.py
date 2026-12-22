"""True 3D BVR flight kinematics, shared terrain LOS, triple-gate seeker, and RWR blind cones."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from bvr_evasion.profiles import AirframeProfile, MissileProfile

GRAVITY: float = 9.80665
PHYSICS_DT: float = 0.05  # 20 Hz physics substeps (4 per 0.20 s RL decision)
WORLD_HALF_SIZE: float = 30000.0  # 60 km x 60 km arena

SEEKER_MIDCOURSE = 0
SEEKER_STT = 1
SEEKER_MEMORY = 2
SEEKER_SEDUCED = 3
SEEKER_TRASHED = 4

SEEKER_NAMES: dict[int, str] = {
    SEEKER_MIDCOURSE: "MID-COURSE / DL",
    SEEKER_STT: "PITBULL / STT",
    SEEKER_MEMORY: "MEMORY COAST",
    SEEKER_SEDUCED: "CHAFF SEDUCED",
    SEEKER_TRASHED: "TRASHED",
}


def air_density_ratio(alt_m: float) -> float:
    """Exponential atmosphere density ratio rho(h) / rho_0."""
    return math.exp(-max(0.0, float(alt_m)) / 8500.0)


def speed_of_sound(alt_m: float) -> float:
    """Approximate tropospheric speed of sound in m/s."""
    return max(295.0, 340.3 - 0.004 * max(0.0, min(float(alt_m), 11500.0)))


def wrap_angle(rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _dot3(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def _norm3(v: np.ndarray) -> float:
    return math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


def _acos_deg_clamped(cos_val: float) -> float:
    return math.degrees(math.acos(-1.0 if cos_val < -1.0 else (1.0 if cos_val > 1.0 else cos_val)))


def _asin_deg_clamped(sin_val: float) -> float:
    return math.degrees(math.asin(-1.0 if sin_val < -1.0 else (1.0 if sin_val > 1.0 else sin_val)))


_TERRAIN_GRID_N = 257
_TERRAIN_STEP = (2.0 * WORLD_HALF_SIZE) / (_TERRAIN_GRID_N - 1)
_TERRAIN_INV_STEP = (_TERRAIN_GRID_N - 1) / (2.0 * WORLD_HALF_SIZE)
_TERRAIN_AXIS = np.linspace(-WORLD_HALF_SIZE, WORLD_HALF_SIZE, _TERRAIN_GRID_N, dtype=np.float64)
_TERRAIN_GX, _TERRAIN_GY = np.meshgrid(_TERRAIN_AXIS, _TERRAIN_AXIS)
_UNIT_X = np.array((1.0, 0.0, 0.0), dtype=np.float64)


def fighter_basis(heading: float, pitch: float, bank: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed body basis (forward, right_wing, canopy_up) in ENU."""
    ch, sh = math.cos(heading), math.sin(heading)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cb, sb = math.cos(bank), math.sin(bank)

    f_hat = np.array((cp * ch, cp * sh, sp), dtype=np.float64)
    u0x, u0y, u0z = -sp * ch, -sp * sh, cp

    # Positive bank = right wing down
    w_hat = np.array((cb * sh - sb * u0x, -cb * ch - sb * u0y, -sb * u0z), dtype=np.float64)
    l_hat = np.array((sb * sh + cb * u0x, -sb * ch + cb * u0y, cb * u0z), dtype=np.float64)
    return f_hat, w_hat, l_hat


def effective_rcs(base_rcs: float, u_los_from_sensor: np.ndarray, target_fwd: np.ndarray) -> float:
    """Aspect-dependent RCS peaking slightly when broadside (90 deg beam)."""
    cos_asp = _clamp(-_dot3(u_los_from_sensor, target_fwd), -1.0, 1.0)
    sin2 = 1.0 - cos_asp * cos_asp
    return base_rcs * (1.0 + 1.8 * sin2)


def segment_cpa_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> float:
    """Minimum distance between two linearly moving points during one substep."""
    rx = float(p0[0] - q0[0])
    ry = float(p0[1] - q0[1])
    rz = float(p0[2] - q0[2])
    dx = float((p1[0] - p0[0]) - (q1[0] - q0[0]))
    dy = float((p1[1] - p0[1]) - (q1[1] - q0[1]))
    dz = float((p1[2] - p0[2]) - (q1[2] - q0[2]))
    denom = dx * dx + dy * dy + dz * dz
    if denom < 1e-9:
        return math.sqrt(rx * rx + ry * ry + rz * rz)
    t_star = _clamp(-(rx * dx + ry * dy + rz * dz) / denom, 0.0, 1.0)
    mx = rx + t_star * dx
    my = ry + t_star * dy
    mz = rz + t_star * dz
    return math.sqrt(mx * mx + my * my + mz * mz)


class TerrainMap:
    """Shared procedural mountain-ridge heightmap used by both physics and renderer."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.phase_a = float(rng.uniform(0.0, 2.0 * math.pi))
        self.phase_b = float(rng.uniform(0.0, 2.0 * math.pi))
        self.angle_a = float(rng.uniform(0.0, math.pi))
        self.peaks: list[tuple[float, float, float, float]] = []
        # Place 5 scenic ridges/peaks across the arena (height 750..1650 m, sigma 2.6..4.8 km)
        for _ in range(5):
            px = float(rng.uniform(-16000.0, 16000.0))
            py = float(rng.uniform(-16000.0, 16000.0))
            amp = float(rng.uniform(750.0, 1650.0))
            sigma = float(rng.uniform(2600.0, 4800.0))
            self.peaks.append((px, py, amp, sigma))
        self._grid_n = _TERRAIN_GRID_N
        self._grid_min = -WORLD_HALF_SIZE
        self._grid_inv_step = _TERRAIN_INV_STEP
        self._grid = self._eval_analytic(_TERRAIN_GX, _TERRAIN_GY)
        self.max_height = float(self._grid.max())

    def _eval_analytic(self, xa: np.ndarray, ya: np.ndarray) -> np.ndarray:
        """Evaluate analytic terrain heightmap over 2D coordinate arrays."""
        ca, sa = math.cos(self.angle_a), math.sin(self.angle_a)
        u = xa * ca + ya * sa
        v = -xa * sa + ya * ca

        z = 260.0 + 180.0 * np.sin(u / 5200.0 + self.phase_a) * np.cos(v / 6400.0 + self.phase_b)
        z = z + 120.0 * np.sin(u / 2100.0 - v / 2900.0 + self.phase_b)
        z = z + 75.0 * np.cos(xa / 1200.0 + self.phase_a) * np.sin(ya / 1350.0)
        z = z + 42.0 * np.sin(u / 680.0 + v / 820.0) * np.cos(u / 950.0 - v / 620.0)
        z = np.maximum(0.0, z)

        for px, py, amp, sigma in self.peaks:
            d2 = (xa - px) ** 2 + (ya - py) ** 2
            ridge = 1.0 + 0.16 * np.sin((xa - px) / 520.0 + (ya - py) / 680.0)
            z = z + amp * np.exp(-d2 / (2.0 * sigma * sigma)) * ridge
        return z

    def height(self, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        """Evaluate terrain elevation (m ASL) via cached 257x257 bilinear heightmap LUT."""
        if isinstance(x, (int, float, np.floating, np.integer)) and isinstance(
            y, (int, float, np.floating, np.integer)
        ):
            n_max = self._grid_n - 1
            fx = (float(x) - self._grid_min) * self._grid_inv_step
            fy = (float(y) - self._grid_min) * self._grid_inv_step
            if fx <= 0.0:
                ix0, tx = 0, 0.0
            elif fx >= n_max:
                ix0, tx = n_max - 1, 1.0
            else:
                ix0 = int(fx)
                tx = fx - ix0
            if fy <= 0.0:
                iy0, ty = 0, 0.0
            elif fy >= n_max:
                iy0, ty = n_max - 1, 1.0
            else:
                iy0 = int(fy)
                ty = fy - iy0
            g = self._grid
            row0 = g[iy0]
            row1 = g[iy0 + 1]
            z00 = float(row0[ix0])
            z10 = float(row0[ix0 + 1])
            z01 = float(row1[ix0])
            z11 = float(row1[ix0 + 1])
            z0 = z00 + (z10 - z00) * tx
            z1 = z01 + (z11 - z01) * tx
            return z0 + (z1 - z0) * ty

        n_max = self._grid_n - 1
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        fx = np.clip((xa - self._grid_min) * self._grid_inv_step, 0.0, float(n_max))
        fy = np.clip((ya - self._grid_min) * self._grid_inv_step, 0.0, float(n_max))
        ix0 = np.minimum(fx.astype(np.intp), n_max - 1)
        iy0 = np.minimum(fy.astype(np.intp), n_max - 1)
        tx = fx - ix0
        ty = fy - iy0
        g = self._grid
        z00 = g[iy0, ix0]
        z10 = g[iy0, ix0 + 1]
        z01 = g[iy0 + 1, ix0]
        z11 = g[iy0 + 1, ix0 + 1]
        z0 = z00 + (z10 - z00) * tx
        z1 = z01 + (z11 - z01) * tx
        return z0 + (z1 - z0) * ty

    def has_los(self, p1: np.ndarray, p2: np.ndarray, samples: int = 16) -> bool:
        """Return False if terrain occludes the straight segment between `p1` and `p2`."""
        p1z = float(p1[2])
        p2z = float(p2[2])
        ceil = self.max_height + 5.0
        if p1z > ceil and p2z > ceil:
            return True
        p1x, p1y = float(p1[0]), float(p1[1])
        dx = float(p2[0]) - p1x
        dy = float(p2[1]) - p1y
        dz = p2z - p1z
        inv = 0.90 / max(1, samples - 1)
        for i in range(samples):
            t = 0.05 + i * inv
            if p1z + t * dz <= self.height(p1x + t * dx, p1y + t * dy) + 5.0:
                return False
        return True


@dataclass
class ChaffPuff:
    """Drifting 3D chaff cloud with rapid aerodynamic deceleration and RCS bloom."""

    uid: int
    owner: str
    pos: np.ndarray
    vel: np.ndarray
    age: float = 0.0
    max_age: float = 6.0

    def rcs(self) -> float:
        """Peak RCS ~14 m^2 during bloom (0.3..1.8 s), fading cleanly over 6 s."""
        if self.age >= self.max_age:
            return 0.0
        rise = min(1.0, self.age / 0.35)
        decay = math.exp(-max(0.0, self.age - 1.2) / 2.2)
        return 14.0 * rise * decay

    def step(self, dt: float) -> None:
        self.age += dt
        drag = math.exp(-dt / 0.45)
        self.vel[0] *= drag
        self.vel[1] *= drag
        self.vel[2] = self.vel[2] * drag - 4.0 * (1.0 - drag)
        self.pos = self.pos + self.vel * dt

    @property
    def alive(self) -> bool:
        return self.age < self.max_age


@dataclass
class RWRTrackMemory:
    """Per-emitter RWR stale-track memory supporting canopy/belly blind cones."""

    valid: bool = False
    blind: bool = False
    age: float = 0.0
    last_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    last_vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    last_seeker_state: int = SEEKER_MIDCOURSE
    last_pitbull: bool = False
    last_motor_burn: bool = False
    last_look_down: bool = False
    blind_logged: bool = False


@dataclass
class FighterState:
    """3D point-mass fighter state with energy tracking, RWR memory, and weapons."""

    side: str
    callsign: str
    profile: AirframeProfile
    missile_profile: MissileProfile
    pos: np.ndarray
    vel: np.ndarray
    heading: float
    pitch: float
    bank: float = 0.0
    nz: float = 1.0
    throttle: float = 0.85
    chaff_left: int = 6
    chaff_cd: float = 0.0
    ammo_left: int = 2
    fire_cd: float = 0.0
    alive: bool = True
    crashed: bool = False
    energy_rate: float = 0.0
    last_speed: float = 0.0
    # Own radar lock state on opposing aircraft
    radar_locked: bool = False
    bandit_mem_pos: np.ndarray | None = None
    bandit_mem_vel: np.ndarray | None = None
    bandit_mem_age: float = 99.0
    rwr_mem: dict[int, RWRTrackMemory] = field(default_factory=dict)
    _basis_key: tuple[float, float, float] | None = field(default=None, init=False, repr=False, compare=False)
    _basis_val: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def speed(self) -> float:
        return _norm3(self.vel)

    def mach(self) -> float:
        return _norm3(self.vel) / speed_of_sound(float(self.pos[2]))

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (self.heading, self.pitch, self.bank)
        if self._basis_key != key or self._basis_val is None:
            self._basis_key = key
            self._basis_val = fighter_basis(self.heading, self.pitch, self.bank)
        return self._basis_val

    def step(
        self,
        roll_rate_cmd: float,
        nz_cmd: float,
        throttle_cmd: float,
        dt: float,
        terrain: TerrainMap,
    ) -> None:
        if not self.alive:
            return
        self.chaff_cd = max(0.0, self.chaff_cd - dt)
        self.fire_cd = max(0.0, self.fire_cd - dt)

        v_prev = _norm3(self.vel)
        alt_prev = float(self.pos[2])
        self.last_speed = v_prev

        self.bank = wrap_angle(self.bank + roll_rate_cmd * dt)
        self.throttle = _clamp(throttle_cmd, 0.0, 1.0)

        # Corner-speed aerodynamic G limit + 0.25 s actuator lag
        q_ratio = (v_prev / max(self.profile.corner_speed, 1.0)) ** 2
        g_avail = min(self.profile.max_g, max(2.2, self.profile.max_g * q_ratio))
        nz_target = _clamp(nz_cmd, -2.0, g_avail)
        self.nz += (nz_target - self.nz) * min(1.0, dt / 0.25)

        f_hat, _, l_hat = self.basis()
        rho = air_density_ratio(alt_prev)

        thrust = self.throttle * self.profile.thrust_accel * (rho ** 0.65)
        drag = rho * (
            self.profile.cd0 * v_prev * v_prev
            + self.profile.k_ind * (self.nz * self.nz) / max(v_prev, 110.0) ** 2
        )
        fx, fy, fz = float(f_hat[0]), float(f_hat[1]), float(f_hat[2])
        lx, ly, lz = float(l_hat[0]), float(l_hat[1]), float(l_hat[2])
        a_tan = thrust - drag - GRAVITY * fz

        lift_g = self.nz * GRAVITY
        alx = lift_g * lx
        aly = lift_g * ly
        alz = lift_g * lz - GRAVITY
        dot_lf = alx * fx + aly * fy + alz * fz
        apx = alx - dot_lf * fx
        apy = aly - dot_lf * fy
        apz = alz - dot_lf * fz

        nvx = float(self.vel[0]) + (a_tan * fx + apx) * dt
        nvy = float(self.vel[1]) + (a_tan * fy + apy) * dt
        nvz = float(self.vel[2]) + (a_tan * fz + apz) * dt
        new_spd = math.sqrt(nvx * nvx + nvy * nvy + nvz * nvz)
        max_spd_alt = self.profile.max_speed * (0.94 + 0.14 * min(alt_prev / 11000.0, 1.0))
        clamped_spd = _clamp(new_spd, 90.0, max_spd_alt)
        if new_spd > 1e-6:
            scale = clamped_spd / new_spd
            nvx *= scale
            nvy *= scale
            nvz *= scale

        self.vel[0] = nvx
        self.vel[1] = nvy
        self.vel[2] = nvz
        px = _clamp(float(self.pos[0]) + nvx * dt, -WORLD_HALF_SIZE, WORLD_HALF_SIZE)
        py = _clamp(float(self.pos[1]) + nvy * dt, -WORLD_HALF_SIZE, WORLD_HALF_SIZE)
        pz = float(self.pos[2]) + nvz * dt
        self.pos[0] = px
        self.pos[1] = py
        self.pos[2] = pz

        self.heading = math.atan2(nvy, nvx)
        horiz = max(1e-3, math.hypot(nvx, nvy))
        self.pitch = _clamp(math.atan2(nvz, horiz), -1.35, 1.35)

        # Specific excess energy rate dE/dt ~ d(alt + v^2/(2g))/dt
        e_prev = alt_prev + (v_prev * v_prev) / (2.0 * GRAVITY)
        e_now = pz + (clamped_spd * clamped_spd) / (2.0 * GRAVITY)
        self.energy_rate = (e_now - e_prev) / max(dt, 1e-6)

        # Terrain floor / crash check
        ground = float(terrain.height(px, py))
        if pz <= ground + 35.0:
            self.alive = False
            self.crashed = True
            self.pos[2] = ground + 5.0

    def update_radar_lock(self, target: FighterState | None, terrain: TerrainMap, dt: float) -> bool:
        """Update TWS/STT radar track on opposing fighter (gimbal, RCS, LOS, clutter)."""
        if not self.alive or target is None or not target.alive:
            self.radar_locked = False
            self.bandit_mem_age += dt
            return False

        rel = target.pos - self.pos
        rng = _norm3(rel)
        if rng < 1.0:
            self.radar_locked = True
            self.bandit_mem_pos = target.pos.copy()
            self.bandit_mem_vel = target.vel.copy()
            self.bandit_mem_age = 0.0
            return True

        u_los = rel / rng
        f_hat, _, _ = self.basis()
        t_fwd, _, _ = target.basis()
        off_bore = _acos_deg_clamped(_dot3(u_los, f_hat))
        eff_rcs = effective_rcs(target.profile.rcs, u_los, t_fwd)
        det_range = self.profile.radar_range * (max(eff_rcs, 0.01) / 2.0) ** 0.25

        target_agl = float(target.pos[2]) - float(terrain.height(float(target.pos[0]), float(target.pos[1])))
        look_down = (float(u_los[2]) < -0.05) or (target_agl < 1200.0)
        notch_w = 40.0 if look_down else 6.0
        v_rad = abs(_dot3(target.vel, u_los))

        locked = (
            rng <= det_range
            and off_bore <= self.profile.radar_gimbal_deg
            and terrain.has_los(self.pos, target.pos)
            and (v_rad > notch_w or rng < 6500.0)
        )
        self.radar_locked = locked
        if locked:
            self.bandit_mem_pos = target.pos.copy()
            self.bandit_mem_vel = target.vel.copy()
            self.bandit_mem_age = 0.0
        else:
            self.bandit_mem_age += dt
        return locked


@dataclass
class MissileState:
    """2-phase lofting BVR missile with recoverable DL, triple-gate seeker, and CPA fuse."""

    uid: int
    side: str
    target_side: str
    profile: MissileProfile
    pos: np.ndarray
    vel: np.ndarray
    launch_range: float
    age: float = 0.0
    active: bool = True
    seeker_state: int = SEEKER_MIDCOURSE
    dl_alive: bool = True
    pitbull: bool = False
    motor_burn: bool = True
    look_down: bool = False
    notch_timer: float = 0.0
    memory_timer: float = 0.0
    seduced_timer: float = 0.0
    seduced_chaff_uid: int | None = None
    track_pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    track_vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    prev_range: float = 1e9
    receding_timer: float = 0.0
    defeat_reason: str = ""
    scored_hit: bool = False
    pitbull_logged: bool = False
    dl_prev: bool = True
    last_v_rad: float = 0.0
    last_cmd_g: float = 0.0
    pn_nav_n: float = 4.0

    def speed(self) -> float:
        return _norm3(self.vel)

    def mach(self) -> float:
        return _norm3(self.vel) / speed_of_sound(float(self.pos[2]))

    def unit_vel(self) -> np.ndarray:
        s = _norm3(self.vel)
        if s < 1e-6:
            return _UNIT_X.copy()
        return self.vel / s

    def update_and_step(
        self,
        dt: float,
        shooter: FighterState | None,
        target: FighterState,
        target_prev_pos: np.ndarray,
        chaff_list: list[ChaffPuff],
        terrain: TerrainMap,
        rng: np.random.Generator,
        log_event: Any,
    ) -> None:
        if not self.active:
            return

        self.age += dt
        p_prev = self.pos.copy()
        self.motor_burn = self.age <= self.profile.burn_time

        rel_true = target.pos - self.pos
        r_true = _norm3(rel_true)
        u_true = rel_true / max(r_true, 1e-6)
        m_fwd = self.unit_vel()
        t_fwd, _, _ = target.basis()
        eff_rcs = effective_rcs(target.profile.rcs, u_true, t_fwd)

        target_agl = float(target.pos[2]) - float(terrain.height(float(target.pos[0]), float(target.pos[1])))
        self.look_down = (float(u_true[2]) < -0.05) or (target_agl < 1200.0)
        # In look-up geometry against clear sky there is no ground-clutter notch
        notch_width = 45.0 if self.look_down else 0.0
        v_rad = _dot3(target.vel, u_true)
        self.last_v_rad = v_rad

        off_bore_true = _acos_deg_clamped(_dot3(u_true, m_fwd))
        los_ok = terrain.has_los(self.pos, target.pos)

        # ---- Recoverable datalink check ----
        dl_now = False
        if self.profile.has_dl and shooter is not None and shooter.alive and shooter.radar_locked:
            s_to_m = self.pos - shooter.pos
            d_sm = _norm3(s_to_m)
            if d_sm > 1.0:
                u_sm = s_to_m / d_sm
                s_fwd, _, _ = shooter.basis()
                shooter_cone = _acos_deg_clamped(_dot3(u_sm, s_fwd))
                tail_cone = _acos_deg_clamped(_dot3(u_sm, m_fwd))
                dl_now = (
                    shooter_cone <= 70.0
                    and tail_cone <= 110.0
                    and terrain.has_los(shooter.pos, self.pos)
                )
        if self.age > 0.6 and dl_now != self.dl_prev:
            log_event(
                f"{self.side.upper()} {self.profile.name} DL "
                + ("RESTORED" if dl_now else "LOST (INS COAST)")
            )
            self.dl_prev = dl_now
        self.dl_alive = dl_now

        # ---- Seeker state machine ----
        in_notch = abs(v_rad) < notch_width
        pitbull_eff_range = self.profile.pitbull_range * (max(eff_rcs, 0.01) / 2.0) ** 0.25

        if self.seeker_state == SEEKER_MIDCOURSE:
            # Update INS track via shooter DL when available
            if self.dl_alive:
                # Realistic coarse shooter angular error (~0.4 deg)
                ang_noise = math.radians(0.4) * r_true
                self.track_pos = target.pos + rng.normal(0.0, ang_noise * 0.25, size=3)
                self.track_vel = target.vel.copy()
            else:
                self.track_pos = self.track_pos + self.track_vel * dt

            if self.profile.is_sarh:
                # Fox-1 (R-27ER): requires continuous shooter STT illumination for terminal guidance
                if (
                    r_true <= 14000.0
                    and shooter is not None
                    and shooter.radar_locked
                    and los_ok
                    and off_bore_true <= self.profile.gimbal_deg
                    and not in_notch
                ):
                    self.seeker_state = SEEKER_STT
                    self.pitbull = False
                    if not self.pitbull_logged:
                        self.pitbull_logged = True
                        log_event(f"{self.side.upper()} {self.profile.name} SARH TERMINAL LOCK ({r_true/1000:.1f} km)")
            else:
                # Fox-3 (ARH): autonomous Pitbull acquisition
                if r_true <= pitbull_eff_range and los_ok and off_bore_true <= self.profile.gimbal_deg:
                    if not in_notch:
                        self.seeker_state = SEEKER_STT
                        self.pitbull = True
                        self.memory_timer = 0.0
                        if not self.pitbull_logged:
                            self.pitbull_logged = True
                            log_event(f"{self.side.upper()} {self.profile.name} PITBULL ({r_true/1000:.1f} km)")
                    else:
                        self.pitbull = True
                        self.seeker_state = SEEKER_MEMORY
                        log_event(f"{self.side.upper()} {self.profile.name} PITBULL NOTCHED")

        elif self.seeker_state == SEEKER_STT:
            # SARH loses illumination immediately if shooter drops lock
            if self.profile.is_sarh and not (shooter is not None and shooter.alive and shooter.radar_locked):
                self.seeker_state = SEEKER_MEMORY
                self.memory_timer = 0.0
                log_event(f"{self.side.upper()} {self.profile.name} ILLUMINATION LOST")
            elif not los_ok:
                self.seeker_state = SEEKER_MEMORY
                self.memory_timer = 0.0
                self.defeat_reason = "terrain_mask"
                log_event(f"{self.side.upper()} {self.profile.name} TERRAIN MASKED")
            elif off_bore_true > self.profile.gimbal_deg:
                self.seeker_state = SEEKER_MEMORY
                self.memory_timer = 0.0
                self.defeat_reason = "gimbal"
                log_event(f"{self.side.upper()} {self.profile.name} GIMBAL EXCEEDED")
            else:
                if in_notch:
                    self.notch_timer += dt
                else:
                    self.notch_timer = max(0.0, self.notch_timer - dt * 1.5)

                # Deterministic Triple-Gate Chaff Check (Range x Velocity x Angle + RCS)
                seduced_uid = self._check_triple_gate_chaff(
                    chaff_list=chaff_list,
                    r_track=r_true,
                    u_track=u_true,
                    v_rad_track=v_rad,
                    eff_target_rcs=eff_rcs,
                    near_notch=(abs(v_rad) < notch_width + 30.0) or self.look_down,
                )
                if seduced_uid is not None:
                    self.seeker_state = SEEKER_SEDUCED
                    self.seduced_chaff_uid = seduced_uid
                    self.seduced_timer = 0.0
                    self.defeat_reason = "chaff"
                    log_event(f"{self.side.upper()} {self.profile.name} SEDUCED BY CHAFF")
                elif self.notch_timer >= 0.45:
                    self.seeker_state = SEEKER_MEMORY
                    self.memory_timer = 0.0
                    self.defeat_reason = "notch"
                    log_event(f"{self.side.upper()} {self.profile.name} NOTCHED -> MEMORY")
                else:
                    # Solid STT track with subtle low-altitude monopulse multipath noise (<80 m AGL)
                    mp_noise = 28.0 * (1.0 - target_agl / 80.0) if target_agl < 80.0 else 0.0
                    if mp_noise > 0.0:
                        self.track_pos = target.pos + rng.normal(0.0, mp_noise, size=3)
                    else:
                        self.track_pos = target.pos.copy()
                    self.track_vel = target.vel.copy()

        elif self.seeker_state == SEEKER_MEMORY:
            self.memory_timer += dt
            # Post-Pitbull DL re-cueing (Fox-3 only) keeps INS pointed toward true target
            if not self.profile.is_sarh and self.dl_alive:
                ang_noise = math.radians(0.4) * r_true
                self.track_pos = target.pos + rng.normal(0.0, ang_noise * 0.35, size=3)
                self.track_vel = target.vel.copy()
            else:
                self.track_pos = self.track_pos + self.track_vel * dt

            # Attempt STT re-acquisition if target exits notch & stays in cone/LOS
            can_reacq = (
                los_ok
                and off_bore_true <= self.profile.gimbal_deg
                and abs(v_rad) > notch_width + 12.0
                and (not self.profile.is_sarh or (shooter is not None and shooter.alive and shooter.radar_locked))
            )
            if can_reacq and r_true <= max(pitbull_eff_range, 14000.0):
                self.seeker_state = SEEKER_STT
                self.notch_timer = 0.0
                self.memory_timer = 0.0
                self.defeat_reason = ""
                log_event(f"{self.side.upper()} {self.profile.name} RE-ACQUIRED STT")
            elif self.memory_timer > (7.0 if (not self.profile.is_sarh and self.dl_alive) else 4.2):
                self.seeker_state = SEEKER_TRASHED
                self.active = False
                if not self.defeat_reason:
                    self.defeat_reason = "notch"
                log_event(f"{self.side.upper()} {self.profile.name} TRASHED ({self.defeat_reason})")
                return

        elif self.seeker_state == SEEKER_SEDUCED:
            self.seduced_timer += dt
            puff = next((c for c in chaff_list if c.uid == self.seduced_chaff_uid and c.alive), None)
            if puff is not None:
                self.track_pos = puff.pos.copy()
                self.track_vel = puff.vel.copy()
            else:
                self.track_pos = self.track_pos + self.track_vel * dt

            # Post-Pitbull DL can cue seeker back if target breaks cleanly out of notch
            if (
                not self.profile.is_sarh
                and self.dl_alive
                and los_ok
                and off_bore_true <= self.profile.gimbal_deg
                and abs(v_rad) > notch_width + 20.0
                and self.seduced_timer < 1.8
            ):
                self.seeker_state = SEEKER_STT
                self.seduced_chaff_uid = None
                self.notch_timer = 0.0
                self.defeat_reason = ""
                log_event(f"{self.side.upper()} {self.profile.name} DL RE-CUED OFF CHAFF")
            elif self.seduced_timer > 2.4 or puff is None:
                self.seeker_state = SEEKER_TRASHED
                self.active = False
                self.defeat_reason = "chaff"
                log_event(f"{self.side.upper()} {self.profile.name} TRASHED (chaff)")
                return

        # ---- 3D Guidance (range-aware loft + True Proportional Navigation) ----
        rvx = float(self.track_pos[0] - self.pos[0])
        rvy = float(self.track_pos[1] - self.pos[1])
        rvz = float(self.track_pos[2] - self.pos[2])
        r_trk = math.sqrt(rvx * rvx + rvy * rvy + rvz * rvz)
        inv_r_trk = 1.0 / max(r_trk, 1e-6)
        utx, uty, utz = rvx * inv_r_trk, rvy * inv_r_trk, rvz * inv_r_trk

        vx_rel = float(self.track_vel[0] - self.vel[0])
        vy_rel = float(self.track_vel[1] - self.vel[1])
        vz_rel = float(self.track_vel[2] - self.vel[2])
        vc = -(vx_rel * utx + vy_rel * uty + vz_rel * utz)
        spd = _norm3(self.vel)
        rho = air_density_ratio(float(self.pos[2]))

        inv_r2 = 1.0 / max(r_trk * r_trk, 1.0)
        ox = (rvy * vz_rel - rvz * vy_rel) * inv_r2
        oy = (rvz * vx_rel - rvx * vz_rel) * inv_r2
        oz = (rvx * vy_rel - rvy * vx_rel) * inv_r2

        pn_gain = self.pn_nav_n * max(vc, 150.0)
        apnx = pn_gain * (oy * utz - oz * uty)
        apny = pn_gain * (oz * utx - ox * utz)
        apnz = pn_gain * (ox * uty - oy * utx)

        mfx, mfy, mfz = float(m_fwd[0]), float(m_fwd[1]), float(m_fwd[2])

        # Range-aware lofting climb during boost on medium/long shots
        if (
            self.seeker_state == SEEKER_MIDCOURSE
            and self.launch_range > self.profile.loft_min_range
            and r_true > 6500.0
            and self.age < self.profile.burn_time * 1.1
        ):
            hn = math.hypot(utx, uty)
            if hn > 1e-3:
                cos_l = 0.9396926207859084  # cos(20 deg)
                sin_l = 0.3420201433256687  # sin(20 deg)
                lx = cos_l * (utx / hn)
                ly = cos_l * (uty / hn)
                lz = sin_l
                apnx = 0.35 * apnx + 78.0 * (lx - mfx)
                apny = 0.35 * apny + 78.0 * (ly - mfy)
                apnz = 0.35 * apnz + 78.0 * (lz - mfz)

        # Gravity compensation bias inside maneuver budget
        acx, acy, acz = apnx, apny, apnz + GRAVITY
        dot_am = acx * mfx + acy * mfy + acz * mfz
        alx = acx - dot_am * mfx
        aly = acy - dot_am * mfy
        alz = acz - dot_am * mfz
        a_lat_mag = math.sqrt(alx * alx + aly * aly + alz * alz)

        g_eff = min(self.profile.max_g, max(7.0, self.profile.max_g * rho * (spd / 520.0) ** 2))
        a_max = g_eff * GRAVITY
        if a_lat_mag > a_max:
            sc = a_max / a_lat_mag
            alx *= sc
            aly *= sc
            alz *= sc
            a_lat_mag = a_max
        self.last_cmd_g = a_lat_mag / GRAVITY

        thrust = self.profile.boost_accel if self.motor_burn else 0.0
        drag = rho * (
            self.profile.drag_k * spd * spd
            + self.profile.k_ind * ((a_lat_mag / GRAVITY) ** 2) / max(spd, 200.0) ** 2
        )
        a_tan = thrust - drag - GRAVITY * mfz

        nvx = float(self.vel[0]) + (a_tan * mfx + alx) * dt
        nvy = float(self.vel[1]) + (a_tan * mfy + aly) * dt
        nvz = float(self.vel[2]) + (a_tan * mfz + alz) * dt
        new_spd = math.sqrt(nvx * nvx + nvy * nvy + nvz * nvz)
        if new_spd > self.profile.max_speed:
            sc = self.profile.max_speed / new_spd
            nvx *= sc
            nvy *= sc
            nvz *= sc
            new_spd = self.profile.max_speed
        self.vel[0] = nvx
        self.vel[1] = nvy
        self.vel[2] = nvz
        self.pos[0] = float(self.pos[0]) + nvx * dt
        self.pos[1] = float(self.pos[1]) + nvy * dt
        self.pos[2] = float(self.pos[2]) + nvz * dt

        # ---- Terrain impact check ----
        m_ground = float(terrain.height(float(self.pos[0]), float(self.pos[1])))
        if float(self.pos[2]) <= m_ground + 5.0:
            self.active = False
            self.seeker_state = SEEKER_TRASHED
            self.defeat_reason = "terrain_impact"
            log_event(f"{self.side.upper()} {self.profile.name} IMPACTED TERRAIN")
            return

        # ---- Continuous Segment CPA Proximity Fuse ----
        if (
            self.age > 0.9
            and new_spd > 260.0
            and self.seeker_state in (SEEKER_STT, SEEKER_MEMORY)
            and self.memory_timer < 0.6
        ):
            cpa = segment_cpa_distance(p_prev, self.pos, target_prev_pos, target.pos)
            if cpa <= 22.0:
                self.active = False
                self.scored_hit = True
                target.alive = False
                log_event(f"SPLASH {target.callsign} BY {self.profile.name} (CPA={cpa:.1f}m)")
                return

        # ---- Kinematic stall & miss checks ----
        rx_a = float(target.pos[0] - self.pos[0])
        ry_a = float(target.pos[1] - self.pos[1])
        rz_a = float(target.pos[2] - self.pos[2])
        r_after = math.sqrt(rx_a * rx_a + ry_a * ry_a + rz_a * rz_a)
        if not self.motor_burn and new_spd < 250.0:
            self.active = False
            self.seeker_state = SEEKER_TRASHED
            self.defeat_reason = "kinematic"
            log_event(f"{self.side.upper()} {self.profile.name} KINEMATIC STALL")
            return
        if self.age > self.profile.burn_time and r_after > self.prev_range + 5.0:
            self.receding_timer += dt
            if self.receding_timer > 1.2:
                self.active = False
                self.seeker_state = SEEKER_TRASHED
                if not self.defeat_reason:
                    self.defeat_reason = "kinematic"
                log_event(f"{self.side.upper()} {self.profile.name} TRASHED ({self.defeat_reason})")
                return
        else:
            self.receding_timer = 0.0
        self.prev_range = r_after

        if self.age > 48.0:
            self.active = False
            self.seeker_state = SEEKER_TRASHED
            if not self.defeat_reason:
                self.defeat_reason = "kinematic"
            log_event(f"{self.side.upper()} {self.profile.name} BATTERY TIMEOUT")

    def _check_triple_gate_chaff(
        self,
        chaff_list: list[ChaffPuff],
        r_track: float,
        u_track: np.ndarray,
        v_rad_track: float,
        eff_target_rcs: float,
        near_notch: bool,
    ) -> int | None:
        """Deterministic Range x Velocity x Angle triple-gate chaff seduction test."""
        if not near_notch:
            return None
        for puff in chaff_list:
            if not puff.alive:
                continue
            p_rcs = puff.rcs()
            if p_rcs <= 0.85 * eff_target_rcs:
                continue
            rcx = float(puff.pos[0] - self.pos[0])
            rcy = float(puff.pos[1] - self.pos[1])
            rcz = float(puff.pos[2] - self.pos[2])
            r_c = math.sqrt(rcx * rcx + rcy * rcy + rcz * rcz)
            if abs(r_c - r_track) >= 160.0:
                continue
            inv_rc = 1.0 / max(r_c, 1e-6)
            ucx, ucy, ucz = rcx * inv_rc, rcy * inv_rc, rcz * inv_rc
            ang_deg = _acos_deg_clamped(ucx * float(u_track[0]) + ucy * float(u_track[1]) + ucz * float(u_track[2]))
            if ang_deg >= 5.5:
                continue
            v_rad_c = float(puff.vel[0]) * ucx + float(puff.vel[1]) * ucy + float(puff.vel[2]) * ucz
            if abs(v_rad_c - v_rad_track) >= 48.0:
                continue
            return puff.uid
        return None


def update_fighter_rwr(
    fighter: FighterState,
    missiles: list[MissileState],
    dt: float,
    log_event: Any,
) -> list[dict[str, Any]]:
    """Compute sorted incoming RWR threats with canopy/belly blind-cone memory."""
    _, _, l_hat = fighter.basis()
    lx, ly, lz = float(l_hat[0]), float(l_hat[1]), float(l_hat[2])
    active_ids = set()
    entries: list[dict[str, Any]] = []

    for msl in missiles:
        if not msl.active or msl.target_side != fighter.side:
            continue
        active_ids.add(msl.uid)
        mem = fighter.rwr_mem.setdefault(msl.uid, RWRTrackMemory())

        rx = float(msl.pos[0] - fighter.pos[0])
        ry = float(msl.pos[1] - fighter.pos[1])
        rz = float(msl.pos[2] - fighter.pos[2])
        rng = max(1.0, math.sqrt(rx * rx + ry * ry + rz * rz))
        inv_r = 1.0 / rng
        body_elev = _asin_deg_clamped((rx * inv_r) * lx + (ry * inv_r) * ly + (rz * inv_r) * lz)
        is_blind = abs(body_elev) > fighter.profile.rwr_elev_deg

        if not is_blind or not mem.valid:
            if mem.blind_logged and not is_blind:
                mem.blind_logged = False
            mem.valid = True
            mem.blind = False
            mem.age = 0.0
            mem.last_pos = msl.pos.copy()
            mem.last_vel = msl.vel.copy()
            mem.last_seeker_state = msl.seeker_state
            mem.last_pitbull = msl.pitbull
            mem.last_motor_burn = msl.motor_burn
            mem.last_look_down = msl.look_down
        else:
            mem.blind = True
            mem.age += dt
            if not mem.blind_logged and mem.age > 0.25:
                mem.blind_logged = True
                log_event(
                    f"{fighter.callsign}: RWR BLIND {abs(math.degrees(fighter.bank)):.0f}deg"
                )

        # Estimate Time-To-Go from last known RWR state
        ex = float(mem.last_pos[0] - fighter.pos[0])
        ey = float(mem.last_pos[1] - fighter.pos[1])
        ez = float(mem.last_pos[2] - fighter.pos[2])
        r_est = max(1.0, math.sqrt(ex * ex + ey * ey + ez * ez))
        inv_e = 1.0 / r_est
        vc_est = (
            float(mem.last_vel[0] - fighter.vel[0]) * (-ex * inv_e)
            + float(mem.last_vel[1] - fighter.vel[1]) * (-ey * inv_e)
            + float(mem.last_vel[2] - fighter.vel[2]) * (-ez * inv_e)
        )
        ttg_est = r_est / max(vc_est, 150.0)

        entries.append(
            {
                "uid": msl.uid,
                "pos": mem.last_pos,
                "vel": mem.last_vel,
                "range": r_est,
                "vc": vc_est,
                "ttg": ttg_est,
                "seeker_state": mem.last_seeker_state,
                "pitbull": mem.last_pitbull,
                "motor_burn": mem.last_motor_burn,
                "look_down": mem.last_look_down,
                "rwr_blind": mem.blind,
                "rwr_age": mem.age,
                "body_elev": body_elev,
            }
        )

    # Prune stale finished missiles
    for uid in list(fighter.rwr_mem.keys()):
        if uid not in active_ids:
            del fighter.rwr_mem[uid]

    entries.sort(key=lambda d: d["ttg"])
    return entries
