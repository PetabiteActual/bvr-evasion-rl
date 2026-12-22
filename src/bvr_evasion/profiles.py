"""Airframe and missile performance profiles plus Dynamic Launch Zone (DLZ) estimates."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AirframeProfile:
    """Kinematic, RCS, radar, and RWR parameters for a fighter archetype."""

    name: str
    max_g: float
    max_speed: float        # m/s sea-level reference ceiling (scaled mildly by Mach/alt)
    corner_speed: float     # m/s where aerodynamic limit reaches max_g
    rcs: float              # m^2 nose-aspect baseline RCS
    radar_range: float      # m detection/lock range against a 2.0 m^2 reference target
    radar_gimbal_deg: float # +/- deg off-boresight radar gimbal cone
    rwr_elev_deg: float     # +/- deg elevation coverage from wing plane (outside = blind cone)
    max_chaff: int
    thrust_accel: float     # m/s^2 military/afterburner sea-level thrust-to-mass
    cd0: float              # zero-lift drag factor (D0/m = rho * cd0 * v^2)
    k_ind: float            # induced drag factor (Di/m = rho * k_ind * nz^2 / v^2)
    mesh_type: str          # "f16" | "twin_tail" | "stealth"


@dataclass(frozen=True)
class MissileProfile:
    """Propulsion, seeker, datalink, and guidance parameters for a BVR missile."""

    name: str
    is_sarh: bool           # True = Fox-1 (needs terminal shooter STT); False = Fox-3 (ARH)
    has_dl: bool            # Mid-course (and post-Pitbull re-cue for Fox-3) datalink
    burn_time: float        # s rocket motor burn
    boost_accel: float      # m/s^2 average net boost acceleration
    max_speed: float        # m/s speed cap
    max_g: float            # structural/aero G cap at sea-level reference q
    pitbull_range: float    # m active seeker activation range vs 2.0 m^2 RCS (0 for SARH)
    gimbal_deg: float       # +/- deg seeker gimbal limit
    drag_k: float           # zero-lift drag factor (D/m = rho * drag_k * v^2)
    k_ind: float            # induced drag factor (Di/m = rho * k_ind * a_lat^2 / v^2)
    loft_min_range: float   # m minimum launch range to trigger lofting climb


AIRFRAMES: dict[str, AirframeProfile] = {
    "F-16C": AirframeProfile(
        name="F-16C",
        max_g=9.0,
        max_speed=415.0,
        corner_speed=240.0,
        rcs=1.2,
        radar_range=42000.0,
        radar_gimbal_deg=60.0,
        rwr_elev_deg=40.0,
        max_chaff=6,
        thrust_accel=14.5,
        cd0=1.25e-4,
        k_ind=25000.0,
        mesh_type="f16",
    ),
    "F-15C": AirframeProfile(
        name="F-15C",
        max_g=8.5,
        max_speed=480.0,
        corner_speed=260.0,
        rcs=5.0,
        radar_range=55000.0,
        radar_gimbal_deg=65.0,
        rwr_elev_deg=40.0,
        max_chaff=6,
        thrust_accel=16.5,
        cd0=1.15e-4,
        k_ind=29000.0,
        mesh_type="twin_tail",
    ),
    "Su-27": AirframeProfile(
        name="Su-27",
        max_g=8.5,
        max_speed=475.0,
        corner_speed=250.0,
        rcs=5.5,
        radar_range=50000.0,
        radar_gimbal_deg=65.0,
        rwr_elev_deg=30.0,
        max_chaff=6,
        thrust_accel=16.0,
        cd0=1.20e-4,
        k_ind=28000.0,
        mesh_type="twin_tail",
    ),
    "F-35A": AirframeProfile(
        name="F-35A",
        max_g=8.0,
        max_speed=400.0,
        corner_speed=235.0,
        rcs=0.05,
        radar_range=58000.0,
        radar_gimbal_deg=70.0,
        rwr_elev_deg=55.0,
        max_chaff=6,
        thrust_accel=14.0,
        cd0=1.18e-4,
        k_ind=26500.0,
        mesh_type="stealth",
    ),
}

MISSILES: dict[str, MissileProfile] = {
    "AIM-120C": MissileProfile(
        name="AIM-120C",
        is_sarh=False,
        has_dl=True,
        burn_time=5.5,
        boost_accel=185.0,
        max_speed=1100.0,
        max_g=35.0,
        pitbull_range=9500.0,
        gimbal_deg=60.0,
        drag_k=1.8e-4,
        k_ind=3200.0,
        loft_min_range=11000.0,
    ),
    "AIM-120D": MissileProfile(
        name="AIM-120D",
        is_sarh=False,
        has_dl=True,
        burn_time=8.5,
        boost_accel=165.0,
        max_speed=1280.0,
        max_g=32.0,
        pitbull_range=11500.0,
        gimbal_deg=60.0,
        drag_k=1.5e-4,
        k_ind=3500.0,
        loft_min_range=10500.0,
    ),
    "R-77-1": MissileProfile(
        name="R-77-1",
        is_sarh=False,
        has_dl=True,
        burn_time=4.2,
        boost_accel=210.0,
        max_speed=990.0,
        max_g=40.0,
        pitbull_range=8500.0,
        gimbal_deg=65.0,
        drag_k=2.2e-4,
        k_ind=2800.0,
        loft_min_range=12000.0,
    ),
    "R-27ER": MissileProfile(
        name="R-27ER",
        is_sarh=True,
        has_dl=True,
        burn_time=6.8,
        boost_accel=180.0,
        max_speed=1160.0,
        max_g=30.0,
        pitbull_range=0.0,
        gimbal_deg=55.0,
        drag_k=1.7e-4,
        k_ind=3400.0,
        loft_min_range=11000.0,
    ),
}

AIRFRAME_NAMES: tuple[str, ...] = tuple(AIRFRAMES.keys())
MISSILE_NAMES: tuple[str, ...] = tuple(MISSILES.keys())

COMPATIBLE_MISSILES: dict[str, tuple[str, ...]] = {
    "F-16C": ("AIM-120C",),
    "F-15C": ("AIM-120C", "AIM-120D"),
    "F-35A": ("AIM-120C", "AIM-120D"),
    "Su-27": ("R-27ER", "R-77-1"),
}

DEFAULT_LOADOUTS: tuple[tuple[str, str], ...] = (
    ("F-16C", "AIM-120C"),
    ("F-15C", "AIM-120D"),
    ("Su-27", "R-27ER"),
    ("Su-27", "R-77-1"),
    ("F-35A", "AIM-120D"),
)


def compute_dlz(
    shooter_alt: float,
    shooter_speed: float,
    target_speed: float,
    closure: float,
    missile: MissileProfile,
    target_rcs: float = 2.0,
) -> tuple[float, float, float]:
    """Estimate Dynamic Launch Zone (r_min, r_ne, r_max) in meters.

    Scales missile kinematic reach by launch altitude (thinner air), shooter
    inherited energy, closing velocity, and a mild 4th-root target RCS factor.
    """
    alt_factor = 0.72 + 0.065 * max(0.0, min(shooter_alt, 14000.0)) / 1000.0
    speed_factor = 0.85 + 0.30 * max(0.0, min(shooter_speed - 180.0, 350.0)) / 350.0
    energy_idx = (missile.burn_time * missile.boost_accel) / (5.5 * 185.0)
    drag_idx = 1.8e-4 / max(missile.drag_k, 1e-5)

    base_rmax = 21000.0 * (0.65 * energy_idx + 0.35 * drag_idx) * alt_factor * speed_factor
    closure_bonus = max(-3500.0, min(5500.0, closure * 9.0))
    r_max = max(9000.0, min(38000.0, base_rmax + closure_bonus))

    # No-escape zone shrinks if the target is fast and can drag cold
    cold_penalty = 1.0 - 0.18 * max(0.0, min(target_speed - 220.0, 260.0)) / 260.0
    r_ne = max(4800.0, min(r_max * 0.62, r_max * 0.48 * cold_penalty + max(0.0, closure) * 2.5))

    # Detection ceiling caps effective firing range against VLO targets
    rcs_cap = 36000.0 * (max(target_rcs, 0.02) / 2.0) ** 0.25
    r_max = max(r_ne + 1500.0, min(r_max, max(12000.0, rcs_cap * 1.15)))
    r_min = 1800.0
    if not math.isfinite(r_max):
        r_max = 22000.0
    return r_min, r_ne, r_max
