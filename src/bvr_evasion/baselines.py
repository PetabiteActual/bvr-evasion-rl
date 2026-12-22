"""Baseline and doctrinal BVR flight policies for evaluation and Stage 4 opponent play."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from bvr_evasion.physics import (
    SEEKER_MEMORY,
    SEEKER_MIDCOURSE,
    SEEKER_STT,
    FighterState,
    MissileState,
    TerrainMap,
    fighter_basis,
    wrap_angle,
)
from bvr_evasion.profiles import compute_dlz


def _steer_toward_dir(
    fighter: FighterState,
    desired_dir: np.ndarray,
    max_g_frac: float = 0.90,
) -> tuple[float, float, float]:
    """Compute smooth gravity-compensated (roll_cmd, pitch_g_cmd, throttle_cmd) in [-1, 1]."""
    dn = float(np.linalg.norm(desired_dir))
    if dn < 1e-6:
        return 0.0, 0.0, 1.0
    d_hat = desired_dir / dn

    f_hat, w_hat, l_hat = fighter.basis()
    # Project desired direction onto the plane perpendicular to velocity
    perp = d_hat - float(np.dot(d_hat, f_hat)) * f_hat
    pn = float(np.linalg.norm(perp))
    off_angle = math.acos(float(np.clip(np.dot(d_hat, f_hat), -1.0, 1.0)))

    # Add +1G gravity compensation perpendicular to velocity so small heading
    # corrections bank gently instead of rolling 90 deg onto the wingtip.
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    up_perp = world_up - float(np.dot(world_up, f_hat)) * f_hat
    max_g = fighter.profile.max_g * max_g_frac
    a_turn_g = min(max_g, off_angle * 4.5)
    if pn > 1e-4:
        lift_des = up_perp + a_turn_g * (perp / pn)
    else:
        lift_des = up_perp

    lift_norm = float(np.linalg.norm(lift_des))
    if lift_norm < 1e-4:
        roll_cmd = float(np.clip(-fighter.bank * 0.65, -0.75, 0.75))
        nz_cmd = 1.0
    else:
        lift_hat = lift_des / lift_norm
        nz_mag = min(max_g, lift_norm)
        bank_err = math.atan2(float(np.dot(lift_hat, w_hat)), float(np.dot(lift_hat, l_hat)))
        roll_cmd = float(np.clip(bank_err * 0.65, -0.75, 0.75))
        nz_cmd = 1.0 + (nz_mag - 1.0) * max(0.0, math.cos(bank_err))

    # Map nz_cmd in [-2, 9] -> [-1, 1]
    g_norm = float(np.clip((nz_cmd + 2.0) / 11.0 * 2.0 - 1.0, -1.0, 1.0))
    return roll_cmd, g_norm, 1.0


class RandomPolicy:
    """Uniform random continuous baseline."""

    name = "Random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def predict_action(self, fighter: FighterState, **_kwargs: Any) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=(5,)).astype(np.float32)


class ColdDragPolicy:
    """Turns 180 degrees away from nearest threat, dives gently, and runs full afterburner."""

    name = "Cold Drag"

    def predict_action(
        self,
        fighter: FighterState,
        rwr_threats: list[dict[str, Any]],
        bandit: FighterState | None,
        terrain: TerrainMap,
        **_kwargs: Any,
    ) -> np.ndarray:
        ground = float(terrain.height(fighter.pos[0], fighter.pos[1]))
        agl = float(fighter.pos[2]) - ground

        if rwr_threats:
            threat_pos = rwr_threats[0]["pos"]
            away = fighter.pos - threat_pos
        elif bandit is not None and bandit.alive:
            away = fighter.pos - bandit.pos
        else:
            away = np.array([math.cos(fighter.heading), math.sin(fighter.heading), 0.0])

        away[2] = 0.0
        an = float(np.linalg.norm(away))
        if an > 1e-3:
            away /= an
        # Gentle dive into denser air while staying well above terrain
        dive_z = -0.18 if agl > 2200.0 else (0.28 if agl < 900.0 else 0.0)
        desired = np.array([away[0], away[1], dive_z], dtype=np.float64)
        roll, g_cmd, thr = _steer_toward_dir(fighter, desired, max_g_frac=0.92)
        return np.array([roll, g_cmd, thr, -1.0, -1.0], dtype=np.float32)


class Doctrinal3DPilot:
    """Rule-based 3D BVR pilot executing DLZ launch, crank, look-down notch, chaff, and RWR peek."""

    name = "Doctrinal Pilot"

    def __init__(self, crank_sign: float = 1.0) -> None:
        self.crank_sign = 1.0 if crank_sign >= 0 else -1.0
        self._peek_hold: float = 0.0
        self._peek_cd: float = 0.0

    def predict_action(
        self,
        fighter: FighterState,
        rwr_threats: list[dict[str, Any]],
        own_missiles: list[MissileState],
        bandit: FighterState | None,
        terrain: TerrainMap,
        **_kwargs: Any,
    ) -> np.ndarray:
        ground = float(terrain.height(fighter.pos[0], fighter.pos[1]))
        agl = float(fighter.pos[2]) - ground
        chaff_cmd = -1.0
        fire_cmd = -1.0

        # Terrain avoidance override
        if agl < 750.0:
            climb = np.array([math.cos(fighter.heading), math.sin(fighter.heading), 0.55])
            r, g, t = _steer_toward_dir(fighter, climb, max_g_frac=0.95)
            return np.array([r, g, t, chaff_cmd, fire_cmd], dtype=np.float32)

        active_own = [m for m in own_missiles if m.active and m.side == fighter.side]
        need_dl = any(m.profile.is_sarh or not m.pitbull for m in active_own)

        # ---- Fire logic in Stage 4 duels ----
        if (
            fighter.ammo_left > 0
            and fighter.fire_cd <= 0.0
            and bandit is not None
            and bandit.alive
            and fighter.radar_locked
            and len(active_own) < 2
        ):
            rel_b = bandit.pos - fighter.pos
            rng_b = float(np.linalg.norm(rel_b))
            u_b = rel_b / max(rng_b, 1e-6)
            vc = float(np.dot(fighter.vel - bandit.vel, u_b))
            _, r_ne, r_max = compute_dlz(
                fighter.pos[2], fighter.speed(), bandit.speed(), vc, fighter.missile_profile, bandit.profile.rcs
            )
            # Fire near R_max*0.88 on shot 1, closer to R_ne on follow-up
            fire_thresh = r_max * 0.88 if not active_own else r_ne * 1.15
            if rng_b <= fire_thresh and rng_b >= 2200.0:
                if not active_own or active_own[0].age > 4.5:
                    fire_cmd = 1.0

        # ---- Defensive logic when threatened ----
        if rwr_threats:
            th = rwr_threats[0]
            rel_t = th["pos"] - fighter.pos
            rng_t = max(1.0, float(np.linalg.norm(rel_t)))
            u_t = rel_t / rng_t
            horiz_u = np.array([u_t[0], u_t[1], 0.0])
            hn = float(np.linalg.norm(horiz_u))
            if hn < 1e-3:
                horiz_u = np.array([math.cos(fighter.heading), math.sin(fighter.heading), 0.0])
            else:
                horiz_u /= hn

            # Smooth RWR peek with hysteresis & cooldown if threat sits in blind cone
            self._peek_cd = max(0.0, self._peek_cd - 0.20)
            if th["rwr_blind"] and th["rwr_age"] > 1.6 and self._peek_cd <= 0.0 and self._peek_hold <= 0.0:
                self._peek_hold = 0.60
                self._peek_cd = 3.0
            if self._peek_hold > 0.0:
                self._peek_hold = max(0.0, self._peek_hold - 0.20)
                roll_cmd = float(np.clip(-fighter.bank * 0.65, -0.75, 0.75))
                g_norm = (1.1 + 2.0) / 11.0 * 2.0 - 1.0
                return np.array([roll_cmd, g_norm, 1.0, -1.0, fire_cmd], dtype=np.float32)

            # Choose beam side consistently (90 deg left/right of threat bearing)
            perp_r = np.array([horiz_u[1], -horiz_u[0], 0.0]) * self.crank_sign
            if th["ttg"] > 10.5 and not th["pitbull"]:
                # Crank to bleed missile energy while preserving ownship radar DL
                crank_ang = math.radians(min(50.0, fighter.profile.radar_gimbal_deg * 0.82))
                crank_dir = math.cos(crank_ang) * horiz_u + math.sin(crank_ang) * perp_r
                dive_z = -0.25 if agl > 2200.0 else 0.0
                desired = np.array([crank_dir[0], crank_dir[1], dive_z])
                r, g, t = _steer_toward_dir(fighter, desired, max_g_frac=0.80)
            else:
                # Commit to diving 90-degree look-down notch + timed chaff
                # Dive below missile if it's still looking up or near co-altitude
                dive_z = -0.32 if (agl > 1800.0 and (not th["look_down"] or th["pos"][2] - fighter.pos[2] < 1200.0)) else (-0.12 if agl > 1600.0 else 0.05)
                desired = np.array([perp_r[0], perp_r[1], dive_z])
                r, g, t = _steer_toward_dir(fighter, desired, max_g_frac=0.95)

                v_rad = abs(float(np.dot(fighter.vel, u_t)))
                if (
                    fighter.chaff_left > 0
                    and fighter.chaff_cd <= 0.0
                    and v_rad < 82.0
                    and rng_t < 11500.0
                    and th["seeker_state"] in (SEEKER_STT, SEEKER_MEMORY, SEEKER_MIDCOURSE)
                ):
                    chaff_cmd = 1.0

            return np.array([r, g, t, chaff_cmd, fire_cmd], dtype=np.float32)

        else:
            self._peek_hold = 0.0
            self._peek_cd = 0.0

        # ---- Offensive / F-Pole Crank when guiding own missile ----
        if bandit is not None and bandit.alive:
            rel_b = bandit.pos - fighter.pos
            rng_b = max(1.0, float(np.linalg.norm(rel_b)))
            u_b = rel_b / rng_b
            if need_dl and rng_b > 5000.0:
                horiz_u = np.array([u_b[0], u_b[1], 0.0])
                hn = max(1e-3, float(np.linalg.norm(horiz_u)))
                horiz_u /= hn
                perp_r = np.array([horiz_u[1], -horiz_u[0], 0.0]) * self.crank_sign
                crank_ang = math.radians(fighter.profile.radar_gimbal_deg * 0.78)
                desired = math.cos(crank_ang) * horiz_u + math.sin(crank_ang) * perp_r
                desired[2] = 0.05 if fighter.pos[2] < 7500.0 else -0.05
                r, g, t = _steer_toward_dir(fighter, desired, max_g_frac=0.80)
                return np.array([r, g, t, -1.0, fire_cmd], dtype=np.float32)

            # Intercept/press to get inside DLZ
            desired = u_b.copy()
            if fighter.pos[2] < 6500.0 and rng_b > 12000.0:
                desired[2] = max(desired[2], 0.18)
            r, g, t = _steer_toward_dir(fighter, desired, max_g_frac=0.78)
            return np.array([r, g, t, -1.0, fire_cmd], dtype=np.float32)

        # Hold level flight
        r, g, t = _steer_toward_dir(fighter, np.array([math.cos(fighter.heading), math.sin(fighter.heading), 0.0]), max_g_frac=0.5)
        return np.array([r, g, t, -1.0, -1.0], dtype=np.float32)
