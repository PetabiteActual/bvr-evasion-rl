"""Salvo-ready and 1v1 asymmetric BVR duel Gymnasium environment."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from bvr_evasion.baselines import Doctrinal3DPilot
from bvr_evasion.physics import (
    PHYSICS_DT,
    SEEKER_MEMORY,
    SEEKER_MIDCOURSE,
    SEEKER_SEDUCED,
    SEEKER_STT,
    ChaffPuff,
    FighterState,
    MissileState,
    TerrainMap,
    update_fighter_rwr,
)
from bvr_evasion.profiles import (
    AIRFRAME_NAMES,
    AIRFRAMES,
    COMPATIBLE_MISSILES,
    MISSILES,
    compute_dlz,
)

OBS_DIM = 52
DECISION_DT = 0.20
SUBSTEPS = 4  # 4 x 0.05 s = 0.20 s per RL step
MAX_SIM_TIME = 55.0


def _world_to_body(vec: np.ndarray, fighter: FighterState) -> np.ndarray:
    """Rotate a world ENU vector into fighter body coordinates (fwd, right_wing, canopy_up)."""
    f_hat, w_hat, l_hat = fighter.basis()
    return np.array(
        [float(np.dot(vec, f_hat)), float(np.dot(vec, w_hat)), float(np.dot(vec, l_hat))],
        dtype=np.float32,
    )


def build_observation(
    fighter: FighterState,
    bandit: FighterState | None,
    rwr_threats: list[dict[str, Any]],
    own_missiles: list[MissileState],
    terrain: TerrainMap,
) -> np.ndarray:
    """Construct the symmetric 52-float salvo/duel observation vector."""
    obs = np.zeros((OBS_DIM,), dtype=np.float32)
    ground = float(terrain.height(fighter.pos[0], fighter.pos[1]))
    agl = max(0.0, float(fighter.pos[2]) - ground)

    # 1. Ownship (12)
    obs[0] = float(fighter.pos[2]) / 12000.0
    obs[1] = math.tanh(agl / 2000.0)
    obs[2] = fighter.mach() / 2.0
    obs[3] = math.sin(fighter.pitch)
    obs[4] = math.cos(fighter.pitch)
    obs[5] = math.sin(fighter.bank)
    obs[6] = math.cos(fighter.bank)
    obs[7] = fighter.nz / 9.0
    obs[8] = float(np.clip(fighter.energy_rate / 150.0, -3.0, 3.0))
    obs[9] = fighter.chaff_left / float(max(1, fighter.profile.max_chaff))
    obs[10] = 1.0 if (fighter.chaff_left > 0 and fighter.chaff_cd <= 0.0) else 0.0
    obs[11] = fighter.ammo_left / 2.0

    # 2. Platform stats (6)
    p = fighter.profile
    mp = fighter.missile_profile
    obs[12] = p.max_g / 10.0
    obs[13] = (math.log10(max(p.rcs, 0.01)) + 1.5) / 2.5
    obs[14] = p.radar_gimbal_deg / 90.0
    obs[15] = p.rwr_elev_deg / 60.0
    obs[16] = mp.pitbull_range / 15000.0
    obs[17] = 1.0 if mp.is_sarh else 0.0

    # 3. Bandit & own missile (10)
    if bandit is not None and bandit.alive and (fighter.radar_locked or fighter.bandit_mem_pos is not None):
        b_pos = bandit.pos if fighter.radar_locked else fighter.bandit_mem_pos
        b_vel = bandit.vel if fighter.radar_locked else fighter.bandit_mem_vel
        assert b_pos is not None and b_vel is not None
        rel_b = b_pos - fighter.pos
        r_b = max(1.0, float(np.linalg.norm(rel_b)))
        u_b = rel_b / r_b
        los_body = _world_to_body(u_b, fighter)
        vc_b = float(np.dot(fighter.vel - b_vel, u_b))
        _, _, r_max = compute_dlz(
            fighter.pos[2], fighter.speed(), float(np.linalg.norm(b_vel)), vc_b, mp, bandit.profile.rcs
        )
        obs[18] = 1.0 if fighter.radar_locked else (0.5 if fighter.bandit_mem_age < 4.0 else 0.0)
        obs[19:22] = los_body
        obs[22] = min(3.0, r_b / 35000.0)
        obs[23] = float(np.clip(vc_b / 800.0, -2.0, 2.0))
        obs[24] = 1.0 if (fighter.radar_locked and r_b <= r_max * 0.92 and r_b >= 2000.0) else 0.0

    active_own = [m for m in own_missiles if m.active and m.side == fighter.side]
    if active_own:
        om = active_own[0]
        obs[25] = 1.0
        obs[26] = 1.0 if om.dl_alive else 0.0
        obs[27] = 1.0 if om.pitbull else 0.0

    # 4. Two sorted incoming threat slots (2 x 12 = 24)
    for slot_idx in range(2):
        base = 28 + slot_idx * 12
        if slot_idx >= len(rwr_threats):
            continue
        th = rwr_threats[slot_idx]
        rel = th["pos"] - fighter.pos
        rng = max(1.0, float(np.linalg.norm(rel)))
        u_los = rel / rng
        los_b = _world_to_body(u_los, fighter)
        v_rad = float(np.dot(fighter.vel, -u_los))
        m_mach = float(np.linalg.norm(th["vel"])) / 315.0

        obs[base + 0] = 1.0
        obs[base + 1 : base + 4] = los_b
        obs[base + 4] = min(3.0, rng / 25000.0)
        obs[base + 5] = float(np.clip(th["vc"] / 1200.0, -2.0, 2.0))
        obs[base + 6] = float(np.clip(v_rad / 350.0, -2.0, 2.0))
        obs[base + 7] = min(4.0, m_mach / 4.0)
        obs[base + 8] = 1.0 if th["motor_burn"] else 0.0
        obs[base + 9] = 1.0 if th["pitbull"] else 0.0
        obs[base + 10] = 1.0 if th["look_down"] else 0.0
        obs[base + 11] = min(1.0, 0.5 + 0.5 * th["rwr_age"] / 2.0) if th["rwr_blind"] else 0.0

    return np.clip(obs, -5.0, 5.0)


def decode_action(action: np.ndarray) -> tuple[float, float, float, bool, bool]:
    """Decode normalized 5-action vector in [-1, 1] into physical commands."""
    a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    roll_rate = float(a[0]) * math.radians(180.0)
    nz_cmd = -2.0 + (float(a[1]) + 1.0) * 0.5 * 11.0  # [-2g, +9g]
    throttle = (float(a[2]) + 1.0) * 0.5              # [0, 1]
    chaff = bool(a[3] > 0.5)
    fire = bool(a[4] > 0.5)
    return roll_rate, nz_cmd, throttle, chaff, fire


class BVREvasionEnv(gym.Env):
    """3D BVR Pulse-Doppler missile evasion and asymmetric 1v1 duel environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        stage: int = 2,
        record_trajectory: bool = False,
        opponent_mode: str = "doctrinal",
        seed: int | None = None,
        mix_defensive_replay: bool = False,
    ) -> None:
        super().__init__()
        self.stage = int(stage)
        self.record_trajectory = bool(record_trajectory)
        self.opponent_mode = opponent_mode
        self.mix_defensive_replay = bool(mix_defensive_replay)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(OBS_DIM,), dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self.terrain = TerrainMap(seed=0)
        self.blue: FighterState | None = None
        self.red: FighterState | None = None
        self.missiles: list[MissileState] = []
        self.chaff: list[ChaffPuff] = []
        self.events: list[tuple[float, str]] = []
        self.trajectory: dict[str, Any] = {}
        self.sim_time: float = 0.0
        self.uid_counter: int = 1
        self.salvo_queue: list[tuple[float, float, str]] = []
        self.blue_rwr: list[dict[str, Any]] = []
        self.red_rwr: list[dict[str, Any]] = []
        self.red_policy = Doctrinal3DPilot(crank_sign=-1.0)
        self.opponent_predict_fn: Any = None
        self.prev_blue_msl_states: dict[int, int] = {}
        self.blue_msl_defeated_count: int = 0
        self.total_enemy_missiles_planned: int = 1
        self.red_kill_credited: bool = False
        self.scenario_cfg: dict[str, Any] = {}

    def set_stage(self, stage: int) -> None:
        self.stage = int(stage)

    def set_mix_defensive_replay(self, enabled: bool) -> None:
        self.mix_defensive_replay = bool(enabled)

    def set_opponent_mode(self, mode: str) -> None:
        self.opponent_mode = str(mode)

    def set_opponent_policy(self, predict_fn: Any) -> None:
        """Attach a frozen SB3/callable opponent policy for Stage 4 self-play."""
        self.opponent_predict_fn = predict_fn

    def load_opponent_snapshot(
        self,
        model_path: str,
        obs_mean: np.ndarray,
        obs_var: np.ndarray,
        clip_obs: float = 5.0,
        norm_obs: bool = False,
    ) -> None:
        """Load a frozen PPO snapshot inside a worker process for Stage 4 self-play."""
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        chosen = PPO.load(model_path, device="cpu")
        mean = np.asarray(obs_mean, dtype=np.float32)
        denom = np.sqrt(np.asarray(obs_var, dtype=np.float32) + 1e-8)
        clip_val = float(clip_obs)
        use_norm = bool(norm_obs)

        def _predict_fn(obs: np.ndarray) -> np.ndarray:
            if use_norm:
                norm_in = np.clip((obs - mean) / denom, -clip_val, clip_val).astype(np.float32)
            else:
                norm_in = np.asarray(obs, dtype=np.float32)
            act, _ = chosen.predict(norm_in[None, :], deterministic=False)
            return act[0]

        self.opponent_mode = "self_play"
        self.opponent_predict_fn = _predict_fn

    def _log(self, msg: str) -> None:
        self.events.append((self.sim_time, msg))

    def _next_uid(self) -> int:
        uid = self.uid_counter
        self.uid_counter += 1
        return uid

    def _spawn_missile(
        self,
        shooter: FighterState,
        target: FighterState,
        offset_bearing_deg: float = 0.0,
        launch_pos_override: np.ndarray | None = None,
    ) -> MissileState:
        pos = shooter.pos.copy() if launch_pos_override is None else launch_pos_override.copy()
        rel = target.pos - pos
        rng = float(np.linalg.norm(rel))
        u = rel / max(rng, 1.0)
        if abs(offset_bearing_deg) > 1e-3:
            ang = math.radians(offset_bearing_deg)
            rot = np.array(
                [
                    [math.cos(ang), -math.sin(ang), 0.0],
                    [math.sin(ang), math.cos(ang), 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            u = rot @ u
        # Inherit shooter's exact velocity vector for authentic energy kinematics
        vel = shooter.vel.copy() if launch_pos_override is None else (u * max(280.0, shooter.speed()))
        msl = MissileState(
            uid=self._next_uid(),
            side=shooter.side,
            target_side=target.side,
            profile=shooter.missile_profile,
            pos=pos,
            vel=vel,
            launch_range=rng,
            track_pos=target.pos.copy(),
            track_vel=target.vel.copy(),
            prev_range=rng,
        )
        self.missiles.append(msl)
        fox = "FOX 1" if msl.profile.is_sarh else "FOX 3"
        self._log(f"{shooter.callsign}: {fox} ({msl.profile.name}) @ {rng/1000:.1f} km")
        return msl

    def _spawn_chaff(self, fighter: FighterState) -> bool:
        if fighter.chaff_left <= 0 or fighter.chaff_cd > 0.0:
            return False
        fighter.chaff_left -= 1
        fighter.chaff_cd = 0.65
        f_hat, _, _ = fighter.basis()
        puff = ChaffPuff(
            uid=self._next_uid(),
            owner=fighter.side,
            pos=fighter.pos - f_hat * 20.0,
            vel=fighter.vel.copy(),
        )
        self.chaff.append(puff)
        self._log(f"{fighter.callsign}: CHAFF ({fighter.chaff_left} left)")
        return True

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        opts = options or {}

        terrain_seed = int(opts.get("terrain_seed", self._rng.integers(0, 100000)))
        self.terrain = TerrainMap(seed=terrain_seed)
        self.missiles = []
        self.chaff = []
        self.events = []
        self.salvo_queue = []
        self.sim_time = 0.0
        self.prev_blue_msl_states = {}
        self.blue_msl_defeated_count = 0
        self.red_kill_credited = False

        stage = int(opts.get("stage", self.stage))
        if "stage" not in opts and self.stage == 4 and self.mix_defensive_replay:
            roll = float(self._rng.random())
            if roll < 0.10:
                stage = 2
            elif roll < 0.20:
                stage = 3
        self.scenario_cfg = {"stage": stage, "terrain_seed": terrain_seed}

        # Select airframe & missile profiles
        if "blue_airframe" in opts:
            b_af = AIRFRAMES[opts["blue_airframe"]]
        elif stage == 4:
            b_af = AIRFRAMES[str(self._rng.choice(AIRFRAME_NAMES))]
        else:
            b_af = AIRFRAMES["F-16C"]

        if "blue_missile" in opts:
            b_msl = MISSILES[opts["blue_missile"]]
        elif stage == 4:
            b_msl = MISSILES[str(self._rng.choice(COMPATIBLE_MISSILES[b_af.name]))]
        else:
            b_msl = MISSILES["AIM-120C"]

        if "red_airframe" in opts:
            r_af = AIRFRAMES[opts["red_airframe"]]
        elif stage == 4:
            r_af = AIRFRAMES[str(self._rng.choice(AIRFRAME_NAMES))]
        else:
            r_af = AIRFRAMES["F-15C"]

        if "red_missile" in opts:
            r_msl = MISSILES[opts["red_missile"]]
        elif stage == 4:
            r_msl = MISSILES[str(self._rng.choice(COMPATIBLE_MISSILES[r_af.name]))]
        else:
            r_msl = MISSILES["AIM-120C"]

        # Spawn geometry per stage
        if "launch_range" in opts:
            launch_range = float(opts["launch_range"])
        elif stage == 1:
            launch_range = float(self._rng.uniform(8000.0, 18500.0))
        elif stage == 2:
            if float(self._rng.random()) < 0.70:
                launch_range = float(self._rng.uniform(5500.0, 10500.0))
            else:
                launch_range = float(self._rng.uniform(10500.0, 18500.0))
        elif stage == 3:
            launch_range = float(self._rng.uniform(6000.0, 14000.0))
        else:
            launch_range = float(self._rng.uniform(12000.0, 26000.0))

        if "aspect_deg" in opts:
            aspect_deg = float(opts["aspect_deg"])
        elif stage in (1, 2, 3):
            aspect_deg = float(self._rng.uniform(-120.0, 120.0))
        else:
            aspect_deg = float(self._rng.uniform(-45.0, 45.0))

        blue_alt = float(opts.get("blue_alt", self._rng.uniform(3200.0, 9000.0 if stage < 4 else 11000.0)))
        red_alt = float(opts.get("red_alt", self._rng.uniform(4500.0, 10500.0)))
        blue_ground = float(self.terrain.height(-launch_range * 0.45, 0.0))
        red_ground = float(self.terrain.height(launch_range * 0.55, 0.0))
        blue_alt = max(blue_alt, blue_ground + 1800.0)
        red_alt = max(red_alt, red_ground + 2200.0)

        blue_pos = np.array([-launch_range * 0.45, 0.0, blue_alt], dtype=np.float64)
        red_pos = np.array([launch_range * 0.55, 0.0, red_alt], dtype=np.float64)

        b_spd = float(opts.get("blue_speed", self._rng.uniform(255.0, 330.0)))
        r_spd = float(opts.get("red_speed", self._rng.uniform(265.0, 345.0)))
        b_hdg = math.radians(aspect_deg)
        r_hdg = math.pi + math.radians(float(self._rng.uniform(-18.0, 18.0)) if stage == 4 else 0.0)

        b_ammo = int(opts.get("blue_ammo", 2 if stage == 4 else 0))
        r_ammo = int(opts.get("red_ammo", 2 if stage == 4 else 0))

        self.blue = FighterState(
            side="blue",
            callsign="VIPER-1",
            profile=b_af,
            missile_profile=b_msl,
            pos=blue_pos,
            vel=np.array([math.cos(b_hdg) * b_spd, math.sin(b_hdg) * b_spd, 0.0]),
            heading=b_hdg,
            pitch=0.0,
            chaff_left=b_af.max_chaff,
            ammo_left=b_ammo,
        )
        self.red = FighterState(
            side="red",
            callsign="BANDIT-1",
            profile=r_af,
            missile_profile=r_msl,
            pos=red_pos,
            vel=np.array([math.cos(r_hdg) * r_spd, math.sin(r_hdg) * r_spd, 0.0]),
            heading=r_hdg,
            pitch=0.0,
            chaff_left=r_af.max_chaff,
            ammo_left=r_ammo,
        )

        # Ensure initial radar track awareness in defensive stages
        self.red.update_radar_lock(self.blue, self.terrain, PHYSICS_DT)
        self.blue.update_radar_lock(self.red, self.terrain, PHYSICS_DT)

        self.total_enemy_missiles_planned = 0
        if stage < 4:
            self._spawn_missile(self.red, self.blue)
            self.total_enemy_missiles_planned = 1
            use_salvo = bool(opts.get("salvo", stage == 3 and self._rng.random() < 0.65))
            if use_salvo:
                delay = float(opts.get("salvo_delay", self._rng.uniform(3.5, 7.0)))
                bearing = float(self._rng.choice([-1.0, 1.0]) * self._rng.uniform(15.0, 35.0))
                self.salvo_queue.append((delay, bearing, "red"))
                self.total_enemy_missiles_planned = 2
                self.scenario_cfg["salvo"] = True
        else:
            self.total_enemy_missiles_planned = 2

        self.blue_rwr = update_fighter_rwr(self.blue, self.missiles, PHYSICS_DT, self._log)
        self.red_rwr = update_fighter_rwr(self.red, self.missiles, PHYSICS_DT, self._log)

        if self.record_trajectory:
            self.trajectory = {
                "title": opts.get("title", f"Stage {stage}: {b_af.name}/{b_msl.name} vs {r_af.name}/{r_msl.name}"),
                "terrain_seed": terrain_seed,
                "stage": stage,
                "blue_callsign": self.blue.callsign,
                "red_callsign": self.red.callsign,
                "blue_profile": b_af.name,
                "red_profile": r_af.name,
                "blue_missile": b_msl.name,
                "red_missile": r_msl.name,
                "blue_mesh": b_af.mesh_type,
                "red_mesh": r_af.mesh_type,
                "events": self.events,
                "frames": [],
                "outcome": "",
                "defeat_reasons": [],
            }
            self._record_frame()

        obs = build_observation(self.blue, self.red, self.blue_rwr, self.missiles, self.terrain)
        return obs, {"stage": stage, "scenario": self.scenario_cfg}

    def _record_frame(self) -> None:
        assert self.blue is not None and self.red is not None
        frame = {
            "t": self.sim_time,
            "blue": self._snap_fighter(self.blue, self.blue_rwr),
            "red": self._snap_fighter(self.red, self.red_rwr),
            "missiles": [
                {
                    "uid": m.uid,
                    "side": m.side,
                    "profile": m.profile.name,
                    "pos": m.pos.copy(),
                    "vel": m.vel.copy(),
                    "active": m.active,
                    "seeker_state": m.seeker_state,
                    "dl_alive": m.dl_alive,
                    "pitbull": m.pitbull,
                    "motor_burn": m.motor_burn,
                    "look_down": m.look_down,
                    "mach": m.mach(),
                    "v_rad": m.last_v_rad,
                    "cmd_g": m.last_cmd_g,
                    "is_sarh": m.profile.is_sarh,
                    "defeat_reason": m.defeat_reason,
                }
                for m in self.missiles
                if m.active
            ],
            "chaff": [
                {
                    "uid": c.uid,
                    "owner": c.owner,
                    "pos": c.pos.copy(),
                    "rcs": c.rcs(),
                    "age": c.age,
                }
                for c in self.chaff
                if c.alive
            ],
        }
        self.trajectory["frames"].append(frame)

    @staticmethod
    def _snap_fighter(f: FighterState, rwr: list[dict[str, Any]]) -> dict[str, Any]:
        top = rwr[0] if rwr else None
        return {
            "alive": f.alive,
            "crashed": f.crashed,
            "profile": f.profile.name,
            "missile_profile": f.missile_profile.name,
            "pos": f.pos.copy(),
            "vel": f.vel.copy(),
            "heading": f.heading,
            "pitch": f.pitch,
            "bank": f.bank,
            "nz": f.nz,
            "mach": f.mach(),
            "speed": f.speed(),
            "chaff_left": f.chaff_left,
            "ammo_left": f.ammo_left,
            "radar_locked": f.radar_locked,
            "rwr_blind": bool(top["rwr_blind"]) if top else False,
            "rwr_age": float(top["rwr_age"]) if top else 0.0,
            "rwr_threats": [
                {
                    "pos": th["pos"].copy(),
                    "range": th["range"],
                    "vc": th["vc"],
                    "pitbull": th["pitbull"],
                    "rwr_blind": th["rwr_blind"],
                    "rwr_age": th["rwr_age"],
                    "seeker_state": th["seeker_state"],
                }
                for th in rwr
            ],
        }

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.blue is not None and self.red is not None
        stage = self.scenario_cfg["stage"]

        b_roll, b_nz, b_thr, b_chaff, b_fire = decode_action(action)
        reward = 0.0
        terminated = False
        truncated = False
        outcome = ""

        # Countermeasure & weapon actions for Blue
        if b_chaff and self._spawn_chaff(self.blue):
            timely_chaff = any(
                m.active
                and m.target_side == "blue"
                and m.seeker_state == SEEKER_STT
                and float(np.linalg.norm(m.pos - self.blue.pos)) <= 11500.0
                for m in self.missiles
            )
            reward -= 0.25 if timely_chaff else 1.80
        if b_fire and stage == 4 and self.blue.alive and self.blue.ammo_left > 0 and self.blue.fire_cd <= 0.0:
            if self.blue.radar_locked:
                rel_b = self.red.pos - self.blue.pos
                r_b = max(1.0, float(np.linalg.norm(rel_b)))
                u_b = rel_b / r_b
                vc_b = float(np.dot(self.blue.vel - self.red.vel, u_b))
                _, _, r_max = compute_dlz(
                    self.blue.pos[2],
                    self.blue.speed(),
                    self.red.speed(),
                    vc_b,
                    self.blue.missile_profile,
                    self.red.profile.rcs,
                )
                self.blue.ammo_left -= 1
                self.blue.fire_cd = 2.5
                self._spawn_missile(self.blue, self.red)
                if 2500.0 <= r_b <= r_max * 0.92:
                    reward += 10.0
                else:
                    reward += 0.5

        # Red AI action (once per RL decision)
        if stage == 4 and self.red.alive:
            if self.opponent_mode == "self_play" and self.opponent_predict_fn is not None:
                r_obs = build_observation(self.red, self.blue, self.red_rwr, self.missiles, self.terrain)
                r_act = self.opponent_predict_fn(r_obs)
            else:
                r_act = self.red_policy.predict_action(
                    fighter=self.red,
                    rwr_threats=self.red_rwr,
                    own_missiles=self.missiles,
                    bandit=self.blue,
                    terrain=self.terrain,
                )
            r_roll, r_nz, r_thr, r_chaff, r_fire = decode_action(r_act)
            if r_chaff:
                self._spawn_chaff(self.red)
            if r_fire and self.red.ammo_left > 0 and self.red.fire_cd <= 0.0 and self.red.radar_locked:
                self.red.ammo_left -= 1
                self.red.fire_cd = 2.5
                self._spawn_missile(self.red, self.blue)
        else:
            # Defensive stages: Red maintains gentle support flight to provide realistic DL geometry
            r_roll = float(np.clip(-self.red.bank * 1.5, -1.0, 1.0))
            r_nz = 1.0
            r_thr = 0.72

        for _ in range(SUBSTEPS):
            self.sim_time += PHYSICS_DT

            # Spawn staggered salvo missiles
            remaining_q = []
            for fire_t, bearing_deg, side in self.salvo_queue:
                if self.sim_time >= fire_t and self.red.alive and self.blue.alive and side == "red":
                    # Offset wingman launch point slightly laterally for realistic pincer angle
                    ang = math.radians(bearing_deg)
                    perp = np.array([math.sin(ang) * 2400.0, math.sin(ang) * 2800.0, 300.0])
                    self._spawn_missile(self.red, self.blue, offset_bearing_deg=0.0, launch_pos_override=self.red.pos + perp)
                else:
                    remaining_q.append((fire_t, bearing_deg, side))
            self.salvo_queue = remaining_q

            b_prev = self.blue.pos.copy()
            r_prev = self.red.pos.copy()

            self.blue.step(b_roll, b_nz, b_thr, PHYSICS_DT, self.terrain)
            self.red.step(r_roll, r_nz, r_thr, PHYSICS_DT, self.terrain)

            self.blue.update_radar_lock(self.red, self.terrain, PHYSICS_DT)
            self.red.update_radar_lock(self.blue, self.terrain, PHYSICS_DT)

            for puff in self.chaff:
                puff.step(PHYSICS_DT)
            self.chaff = [c for c in self.chaff if c.alive]

            for msl in self.missiles:
                if not msl.active:
                    continue
                shooter = self.blue if msl.side == "blue" else self.red
                target = self.red if msl.target_side == "red" else self.blue
                t_prev = r_prev if msl.target_side == "red" else b_prev
                msl.update_and_step(
                    dt=PHYSICS_DT,
                    shooter=shooter,
                    target=target,
                    target_prev_pos=t_prev,
                    chaff_list=self.chaff,
                    terrain=self.terrain,
                    rng=self._rng,
                    log_event=self._log,
                )

                # Track lock-break & defeat shaping for incoming enemy missiles
                if msl.target_side == "blue":
                    prev_st = self.prev_blue_msl_states.get(msl.uid, msl.seeker_state)
                    if prev_st == SEEKER_STT and msl.seeker_state in (SEEKER_MEMORY, SEEKER_SEDUCED):
                        reward += 2.5 if msl.seeker_state == SEEKER_SEDUCED else 1.5
                    self.prev_blue_msl_states[msl.uid] = msl.seeker_state
                    if not msl.active and not msl.scored_hit:
                        self.blue_msl_defeated_count += 1
                        if stage == 3 and self.blue_msl_defeated_count == 1 and self.total_enemy_missiles_planned == 2:
                            reward += 40.0

            self.blue_rwr = update_fighter_rwr(self.blue, self.missiles, PHYSICS_DT, self._log)
            self.red_rwr = update_fighter_rwr(self.red, self.missiles, PHYSICS_DT, self._log)

            if self.record_trajectory:
                self._record_frame()

            # Check termination conditions
            active_red_msls = [m for m in self.missiles if m.active and m.side == "red"]
            active_blue_msls = [m for m in self.missiles if m.active and m.side == "blue"]

            if stage == 4 and not self.red.alive and not self.red_kill_credited:
                self.red_kill_credited = True
                reward += 55.0

            if not self.blue.alive and not self.red.alive:
                reward -= 80.0
                terminated = True
                outcome = "trade"
                break
            if not self.blue.alive:
                reward -= 150.0 if self.blue.crashed else 120.0
                terminated = True
                outcome = "crash" if self.blue.crashed else "killed"
                break
            if stage < 4:
                if not active_red_msls and not self.salvo_queue:
                    reward += 100.0
                    terminated = True
                    outcome = "survived"
                    break
            else:
                if not self.red.alive:
                    if not active_red_msls:
                        reward += 85.0
                        terminated = True
                        outcome = "win"
                        break
                    # Still have incoming missile to dodge before declaring clean win
                elif self.blue.ammo_left == 0 and self.red.ammo_left == 0 and not active_blue_msls and not active_red_msls:
                    terminated = True
                    outcome = "winchester_draw"
                    break

            if self.sim_time >= MAX_SIM_TIME:
                truncated = True
                outcome = "timeout_survived" if (stage < 4 and self.blue.alive) else "timeout_draw"
                if stage < 4 and self.blue.alive:
                    reward += 60.0
                elif stage == 4:
                    reward -= 20.0
                break

        # Minimal dense shaping
        if not terminated and not truncated:
            if self.blue.speed() > 165.0:
                reward += 0.02
            else:
                reward -= 0.08
            # Dive-weighted terrain pull-up gradient below 1500 m AGL
            b_agl = float(self.blue.pos[2]) - float(
                self.terrain.height(float(self.blue.pos[0]), float(self.blue.pos[1]))
            )
            if b_agl < 1500.0:
                frac = max(0.0, (1500.0 - b_agl) / 1500.0)
                dive_mult = 1.0 + 2.5 * max(0.0, -math.sin(self.blue.pitch))
                reward -= 0.85 * frac * frac * dive_mult
            if stage == 4:
                # Reward holding radar gimbal / datalink / SARH illumination for active own missiles
                if any(
                    m.side == "blue" and m.active and (m.dl_alive or m.seeker_state == SEEKER_STT)
                    for m in self.missiles
                ):
                    reward += 0.18
                if self.blue.ammo_left > 0 and self.red.alive:
                    rel_b = self.red.pos - self.blue.pos
                    u_b = rel_b / max(1.0, float(np.linalg.norm(rel_b)))
                    f_hat, _, _ = self.blue.basis()
                    cos_b = float(np.dot(f_hat, u_b))
                    if cos_b < -0.25:
                        reward -= 0.12
                    if not self.blue_rwr or self.blue_rwr[0]["ttg"] > 10.0:
                        reward += 0.04 * max(0.0, cos_b)
                    if self.blue.radar_locked:
                        reward += 0.08

        defeat_reasons = [
            m.defeat_reason
            for m in self.missiles
            if m.target_side == "blue" and not m.active and not m.scored_hit and m.defeat_reason
        ]
        if (terminated or truncated) and self.record_trajectory:
            self.trajectory["outcome"] = outcome
            self.trajectory["defeat_reasons"] = defeat_reasons

        obs = build_observation(self.blue, self.red, self.blue_rwr, self.missiles, self.terrain)
        info = {
            "outcome": outcome,
            "survived": bool(self.blue.alive),
            "kill": bool(not self.red.alive),
            "defeat_reasons": defeat_reasons,
            "chaff_used": self.blue.profile.max_chaff - self.blue.chaff_left,
            "sim_time": self.sim_time,
        }
        return obs, float(reward), terminated, truncated, info
