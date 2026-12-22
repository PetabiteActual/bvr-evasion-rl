"""Unit tests for 3D BVR physics, triple-gate seeker, RWR blind cones, ACMI, and renderer."""

from __future__ import annotations

import math
from pathlib import Path

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from bvr_evasion.acmi import export_acmi
from bvr_evasion.baselines import Doctrinal3DPilot
from bvr_evasion.env import BVREvasionEnv
from bvr_evasion.physics import (
    PHYSICS_DT,
    SEEKER_MEMORY,
    SEEKER_SEDUCED,
    SEEKER_STT,
    ChaffPuff,
    FighterState,
    MissileState,
    TerrainMap,
    fighter_basis,
    update_fighter_rwr,
)
from bvr_evasion.profiles import AIRFRAMES, MISSILES
from bvr_evasion.renderer import CMOTacviewRenderer


@pytest.mark.parametrize("stage", [1, 2, 3, 4])
def test_gymnasium_check_env(stage: int) -> None:
    env = BVREvasionEnv(stage=stage)
    check_env(env, skip_render_check=True)


def test_anti_nerf_missile_lethality_vs_non_maneuvering_target() -> None:
    """Inside WEZ, an AIM-120C must kill a straight-and-level non-maneuvering target >= 9/10 times."""
    kills = 0
    for i in range(10):
        env = BVREvasionEnv(stage=2)
        env.reset(
            seed=500 + i,
            options={
                "launch_range": 9500.0 + i * 350.0,
                "aspect_deg": 0.0,
                "blue_alt": 6000.0,
                "red_alt": 6500.0,
            },
        )
        # Straight-and-level 1G flight, no chaff
        level_action = np.array([0.0, (1.0 + 2.0) / 11.0 * 2.0 - 1.0, 0.5, -1.0, -1.0], dtype=np.float32)
        for _ in range(250):
            _, _, term, trunc, info = env.step(level_action)
            if term or trunc:
                if info["outcome"] == "killed":
                    kills += 1
                break
    assert kills >= 9, f"Expected >= 9/10 kills vs non-maneuvering target, got {kills}/10"


def test_induced_drag_g_bleed() -> None:
    terrain = TerrainMap(seed=0)
    f_1g = FighterState(
        side="blue", callsign="A", profile=AIRFRAMES["F-16C"], missile_profile=MISSILES["AIM-120C"],
        pos=np.array([0.0, 0.0, 6000.0]), vel=np.array([300.0, 0.0, 0.0]), heading=0.0, pitch=0.0,
    )
    f_9g = FighterState(
        side="blue", callsign="B", profile=AIRFRAMES["F-16C"], missile_profile=MISSILES["AIM-120C"],
        pos=np.array([0.0, 0.0, 6000.0]), vel=np.array([300.0, 0.0, 0.0]), heading=0.0, pitch=0.0,
    )
    for _ in range(60):  # 3.0 seconds
        f_1g.step(0.0, 1.0, 0.8, PHYSICS_DT, terrain)
        f_9g.step(0.0, 9.0, 0.8, PHYSICS_DT, terrain)
    assert f_9g.speed() < f_1g.speed() - 25.0


def test_look_down_notch_vs_look_up_sky() -> None:
    terrain = TerrainMap(seed=1)
    rng = np.random.default_rng(7)
    events: list[str] = []

    def _run_beam(msl_alt: float, target_alt: float) -> int:
        shooter = FighterState(
            "red", "R", AIRFRAMES["Su-27"], MISSILES["AIM-120C"],
            np.array([15000.0, 0.0, msl_alt]), np.array([-300.0, 0.0, 0.0]), math.pi, 0.0,
        )
        # Target flies perpendicular (North) -> near-zero radial Doppler
        target = FighterState(
            "blue", "B", AIRFRAMES["F-16C"], MISSILES["AIM-120C"],
            np.array([0.0, 0.0, target_alt]), np.array([0.0, 280.0, 0.0]), math.pi / 2, 0.0,
        )
        msl = MissileState(
            uid=1, side="red", target_side="blue", profile=MISSILES["AIM-120C"],
            pos=np.array([6500.0, 0.0, msl_alt]), vel=np.array([-700.0, 0.0, 0.0]),
            launch_range=15000.0, age=4.0, seeker_state=SEEKER_STT, pitbull=True, motor_burn=False,
            track_pos=target.pos.copy(), track_vel=target.vel.copy(),
        )
        for _ in range(16):  # 0.8 s
            target_prev = target.pos.copy()
            target.pos = target.pos + target.vel * PHYSICS_DT
            msl.update_and_step(PHYSICS_DT, shooter, target, target_prev, [], terrain, rng, events.append)
        return msl.seeker_state

    # Look-down (missile 2 km above target) -> notch breaks STT into MEMORY
    assert _run_beam(msl_alt=6000.0, target_alt=4000.0) == SEEKER_MEMORY
    # Look-up (missile 3 km below high target) -> clear sky, clutter notch closed, holds STT
    assert _run_beam(msl_alt=4500.0, target_alt=7500.0) == SEEKER_STT


def test_triple_gate_chaff_rejection_and_seduction() -> None:
    terrain = TerrainMap(seed=2)
    rng = np.random.default_rng(19)
    events: list[str] = []

    def _run_chaff(target_vel: np.ndarray, puff_pos: np.ndarray, puff_vel: np.ndarray) -> int:
        shooter = FighterState(
            "red", "R", AIRFRAMES["Su-27"], MISSILES["AIM-120C"],
            np.array([15000.0, 0.0, 6000.0]), np.array([-300.0, 0.0, 0.0]), math.pi, 0.0,
        )
        target = FighterState(
            "blue", "B", AIRFRAMES["F-16C"], MISSILES["AIM-120C"],
            np.array([0.0, 0.0, 5000.0]), target_vel.copy(), math.atan2(target_vel[1], target_vel[0]), 0.0,
        )
        msl = MissileState(
            uid=2, side="red", target_side="blue", profile=MISSILES["AIM-120C"],
            pos=np.array([6000.0, 0.0, 6500.0]), vel=np.array([-700.0, 0.0, 0.0]),
            launch_range=15000.0, age=4.0, seeker_state=SEEKER_STT, pitbull=True, motor_burn=False,
            track_pos=target.pos.copy(), track_vel=target.vel.copy(),
        )
        puff = ChaffPuff(uid=9, owner="blue", pos=puff_pos.copy(), vel=puff_vel.copy(), age=0.6)
        msl.update_and_step(PHYSICS_DT, shooter, target, target.pos.copy(), [puff], terrain, rng, events.append)
        return msl.seeker_state

    # Head-on target (+280 m/s toward missile) vs slow chaff (0 m/s) -> velocity gate rejects chaff
    assert _run_chaff(np.array([280.0, 0.0, 0.0]), np.array([20.0, 0.0, 5000.0]), np.array([5.0, 0.0, 0.0])) == SEEKER_STT
    # Beaming target (near-zero radial Doppler) + close blooming chaff -> triple gate seduces seeker
    assert _run_chaff(np.array([0.0, 260.0, 0.0]), np.array([20.0, 10.0, 5000.0]), np.array([0.0, 10.0, 0.0])) == SEEKER_SEDUCED


def test_rwr_blind_cone_freezes_track() -> None:
    events: list[str] = []
    # Fighter heading East, banked +85 deg (right wing down -> canopy/belly points East/West!)
    # Missile due South -> directly in the horizontal canopy/belly blind cone!
    fighter = FighterState(
        "blue", "VIPER-1", AIRFRAMES["F-16C"], MISSILES["AIM-120C"],
        np.array([0.0, 0.0, 5000.0]), np.array([300.0, 0.0, 0.0]), 0.0, 0.0, bank=math.radians(85.0),
    )
    msl = MissileState(
        uid=5, side="red", target_side="blue", profile=MISSILES["AIM-120C"],
        pos=np.array([0.0, -5000.0, 5000.0]), vel=np.array([0.0, 700.0, 0.0]), launch_range=10000.0,
    )
    # Seed valid track first while wings level
    fighter.bank = 0.0
    th0 = update_fighter_rwr(fighter, [msl], PHYSICS_DT, events.append)
    assert th0[0]["rwr_blind"] is False

    # Now roll 85 deg right so belly/canopy points at the missile
    fighter.bank = math.radians(85.0)
    msl.pos = np.array([2000.0, -4500.0, 5000.0])  # moved while blind
    th1 = update_fighter_rwr(fighter, [msl], 0.5, events.append)
    assert th1[0]["rwr_blind"] is True
    assert th1[0]["rwr_age"] >= 0.49
    # Frozen on old x=0.0, not updated to 2000.0
    assert abs(float(th1[0]["pos"][0]) - 0.0) < 1e-3


def test_terrain_los_and_recoverable_datalink() -> None:
    terrain = TerrainMap(seed=42)
    # Place endpoints on opposite sides of the tallest peak at low altitude
    px, py, _, _ = max(terrain.peaks, key=lambda p: p[2])
    p1 = np.array([px - 5000.0, py, 300.0])
    p2 = np.array([px + 5000.0, py, 300.0])
    assert terrain.has_los(p1, p2) is False
    assert terrain.has_los(p1 + [0, 0, 5000], p2 + [0, 0, 5000]) is True

    # Recoverable DL: turn shooter away (breaks gimbal) -> DL drops; turn back -> DL restores
    rng = np.random.default_rng(1)
    events: list[str] = []
    flat = TerrainMap(seed=0)
    shooter = FighterState(
        "blue", "B", AIRFRAMES["F-16C"], MISSILES["AIM-120C"],
        np.array([0.0, 0.0, 8000.0]), np.array([300.0, 0.0, 0.0]), 0.0, 0.0,
    )
    target = FighterState(
        "red", "R", AIRFRAMES["Su-27"], MISSILES["AIM-120C"],
        np.array([20000.0, 0.0, 8000.0]), np.array([-300.0, 0.0, 0.0]), math.pi, 0.0,
    )
    msl = MissileState(
        uid=7, side="blue", target_side="red", profile=MISSILES["AIM-120C"],
        pos=np.array([4000.0, 0.0, 8000.0]), vel=np.array([800.0, 0.0, 0.0]), launch_range=20000.0, age=1.0,
    )
    shooter.update_radar_lock(target, flat, PHYSICS_DT)
    msl.update_and_step(PHYSICS_DT, shooter, target, target.pos.copy(), [], flat, rng, events.append)
    assert msl.dl_alive is True

    # Shooter turns away 120 deg -> lock lost -> DL lost
    shooter.heading = math.radians(120.0)
    shooter.update_radar_lock(target, flat, PHYSICS_DT)
    msl.update_and_step(PHYSICS_DT, shooter, target, target.pos.copy(), [], flat, rng, events.append)
    assert msl.dl_alive is False

    # Shooter turns back -> lock re-acquired -> DL restored
    shooter.heading = 0.0
    shooter.update_radar_lock(target, flat, PHYSICS_DT)
    msl.update_and_step(PHYSICS_DT, shooter, target, target.pos.copy(), [], flat, rng, events.append)
    assert msl.dl_alive is True


def test_acmi_export_and_renderer_sanity(tmp_path: Path) -> None:
    env = BVREvasionEnv(stage=4, record_trajectory=True)
    pilot_b = Doctrinal3DPilot(crank_sign=1.0)
    env.reset(
        seed=77,
        options={"blue_airframe": "F-16C", "red_airframe": "Su-27", "blue_missile": "AIM-120C", "red_missile": "R-27ER", "launch_range": 16000.0},
    )
    for _ in range(110):
        act = pilot_b.predict_action(
            fighter=env.blue, rwr_threats=env.blue_rwr, own_missiles=env.missiles, bandit=env.red, terrain=env.terrain
        )
        _, _, term, trunc, _ = env.step(act)
        if term or trunc:
            break

    acmi_path = export_acmi(env.trajectory, tmp_path / "test.txt.acmi")
    txt = acmi_path.read_text(encoding="utf-8")
    assert "FileType=text/acmi/tacview" in txt
    assert "FileVersion=2.2" in txt
    assert "Type=Air+FixedWing" in txt

    renderer = CMOTacviewRenderer(width=1080, height=600)
    try:
        mid = len(env.trajectory["frames"]) // 2
        img_pip = renderer.render_frame(env.trajectory, mid, env.terrain, cam_mode=1)
        assert img_pip.size == (1080, 600)
        out_dir = Path("results")
        out_dir.mkdir(exist_ok=True)
        img_pip.save(out_dir / "render_sanity.png")
    finally:
        renderer.release()
