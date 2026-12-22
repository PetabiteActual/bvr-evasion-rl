"""Live interactive 60 FPS CMO + Tacview 3D viewer (Pygame + ModernGL)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pygame
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from bvr_evasion.baselines import Doctrinal3DPilot
from bvr_evasion.env import BVREvasionEnv
from bvr_evasion.renderer import CMOTacviewRenderer


def _load_policy(ckpt_path: Path | None, vecnorm_path: Path | None):
    if ckpt_path is None or not ckpt_path.exists():
        return None, None
    model = PPO.load(str(ckpt_path), device="cpu")
    vn = None
    if vecnorm_path is not None and vecnorm_path.exists():
        dummy = DummyVecEnv([lambda: BVREvasionEnv(stage=4)])
        vn = VecNormalize.load(str(vecnorm_path), dummy)
        vn.training = False
        vn.norm_reward = False
    return model, vn


def _rollout_episode(env: BVREvasionEnv, model, vn, seed: int, stage: int):
    obs, _ = env.reset(seed=seed, options={"stage": stage})
    fallback = Doctrinal3DPilot()
    while True:
        if model is not None:
            o = vn.normalize_obs(obs[None, :]) if vn is not None else obs[None, :]
            act, _ = model.predict(o, deterministic=True)
            act = act[0]
        else:
            act = fallback.predict_action(
                fighter=env.blue,
                rwr_threats=env.blue_rwr,
                own_missiles=env.missiles,
                bandit=env.red,
                terrain=env.terrain,
            )
        obs, _, terminated, truncated, _ = env.step(act)
        if terminated or truncated:
            break
    return env.trajectory, env.terrain


def run_viewer(args: argparse.Namespace) -> None:
    pygame.init()
    screen = pygame.display.set_mode((args.width, args.height))
    pygame.display.set_caption("BVR Evasion RL — Tactical 3D Viewer")
    clock = pygame.time.Clock()

    model, vn = _load_policy(Path(args.model) if args.model else None, Path(args.vecnorm) if args.vecnorm else None)
    renderer = CMOTacviewRenderer(width=args.width, height=args.height)
    env = BVREvasionEnv(stage=args.stage, record_trajectory=True)

    seed = args.seed
    manual_mode = False
    cam_mode = 1
    paused = False
    dragging = False
    last_mouse = (0, 0)

    traj, terrain = _rollout_episode(env, model, vn, seed=seed, stage=args.stage)
    frame_idx = 0
    manual_obs = None

    print(
        "Controls: [1-4] Camera | [Space] Pause | [Left/Right] Scrub | "
        "[Drag] Orbit | [Scroll] Zoom | [R] New Matchup | [Tab] Manual Fly | [Esc] Quit"
    )

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_1:
                    cam_mode = 1
                elif ev.key == pygame.K_2:
                    cam_mode = 2
                elif ev.key == pygame.K_3:
                    cam_mode = 3
                elif ev.key == pygame.K_4:
                    cam_mode = 4
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_r:
                    seed += 1
                    renderer.reset_camera_smoothing()
                    if manual_mode:
                        manual_obs, _ = env.reset(seed=seed, options={"stage": args.stage})
                        traj, terrain = env.trajectory, env.terrain
                    else:
                        traj, terrain = _rollout_episode(env, model, vn, seed=seed, stage=args.stage)
                    frame_idx = 0
                elif ev.key == pygame.K_TAB:
                    manual_mode = not manual_mode
                    renderer.reset_camera_smoothing()
                    if manual_mode:
                        manual_obs, _ = env.reset(seed=seed, options={"stage": args.stage})
                        traj, terrain = env.trajectory, env.terrain
                        frame_idx = 0
                    else:
                        traj, terrain = _rollout_episode(env, model, vn, seed=seed, stage=args.stage)
                        frame_idx = 0
                elif ev.key == pygame.K_LEFT and not manual_mode:
                    renderer.reset_camera_smoothing()
                    frame_idx = max(0, frame_idx - 20)
                elif ev.key == pygame.K_RIGHT and not manual_mode:
                    renderer.reset_camera_smoothing()
                    frame_idx = min(len(traj["frames"]) - 1, frame_idx + 20)
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                if ev.button == 1:
                    dragging = True
                    last_mouse = ev.pos
                elif ev.button == 4:
                    renderer.zoom_scale = max(0.35, renderer.zoom_scale * 0.9)
                elif ev.button == 5:
                    renderer.zoom_scale = min(2.8, renderer.zoom_scale * 1.1)
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
            elif ev.type == pygame.MOUSEMOTION and dragging:
                dx = ev.pos[0] - last_mouse[0]
                dy = ev.pos[1] - last_mouse[1]
                last_mouse = ev.pos
                renderer.orbit_yaw_offset -= dx * 0.008
                renderer.orbit_pitch_offset += dy * 0.006

        if manual_mode:
            keys = pygame.key.get_pressed()
            roll = (1.0 if keys[pygame.K_d] else 0.0) - (1.0 if keys[pygame.K_a] else 0.0)
            pitch_g = (0.95 if keys[pygame.K_w] else 0.0) + (-0.8 if keys[pygame.K_s] else 0.0)
            thr = 1.0 if keys[pygame.K_LSHIFT] else (-0.8 if keys[pygame.K_LCTRL] else 0.4)
            chaff = 1.0 if keys[pygame.K_c] else -1.0
            fire = 1.0 if keys[pygame.K_f] else -1.0
            if not paused and env.blue.alive and env.sim_time < 55.0:
                _, _, done, trunc, _ = env.step(np.array([roll, pitch_g, thr, chaff, fire], dtype=np.float32))
                traj = env.trajectory
                frame_idx = len(traj["frames"]) - 1
                if done or trunc:
                    paused = True
        elif not paused:
            if frame_idx < len(traj["frames"]) - 1:
                frame_idx += 1

        img = renderer.render_frame(traj, frame_idx, terrain, cam_mode=cam_mode)
        surf = pygame.image.fromstring(img.tobytes(), img.size, img.mode)
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(30)

    renderer.release()
    pygame.quit()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Interactive BVR Tactical 3D viewer.")
    ap.add_argument("--model", type=str, default="checkpoints/ppo_stage4.zip")
    ap.add_argument("--vecnorm", type=str, default="checkpoints/vecnorm_stage4.pkl")
    ap.add_argument("--stage", type=int, default=4, choices=[1, 2, 3, 4])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--width", type=int, default=1180)
    ap.add_argument("--height", type=int, default=660)
    return ap.parse_args()


def main() -> None:
    run_viewer(parse_args())


if __name__ == "__main__":
    main()
