"""4-stage PPO curriculum training with VecNormalize and Stage 4 self-play pool."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from bvr_evasion.env import BVREvasionEnv


class _EnvFactory:
    """Top-level picklable environment factory for Windows SubprocVecEnv."""

    def __init__(self, stage: int, seed: int) -> None:
        self.stage = int(stage)
        self.seed = int(seed)

    def __call__(self) -> BVREvasionEnv:
        import torch

        torch.set_num_threads(1)
        return BVREvasionEnv(stage=self.stage, opponent_mode="doctrinal", seed=self.seed)


class SelfPlayPoolCallback(BaseCallback):
    """Periodically snapshots the active PPO policy into Stage 4 opponent envs."""

    def __init__(self, vec_env: VecNormalize, refresh_every: int = 100_000, pool_dir: Path | None = None) -> None:
        super().__init__()
        self.vec_env = vec_env
        self.refresh_every = int(refresh_every)
        self.pool_dir = pool_dir
        self.next_refresh: int | None = None
        self.pool: list[Path] = []
        self._rng = np.random.default_rng(7)

    def _on_training_start(self) -> None:
        self.next_refresh = self.num_timesteps + self.refresh_every

    def _on_step(self) -> bool:
        if self.next_refresh is None or self.num_timesteps < self.next_refresh or self.pool_dir is None:
            return True
        self.next_refresh += self.refresh_every
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        snap_path = self.pool_dir / f"sp_{self.num_timesteps}.zip"
        self.model.save(str(snap_path))
        self.pool.append(snap_path)
        if len(self.pool) > 5:
            self.pool = self.pool[-5:]

        # Keep 50% of envs against Doctrinal Bandit, 50% against frozen self-play snapshots
        chosen_path = str(self._rng.choice(self.pool))
        use_norm = bool(self.vec_env.norm_obs)
        if use_norm and self.vec_env.obs_rms is not None:
            obs_mean = self.vec_env.obs_rms.mean.copy()
            obs_var = self.vec_env.obs_rms.var.copy()
        else:
            obs_mean = np.zeros(1, dtype=np.float32)
            obs_var = np.ones(1, dtype=np.float32)
        clip_obs = float(self.vec_env.clip_obs)
        n_envs = self.vec_env.num_envs
        odd_idx = [i for i in range(n_envs) if i % 2 == 1]
        even_idx = [i for i in range(n_envs) if i % 2 == 0]
        if odd_idx:
            self.vec_env.venv.env_method(
                "load_opponent_snapshot",
                chosen_path,
                obs_mean,
                obs_var,
                clip_obs,
                use_norm,
                indices=odd_idx,
            )
        if even_idx:
            self.vec_env.venv.env_method("set_opponent_mode", "doctrinal", indices=even_idx)
        print(f"[SelfPlay] Snapshot saved ({snap_path.name}); pool size={len(self.pool)}")
        return True


def _make_vec_env(stage: int, n_envs: int, seed: int) -> DummyVecEnv | SubprocVecEnv:
    factories = [_EnvFactory(stage=stage, seed=seed + i * 101) for i in range(n_envs)]
    if n_envs > 1:
        return SubprocVecEnv(factories)
    return DummyVecEnv(factories)


def _set_vec_stage(vec_env: VecNormalize, stage: int) -> None:
    vec_env.venv.env_method("set_stage", stage)
    vec_env.venv.env_method("set_opponent_mode", "doctrinal")
    vec_env.venv.env_method("set_mix_defensive_replay", stage == 4)


def _set_lr(model: PPO, lr: float) -> None:
    model.learning_rate = lr
    model.lr_schedule = lambda _, _lr=lr: _lr
    for pg in model.policy.optimizer.param_groups:
        pg["lr"] = lr


def train_curriculum(args: argparse.Namespace) -> None:
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pool_dir = ckpt_dir / "self_play_pool"

    if args.fast:
        stage_steps = [(1, 16_000, 3e-4), (2, 16_000, 2.5e-4), (3, 16_000, 2e-4), (4, 16_000, 1.5e-4)]
    else:
        stage_steps = [
            (1, 180_000, 3.0e-4),
            (2, 300_000, 2.2e-4),
            (3, 280_000, 1.6e-4),
            (4, 600_000, 1.5e-4),
        ]

    base_env = _make_vec_env(stage=1, n_envs=args.n_envs, seed=args.seed)
    vec_env = VecNormalize(base_env, norm_obs=False, norm_reward=True, clip_obs=5.0, clip_reward=10.0)

    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        gamma=0.992,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        learning_rate=3e-4,
        policy_kwargs={"net_arch": [256, 256]},
        device="cpu",
        seed=args.seed,
        verbose=1,
    )

    # Save untrained Episode 1 snapshot for evolution comparison GIF
    model.save(str(ckpt_dir / "ppo_ep1.zip"))
    vec_env.save(str(ckpt_dir / "vecnorm_ep1.pkl"))
    print(f"Saved untrained baseline -> {ckpt_dir / 'ppo_ep1.zip'}")

    for stage, steps, lr in stage_steps:
        print(f"\n========== CURRICULUM STAGE {stage} ({steps:,} steps, lr={lr:.1e}) ==========")
        _set_vec_stage(vec_env, stage)
        _set_lr(model, lr)
        callback = (
            SelfPlayPoolCallback(vec_env, refresh_every=200_000, pool_dir=pool_dir)
            if (stage == 4 and not args.fast)
            else None
        )
        model.learn(total_timesteps=steps, reset_num_timesteps=False, callback=callback, progress_bar=False)
        model.save(str(ckpt_dir / f"ppo_stage{stage}.zip"))
        vec_env.save(str(ckpt_dir / f"vecnorm_stage{stage}.pkl"))
        print(f"Saved checkpoint -> {ckpt_dir / f'ppo_stage{stage}.zip'}")

    vec_env.close()
    print("\n4-stage PPO curriculum complete.")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train 4-stage BVR evasion & duel PPO curriculum.")
    ap.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast", action="store_true", help="Short smoke-test curriculum run.")
    return ap.parse_args()


def main() -> None:
    train_curriculum(parse_args())


if __name__ == "__main__":
    main()
