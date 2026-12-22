"""Held-out evaluation suite, WEZ maps, ACMI export, GIFs, and telemetry plots."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from tqdm import tqdm

from bvr_evasion.acmi import export_acmi
from bvr_evasion.baselines import ColdDragPolicy, Doctrinal3DPilot, RandomPolicy
from bvr_evasion.env import BVREvasionEnv
from bvr_evasion.physics import SEEKER_NAMES
from bvr_evasion.renderer import (
    CMOTacviewRenderer,
    _load_font,
    render_gif,
    render_side_by_side_gif,
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _load_ppo(ckpt_path: Path, vn_path: Path) -> tuple[PPO, VecNormalize]:
    model = PPO.load(str(ckpt_path), device="cpu")
    dummy = DummyVecEnv([lambda: BVREvasionEnv(stage=4)])
    vn = VecNormalize.load(str(vn_path), dummy)
    vn.training = False
    vn.norm_reward = False
    return model, vn


def _run_episode(
    env: BVREvasionEnv,
    policy_kind: str,
    policy_obj: Any,
    vn: VecNormalize | None,
    seed: int,
    options: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    obs, _ = env.reset(seed=seed, options=options)
    while True:
        if policy_kind == "ppo":
            o = vn.normalize_obs(obs[None, :]) if vn is not None else obs[None, :]
            act, _ = policy_obj.predict(o, deterministic=True)
            act = act[0]
        else:
            act = policy_obj.predict_action(
                fighter=env.blue,
                rwr_threats=env.blue_rwr,
                own_missiles=env.missiles,
                bandit=env.red,
                terrain=env.terrain,
            )
        obs, _, term, trunc, info = env.step(act)
        if term or trunc:
            return info, env.trajectory


def evaluate_policy_suite(
    policies: list[tuple[str, str, Any, VecNormalize | None]],
    n_1v1: int,
    n_salvo: int,
    n_duel: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(2026)

    # Pre-generate identical held-out scenario seeds & geometries across all policies
    sc_1v1 = [
        (
            10000 + i,
            {
                "stage": 2,
                "launch_range": float(rng.uniform(5500.0, 18000.0)),
                "aspect_deg": float(rng.uniform(-120.0, 120.0)),
                "blue_alt": float(rng.uniform(3500.0, 9000.0)),
                "red_alt": float(rng.uniform(4500.0, 10000.0)),
                "salvo": False,
            },
        )
        for i in range(n_1v1)
    ]
    sc_salvo = [
        (
            20000 + i,
            {
                "stage": 3,
                "launch_range": float(rng.uniform(6000.0, 12000.0)),
                "aspect_deg": float(rng.uniform(-60.0, 60.0)),
                "salvo": True,
                "salvo_delay": float(rng.uniform(3.5, 6.5)),
            },
        )
        for i in range(n_salvo)
    ]
    sc_duel = [
        (
            30000 + i,
            {"stage": 4},
        )
        for i in range(n_duel)
    ]

    summary: dict[str, Any] = {
        "counts": {"defensive_1v1": n_1v1, "salvo_2msl": n_salvo, "asymmetric_duel": n_duel},
        "policies": {},
    }

    for name, kind, obj, vn in policies:
        print(f"\nEvaluating [{name}] ...")
        env_d = BVREvasionEnv(stage=2, record_trajectory=False)
        res_1v1 = []
        reasons: Counter[str] = Counter()
        for seed, opts in tqdm(sc_1v1, desc=f"{name} 1v1", leave=False):
            info, _ = _run_episode(env_d, kind, obj, vn, seed, opts)
            res_1v1.append(
                {
                    "range_km": opts["launch_range"] / 1000.0,
                    "aspect_deg": opts["aspect_deg"],
                    "survived": info["survived"],
                    "chaff_used": info["chaff_used"],
                }
            )
            if info["survived"]:
                for r in info["defeat_reasons"]:
                    reasons[r] += 1

        env_s = BVREvasionEnv(stage=3, record_trajectory=False)
        salvo_surv = 0
        for seed, opts in tqdm(sc_salvo, desc=f"{name} salvo", leave=False):
            info, _ = _run_episode(env_s, kind, obj, vn, seed, opts)
            if info["survived"]:
                salvo_surv += 1

        env_u = BVREvasionEnv(stage=4, record_trajectory=False)
        duel_outcomes: Counter[str] = Counter()
        duel_kills = 0
        duel_surv = 0
        for seed, opts in tqdm(sc_duel, desc=f"{name} duel", leave=False):
            info, _ = _run_episode(env_u, kind, obj, vn, seed, opts)
            duel_outcomes[info["outcome"]] += 1
            if info["kill"]:
                duel_kills += 1
            if info["survived"]:
                duel_surv += 1

        surv_1v1 = float(np.mean([r["survived"] for r in res_1v1]))
        surv_nez = float(np.mean([r["survived"] for r in res_1v1 if r["range_km"] <= 10.0]))
        surv_salvo = float(salvo_surv / max(1, n_salvo))
        win_duel = float(duel_outcomes["win"] / max(1, n_duel))
        kill_duel = float(duel_kills / max(1, n_duel))
        surv_duel = float(duel_surv / max(1, n_duel))
        avg_chaff = float(np.mean([r["chaff_used"] for r in res_1v1]))

        summary["policies"][name] = {
            "defensive_1v1_survival": surv_1v1,
            "nez_survival_lt10km": surv_nez,
            "salvo_2msl_survival": surv_salvo,
            "duel_win_rate": win_duel,
            "duel_kill_rate": kill_duel,
            "duel_survival_rate": surv_duel,
            "duel_outcomes": dict(duel_outcomes),
            "avg_chaff_used": avg_chaff,
            "defeat_reasons": dict(reasons),
            "wez_points": res_1v1,
        }
        print(
            f"  1v1 Surv={surv_1v1*100:.1f}% (NEZ={surv_nez*100:.1f}%) | "
            f"Salvo={surv_salvo*100:.1f}% | Duel Win={win_duel*100:.1f}% "
            f"Kill={kill_duel*100:.1f}% Surv={surv_duel*100:.1f}% | Chaff={avg_chaff:.2f}"
        )

    return summary


def plot_wez_and_benchmark(metrics: dict[str, Any], output_path: Path) -> None:
    """Plot 4-policy survival vs range, polar WEZ heatmaps, and defeat mechanisms."""
    fig = plt.figure(figsize=(14.2, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.08])

    # Top-left & mid: Survival vs Launch Range
    ax_rng = fig.add_subplot(gs[0, :2])
    bins = np.array([5.5, 8.0, 10.5, 13.0, 15.5, 18.1])
    centers = 0.5 * (bins[:-1] + bins[1:])
    colors = {"Random": "#7F7F7F", "Cold Drag": "#D55E00", "Doctrinal Pilot": "#0072B2", "PPO Stage 4": "#009E73"}
    markers = {"Random": "x", "Cold Drag": "s", "Doctrinal Pilot": "^", "PPO Stage 4": "o"}

    for name, info in metrics["policies"].items():
        pts = info["wez_points"]
        ys = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            vals = [p["survived"] for p in pts if lo <= p["range_km"] < hi]
            ys.append(float(np.mean(vals)) * 100.0 if vals else 0.0)
        ax_rng.plot(centers, ys, label=name, color=colors.get(name, "#333"), marker=markers.get(name, "o"), linewidth=2.4, markersize=7)

    ax_rng.axvspan(5.5, 10.0, color="#FEE2E2", alpha=0.45, label="Tight NEZ (5.5-10 km)")
    ax_rng.set_xlabel("Missile Launch Range (km)")
    ax_rng.set_ylabel("Survival Rate (%)")
    ax_rng.set_ylim(-3, 108)
    ax_rng.set_title("1-v-1 Defensive Survival Rate vs. Launch Range (4 Policies)", fontweight="bold")
    ax_rng.grid(True, linestyle="--", alpha=0.35)
    ax_rng.legend(loc="lower right", frameon=True, ncol=2)

    # Top-right: Defeat Mechanism Breakdown (PPO vs Doctrinal)
    ax_mech = fig.add_subplot(gs[0, 2])
    reason_order = ["chaff", "notch", "kinematic", "gimbal", "terrain_mask", "terrain_impact"]
    reason_labels = ["Chaff", "Notch", "Kinematic", "Gimbal", "Terrain", "Msl Ground"]
    reason_colors = ["#F59E0B", "#06B6D4", "#3B82F6", "#8B5CF6", "#10B981", "#6B7280"]
    compare_names = [n for n in ("Cold Drag", "Doctrinal Pilot", "PPO Stage 4") if n in metrics["policies"]]
    bottoms = np.zeros(len(compare_names))
    for r_key, r_lbl, r_col in zip(reason_order, reason_labels, reason_colors):
        vals = []
        for pname in compare_names:
            dr = metrics["policies"][pname]["defeat_reasons"]
            tot = max(1, sum(dr.values()))
            vals.append(dr.get(r_key, 0) / tot * 100.0)
        ax_mech.bar(compare_names, vals, bottom=bottoms, label=r_lbl, color=r_col, edgecolor="white", linewidth=0.5)
        bottoms += np.array(vals)
    ax_mech.set_ylabel("Share of Defeated Missiles (%)")
    ax_mech.set_ylim(0, 105)
    ax_mech.set_title("Survival Mechanism Breakdown", fontweight="bold")
    ax_mech.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)

    # Bottom row: Polar WEZ heatmaps (Doctrinal vs PPO) + Salvo/Duel bar summary
    r_edges = np.linspace(5.5, 18.0, 6)
    a_edges = np.linspace(-120.0, 120.0, 7)

    for col_idx, pname in enumerate(("Doctrinal Pilot", "PPO Stage 4")):
        ax_p = fig.add_subplot(gs[1, col_idx], projection="polar")
        pts = metrics["policies"][pname]["wez_points"]
        grid = np.full((len(r_edges) - 1, len(a_edges) - 1), np.nan)
        for ri in range(len(r_edges) - 1):
            for ai in range(len(a_edges) - 1):
                vals = [
                    p["survived"]
                    for p in pts
                    if r_edges[ri] <= p["range_km"] < r_edges[ri + 1]
                    and a_edges[ai] <= p["aspect_deg"] < a_edges[ai + 1]
                ]
                if vals:
                    grid[ri, ai] = float(np.mean(vals)) * 100.0
        th, rr = np.meshgrid(np.radians(a_edges), r_edges)
        pcm = ax_p.pcolormesh(th, rr, grid, cmap="RdYlGn", vmin=0, vmax=100, shading="flat")
        ax_p.set_theta_zero_location("N")
        ax_p.set_theta_direction(-1)
        ax_p.set_thetamin(-125)
        ax_p.set_thetamax(125)
        ax_p.set_title(f"{pname} — WEZ Survival Map (%)", fontweight="bold", pad=12)
        if col_idx == 1:
            fig.colorbar(pcm, ax=ax_p, fraction=0.046, pad=0.12, label="Survival (%)")

    # Bottom-right: Salvo & 1v1 Asymmetric Duel Summary
    ax_bar = fig.add_subplot(gs[1, 2])
    cats = ["NEZ\n1-v-1", "2-Msl\nSalvo", "Duel\nWin", "Duel\nKill"]
    x = np.arange(len(cats))
    w = 0.24
    for i, pname in enumerate(compare_names):
        info = metrics["policies"][pname]
        vals = [
            info["nez_survival_lt10km"] * 100.0,
            info["salvo_2msl_survival"] * 100.0,
            info["duel_win_rate"] * 100.0,
            info["duel_kill_rate"] * 100.0,
        ]
        bars = ax_bar.bar(x + (i - 1) * w, vals, width=w, color=colors.get(pname, "#555"), label=pname)
        for b, v in zip(bars, vals):
            ax_bar.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(cats, fontweight="bold")
    ax_bar.set_ylabel("Rate (%)")
    ax_bar.set_ylim(0, 112)
    ax_bar.set_title("NEZ, Salvo & Asymmetric Duel", fontweight="bold")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(loc="upper right", fontsize=8)

    fig.suptitle("3D BVR Pulse-Doppler Evasion & Duel Benchmark", fontsize=14, fontweight="bold")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_episode_telemetry(trajectory: dict[str, Any], output_path: Path) -> None:
    """Multi-track Tacview-style telemetry strip for a textbook PPO evasion/duel."""
    frames = trajectory["frames"]
    ts = np.array([f["t"] for f in frames])
    b_alt = np.array([f["blue"]["pos"][2] / 1000.0 for f in frames])
    b_mach = np.array([f["blue"]["mach"] for f in frames])
    b_g = np.array([f["blue"]["nz"] for f in frames])
    b_blind = np.array([f["blue"]["rwr_blind"] for f in frames], dtype=bool)
    chaff_ts = [et for et, msg in trajectory.get("events", []) if "VIPER-1: CHAFF" in msg]

    m_mach = []
    m_vrad = []
    m_state = []
    for f in frames:
        ems = [m for m in f["missiles"] if m["side"] == "red"]
        if ems:
            m_mach.append(ems[0]["mach"])
            m_vrad.append(abs(ems[0]["v_rad"]))
            m_state.append(int(ems[0]["seeker_state"]))
        else:
            m_mach.append(np.nan)
            m_vrad.append(np.nan)
            m_state.append(-1)

    fig, axes = plt.subplots(4, 1, figsize=(11.5, 8.2), sharex=True, constrained_layout=True)

    # 1. Altitude + RWR Blind shading
    axes[0].plot(ts, b_alt, color="#0072B2", linewidth=2.2, label="Blue ASL (km)")
    if np.any(b_blind):
        axes[0].fill_between(ts, 0, np.max(b_alt) * 1.15, where=b_blind, color="#EF4444", alpha=0.18, label="RWR Blind Cone")
    axes[0].set_ylabel("Alt (km)")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # 2. Mach (Fighter vs Missile)
    axes[1].plot(ts, b_mach, color="#0072B2", linewidth=2.0, label="Fighter Mach")
    axes[1].plot(ts, m_mach, color="#DC2626", linewidth=2.0, label="Primary Threat Mach")
    axes[1].set_ylabel("Mach")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    # 3. Fighter G-Load + Chaff release markers
    axes[2].plot(ts, b_g, color="#009E73", linewidth=2.0, label="Load Factor (G)")
    for ct in chaff_ts:
        axes[2].axvline(ct, color="#F59E0B", linestyle="--", linewidth=1.3, alpha=0.85)
    if chaff_ts:
        axes[2].axvline(chaff_ts[0], color="#F59E0B", linestyle="--", linewidth=1.3, label="Chaff Release")
    axes[2].set_ylabel("G-Load")
    axes[2].legend(loc="upper right", fontsize=8.5)
    axes[2].grid(True, linestyle="--", alpha=0.35)

    # 4. Target Radial Doppler Velocity vs Look-Down Clutter Notch Band
    axes[3].plot(ts, m_vrad, color="#7C3AED", linewidth=2.1, label="|Target Radial Velocity| (m/s)")
    axes[3].axhspan(0, 45.0, color="#06B6D4", alpha=0.22, label="Look-Down Notch Gate (<45 m/s)")
    for ct in chaff_ts:
        axes[3].axvline(ct, color="#F59E0B", linestyle="--", linewidth=1.2, alpha=0.8)
    axes[3].set_ylabel("|V_rad| (m/s)")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend(loc="upper right", fontsize=8.5)
    axes[3].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(f"Engagement Telemetry — {trajectory.get('title', 'PPO Evasion')}", fontsize=13, fontweight="bold")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_2x2_showcase_gif(
    renderer: CMOTacviewRenderer,
    items: list[tuple[str, dict[str, Any], Any]],
    output_path: Path,
    fps: int = 12,
    frame_stride: int = 6,
    panel_size: tuple[int, int] = (490, 290),
) -> Path:
    """Render a 2x2 Tacview 3D multi-scenario showcase GIF."""
    pw, ph = panel_size
    n_max = max(len(t["frames"]) for _, t, _ in items)
    font = _load_font(12, bold=True)
    frames_out = []

    for idx in range(0, n_max, frame_stride):
        comp = Image.new("RGB", (pw * 2 + 4, ph * 2 + 48), (18, 22, 28))
        draw = ImageDraw.Draw(comp)
        for slot, (title, traj, terrain) in enumerate(items[:4]):
            gx = (slot % 2) * (pw + 4)
            gy = (slot // 2) * (ph + 24)
            f_i = min(idx, len(traj["frames"]) - 1)
            panel = renderer.render_frame(traj, f_i, terrain, cam_mode=2).resize((pw, ph), Image.Resampling.LANCZOS)
            draw.text((gx + 8, gy + 4), title, fill="#E5E7EB", font=font)
            comp.paste(panel, (gx, gy + 22))
        frames_out.append(comp.quantize(colors=128, method=Image.Quantize.FASTOCTREE))

    if frames_out:
        frames_out.extend([frames_out[-1]] * 8)
    frames_out[0].save(
        output_path,
        save_all=True,
        append_images=frames_out[1:],
        duration=int(round(1000.0 / fps)),
        loop=0,
        optimize=True,
    )
    return output_path


def run_evaluation(args: argparse.Namespace) -> None:
    ckpt_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ppo_ep1, vn_ep1 = _load_ppo(ckpt_dir / "ppo_ep1.zip", ckpt_dir / "vecnorm_ep1.pkl")
    ppo_final, vn_final = _load_ppo(ckpt_dir / "ppo_stage4.zip", ckpt_dir / "vecnorm_stage4.pkl")

    policies = [
        ("Random", "baseline", RandomPolicy(seed=1), None),
        ("Cold Drag", "baseline", ColdDragPolicy(), None),
        ("Doctrinal Pilot", "baseline", Doctrinal3DPilot(crank_sign=1.0), None),
        ("PPO Stage 4", "ppo", ppo_final, vn_final),
    ]

    metrics = evaluate_policy_suite(policies, args.n_1v1, args.n_salvo, args.n_duel)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_wez_and_benchmark(metrics, out_dir / "wez_and_benchmark.png")

    # Record signature showcase trajectories
    env_rec = BVREvasionEnv(stage=2, record_trajectory=True)
    nez_opts = {
        "stage": 2,
        "launch_range": 8200.0,
        "aspect_deg": 20.0,
        "blue_alt": 5800.0,
        "red_alt": 7200.0,
        "blue_airframe": "F-16C",
        "red_airframe": "F-15C",
        "red_missile": "AIM-120C",
        "terrain_seed": 17,
        "title": "Tight NEZ Evasion (8.2 km Look-Down)",
    }
    _, traj_ep1 = _run_episode(env_rec, "ppo", ppo_ep1, vn_ep1, seed=701, options=nez_opts)
    terrain_nez = env_rec.terrain
    _, traj_ppo_nez = _run_episode(env_rec, "ppo", ppo_final, vn_final, seed=701, options=nez_opts)
    plot_episode_telemetry(traj_ppo_nez, out_dir / "episode_telemetry.png")
    export_acmi(traj_ppo_nez, out_dir / "nez_notch_chaff.txt.acmi")

    # 4 asymmetric showcase episodes
    showcase_defs = [
        ("F-16C/120C vs Su-27/R-27ER", 4, {"stage": 4, "blue_airframe": "F-16C", "blue_missile": "AIM-120C", "red_airframe": "Su-27", "red_missile": "R-27ER", "launch_range": 17500.0, "terrain_seed": 21}),
        ("F-35A/120D vs F-15C/120C", 4, {"stage": 4, "blue_airframe": "F-35A", "blue_missile": "AIM-120D", "red_airframe": "F-15C", "red_missile": "AIM-120C", "launch_range": 19500.0, "terrain_seed": 33}),
        ("Staggered 2-Missile Salvo", 3, {"stage": 3, "salvo": True, "salvo_delay": 4.2, "launch_range": 9500.0, "aspect_deg": 15.0, "terrain_seed": 45}),
        ("Low-Alt Ridge Masking", 2, {"stage": 2, "launch_range": 8800.0, "blue_alt": 2600.0, "red_alt": 6800.0, "terrain_seed": 88}),
    ]
    showcase_items = []
    for idx, (label, st, opts) in enumerate(showcase_defs):
        e = BVREvasionEnv(stage=st, record_trajectory=True)
        _, tr = _run_episode(e, "ppo", ppo_final, vn_final, seed=810 + idx, options={**opts, "title": label})
        showcase_items.append((label, tr, e.terrain))
    export_acmi(showcase_items[0][1], out_dir / "asymmetric_duel_ppo.txt.acmi")

    # Render GIF animations via ModernGL
    renderer = CMOTacviewRenderer(width=960, height=540)
    try:
        render_side_by_side_gif(
            renderer,
            traj_ep1,
            traj_ppo_nez,
            terrain_nez,
            out_dir / "evolution_comparison.gif",
            title_left=f"UNTRAINED (EP 1) -> {traj_ep1['outcome'].upper()}",
            title_right=f"TRAINED PPO -> {traj_ppo_nez['outcome'].upper()}",
            cam_mode=2,
            fps=12,
            frame_stride=6,
            panel_size=(480, 300),
        )
        render_2x2_showcase_gif(renderer, showcase_items, out_dir / "asymmetric_duels.gif", fps=12, frame_stride=7)
        # Also save a crisp still of the CMO + Tacview PiP view for the README hero banner
        mid = min(len(showcase_items[0][1]["frames"]) - 1, len(showcase_items[0][1]["frames"]) // 2)
        hero = renderer.render_frame(showcase_items[0][1], mid, showcase_items[0][2], cam_mode=1)
        hero.save(out_dir / "cmo_tacview_hero.png")
    finally:
        renderer.release()

    print(f"\nSaved metrics, ACMI files, GIFs, and plots to {out_dir}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate BVR evasion RL policies and render showcase assets.")
    ap.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    ap.add_argument("--output-dir", type=str, default="results")
    ap.add_argument("--n-1v1", type=int, default=500)
    ap.add_argument("--n-salvo", type=int, default=200)
    ap.add_argument("--n-duel", type=int, default=200)
    return ap.parse_args()


def main() -> None:
    run_evaluation(parse_args())


if __name__ == "__main__":
    main()
