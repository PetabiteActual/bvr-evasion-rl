# 3D BVR Air Combat & Pulse-Doppler Missile Evasion RL

A 3D Beyond-Visual-Range (BVR) air combat and Pulse-Doppler missile evasion environment trained with a 4-stage PPO curriculum and frozen self-play opponent pool, paired with a dual-view **Tactical Display + 3D Replay** ModernGL renderer, a live interactive 60 FPS viewer, and native **Tacview 2.2 (`.txt.acmi`)** export.

![BVR Tactical Display Hero View](results/cmo_tacview_hero.png)

## Visual Showcase

### Untrained Policy (Episode 1) vs. Trained PPO Agent (Tight 8.2 km Look-Down NEZ)

![Evolution Comparison: Episode 1 vs Trained PPO](results/evolution_comparison.gif)

### Asymmetric 1v1 Duels, Staggered 2-Missile Salvos & Low-Altitude Ridge Masking

![2x2 Asymmetric BVR Showcase](results/asymmetric_duels.gif)

---

## Key Features & Physics Architecture

All simulations run at **20 Hz physics substeps** (`dt = 0.05 s`, 4 substeps per `0.20 s` RL decision step) inside a 60 km × 60 km ENU arena with a shared procedural 3D mountain-ridge heightmap (`257×257` cached bilinear LUT) used identically by radar/seeker LOS occlusion and the 3D renderer.

- **Point-Mass 3D Flight Kinematics**: Exponential atmosphere density ratio, corner-speed aerodynamic G limits, `0.25 s` pitch-G actuator lag, induced-drag G-bleed, and continuous segment Closest-Point-of-Approach (CPA) proximity fusing (`22 m` lethal radius).
- **4 Randomized Airframe Archetypes**:

| Airframe | Max G | Max Speed (m/s SL) | Corner (m/s) | Nose RCS ($\text{m}^2$) | Radar Range (m, vs 2 $\text{m}^2$) | Gimbal ($\pm^\circ$) | RWR Elev ($\pm^\circ$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `F-16C` | 9.0 | 415 | 240 | 1.20 | 42,000 | 60 | 40 |
| `F-15C` | 8.5 | 480 | 260 | 5.00 | 55,000 | 65 | 40 |
| `Su-27` | 8.5 | 475 | 250 | 5.50 | 50,000 | 65 | 30 |
| `F-35A` | 8.0 | 400 | 235 | 0.05 | 58,000 | 70 | 55 |

- **4 BVR Missile Archetypes (Fox-1 & Fox-3, Realistic Airframe Loadouts)**:

  - `F-16C` → `AIM-120C`
  - `F-15C` / `F-35A` → `AIM-120C`, `AIM-120D`
  - `Su-27` → `R-27ER`, `R-77-1`

| Missile | Guidance | Datalink | Burn (s) | Max Speed (m/s) | Max G | Pitbull (m, vs 2 $\text{m}^2$) | Gimbal ($\pm^\circ$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AIM-120C` | Fox-3 (ARH) | Yes | 5.5 | 1,100 | 35 | 9,500 | 60 |
| `AIM-120D` | Fox-3 (ARH) | Yes | 8.5 | 1,280 | 32 | 11,500 | 60 |
| `R-77-1` | Fox-3 (ARH) | Yes | 4.2 | 990 | 40 | 8,500 | 65 |
| `R-27ER` | Fox-1 (SARH) | Yes | 6.8 | 1,160 | 30 | Terminal STT | 55 |

- **Radar & Electronic Warfare Model**:
  - **4th-root radar range equation** ($R \propto \sigma^{1/4}$) with aspect-dependent RCS peaking broadside.
  - **Deterministic Triple-Gate Pulse-Doppler Seeker** (`Range × Velocity × Angle` plus RCS capture) for chaff rejection and seduction (drifting 3D chaff blooms to `14 m^2` peak RCS).
  - **Look-Down vs. Look-Up Clutter**: `45 m/s` Doppler notch gate engages strictly in look-down geometry (`0 m/s` in clear look-up sky).
  - **Recoverable & Post-Pitbull Datalink**: Mid-course and Fox-3 post-Pitbull datalink can be lost (gimbal/terrain LOS) and restored; Fox-1 `R-27ER` uses mid-course datalink and requires continuous shooter STT illumination in terminal guidance.
  - **3D Body-Frame RWR Blind Cones**: Canopy/belly blind cones outside `±30° / ±40° / ±55°` from each airframe's wing plane freeze RWR threat updates into stale-track memory, forcing periodic RWR peeks.
  - **Dynamic Launch Zone (`compute_dlz`)**: Scales `R_min`, `R_ne`, and `R_max` by altitude, shooter inherited energy, closure, and target RCS.
  - **Anti-Nerf Validation**: Automated pytest suite verifies missile lethality (`>= 9/10` kills against straight-and-level targets), induced-drag G-bleed, look-down vs. look-up notching, triple-gate chaff physics, RWR blind cones, terrain LOS + recoverable DL, and ACMI export.

---

## Training Curriculum (4-Stage PPO + Self-Play)

Training runs across **8 parallel `SubprocVecEnv` workers** (`~1,180–2,100 FPS` on CPU after scalar 3D vector math and cached heightmap LUT optimizations) for **1.36M total timesteps** (`MlpPolicy`, `[256, 256]`, `n_steps=1024`, `batch_size=256`):

1. **Stage 1 (`180k`, `lr=3.0e-4`)**: Defensive BVR kinematics (`8.0–18.5 km`, `±120°` aspect).
2. **Stage 2 (`300k`, `lr=2.2e-4`)**: Tight NEZ (`70%` `5.5–10.5 km`, `30%` `10.5–18.5 km`, `±120°` aspect).
3. **Stage 3 (`280k`, `lr=1.6e-4`)**: Staggered 2-missile salvos (`6.0–14.0 km`, `±120°` aspect).
4. **Stage 4 (`600k`, `lr=1.5e-4`)**: Full 1v1 asymmetric duels (`12–26 km`, randomized airframes & missiles, `80/20` duel/defensive replay mix). First `200k` steps train purely against `Doctrinal3DPilot`; the remaining `400k` split `50/50` between `Doctrinal3DPilot` and a rolling frozen self-play snapshot pool.

Key training lessons baked into the environment:
- **`norm_obs=False` with `norm_reward=True`**: Features such as ammo count, platform stats, and own-missile status are constant throughout Stages 1–3. Disabling `VecNormalize` observation scaling prevented near-zero-variance division from saturating Stage 4 inputs to `±5.0` while keeping hand-bounded physics observations clean.
- **High-resolution AGL cue & pull-up gradient**: `tanh(agl / 2000)` paired with a dive-weighted ground-proximity penalty below `1500 m` AGL reduced Stage 4 duel terrain crashes from `51/200` (`25.5%`) to `4/200` (`2.0%`).
- **Strict `SEEKER_STT` chaff gating**: Penalizing premature mid-course chaff (`-1.80` outside STT vs. `-0.25` in active STT within `11.5 km`) taught the policy to hold chaff until terminal seeker lock and notch entry.

---

## Held-Out Benchmark Results

Evaluated on identical held-out seeds across **500 defensive 1-v-1**, **200 staggered 2-missile salvo**, and **200 asymmetric 1-v-1 duel** scenarios (`results/metrics.json`):

| Policy | 1-v-1 Surv (%) | NEZ `<10 km` (%) | 2-Msl Salvo (%) | Duel Surv (%) | Duel Win (%) | Duel Kill (%) | Avg Chaff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random` | 30.6 | 27.6 | 12.0 | 23.0 | 5.5 | 11.5 | 5.74 |
| `Cold Drag` | 70.0 | 13.5 | 23.5 | 92.0 | 0.0 | 0.0 | 0.00 |
| `Doctrinal Pilot` | 58.8 | 26.3 | 31.0 | 63.0 | 30.0 | 35.5 | 1.95 |
| **`PPO Stage 4`** | **94.4** | **88.5** | **82.5** | **83.5** | **23.5** | **26.0** | **3.98** |

### Defensive Defeat Mechanisms (1-v-1 Survival Breakdown)

| Policy | Chaff | Notch | Kinematic | Gimbal | Msl Ground |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Cold Drag` | 0 | 0 | 341 | 9 | 0 |
| `Doctrinal Pilot` | 195 | 30 | 10 | 58 | 1 |
| `PPO Stage 4` | 338 | 103 | 0 | 31 | 0 |

### Asymmetric Duel Outcome Breakdown (200 Episodes)

| Policy | Win | Winchester Draw | Timeout Draw | Killed | Crash | Trade |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random` | 11 | 23 | 12 | 106 | 37 | 11 |
| `Cold Drag` | 0 | 0 | 184 | 13 | 3 | 0 |
| `Doctrinal Pilot` | 60 | 52 | 14 | 63 | 0 | 11 |
| `PPO Stage 4` | 47 | 89 | 31 | 24 | 4 | 5 |

**Key takeaway**: With realistic airframe-missile loadouts (`COMPATIBLE_MISSILES`) and gravity-compensated smooth steering on the doctrinal baseline, `PPO Stage 4` achieves **`94.4%`** 1-v-1 defensive survival (**`88.5%`** inside the tight `<10 km` NEZ, **`82.5%`** against staggered 2-missile salvos) and **`83.5%`** survival in full asymmetric duels (**`23.5%`** clean wins, **`26.0%`** kill rate, `89/200` Winchester draws, and only `4/200` terrain crashes).

![WEZ and 4-Policy Benchmark](results/wez_and_benchmark.png)

![Episode Telemetry: Tight NEZ Look-Down Evasion](results/episode_telemetry.png)

In the telemetry trace above (`8.2 km` look-down NEZ), PPO initiates an immediate `9G` turn toward the beam, **withholds chaff until `t = 3.4 s`** when the threat enters terminal STT, releases timed bursts into the `<45 m/s` Doppler notch gate (`t = 6.2–7.2 s`), and briefly rolls out of its RWR blind cone to restore situational awareness.

---

## Quickstart

### Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

### Run Unit & Physics Verification Tests

```powershell
pytest -v
```

### Train the 4-Stage PPO Curriculum

```powershell
python -m bvr_evasion.train --n-envs 8 --n-steps 1024 --batch-size 256
```

### Evaluate & Regenerate Plots, GIFs, and ACMI Files

```powershell
python -m bvr_evasion.evaluate --n-1v1 500 --n-salvo 200 --n-duel 200
```

### Live Interactive Tactical 3D Viewer

```powershell
python -m bvr_evasion.viewer --model checkpoints/ppo_stage4.zip --vecnorm checkpoints/vecnorm_stage4.pkl --stage 4
```

**Controls**:
- `1`–`4`: Switch camera mode (Tactical Map + 3D PiP, 3D Orbit, Fighter Chase, Missile Cam)
- `Left Drag` / `Scroll`: Orbit and zoom 3D camera
- `Space`: Play / Pause
- `Left` / `Right`: Scrub timeline
- `R`: Randomize new matchup
- `Tab`: Toggle manual flight mode
- `Esc`: Quit

### Tacview 2.2 Native Replay

Open either exported telemetry file directly in **Tacview**:
- `results/nez_notch_chaff.txt.acmi` — Tight NEZ look-down evasion with notch and chaff seduction
- `results/asymmetric_duel_ppo.txt.acmi` — Asymmetric 1v1 duel (`F-16C / AIM-120C` vs. `Su-27 / R-27ER`)

---

## Repository Layout

```text
bvr-evasion-rl/
├── pyproject.toml
├── src/bvr_evasion/
│   ├── profiles.py     # 4 airframes, 4 missiles, analytic DLZ estimator
│   ├── physics.py      # 20 Hz 3D kinematics, cached terrain LUT, triple-gate seeker, RWR blind cones
│   ├── env.py          # 52-dim Gymnasium env, 4-stage curriculum, reward shaping, trajectory recorder
│   ├── baselines.py    # Random, ColdDragPolicy, Doctrinal3DPilot
│   ├── train.py        # SubprocVecEnv 4-stage PPO trainer + SelfPlayPoolCallback
│   ├── evaluate.py     # Held-out benchmark suite, WEZ/telemetry plots, GIFs, ACMI export
│   ├── renderer.py     # ModernGL + Pillow tactical map & 3D dual-view renderer
│   ├── viewer.py       # Interactive Pygame + ModernGL 60 FPS viewer
│   └── acmi.py         # Native Tacview 2.2 .txt.acmi exporter
├── tests/
│   └── test_bvr_physics.py
└── results/            # metrics.json, PNG plots, GIF showcases, .txt.acmi replays
```
