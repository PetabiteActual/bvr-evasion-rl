"""Native Tacview 2.2 plain-text ACMI (.txt.acmi) telemetry exporter."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

# Reference coordinate near the Caucasus mountains (standard Tacview theater)
REF_LON = 40.0
REF_LAT = 42.0
METERS_PER_DEG_LAT = 111320.0
METERS_PER_DEG_LON = METERS_PER_DEG_LAT * math.cos(math.radians(REF_LAT))


def _enu_to_geo(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert local ENU meters (x East, y North, z ASL) to (lon, lat, alt_m)."""
    lon = REF_LON + float(x) / METERS_PER_DEG_LON
    lat = REF_LAT + float(y) / METERS_PER_DEG_LAT
    return lon, lat, float(z)


def _heading_to_tacview_yaw(heading_rad: float) -> float:
    """Convert ENU math heading (0=East, +CCW) to Tacview yaw (0=North, +CW)."""
    deg = 90.0 - math.degrees(heading_rad)
    return deg % 360.0


def export_acmi(
    trajectory: dict[str, Any],
    output_path: str | Path,
    reference_time: str = "2026-12-22T00:00:00Z",
) -> Path:
    """Export a recorded episode trajectory to a valid Tacview 2.2 `.txt.acmi` file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    frames: list[dict[str, Any]] = trajectory["frames"]
    events: list[tuple[float, str]] = trajectory.get("events", [])
    ev_idx = 0

    lines: list[str] = [
        "FileType=text/acmi/tacview",
        "FileVersion=2.2",
        f"0,ReferenceTime={reference_time}",
        f"0,ReferenceLongitude={REF_LON:.6f}",
        f"0,ReferenceLatitude={REF_LAT:.6f}",
        f"0,Title={trajectory.get('title', 'BVR Evasion RL Engagement')}",
        "0,DataSource=bvr-evasion-rl",
    ]

    alive_ids: set[str] = set()
    announced_ids: set[str] = set()

    for frame in frames:
        t = float(frame["t"])
        lines.append(f"#{t:.2f}")

        # Emit combat log events occurring up to this frame time
        while ev_idx < len(events) and events[ev_idx][0] <= t + 1e-6:
            _, msg = events[ev_idx]
            safe_msg = msg.replace(",", ";").replace("\n", " ")
            lines.append(f"0,Event=Message|{safe_msg}")
            ev_idx += 1

        frame_ids: set[str] = set()

        # Fighters (Blue = 101, Red = 102)
        for key, oid, color, callsign in (
            ("blue", "101", "Blue", trajectory.get("blue_callsign", "VIPER-1")),
            ("red", "102", "Red", trajectory.get("red_callsign", "BANDIT-1")),
        ):
            jet = frame.get(key)
            if jet is None:
                continue
            frame_ids.add(oid)
            lon, lat, alt = _enu_to_geo(*jet["pos"])
            roll = math.degrees(jet["bank"])
            pitch = math.degrees(jet["pitch"])
            yaw = _heading_to_tacview_yaw(jet["heading"])
            if oid not in announced_ids:
                name = jet.get("profile", "F-16C")
                lines.append(
                    f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f}|{roll:.1f}|{pitch:.1f}|{yaw:.1f},"
                    f"Type=Air+FixedWing,Color={color},Name={name},CallSign={callsign}"
                )
                announced_ids.add(oid)
            else:
                lines.append(f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f}|{roll:.1f}|{pitch:.1f}|{yaw:.1f}")

        # Missiles (IDs 200 + uid)
        for msl in frame.get("missiles", []):
            if not msl.get("active", True):
                continue
            oid = str(200 + int(msl["uid"]))
            frame_ids.add(oid)
            lon, lat, alt = _enu_to_geo(*msl["pos"])
            vx, vy, vz = msl["vel"]
            yaw = _heading_to_tacview_yaw(math.atan2(vy, vx))
            horiz = max(1e-3, math.hypot(vx, vy))
            pitch = math.degrees(math.atan2(vz, horiz))
            color = "Blue" if msl.get("side") == "blue" else "Red"
            if oid not in announced_ids:
                mname = msl.get("profile", "AIM-120C")
                lines.append(
                    f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f}|0.0|{pitch:.1f}|{yaw:.1f},"
                    f"Type=Weapon+Missile,Color={color},Name={mname}"
                )
                announced_ids.add(oid)
            else:
                lines.append(f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f}|0.0|{pitch:.1f}|{yaw:.1f}")

        # Chaff clouds (IDs 1000 + uid)
        for ch in frame.get("chaff", []):
            oid = str(1000 + int(ch["uid"]))
            frame_ids.add(oid)
            lon, lat, alt = _enu_to_geo(*ch["pos"])
            if oid not in announced_ids:
                lines.append(
                    f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f},"
                    f"Type=Misc+Decoy+Chaff,Color=Yellow,Name=Chaff"
                )
                announced_ids.add(oid)
            else:
                lines.append(f"{oid},T={lon:.6f}|{lat:.6f}|{alt:.1f}")

        # Remove objects that disappeared since the previous frame
        for dead_id in sorted(alive_ids - frame_ids):
            lines.append(f"-{dead_id}")
        alive_ids = frame_ids

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
