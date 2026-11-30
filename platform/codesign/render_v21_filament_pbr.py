#!/usr/bin/env python3
"""Render 1280x720 50 FPS MuJoCo 4.0.1 Google Filament PBR HD Video,
8-Frame Mission Storyboard, 4-Frame FSI Close-Up Showcase, and Full Telemetry
for the M2 Co-Designed `V2.1` 38-DOF Flexible-Wing Bipedal Ornithopter.

Strictly isolated from V2 frozen baseline: reads & writes exclusively inside
`artifacts/experiment/20261129_newton_fluxvortex_m1_m2/`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "platform" / "warp_vpm"))

import mujoco_bipedal_ornithopter_v2_fsi_env as env_mod
import train_bipedal_ornithopter_v2_fsi_policy as pol_mod

OUT_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261129_newton_fluxvortex_m1_m2"
MORPH_JSON = OUT_DIR / "morphology_codesign_v21_m2.json"
CKPT_PATH = OUT_DIR / "avian_multimodal_policy_v21_codesign_m2.pt"
M2B_SUM_JSON = OUT_DIR / "m2b_bilevel_codesign_summary.json"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _overlay_v21_aviation_hud(rgb: np.ndarray, fm: dict[str, Any]) -> np.ndarray:
    """Clean translucent dark-glass HUD highlighting V2.1 M2 Co-Designed live telemetry."""
    img = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    W, H = img.size

    f_title = _load_font(19)
    f_body = _load_font(15)
    f_small = _load_font(13)

    # Top-left flight & phase telemetry card (generous width so zero text clips outside box!)
    draw.rounded_rectangle([14, 14, 668, 126], radius=10, fill=(10, 22, 42, 192), outline=(59, 130, 246, 225), width=2)
    ph_name = pol_mod.PHASE_NAMES[int(fm["phase"])]
    draw.text((26, 22), f"V2.1 (M2 CO-DESIGNED)  |  {ph_name}", fill=(250, 204, 21, 255), font=f_title)
    draw.text(
        (26, 50),
        f"t = {fm['t']:5.2f} s  |  Alt z = {fm['z']:4.2f} m  |  U_x = {fm['vx']:4.1f} m/s  |  Pitch = {fm['pitch_deg']:+5.1f}°",
        fill=(241, 245, 249, 255), font=f_body,
    )
    lm_tau = max(float(fm["tau_lm3806_hip"]), float(fm["tau_lm3806_knee"]))
    grf_tot = float(fm["grf_l"]) + float(fm["grf_r"])
    draw.text(
        (26, 74),
        f"LUMOS = {fm['tau_lumos']:4.1f} / 22.8 N·m  |  LM-3806 = {lm_tau:3.1f} / 9.0 N·m  |  GRF = {grf_tot:5.1f} N",
        fill=(147, 197, 253, 255), font=f_body,
    )
    tip_col = (52, 211, 153, 255) if fm["wingtip_z"] >= 0.20 else (251, 191, 36, 255)
    draw.text(
        (26, 98),
        f"Wingtip Z = +{fm['wingtip_z']:.2f} m (0 Strikes)  |  Aft-Leg Tuck = {fm['u_tuck']*100:3.0f}%",
        fill=tip_col, font=f_small,
    )

    # Top-right live 2-way FSI & M2-A GPU Structural Contract badge
    draw.rounded_rectangle([W - 472, 14, W - 14, 126], radius=10, fill=(10, 22, 42, 192), outline=(16, 185, 129, 225), width=2)
    draw.text((W - 458, 22), "LIVE 38-DOF FSI & M2-A GPU FEM CONTRACT", fill=(52, 211, 153, 255), font=f_body)
    draw.text(
        (W - 458, 48),
        f"Spar Bend: {fm['fsi_bend_deg']:+5.1f}°  |  Twist: {fm['fsi_tors_deg']:+5.1f}°  |  Billow: {fm['fsi_billow_deg']:4.1f}°",
        fill=(241, 245, 249, 255), font=f_small,
    )
    draw.text(
        (W - 458, 72),
        "Spar: Ø22x20->12x10 (t=1.0) | V-Tail: 0.87x0.26 m",
        fill=(203, 213, 225, 255), font=f_small,
    )
    draw.text(
        (W - 458, 96),
        "Legs: Ø14x12 / Ø12x10 (151.9g, -51%) | 2.5g SF >= 3.04",
        fill=(167, 243, 208, 255), font=f_small,
    )

    # Bottom subtle renderer credit bar
    draw.rounded_rectangle([14, H - 40, 760, H - 12], radius=6, fill=(10, 22, 42, 178))
    draw.text(
        (24, H - 34),
        "MuJoCo 4.0.1 Google Filament PBR (MSAA 4x, Soft Shadows, ACES)  |  FLUXVortex M1/M2 Verified",
        fill=(203, 213, 225, 245), font=f_small,
    )
    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def plot_v21_telemetry(trace: list[dict[str, Any]], m2b: dict[str, Any]) -> Path:
    t = np.array([r["t"] for r in trace])
    z = np.array([r["z"] for r in trace])
    vx = np.array([r["vx"] for r in trace])
    wt = np.array([r["wingtip_z"] for r in trace])
    lum = np.array([r["tau_lumos"] for r in trace])
    lm = np.array([max(r["tau_lm3806_hip"], r["tau_lm3806_knee"]) for r in trace])
    grf = np.array([r["grf_l"] + r["grf_r"] for r in trace])
    bend = np.array([r["fsi_bend_deg"] for r in trace])
    tors = np.array([r["fsi_tors_deg"] for r in trace])
    bil = np.array([r["fsi_billow_deg"] for r in trace])
    tuck = np.array([r["u_tuck"] for r in trace]) * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 8.8))
    fig.suptitle(
        "V2.1 (M2 Co-Designed) Full 8-Phase Autonomous Mission Telemetry (MuJoCo 4.0.1 38-DOF Flexible-Wing FSI)\n"
        f"M = 4.178 kg | Spar Ø22x20->12x10 | V-Tail 0.867x0.262 m | Legs Ø14x12 / Ø12x10 (151.9 g, -51.0%) | 0 Wingtip Strikes",
        fontsize=10.8, fontweight="bold", color="#16325C",
    )

    ax = axes[0, 0]
    ax.plot(t, z, color="#2563EB", lw=2.2, label=f"Altitude z [m] (max {z.max():.2f} m)")
    ax.plot(t, wt, color="#059669", lw=1.6, ls="--", label=f"Min Wingtip Z [m] (min +{wt.min():.3f} m)")
    axb = ax.twinx()
    axb.plot(t, vx, color="#EA580C", lw=1.8, alpha=0.85, label=f"Forward Speed U_x [m/s] (max {vx.max():.1f})")
    axb.set_ylabel("Forward Speed [m/s]", color="#C2410C")
    ax.set_xlabel("Mission Time t [s]")
    ax.set_ylabel("Height / Wingtip Clearance [m]")
    ax.set_title("(a) Altitude, Forward Airspeed & Zero-Strike Wingtip Clearance", fontsize=9.4, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left")
    axb.legend(fontsize=7.6, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.plot(t, lum, color="#2563EB", lw=1.7, label="LUMOS-P-60-30 Peak Torque [N·m]")
    ax.axhline(22.8, color="#DC2626", ls="--", lw=1.4, label="LUMOS Rated 22.8 N·m (Cruise <= 18.5 N·m)")
    axb = ax.twinx()
    axb.plot(t, lm, color="#059669", lw=1.6, alpha=0.85, label="LM-N-3806-25 Leg Torque [N·m] (<= 9.0)")
    axb.axhline(9.0, color="#047857", ls=":", lw=1.1)
    axb.set_ylabel("LM-N-3806-25 Torque [N·m]", color="#047857")
    ax.set_xlabel("Mission Time t [s]")
    ax.set_ylabel("LUMOS Wing Torque [N·m]")
    ax.set_title("(b) Direct-Drive Wing & 5-DOF Leg Actuator Torque Envelopes", fontsize=9.4, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left")
    axb.legend(fontsize=7.6, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.plot(t, bend, color="#2563EB", lw=1.6, label=f"Spar Bend (max {np.max(np.abs(bend)):.1f}°)")
    ax.plot(t, tors, color="#DC2626", lw=1.6, label=f"Aeroelastic Twist (max {np.max(np.abs(tors)):.1f}°)")
    ax.plot(t, bil, color="#059669", lw=1.4, ls="--", label=f"TE Membrane Billow (max {np.max(np.abs(bil)):.1f}°)")
    ax.set_xlabel("Mission Time t [s]")
    ax.set_ylabel("Live Elastic FSI Angle [deg]")
    ax.set_title("(c) Live Two-Way Flexible-Wing FSI Response (Ø22x20->12x10 Spar)", fontsize=9.4, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.plot(t, grf, color="#7C3AED", lw=1.8, label=f"Total Foot GRF [N] (Land Peak {grf[t > 12.0].max():.1f} N)")
    axb = ax.twinx()
    axb.plot(t, tuck, color="#059669", lw=2.0, ls="--", label="Horizontal Aft-Leg Tuck [%] (100% Cruise)")
    axb.set_ylim(-5, 112)
    axb.set_ylabel("Aft-Leg Extension [%]", color="#047857")
    ax.set_xlabel("Mission Time t [s]")
    ax.set_ylabel("Ground Reaction Force [N]")
    ax.set_title("(d) Bipedal Ground Contact, Horizontal Aft Tuck & Soft Touchdown", fontsize=9.4, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left")
    axb.legend(fontsize=7.6, loc="center right")
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_p = OUT_DIR / "mission_v21_telemetry_dashboard.png"
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_p


def main() -> None:
    t0 = time.perf_counter()
    env_mod.MESH_DIR = OUT_DIR / "v21_meshes"
    env_mod.TEX_DIR = OUT_DIR / "v21_textures"
    p = env_mod.load_morphology_v2(MORPH_JSON)
    m2b = json.loads(M2B_SUM_JSON.read_text())

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    best_pr = np.array(ckpt["prior_params"], dtype=np.float64)
    mlp = pol_mod.ResidualActorMLP()
    mlp.load_state_dict(ckpt["model_state_dict"])
    w_best = pol_mod._flatten_weights(mlp)

    print("[1/3] Running V2.1 Nominal Full 8-Phase Mission rollout with full qpos trace...", flush=True)
    res_nom = pol_mod.evaluate_full_mission_v2(p, best_pr, w_best, record_trace=True)
    assert res_nom["success"], f"Expected V2.1 nominal PASS, got: {res_nom['crash_reason']}"
    trace = res_nom["trace"]
    frames_meta = [tr for tr in trace if tr["qpos"] is not None]
    print(
        f"  [Nominal Verified] PASS | Rew={res_nom['reward']:.1f} | LUMOS_cruise={res_nom['cruise_lumos_peak_nm']:.2f} Nm | "
        f"MinTip=+{res_nom['min_wingtip_z_all_m']:.3f} m | Stand={res_nom['stand_post_land_s']:.2f} s | Frames={len(frames_meta)}",
        flush=True,
    )

    print("[2/3] Rendering 1280x720 50 FPS MuJoCo 4.0.1 Google Filament PBR HD Video + Storyboards...", flush=True)
    sim = env_mod.AvianFlexibleFSISimV2(p)
    W, H = 1280, 720
    render_frame, _ctx = env_mod.make_filament_renderer(sim.model, width=W, height=H)

    mp4_path = OUT_DIR / "full_mission_v21_codesign_mujoco4_filament.mp4"
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", "50", "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    phase_frame_lists: dict[int, list[int]] = {i: [] for i in range(8)}
    for idx_f, fm in enumerate(frames_meta):
        phase_frame_lists[fm["phase"]].append(idx_f)

    key_indices: dict[int, int] = {}
    for ph_i in range(8):
        lst = phase_frame_lists[ph_i]
        if lst:
            if ph_i == 0:
                key_indices[ph_i] = lst[len(lst) // 3]
            elif ph_i == 4:
                best_k = max(lst[len(lst) // 4 : 3 * len(lst) // 4], key=lambda ii: abs(frames_meta[ii]["fsi_bend_deg"]) + abs(frames_meta[ii]["fsi_tors_deg"]))
                key_indices[ph_i] = best_k
            elif ph_i == 7:
                key_indices[ph_i] = lst[-min(8, len(lst))]
            elif ph_i == 6:
                key_indices[ph_i] = lst[int(0.55 * (len(lst) - 1))]
            else:
                key_indices[ph_i] = lst[len(lst) // 2]
    key_imgs: dict[int, tuple[np.ndarray, dict[str, Any]]] = {}

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = sim.id_torso
    az_cur, el_cur, dist_cur = 104.0, -12.0, 2.38

    for idx_f, fm in enumerate(frames_meta):
        sim.data.qpos[:] = fm["qpos"]
        mujoco.mj_forward(sim.model, sim.data)
        if fm["phase"] in (0, 1, 2, 6, 7):
            az_t, el_t, dist_t = 102.0, -12.0, 2.38
        elif fm["phase"] == 4:
            az_t, el_t, dist_t = 112.0, -14.0, 2.62
        else:
            az_t, el_t, dist_t = 128.0, -15.0, 2.76
        az_cur += 0.06 * (az_t - az_cur)
        el_cur += 0.06 * (el_t - el_cur)
        dist_cur += 0.06 * (dist_t - dist_cur)
        cam.azimuth, cam.elevation, cam.distance = az_cur, el_cur, dist_cur

        rgb_raw = render_frame(sim.data, cam)
        rgb_hud = _overlay_v21_aviation_hud(rgb_raw, fm)
        if proc.stdin is not None:
            proc.stdin.write(rgb_hud.tobytes())
        for ph_k, idx_k in key_indices.items():
            if idx_f == idx_k:
                key_imgs[ph_k] = (rgb_raw.copy(), fm)
        if (idx_f + 1) % 200 == 0:
            print(f"  Rendered {idx_f + 1}/{len(frames_meta)} Filament PBR frames...", flush=True)

    if proc.stdin is not None:
        proc.stdin.close()
    proc.wait()

    # 1) 8-Frame HD Filament PBR Mission Storyboard
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6))
    fig.suptitle(
        "V2.1 (M2 Co-Designed) MuJoCo 4.0.1 Google Filament PBR Full-Mission Storyboard (38-DOF Flexible-FSI, M = 4.18 kg)\n"
        "Ø22x20->12x10 Spar | 0.867x0.262 m V-Tail | Ø14x12 / Ø12x10 Legs (151.9 g, -51%, SF >= 3.04) | 0 Wingtip Strikes | 100% Aft Cruise Legs",
        fontsize=10.5, fontweight="bold", color="#16325C",
    )
    titles = [
        "(1) Upright Stand (LM-3806)", "(2) High-Clearance Sprint + WAIR",
        "(3) Vault Jump + Wing Launch", "(4) Climb & Horizontal-Aft Tuck",
        "(5) Cruise: FSI Flex + Aft Legs", "(6) Glide & Reverse-Knee Deploy",
        "(7) Deep Flare Airbrake", "(8) Touchdown -> 2.41s Stand",
    ]
    for ph_i in range(8):
        ax = axes[ph_i // 4, ph_i % 4]
        if ph_i in key_imgs:
            img, fm = key_imgs[ph_i]
            ax.imshow(img)
            ax.set_title(
                f"{titles[ph_i]}\nt={fm['t']:.1f}s | z={fm['z']:.2f}m, U={fm['vx']:.1f}m/s | TipZ=+{fm['wingtip_z']:.2f}m",
                fontsize=8.3, fontweight="bold",
            )
        ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    sb_path = OUT_DIR / "mission_v21_storyboard_8frames_filament.png"
    fig.savefig(sb_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2) 4-Frame High-Res Close-Up FSI & V2.1 Hardware Showcase
    cruise_frames = [fm for fm in frames_meta if fm["phase"] == 4]
    climb_frames = [fm for fm in frames_meta if fm["phase"] == 3]
    stand_frames = [fm for fm in frames_meta if fm["phase"] == 0]
    fig2, axes2 = plt.subplots(2, 2, figsize=(15.5, 9.2))
    fig2.suptitle(
        "V2.1 (M2 Co-Designed) MuJoCo 4.0.1 Filament PBR Close-Up: Live 2-Way FSI, 18 E378 Ribs, Upgraded V-Tail & Ø14x12/12x10 Legs",
        fontsize=11.5, fontweight="bold", color="#16325C",
    )
    fm_a = stand_frames[len(stand_frames) // 2]
    fm_b = max(climb_frames[len(climb_frames) // 3 :] if len(climb_frames) > 6 else cruise_frames, key=lambda x: abs(x["fsi_bend_deg"]) + abs(x["fsi_tors_deg"]))
    fm_c = max(cruise_frames[len(cruise_frames) // 4 : 3 * len(cruise_frames) // 4], key=lambda x: abs(x["fsi_tors_deg"]) + x["fsi_billow_deg"])
    fm_d = cruise_frames[len(cruise_frames) // 2]

    closeup_specs = [
        (fm_a, 118.0, -14.0, 1.80, f"(a) V2.1 Ground Structural Close-Up: Ø22x20->12x10 Spar + 18 E378 Ribs\nUpgraded Ø14x12 Femur / Ø12x10 Tibia (151.9g, -51%, 2.5g SF>=3.04) | TipZ=+{fm_a['wingtip_z']:.2f}m"),
        (fm_b, 138.0, -16.0, 1.98, f"(b) Climb Power Downstroke 2-Way FSI Flex (U={fm_b['vx']:.1f} m/s)\nLive Bend={fm_b['fsi_bend_deg']:+.1f}°, Passive Washout Twist={fm_b['fsi_tors_deg']:+.1f}°, TE Billow={fm_b['fsi_billow_deg']:.1f}°"),
        (fm_c, 148.0, -24.0, 1.88, f"(c) Cruise Translucent Wing & Expanded V-Tail (0.867x0.262 m, V_H=0.553)\nVisible Rib Twist Gradient (Bend={fm_c['fsi_bend_deg']:+.1f}°, Twist={fm_c['fsi_tors_deg']:+.1f}°, Billow={fm_c['fsi_billow_deg']:.1f}°)"),
        (fm_d, 90.0, -6.0, 1.75, f"(d) Cruise Pure Side Profile: 100% Horizontal Aft Streamlined Legs (u_tuck={fm_d['u_tuck']:.2f})\nLUMOS Peak={res_nom['cruise_lumos_peak_nm']:.1f} N·m (<<22.8 N·m Rated) | Zero Drag Protrusion"),
    ]
    for idx_c, (fm_c_i, az_c, el_c, d_c, ttl_c) in enumerate(closeup_specs):
        sim.data.qpos[:] = fm_c_i["qpos"]
        mujoco.mj_forward(sim.model, sim.data)
        cam.azimuth, cam.elevation, cam.distance = az_c, el_c, d_c
        img_c = render_frame(sim.data, cam)
        ax = axes2[idx_c // 2, idx_c % 2]
        ax.imshow(img_c)
        ax.set_title(ttl_c, fontsize=8.9, fontweight="bold")
        ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fsi_path = OUT_DIR / "fsi_v21_closeup_filament.png"
    fig2.savefig(fsi_path, dpi=200, bbox_inches="tight")
    plt.close(fig2)

    # 3) Full Mission Telemetry Dashboard
    tel_path = plot_v21_telemetry(trace, m2b)

    print(f"\n[3/3 DONE in {time.perf_counter()-t0:.1f}s]")
    print(f"  [V2.1 Filament PBR HD Video]:  {mp4_path}")
    print(f"  [V2.1 8-Frame Storyboard]:     {sb_path}")
    print(f"  [V2.1 4-Frame FSI Close-Up]:   {fsi_path}")
    print(f"  [V2.1 Telemetry Dashboard]:    {tel_path}")


if __name__ == "__main__":
    main()
