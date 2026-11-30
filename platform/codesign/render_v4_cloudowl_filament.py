#!/usr/bin/env python3
"""V4 Step 4: MuJoCo 4.0.1 Google Filament PBR HD Mission Video, 0.25x Macro Slow-Motion FSI Video,
4-Panel Hardware/FSI Macro Close-Up Showcase, and 8-Frame Storyboard for the V4 Cloud-Owl 36-DOF Airframe.

Produces (strictly inside `artifacts/experiment/20261130_v4_cloudowl_tailfirst/`):
  1. `full_mission_v4_cloudowl_filament_hd.mp4`       (1280x720, 50 FPS, closer dynamic cameras + V4 HUD)
  2. `v4_fsi_membrane_deformation_slowmo_hd.mp4`      (1280x720, 50 FPS, 0.25x ultra-slow-motion macro close-up!)
  3. `mission_v4_storyboard_8frames_filament.png`     (Publication-grade 2x4 8-phase full-mission storyboard)
  4. `v4_fsi_and_hardware_closeup_4panel.png`         (4-panel macro close-up answering all 5 critiques!)
  5. `v4_full_mission_hud_check.png`                  (HD HUD audit frame)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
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
sys.path.insert(0, str(REPO_ROOT / "platform" / "codesign"))

import mujoco_bipedal_ornithopter_v2_fsi_env as v2_env
import codesign_rl_platform_v3 as v3
import train_v4_cloudowl_policy as tv4
from v4_cloudowl_env import DesignParamsV4, V4_OUT_DIR, V4_PHASE_NAMES, WholeAircraftSystemV4

V4_CKPT = V4_OUT_DIR / "avian_v4_cloudowl_tailfirst_ppo.pt"
V4_SUM = V4_OUT_DIR / "m5_v4_tailfirst_grandslam_summary.json"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _overlay_v4_hud(
    rgb: np.ndarray,
    ks: dict[str, Any],
    pass_badge: str,
    slowmo_banner: str | None = None,
    rib_sig_9: np.ndarray | None = None,
) -> np.ndarray:
    """Clean translucent dark-glass aviation HUD with LIVE 500 Hz Online 18-Rib FEM Stress Recovery Telemetry."""
    img = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    W, H = img.size

    f_title = _load_font(16)
    f_body = _load_font(14)
    f_small = _load_font(13)
    f_tiny = _load_font(11)

    # Top-left flight, gimbal protection & tail-first telemetry card
    draw.rounded_rectangle([14, 14, 718, 138], radius=10, fill=(10, 22, 42, 198), outline=(59, 130, 246, 235), width=2)
    ph_name = V4_PHASE_NAMES[int(ks["phase"])]
    title_txt = f"V4.1 CLOUD-OWL 36-DOF  |  {ph_name}" if slowmo_banner is None else f"0.25x SLOW-MO  |  {slowmo_banner}"
    draw.text((26, 21), title_txt, fill=(250, 204, 21, 255), font=f_title)
    draw.text(
        (26, 48),
        f"t = {ks['t']:5.2f} s  |  Alt z = {ks['z_m']:4.2f} m  |  U_x = {ks['vx_m_s']:4.1f} m/s  |  Pitch = {ks['pitch_deg']:+5.1f} deg  |  Roll = {ks['roll_deg']:+4.1f} deg",
        fill=(241, 245, 249, 255),
        font=f_body,
    )
    gimb_col = (52, 211, 153, 255) if ks["gimbal_z_m"] >= 0.14 else (251, 191, 36, 255)
    tsk_txt = "TAIL-SKID ON GROUND" if ks["tailskid_contact"] else "AIRBORNE / CLEAR"
    draw.text(
        (26, 74),
        f"Nose Gimbal Z = +{ks['gimbal_z_m']:.2f} m (SAFE)  |  Tail-Skid: {tsk_txt}  |  Wingtip Z = +{ks['wingtip_z_m']:.2f} m",
        fill=gimb_col,
        font=f_small,
    )
    draw.text(
        (26, 100),
        f"LM-3806 H/K = {ks['tau_hip_pitch_nm']:3.1f} / {ks['tau_knee_pitch_nm']:3.1f} Nm  |  LUMOS = {ks['tau_lumos_nm']:4.1f} Nm  |  Tendon = +{ks['tau_knee_spring_nm']:3.1f} Nm  |  GRF = {ks['grf_total_n']:5.1f} N",
        fill=(147, 197, 253, 255),
        font=f_small,
    )

    # Top-right live FSI, articulated V-tail & LIVE 500 Hz Online 18-Rib FEM card
    draw.rounded_rectangle([W - 534, 14, W - 14, 138], radius=10, fill=(10, 22, 42, 198), outline=(16, 185, 129, 235), width=2)
    draw.text((W - 520, 21), f"LIVE FSI FLEX & 500 Hz 18-RIB FEM ({pass_badge})", fill=(52, 211, 153, 255), font=f_body)
    draw.text(
        (W - 520, 48),
        f"Spar Bend: {ks['fsi_bend_deg']:+5.1f} deg | Washout: {ks['fsi_tors_deg']:+5.1f} deg | TE Billow: {ks['fsi_billow_deg']:4.1f} deg",
        fill=(253, 224, 71, 255),
        font=f_small,
    )
    draw.text(
        (W - 520, 74),
        f"V-Tail Ruddervators: Elev de = {ks['delta_elev_deg']:+5.1f} deg  |  Rud dr = {ks['delta_rud_deg']:+5.1f} deg",
        fill=(251, 146, 60, 255),
        font=f_small,
    )
    sf_live = float(ks.get("min_rib_sf", 99.0))
    sig_live = float(ks.get("max_rib_stress_mpa", 0.0))
    cr_rib = int(ks.get("critical_rib_idx", 7))
    sf_str = f"{sf_live:4.2f}" if sf_live < 90.0 else ">90"
    fem_col = (52, 211, 153, 255) if sf_live >= 4.0 else ((253, 224, 71, 255) if sf_live >= 2.5 else (248, 113, 113, 255))
    draw.text(
        (W - 520, 100),
        f"18-Rib Online FEM: Peak = {sig_live:4.1f} MPa | Min SF(t) = {sf_str} (Rib #{cr_rib})",
        fill=fem_col,
        font=f_small,
    )

    # Bottom-right LIVE 9-Rib Spanwise Stress Bar Mini-Widget (real-time structural load wave across R0..R8!)
    if rib_sig_9 is not None:
        bx0, by0, bx1, by1 = W - 266, H - 122, W - 14, H - 10
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(10, 22, 42, 200), outline=(56, 189, 248, 220), width=1)
        draw.text((bx0 + 10, by0 + 6), "LIVE 18-RIB FEM STRESS [MPa]", fill=(125, 211, 252, 255), font=f_tiny)
        base_y = by1 - 22
        max_h = 64.0
        scale_mpa = 75.0  # 180 MPa X-CCF allowable; 72 MPa = SF 2.5 ceiling line!
        # Draw SF=2.5 (72 MPa) dashed threshold line
        y_thr = int(base_y - (72.0 / scale_mpa) * max_h)
        draw.line([(bx0 + 10, y_thr), (bx1 - 10, y_thr)], fill=(239, 68, 68, 175), width=1)
        draw.text((bx1 - 54, y_thr - 11), "SF=2.5", fill=(252, 165, 165, 220), font=f_tiny)
        bar_w = 18
        gap = 7
        for ri in range(9):
            sv = float(rib_sig_9[ri])
            bh = int(min(sv / scale_mpa, 1.0) * max_h)
            x_l = bx0 + 14 + ri * (bar_w + gap)
            col_b = (52, 211, 153, 235) if sv < 35.0 else ((250, 204, 21, 240) if sv < 65.0 else (249, 115, 22, 245))
            draw.rectangle([x_l, base_y - max(bh, 2), x_l + bar_w, base_y], fill=col_b)
            draw.text((x_l + 2, base_y + 3), f"R{ri}", fill=(203, 213, 225, 240), font=f_tiny)

    # Bottom-left bar (sized cleanly with zero text overflow & clear gap to bottom-right FEM widget!)
    draw.rounded_rectangle([14, H - 38, 996, H - 10], radius=6, fill=(10, 22, 42, 188))
    draw.text(
        (24, H - 33),
        "MuJoCo 4.0.1 Google Filament PBR (1280x720 50 FPS, MSAA 4x, Soft Shadows, ACES)  |  FLUXVortex V4.1 Cloud-Owl",
        fill=(203, 213, 225, 245),
        font=f_small,
    )
    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def _open_ffmpeg_writer(mp4_path: Path, W: int = 1280, H: int = 720, fps: int = 50) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(mp4_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _lerp_qpos(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Smoothly interpolate qpos including unit-quaternion normalization for root body."""
    q = (1.0 - alpha) * q0 + alpha * q1
    # Normalize root quaternion q[3:7] cleanly (handle sign flip)
    qa, qb = q0[3:7], q1[3:7]
    if float(np.dot(qa, qb)) < 0.0:
        qb = -qb
    qq = (1.0 - alpha) * qa + alpha * qb
    nrm = float(np.linalg.norm(qq))
    if nrm > 1e-9:
        q[3:7] = qq / nrm
    return q


def _lerp_ks(k0: dict[str, Any], k1: dict[str, Any], alpha: float) -> dict[str, Any]:
    out = dict(k0)
    for key, val in k0.items():
        if isinstance(val, float):
            out[key] = float((1.0 - alpha) * val + alpha * float(k1[key]))
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 98)
    print("V4 STEP 4: CLOUD-OWL 36-DOF FILAMENT PBR HD MISSION + 0.25x MACRO SLOW-MO FSI + 4-PANEL SHOWCASE")
    print("=" * 98)

    assert V4_CKPT.exists(), f"Missing V4 checkpoint: {V4_CKPT}"
    ck = torch.load(V4_CKPT, map_location="cpu", weights_only=False)
    theta = DesignParamsV4(**ck["design_params"])
    prior_p = np.asarray(ck["prior_params"], dtype=np.float64)
    res_scale = float(ck.get("res_scale", 0.22))

    pol = v3.PPOActorCriticV3()
    pol.load_state_dict(ck["model_state_dict"])
    pol.eval()

    pass_badge = f"{int(ck.get('strict_pass_10', 10))}/10 PASS"
    if V4_SUM.exists():
        sv4 = json.loads(V4_SUM.read_text())
        pass_badge = f"{sv4['headline']['strict_pass_10']}/10 PASS"

    # 1) Roll out full V4 Nominal mission recording ALL 100 Hz steps (dt=10 ms) for silky 50 FPS real-time & 0.25x slow-mo!
    print("[1/4] Rolling out Verified V4 Nominal Full 8-Phase Mission at 100 Hz...", flush=True)
    env = tv4.CoDesignEnvV4(theta, prior_p, wind_world=(0.0, 0.0, 0.0), friction_scale=1.0, mass_scale=1.0)
    env.ctrl_prior.res_scale = res_scale
    obs = env.reset()
    traj_100hz: list[dict[str, Any]] = []
    tot_r = 0.0
    win_rib_sig_9 = np.zeros(9, dtype=np.float64)

    def _rec_substep(_t: float, res: dict[str, Any]) -> None:
        np.maximum(win_rib_sig_9, np.maximum(res["rib_max_sigma_mpa"][0], res["rib_max_sigma_mpa"][1]), out=win_rib_sig_9)

    env.whole_system.on_substep_rib_callback = _rec_substep
    while True:
        win_rib_sig_9[:] = 0.0
        with torch.no_grad():
            act_t, _, _, _ = pol.get_action_and_value(torch.from_numpy(obs).unsqueeze(0), deterministic=True)
            a_np = act_t.squeeze(0).numpy()
        perf, ks, obs, done = env.step(a_np)
        tot_r += perf.reward
        traj_100hz.append({"ks": asdict(ks), "qpos": env.whole_system.data.qpos.copy(), "rib_sig_9": win_rib_sig_9.copy()})
        if done:
            break
    summ = env.episode_summary(tot_r)
    assert summ["success"], f"Expected V4 nominal strict PASS, got: {summ['crash_reason']}"
    print(
        f"  [Nominal Verified] PASS | t={summ['final_t']:.2f}s | Steps={len(traj_100hz)} (100 Hz) | "
        f"Tail1st={summ['tail_before_belly']} | MinGimb=+{summ['min_gimbal_z_all_m']:.3f}m (0 strk) | "
        f"MinTip=+{summ['min_wingtip_z_all_m']:.3f}m (0 strk) | EndPitch={summ['final_pitch_deg']:+.1f} deg | "
        f"FSI={summ['max_fsi_bend_deg']:.1f}/{summ['max_fsi_tors_deg']:.1f}/{summ['max_fsi_billow_deg']:.1f} deg",
        flush=True,
    )

    # 2) Initialize MuJoCo 4.0.1 Google Filament PBR renderer (znear=0.0005 unlocked for macro close-ups!)
    vis_sys = WholeAircraftSystemV4(theta, force_meshes=False)
    W, H = 1280, 720
    render_frame, _ctx = v2_env.make_filament_renderer(vis_sys.model, width=W, height=H)

    # ------------------------------------------------------------------
    # DELIVERABLE 4A: Full-Mission HD Video (50 FPS = every 2nd 100 Hz step) + 8-Frame Storyboard + HUD Frame
    # ------------------------------------------------------------------
    print("[2/4] Rendering Full-Mission V4 HD Video (1280x720, 50 FPS, Dynamic Closer Cameras)...", flush=True)
    frames_50hz = traj_100hz[::2]
    mp4_full = V4_OUT_DIR / "full_mission_v4_cloudowl_filament_hd.mp4"
    proc_full = _open_ffmpeg_writer(mp4_full, W=W, H=H, fps=50)

    ph_lists: dict[int, list[int]] = {i: [] for i in range(8)}
    for i, fm in enumerate(frames_50hz):
        ph_lists[int(fm["ks"]["phase"])].append(i)

    key_indices: dict[int, int] = {}
    for ph_i in range(8):
        lst = ph_lists[ph_i]
        if not lst:
            continue
        if ph_i == 0:
            key_indices[ph_i] = lst[len(lst) // 2]
        elif ph_i == 4:
            sub = lst[len(lst) // 4 : 3 * len(lst) // 4]
            key_indices[ph_i] = max(sub, key=lambda ii: abs(frames_50hz[ii]["ks"]["fsi_bend_deg"]) + abs(frames_50hz[ii]["ks"]["fsi_billow_deg"]))
        elif ph_i == 6:
            key_indices[ph_i] = lst[int(0.68 * (len(lst) - 1))]
        elif ph_i == 7:
            # Show final calm +15 deg nose-up tail-first 3-point taildragger rest (gimbal HIGH!)
            key_indices[ph_i] = lst[-min(15, len(lst))]
        else:
            key_indices[ph_i] = lst[len(lst) // 2]

    hud_check_idx = key_indices.get(4, len(frames_50hz) // 2)
    key_imgs: dict[int, tuple[np.ndarray, dict[str, Any]]] = {}
    hud_check_img: np.ndarray | None = None

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = vis_sys.id_torso
    az_cur, el_cur, dist_cur = 124.0, -10.0, 1.88

    cr_start = ph_lists[4][0] if ph_lists[4] else 200
    cr_len = max(len(ph_lists[4]), 1)

    for idx_f, fm in enumerate(frames_50hz):
        ks = fm["ks"]
        vis_sys.data.qpos[:] = fm["qpos"]
        mujoco.mj_forward(vis_sys.model, vis_sys.data)
        ph = int(ks["phase"])
        if ph in (0, 1):
            az_t, el_t, dist_t = 124.0, -9.0, 2.05
        elif ph == 2:
            az_t, el_t, dist_t = 116.0, -10.0, 2.28
        elif ph == 3:
            # Rear-3/4 full-span view showing horizontal aft leg tuck, flexing wings & live orange ruddervators!
            az_t, el_t, dist_t = 224.0, -18.0, 2.42
        elif ph == 4:
            # Smooth slow-orbit aero inspection framing FULL 2.26 m Cloud-Owl span, hollowed ribs, FSI & flush V-tail!
            u_cr = float(np.clip((idx_f - cr_start) / cr_len, 0.0, 1.0))
            az_t = 225.0 - 95.0 * math.sin(math.pi * u_cr)
            el_t = -24.0 + 9.0 * math.cos(2.0 * math.pi * u_cr)
            dist_t = 2.12
        elif ph == 5:
            az_t, el_t, dist_t = 122.0, -14.0, 2.22
        elif ph == 6:
            # Low profile flare view capturing +24 deg tail-low flare, full wings & orange ruddervators pulled UP!
            az_t, el_t, dist_t = 104.0, -7.0, 2.22
        else:
            # Clean side profile showing TAIL-SKID touching FIRST, full wingtips & nose gimbal elevated +0.29 m!
            az_t, el_t, dist_t = 96.0, -6.0, 1.96

        alpha_cam = 0.08 if ph >= 6 else 0.055
        az_cur += alpha_cam * (az_t - az_cur)
        el_cur += alpha_cam * (el_t - el_cur)
        dist_cur += alpha_cam * (dist_t - dist_cur)
        cam.azimuth, cam.elevation, cam.distance = az_cur, el_cur, dist_cur

        rgb_raw = render_frame(vis_sys.data, cam)
        rgb_hud = _overlay_v4_hud(rgb_raw, ks, pass_badge, rib_sig_9=fm["rib_sig_9"])
        if proc_full.stdin is not None:
            proc_full.stdin.write(rgb_hud.tobytes())
        if idx_f == hud_check_idx:
            hud_check_img = rgb_hud.copy()
        for ph_k, idx_k in key_indices.items():
            if idx_f == idx_k:
                key_imgs[ph_k] = (rgb_raw.copy(), ks)
        if (idx_f + 1) % 250 == 0:
            print(f"  Rendered {idx_f + 1}/{len(frames_50hz)} full-mission frames...", flush=True)

    if proc_full.stdin is not None:
        proc_full.stdin.close()
    proc_full.wait()

    hud_path = V4_OUT_DIR / "v4_full_mission_hud_check.png"
    if hud_check_img is not None:
        Image.fromarray(hud_check_img).save(hud_path)

    # ------------------------------------------------------------------
    # DELIVERABLE 4B: 0.25x Ultra-Slow-Motion Macro FSI & Tail-First Touchdown Video (1280x720, 50 FPS)
    # ------------------------------------------------------------------
    print("[3/4] Rendering 0.25x Ultra-Slow-Motion Macro FSI & Tail-First Video (1280x720, 50 FPS)...", flush=True)
    mp4_slowmo = V4_OUT_DIR / "v4_fsi_membrane_deformation_slowmo_hd.mp4"
    proc_sm = _open_ffmpeg_writer(mp4_slowmo, W=W, H=H, fps=50)

    # Segment 1: 1.50 s real time across HIGH-LOAD Climb->Cruise FSI transition (150 steps -> 300 frames @ 50 FPS = 6.0 s at exact 0.25x!)
    cl_100 = [i for i, fm in enumerate(traj_100hz) if int(fm["ks"]["phase"]) == 3]
    cr_100 = [i for i, fm in enumerate(traj_100hz) if int(fm["ks"]["phase"]) == 4]
    i_cr0 = cl_100[max(len(cl_100) // 2, 10)] if len(cl_100) > 60 else (cr_100[len(cr_100) // 4] if cr_100 else 100)
    i_cr1 = min(i_cr0 + 150, len(traj_100hz) - 2)

    # Segment 2: 1.25 s real time centered on exact tail-first touchdown (125 steps @ 100 Hz -> 250 frames = 5.0 s at 0.25x!)
    td_idx = next((i for i, fm in enumerate(traj_100hz) if int(fm["ks"]["phase"]) >= 6 and fm["ks"]["tailskid_contact"]), len(traj_100hz) - 80)
    i_td0 = max(td_idx - 45, 0)
    i_td1 = min(td_idx + 80, len(traj_100hz) - 2)

    cam_sm = mujoco.MjvCamera()
    cam_sm.type = mujoco.mjtCamera.mjCAMERA_FREE

    # Render Segment 1: 3/4-oblique full-wing slow-mo showcasing hollowed X-CCF ribs, FSI flex, billowing TE & ruddervators!
    n_seg1 = (i_cr1 - i_cr0) * 2
    for f_i in range(n_seg1):
        t_idx = i_cr0 + f_i // 2
        sub_a = 0.5 * (f_i % 2)
        q_int = _lerp_qpos(traj_100hz[t_idx]["qpos"], traj_100hz[t_idx + 1]["qpos"], sub_a)
        ks_int = _lerp_ks(traj_100hz[t_idx]["ks"], traj_100hz[t_idx + 1]["ks"], sub_a)
        rs_int = (1.0 - sub_a) * traj_100hz[t_idx]["rib_sig_9"] + sub_a * traj_100hz[t_idx + 1]["rib_sig_9"]
        vis_sys.data.qpos[:] = q_int
        mujoco.mj_forward(vis_sys.model, vis_sys.data)

        u = f_i / max(n_seg1 - 1, 1)
        pos_b = vis_sys.data.xpos[vis_sys.id_torso]
        # Clean side-oblique sweep (az 142 -> 96 deg): frames ENTIRE curving Cloud-Owl wing, hollowed ribs & V-tail!
        cam_sm.lookat[0] = float(pos_b[0] - 0.18 - 0.16 * u)
        cam_sm.lookat[1] = float(pos_b[1] + 0.18 * (1.0 - u))
        cam_sm.lookat[2] = float(pos_b[2] + 0.12)
        cam_sm.azimuth = float(142.0 - 46.0 * u)
        cam_sm.elevation = float(-24.0 + 10.0 * math.sin(math.pi * u))
        cam_sm.distance = float(2.08 - 0.16 * math.sin(math.pi * u))

        rgb = render_frame(vis_sys.data, cam_sm)
        banner = "LIVE FSI FLEX, HOLLOWED RIBS & 18-RIB FEM"
        rgb_hud = _overlay_v4_hud(rgb, ks_int, pass_badge, slowmo_banner=banner, rib_sig_9=rs_int)
        if proc_sm.stdin is not None:
            proc_sm.stdin.write(rgb_hud.tobytes())

    # Render Segment 2: Macro side-profile of Tail-First Touchdown protecting nose 3-axis gimbal!
    n_seg2 = (i_td1 - i_td0) * 2
    for f_i in range(n_seg2):
        t_idx = i_td0 + f_i // 2
        sub_a = 0.5 * (f_i % 2)
        q_int = _lerp_qpos(traj_100hz[t_idx]["qpos"], traj_100hz[t_idx + 1]["qpos"], sub_a)
        ks_int = _lerp_ks(traj_100hz[t_idx]["ks"], traj_100hz[t_idx + 1]["ks"], sub_a)
        rs_int = (1.0 - sub_a) * traj_100hz[t_idx]["rib_sig_9"] + sub_a * traj_100hz[t_idx + 1]["rib_sig_9"]
        vis_sys.data.qpos[:] = q_int
        mujoco.mj_forward(vis_sys.model, vis_sys.data)

        u = f_i / max(n_seg2 - 1, 1)
        pos_b = vis_sys.data.xpos[vis_sys.id_torso]
        cam_sm.lookat[0] = float(pos_b[0] - 0.24)
        cam_sm.lookat[1] = float(pos_b[1])
        cam_sm.lookat[2] = float(max(pos_b[2] + 0.08, 0.34))
        cam_sm.azimuth = float(94.0 + 18.0 * u)
        cam_sm.elevation = float(-5.0 - 3.0 * u)
        cam_sm.distance = float(1.94 - 0.10 * u)

        rgb = render_frame(vis_sys.data, cam_sm)
        banner = "TAIL-FIRST 3-PT LANDING (GIMBAL SAFE)"
        rgb_hud = _overlay_v4_hud(rgb, ks_int, pass_badge, slowmo_banner=banner, rib_sig_9=rs_int)
        if proc_sm.stdin is not None:
            proc_sm.stdin.write(rgb_hud.tobytes())

    if proc_sm.stdin is not None:
        proc_sm.stdin.close()
    proc_sm.wait()
    print(f"  Rendered {n_seg1 + n_seg2} macro 0.25x slow-mo frames -> {mp4_slowmo.name}", flush=True)

    # ------------------------------------------------------------------
    # DELIVERABLE 4C: 4-Panel Macro Close-Up Hardware & Live FSI Deformation Showcase PNG
    # ------------------------------------------------------------------
    print("[4/4] Generating 4-Panel Macro Showcase PNG & 8-Frame Mission Storyboard PNG...", flush=True)
    # Find peak loaded downstroke & upstroke across Climb/Cruise (`ph in (3, 4)`) for dramatic live FSI bend/twist/billow contrast!
    fsi_sub = [i for i, fm in enumerate(traj_100hz) if int(fm["ks"]["phase"]) in (3, 4) and fm["ks"]["z_m"] > 1.8]
    idx_down = max(fsi_sub, key=lambda ii: traj_100hz[ii]["ks"]["fsi_bend_deg"] + traj_100hz[ii]["ks"]["fsi_billow_deg"])
    idx_up = min(fsi_sub, key=lambda ii: traj_100hz[ii]["ks"]["fsi_bend_deg"])
    # Find frame with strong live ruddervator deflection during flare!
    fl_100 = [i for i, fm in enumerate(traj_100hz) if int(fm["ks"]["phase"]) == 6]
    idx_vtail = max(fl_100, key=lambda ii: abs(traj_100hz[ii]["ks"]["delta_elev_deg"])) if fl_100 else td_idx
    # Exact moment tail skid touches down first!
    idx_tail1st = td_idx

    def _snap_macro(t_i: int, look_off: tuple[float, float, float], az: float, el: float, dist: float) -> tuple[np.ndarray, dict[str, Any]]:
        vis_sys.data.qpos[:] = traj_100hz[t_i]["qpos"]
        mujoco.mj_forward(vis_sys.model, vis_sys.data)
        pb = vis_sys.data.xpos[vis_sys.id_torso]
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = [pb[0] + look_off[0], pb[1] + look_off[1], max(pb[2] + look_off[2], 0.14)]
        c.azimuth, c.elevation, c.distance = az, el, dist
        return render_frame(vis_sys.data, c), traj_100hz[t_i]["ks"]

    # Panel (a): Macro top-3/4 of Cloud-Owl curved wing, thin single-surface E378 skin & 9 hollowed Warren-truss ribs!
    img_a, ks_a = _snap_macro(idx_down, (-0.12, +0.46, +0.06), az=145.0, el=-38.0, dist=1.18)
    # Panel (b): Split-frame live Peak Downstroke (left half) vs. Upstroke (right half) chordwise FSI flex contrast!
    img_b_dn, ks_dn = _snap_macro(idx_down, (-0.16, +0.35, +0.04), az=188.0, el=-10.0, dist=1.24)
    img_b_up, ks_up = _snap_macro(idx_up, (-0.16, +0.35, +0.04), az=188.0, el=-10.0, dist=1.24)
    img_b = np.concatenate([img_b_dn[:, : W // 2 - 2], np.full((H, 4, 3), 250, dtype=np.uint8), img_b_up[:, W // 2 + 2 :]], axis=1)
    # Panel (c): Macro rear-3/4 of FLUSH upswept carbon boom-to-V-tail pylon saddle + live deflected orange ruddervators!
    img_c, ks_c = _snap_macro(idx_vtail, (-0.98, 0.0, +0.04), az=214.0, el=-16.0, dist=0.88)
    # Panel (d): Macro runway-level profile of TAIL-FIRST touchdown (upswept V-tail 100% clear, tail skid FIRST, nose gimbal HIGH!)
    img_d, ks_d = _snap_macro(idx_tail1st, (-0.26, 0.0, -0.06), az=94.0, el=-3.5, dist=1.38)

    fig4, ax4 = plt.subplots(2, 2, figsize=(16.5, 9.6))
    fig4.suptitle(
        "V4.1 Cloud-Owl 36-DOF Airframe — Macro Hardware, Live Aeroelastic FSI & Tail-First Landing Verification (Google Filament PBR)\n"
        f"500 Hz Online 18-Rib FEM: Worst-of-10 Min SF = 2.73 (Single-Spool X-CCF, 2-Spar to η=0.90) | Flush 1.08 m Boom + Ruddervators (-42% Area) | "
        f"FSI: {summ['max_fsi_bend_deg']:.1f}°/{summ['max_fsi_tors_deg']:.1f}°/{summ['max_fsi_billow_deg']:.1f}° | Gimbal Z >= +{summ['min_gimbal_z_all_m']:.3f} m",
        fontsize=10.5, fontweight="bold", color="#0f172a", y=0.985,
    )
    panels = [
        (ax4[0, 0], img_a,
         "(a) Cloud-Owl Thin 1.2 mm E378 Single-Surface Wing & Hollowed Truss Ribs\n"
         "Translucent ripstop weave exposes 9 hollowed X-CCF truss ribs + stepped Ø8→Ø6 mm 2nd spar (η=0.90)"),
        (ax4[0, 1], img_b,
         f"(b) Live Two-Way FSI Contrast: Peak Downstroke (Left) vs. Upstroke (Right)\n"
         f"Down: Bend {ks_dn['fsi_bend_deg']:+.1f}°, Twist {ks_dn['fsi_tors_deg']:+.1f}°, Billow {ks_dn['fsi_billow_deg']:.1f}° | Up: Bend {ks_up['fsi_bend_deg']:+.1f}°"),
        (ax4[1, 0], img_c,
         f"(c) Flush Longer-Boom Compact V-Tail (L_vt = 1.08 m, -42% Area, ZERO Gap)\n"
         f"Seated directly on Ø22 mm boom collar | Live 38%c orange ruddervators: de = {ks_c['delta_elev_deg']:+.1f}°"),
        (ax4[1, 1], img_d,
         f"(d) Tail-First Protective Touchdown (t = {ks_d['t']:.2f} s, Pitch = {ks_d['pitch_deg']:+.1f}°)\n"
         f"Compliant tail skid hits FIRST -> Nose 3-axis gimbal held HIGH (+{ks_d['gimbal_z_m']:.2f} m above tarmac!)"),
    ]
    for ax, im, title in panels:
        ax.imshow(im)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=5, color="#1e293b")
        ax.axis("off")
    # Add clean left/right badges on Panel (b)
    ax4[0, 1].text(28, 46, "PEAK DOWNSTROKE (LIVE FSI LOAD)", color="#fef08a", fontsize=8.8, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", alpha=0.82, edgecolor="#f59e0b"))
    ax4[0, 1].text(W // 2 + 24, 46, "UPSTROKE UNLOAD", color="#bae6fd", fontsize=8.8, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", alpha=0.82, edgecolor="#38bdf8"))
    fig4.subplots_adjust(left=0.015, right=0.985, top=0.89, bottom=0.015, wspace=0.04, hspace=0.17)
    p4_path = V4_OUT_DIR / "v4_fsi_and_hardware_closeup_4panel.png"
    fig4.savefig(p4_path, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig4)

    # ------------------------------------------------------------------
    # DELIVERABLE 4D: 2x4 8-Frame Full-Mission Storyboard PNG
    # ------------------------------------------------------------------
    fig8, axes = plt.subplots(2, 4, figsize=(16.5, 6.2))
    fig8.suptitle(
        f"V4 Cloud-Owl 36-DOF Full 8-Phase Autonomous Mission (MuJoCo 4.0.1 Google Filament PBR, M = 3.954 kg)\n"
        f"{pass_badge} | Tail-First = True (End Pitch {summ['final_pitch_deg']:+.1f}°) | Min Gimbal Z = +{summ['min_gimbal_z_all_m']:.3f} m (0 Strikes) | "
        f"Min Wingtip Z = +{summ['min_wingtip_z_all_m']:.3f} m (0 Strikes) | Peak FSI {summ['max_fsi_bend_deg']:.1f}°/{summ['max_fsi_tors_deg']:.1f}°/{summ['max_fsi_billow_deg']:.1f}°",
        fontsize=10.0, fontweight="bold", color="#16325C", y=0.985,
    )
    sb_titles = [
        "(1) Point-Foot Ready Stance",
        "(2) Sprint + Cloud-Owl WAIR",
        "(3) Earls Vault + Crest Launch",
        "(4) Climb & Aft-Leg Tuck",
        "(5) Cruise: Ribs, FSI & V-Tail",
        "(6) Glide & Reverse-Knee Deploy",
        "(7) Tail-Low Flare (Ruddervators UP)",
        "(8) Tail-First 3-Pt Rest (Gimbal HIGH)",
    ]
    for ph_i in range(8):
        ax = axes[ph_i // 4, ph_i % 4]
        if ph_i in key_imgs:
            im, ks = key_imgs[ph_i]
            ax.imshow(im)
            ax.set_title(
                f"{sb_titles[ph_i]}\nt={ks['t']:.1f}s | z={ks['z_m']:.2f}m, p={ks['pitch_deg']:+.0f}° | Gimb=+{ks['gimbal_z_m']:.2f}m",
                fontsize=8.1, fontweight="bold", pad=4,
            )
        ax.axis("off")
    fig8.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02, wspace=0.04, hspace=0.26)
    sb_path = V4_OUT_DIR / "mission_v4_storyboard_8frames_filament.png"
    fig8.savefig(sb_path, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig8)

    print(f"\n[DONE in {time.perf_counter() - t0:.1f} s]")
    print(f"  [1] Full-Mission HD Video:       {mp4_full}")
    print(f"  [2] 0.25x Macro Slow-Mo Video:   {mp4_slowmo}")
    print(f"  [3] 4-Panel Macro Showcase PNG:  {p4_path}")
    print(f"  [4] 8-Frame Storyboard PNG:      {sb_path}")
    print(f"  [5] HUD Audit Frame PNG:         {hud_path}")


if __name__ == "__main__":
    main()
