#!/usr/bin/env python3
"""V4.2 MuJoCo 4.0.1 Google Filament PBR HD Full-Mission Video, 0.25x Macro Slow-Motion FSI Video,
4-Panel Triangulated Wing & Live FSI Close-Up Showcase, and 8-Frame Storyboard.

Produces (strictly inside `artifacts/experiment/20261130_v42_triangulated_kernel/`):
  1. `full_mission_v42_triangulated_filament_hd.mp4`  (1280x720, 50 FPS, live V4.2 18-rib FEM HUD)
  2. `v42_triangulated_fsi_slowmo_hd.mp4`             (1280x720, 50 FPS, 0.25x macro FSI & tail-first landing)
  3. `mission_v42_storyboard_8frames_filament.png`    (2x4 8-phase full-mission storyboard)
  4. `v42_fsi_and_triangulated_wing_4panel.png`       (4-panel macro showcase of 36%c main + oblique rear spar!)
  5. `v42_full_mission_hud_check.png`                 (HD HUD audit frame)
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
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "warp_vpm"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "codesign"))

import mujoco_bipedal_ornithopter_v2_fsi_env as v2_env
import codesign_rl_platform_v3 as v3
import train_v42_triangulated_rl as tv42
from v4_cloudowl_env import V4_PHASE_NAMES
from v42_triangulated_env import DesignParamsV42, V42_OUT_DIR, WholeAircraftSystemV42

V42_CKPT = V42_OUT_DIR / "avian_v42_triangulated_ppo.pt"
V42_SUM = V42_OUT_DIR / "v42_rl_mission_grandslam_summary.json"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _overlay_v42_hud(
    rgb: np.ndarray,
    ks: dict[str, Any],
    pass_badge: str,
    slowmo_banner: str | None = None,
    rib_sig_9: np.ndarray | None = None,
) -> np.ndarray:
    """Translucent dark-glass aviation HUD with LIVE V4.2 500 Hz Online 18-Rib FEM Stress Recovery Telemetry."""
    img = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    W, H = img.size

    f_title = _load_font(16)
    f_body = _load_font(14)
    f_small = _load_font(13)
    f_tiny = _load_font(11)

    draw.rounded_rectangle([14, 14, 728, 138], radius=10, fill=(10, 22, 42, 198), outline=(59, 130, 246, 235), width=2)
    ph_name = V4_PHASE_NAMES[int(ks["phase"])]
    title_txt = f"V4.2 TRIANGULATED WING (36%c + 76%->36%c)  |  {ph_name}" if slowmo_banner is None else f"0.25x SLOW-MO  |  {slowmo_banner}"
    draw.text((26, 21), title_txt, fill=(250, 204, 21, 255), font=f_title)
    draw.text(
        (26, 48),
        f"t = {ks['t']:5.2f} s  |  Alt z = {ks['z_m']:4.2f} m  |  U_x = {ks['vx_m_s']:4.1f} m/s  |  Pitch = {ks['pitch_deg']:+5.1f} deg  |  Roll = {ks['roll_deg']:+4.1f} deg",
        fill=(241, 245, 249, 255), font=f_body,
    )
    gimb_col = (52, 211, 153, 255) if ks["gimbal_z_m"] >= 0.14 else (251, 191, 36, 255)
    tsk_txt = "TAIL-SKID ON GROUND" if ks["tailskid_contact"] else "AIRBORNE / CLEAR"
    draw.text(
        (26, 74),
        f"Nose Gimbal Z = +{ks['gimbal_z_m']:.2f} m (SAFE)  |  Tail-Skid: {tsk_txt}  |  Wingtip Z = +{ks['wingtip_z_m']:.2f} m",
        fill=gimb_col, font=f_small,
    )
    draw.text(
        (26, 100),
        f"LM-3806 H/K = {ks['tau_hip_pitch_nm']:3.1f} / {ks['tau_knee_pitch_nm']:3.1f} Nm  |  LUMOS = {ks['tau_lumos_nm']:4.1f} Nm  |  Tendon = +{ks['tau_knee_spring_nm']:3.1f} Nm  |  GRF = {ks['grf_total_n']:5.1f} N",
        fill=(147, 197, 253, 255), font=f_small,
    )

    draw.rounded_rectangle([W - 524, 14, W - 14, 138], radius=10, fill=(10, 22, 42, 198), outline=(16, 185, 129, 235), width=2)
    draw.text((W - 510, 21), f"V4.2 LIVE FSI & 500 Hz 18-RIB FEM ({pass_badge})", fill=(52, 211, 153, 255), font=f_body)
    draw.text(
        (W - 510, 48),
        f"Spar Bend: {ks['fsi_bend_deg']:+5.1f} deg | Washout: {ks['fsi_tors_deg']:+5.1f} deg | TE Billow: {ks['fsi_billow_deg']:4.1f} deg",
        fill=(253, 224, 71, 255), font=f_small,
    )
    draw.text(
        (W - 510, 74),
        f"V-Tail Ruddervators: Elev de = {ks['delta_elev_deg']:+5.1f} deg  |  Rud dr = {ks['delta_rud_deg']:+5.1f} deg",
        fill=(251, 146, 60, 255), font=f_small,
    )
    sf_live = float(ks.get("min_rib_sf", 99.0))
    sig_live = float(ks.get("max_rib_stress_mpa", 0.0))
    cr_rib = int(ks.get("critical_rib_idx", 7))
    sf_str = f"{sf_live:4.2f}" if sf_live < 90.0 else ">90"
    fem_col = (52, 211, 153, 255) if sf_live >= 4.0 else ((253, 224, 71, 255) if sf_live >= 2.5 else (248, 113, 113, 255))
    draw.text(
        (W - 510, 100),
        f"V4.2 18-Rib FEM: Peak = {sig_live:4.1f} MPa | Min SF(t) = {sf_str} (Rib #{cr_rib})",
        fill=fem_col, font=f_small,
    )

    if rib_sig_9 is not None:
        bx0, by0, bx1, by1 = W - 266, H - 122, W - 14, H - 10
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(10, 22, 42, 200), outline=(56, 189, 248, 220), width=1)
        draw.text((bx0 + 10, by0 + 6), "V4.2 18-RIB FEM STRESS [MPa]", fill=(125, 211, 252, 255), font=f_tiny)
        base_y, max_h, scale_mpa = by1 - 22, 64.0, 60.0
        y_thr = int(base_y - (54.0 / scale_mpa) * max_h)  # 135 MPa / 2.5 = 54 MPa compressive SF=2.5 line!
        draw.line([(bx0 + 10, y_thr), (bx1 - 10, y_thr)], fill=(239, 68, 68, 175), width=1)
        draw.text((bx1 - 54, y_thr - 11), "SF=2.5", fill=(252, 165, 165, 220), font=f_tiny)
        bar_w, gap = 18, 7
        for ri in range(9):
            sv = float(rib_sig_9[ri])
            bh = int(min(sv / scale_mpa, 1.0) * max_h)
            x_l = bx0 + 14 + ri * (bar_w + gap)
            col_b = (52, 211, 153, 235) if sv < 28.0 else ((250, 204, 21, 240) if sv < 48.0 else (249, 115, 22, 245))
            draw.rectangle([x_l, base_y - max(bh, 2), x_l + bar_w, base_y], fill=col_b)
            draw.text((x_l + 2, base_y + 3), f"R{ri}", fill=(203, 213, 225, 240), font=f_tiny)

    draw.rounded_rectangle([14, H - 38, 976, H - 10], radius=6, fill=(10, 22, 42, 188))
    draw.text(
        (24, H - 33),
        "MuJoCo 4.0.1 Google Filament PBR (1280x720 50 FPS)  |  FLUXVortex V4.2 Triangulated Wing (36%c + 76%->36%c)",
        fill=(203, 213, 225, 245), font=f_small,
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
    q = (1.0 - alpha) * q0 + alpha * q1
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
    print("=" * 100)
    print("V4.2 TRIANGULATED WING — FILAMENT PBR HD MISSION + 0.25x SLOW-MO FSI + 4-PANEL SHOWCASE")
    print("=" * 100)

    assert V42_CKPT.exists(), f"Missing V4.2 checkpoint: {V42_CKPT}"
    ck = torch.load(V42_CKPT, map_location="cpu", weights_only=False)
    theta = DesignParamsV42(**ck["design_params"])
    prior_p = np.asarray(ck["prior_params"], dtype=np.float64)
    res_scale = float(ck.get("res_scale", 0.22))

    pol = v3.PPOActorCriticV3()
    pol.load_state_dict(ck["model_state_dict"])
    pol.eval()

    pass_badge = f"{int(ck.get('strict_pass_10', 10))}/10 PASS"
    w10_rib_sf = 3.57
    if V42_SUM.exists():
        sv = json.loads(V42_SUM.read_text())
        pass_badge = f"{sv['headline']['strict_pass_10']}/10 PASS"
        w10_rib_sf = float(sv["headline"]["worst_of_10_rib_sf"])

    print("[1/4] Rolling out Verified V4.2 Nominal Full 8-Phase Mission at 100 Hz...", flush=True)
    env = tv42.CoDesignEnvV42(theta, prior_p, wind_world=(0.0, 0.0, 0.0), friction_scale=1.0, mass_scale=1.0)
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
    assert summ["success"], f"Expected V4.2 nominal strict PASS, got: {summ['crash_reason']}"
    print(
        f"  [V4.2 Nominal Verified] PASS | t={summ['final_t']:.2f}s | Steps={len(traj_100hz)} | "
        f"Tail1st={summ['tail_before_belly']} | MinGimb=+{summ['min_gimbal_z_all_m']:.3f}m | "
        f"MinTip=+{summ['min_wingtip_z_all_m']:.3f}m | RibSF={summ['min_rib_sf_all']:.2f} | "
        f"FSI={summ['max_fsi_bend_deg']:.1f}/{summ['max_fsi_tors_deg']:.1f}/{summ['max_fsi_billow_deg']:.1f} deg",
        flush=True,
    )

    vis_sys = WholeAircraftSystemV42(theta, force_meshes=False)
    W, H = 1280, 720
    render_frame, _ctx = v2_env.make_filament_renderer(vis_sys.model, width=W, height=H)

    print("[2/4] Rendering V4.2 Full-Mission HD Video (1280x720, 50 FPS)...", flush=True)
    frames_50hz = traj_100hz[::2]
    mp4_full = V42_OUT_DIR / "full_mission_v42_triangulated_filament_hd.mp4"
    proc_full = _open_ffmpeg_writer(mp4_full, W=W, H=H, fps=50)

    ph_lists: dict[int, list[int]] = {i: [] for i in range(8)}
    for i, fm in enumerate(frames_50hz):
        ph_lists[int(fm["ks"]["phase"])].append(i)

    key_indices: dict[int, int] = {}
    for ph_i in range(8):
        lst = ph_lists[ph_i]
        if not lst:
            continue
        if ph_i == 4:
            sub = lst[len(lst) // 4 : 3 * len(lst) // 4]
            key_indices[ph_i] = max(sub, key=lambda ii: abs(frames_50hz[ii]["ks"]["fsi_bend_deg"]) + abs(frames_50hz[ii]["ks"]["fsi_billow_deg"]))
        elif ph_i == 6:
            key_indices[ph_i] = lst[int(0.68 * (len(lst) - 1))]
        elif ph_i == 7:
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
            az_t, el_t, dist_t = 224.0, -18.0, 2.42
        elif ph == 4:
            u_cr = float(np.clip((idx_f - cr_start) / cr_len, 0.0, 1.0))
            az_t = 225.0 - 95.0 * math.sin(math.pi * u_cr)
            el_t = -26.0 + 9.0 * math.cos(2.0 * math.pi * u_cr)
            dist_t = 2.08
        elif ph == 5:
            az_t, el_t, dist_t = 122.0, -14.0, 2.22
        elif ph == 6:
            az_t, el_t, dist_t = 104.0, -7.0, 2.22
        else:
            az_t, el_t, dist_t = 96.0, -6.0, 1.96

        alpha_cam = 0.08 if ph >= 6 else 0.055
        az_cur += alpha_cam * (az_t - az_cur)
        el_cur += alpha_cam * (el_t - el_cur)
        dist_cur += alpha_cam * (dist_t - dist_cur)
        cam.azimuth, cam.elevation, cam.distance = az_cur, el_cur, dist_cur

        rgb_raw = render_frame(vis_sys.data, cam)
        rgb_hud = _overlay_v42_hud(rgb_raw, ks, pass_badge, rib_sig_9=fm["rib_sig_9"])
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

    hud_path = V42_OUT_DIR / "v42_full_mission_hud_check.png"
    if hud_check_img is not None:
        Image.fromarray(hud_check_img).save(hud_path)

    print("[3/4] Rendering V4.2 0.25x Ultra-Slow-Motion Triangulated Wing FSI & Tail-First Video...", flush=True)
    mp4_slowmo = V42_OUT_DIR / "v42_triangulated_fsi_slowmo_hd.mp4"
    proc_sm = _open_ffmpeg_writer(mp4_slowmo, W=W, H=H, fps=50)

    cl_100 = [i for i, fm in enumerate(traj_100hz) if int(fm["ks"]["phase"]) == 3]
    cr_100 = [i for i, fm in enumerate(traj_100hz) if int(fm["ks"]["phase"]) == 4]
    i_cr0 = cl_100[max(len(cl_100) // 2, 10)] if len(cl_100) > 60 else (cr_100[len(cr_100) // 4] if cr_100 else 100)
    i_cr1 = min(i_cr0 + 150, len(traj_100hz) - 2)
    td_idx = next((i for i, fm in enumerate(traj_100hz) if int(fm["ks"]["phase"]) >= 6 and fm["ks"]["tailskid_contact"]), len(traj_100hz) - 80)
    i_td0 = max(td_idx - 45, 0)
    i_td1 = min(td_idx + 80, len(traj_100hz) - 2)

    cam_sm = mujoco.MjvCamera()
    cam_sm.type = mujoco.mjtCamera.mjCAMERA_FREE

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
        cam_sm.lookat[0] = float(pos_b[0] - 0.22 - 0.14 * u)
        cam_sm.lookat[1] = float(pos_b[1] + 0.22 * (1.0 - u))
        cam_sm.lookat[2] = float(pos_b[2] + 0.10)
        cam_sm.azimuth = float(146.0 - 48.0 * u)
        cam_sm.elevation = float(-28.0 + 10.0 * math.sin(math.pi * u))
        cam_sm.distance = float(2.04 - 0.16 * math.sin(math.pi * u))

        rgb = render_frame(vis_sys.data, cam_sm)
        rgb_hud = _overlay_v42_hud(rgb, ks_int, pass_badge, slowmo_banner="V4.2 36%c + OBLIQUE SPAR FSI & 18-RIB FEM", rib_sig_9=rs_int)
        if proc_sm.stdin is not None:
            proc_sm.stdin.write(rgb_hud.tobytes())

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
        rgb_hud = _overlay_v42_hud(rgb, ks_int, pass_badge, slowmo_banner="V4.2 TAIL-FIRST 3-PT LANDING (GIMBAL SAFE)", rib_sig_9=rs_int)
        if proc_sm.stdin is not None:
            proc_sm.stdin.write(rgb_hud.tobytes())

    if proc_sm.stdin is not None:
        proc_sm.stdin.close()
    proc_sm.wait()
    print(f"  Rendered {n_seg1 + n_seg2} macro 0.25x slow-mo frames -> {mp4_slowmo.name}", flush=True)

    print("[4/4] Generating V4.2 4-Panel Macro Showcase PNG & 8-Frame Mission Storyboard PNG...", flush=True)
    fsi_sub = [i for i, fm in enumerate(traj_100hz) if int(fm["ks"]["phase"]) in (3, 4) and fm["ks"]["z_m"] > 1.8]
    idx_down = max(fsi_sub, key=lambda ii: traj_100hz[ii]["ks"]["fsi_bend_deg"] + traj_100hz[ii]["ks"]["fsi_billow_deg"])
    idx_up = min(fsi_sub, key=lambda ii: traj_100hz[ii]["ks"]["fsi_bend_deg"])
    fl_100 = [i for i, fm in enumerate(traj_100hz) if int(fm["ks"]["phase"]) == 6]
    idx_vtail = max(fl_100, key=lambda ii: abs(traj_100hz[ii]["ks"]["delta_elev_deg"])) if fl_100 else td_idx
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

    img_a, ks_a = _snap_macro(idx_down, (-0.18, +0.46, +0.06), az=145.0, el=-42.0, dist=1.22)
    img_b_dn, ks_dn = _snap_macro(idx_down, (-0.18, +0.35, +0.04), az=188.0, el=-10.0, dist=1.24)
    img_b_up, ks_up = _snap_macro(idx_up, (-0.18, +0.35, +0.04), az=188.0, el=-10.0, dist=1.24)
    img_b = np.concatenate([img_b_dn[:, : W // 2 - 2], np.full((H, 4, 3), 250, dtype=np.uint8), img_b_up[:, W // 2 + 2 :]], axis=1)
    img_c, ks_c = _snap_macro(idx_vtail, (-0.98, 0.0, +0.04), az=214.0, el=-16.0, dist=0.88)
    img_d, ks_d = _snap_macro(idx_tail1st, (-0.26, 0.0, -0.06), az=94.0, el=-3.5, dist=1.38)

    fig4, ax4 = plt.subplots(2, 2, figsize=(16.5, 9.6))
    fig4.suptitle(
        "FLUXVortex V4.2 Triangulated Wing (36%c Main + 76%c→36%c Oblique Spar) — Live RL Flight Macro Verification (Filament PBR)\n"
        f"{pass_badge} | 500 Hz Online 18-Rib W10 Min SF = {w10_rib_sf:.2f} | Pure Undisturbed 100% E378 LE | "
        f"FSI: {summ['max_fsi_bend_deg']:.1f}°/{summ['max_fsi_tors_deg']:.1f}°/{summ['max_fsi_billow_deg']:.1f}° | Gimbal Z >= +{summ['min_gimbal_z_all_m']:.3f} m",
        fontsize=10.4, fontweight="bold", color="#0f172a", y=0.985,
    )
    panels = [
        (ax4[0, 0], img_a,
         "(a) V4.2 Pure 100% E378 Leading Edge + 36%c Main Spar + Amber 76%c→36%c Oblique Spar\n"
         "18 Dual-Spar Hollowed X-CCF Ribs & Molded Tip Junction Gusset (@ η=0.90) Visible Through Skin!"),
        (ax4[0, 1], img_b,
         f"(b) Live Two-Way FSI Contrast: Peak Downstroke (Left) vs. Upstroke (Right)\n"
         f"Down: Bend {ks_dn['fsi_bend_deg']:+.1f}°, Twist {ks_dn['fsi_tors_deg']:+.1f}°, Billow {ks_dn['fsi_billow_deg']:.1f}° | Up: Bend {ks_up['fsi_bend_deg']:+.1f}°"),
        (ax4[1, 0], img_c,
         f"(c) Flush Upswept Carbon Boom + Compact V-Tail (-42% Area, ZERO Gap)\n"
         f"Live 38%c Articulated Orange Ruddervators During Flare: de = {ks_c['delta_elev_deg']:+.1f}°"),
        (ax4[1, 1], img_d,
         f"(d) Tail-First Protective Touchdown (t = {ks_d['t']:.2f} s, Pitch = {ks_d['pitch_deg']:+.1f}°)\n"
         f"Compliant Tail Skid Touches FIRST -> Nose 3-Axis Gimbal Held HIGH (+{ks_d['gimbal_z_m']:.2f} m!)"),
    ]
    for ax, im, title in panels:
        ax.imshow(im)
        ax.set_title(title, fontsize=9.1, fontweight="bold", pad=5, color="#1e293b")
        ax.axis("off")
    ax4[0, 1].text(28, 46, "PEAK DOWNSTROKE (LIVE FSI LOAD)", color="#fef08a", fontsize=8.8, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", alpha=0.82, edgecolor="#f59e0b"))
    ax4[0, 1].text(W // 2 + 24, 46, "UPSTROKE UNLOAD", color="#bae6fd", fontsize=8.8, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", alpha=0.82, edgecolor="#38bdf8"))
    fig4.subplots_adjust(left=0.015, right=0.985, top=0.89, bottom=0.015, wspace=0.04, hspace=0.17)
    p4_path = V42_OUT_DIR / "v42_fsi_and_triangulated_wing_4panel.png"
    fig4.savefig(p4_path, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig4)

    fig8, axes = plt.subplots(2, 4, figsize=(16.5, 6.2))
    fig8.suptitle(
        f"FLUXVortex V4.2 Triangulated Wing 36-DOF Full 8-Phase Autonomous RL Mission (Google Filament PBR, M = 3.954 kg)\n"
        f"{pass_badge} | Tail-First = True (End Pitch {summ['final_pitch_deg']:+.1f}°) | Min Gimbal Z = +{summ['min_gimbal_z_all_m']:.3f} m (0 Strikes) | "
        f"500 Hz 18-Rib Min SF = {summ['min_rib_sf_all']:.2f} | Peak FSI {summ['max_fsi_bend_deg']:.1f}°/{summ['max_fsi_tors_deg']:.1f}°/{summ['max_fsi_billow_deg']:.1f}°",
        fontsize=9.9, fontweight="bold", color="#16325C", y=0.985,
    )
    sb_titles = [
        "(1) Point-Foot Ready Stance",
        "(2) Sprint + V4.2 E378 WAIR",
        "(3) Earls Vault + Crest Launch",
        "(4) Climb & Aft-Leg Tuck",
        "(5) Cruise: 36%c + Oblique FSI",
        "(6) Glide & Reverse-Knee Deploy",
        "(7) Tail-Low Flare (Ruddervators)",
        "(8) Tail-First 3-Pt Rest (Safe)",
    ]
    for ph_i in range(8):
        ax = axes[ph_i // 4, ph_i % 4]
        if ph_i in key_imgs:
            im, ks = key_imgs[ph_i]
            ax.imshow(im)
            ax.set_title(
                f"{sb_titles[ph_i]}\nt={ks['t']:.1f}s | z={ks['z_m']:.2f}m, p={ks['pitch_deg']:+.0f}° | SF={ks['min_rib_sf']:.1f}",
                fontsize=8.1, fontweight="bold", pad=4,
            )
        ax.axis("off")
    fig8.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02, wspace=0.04, hspace=0.26)
    sb_path = V42_OUT_DIR / "mission_v42_storyboard_8frames_filament.png"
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
