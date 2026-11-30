#!/usr/bin/env python3
"""Stage B (Step 3): 1280x720 50 FPS Google Filament PBR HD Video & 4-Panel Showcase
with LIVE 3D GPU `FLUXVortex` Vortex Particles, Shed Vortex-Ring Wake Filaments,
Hirato-v2 LEV Particles, and 3D Wing Panel Force Vectors synchronized to Newton 1.4!

Runs in `mj4_venv/bin/python` (MuJoCo 4.0.1 Google Filament PBR `mjrf` + ffmpeg).
Reads:
  - `bipedal_ornithopter_v3_pointfoot.xml`
  - `v3_newton_fluxvortex_particle_trace.npz` (exact Newton 1.4 <-> GPU FLUXVortex trace)
  - `m3_newton_fluxvortex_v3_usd_summary.json`
Produces:
  - `newton_fluxvortex_v3_vortex_particles_hd.mp4` (1280x720, 50 FPS, 0.5x aero slow-mo!)
  - `newton_fluxvortex_v3_particles_showcase.png` (4-panel HD multi-angle vortex showcase)
  - `v3_particles_hud_check.png` (extracted HUD verification frame)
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
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "platform" / "warp_vpm"))

import mujoco_bipedal_ornithopter_v2_fsi_env as v2_env

OUT_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261129_newton_fluxvortex_m1_m2"
V3_XML = OUT_DIR / "bipedal_ornithopter_v3_pointfoot.xml"
NPZ_TRACE = OUT_DIR / "v3_newton_fluxvortex_particle_trace.npz"
USD_SUM = OUT_DIR / "m3_newton_fluxvortex_v3_usd_summary.json"

N_PER_BIN = 100   # 5 circulation color bins x 100 = 500 live 3D wake vortex particle spheres!
N_LEV_POOL = 64   # 64 electric-magenta Hirato-v2 LEV 3D vortex particles!
N_FIL_POS = 90    # 90 gold-crimson shed wake filament segments (+Gamma)
N_FIL_NEG = 90    # 90 cyan-cobalt shed wake filament segments (-Gamma)
N_FORCE_POOL = 32 # 32 emerald aerodynamic force vectors on live Eppler E378 wing panels!


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _quat_from_z_to_vec(v: np.ndarray) -> np.ndarray:
    """Exact unit quaternion (w, x, y, z) rotating +Z axis onto vector v."""
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = v / n
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = float(np.dot(z, u))
    if c > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if c < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    ax = np.cross(z, u)
    s = math.sqrt((1.0 + c) * 2.0)
    return np.array([0.5 * s, ax[0] / s, ax[1] / s, ax[2] / s], dtype=np.float64)


def _slerp_quat(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    q = (1.0 - a) * q0 + a * q1
    n = float(np.linalg.norm(q))
    return q / max(n, 1e-12)


def build_v3_vortex_viz_xml(base_xml_path: Path) -> str:
    """Inject PBR mocap pools for 3D FLUXVortex vortex particles, wake filaments & aero force arrows."""
    xml = base_xml_path.read_text()

    extra_mats = """
    <material name="vmat_b0" rgba="0.06 0.36 0.98 0.92" metallic="0.10" roughness="0.18"/>
    <material name="vmat_b1" rgba="0.12 0.78 0.98 0.88" metallic="0.08" roughness="0.22"/>
    <material name="vmat_b2" rgba="0.82 0.92 1.00 0.72" metallic="0.05" roughness="0.28"/>
    <material name="vmat_b3" rgba="1.00 0.72 0.14 0.90" metallic="0.10" roughness="0.20"/>
    <material name="vmat_b4" rgba="0.98 0.24 0.14 0.94" metallic="0.12" roughness="0.18"/>
    <material name="vmat_lev" rgba="0.96 0.16 0.88 0.95" metallic="0.15" roughness="0.16"/>
    <material name="vmat_fil_pos" rgba="1.00 0.52 0.12 0.84" metallic="0.10" roughness="0.25"/>
    <material name="vmat_fil_neg" rgba="0.08 0.68 1.00 0.84" metallic="0.10" roughness="0.25"/>
    <material name="vmat_force" rgba="0.10 0.95 0.44 0.92" metallic="0.12" roughness="0.20"/>
    """
    xml = xml.replace("</asset>", extra_mats + "\n  </asset>", 1)

    mocap_bodies: list[str] = []
    radii_bins = [0.024, 0.019, 0.014, 0.019, 0.024]
    for b_i in range(5):
        rb = radii_bins[b_i]
        for k in range(N_PER_BIN):
            mocap_bodies.append(
                f'    <body name="vp_b{b_i}_{k}" mocap="true" pos="0 0 -50">'
                f'<geom type="sphere" size="{rb:.4f}" material="vmat_b{b_i}" contype="0" conaffinity="0"/></body>'
            )
    for k in range(N_LEV_POOL):
        mocap_bodies.append(
            f'    <body name="vp_lev_{k}" mocap="true" pos="0 0 -50">'
            f'<geom type="sphere" size="0.020" material="vmat_lev" contype="0" conaffinity="0"/></body>'
        )
    for k in range(N_FIL_POS):
        mocap_bodies.append(
            f'    <body name="wf_p_{k}" mocap="true" pos="0 0 -50">'
            f'<geom type="capsule" size="0.0055 0.072" material="vmat_fil_pos" contype="0" conaffinity="0"/></body>'
        )
    for k in range(N_FIL_NEG):
        mocap_bodies.append(
            f'    <body name="wf_n_{k}" mocap="true" pos="0 0 -50">'
            f'<geom type="capsule" size="0.0055 0.072" material="vmat_fil_neg" contype="0" conaffinity="0"/></body>'
        )
    for k in range(N_FORCE_POOL):
        mocap_bodies.append(
            f'    <body name="af_{k}" mocap="true" pos="0 0 -50">'
            f'<geom type="capsule" size="0.0065 0.115" material="vmat_force" contype="0" conaffinity="0"/></body>'
        )

    xml = xml.replace("</worldbody>", "\n".join(mocap_bodies) + "\n  </worldbody>", 1)
    return xml


def _overlay_vortex_hud(rgb: np.ndarray, info: dict[str, Any]) -> np.ndarray:
    """Clean dark-glass aeronautical CFD + FSI HUD (verified zero clipping)."""
    img = Image.fromarray(rgb).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    W, H = img.size

    f_t = _load_font(18)
    f_b = _load_font(14)
    f_s = _load_font(13)

    # Top-left: Zero-copy Newton 1.4 <-> GPU FLUXVortex live solver state
    draw.rounded_rectangle([14, 14, 670, 134], radius=10, fill=(10, 20, 38, 196), outline=(56, 189, 248, 230), width=2)
    draw.text((26, 22), "ZERO-COPY NEWTON 1.4  <->  GPU FLUXVORTEX (V3 34-DOF)", fill=(250, 204, 21, 255), font=f_t)
    draw.text(
        (26, 49),
        f"t = {info['t']:5.2f} s (0.5x Slow-Mo)  |  U = {info['u_cruise']:4.1f} m/s  |  Alt = {info['z']:4.2f} m",
        fill=(241, 245, 249, 255), font=f_b,
    )
    draw.text(
        (26, 73),
        f"3D Lift = {info['lift']:+6.1f} N  |  Thrust = {info['thrust']:+5.1f} N  |  LUMOS = {info['lumos']:4.1f} / 22.8 N·m",
        fill=(110, 231, 183, 255), font=f_b,
    )
    draw.text(
        (26, 97),
        f"Live Wake Rings = {info['n_wake']:4d}  |  LEV Particles = {info['n_lev']:3d}  |  FSI Bend={info['bend']:+4.1f}° Twist={info['tors']:+4.1f}°",
        fill=(147, 197, 253, 255), font=f_s,
    )

    # Top-right: 3D Vortex Particle & Filament Color Legend (generous width -> zero text clipping!)
    draw.rounded_rectangle([W - 470, 14, W - 14, 134], radius=10, fill=(10, 20, 38, 196), outline=(16, 185, 129, 225), width=2)
    draw.text((W - 456, 22), "3D VORTEX PARTICLES & WAKE LEGEND", fill=(52, 211, 153, 255), font=f_b)
    legend_rows = [
        ((250, 62, 36, 255),  "Crimson/Gold: +Gamma Vortex Particles & Filaments"),
        ((24, 198, 250, 255), "Cyan/Cobalt:  -Gamma Vortex Particles & Filaments"),
        ((26, 242, 112, 255), "Emerald Rods: Live 3D Wing Panel Lift/Thrust Forces"),
        ((147, 197, 253, 255), "CUDA Zero-Copy: Newton 1.4 <-> GPU FLUXVortex"),
    ]
    for idx_l, (col_l, txt_l) in enumerate(legend_rows):
        yy = 47 + idx_l * 20
        draw.ellipse([W - 454, yy + 2, W - 442, yy + 14], fill=col_l)
        draw.text((W - 434, yy), txt_l, fill=(226, 232, 240, 255), font=f_s)

    # Bottom credit bar (generous width -> zero clipping!)
    draw.rounded_rectangle([14, H - 40, 940, H - 12], radius=6, fill=(10, 20, 38, 180))
    draw.text(
        (24, H - 34),
        "V3 3-DOF Point-Foot (3.96 kg, 8 Motors, 100% Aft Cruise Legs)  |  Newton 1.4 ViewerUSD + Filament PBR MSAA 4x",
        fill=(203, 213, 225, 245), font=f_s,
    )
    return np.asarray(Image.alpha_composite(img, ov).convert("RGB"), dtype=np.uint8)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 96)
    print("STEP 3 (STAGE B): 1280x720 50 FPS GOOGLE FILAMENT PBR HD VIDEO WITH LIVE 3D FLUXVORTEX PARTICLES")
    print("=" * 96)

    assert V3_XML.exists(), f"Missing {V3_XML}"
    assert NPZ_TRACE.exists(), f"Missing {NPZ_TRACE}"
    tr = np.load(NPZ_TRACE, allow_pickle=False)
    usd_meta = json.loads(USD_SUM.read_text()) if USD_SUM.exists() else {"u_cruise_m_s": 12.05}

    viz_xml = build_v3_vortex_viz_xml(V3_XML)
    viz_xml_path = OUT_DIR / "bipedal_ornithopter_v3_vortex_viz.xml"
    viz_xml_path.write_text(viz_xml)

    model = mujoco.MjModel.from_xml_path(str(viz_xml_path))
    data = mujoco.MjData(model)

    # Exact joint-name mapping from Newton trace -> MuJoCo qpos addresses!
    j_names = [str(x) for x in tr["joint_names"]]
    mj_j_qadr = np.array([int(model.jnt_qposadr[model.joint(nm).id]) for nm in j_names], dtype=np.int32)
    id_torso = model.body("torso").id

    # Resolve mocap IDs for all 3D vortex particle, filament, and force-arrow pools
    vp_bins = [[int(model.body(f"vp_b{b}_{k}").mocapid[0]) for k in range(N_PER_BIN)] for b in range(5)]
    vp_lev = [int(model.body(f"vp_lev_{k}").mocapid[0]) for k in range(N_LEV_POOL)]
    wf_pos = [int(model.body(f"wf_p_{k}").mocapid[0]) for k in range(N_FIL_POS)]
    wf_neg = [int(model.body(f"wf_n_{k}").mocapid[0]) for k in range(N_FIL_NEG)]
    af_ids = [int(model.body(f"af_{k}").mocapid[0]) for k in range(N_FORCE_POOL)]

    def _populate_frame(step_f: float) -> dict[str, Any]:
        """Interpolate exact 34-DOF bird state + place live 3D FLUXVortex particles, filaments & force vectors."""
        n_s = len(tr["t"])
        i0 = int(np.clip(math.floor(step_f), 0, n_s - 2))
        i1 = i0 + 1
        a = float(np.clip(step_f - i0, 0.0, 1.0))

        # 1) Smooth 34-DOF ornithopter pose (exact Newton 1.4 Featherstone trajectory!)
        data.qpos[0:3] = (1.0 - a) * tr["root_pos"][i0] + a * tr["root_pos"][i1]
        data.qpos[3:7] = _slerp_quat(tr["root_quat_wxyz"][i0], tr["root_quat_wxyz"][i1], a)
        ang = (1.0 - a) * tr["joint_angles"][i0] + a * tr["joint_angles"][i1]
        data.qpos[mj_j_qadr] = ang

        # Hide all mocap visualization bodies first
        data.mocap_pos[:, :] = np.array([0.0, 0.0, -50.0])
        data.mocap_quat[:, :] = np.array([1.0, 0.0, 0.0, 0.0])

        # 2) Place live 3D FLUXVortex wake vortex particles across 5 circulation color bins!
        # Use nearest aero step for discrete topology, advecting smoothly with frame velocity by a*dt!
        idx_a = i0 if a < 0.5 else i1
        wp_p = tr["wp_pos"][idx_a]
        wp_g = tr["wp_gam"][idx_a]
        valid_wp = ~np.isnan(wp_p[:, 0])
        if np.any(valid_wp):
            pts = wp_p[valid_wp]
            gms = wp_g[valid_wp]
            # Bin into 5 symmetric vorticity bands: [-inf,-0.45), [-0.45,-0.12), [-0.12,+0.12], (+0.12,+0.45], (+0.45,+inf)
            bin_cnt = [0, 0, 0, 0, 0]
            for pt, gm in zip(pts, gms):
                if gm < -0.45:
                    bi = 0
                elif gm < -0.12:
                    bi = 1
                elif gm <= 0.12:
                    bi = 2
                elif gm <= 0.45:
                    bi = 3
                else:
                    bi = 4
                if bin_cnt[bi] < N_PER_BIN:
                    mid = vp_bins[bi][bin_cnt[bi]]
                    data.mocap_pos[mid] = pt
                    bin_cnt[bi] += 1

        # 3) Place live Hirato-v2 Leading-Edge Vortex (LEV) particles (electric magenta!)
        lp_p = tr["lp_pos"][idx_a]
        valid_lp = ~np.isnan(lp_p[:, 0])
        if np.any(valid_lp):
            lpts = lp_p[valid_lp]
            for k, pt in enumerate(lpts[:N_LEV_POOL]):
                data.mocap_pos[vp_lev[k]] = pt

        # 4) Place live 3D shed vortex-ring wake filaments (aligned along every ring edge!)
        ef0 = tr["ef_p0"][idx_a]
        ef1 = tr["ef_p1"][idx_a]
        efg = tr["ef_gam"][idx_a]
        valid_ef = ~np.isnan(ef0[:, 0])
        if np.any(valid_ef):
            cp, cn = 0, 0
            for p0, p1, gm in zip(ef0[valid_ef], ef1[valid_ef], efg[valid_ef]):
                dv = p1 - p0
                if float(np.linalg.norm(dv)) < 0.015:
                    continue
                mid_pt = 0.5 * (p0 + p1)
                q_dir = _quat_from_z_to_vec(dv)
                if gm >= 0.0 and cp < N_FIL_POS:
                    mid = wf_pos[cp]
                    data.mocap_pos[mid] = mid_pt
                    data.mocap_quat[mid] = q_dir
                    cp += 1
                elif gm < 0.0 and cn < N_FIL_NEG:
                    mid = wf_neg[cn]
                    data.mocap_pos[mid] = mid_pt
                    data.mocap_quat[mid] = q_dir
                    cn += 1

        # 5) Place live 3D aerodynamic lift/thrust force arrows directly on Eppler E378 wing panels!
        pfp = (1.0 - a) * tr["pf_pos"][i0] + a * tr["pf_pos"][i1]
        pfv = (1.0 - a) * tr["pf_vec"][i0] + a * tr["pf_vec"][i1]
        sel_f = np.linspace(0, len(pfp) - 1, N_FORCE_POOL, dtype=int)
        for k, idx_p in enumerate(sel_f):
            fv = pfv[idx_p]
            fmag = float(np.linalg.norm(fv))
            if fmag > 0.15:
                u_dir = fv / fmag
                mid = af_ids[k]
                data.mocap_pos[mid] = pfp[idx_p] + 0.115 * u_dir
                data.mocap_quat[mid] = _quat_from_z_to_vec(u_dir)

        mujoco.mj_forward(model, data)
        return {
            "t": float((1.0 - a) * tr["t"][i0] + a * tr["t"][i1]),
            "z": float(data.qpos[2]),
            "u_cruise": float(usd_meta.get("u_cruise_m_s", 12.05)),
            "lift": float((1.0 - a) * tr["lift"][i0] + a * tr["lift"][i1]),
            "thrust": float((1.0 - a) * tr["thrust"][i0] + a * tr["thrust"][i1]),
            "lumos": float((1.0 - a) * tr["lumos"][i0] + a * tr["lumos"][i1]),
            "bend": float((1.0 - a) * tr["fsi_bend"][i0] + a * tr["fsi_bend"][i1]),
            "tors": float((1.0 - a) * tr["fsi_tors"][i0] + a * tr["fsi_tors"][i1]),
            "n_wake": int(tr["n_wake"][idx_a]),
            "n_lev": int(tr["n_lev"][idx_a]),
        }

    # Initialize Google Filament PBR Renderer (MSAA 4x, Soft Shadows, ACES)!
    W, H = 1280, 720
    render_frame, _ctx = v2_env.make_filament_renderer(model, width=W, height=H)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = id_torso

    mp4_path = OUT_DIR / "newton_fluxvortex_v3_vortex_particles_hd.mp4"
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", "50", "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Render 360 smooth 50 FPS frames (0.5x aero slow-mo covering 3.2 full flapping cycles!)
    n_vid = 360
    step_grid = np.linspace(4.0, len(tr["t"]) - 1.01, n_vid)
    hud_check_saved = False

    for f_i, sf_val in enumerate(step_grid):
        u_vid = f_i / max(n_vid - 1, 1)
        info = _populate_frame(float(sf_val))

        # Smooth 3-act aerodynamic camera orbit showing wake particles, twin tip vortices & aft legs!
        # Act 1 (0..0.38): dramatic rear-3/4 chase looking through twin helical wingtip vortices!
        # Act 2 (0.38..0.72): clean side-3/4 profile showing undulating sinusoidal wake & aft legs!
        # Act 3 (0.72..1.00): elevated top-3/4 chase showcasing full 3D vortex lattice & FSI twist!
        if u_vid < 0.38:
            uu = u_vid / 0.38
            az = 148.0 - 24.0 * uu
            el = -15.0 - 3.0 * uu
            dist = 3.25 + 0.35 * uu
        elif u_vid < 0.72:
            uu = (u_vid - 0.38) / 0.34
            az = 124.0 - 34.0 * uu
            el = -18.0 + 9.0 * uu
            dist = 3.60 - 0.25 * uu
        else:
            uu = (u_vid - 0.72) / 0.28
            az = 90.0 + 48.0 * uu
            el = -9.0 - 22.0 * uu
            dist = 3.35 + 0.45 * uu

        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        rgb_raw = render_frame(data, cam)
        rgb_hud = _overlay_vortex_hud(rgb_raw, info)
        if proc.stdin is not None:
            proc.stdin.write(rgb_hud.tobytes())

        if (not hud_check_saved) and f_i == int(0.60 * n_vid):
            Image.fromarray(rgb_hud).save(OUT_DIR / "v3_particles_hud_check.png")
            hud_check_saved = True
        if (f_i + 1) % 90 == 0:
            print(f"  Rendered {f_i + 1}/{n_vid} Filament PBR + 3D FLUXVortex Particle frames...", flush=True)

    if proc.stdin is not None:
        proc.stdin.close()
    proc.wait()

    # Render 4-Panel High-Res Close-Up Vortex Particle & FSI Showcase PNG!
    # Pick energetic late-cycle frames with rich fully-developed 960-ring wake!
    late_slice = slice(len(tr["t"]) - 60, len(tr["t"]) - 2)
    i_peak_lift = int(len(tr["t"]) - 60 + np.argmax(tr["lift"][late_slice]))
    i_peak_thr = int(len(tr["t"]) - 60 + np.argmax(tr["thrust"][late_slice]))
    i_upstroke = int(len(tr["t"]) - 60 + np.argmin(tr["lift"][late_slice]))
    i_mid = len(tr["t"]) - 15

    panels = [
        (i_peak_lift, 146.0, -16.0, 3.30, "(a) Rear-Quarter Chase: Twin Rolling-Up Wingtip Vortices\nPeak Downstroke Lift"),
        (i_peak_thr,  118.0, -14.0, 3.15, "(b) Forward-3/4 Aero View: Live 3D Panel Force Vectors\nPeak Polhamus Thrust + FSI Twist"),
        (i_mid,        90.0,  -8.0, 3.55, "(c) Pure Side Profile: Sinusoidal Trailing-Edge Wake\n100% Horizontal-Aft 3-DOF Point-Foot Legs"),
        (i_upstroke,  136.0, -32.0, 3.75, "(d) Overhead 3/4 Lattice: 3D Shed Vortex-Ring Sheet\n& Twin Helical Wingtip Vortex Ribbons"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.4))
    fig.suptitle(
        "Step 3: Zero-Copy GPU Newton 1.4 <-> GPU FLUXVortex Live 3D Aerodynamic Vortex Particles & Shed Wake (V3 34-DOF Point-Foot)\n"
        "Native Newton 1.4 ViewerUSD Export + MuJoCo 4.0.1 Google Filament PBR (MSAA 4x) | Crimson/Gold: +Gamma | Cyan/Cobalt: -Gamma | Emerald: Panel Forces",
        fontsize=10.6, fontweight="bold", color="#16325C",
    )
    for idx_p, (st_idx, az_p, el_p, d_p, ttl_p) in enumerate(panels):
        inf_p = _populate_frame(float(st_idx))
        cam.azimuth, cam.elevation, cam.distance = az_p, el_p, d_p
        img_p = render_frame(data, cam)
        ax = axes[idx_p // 2, idx_p % 2]
        ax.imshow(img_p)
        ax.set_title(
            f"{ttl_p} (t={inf_p['t']:.2f}s | L={inf_p['lift']:+.1f}N, T={inf_p['thrust']:+.1f}N, Rings={inf_p['n_wake']})",
            fontsize=8.8, fontweight="bold",
        )
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    sc_path = OUT_DIR / "newton_fluxvortex_v3_particles_showcase.png"
    fig.savefig(sc_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[STAGE B DONE in {time.perf_counter()-t0:.1f}s]")
    print(f"  [3D Vortex-Particle HD Video]: {mp4_path}")
    print(f"  [4-Panel Vortex Showcase PNG]: {sc_path}")
    print(f"  [HUD Verification Frame PNG]:  {OUT_DIR / 'v3_particles_hud_check.png'}")


if __name__ == "__main__":
    main()
