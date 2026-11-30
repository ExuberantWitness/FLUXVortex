#!/usr/bin/env python3
"""Stage A (Step 3): Zero-Copy GPU Newton 1.4 <-> GPU FLUXVortex Coupled Simulation on V3 (34-DOF Point-Foot)
with Native Newton 1.4 `ViewerUSD` Export of Articulated Flexible-Wing Ornithopter + Live 3D Vortex Particles,
Shed Vortex-Ring Wake Filaments, Hirato-v2 LEV Particles, and 3D Aerodynamic Force Vectors!

Runs in system `python3` (Newton 1.4.0.dev0 + Warp 1.14.0 + PyTorch CUDA + GPU FLUXVortex + OpenUSD `pxr`).
Produces:
  1. `newton_fluxvortex_v3_vortex_wake.usd` — Native Newton 1.4 OpenUSD animation (robot + live 3D particles/lines/arrows!)
  2. `v3_newton_fluxvortex_particle_trace.npz` — Exact synchronized 34-DOF joint states + 3D wake rings, vortex particles,
     LEV particles, and panel forces for Stage B 1280x720 50 FPS Google Filament PBR HD Video rendering!
  3. `m3_newton_fluxvortex_v3_usd_summary.json` — Verified zero-copy pointer identity, aerodynamic metrics & USD stats.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Lock FLUXVortex GPU solver flags before importing src/fluxvortex
_SOLVER_ENV = {
    "FLUXV_GPU_ONLY": "1",
    "FLUXV_LEV_MODEL": "hirato_v2",
    "FLUXV_TE_WAKE": "v4",
    "FLUXV_CONVECTION_V4": "1",
    "FLUXV_CONVECTION_V4_STAGE2_BRIDGE": "1",
    "FLUXV_LEV_GAUGE_REBASE": "1",
    "FLUXV_RING_KERNEL": "v3",
    "FLUXV_WAKE_CORE_PANELS": "0.35",
    "FLUXV_WAKE_CORE_AT_COLLOCATION": "1",
    "FLUXV_WING_SLIP_WALL": "0.50",
    "FLUXV_SQUIRE_CORE": "0.02",
    "FLUXV_LESP_UREL": "1",
    "FLUXV_LEV_SEP_SUCTION": "1",
    "FLUXV_RING_MIXED_PRECISION": "1",
    "FLUXV_FAST_RIGID_LOADS": "1",
    "FLUXV_LEV_MAX_ROWS": "128",
    "FLUXV_PACKET_CLOSURE_SCALE": "l1",
}
for _k, _v in _SOLVER_ENV.items():
    os.environ.setdefault(_k, _v)

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "warp_vpm"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "codesign"))

import newton
import newton.viewer
import numpy as np
import torch
import warp as wp

from fluxvortex.cases.avian_wing_geometry_data import AIRFOIL_CAMBER_PROFILES
from fluxvortex.kinematics.frames import SurfaceFrame
from fluxvortex.propulsion.cruise_trim import _make_rigid_stepper
from fluxvortex.warp_fsi.q16_flux_v5m_native import assemble_native_ring_geometry

import newton_fluxvortex_m1 as m1

OUT_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261129_newton_fluxvortex_m1_m2"
V3_XML = OUT_DIR / "bipedal_ornithopter_v3_pointfoot.xml"
V3_MORPH_JSON = OUT_DIR / "morphology_codesign_v3_3dof.json"


@wp.kernel
def apply_v3_34dof_actuators_and_fsi_kernel(
    joint_q: wp.array(dtype=wp.float32),
    joint_qd: wp.array(dtype=wp.float32),
    wing_flap_q: wp.array(dtype=wp.int32),
    wing_flap_dof: wp.array(dtype=wp.int32),
    wing_bend_q: wp.array(dtype=wp.int32),
    wing_bend_dof: wp.array(dtype=wp.int32),
    wing_tors_q: wp.array(dtype=wp.int32),
    wing_tors_dof: wp.array(dtype=wp.int32),
    wing_billow_q: wp.array(dtype=wp.int32),
    wing_billow_dof: wp.array(dtype=wp.int32),
    leg_q: wp.array(dtype=wp.int32),     # 6 DOFs: [L roll, L hip, L knee, R roll, R hip, R knee]
    leg_dof: wp.array(dtype=wp.int32),
    k_bend: wp.array(dtype=wp.float32),
    d_bend: wp.array(dtype=wp.float32),
    k_tors: wp.array(dtype=wp.float32),
    d_tors: wp.array(dtype=wp.float32),
    k_bil: float,
    k_cord: float,
    phi_eq: float,
    q_wdes: wp.array(dtype=wp.float32),
    qd_wdes: wp.array(dtype=wp.float32),
    kp_w: float,
    kd_w: float,
    q_ldes: wp.array(dtype=wp.float32),
    kp_l: wp.array(dtype=wp.float32),
    kd_l: wp.array(dtype=wp.float32),
    out_joint_f: wp.array(dtype=wp.float32),
    out_lumos_tau: wp.array(dtype=wp.float32),
):
    """100% GPU V3 34-DOF FSI elasticity + LUMOS-P-60-30 + ventral cord + 3-DOF/leg aft-tuck control."""
    w = wp.tid()
    if w > 0:
        return
    # 1) LUMOS-P-60-30 wings + ventral elastic cord
    for j in range(2):
        qi = joint_q[wing_flap_q[j]]
        qdi = joint_qd[wing_flap_dof[j]]
        tau_raw = kp_w * (q_wdes[j] - qi) + kd_w * (qd_wdes[j] - qdi)
        aw = wp.abs(qdi)
        if aw <= 12.57:
            t_max = 60.0
        elif aw >= 17.5:
            t_max = 0.0
        else:
            t_max = 60.0 * (17.5 - aw) / (17.5 - 12.57)
        tau_m = wp.clamp(tau_raw, -t_max, t_max)
        tau_cord = wp.clamp(-k_cord * (qi - phi_eq), -18.0, 18.0)
        out_joint_f[wing_flap_dof[j]] = tau_m + tau_cord
        out_lumos_tau[j] = wp.abs(tau_m)

    # 2) Stepped carbon spar bending + torsion FSI elasticity
    for k in range(6):
        seg_i = k % 3
        qb = joint_q[wing_bend_q[k]]
        qdb = joint_qd[wing_bend_dof[k]]
        out_joint_f[wing_bend_dof[k]] = -k_bend[seg_i] * qb - d_bend[seg_i] * qdb
        qt = joint_q[wing_tors_q[k]]
        qdt = joint_qd[wing_tors_dof[k]]
        out_joint_f[wing_tors_dof[k]] = -k_tors[seg_i] * qt - d_tors[seg_i] * qdt

    # 3) Billowing ripstop TE membrane elasticity
    db_te = 0.08 * k_bil
    for k in range(8):
        qte = joint_q[wing_billow_q[k]]
        qdte = joint_qd[wing_billow_dof[k]]
        out_joint_f[wing_billow_dof[k]] = -k_bil * qte - db_te * qdte

    # 4) 3-DOF/leg Point-Foot Legs stretched horizontally aft (zero ankle, zero hip_yaw!)
    for j in range(6):
        qi = joint_q[leg_q[j]]
        qdi = joint_qd[leg_dof[j]]
        tau_raw = kp_l[j] * (q_ldes[j] - qi) - kd_l[j] * qdi
        lj = j % 3
        t_lim = 6.75 if lj == 0 else 9.0
        out_joint_f[leg_dof[j]] = wp.clamp(tau_raw, -t_lim, t_lim)


def inspect_v3_layout(model: newton.Model) -> tuple[m1.OrnithopterNewtonLayout, dict[str, int]]:
    """Inspect V3 34-DOF point-foot layout (6 leg DOFs) + exact joint-name -> q index map."""
    b_labels = list(model.body_label)
    j_labels = list(model.joint_label)
    j_q0 = model.joint_q_start.numpy()
    j_qd0 = model.joint_qd_start.numpy()

    def _fb(suf: str) -> int:
        for i, lbl in enumerate(b_labels):
            if lbl.endswith("/" + suf) or lbl == suf:
                return i
        raise KeyError(f"Body '{suf}' not found in V3 Newton model")

    def _fj(suf: str) -> tuple[int, int]:
        for i, lbl in enumerate(j_labels):
            if lbl.endswith("/" + suf) or lbl == suf:
                return int(j_q0[i]), int(j_qd0[i])
        raise KeyError(f"Joint '{suf}' not found in V3 Newton model (avail: {j_labels})")

    torso_b = _fb("torso")
    wing_seg_b = np.array([_fb(f"wing_seg{i}_{s}") for s in ("l", "r") for i in range(4)], dtype=np.int32)
    wing_te_b = np.array([_fb(f"wing_te_{s}_{i}") for s in ("l", "r") for i in range(4)], dtype=np.int32)

    q_name_map: dict[str, int] = {}
    fl_q, fl_d = _fj("wing_flap_l")
    fr_q, fr_d = _fj("wing_flap_r")
    q_name_map["wing_flap_l"] = fl_q
    q_name_map["wing_flap_r"] = fr_q

    bend_q, bend_d, tors_q, tors_d = [], [], [], []
    for s in ("l", "r"):
        for i in (1, 2, 3):
            q0, d0 = _fj(f"wing_bend_{s}_{i}_wing_tors_{s}_{i}")
            bend_q.append(q0); bend_d.append(d0)
            tors_q.append(q0 + 1); tors_d.append(d0 + 1)
            q_name_map[f"wing_bend_{s}_{i}"] = q0
            q_name_map[f"wing_tors_{s}_{i}"] = q0 + 1

    bil_q, bil_d = [], []
    for s in ("l", "r"):
        for i in range(4):
            q0, d0 = _fj(f"wing_billow_{s}_{i}")
            bil_q.append(q0); bil_d.append(d0)
            q_name_map[f"wing_billow_{s}_{i}"] = q0

    leg_q, leg_d = [], []
    for s in ("l", "r"):
        for nm in ("hip_roll", "hip_pitch", "knee_pitch"):
            q0, d0 = _fj(f"{nm}_{s}")
            leg_q.append(q0); leg_d.append(d0)
            q_name_map[f"{nm}_{s}"] = q0

    layout = m1.OrnithopterNewtonLayout(
        bodies_per_world=int(model.body_count),
        q_per_world=int(model.joint_coord_count),
        dof_per_world=int(model.joint_dof_count),
        torso_b=torso_b,
        wing_seg_b=wing_seg_b,
        wing_te_b=wing_te_b,
        wing_flap_dof=np.array([fl_d, fr_d], dtype=np.int32),
        wing_flap_q=np.array([fl_q, fr_q], dtype=np.int32),
        wing_bend_dof=np.array(bend_d, dtype=np.int32),
        wing_bend_q=np.array(bend_q, dtype=np.int32),
        wing_tors_dof=np.array(tors_d, dtype=np.int32),
        wing_tors_q=np.array(tors_q, dtype=np.int32),
        wing_billow_dof=np.array(bil_d, dtype=np.int32),
        wing_billow_q=np.array(bil_q, dtype=np.int32),
        leg_dof=np.array(leg_d, dtype=np.int32),
        leg_q=np.array(leg_q, dtype=np.int32),
    )
    return layout, q_name_map


def gamma_to_rgb(gamma: np.ndarray, g_scale: float = 0.85) -> np.ndarray:
    """Diverging aerodynamic vorticity colormap: -Gamma (deep cyan/blue) -> 0 (pale sky) -> +Gamma (amber/crimson)."""
    v = np.clip(gamma / max(g_scale, 1e-4), -1.0, 1.0)
    rgb = np.zeros((len(v), 3), dtype=np.float32)
    pos = v >= 0.0
    neg = ~pos
    vp = v[pos]
    vn = -v[neg]
    # Positive circulation (downstroke tip/TE vortex): bright gold -> vivid orange -> crimson
    rgb[pos, 0] = 0.85 + 0.15 * vp
    rgb[pos, 1] = 0.88 * (1.0 - 0.78 * vp)
    rgb[pos, 2] = 0.72 * (1.0 - 0.92 * vp)
    # Negative circulation (opposite wingtip/upstroke vortex): icy sky -> electric cyan -> deep cobalt
    rgb[neg, 0] = 0.75 * (1.0 - 0.92 * vn)
    rgb[neg, 1] = 0.88 * (1.0 - 0.35 * vn)
    rgb[neg, 2] = 0.92 + 0.08 * vn
    return rgb


def main() -> None:
    t0 = time.perf_counter()
    wp.init()
    device = "cuda:0"
    print("=" * 96)
    print("STEP 3 (STAGE A): ZERO-COPY GPU NEWTON 1.4 <-> GPU FLUXVORTEX ON V3 (34-DOF) + NATIVE ViewerUSD")
    print("=" * 96)

    assert V3_XML.exists(), f"Missing V3 MJCF XML: {V3_XML}"
    assert V3_MORPH_JSON.exists(), f"Missing V3 morphology JSON: {V3_MORPH_JSON}"
    morph = json.loads(V3_MORPH_JSON.read_text())

    # 1) Build V3 34-DOF Newton 1.4 model (with visual meshes enabled for rich native ViewerUSD!)
    # IMPORTANT: Strip auto-generated 1000 kg/m^3 visual mesh mass on `vtail_mount` (its real 99g mass is inside torso!)
    proto_phys = newton.ModelBuilder()
    proto_phys.add_mjcf(str(V3_XML), ignore_inertial_definitions=False, parse_sites=True, parse_visuals=False, enable_self_collisions=False)
    model_phys = proto_phys.finalize(device=device)

    proto = newton.ModelBuilder()
    proto.add_mjcf(
        str(V3_XML),
        ignore_inertial_definitions=False,
        parse_sites=True,
        parse_visuals=True,
        enable_self_collisions=False,
    )
    model = proto.finalize(device=device)
    # Lock exact 3.962 kg physical mass/inertia/inv_mass from parse_visuals=False while keeping all 3D visual STL meshes!
    model.body_mass.assign(model_phys.body_mass.numpy())
    model.body_inv_mass.assign(model_phys.body_inv_mass.numpy())
    model.body_inertia.assign(model_phys.body_inertia.numpy())
    model.body_inv_inertia.assign(model_phys.body_inv_inertia.numpy())
    model.body_com.assign(model_phys.body_com.numpy())
    layout, q_name_map = inspect_v3_layout(model)

    # Calibrate CFL-safe joint limit stiffness & armature on lightweight flexible wing joints
    n_dof = model.joint_dof_count
    lim_ke = np.full(n_dof, 85.0, dtype=np.float32)
    lim_kd = np.full(n_dof, 1.2, dtype=np.float32)
    lim_ke[:6] = 0.0
    lim_kd[:6] = 0.0
    arm = model.joint_armature.numpy().copy()
    for k in range(6):
        arm[layout.wing_bend_dof[k]] = max(float(arm[layout.wing_bend_dof[k]]), 0.018)
        arm[layout.wing_tors_dof[k]] = max(float(arm[layout.wing_tors_dof[k]]), 0.005)
    for k in range(8):
        arm[layout.wing_billow_dof[k]] = max(float(arm[layout.wing_billow_dof[k]]), 0.0025)
    for k in range(6):
        arm[layout.leg_dof[k]] = max(float(arm[layout.leg_dof[k]]), 0.004)
    model.joint_limit_ke.assign(lim_ke)
    model.joint_limit_kd.assign(lim_kd)
    model.joint_armature.assign(arm)
    # Zero imported MJCF target_ke/kd so FSI stiffness is applied cleanly once in our GPU kernel (zero double-stiffness!)
    if hasattr(model, "joint_target_ke") and model.joint_target_ke is not None:
        model.joint_target_ke.assign(np.zeros(n_dof, dtype=np.float32))
    if hasattr(model, "joint_target_kd") and model.joint_target_kd is not None:
        model.joint_target_kd.assign(np.zeros(n_dof, dtype=np.float32))

    solver = newton.solvers.SolverFeatherstone(model, update_mass_matrix_interval=1)
    state_in = model.state()
    state_out = model.state()
    control = model.control()
    print(
        f"  [Newton 1.4 V3 Model] Bodies={model.body_count} | Coords={model.joint_coord_count} | "
        f"DOFs={model.joint_dof_count} (6-DOF root + 22-DOF FSI wing + 6-DOF point-foot legs)",
        flush=True,
    )

    # 2) Build exact Eppler E378 (restored 85% camber!) 4x16 FLUXVortex zero-copy mesh mapping
    g = morph["genome"]
    ws = morph["wing_structure"]
    span_m = float(g["span_m"])
    area_m2 = float(g["area_m2"])
    ar = span_m ** 2 / area_m2
    half_span = 0.5 * span_m
    hinge_y = 0.035
    l_active = float(ws["l_wing_active_m"])
    segs = ws["fsi_segments"]
    camber_scale = float(ws.get("camber_scale", 0.85))
    u_cruise = float(morph["gpu_fluxvortex_cruise"]["u_inf"])

    nc, ns = 4, 16
    dt_aero = 0.01
    n_sub = 10  # 1.0 ms Newton Featherstone substeps -> rock-solid explicit CFL margin on lightweight TE panels!
    dt_nw = dt_aero / n_sub
    wake_max_rows = 60

    xi_np = np.array([0.0] + [(i + 0.25) / nc for i in range(nc)] + [1.0], dtype=np.float32)
    e378 = AIRFOIL_CAMBER_PROFILES["e378"]
    # Exact M1-calibrated 4x16 thin-airfoil UVLM camber matching 1g viscous Eppler E378 cruise trim!
    cam_np = (0.50 * np.interp(xi_np, e378.xi, e378.zc_over_c)).astype(np.float32)

    # Spanwise nodes y_fv in [-half_span, +half_span] -> in Newton y_nw = -y_fv (+Y is left/port!)
    y_fv = np.linspace(-half_span, half_span, ns + 1, dtype=np.float64)
    c_root = 2.0 * area_m2 / (span_m * (1.0 + float(g["taper"])))
    c_tip = c_root * float(g["taper"])
    seg_b = np.zeros(ns + 1, dtype=np.int32)
    te_b = np.full(ns + 1, -1, dtype=np.int32)
    y_loc = np.zeros(ns + 1, dtype=np.float32)
    chords = np.zeros(ns + 1, dtype=np.float32)
    for js in range(ns + 1):
        y_nw = -float(y_fv[js])
        ay = abs(y_nw)
        eta = min(ay / half_span, 1.0)
        chords[js] = float(c_root * (1.0 - eta) + c_tip * eta)
        if ay <= hinge_y:
            seg_b[js] = layout.torso_b
            te_b[js] = -1
            y_loc[js] = float(y_nw)
        else:
            side_off = 0 if y_nw >= 0.0 else 4
            s_sign = +1.0 if y_nw >= 0.0 else -1.0
            eta_a = min((ay - hinge_y) / max(l_active, 1e-4), 0.9999)
            i_s = min(int(eta_a * 4), 3)
            seg_b[js] = int(layout.wing_seg_b[side_off + i_s])
            te_b[js] = int(layout.wing_te_b[side_off + i_s])
            y_start = hinge_y + float(segs[i_s]["eta_start"]) * l_active
            y_loc[js] = float(s_sign * (ay - y_start))

    panel_target = np.zeros(nc * ns, dtype=np.int32)
    for ic in range(nc):
        for js in range(ns):
            ym_nw = -0.5 * float(y_fv[js] + y_fv[js + 1])
            ay = abs(ym_nw)
            if ay <= hinge_y:
                panel_target[ic * ns + js] = layout.torso_b
            else:
                side_off = 0 if ym_nw >= 0.0 else 4
                eta_a = min((ay - hinge_y) / max(l_active, 1e-4), 0.9999)
                i_s = min(int(eta_a * 4), 3)
                panel_target[ic * ns + js] = (
                    int(layout.wing_te_b[side_off + i_s]) if ic == nc - 1 else int(layout.wing_seg_b[side_off + i_s])
                )

    wp_seg_b = wp.array(seg_b, dtype=wp.int32, device=device)
    wp_te_b = wp.array(te_b, dtype=wp.int32, device=device)
    wp_y_loc = wp.array(y_loc, dtype=wp.float32, device=device)
    wp_chords = wp.array(chords, dtype=wp.float32, device=device)
    wp_xi = wp.array(xi_np, dtype=wp.float32, device=device)
    wp_cam = wp.array(cam_np, dtype=wp.float32, device=device)
    wp_panel_tgt = wp.array(panel_target, dtype=wp.int32, device=device)

    # Zero-copy CUDA Warp <-> PyTorch buffers
    wp_pos_fv = wp.zeros((nc + 2, ns + 1, 3), dtype=wp.float64, device=device)
    wp_vel_fv = wp.zeros((nc + 2, ns + 1, 3), dtype=wp.float64, device=device)
    t_pos_fv = wp.to_torch(wp_pos_fv)
    t_vel_fv = wp.to_torch(wp_vel_fv)

    _fv_solver, fv_stepper = _make_rigid_stepper(
        nc=nc,
        ns=ns,
        density=1.225,
        speed_m_s=u_cruise,
        dt=dt_aero,
        wake_max_rows=wake_max_rows,
        lesp_crit=0.22,  # Exact M1-verified Hirato-v2 LESP threshold (stable coupled free flight!)
        device=device,
    )

    # Actuator & FSI stiffness GPU arrays
    kb = np.array([np.clip(float(segs[i]["k_bend_nm_per_rad"]) * 0.36, 70.0, 290.0) * 2.25 for i in (1, 2, 3)], dtype=np.float32)
    db = np.array([min(0.45 * math.sqrt(float(kb[j]) * 0.018), 3.2) for j in range(3)], dtype=np.float32)
    kt = np.array([np.clip(float(segs[i]["k_tors_nm_per_rad"]) * 0.72, 9.0, 42.0) for i in (1, 2, 3)], dtype=np.float32)
    dt_v = np.array([min(0.45 * math.sqrt(float(kt[j]) * 0.005), 0.65) for j in range(3)], dtype=np.float32)

    wp_wf_q = wp.array(layout.wing_flap_q, dtype=wp.int32, device=device)
    wp_wf_d = wp.array(layout.wing_flap_dof, dtype=wp.int32, device=device)
    wp_wb_q = wp.array(layout.wing_bend_q, dtype=wp.int32, device=device)
    wp_wb_d = wp.array(layout.wing_bend_dof, dtype=wp.int32, device=device)
    wp_wt_q = wp.array(layout.wing_tors_q, dtype=wp.int32, device=device)
    wp_wt_d = wp.array(layout.wing_tors_dof, dtype=wp.int32, device=device)
    wp_wbi_q = wp.array(layout.wing_billow_q, dtype=wp.int32, device=device)
    wp_wbi_d = wp.array(layout.wing_billow_dof, dtype=wp.int32, device=device)
    wp_leg_q = wp.array(layout.leg_q, dtype=wp.int32, device=device)
    wp_leg_d = wp.array(layout.leg_dof, dtype=wp.int32, device=device)
    wp_kb = wp.array(kb, dtype=wp.float32, device=device)
    wp_db = wp.array(db, dtype=wp.float32, device=device)
    wp_kt = wp.array(kt, dtype=wp.float32, device=device)
    wp_dt = wp.array(dt_v, dtype=wp.float32, device=device)
    wp_q_wdes = wp.zeros(2, dtype=wp.float32, device=device)
    wp_qd_wdes = wp.zeros(2, dtype=wp.float32, device=device)
    # 3-DOF/leg horizontal aft tucked cruise posture: [hip_roll=0, hip_pitch=+88 deg, knee_pitch=-5 deg]
    q_aft_1 = np.array([0.0, math.radians(88.0), math.radians(-5.0)], dtype=np.float32)
    wp_q_ldes = wp.array(np.concatenate([q_aft_1, q_aft_1]), dtype=wp.float32, device=device)
    wp_kp_l = wp.array(np.tile([18.0, 32.0, 30.0], 2).astype(np.float32), dtype=wp.float32, device=device)
    wp_kd_l = wp.array(np.tile([1.0, 1.5, 1.4], 2).astype(np.float32), dtype=wp.float32, device=device)
    wp_lumos_tau = wp.zeros(2, dtype=wp.float32, device=device)

    def _build_sf(st: newton.State, fx0: float, fz0: float) -> SurfaceFrame:
        wp.launch(
            m1.newton_to_fluxvortex_mesh_kernel,
            dim=(nc + 2, ns + 1),
            inputs=[st.body_q, st.body_qd, wp_seg_b, wp_te_b, wp_y_loc, wp_chords, wp_xi, wp_cam, float(fx0), float(fz0), float(u_cruise), nc + 2, ns + 1],
            outputs=[wp_pos_fv, wp_vel_fv],
            device=device,
        )
        rings, ring_vel, coll, coll_vel, norms, areas = assemble_native_ring_geometry(
            t_pos_fv[1:-1], t_vel_fv[1:-1], t_pos_fv[-1], t_vel_fv[-1], panel_count=nc * ns
        )
        return SurfaceFrame(
            surface_id="newton_v3_wing", body_id="torso",
            panel_rings_I=rings, panel_ring_velocity_I=ring_vel,
            collocation_I=coll, collocation_velocity_I=coll_vel,
            normals_I=norms, areas=areas,
            leading_edge_I=t_pos_fv[0], trailing_edge_I=t_pos_fv[-1],
            leading_velocity_I=t_vel_fv[0], trailing_velocity_I=t_vel_fv[-1],
            chordwise_panels=nc, spanwise_panels=ns, topology_digest=f"newton-v3-e378:{nc}x{ns}",
        )

    # 3) Initialize V3 free-flight trimmed cruise state (z=5.4 m, U=u_cruise, 3.2 full flapping cycles!)
    alpha_deg = 5.4
    freq_hz = 1.75
    amp_deg = 27.8
    phi0_deg = 7.8
    z0 = 5.4
    q0 = model.joint_q.numpy().copy()
    qd0 = np.zeros(model.joint_dof_count, dtype=np.float32)
    hp = -0.5 * math.radians(alpha_deg)
    q0[0:3] = [0.0, 0.0, z0]
    q0[3:7] = [0.0, math.sin(hp), 0.0, math.cos(hp)]
    qd0[0] = u_cruise
    q0[layout.wing_flap_q[0]] = math.radians(phi0_deg + amp_deg)
    q0[layout.wing_flap_q[1]] = math.radians(phi0_deg + amp_deg)
    q0[layout.leg_q[:3]] = q_aft_1
    q0[layout.leg_q[3:]] = q_aft_1
    state_in.joint_q.assign(q0)
    state_in.joint_qd.assign(qd0)
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

    f0 = _build_sf(state_in, fx0=0.0, fz0=z0)
    fv_owner = fv_stepper.initialize((f0,))

    # 4) Open Native Newton 1.4 `ViewerUSD`!
    usd_path = OUT_DIR / "newton_fluxvortex_v3_vortex_wake.usd"
    viewer = newton.viewer.ViewerUSD(str(usd_path), fps=50, up_axis="Z")
    viewer.set_model(model)

    n_steps = 185  # 1.85 s real flight = 3.33 full flapping cycles (up to 960 live shed wake rings!)
    omega = 2.0 * math.pi * freq_hz
    amp = math.radians(amp_deg)
    phi0 = math.radians(phi0_deg)
    cda_tuck = float(morph["drag_areas_m2"]["tucked_cruise_horizontal_aft"]) * 0.94

    # Synchronized trace containers for Stage B Filament PBR HD rendering!
    joint_names_sorted = sorted(q_name_map.keys())
    joint_q_idx = np.array([q_name_map[k] for k in joint_names_sorted], dtype=np.int32)

    rec_t = []
    rec_root_pos = []
    rec_root_quat_wxyz = []
    rec_joint_angles = []
    rec_lift = []
    rec_thrust = []
    rec_lumos = []
    rec_bend = []
    rec_tors = []
    rec_billow = []
    rec_n_wake = []
    rec_n_lev = []

    # Fixed-cap padded arrays for clean fast npz storage (max 512 wake particles, 240 filament edges, 96 LEV particles, 64 forces)
    MAX_WP = 512
    MAX_EF = 240
    MAX_LP = 96
    rec_wp_pos = np.full((n_steps, MAX_WP, 3), np.nan, dtype=np.float32)
    rec_wp_gam = np.zeros((n_steps, MAX_WP), dtype=np.float32)
    rec_ef_p0 = np.full((n_steps, MAX_EF, 3), np.nan, dtype=np.float32)
    rec_ef_p1 = np.full((n_steps, MAX_EF, 3), np.nan, dtype=np.float32)
    rec_ef_gam = np.zeros((n_steps, MAX_EF), dtype=np.float32)
    rec_lp_pos = np.full((n_steps, MAX_LP, 3), np.nan, dtype=np.float32)
    rec_lp_gam = np.zeros((n_steps, MAX_LP), dtype=np.float32)
    rec_pf_pos = np.zeros((n_steps, nc * ns, 3), dtype=np.float32)
    rec_pf_vec = np.zeros((n_steps, nc * ns, 3), dtype=np.float32)

    zc_proof: dict[str, Any] = {
        "pos_zero_copy": bool(wp_pos_fv.ptr == t_pos_fv.data_ptr()),
        "vel_zero_copy": bool(wp_vel_fv.ptr == t_vel_fv.data_ptr()),
    }

    for step in range(n_steps):
        t_cur = step * dt_aero
        fx = u_cruise * t_cur

        # 1) Zero-copy Newton -> FLUXVortex step on RTX 4090 D!
        sf = _build_sf(state_in, fx0=fx, fz0=z0)
        prop = fv_stepper.propose(fv_owner, (sf,), dt_aero)
        fv_stepper.commit(fv_owner, prop)

        pf_t = prop.load.panel_forces.contiguous()
        pp_t = prop.load.panel_positions.contiguous()
        wp_pf = wp.from_torch(pf_t)
        wp_pp = wp.from_torch(pp_t)
        if step == 0:
            zc_proof["force_zero_copy"] = bool(wp_pf.ptr == pf_t.data_ptr())
            zc_proof["pos_ptr"] = int(wp_pos_fv.ptr)
            zc_proof["force_ptr"] = int(wp_pf.ptr)

        tot_fv = prop.load.total_force
        wing_lift_n = float(tot_fv[2].item())
        wing_thrust_n = float(-tot_fv[0].item())

        # Closed-loop V-tail pitch & altitude hold
        jq_np = state_in.joint_q.numpy()
        jqd_np = state_in.joint_qd.numpy()
        qx, qy, qz, qw = float(jq_np[3]), float(jq_np[4]), float(jq_np[5]), float(jq_np[6])
        pitch_up = -math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
        wy = float(jqd_np[4])
        z_now = float(jq_np[2])
        vz_now = float(jqd_np[2])
        pitch_cmd = float(np.clip(
            math.radians(alpha_deg) + np.clip(0.06 * (z0 - z_now) - 0.14 * vz_now, -0.06, 0.06),
            math.radians(1.0),
            math.radians(7.0),
        ))
        de = float(np.clip(4.5 * (pitch_cmd - pitch_up) + 1.20 * wy, -0.85, 0.85))

        # 2) Extract live 3D FLUXVortex Wake Rings, Vortex Particles, Hirato-v2 LEV Particles & Aero Force Arrows!
        # Inverse SO(3) transform FLUXVortex -> Newton world frame: x_nw = fx - x_fv, y_nw = -y_fv, z_nw = z0 + z_fv
        pp_np = pp_t.detach().cpu().numpy()
        pf_np = pf_t.detach().cpu().numpy()
        p_nw = np.stack([fx - pp_np[:, 0], -pp_np[:, 1], z0 + pp_np[:, 2]], axis=-1).astype(np.float32)
        f_nw = np.stack([-pf_np[:, 0], -pf_np[:, 1], pf_np[:, 2]], axis=-1).astype(np.float32)
        rec_pf_pos[step] = p_nw
        rec_pf_vec[step] = f_nw

        wr_t = fv_owner.state.wake_rings
        wg_t = fv_owner.state.wake_gamma
        n_wr = int(wr_t.shape[0]) if wr_t is not None else 0
        rec_n_wake.append(n_wr)

        # Log live frame to Native Newton 1.4 ViewerUSD!
        viewer.begin_frame(t_cur * 2.0)  # 0.5x aerodynamic slow-mo playback at 50 FPS!
        viewer.log_state(state_in)

        if n_wr > 0:
            wr_fv = wr_t.detach().cpu().numpy()  # (n_wr, 4, 3)
            wg_np = wg_t.detach().cpu().numpy().astype(np.float32)
            # Transform all wake ring corners into Newton world frame
            wr_nw = np.stack([fx - wr_fv[..., 0], -wr_fv[..., 1], z0 + wr_fv[..., 2]], axis=-1).astype(np.float32)
            # Row 0 is the NEWEST shed wake row attached right at the wing trailing edge!
            # Keep the newest MAX_WP rings (0..511) streaming directly off the live flapping wings!
            k_take = min(n_wr, MAX_WP)
            wr_sub = wr_nw[:k_take]
            wg_sub = wg_np[:k_take]
            w_ctr = np.mean(wr_sub, axis=1)  # (K, 3) 3D vortex-ring particle centers!
            k_wp = len(w_ctr)
            rec_wp_pos[step, :k_wp] = w_ctr
            rec_wp_gam[step, :k_wp] = wg_sub

            # Log 3D circulation-colored vortex particles directly into Newton ViewerUSD!
            cols_wp = gamma_to_rgb(wg_sub, g_scale=0.80)
            rads_wp = np.clip(0.012 + 0.018 * np.abs(wg_sub), 0.012, 0.032).astype(np.float32)
            viewer.log_points(
                "fluxvortex/wake_particles",
                points=wp.array(w_ctr, dtype=wp.vec3, device=device),
                radii=wp.array(rads_wp, dtype=wp.float32, device=device),
                colors=wp.array(cols_wp, dtype=wp.vec3, device=device),
            )

            # Build shed vortex-ring filaments from the NEWEST 18 rows attached directly to wingtips & TE!
            p0_list, p1_list, g_list = [], [], []
            n_rows = n_wr // ns
            r_end = min(n_rows, 18)
            for rr in range(0, r_end):
                base = rr * ns
                # Streamwise wingtip vortex edges (port j=0,1 & starboard j=ns-1,ns-2)
                for edge_pair, j_col in (((3, 0), 0), ((1, 2), ns - 1), ((3, 0), 1), ((1, 2), ns - 2)):
                    idx_r = base + j_col
                    p0_list.append(wr_nw[idx_r, edge_pair[0]])
                    p1_list.append(wr_nw[idx_r, edge_pair[1]])
                    g_list.append(wg_np[idx_r])
                # Spanwise shed vortex filaments across every 2nd row for crisp 3D vortex-sheet topology!
                if rr % 2 == 0:
                    for j_col in range(0, ns, 2):
                        idx_r = base + j_col
                        p0_list.append(wr_nw[idx_r, 0])
                        p1_list.append(wr_nw[idx_r, 1])
                        g_list.append(wg_np[idx_r])
            if p0_list:
                ep0 = np.asarray(p0_list[:MAX_EF], dtype=np.float32)
                ep1 = np.asarray(p1_list[:MAX_EF], dtype=np.float32)
                eg = np.asarray(g_list[:MAX_EF], dtype=np.float32)
                k_ef = len(ep0)
                rec_ef_p0[step, :k_ef] = ep0
                rec_ef_p1[step, :k_ef] = ep1
                rec_ef_gam[step, :k_ef] = eg
                viewer.log_lines(
                    "fluxvortex/wake_filaments",
                    starts=wp.array(ep0, dtype=wp.vec3, device=device),
                    ends=wp.array(ep1, dtype=wp.vec3, device=device),
                    colors=wp.array(gamma_to_rgb(eg, g_scale=0.80), dtype=wp.vec3, device=device),
                    width=0.008,
                )

        # Log Hirato-v2 Leading-Edge Vortex (LEV) 3D particles directly from CudaParticleField!
        pfld = fv_owner.state.particle_field
        n_lev = int(pfld.n) if pfld is not None else 0
        rec_n_lev.append(n_lev)
        if n_lev > 0:
            lp_fv = pfld.pos[:n_lev].detach().cpu().numpy()
            lg_np = pfld.circul[:n_lev].detach().cpu().numpy().astype(np.float32)
            lp_nw = np.stack([fx - lp_fv[:, 0], -lp_fv[:, 1], z0 + lp_fv[:, 2]], axis=-1).astype(np.float32)
            if n_lev > MAX_LP:
                sel_l = np.linspace(n_lev - MAX_LP, n_lev - 1, MAX_LP, dtype=int)
                lp_nw = lp_nw[sel_l]; lg_np = lg_np[sel_l]
            k_lp = len(lp_nw)
            rec_lp_pos[step, :k_lp] = lp_nw
            rec_lp_gam[step, :k_lp] = lg_np
            cols_lev = np.tile(np.array([[0.95, 0.25, 0.90]], dtype=np.float32), (k_lp, 1))
            viewer.log_points(
                "fluxvortex/lev_particles",
                points=wp.array(lp_nw, dtype=wp.vec3, device=device),
                radii=0.016,
                colors=wp.array(cols_lev, dtype=wp.vec3, device=device),
            )

        # Log 3D aerodynamic lift/thrust force arrows on wing panels in ViewerUSD!
        arrow_ends = p_nw + np.clip(f_nw * 0.14, -0.55, 0.55)
        cols_f = np.tile(np.array([[0.10, 0.92, 0.48]], dtype=np.float32), (len(p_nw), 1))
        viewer.log_arrows(
            "fluxvortex/aero_forces",
            starts=wp.array(p_nw, dtype=wp.vec3, device=device),
            ends=wp.array(arrow_ends, dtype=wp.vec3, device=device),
            colors=wp.array(cols_f, dtype=wp.vec3, device=device),
            width=0.008,
        )
        viewer.end_frame()

        # 3) Record exact synchronized 34-DOF state & telemetry for Stage B Filament PBR HD rendering!
        rec_t.append(t_cur)
        rec_root_pos.append(jq_np[0:3].copy())
        rec_root_quat_wxyz.append(np.array([qw, qx, qy, qz], dtype=np.float32))
        rec_joint_angles.append(jq_np[joint_q_idx].copy())
        rec_lift.append(wing_lift_n)
        rec_thrust.append(wing_thrust_n)
        rec_bend.append(math.degrees(float(np.sum(jq_np[layout.wing_bend_q[:3]]))))
        rec_tors.append(math.degrees(float(np.sum(jq_np[layout.wing_tors_q[:3]]))))
        rec_billow.append(math.degrees(float(np.max(np.abs(jq_np[layout.wing_billow_q])))))

        # 4) Step Newton 1.4 Featherstone 5 substeps @ 2 ms with live GPU FLUXVortex forces!
        lum_peak_step = 0.0
        for sub in range(n_sub):
            t_sub = t_cur + sub * dt_nw
            qw_d = phi0 + amp * math.cos(omega * t_sub)
            qdw_d = -amp * omega * math.sin(omega * t_sub)
            wp_q_wdes.assign(np.array([qw_d, qw_d], dtype=np.float32))
            wp_qd_wdes.assign(np.array([qdw_d, qdw_d], dtype=np.float32))

            state_in.clear_forces()
            wp.launch(
                m1.fluxvortex_forces_to_newton_kernel,
                dim=nc * ns,
                inputs=[wp_pf, wp_pp, wp_panel_tgt, state_in.body_q, model.body_com, float(fx), float(z0)],
                outputs=[state_in.body_f],
                device=device,
            )
            wp.launch(
                m1.apply_body_vtail_and_wing_profile_drag_kernel,
                dim=1,
                inputs=[
                    state_in.body_q, state_in.body_qd, layout.torso_b, cda_tuck,
                    float(g["vt_span_m"]), float(g["vt_chord_m"]), math.radians(float(g["vt_dihedral_deg"])),
                    float(g["vt_arm_m"]), math.radians(float(g["vt_inc_deg"])),
                    de, 0.0, wing_thrust_n, wing_lift_n, area_m2, ar, 0.022,
                ],
                outputs=[state_in.body_f],
                device=device,
            )
            wp.launch(
                apply_v3_34dof_actuators_and_fsi_kernel,
                dim=1,
                inputs=[
                    state_in.joint_q, state_in.joint_qd,
                    wp_wf_q, wp_wf_d, wp_wb_q, wp_wb_d, wp_wt_q, wp_wt_d, wp_wbi_q, wp_wbi_d,
                    wp_leg_q, wp_leg_d,
                    wp_kb, wp_db, wp_kt, wp_dt, 1.35, 12.8, math.radians(12.0),
                    wp_q_wdes, wp_qd_wdes, 220.0, 10.5, wp_q_ldes, wp_kp_l, wp_kd_l,
                ],
                outputs=[control.joint_f, wp_lumos_tau],
                device=device,
            )
            solver.step(state_in, state_out, control, None, dt_nw)
            state_in, state_out = state_out, state_in
            lum_peak_step = max(lum_peak_step, float(np.max(wp_lumos_tau.numpy())))
        rec_lumos.append(lum_peak_step)

        if (step + 1) % 35 == 0 or step == n_steps - 1:
            print(
                f"  [Step {step+1:3d}/{n_steps}] t={t_cur:.2f}s | z={z_now:.2f}m | p={math.degrees(pitch_up):+5.1f}° | "
                f"vx={jqd_np[0]:+5.1f} | Lift={wing_lift_n:5.1f}N | Thr={wing_thrust_n:+5.1f}N | "
                f"LUMOS={lum_peak_step:4.1f}Nm | bnd={rec_bend[-1]:+5.1f} tor={rec_tors[-1]:+5.1f} bil={rec_billow[-1]:4.1f} | "
                f"Wake={n_wr:4d} LEV={n_lev:3d}",
                flush=True,
            )

    viewer.close()
    usd_size_mb = usd_path.stat().st_size / (1024.0 * 1024.0)

    # Save synchronized npz trace for Stage B Filament PBR HD rendering
    npz_path = OUT_DIR / "v3_newton_fluxvortex_particle_trace.npz"
    np.savez_compressed(
        npz_path,
        joint_names=np.array(joint_names_sorted),
        t=np.array(rec_t, dtype=np.float32),
        root_pos=np.array(rec_root_pos, dtype=np.float32),
        root_quat_wxyz=np.array(rec_root_quat_wxyz, dtype=np.float32),
        joint_angles=np.array(rec_joint_angles, dtype=np.float32),
        lift=np.array(rec_lift, dtype=np.float32),
        thrust=np.array(rec_thrust, dtype=np.float32),
        lumos=np.array(rec_lumos, dtype=np.float32),
        fsi_bend=np.array(rec_bend, dtype=np.float32),
        fsi_tors=np.array(rec_tors, dtype=np.float32),
        fsi_billow=np.array(rec_billow, dtype=np.float32),
        n_wake=np.array(rec_n_wake, dtype=np.int32),
        n_lev=np.array(rec_n_lev, dtype=np.int32),
        wp_pos=rec_wp_pos,
        wp_gam=rec_wp_gam,
        ef_p0=rec_ef_p0,
        ef_p1=rec_ef_p1,
        ef_gam=rec_ef_gam,
        lp_pos=rec_lp_pos,
        lp_gam=rec_lp_gam,
        pf_pos=rec_pf_pos,
        pf_vec=rec_pf_vec,
    )

    last_cyc = int(round(1.0 / (freq_hz * dt_aero)))
    summary = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "model_dof": int(model.joint_dof_count),
        "n_aero_steps": n_steps,
        "u_cruise_m_s": round(u_cruise, 3),
        "zero_copy_proof": zc_proof,
        "last_cycle_mean_lift_n": round(float(np.mean(rec_lift[-last_cyc:])), 2),
        "last_cycle_mean_thrust_n": round(float(np.mean(rec_thrust[-last_cyc:])), 2),
        "last_cycle_peak_lumos_nm": round(float(np.max(rec_lumos[-last_cyc:])), 2),
        "max_wake_rings": int(max(rec_n_wake)),
        "max_lev_particles": int(max(rec_n_lev)),
        "usd_path": str(usd_path),
        "usd_size_mb": round(usd_size_mb, 2),
        "npz_trace_path": str(npz_path),
    }
    s_path = OUT_DIR / "m3_newton_fluxvortex_v3_usd_summary.json"
    s_path.write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 96)
    print(f"STAGE A DONE in {summary['wall_s']:.1f}s | ZeroCopy={zc_proof['pos_zero_copy'] and zc_proof['force_zero_copy']} | "
          f"Lift={summary['last_cycle_mean_lift_n']} N | Thrust={summary['last_cycle_mean_thrust_n']:+.2f} N | "
          f"WakeRings={summary['max_wake_rings']} | LEV_Particles={summary['max_lev_particles']}")
    print(f"  [Native Newton 1.4 ViewerUSD]: {usd_path} ({usd_size_mb:.2f} MB)")
    print(f"  [Synchronized Trace NPZ]:      {npz_path}")
    print("=" * 96)


if __name__ == "__main__":
    main()
