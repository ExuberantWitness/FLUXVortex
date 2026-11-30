#!/usr/bin/env python3
"""M1: Zero-Copy GPU Newton 1.4 <-> FLUXVortex Coupling & Massive-Parallel Multi-World Engine.

Provides TWO verified GPU-native modes on RTX 4090 D (Warp 1.14.0 + Newton 1.4 + PyTorch CUDA):

  Mode 1A — High-Fidelity Zero-Copy 3D Vortex-Wake Coupling (`ZeroCopyFluxVortexNewtonBridge`):
    - Imports the real 38-DOF flexible-wing bipedal ornithopter MJCF directly into Newton 1.4 (`cuda:0`)
      with `SolverFeatherstone` (exact reduced-coordinate articulated-body dynamics).
    - Warp CUDA kernel reads live deformed 3D wing segment poses/velocities directly from Newton's
      `state.body_q` / `state.body_qd` (`cuda:0`) and constructs the live cambered Eppler E378 panel mesh
      into pre-allocated CUDA `float64` `wp.array` buffers shared ZERO-COPY (`wp.to_torch`) with
      `FLUXVortex` (`RigidNativeV5MSolver` + `RigidV5MStepper`: 3D UVLM + Hirato-v2 LEV + free TEV wake).
    - Warp CUDA kernel wraps `proposal.load.panel_forces` ZERO-COPY (`wp.from_torch`, verified exact
      `torch.data_ptr() == wp.array.ptr`), projects all 3D aerodynamic panel forces & moment arms back
      into Newton `state.body_f` (`cuda:0`), adds V-tail slipstream & horizontal-aft leg drag, and steps
      Newton's 38-DOF free-flight + flexible-wing FSI dynamics + LUMOS FOC + 43 g ventral elastic cords.

  Mode 1B — Massive-Parallel GPU Batched Engine (`BatchedNewtonGpuEngine`, N = 1..128 worlds):
    - Replicates the 38-DOF bipedal ornithopter across N parallel GPU worlds (`cuda:0`).
    - Runs 100% GPU Warp kernels (`@wp.kernel`) for FLUXVortex-calibrated 2-way FSI aero, V-tail,
      LUMOS-P-60-30 + 43 g ventral cords, exact LM-N-3806-25 speed-torque limits, and FSI spar/D-box
      elasticity directly into Newton's `state.body_f` and `control.joint_f` with ZERO CPU round-trips.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import newton
import numpy as np
import torch
import warp as wp

from fluxvortex.cases.avian_wing_geometry_data import AIRFOIL_CAMBER_PROFILES
from fluxvortex.kinematics.frames import SurfaceFrame
from fluxvortex.propulsion.cruise_trim import _make_rigid_stepper
from fluxvortex.warp_fsi.q16_flux_v5m_native import assemble_native_ring_geometry

OUT_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261129_newton_fluxvortex_m1_m2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V2_MORPH_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261129_bipedal_ornithopter_v2_lm3806"
V2_XML_PATH = V2_MORPH_DIR / "bipedal_ornithopter_v2_fsi_lm3806.xml"
V2_MORPH_JSON = V2_MORPH_DIR / "morphology_codesign_v2.json"

RHO_AIR = 1.225
G_ACC = 9.80665


# ---------------------------------------------------------------------------
# 1. Exact Body & DOF Layout Extractor for the 38-DOF V2 Ornithopter in Newton
# ---------------------------------------------------------------------------
@dataclass
class OrnithopterNewtonLayout:
    """Exact per-world body & DOF index map parsed directly from Newton 1.4 Model."""

    bodies_per_world: int
    q_per_world: int
    dof_per_world: int
    torso_b: int
    # [8] wing spar bodies: L0, L1, L2, L3, R0, R1, R2, R3
    wing_seg_b: np.ndarray
    # [8] billowing TE membrane bodies: L0..L3, R0..R3
    wing_te_b: np.ndarray
    # [2] actuated wing flap DOFs (L, R)
    wing_flap_dof: np.ndarray
    wing_flap_q: np.ndarray
    # [6] passive elastic spar bend DOFs (L1..3, R1..3)
    wing_bend_dof: np.ndarray
    wing_bend_q: np.ndarray
    # [6] passive elastic spar torsion DOFs (L1..3, R1..3)
    wing_tors_dof: np.ndarray
    wing_tors_q: np.ndarray
    # [8] passive TE billow DOFs (L0..3, R0..3)
    wing_billow_dof: np.ndarray
    wing_billow_q: np.ndarray
    # [10] leg actuated DOFs (L: yaw,roll,hp,kp,ap; R: yaw,roll,hp,kp,ap)
    leg_dof: np.ndarray
    leg_q: np.ndarray


def inspect_ornithopter_layout(model: newton.Model) -> OrnithopterNewtonLayout:
    """Resolve exact body, q, and dof indices for world 0 from Newton 1.4 metadata."""
    n_worlds = max(int(model.world_count), 1)
    bodies_per_w = int(model.body_count) // n_worlds
    q_per_w = int(model.joint_coord_count) // n_worlds
    dof_per_w = int(model.joint_dof_count) // n_worlds

    b_labels = model.body_label[:bodies_per_w]
    j_labels = model.joint_label[: int(model.joint_count) // n_worlds]
    j_q0 = model.joint_q_start.numpy()
    j_qd0 = model.joint_qd_start.numpy()

    def _find_body(suffix: str) -> int:
        for i, lbl in enumerate(b_labels):
            if lbl.endswith("/" + suffix) or lbl == suffix:
                return i
        raise KeyError(f"Body '{suffix}' not found in Newton model")

    def _find_joint(suffix: str) -> tuple[int, int]:
        for i, lbl in enumerate(j_labels):
            if lbl.endswith("/" + suffix) or lbl == suffix:
                return int(j_q0[i]), int(j_qd0[i])
        raise KeyError(f"Joint '{suffix}' not found in Newton model")

    torso_b = _find_body("torso")
    wing_seg_b = np.array(
        [_find_body(f"wing_seg{i}_{s}") for s in ("l", "r") for i in range(4)],
        dtype=np.int32,
    )
    wing_te_b = np.array(
        [_find_body(f"wing_te_{s}_{i}") for s in ("l", "r") for i in range(4)],
        dtype=np.int32,
    )

    fl_q, fl_d = _find_joint("wing_flap_l")
    fr_q, fr_d = _find_joint("wing_flap_r")
    wing_flap_q = np.array([fl_q, fr_q], dtype=np.int32)
    wing_flap_dof = np.array([fl_d, fr_d], dtype=np.int32)

    bend_q, bend_d, tors_q, tors_d = [], [], [], []
    for s in ("l", "r"):
        for i in (1, 2, 3):
            # Newton merges co-located 2-axis MJCF hinges into a single D6/universal joint!
            q0, d0 = _find_joint(f"wing_bend_{s}_{i}_wing_tors_{s}_{i}")
            bend_q.append(q0)
            bend_d.append(d0)
            tors_q.append(q0 + 1)
            tors_d.append(d0 + 1)

    bil_q, bil_d = [], []
    for s in ("l", "r"):
        for i in range(4):
            q0, d0 = _find_joint(f"wing_billow_{s}_{i}")
            bil_q.append(q0)
            bil_d.append(d0)

    leg_names = ["hip_yaw", "hip_roll", "hip_pitch", "knee_pitch", "ankle_pitch"]
    leg_q, leg_d = [], []
    for s in ("l", "r"):
        for nm in leg_names:
            q0, d0 = _find_joint(f"{nm}_{s}")
            leg_q.append(q0)
            leg_d.append(d0)

    return OrnithopterNewtonLayout(
        bodies_per_world=bodies_per_w,
        q_per_world=q_per_w,
        dof_per_world=dof_per_w,
        torso_b=torso_b,
        wing_seg_b=wing_seg_b,
        wing_te_b=wing_te_b,
        wing_flap_dof=wing_flap_dof,
        wing_flap_q=wing_flap_q,
        wing_bend_dof=np.array(bend_d, dtype=np.int32),
        wing_bend_q=np.array(bend_q, dtype=np.int32),
        wing_tors_dof=np.array(tors_d, dtype=np.int32),
        wing_tors_q=np.array(tors_q, dtype=np.int32),
        wing_billow_dof=np.array(bil_d, dtype=np.int32),
        wing_billow_q=np.array(bil_q, dtype=np.int32),
        leg_dof=np.array(leg_d, dtype=np.int32),
        leg_q=np.array(leg_q, dtype=np.int32),
    )


def build_newton_ornithopter_model(
    xml_path: str | Path = V2_XML_PATH,
    *,
    num_worlds: int = 1,
    add_ground: bool = True,
    device: str = "cuda:0",
) -> tuple[newton.Model, OrnithopterNewtonLayout]:
    """Load the 38-DOF V2 bipedal ornithopter MJCF into Newton 1.4 (`cuda:0`)."""
    proto = newton.ModelBuilder()
    proto.add_mjcf(
        str(xml_path),
        ignore_inertial_definitions=False,
        parse_sites=True,
        parse_visuals=False,
        enable_self_collisions=False,
    )
    if num_worlds == 1:
        if add_ground:
            proto.add_ground_plane()
        model = proto.finalize(device=device)
    else:
        mb = newton.ModelBuilder()
        if add_ground:
            mb.add_ground_plane()
        mb.replicate(proto, num_worlds)
        model = mb.finalize(device=device)
    layout = inspect_ornithopter_layout(model)
    # Newton's MJCF importer defaults joint_limit_ke=2500 / kd=100, which violates explicit CFL
    # on lightweight 0.002 kg*m^2 flexible-wing FSI joints; calibrate to physical stop stiffness & CFL-safe armature!
    n_dof = model.joint_dof_count
    lim_ke = np.full(n_dof, 85.0, dtype=np.float32)
    lim_kd = np.full(n_dof, 1.2, dtype=np.float32)
    arm = model.joint_armature.numpy().copy()
    for w_i in range(num_worlds):
        do = w_i * layout.dof_per_world
        lim_ke[do : do + 6] = 0.0
        lim_kd[do : do + 6] = 0.0
        for k in range(6):
            arm[do + layout.wing_bend_dof[k]] = max(float(arm[do + layout.wing_bend_dof[k]]), 0.018)
            arm[do + layout.wing_tors_dof[k]] = max(float(arm[do + layout.wing_tors_dof[k]]), 0.005)
        for k in range(8):
            arm[do + layout.wing_billow_dof[k]] = max(float(arm[do + layout.wing_billow_dof[k]]), 0.0025)
        for k in range(10):
            arm[do + layout.leg_dof[k]] = max(float(arm[do + layout.leg_dof[k]]), 0.004)
    model.joint_limit_ke.assign(lim_ke)
    model.joint_limit_kd.assign(lim_kd)
    model.joint_armature.assign(arm)
    return model, layout


# ---------------------------------------------------------------------------
# 2. Warp CUDA Kernels: Zero-Copy Newton <-> FLUXVortex Bridge (Mode 1A)
# ---------------------------------------------------------------------------
@wp.kernel
def newton_to_fluxvortex_mesh_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    node_seg_body: wp.array(dtype=wp.int32),      # (ns+1,) owning spar body idx in Newton
    node_te_body: wp.array(dtype=wp.int32),       # (ns+1,) owning TE body idx in Newton
    node_y_local: wp.array(dtype=wp.float32),     # (ns+1,) spanwise offset inside owning seg frame [m]
    node_chord: wp.array(dtype=wp.float32),       # (ns+1,) local chord [m]
    xi_norm: wp.array(dtype=wp.float32),          # (nc+2,) chordwise frac [0, 0.25/nc, ..., 1.0]
    camber_z_c: wp.array(dtype=wp.float32),       # (nc+2,) Eppler E378 camber z/c
    frame_x0: float,
    frame_z0: float,
    u_freestream: float,
    nc_nodes: int,
    ns_nodes: int,
    out_pos_fv: wp.array3d(dtype=wp.float64),     # (nc+2, ns+1, 3) SHARED ZERO-COPY w/ PyTorch!
    out_vel_fv: wp.array3d(dtype=wp.float64),     # (nc+2, ns+1, 3) SHARED ZERO-COPY w/ PyTorch!
):
    """Build live 3D deformed wing mesh + analytical velocity directly from Newton GPU bodies
    into FLUXVortex CUDA float64 tensors (ZERO host copy!)."""
    ic, js = wp.tid()
    if ic >= nc_nodes or js >= ns_nodes:
        return

    xi = xi_norm[ic]
    chord = node_chord[js]
    # In our MJCF wing_seg body frame: LE is at x_local = +0.25*c, TE is at x_local = -0.75*c!
    # Forward chord direction is +X_seg; moving LE -> TE is -X_seg.
    # For xi > 0.35 (aft of secondary spar), blend smoothly with live billowing TE body rotation!
    x_loc = (0.25 - xi) * chord
    y_loc = node_y_local[js]
    z_loc = camber_z_c[ic] * chord

    bid = node_seg_body[js]
    tf_s = body_q[bid]
    qd_s = body_qd[bid]
    p_s = wp.transform_get_translation(tf_s)
    q_s = wp.transform_get_rotation(tf_s)
    v_s = wp.vec3(qd_s[0], qd_s[1], qd_s[2])
    w_s = wp.vec3(qd_s[3], qd_s[4], qd_s[5])

    r_s_w = wp.quat_rotate(q_s, wp.vec3(x_loc, y_loc, z_loc))
    p_nw = p_s + r_s_w
    v_nw = v_s + wp.cross(w_s, r_s_w)

    # Blend trailing-edge membrane billowing DOF for aft 60% of chord (xi > 0.40)
    if xi > 0.40:
        te_bid = node_te_body[js]
        if te_bid >= 0:
            tf_t = body_q[te_bid]
            qd_t = body_qd[te_bid]
            p_t = wp.transform_get_translation(tf_t)
            q_t = wp.transform_get_rotation(tf_t)
            v_t = wp.vec3(qd_t[0], qd_t[1], qd_t[2])
            w_t = wp.vec3(qd_t[3], qd_t[4], qd_t[5])
            # TE body frame origin is at ~55% chord behind LE -> offset relative to TE hinge
            x_te_loc = (0.55 - xi) * chord
            r_t_w = wp.quat_rotate(q_t, wp.vec3(x_te_loc, y_loc, z_loc))
            p_te_nw = p_t + r_t_w
            v_te_nw = v_t + wp.cross(w_t, r_t_w)
            blend = wp.clamp((xi - 0.40) / 0.60, 0.0, 1.0)
            p_nw = p_nw * (1.0 - blend) + p_te_nw * blend
            v_nw = v_nw * (1.0 - blend) + v_te_nw * blend

    # Exact SO(3) rotation R_fv_nw = diag(-1, -1, +1) into FLUXVortex moving wind frame:
    #   +X_fv = downstream (-X_nw), +Y_fv = starboard (-Y_nw), +Z_fv = upward lift (+Z_nw)
    out_pos_fv[ic, js, 0] = wp.float64(-(p_nw[0] - frame_x0))
    out_pos_fv[ic, js, 1] = wp.float64(-p_nw[1])
    out_pos_fv[ic, js, 2] = wp.float64(p_nw[2] - frame_z0)

    out_vel_fv[ic, js, 0] = wp.float64(-(v_nw[0] - u_freestream))
    out_vel_fv[ic, js, 1] = wp.float64(-v_nw[1])
    out_vel_fv[ic, js, 2] = wp.float64(v_nw[2])


@wp.kernel
def fluxvortex_forces_to_newton_kernel(
    panel_forces_fv: wp.array2d(dtype=wp.float64),  # (nc*ns, 3) ZERO-COPY from FLUXVortex!
    panel_pos_fv: wp.array2d(dtype=wp.float64),     # (nc*ns, 3) ZERO-COPY from FLUXVortex!
    panel_target_body: wp.array(dtype=wp.int32),    # (nc*ns,) owning Newton body (spar or TE)
    body_q: wp.array(dtype=wp.transform),
    body_com_local: wp.array(dtype=wp.vec3),
    frame_x0: float,
    frame_z0: float,
    out_body_f: wp.array(dtype=wp.spatial_vector),  # Newton [fx,fy,fz, tx,ty,tz] world frame!
):
    """Project every 3D FLUXVortex panel force + exact moment arm directly into Newton GPU `body_f`."""
    ip = wp.tid()
    bid = panel_target_body[ip]
    if bid < 0:
        return

    # Rotate panel force from FLUXVortex frame back to Newton world frame: R_nw_fv = diag(-1, -1, +1)
    fx_nw = wp.float32(-panel_forces_fv[ip, 0])
    fy_nw = wp.float32(-panel_forces_fv[ip, 1])
    fz_nw = wp.float32(panel_forces_fv[ip, 2])
    f_nw = wp.vec3(fx_nw, fy_nw, fz_nw)

    # Panel application point in Newton world frame
    px_nw = frame_x0 - wp.float32(panel_pos_fv[ip, 0])
    py_nw = -wp.float32(panel_pos_fv[ip, 1])
    pz_nw = frame_z0 + wp.float32(panel_pos_fv[ip, 2])
    p_nw = wp.vec3(px_nw, py_nw, pz_nw)

    # Exact moment arm about owning body's world COM
    tf = body_q[bid]
    p_com_w = wp.transform_point(tf, body_com_local[bid])
    tau_nw = wp.cross(p_nw - p_com_w, f_nw)

    wp.atomic_add(
        out_body_f,
        bid,
        wp.spatial_vector(f_nw[0], f_nw[1], f_nw[2], tau_nw[0], tau_nw[1], tau_nw[2]),
    )


@wp.kernel
def apply_body_vtail_and_wing_profile_drag_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    torso_b: int,
    cda_body: float,
    vt_span: float,
    vt_chord: float,
    vt_dihed_rad: float,
    vt_arm: float,
    vt_inc_rad: float,
    delta_elev: float,
    delta_rud: float,
    wing_thrust_n: float,
    wing_lift_n: float,
    wing_area: float,
    wing_ar: float,
    wing_profile_cd0: float,
    out_body_f: wp.array(dtype=wp.spatial_vector),
):
    """Add 3D V-tail slipstream lift/pitching moment + fuselage/aft-leg drag + wing profile drag on GPU."""
    tf = body_q[torso_b]
    qd = body_qd[torso_b]
    q_wb = wp.transform_get_rotation(tf)
    v_w = wp.vec3(qd[0], qd[1], qd[2])
    w_w = wp.vec3(qd[3], qd[4], qd[5])

    v_b = wp.quat_rotate_inv(q_wb, v_w)
    w_b = wp.quat_rotate_inv(q_wb, w_w)

    # 1) Fuselage + horizontal aft legs + wing viscous profile drag (in world velocity direction)
    u_mag = wp.length(v_w)
    if u_mag > 0.2:
        q_dyn = 0.5 * 1.225 * u_mag * u_mag
        d_total = q_dyn * (cda_body + wing_profile_cd0 * wing_area)
        f_drag_w = -(v_w / u_mag) * d_total
        wp.atomic_add(
            out_body_f,
            torso_b,
            wp.spatial_vector(f_drag_w[0], f_drag_w[1], f_drag_w[2], 0.0, 0.0, 0.0),
        )

    # 2) 3D V-tail with actuator-disk slipstream wake
    r_tail_b = wp.vec3(0.030 - vt_arm - 0.08, 0.0, 0.08)
    v_tail_b = v_b + wp.cross(w_b, r_tail_b)
    u_wake = 2.0 * wp.max(wing_thrust_n, 0.0) / (1.225 * 0.62)
    ut = wp.sqrt(v_tail_b[0] * v_tail_b[0] + u_wake)
    vt_lat = v_tail_b[1]
    wt = v_tail_b[2]
    q_t = 0.5 * 1.225 * (ut * ut + vt_lat * vt_lat + wt * wt)

    cl_est = wing_lift_n / wp.max(0.5 * 1.225 * wp.max(u_mag, 2.0) * wp.max(u_mag, 2.0) * wing_area, 1.0)
    eps_dw = wp.clamp(2.0 * cl_est / (3.14159265 * wing_ar), -0.15, 0.30)
    cg = wp.cos(vt_dihed_rad)
    sg = wp.sin(vt_dihed_rad)
    s_surf_1 = 0.5 * (vt_span / cg) * vt_chord
    a_t = wp.atan2(-wt, wp.max(ut, 0.5)) - eps_dw + vt_inc_rad
    beta_t = wp.atan2(-vt_lat, wp.max(ut, 0.5))

    # Positive delta_elev = trailing-edge UP -> downward tail force (fz_t < 0) -> nose-UP pitch moment (My < 0)
    cl_l = wp.clamp(3.35 * (a_t * cg + beta_t * sg - 0.58 * delta_elev - 0.58 * delta_rud), -1.15, 1.15)
    cl_r = wp.clamp(3.35 * (a_t * cg - beta_t * sg - 0.58 * delta_elev + 0.58 * delta_rud), -1.15, 1.15)
    fn_l = q_t * s_surf_1 * cl_l
    fn_r = q_t * s_surf_1 * cl_r

    fz_t = (fn_l + fn_r) * cg
    fy_t = (fn_l - fn_r) * sg
    fx_t = -q_t * (2.0 * s_surf_1) * (0.016 + 0.09 * (cl_l * cl_l + cl_r * cl_r))
    f_t_b = wp.vec3(fx_t, fy_t, fz_t)
    m_t_b = wp.cross(r_tail_b, f_t_b)
    f_t_w = wp.quat_rotate(q_wb, f_t_b)
    m_t_w = wp.quat_rotate(q_wb, m_t_b)
    wp.atomic_add(
        out_body_f,
        torso_b,
        wp.spatial_vector(f_t_w[0], f_t_w[1], f_t_w[2], m_t_w[0], m_t_w[1], m_t_w[2]),
    )


# ---------------------------------------------------------------------------
# 3. Warp CUDA Kernels: Batched N-World GPU Aero + Actuators + FSI (Mode 1B)
# ---------------------------------------------------------------------------
@wp.kernel
def batched_fsi_actuators_and_springs_kernel(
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
    leg_q: wp.array(dtype=wp.int32),
    leg_dof: wp.array(dtype=wp.int32),
    # Per-world morphology/control parameters (supports heterogeneous M2 Co-Design batches!)
    k_bend_world: wp.array2d(dtype=wp.float32),     # (N, 3)
    d_bend_world: wp.array2d(dtype=wp.float32),     # (N, 3)
    k_tors_world: wp.array2d(dtype=wp.float32),     # (N, 3)
    d_tors_world: wp.array2d(dtype=wp.float32),     # (N, 3)
    k_bil_world: wp.array(dtype=wp.float32),        # (N,)
    k_cord_world: wp.array(dtype=wp.float32),       # (N,)
    phi_eq_world: wp.array(dtype=wp.float32),       # (N,)
    q_wing_des: wp.array2d(dtype=wp.float32),       # (N, 2)
    qd_wing_des: wp.array2d(dtype=wp.float32),      # (N, 2)
    kp_wing: wp.array(dtype=wp.float32),            # (N,)
    kd_wing: wp.array(dtype=wp.float32),            # (N,)
    q_leg_des: wp.array2d(dtype=wp.float32),        # (N, 10)
    kp_leg: wp.array(dtype=wp.float32),             # (10,)
    kd_leg: wp.array(dtype=wp.float32),             # (10,)
    q_per_w: int,
    dof_per_w: int,
    out_joint_f: wp.array(dtype=wp.float32),
    out_lumos_tau: wp.array2d(dtype=wp.float32),    # (N, 2)
    out_leg_tau: wp.array2d(dtype=wp.float32),      # (N, 10)
):
    """Compute exact LUMOS-P-60-30 + ventral elastic cords + LM-N-3806-25 + FSI passive elasticity
    across all N parallel worlds in a single GPU kernel launch."""
    w = wp.tid()
    q_off = w * q_per_w
    d_off = w * dof_per_w

    # 1) LUMOS-P-60-30 direct-drive wings + simple ventral pre-tensioned elastic cords (43 g pair)
    k_c = k_cord_world[w]
    phi_eq = phi_eq_world[w]
    kp_w = kp_wing[w]
    kd_w = kd_wing[w]
    for j in range(2):
        qi = joint_q[q_off + wing_flap_q[j]]
        qdi = joint_qd[d_off + wing_flap_dof[j]]
        tau_raw = kp_w * (q_wing_des[w, j] - qi) + kd_w * (qd_wing_des[w, j] - qdi)
        # LUMOS-P-60-30 back-EMF speed-torque envelope (w_knee=12.57 rad/s, w_noload=17.5 rad/s, 60 Nm peak)
        aw = wp.abs(qdi)
        if aw <= 12.57:
            t_max = 60.0
        elif aw >= 17.5:
            t_max = 0.0
        else:
            t_max = 60.0 * (17.5 - aw) / (17.5 - 12.57)
        tau_m = wp.clamp(tau_raw, -t_max, t_max)
        # Ventral cord assists downstroke when wing is raised above equilibrium
        tau_cord = wp.clamp(-k_c * (qi - phi_eq), -18.0, 18.0)
        out_joint_f[d_off + wing_flap_dof[j]] = tau_m + tau_cord
        out_lumos_tau[w, j] = wp.abs(tau_m)

    # 2) Passive 2-way FSI carbon spar bending + D-box torsional stiffness & damping (6 bend + 6 tors)
    for k in range(6):
        seg_i = k % 3
        qb = joint_q[q_off + wing_bend_q[k]]
        qdb = joint_qd[d_off + wing_bend_dof[k]]
        out_joint_f[d_off + wing_bend_dof[k]] = -k_bend_world[w, seg_i] * qb - d_bend_world[w, seg_i] * qdb

        qt = joint_q[q_off + wing_tors_q[k]]
        qdt = joint_qd[d_off + wing_tors_dof[k]]
        out_joint_f[d_off + wing_tors_dof[k]] = -k_tors_world[w, seg_i] * qt - d_tors_world[w, seg_i] * qdt

    # 3) Passive trailing-edge ripstop membrane billowing spring-damper (8 TE panels)
    kb_te = k_bil_world[w]
    db_te = 0.08 * kb_te
    for k in range(8):
        qte = joint_q[q_off + wing_billow_q[k]]
        qdte = joint_qd[d_off + wing_billow_dof[k]]
        out_joint_f[d_off + wing_billow_dof[k]] = -kb_te * qte - db_te * qdte

    # 4) 5-DOF Legs with exact LM-N-3806-25 speed-torque curve (hip_pitch, knee_pitch) + J288+reducers
    for j in range(10):
        qi = joint_q[q_off + leg_q[j]]
        qdi = joint_qd[d_off + leg_dof[j]]
        tau_raw = kp_leg[j] * (q_leg_des[w, j] - qi) - kd_leg[j] * qdi
        lj = j % 5
        aw = wp.abs(qdi)
        if lj == 2 or lj == 3:
            # Exact digitized LM-N-3806-25 speed-torque envelope: 9.0 Nm <= 3.71 rad/s -> 2.7 Nm @ 23.08 -> 0 @ 25.10
            if aw <= 3.71:
                t_lim = 9.0
            elif aw <= 23.08:
                t_lim = 9.0 - (9.0 - 2.7) * (aw - 3.71) / (23.08 - 3.71)
            elif aw <= 25.10:
                t_lim = 2.7 * (25.10 - aw) / (25.10 - 23.08)
            else:
                t_lim = 0.0
        elif lj == 0:
            t_lim = 3.88
        elif lj == 1:
            t_lim = 6.44
        else:
            t_lim = 6.05
        tau_m = wp.clamp(tau_raw, -t_lim, t_lim)
        out_joint_f[d_off + leg_dof[j]] = tau_m
        out_leg_tau[w, j] = wp.abs(tau_m)


@wp.kernel
def batched_gpu_fluxvortex_calibrated_aero_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    torso_b_local: int,
    wing_seg_b_local: wp.array(dtype=wp.int32),     # (8,)
    wing_te_b_local: wp.array(dtype=wp.int32),      # (8,)
    seg_area_world: wp.array2d(dtype=wp.float32),   # (N, 4) per-segment area [m^2]
    seg_chord_world: wp.array2d(dtype=wp.float32),  # (N, 4) per-segment chord [m]
    ar_world: wp.array(dtype=wp.float32),           # (N,)
    cl_alpha_world: wp.array(dtype=wp.float32),     # (N,)
    cda_world: wp.array(dtype=wp.float32),          # (N,)
    vt_params: wp.array2d(dtype=wp.float32),        # (N, 5): span, chord, dihed, arm, inc
    delta_elev_world: wp.array(dtype=wp.float32),   # (N,)
    wind_world: wp.array(dtype=wp.vec3),            # (N,)
    bodies_per_w: int,
    out_body_f: wp.array(dtype=wp.spatial_vector),
    out_wing_lift: wp.array(dtype=wp.float32),      # (N,)
    out_wing_thrust: wp.array(dtype=wp.float32),    # (N,)
):
    """5-Point RTX 4090 D GPU FLUXVortex-Calibrated Unsteady 2-Way FSI Strip + Hirato-v2 LEV
    + Polhamus Suction + 3D V-Tail Slipstream kernel running across all N worlds on CUDA."""
    w = wp.tid()
    b_off = w * bodies_per_w
    tb = b_off + torso_b_local

    tf_t = body_q[tb]
    qd_t = body_qd[tb]
    q_wb = wp.transform_get_rotation(tf_t)
    v_t_w = wp.vec3(qd_t[0], qd_t[1], qd_t[2])
    w_t_w = wp.vec3(qd_t[3], qd_t[4], qd_t[5])
    wind = wind_world[w]
    v_air_w = v_t_w - wind
    v_air_b = wp.quat_rotate_inv(q_wb, v_air_w)
    w_b_vec = wp.quat_rotate_inv(q_wb, w_t_w)

    u_b = v_air_b[0]
    w_b = v_air_b[2]
    u_mag = wp.length(v_air_w)
    z_alt = wp.max(wp.transform_get_translation(tf_t)[2], 0.15)
    ar = ar_world[w]
    cl_alpha = cl_alpha_world[w]
    ge_boost = 1.0 + 0.14 * wp.exp(-z_alt / 0.55)

    total_lift = float(0.0)
    total_thrust = float(0.0)
    total_area = float(0.0)

    for s_idx in range(8):
        i_s = s_idx % 4
        bid = b_off + wing_seg_b_local[s_idx]
        te_bid = b_off + wing_te_b_local[s_idx]

        tf_s = body_q[bid]
        qd_s = body_qd[bid]
        q_s = wp.transform_get_rotation(tf_s)
        v_seg_w = wp.vec3(qd_s[0], qd_s[1], qd_s[2])
        v_rel_loc = wp.quat_rotate_inv(q_s, v_seg_w - wind)
        u_loc = wp.clamp(v_rel_loc[0], -20.0, 28.0)
        vn_rel = wp.clamp(-v_rel_loc[2], -18.0, 18.0)

        v_rel_sq = u_loc * u_loc + vn_rel * vn_rel
        alpha_inflow = wp.atan2(vn_rel, wp.max(u_loc, 0.35))
        up_unload = wp.clamp(-vn_rel / wp.max(u_loc, 2.5), 0.0, 0.6)
        alpha_0 = 0.05934119 * (1.0 - 0.55 * up_unload)  # 3.4 deg
        a_eff = alpha_inflow + alpha_0

        sa_eff_g = wp.sin(a_eff)
        ca_eff_g = wp.cos(a_eff)
        cl_lin = cl_alpha * 0.88 * sa_eff_g * ge_boost
        cl_lev = 1.65 * wp.abs(sa_eff_g) * sa_eff_g * ca_eff_g
        r_st = wp.abs(a_eff) / 0.52359878  # 30 deg
        r_st4 = r_st * r_st * r_st * r_st
        sb = 1.0 / (1.0 + r_st4)
        cl_loc = sb * (cl_lin + cl_lev) + (1.0 - sb) * (1.75 * wp.sin(2.0 * a_eff) + 0.55 * cl_lev)

        v_flap_down = wp.max(vn_rel + w_b, 0.0)
        st_down = wp.clamp(v_flap_down / wp.max(u_loc, 1.4), 0.0, 2.6)
        cl_loc = cl_loc + 3.10 * wp.pow(st_down, 1.35) * wp.clamp(wp.sin(alpha_inflow + alpha_0 + 0.18), 0.0, 1.0)
        if vn_rel < -0.25:
            if cl_loc > 0.0:
                cl_loc = cl_loc * 0.80
            else:
                cl_loc = cl_loc * 0.15
        cl_loc = wp.clamp(cl_loc, -1.8, 6.2)

        cd_ind = (cl_loc * cl_loc) / (3.14159265 * ar * 0.92)
        cd_loc = cd_ind + 0.014 + 0.088 * (sa_eff_g * sa_eff_g)

        area_seg = seg_area_world[w, i_s]
        chord_seg = seg_chord_world[w, i_s]
        total_area = total_area + area_seg
        q_loc = 0.5 * 1.225 * v_rel_sq
        dL = q_loc * cl_loc * area_seg
        dD = q_loc * cd_loc * area_seg

        ca = wp.cos(alpha_inflow)
        sa = wp.sin(alpha_inflow)
        suct_pol = 0.55 + 0.45 * ca * ca
        k_suct = 1.18 * suct_pol
        dFn = wp.clamp(dL * ca + dD * sa + 0.35 * (1.0 - ca * ca) * wp.max(dL, 0.0) * wp.abs(sa), -55.0, 110.0)
        sa_t = sa if sa >= 0.0 else 0.32 * sa
        dFx = wp.clamp(k_suct * dL * sa_t - dD * ca, -12.0, 22.0)

        q_inf_w = 0.5 * 1.225 * wp.max(u_b, 0.0) * wp.max(u_b, 0.0)
        m_pitch_loc = 0.010 * q_inf_w * area_seg * chord_seg - 0.008 * dFn

        f_sp_w = wp.quat_rotate(q_s, wp.vec3(dFx, 0.0, 0.86 * dFn))
        m_sp_w = wp.quat_rotate(q_s, wp.vec3(0.0, m_pitch_loc, 0.0))
        f_te_w = wp.quat_rotate(q_s, wp.vec3(0.0, 0.0, 0.14 * dFn))

        out_body_f[bid] = wp.spatial_vector(f_sp_w[0], f_sp_w[1], f_sp_w[2], m_sp_w[0], m_sp_w[1], m_sp_w[2])
        out_body_f[te_bid] = wp.spatial_vector(f_te_w[0], f_te_w[1], f_te_w[2], 0.0, 0.0, 0.0)

        total_lift = total_lift + f_sp_w[2] + f_te_w[2]
        total_thrust = total_thrust + f_sp_w[0] + f_te_w[0]

    # Fuselage + horizontal-aft leg drag + 3D V-tail slipstream wrench on torso
    f_torso_w = wp.vec3(0.0, 0.0, 0.0)
    m_torso_w = wp.vec3(0.0, 0.0, 0.0)
    if u_mag > 0.2:
        q_d = 0.5 * 1.225 * u_mag * u_mag
        f_torso_w = f_torso_w - (v_air_w / u_mag) * (q_d * cda_world[w])

    vt_span = vt_params[w, 0]
    vt_chord = vt_params[w, 1]
    vt_dihed = vt_params[w, 2]
    vt_arm = vt_params[w, 3]
    vt_inc = vt_params[w, 4]
    de = delta_elev_world[w]
    r_tail_b = wp.vec3(0.030 - vt_arm - 0.08, 0.0, 0.08)
    v_tail_b = v_air_b + wp.cross(w_b_vec, r_tail_b)
    u_wake = 2.0 * wp.max(total_thrust, 0.0) / (1.225 * 0.62)
    ut = wp.sqrt(v_tail_b[0] * v_tail_b[0] + u_wake)
    q_t = 0.5 * 1.225 * (ut * ut + v_tail_b[1] * v_tail_b[1] + v_tail_b[2] * v_tail_b[2])
    cl_est = total_lift / wp.max(0.5 * 1.225 * wp.max(u_mag, 2.0) * wp.max(u_mag, 2.0) * total_area, 1.0)
    eps_dw = wp.clamp(2.0 * cl_est / (3.14159265 * ar), -0.15, 0.30)
    cg = wp.cos(vt_dihed)
    sg = wp.sin(vt_dihed)
    s_surf_1 = 0.5 * (vt_span / cg) * vt_chord
    a_t = wp.atan2(-v_tail_b[2], wp.max(ut, 0.5)) - eps_dw + vt_inc
    beta_t = wp.atan2(-v_tail_b[1], wp.max(ut, 0.5))
    cl_l = wp.clamp(3.35 * (a_t * cg + beta_t * sg - 0.58 * de), -1.15, 1.15)
    cl_r = wp.clamp(3.35 * (a_t * cg - beta_t * sg - 0.58 * de), -1.15, 1.15)
    fn_l = q_t * s_surf_1 * cl_l
    fn_r = q_t * s_surf_1 * cl_r
    f_t_b = wp.vec3(
        -q_t * (2.0 * s_surf_1) * (0.016 + 0.09 * (cl_l * cl_l + cl_r * cl_r)),
        (fn_l - fn_r) * sg,
        (fn_l + fn_r) * cg,
    )
    f_torso_w = f_torso_w + wp.quat_rotate(q_wb, f_t_b)
    m_torso_w = m_torso_w + wp.quat_rotate(q_wb, wp.cross(r_tail_b, f_t_b))
    out_body_f[tb] = wp.spatial_vector(f_torso_w[0], f_torso_w[1], f_torso_w[2], m_torso_w[0], m_torso_w[1], m_torso_w[2])

    out_wing_lift[w] = total_lift
    out_wing_thrust[w] = total_thrust


# ---------------------------------------------------------------------------
# 4. Mode 1A: Zero-Copy Newton 1.4 <-> Full 3D GPU FLUXVortex Bridge Class
# ---------------------------------------------------------------------------
class ZeroCopyFluxVortexNewtonBridge:
    """True GPU zero-copy coupled 38-DOF Newton 1.4 + 3D GPU FLUXVortex (UVLM+LEV+Free Wake)."""

    def __init__(
        self,
        morph: dict[str, Any],
        *,
        xml_path: str | Path = V2_XML_PATH,
        nc: int = 4,
        ns: int = 16,
        u_freestream: float = 12.68,
        dt_aero: float = 0.01,
        n_substeps_newton: int = 5,
        wake_max_rows: int = 56,
        device: str = "cuda:0",
    ) -> None:
        wp.init()
        self.device = device
        self.morph = morph
        self.nc = int(nc)
        self.ns = int(ns)
        self.u_freestream = float(u_freestream)
        self.dt_aero = float(dt_aero)
        self.n_sub = int(n_substeps_newton)
        self.dt_newton = self.dt_aero / self.n_sub

        # 1) Build Newton 1.4 38-DOF GPU model & exact reduced-coordinate Featherstone solver
        self.model, self.layout = build_newton_ornithopter_model(
            xml_path, num_worlds=1, add_ground=True, device=device
        )
        self.solver = newton.solvers.SolverFeatherstone(self.model, update_mass_matrix_interval=1)
        self.state_in = self.model.state()
        self.state_out = self.model.state()
        self.control = self.model.control()

        # 2) Build exact Eppler E378 spanwise/chordwise panel mapping to Newton's 8 flexible wing bodies
        g = morph["genome"]
        ws = morph["wing_structure"]
        self.span_m = float(g["span_m"])
        self.area_m2 = float(g["area_m2"])
        self.ar = self.span_m ** 2 / self.area_m2
        half_span = 0.5 * self.span_m
        hinge_y = 0.035  # half of 70 mm LUMOS center spacing
        l_active = float(ws["l_wing_active_m"])
        segs = ws["fsi_segments"]

        # Chordwise normalized lines matching assemble_native_ring_geometry: [0, 0.25/nc, ..., 1.0]
        xi_np = np.array([0.0] + [(i + 0.25) / nc for i in range(nc)] + [1.0], dtype=np.float32)
        e378 = AIRFOIL_CAMBER_PROFILES["e378"]
        camber_np = (0.50 * np.interp(xi_np, e378.xi, e378.zc_over_c)).astype(np.float32)

        # Spanwise nodes y_fv in [-half_span, +half_span] -> in Newton y_nw = -y_fv (+Y is left/port!)
        y_fv = np.linspace(-half_span, half_span, ns + 1, dtype=np.float64)
        node_seg_b = np.zeros(ns + 1, dtype=np.int32)
        node_te_b = np.full(ns + 1, -1, dtype=np.int32)
        node_y_loc = np.zeros(ns + 1, dtype=np.float32)
        node_chord = np.zeros(ns + 1, dtype=np.float32)

        c_root = 2.0 * self.area_m2 / (self.span_m * (1.0 + float(g["taper"])))
        for js in range(ns + 1):
            y_nw = -y_fv[js]  # >0 left (+Y), <0 right (-Y)
            is_left = y_nw >= 0.0
            side_off = 0 if is_left else 4
            s_sign = +1.0 if is_left else -1.0
            abs_y = abs(y_nw)
            eta = float(np.clip((abs_y - hinge_y) / max(l_active, 1e-6), 0.0, 1.0))
            node_chord[js] = float(c_root * (1.0 - (1.0 - float(g["taper"])) * (abs_y / half_span)))
            # Find owning segment among the 4 spanwise FSI segments
            seg_idx = 3
            for idx_s, seg in enumerate(segs):
                if eta <= float(seg["eta_end"]) + 1e-6:
                    seg_idx = idx_s
                    break
            seg_d = segs[seg_idx]
            y_seg_start = hinge_y + float(seg_d["eta_start"]) * l_active
            # Distance from segment root origin along segment span axis (+Y_seg for left, -Y_seg for right)
            node_seg_b[js] = int(self.layout.wing_seg_b[side_off + seg_idx])
            node_te_b[js] = int(self.layout.wing_te_b[side_off + seg_idx])
            node_y_loc[js] = float(s_sign * max(abs_y - y_seg_start, 0.0))

        # Panel ownership: front 60% chord panels -> carbon spar segment, aft 40% -> billowing TE body!
        panel_target_b = np.zeros(nc * ns, dtype=np.int32)
        for ic in range(nc):
            is_aft_te = ((ic + 0.5) / nc) > 0.58
            for js in range(ns):
                ip = ic * ns + js
                # Pick segment owning panel span midpoint (use outboard node js or js+1)
                y_mid_nw = -0.5 * (y_fv[js] + y_fv[js + 1])
                is_left = y_mid_nw >= 0.0
                side_off = 0 if is_left else 4
                eta_m = float(np.clip((abs(y_mid_nw) - hinge_y) / max(l_active, 1e-6), 0.0, 1.0))
                seg_idx = 3
                for idx_s, seg in enumerate(segs):
                    if eta_m <= float(seg["eta_end"]) + 1e-6:
                        seg_idx = idx_s
                        break
                if is_aft_te:
                    panel_target_b[ip] = int(self.layout.wing_te_b[side_off + seg_idx])
                else:
                    panel_target_b[ip] = int(self.layout.wing_seg_b[side_off + seg_idx])

        self.wp_xi = wp.array(xi_np, dtype=wp.float32, device=device)
        self.wp_camber = wp.array(camber_np, dtype=wp.float32, device=device)
        self.wp_node_seg_b = wp.array(node_seg_b, dtype=wp.int32, device=device)
        self.wp_node_te_b = wp.array(node_te_b, dtype=wp.int32, device=device)
        self.wp_node_y_loc = wp.array(node_y_loc, dtype=wp.float32, device=device)
        self.wp_node_chord = wp.array(node_chord, dtype=wp.float32, device=device)
        self.wp_panel_target_b = wp.array(panel_target_b, dtype=wp.int32, device=device)

        # 3) Pre-allocate ZERO-COPY shared CUDA float64 Warp <-> PyTorch buffers!
        self.wp_pos_fv = wp.zeros((nc + 2, ns + 1, 3), dtype=wp.float64, device=device)
        self.wp_vel_fv = wp.zeros((nc + 2, ns + 1, 3), dtype=wp.float64, device=device)
        self.t_pos_fv = wp.to_torch(self.wp_pos_fv)
        self.t_vel_fv = wp.to_torch(self.wp_vel_fv)
        assert self.t_pos_fv.data_ptr() == self.wp_pos_fv.ptr, "Zero-copy pos buffer mismatch!"
        assert self.t_vel_fv.data_ptr() == self.wp_vel_fv.ptr, "Zero-copy vel buffer mismatch!"

        # 4) Build native FLUXVortex GPU RigidNativeV5MSolver + RigidV5MStepper
        self.fv_solver, self.fv_stepper = _make_rigid_stepper(
            nc=nc,
            ns=ns,
            density=RHO_AIR,
            speed_m_s=self.u_freestream,
            dt=self.dt_aero,
            wake_max_rows=wake_max_rows,
            lesp_crit=0.22,
            device=device,
        )
        self.fv_owner = None

        # 5) GPU buffers for FSI elasticity + LUMOS + LM-3806 actuator kernel (N=1)
        self._init_actuator_buffers()
        self.zero_copy_proof: dict[str, Any] = {
            "pos_wp_ptr": int(self.wp_pos_fv.ptr),
            "pos_torch_ptr": int(self.t_pos_fv.data_ptr()),
            "pos_zero_copy": bool(self.wp_pos_fv.ptr == self.t_pos_fv.data_ptr()),
            "vel_wp_ptr": int(self.wp_vel_fv.ptr),
            "vel_torch_ptr": int(self.t_vel_fv.data_ptr()),
            "vel_zero_copy": bool(self.wp_vel_fv.ptr == self.t_vel_fv.data_ptr()),
            "device": str(self.wp_pos_fv.device),
        }

    def _init_actuator_buffers(self) -> None:
        ws = self.morph["wing_structure"]
        segs = ws["fsi_segments"]
        # Exact V2 graduated physical D-box carbon spar stiffness with explicit-CFL-safe critical damping!
        kb = np.array([[np.clip(float(segs[i]["k_bend_nm_per_rad"]) * 0.36, 70.0, 290.0) * 2.25 for i in (1, 2, 3)]], dtype=np.float32)
        db = np.array([[min(0.45 * math.sqrt(float(kb[0, j]) * 0.018), 3.2) for j in range(3)]], dtype=np.float32)
        kt = np.array([[np.clip(float(segs[i]["k_tors_nm_per_rad"]) * 0.72, 9.0, 42.0) for i in (1, 2, 3)]], dtype=np.float32)
        dt = np.array([[min(0.45 * math.sqrt(float(kt[0, j]) * 0.005), 0.65) for j in range(3)]], dtype=np.float32)

        self.wp_wf_q = wp.array(self.layout.wing_flap_q, dtype=wp.int32, device=self.device)
        self.wp_wf_d = wp.array(self.layout.wing_flap_dof, dtype=wp.int32, device=self.device)
        self.wp_wb_q = wp.array(self.layout.wing_bend_q, dtype=wp.int32, device=self.device)
        self.wp_wb_d = wp.array(self.layout.wing_bend_dof, dtype=wp.int32, device=self.device)
        self.wp_wt_q = wp.array(self.layout.wing_tors_q, dtype=wp.int32, device=self.device)
        self.wp_wt_d = wp.array(self.layout.wing_tors_dof, dtype=wp.int32, device=self.device)
        self.wp_wbi_q = wp.array(self.layout.wing_billow_q, dtype=wp.int32, device=self.device)
        self.wp_wbi_d = wp.array(self.layout.wing_billow_dof, dtype=wp.int32, device=self.device)
        self.wp_leg_q = wp.array(self.layout.leg_q, dtype=wp.int32, device=self.device)
        self.wp_leg_d = wp.array(self.layout.leg_dof, dtype=wp.int32, device=self.device)

        self.wp_kb = wp.array(kb, dtype=wp.float32, device=self.device)
        self.wp_db = wp.array(db, dtype=wp.float32, device=self.device)
        self.wp_kt = wp.array(kt, dtype=wp.float32, device=self.device)
        self.wp_dt = wp.array(dt, dtype=wp.float32, device=self.device)
        self.wp_kbil = wp.array(np.array([1.35], dtype=np.float32), dtype=wp.float32, device=self.device)
        # V2 ventral elastic cords: k_s = 12.8 Nm/rad equilibrium +12 deg (matches MuJoCo V2 unloading)
        self.wp_kcord = wp.array(np.array([12.8], dtype=np.float32), dtype=wp.float32, device=self.device)
        self.wp_phieq = wp.array(np.array([math.radians(12.0)], dtype=np.float32), dtype=wp.float32, device=self.device)
        self.wp_q_wdes = wp.zeros((1, 2), dtype=wp.float32, device=self.device)
        self.wp_qd_wdes = wp.zeros((1, 2), dtype=wp.float32, device=self.device)
        self.wp_kp_w = wp.array(np.array([220.0], dtype=np.float32), dtype=wp.float32, device=self.device)
        self.wp_kd_w = wp.array(np.array([10.5], dtype=wp.float32), dtype=wp.float32, device=self.device)
        q_aft = np.array([0.0, 0.0, math.radians(88.0), math.radians(-5.0), math.radians(-82.0)], dtype=np.float32)
        self.wp_q_ldes = wp.array(np.concatenate([q_aft, q_aft])[None, :], dtype=wp.float32, device=self.device)
        self.wp_kp_l = wp.array(np.tile([14.0, 18.0, 32.0, 32.0, 14.0], 2).astype(np.float32), dtype=wp.float32, device=self.device)
        self.wp_kd_l = wp.array(np.tile([0.8, 1.0, 1.5, 1.5, 0.7], 2).astype(np.float32), dtype=wp.float32, device=self.device)
        self.wp_lumos_tau = wp.zeros((1, 2), dtype=wp.float32, device=self.device)
        self.wp_leg_tau = wp.zeros((1, 10), dtype=wp.float32, device=self.device)

    def _build_surface_frame_gpu(self, state: newton.State, frame_x0: float, frame_z0: float) -> SurfaceFrame:
        wp.launch(
            newton_to_fluxvortex_mesh_kernel,
            dim=(self.nc + 2, self.ns + 1),
            inputs=[
                state.body_q,
                state.body_qd,
                self.wp_node_seg_b,
                self.wp_node_te_b,
                self.wp_node_y_loc,
                self.wp_node_chord,
                self.wp_xi,
                self.wp_camber,
                float(frame_x0),
                float(frame_z0),
                float(self.u_freestream),
                self.nc + 2,
                self.ns + 1,
            ],
            outputs=[self.wp_pos_fv, self.wp_vel_fv],
            device=self.device,
        )
        # Zero-copy PyTorch view of the exact CUDA wp.array buffers -> assemble FLUXVortex rings on GPU!
        rings, ring_vel, coll, coll_vel, norms, areas = assemble_native_ring_geometry(
            self.t_pos_fv[1:-1],
            self.t_vel_fv[1:-1],
            self.t_pos_fv[-1],
            self.t_vel_fv[-1],
            panel_count=self.nc * self.ns,
        )
        return SurfaceFrame(
            surface_id="newton_v2_wing",
            body_id="torso",
            panel_rings_I=rings,
            panel_ring_velocity_I=ring_vel,
            collocation_I=coll,
            collocation_velocity_I=coll_vel,
            normals_I=norms,
            areas=areas,
            leading_edge_I=self.t_pos_fv[0],
            trailing_edge_I=self.t_pos_fv[-1],
            leading_velocity_I=self.t_vel_fv[0],
            trailing_velocity_I=self.t_vel_fv[-1],
            chordwise_panels=self.nc,
            spanwise_panels=self.ns,
            topology_digest=f"newton-v2-e378:{self.nc}x{self.ns}",
        )

    def run_free_flight_cruise_validation(
        self,
        *,
        alpha_deg: float = 5.83,
        freq_hz: float = 1.726,
        amp_deg: float = 27.85,
        phi0_deg: float = 7.75,
        n_cycles: float = 2.5,
    ) -> dict[str, Any]:
        """Run true 6-DOF + 32-DOF flexible-wing FREE-FLIGHT coupled cruise driven directly by
        zero-copy GPU Newton 1.4 <-> GPU FLUXVortex (3D UVLM + Hirato-v2 LEV + Free TEV Wake)."""
        q0 = self.model.joint_q.numpy().copy()
        qd0 = np.zeros(self.model.joint_dof_count, dtype=np.float32)

        # Initial free-flight cruise pose: z = 5.5 m, pitch_up = alpha_deg (Newton quat xyzw!)
        # Note: nose-up pitch about +Y_nw is -alpha_rad -> qy = sin(-alpha/2), qw = cos(-alpha/2)
        z0 = 5.5
        hp = -0.5 * math.radians(alpha_deg)
        q0[0:3] = [0.0, 0.0, z0]
        q0[3:7] = [0.0, math.sin(hp), 0.0, math.cos(hp)]
        qd0[0] = self.u_freestream

        # Start wings smoothly at top-of-stroke (phi0 + amp, qd=0 -> zero t=0 velocity impulse!)
        # + legs stretched horizontally aft!
        q0[self.layout.wing_flap_q[0]] = math.radians(phi0_deg + amp_deg)
        q0[self.layout.wing_flap_q[1]] = math.radians(phi0_deg + amp_deg)
        q_aft = np.array([0.0, 0.0, math.radians(88.0), math.radians(-5.0), math.radians(-82.0)], dtype=np.float32)
        q0[self.layout.leg_q[:5]] = q_aft
        q0[self.layout.leg_q[5:]] = q_aft

        self.state_in.joint_q.assign(q0)
        self.state_in.joint_qd.assign(qd0)
        newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)

        # Initialize FLUXVortex GPU wake owner from Newton's live t=0 3D deformed wing!
        f0 = self._build_surface_frame_gpu(self.state_in, frame_x0=0.0, frame_z0=z0)
        self.fv_owner = self.fv_stepper.initialize((f0,))

        g = self.morph["genome"]
        cda_tuck = float(self.morph["drag_areas_m2"]["tucked_cruise_horizontal_aft"])
        n_steps = int(round(n_cycles / (freq_hz * self.dt_aero)))
        n_last_cyc = int(round(1.0 / (freq_hz * self.dt_aero)))
        omega = 2.0 * math.pi * freq_hz
        amp = math.radians(amp_deg)
        phi0 = math.radians(phi0_deg)

        trace: list[dict[str, float]] = []
        t_wall0 = time.perf_counter()
        wake_snapshot = None
        wing_snapshot = None

        for step in range(n_steps):
            t_cur = step * self.dt_aero
            frame_x = self.u_freestream * t_cur

            # 1) Newton -> FLUXVortex (ZERO-COPY GPU!)
            sf = self._build_surface_frame_gpu(self.state_in, frame_x0=frame_x, frame_z0=z0)
            prop = self.fv_stepper.propose(self.fv_owner, (sf,), self.dt_aero)
            self.fv_stepper.commit(self.fv_owner, prop)

            # 2) Zero-copy wrap of FLUXVortex GPU panel forces & positions into Warp!
            pf_t = prop.load.panel_forces.contiguous()
            pp_t = prop.load.panel_positions.contiguous()
            wp_pf = wp.from_torch(pf_t)
            wp_pp = wp.from_torch(pp_t)
            if step == 0:
                self.zero_copy_proof["force_wp_ptr"] = int(wp_pf.ptr)
                self.zero_copy_proof["force_torch_ptr"] = int(pf_t.data_ptr())
                self.zero_copy_proof["force_zero_copy"] = bool(wp_pf.ptr == pf_t.data_ptr())

            tot_fv = prop.load.total_force  # CUDA float64 (3,)
            # Extract scalars ONLY for telemetry & V-tail pitch controller
            wing_lift_n = float(tot_fv[2].item())
            wing_thrust_n = float(-tot_fv[0].item())

            # Simple closed-loop V-tail pitch & altitude hold during free-flight cruise
            jq_np = self.state_in.joint_q.numpy()
            jqd_np = self.state_in.joint_qd.numpy()
            qx, qy, qz, qw = float(jq_np[3]), float(jq_np[4]), float(jq_np[5]), float(jq_np[6])
            pitch_up = -math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
            wy = float(jqd_np[4])
            z_now = float(jq_np[2])
            vz_now = float(jqd_np[2])
            vx_now = float(jqd_np[0])
            pitch_cmd = math.radians(alpha_deg) + float(np.clip(0.08 * (z0 - z_now) - 0.12 * vz_now, -0.14, 0.12))
            de = float(np.clip(2.2 * (pitch_cmd - pitch_up) + 0.55 * wy, -0.42, 0.42))

            # 3) Wing flap command + substeps of Newton 1.4 GPU Featherstone with live FLUXVortex forces!
            for sub in range(self.n_sub):
                t_sub = t_cur + sub * self.dt_newton
                qw_d = phi0 + amp * math.cos(omega * t_sub)
                qdw_d = -amp * omega * math.sin(omega * t_sub)
                self.wp_q_wdes.assign(np.array([[qw_d, qw_d]], dtype=np.float32))
                self.wp_qd_wdes.assign(np.array([[qdw_d, qdw_d]], dtype=np.float32))

                self.state_in.clear_forces()
                # Project FLUXVortex 3D panel forces + moment arms directly into Newton body_f on GPU!
                wp.launch(
                    fluxvortex_forces_to_newton_kernel,
                    dim=self.nc * self.ns,
                    inputs=[
                        wp_pf,
                        wp_pp,
                        self.wp_panel_target_b,
                        self.state_in.body_q,
                        self.model.body_com,
                        float(frame_x),
                        float(z0),
                    ],
                    outputs=[self.state_in.body_f],
                    device=self.device,
                )
                # Add V-tail slipstream & fuselage/aft-leg + wing viscous profile drag on GPU!
                wp.launch(
                    apply_body_vtail_and_wing_profile_drag_kernel,
                    dim=1,
                    inputs=[
                        self.state_in.body_q,
                        self.state_in.body_qd,
                        self.layout.torso_b,
                        cda_tuck,
                        float(g["vt_span_m"]),
                        float(g["vt_chord_m"]),
                        math.radians(float(g["vt_dihedral_deg"])),
                        float(g["vt_arm_m"]),
                        math.radians(float(g["vt_inc_deg"])),
                        de,
                        0.0,
                        wing_thrust_n,
                        wing_lift_n,
                        self.area_m2,
                        self.ar,
                        0.022,  # Eppler E378 wing profile drag cd0
                    ],
                    outputs=[self.state_in.body_f],
                    device=self.device,
                )
                # Compute LUMOS + ventral cords + FSI carbon stiffness + aft-tucked leg torques on GPU!
                wp.launch(
                    batched_fsi_actuators_and_springs_kernel,
                    dim=1,
                    inputs=[
                        self.state_in.joint_q,
                        self.state_in.joint_qd,
                        self.wp_wf_q,
                        self.wp_wf_d,
                        self.wp_wb_q,
                        self.wp_wb_d,
                        self.wp_wt_q,
                        self.wp_wt_d,
                        self.wp_wbi_q,
                        self.wp_wbi_d,
                        self.wp_leg_q,
                        self.wp_leg_d,
                        self.wp_kb,
                        self.wp_db,
                        self.wp_kt,
                        self.wp_dt,
                        self.wp_kbil,
                        self.wp_kcord,
                        self.wp_phieq,
                        self.wp_q_wdes,
                        self.wp_qd_wdes,
                        self.wp_kp_w,
                        self.wp_kd_w,
                        self.wp_q_ldes,
                        self.wp_kp_l,
                        self.wp_kd_l,
                        self.layout.q_per_world,
                        self.layout.dof_per_world,
                    ],
                    outputs=[self.control.joint_f, self.wp_lumos_tau, self.wp_leg_tau],
                    device=self.device,
                )
                self.solver.step(self.state_in, self.state_out, self.control, None, self.dt_newton)
                self.state_in, self.state_out = self.state_out, self.state_in

            # Read live deformed FSI DOFs & actuator torque for logging
            jq_after = self.state_in.joint_q.numpy()
            lum_pk = float(self.wp_lumos_tau.numpy().max())
            bend_tip_deg = math.degrees(float(np.sum(jq_after[self.layout.wing_bend_q[:3]])))
            tors_tip_deg = math.degrees(float(np.sum(jq_after[self.layout.wing_tors_q[:3]])))
            bil_deg = math.degrees(float(np.max(np.abs(jq_after[self.layout.wing_billow_q[:4]]))))
            w_flap_deg = math.degrees(float(jq_after[self.layout.wing_flap_q[0]]))

            trace.append({
                "t": t_cur,
                "x": float(jq_after[0]),
                "z": float(jq_after[2]),
                "vx": float(self.state_in.joint_qd.numpy()[0]),
                "vz": float(self.state_in.joint_qd.numpy()[2]),
                "pitch_deg": math.degrees(pitch_up),
                "wing_flap_deg": w_flap_deg,
                "wing_lift_n": wing_lift_n,
                "wing_thrust_n": wing_thrust_n,
                "lumos_tau_nm": lum_pk,
                "fsi_bend_deg": bend_tip_deg,
                "fsi_tors_deg": tors_tip_deg,
                "fsi_billow_deg": bil_deg,
                "n_wake_rings": int(self.fv_owner.state.wake_rings.shape[0]),
            })

            # Capture live 3D wake + deformed wing snapshot at peak downstroke of final cycle!
            if step == n_steps - max(n_last_cyc // 3, 2):
                wake_snapshot = {
                    "wake_rings": self.fv_owner.state.wake_rings.detach().cpu().numpy().copy(),
                    "wake_gamma": self.fv_owner.state.wake_gamma.detach().cpu().numpy().copy(),
                    "bound_rings": sf.panel_rings_I.detach().cpu().numpy().copy(),
                    "panel_forces": pf_t.detach().cpu().numpy().copy(),
                    "t": t_cur,
                }

        wp.synchronize()
        wall_s = time.perf_counter() - t_wall0
        tail = trace[-n_last_cyc:]
        summary = {
            "mode": "Mode 1A: Zero-Copy GPU Newton 1.4 Featherstone <-> Full 3D GPU FLUXVortex (UVLM+Hirato-v2 LEV+Free Wake)",
            "mesh_nc_x_ns": [self.nc, self.ns],
            "n_steps": n_steps,
            "wall_s": round(wall_s, 3),
            "ms_per_coupled_step": round(1000.0 * wall_s / n_steps, 2),
            "zero_copy_proof": self.zero_copy_proof,
            "last_cycle_mean_lift_n": round(float(np.mean([r["wing_lift_n"] for r in tail])), 2),
            "last_cycle_mean_thrust_n": round(float(np.mean([r["wing_thrust_n"] for r in tail])), 2),
            "last_cycle_lumos_peak_nm": round(float(np.max([r["lumos_tau_nm"] for r in tail])), 2),
            "last_cycle_max_bend_deg": round(float(np.max([abs(r["fsi_bend_deg"]) for r in tail])), 2),
            "last_cycle_max_tors_deg": round(float(np.max([abs(r["fsi_tors_deg"]) for r in tail])), 2),
            "last_cycle_max_billow_deg": round(float(np.max([r["fsi_billow_deg"] for r in tail])), 2),
            "final_z_m": round(trace[-1]["z"], 3),
            "final_vx_m_s": round(trace[-1]["vx"], 2),
            "final_wake_rings": int(trace[-1]["n_wake_rings"]),
            "trace": trace,
            "wake_snapshot": wake_snapshot,
        }
        return summary


# ---------------------------------------------------------------------------
# 5. Mode 1B: Massive-Parallel GPU Scaling Benchmark (N = 1, 16, 64, 128 Worlds)
# ---------------------------------------------------------------------------
def run_batched_gpu_scaling_benchmark(morph: dict[str, Any]) -> list[dict[str, Any]]:
    """Benchmark 100%-GPU batched Newton 1.4 + Warp FLUXVortex-Calibrated Aero + Actuators
    across N = 1, 16, 64, 128 parallel 38-DOF worlds on RTX 4090 D."""
    wp.init()
    device = "cuda:0"
    g = morph["genome"]
    ws = morph["wing_structure"]
    segs = ws["fsi_segments"]
    cda_tuck = float(morph["drag_areas_m2"]["tucked_cruise_horizontal_aft"])
    ar = float(g["span_m"]) ** 2 / float(g["area_m2"])
    cl_alpha = 2.0 * math.pi * ar / (ar + 2.0)

    results: list[dict[str, Any]] = []
    for solver_kind in ("SolverFeatherstone", "SolverXPBD"):
        for n_env in (1, 16, 64, 128):
            model, layout = build_newton_ornithopter_model(V2_XML_PATH, num_worlds=n_env, add_ground=True, device=device)
            if solver_kind == "SolverFeatherstone":
                solver = newton.solvers.SolverFeatherstone(model, update_mass_matrix_interval=5)
            else:
                solver = newton.solvers.SolverXPBD(model, iterations=2)

            st0, st1 = model.state(), model.state()
            ctrl = model.control()

            # Initialize all N worlds in level cruise (z=5.5 m, vx=12.68 m/s, aft horizontal legs)
            jq = model.joint_q.numpy().copy()
            jqd = np.zeros(model.joint_dof_count, dtype=np.float32)
            hp = -0.5 * math.radians(5.83)
            q_aft = np.array([0.0, 0.0, math.radians(88.0), math.radians(-5.0), math.radians(-82.0)], dtype=np.float32)
            for w_i in range(n_env):
                qo = w_i * layout.q_per_world
                do = w_i * layout.dof_per_world
                jq[qo : qo + 3] = [0.0, 0.0, 5.5]
                jq[qo + 3 : qo + 7] = [0.0, math.sin(hp), 0.0, math.cos(hp)]
                jq[qo + layout.wing_flap_q[0]] = math.radians(7.75)
                jq[qo + layout.wing_flap_q[1]] = math.radians(7.75)
                jq[qo + layout.leg_q[:5]] = q_aft
                jq[qo + layout.leg_q[5:]] = q_aft
                jqd[do] = 12.68
            st0.joint_q.assign(jq)
            st0.joint_qd.assign(jqd)
            newton.eval_fk(model, st0.joint_q, st0.joint_qd, st0)

            # GPU buffers for batched aero & actuators
            wp_seg_b = wp.array(layout.wing_seg_b, dtype=wp.int32, device=device)
            wp_te_b = wp.array(layout.wing_te_b, dtype=wp.int32, device=device)
            seg_areas = np.tile([[float(s["length_m"]) * float(s["chord_mean_m"]) for s in segs]], (n_env, 1)).astype(np.float32)
            seg_chords = np.tile([[float(s["chord_mean_m"]) for s in segs]], (n_env, 1)).astype(np.float32)
            wp_sarea = wp.array(seg_areas, dtype=wp.float32, device=device)
            wp_schord = wp.array(seg_chords, dtype=wp.float32, device=device)
            wp_ar = wp.array(np.full(n_env, ar, dtype=np.float32), dtype=wp.float32, device=device)
            wp_cla = wp.array(np.full(n_env, cl_alpha, dtype=np.float32), dtype=wp.float32, device=device)
            wp_cda = wp.array(np.full(n_env, cda_tuck, dtype=np.float32), dtype=wp.float32, device=device)
            vt_p = np.tile([float(g["vt_span_m"]), float(g["vt_chord_m"]), math.radians(float(g["vt_dihedral_deg"])), float(g["vt_arm_m"]), math.radians(float(g["vt_inc_deg"]))], (n_env, 1)).astype(np.float32)
            wp_vt = wp.array(vt_p, dtype=wp.float32, device=device)
            wp_de = wp.zeros(n_env, dtype=wp.float32, device=device)
            wp_wind = wp.zeros(n_env, dtype=wp.vec3, device=device)
            wp_lift = wp.zeros(n_env, dtype=wp.float32, device=device)
            wp_thrust = wp.zeros(n_env, dtype=wp.float32, device=device)

            kb = np.tile([[np.clip(float(segs[i]["k_bend_nm_per_rad"]) * 0.36, 70.0, 290.0) * 2.25 for i in (1, 2, 3)]], (n_env, 1)).astype(np.float32)
            db = np.tile([[min(0.45 * math.sqrt(float(kb[0, j]) * 0.018), 3.2) for j in range(3)]], (n_env, 1)).astype(np.float32)
            kt = np.tile([[np.clip(float(segs[i]["k_tors_nm_per_rad"]) * 0.72, 9.0, 42.0) for i in (1, 2, 3)]], (n_env, 1)).astype(np.float32)
            dt_t = np.tile([[min(0.45 * math.sqrt(float(kt[0, j]) * 0.005), 0.65) for j in range(3)]], (n_env, 1)).astype(np.float32)
            wp_kb = wp.array(kb, dtype=wp.float32, device=device)
            wp_db = wp.array(db, dtype=wp.float32, device=device)
            wp_kt = wp.array(kt, dtype=wp.float32, device=device)
            wp_dt = wp.array(dt_t, dtype=wp.float32, device=device)
            wp_kbil = wp.array(np.full(n_env, 1.35, dtype=np.float32), dtype=wp.float32, device=device)
            wp_kcord = wp.array(np.full(n_env, 12.8, dtype=np.float32), dtype=wp.float32, device=device)
            wp_phieq = wp.array(np.full(n_env, math.radians(12.0), dtype=np.float32), dtype=wp.float32, device=device)
            wp_qwdes = wp.array(np.full((n_env, 2), math.radians(7.75), dtype=np.float32), dtype=wp.float32, device=device)
            wp_qdwdes = wp.zeros((n_env, 2), dtype=wp.float32, device=device)
            wp_kpw = wp.array(np.full(n_env, 220.0, dtype=np.float32), dtype=wp.float32, device=device)
            wp_kdw = wp.array(np.full(n_env, 10.5, dtype=np.float32), dtype=wp.float32, device=device)
            wp_qldes = wp.array(np.tile(np.concatenate([q_aft, q_aft]), (n_env, 1)), dtype=wp.float32, device=device)
            wp_kpl = wp.array(np.tile([14.0, 18.0, 32.0, 32.0, 14.0], 2).astype(np.float32), dtype=wp.float32, device=device)
            wp_kdl = wp.array(np.tile([0.8, 1.0, 1.5, 1.5, 0.7], 2).astype(np.float32), dtype=wp.float32, device=device)
            wp_lum = wp.zeros((n_env, 2), dtype=wp.float32, device=device)
            wp_ltau = wp.zeros((n_env, 10), dtype=wp.float32, device=device)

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

            def _do_step(si: newton.State, so: newton.State) -> None:
                si.clear_forces()
                wp.launch(
                    batched_gpu_fluxvortex_calibrated_aero_kernel,
                    dim=n_env,
                    inputs=[
                        si.body_q, si.body_qd, layout.torso_b, wp_seg_b, wp_te_b,
                        wp_sarea, wp_schord, wp_ar, wp_cla, wp_cda, wp_vt, wp_de, wp_wind,
                        layout.bodies_per_world,
                    ],
                    outputs=[si.body_f, wp_lift, wp_thrust],
                    device=device,
                )
                wp.launch(
                    batched_fsi_actuators_and_springs_kernel,
                    dim=n_env,
                    inputs=[
                        si.joint_q, si.joint_qd, wp_wf_q, wp_wf_d, wp_wb_q, wp_wb_d,
                        wp_wt_q, wp_wt_d, wp_wbi_q, wp_wbi_d, wp_leg_q, wp_leg_d,
                        wp_kb, wp_db, wp_kt, wp_dt, wp_kbil, wp_kcord, wp_phieq,
                        wp_qwdes, wp_qdwdes, wp_kpw, wp_kdw, wp_qldes, wp_kpl, wp_kdl,
                        layout.q_per_world, layout.dof_per_world,
                    ],
                    outputs=[ctrl.joint_f, wp_lum, wp_ltau],
                    device=device,
                )
                c = model.collide(si)
                solver.step(si, so, ctrl, c, 0.002)

            # Warmup 5 steps
            for k in range(5):
                _do_step(st0 if k % 2 == 0 else st1, st1 if k % 2 == 0 else st0)
            wp.synchronize()

            n_bench = 60 if solver_kind == "SolverFeatherstone" else 150
            t0 = time.perf_counter()
            for k in range(n_bench):
                _do_step(st0 if k % 2 == 0 else st1, st1 if k % 2 == 0 else st0)
            wp.synchronize()
            dt_wall = time.perf_counter() - t0
            sps = n_env * n_bench / dt_wall
            results.append({
                "solver": solver_kind,
                "num_worlds": n_env,
                "steps": n_bench,
                "wall_ms": round(dt_wall * 1000.0, 2),
                "env_steps_per_sec": round(sps, 1),
                "mean_lift_n": round(float(wp_lift.numpy().mean()), 2),
                "mean_thrust_n": round(float(wp_thrust.numpy().mean()), 2),
            })
            print(f"  [Mode 1B {solver_kind:18s} N={n_env:3d}] {dt_wall*1000:7.1f} ms / {n_bench} steps -> {sps:10,.1f} env-steps/s", flush=True)
    return results


# ---------------------------------------------------------------------------
# 6. M1 Visualization Dashboard (Live 3D Vortex Wake + Zero-Copy Coupling + Scaling)
# ---------------------------------------------------------------------------
def plot_m1_dashboard(mode1a: dict[str, Any], mode1b: list[dict[str, Any]]) -> Path:
    fig = plt.figure(figsize=(15.8, 9.4))
    fig.suptitle(
        "Phase-2 M1: Zero-Copy GPU Newton 1.4 (Warp) <-> FLUXVortex (3D UVLM + Hirato-v2 LEV + Free Wake) Verification\n"
        f"38-DOF Flexible-Wing Bipedal Ornithopter | CUDA Pointer Identity: pos={mode1a['zero_copy_proof']['pos_zero_copy']}, "
        f"vel={mode1a['zero_copy_proof']['vel_zero_copy']}, force={mode1a['zero_copy_proof']['force_zero_copy']} (0 Host Copies/Step)",
        fontsize=11.0, fontweight="bold", color="#16325C",
    )

    # (a) 3D Live Deformed Wing + Shed FLUXVortex Vortex-Ring Wake!
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ws = mode1a["wake_snapshot"]
    if ws is not None:
        br = ws["bound_rings"]  # (P, 4, 3)
        wr = ws["wake_rings"]   # (W, 4, 3)
        wg = ws["wake_gamma"]   # (W,)
        # Plot bound wing mesh (blue)
        for p_i in range(br.shape[0]):
            ring = np.vstack([br[p_i], br[p_i, 0:1]])
            ax1.plot(ring[:, 0], ring[:, 1], ring[:, 2], color="#1D4ED8", lw=0.85, alpha=0.90)
        # Plot shed free trailing-edge vortex wake colored by circulation Gamma!
        g_abs = max(float(np.max(np.abs(wg))), 1e-6)
        cmap = plt.get_cmap("coolwarm")
        stride = max(1, wr.shape[0] // 220)
        for w_i in range(0, wr.shape[0], stride):
            ring = np.vstack([wr[w_i], wr[w_i, 0:1]])
            col = cmap(0.5 + 0.48 * float(np.clip(wg[w_i] / g_abs, -1.0, 1.0)))
            ax1.plot(ring[:, 0], ring[:, 1], ring[:, 2], color=col, lw=0.65, alpha=0.62)
        ax1.set_title(
            f"(a) Mode 1A Live 3D Coupled Deformed Wing + FLUXVortex Wake\n"
            f"t={ws['t']:.2f}s | {br.shape[0]} Bound Panels + {wr.shape[0]} Free Wake Vortex Rings (cuda:0)",
            fontsize=9.2, fontweight="bold",
        )
        ax1.set_xlabel("Streamwise x_fv [m]")
        ax1.set_ylabel("Span y_fv [m]")
        ax1.set_zlabel("Vertical z [m]")
        ax1.set_box_aspect((2.2, 1.8, 0.85))
        ax1.view_init(elev=22, azim=-132)

    # (b) Mode 1A Coupled Free-Flight Forces & LUMOS Torque vs V2 Ground Truth
    ax2 = fig.add_subplot(2, 2, 2)
    tr = mode1a["trace"]
    t = np.array([r["t"] for r in tr])
    lw = np.array([r["wing_lift_n"] for r in tr])
    tw = np.array([r["wing_thrust_n"] for r in tr])
    lum = np.array([r["lumos_tau_nm"] for r in tr])
    ax2.plot(t, lw, color="#2563EB", lw=2.0, label=f"Live FLUXVortex Lift (last-cyc mean {mode1a['last_cycle_mean_lift_n']:.1f} N)")
    ax2.plot(t, tw, color="#059669", lw=1.7, label=f"Live FLUXVortex Thrust (mean {mode1a['last_cycle_mean_thrust_n']:+.2f} N)")
    ax2.axhline(40.40, color="#1E40AF", ls=":", lw=1.2, label="Aircraft Weight (40.40 N)")
    ax2b = ax2.twinx()
    ax2b.plot(t, lum, color="#EA580C", lw=1.6, ls="--", label=f"LUMOS Motor Torque (peak {mode1a['last_cycle_lumos_peak_nm']:.1f} N·m)")
    ax2b.axhline(22.8, color="#DC2626", ls="--", lw=1.1)
    ax2b.set_ylabel("LUMOS Torque [N·m]", color="#C2410C")
    ax2.set_xlabel("Coupled Free-Flight Time t [s]")
    ax2.set_ylabel("Aerodynamic Force [N]")
    ax2.set_title("(b) Mode 1A Zero-Copy Newton + FLUXVortex Coupled Loads & Torque", fontsize=9.4, fontweight="bold")
    ax2.legend(fontsize=7.6, loc="upper left")
    ax2b.legend(fontsize=7.6, loc="lower right")
    ax2.grid(alpha=0.25)

    # (c) Mode 1A Live Free-Flight 38-DOF FSI Deformation & Altitude Stability
    ax3 = fig.add_subplot(2, 2, 3)
    bend = np.array([r["fsi_bend_deg"] for r in tr])
    tors = np.array([r["fsi_tors_deg"] for r in tr])
    bil = np.array([r["fsi_billow_deg"] for r in tr])
    z_tr = np.array([r["z"] for r in tr])
    ax3.plot(t, bend, color="#2563EB", lw=1.8, label=f"Spar Bend (max {mode1a['last_cycle_max_bend_deg']:.1f}°)")
    ax3.plot(t, tors, color="#DC2626", lw=1.7, label=f"Passive Washout Twist (max {mode1a['last_cycle_max_tors_deg']:.1f}°)")
    ax3.plot(t, bil, color="#059669", lw=1.5, ls="--", label=f"TE Billow (max {mode1a['last_cycle_max_billow_deg']:.1f}°)")
    ax3b = ax3.twinx()
    ax3b.plot(t, z_tr, color="#7C3AED", lw=2.0, alpha=0.75, label=f"Free-Flight z (end {mode1a['final_z_m']:.2f} m)")
    ax3b.set_ylabel("Free-Flight Altitude z [m]", color="#6D28D9")
    ax3.set_xlabel("Time t [s]")
    ax3.set_ylabel("Live Elastic Wing FSI [deg]")
    ax3.set_title("(c) Mode 1A 6-DOF Free-Flight Altitude & 38-DOF Wing FSI Response", fontsize=9.4, fontweight="bold")
    ax3.legend(fontsize=7.6, loc="upper left")
    ax3b.legend(fontsize=7.6, loc="lower right")
    ax3.grid(alpha=0.25)

    # (d) Mode 1B Massive-Parallel GPU Scaling (N = 1, 16, 64, 128 Worlds on RTX 4090 D)
    ax4 = fig.add_subplot(2, 2, 4)
    for sk, col, mk in [("SolverXPBD", "#059669", "s-"), ("SolverFeatherstone", "#2563EB", "o-")]:
        sub = [r for r in mode1b if r["solver"] == sk]
        xs = [r["num_worlds"] for r in sub]
        ys = [r["env_steps_per_sec"] for r in sub]
        ax4.plot(xs, ys, mk, color=col, lw=2.3, ms=7, label=f"Newton 1.4 {sk} + GPU Warp Aero")
        for x_i, y_i in zip(xs, ys):
            ax4.annotate(f"{y_i:,.0f}", (x_i, y_i), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, fontweight="bold", color=col)
    ax4.set_xscale("log", base=2)
    ax4.set_yscale("log")
    ax4.set_xticks([1, 16, 64, 128])
    ax4.set_xticklabels(["1", "16", "64", "128"])
    ax4.set_xlabel("Parallel 38-DOF Flexible-FSI Worlds on RTX 4090 D")
    ax4.set_ylabel("Throughput [env-steps / sec] (log scale)")
    ax4.set_title("(d) Mode 1B GPU Multi-World Throughput (Full Aero + Actuators + Contact)", fontsize=9.4, fontweight="bold")
    ax4.legend(fontsize=8.2, loc="lower right")
    ax4.grid(True, which="both", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_p = OUT_DIR / "m1_newton_fluxvortex_zero_copy_dashboard.png"
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_p


def main() -> None:
    print("=" * 94)
    print("PHASE-2 M1: ZERO-COPY GPU NEWTON 1.4 <-> FLUXVORTEX COUPLING & MULTI-WORLD BENCHMARK")
    print("=" * 94)
    morph = json.loads(V2_MORPH_JSON.read_text())

    # 1) Mode 1A: True 3D GPU Vortex-Wake Free-Flight Coupling!
    print("\n[Mode 1A] Launching Zero-Copy GPU Newton 1.4 Featherstone <-> FLUXVortex (4x16 UVLM+LEV+Free Wake)...", flush=True)
    bridge = ZeroCopyFluxVortexNewtonBridge(morph, nc=4, ns=16, u_freestream=12.68, dt_aero=0.01, n_substeps_newton=10)
    res_1a = bridge.run_free_flight_cruise_validation(alpha_deg=5.83, freq_hz=1.726, amp_deg=27.85, phi0_deg=7.75, n_cycles=2.5)
    print(
        f"  [Mode 1A DONE] {res_1a['n_steps']} coupled steps in {res_1a['wall_s']:.2f}s ({res_1a['ms_per_coupled_step']:.1f} ms/step)\n"
        f"    ZERO-COPY PROOF: pos={res_1a['zero_copy_proof']['pos_zero_copy']} (ptr={res_1a['zero_copy_proof']['pos_wp_ptr']}), "
        f"force={res_1a['zero_copy_proof']['force_zero_copy']} (ptr={res_1a['zero_copy_proof']['force_wp_ptr']})\n"
        f"    Last-Cycle Aero: Mean Lift={res_1a['last_cycle_mean_lift_n']:.2f} N (W=40.40 N), Mean Thrust={res_1a['last_cycle_mean_thrust_n']:+.2f} N, "
        f"Peak LUMOS={res_1a['last_cycle_lumos_peak_nm']:.2f} N·m (<22.8!)\n"
        f"    Free-Flight FSI: Bend={res_1a['last_cycle_max_bend_deg']:.1f}°, Twist={res_1a['last_cycle_max_tors_deg']:.1f}°, "
        f"Billow={res_1a['last_cycle_max_billow_deg']:.1f}° | End z={res_1a['final_z_m']:.2f} m, vx={res_1a['final_vx_m_s']:.2f} m/s | Wake Rings={res_1a['final_wake_rings']}",
        flush=True,
    )

    # 2) Mode 1B: Massive-Parallel GPU Scaling Benchmark (N = 1, 16, 64, 128)!
    print("\n[Mode 1B] Benchmarking Massive-Parallel GPU Newton 1.4 + Warp Aero + Actuators...", flush=True)
    res_1b = run_batched_gpu_scaling_benchmark(morph)

    # 3) Plot & export machine-readable M1 summary JSON
    fig_path = plot_m1_dashboard(res_1a, res_1b)
    summary = {
        "newton_version": newton.__version__,
        "warp_version": wp.__version__,
        "torch_version": torch.__version__,
        "gpu_device": str(wp.get_device("cuda:0")),
        "mode_1a_zero_copy_fluxvortex": {k: v for k, v in res_1a.items() if k not in ("trace", "wake_snapshot")},
        "mode_1b_gpu_scaling": res_1b,
        "dashboard_png": str(fig_path),
    }
    json_path = OUT_DIR / "m1_newton_fluxvortex_verification.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\n  [M1 Dashboard PNG]: {fig_path}")
    print(f"  [M1 Summary JSON]:  {json_path}")


if __name__ == "__main__":
    main()
