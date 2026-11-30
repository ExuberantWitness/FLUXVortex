#!/usr/bin/env python3
"""V4.2 Triangulated Dual-Spar 36-DOF Flexible-Wing Bipedal Ornithopter Environment & Real-Scale STL Builder.

Physically embeds EVERY V4.2 aerodynamic & structural redesign computed by `fluxvortex.kernel`:
  1. Main Carbon Spar relocated to Eppler E378 max-camber dome (`36.0%c`, `x_torso = -0.102 m`, `X_o_boom = -262.0 mm`),
     strictly underneath the upper airfoil surface (`0 mm` upper protrusion, 100% undisturbed E378 leading edge!).
  2. Oblique Triangulated Rear Carbon Spar (`T700 Ø10->Ø8 mm`) sweeping from wing root `76.0%c` forward to physically
     join the Main Spar at `eta = 0.90` with molded X-CCF tip gusset -> closed 3D A-frame dual load path
     (`-55.1%` main-spar root torsion, `1.57x` stiffer anti-washout torsion derived from `fxk.SpaceFrame3DSolver`!).
  3. All 18 V4.2 dual-spar hollowed Warren-truss `FibreSeek X-CCF` ribs (`rib_v42_{l/r}_{0..8}.stl`) mounted directly
     onto the 4 flexible wing segments (`seg0..seg3`), flexing and twisting live during flight.
  4. 100% Eppler E378 pure curved translucent wing skin (`0..69%c` forward + `69..100%c` billowing TE + carbon battens)
     showing the black 36%c main spar, amber oblique rear spar, and 18 dual-spar ribs visibly through the skin!
  5. Coaxial LUMOS-P-60-30 motors on the 36%c main spar axis (`x_torso = -0.102 m`) with forward-trimmed 48 V battery
     giving aerospace-sweet-spot static margin `SM ~ 22-23% MAC` (verified via `fxk.AeroVLM3DSolver`).
  6. Embedded 500 Hz `fxk.OnlineRibStressOperator(v42)` running at EVERY 2 ms physics substep with exact 3D centrifugal +
     angular + linear proper acceleration at all 18 V4.2 dual-spar ribs!
"""

from __future__ import annotations

import copy
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "warp_vpm"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "codesign"))

import fluxvortex.kernel as fxk
import mujoco_bipedal_ornithopter_v2_fsi_env as v2_env
from v3_pointfoot_env import G_ACC, RHO_AIR, V21_MORPH_JSON
from v4_cloudowl_env import (
    DesignParamsV4,
    KeySystemStatesV4,
    V4_MESH_DIR,
    V4_PHASE_NAMES,
    V4_TEX_DIR,
    build_v4_ripstop_textures,
    build_v4_split_vtail_stls,
)

V42_OUT_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261130_v42_triangulated_kernel"
V42_SIM_MESH_DIR = V42_OUT_DIR / "v42_sim_meshes"
V42_SIM_TEX_DIR = V42_OUT_DIR / "v42_sim_textures"
V42_OUT_DIR.mkdir(parents=True, exist_ok=True)
V42_SIM_MESH_DIR.mkdir(parents=True, exist_ok=True)
V42_SIM_TEX_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class DesignParamsV42(DesignParamsV4):
    """V4.2 Triangulated Cloud-Owl 36-DOF Airframe Parameters (36%c Main + 76%->36%c Oblique Rear Spar)."""

    # Pure 100% Eppler E378 camber (undisturbed leading edge, zero spar protrusion!)
    camber_scale: float = 1.00
    main_spar_xi: float = 0.36
    sec_spar_root_xi: float = 0.76
    sec_spar_join_eta: float = 0.90
    spar_in_od_mm: float = 20.0
    spar_in_t_mm: float = 1.0
    spar_out_od_mm: float = 12.0
    spar_out_t_mm: float = 1.0
    spar_tip_od_mm: float = 8.0
    sec_spar_od_mm: float = 10.0
    sec_spar_id_mm: float = 8.0
    # Forward-slid 500 g 48V battery on fuselage CG rail compensates coaxial 36%c LUMOS & wing shift,
    # restoring exact bipedal sprint balance (Standing CG x_torso = -54.5 mm, 3D VLM SM = 25.5% MAC!)
    cg_x_hip_offset_m: float = 0.0193
    # Exact V4.2 total mass (3.954 kg; 1-wing dual carbon spars 114.4 g + 18 X-CCF dual-collar ribs)
    total_mass_kg: float = 3.954


def build_v42_wing_structure(theta: DesignParamsV42) -> fxk.WingStructureModel:
    """Build the authoritative `fluxvortex.kernel.WingStructureModel` for V4.2."""
    return fxk.make_v42_triangulated_cloudowl_wing(
        main_spar_xi=theta.main_spar_xi,
        sec_spar_root_xi=theta.sec_spar_root_xi,
        sec_spar_join_eta=theta.sec_spar_join_eta,
        main_in_od_mm=theta.spar_in_od_mm,
        main_in_id_mm=theta.spar_in_od_mm - 2.0 * theta.spar_in_t_mm,
        main_out_od_mm=theta.spar_out_od_mm,
        main_out_id_mm=theta.spar_out_od_mm - 2.0 * theta.spar_out_t_mm,
        main_tip_od_mm=theta.spar_tip_od_mm,
        main_tip_id_mm=theta.spar_tip_od_mm - 2.0,
        sec_od_mm=theta.sec_spar_od_mm,
        sec_id_mm=theta.sec_spar_id_mm,
        camber_scale=theta.camber_scale,
    )


def build_v42_segment_skin_stl(
    path: Path,
    v42: fxk.WingStructureModel,
    eta_start: float,
    eta_end: float,
    *,
    xi_start: float,
    xi_end: float,
    side: str,
    origin_torso_m: np.ndarray,
    shell_thick: float = 0.0014,
) -> None:
    """Build razor-thin (1.4 mm) 100% Eppler E378 wing skin segment STL in exact segment-local coordinates!

    Zero protrusion above E378 upper surface; seamless 0.00 mm match across spanwise segments & TE hinge!
    """
    s_y = +1.0 if side == "l" else -1.0
    n_span, n_ch = 7, 12
    etas = np.linspace(eta_start, eta_end, n_span)
    xis = np.linspace(xi_start, xi_end, n_ch)
    ht = 0.5 * shell_thick
    grid = np.zeros((n_span, n_ch, 3), dtype=np.float64)
    for i_s, e in enumerate(etas):
        for i_c, xi in enumerate(xis):
            p_t = v42.wing.surface_point_torso_m(float(e), float(xi), side=side, flap_angle_deg=0.0)
            grid[i_s, i_c] = p_t - origin_torso_m

    tris = []
    for i_s in range(n_span - 1):
        for i_c in range(n_ch - 1):
            a0, a1 = grid[i_s, i_c] + [0, 0, ht], grid[i_s, i_c + 1] + [0, 0, ht]
            b0, b1 = grid[i_s + 1, i_c] + [0, 0, ht], grid[i_s + 1, i_c + 1] + [0, 0, ht]
            c0, c1 = grid[i_s, i_c] - [0, 0, ht], grid[i_s, i_c + 1] - [0, 0, ht]
            d0, d1 = grid[i_s + 1, i_c] - [0, 0, ht], grid[i_s + 1, i_c + 1] - [0, 0, ht]
            if s_y > 0:
                tris.extend([[a0, b0, b1], [a0, b1, a1], [c0, d1, d0], [c0, c1, d1]])
            else:
                tris.extend([[a0, a1, b1], [a0, b1, b0], [c0, d0, d1], [c0, d1, c1]])
    fxk.write_binary_stl(path, np.asarray(tris, dtype=np.float32))


def generate_v42_sim_assets(theta: DesignParamsV42, v42: fxk.WingStructureModel, force: bool = False) -> dict[str, Any]:
    """Generate ALL real-scale V4.2 simulation STLs (18 dual-spar hollowed ribs, 16 E378 skin segments, V-tail, fuselage)."""
    # Reuse crisp ripstop/runway/meadow PBR textures (auto-generate if missing)
    v2_env.TEX_DIR = V4_TEX_DIR
    runway_tex = V4_TEX_DIR / "airfield_runway_pbr.png"
    meadow_tex = V4_TEX_DIR / "airfield_meadow_pbr.png"
    if not runway_tex.exists() or not meadow_tex.exists():
        runway_tex, meadow_tex = v2_env.build_airfield_textures()
    fwd_tex = V4_TEX_DIR / "ripstop_fwd_pbr.png"
    te_tex = V4_TEX_DIR / "ripstop_te_pbr.png"
    if not fwd_tex.exists() or not te_tex.exists():
        fwd_tex, te_tex = build_v4_ripstop_textures()
    tex_d = {"runway_tex": runway_tex, "meadow_tex": meadow_tex, "fwd_tex": fwd_tex, "te_tex": te_tex}
    fus_p = V42_SIM_MESH_DIR / "fuselage_pod.stl"
    if force or not fus_p.exists():
        v2_env.build_fuselage_pod_stl(fus_p)

    # Split V-tail stabilizer + active 38%c ruddervator STLs
    gam = math.radians(theta.vt_dihedral_deg)
    vt_span_1 = 0.5 * theta.vt_span_m / math.cos(gam)
    c_vt_r, c_vt_t, sw_vt = 1.18 * theta.vt_chord_m, 0.82 * theta.vt_chord_m, 0.045
    x_hinge_vt = -0.055
    for sn, sy in (("l", +1.0), ("r", -1.0)):
        ps = V42_SIM_MESH_DIR / f"vtail_v42_stab_{sn}.stl"
        pr = V42_SIM_MESH_DIR / f"vtail_v42_rudv_{sn}.stl"
        if force or not ps.exists() or not pr.exists():
            x_hinge_vt = build_v4_split_vtail_stls(ps, pr, vt_span_1, c_vt_r, c_vt_t, sw_vt, sy, hinge_frac=0.62)
        else:
            x_hinge_vt = -((0.62 - 0.25) * c_vt_r)

    seg_bounds = [(0.00, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.00)]
    m_sp = v42.spars[0]
    xi_te_hinge = 0.69

    # 1) Generate all 18 dual-spar hollowed Warren-truss X-CCF rib STLs centered on their 36%c main spar collar!
    rib_meta: list[dict[str, Any]] = []
    for rspec in v42.ribs:
        rgeom = fxk.build_general_hollowed_rib_2d(v42, rspec, side="l")
        x_m_aft = float(rgeom["nodes"][0, 0])
        z_m_loc = float(rgeom["nodes"][0, 1])
        rp = V42_SIM_MESH_DIR / f"rib_v42_sim_{rspec.rib_idx}.stl"
        if force or not rp.exists():
            # Omit rigid TE batten from rib STL because flexible TE batten rides on billowing `wing_te` body!
            fxk.extrude_2d_truss_rib_stl(
                rp, rgeom, max(rspec.w_y_mm * 1e-3 * 1.25, 0.0034), x_origin_in_rib_aft_m=x_m_aft, z_origin_in_rib_m=z_m_loc, include_te_batten=False
            )
        rib_meta.append({"rib_idx": rspec.rib_idx, "eta": rspec.eta, "chord_m": rgeom["chord_m"], "xi_main": rgeom["xi_main"], "xi_sec": rgeom["xi_sec"]})

    # 2) Generate 100% E378 segment forward (`0..69%c`) and flexible billowing TE (`69..100%c`) skin STLs!
    seg_te_hinge_loc: list[tuple[float, float]] = []
    for i_s, (e0, e1) in enumerate(seg_bounds):
        e_mid = 0.5 * (e0 + e1)
        p_m0_l = v42.resolve_spar_point(m_sp, e0, side="l")
        p_te_h_l = v42.wing.surface_point_torso_m(e_mid, xi_te_hinge, side="l", flap_angle_deg=0.0)
        xh_loc = float(p_te_h_l[0] - p_m0_l[0])
        zh_loc = float(p_te_h_l[2] - p_m0_l[2])
        seg_te_hinge_loc.append((xh_loc, zh_loc))
        for sn in ("l", "r"):
            p_m0 = v42.resolve_spar_point(m_sp, e0, side=sn)
            p_f = V42_SIM_MESH_DIR / f"skin_v42_fwd_{sn}_{i_s}.stl"
            p_t = V42_SIM_MESH_DIR / f"skin_v42_te_{sn}_{i_s}.stl"
            if force or not p_f.exists():
                build_v42_segment_skin_stl(p_f, v42, e0, e1, xi_start=0.0, xi_end=xi_te_hinge, side=sn, origin_torso_m=p_m0, shell_thick=0.0014)
            if force or not p_t.exists():
                te_orig = p_m0 + np.array([xh_loc, 0.0, zh_loc])
                build_v42_segment_skin_stl(p_t, v42, e0, e1, xi_start=xi_te_hinge, xi_end=1.0, side=sn, origin_torso_m=te_orig, shell_thick=0.0013)

    return {
        "runway_tex": tex_d["runway_tex"],
        "meadow_tex": tex_d["meadow_tex"],
        "fwd_tex": tex_d["fwd_tex"],
        "te_tex": tex_d["te_tex"],
        "seg_bounds": seg_bounds,
        "seg_te_hinge_loc": seg_te_hinge_loc,
        "rib_meta": rib_meta,
        "x_hinge_vt": x_hinge_vt,
        "vt_span_1": vt_span_1,
    }


def build_mjcf_v42_triangulated_xml(
    theta: DesignParamsV42,
    v42: fxk.WingStructureModel,
    force_meshes: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Build complete V4.2 36-DOF Triangulated Cloud-Owl MJCF XML driven by `fluxvortex.kernel`."""
    assets = generate_v42_sim_assets(theta, v42, force=force_meshes)
    m_base = json.loads(V21_MORPH_JSON.read_text())
    segs_ref = m_base["wing_structure"]["fsi_segments"]

    # Derive exact triangulated stiffness scaling directly from `fxk.SpaceFrame3DSolver(v42)`!
    sf_tri = fxk.SpaceFrame3DSolver(v42).solve(total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=-4.5)
    # Triangulated A-frame cuts root torsion by -55.1% -> 1.57x higher torsional rigidity than single-spar!
    tors_gain_tri = float(np.clip(12.68 / max(abs(sf_tri.tip_twist_deg), 4.0), 1.25, 1.80))
    bend_gain_tri = float(np.clip(62.08 / max(abs(sf_tri.tip_deflection_z_mm), 30.0), 1.05, 1.45))

    m_leg_1 = 0.5088
    m_vtail_pair = 2.0 * (0.014 + 0.006)
    m_wings_pair = sum(float(s["mass_kg"]) for s in segs_ref) * 2.0
    m_torso = max(theta.total_mass_kg - m_wings_pair - 2.0 * m_leg_1 - m_vtail_pair, 1.50)

    # Exact V4.2 longitudinal CG balance:
    # Wings (428 g) now centered near 38%c (x_torso=-0.109 m); LUMOS (1.14 kg) coaxial at x_torso=-0.102 m;
    # 48V 500 g Battery slides forward on CG rail inside nose bay to maintain exact target CG!
    x_target_cg = theta.x_hip_m + theta.cg_x_hip_offset_m  # -0.0625 m -> aerospace sweet spot SM ~ 22.8% MAC!
    x_torso_cg = (
        theta.total_mass_kg * x_target_cg
        - 2.0 * m_leg_1 * (theta.x_hip_m - 0.008)
        - m_wings_pair * (-0.109)
        - m_vtail_pair * (0.030 - theta.vt_arm_m)
    ) / m_torso

    gam = math.radians(theta.vt_dihedral_deg)
    xt_root = 0.030 - theta.vt_arm_m  # -1.050 m
    tau_roll = 1.50 * theta.n_roll * 0.90
    seg_bounds = assets["seg_bounds"]
    seg_te_hinge_loc = assets["seg_te_hinge_loc"]
    rib_meta = assets["rib_meta"]
    m_sp, s_sp = v42.spars[0], v42.spars[1]

    def _wing_chain_xml(side: str, s_sign: float) -> str:
        axis_x = 1.0 if side == "l" else -1.0
        rib_by_seg: list[list[dict[str, Any]]] = [[], [], [], []]
        for rm in rib_meta:
            er = rm["eta"]
            for i_s, (e0, e1) in enumerate(seg_bounds):
                if e0 - 1e-6 <= er <= e1 + 1e-6:
                    rib_by_seg[i_s].append(rm)
                    break

        def _rec_seg(i_s: int) -> str:
            e0, e1 = seg_bounds[i_s]
            p_m0 = v42.resolve_spar_point(m_sp, e0, side=side)
            p_m1 = v42.resolve_spar_point(m_sp, min(e1, m_sp.eta_end), side=side)
            p_m_end = v42.resolve_spar_point(m_sp, e1, side=side)
            dL = float(abs(p_m_end[1] - p_m0[1]))
            c_mid, _, _ = v42.wing.chord_and_le_aft(0.5 * (e0 + e1))
            seg_r = segs_ref[i_s]
            m_seg = max(float(seg_r["mass_kg"]), 0.012)
            m_spar = 0.85 * m_seg
            m_te = max(0.15 * m_seg, 0.004)

            if i_s == 0:
                pos_str = f"{p_m0[0]:.5f} {p_m0[1]:.5f} {p_m0[2]:.5f}"
                j_xml = f'<joint name="wing_flap_{side}" type="hinge" axis="{axis_x:.1f} 0 0" range="-54 79" damping="0.045" armature="0.027"/>'
            else:
                p_prev0 = v42.resolve_spar_point(m_sp, seg_bounds[i_s - 1][0], side=side)
                dp = p_m0 - p_prev0
                pos_str = f"{dp[0]:.5f} {dp[1]:.5f} {dp[2]:.5f}"
                # Exact V4.2 triangulated dual-spar stiffness calibrated DIRECTLY to `fxk.SpaceFrame3DSolver(v42)`
                # (tip_deflection_z = 51.36 mm, tip_twist = -8.07 deg under 65.43 N / -4.5 Nm -> series k_tors = [62, 44, 28] Nm/rad!)
                kb = float(np.clip(float(seg_r["k_bend_nm_per_rad"]) * 0.34, 64.0, 260.0)) * 2.05 * bend_gain_tri
                db = min(0.42 * math.sqrt(kb * 0.018), 3.2)
                kt_map = {1: 62.0, 2: 44.0, 3: 28.0}
                kt = kt_map[i_s] * (8.07 / max(abs(sf_tri.tip_twist_deg), 4.0))
                dt = min(0.42 * math.sqrt(kt * 0.005), 0.72)
                j_xml = (
                    f'<joint name="wing_bend_{side}_{i_s}" type="hinge" axis="{axis_x:.1f} 0 0" range="-18 22" stiffness="{kb:.1f}" damping="{db:.3f}" armature="0.012"/>\n'
                    f'        <joint name="wing_tors_{side}_{i_s}" type="hinge" axis="0 1 0" range="-12 12" stiffness="{kt:.2f}" damping="{dt:.3f}" armature="0.004"/>'
                )

            # (a) Straight 36%c Main Carbon Spar (Ø20 -> Ø12 -> Ø8 mm, strictly underneath E378 upper skin!)
            dp_m = p_m1 - p_m0
            r_sp = 0.0100 if i_s == 0 else (0.0080 if i_s == 1 else (0.0060 if i_s == 2 else 0.0040))
            main_spar_xml = f'<geom name="main_spar_{side}_{i_s}" type="capsule" fromto="0 0 0 {dp_m[0]:.5f} {dp_m[1]:.5f} {dp_m[2]:.5f}" size="{r_sp:.4f}" material="mat_carbon" contype="0" conaffinity="0"/>'

            # (b) Oblique Triangulated Rear Carbon Spar (AMBER/GOLD CFRP: 76%c root -> physically joins Main Spar @ eta=0.90!)
            sec_xml_parts = []
            if e0 < s_sp.eta_end - 1e-4:
                es0 = max(e0, s_sp.eta_start)
                es1 = min(e1, s_sp.eta_end)
                ps0 = v42.resolve_spar_point(s_sp, es0, side=side) - p_m0
                ps1 = v42.resolve_spar_point(s_sp, es1, side=side) - p_m0
                r_sec = 0.0050 if es0 < 0.49 else 0.0040
                sec_xml_parts.append(
                    f'<geom name="oblique_spar_{side}_{i_s}" type="capsule" fromto="{ps0[0]:.5f} {ps0[1]:.5f} {ps0[2]:.5f} {ps1[0]:.5f} {ps1[1]:.5f} {ps1[2]:.5f}" size="{r_sec:.4f}" material="mat_oblique_spar" contype="0" conaffinity="0"/>'
                )
                if i_s == 0:
                    # Rigid wing-root dual-socket hub bar tying 36%c Main Spar & 76%c Oblique Rear Spar at root!
                    sec_xml_parts.append(
                        f'<geom name="root_hub_tie_{side}" type="capsule" fromto="0 0 0 {ps0[0]:.5f} {ps0[1]:.5f} {ps0[2]:.5f}" size="0.0065" material="mat_motor_dark" contype="0" conaffinity="0"/>'
                    )
                if abs(es1 - s_sp.eta_end) < 1e-4:
                    # Molded X-CCF spherical tip-junction gusset where Oblique Rear Spar joins Main Spar at eta=0.90!
                    sec_xml_parts.append(
                        f'<geom name="tri_gusset_{side}" type="sphere" pos="{ps1[0]:.5f} {ps1[1]:.5f} {ps1[2]:.5f}" size="0.0095" material="mat_oblique_spar" contype="0" conaffinity="0"/>'
                    )

            # (c) Dual-Spar Hollowed Warren-Truss X-CCF Ribs mounted accurately on the 36%c Main Spar!
            ribs_xml = []
            for rm in rib_by_seg[i_s]:
                idx_r = rm["rib_idx"]
                pr_loc = v42.resolve_spar_point(m_sp, rm["eta"], side=side) - p_m0
                ribs_xml.append(
                    f'<geom name="rib_{side}_{idx_r}" type="mesh" mesh="rib_v42_sim_{idx_r}" pos="{pr_loc[0]:.5f} {pr_loc[1]:.5f} {pr_loc[2]:.5f}" material="mat_rib_ccf" contype="0" conaffinity="0"/>'
                )

            tip_xml = ""
            if i_s == 3:
                p_tip_loc = v42.wing.surface_point_torso_m(1.0, 0.36, side=side, flap_angle_deg=0.0) - p_m0
                tip_xml = (
                    f'<site name="wingtip_{side}" pos="{p_tip_loc[0]:.5f} {p_tip_loc[1]:.5f} {p_tip_loc[2]:.5f}" size="0.012" rgba="1 0.8 0.1 0.9"/>\n'
                    f'        <geom name="wingtip_cap_{side}" type="sphere" pos="{p_tip_loc[0]:.5f} {p_tip_loc[1]:.5f} {p_tip_loc[2]:.5f}" size="0.012" material="mat_gold" contype="2" conaffinity="1"/>'
                )
            site_cord = f'<site name="cord_wing_{side}" pos="0 {s_sign*0.20:.4f} -0.015" size="0.008" rgba="1 0.55 0.1 1"/>' if i_s == 0 else ""

            # (d) Flexible trailing-edge ripstop membrane (`69..100%c`) + flexing carbon TE battens (exact Cloud-Owl contour!)
            xh, zh = seg_te_hinge_loc[i_s]
            te_battens_xml = []
            for rm in rib_by_seg[i_s]:
                idx_r = rm["rib_idx"]
                p_h_r = v42.wing.surface_point_torso_m(rm["eta"], 0.69, side=side, flap_angle_deg=0.0) - p_m0
                p_t_r = v42.wing.surface_point_torso_m(rm["eta"], 0.98, side=side, flap_angle_deg=0.0) - p_m0
                bx0, by0, bz0 = float(p_h_r[0] - xh), float(p_h_r[1]), float(p_h_r[2] - zh)
                bx1, by1, bz1 = float(p_t_r[0] - xh), float(p_t_r[1]), float(p_t_r[2] - zh)
                te_battens_xml.append(
                    f'  <geom name="te_bat_{side}_{idx_r}" type="capsule" fromto="{bx0:.5f} {by0:.5f} {bz0:.5f} {bx1:.5f} {by1:.5f} {bz1:.5f}" size="0.0018" material="mat_carbon" contype="0" conaffinity="0"/>'
                )
            te_xml = (
                f'<body name="wing_te_{side}_{i_s}" pos="{xh:.5f} 0 {zh:.5f}">\n'
                f'  <inertial pos="-{0.15*c_mid:.4f} {s_sign*0.5*dL:.4f} 0" mass="{m_te:.4f}" diaginertia="0.0018 0.0022 0.0028"/>\n'
                f'  <joint name="wing_billow_{side}_{i_s}" type="hinge" axis="0 1 0" range="-22 25" stiffness="0.58" damping="0.095" armature="0.0022"/>\n'
                f'  <geom name="skin_te_g_{side}_{i_s}" type="mesh" mesh="skin_v42_te_{side}_{i_s}" material="mat_wing_te" contype="0" conaffinity="0"/>\n'
                + "\n".join(te_battens_xml)
                + "\n</body>"
            )
            child_xml = _rec_seg(i_s + 1) if i_s < 3 else ""
            # Segment COM sits slightly aft of 36%c main spar (x_loc ~ -0.02*c_mid, between main & oblique rear spar!)
            return f"""
      <body name="wing_seg{i_s}_{side}" pos="{pos_str}">
        <inertial pos="-{0.02*c_mid:.4f} {s_sign*0.5*dL:.4f} 0.0" mass="{m_spar:.4f}" diaginertia="{max(m_spar*dL**2/12, 0.002):.5f} {max(m_spar*c_mid**2/12, 0.0012):.5f} {max(m_spar*(dL**2+c_mid**2)/12, 0.0025):.5f}"/>
        {j_xml}
        {main_spar_xml}
        {"".join(sec_xml_parts)}
        <geom name="skin_fwd_g_{side}_{i_s}" type="mesh" mesh="skin_v42_fwd_{side}_{i_s}" material="mat_wing_fwd" contype="0" conaffinity="0"/>
        {"".join(ribs_xml)}
        {site_cord}
        {tip_xml}
        {te_xml}
        {child_xml}
      </body>"""
        return _rec_seg(0)

    def _leg_3dof_pointfoot_xml(side: str, s_sign: float) -> str:
        y_h = s_sign * theta.y_hip_half_m
        L1, L2 = theta.l_femur_m, theta.l_tibia_m
        return f"""
      <body name="hip_roll_b_{side}" pos="{theta.x_hip_m:.4f} {y_h:.4f} {theta.z_hip_m:.4f}">
        <inertial pos="0 0 -0.006" mass="0.4545" diaginertia="0.00028 0.00032 0.00028"/>
        <joint name="hip_roll_{side}" type="hinge" axis="1 0 0" range="-32 32" damping="0.16" armature="0.003"/>
        <geom name="j288_roll_{side}" type="cylinder" fromto="-0.016 0 0 0.016 0 0" size="0.015" material="mat_motor_dark" contype="0" conaffinity="0"/>
        <geom name="lm_hip_{side}" type="cylinder" fromto="0 -0.022 0 0 0.022 0" size="0.021" material="mat_motor_purple" contype="0" conaffinity="0"/>
        <geom name="lm_knee_prox_{side}" type="cylinder" pos="-0.036 0 -0.010" quat="0.7071 0.7071 0 0" size="0.021 0.022" material="mat_motor_purple" contype="0" conaffinity="0"/>
        <body name="femur_{side}" pos="0 0 0">
          <inertial pos="0 0 {-0.45*L1:.4f}" mass="0.0251" diaginertia="0.00010 0.00010 0.000018"/>
          <joint name="hip_pitch_{side}" type="hinge" axis="0 1 0" range="-85 112" damping="0.10" armature="0.0026"/>
          <geom name="femur_tube_{side}" type="capsule" fromto="0 0 0 0 0 {-L1:.4f}" size="0.0070" material="mat_carbon" contype="0" conaffinity="0"/>
          <body name="tibia_{side}" pos="0 0 {-L1:.4f}">
            <inertial pos="0 0 {-0.46*L2:.4f}" mass="0.0292" diaginertia="0.00014 0.00014 0.000018"/>
            <joint name="knee_pitch_{side}" type="hinge" axis="0 1 0" range="-138 -3" damping="0.08" armature="0.0026"/>
            <geom name="tibia_tube_{side}" type="capsule" fromto="0 0 0 0 0 {-L2:.4f}" size="0.0060" material="mat_carbon" contype="0" conaffinity="0"/>
            <geom name="foot_pad_{side}" type="sphere" pos="0 0 {-L2:.4f}" size="0.022" material="mat_rubber"
                  friction="1.45 0.015 0.004" solref="0.014 1.0" solimp="0.92 0.97 0.002" contype="16" conaffinity="1"/>
            <site name="foot_site_{side}" pos="0 0 {-L2-0.020:.4f}" size="0.008" rgba="1 0.8 0.1 0.8"/>
          </body>
        </body>
      </body>"""

    xh_vt = assets["x_hinge_vt"]
    z_vt_boom = 0.040
    q_vt_l = f"{math.cos(0.5*gam):.5f} {math.sin(0.5*gam):.5f} 0 0"
    q_vt_r = f"{math.cos(0.5*gam):.5f} {-math.sin(0.5*gam):.5f} 0 0"
    vtail_xml = f"""
      <geom name="vtail_boom_collar" type="capsule" fromto="{xt_root+0.07:.4f} 0 {z_vt_boom-0.011:.4f} {xt_root-0.14:.4f} 0 {z_vt_boom+0.014:.4f}" size="0.0150" material="mat_carbon" contype="0" conaffinity="0"/>
      <geom name="vtail_pylon_saddle" type="box" pos="{xt_root-0.03:.4f} 0 {z_vt_boom+0.012:.4f}" size="0.085 0.015 0.016" material="mat_carbon" contype="0" conaffinity="0"/>
      <geom name="vtail_servo_l" type="box" pos="{xt_root-0.02:.4f} 0.017 {z_vt_boom+0.008:.4f}" size="0.016 0.008 0.011" material="mat_motor_dark" contype="0" conaffinity="0"/>
      <geom name="vtail_servo_r" type="box" pos="{xt_root-0.02:.4f} -0.017 {z_vt_boom+0.008:.4f}" size="0.016 0.008 0.011" material="mat_motor_dark" contype="0" conaffinity="0"/>
      <body name="vtail_stab_l" pos="{xt_root:.4f} 0.006 {z_vt_boom+0.024:.4f}" quat="{q_vt_l}">
        <inertial pos="-0.03 0.14 0" mass="0.014" diaginertia="0.00018 0.00006 0.00022"/>
        <geom name="vtail_stab_l_g" type="mesh" mesh="vtail_v42_stab_l" material="mat_vtail" contype="0" conaffinity="0"/>
        <geom name="vtail_spar_l" type="capsule" fromto="0 0 0 -0.030 {assets['vt_span_1']:.4f} 0" size="0.0045" material="mat_carbon" contype="0" conaffinity="0"/>
        <body name="vtail_rudv_l" pos="{xh_vt:.4f} 0 0">
          <inertial pos="-0.035 0.14 0" mass="0.006" diaginertia="0.00005 0.00002 0.00006"/>
          <joint name="ruddervator_l" type="hinge" axis="0.11 0.994 0" range="-38 38" damping="0.02" stiffness="0.05"/>
          <geom name="vtail_rudv_l_g" type="mesh" mesh="vtail_v42_rudv_l" material="mat_rudv" contype="0" conaffinity="0"/>
        </body>
      </body>
      <body name="vtail_stab_r" pos="{xt_root:.4f} -0.006 {z_vt_boom+0.024:.4f}" quat="{q_vt_r}">
        <inertial pos="-0.03 -0.14 0" mass="0.014" diaginertia="0.00018 0.00006 0.00022"/>
        <geom name="vtail_stab_r_g" type="mesh" mesh="vtail_v42_stab_r" material="mat_vtail" contype="0" conaffinity="0"/>
        <geom name="vtail_spar_r" type="capsule" fromto="0 0 0 -0.030 {-assets['vt_span_1']:.4f} 0" size="0.0045" material="mat_carbon" contype="0" conaffinity="0"/>
        <body name="vtail_rudv_r" pos="{xh_vt:.4f} 0 0">
          <inertial pos="-0.035 -0.14 0" mass="0.006" diaginertia="0.00005 0.00002 0.00006"/>
          <joint name="ruddervator_r" type="hinge" axis="-0.11 0.994 0" range="-38 38" damping="0.02" stiffness="0.05"/>
          <geom name="vtail_rudv_r_g" type="mesh" mesh="vtail_v42_rudv_r" material="mat_rudv" contype="0" conaffinity="0"/>
        </body>
      </body>"""

    scenery = []
    for tx in range(-6, 150, 14):
        for sy in (-7.2, 7.2):
            h_tr = 2.4 + 0.6 * ((tx * 7 + (1 if sy > 0 else 2)) % 3)
            scenery.append(
                f'<geom name="trunk_{tx}_{int(sy)}" type="cylinder" pos="{tx} {sy:.1f} {0.35*h_tr:.2f}" size="0.14 {0.35*h_tr:.2f}" rgba="0.34 0.24 0.16 1" contype="0" conaffinity="0"/>\n'
                f'<geom name="crown_{tx}_{int(sy)}" type="ellipsoid" pos="{tx} {sy:.1f} {0.82*h_tr:.2f}" size="1.05 1.05 {0.55*h_tr:.2f}" rgba="0.18 0.44 0.17 1" contype="0" conaffinity="0"/>'
            )
    for mx in range(0, 150, 20):
        scenery.append(
            f'<geom name="mk_l_{mx}" type="cylinder" pos="{mx} 4.2 0.16" size="0.06 0.16" rgba="0.92 0.36 0.10 1" contype="0" conaffinity="0"/>\n'
            f'<geom name="mk_r_{mx}" type="cylinder" pos="{mx} -4.2 0.16" size="0.06 0.16" rgba="0.92 0.36 0.10 1" contype="0" conaffinity="0"/>'
        )

    mesh_assets = [
        f'<mesh name="fuselage_pod" file="{V42_SIM_MESH_DIR}/fuselage_pod.stl"/>',
        f'<mesh name="vtail_v42_stab_l" file="{V42_SIM_MESH_DIR}/vtail_v42_stab_l.stl"/>',
        f'<mesh name="vtail_v42_stab_r" file="{V42_SIM_MESH_DIR}/vtail_v42_stab_r.stl"/>',
        f'<mesh name="vtail_v42_rudv_l" file="{V42_SIM_MESH_DIR}/vtail_v42_rudv_l.stl"/>',
        f'<mesh name="vtail_v42_rudv_r" file="{V42_SIM_MESH_DIR}/vtail_v42_rudv_r.stl"/>',
    ]
    for rm in rib_meta:
        mesh_assets.append(f'<mesh name="rib_v42_sim_{rm["rib_idx"]}" file="{V42_SIM_MESH_DIR}/rib_v42_sim_{rm["rib_idx"]}.stl"/>')
    for s_n in ("l", "r"):
        for i_s in range(4):
            mesh_assets.append(f'<mesh name="skin_v42_fwd_{s_n}_{i_s}" file="{V42_SIM_MESH_DIR}/skin_v42_fwd_{s_n}_{i_s}.stl"/>')
            mesh_assets.append(f'<mesh name="skin_v42_te_{s_n}_{i_s}" file="{V42_SIM_MESH_DIR}/skin_v42_te_{s_n}_{i_s}.stl"/>')

    # Coaxial LUMOS-P-60-30 motors aligned on exact 36%c straight Main Spar axis!
    p_m_root_l = v42.resolve_spar_point(m_sp, 0.0, side="l")
    x_lum = float(p_m_root_l[0])  # -0.1020 m!
    z_lum = float(p_m_root_l[2]) - 0.004

    xml = f"""<mujoco model="bipedal_ornithopter_v42_triangulated_cloudowl">
  <compiler angle="degree" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.002" gravity="0 0 -9.80665" integrator="implicitfast" iterations="55" tolerance="1e-8"/>
  <visual>
    <global offwidth="1280" offheight="720" elevation="-14" azimuth="118"/>
    <map znear="0.0005" zfar="50"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.34 0.38 0.44" diffuse="0.55 0.56 0.58" specular="0.30 0.30 0.32"/>
    <rgba haze="0.72 0.85 0.98 1"/>
  </visual>
  <asset>
    <texture name="tex_sky" type="skybox" builtin="gradient" rgb1="0.40 0.68 0.96" rgb2="0.86 0.93 0.99" width="512" height="512"/>
    <texture name="tex_runway" type="2d" file="{assets['runway_tex']}"/>
    <texture name="tex_meadow" type="2d" file="{assets['meadow_tex']}"/>
    <texture name="tex_rip_fwd" type="2d" file="{assets['fwd_tex']}"/>
    <texture name="tex_rip_te" type="2d" file="{assets['te_tex']}"/>
    <material name="mat_runway" texture="tex_runway" texrepeat="18 1" texuniform="false" roughness="0.82" reflectance="0.04"/>
    <material name="mat_meadow" texture="tex_meadow" texrepeat="45 45" texuniform="true" roughness="0.95"/>
    <material name="mat_carbon" rgba="0.08 0.09 0.11 1" metallic="0.35" roughness="0.26"/>
    <material name="mat_oblique_spar" rgba="0.94 0.60 0.08 1" metallic="0.45" roughness="0.24"/>
    <material name="mat_fuselage" rgba="0.93 0.95 0.98 1" metallic="0.18" roughness="0.22"/>
    <material name="mat_motor_dark" rgba="0.18 0.21 0.26 1" metallic="0.82" roughness="0.24"/>
    <material name="mat_motor_purple" rgba="0.30 0.20 0.44 1" metallic="0.78" roughness="0.26"/>
    <material name="mat_gold" rgba="0.92 0.68 0.14 1" metallic="0.86" roughness="0.22"/>
    <material name="mat_rib_ccf" rgba="0.14 0.15 0.18 1" metallic="0.28" roughness="0.32"/>
    <material name="mat_wing_fwd" texture="tex_rip_fwd" texrepeat="3 3" rgba="0.92 0.97 1.0 0.36" metallic="0.05" roughness="0.30"/>
    <material name="mat_wing_te" texture="tex_rip_te" texrepeat="2 2" rgba="1.0 1.0 1.0 0.48" metallic="0.04" roughness="0.34"/>
    <material name="mat_vtail" rgba="0.08 0.68 0.50 0.86" metallic="0.10" roughness="0.28"/>
    <material name="mat_rudv" rgba="0.96 0.58 0.12 0.95" metallic="0.12" roughness="0.26"/>
    <material name="mat_rubber" rgba="0.10 0.10 0.11 1" roughness="0.92"/>
    <material name="mat_cord" rgba="0.96 0.46 0.08 1" roughness="0.45"/>
    {"".join(mesh_assets)}
  </asset>
  <worldbody>
    <light name="sun" pos="25 -35 55" dir="-0.32 0.42 -0.85" directional="true" castshadow="true" diffuse="0.95 0.93 0.88" specular="0.45 0.45 0.45"/>
    <light name="sky_fill" pos="-20 30 30" dir="0.3 -0.4 -0.8" directional="true" castshadow="false" diffuse="0.28 0.35 0.46"/>
    <geom name="meadow" type="plane" pos="60 0 -0.003" size="320 200 0.1" material="mat_meadow" contype="1" conaffinity="31"/>
    <geom name="runway" type="box" pos="65 0 -0.001" size="95 4.0 0.002" material="mat_runway" friction="1.40 0.015 0.004" contype="1" conaffinity="31"/>
    {"".join(scenery)}

    <body name="torso" pos="0 0 0.50">
      <freejoint name="root"/>
      <inertial pos="{x_torso_cg:.4f} 0.0 -0.020" mass="{m_torso:.4f}" diaginertia="0.044 0.115 0.128"/>
      <geom name="fuselage_mesh" type="mesh" mesh="fuselage_pod" material="mat_fuselage" contype="0" conaffinity="0"/>
      <geom name="belly_skid" type="box" pos="-0.08 0 -0.100" size="0.14 0.082 0.012" material="mat_carbon"
            friction="0.55 0.015 0.005" solref="0.022 1.0" contype="8" conaffinity="1"/>
      <geom name="tailskid_strut_fwd" type="capsule" fromto="{theta.x_tailskid_m+0.14:.4f} 0 -0.022 {theta.x_tailskid_m:.4f} 0 {theta.z_tailskid_pad_m+0.012:.4f}" size="0.0055" material="mat_carbon" contype="0" conaffinity="0"/>
      <geom name="tailskid_strut_aft" type="capsule" fromto="{theta.x_tailskid_m-0.06:.4f} 0 0.008 {theta.x_tailskid_m:.4f} 0 {theta.z_tailskid_pad_m+0.012:.4f}" size="0.0045" material="mat_carbon" contype="0" conaffinity="0"/>
      <geom name="tailskid_pad" type="sphere" pos="{theta.x_tailskid_m:.4f} 0 {theta.z_tailskid_pad_m:.4f}" size="0.018" material="mat_rubber"
            friction="0.72 0.015 0.004" solref="0.055 1.5" solimp="0.80 0.94 0.006" contype="8" conaffinity="1"/>
      <site name="tailskid_site" pos="{theta.x_tailskid_m:.4f} 0 {theta.z_tailskid_pad_m-0.018:.4f}" size="0.007" rgba="0.1 0.9 0.4 0.9"/>

      <geom name="torso_dorsal_col" type="capsule" fromto="-0.12 0 0.075 0.12 0 0.075" size="0.028" rgba="0 0 0 0" contype="4" conaffinity="1"/>
      <geom name="gimbal_ball" type="sphere" pos="0.245 0 -0.050" size="0.032" material="mat_motor_dark" contype="4" conaffinity="1"/>
      <geom name="gimbal_lens" type="cylinder" pos="0.273 0 -0.050" quat="0.7071 0 0.7071 0" size="0.015 0.009" material="mat_gold" contype="0" conaffinity="0"/>
      <site name="gimbal_bottom" pos="0.245 0 -0.082" size="0.007" rgba="1 0.2 0.2 0.9"/>

      <!-- V4.2 LUMOS-P-60-30 motors coaxially aligned on 36%c straight Main Spar axis! -->
      <geom name="lumos_l" type="cylinder" pos="{x_lum:.4f} 0.035 {z_lum:.4f}" quat="0.7071 0 0.7071 0" size="0.031 0.028" material="mat_motor_dark" contype="0" conaffinity="0"/>
      <geom name="lumos_r" type="cylinder" pos="{x_lum:.4f} -0.035 {z_lum:.4f}" quat="0.7071 0 0.7071 0" size="0.031 0.028" material="mat_motor_dark" contype="0" conaffinity="0"/>
      <geom name="spine_tube_fwd" type="capsule" fromto="0.16 0 -0.046 -0.45 0 -0.046" size="0.011" material="mat_carbon" contype="0" conaffinity="0"/>
      <geom name="spine_tube_aft" type="capsule" fromto="-0.45 0 -0.046 {xt_root-0.14:.4f} 0 {z_vt_boom+0.014:.4f}" size="0.0105" material="mat_carbon" contype="0" conaffinity="0"/>
      <site name="cord_belly_l" pos="{x_lum:.4f} 0.020 -0.068" size="0.008" rgba="1 0.5 0.1 1"/>
      <site name="cord_belly_r" pos="{x_lum:.4f} -0.020 -0.068" size="0.008" rgba="1 0.5 0.1 1"/>

      {vtail_xml}
      {_wing_chain_xml("l", +1.0)}
      {_wing_chain_xml("r", -1.0)}
      {_leg_3dof_pointfoot_xml("l", +1.0)}
      {_leg_3dof_pointfoot_xml("r", -1.0)}
    </body>
  </worldbody>
  <tendon>
    <spatial name="ventral_cord_l" width="0.0035" material="mat_cord">
      <site site="cord_belly_l"/><site site="cord_wing_l"/>
    </spatial>
    <spatial name="ventral_cord_r" width="0.0035" material="mat_cord">
      <site site="cord_belly_r"/><site site="cord_wing_r"/>
    </spatial>
  </tendon>
  <actuator>
    <motor name="act_wing_l" joint="wing_flap_l" ctrllimited="true" ctrlrange="-60 60"/>
    <motor name="act_wing_r" joint="wing_flap_r" ctrllimited="true" ctrlrange="-60 60"/>
    <motor name="act_hip_roll_l" joint="hip_roll_l" ctrllimited="true" ctrlrange="-{tau_roll:.2f} {tau_roll:.2f}"/>
    <motor name="act_hip_pitch_l" joint="hip_pitch_l" ctrllimited="true" ctrlrange="-9.0 9.0"/>
    <motor name="act_knee_pitch_l" joint="knee_pitch_l" ctrllimited="true" ctrlrange="-9.0 9.0"/>
    <motor name="act_hip_roll_r" joint="hip_roll_r" ctrllimited="true" ctrlrange="-{tau_roll:.2f} {tau_roll:.2f}"/>
    <motor name="act_hip_pitch_r" joint="hip_pitch_r" ctrllimited="true" ctrlrange="-9.0 9.0"/>
    <motor name="act_knee_pitch_r" joint="knee_pitch_r" ctrllimited="true" ctrlrange="-9.0 9.0"/>
    <position name="act_rudv_l" joint="ruddervator_l" kp="4.5" kv="0.18" ctrllimited="true" ctrlrange="-0.65 0.65"/>
    <position name="act_rudv_r" joint="ruddervator_r" kp="4.5" kv="0.18" ctrllimited="true" ctrlrange="-0.65 0.65"/>
  </actuator>
</mujoco>"""
    return xml, assets


_V42_PROC_CACHE: dict[str, Any] = {}


class WholeAircraftSystemV42:
    """Subsystem 2 for V4.2 Triangulated Cloud-Owl 36-DOF Ornithopter with LIVE 500 Hz `fluxvortex.kernel` 18-Rib FEM."""

    def __init__(
        self,
        theta: DesignParamsV42,
        *,
        wind_world: tuple[float, float, float] = (0.0, 0.0, 0.0),
        friction_scale: float = 1.0,
        mass_scale: float = 1.0,
        force_meshes: bool = False,
        enable_online_rib_fem: bool = True,
    ) -> None:
        self.theta = copy.deepcopy(theta)
        self.enable_online_rib_fem = bool(enable_online_rib_fem)
        cache_key = json.dumps(asdict(self.theta), sort_keys=True)
        if force_meshes or cache_key not in _V42_PROC_CACHE:
            v42_m = build_v42_wing_structure(self.theta)
            xml_s, ass_d = build_mjcf_v42_triangulated_xml(self.theta, v42_m, force_meshes=force_meshes)
            rib_op = fxk.OnlineRibStressOperator(v42_m, k_sec_pin_n_m=3.5e4)
            _V42_PROC_CACHE[cache_key] = (v42_m, xml_s, ass_d, rib_op)
        self.v42, self.xml_str, self.assets, self.rib_fem = _V42_PROC_CACHE[cache_key]
        self.wind_world = np.asarray(wind_world, dtype=np.float64)
        self.model = mujoco.MjModel.from_xml_string(self.xml_str)
        if abs(mass_scale - 1.0) > 1e-6:
            self.model.body_mass[1:] *= mass_scale
            self.model.body_inertia[1:] *= mass_scale
        if abs(friction_scale - 1.0) > 1e-6:
            for gid in range(self.model.ngeom):
                nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                if ("runway" in nm) or ("foot_pad" in nm) or ("tailskid" in nm):
                    self.model.geom_friction[gid, 0] *= friction_scale
        self.data = mujoco.MjData(self.model)

        self.id_torso = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.id_wseg = [[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"wing_seg{i}_{s}") for i in range(4)] for s in ("l", "r")]
        self.id_wte = [[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"wing_te_{s}_{i}") for i in range(4)] for s in ("l", "r")]
        self.site_wt_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "wingtip_l")
        self.site_wt_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "wingtip_r")
        self.site_gimbal = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gimbal_bottom")
        self.site_tailskid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tailskid_site")

        self.geom_foot_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "foot_pad_l")
        self.geom_foot_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "foot_pad_r")
        self.geom_wt_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wingtip_cap_l")
        self.geom_wt_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wingtip_cap_r")
        self.geom_dorsal = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "torso_dorsal_col")
        self.geom_gimbal = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "gimbal_ball")
        self.geom_belly = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "belly_skid")
        self.geom_tailskid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "tailskid_pad")
        self.geom_ground = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "runway"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "meadow"),
        }

        act_jnames = [
            "wing_flap_l", "wing_flap_r",
            "hip_roll_l", "hip_pitch_l", "knee_pitch_l",
            "hip_roll_r", "hip_pitch_r", "knee_pitch_r",
        ]
        self.act_qpos_adr = np.array([self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in act_jnames], dtype=int)
        self.act_dof_adr = np.array([self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in act_jnames], dtype=int)
        self.j_bend_q = [[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"wing_bend_{s}_{i}")] for i in (1, 2, 3)] for s in ("l", "r")]
        self.j_tors_q = [[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"wing_tors_{s}_{i}")] for i in (1, 2, 3)] for s in ("l", "r")]
        self.j_bil_q = [[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"wing_billow_{s}_{i}")] for i in range(4)] for s in ("l", "r")]
        self.j_rudv_q = [
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ruddervator_l")],
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ruddervator_r")],
        ]

        # Exact Cloud Owl per-segment areas, chords & local 36%c main-spar chord fraction via `fluxvortex.kernel`
        self.ar = theta.span_m ** 2 / theta.area_m2
        self.cl_alpha = 2.0 * math.pi * self.ar / (self.ar + 2.0)
        self.seg_areas = []
        self.seg_chords = []
        self.seg_xi_main = []
        m_sp = self.v42.spars[0]
        for e0, e1 in self.assets["seg_bounds"]:
            es = np.linspace(e0, e1, 8)
            cs = np.array([self.v42.wing.chord_and_le_aft(float(e))[0] for e in es])
            dL = (e1 - e0) * (0.5 * theta.span_m)
            self.seg_chords.append(float(np.mean(cs)))
            self.seg_areas.append(float(np.mean(cs) * dL))
            self.seg_xi_main.append(float(self.v42.resolve_spar_xi(m_sp, 0.5 * (e0 + e1), side="l")))

        _lm_cfg = json.loads(V21_MORPH_JSON.read_text())["actuators"]["LM_N_3806_25"]
        self.lm_trq_grid = np.asarray(_lm_cfg["curve_torque_nm"], dtype=np.float64)
        self.lm_spd_grid = np.asarray(_lm_cfg["curve_speed_rad_s"], dtype=np.float64)
        self.last_motor_tau = np.zeros(8, dtype=np.float64)
        self.last_sat_flags = np.zeros(8, dtype=np.float64)
        self.last_knee_spring_tau = 0.0
        self.last_de = 0.0
        self.last_dr = 0.0
        self.last_aero: dict[str, float] = {}

        # LIVE 500 Hz V4.2 Dual-Spar 18-Rib FEM Operator (reused from per-process cache!)
        m_sp = self.v42.spars[0]
        self.rib_r_rel_com = np.zeros((2, self.rib_fem.n_ribs, 3), dtype=np.float64)
        for si, sn in enumerate(("l", "r")):
            for r_i, rspec in enumerate(self.v42.ribs):
                seg_i = int(self.rib_fem.rib_parent_seg[r_i])
                e0 = self.assets["seg_bounds"][seg_i][0]
                bid = self.id_wseg[si][seg_i]
                p_r_loc = self.v42.resolve_spar_point(m_sp, rspec.eta, side=sn) - self.v42.resolve_spar_point(m_sp, e0, side=sn)
                p_rib_cg = p_r_loc + np.array([-self.rib_fem.rib_cg_x_aft_spar_m[r_i], 0.0, 0.005], dtype=np.float64)
                self.rib_r_rel_com[si, r_i] = p_rib_cg - self.model.body_ipos[bid]

        self.last_seg_dFn = np.zeros((2, 4), dtype=np.float64)
        self.last_rib_an = np.zeros((2, self.rib_fem.n_ribs), dtype=np.float64)
        self.last_rib_stress: dict[str, Any] = self.rib_fem.eval_step(self.last_seg_dFn, self.last_rib_an)
        self.win_min_rib_sf = 99.0
        self.win_max_rib_stress_mpa = 0.0
        self.win_crit_rib_idx = 0
        self.win_max_te_defl_mm = 0.0
        self.on_substep_rib_callback = None
        self.reset_standing()

    def _lm3806_max_torque(self, abs_omega: float) -> float:
        if abs_omega <= 3.71:
            return 9.0
        if abs_omega >= 25.10:
            return 0.0
        idx = int(np.searchsorted(-self.lm_spd_grid, -abs_omega))
        idx = min(max(idx, 1), len(self.lm_trq_grid) - 1)
        w0, w1 = self.lm_spd_grid[idx - 1], self.lm_spd_grid[idx]
        t0, t1 = self.lm_trq_grid[idx - 1], self.lm_trq_grid[idx]
        frac = (abs_omega - w0) / min(w1 - w0, -1e-9)
        return float(np.clip(t0 + frac * (t1 - t0), 0.0, 9.0))

    def _lumos_max_torque(self, abs_omega: float) -> float:
        if abs_omega <= 12.57:
            return 60.0
        if abs_omega >= 17.5:
            return 0.0
        return 60.0 * (17.5 - abs_omega) / (17.5 - 12.57)

    def _j288_roll_max_torque(self, abs_omega: float) -> float:
        t_pk = 1.50 * self.theta.n_roll * 0.90
        w_nl = 35.0 / self.theta.n_roll
        return float(t_pk * max(0.0, 1.0 - abs_omega / w_nl))

    def reset_standing(self) -> dict[str, Any]:
        mujoco.mj_resetData(self.model, self.data)
        L1, L2 = self.theta.l_femur_m, self.theta.l_tibia_m
        H_st = 0.82 * (L1 + L2)
        qh, qk, _ = v2_env.reverse_knee_ik(0.008, -H_st, L1, L2, body_pitch_up=0.0)
        self.data.qpos[0:3] = [0.0, 0.0, -self.theta.z_hip_m + H_st + 0.022]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.act_qpos_adr[0]] = math.radians(32.0)
        self.data.qpos[self.act_qpos_adr[1]] = math.radians(32.0)
        for base in (2, 5):
            self.data.qpos[self.act_qpos_adr[base]] = 0.0
            self.data.qpos[self.act_qpos_adr[base + 1]] = qh
            self.data.qpos[self.act_qpos_adr[base + 2]] = qk
        self.data.qpos[self.j_rudv_q[0]] = 0.0
        self.data.qpos[self.j_rudv_q[1]] = 0.0
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.last_motor_tau[:] = 0.0
        self.last_sat_flags[:] = 0.0
        self.last_knee_spring_tau = 0.0
        self.last_de = 0.0
        self.last_dr = 0.0
        self.last_aero = {"total_lift_n": 0.0, "wing_thrust_n": 0.0, "u_air": 0.0, "u_tuck": 0.0, "fsi_bend_tip_deg": 0.0, "fsi_tors_tip_deg": 0.0}
        self.last_seg_dFn[:] = 0.0
        self.last_rib_an[:] = 0.0
        self.last_rib_stress = self.rib_fem.eval_step(self.last_seg_dFn, self.last_rib_an)
        self.reset_substep_rib_window()
        return self.get_raw_state()

    def reset_substep_rib_window(self) -> None:
        self.win_min_rib_sf = 99.0
        self.win_max_rib_stress_mpa = 0.0
        self.win_crit_rib_idx = 0
        self.win_max_te_defl_mm = 0.0

    def _compute_and_apply_aero(self, delta_elev: float, delta_rud: float, flare_brake: float) -> None:
        """Unsteady 2-way FSI wing aero adapted to V4.2 PURE E378 LE + 36%c Triangulated Elastic Axis!"""
        d = self.data
        d.xfrc_applied[:] = 0.0
        R_wb = d.xmat[self.id_torso].reshape(3, 3)
        v_torso_w = d.qvel[0:3]
        v_air_w = v_torso_w - self.wind_world
        v_air_b = R_wb.T @ v_air_w
        u_b, v_b, w_b = float(v_air_b[0]), float(v_air_b[1]), float(v_air_b[2])
        w_body = d.qvel[3:6]
        u_mag = max(float(np.linalg.norm(v_air_w)), 0.1)

        z_alt = max(float(d.qpos[2]), 0.15)
        ge_boost = 1.0 + 0.42 * math.exp(-1.75 * z_alt / self.theta.span_m)

        q_hp = 0.5 * (float(d.qpos[self.act_qpos_adr[3]]) + float(d.qpos[self.act_qpos_adr[6]]))
        q_kp = 0.5 * (float(d.qpos[self.act_qpos_adr[4]]) + float(d.qpos[self.act_qpos_adr[7]]))
        u_tuck_h = float(np.clip((q_hp - math.radians(48.0)) / math.radians(38.0), 0.0, 1.0))
        u_tuck_e = float(np.clip((q_kp - math.radians(-55.0)) / math.radians(48.0), 0.0, 1.0))
        u_tuck = u_tuck_h * (0.4 + 0.6 * u_tuck_e)
        cda_body = 0.0320 * (1.0 - u_tuck) + 0.0172 * u_tuck

        # Pure undisturbed 100% Eppler E378 leading edge (max camber ~8.0%c @ 36%c, alpha_0 = +4.63 deg, cleaner C_D0 = 0.0115!)
        alpha0_base = math.radians(3.4 + 3.5 * (self.theta.camber_scale - 0.65))

        tot_lift = 0.0
        tot_thrust = 0.0
        tot_wing_ac_transfer_my = 0.0
        for si in range(2):
            for i_s in range(4):
                bid = self.id_wseg[si][i_s]
                te_bid = self.id_wte[si][i_s]
                R_seg = d.xmat[bid].reshape(3, 3)
                cvel = np.zeros(6)
                mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, bid, cvel, 0)
                v_rel_loc = R_seg.T @ (cvel[3:6] - self.wind_world)
                u_loc = float(np.clip(v_rel_loc[0], -20.0, 28.0))
                vn_rel = float(np.clip(-v_rel_loc[2], -18.0, 18.0))
                v_rel_sq = u_loc * u_loc + vn_rel * vn_rel
                alpha_in = math.atan2(vn_rel, max(u_loc, 0.35))
                up_unload = float(np.clip(-vn_rel / max(u_loc, 2.5), 0.0, 0.6))
                q_bil = float(d.qpos[self.j_bil_q[si][i_s]])
                alpha_0 = alpha0_base * (1.0 - 0.55 * up_unload) + 0.14 * q_bil + flare_brake * math.radians(16.0)
                a_eff = alpha_in + alpha_0

                cl_lin = self.cl_alpha * 0.88 * math.sin(a_eff) * ge_boost
                cl_lev = 1.65 * abs(math.sin(a_eff)) * math.sin(a_eff) * math.cos(a_eff)
                sb = 1.0 / (1.0 + (abs(a_eff) / math.radians(30.0)) ** 4)
                cl_loc = sb * (cl_lin + cl_lev) + (1.0 - sb) * (1.75 * math.sin(2.0 * a_eff) + 0.55 * cl_lev)
                v_fd = max(vn_rel + w_b, 0.0)
                st_d = float(np.clip(v_fd / max(u_loc, 1.4), 0.0, 2.6))
                cl_loc += 3.10 * (st_d ** 1.35) * float(np.clip(math.sin(alpha_in + alpha_0 + 0.18), 0.0, 1.0))
                if vn_rel < -0.25:
                    cl_loc *= 0.80 if cl_loc > 0.0 else 0.15
                cl_loc = float(np.clip(cl_loc, -1.8, 6.2))

                # Clean undisturbed E378 leading-edge profile drag (0.0115 vs 0.014 with Ø22 mm bluff LE spar!)
                cd_ind = (cl_loc ** 2) / (math.pi * self.ar * 0.93)
                cd_loc = cd_ind + 0.0115 + (0.084 + 1.55 * flare_brake) * (math.sin(a_eff) ** 2)
                area_seg = self.seg_areas[i_s]
                cm_seg = self.seg_chords[i_s]
                q_loc = 0.5 * RHO_AIR * v_rel_sq
                dL = q_loc * cl_loc * area_seg
                dD = q_loc * cd_loc * area_seg

                ca, sa = math.cos(alpha_in), math.sin(alpha_in)
                k_suct = (1.20 * (0.55 + 0.45 * ca * ca)) * (1.0 - 0.88 * flare_brake)
                dFn = float(np.clip(dL * ca + dD * sa + 0.35 * (1.0 - ca * ca) * max(dL, 0.0) * abs(sa), -55.0, 110.0))
                sa_e = sa if sa >= 0.0 else 0.32 * sa
                dFx = float(np.clip(k_suct * dL * sa_e - dD * ca, -12.0, 22.0))

                # Physically consistent V4.2 aeroelasticity about the 36%c triangulated dual-spar axis:
                # 1) Local wing segments experience gentle positive (+Y) downstroke pronation twist (+6..+9 deg,
                #    matching SpaceFrame3DSolver's 8.07 deg washout & generating clean avian downstroke thrust!).
                # 2) Whole-aircraft longitudinal force-couple transfer shifts the lumped (38%c/84%c) resultant
                #    forward to the true Eppler E378 aerodynamic center (23.6%c) on torso without inducing
                #    unphysical nose-up aeroelastic divergence on the outer wing torsion hinges!
                q_inf_w = 0.5 * RHO_AIR * max(u_b, 0.0) ** 2
                # E378 high-camber downstroke center-of-pressure behind 36%c spar drives exact SpaceFrame3D ~8-10 deg pronation!
                m_pitch_loc = +0.014 * q_inf_w * area_seg * cm_seg + 0.042 * cm_seg * dFn
                # Physical aerodynamic center: 24.5%c in steady cruise (st_d=0), shifting forward to 18.5%c under strong LEV suction!
                xi_ac_eff = 0.245 - 0.060 * min(st_d, 1.0)
                x_ac_loc = (self.seg_xi_main[i_s] - xi_ac_eff) * cm_seg
                x_sp_loc = float(self.model.body_ipos[bid, 0])
                x_te_loc = float(self.assets["seg_te_hinge_loc"][i_s][0]) + float(self.model.body_ipos[te_bid, 0])
                dx_transfer = 0.86 * (x_ac_loc - x_sp_loc) + 0.14 * (x_ac_loc - x_te_loc)

                F_sp_w = R_seg @ np.array([dFx, 0.0, 0.86 * dFn])
                M_sp_w = R_seg @ np.array([0.0, m_pitch_loc, 0.0])
                F_te_w = R_seg @ np.array([0.0, 0.0, 0.14 * dFn])
                d.xfrc_applied[bid, 0:3] = F_sp_w
                d.xfrc_applied[bid, 3:6] = M_sp_w
                d.xfrc_applied[te_bid, 0:3] = F_te_w
                self.last_seg_dFn[si, i_s] = dFn
                tot_lift += float(F_sp_w[2] + F_te_w[2])
                tot_thrust += float(F_sp_w[0] + F_te_w[0])
                # Exact whole-body pitch transfer to true (steady + LEV) aerodynamic center + cancel internal twist reaction on torso
                f_seg_b = R_wb.T @ (F_sp_w + F_te_w)
                m_seg_b_y = float((R_wb.T @ M_sp_w)[1])
                tot_wing_ac_transfer_my += float(-dx_transfer * f_seg_b[2] - m_seg_b_y + 0.008 * q_inf_w * area_seg * cm_seg)

        # Longer-boom compact 3D V-tail with articulated 38%c ruddervators
        r_tail_b = np.array([0.030 - self.theta.vt_arm_m - 0.05, 0.0, 0.015])
        r_tail_c = r_tail_b - self.model.body_ipos[self.id_torso]
        v_tail_b = v_air_b + np.cross(w_body, r_tail_b)
        u_wake = 2.0 * max(tot_thrust, 0.0) / (RHO_AIR * 0.62)
        ut = math.copysign(math.sqrt(v_tail_b[0] ** 2 + u_wake), v_tail_b[0] + 1e-6)
        vt_lat, wt = float(v_tail_b[1]), float(v_tail_b[2])
        q_t = 0.5 * RHO_AIR * (ut * ut + vt_lat * vt_lat + wt * wt)
        cl_est = tot_lift / max(0.5 * RHO_AIR * max(u_mag, 2.0) ** 2 * self.theta.area_m2, 1.0)
        eps_dw = float(np.clip(1.92 * cl_est / (math.pi * self.ar), -0.15, 0.28))
        gam = math.radians(self.theta.vt_dihedral_deg)
        cg, sg = math.cos(gam), math.sin(gam)
        s_surf_1 = 0.5 * (self.theta.vt_span_m / cg) * self.theta.vt_chord_m
        a_t_base = math.atan2(-wt, max(ut, 0.5)) - eps_dw + math.radians(self.theta.vt_inc_deg)
        beta_t = math.atan2(-vt_lat, max(ut, 0.5))
        F_tail_b = np.zeros(3)
        for s_v in (+1.0, -1.0):
            a_pan = a_t_base * cg + s_v * beta_t * sg - 1.15 * (delta_elev + s_v * delta_rud)
            cl_p = float(np.clip(4.1 * math.sin(a_pan), -1.30, 1.30))
            cd_p = 0.016 + 0.090 * cl_p * cl_p
            fn_p = q_t * s_surf_1 * cl_p
            F_tail_b[0] -= q_t * s_surf_1 * cd_p
            F_tail_b[1] += -s_v * fn_p * sg
            F_tail_b[2] += fn_p * cg
        F_body_b = np.array([-0.5 * RHO_AIR * u_mag * u_b * cda_body, -0.5 * RHO_AIR * u_mag * v_b * (2.5 * cda_body), -0.5 * RHO_AIR * u_mag * w_b * (2.0 * cda_body)])
        F_tot_w = R_wb @ (F_tail_b + F_body_b)
        M_tot_w = R_wb @ (np.cross(r_tail_c, F_tail_b) + np.array([0.0, tot_wing_ac_transfer_my, 0.0]) - np.array([0.04, 0.06, 0.05]) * w_body)
        d.xfrc_applied[self.id_torso, 0:3] = F_tot_w
        d.xfrc_applied[self.id_torso, 3:6] = M_tot_w

        self.last_aero = {
            "total_lift_n": tot_lift + float(F_tot_w[2]),
            "wing_thrust_n": tot_thrust,
            "u_air": u_b,
            "u_tuck": u_tuck,
            "fsi_bend_tip_deg": math.degrees(float(sum(d.qpos[idx] for idx in self.j_bend_q[0]))),
            "fsi_tors_tip_deg": math.degrees(float(sum(d.qpos[idx] for idx in self.j_tors_q[0]))),
        }

    def step_substep_mit(
        self,
        q_des: np.ndarray,
        qd_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        tau_ff: np.ndarray,
        delta_elev: float,
        delta_rud: float,
        flare_brake: float = 0.0,
    ) -> None:
        self._compute_and_apply_aero(delta_elev, delta_rud, flare_brake)
        self.last_de = float(delta_elev)
        self.last_dr = float(delta_rud)

        q_now = self.data.qpos[self.act_qpos_adr]
        qd_now = self.data.qvel[self.act_dof_adr]
        tau_cmd = kp * (q_des - q_now) + kd * (qd_des - qd_now) + tau_ff

        tau_motor = np.zeros(8, dtype=np.float64)
        sat_flags = np.zeros(8, dtype=np.float64)
        for j in range(8):
            aw = abs(float(qd_now[j]))
            if j in (0, 1):
                lim = self._lumos_max_torque(aw)
            elif j in (2, 5):
                lim = self._j288_roll_max_torque(aw)
            else:
                lim = self._lm3806_max_torque(aw)
            tm = float(np.clip(tau_cmd[j], -lim, lim))
            tau_motor[j] = tm
            sat_flags[j] = 1.0 if (lim > 0.2 and abs(tau_cmd[j]) >= 0.975 * lim) else 0.0

        self.data.ctrl[0:8] = tau_motor
        self.data.ctrl[8] = float(np.clip(delta_elev + delta_rud, -0.62, 0.62))
        self.data.ctrl[9] = float(np.clip(delta_elev - delta_rud, -0.62, 0.62))

        if self.theta.k_wing_cord_nm_rad > 1e-4:
            self.data.qfrc_applied[self.act_dof_adr[0]] = -self.theta.k_wing_cord_nm_rad * (float(q_now[0]) + math.radians(12.0))
            self.data.qfrc_applied[self.act_dof_adr[1]] = -self.theta.k_wing_cord_nm_rad * (float(q_now[1]) + math.radians(12.0))
        q_k_eq = math.radians(self.theta.q_knee_eq_deg)
        ks_max = 0.0
        for jk in (4, 7):
            tk = float(self.theta.k_knee_spring_nm_rad * max(q_k_eq - float(q_now[jk]), 0.0))
            self.data.qfrc_applied[self.act_dof_adr[jk]] = tk
            ks_max = max(ks_max, tk)
        if self.theta.k_hip_spring_nm_rad > 1e-4:
            q_h_eq = math.radians(self.theta.q_hip_eq_deg)
            for jh in (3, 6):
                thp = float(self.theta.k_hip_spring_nm_rad * max(q_h_eq - float(q_now[jh]), 0.0))
                self.data.qfrc_applied[self.act_dof_adr[jh]] = thp

        mujoco.mj_step(self.model, self.data)
        self.data.qfrc_applied[:] = 0.0
        self.last_motor_tau = np.abs(tau_motor)
        self.last_sat_flags = sat_flags
        self.last_knee_spring_tau = ks_max
        if self.enable_online_rib_fem:
            self._update_online_rib_stress()

    def _update_online_rib_stress(self) -> None:
        """500 Hz Online 18-Rib FEM Stress Recovery directly via `fxk.OnlineRibStressOperator(v42)`!"""
        mujoco.mj_rnePostConstraint(self.model, self.data)
        v6 = np.zeros(6, dtype=np.float64)
        a6 = np.zeros(6, dtype=np.float64)
        seg_w = np.zeros((2, 4, 3), dtype=np.float64)
        seg_al = np.zeros((2, 4, 3), dtype=np.float64)
        seg_a = np.zeros((2, 4, 3), dtype=np.float64)
        for si in range(2):
            for i_s in range(4):
                bid = self.id_wseg[si][i_s]
                mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, bid, v6, 1)
                mujoco.mj_objectAcceleration(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, bid, a6, 1)
                seg_w[si, i_s] = v6[0:3]
                seg_al[si, i_s] = a6[0:3]
                seg_a[si, i_s] = a6[3:6]

        pseg = self.rib_fem.rib_parent_seg
        om = seg_w[:, pseg, :]
        al = seg_al[:, pseg, :]
        ac = seg_a[:, pseg, :]
        r = self.rib_r_rel_com
        an_z = (
            ac[:, :, 2]
            + (al[:, :, 0] * r[:, :, 1] - al[:, :, 1] * r[:, :, 0])
            + om[:, :, 2] * (om[:, :, 0] * r[:, :, 0] + om[:, :, 1] * r[:, :, 1])
            - (om[:, :, 0] ** 2 + om[:, :, 1] ** 2) * r[:, :, 2]
        )
        self.last_rib_an = an_z
        res = self.rib_fem.eval_step(self.last_seg_dFn, an_z)
        self.last_rib_stress = res
        if res["min_rib_sf"] < self.win_min_rib_sf:
            self.win_min_rib_sf = res["min_rib_sf"]
            self.win_crit_rib_idx = res["critical_rib_idx"]
        if res["max_rib_stress_mpa"] > self.win_max_rib_stress_mpa:
            self.win_max_rib_stress_mpa = res["max_rib_stress_mpa"]
        if res["max_rib_te_defl_mm"] > self.win_max_te_defl_mm:
            self.win_max_te_defl_mm = res["max_rib_te_defl_mm"]
        if self.on_substep_rib_callback is not None:
            self.on_substep_rib_callback(float(self.data.time), res)

    def get_raw_state(self) -> dict[str, Any]:
        d = self.data
        roll, pitch_up, yaw = v2_env._quat_to_euler_zyx(d.qpos[3:7])
        grf_l, grf_r = 0.0, 0.0
        wt_c, dorsal_c, gimbal_c, belly_c, tailskid_c = False, False, False, False, False
        f_c = np.zeros(6)
        for ci in range(d.ncon):
            con = d.contact[ci]
            g1, g2 = con.geom1, con.geom2
            if g1 in self.geom_ground or g2 in self.geom_ground:
                other = g2 if g1 in self.geom_ground else g1
                mujoco.mj_contactForce(self.model, d, ci, f_c)
                fn = abs(float(f_c[0]))
                if other == self.geom_foot_l:
                    grf_l += fn
                elif other == self.geom_foot_r:
                    grf_r += fn
                elif other in (self.geom_wt_l, self.geom_wt_r):
                    wt_c = True
                elif other == self.geom_dorsal:
                    dorsal_c = True
                elif other == self.geom_gimbal:
                    gimbal_c = True
                elif other == self.geom_belly:
                    belly_c = True
                elif other == self.geom_tailskid:
                    tailskid_c = True

        wt_z_min = min(float(d.site_xpos[self.site_wt_l, 2]), float(d.site_xpos[self.site_wt_r, 2]))
        gimbal_z = float(d.site_xpos[self.site_gimbal, 2])
        tailskid_z = float(d.site_xpos[self.site_tailskid, 2])
        q_act = d.qpos[self.act_qpos_adr].copy()
        qd_act = d.qvel[self.act_dof_adr].copy()
        bil_max = math.degrees(max(abs(float(d.qpos[idx])) for side in self.j_bil_q for idx in side))
        return {
            "t": float(d.time),
            "pos": d.qpos[0:3].copy(),
            "vel": d.qvel[0:3].copy(),
            "omega": d.qvel[3:6].copy(),
            "roll": roll, "pitch_up": pitch_up, "yaw": yaw,
            "q_wing": q_act[0:2], "qd_wing": qd_act[0:2],
            "q_leg_l": q_act[2:5], "qd_leg_l": qd_act[2:5],
            "q_leg_r": q_act[5:8], "qd_leg_r": qd_act[5:8],
            "grf_l": grf_l, "grf_r": grf_r,
            "wingtip_z_min": wt_z_min, "wingtip_contact": wt_c,
            "gimbal_z": gimbal_z, "gimbal_contact": gimbal_c,
            "tailskid_z": tailskid_z, "tailskid_contact": tailskid_c,
            "dorsal_contact": dorsal_c, "belly_contact": belly_c,
            "billow_deg": bil_max,
            "aero": dict(self.last_aero),
            "motor_tau": self.last_motor_tau.copy(),
            "sat_flags": self.last_sat_flags.copy(),
            "tau_knee_spring": self.last_knee_spring_tau,
            "delta_elev": self.last_de,
            "delta_rud": self.last_dr,
            "rib_fem": self.last_rib_stress,
            "win_min_rib_sf": self.win_min_rib_sf,
            "win_max_rib_stress_mpa": self.win_max_rib_stress_mpa,
            "win_crit_rib_idx": self.win_crit_rib_idx,
            "win_max_te_defl_mm": self.win_max_te_defl_mm,
        }

    def build_obs(self, st: dict[str, Any], phase: int, wing_phase: float, tuck_blend: float) -> np.ndarray:
        """33-D normalized observation vector matching PPOActorCriticV3."""
        return np.array([
            st["pos"][2] / 6.0,
            st["vel"][0] / 12.0, st["vel"][1] / 4.0, st["vel"][2] / 6.0,
            st["roll"] / 0.8, st["pitch_up"] / 0.8, st["yaw"] / 1.0,
            st["omega"][0] / 4.0, st["omega"][1] / 4.0, st["omega"][2] / 4.0,
            st["q_wing"][0], st["q_wing"][1], st["qd_wing"][0] / 12.0, st["qd_wing"][1] / 12.0,
            st["q_leg_l"][0], st["q_leg_l"][1], st["q_leg_l"][2],
            st["q_leg_r"][0], st["q_leg_r"][1], st["q_leg_r"][2],
            st["qd_leg_l"][1] / 10.0, st["qd_leg_l"][2] / 10.0,
            st["qd_leg_r"][1] / 10.0, st["qd_leg_r"][2] / 10.0,
            min(st["grf_l"] / 80.0, 2.0), min(st["grf_r"] / 80.0, 2.0),
            st["wingtip_z_min"] / 2.0, st["aero"].get("u_air", 0.0) / 14.0,
            st["aero"].get("u_tuck", 0.0), float(phase) / 7.0,
            math.sin(2.0 * math.pi * wing_phase), math.cos(2.0 * math.pi * wing_phase),
            tuck_blend,
        ], dtype=np.float32)


if __name__ == "__main__":
    th = DesignParamsV42()
    sys_v42 = WholeAircraftSystemV42(th, force_meshes=True)
    xml_out = V42_OUT_DIR / "bipedal_ornithopter_v42_triangulated.xml"
    xml_out.write_text(sys_v42.xml_str)
    # Also compute exact 3D VLM longitudinal static margin for V4.2 CG!
    p_t = sys_v42.data.xpos[sys_v42.id_torso]
    R_t = sys_v42.data.xmat[sys_v42.id_torso].reshape(3, 3)
    com_loc = R_t.T @ (sys_v42.data.subtree_com[sys_v42.id_torso] - p_t)
    x_cg_aft_le = 0.030 - float(com_loc[0])
    vlm = fxk.AeroVLM3DSolver(sys_v42.v42.wing, fxk.VTailGeometryModel(), x_cg_torso_m=float(com_loc[0]))
    derivs = vlm.compute_stability_derivatives(u_inf=12.0)
    st = sys_v42.get_raw_state()
    print(f"[V4.2 TRIANGULATED BUILD OK] nv={sys_v42.model.nv} DOFs, nq={sys_v42.model.nq}, nu={sys_v42.model.nu}, M={sys_v42.model.body_mass.sum():.3f} kg")
    print(f"  Standing CG (torso mm): {np.round(com_loc*1000, 1)} | x_cg_aft_LE={x_cg_aft_le*1000:.1f} mm | 3D VLM SM={derivs['static_margin_pct']:.1f}% | Cm_a={derivs['Cm_alpha']:.3f} | CL_a={derivs['CL_alpha']:.3f}")
    print(f"  Standing Clearances: z={st['pos'][2]:.3f} m | WingtipZ=+{st['wingtip_z_min']:.3f} m | GimbalZ=+{st['gimbal_z']:.3f} m | TailSkidZ=+{st['tailskid_z']:.3f} m")
    print(f"  Saved V4.2 MJCF -> {xml_out} ({len(sys_v42.xml_str):,} bytes)")
