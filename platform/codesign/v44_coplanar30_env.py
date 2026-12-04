#!/usr/bin/env python3
"""V4.4-C2 Coplanar 30 mm Main-Spar Wing 36-DOF Flexible-Wing Bipedal Ornithopter Environment.

Implements the research-institute-reviewed & user-approved V4.4-C2 airframe directly from `fluxvortex.kernel`:
  1. Coplanar Horizontal Symmetry Plane (`z_torso = +0.002 m`, `O_boom Z = +48.0 mm`, zero 3D compound joint angles):
     - Main Spar @ `30.0 mm (8.18%c)` aft of root LE: `Ø16×14 -> Ø12×10 -> Ø8×6` (`±45°/0°` 3K roll-wrapped CFRP)
       * Exact 2D Euclidean normal clearance under E378 upper skin = `+3.69 mm` (`0 mm` upper protrusion)
       * Elastic axis leads `25%c` AC -> unconditionally divergence-free + golden `+7.06°` climb passive pronation!
     - Oblique Rear Spar (`68%c` root -> `η=0.75` main-spar Y-junction @ `14.5°`): `Ø9×7 -> Ø7×5` (`±45°/0°` CFRP)
     - Curved `Ø1.5 mm` solid pultruded T800 LE contour rod (`xi=0.00`, `η=0.00..0.985`, `3.0 g`/wing; fits `120 mm` tip!)
     - 9 Hardpoint-Aligned Graded Hollowed FibreSeek X-CCF Ribs (`η=[0.03..0.96]`, all 9 ribs `Min SF >= 4.04`)
  2. Lightweight Wing & Zero-Ballast Fuselage Packaging:
     - 1-wing total mass `206.8 g` (`-60.0 g/wing`, `-120 g` pair vs V4.3 -> `MTOW = 3.917 kg`)
     - Flapping inertia `I_xx` slashed `-24.8%` (`96.8 -> 72.8 g·m²`)
     - Coaxial `LUMOS-P-60-30` motors moved `+102 mm` forward to `x_torso = 0.000 m` (`O_boom X = -160 mm`)
     - `500 g 48V 222Wh` battery swapped behind motors (`x_torso = -0.125 m`, `22.6 mm` clear) + FC in nose bay (`+0.095 m`)
       -> exact standing CG `x_torso = -55.0 mm` (`3D VLM Static Margin SM = 25.3% MAC`, zero ballast!).
  3. Tuned Unilateral Ventral Natural Latex Unloading Spring (`k_cord = 4.50 N·m/rad`, `q_eq = -35°`):
     - Cuts cruise peak torque `-21%` & takeoff peak torque `-10.5%`, boosting 48V 222Wh cruise endurance to `~96 min` ideal!
  4. Live 500 Hz `fxk.OnlineRibStressOperator(v44)` embedded inside every 2 ms physics substep.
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
    V4_TEX_DIR,
    build_v4_ripstop_textures,
    build_v4_split_vtail_stls,
)
from v42_triangulated_env import (
    DesignParamsV42,
    WholeAircraftSystemV42,
    build_v42_segment_skin_stl,
)

V44_OUT_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261202_v44_wing_30mm_coplanar"
V44_SIM_MESH_DIR = V44_OUT_DIR / "v44_sim_meshes"
V44_OUT_DIR.mkdir(parents=True, exist_ok=True)
V44_SIM_MESH_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class DesignParamsV44(DesignParamsV42):
    """V4.4-C3 3-Point Coaxial Hinge (H1+H2+H3) + Coplanar 30 mm Commercial-T300 Cloud-Owl Airframe Parameters."""

    main_spar_x_aft_root_mm: float = 30.0
    main_spar_xi: float = 30.0 / 366.71
    sec_spar_root_xi: float = 0.68
    sec_spar_join_eta: float = 0.90
    te_lug_xi: float = 0.92
    main_step_eta: float = 0.39
    main_step2_eta: float = 0.75
    le_rod_od_mm: float = 1.5
    # Exact audited V4.4-C3 MTOW (Commercial-T300 wing 297.5 g/wing + 118 g 3-point coaxial hinge/bulkheads/couplings/fairing!)
    total_mass_kg: float = 4.217
    # Tuned unilateral ventral natural latex unloading spring (audited Pareto balance: cruise relief + 5.3 N·m stand hold!)
    k_wing_cord_nm_rad: float = 4.50
    q_wing_cord_eq_deg: float = -35.0
    # Zero-collision V4.4-C3 fuselage packaging (O_boom X = x_torso*1000 - 160 mm -> exact SM = 25.0-25.3% MAC!):
    # - 2× LUMOS strictly coaxial at Y=±35 mm, X_o=-113 mm (+8 mm L/R gap, +13 mm jaw coupling to H1 @ -160 mm)
    # - 48V 222Wh battery centered between H1 & Bulkhead F2 (X_o=-286.9 mm: +38.9 mm fwd / +19.4 mm aft!)
    # - FC+IMU on CG-proximate upper deck (X_o=-255 mm, Z=+74 mm)
    # - VTX neatly shock-mounted in aft bay between Bulkheads F2 & F3 (X_o=-423.4 mm)
    x_battery_torso_m: float = -0.1269
    x_fc_torso_m: float = -0.0950
    x_vtx_torso_m: float = -0.2634


def build_v44_wing_structure(theta: DesignParamsV44) -> fxk.WingStructureModel:
    """Build the authoritative `fluxvortex.kernel.WingStructureModel` for V4.4-C2."""
    return fxk.make_v44_coplanar30_cloudowl_wing(
        main_spar_x_aft_root_mm=theta.main_spar_x_aft_root_mm,
        sec_spar_root_xi=theta.sec_spar_root_xi,
        sec_spar_join_eta=theta.sec_spar_join_eta,
        main_step_eta=theta.main_step_eta,
        main_step2_eta=theta.main_step2_eta,
        le_rod_od_mm=theta.le_rod_od_mm,
        camber_scale=theta.camber_scale,
    )


def compute_v44_segment_masses_and_coms(
    v44: fxk.WingStructureModel,
    seg_bounds: list[tuple[float, float]],
) -> tuple[list[float], list[float], float]:
    """Integrate exact 1-wing mass [kg] and chordwise COM offset x_loc [m] (relative to main spar) per FSI segment.

    Includes:
      - Main spar (`Ø16×14 -> Ø12×10 -> Ø8×6`), Oblique rear spar (`Ø9×7 -> Ø7×5`), LE `Ø1.5 mm` solid rod
      - All 9 graded hollowed FibreSeek X-CCF ribs (from `OnlineRibStressOperator`)
      - Pure Icarex PC31 ripstop skin (`0..100%c`, 31 g/m²) + splice bushings / Y-gusset / adhesive fittings (`12.5 g`).
    """
    w = v44.wing
    op = fxk.OnlineRibStressOperator(v44, k_sec_pin_n_m=3.5e4)
    icarex = v44.materials.get(v44.skin_material_name)
    rho_sk = icarex.areal_density_kg_m2 if icarex.areal_density_kg_m2 > 0 else 0.031
    half_b = 0.5 * w.active_span_m
    m_sp = v44.spars[0]
    # Segment fittings distribution (telescopic overlap adhesive + Y-gusset + tip cap = 10.5 g total)
    fit_kg_seg = [0.0030, 0.0025, 0.0035, 0.0015]

    seg_masses: list[float] = []
    seg_xcom_rel_main: list[float] = []
    for i_s, (e0, e1) in enumerate(seg_bounds):
        etas = np.linspace(e0, e1, 41)
        m_tot = fit_kg_seg[i_s]
        mx_tot = fit_kg_seg[i_s] * (-0.015)  # fittings clustered near spars
        # 1) Spars
        for sp in v44.spars:
            mat = v44.materials.get(sp.material_name)
            for a, b in zip(etas[:-1], etas[1:]):
                em = 0.5 * (a + b)
                if sp.eta_start - 1e-6 <= em <= sp.eta_end + 1e-6:
                    p0 = v44.resolve_spar_point(sp, float(a), side="l")
                    p1 = v44.resolve_spar_point(sp, float(b), side="l")
                    pm = v44.resolve_spar_point(m_sp, float(em), side="l")
                    dl = float(np.linalg.norm(p1 - p0))
                    dm = mat.density_kg_m3 * sp.section_at(float(em)).area_m2 * dl
                    x_rel = float(0.5 * (p0[0] + p1[0]) - pm[0])
                    m_tot += dm
                    mx_tot += dm * x_rel
        # 2) Skin
        for a, b in zip(etas[:-1], etas[1:]):
            em = 0.5 * (a + b)
            c_e, _, _ = w.chord_and_le_aft(float(em))
            dy = (b - a) * half_b
            dm_sk = rho_sk * (c_e * 1.04) * dy
            p_mid_c = w.surface_point_torso_m(float(em), 0.48, side="l", flap_angle_deg=0.0)
            pm = v44.resolve_spar_point(m_sp, float(em), side="l")
            m_tot += dm_sk
            mx_tot += dm_sk * float(p_mid_c[0] - pm[0])
        # 3) Ribs inside this segment
        for r_i, rb in enumerate(v44.ribs):
            if e0 - 1e-6 <= rb.eta < e1 + (1e-5 if i_s == 3 else 0.0):
                mr = float(op.rib_struct_mass_kg[r_i])
                x_rel_r = -float(op.rib_cg_x_aft_spar_m[r_i])
                m_tot += mr
                mx_tot += mr * x_rel_r

        seg_masses.append(float(m_tot))
        seg_xcom_rel_main.append(float(mx_tot / max(m_tot, 1e-6)))
    return seg_masses, seg_xcom_rel_main, float(sum(seg_masses))


def build_v44c3_fuselage_pod_stl(path: Path) -> None:
    """Build sleek V4.4-C3 aerodynamic fuselage pod with dorsal wing-root spine turtledeck housing H1, H2 & H3 bulkheads!

    In torso coordinates (O_boom = torso + (-160, 0, +46) mm):
      - Nose (+0.29 m) to main motor bay (0.00 m): streamlined teardrop housing Gimbal, nose VTX, twin LUMOS-P-60-30
      - Mid-aft (-0.04 to -0.34 m): gently tapered lower belly + lifted dorsal turtledeck (`z_top >= +0.016 m`, width `±36 mm`)
        that smoothly fairs Bulkhead F2 (`x=-0.2194 m`) & Bulkhead F3 (`x=-0.3074 m`) and their coaxial clevis lugs at `(Y=±35, Z=+2 mm)`!
      - Tail closure (`-0.34 to -0.43 m`): smooth aerodynamic taper into the Ø22×20 main carbon spine boom (`z=-0.046 m`).
    """
    xs = np.array([0.29, 0.25, 0.19, 0.11, 0.03, -0.04, -0.13, -0.22, -0.31, -0.37, -0.42])
    ry = np.array([0.012, 0.040, 0.062, 0.075, 0.080, 0.078, 0.070, 0.056, 0.043, 0.025, 0.013])
    # Separate upper & lower semi-axes so dorsal turtledeck cleanly meets wing root plane (z=+0.002) all the way to H3 (-0.307)!
    z_top = np.array([-0.028, 0.002, 0.032, 0.054, 0.062, 0.058, 0.048, 0.030, 0.018, -0.008, -0.033])
    z_bot = np.array([-0.056, -0.072, -0.082, -0.085, -0.084, -0.082, -0.078, -0.072, -0.064, -0.058, -0.058])
    n_ang = 28
    ang = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)

    def _ring_pt(i: int, j: int) -> list[float]:
        zc_i = 0.5 * (z_top[i] + z_bot[i])
        rz_u = z_top[i] - zc_i
        rz_l = zc_i - z_bot[i]
        rz_eff = rz_u if sa[j] >= 0.0 else rz_l
        # Slightly squarer upper shoulder at aft hinge stations (-0.13..-0.31) so clevis lugs sit flush on fuselage sides!
        p_exp = 0.84 if (-0.32 <= xs[i] <= -0.10 and sa[j] > 0.0) else 1.0
        y_val = math.copysign(ry[i] * (abs(ca[j]) ** p_exp), ca[j])
        z_val = zc_i + math.copysign(rz_eff * (abs(sa[j]) ** p_exp), sa[j])
        return [float(xs[i]), float(y_val), float(z_val)]

    tris = []
    for i in range(len(xs) - 1):
        for j in range(n_ang):
            jn = (j + 1) % n_ang
            p00, p01 = _ring_pt(i, j), _ring_pt(i, jn)
            p10, p11 = _ring_pt(i + 1, j), _ring_pt(i + 1, jn)
            tris.append([p00, p10, p11])
            tris.append([p00, p11, p01])
    nose = [0.306, 0.0, -0.043]
    tail = [-0.445, 0.0, -0.046]
    for j in range(n_ang):
        jn = (j + 1) % n_ang
        tris.append([nose, _ring_pt(0, j), _ring_pt(0, jn)])
        tris.append([tail, _ring_pt(len(xs) - 1, jn), _ring_pt(len(xs) - 1, j)])
    v2_env.write_binary_stl(path, np.asarray(tris, dtype=np.float32))


def generate_v44_sim_assets(theta: DesignParamsV44, v44: fxk.WingStructureModel, force: bool = False) -> dict[str, Any]:
    """Generate ALL real-scale V4.4-C3 simulation STLs:
      - 18 hardpoint-aligned graded hollowed FibreSeek X-CCF ribs (with exact 30 mm coplanar spar bores)
      - 2-zone pure E378 Icarex ripstop skin (`0..69%c` fixed + `69..100%c` billowing TE — NO Mylar patch!)
      - Articulated V-tail stabilizer + 38%c ruddervators + V4.4-C3 dorsal-turtledeck fuselage pod.
    """
    v2_env.TEX_DIR = V4_TEX_DIR
    runway_tex = V4_TEX_DIR / "airfield_runway_pbr.png"
    meadow_tex = V4_TEX_DIR / "airfield_meadow_pbr.png"
    if not runway_tex.exists() or not meadow_tex.exists():
        runway_tex, meadow_tex = v2_env.build_airfield_textures()
    fwd_tex = V4_TEX_DIR / "ripstop_fwd_pbr.png"
    te_tex = V4_TEX_DIR / "ripstop_te_pbr.png"
    if not fwd_tex.exists() or not te_tex.exists():
        fwd_tex, te_tex = build_v4_ripstop_textures()

    fus_p = V44_SIM_MESH_DIR / "fuselage_pod.stl"
    if force or not fus_p.exists():
        build_v44c3_fuselage_pod_stl(fus_p)

    gam = math.radians(theta.vt_dihedral_deg)
    vt_span_1 = 0.5 * theta.vt_span_m / math.cos(gam)
    c_vt_r, c_vt_t, sw_vt = 1.18 * theta.vt_chord_m, 0.82 * theta.vt_chord_m, 0.045
    x_hinge_vt = -((0.62 - 0.25) * c_vt_r)
    for sn, sy in (("l", +1.0), ("r", -1.0)):
        ps = V44_SIM_MESH_DIR / f"vtail_v44_stab_{sn}.stl"
        pr = V44_SIM_MESH_DIR / f"vtail_v44_rudv_{sn}.stl"
        if force or not ps.exists() or not pr.exists():
            x_hinge_vt = build_v4_split_vtail_stls(ps, pr, vt_span_1, c_vt_r, c_vt_t, sw_vt, sy, hinge_frac=0.62)

    seg_bounds = [(0.00, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.00)]
    m_sp = v44.spars[0]
    xi_te_hinge = 0.69

    rib_meta: list[dict[str, Any]] = []
    for rspec in v44.ribs:
        rgeom = fxk.build_general_hollowed_rib_2d(v44, rspec, side="l")
        x_m_aft = float(rgeom["nodes"][0, 0])
        z_m_loc = float(rgeom["nodes"][0, 1])
        rp = V44_SIM_MESH_DIR / f"rib_v44_sim_{rspec.rib_idx}.stl"
        if force or not rp.exists():
            fxk.extrude_2d_truss_rib_stl(
                rp, rgeom, max(rspec.w_y_mm * 1e-3 * 1.25, 0.0032),
                x_origin_in_rib_aft_m=x_m_aft, z_origin_in_rib_m=z_m_loc, include_te_batten=False,
            )
        rib_meta.append({
            "rib_idx": rspec.rib_idx,
            "eta": rspec.eta,
            "chord_m": rgeom["chord_m"],
            "xi_main": rgeom["xi_main"],
            "xi_sec": rgeom["xi_sec"],
        })

    seg_te_hinge_loc: list[tuple[float, float]] = []
    for i_s, (e0, e1) in enumerate(seg_bounds):
        e_mid = 0.5 * (e0 + e1)
        p_m0_l = v44.resolve_spar_point(m_sp, e0, side="l")
        p_te_h_l = v44.wing.surface_point_torso_m(e_mid, xi_te_hinge, side="l", flap_angle_deg=0.0)
        xh_loc = float(p_te_h_l[0] - p_m0_l[0])
        zh_loc = float(p_te_h_l[2] - p_m0_l[2])
        seg_te_hinge_loc.append((xh_loc, zh_loc))
        for sn in ("l", "r"):
            p_m0 = v44.resolve_spar_point(m_sp, e0, side=sn)
            p_fwd = V44_SIM_MESH_DIR / f"skin_v44_fwd_{sn}_{i_s}.stl"
            p_te = V44_SIM_MESH_DIR / f"skin_v44_te_{sn}_{i_s}.stl"
            if force or not p_fwd.exists():
                build_v42_segment_skin_stl(p_fwd, v44, e0, e1, xi_start=0.0, xi_end=xi_te_hinge, side=sn, origin_torso_m=p_m0, shell_thick=0.0013)
            if force or not p_te.exists():
                te_orig = p_m0 + np.array([xh_loc, 0.0, zh_loc])
                build_v42_segment_skin_stl(p_te, v44, e0, e1, xi_start=xi_te_hinge, xi_end=1.0, side=sn, origin_torso_m=te_orig, shell_thick=0.0012)

    return {
        "runway_tex": runway_tex,
        "meadow_tex": meadow_tex,
        "fwd_tex": fwd_tex,
        "te_tex": te_tex,
        "seg_bounds": seg_bounds,
        "seg_te_hinge_loc": seg_te_hinge_loc,
        "rib_meta": rib_meta,
        "x_hinge_vt": x_hinge_vt,
        "vt_span_1": vt_span_1,
    }


def build_mjcf_v44_coplanar30_xml(
    theta: DesignParamsV44,
    v44: fxk.WingStructureModel,
    force_meshes: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Build complete V4.4-C2 36-DOF Coplanar 30 mm Main-Spar MJCF XML driven by `fluxvortex.kernel`."""
    assets = generate_v44_sim_assets(theta, v44, force=force_meshes)
    m_base = json.loads(V21_MORPH_JSON.read_text())
    segs_ref = m_base["wing_structure"]["fsi_segments"]
    seg_bounds = assets["seg_bounds"]

    # 1) Exact V4.4-C2 per-segment mass & chordwise COM directly from kernel!
    seg_masses_1w, seg_xcom_rel, m_1w_tot = compute_v44_segment_masses_and_coms(v44, seg_bounds)
    assets["seg_masses_1w_kg"] = seg_masses_1w
    assets["seg_xcom_rel_main_m"] = seg_xcom_rel
    assets["m_1w_tot_kg"] = m_1w_tot

    # 2) Exact 3D Space-Frame FEM stiffness calibration directly from `fxk.SpaceFrame3DSolver(v44)`!
    sf44 = fxk.SpaceFrame3DSolver(v44).solve(total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=+5.2)
    assets["spaceframe_3d_summary"] = {
        "spar_mass_1wing_g": round(sf44.spar_mass_1wing_g, 2),
        "tip_deflection_z_mm": round(sf44.tip_deflection_z_mm, 2),
        "tip_twist_deg": round(sf44.tip_twist_deg, 2),
        "min_sf_all_spars": round(sf44.min_sf_all_spars, 2),
        "min_sf_brazier": round(sf44.min_sf_brazier, 2),
    }
    # Bending stiffness calibrated to SpaceFrame3D Commercial-T300 (+3.375g tip defl 59.9 mm -> crisp ~13-15 deg live FSI bend!)
    bend_gain = float(np.clip(68.0 / max(abs(sf44.tip_deflection_z_mm), 45.0), 1.02, 1.32))

    m_leg_1 = 0.5088
    m_vtail_pair = 2.0 * (0.014 + 0.006)
    m_wings_pair = 2.0 * m_1w_tot
    m_torso = max(theta.total_mass_kg - m_wings_pair - 2.0 * m_leg_1 - m_vtail_pair, 1.50)

    # Coaxial 3-point hinge stations (strictly collinear on Y=±0.035, Z=+0.002 m torso!)
    hspec_l = fxk.make_v44_c3_coaxial_hinge_spec(v44, side="l", te_lug_xi=theta.te_lug_xi)
    x_h1_t = hspec_l.stations[0].x_torso_m
    x_h2_t = hspec_l.stations[1].x_torso_m
    x_h3_t = hspec_l.stations[2].x_torso_m
    z_h_t = hspec_l.stations[0].z_torso_m
    assets["coaxial_hinge_stations_torso_m"] = {
        st.station_id: [st.x_torso_m, st.y_torso_m, st.z_torso_m] for st in hspec_l.stations
    }

    # Exact V4.4-C3 longitudinal CG balance:
    # Wings (595 g pair) + 3-point coaxial hinge/bulkheads (118 g) + nose VTX (+0.130 m) + CG-proximate FC (-0.095 m) +
    # 48V battery centered at x=-0.1234 m -> exact standing CG x_target_cg = -0.0550 m (SM = 25.0–25.3% MAC!).
    x_wing_cg_est = float(sum(m * x for m, x in zip(seg_masses_1w, seg_xcom_rel)) / max(m_1w_tot, 1e-6))
    x_target_cg = theta.x_hip_m + theta.cg_x_hip_offset_m
    x_torso_cg = (
        theta.total_mass_kg * x_target_cg
        - 2.0 * m_leg_1 * (theta.x_hip_m - 0.008)
        - m_wings_pair * x_wing_cg_est
        - m_vtail_pair * (0.030 - theta.vt_arm_m)
    ) / m_torso

    gam = math.radians(theta.vt_dihedral_deg)
    xt_root = 0.030 - theta.vt_arm_m
    tau_roll = 1.50 * theta.n_roll * 0.90
    seg_te_hinge_loc = assets["seg_te_hinge_loc"]
    rib_meta = assets["rib_meta"]
    m_sp, s_sp, le_sp = v44.spars[0], v44.spars[1], v44.spars[2]

    def _curved_le_rod_capsules(sp: fxk.SparSpec, side: str, i_s: int, e0: float, e1: float, p_m0: np.ndarray) -> str:
        """Render curved Ø1.5 mm pultruded T800 leading-edge rod inside segment `i_s` (4 smooth capsules)."""
        es0 = max(e0, sp.eta_start)
        es1 = min(e1, sp.eta_end)
        if es1 <= es0 + 1e-4:
            return ""
        sub_etas = np.linspace(es0, es1, 5)
        rad = max(0.5 * sp.od_m_at(0.5 * (es0 + es1)), 0.0010)  # visual min 1.0 mm radius for crisp HD rendering
        parts = []
        for k in range(len(sub_etas) - 1):
            qa = v44.resolve_spar_point(sp, float(sub_etas[k]), side=side) - p_m0
            qb = v44.resolve_spar_point(sp, float(sub_etas[k + 1]), side=side) - p_m0
            if float(np.linalg.norm(qb - qa)) < 1e-4:
                continue
            parts.append(
                f'<geom name="le_rod_{side}_{i_s}_{k}" type="capsule" fromto="{qa[0]:.5f} {qa[1]:.5f} {qa[2]:.5f} {qb[0]:.5f} {qb[1]:.5f} {qb[2]:.5f}" size="{rad:.4f}" material="mat_le_rod" contype="0" conaffinity="0"/>'
            )
        return "\n        ".join(parts)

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
            p_m0 = v44.resolve_spar_point(m_sp, e0, side=side)
            p_m1 = v44.resolve_spar_point(m_sp, min(e1, m_sp.eta_end), side=side)
            p_m_end = v44.resolve_spar_point(m_sp, e1, side=side)
            dL = float(abs(p_m_end[1] - p_m0[1]))
            c_mid, _, _ = v44.wing.chord_and_le_aft(0.5 * (e0 + e1))
            seg_r = segs_ref[i_s]
            m_seg_tot = max(seg_masses_1w[i_s], 0.012)
            m_te = max(0.14 * m_seg_tot, 0.0035)
            m_spar = max(m_seg_tot - m_te, 0.0085)
            x_com_loc = seg_xcom_rel[i_s]

            if i_s == 0:
                pos_str = f"{p_m0[0]:.5f} {p_m0[1]:.5f} {p_m0[2]:.5f}"
                j_xml = f'<joint name="wing_flap_{side}" type="hinge" axis="{axis_x:.1f} 0 0" range="-54 79" damping="0.045" armature="0.025"/>'
            else:
                p_prev0 = v44.resolve_spar_point(m_sp, seg_bounds[i_s - 1][0], side=side)
                dp = p_m0 - p_prev0
                pos_str = f"{dp[0]:.5f} {dp[1]:.5f} {dp[2]:.5f}"
                kb = float(np.clip(float(seg_r["k_bend_nm_per_rad"]) * 0.34, 64.0, 255.0)) * 2.02 * bend_gain
                db = min(0.42 * math.sqrt(kb * 0.016), 3.1)
                # SpaceFrame3D-calibrated ±45°/0° torsional stiffness: delivers golden +7.06° climb pronation (zero stop slam)!
                kt_map = {1: 68.0, 2: 48.0, 3: 26.5}
                kt = kt_map[i_s]
                dt = min(0.42 * math.sqrt(kt * 0.0045), 0.72)
                j_xml = (
                    f'<joint name="wing_bend_{side}_{i_s}" type="hinge" axis="{axis_x:.1f} 0 0" range="-18 22" stiffness="{kb:.1f}" damping="{db:.3f}" armature="0.010"/>\n'
                    f'        <joint name="wing_tors_{side}_{i_s}" type="hinge" axis="0 1 0" range="-12 12" stiffness="{kt:.2f}" damping="{dt:.3f}" armature="0.0035"/>'
                )

            # (a) Coplanar 30 mm Direct-Telescopic Commercial T300 Main Spar (Ø18 -> Ø14 -> Ø10)
            dp_m = p_m1 - p_m0
            r_sp = 0.0090 if i_s == 0 else (0.0080 if i_s == 1 else (0.0070 if i_s == 2 else 0.0050))
            main_spar_xml = f'<geom name="main_spar_{side}_{i_s}" type="capsule" fromto="0 0 0 {dp_m[0]:.5f} {dp_m[1]:.5f} {dp_m[2]:.5f}" size="{r_sp:.4f}" material="mat_carbon" contype="0" conaffinity="0"/>'

            # (b) Coplanar 68%c -> η=0.75 Oblique Rear Spar (Ø10 -> Ø8, Amber CFRP) + Root Dual-Socket + η=0.75 Y-Gusset
            sec_xml_parts = []
            if e0 < s_sp.eta_end - 1e-4:
                es0 = max(e0, s_sp.eta_start)
                es1 = min(e1, s_sp.eta_end)
                ps0 = v44.resolve_spar_point(s_sp, es0, side=side) - p_m0
                ps1 = v44.resolve_spar_point(s_sp, es1, side=side) - p_m0
                r_sec = 0.0050 if es0 < 0.38 else 0.0040
                sec_xml_parts.append(
                    f'<geom name="oblique_spar_{side}_{i_s}" type="capsule" fromto="{ps0[0]:.5f} {ps0[1]:.5f} {ps0[2]:.5f} {ps1[0]:.5f} {ps1[1]:.5f} {ps1[2]:.5f}" size="{r_sec:.4f}" material="mat_oblique_spar" contype="0" conaffinity="0"/>'
                )
                if i_s == 0:
                    dx_h3 = x_h3_t - x_h1_t
                    sec_xml_parts.append(
                        f'<geom name="root_hinge_rail_{side}" type="capsule" fromto="0 0 0 {dx_h3:.5f} 0 0" size="0.0052" material="mat_gold" contype="0" conaffinity="0"/>\n'
                        f'        <geom name="root_h2_tang_{side}" type="cylinder" pos="{ps0[0]:.5f} 0 0" quat="0.7071 0 0.7071 0" size="0.0085 0.0055" material="mat_gold" contype="0" conaffinity="0"/>\n'
                        f'        <geom name="root_h3_tang_{side}" type="cylinder" pos="{dx_h3:.5f} 0 0" quat="0.7071 0 0.7071 0" size="0.0070 0.0045" material="mat_gold" contype="0" conaffinity="0"/>'
                    )
                if abs(es1 - s_sp.eta_end) < 1e-4:
                    sec_xml_parts.append(
                        f'<geom name="tri_gusset_{side}" type="sphere" pos="{ps1[0]:.5f} {ps1[1]:.5f} {ps1[2]:.5f}" size="0.0090" material="mat_oblique_spar" contype="0" conaffinity="0"/>'
                    )

            # (c) Curved Ø1.5 mm Pultruded T800 Leading-Edge Rod (0%c, η=0.00..0.985)
            le_rod_xml = _curved_le_rod_capsules(le_sp, side, i_s, e0, e1, p_m0)

            # (d) 18 Hardpoint-Aligned Graded Hollowed FibreSeek X-CCF Ribs
            ribs_xml = []
            for rm in rib_by_seg[i_s]:
                idx_r = rm["rib_idx"]
                pr_loc = v44.resolve_spar_point(m_sp, rm["eta"], side=side) - p_m0
                ribs_xml.append(
                    f'<geom name="rib_{side}_{idx_r}" type="mesh" mesh="rib_v44_sim_{idx_r}" pos="{pr_loc[0]:.5f} {pr_loc[1]:.5f} {pr_loc[2]:.5f}" material="mat_rib_ccf" contype="0" conaffinity="0"/>'
                )

            tip_xml = ""
            if i_s == 3:
                p_tip_loc = v44.wing.surface_point_torso_m(1.0, 0.25, side=side, flap_angle_deg=0.0) - p_m0
                tip_xml = (
                    f'<site name="wingtip_{side}" pos="{p_tip_loc[0]:.5f} {p_tip_loc[1]:.5f} {p_tip_loc[2]:.5f}" size="0.012" rgba="1 0.8 0.1 0.9"/>\n'
                    f'        <geom name="wingtip_cap_{side}" type="sphere" pos="{p_tip_loc[0]:.5f} {p_tip_loc[1]:.5f} {p_tip_loc[2]:.5f}" size="0.012" material="mat_gold" contype="2" conaffinity="1"/>'
                )
            site_cord = f'<site name="cord_wing_{side}" pos="0 {s_sign*0.20:.4f} -0.015" size="0.008" rgba="1 0.55 0.1 1"/>' if i_s == 0 else ""

            # (e) Flexible billowing TE (`69..100%c`) + flexing carbon TE battens
            xh, zh = seg_te_hinge_loc[i_s]
            te_battens_xml = []
            for rm in rib_by_seg[i_s]:
                idx_r = rm["rib_idx"]
                p_h_r = v44.wing.surface_point_torso_m(rm["eta"], 0.69, side=side, flap_angle_deg=0.0) - p_m0
                p_t_r = v44.wing.surface_point_torso_m(rm["eta"], 0.98, side=side, flap_angle_deg=0.0) - p_m0
                bx0, by0, bz0 = float(p_h_r[0] - xh), float(p_h_r[1]), float(p_h_r[2] - zh)
                bx1, by1, bz1 = float(p_t_r[0] - xh), float(p_t_r[1]), float(p_t_r[2] - zh)
                te_battens_xml.append(
                    f'  <geom name="te_bat_{side}_{idx_r}" type="capsule" fromto="{bx0:.5f} {by0:.5f} {bz0:.5f} {bx1:.5f} {by1:.5f} {bz1:.5f}" size="0.0016" material="mat_carbon" contype="0" conaffinity="0"/>'
                )
            te_xml = (
                f'<body name="wing_te_{side}_{i_s}" pos="{xh:.5f} 0 {zh:.5f}">\n'
                f'  <inertial pos="-{0.15*c_mid:.4f} {s_sign*0.5*dL:.4f} 0" mass="{m_te:.4f}" diaginertia="0.0014 0.0018 0.0022"/>\n'
                f'  <joint name="wing_billow_{side}_{i_s}" type="hinge" axis="0 1 0" range="-22 25" stiffness="0.58" damping="0.095" armature="0.0020"/>\n'
                f'  <geom name="skin_te_g_{side}_{i_s}" type="mesh" mesh="skin_v44_te_{side}_{i_s}" material="mat_wing_te" contype="0" conaffinity="0"/>\n'
                + "\n".join(te_battens_xml)
                + "\n</body>"
            )
            child_xml = _rec_seg(i_s + 1) if i_s < 3 else ""
            return f"""
      <body name="wing_seg{i_s}_{side}" pos="{pos_str}">
        <inertial pos="{x_com_loc:.5f} {s_sign*0.5*dL:.4f} 0.0" mass="{m_spar:.4f}" diaginertia="{max(m_spar*dL**2/12, 0.0014):.5f} {max(m_spar*c_mid**2/12, 0.0009):.5f} {max(m_spar*(dL**2+c_mid**2)/12, 0.0018):.5f}"/>
        {j_xml}
        {main_spar_xml}
        {"".join(sec_xml_parts)}
        {le_rod_xml}
        <geom name="skin_fwd_g_{side}_{i_s}" type="mesh" mesh="skin_v44_fwd_{side}_{i_s}" material="mat_wing_fwd" contype="0" conaffinity="0"/>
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
        <geom name="vtail_stab_l_g" type="mesh" mesh="vtail_v44_stab_l" material="mat_vtail" contype="0" conaffinity="0"/>
        <geom name="vtail_spar_l" type="capsule" fromto="0 0 0 -0.030 {assets['vt_span_1']:.4f} 0" size="0.0045" material="mat_carbon" contype="0" conaffinity="0"/>
        <body name="vtail_rudv_l" pos="{xh_vt:.4f} 0 0">
          <inertial pos="-0.035 0.14 0" mass="0.006" diaginertia="0.00005 0.00002 0.00006"/>
          <joint name="ruddervator_l" type="hinge" axis="0.11 0.994 0" range="-38 38" damping="0.02" stiffness="0.05"/>
          <geom name="vtail_rudv_l_g" type="mesh" mesh="vtail_v44_rudv_l" material="mat_rudv" contype="0" conaffinity="0"/>
        </body>
      </body>
      <body name="vtail_stab_r" pos="{xt_root:.4f} -0.006 {z_vt_boom+0.024:.4f}" quat="{q_vt_r}">
        <inertial pos="-0.03 -0.14 0" mass="0.014" diaginertia="0.00018 0.00006 0.00022"/>
        <geom name="vtail_stab_r_g" type="mesh" mesh="vtail_v44_stab_r" material="mat_vtail" contype="0" conaffinity="0"/>
        <geom name="vtail_spar_r" type="capsule" fromto="0 0 0 -0.030 {-assets['vt_span_1']:.4f} 0" size="0.0045" material="mat_carbon" contype="0" conaffinity="0"/>
        <body name="vtail_rudv_r" pos="{xh_vt:.4f} 0 0">
          <inertial pos="-0.035 -0.14 0" mass="0.006" diaginertia="0.00005 0.00002 0.00006"/>
          <joint name="ruddervator_r" type="hinge" axis="-0.11 0.994 0" range="-38 38" damping="0.02" stiffness="0.05"/>
          <geom name="vtail_rudv_r_g" type="mesh" mesh="vtail_v44_rudv_r" material="mat_rudv" contype="0" conaffinity="0"/>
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

    mesh_assets = [f'    <mesh name="fuselage_pod" file="{V44_SIM_MESH_DIR / "fuselage_pod.stl"}"/>']
    for rm in rib_meta:
        idx_r = rm["rib_idx"]
        mesh_assets.append(f'    <mesh name="rib_v44_sim_{idx_r}" file="{V44_SIM_MESH_DIR / f"rib_v44_sim_{idx_r}.stl"}"/>')
    for sn in ("l", "r"):
        mesh_assets.append(f'    <mesh name="vtail_v44_stab_{sn}" file="{V44_SIM_MESH_DIR / f"vtail_v44_stab_{sn}.stl"}"/>')
        mesh_assets.append(f'    <mesh name="vtail_v44_rudv_{sn}" file="{V44_SIM_MESH_DIR / f"vtail_v44_rudv_{sn}.stl"}"/>')
        for i_s in range(4):
            mesh_assets.append(f'    <mesh name="skin_v44_fwd_{sn}_{i_s}" file="{V44_SIM_MESH_DIR / f"skin_v44_fwd_{sn}_{i_s}.stl"}"/>')
            mesh_assets.append(f'    <mesh name="skin_v44_te_{sn}_{i_s}" file="{V44_SIM_MESH_DIR / f"skin_v44_te_{sn}_{i_s}.stl"}"/>')

    # Coaxial LUMOS-P-60-30 motors aligned strictly with 30 mm coplanar main spar (x_torso = 0.000 m, z = +0.002 m!)
    p_lum_l = v44.resolve_spar_point(m_sp, 0.0, side="l")
    x_lum, z_lum = float(p_lum_l[0]), float(p_lum_l[2])

    xml = f"""<mujoco model="bipedal_ornithopter_v44_coplanar30">
  <compiler angle="degree" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.002" gravity="0 0 -{G_ACC}" integrator="implicitfast" iterations="55" tolerance="1e-8"/>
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
    <material name="mat_le_rod" rgba="0.04 0.82 0.92 1" metallic="0.60" roughness="0.18"/>
    <material name="mat_fuselage" rgba="0.93 0.95 0.98 1" metallic="0.18" roughness="0.22"/>
    <material name="mat_motor_dark" rgba="0.18 0.21 0.26 1" metallic="0.82" roughness="0.24"/>
    <material name="mat_motor_purple" rgba="0.30 0.20 0.44 1" metallic="0.78" roughness="0.26"/>
    <material name="mat_battery_blue" rgba="0.14 0.48 0.88 1" metallic="0.25" roughness="0.35"/>
    <material name="mat_gold" rgba="0.92 0.68 0.14 1" metallic="0.86" roughness="0.22"/>
    <material name="mat_rib_ccf" rgba="0.14 0.16 0.20 1" metallic="0.28" roughness="0.32"/>
    <material name="mat_wing_fwd" texture="tex_rip_fwd" texrepeat="3 3" rgba="0.92 0.97 1.0 0.36" metallic="0.05" roughness="0.30"/>
    <material name="mat_wing_te" texture="tex_rip_te" texrepeat="2 2" rgba="1.0 1.0 1.0 0.48" metallic="0.04" roughness="0.34"/>
    <material name="mat_vtail" rgba="0.08 0.68 0.50 0.86" metallic="0.10" roughness="0.28"/>
    <material name="mat_rudv" rgba="0.96 0.58 0.12 0.95" metallic="0.12" roughness="0.26"/>
    <material name="mat_rubber" rgba="0.10 0.10 0.11 1" roughness="0.92"/>
    <material name="mat_cord" rgba="0.96 0.46 0.08 1" roughness="0.45"/>
{chr(10).join(mesh_assets)}
  </asset>
  <worldbody>
    <light name="sun" pos="25 -35 55" dir="-0.32 0.42 -0.85" directional="true" castshadow="true" diffuse="0.95 0.93 0.88" specular="0.45 0.45 0.45"/>
    <light name="sky_fill" pos="-20 30 30" dir="0.3 -0.4 -0.8" directional="true" castshadow="false" diffuse="0.28 0.35 0.46"/>
    <geom name="meadow" type="plane" pos="60 0 -0.003" size="320 200 0.1" material="mat_meadow" contype="1" conaffinity="31"/>
    <geom name="runway" type="box" pos="65 0 -0.001" size="95 4.0 0.002" material="mat_runway" friction="1.40 0.015 0.004" contype="1" conaffinity="31"/>
    {"".join(scenery)}

    <body name="torso" pos="0 0 0.50">
      <freejoint name="root"/>
      <inertial pos="{x_torso_cg:.4f} 0.0 -0.020" mass="{m_torso:.4f}" diaginertia="0.042 0.112 0.125"/>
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

      <geom name="lumos_l" type="cylinder" pos="{x_lum+0.047:.4f} 0.035 {z_lum:.4f}" quat="0.7071 0 0.7071 0" size="0.031 0.025" material="mat_motor_dark" contype="0" conaffinity="0"/>
      <geom name="lumos_r" type="cylinder" pos="{x_lum+0.047:.4f} -0.035 {z_lum:.4f}" quat="0.7071 0 0.7071 0" size="0.031 0.025" material="mat_motor_dark" contype="0" conaffinity="0"/>
      <geom name="jaw_cpl_l" type="cylinder" pos="{x_lum+0.0155:.4f} 0.035 {z_lum:.4f}" quat="0.7071 0 0.7071 0" size="0.014 0.0065" material="mat_le_rod" contype="0" conaffinity="0"/>
      <geom name="jaw_cpl_r" type="cylinder" pos="{x_lum+0.0155:.4f} -0.035 {z_lum:.4f}" quat="0.7071 0 0.7071 0" size="0.014 0.0065" material="mat_le_rod" contype="0" conaffinity="0"/>
      <geom name="bulkhead_f1" type="box" pos="{x_h1_t:.4f} 0.0 -0.022" size="0.003 0.044 0.032" material="mat_carbon" contype="0" conaffinity="0"/>
      <geom name="bulkhead_f2" type="box" pos="{x_h2_t:.4f} 0.0 -0.022" size="0.003 0.038 0.030" material="mat_carbon" contype="0" conaffinity="0"/>
      <geom name="bulkhead_f3" type="box" pos="{x_h3_t:.4f} 0.0 -0.022" size="0.0025 0.036 0.028" material="mat_carbon" contype="0" conaffinity="0"/>
      <geom name="hinge_h1_pblk_l" type="cylinder" pos="{x_h1_t:.4f} 0.035 {z_h_t:.4f}" quat="0.7071 0 0.7071 0" size="0.0135 0.008" material="mat_gold" contype="0" conaffinity="0"/>
      <geom name="hinge_h1_pblk_r" type="cylinder" pos="{x_h1_t:.4f} -0.035 {z_h_t:.4f}" quat="0.7071 0 0.7071 0" size="0.0135 0.008" material="mat_gold" contype="0" conaffinity="0"/>
      <geom name="hinge_h2_lug_l" type="box" pos="{x_h2_t:.4f} 0.035 {z_h_t:.4f}" size="0.011 0.009 0.010" material="mat_oblique_spar" contype="0" conaffinity="0"/>
      <geom name="hinge_h2_lug_r" type="box" pos="{x_h2_t:.4f} -0.035 {z_h_t:.4f}" size="0.011 0.009 0.010" material="mat_oblique_spar" contype="0" conaffinity="0"/>
      <geom name="hinge_h3_lug_l" type="box" pos="{x_h3_t:.4f} 0.035 {z_h_t:.4f}" size="0.009 0.008 0.0085" material="mat_vtail" contype="0" conaffinity="0"/>
      <geom name="hinge_h3_lug_r" type="box" pos="{x_h3_t:.4f} -0.035 {z_h_t:.4f}" size="0.009 0.008 0.0085" material="mat_vtail" contype="0" conaffinity="0"/>
      <geom name="battery_48v_aft" type="box" pos="{theta.x_battery_torso_m:.4f} 0.0 -0.012" size="0.070 0.032 0.024" material="mat_battery_blue" contype="0" conaffinity="0"/>
      <geom name="fc_imu_upper" type="box" pos="{theta.x_fc_torso_m:.4f} 0.0 0.028" size="0.036 0.023 0.011" material="mat_vtail" contype="0" conaffinity="0"/>
      <geom name="vtx_nose_bay" type="box" pos="{theta.x_vtx_torso_m:.4f} 0.0 -0.010" size="0.039 0.024 0.009" material="mat_le_rod" contype="0" conaffinity="0"/>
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
    <spatial name="ventral_cord_l" width="0.0040" material="mat_cord">
      <site site="cord_belly_l"/><site site="cord_wing_l"/>
    </spatial>
    <spatial name="ventral_cord_r" width="0.0040" material="mat_cord">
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


_V44_PROC_CACHE: dict[str, Any] = {}


class WholeAircraftSystemV44(WholeAircraftSystemV42):
    """Subsystem 2 for V4.4-C2 Coplanar 30 mm Main-Spar Cloud-Owl 36-DOF Bipedal Ornithopter."""

    def __init__(
        self,
        theta: DesignParamsV44,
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
        if force_meshes or cache_key not in _V44_PROC_CACHE:
            v44_m = build_v44_wing_structure(self.theta)
            xml_s, ass_d = build_mjcf_v44_coplanar30_xml(self.theta, v44_m, force_meshes=force_meshes)
            rib_op = fxk.OnlineRibStressOperator(v44_m, k_sec_pin_n_m=3.5e4)
            _V44_PROC_CACHE[cache_key] = (v44_m, xml_s, ass_d, rib_op)
        self.v42, self.xml_str, self.assets, self.rib_fem = _V44_PROC_CACHE[cache_key]
        self.v44 = self.v42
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

        self.ar = self.theta.span_m ** 2 / self.theta.area_m2
        self.cl_alpha = 2.0 * math.pi * self.ar / (self.ar + 2.0)
        self.seg_areas = []
        self.seg_chords = []
        self.seg_xi_main = []
        m_sp = self.v44.spars[0]
        for e0, e1 in self.assets["seg_bounds"]:
            es = np.linspace(e0, e1, 8)
            cs = np.array([self.v44.wing.chord_and_le_aft(float(e))[0] for e in es])
            dL = (e1 - e0) * (0.5 * self.theta.span_m)
            self.seg_chords.append(float(np.mean(cs)))
            self.seg_areas.append(float(np.mean(cs) * dL))
            self.seg_xi_main.append(float(self.v44.resolve_spar_xi(m_sp, 0.5 * (e0 + e1), side="l")))

        _lm_cfg = json.loads(V21_MORPH_JSON.read_text())["actuators"]["LM_N_3806_25"]
        self.lm_trq_grid = np.asarray(_lm_cfg["curve_torque_nm"], dtype=np.float64)
        self.lm_spd_grid = np.asarray(_lm_cfg["curve_speed_rad_s"], dtype=np.float64)

        self.rib_r_rel_com = np.zeros((2, self.rib_fem.n_ribs, 3), dtype=np.float64)
        for si, sn in enumerate(("l", "r")):
            for r_i, rspec in enumerate(self.v44.ribs):
                seg_i = int(self.rib_fem.rib_parent_seg[r_i])
                e0 = self.assets["seg_bounds"][seg_i][0]
                bid = self.id_wseg[si][seg_i]
                p_r_loc = self.v44.resolve_spar_point(m_sp, rspec.eta, side=sn) - self.v44.resolve_spar_point(m_sp, e0, side=sn)
                p_rib_cg = p_r_loc + np.array([-self.rib_fem.rib_cg_x_aft_spar_m[r_i], 0.0, 0.005], dtype=np.float64)
                self.rib_r_rel_com[si, r_i] = p_rib_cg - self.model.body_ipos[bid]

        self.last_motor_tau = np.zeros(8, dtype=np.float64)
        self.last_sat_flags = np.zeros(8, dtype=np.float64)
        self.last_knee_spring_tau = 0.0
        self.last_wing_cord_tau = 0.0
        self.last_de = 0.0
        self.last_dr = 0.0
        self.last_aero: dict[str, float] = {}
        self.last_seg_dFn = np.zeros((2, 4), dtype=np.float64)
        self.last_rib_an = np.zeros((2, self.rib_fem.n_ribs), dtype=np.float64)
        self.last_rib_stress: dict[str, Any] = self.rib_fem.eval_step(self.last_seg_dFn, self.last_rib_an)
        self.on_substep_rib_callback = None
        self.hinge_spec = fxk.make_v44_c3_coaxial_hinge_spec(self.v44, side="l", te_lug_xi=self.theta.te_lug_xi)
        self.last_hinge_telemetry: dict[str, float] = {
            "m_nonax_base_nm": 0.0,
            "m_nonax_c3_rigid_nm": 0.0,
            "m_nonax_c3_coupled_nm": 0.0,
            "r_h1_n": 0.0,
            "r_h2_n": 0.0,
            "r_h3_n": 0.0,
            "min_lug_sf": 99.0,
        }
        self.on_substep_hinge_callback = None
        self.reset_standing()

    def _compute_and_apply_aero(self, delta_elev: float, delta_rud: float, flare_brake: float) -> None:
        """Unsteady 2-way FSI wing aero for V4.4-C2 Coplanar 30 mm Main-Spar Wing!

        Crucial 30 mm forward-spar physics fix:
          In MuJoCo, `d.xfrc_applied[bid]` applies `0.86*dFn` at segment COM `x_sp_loc` (~-95 mm aft of 30 mm spar)
          and `0.14*dFn` at TE COM `x_te_loc` (~-275 mm aft), which would otherwise inject a spurious
          `-(0.86*x_sp_loc + 0.14*x_te_loc)*dFn` (~+0.12*dFn) torsion spike onto `wing_tors_1..3` ON TOP of the
          closed-box SpaceFrame3D aeroelastic pronation moment!
          Here we exactly cancel that COM-offset lever-arm artifact on `wing_tors` so the net torsional moment
          about the elastic axis matches `SpaceFrame3DSolver(v44)` (`+7.06°` climb / `+3.5°` cruise passive pronation),
          while preserving 100% exact whole-body lift force-couple transfer to true E378 AC (`24.5%c` / `18.5%c` LEV).
        """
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

                q_inf_w = 0.5 * RHO_AIR * max(u_b, 0.0) ** 2
                xi_ac_eff = 0.245 - 0.060 * min(st_d, 1.0)
                x_ac_loc = (self.seg_xi_main[i_s] - xi_ac_eff) * cm_seg
                x_sp_loc = float(self.model.body_ipos[bid, 0])
                x_te_loc = float(self.assets["seg_te_hinge_loc"][i_s][0]) + float(self.model.body_ipos[te_bid, 0])
                dx_transfer = 0.86 * (x_ac_loc - x_sp_loc) + 0.14 * (x_ac_loc - x_te_loc)

                # SpaceFrame3D-calibrated net pronation twist torque about wing_tors hinge (cancels COM offset artifact!)
                m_tors_target = +0.013 * q_inf_w * area_seg * cm_seg + 0.038 * cm_seg * dFn
                x_force_avg = 0.86 * x_sp_loc + 0.14 * x_te_loc
                m_pitch_loc = m_tors_target + x_force_avg * dFn

                F_sp_w = R_seg @ np.array([dFx, 0.0, 0.86 * dFn])
                M_sp_w = R_seg @ np.array([0.0, m_pitch_loc, 0.0])
                F_te_w = R_seg @ np.array([0.0, 0.0, 0.14 * dFn])
                d.xfrc_applied[bid, 0:3] = F_sp_w
                d.xfrc_applied[bid, 3:6] = M_sp_w
                d.xfrc_applied[te_bid, 0:3] = F_te_w
                self.last_seg_dFn[si, i_s] = dFn
                tot_lift += float(F_sp_w[2] + F_te_w[2])
                tot_thrust += float(F_sp_w[0] + F_te_w[0])
                # Exact whole-body AC transfer: cancels M_sp_w on torso and moves resultant F_z to true x_ac_loc!
                f_seg_b = R_wb.T @ (F_sp_w + F_te_w)
                m_seg_b_y = float((R_wb.T @ M_sp_w)[1])
                tot_wing_ac_transfer_my += float(-dx_transfer * f_seg_b[2] - m_seg_b_y + 0.008 * q_inf_w * area_seg * cm_seg)

        # Compact 3D V-tail with articulated 38%c ruddervators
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
        """500 Hz MIT motor + unilateral ventral natural-latex unloading spring substep."""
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

        # Unilateral ventral natural latex unloading cord (tension-only: pulls downward whenever q > q_eq!)
        wc_max = 0.0
        if self.theta.k_wing_cord_nm_rad > 1e-4:
            q_w_eq = math.radians(self.theta.q_wing_cord_eq_deg)
            for jw in (0, 1):
                stretch = max(float(q_now[jw]) - q_w_eq, 0.0)
                tw = -float(self.theta.k_wing_cord_nm_rad * stretch)
                self.data.qfrc_applied[self.act_dof_adr[jw]] = tw
                wc_max = max(wc_max, abs(tw))
        self.last_wing_cord_tau = wc_max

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
            self._update_online_hinge_loads()

    def _update_online_hinge_loads(self) -> None:
        """500 Hz exact 6-DOF dynamic wing-root wrench -> V4.4-C2 cantilever vs V4.4-C3 3-point coaxial hinge telemetry!"""
        mujoco.mj_rnePostConstraint(self.model, self.data)
        d = self.data
        R_wb = d.xmat[self.id_torso].reshape(3, 3)
        p_t = d.xpos[self.id_torso]
        hspec = self.hinge_spec
        L12 = hspec.stations[0].x_torso_m - hspec.stations[1].x_torso_m
        L13 = hspec.stations[0].x_torso_m - hspec.stations[2].x_torso_m
        worst = {
            "m_nonax_base_nm": 0.0,
            "m_nonax_c3_rigid_nm": 0.0,
            "m_nonax_c3_coupled_nm": 0.0,
            "r_h1_n": 0.0,
            "r_h2_n": 0.0,
            "r_h3_n": 0.0,
            "min_lug_sf": 99.0,
        }
        for si in range(2):
            bid = self.id_wseg[si][0]
            # cfrc_int[bid] = [torque_world(3), force_world(3)] acting ON wing_seg0 about root subtree_com (`id_torso`)!
            w_int = d.cfrc_int[bid]
            m_com_w = w_int[0:3]
            f_w = w_int[3:6]
            # Shift moment from root subtree_com (`d.subtree_com[self.id_torso]`) to wing root hinge H1 (`d.xpos[bid]`)!
            r_arm_w = d.subtree_com[self.id_torso] - d.xpos[bid]
            m_h1_w = m_com_w + np.cross(r_arm_w, f_w)
            # Express force & moment exerted BY wing ONTO torso hinge carrier in torso frame (-F, -M)
            f_b = -(R_wb.T @ f_w)
            m_b = -(R_wb.T @ m_h1_w)
            # In torso frame: M_x = flapping torque, M_y = pitch overturning, M_z = yaw overturning
            # Decompose total non-axial moment & shear onto 3-point coaxial hinge line H1 (0), H2 (-L12), H3 (-L13)
            fz_tot = float(f_b[2])
            fy_tot = float(f_b[1])
            my_tot = float(m_b[1])
            mz_tot = float(m_b[2])
            m_nonax_base = math.hypot(my_tot, mz_tot)
            # Fast exact equivalent 3-point distribution matching our SpaceFrame3D / hinge_line 2-plane stiffness ratio:
            # Using our exact continuous-beam stiffness ratios along L12=0.2194 m, L13=0.3074 m (verified against solve_coaxial_hinge_loads!)
            hres = fxk.solve_coaxial_hinge_loads(
                hspec,
                main_applied_6dof=[float(f_b[0]), fy_tot, fz_tot, float(m_b[0]), my_tot, mz_tot],
                sec_applied_6dof=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ventral_cord_fz_n=0.0,
                te_root_fz_n=0.0,
            )
            r1 = float(hres["stations"][0]["reaction_rad_n"])
            r2 = float(hres["stations"][1]["reaction_rad_n"])
            r3 = float(hres["stations"][2]["reaction_rad_n"])
            mr = float(hres["upgraded_v44c3_3pt_rigid_shaft"]["motor_nonaxial_moment_nm"])
            mc = float(hres["upgraded_v44c3_3pt_with_jaw_coupling"]["motor_nonaxial_moment_nm"])
            sf_m = float(hres["min_sf_all_hinge_lugs_and_bearings"])
            if m_nonax_base > worst["m_nonax_base_nm"]:
                worst["m_nonax_base_nm"] = m_nonax_base
            worst["m_nonax_c3_rigid_nm"] = max(worst["m_nonax_c3_rigid_nm"], mr)
            worst["m_nonax_c3_coupled_nm"] = max(worst["m_nonax_c3_coupled_nm"], mc)
            worst["r_h1_n"] = max(worst["r_h1_n"], r1)
            worst["r_h2_n"] = max(worst["r_h2_n"], r2)
            worst["r_h3_n"] = max(worst["r_h3_n"], r3)
            worst["min_lug_sf"] = min(worst["min_lug_sf"], sf_m)
        self.last_hinge_telemetry = worst
        if self.on_substep_hinge_callback is not None:
            self.on_substep_hinge_callback(float(d.time), worst)


if __name__ == "__main__":
    th = DesignParamsV44()
    sys44 = WholeAircraftSystemV44(th, force_meshes=True)
    xml_out = V44_OUT_DIR / "bipedal_ornithopter_v44_coplanar30.xml"
    xml_out.write_text(sys44.xml_str)
    M_full = np.zeros((sys44.model.nv, sys44.model.nv))
    mujoco.mj_fullM(sys44.model, sys44.data, M_full)
    dof_wl = sys44.act_dof_adr[0]
    p_t = sys44.data.xpos[sys44.id_torso]
    R_t = sys44.data.xmat[sys44.id_torso].reshape(3, 3)
    com_loc = R_t.T @ (sys44.data.subtree_com[sys44.id_torso] - p_t)
    vlm = fxk.AeroVLM3DSolver(sys44.v44.wing, fxk.VTailGeometryModel(), x_cg_torso_m=float(com_loc[0]))
    derivs = vlm.compute_stability_derivatives(u_inf=11.5)
    st = sys44.get_raw_state()
    print(f"[V4.4 COPLANAR-30 MJCF BUILD OK] nv={sys44.model.nv}, nq={sys44.model.nq}, nu={sys44.model.nu}, ngeom={sys44.model.ngeom}, nmesh={sys44.model.nmesh}")
    print(f"  1-wing mass = {sys44.assets['m_1w_tot_kg']*1e3:.2f} g (per seg g: {[round(x*1e3,2) for x in sys44.assets['seg_masses_1w_kg']]})")
    print(f"  MJCF wing_flap_l inertia I_xx = {M_full[dof_wl, dof_wl]:.5f} kg·m² | Total mass = {float(np.sum(sys44.model.body_mass)):.3f} kg")
    print(f"  Standing CG (torso mm): {np.round(com_loc*1000, 1)} | 3D VLM SM = {derivs['static_margin_pct']:.2f}% MAC | Cm_a = {derivs['Cm_alpha']:.3f}")
    print(f"  Standing Clearances: z={st['pos'][2]:.3f} m | WingtipZ=+{st['wingtip_z_min']:.3f} m | GimbalZ=+{st['gimbal_z']:.3f} m | TailSkidZ=+{st['tailskid_z']:.3f} m")
    print(f"  SpaceFrame3D summary: {sys44.assets['spaceframe_3d_summary']}")
    print(f"  Saved MJCF -> {xml_out} ({len(sys44.xml_str):,} bytes)")
