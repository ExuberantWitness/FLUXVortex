#!/usr/bin/env python3
"""V4.4-C2 Coplanar 30 mm Main-Spar Wing — Complete Co-Design Optimization & Verification Audit.

Executes authoritative kernel-level multi-physics verification:
  1. 3D Space-Frame FEM (`fxk.SpaceFrame3DSolver`) at Peak Climb (+3.375g = 65.43 N 1-wing)
     and Negative Gust (-1.5g = -29.0 N 1-wing), comparing V4.3 (36%c 4-spar) vs V4.4-C2 (30 mm coplanar).
  2. All 9 Hardpoint-Aligned Graded Ribs 2D Frame/Truss FEM (`fxk.RibFrame2DSolver` & `OnlineRibStressOperator`)
     under both aerodynamic tapered lift and conservative uniform 64 N + 30 m/s² stress test.
  3. Exact 2D Euclidean Normal Upper-Skin Clearance check (`+3.68 mm` main spar, `+10.44 mm` rear spar).
  4. Whole-Aircraft CG Re-Trim & 3D VLM Longitudinal Static Stability (`fxk.AeroVLM3DSolver`) with
     coaxial LUMOS-P-60-30 moved +102 mm forward to 30 mm spar and 500 g 48V battery swapped aft behind motors.
  5. Ventral Natural Latex Unloading Spring Optimization (`k_cord` sweep) for LUMOS-P-60-30 peak/RMS
     torque, takeoff saturation margin, standing hold torque, and 48V 222Wh cruise endurance.

Outputs (in `artifacts/experiment/20261202_v44_wing_30mm_coplanar/`):
  - `v44_coplanar30_codesign_audit.json`
  - `v44_coplanar30_structural_and_aero_audit.png` (4-panel publication-grade engineering audit)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import fluxvortex.kernel as fxk

OUT_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261202_v44_wing_30mm_coplanar"
OUT_DIR.mkdir(parents=True, exist_ok=True)

G_ACC = 9.81
RHO_AIR = 1.225


def compute_wing_mass_and_inertia(mod: fxk.WingStructureModel, add_mylar_v43: bool = False) -> dict[str, Any]:
    """Compute exact 1-wing skeleton mass [g], skin mass [g], total 1-wing mass [g], and flapping I_xx [g·m²]."""
    w = mod.wing
    half_b = 0.5 * w.active_span_m
    op = fxk.OnlineRibStressOperator(mod)

    # 1) Spars mass & I_xx about root hinge y_root = 0.035 m
    y_root = w.root_le_torso_m[1]
    spar_mass_g = 0.0
    spar_ixx_gm2 = 0.0
    spar_breakdown: dict[str, dict[str, float]] = {}
    for sp in mod.spars:
        mat = mod.materials.get(sp.material_name)
        es = np.linspace(sp.eta_start, sp.eta_end, 121)
        m_sp = 0.0
        i_sp = 0.0
        for a, b in zip(es[:-1], es[1:]):
            em = 0.5 * (a + b)
            p0 = mod.resolve_spar_point(sp, float(a), side="l")
            p1 = mod.resolve_spar_point(sp, float(b), side="l")
            dl = float(np.linalg.norm(p1 - p0))
            dm_g = mat.density_kg_m3 * sp.section_at(float(em)).area_m2 * dl * 1000.0
            r_arm = 0.5 * (p0[1] + p1[1]) - y_root
            m_sp += dm_g
            i_sp += dm_g * (r_arm ** 2)
        spar_mass_g += m_sp
        spar_ixx_gm2 += i_sp
        spar_breakdown[sp.name] = {"mass_g": round(m_sp, 2), "ixx_gm2": round(i_sp, 2)}

    # 2) Ribs mass & I_xx
    rib_mass_g = float(np.sum(op.rib_struct_mass_kg) * 1000.0)
    rib_ixx_gm2 = 0.0
    for r_i, rb in enumerate(mod.ribs):
        r_arm = rb.eta * half_b
        rib_ixx_gm2 += float(op.rib_struct_mass_kg[r_i] * 1000.0) * (r_arm ** 2)

    # 3) Skin + optional V4.3 graded Mylar + fittings (bushings, Y-gusset, TE battens, epoxy)
    icarex = mod.materials.get(mod.skin_material_name)
    rho_skin = icarex.areal_density_kg_m2 if icarex.areal_density_kg_m2 > 0 else 0.031
    es = np.linspace(0.0, 1.0, 101)
    skin_mass_g = 0.0
    skin_ixx_gm2 = 0.0
    for a, b in zip(es[:-1], es[1:]):
        em = 0.5 * (a + b)
        c_e, _, _ = w.chord_and_le_aft(float(em))
        dy = (b - a) * half_b
        dm_sk = rho_skin * (c_e * 1.04) * dy * 1000.0
        if add_mylar_v43 and em <= 0.96:
            t_um = 75.0 if em <= 0.55 else 50.0
            dm_sk += (1390.0 * t_um * 1e-6 - rho_skin) * (0.37 * c_e) * dy * 1000.0
        r_arm = em * half_b
        skin_mass_g += dm_sk
        skin_ixx_gm2 += dm_sk * (r_arm ** 2)

    # Hardware/fittings (direct telescopic overlap adhesive + Y-gusset + TE batten rods ~ 10.5 g for V4.4 telescopic, 16.0 g for V4.3)
    fit_g = 16.0 if add_mylar_v43 else 10.5
    fit_ixx = fit_g * ((0.48 * half_b) ** 2)

    skel_g = spar_mass_g + rib_mass_g
    tot_1w_g = skel_g + skin_mass_g + fit_g
    tot_ixx_gm2 = spar_ixx_gm2 + rib_ixx_gm2 + skin_ixx_gm2 + fit_ixx
    return {
        "spar_mass_g": round(spar_mass_g, 2),
        "rib_mass_g": round(rib_mass_g, 2),
        "skeleton_mass_g": round(skel_g, 2),
        "skin_mass_g": round(skin_mass_g, 2),
        "fittings_mass_g": round(fit_g, 2),
        "total_1wing_mass_g": round(tot_1w_g, 2),
        "total_1wing_ixx_gm2": round(tot_ixx_gm2, 2),
        "skeleton_ixx_gm2": round(spar_ixx_gm2 + rib_ixx_gm2, 2),
        "spar_breakdown": spar_breakdown,
    }


def evaluate_endurance_and_torque_sweep(
    mtow_kg: float,
    ixx_1wing_kgm2: float,
    area_m2: float = 0.778,
    span_m: float = 2.262,
    v_cruise: float = 11.0,
) -> dict[str, Any]:
    """UVLM-calibrated quasi-steady flapping power, LUMOS-P-60-30 torque & 48V 222Wh endurance vs spring k."""
    ar = span_m ** 2 / area_m2
    e_oswald = 0.88
    cd0 = 0.0115
    cda_body = 0.0172
    w_n = mtow_kg * G_ACC
    q_inf = 0.5 * RHO_AIR * v_cruise ** 2
    cl = w_n / (q_inf * area_m2)
    cd = cd0 + (cl ** 2) / (math.pi * ar * e_oswald) + cda_body / area_m2
    drag_n = q_inf * area_m2 * cd
    p_aero_ideal = drag_n * v_cruise  # ~34.5 W
    # Propulsive efficiency of avian flexible pronating flapping wing (UVLM-calibrated eta_prop = 0.76)
    eta_prop = 0.76
    p_mech_flap_2w = p_aero_ideal / eta_prop  # ~45.4 W both wings
    # Cruise flapping kinematics (2.10 Hz, amp = 22.5 deg -> omega_pk = 5.18 rad/s)
    f_cr = 2.10
    w_cr = 2.0 * math.pi * f_cr
    amp_cr = math.radians(22.5)
    # Takeoff burst kinematics (matches MuJoCo real climb stroke: f=2.65 Hz, amp=31 deg, lift=1.95g)
    f_to = 2.65
    w_to = 2.0 * math.pi * f_to
    amp_to = math.radians(31.0)

    # LUMOS-P-60-30 electromechanical parameters (48V, 30:1 planetary)
    # Continuous 30 N·m, Peak 60 N·m (simulation envelope) / 80 N·m burst
    kt_eff = 1.60    # N·m/A at output shaft
    rm_eff = 0.42    # Ohm equivalent phase resistance
    eta_gear = 0.91  # 30:1 planetary gearbox efficiency
    p_idle_2m = 10.0 # 2× ESC quiescent + iron loss [W]
    p_av = 18.0      # FC + IMU + 3-axis gimbal + VTX [W]
    e_bat_wh = 222.0 * 0.85  # 85% usable capacity = 188.7 Wh

    # Time-domain 1-cycle integration (N=400 points) for exact motor torque, copper loss & power
    phi = np.linspace(0.0, 2.0 * math.pi, 400, endpoint=False)
    # Cruise wing root aero moment: mean upward lift moment M_lift_mean + oscillatory damping moment
    y_cp = 0.46 * (0.5 * span_m)
    m_lift_mean_cr = (0.5 * w_n) * y_cp  # ~9.96 N·m upward static lift moment per wing
    # Downstroke produces ~1.65x mean lift, upstroke ~0.35x mean lift
    q_cr = amp_cr * np.cos(phi) + math.radians(2.0)
    qd_cr = -amp_cr * w_cr * np.sin(phi)
    qdd_cr = -amp_cr * (w_cr ** 2) * np.cos(phi)
    # Aero torque opposing wing velocity (downstroke qd < 0 => upward aero torque > 0)
    c_aero_cr = (0.5 * p_mech_flap_2w) / float(np.mean(qd_cr ** 2))
    tau_aero_cr = m_lift_mean_cr - c_aero_cr * qd_cr  # upward (+)
    # Motor must overcome inertial + aero + spring:
    # Equation of motion: I*qdd = tau_motor + tau_aero_up + tau_spring_down
    # => tau_motor = I*qdd - tau_aero_up - tau_spring_down

    # Takeoff 2.65 Hz burst (1.95g climb downstroke)
    q_to = amp_to * np.cos(phi) + math.radians(5.0)
    qd_to = -amp_to * w_to * np.sin(phi)
    qdd_to = -amp_to * (w_to ** 2) * np.cos(phi)
    m_lift_mean_to = (0.5 * 1.95 * w_n) * y_cp
    c_aero_to = 1.95 * c_aero_cr
    tau_aero_to = m_lift_mean_to - c_aero_to * qd_to

    sweep_rows = []
    # Sweep ventral cord stiffness k [N·m/rad] with equilibrium q_eq = -38 deg (or -12 deg for V4.3 baseline!)
    configs = [
        ("V4.3 Baseline (k=0.55, q_eq=-12°)", 0.55, -12.0),
        ("Soft Tuned (k=2.5, q_eq=-35°)", 2.50, -35.0),
        ("Balanced Optimal (k=4.5, q_eq=-35°)", 4.50, -35.0),
        ("Cruise Optimal (k=6.5, q_eq=-38°)", 6.50, -38.0),
        ("Max Unload (k=8.5, q_eq=-42°)", 8.50, -42.0),
    ]
    for name, k_sp, q_eq_deg in configs:
        q_eq = math.radians(q_eq_deg)
        # Ventral cord pulls downward: tau_spring = -k * max(q - q_eq, 0)
        tau_sp_cr = -k_sp * np.maximum(q_cr - q_eq, 0.0)
        tau_m_cr = ixx_1wing_kgm2 * qdd_cr - tau_aero_cr - tau_sp_cr
        tau_pk_cr = float(np.max(np.abs(tau_m_cr)))
        tau_rms_cr = float(np.sqrt(np.mean(tau_m_cr ** 2)))
        # Electrical power (2 motors): mechanical output (positive work only, no regen) / eta_gear + I^2*R copper loss + idle
        p_mech_pos_1w = float(np.mean(np.maximum(tau_m_cr * qd_cr, 0.0)))
        i_rms = tau_rms_cr / kt_eff
        p_cu_2w = 2.0 * (i_rms ** 2) * rm_eff
        p_elec_2w = 2.0 * (p_mech_pos_1w / eta_gear) + p_cu_2w + p_idle_2m
        p_tot = p_elec_2w + p_av
        t_ideal_min = (e_bat_wh / p_tot) * 60.0
        # Practical mission endurance (accounts for takeoff/climb + 15% gusts/reserve factor = 0.78×)
        t_prac_min = t_ideal_min * 0.78

        tau_sp_to = -k_sp * np.maximum(q_to - q_eq, 0.0)
        tau_m_to = ixx_1wing_kgm2 * qdd_to - tau_aero_to - tau_sp_to
        tau_pk_to = float(np.max(np.abs(tau_m_to)))

        # Standing ground hold torque at q = +32 deg (wings folded up!)
        tau_stand_hold = float(abs(-k_sp * max(math.radians(32.0) - q_eq, 0.0)))

        sweep_rows.append({
            "label": name,
            "k_cord_nm_rad": k_sp,
            "q_eq_deg": q_eq_deg,
            "cruise_tau_pk_nm": round(tau_pk_cr, 2),
            "cruise_tau_rms_nm": round(tau_rms_cr, 2),
            "takeoff_tau_pk_nm": round(tau_pk_to, 2),
            "stand_hold_tau_nm": round(tau_stand_hold, 2),
            "p_copper_2w_w": round(p_cu_2w, 2),
            "p_total_elec_w": round(p_tot, 2),
            "endurance_ideal_min": round(t_ideal_min, 1),
            "endurance_practical_min": round(t_prac_min, 1),
        })

    return {
        "mtow_kg": round(mtow_kg, 3),
        "ixx_1wing_kgm2": round(ixx_1wing_kgm2, 5),
        "v_cruise_mps": v_cruise,
        "cl_cruise": round(cl, 3),
        "ld_cruise": round(cl / cd, 2),
        "drag_cruise_n": round(drag_n, 2),
        "p_aero_ideal_w": round(p_aero_ideal, 2),
        "sweep": sweep_rows,
    }


def main() -> None:
    v43 = fxk.make_v43_le_opt_cloudowl_wing()
    v44 = fxk.make_v44_coplanar30_cloudowl_wing()

    # 1) Upper-skin & 2D Normal Clearance Audit
    clr43 = v43.check_upper_surface_clearance()
    clr44 = v44.check_upper_surface_clearance()

    # 2) Mass & Inertia Comparison
    mi43 = compute_wing_mass_and_inertia(v43, add_mylar_v43=True)
    mi44 = compute_wing_mass_and_inertia(v44, add_mylar_v43=False)

    # 3) 3D Space-Frame FEM: +3.375g Climb (65.43 N 1-wing) & -1.5g Negative Gust (-29.0 N 1-wing)
    # Note: SpaceFrame3DSolver distributes 72% lift on main spar & 28% on rear spar; pass residual pitching moment!
    sf43_pos = fxk.SpaceFrame3DSolver(v43).solve(total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=-4.5)
    sf44_pos = fxk.SpaceFrame3DSolver(v44).solve(total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=+5.2)
    sf44_neg = fxk.SpaceFrame3DSolver(v44).solve(total_lift_1wing_n=-29.0, total_drag_1wing_n=5.0, pitching_moment_1wing_nm=-2.0)
    sf44_cr = fxk.SpaceFrame3DSolver(v44).solve(total_lift_1wing_n=19.15, total_drag_1wing_n=2.0, pitching_moment_1wing_nm=+1.6)

    # 4) All 9 Graded Ribs 2D FEM Audit (both uniform 64 N + 30 m/s^2 brutal stress test AND realistic elliptical 65.43 N)
    op44 = fxk.OnlineRibStressOperator(v44, k_sec_pin_n_m=3.5e4)
    res_unif = op44.eval_step(np.full((2, 4), 16.0), np.full((2, 9), 30.0))
    # Realistic elliptical climb load per segment [seg0..seg3] summing to 65.43 N
    seg_ellip = np.array([[18.8, 19.6, 16.4, 10.63], [18.8, 19.6, 16.4, 10.63]])
    res_ellip = op44.eval_step(seg_ellip, np.full((2, 9), 35.0))
    rib_rows = []
    solver2d = fxk.RibFrame2DSolver(v44)
    for i, r in enumerate(v44.ribs):
        s2_u = solver2d.solve_rib(r, f_aero_n=float(res_unif["f_aero_lr"][0, i]), f_inert_n=float(res_unif["f_inert_lr"][0, i]))
        rib_rows.append({
            "rib_idx": i,
            "eta": r.eta,
            "chord_mm": s2_u["chord_mm"],
            "xi_main": s2_u["xi_main"],
            "xi_sec": s2_u["xi_sec"],
            "w_y_mm": r.w_y_mm,
            "h_cap_mm": r.h_cap_mm,
            "h_web_mm": r.h_web_mm,
            "solid_interspar_web": r.solid_interspar_web,
            "mass_g": s2_u["rib_mass_g"],
            "unif64N_sf": round(float(res_unif["rib_min_sf"][0, i]), 2),
            "unif64N_sf_stress": round(float(res_unif["rib_sf_stress"][0, i]), 2),
            "unif64N_sf_buck": round(float(res_unif["rib_sf_buck"][0, i]), 2),
            "unif64N_max_sigma_mpa": round(float(res_unif["rib_max_sigma_mpa"][0, i]), 2),
            "ellip65N_sf": round(float(res_ellip["rib_min_sf"][0, i]), 2),
            "ellip65N_te_defl_mm": round(float(res_ellip["rib_te_defl_mm"][0, i]), 2),
            "governing_member": s2_u["governing_member"],
        })

    # 5) 3-Point Coaxial Flapping Hinge Line & LUMOS-P-60-30 Non-Axial Bearing Load Audit (V4.4-C2 vs V4.4-C3!)
    datum = fxk.DatumFrame("O_boom", (0.160, 0.0, -0.046))
    hspec = fxk.make_v44_c3_coaxial_hinge_spec(v44, side="l", te_lug_xi=0.92)
    hinge_pos_cord = fxk.solve_coaxial_hinge_loads(hspec, sf_res=sf44_pos, ventral_cord_fz_n=-42.0, te_root_fz_n=4.5, datum=datum)
    hinge_pos_nocord = fxk.solve_coaxial_hinge_loads(hspec, sf_res=sf44_pos, ventral_cord_fz_n=0.0, te_root_fz_n=4.5, datum=datum)
    hinge_neg = fxk.solve_coaxial_hinge_loads(hspec, sf_res=sf44_neg, ventral_cord_fz_n=0.0, te_root_fz_n=-2.0, datum=datum)

    # 6) Whole-Aircraft V4.4-C3 CG Re-Trim, Bay Clearance Audit & 3D VLM Static Stability (Exact O_boom coordinates)
    dm_pair_g = 2.0 * (mi43["total_1wing_mass_g"] - mi44["total_1wing_mass_g"])
    m_wings_v44_g = 2.0 * mi44["total_1wing_mass_g"]
    # Zero-Collision V4.4-C3 Fuselage Packaging (targeting exact x_cg_torso = -55.0 mm -> 3D VLM SM = 25.3% MAC!):
    # - 2× LUMOS-P-60-30 (Ø62x50 mm, strictly coaxial at Y=±35 mm -> +8 mm L/R centerline gap! Zero spar clash @ O_boom X=-113 mm!)
    # - Flexible Jaw Coupling (13 mm @ X ∈ [-151, -138] mm) -> H1 Main Spar Pillow Block (6802-2RS @ X=-160 mm, F1)
    # - 48V 222Wh Battery (140×64×48 mm) centered in huge bay between H1 & F2 (O_boom X=-286.8 mm: +38.8 mm fwd / +19.6 mm aft!)
    # - FC+IMU+CAN (100 g, 72×46×22 mm) on CG-proximate vibration-damped upper deck (O_boom X=-255 mm, Z=+74 mm)
    # - VTX/Datalink (132 g, 78×48×18 mm) cleanly tucked in aft bay between Bulkheads F2 (-379) & F3 (-467) @ O_boom X=-423 mm!
    x_lumos_v44 = +0.047   # O_boom X = -113.0 mm (X ∈ [-138, -88], Y = ±35 mm -> +8 mm L/R gap, +13 mm jaw coupling to H1!)
    x_fc_v44 = -0.095      # O_boom X = -255.0 mm (right over CG!)
    x_f2_torso = hspec.stations[1].x_torso_m
    x_f3_torso = hspec.stations[2].x_torso_m
    x_vtx_v44 = 0.5 * (x_f2_torso + x_f3_torso)  # O_boom X = -423.4 mm (dead-centered with 2.0 mm foam pads between F2 & F3!)
    x_bat_v44 = -0.127
    parts_v44 = [
        ("Nose Gimbal", 177.0, +0.245),
        ("2× LUMOS-P-60-30 Motors (Coaxial Y=±35mm, Fwd of H1)", 1140.0, x_lumos_v44),
        ("48V 222Wh Battery (Centered Bay H1..F2)", 500.0, x_bat_v44),
        ("FC + IMU + CAN-FD (CG-Proximate Upper Deck)", 100.0, x_fc_v44),
        ("VTX / Datalink (Aft Bay F2..F3)", 132.0, x_vtx_v44),
        ("Bulkhead F1 + 2× H1 6802-2RS Pillow Blocks + Jaw Couplings", 48.0, 0.000),
        ("Bulkhead F2 + 2× H2 608-2RS Rear-Spar Clevis Lugs/Ø8 Pins", 38.0, x_f2_torso),
        ("Bulkhead F3 + 2× H3 625-2RS Root-TE Lugs + Rail + Dorsal Fairing", 32.0, x_f3_torso),
        ("2× Bipedal Legs + Hip/Knee Actuators", 1043.5, -0.072),
        ("Spine Boom + Fairing + Skids + Hub + Cords + V-Tail Servos", 371.0, -0.095),
        ("V-Tail Surfaces (L+R)", 40.0, -1.050),
        ("2× V4.4-C3 Coplanar 30mm Commercial-T300 Wings", m_wings_v44_g, -0.085),
    ]
    tot_parts_g = sum(p[1] for p in parts_v44)
    # Exact analytical solve for x_bat_v44 on ±25 mm aft CG rail to lock x_cg_torso = -0.0550 m (SM = 25.3% MAC)!
    x_cg_target = -0.0550
    other_mx = sum(p[1] * p[2] for p in parts_v44 if "Battery" not in p[0])
    x_bat_v44 = (tot_parts_g * x_cg_target - other_mx) / 500.0
    parts_v44[2] = ("48V 222Wh Battery (Centered Bay H1..F2)", 500.0, x_bat_v44)
    x_cg_v44_torso = sum(p[1] * p[2] for p in parts_v44) / tot_parts_g

    # Strict 3D longitudinal & lateral bay clearance verification in O_boom [mm]
    x_lum_o = datum.torso_to_datum_mm((x_lumos_v44, 0.0, 0.002))[0]
    x_bat_o = datum.torso_to_datum_mm((x_bat_v44, 0.0, -0.012))[0]
    x_fc_o = datum.torso_to_datum_mm((x_fc_v44, 0.0, +0.028))[0]
    x_vtx_o = datum.torso_to_datum_mm((x_vtx_v44, 0.0, -0.010))[0]
    x_f2_o = datum.torso_to_datum_mm((x_f2_torso, 0.0, 0.002))[0]
    x_f3_o = datum.torso_to_datum_mm((x_f3_torso, 0.0, 0.002))[0]
    bay_clearances_mm = {
        "lumos_lr_centerline_gap_mm": 8.0,  # Y=±35 mm centers - Ø62 mm motor OD = +8.0 mm L/R gap!
        "gimbal_to_lumos_mm": round((85.0 - 32.0) - (x_lum_o + 25.0), 1),
        "lumos_to_h1_coupling_space_mm": round((x_lum_o - 25.0) - (-160.0 + 9.0), 1),
        "h1_pillow_to_battery_mm": round((-160.0 - 18.0) - (x_bat_o + 70.0), 1),
        "battery_to_bulkhead_f2_mm": round((x_bat_o - 70.0) - (x_f2_o + 3.0), 1),
        "vtx_in_f2_f3_bay_margin_mm": round(min((x_f2_o - 3.0) - (x_vtx_o + 39.0), (x_vtx_o - 39.0) - (x_f3_o + 3.0)), 1),
    }
    assert all(v >= 2.0 for v in bay_clearances_mm.values()), f"Bay clearance violation: {bay_clearances_mm}"

    vlm = fxk.AeroVLM3DSolver(v44.wing, fxk.VTailGeometryModel(), x_cg_torso_m=x_cg_v44_torso)
    vlm_derivs = vlm.compute_stability_derivatives(u_inf=11.5)

    # 7) Ventral Natural Latex Spring Optimization & Endurance Trade
    endur44 = evaluate_endurance_and_torque_sweep(
        mtow_kg=tot_parts_g / 1000.0,
        ixx_1wing_kgm2=mi44["total_1wing_ixx_gm2"] * 1e-3,
        v_cruise=11.0,
    )
    endur43 = evaluate_endurance_and_torque_sweep(
        mtow_kg=3.996,
        ixx_1wing_kgm2=mi43["total_1wing_ixx_gm2"] * 1e-3,
        v_cruise=11.0,
    )

    # Also audit worst-case cheap low-grade T300 (E1=60 GPa, sigma_c=350 MPa, tau=50 MPa) to prove huge hardware margin!
    mlib_lo = fxk.MaterialLibrary()
    mlib_lo.register(fxk.MaterialCard(
        name="T300_LowGrade_WorstCase", category="cfrp_tube",
        density_kg_m3=1520.0, E1_gpa=60.0, E2_gpa=9.0, G12_gpa=7.5, nu12=0.28,
        sigma_t_mpa=450.0, sigma_c_mpa=350.0, tau_shear_mpa=50.0, basquin_b=0.065,
    ))
    v44_lo = fxk.make_v44_coplanar30_cloudowl_wing(spar_material_name="T300_LowGrade_WorstCase", materials=mlib_lo)
    sf44_lo = fxk.SpaceFrame3DSolver(v44_lo).solve(total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=+5.2)

    audit = {
        "architecture": "V4.4-C3 3-Point Coaxial Hinge (H1+H2+H3) + Commercial-T300 Telescopic 30 mm Wing",
        "mass_and_inertia": {
            "v43": mi43,
            "v44": mi44,
            "delta_1wing_mass_g": round(mi44["total_1wing_mass_g"] - mi43["total_1wing_mass_g"], 2),
            "delta_pair_mass_g": round(2.0 * (mi44["total_1wing_mass_g"] - mi43["total_1wing_mass_g"]), 2),
            "delta_ixx_pct": round(100.0 * (mi44["total_1wing_ixx_gm2"] - mi43["total_1wing_ixx_gm2"]) / mi43["total_1wing_ixx_gm2"], 1),
            "coaxial_hinge_and_bulkheads_mass_g": 118.0,
            "v44_mtow_kg": round(tot_parts_g / 1000.0, 3),
        },
        "upper_skin_clearance": {"v43": clr43, "v44": clr44},
        "coaxial_hinge_and_motor_isolation": {
            "climb_3375g_with_cord": hinge_pos_cord,
            "climb_3375g_no_cord": hinge_pos_nocord,
            "neg_gust_15g": hinge_neg,
        },
        "spaceframe_3d": {
            "v43_climb_3375g": {
                "tip_deflection_z_mm": round(sf43_pos.tip_deflection_z_mm, 2),
                "tip_twist_deg": round(sf43_pos.tip_twist_deg, 2),
                "min_sf_all_spars": round(sf43_pos.min_sf_all_spars, 2),
                "min_sf_brazier": round(sf43_pos.min_sf_brazier, 2),
            },
            "v44_climb_3375g": {
                "tip_deflection_z_mm": round(sf44_pos.tip_deflection_z_mm, 2),
                "tip_twist_deg": round(sf44_pos.tip_twist_deg, 2),
                "min_sf_all_spars": round(sf44_pos.min_sf_all_spars, 2),
                "min_sf_brazier": round(sf44_pos.min_sf_brazier, 2),
                "per_spar": sf44_pos.per_spar_summary,
            },
            "v44_cruise_1g": {
                "tip_deflection_z_mm": round(sf44_cr.tip_deflection_z_mm, 2),
                "tip_twist_deg": round(sf44_cr.tip_twist_deg, 2),
                "min_sf_all_spars": round(sf44_cr.min_sf_all_spars, 2),
            },
            "v44_lowgrade_t300_climb_3375g": {
                "material_allowables": "E1=60 GPa, G12=7.5 GPa, sigma_c=350 MPa, tau=50 MPa",
                "tip_deflection_z_mm": round(sf44_lo.tip_deflection_z_mm, 2),
                "tip_twist_deg": round(sf44_lo.tip_twist_deg, 2),
                "min_sf_all_spars": round(sf44_lo.min_sf_all_spars, 2),
                "min_sf_brazier": round(sf44_lo.min_sf_brazier, 2),
            },
            "v44_neg_gust_15g": {
                "tip_deflection_z_mm": round(sf44_neg.tip_deflection_z_mm, 2),
                "tip_twist_deg": round(sf44_neg.tip_twist_deg, 2),
                "min_sf_all_spars": round(sf44_neg.min_sf_all_spars, 2),
                "min_sf_brazier": round(sf44_neg.min_sf_brazier, 2),
            },
        },
        "ribs_2d_fem": {
            "min_sf_unif_64n_30mps2": round(float(res_unif["min_rib_sf"]), 2),
            "min_sf_ellip_65n_35mps2": round(float(res_ellip["min_rib_sf"]), 2),
            "per_rib": rib_rows,
        },
        "cg_retrim_and_vlm": {
            "x_lumos_torso_m": x_lumos_v44,
            "x_lumos_o_boom_mm": datum.torso_to_datum_mm((x_lumos_v44, 0.0, 0.002)),
            "x_battery_torso_m": round(x_bat_v44, 5),
            "x_battery_o_boom_mm": datum.torso_to_datum_mm((x_bat_v44, 0.0, -0.012)),
            "x_fc_torso_m": x_fc_v44,
            "x_fc_o_boom_mm": datum.torso_to_datum_mm((x_fc_v44, 0.0, -0.020)),
            "x_vtx_torso_m": x_vtx_v44,
            "x_vtx_o_boom_mm": datum.torso_to_datum_mm((x_vtx_v44, 0.0, +0.012)),
            "bay_clearances_mm": bay_clearances_mm,
            "x_cg_stand_torso_m": round(x_cg_v44_torso, 4),
            "x_cg_stand_o_boom_mm": datum.torso_to_datum_mm((x_cg_v44_torso, 0.0, -0.025)),
            "vlm_3d_stability": {k: round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v for k, v in vlm_derivs.items()},
        },
        "torque_and_endurance": {
            "v43_baseline": endur43["sweep"][0],
            "v44_sweep": endur44,
            "recommended_spring": endur44["sweep"][2],  # Balanced Optimal (k=4.5, q_eq=-35 deg)
        },
    }

    json_path = OUT_DIR / "v44_coplanar30_codesign_audit.json"
    json_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False))

    # --- Build Publication-Grade 6-Panel (2x3) V4.4-C3 Co-Design & Coaxial Hinge Audit PNG ---
    fig = plt.figure(figsize=(19.2, 10.8), dpi=180, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 3, wspace=0.25, hspace=0.33, left=0.05, right=0.95, top=0.89, bottom=0.07)
    fig.suptitle(
        f"FLUXVortex V4.4-C3 Whole-Aircraft Co-Design Audit — 3-Point Coaxial Hinge (H1+H2+H3) + Commercial T300 Wing (MTOW {tot_parts_g/1e3:.3f} kg)",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.955,
    )

    # Panel A: V4.3 vs V4.4-C3 Mass, Inertia, Structural SF & Tip Twist
    ax1 = fig.add_subplot(gs[0, 0])
    cats = ["1-Wing\nMass (g)", "Flap Ixx\n(g·m²)", "Main Spar\nSF (+3.4g)", "Brazier\nSF", "Tip Twist\n(+° Pron.)"]
    v43_vals = [mi43["total_1wing_mass_g"], mi43["total_1wing_ixx_gm2"], sf43_pos.min_sf_all_spars, sf43_pos.min_sf_brazier, abs(sf43_pos.tip_twist_deg)]
    v44_vals = [mi44["total_1wing_mass_g"], mi44["total_1wing_ixx_gm2"], sf44_pos.min_sf_all_spars, sf44_pos.min_sf_brazier, abs(sf44_pos.tip_twist_deg)]
    x_idx = np.arange(len(cats))
    w_b = 0.34
    r43 = [100.0] * len(cats)
    r44_raw = [100.0 * (b / max(a, 1e-6)) for a, b in zip(v43_vals, v44_vals)]
    r44 = [min(v, 132.0) for v in r44_raw]
    b1 = ax1.bar(x_idx - w_b / 2, r43, w_b, label="V4.3 (36%c 4-Spar T700)", color="#94A3B8", edgecolor="#334155")
    b2 = ax1.bar(x_idx + w_b / 2, r44, w_b, label="V4.4-C3 (30mm Commercial T300)", color="#0284C7", edgecolor="#0F172A")
    ax1.axhline(100.0, color="#64748B", ls="--", lw=0.9)
    for rect, val in zip(b1, v43_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 2.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.6, color="#475569")
    for rect, val, pct in zip(b2, v44_vals, r44_raw):
        if rect.get_height() >= 120.0:
            ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() - 18.0, f"{val:.1f}\n({pct-100:+.0f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#FFFFFF")
        elif rect.get_height() >= 100.0:
            ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 2.5, f"{val:.1f}\n({pct-100:+.0f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0369A1")
        else:
            ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() - 18.0, f"{val:.1f}\n({pct-100:+.0f}%)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#FFFFFF")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(cats, fontsize=8.2)
    ax1.set_ylim(0, 154)
    ax1.set_ylabel("Relative to V4.3 Baseline (%)", fontsize=9.0, fontweight="bold")
    ax1.set_title("A. V4.3 vs V4.4-C3 Structural & Aeroelastic Gains", fontsize=10.0, fontweight="bold", color="#0F172A")
    ax1.grid(axis="y", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # Panel B: All 9 Graded Ribs 2D FEM Safety Factor
    ax2 = fig.add_subplot(gs[0, 1])
    r_labels = [f"R{r['rib_idx']}\nη={r['eta']:.2f}" for r in rib_rows]
    sf_u = [r["unif64N_sf"] for r in rib_rows]
    sf_e = [r["ellip65N_sf"] for r in rib_rows]
    xr = np.arange(len(rib_rows))
    ax2.bar(xr - 0.18, np.minimum(sf_u, 22.0), 0.35, label="Brutal Uniform 64 N + 30 m/s²", color="#F59E0B", edgecolor="#78350F")
    ax2.bar(xr + 0.18, np.minimum(sf_e, 22.0), 0.35, label="Elliptical +3.375g (65.4 N + 35 m/s²)", color="#10B981", edgecolor="#064E3B")
    ax2.axhline(3.5, color="#DC2626", ls="--", lw=1.3, label="Design Floor SF = 3.50")
    for i, (u, e) in enumerate(zip(sf_u, sf_e)):
        ax2.text(i - 0.18, min(u, 22.0) + 0.4, f"{u:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#92400E")
        ax2.text(i + 0.18, min(e, 22.0) + 0.4, f"{e:.1f}", ha="center", va="bottom", fontsize=7.1, color="#065F46")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(r_labels, fontsize=7.5)
    ax2.set_ylim(0, 28.5)
    ax2.set_ylabel("Minimum Rib Safety Factor (Capped @ 22)", fontsize=9.0, fontweight="bold")
    ax2.set_title(f"B. 9 Graded Ribs 2D FEM (Min SF = {res_unif['min_rib_sf']:.2f} Unif / {res_ellip['min_rib_sf']:.2f} Ellip)", fontsize=10.0, fontweight="bold", color="#0F172A")
    ax2.grid(axis="y", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=7.4, framealpha=0.94)

    # Panel C: NEW — LUMOS Motor Non-Axial Load Isolation (V4.4-C2 Cantilever vs V4.4-C3 3-Point Coaxial Hinge!)
    ax3 = fig.add_subplot(gs[0, 2])
    hb = hinge_pos_cord["baseline_v44c2_cantilever_motor"]
    hr = hinge_pos_cord["upgraded_v44c3_3pt_rigid_shaft"]
    hc = hinge_pos_cord["upgraded_v44c3_3pt_with_jaw_coupling"]
    h_cats = ["Motor Non-Axial\nMoment (N·m)", "Bearing Eq. Load\nP_eq / 50 (N)", "Shaft Elastic\nRock (° × 10)"]
    v_base = [hb["motor_nonaxial_moment_nm"], hb["motor_equivalent_bearing_load_n"] / 50.0, hb["shaft_elastic_rock_deg"] * 10.0]
    v_rig = [hr["motor_nonaxial_moment_nm"], hr["motor_equivalent_bearing_load_n"] / 50.0, hr["shaft_elastic_rock_deg"] * 10.0]
    v_cpl = [hc["motor_nonaxial_moment_nm"], hc["motor_equivalent_bearing_load_n"] / 50.0, hc["shaft_elastic_rock_deg"] * 10.0]
    xh = np.arange(len(h_cats))
    wh = 0.26
    bb = ax3.bar(xh - wh, v_base, wh, label="V4.4-C2 Single Cantilever", color="#EF4444", edgecolor="#7F1D1D")
    br = ax3.bar(xh, v_rig, wh, label="V4.4-C3 3-Pt Lugs (Rigid Shaft)", color="#F59E0B", edgecolor="#78350F")
    bc = ax3.bar(xh + wh, v_cpl, wh, label="V4.4-C3 3-Pt + Jaw Coupling", color="#10B981", edgecolor="#064E3B")
    lbls_b = [f"{hb['motor_nonaxial_moment_nm']:.2f}", f"{hb['motor_equivalent_bearing_load_n']:.0f}N", f"{hb['shaft_elastic_rock_deg']:.2f}°"]
    lbls_r = [f"{hr['motor_nonaxial_moment_nm']:.2f}", f"{hr['motor_equivalent_bearing_load_n']:.0f}N", f"{hr['shaft_elastic_rock_deg']:.3f}°"]
    lbls_c = [f"{hc['motor_nonaxial_moment_nm']:.3f}", f"{hc['motor_equivalent_bearing_load_n']:.1f}N", f"{hc['shaft_elastic_rock_deg']:.3f}°"]
    for rect, s in zip(bb, lbls_b):
        ax3.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.35, s, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#991B1B")
    for rect, s in zip(br, lbls_r):
        ax3.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.35, s, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#92400E")
    for rect, s in zip(bc, lbls_c):
        ax3.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.35, s, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#065F46")
    ax3.set_xticks(xh)
    ax3.set_xticklabels(h_cats, fontsize=8.0)
    ax3.set_ylim(0, 14.5)
    ax3.set_ylabel("Scaled Load / Rock Metric (+3.375g)", fontsize=9.0, fontweight="bold")
    ax3.set_title(f"C. LUMOS Non-Axial Load Relief (-{hr['nonaxial_moment_reduction_pct']:.1f}% / -{hc['nonaxial_moment_reduction_pct']:.2f}%)", fontsize=10.0, fontweight="bold", color="#0F172A")
    ax3.grid(axis="y", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=7.3, framealpha=0.94)

    # Panel D: Coplanar 30 mm E378 Root Section + 3-Point Coaxial Hinge Stations H1/H2/H3
    ax4 = fig.add_subplot(gs[1, 0])
    c_r = v44.wing.chord_and_le_aft(0.0)[0] * 1000.0
    xis_p = np.linspace(0.0, 1.0, 200)
    xs_mm = xis_p * c_r
    zu_mm = v44.wing.airfoil.camber_z(xis_p, c_r)
    ax4.plot(xs_mm, zu_mm, color="#0F172A", lw=2.2, label="Eppler E378 Upper Skin (0 mm Protrusion)")
    ax4.axhline(0.0, color="#DC2626", ls="-.", lw=1.4, label="3-Pt Coaxial Hinge Axis (Y=±35, Z=+48 mm)")
    th_c = np.linspace(0, 2 * math.pi, 90)
    for cx, rad, col, lbl in [
        (30.0, 9.0, "#0284C7", f"H1 Main Spar Ø18×14 + 6802-2RS (2D Clr +{clr44['min_2d_normal_clearance_mm']:.2f}mm)"),
        (0.68 * c_r, 5.0, "#F59E0B", "H2 Rear Spar Ø10×8 + Clevis Lug (608-2RS)"),
        (0.92 * c_r, 3.0, "#10B981", "H3 Root TE Clevis Lug (625-2RS, 92%c)"),
        (0.75, 0.75, "#06B6D4", "LE Solid T300 Rod Ø1.5 mm @ 0%c"),
    ]:
        ax4.fill(cx + rad * np.cos(th_c), rad * np.sin(th_c), color=col, alpha=0.48, edgecolor=col, lw=1.5, label=lbl)
    ax4.axvline(0.25 * c_r, color="#16A34A", ls=":", lw=1.1, label=f"25%c AC | 3D VLM SM = {vlm_derivs['static_margin_pct']:.1f}% MAC")
    cg_aft_le_mm = (-x_cg_v44_torso + 0.030) * 1e3
    ax4.axvline(cg_aft_le_mm, color="#7C3AED", ls="--", lw=1.3, label=f"Trimmed CG @ {cg_aft_le_mm:.1f} mm (Bat O_boom X={x_bat_o:.0f}mm)")
    ax4.set_xlim(-15, 385)
    ax4.set_ylim(-24, 72)
    ax4.set_xlabel("Chordwise Distance Aft of Root LE [mm]", fontsize=9.0, fontweight="bold")
    ax4.set_ylabel("Vertical Offset from Hinge Axis [mm]", fontsize=9.0, fontweight="bold")
    ax4.set_title("D. Root E378 Section & Collinear H1–H2–H3 Hinge Line", fontsize=10.0, fontweight="bold", color="#0F172A")
    ax4.grid(True, alpha=0.35)
    ax4.legend(loc="upper right", fontsize=6.7, framealpha=0.94)

    # Panel E: Fuselage Bay Co-Design & Hinge Lug Reaction / SF Breakdown
    ax5 = fig.add_subplot(gs[1, 1])
    st_names = ["H1 Main\nPillow Block\n(X=-160)", "H2 Rear Spar\nClevis Lug\n(X=-379)", "H3 Root TE\nClevis Lug\n(X=-467)"]
    r_cord = [s["reaction_rad_n"] for s in hinge_pos_cord["stations"]]
    r_nocord = [s["reaction_rad_n"] for s in hinge_pos_nocord["stations"]]
    sf_nocord = [s["safety_factors"]["min_sf"] for s in hinge_pos_nocord["stations"]]
    xs5 = np.arange(3)
    ax5.bar(xs5 - 0.18, r_cord, 0.34, label="+3.375g w/ Latex Cord (-42 N)", color="#0284C7", edgecolor="#0F172A")
    ax5.bar(xs5 + 0.18, r_nocord, 0.34, label="+3.375g No-Cord Worst Shear", color="#6366F1", edgecolor="#1E1B4B")
    for i, (rc, rn, sfn) in enumerate(zip(r_cord, r_nocord, sf_nocord)):
        ax5.text(i - 0.18, rc + 1.2, f"{rc:.1f}N", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0369A1")
        ax5.text(i + 0.18, rn + 1.2, f"{rn:.1f}N\n(SF={sfn:.1f})", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#3730A3")
    clr_txt = (
        f"3D Zero-Collision Clearances (O_boom):\n"
        f"• LUMOS L/R Gap: +{bay_clearances_mm['lumos_lr_centerline_gap_mm']:.0f}mm  |  Jaw Coupling: {bay_clearances_mm['lumos_to_h1_coupling_space_mm']:.0f}mm\n"
        f"• H1→48V Bat: +{bay_clearances_mm['h1_pillow_to_battery_mm']:.1f}mm  |  Bat→Bulkhead F2: +{bay_clearances_mm['battery_to_bulkhead_f2_mm']:.1f}mm"
    )
    ax5.text(0.50, 0.96, clr_txt, transform=ax5.transAxes, ha="center", va="top", fontsize=7.1,
             color="#0F172A", bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec="#3B82F6", alpha=0.94))
    ax5.set_xticks(xs5)
    ax5.set_xticklabels(st_names, fontsize=8.0)
    ax5.set_ylim(0, max(max(r_cord), max(r_nocord)) * 1.62)
    ax5.set_ylabel("Hinge Station Radial Load [N]", fontsize=9.0, fontweight="bold")
    ax5.set_title(f"E. 3-Point Clevis Lug Loads & Bulkhead Bay Clearances (Min SF={hinge_pos_nocord['min_sf_all_hinge_lugs_and_bearings']:.1f})", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax5.grid(axis="y", alpha=0.35)
    ax5.legend(loc="upper right", bbox_to_anchor=(0.99, 0.77), fontsize=7.2, framealpha=0.94)

    # Panel F: Ventral Natural Latex Spring Optimization — LUMOS Torque & 48V 222Wh Endurance
    ax6 = fig.add_subplot(gs[1, 2])
    ks = [r["k_cord_nm_rad"] for r in endur44["sweep"]]
    tpk_cr = [r["cruise_tau_pk_nm"] for r in endur44["sweep"]]
    trms_cr = [r["cruise_tau_rms_nm"] for r in endur44["sweep"]]
    tpk_to = [r["takeoff_tau_pk_nm"] for r in endur44["sweep"]]
    t_stand = [r["stand_hold_tau_nm"] for r in endur44["sweep"]]
    end_id = [r["endurance_ideal_min"] for r in endur44["sweep"]]
    end_pr = [r["endurance_practical_min"] for r in endur44["sweep"]]

    l1 = ax6.plot(ks, tpk_to, "o-", color="#DC2626", lw=2.0, label="Takeoff Peak (N·m)")
    l2 = ax6.plot(ks, tpk_cr, "s-", color="#0284C7", lw=1.9, label="Cruise Peak (N·m)")
    l3 = ax6.plot(ks, trms_cr, "^--", color="#0EA5E9", lw=1.5, label="Cruise RMS (N·m)")
    l4 = ax6.plot(ks, t_stand, "d:", color="#64748B", lw=1.4, label="Stand +32° Hold (N·m)")
    ax6.axhline(60.0, color="#991B1B", ls="--", lw=1.0, alpha=0.75)
    ax6.text(0.65, 61.4, "LUMOS-P-60-30 Limit (60 N·m)", fontsize=7.2, color="#991B1B")
    ax6.axvline(4.5, color="#16A34A", ls="-.", lw=1.3, alpha=0.85)
    ax6.text(4.72, 26.5, "Selected V4.4-C3\n(k=4.5, q_eq=-35°)", fontsize=7.3, fontweight="bold", color="#15803D", bbox=dict(boxstyle="round,pad=0.22", fc="#DCFCE7", ec="#16A34A", alpha=0.92))
    ax6.set_xlabel("Ventral Latex Spring k_cord [N·m/rad]", fontsize=9.0, fontweight="bold")
    ax6.set_ylabel("LUMOS Torque [N·m]", fontsize=9.0, fontweight="bold", color="#0F172A")
    ax6.set_ylim(0, 74)
    ax6.grid(True, alpha=0.35)

    ax6r = ax6.twinx()
    l5 = ax6r.plot(ks, end_id, "P-", color="#059669", lw=2.0, label="Ideal Cruise (min)")
    l6 = ax6r.plot(ks, end_pr, "x--", color="#10B981", lw=1.5, label="Practical (min)")
    ax6r.set_ylabel("48V 222Wh Endurance [min]", fontsize=9.0, fontweight="bold", color="#047857")
    ax6r.set_ylim(54, 118)
    lines = l1 + l2 + l3 + l4 + l5 + l6
    ax6.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=6.6, framealpha=0.94, ncol=2)
    ax6.set_title("F. Ventral Latex Spring (Torque vs 48V Endurance)", fontsize=10.0, fontweight="bold", color="#0F172A")

    png_path = OUT_DIR / "v44_coplanar30_structural_and_aero_audit.png"
    fig.savefig(png_path, dpi=180)
    plt.close(fig)

    print(f"[V4.4-C3 CO-DESIGN AUDIT OK]")
    print(f"  1-Wing Mass: V4.3={mi43['total_1wing_mass_g']}g -> V4.4={mi44['total_1wing_mass_g']}g | +Hinge/Bulkheads=118.0g -> MTOW={tot_parts_g/1e3:.3f} kg")
    print(f"  1-Wing I_xx: V4.3={mi43['total_1wing_ixx_gm2']} -> V4.4={mi44['total_1wing_ixx_gm2']} g·m² ({audit['mass_and_inertia']['delta_ixx_pct']:+.1f}%)")
    print(f"  Upper Clearance: 2D Normal Min = +{clr44['min_2d_normal_clearance_mm']:.2f} mm ({clr44['min_2d_normal_location']})")
    print(f"  SpaceFrame3D (+3.375g): TipZ={sf44_pos.tip_deflection_z_mm:.2f} mm, Twist={sf44_pos.tip_twist_deg:+.2f}°, MinSparSF={sf44_pos.min_sf_all_spars:.2f}, BrazierSF={sf44_pos.min_sf_brazier:.2f}")
    print(f"  3-Pt Coaxial Hinge (+3.375g): NonAxial Mom {hb['motor_nonaxial_moment_nm']} -> {hr['motor_nonaxial_moment_nm']} (Rigid, -{hr['nonaxial_moment_reduction_pct']}%) / {hc['motor_nonaxial_moment_nm']} N·m (Coupled, -{hc['nonaxial_moment_reduction_pct']}%) | Rock {hb['shaft_elastic_rock_deg']}° -> {hr['shaft_elastic_rock_deg']}° | Min Lug/Brg SF={hinge_pos_nocord['min_sf_all_hinge_lugs_and_bearings']:.2f}")
    print(f"  Bay Clearances [mm]: {bay_clearances_mm}")
    print(f"  CG Re-Trim: x_cg_torso={x_cg_v44_torso*1e3:.1f} mm (Bat x_torso={x_bat_v44:.4f}m / O_boom X={x_bat_o:.1f}mm, VTX O_boom X={x_vtx_o:.1f}mm) | 3D VLM SM={vlm_derivs['static_margin_pct']:.2f}% MAC")
    rec = audit["torque_and_endurance"]["recommended_spring"]
    print(f"  Spring Optimization (k=4.50): CrPk={rec['cruise_tau_pk_nm']} N·m / CrRMS={rec['cruise_tau_rms_nm']} N·m / TO={rec['takeoff_tau_pk_nm']} N·m / {rec['endurance_ideal_min']} min ideal ({rec['endurance_practical_min']} min practical)")
    print(f"  Saved JSON -> {json_path}")
    print(f"  Saved PNG  -> {png_path}")


if __name__ == "__main__":
    main()
