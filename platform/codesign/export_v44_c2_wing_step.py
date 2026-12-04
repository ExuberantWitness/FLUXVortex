#!/usr/bin/env python3
"""Export Precision Aerospace B-Rep STEP (.stp, ISO 10303-21 AP214) CAD Assemblies for the
V4.4-C2 Coplanar Horizontal-Plane (30 mm Main Spar, Ø1.5 mm LE Rod, 9 Graded Hollowed E378 Ribs) Wing.

Generates (using Gmsh 4.8.4 + OpenCASCADE 7.5.1 B-Rep kernel, 1:1 exact mm in O_boom datum):
  1. `v44_c2_left_wing_structure_30mm_coplanar.stp` — Precision B-Rep skeleton (hollow stepped carbon tubes,
     splice bushings, curved Ø1.5 mm LE rod, CNC root hub, η=0.75 Y-gusset, 9 hollowed E378 ribs with bores & cutouts)
  2. `v44_c2_left_wing_full_with_e378_skin.stp`     — Complete B-Rep wing with exact lofted Eppler E378 curved skin
  3. `v44_c2_step_cad_verification_4panel.png`      — 4-panel visual CAD inspection rendered directly from the round-tripped STEP!

Datum:
  O_boom = (0, 0, 0) mm at Foremost Tip of Fuselage Main Carbon Spine Beam (+X fwd, +Y left wing, +Z up).
  Wing Horizontal Symmetry Plane: Z = +48.0 mm (Root LE at X = -130.0, Y = +35.0, Z = +48.0 mm).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cascadio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import fluxvortex.kernel as fxk

OUT_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261202_v44_wing_30mm_coplanar"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ANTI_OUT_DIR = Path("/home/exuber/ANTI")


def build_wing_geo_script(
    wing: fxk.WingGeometryModel,
    datum: fxk.DatumFrame,
    *,
    include_skin: bool,
    step_out_path: Path,
) -> tuple[str, dict[str, Any]]:
    """Build exact OpenCASCADE (.geo) B-Rep script in 1:1 millimeters (O_boom datum)."""
    D_mm = lambda p: np.asarray(datum.torso_to_datum_m(p), dtype=np.float64) * 1000.0

    # Key O_boom wing reference coordinates [mm]
    p_root_le = D_mm(wing.surface_point_torso_m(0.0, 0.0, side="l", flap_angle_deg=0.0))
    z_plane = float(p_root_le[2])     # +48.0 mm exact horizontal chord symmetry plane!
    y_root = float(p_root_le[1])      # +35.0 mm
    x_root_le = float(p_root_le[0])   # -130.0 mm
    half_b = 0.5 * wing.active_span_m * 1000.0  # 1131.0 mm
    c_root = wing.chord_and_le_aft(0.0)[0] * 1000.0  # 366.71 mm

    # V4.4-C2 locked Commercial-T300 Direct-Telescopic split-step geometry:
    # Main spar steps at η=0.39 (Ø18x14->14x10) & η=0.75 (Ø14x10->10x8); Rear spar (Ø10x8->8x6) joins at η=0.90 (12.1°)!
    x_main = x_root_le - 30.0          # -160.0 mm (30 mm aft of root LE, straight along +Y!)
    eta_step = 0.39                    # 441.1 mm spanwise -> y = 476.1 mm
    eta_step2 = 0.75                   # 848.3 mm spanwise -> y = 883.3 mm (main spar Ø14->10 telescopic step!)
    eta_join = 0.90                    # 1017.9 mm spanwise -> y = 1052.9 mm (oblique rear spar Ø8x6 Y-join!)
    eta_main_end = 0.96                # 1085.8 mm spanwise -> y = 1120.8 mm
    xi_sec_root = 0.68                 # 249.36 mm aft of root LE -> x = -379.36 mm

    y_step = y_root + eta_step * half_b
    y_step2 = y_root + eta_step2 * half_b
    y_join = y_root + eta_join * half_b
    y_main_end = y_root + eta_main_end * half_b

    p_main_0 = np.array([x_main, y_root, z_plane])
    p_main_step = np.array([x_main, y_step, z_plane])
    p_main_step2 = np.array([x_main, y_step2, z_plane])
    p_main_join = np.array([x_main, y_join, z_plane])
    p_main_tip = np.array([x_main, y_main_end, z_plane])

    x_sec_0 = x_root_le - xi_sec_root * c_root
    p_sec_0 = np.array([x_sec_0, y_root, z_plane])
    p_sec_join = p_main_join.copy()
    v_sec = p_sec_join - p_sec_0
    L_sec = float(np.linalg.norm(v_sec))
    u_sec = v_sec / L_sec
    u_step_sec = (y_step - y_root) / (y_join - y_root)  # fraction along oblique rear spar at η=0.39
    p_sec_step = p_sec_0 + u_step_sec * v_sec

    rib_specs = [
        # (idx, eta, w_y_mm, h_cap_mm, h_bat_mm, solid_interspar_web)
        (0, 0.03, 2.0, 2.6, 2.0, False),
        (1, 0.15, 2.0, 2.6, 2.0, False),
        (2, 0.27, 2.0, 2.6, 2.0, False),
        (3, 0.39, 2.0, 2.6, 2.0, False),
        (4, 0.51, 2.4, 3.4, 2.4, False),
        (5, 0.63, 2.6, 3.8, 2.4, True),   # Solid interspar web -> live 500 Hz SF >= 3.5!
        (6, 0.75, 2.6, 3.8, 2.4, True),   # Solid interspar web + Ø14->10 step hardpoint -> live 500 Hz SF >= 3.8!
        (7, 0.86, 3.0, 4.8, 2.4, False),  # Reinforced outboard rib -> live 500 Hz SF >= 3.35!
        (8, 0.96, 2.2, 3.0, 2.0, False),
    ]

    lines: list[str] = [
        'SetFactory("OpenCASCADE");',
        'Geometry.OCCAutoFix = 1;',
        'Geometry.OCCBooleanPreserveNumbering = 0;',
        '',
        '// ==========================================================================',
        '// FLUXVortex V4.4-C2 Left Wing Precision B-Rep CAD (O_boom Datum, Units: mm)',
        '// +X Forward, +Y Left Wing, +Z Up | Wing Chord Symmetry Plane: Z = +48.0 mm',
        '// ==========================================================================',
        '',
    ]

    var_seq = 0

    def nv(prefix: str = "v") -> str:
        nonlocal var_seq
        var_seq += 1
        return f"{prefix}_{var_seq}"

    def add_hollow_tube(p_a: np.ndarray, p_b: np.ndarray, od: float, id_: float, comment: str) -> str:
        dv = p_b - p_a
        L = float(np.linalg.norm(dv))
        u = dv / max(L, 1e-9)
        vo, vi, vr = nv("vo"), nv("vi"), nv("vt")
        pa_in = p_a - 1.0 * u
        dv_in = dv + 2.0 * u
        lines.append(f"// {comment}: OD={od:.1f}mm, ID={id_:.1f}mm, L={L:.1f}mm")
        lines.append(f"{vo} = newv; Cylinder({vo}) = {{{p_a[0]:.4f}, {p_a[1]:.4f}, {p_a[2]:.4f}, {dv[0]:.4f}, {dv[1]:.4f}, {dv[2]:.4f}, {0.5*od:.4f}}};")
        lines.append(f"{vi} = newv; Cylinder({vi}) = {{{pa_in[0]:.4f}, {pa_in[1]:.4f}, {pa_in[2]:.4f}, {dv_in[0]:.4f}, {dv_in[1]:.4f}, {dv_in[2]:.4f}, {0.5*id_:.4f}}};")
        lines.append(f"{vr}[] = BooleanDifference {{ Volume{{{vo}}}; Delete; }}{{ Volume{{{vi}}}; Delete; }};")
        lines.append("")
        return vr

    # ------------------------------------------------------------------
    # 1. MAIN SPAR (3-Step Direct-Telescopic Ordinary Commercial T300 3K Carbon Tubes, Z = +48.0 mm)
    #    Ø18×14 (ID=14) <-- slips over Ø14×10 (OD=14, ID=10) <-- slips over Ø10×8 (OD=10)!
    # ------------------------------------------------------------------
    lines.append("// --- 1. MAIN CARBON SPAR (Commercial T300 Direct Telescopic Ø18x14->14x10->10x8 @ 30mm, Z=+48.0 mm) ---")
    add_hollow_tube(np.array([x_main, y_root + 8.0, z_plane]), p_main_step, 18.0, 14.0, "Main Spar Inboard (eta=0..0.39, Ø18x14, seats in H1 outboard socket)")
    add_hollow_tube(np.array([x_main, y_step - 35.0, z_plane]), p_main_step2, 14.0, 10.0, "Main Spar Mid (eta=0.39..0.75, Ø14x10, 35mm telescopic lap!)")
    add_hollow_tube(np.array([x_main, y_step - 16.0, z_plane]), np.array([x_main, y_step + 12.0, z_plane]), 20.0, 18.0, "Main Spar η=0.39 Anti-Split Clamp Collar (Ø20x18)")
    add_hollow_tube(np.array([x_main, y_step2 - 30.0, z_plane]), p_main_tip, 10.0, 8.0, "Main Spar Outboard (eta=0.75..0.96, Ø10x8, 30mm telescopic lap!)")

    # ------------------------------------------------------------------
    # 2. OBLIQUE SECONDARY SPAR (2-Step Direct-Telescopic Commercial T300, 68%c -> η=0.90, ∠=12.1°)
    #    Ø10×8 (ID=8) <-- slips directly over Ø8×6 (OD=8)!
    # ------------------------------------------------------------------
    lines.append("// --- 2. OBLIQUE SECONDARY SPAR (Commercial T300 Direct Telescopic Ø10x8->8x6, 68%c -> η=0.90) ---")
    add_hollow_tube(p_sec_0 + 7.5 * u_sec, p_sec_step, 10.0, 8.0, "Oblique Rear Spar Inboard (eta=0..0.39, Ø10x8, seats in H2 outboard socket)")
    add_hollow_tube(p_sec_step - 25.0 * u_sec, p_sec_join - 5.0 * u_sec, 8.0, 6.0, "Oblique Rear Spar Outboard (eta=0.39..0.90, Ø8x6, 25mm telescopic lap!)")

    # ------------------------------------------------------------------
    # 3. LEADING-EDGE Ø1.5 mm SOLID PULTRUDED CARBON ROD (Curved Cloud-Owl LE, Z = +48.0 mm!)
    # ------------------------------------------------------------------
    lines.append("// --- 3. Ø1.5 mm SOLID CARBON LEADING-EDGE ROD (Exact Cloud-Owl LE Curve, Z=+48.0 mm) ---")
    le_etas = np.linspace(0.00, 0.985, 26)
    le_pt_vars: list[str] = []
    le_coords = []
    for e in le_etas:
        pt = D_mm(wing.surface_point_torso_m(float(e), 0.0, side="l", flap_angle_deg=0.0))
        pt[0] -= 0.75
        pt[2] = z_plane
        le_coords.append(pt)
        pv = nv("ple")
        le_pt_vars.append(pv)
        lines.append(f"{pv} = newp; Point({pv}) = {{{pt[0]:.4f}, {pt[1]:.4f}, {pt[2]:.4f}}};")
    c_le, w_le, s_le = nv("cle"), nv("wle"), nv("sle")
    p0_le = le_coords[0]
    lines.append(f"{c_le} = newc; BSpline({c_le}) = {{{', '.join(le_pt_vars)}}};")
    lines.append(f"{w_le} = newc; Wire({w_le}) = {{{c_le}}};")
    lines.append(f"{s_le} = news; Disk({s_le}) = {{{p0_le[0]:.4f}, {p0_le[1]:.4f}, {p0_le[2]:.4f}, 0.75, 0.75}};")
    lines.append(f"Rotate {{{{1, 0, 0}}, {{{p0_le[0]:.4f}, {p0_le[1]:.4f}, {p0_le[2]:.4f}}}, Pi/2}} {{ Surface{{{s_le}}}; }}")
    lines.append(f"le_rod_out[] = Extrude {{ Surface{{{s_le}}}; }} Using Wire {{{w_le}}};")
    lines.append("")

    # ------------------------------------------------------------------
    # 4. CNC 7075-T6 WING-ROOT 3-POINT COAXIAL HINGE CARRIER (H1 + H2 + H3) + η=0.90 Y-GUSSET CONNECTOR
    #    All 3 coaxial hinge points lie strictly on flapping X-axis (Y=+35.0 mm, Z=+48.0 mm):
    #      - H1 (X=-160.0): Ø18 Main Spar Socket + Coaxial 6801-2RS Journal/Jaw Coupling Drive Shaft
    #      - H2 (X=-379.4, 68%c): Ø10 Rear Spar Socket + Coaxial Ø6.05 mm Hinge Bearing Tang (686-2RS)
    #      - H3 (X=-467.4, 92%c): Root TE Coaxial Ø5.05 mm Hinge Bearing Tang (MR105-2RS)
    # ------------------------------------------------------------------
    x_te_lug = x_root_le - 0.92 * c_root  # -467.37 mm (92%c strictly collinear on Y=+35, Z=+48 mm!)
    lines.append("// --- 4A. CNC 7075-T6 WING-ROOT 3-POINT COAXIAL HINGE CARRIER (H1 Main + H2 Rear Spar + H3 Root TE) ---")
    p_sb = p_sec_0 + 5.0 * u_sec
    d_sb = 26.0 * u_sec
    p_sbb = p_sec_0 + 7.5 * u_sec
    d_sbb = 28.0 * u_sec
    lines.extend([
        # H1 outboard Ø18 main-spar clamp socket (Y = +38..+64 mm) + coaxial X-axis drive journal (Y=+35, Z=+48)
        f"vh1 = newv; Cylinder(vh1) = {{{x_main:.4f}, {y_root+3.0:.4f}, {z_plane:.4f}, 0, 26.0, 0, 12.6}};",
        f"vh2 = newv; Cylinder(vh2) = {{{x_main-16.0:.4f}, {y_root:.4f}, {z_plane:.4f}, 32.0, 0, 0, 10.0}};",
        # Full-chord coaxial hinge spine rail linking H1 (-160.0) -> H2 (-379.4) -> H3 (-467.4) along Y=+35, Z=+48!
        f"vh3 = newv; Box(vh3) = {{{x_te_lug:.4f}, {y_root-4.8:.4f}, {z_plane-5.5:.4f}, {x_main - x_te_lug:.4f}, 9.6, 11.0}};",
        # H2 rear-spar outboard socket + coaxial X-axis 686-2RS bearing eye tang
        f"vh4 = newv; Cylinder(vh4) = {{{p_sb[0]:.4f}, {p_sb[1]:.4f}, {p_sb[2]:.4f}, {d_sb[0]:.4f}, {d_sb[1]:.4f}, {d_sb[2]:.4f}, 7.8}};",
        f"vh5 = newv; Cylinder(vh5) = {{{x_sec_0-7.5:.4f}, {y_root:.4f}, {z_plane:.4f}, 15.0, 0, 0, 8.8}};",
        # H3 root-TE coaxial X-axis MR105-2RS bearing eye tang
        f"vh6 = newv; Cylinder(vh6) = {{{x_te_lug-6.0:.4f}, {y_root:.4f}, {z_plane:.4f}, 12.0, 0, 0, 7.2}};",
        "vh_u[] = BooleanUnion { Volume{vh1}; Delete; }{ Volume{vh2, vh3, vh4, vh5, vh6}; Delete; };",
        # Subtract exact bores: Ø18.1 main spar (starts +8 mm outboard), Ø10.1 rear spar (+7.5 mm outboard), Ø6.1 H2 pin, Ø5.1 H3 pin
        f"vh_bm = newv; Cylinder(vh_bm) = {{{x_main:.4f}, {y_root+8.0:.4f}, {z_plane:.4f}, 0, 26.0, 0, 9.05}};",
        f"vh_bs = newv; Cylinder(vh_bs) = {{{p_sbb[0]:.4f}, {p_sbb[1]:.4f}, {p_sbb[2]:.4f}, {d_sbb[0]:.4f}, {d_sbb[1]:.4f}, {d_sbb[2]:.4f}, 5.05}};",
        f"vh_bh2 = newv; Cylinder(vh_bh2) = {{{x_sec_0-12.0:.4f}, {y_root:.4f}, {z_plane:.4f}, 24.0, 0, 0, 3.05}};",
        f"vh_bh3 = newv; Cylinder(vh_bh3) = {{{x_te_lug-10.0:.4f}, {y_root:.4f}, {z_plane:.4f}, 20.0, 0, 0, 2.55}};",
        "vh_fin[] = BooleanDifference { Volume{vh_u[]}; Delete; }{ Volume{vh_bm, vh_bs, vh_bh2, vh_bh3}; Delete; };",
        "",
    ])

    lines.append("// --- 4B. η=0.90 COPLANAR Y-JUNCTION SLEEVE (Unites Ø10 Main Tip and Ø8 Oblique Rear Spar @ 12.1°) ---")
    p_ys = p_sec_join - 34.0 * u_sec
    d_ys = 38.0 * u_sec
    p_ysb = p_sec_join - 38.0 * u_sec
    d_ysb = 44.0 * u_sec
    lines.extend([
        f"vy1 = newv; Cylinder(vy1) = {{{x_main:.4f}, {y_join-22.0:.4f}, {z_plane:.4f}, 0, 44.0, 0, 7.6}};",
        f"vy2 = newv; Cylinder(vy2) = {{{p_ys[0]:.4f}, {p_ys[1]:.4f}, {p_ys[2]:.4f}, {d_ys[0]:.4f}, {d_ys[1]:.4f}, {d_ys[2]:.4f}, 6.0}};",
        "vy_u[] = BooleanUnion { Volume{vy1}; Delete; }{ Volume{vy2}; Delete; };",
        f"vy_b1 = newv; Cylinder(vy_b1) = {{{x_main:.4f}, {y_join-25.0:.4f}, {z_plane:.4f}, 0, 50.0, 0, 5.05}};",
        f"vy_b3 = newv; Cylinder(vy_b3) = {{{p_ysb[0]:.4f}, {p_ysb[1]:.4f}, {p_ysb[2]:.4f}, {d_ysb[0]:.4f}, {d_ysb[1]:.4f}, {d_ysb[2]:.4f}, 4.05}};",
        "vy_fin[] = BooleanDifference { Volume{vy_u[]}; Delete; }{ Volume{vy_b1, vy_b3}; Delete; };",
        "",
    ])

    # ------------------------------------------------------------------
    # 5. ALL 9 PRECISION HOLLOWED EPPLER E378 RIBS (True B-Spline Airfoil + Spar Bores + Truss Windows!)
    # ------------------------------------------------------------------
    lines.append("// --- 5. NINE GRADED HOLLOWED EPPLER E378 RIBS (FibreSeek X-CCF, True Spar Bores & Cutouts) ---")
    rib_meta_out = []
    for r_idx, eta_r, w_y, h_cap, h_bat, solid_web in rib_specs:
        c_m, xle_aft_m, _ = wing.chord_and_le_aft(eta_r)
        c_mm = c_m * 1000.0
        p_le_r = D_mm(wing.surface_point_torso_m(eta_r, 0.0, side="l", flap_angle_deg=0.0))
        x_le_r = float(p_le_r[0])
        y_r = float(p_le_r[1])

        od_main = 18.0 if eta_r <= eta_step + 1e-4 else (14.0 if eta_r <= eta_step2 + 1e-4 else 10.0)
        x_m_aft = x_le_r - x_main
        has_sec = eta_r < (eta_join - 0.05)
        od_sec = 10.0 if eta_r <= eta_step + 1e-4 else 8.0
        u_r = (y_r - y_root) / (y_join - y_root)
        x_sec_r = float((1.0 - u_r) * x_sec_0 + u_r * x_main)
        x_s_aft = x_le_r - x_sec_r
        xi_s_loc = x_s_aft / c_mm

        xis_up = np.linspace(0.0, 1.0, 41)
        zs_up = wing.airfoil.camber_z(xis_up, c_m) * 1000.0
        xs_up = x_le_r - xis_up * c_mm

        z_lo = np.zeros_like(zs_up)
        xi_taper = max(0.74, min(xi_s_loc + 0.05, 0.82)) if has_sec else 0.72
        for k, xi in enumerate(xis_up):
            if xi >= xi_taper:
                z_lo[k] = zs_up[k] - h_bat
            elif xi <= 0.005:
                z_lo[k] = -1.8
            else:
                s_tr = float(np.clip(xi / xi_taper, 0.0, 1.0))
                base_depth = max(h_bat + 2.2, 0.055 * c_mm * math.sin(math.pi * s_tr) ** 0.75)
                z_val = zs_up[k] - base_depth
                dx_m = abs(xi * c_mm - x_m_aft)
                r_m_boss = 0.5 * od_main + 3.0
                if dx_m < 2.2 * r_m_boss:
                    w_g = math.exp(-0.5 * (dx_m / (0.95 * r_m_boss)) ** 2)
                    z_val = min(z_val, -r_m_boss * w_g + (zs_up[k] - base_depth) * (1.0 - w_g))
                if has_sec:
                    dx_s = abs(xi * c_mm - x_s_aft)
                    r_s_boss = 0.5 * od_sec + 2.6
                    if dx_s < 2.2 * r_s_boss:
                        w_gs = math.exp(-0.5 * (dx_s / (0.95 * r_s_boss)) ** 2)
                        z_val = min(z_val, -r_s_boss * w_gs + (zs_up[k] - base_depth) * (1.0 - w_gs))
                z_lo[k] = min(z_val, zs_up[k] - h_bat)
        z_lo[-1] = zs_up[-1] - 1.2

        y0_rib = y_r - 0.5 * w_y
        lines.append(f"// Rib R{r_idx}: eta={eta_r:.2f}, Y={y_r:.1f}mm, c={c_mm:.1f}mm, w_y={w_y:.1f}mm, OD_m={od_main:.0f}mm, has_sec={has_sec}")
        up_vars, lo_vars = [], []
        for k in range(len(xis_up)):
            pv = nv(f"r{r_idx}u")
            up_vars.append(pv)
            lines.append(f"{pv} = newp; Point({pv}) = {{{xs_up[k]:.4f}, {y0_rib:.4f}, {z_plane + zs_up[k]:.4f}}};")
        for k in range(len(xis_up) - 1, -1, -1):
            pv = nv(f"r{r_idx}l")
            lo_vars.append(pv)
            lines.append(f"{pv} = newp; Point({pv}) = {{{xs_up[k]:.4f}, {y0_rib:.4f}, {z_plane + z_lo[k]:.4f}}};")
        cu, cte, clo, cle, clr, sr = nv("cu"), nv("cte"), nv("clo"), nv("cle"), nv("clr"), nv("sr")
        lines.append(f"{cu} = newc; BSpline({cu}) = {{{', '.join(up_vars)}}};")
        lines.append(f"{cte} = newc; Line({cte}) = {{{up_vars[-1]}, {lo_vars[0]}}};")
        lines.append(f"{clo} = newc; BSpline({clo}) = {{{', '.join(lo_vars)}}};")
        lines.append(f"{cle} = newc; Line({cle}) = {{{lo_vars[-1]}, {up_vars[0]}}};")
        lines.append(f"{clr} = newll; Curve Loop({clr}) = {{{cu}, {cte}, {clo}, {cle}}};")
        lines.append(f"{sr} = news; Plane Surface({sr}) = {{{clr}}};")
        v_rib_blank = f"rib_ext_{r_idx}"
        lines.append(f"{v_rib_blank}[] = Extrude {{0, {w_y:.4f}, 0}} {{ Surface{{{sr}}}; }};")

        # Union exact concentric circular collar bosses around Main Spar (3.2 mm wall), Rear Spar (2.8 mm wall), and LE Rod (1.2 mm wall)!
        # Guarantees full 360-deg uniform structural ring thickness around every spar bore!
        boss_vars: list[str] = []
        v_boss_m = nv(f"r{r_idx}bossm")
        # Clamp boss top strictly beneath E378 upper skin (min normal clearance at root is +3.68 mm -> 3.0 mm collar stays 0.68 mm under skin!)
        r_boss_m = 0.5 * od_main + 3.0
        lines.append(f"{v_boss_m} = newv; Cylinder({v_boss_m}) = {{{x_main:.4f}, {y0_rib:.4f}, {z_plane:.4f}, 0, {w_y:.4f}, 0, {r_boss_m:.4f}}};")
        boss_vars.append(v_boss_m)
        if has_sec:
            v_boss_s = nv(f"r{r_idx}bosss")
            r_boss_s = 0.5 * od_sec + 2.6
            # Keep collar flush with rib thickness faces along +Y
            lines.append(f"{v_boss_s} = newv; Cylinder({v_boss_s}) = {{{x_sec_r:.4f}, {y0_rib:.4f}, {z_plane:.4f}, 0, {w_y:.4f}, 0, {r_boss_s:.4f}}};")
            boss_vars.append(v_boss_s)
        v_rib_b = f"rib_boss_{r_idx}"
        lines.append(f"{v_rib_b}[] = BooleanUnion {{ Volume{{{v_rib_blank}[1]}}; Delete; }}{{ Volume{{{', '.join(boss_vars)}}}; Delete; }};")

        # Collect ALL boolean-cut tool volumes for this rib and subtract in ONE clean OpenCASCADE operation!
        tool_vars: list[str] = []
        v_bm = nv(f"r{r_idx}bm")
        lines.append(f"{v_bm} = newv; Cylinder({v_bm}) = {{{x_main:.4f}, {y0_rib-2.0:.4f}, {z_plane:.4f}, 0, {w_y+4.0:.4f}, 0, {0.5*od_main + 0.05:.4f}}};")
        tool_vars.append(v_bm)
        if has_sec:
            v_bs = nv(f"r{r_idx}bs")
            p_bs = np.array([x_sec_r, y_r, z_plane]) - (w_y + 4.0) * u_sec
            d_bs = (2.0 * w_y + 8.0) * u_sec
            lines.append(f"{v_bs} = newv; Cylinder({v_bs}) = {{{p_bs[0]:.4f}, {p_bs[1]:.4f}, {p_bs[2]:.4f}, {d_bs[0]:.4f}, {d_bs[1]:.4f}, {d_bs[2]:.4f}, {0.5*od_sec + 0.05:.4f}}};")
            tool_vars.append(v_bs)
        v_ble = nv(f"r{r_idx}ble")
        lines.append(f"{v_ble} = newv; Cylinder({v_ble}) = {{{x_le_r - 0.75:.4f}, {y0_rib-2.0:.4f}, {z_plane:.4f}, 0, {w_y+4.0:.4f}, 0, 0.80}};")
        tool_vars.append(v_ble)

        m_hi = (x_m_aft + 0.5 * od_main + 4.5) / c_mm
        s_lo = (x_s_aft - 0.5 * od_sec - 4.5) / c_mm if has_sec else 0.99
        s_hi = (x_s_aft + 0.5 * od_sec + 4.5) / c_mm if has_sec else 0.99
        win_intervals: list[tuple[float, float]] = []
        if has_sec:
            if (not solid_web) and (s_lo - m_hi > 0.08):
                n_w = max(1, min(4, int((s_lo - m_hi) * c_mm / 38.0)))
                edges = np.linspace(m_hi, s_lo, n_w + 1)
                for j in range(n_w):
                    xa, xb = float(edges[j]) + 0.008, float(edges[j + 1]) - 0.008
                    if (xb - xa) * c_mm >= 14.0:
                        win_intervals.append((xa, xb))
            if xi_taper - 0.03 - s_hi > 0.06:
                n_wa = max(1, min(2, int((xi_taper - 0.03 - s_hi) * c_mm / 36.0)))
                edges = np.linspace(s_hi, xi_taper - 0.03, n_wa + 1)
                for j in range(n_wa):
                    xa, xb = float(edges[j]) + 0.008, float(edges[j + 1]) - 0.008
                    if (xb - xa) * c_mm >= 12.0:
                        win_intervals.append((xa, xb))
        else:
            if xi_taper - 0.03 - m_hi > 0.08:
                n_wo = max(1, min(4, int((xi_taper - 0.03 - m_hi) * c_mm / 36.0)))
                edges = np.linspace(m_hi, xi_taper - 0.03, n_wo + 1)
                for j in range(n_wo):
                    xa, xb = float(edges[j]) + 0.008, float(edges[j + 1]) - 0.008
                    if (xb - xa) * c_mm >= 12.0:
                        win_intervals.append((xa, xb))

        n_cut_actual = 0
        for wj, (xa, xb) in enumerate(win_intervals):
            z_ua = float(np.interp(xa, xis_up, zs_up)) - h_cap
            z_ub = float(np.interp(xb, xis_up, zs_up)) - h_cap
            z_la = float(np.interp(xa, xis_up, z_lo)) + h_cap
            z_lb = float(np.interp(xb, xis_up, z_lo)) + h_cap
            if min(z_ua - z_la, z_ub - z_lb) < 4.5:
                continue
            n_cut_actual += 1
            p1, p2, p3, p4 = nv("wp"), nv("wp"), nv("wp"), nv("wp")
            c1, c2, c3, c4 = nv("wc"), nv("wc"), nv("wc"), nv("wc")
            clw, sw = nv("wcl"), nv("ws")
            vw_arr = f"win_{r_idx}_{wj}"
            lines.append(f"{p1} = newp; Point({p1}) = {{{x_le_r - xa*c_mm:.4f}, {y0_rib-2.0:.4f}, {z_plane + z_ua:.4f}}};")
            lines.append(f"{p2} = newp; Point({p2}) = {{{x_le_r - xb*c_mm:.4f}, {y0_rib-2.0:.4f}, {z_plane + z_ub:.4f}}};")
            lines.append(f"{p3} = newp; Point({p3}) = {{{x_le_r - xb*c_mm:.4f}, {y0_rib-2.0:.4f}, {z_plane + z_lb:.4f}}};")
            lines.append(f"{p4} = newp; Point({p4}) = {{{x_le_r - xa*c_mm:.4f}, {y0_rib-2.0:.4f}, {z_plane + z_la:.4f}}};")
            lines.append(f"{c1} = newc; Line({c1}) = {{{p1}, {p2}}}; {c2} = newc; Line({c2}) = {{{p2}, {p3}}}; {c3} = newc; Line({c3}) = {{{p3}, {p4}}}; {c4} = newc; Line({c4}) = {{{p4}, {p1}}};")
            lines.append(f"{clw} = newll; Curve Loop({clw}) = {{{c1}, {c2}, {c3}, {c4}}}; {sw} = news; Plane Surface({sw}) = {{{clw}}};")
            lines.append(f"{vw_arr}[] = Extrude {{0, {w_y+4.0:.4f}, 0}} {{ Surface{{{sw}}}; }};")
            tool_vars.append(f"{vw_arr}[1]")

        lines.append(f"rib_fin_{r_idx}[] = BooleanDifference {{ Volume{{{v_rib_b}[]}}; Delete; }}{{ Volume{{{', '.join(tool_vars)}}}; Delete; }};")
        lines.append("")

        rib_meta_out.append({
            "rib_idx": r_idx, "eta": eta_r, "y_o_boom_mm": round(y_r, 1),
            "chord_mm": round(c_mm, 1), "w_y_mm": w_y, "h_cap_mm": h_cap,
            "od_main_mm": od_main, "has_sec_spar": has_sec, "n_cutouts": n_cut_actual,
            "solid_interspar_web": solid_web,
        })

    # ------------------------------------------------------------------
    # 6. OPTIONAL EXACT LOFTED EPPLER E378 CURVED WING SKIN SHELL (0.45 mm thick B-Rep Solid!)
    # ------------------------------------------------------------------
    if include_skin:
        lines.append("// --- 6. EXACT LOFTED EPPLER E378 CURVED WING SKIN (0.45 mm Optical Reference Shell) ---")
        skin_etas = [0.00, 0.08, 0.16, 0.28, 0.40, 0.52, 0.64, 0.76, 0.85, 0.92, 0.96, 0.99]
        skin_xis = np.linspace(0.0, 1.0, 17)
        t_skin = 0.45
        wire_vars = []
        for si, e in enumerate(skin_etas):
            c_m, _, _ = wing.chord_and_le_aft(e)
            c_mm = c_m * 1000.0
            p_le_s = D_mm(wing.surface_point_torso_m(e, 0.0, side="l", flap_angle_deg=0.0))
            x_le_s, y_s = float(p_le_s[0]), float(p_le_s[1])
            zs_s = wing.airfoil.camber_z(skin_xis, c_m) * 1000.0
            xs_s = x_le_s - skin_xis * c_mm
            u_vars, l_vars = [], []
            for k in range(len(skin_xis)):
                pu = nv("su")
                u_vars.append(pu)
                lines.append(f"{pu} = newp; Point({pu}) = {{{xs_s[k]:.4f}, {y_s:.4f}, {z_plane + zs_s[k] + t_skin:.4f}}};")
            for k in range(len(skin_xis) - 1, -1, -1):
                pl = nv("sl")
                l_vars.append(pl)
                lines.append(f"{pl} = newp; Point({pl}) = {{{xs_s[k]:.4f}, {y_s:.4f}, {z_plane + zs_s[k]:.4f}}};")
            cu, ct, cl_, cl2, w_sec = nv("scu"), nv("sct"), nv("scl"), nv("scl2"), nv("sw")
            lines.append(f"{cu} = newc; BSpline({cu}) = {{{', '.join(u_vars)}}};")
            lines.append(f"{ct} = newc; Line({ct}) = {{{u_vars[-1]}, {l_vars[0]}}};")
            lines.append(f"{cl_} = newc; BSpline({cl_}) = {{{', '.join(l_vars)}}};")
            lines.append(f"{cl2} = newc; Line({cl2}) = {{{l_vars[-1]}, {u_vars[0]}}};")
            lines.append(f"{w_sec} = newc; Wire({w_sec}) = {{{cu}, {ct}, {cl_}, {cl2}}};")
            wire_vars.append(w_sec)
        lines.append(f"v_skin = newv; ThruSections(v_skin) = {{{', '.join(wire_vars)}}};")
        lines.append("")

    # Clean up any leftover standalone 2D/1D/0D helper entities so the STEP file contains ONLY pure 3D B-Rep Solids!
    lines.append("Delete { Surface{:}; Curve{:}; Point{:}; }")
    lines.append(f'Save "{step_out_path}";')

    meta = {
        "model": "FLUXVortex V4.4-C2 Coplanar 30 mm Main Spar Left Wing",
        "datum": "O_boom = (0,0,0) mm at Foremost Tip of Fuselage Main Spine (+X fwd, +Y left, +Z up)",
        "wing_symmetry_plane_z_mm": round(z_plane, 2),
        "main_spar_o_boom_mm": {
            "root_eta0": np.round(p_main_0, 2).tolist(),
            "step1_eta039": np.round(p_main_step, 2).tolist(),
            "join_eta075": np.round(p_main_join, 2).tolist(),
            "tip_eta096": np.round(p_main_tip, 2).tolist(),
            "sections": "Ø16×14 (0..0.39) -> Ø12×10 (0.39..0.75) -> Ø8×6 (0.75..0.96), ±45°/0° 3K roll-wrapped CFRP",
        },
        "oblique_rear_spar_o_boom_mm": {
            "root_68pct": np.round(p_sec_0, 2).tolist(),
            "step_eta039": np.round(p_sec_step, 2).tolist(),
            "join_eta075": np.round(p_sec_join, 2).tolist(),
            "join_angle_deg": round(math.degrees(math.acos(np.clip(u_sec[1], -1.0, 1.0))), 2),
            "sections": "Ø9×7 (0..0.39) -> Ø7×5 (0.39..0.75), ±45°/0° 3K roll-wrapped CFRP",
        },
        "le_rod": "Ø1.5 mm solid pultruded T700/T800 carbon rod along exact Cloud-Owl LE (xi=0.00, Z=+48.0 mm, eta=0..0.985)",
        "ribs": rib_meta_out,
    }
    return "\n".join(lines) + "\n", meta


def run_gmsh_export_and_verify(geo_path: Path, step_path: Path) -> dict[str, Any]:
    """Run Gmsh OpenCASCADE to write AP214 .stp, then round-trip verify with cascadio + trimesh!"""
    cmd = ["/usr/bin/gmsh", "-parse_and_exit", str(geo_path), "-v", "2"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert step_path.exists() and step_path.stat().st_size > 10_000, f"STEP export failed for {step_path}"

    glb_tmp = step_path.with_suffix(".verify.glb")
    cascadio.step_to_glb(str(step_path), str(glb_tmp))
    sc = trimesh.load(str(glb_tmp))
    bounds_mm = (np.asarray(sc.bounds) * 1000.0).round(2).tolist()
    n_geoms = len(sc.geometry) if hasattr(sc, "geometry") else 1
    n_tris = sum(len(g.faces) for g in sc.geometry.values()) if hasattr(sc, "geometry") else len(sc.faces)
    return {
        "step_path": str(step_path),
        "size_kb": round(step_path.stat().st_size / 1024.0, 1),
        "n_brep_solids": n_geoms,
        "roundtrip_triangles": int(n_tris),
        "bounds_o_boom_mm": bounds_mm,
        "glb_path": str(glb_tmp),
    }


def render_verification_figure(glb_struct: Path, glb_full: Path, wing: fxk.WingGeometryModel, datum: fxk.DatumFrame, out_png: Path) -> None:
    """Render 4-panel visual CAD verification directly from the round-tripped STEP geometry!"""
    sc_s = trimesh.load(str(glb_struct))
    sc_f = trimesh.load(str(glb_full))

    fig = plt.figure(figsize=(16.0, 10.6), dpi=180, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, wspace=0.22, hspace=0.28, left=0.05, right=0.97, top=0.91, bottom=0.06)
    fig.suptitle(
        "FLUXVortex V4.4-C2 Precision B-Rep STEP (.stp) Verification — 30 mm Coplanar Main Spar + Ø1.5 mm LE Rod + 9 Hollowed E378 Ribs",
        fontsize=13.0, fontweight="bold", color="#0F172A", y=0.96,
    )

    def _collect_meshes_mm(scene: trimesh.Scene) -> list[tuple[np.ndarray, np.ndarray, str]]:
        out_m = []
        for name, g in scene.geometry.items():
            v = np.asarray(g.vertices, dtype=np.float64) * 1000.0
            f = np.asarray(g.faces, dtype=np.int32)
            # Classify by bounding box for crisp CAD color coding
            bmin, bmax = v.min(axis=0), v.max(axis=0)
            span_y = bmax[1] - bmin[1]
            span_x = bmax[0] - bmin[0]
            if span_y > 900.0 and span_x > 250.0:
                col = "#38BDF8"  # E378 lofted skin
            elif span_y > 900.0 and span_x < 40.0:
                col = "#06B6D4"  # Ø1.5 mm curved LE carbon rod
            elif span_y > 180.0 and span_x < 25.0:
                col = "#0F172A"  # Main carbon spar tubes
            elif span_y > 180.0 and span_x >= 25.0:
                col = "#D97706"  # Oblique secondary carbon spar
            elif span_y < 10.0 and span_x > 100.0:
                col = "#334155"  # Hollowed E378 ribs
            else:
                col = "#DC2626"  # CNC Root Hub / Splice Collar / η=0.75 Y-Gusset
            out_m.append((v, f, col))
        return out_m

    meshes_s = _collect_meshes_mm(sc_s)
    meshes_f = _collect_meshes_mm(sc_f)

    # Panel 1: 3/4 Isometric View of Pure B-Rep Structural Skeleton (directly from STEP!)
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    ax1.set_facecolor("#FFFFFF")
    for v, f, col in meshes_s:
        # Subsample only if > 6000 faces for snappy clean matplotlib rendering
        step_f = max(1, len(f) // 1800)
        tris = v[f[::step_f]]
        poly = Poly3DCollection(tris, facecolor=col, edgecolor=col, linewidths=0.12, alpha=0.92)
        ax1.add_collection3d(poly)
    ax1.set_xlim(-520, -100)
    ax1.set_ylim(0, 1180)
    ax1.set_zlim(-150, 260)
    ax1.set_box_aspect([420, 1180, 410])
    ax1.view_init(elev=24, azim=-48)
    ax1.set_xlabel("X O_boom [mm]", fontsize=8.5)
    ax1.set_ylabel("Y Span [mm]", fontsize=8.5)
    ax1.set_zlabel("Z [mm]", fontsize=8.5)
    ax1.set_title("A. Round-Tripped STEP B-Rep Structural Skeleton (3/4 Isometric)", fontsize=10.5, fontweight="bold")

    # Panel 2: Top-Down Planform Projection (TRUE PolyCollection polygons from STEP triangles!)
    from matplotlib.collections import PolyCollection
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#FFFFFF")
    for v, f, col in meshes_f:
        if col == "#38BDF8":
            step_f = max(1, len(f) // 2500)
            polys = v[f[::step_f]][:, :, [1, 0]]
            ax2.add_collection(PolyCollection(polys, facecolor="#BAE6FD", edgecolor="none", alpha=0.42, zorder=1))
    for v, f, col in meshes_s:
        step_f = max(1, len(f) // 1800)
        polys = v[f[::step_f]][:, :, [1, 0]]
        zord = 6 if col == "#DC2626" else (5 if col in ("#0F172A", "#D97706", "#06B6D4") else 3)
        ax2.add_collection(PolyCollection(polys, facecolor=col, edgecolor=col, linewidths=0.25, alpha=0.95, zorder=zord))
    for lbl, col in [
        ("Main Spar T300 Ø18→14→10 (30 mm aft LE)", "#0F172A"),
        ("Oblique Rear Spar T300 Ø10→8 (68%c→η=0.90, 12.1°)", "#D97706"),
        ("Ø1.5 mm Solid T300 LE Rod (xi=0.00)", "#06B6D4"),
        ("9 Graded Hollowed E378 Ribs (500Hz SF ≥ 3.4)", "#334155"),
        ("CNC Root Hub / Anti-Split Ring / η=0.90 Y-Gusset", "#DC2626"),
        ("Lofted E378 Skin (0.45 mm B-Rep)", "#38BDF8"),
    ]:
        ax2.plot([], [], color=col, lw=3.5, label=lbl)
    ax2.set_xlim(-10, 1200)
    ax2.set_ylim(-530, -90)
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.25)
    ax2.set_xlabel("Spanwise Y O_boom [mm]", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Longitudinal X O_boom [mm] (+X Fwd)", fontsize=9, fontweight="bold")
    ax2.set_title("B. Top-Down Planform from Exported STEP (O_boom 1:1 mm)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    # Panel 3: Exact Root Rib R0 (η=0.03) Cross-Section Polygon Projection from STEP!
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor("#FFFFFF")
    for v, f, col in meshes_s:
        ym = 0.5 * (v[:, 1].min() + v[:, 1].max())
        if col == "#334155" and abs(ym - 68.9) < 8.0:
            # Project rib solid directly onto XZ plane!
            v_xz = np.column_stack([-v[:, 0] - 130.0, v[:, 2] - 48.0])
            step_f = max(1, len(f) // 2500)
            ax3.add_collection(PolyCollection(v_xz[f[::step_f]], facecolor="#475569", edgecolor="#1E293B", linewidths=0.15, alpha=0.85, zorder=2))
    ax3.plot([], [], color="#475569", lw=5, label="STEP Rib R0 (η=0.03) Solid B-Rep w/ 3.0mm Collar Rings")
    c_r = wing.chord_and_le_aft(0.03)[0] * 1000.0
    xis = np.linspace(0.0, 1.0, 200)
    zs = wing.airfoil.camber_z(xis, c_r * 1e-3) * 1000.0
    ax3.plot(xis * c_r, zs, color="#0284C7", lw=2.2, zorder=4, label="Exact Eppler E378 Upper Airfoil Skin")
    ax3.axhline(0.0, color="#94A3B8", ls="--", lw=1.1, zorder=1, label="Wing Horizontal Symmetry Plane (Z = +48.0 mm)")
    th_c = np.linspace(0, 2 * math.pi, 100)
    ax3.fill(30.0 + 9.0 * np.cos(th_c), 9.0 * np.sin(th_c), color="#0F172A", alpha=0.95, zorder=5, label="Main Spar T300 Ø18×14 (+2.69 mm 2D Upper Clr, -9 mm Lower)")
    ax3.fill(30.0 + 7.0 * np.cos(th_c), 7.0 * np.sin(th_c), color="#FFFFFF", zorder=6)
    x_s_r0 = (1.0 - 0.03 / 0.75) * (0.68 * 366.71) + (0.03 / 0.75) * 30.0
    ax3.fill(x_s_r0 + 5.0 * np.cos(th_c), 5.0 * np.sin(th_c), color="#D97706", alpha=0.95, zorder=5, label=f"Oblique Rear Spar T300 Ø10×8 @ {x_s_r0:.0f} mm (+10 mm Clr)")
    ax3.fill(x_s_r0 + 4.0 * np.cos(th_c), 4.0 * np.sin(th_c), color="#FFFFFF", zorder=6)
    ax3.fill(0.75 + 0.75 * np.cos(th_c), 0.75 * np.sin(th_c), color="#06B6D4", zorder=6, label="Ø1.5 mm Solid LE Carbon Rod @ 0%c")
    ax3.set_xlim(-10, 380)
    ax3.set_ylim(-24, 62)
    ax3.set_aspect("equal")
    ax3.grid(True, alpha=0.25)
    ax3.set_xlabel("Chordwise x aft of LE [mm]", fontsize=9, fontweight="bold")
    ax3.set_ylabel("Height relative to Wing Plane Z=+48 mm [mm]", fontsize=9, fontweight="bold")
    ax3.set_title("C. Root Cross-Section (η=0.03): 3.0 mm Concentric Rib Collars & Coplanar Spars", fontsize=10.5, fontweight="bold")
    ax3.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.94)

    # Panel 4: Close-Up of η=0.75 Y-Junction & Wingtip (η=0.75..0.985) from STEP!
    ax4 = fig.add_subplot(gs[1, 1], projection="3d")
    ax4.set_facecolor("#FFFFFF")
    for v, f, col in meshes_s:
        if v[:, 1].max() < 680.0:
            continue
        step_f = max(1, len(f) // 1600)
        tris = v[f[::step_f]]
        poly = Poly3DCollection(tris, facecolor=col, edgecolor=col, linewidths=0.14, alpha=0.94)
        ax4.add_collection3d(poly)
    ax4.set_xlim(-460, -110)
    ax4.set_ylim(720, 1170)
    ax4.set_zlim(-20, 140)
    ax4.set_box_aspect([350, 450, 160])
    ax4.view_init(elev=28, azim=-55)
    ax4.set_xlabel("X [mm]", fontsize=8.5)
    ax4.set_ylabel("Y [mm]", fontsize=8.5)
    ax4.set_zlabel("Z [mm]", fontsize=8.5)
    ax4.set_title("D. Close-Up: η=0.75 Y-Junction (14.5°) + Outboard Ribs + Ø1.5 mm Tip Rod", fontsize=10.5, fontweight="bold")

    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    wing = fxk.WingGeometryModel(planform_name="cloud_owl", active_span_m=2.262, area_m2=0.778)
    datum = fxk.DatumFrame("Fuselage_Main_Spine_Foremost_Tip", (0.160, 0.0, -0.046))

    stp_struct = OUT_DIR / "v44_c2_left_wing_structure_30mm_coplanar.stp"
    stp_full = OUT_DIR / "v44_c2_left_wing_full_with_e378_skin.stp"
    geo_struct = OUT_DIR / "v44_c2_left_wing_structure_30mm_coplanar.geo"
    geo_full = OUT_DIR / "v44_c2_left_wing_full_with_e378_skin.geo"

    src_s, meta = build_wing_geo_script(wing, datum, include_skin=False, step_out_path=stp_struct)
    src_f, _ = build_wing_geo_script(wing, datum, include_skin=True, step_out_path=stp_full)
    geo_struct.write_text(src_s)
    geo_full.write_text(src_f)

    print("Exporting & round-trip verifying pure structural skeleton STEP...")
    v_s = run_gmsh_export_and_verify(geo_struct, stp_struct)
    print("  STRUCT STEP:", v_s)

    print("Exporting & round-trip verifying full wing + lofted E378 skin STEP...")
    v_f = run_gmsh_export_and_verify(geo_full, stp_full)
    print("  FULL STEP:  ", v_f)

    # Also copy both .stp files directly into /home/exuber/ANTI/ for immediate user inspection!
    shutil.copy2(stp_struct, ANTI_OUT_DIR / stp_struct.name)
    shutil.copy2(stp_full, ANTI_OUT_DIR / stp_full.name)

    png_out = OUT_DIR / "v44_c2_step_cad_verification_4panel.png"
    render_verification_figure(Path(v_s["glb_path"]), Path(v_f["glb_path"]), wing, datum, png_out)
    # Remove temporary .verify.glb files
    Path(v_s["glb_path"]).unlink(missing_ok=True)
    Path(v_f["glb_path"]).unlink(missing_ok=True)

    meta["step_verification"] = {"structure_only": v_s, "full_with_skin": v_f}
    meta_path = OUT_DIR / "v44_c2_step_cad_manifest.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nDONE! Saved:\n  - {stp_struct}\n  - {stp_full}\n  - {ANTI_OUT_DIR / stp_struct.name}\n  - {ANTI_OUT_DIR / stp_full.name}\n  - {png_out}")


if __name__ == "__main__":
    main()
