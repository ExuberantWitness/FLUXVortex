#!/usr/bin/env python3
"""Generate 1:1 Equal-Aspect Aerospace Engineering Planform Blueprint of the V4.3 Left Wing.

Displays exact O_boom datum coordinates [mm], true-diameter stepped 4-spar layout
(Main 36%c Ø20->Ø12->Ø8, Oblique Rear 76%->36%c Ø10->Ø8, LE Ø3x2, Mid-Nose 18%c Ø3x2),
9 hollowed X-CCF ribs (R0..R8) with local chord lengths, 3-zone skin layup
(75 um Mylar / 50 um Mylar / Icarex PC31), latex horn anchor, and an inset Eppler E378 cross-section.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "codesign"))

import fluxvortex.kernel as fxk
from v43_le_opt_env import DesignParamsV43, V43_OUT_DIR, build_v43_wing_structure


def _draw_tube_planform(ax, pts_xy: np.ndarray, radius_mm: float, facecolor: str, edgecolor: str, label: str | None = None, zorder: int = 5) -> None:
    """Draw a true-width 2D ribbon polygon in X-Y planform for a carbon tube of radius `radius_mm`."""
    d = np.gradient(pts_xy, axis=0)
    norms = np.hypot(d[:, 0], d[:, 1])
    norms = np.maximum(norms, 1e-9)
    # Normal vector in (Y, X) plot space
    ny = -d[:, 1] / norms
    nx = d[:, 0] / norms
    up = np.column_stack([pts_xy[:, 0] + ny * radius_mm, pts_xy[:, 1] + nx * radius_mm])
    dn = np.column_stack([pts_xy[:, 0] - ny * radius_mm, pts_xy[:, 1] - nx * radius_mm])
    poly_pts = np.vstack([up, dn[::-1]])
    poly = Polygon(poly_pts, closed=True, facecolor=facecolor, edgecolor=edgecolor, lw=0.85, zorder=zorder, label=label)
    ax.add_patch(poly)


def main() -> None:
    th = DesignParamsV43()
    v43 = build_v43_wing_structure(th)
    w = v43.wing
    datum = fxk.DatumFrame("Fuselage_Main_Spine_Foremost_Tip", (0.160, 0.0, -0.046))
    D_mm = lambda p: np.asarray(datum.torso_to_datum_mm(p), dtype=np.float64)

    # Sample high-res wing planform (Left wing, 0 deg horizontal ref)
    etas = np.linspace(0.0, 1.0, 240)
    le_d = np.array([D_mm(w.surface_point_torso_m(float(e), 0.0, side="l", flap_angle_deg=0.0)) for e in etas])
    te_d = np.array([D_mm(w.surface_point_torso_m(float(e), 1.0, side="l", flap_angle_deg=0.0)) for e in etas])
    c36_d = np.array([D_mm(w.surface_point_torso_m(float(e), 0.36, side="l", flap_angle_deg=0.0)) for e in etas])
    c69_d = np.array([D_mm(w.surface_point_torso_m(float(e), 0.69, side="l", flap_angle_deg=0.0)) for e in etas])

    fig = plt.figure(figsize=(18.8, 11.2), dpi=200, facecolor="#ffffff")
    # Main 1:1 Planform axis + Bottom two engineering inset strips (leaving room above planform for clean 2-row legend!)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.55, 1.0], width_ratios=[1.25, 1.0], hspace=0.22, wspace=0.14, left=0.06, right=0.985, top=0.855, bottom=0.055)
    ax = fig.add_subplot(gs[0, :])
    ax.set_facecolor("#fbfdff")

    # 1) Shade 3-zone skin layup (plot Y along horizontal axis, X along vertical axis so +X Nose is UP, +Y Tip is RIGHT!)
    m_in = etas <= 0.55
    m_out = (etas >= 0.55) & (etas <= 0.96)
    m_tip = etas >= 0.96

    ax.fill(np.concatenate([le_d[m_in, 1], c36_d[m_in, 1][::-1]]), np.concatenate([le_d[m_in, 0], c36_d[m_in, 0][::-1]]),
            color="#38bdf8", alpha=0.24, label="Zone 1: 75 µm PET/Mylar Nose Film (0..36%c, η=0..0.55)")
    ax.fill(np.concatenate([le_d[m_out, 1], c36_d[m_out, 1][::-1]]), np.concatenate([le_d[m_out, 0], c36_d[m_out, 0][::-1]]),
            color="#7dd3fc", alpha=0.20, label="Zone 2: 50 µm PET/Mylar Nose Film (0..36%c, η=0.55..0.96)")
    ax.fill(np.concatenate([c36_d[:, 1], c69_d[:, 1][::-1]]), np.concatenate([c36_d[:, 0], c69_d[:, 0][::-1]]),
            color="#e2e8f0", alpha=0.45, label="Zone 3a: Icarex PC31 Ripstop Mid-Wing (36..69%c, 31 g/m²)")
    ax.fill(np.concatenate([c69_d[:, 1], te_d[:, 1][::-1]]), np.concatenate([c69_d[:, 0], te_d[:, 0][::-1]]),
            color="#fef3c7", alpha=0.38, label="Zone 3b: Icarex PC31 Flexible Billowing TE (69..100%c)")
    ax.fill(np.concatenate([le_d[m_tip, 1], c36_d[m_tip, 1][::-1]]), np.concatenate([le_d[m_tip, 0], c36_d[m_tip, 0][::-1]]),
            color="#e2e8f0", alpha=0.45)

    # Skin seam & TE flex hinge lines
    ax.plot([c36_d[np.argmin(np.abs(etas - 0.55)), 1], le_d[np.argmin(np.abs(etas - 0.55)), 1]],
            [c36_d[np.argmin(np.abs(etas - 0.55)), 0], le_d[np.argmin(np.abs(etas - 0.55)), 0]],
            color="#0284c7", ls="--", lw=1.3, zorder=3)
    ax.text(662, -148, "75µm | 50µm\nMylar Seam (Y=657)", fontsize=7.6, color="#0369a1", fontweight="bold", va="top")
    ax.plot(c69_d[:, 1], c69_d[:, 0], color="#b45309", ls=":", lw=1.2, zorder=3)

    # Outer Cloud-Owl perimeter (exact!)
    ax.plot(le_d[:, 1], le_d[:, 0], color="#0f172a", lw=1.8, zorder=7)
    ax.plot(te_d[:, 1], te_d[:, 0], color="#0f172a", lw=1.8, zorder=7)
    ax.plot([le_d[0, 1], te_d[0, 1]], [le_d[0, 0], te_d[0, 0]], color="#0f172a", lw=1.6, zorder=7)
    ax.plot([le_d[-1, 1], te_d[-1, 1]], [le_d[-1, 0], te_d[-1, 0]], color="#0f172a", lw=1.6, zorder=7)

    # 2) Fuselage Centerline (Y=0) + CNC Dual-Socket Wing-Root Hub (Y=0..48 mm)
    ax.axvline(0.0, color="#64748b", ls="-.", lw=1.1, zorder=2)
    ax.text(-6, -86, "Centerline\nY = 0", ha="right", va="center", fontsize=7.4, color="#475569", fontweight="bold")
    hub_rect = FancyBboxPatch((-4, -422), 48, 178, boxstyle="round,pad=2", facecolor="#e2e8f0", edgecolor="#334155", lw=1.2, alpha=0.85, zorder=3)
    ax.add_patch(hub_rect)
    ax.text(19, -333, "CNC\nHub", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1e293b", rotation=90, zorder=4)

    # 3) All 9 Hollowed X-CCF Ribs (R0..R8) drawn at EXACT Y stations with true width (2.4..3.0 mm) + chord callouts!
    for rb in v43.ribs:
        p_le = D_mm(w.surface_point_torso_m(rb.eta, 0.0, side="l", flap_angle_deg=0.0))
        p_te = D_mm(w.surface_point_torso_m(rb.eta, 1.0, side="l", flap_angle_deg=0.0))
        c_mm = abs(p_le[0] - p_te[0])
        rect_rib = Rectangle((p_le[1] - 0.5 * rb.w_y_mm, p_te[0]), rb.w_y_mm, c_mm,
                             facecolor="#475569", edgecolor="#1e293b", lw=0.45, alpha=0.85, zorder=4)
        ax.add_patch(rect_rib)
        # Annotate rib index & chord cleanly below TE
        y_off = -18 if rb.rib_idx <= 6 else (-15 if rb.rib_idx == 7 else -16)
        ax.text(p_le[1], p_te[0] + y_off, f"R{rb.rib_idx}\nY={p_le[1]:.0f}\nc={c_mm:.0f}",
                ha="center", va="top", fontsize=7.0, fontweight="bold", color="#334155")

    # 4) ALL 4 CARBON SPARS DRAWN TO TRUE MILLIMETER DIAMETERS!
    # (a) Main Spar 36%c (3 stepped diameters: Ø20, Ø12, Ø8 mm)
    m_sp = v43.get_spar("main_spar")
    for st, col_m, lbl_m in [
        (m_sp.steps[0], "#0f172a", "Main Spar 36%c: Ø20×18 → Ø12×10 → Ø8×6 (T700)"),
        (m_sp.steps[1], "#1e293b", None),
        (m_sp.steps[2], "#334155", None),
    ]:
        es = np.linspace(st.eta_start, st.eta_end, 20)
        pts = np.array([D_mm(v43.resolve_spar_point(m_sp, float(e), "l")) for e in es])
        _draw_tube_planform(ax, pts[:, [1, 0]], 0.5 * st.od_mm, col_m, "#000000", label=lbl_m, zorder=6)

    # (b) Oblique Rear Spar 76%->36%c (2 stepped diameters: Ø10, Ø8 mm)
    s_sp = v43.get_spar("oblique_rear_spar")
    for st, col_s, lbl_s in [
        (s_sp.steps[0], "#f59e0b", "Oblique Rear Spar 76%→36%c: Ø10×8 → Ø8×6 (Joins @ η=0.90)"),
        (s_sp.steps[1], "#fbbf24", None),
    ]:
        es = np.linspace(st.eta_start, st.eta_end, 20)
        pts = np.array([D_mm(v43.resolve_spar_point(s_sp, float(e), "l")) for e in es])
        _draw_tube_planform(ax, pts[:, [1, 0]], 0.5 * st.od_mm, col_s, "#92400e", label=lbl_s, zorder=6)

    # Molded X-CCF Triangulated Tip Junction Gusset @ η=0.90!
    p_join = D_mm(v43.resolve_spar_point(m_sp, 0.90, "l"))
    ax.add_patch(Circle((p_join[1], p_join[0]), 9.5, facecolor="#f59e0b", edgecolor="#78350f", lw=1.3, zorder=8))
    ax.annotate("Triangulated Tip Gusset (η=0.90)\nY=1052.9, X=-262.0 mm", (p_join[1], p_join[0]),
                xytext=(1010, -525), fontsize=7.6, fontweight="bold", color="#92400e",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#f59e0b"),
                arrowprops=dict(arrowstyle="->", lw=1.1, color="#b45309"))

    # (c) NEW LE Carbon Tube (0%c, Ø3.0×2.0 mm)
    le_sp = v43.get_spar("le_carbon_tube")
    es_le = np.linspace(le_sp.eta_start, le_sp.eta_end, 60)
    pts_le = np.array([D_mm(v43.resolve_spar_point(le_sp, float(e), "l")) for e in es_le])
    _draw_tube_planform(ax, pts_le[:, [1, 0]], 1.5, "#06b6d4", "#155e75", label="NEW LE Carbon Tube 0%c: Ø3.0×2.0 mm (η=0.04..0.96)", zorder=7)

    # (d) NEW Mid-Nose Stringer (18%c, Ø3.0×2.0 mm)
    st_sp = v43.get_spar("nose_stringer_18c")
    es_st = np.linspace(st_sp.eta_start, st_sp.eta_end, 60)
    pts_st = np.array([D_mm(v43.resolve_spar_point(st_sp, float(e), "l")) for e in es_st])
    _draw_tube_planform(ax, pts_st[:, [1, 0]], 1.5, "#2563eb", "#1e3a8a", label="NEW Mid-Nose Stringer 18%c: Ø3.0×2.0 mm (η=0.04..0.90)", zorder=7)

    # 5) Ventral Latex Unloading Horn Anchor & 1-Wing CG Marker
    ax.scatter([235.0], [-262.0], s=85, marker="D", color="#ea580c", edgecolor="#ffffff", lw=1.1, zorder=9)
    ax.annotate("Natural Latex Unloading Horn\n(Y=235, X=-262 mm)", (235.0, -262.0), xytext=(248, -322),
                fontsize=7.4, fontweight="bold", color="#9a3412",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff7ed", edgecolor="#fb923c"),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="#ea580c"))

    # Step diameter transition callouts on Main Spar & Oblique Rear Spar
    p_step_m = D_mm(v43.resolve_spar_point(m_sp, 0.384, "l"))
    ax.scatter([p_step_m[1]], [p_step_m[0]], s=55, color="#facc15", edgecolor="#0f172a", lw=1.0, zorder=9)
    ax.annotate("Main Spar Step: Ø20→Ø12\nY=469.3 mm (η=0.384)", (p_step_m[1], p_step_m[0]), xytext=(410, -222),
                fontsize=7.3, fontweight="bold", color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#f8fafc", edgecolor="#64748b"),
                arrowprops=dict(arrowstyle="->", lw=0.9, color="#334155"))

    p_step_s = D_mm(v43.resolve_spar_point(s_sp, 0.50, "l"))
    ax.scatter([p_step_s[1]], [p_step_s[0]], s=50, color="#facc15", edgecolor="#92400e", lw=1.0, zorder=9)
    ax.annotate("Rear Spar Step: Ø10→Ø8\nY=600.5 mm (η=0.50)", (p_step_s[1], p_step_s[0]), xytext=(575, -420),
                fontsize=7.3, fontweight="bold", color="#92400e",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#fffbeb", edgecolor="#f59e0b"),
                arrowprops=dict(arrowstyle="->", lw=0.9, color="#b45309"))

    # 6) Exact 4-Corner Coordinate Callouts + Dimension Lines!
    c4 = v43.wing.four_corners_torso_m(side="l", flap_angle_deg=0.0)
    p_rle, p_rte, p_tle, p_tte = D_mm(c4["root_le"]), D_mm(c4["root_te"]), D_mm(c4["tip_le"]), D_mm(c4["tip_te"])
    for pt, txt, xy_t in [
        (p_rle, f"Root LE\n({p_rle[0]:.1f}, {p_rle[1]:.1f})", (72, -88)),
        (p_rte, f"Root TE\n({p_rte[0]:.1f}, {p_rte[1]:.1f})", (-98, -552)),
        (p_tle, f"Tip LE\n({p_tle[0]:.1f}, {p_tle[1]:.1f})", (1070, -82)),
        (p_tte, f"Tip TE\n({p_tte[0]:.1f}, {p_tte[1]:.1f})", (1162, -315)),
    ]:
        ax.scatter([pt[1]], [pt[0]], s=42, color="#dc2626", edgecolor="#ffffff", lw=0.9, zorder=10)
        ax.annotate(txt, (pt[1], pt[0]), xytext=xy_t, fontsize=7.5, fontweight="bold", color="#991b1b",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#fef2f2", edgecolor="#ef4444", lw=0.8),
                    arrowprops=dict(arrowstyle="->", lw=0.9, color="#dc2626"))

    # Dimension arrows: Active Half-Span (1131.0 mm), Total Half-Span (1166.0 mm), Root Chord (366.7 mm), Tip Chord (119.9 mm)
    ax.annotate("", xy=(35.0, -56.0), xytext=(1166.0, -56.0), arrowprops=dict(arrowstyle="<->", lw=1.4, color="#0f172a"))
    ax.text(600.5, -50.0, "Active Half-Span b/2 = 1131.0 mm  (Total from Y=0 to Tip = 1166.0 mm  |  Full Wingspan = 2332.0 mm)",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffffff", edgecolor="#cbd5e1"))

    # Chordwise Root Chord dimension ruler at Y = -24 mm (with plenty of margin to left y-axis!)
    ax.annotate("", xy=(-24.0, p_rle[0]), xytext=(-24.0, p_rte[0]), arrowprops=dict(arrowstyle="<->", lw=1.3, color="#0f172a"))
    ax.text(-32.0, 0.5 * (p_rle[0] + p_rte[0]), "Root Chord\n366.7 mm", ha="right", va="center", fontsize=8.0, fontweight="bold", color="#0f172a")
    # 0..36%c nose box callout (132 mm = 66 + 66 mm) with crisp white badge
    ax.annotate("", xy=(146.0, -130.0), xytext=(146.0, -262.0), arrowprops=dict(arrowstyle="<->", lw=1.2, color="#0369a1"))
    ax.text(153.0, -162.0, "0..36%c = 132 mm\n(Dual 66 mm Bays)", ha="left", va="center", fontsize=7.0, fontweight="bold", color="#0369a1",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#f0f9ff", edgecolor="#38bdf8", alpha=0.94), zorder=10)

    # Tip chord dimension arrow
    ax.annotate("", xy=(1188.0, p_tle[0]), xytext=(1188.0, p_tte[0]), arrowprops=dict(arrowstyle="<->", lw=1.2, color="#0f172a"))
    ax.text(1196.0, 0.5 * (p_tle[0] + p_tte[0]), "Tip Chord\n119.9 mm", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#0f172a")

    # Mark 18%c & 0%c tube labels clearly
    ax.annotate("Ø3×2 LE Tube (0%c)", (305.0, -128.5), xytext=(270.0, -90.0), fontsize=7.5, fontweight="bold", color="#0e7490",
                arrowprops=dict(arrowstyle="->", lw=0.9, color="#0891b2"))
    ax.annotate("Ø3×2 Mid-Nose Stringer (18%c)", (760.0, -187.5), xytext=(710.0, -92.0), fontsize=7.5, fontweight="bold", color="#1d4ed8",
                arrowprops=dict(arrowstyle="->", lw=0.9, color="#2563eb"))

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-118, 1288)
    ax.set_ylim(-575, -26)
    ax.set_xlabel("Spanwise Coordinate Y in O_boom Datum [mm]  (Y=0: Fuselage Centerline, Y=35: Wing Root, Y=1166: Wingtip)", fontsize=9.6, fontweight="bold")
    ax.set_ylabel("Chordwise Coordinate X in O_boom [mm]\n(+X Forward Toward Nose)", fontsize=9.4, fontweight="bold")
    ax.grid(True, which="major", alpha=0.28, lw=0.7)
    ax.minorticks_on()
    ax.grid(True, which="minor", alpha=0.10, lw=0.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), fontsize=7.6, ncol=4, framealpha=0.96, edgecolor="#94a3b8")

    # ------------------------------------------------------------------
    # BOTTOM-LEFT PANEL: TRUE-SCALE EPPLER E378 AIRFOIL CROSS-SECTION @ η=0.25 (Y=318 mm, c=367 mm)
    # ------------------------------------------------------------------
    ax_af = fig.add_subplot(gs[1, 0])
    ax_af.set_facecolor("#fbfdff")
    c25, _, _ = w.chord_and_le_aft(0.25)
    c_mm = c25 * 1e3
    xis = np.linspace(0.0, 1.0, 220)
    z_e378 = w.airfoil.camber_z(xis, c25) * 1e3
    x_mm = xis * c_mm
    # Highlight 0..36%c Mylar nose skin vs 36..100%c Icarex
    m_my = xis <= 0.36
    ax_af.plot(x_mm[m_my], z_e378[m_my], color="#0284c7", lw=2.8, label="75 µm PET/Mylar Nose (0..36%c, Cruise Pillow 0.75 mm)")
    ax_af.plot(x_mm[~m_my], z_e378[~m_my], color="#334155", lw=2.2, label="Icarex PC31 Ripstop (36..100%c)")
    ax_af.axhline(0.0, color="#94a3b8", ls="--", lw=0.8)

    z_le_ref = w.surface_point_torso_m(0.25, 0.0, side="l", flap_angle_deg=0.0)[2]
    for sp_n, col, lbl_s, dy_t in [
        ("le_carbon_tube", "#06b6d4", "0%c LE\nØ3×2", -12),
        ("nose_stringer_18c", "#2563eb", "18%c\nØ3×2", -14),
        ("main_spar", "#0f172a", "36%c Main\nØ20×18", -15),
        ("oblique_rear_spar", "#f59e0b", "65%c Rear\nØ10×8", -14),
    ]:
        sp = v43.get_spar(sp_n)
        xi_s = v43.resolve_spar_xi(sp, 0.25, side="l")
        p_s = v43.resolve_spar_point(sp, 0.25, side="l")
        r_mm = 0.5 * sp.od_m_at(0.25) * 1e3
        cx, cz = xi_s * c_mm, (p_s[2] - z_le_ref) * 1e3
        ax_af.add_patch(Circle((cx, cz), r_mm, facecolor=col, edgecolor="#ffffff", lw=0.9, zorder=6))
        ax_af.annotate(lbl_s, (cx, cz - r_mm), xytext=(cx, dy_t), ha="center", va="top",
                       fontsize=7.3, fontweight="bold", color=col,
                       arrowprops=dict(arrowstyle="->", lw=0.8, color=col))

    ax_af.set_xlim(-14, c_mm + 14)
    ax_af.set_ylim(-24, 42)
    ax_af.set_xlabel("Local Chord Station from LE [mm]  (Section @ η=0.25, Y=317.8 mm, c=367.0 mm)", fontsize=8.8, fontweight="bold")
    ax_af.set_ylabel("Z [mm]", fontsize=8.8, fontweight="bold")
    ax_af.set_title("Eppler E378 Airfoil Cross-Section (True-Height Spar Nesting — ZERO Upper-Skin Protrusion!)", fontsize=9.6, fontweight="bold", color="#0f172a")
    ax_af.grid(True, alpha=0.28)
    ax_af.legend(loc="upper right", fontsize=7.6, framealpha=0.95)

    # ------------------------------------------------------------------
    # BOTTOM-RIGHT PANEL: V4.3 SINGLE-WING MANUFACTURING SPECIFICATION BLOCK
    # ------------------------------------------------------------------
    ax_tb = fig.add_subplot(gs[1, 1])
    ax_tb.axis("off")
    spec_text = (
        "V4.3 LEFT-WING MANUFACTURING & STRUCTURAL SPEC (1-WING)\n"
        "────────────────────────────────────────────────────────────\n"
        "• Airfoil / Planform : Pure Eppler E378 (8.0%c @ 36%c) | Cloud-Owl Fig. 7\n"
        "• Span / Area / MAC  : Active b/2 = 1131.0 mm (Y=35..1166) | S/2 = 0.389 m² | MAC = 351.8 mm\n"
        "• 4 Carbon Spars     : 126.7 g total (T700 roll-wrapped CFRP tubes)\n"
        "    [1] Main (36%c)  : Ø20×18 (434 mm) → Ø12×10 (584 mm) → Ø8×6 (68 mm)  [73.8 g]\n"
        "    [2] Rear (76→36%): Ø10×8 (571 mm) → Ø8×6 (457 mm), joined @ η=0.90   [40.6 g]\n"
        "    [3] LE Tube (0%) : Ø3.0×2.0 mm (η=0.04..0.96, L=1042 mm)              [ 6.3 g]\n"
        "    [4] Stringer(18%): Ø3.0×2.0 mm (η=0.04..0.90, L=975 mm)               [ 6.0 g]\n"
        "• 9 Hollowed Ribs    : FibreSeek X-CCF Warren-truss (R0..R8, w=2.4-3.0 mm) [107.5 g]\n"
        "• 3-Zone Wing Skin   : 75/50 µm Mylar (0..36%c) + Icarex PC31 (36..100%c)  [ 20.7 g]\n"
        "• Total 1-Wing Mass  : 254.8 g (2-Wing = 509.7 g | Δm vs V4.2 = +20.6 g/wing)\n"
        "• Verified Safety    : 4-Spar 3.375g Min SF = 3.96 (Brazier 7.89) | 500 Hz 18-Rib SF = 3.71\n"
        "• Nose Fidelity      : 0.75 mm Cruise (-62%) / 1.16 mm Climb Peak (-59%) | RL = 9/10 PASS"
    )
    ax_tb.text(
        0.02, 0.96, spec_text, transform=ax_tb.transAxes,
        va="top", ha="left", fontsize=8.0, family="monospace", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.65", facecolor="#f8fafc", edgecolor="#64748b", lw=1.2),
    )

    fig.suptitle(
        "FLUXVortex V4.3 Cloud-Owl — Left-Wing 1:1 Engineering Planform Blueprint (O_boom Datum [mm])\n"
        "4-Spar Architecture (0%c LE Ø3×2 + 18%c Stringer Ø3×2 + 36%c Main Ø20→8 + 76%→36%c Oblique Ø10→8) + 75/50 µm Graded Mylar + 9 Hollowed X-CCF Ribs",
        fontsize=11.8, fontweight="bold", color="#0f172a", y=0.975,
    )

    out_png = V43_OUT_DIR / "v43_left_wing_planform_blueprint.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved 1:1 Left-Wing Blueprint: {out_png}")


if __name__ == "__main__":
    main()
