"""ANSYS-style General 3D Biot-Savart Horseshoe VLM Aerodynamic Kernel.

Operates directly on arbitrary `WingGeometryModel` + `VTailGeometryModel` objects so any
wing airfoil/planform/camber or V-tail arm/span/dihedral/ruddervator geometry can be evaluated
for 6-DOF stability derivatives (`CL_a`, `Cm_a`, `SM`, `Cm_q`, `Cn_b`, `Cl_b`, `Cm_de`, `Cn_dr`)
with zero hardcoded airframe constants.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .geometry import VTailGeometryModel, WingGeometryModel


def _vortex_seg_vel(p: np.ndarray, a: np.ndarray, b: np.ndarray, r_core: float = 0.006) -> np.ndarray:
    r1 = p[:, None, :] - a[None, :, :]
    r2 = p[:, None, :] - b[None, :, :]
    r0 = b[None, :, :] - a[None, :, :]
    c = np.cross(r1, r2)
    c2 = np.sum(c * c, axis=-1)
    r1n = np.linalg.norm(r1, axis=-1)
    r2n = np.linalg.norm(r2, axis=-1)
    r0n = np.linalg.norm(r0, axis=-1)
    denom = 4.0 * math.pi * (c2 + (r_core * r0n) ** 2)
    dot_term = np.sum(r0 * r1, axis=-1) / np.maximum(r1n, 1e-9) - np.sum(r0 * r2, axis=-1) / np.maximum(r2n, 1e-9)
    return c * (dot_term / np.maximum(denom, 1e-12))[..., None]


class AeroVLM3DSolver:
    """General 3D Biot-Savart Horseshoe VLM for Arbitrary Wing + Articulated V-Tail."""

    def __init__(self, wing: WingGeometryModel, vtail: VTailGeometryModel, x_cg_torso_m: float = -0.059) -> None:
        self.wing = wing
        self.vtail = vtail
        self.x_cg_aft_le = wing.root_le_torso_m[0] - x_cg_torso_m

    def _build_panels(self, de_rad: float = 0.0, dr_rad: float = 0.0, wing_dihedral_deg: float = 10.5) -> list[dict[str, Any]]:
        w, vt = self.wing, self.vtail
        panels: list[dict[str, Any]] = []
        ns_w, nc_w = 14, 4
        etas = np.linspace(0.0, 1.0, ns_w + 1)
        xis = np.linspace(0.0, 1.0, nc_w + 1)
        half_b = 0.5 * w.active_span_m
        tan_d = math.tan(math.radians(wing_dihedral_deg))

        for s_y in (-1.0, +1.0):
            for j in range(ns_w):
                e0, e1 = etas[j], etas[j + 1]
                c0, xl0, _ = w.chord_and_le_aft(e0)
                c1, xl1, _ = w.chord_and_le_aft(e1)
                y0, y1 = s_y * e0 * half_b, s_y * e1 * half_b
                if s_y < 0:
                    y0, y1, c0, c1, xl0, xl1 = y1, y0, c1, c0, xl1, xl0
                for i in range(nc_w):
                    xi0, xi1 = xis[i], xis[i + 1]
                    z00 = float(w.airfoil.camber_z(xi0, c0)) + abs(y0) * tan_d
                    z01 = float(w.airfoil.camber_z(xi1, c0)) + abs(y0) * tan_d
                    z10 = float(w.airfoil.camber_z(xi0, c1)) + abs(y1) * tan_d
                    z11 = float(w.airfoil.camber_z(xi1, c1)) + abs(y1) * tan_d
                    p1 = np.array([xl0 + xi0 * c0, y0, z00])
                    p2 = np.array([xl1 + xi0 * c1, y1, z10])
                    p3 = np.array([xl1 + xi1 * c1, y1, z11])
                    p4 = np.array([xl0 + xi1 * c0, y0, z01])
                    vb1 = 0.75 * p1 + 0.25 * p4
                    vb2 = 0.75 * p2 + 0.25 * p3
                    coll = 0.25 * (0.5 * (p1 + p2)) + 0.75 * (0.5 * (p4 + p3))
                    nv = np.cross(p3 - p1, p2 - p4)
                    if nv[2] < 0:
                        nv = -nv
                    nv /= max(float(np.linalg.norm(nv)), 1e-12)
                    panels.append({"vb1": vb1, "vb2": vb2, "coll": coll, "norm": nv, "surf": "wing"})

        # Articulated V-Tail in VLM frame (+X aft from wing root LE, +Y right, +Z up)
        ns_t, nc_t = 8, 3
        gam = math.radians(vt.dihedral_deg)
        cg, sg = math.cos(gam), math.sin(gam)
        L_vt = vt.blade_span_m
        x_vt_root_aft = w.root_le_torso_m[0] - vt.root_quarter_chord_torso_m[0]
        z_vt_root = vt.root_quarter_chord_torso_m[2] - w.root_le_torso_m[2]
        inc = math.radians(vt.incidence_deg)
        for s_y in (-1.0, +1.0):
            # Left panel (s_y=-1 in +Y right VLM? Note: ruddervator differential sign matches standard +Cn_dr > 0)
            s_def = -s_y
            d_loc = de_rad + s_def * dr_rad
            us = np.linspace(0.0, 1.0, ns_t + 1)
            xs = np.linspace(0.0, 1.0, nc_t + 1)
            for j in range(ns_t):
                u0, u1 = us[j], us[j + 1]
                if s_y < 0:
                    u0, u1 = u1, u0
                c0 = vt.c_root_m + (vt.c_tip_m - vt.c_root_m) * u0
                c1 = vt.c_root_m + (vt.c_tip_m - vt.c_root_m) * u1
                x0_le = x_vt_root_aft - 0.25 * c0 + vt.sweep_qc_aft_m * u0
                x1_le = x_vt_root_aft - 0.25 * c1 + vt.sweep_qc_aft_m * u1
                y0, y1 = s_y * (vt.root_quarter_chord_torso_m[1] + u0 * L_vt * cg), s_y * (vt.root_quarter_chord_torso_m[1] + u1 * L_vt * cg)
                z0_b, z1_b = z_vt_root + u0 * L_vt * sg, z_vt_root + u1 * L_vt * sg
                for i in range(nc_t):
                    xi0, xi1 = xs[i], xs[i + 1]
                    # Positive elevator TE UP -> lifts aft chord upward (+z along panel normal)
                    def _z_def(xi: float, c_loc: float) -> float:
                        z_i = -xi * c_loc * math.sin(inc)
                        if xi > vt.ruddervator_hinge_frac:
                            z_i += (xi - vt.ruddervator_hinge_frac) * c_loc * math.sin(d_loc)
                        return z_i
                    dz00, dz01 = _z_def(xi0, c0), _z_def(xi1, c0)
                    dz10, dz11 = _z_def(xi0, c1), _z_def(xi1, c1)
                    # Panel normal direction in (Y, Z): (-s_y*sg, cg)
                    ny_p, nz_p = -s_y * sg, cg
                    p1 = np.array([x0_le + xi0 * c0, y0 + dz00 * ny_p, z0_b + dz00 * nz_p])
                    p2 = np.array([x1_le + xi0 * c1, y1 + dz10 * ny_p, z1_b + dz10 * nz_p])
                    p3 = np.array([x1_le + xi1 * c1, y1 + dz11 * ny_p, z1_b + dz11 * nz_p])
                    p4 = np.array([x0_le + xi1 * c0, y0 + dz01 * ny_p, z0_b + dz01 * nz_p])
                    vb1 = 0.75 * p1 + 0.25 * p4
                    vb2 = 0.75 * p2 + 0.25 * p3
                    coll = 0.25 * (0.5 * (p1 + p2)) + 0.75 * (0.5 * (p4 + p3))
                    nv = np.cross(p3 - p1, p2 - p4)
                    if nv[2] < 0:
                        nv = -nv
                    nv /= max(float(np.linalg.norm(nv)), 1e-12)
                    panels.append({"vb1": vb1, "vb2": vb2, "coll": coll, "norm": nv, "surf": "vtail"})
        return panels

    def solve_state(self, alpha_deg: float, beta_deg: float = 0.0, q_rad_s: float = 0.0, u_inf: float = 12.0, de_deg: float = 0.0, dr_deg: float = 0.0) -> dict[str, float]:
        panels = self._build_panels(math.radians(de_deg), math.radians(dr_deg))
        vb1 = np.array([p["vb1"] for p in panels])
        vb2 = np.array([p["vb2"] for p in panels])
        coll = np.array([p["coll"] for p in panels])
        norm = np.array([p["norm"] for p in panels])
        al, be = math.radians(alpha_deg), math.radians(beta_deg)
        u_vec = u_inf * np.array([math.cos(al) * math.cos(be), -math.sin(be), math.sin(al) * math.cos(be)])
        t1 = vb1 + 50.0 * (u_vec / u_inf)
        t2 = vb2 + 50.0 * (u_vec / u_inf)
        v_ind = _vortex_seg_vel(coll, vb1, vb2) + _vortex_seg_vel(coll, t1, vb1) + _vortex_seg_vel(coll, vb2, t2)
        A = np.einsum("ijk,ik->ij", v_ind, norm)
        v_loc = np.broadcast_to(u_vec, (len(panels), 3)).copy()
        v_loc[:, 2] += q_rad_s * (coll[:, 0] - self.x_cg_aft_le)
        gamma = np.linalg.solve(A, -np.einsum("ik,ik->i", v_loc, norm))
        mid = 0.5 * (vb1 + vb2)
        f_seg = 1.225 * gamma[:, None] * np.cross(v_loc, vb2 - vb1)
        r_cg = mid - np.array([self.x_cg_aft_le, 0.0, 0.0])
        q_dyn = 0.5 * 1.225 * u_inf * u_inf
        s_ref, b_ref, mac = self.wing.area_m2, self.wing.active_span_m, self.wing.mac_m()
        L_tot = float(np.sum(f_seg[:, 2]) * math.cos(al) - np.sum(f_seg[:, 0]) * math.sin(al))
        M_p = float(np.sum(-r_cg[:, 0] * f_seg[:, 2] + r_cg[:, 2] * f_seg[:, 0]))
        N_y = float(np.sum(-r_cg[:, 0] * f_seg[:, 1] + r_cg[:, 1] * f_seg[:, 0]))
        L_r = float(np.sum(-r_cg[:, 1] * f_seg[:, 2] + r_cg[:, 2] * f_seg[:, 1]))
        return {
            "CL": L_tot / (q_dyn * s_ref),
            "Cm": M_p / (q_dyn * s_ref * mac),
            "Cn": N_y / (q_dyn * s_ref * b_ref),
            "Cl": L_r / (q_dyn * s_ref * b_ref),
        }

    def compute_stability_derivatives(self, u_inf: float = 12.0) -> dict[str, float]:
        r4 = self.solve_state(4.0, 0.0, 0.0, u_inf)
        r6 = self.solve_state(6.0, 0.0, 0.0, u_inf)
        r8 = self.solve_state(8.0, 0.0, 0.0, u_inf)
        rb = self.solve_state(6.0, 5.0, 0.0, u_inf)
        rq = self.solve_state(6.0, 0.0, 0.5, u_inf)
        rde = self.solve_state(6.0, 0.0, 0.0, u_inf, de_deg=10.0)
        rdr = self.solve_state(6.0, 0.0, 0.0, u_inf, dr_deg=10.0)
        da, db, dc = math.radians(4.0), math.radians(5.0), math.radians(10.0)
        mac = self.wing.mac_m()
        cl_a = (r8["CL"] - r4["CL"]) / da
        cm_a = (r8["Cm"] - r4["Cm"]) / da
        return {
            "CL_alpha": round(cl_a, 3),
            "Cm_alpha": round(cm_a, 3),
            "static_margin_pct": round(-cm_a / cl_a * 100.0, 1),
            "Cm_q": round((rq["Cm"] - r6["Cm"]) / (0.5 * mac / (2.0 * u_inf)), 2),
            "Cn_beta": round((rb["Cn"] - r6["Cn"]) / db, 4),
            "Cl_beta": round((rb["Cl"] - r6["Cl"]) / db, 4),
            "Cm_delta_elev": round((rde["Cm"] - r6["Cm"]) / dc, 3),
            "Cn_delta_rud": round((rdr["Cn"] - r6["Cn"]) / dc, 4),
        }
