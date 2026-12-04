"""3-Point Coaxial Flapping Hinge Line & Motor-Bearing Non-Axial Load Solver (`fluxvortex.kernel.hinge_line`).

Solves the statically indeterminate 2-plane Euler-Bernoulli beam + elastic fuselage-bulkhead / bearing-support
mechanics for a flapping wing root supported along a strictly collinear X-axis hinge line:
  - H1: Main Spar Outboard Pillow-Block Bearing (`x_torso = 0.000 m`, `O_boom X = -160.0 mm`) + Flexible Jaw/Oldham Coupling to LUMOS-P-60-30
  - H2: Oblique Rear Spar Fuselage Double-Shear Clevis Lug (`68%c`, `x_torso = -0.2194 m`, `O_boom X = -379.4 mm`) + `Ø6 mm` pin + `686-2RS` bearing
  - H3: Root Trailing-Edge Fuselage Double-Shear Clevis Lug (`92%c`, `x_torso = -0.3074 m`, `O_boom X = -467.4 mm`) + `Ø5 mm` pin + `MR105-2RS` bearing

Quantitatively compares:
  1. Single-Point Cantilever Motor Mount (V4.4-C2 baseline: 100% of M_y, M_z, F_z, F_y dumped into LUMOS internal bearing, b_brg=18 mm)
  2. 3-Point Coaxial Hinge Line (V4.4-C3: H1+H2+H3 along identical (Y=±35, Z=+48) mm axis, BOTH with & without jaw torsional coupling!)

Outputs exact support reactions, motor non-axial moment & radial load reduction, ISO 281 L10 bearing life gain,
shaft angular stability (rock angle [deg]), and aerospace double-shear clevis lug / pin / bearing safety factors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import DatumFrame
from .space_frame_3d import SpaceFrame3DResult
from .structural_model import WingStructureModel


@dataclass
class HingeStationSpec:
    """Single coaxial hinge bearing / fuselage clevis lug station along the flapping X-axis."""

    station_id: str
    name: str
    xi_root: float
    x_torso_m: float
    y_torso_m: float
    z_torso_m: float
    bearing_code: str
    pin_od_mm: float
    bearing_c0_n: float
    bearing_cr_n: float
    lug_ear_thick_mm: float
    lug_width_mm: float
    lug_edge_dist_mm: float
    k_rad_n_m: float = 2.8e6  # Combined bearing + 7075 lug + carbon bulkhead radial stiffness [N/m]


@dataclass
class CoaxialHingeLineSpec:
    """Complete 3-Point Coaxial Flapping Hinge Line specification for one wing side."""

    side: str
    stations: list[HingeStationSpec]  # Ordered [H1 (main), H2 (rear spar), H3 (root TE)]
    rail_e_pa: float = 71.7e9         # 7075-T6 wing-root coaxial hinge carrier bar Young's modulus [Pa]
    rail_iy_m4: float = 1.15e-8       # Vertical bending I_y of root carrier bar (14x18 mm lightened channel)
    rail_iz_m4: float = 0.85e-8       # Lateral bending I_z of root carrier bar
    motor_bearing_span_m: float = 0.018  # Effective internal crossed-roller / twin-ball span of LUMOS-P-60-30 [m]
    motor_k_theta_nm_rad: float = 680.0  # Internal motor shaft cantilever tilt stiffness [N·m/rad]
    coupling_rad_leak: float = 0.03      # Flexible jaw/Oldham coupling residual radial force transmission
    coupling_mom_leak: float = 0.02      # Flexible jaw/Oldham coupling residual overturning moment transmission
    lug_sigma_y_mpa: float = 503.0       # CNC 7075-T6 yield strength [MPa]
    lug_tau_u_mpa: float = 331.0         # CNC 7075-T6 ultimate shear strength [MPa]
    lug_sigma_brg_mpa: float = 820.0     # CNC 7075-T6 bearing ultimate strength [MPa]
    pin_tau_allow_mpa: float = 550.0     # Hardened 17-4PH / Ti-6Al-4V coaxial hinge pin shear strength [MPa]

    def coaxiality_error_mm(self) -> float:
        """Maximum Y/Z deviation across all hinge stations (0.000 mm = mathematically zero-binding coaxial!)."""
        ys = [s.y_torso_m for s in self.stations]
        zs = [s.z_torso_m for s in self.stations]
        return round(math.hypot(max(ys) - min(ys), max(zs) - min(zs)) * 1000.0, 4)


def make_v44_c3_coaxial_hinge_spec(
    structure: WingStructureModel,
    side: str = "l",
    te_lug_xi: float = 0.92,
) -> CoaxialHingeLineSpec:
    """Construct the exact V4.4-C3 3-Point Coaxial Flapping Hinge Line aligned with Main Spar, Rear Spar, and Root TE."""
    m_sp = structure.spars[0]
    s_sp = structure.spars[1]
    p_h1 = structure.resolve_spar_point(m_sp, 0.0, side=side)
    p_h2 = structure.resolve_spar_point(s_sp, 0.0, side=side)
    c_root = structure.wing.chord_and_le_aft(0.0)[0]
    p_le0 = structure.wing.surface_point_torso_m(0.0, 0.0, side=side, flap_angle_deg=0.0)
    # H3 sits strictly collinear on the exact flapping hinge axis (Y = p_h1[1], Z = p_h1[2]) at te_lug_xi*c_root!
    x_h3 = float(p_le0[0] - te_lug_xi * c_root)
    y_axis = float(p_h1[1])
    z_axis = float(p_h1[2])

    stations = [
        HingeStationSpec(
            station_id="H1_MAIN",
            name="主梁外置轴承座 + 柔性联轴器 (Bulkhead F1)",
            xi_root=round(float((p_le0[0] - p_h1[0]) / c_root), 4),
            x_torso_m=float(p_h1[0]),
            y_torso_m=y_axis,
            z_torso_m=z_axis,
            bearing_code="6802-2RS (Ø15×24×5)",
            pin_od_mm=15.0,
            bearing_c0_n=1250.0,
            bearing_cr_n=2080.0,
            lug_ear_thick_mm=6.0,
            lug_width_mm=30.0,
            lug_edge_dist_mm=15.0,
            k_rad_n_m=4.8e6,
        ),
        HingeStationSpec(
            station_id="H2_REAR_SPAR",
            name="副梁机身双耳片铰链 (68%c, Bulkhead F2)",
            xi_root=round(float(s_sp.xi_start), 4),
            x_torso_m=float(p_h2[0]),
            y_torso_m=y_axis,
            z_torso_m=z_axis,
            bearing_code="608-2RS (Ø8×22×7)",
            pin_od_mm=8.0,
            bearing_c0_n=1370.0,
            bearing_cr_n=3300.0,
            lug_ear_thick_mm=4.0,
            lug_width_mm=20.0,
            lug_edge_dist_mm=11.0,
            k_rad_n_m=3.2e6,
        ),
        HingeStationSpec(
            station_id="H3_ROOT_TE",
            name="后缘机身双耳片铰链 (92%c, Bulkhead F3)",
            xi_root=round(float(te_lug_xi), 4),
            x_torso_m=x_h3,
            y_torso_m=y_axis,
            z_torso_m=z_axis,
            bearing_code="625-2RS (Ø5×16×5)",
            pin_od_mm=5.0,
            bearing_c0_n=670.0,
            bearing_cr_n=1730.0,
            lug_ear_thick_mm=3.0,
            lug_width_mm=15.0,
            lug_edge_dist_mm=8.5,
            k_rad_n_m=1.9e6,
        ),
    ]
    return CoaxialHingeLineSpec(side=side, stations=stations)


def _solve_3support_beam_plane(
    xs: list[float],
    ks: list[float],
    ei: float,
    loads_f: list[float],
    loads_m: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2-element, 3-node (6-DOF) Euler-Bernoulli continuous beam on elastic supports.

    Coordinate s = x_0 - x >= 0 runs aft from H1 (s=0) -> H2 (s=L1) -> H3 (s=L1+L2).
    DOFs per node: [w_i, theta_i] where theta_i = dw/ds.
    Positive applied moment `loads_m[i]` acts in +theta_i direction (matching right-hand rule!).
    """
    s = [xs[0] - x for x in xs]
    L1 = max(s[1] - s[0], 1e-4)
    L2 = max(s[2] - s[1], 1e-4)

    def _eb_k(L: float) -> np.ndarray:
        c = ei / (L ** 3)
        return c * np.array(
            [
                [12.0, 6.0 * L, -12.0, 6.0 * L],
                [6.0 * L, 4.0 * L * L, -6.0 * L, 2.0 * L * L],
                [-12.0, -6.0 * L, 12.0, -6.0 * L],
                [6.0 * L, 2.0 * L * L, -6.0 * L, 4.0 * L * L],
            ],
            dtype=np.float64,
        )

    K = np.zeros((6, 6), dtype=np.float64)
    K[0:4, 0:4] += _eb_k(L1)
    K[2:6, 2:6] += _eb_k(L2)
    for idx, ki in enumerate(ks):
        K[2 * idx, 2 * idx] += ki

    f = np.array([loads_f[0], loads_m[0], loads_f[1], loads_m[1], loads_f[2], loads_m[2]], dtype=np.float64)
    u = np.linalg.solve(K, f)
    # Support reaction forces exerted by fuselage lugs onto the hinge carrier (equal & opposite to spring push on beam)
    r_sup = np.array([ks[i] * u[2 * i] for i in range(3)], dtype=np.float64)
    w_nodes = u[0::2]
    th_nodes = u[1::2]
    return r_sup, w_nodes, th_nodes


def _eval_clevis_lug_sf(st: HingeStationSpec, r_rad_n: float, spec: CoaxialHingeLineSpec) -> dict[str, float]:
    """Aerospace double-shear clevis lug + coaxial hinge pin + ball-bearing static safety factors."""
    r_eff = max(float(abs(r_rad_n)), 1e-3)
    d_m = st.pin_od_mm * 1e-3
    t_m = st.lug_ear_thick_mm * 1e-3
    w_m = st.lug_width_mm * 1e-3
    e_m = st.lug_edge_dist_mm * 1e-3

    # 1) Pin double-shear (2 shear planes across clevis fork)
    a_pin = 0.25 * math.pi * d_m * d_m
    tau_pin_mpa = (r_eff / (2.0 * a_pin)) / 1e6
    sf_pin = spec.pin_tau_allow_mpa / max(tau_pin_mpa, 1e-6)

    # 2) Lug bearing stress on twin clevis ears
    sig_brg_mpa = (r_eff / (2.0 * t_m * d_m)) / 1e6
    sf_brg = spec.lug_sigma_brg_mpa / max(sig_brg_mpa, 1e-6)

    # 3) Lug shear tear-out (4 shear planes across twin ears; conservative e_net = e - 0.5*d)
    e_net = max(e_m - 0.5 * d_m, 0.5 * d_m)
    tau_tear_mpa = (r_eff / (4.0 * t_m * e_net)) / 1e6
    sf_tear = spec.lug_tau_u_mpa / max(tau_tear_mpa, 1e-6)

    # 4) Lug net-section tension across pin hole
    a_net = 2.0 * t_m * max(w_m - d_m, 0.4 * d_m)
    sig_net_mpa = (r_eff / a_net) / 1e6
    sf_net = spec.lug_sigma_y_mpa / max(sig_net_mpa, 1e-6)

    # 5) Bearing static load rating C0
    sf_bearing = st.bearing_c0_n / r_eff

    return {
        "radial_load_n": round(r_eff, 2),
        "sf_pin_shear": round(min(sf_pin, 99.9), 2),
        "sf_lug_bearing": round(min(sf_brg, 99.9), 2),
        "sf_lug_tearout": round(min(sf_tear, 99.9), 2),
        "sf_lug_net_tension": round(min(sf_net, 99.9), 2),
        "sf_ball_bearing_c0": round(min(sf_bearing, 99.9), 2),
        "min_sf": round(min(sf_pin, sf_brg, sf_tear, sf_net, sf_bearing, 99.9), 2),
    }


def solve_coaxial_hinge_loads(
    spec: CoaxialHingeLineSpec,
    *,
    sf_res: SpaceFrame3DResult | None = None,
    main_applied_6dof: list[float] | None = None,
    sec_applied_6dof: list[float] | None = None,
    ventral_cord_fz_n: float = -42.0,
    te_root_fz_n: float = 4.5,
    datum: DatumFrame | None = None,
) -> dict[str, Any]:
    """Solve exact V4.4-C2 (Single-Cantilever) vs V4.4-C3 (3-Point Coaxial Hinge) motor & clevis-lug loads.

    Sign convention for `main_applied_6dof` / `sec_applied_6dof`:
      Forces & moments `[Fx, Fy, Fz, Mx, My, Mz]` exerted BY the wing ONTO the root hinge carrier!
      (If `sf_res` is provided, automatically uses `-sf_res.main_spar_root_reaction_6dof` and `-sf_res.sec_spar_root_reaction_6dof`!)
    """
    if sf_res is not None:
        if sf_res.main_spar_root_reaction_6dof is None or sf_res.sec_spar_root_reaction_6dof is None:
            raise ValueError("SpaceFrame3DResult must contain 6-DOF root reactions.")
        fm = [-float(v) for v in sf_res.main_spar_root_reaction_6dof]
        fs = [-float(v) for v in sf_res.sec_spar_root_reaction_6dof]
    else:
        if main_applied_6dof is None or sec_applied_6dof is None:
            raise ValueError("Provide either `sf_res` or both `main_applied_6dof` and `sec_applied_6dof`.")
        fm = [float(v) for v in main_applied_6dof]
        fs = [float(v) for v in sec_applied_6dof]

    h1, h2, h3 = spec.stations
    xs = [h1.x_torso_m, h2.x_torso_m, h3.x_torso_m]
    ks = [h1.k_rad_n_m, h2.k_rad_n_m, h3.k_rad_n_m]
    L12 = h1.x_torso_m - h2.x_torso_m  # +0.2194 m
    L13 = h1.x_torso_m - h3.x_torso_m  # +0.3074 m

    # Net applied 6-DOF wing loads reduced to H1 (x=0) for exact equilibrium & Baseline single-cantilever comparison!
    # Vertical plane: s runs AFT (-X). Positive Fz at s>0 creates positive theta_s = dw/ds couple = +s * Fz = +M_y!
    # Check: r = (-s, 0, 0), r x (0, 0, Fz) = (0, +s*Fz, 0) -> My_total = My_m + My_s + L12*Fz_s + L13*te_root_fz!
    fz_h1_app = fm[2] + ventral_cord_fz_n
    fz_h2_app = fs[2]
    fz_h3_app = float(te_root_fz_n)
    fz_tot = fz_h1_app + fz_h2_app + fz_h3_app
    my_h1_app = fm[4]
    my_h2_app = fs[4]
    my_tot_at_h1 = my_h1_app + my_h2_app + L12 * fz_h2_app + L13 * fz_h3_app

    # Lateral (Y) plane: s runs AFT (-X). r = (-s, 0, 0), r x (0, Fy, 0) = (0, 0, -s*Fy) -> Mz_total = Mz_m + Mz_s - L12*Fy_s!
    # In beam coordinates (s aft, w_y along +Y): a moment that increases dw_y/ds corresponds to -M_z!
    fy_h1_app = fm[1]
    fy_h2_app = fs[1]
    fy_h3_app = 0.0
    fy_tot = fy_h1_app + fy_h2_app
    mz_h1_app = fm[5]
    mz_h2_app = fs[5]
    mz_tot_at_h1 = mz_h1_app + mz_h2_app - L12 * fy_h2_app

    fx_tot = fm[0] + fs[0]  # Fore-aft drag/thrust axial load along flapping shaft (carried by H1 flanged bearing!)
    mx_flap_tot = fm[3] + fs[3]  # Pure flapping drive torque around X-axis (carried 100% by LUMOS motor!)

    # 1) BASELINE V4.4-C2: Single-Point Cantilever on LUMOS-P-60-30 Output Bearing (no H2/H3 fuselage lugs!)
    m_nonax_base = math.hypot(my_tot_at_h1, mz_tot_at_h1)
    f_rad_base = math.hypot(fz_tot, fy_tot)
    f_overturn_brg_base = m_nonax_base / spec.motor_bearing_span_m
    p_eq_motor_base = f_rad_base + f_overturn_brg_base
    rock_deg_base = math.degrees(m_nonax_base / spec.motor_k_theta_nm_rad)

    # 2) UPGRADED V4.4-C3: Exact 3-Point Coaxial Hinge Beam on Elastic Bulkheads (H1 + H2 + H3)
    # Vertical plane (Z): positive beam moment in +dw/ds = +M_y
    rz_sup, wz_m, thz_rad = _solve_3support_beam_plane(
        xs, ks, spec.rail_e_pa * spec.rail_iy_m4,
        [fz_h1_app, fz_h2_app, fz_h3_app],
        [my_h1_app, my_h2_app, 0.0],
    )
    # Lateral plane (Y): positive beam moment in +dw_y/ds = -M_z
    ry_sup, wy_m, thy_rad = _solve_3support_beam_plane(
        xs, ks, spec.rail_e_pa * spec.rail_iz_m4,
        [fy_h1_app, fy_h2_app, fy_h3_app],
        [-mz_h1_app, -mz_h2_app, 0.0],
    )

    # Verify exact equilibrium residual (< 1e-6!)
    eq_fz_err = abs(float(np.sum(rz_sup)) - fz_tot)
    eq_my_err = abs(float(L12 * rz_sup[1] + L13 * rz_sup[2]) - my_tot_at_h1)

    r_rad_stations = [math.hypot(float(rz_sup[i]), float(ry_sup[i])) for i in range(3)]
    max_rock_c3_deg = max(
        math.degrees(math.hypot(float(thz_rad[i]), float(thy_rad[i]))) for i in range(3)
    )

    # Motor shaft residual non-axial loads in V4.4-C3:
    # (a) Pure 3-point hinge WITHOUT jaw coupling (even if rigid shaft still mounted on motor, H2/H3 carry overturning!)
    #     Residual local bending slope moment at H1 shaft stub = motor_k_theta * theta_H1
    m_nonax_3pt_rigid = spec.motor_k_theta_nm_rad * math.hypot(float(thz_rad[0]), float(thy_rad[0]))
    f_rad_3pt_rigid = r_rad_stations[0]
    p_eq_3pt_rigid = f_rad_3pt_rigid + m_nonax_3pt_rigid / spec.motor_bearing_span_m

    # (b) Full V4.4-C3 WITH H1 outboard pillow-block bearing + flexible elastomer jaw/Oldham torsional coupling!
    m_nonax_c3_coupled = spec.coupling_mom_leak * m_nonax_3pt_rigid
    f_rad_c3_coupled = spec.coupling_rad_leak * r_rad_stations[0]
    p_eq_c3_coupled = f_rad_c3_coupled + m_nonax_c3_coupled / spec.motor_bearing_span_m

    mom_reduction_rigid_pct = 100.0 * (1.0 - m_nonax_3pt_rigid / max(m_nonax_base, 1e-6))
    mom_reduction_coupled_pct = 100.0 * (1.0 - m_nonax_c3_coupled / max(m_nonax_base, 1e-6))
    peq_reduction_coupled_pct = 100.0 * (1.0 - p_eq_c3_coupled / max(p_eq_motor_base, 1e-6))
    l10_life_gain_rigid = (p_eq_motor_base / max(p_eq_3pt_rigid, 1e-3)) ** 3
    l10_life_gain_coupled = (p_eq_motor_base / max(p_eq_c3_coupled, 1e-3)) ** 3

    station_reports = []
    min_sf_all_lugs = 99.9
    for idx, st in enumerate(spec.stations):
        sf_d = _eval_clevis_lug_sf(st, r_rad_stations[idx], spec)
        min_sf_all_lugs = min(min_sf_all_lugs, sf_d["min_sf"])
        pt_t = (st.x_torso_m, st.y_torso_m, st.z_torso_m)
        station_reports.append({
            "station_id": st.station_id,
            "name": st.name,
            "xi_root": st.xi_root,
            "pos_torso_m": [round(v, 5) for v in pt_t],
            "pos_o_boom_mm": datum.torso_to_datum_mm(pt_t) if datum is not None else None,
            "bearing_code": st.bearing_code,
            "pin_od_mm": st.pin_od_mm,
            "reaction_fz_n": round(float(rz_sup[idx]), 2),
            "reaction_fy_n": round(float(ry_sup[idx]), 2),
            "reaction_rad_n": round(r_rad_stations[idx], 2),
            "deflection_mm": round(math.hypot(float(wz_m[idx]), float(wy_m[idx])) * 1000.0, 4),
            "slope_deg": round(math.degrees(math.hypot(float(thz_rad[idx]), float(thy_rad[idx]))), 4),
            "safety_factors": sf_d,
        })

    return {
        "coaxiality_error_mm": spec.coaxiality_error_mm(),
        "hinge_baseline_h1_h2_mm": round(L12 * 1000.0, 2),
        "hinge_baseline_h1_h3_mm": round(L13 * 1000.0, 2),
        "equilibrium_check": {
            "fz_residual_n": round(eq_fz_err, 6),
            "my_residual_nm": round(eq_my_err, 6),
        },
        "applied_wing_root_loads": {
            "axial_flap_torque_mx_nm": round(abs(mx_flap_tot), 2),
            "drag_thrust_fx_n": round(fx_tot, 2),
            "vertical_shear_fz_tot_n": round(fz_tot, 2),
            "lateral_shear_fy_tot_n": round(fy_tot, 2),
            "pitch_overturning_my_nm": round(my_tot_at_h1, 2),
            "yaw_overturning_mz_nm": round(mz_tot_at_h1, 2),
            "combined_nonaxial_moment_nm": round(m_nonax_base, 2),
        },
        "baseline_v44c2_cantilever_motor": {
            "motor_nonaxial_moment_nm": round(m_nonax_base, 2),
            "motor_radial_shear_n": round(f_rad_base, 2),
            "motor_internal_bearing_couple_n": round(f_overturn_brg_base, 1),
            "motor_equivalent_bearing_load_n": round(p_eq_motor_base, 1),
            "shaft_elastic_rock_deg": round(rock_deg_base, 3),
        },
        "upgraded_v44c3_3pt_rigid_shaft": {
            "motor_nonaxial_moment_nm": round(m_nonax_3pt_rigid, 3),
            "motor_radial_shear_n": round(f_rad_3pt_rigid, 1),
            "motor_equivalent_bearing_load_n": round(p_eq_3pt_rigid, 1),
            "nonaxial_moment_reduction_pct": round(mom_reduction_rigid_pct, 1),
            "bearing_l10_life_multiplier": round(min(l10_life_gain_rigid, 9999.0), 1),
            "shaft_elastic_rock_deg": round(max_rock_c3_deg, 4),
        },
        "upgraded_v44c3_3pt_with_jaw_coupling": {
            "motor_nonaxial_moment_nm": round(m_nonax_c3_coupled, 4),
            "motor_radial_shear_n": round(f_rad_c3_coupled, 2),
            "motor_equivalent_bearing_load_n": round(p_eq_c3_coupled, 2),
            "nonaxial_moment_reduction_pct": round(mom_reduction_coupled_pct, 2),
            "bearing_peq_reduction_pct": round(peq_reduction_coupled_pct, 2),
            "bearing_l10_life_multiplier": round(min(l10_life_gain_coupled, 99999.0), 1),
            "shaft_elastic_rock_deg": round(max_rock_c3_deg, 4),
        },
        "min_sf_all_hinge_lugs_and_bearings": round(min_sf_all_lugs, 2),
        "stations": station_reports,
    }
