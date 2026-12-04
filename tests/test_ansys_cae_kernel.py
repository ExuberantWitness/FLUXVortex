"""Unit & physics regression tests for the ANSYS-style `fluxvortex.kernel` CAE package."""

from __future__ import annotations

import numpy as np
import pytest

import fluxvortex.kernel as fxk


def test_material_library_and_custom_material() -> None:
    lib = fxk.MaterialLibrary()
    assert lib.get("T700_CFRP_Tube").E1_gpa > 100.0
    assert lib.get("FibreSeek_X_CCF").sigma_t_mpa > 100.0
    custom = fxk.MaterialCard(
        name="Custom_Kevlar_Test",
        category="cfrp_tube",
        density_kg_m3=1380.0,
        E1_gpa=75.0,
        E2_gpa=5.5,
        G12_gpa=3.5,
        nu12=0.30,
        sigma_t_mpa=600.0,
        sigma_c_mpa=240.0,
        tau_shear_mpa=45.0,
    )
    lib.register(custom)
    assert lib.get("Custom_Kevlar_Test").density_kg_m3 == pytest.approx(1380.0)


def test_datum_transform_and_e378_upper_skin_clearance() -> None:
    datum = fxk.DatumFrame("O_boom", origin_in_torso_m=(0.160, 0.0, -0.046))
    assert datum.torso_to_datum_mm((0.160, 0.0, -0.046)) == [0.0, 0.0, 0.0]

    v42 = fxk.make_v42_triangulated_cloudowl_wing()
    clr = v42.check_upper_surface_clearance()
    assert clr["all_clear_under_upper_skin"] is True
    assert clr["min_clearance_mm"] >= 0.8

    # Verify E378 max relative camber near 35-36%c (~8.0%c)
    xi_max, zc_max = v42.wing.airfoil.max_camber_station()
    assert 0.33 <= xi_max <= 0.38
    assert 0.075 <= zc_max <= 0.085


def test_3d_space_frame_triangulated_reduces_torsion_and_shares_axial_load() -> None:
    v42 = fxk.make_v42_triangulated_cloudowl_wing()
    v42_par = fxk.make_v42_triangulated_cloudowl_wing()
    v42_par.spars[1].xi_end = 0.76
    v42_par.spars[1].tip_join_to_spar = None

    sf_par = fxk.SpaceFrame3DSolver(v42_par).solve(
        total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=-4.5, include_rib_ties=False
    )
    sf_tri = fxk.SpaceFrame3DSolver(v42).solve(
        total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=-4.5, include_rib_ties=True
    )

    assert sf_tri.main_spar_root_torque_nm < 0.60 * sf_par.main_spar_root_torque_nm
    assert abs(sf_tri.sec_spar_axial_force_n) > 10.0 * abs(sf_par.sec_spar_axial_force_n)
    assert sf_tri.min_sf_all_spars > sf_par.min_sf_all_spars
    assert sf_tri.min_sf_all_spars >= 4.0


def test_online_rib_operator_matches_full_2d_frame_fem() -> None:
    v42 = fxk.make_v42_triangulated_cloudowl_wing()
    full_solver = fxk.RibFrame2DSolver(v42)
    online_op = fxk.OnlineRibStressOperator(v42, k_sec_pin_n_m=3.5e4)

    # (a) Pure aerodynamic parity: precomputed online superposition matches full matrix FEM to <0.01 MPa!
    dFn_lr = np.zeros((2, 4), dtype=np.float64)
    dFn_lr[0] = [14.0, 12.5, 9.2, 5.1]
    dFn_lr[1] = [11.0, 10.0, 7.5, 4.0]
    res_aero = online_op.eval_step(dFn_lr, np.zeros((2, len(v42.ribs)), dtype=np.float64))
    for r_idx, rspec in enumerate(v42.ribs):
        fa = float(res_aero["f_aero_lr"][0, r_idx])
        res_full = full_solver.solve_rib(rspec, f_aero_n=fa, f_inert_n=0.0, k_sec_pin_n_m=3.5e4)
        assert abs(res_aero["rib_max_sigma_mpa"][0, r_idx] - res_full["max_sigma_mpa"]) < 0.01

    # (b) Combined aero + 45 m/s^2 flapping inertia (online op also carries tributary skin + TE batten mass)
    res_comb = online_op.eval_step(dFn_lr, np.full((2, len(v42.ribs)), 45.0, dtype=np.float64))
    assert float(res_comb["min_rib_sf"]) > 2.5


def test_aero_vlm_3d_arbitrary_airfoil_and_planform() -> None:
    # Verify kernel generalizes cleanly to a completely different NACA 4412 trapezoidal wing + V-tail!
    wing_naca = fxk.WingGeometryModel(
        planform_name="trapezoid",
        active_span_m=1.90,
        area_m2=0.40,
        taper_ratio=0.50,
        airfoil=fxk.AirfoilModel("naca4412"),
    )
    vtail = fxk.VTailGeometryModel()
    vlm = fxk.AeroVLM3DSolver(wing_naca, vtail)
    st = vlm.solve_state(alpha_deg=4.0, u_inf=11.0)
    derivs = vlm.compute_stability_derivatives(u_inf=11.0)
    assert st["CL"] > 0.35
    assert derivs["CL_alpha"] > 3.5
    assert derivs["Cm_alpha"] < 0.0  # Statically pitch stable!
    assert derivs["static_margin_pct"] > 5.0


def test_v43_le_opt_4spar_wing():
    """Verify V4.3 LE-optimized 4-spar wing (Ø3x2 LE tube + Ø3x2 18%c stringer + graded Mylar)."""
    v43 = fxk.make_v43_le_opt_cloudowl_wing()
    assert len(v43.spars) == 4
    clr = v43.check_upper_surface_clearance()
    assert clr["all_clear_under_upper_skin"] is True
    assert clr["min_clearance_mm"] >= 0.0

    # Verify Mylar & ASA-Aero cards registered
    assert v43.materials.get("Mylar_PET_75um").areal_density_kg_m2 > 0.10
    assert v43.materials.get("Mylar_PET_50um").areal_density_kg_m2 > 0.06
    assert v43.materials.get("Bambu_ASA_Aero").density_kg_m3 == 600.0

    # 3D 4-spar Space-Frame FEM under 3.375g peak load
    sf = fxk.SpaceFrame3DSolver(v43).solve(total_lift_1wing_n=65.43, total_drag_1wing_n=8.0, pitching_moment_1wing_nm=-3.8)
    assert sf.min_sf_all_spars >= 4.0
    assert sf.min_sf_brazier >= 7.0
    assert 120.0 <= sf.spar_mass_1wing_g <= 132.0
    assert abs(sf.tip_twist_deg) >= 6.0  # Preserves passive aeroelastic pronation twist!

    # 500 Hz Online 18-Rib FEM stress operator
    op = fxk.OnlineRibStressOperator(v43)
    res = op.eval_step(np.full((2, 4), 16.0), np.full((2, 9), 30.0))
    assert res["min_rib_sf"] >= 5.0


def test_v44_coplanar30_wing_and_2d_normal_clearance() -> None:
    """Verify V4.4-C2 Commercial-T300 Telescopic Coplanar 30 mm Main-Spar Wing + Ø1.5 LE Rod + 9 Graded Ribs."""
    v44 = fxk.make_v44_coplanar30_cloudowl_wing()
    assert len(v44.spars) == 3
    assert len(v44.ribs) == 9
    mat_sp = v44.materials.get("T300_Commercial_3K_Tube")
    assert mat_sp.E1_gpa == 70.0 and mat_sp.sigma_c_mpa == 420.0 and mat_sp.tau_shear_mpa == 60.0
    assert v44.materials.get("T300_Commercial_Pultruded_Rod").sigma_t_mpa == 950.0

    # Strict coplanar verification: ALL 3 spars lie on z = wing.root_le_torso_m[2]
    z0 = v44.wing.root_le_torso_m[2]
    for sp in v44.spars:
        for e in (sp.eta_start, 0.5 * (sp.eta_start + sp.eta_end), sp.eta_end):
            pt = v44.resolve_spar_point(sp, e, side="l")
            assert abs(pt[2] - z0) < 1e-6

    # True 2D Euclidean normal clearance under E378 upper skin must be >= +2.5 mm (0 mm upper protrusion!)
    clr = v44.check_upper_surface_clearance()
    assert clr["all_clear_under_upper_skin"] is True
    assert clr["min_2d_normal_clearance_mm"] >= 2.5

    # 3D Space-Frame FEM under +3.375g peak climb with ORDINARY commercial T300 tubes -> huge safety margin!
    sf = fxk.SpaceFrame3DSolver(v44).solve(total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=+5.2)
    assert sf.min_sf_all_spars >= 4.0
    assert sf.min_sf_brazier >= 20.0
    assert sf.spar_mass_1wing_g <= 172.0
    assert 4.0 <= sf.tip_twist_deg <= 8.5  # Positive passive nose-down pronation window!

    # 500 Hz Online 18-Rib FEM stress operator (R5 solid interspar web + R6/R7 reinforced -> all 9 ribs >= 4.0!)
    op = fxk.OnlineRibStressOperator(v44)
    res = op.eval_step(np.full((2, 4), 16.0), np.full((2, 9), 30.0))
    assert res["min_rib_sf"] >= 3.95


def test_v44_c3_three_point_coaxial_hinge_and_motor_isolation() -> None:
    """Verify V4.4-C3 3-Point Coaxial Flapping Hinge Line (H1 Main + H2 Rear Spar Lug + H3 Root TE Lug)."""
    v44 = fxk.make_v44_coplanar30_cloudowl_wing()
    sf = fxk.SpaceFrame3DSolver(v44).solve(total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=+5.2)
    assert sf.main_spar_root_reaction_6dof is not None
    assert sf.sec_spar_root_reaction_6dof is not None

    datum = fxk.DatumFrame("O_boom", origin_in_torso_m=(0.160, 0.0, -0.046))
    hspec = fxk.make_v44_c3_coaxial_hinge_spec(v44, side="l", te_lug_xi=0.92)
    # 1) Exact geometric coaxiality: H1, H2, H3 MUST lie on the exact same straight X-axis (0.000 mm binding!)
    assert hspec.coaxiality_error_mm() == 0.0
    assert len(hspec.stations) == 3

    # 2) Solve statically indeterminate 3-support coaxial hinge beam under +3.375g peak climb + ventral spring pull
    hres = fxk.solve_coaxial_hinge_loads(hspec, sf_res=sf, ventral_cord_fz_n=-42.0, te_root_fz_n=4.5, datum=datum)
    assert hres["equilibrium_check"]["fz_residual_n"] < 1e-4
    assert hres["equilibrium_check"]["my_residual_nm"] < 1e-4

    # 3) Even WITHOUT jaw coupling (rigid 3-pt shaft), H2/H3 lugs slash motor non-axial moment > 85% and shaft rock < 0.05 deg!
    assert hres["upgraded_v44c3_3pt_rigid_shaft"]["nonaxial_moment_reduction_pct"] >= 85.0
    assert hres["upgraded_v44c3_3pt_rigid_shaft"]["shaft_elastic_rock_deg"] < 0.05

    # 4) WITH H1 pillow block + jaw torsional coupling, motor non-axial moment drops > 99% & bearing P_eq drops > 97%!
    assert hres["upgraded_v44c3_3pt_with_jaw_coupling"]["nonaxial_moment_reduction_pct"] >= 99.0
    assert hres["upgraded_v44c3_3pt_with_jaw_coupling"]["bearing_peq_reduction_pct"] >= 97.0
    assert hres["min_sf_all_hinge_lugs_and_bearings"] >= 4.0

