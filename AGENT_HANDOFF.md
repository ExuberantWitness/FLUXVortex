# FLUXVortex V4.4-C3 & PoF `fi2027` — AI Agent Continuation Handoff (`AGENT_HANDOFF.md`)

> **Date**: 2026-12-04  
> **Project**: FLUXVortex — Multi-Fidelity Unsteady Aeroelastic Digital Twin & V4.4-C3 3-Point Coaxial Hinge 36-DOF Bipedal Ornithopter  
> **GitHub Repository**: `https://github.com/ExuberantWitness/FLUXVortex`  
> **Active Branch**: `run/q16-lev-tev-pc-fsi-20260821`  
> **Active Research Roadmap (*Physics of Fluids* `fi2027` Special Topic)**: [`paper/POF_FI2027_DEVELOPMENT_PLAN.md`](paper/POF_FI2027_DEVELOPMENT_PLAN.md) (**WP1–WP5, 8-Week Sprint**)  
> **Companion Engineering Spec**: [`HANDOFF.md`](HANDOFF.md) (full V4.4-C3 + V4.3 BOM, `O_boom` coordinates, and embedded figures)  

This document is written specifically so a **successor AI agent** can resume development immediately with full physical context, zero guesswork, zero regression on frozen user decisions, and direct execution into the *Physics of Fluids* `fi2027` work packages (**WP1–WP5**).

---

## 0. Latest Verified Baseline: V4.4-C3 (2026-12-04)

- **Architecture**: `make_v44_coplanar30_cloudowl_wing()` + `make_v44_c3_coaxial_hinge_spec()` (`src/fluxvortex/kernel/hinge_line.py`)
  - **Wing**: Commercial-grade T300 telescopic straight main spar (`Ø18×14 → Ø14×10 → Ø10×8 mm`, **zero custom bushings**) symmetric about wing horizontal mid-plane at `30 mm` (`8.2%c`), upper-skin protrusion = `0 mm` (`2.69 mm` 2D normal clearance), oblique rear spar (`Ø10×8 → Ø8×6`, `68%c → η=0.90`), `Ø1.5 mm` LE rod, 9 graded `X-CCF` ribs (solid web on outboard tip ribs).
  - **3-Point Coaxial Flapping Hinge (`0.000 mm` coaxiality error along `Y=±35.0, Z=+48.0 mm`)**:
    - `H1 @ O_boom X=-160.0 mm`: `6802-2RS` (`Ø15×24×5`) external pillow block + `13 mm` flexible elastomer jaw coupling ahead of `F1` bulkhead.
    - `H2 @ O_boom X=-379.36 mm`: `608-2RS` (`Ø8×22×7`) + `Ø8 mm` Ti pin + `4.0 mm` 7075-T6 double-shear clevis lug on `F2` bulkhead.
    - `H3 @ O_boom X=-467.37 mm`: `625-2RS` (`Ø5×16×5`) + `Ø5 mm` Ti pin + `3.0 mm` clevis lug on `F3` bulkhead.
  - **3D Zero-Collision Fuselage Packaging (`O_boom` datum, `MTOW = 4.217 kg`, Zero Ballast)**:
    - `2× LUMOS-P-60-30` at `(-113.0, ±35.0, +48.0) mm` (`+8.0 mm` L/R centerline gap, `+141.0 mm` behind gimbal, `+13.0 mm` coupling gap ahead of `H1`), `48V 222Wh` battery centered at `(-286.9, 0, +34.0) mm`, `FC+IMU` at `(-255.0, 0, +74.0) mm`, `VTX` in `F2–F3` bay at `(-423.4, 0, +36.0) mm`.
    - **3D VLM Stability**: `CL_α = 5.211`, `Cm_α = -1.317`, **`SM = 25.3% MAC`** (MuJoCo inertia tree `25.00% MAC`).
- **Verified Quantitative Metrics** (verbatim from `artifacts/experiment/20261202_v44_wing_30mm_coplanar/`):
  - **CAE Unit & Integration Tests**: `tests/test_ansys_cae_kernel.py` — **`8 passed`** (`~2.5 s`).
  - **`3.375g` Static 3D FEM**: `Min SF = 4.06` (`main=4.06`, `rear=4.27`, `Brazier=22.68`; even low-grade T300 `E1=60 GPa, σ_c=350 MPa` gives `SF=3.42`); tip twist = **`+4.97°`** (elastic-axis shift `36%c → 8.2%c` flips passive twist polarity vs V4.3 `-7.91°` — key WP1 fluid-physics discovery!).
  - **`3.375g` Static Hinge Isolation**: Motor non-axial moment **`9.89 → 0.29 N·m (-97.1% rigid) / 0.0058 N·m (-99.94% coupled)`**, shaft elastic rock `0.833° → 0.0244°` (`34×` stiffer), static `Min SF = 33.16`.
  - **500 Hz Live 10-Scenario RL (`755,323` PPO steps + 8-gen CEM)**: **`9/10 Strict PASS`**, `9/10 Zero-Crash`, `9/10 Tail-First`, **`0` wingtip/gimbal strikes** across all 10 scenarios (passing-9 `Wingtip Z = +0.358..+0.513 m`, `Gimbal Z = +0.141..+0.290 m`; only `#4 Tailwind +1.2 m/s` remains for WP3 `10/10` polish).
  - **500 Hz Live Structural & Hinge Audit**: 18-Rib Worst-of-10 `Min SF = 2.92` (`2.96..3.05` passing-9, fatigue `≥ 8.25×10⁶ h`); 500 Hz Hinge Worst-of-10 motor non-axial moment **`55.20 → 4.44 N·m (-92.0% rigid) / 0.089 N·m (-99.84% coupled)`**, **`Min Lug/Brg SF = 4.13`** (`4.13..4.72`).
  - **Cruise Torque & Endurance (`k=4.5 N·m/rad, q_eq=-35°`)**: `12.80–13.88 N·m RMS / 27.33–28.50 N·m Peak`, analytical `11 m/s` practical endurance `66.7 min` (ideal `85.5 min`), 36-DOF full-mission `50.8 min` (`222.7 W`).
- **Curated V4.4-C3 Code & Deliverables**:
  - Kernel: `src/fluxvortex/kernel/{hinge_line.py, structural_model.py, space_frame_3d.py, rib_frame_2d.py, materials.py, __init__.py}`
  - Scripts: `platform/codesign/{audit_v44_coplanar30_codesign.py, v44_coplanar30_env.py, train_v44_coplanar30_rl.py, render_v44_coplanar30_filament.py, export_v44_c2_wing_step.py, build_v44_c2_threejs_viewer.py, build_v44_full_aircraft_threejs_and_bom.py}`
  - Artifacts: `artifacts/experiment/20261202_v44_wing_30mm_coplanar/` (`.pt`, `.npy`, `.xml`, `.json`, `.png`, AP214 `.stp`, offline Three.js `.html`, Filament PBR `.mp4`, `v44_sim_meshes/`).

---

## 1. Environment, Toolchain & Hard Guardrails

### 1.1 Verified Runtime
- **Python Stack**: `Python 3.11+`, `mujoco >= 4.0.1` (Google Filament PBR OpenGL backend), `torch`, `warp-lang >= 1.14`, `numpy`, `matplotlib`, `pillow`, `pytest`.
- **10-Second Health Check (run on Turn 1)**:
  ```bash
  PYTHONPATH=src pytest -p no:launch_testing tests/test_ansys_cae_kernel.py -v
  # Expected: 8 passed in ~1.5-3.0s
  ```

### 1.2 Hard Safety & Quality Guardrails (NEVER VIOLATE)
1. **NEVER touch, stop, or restart any background `llama-server`** running on the host GPU.
2. **ZERO fabricated numbers**: Every mass, inertia, safety factor, coordinate, torque, and pass rate must come directly from executed code (`fluxvortex.kernel` or MuJoCo 4.0.1).
3. **Always visually inspect generated PNGs/renders** before reporting completion (check label overlaps, missing glyphs, margins, and geometry fidelity).
4. **Always pass `-p no:launch_testing`** to `pytest` on hosts with ROS 2 installed (avoids global plugin import collisions).
5. **Respect `.gitignore` when pushing deliverables**: `.gitignore` ignores `*.mp4` and `artifacts/**/*.json` by default. Use `git add -f <explicit-file>` only for curated deliverables referenced in docs; NEVER run `git add -A`.

---

## 2. Frozen User Engineering Decisions (DO NOT REVERT)

The user has explicitly reviewed and locked the following hardware & modeling architecture. Do **not** revert these unless the user asks:

1. **Global Datum Origin (`O_boom`)**:
   - Origin `(0.0, 0.0, 0.0) mm` = **Foremost tip of the fuselage central carbon spine boom** (`x_torso = +160.0, y_torso = 0.0, z_torso = -46.0 mm`).
   - Right-handed aerospace axes: `+X` forward (nose), `+Y` left wing (port), `+Z` upward (dorsal).
   - Transform: `(X, Y, Z)_O_boom = (x_torso - 160.0, y_torso, z_torso + 46.0) mm`.
2. **Wing Airfoil & Zero-Protrusion Rule**:
   - **100% pure Eppler E378** single-surface avian airfoil (max relative camber `8.0%c` at `36%c`), Cloud-Owl Fig. 7 planform (`active_span = 2262 mm`, `total_span = 2332 mm`, `S = 0.778 m²`, `c_root = 366.7 mm`, `c_tip = 119.9 mm`, `MAC = 351.8 mm`).
   - **ALL carbon spars MUST stay strictly underneath the E378 upper skin (`check_upper_surface_clearance()["all_clear_under_upper_skin"] == True`, 0 mm upper protrusion)**.
3. **V4.3 4-Spar + Graded-Mylar Wing Architecture (`make_v43_le_opt_cloudowl_wing()`)**:
   - **Spar 1 (`main_spar`, `36%c`)**: Straight stepped T700 CFRP tube `Ø20×18` (`η=0..0.384`) → `Ø12×10` (`0.384..0.90`) → `Ø8×6` (`0.90..0.96`), coaxially driven by `LUMOS-P-60-30`.
   - **Spar 2 (`oblique_rear_spar`, `76%c → 36%c`)**: Stepped T700 CFRP tube `Ø10×8` (`0..0.50`) → `Ø8×6` (`0.50..0.90`), **physically joined into `main_spar` at `η = 0.90`** via molded X-CCF gusset (closed 3D triangulated A-frame dual load path, `-55.1%` root torsion).
   - **Spar 3 (`le_carbon_tube`, `0%c`)**: Hollow `Ø3.0×2.0 mm` T700 tube (`η = 0.04..0.96`), curved along Cloud-Owl LE (`R = 1.5 mm` matches E378 LE radius; 20% lighter & +48% stiffer than `Ø2.5` solid rod).
   - **Spar 4 (`nose_stringer_18c`, `18%c`)**: Hollow `Ø3.0×2.0 mm` T700 tube (`η = 0.04..0.90`), splits the `132 mm` `0..36%c` nose bay into two `66 mm` high-curvature arcs under the E378 suction peak.
   - **Skin**: Spanwise-graded PET/Mylar over `0..36%c` (**`75 µm` inboard `0..55%`**, **`50 µm` outboard `55..96%`**) + **`Icarex PC31` (`31 g/m²`)** over `36..100%c` (flexible billowing TE `69..100%c`).
   - **Ribs**: 18 hollowed Warren-truss `FibreSeek X-CCF` ribs (`9/wing` at `η = [0.04, 0.16, 0.28, 0.40, 0.52, 0.64, 0.76, 0.87, 0.96]`).
   - **Rejected Alternatives**: User explicitly **rejected** Bambu PLA-Aero (`HDT = 53–54°C` outdoor warp risk) and ASA-Aero closed D-boxes / hybrid 1-wall closed boxes (`+117–274 g` too heavy; full-span closed D-box increases outboard `GJ` by `+166%` and kills passive downstroke pronation thrust).
4. **Main Wing Unloading Spring**:
   - **Confirmed**: Natural latex tubing / high-resilience rubber band (`3× Ø6×3 mm`/wing, `k_eff = 0.55 N·m/rad` ventral unloading cord). User explicitly rejected 3D-printed TPU springs and pure direct drive.
5. **Empennage, Legs & Landing**:
   - Upswept rear carbon spine (`+100 mm` rise), flush zero-gap compact V-tail (`660 mm` projected span, `Γ = 40°`, `38%c` active ruddervators `±38°`).
   - 3-DOF reverse-knee legs (`Femur = 217.2 mm`, `Tibia = 252.7 mm`, `J288` roll + dual `LM-N-3806-25` pitch + `3.6 N·m/rad` knee tendon), 100% horizontal-aft cruise tuck.
   - **Tail-First Protective Landing**: Compliant tail skid at `(-940, 0, -49) mm` touches down first to protect the nose 3-axis gimbal at `(+85, 0, -4) mm`.
6. **Mass & CG Trim**:
   - `MTOW = 3.996 kg` (`1-wing = 254.8 g`, `2-wing = 509.7 g`, `+41.3 g` over V4.2).
   - `48 V 222 Wh` battery (`500 g`) sits at `(-209.1, 0, +34.0) mm` on sliding CG rail → Standing CG `(-214.6, 0.0, +41.6) mm`, Cruise-Tucked CG `(-216.9, 0.0, +13.1) mm`, 3D VLM **`SM = 25.4% MAC`**.
7. **Visualization Policy**:
   - Always render airframe 3-views / assemblies from **real-scale URDF + Binary STL meshes** in MuJoCo 4.0.1 Google Filament PBR (NOT crude Matplotlib stick figures). Detailed 1:1 2D engineering blueprints (like `v43_left_wing_planform_blueprint.png`) are for exact CAD/manufacturing dimensioning.

---

## 3. Verified Current Benchmarks (V4.1 → V4.2 → V4.3)

| Metric | V4.1 (`4.5%c` LE Spar) | V4.2 (`36%c` + Oblique Rear) | **V4.3 (Current HEAD: 4-Spar + Graded Mylar)** |
| :--- | :---: | :---: | :---: |
| **MTOW / 1-Wing Mass** | `3.95 kg` / `234 g` | `3.954 kg` / `234.2 g` | **`3.996 kg` / `254.8 g` (`+20.6 g`/wing)** |
| **Upper-Skin Clearance** | Protruded at LE | `≥ +1.0 mm` (0 protrusion) | **`≥ +0.2 mm` (0 protrusion across all 4 spars)** |
| **`0..36%c` Nose Pillowing (Cruise / Climb Peak)** | N/A (bluff LE) | `1.98 mm / 2.84 mm` | **`0.75 mm (-62%) / 1.16 mm (-59%)`** |
| **3D SpaceFrame Spar `Min SF` (`3.375g`)** | — | `4.26` (Brazier `7.93`) | **`3.96` (Main `3.96`, Rear `6.63`, LE `5.23`, 18%c `17.40`, Brazier `7.89`)** |
| **500 Hz 18-Rib Worst-of-10 `Min SF`** | `2.73` (`58.4 MPa`) | `3.65` | **`3.71` (`≥ 1.00 × 10⁷ h` Palmgren-Miner fatigue)** |
| **10-Scenario Strict PASS** | `8/10` | `8/10` | **`9/10` Strict PASS (`9/10` Zero-Crash, `9/9` Tail-First)** |
| **Full 10-Scenario Strikes (Tip / Gimbal)** | `0` | `0` | **`0` Strikes across ALL 10 scenarios** |
| **Nominal Clearances (Wingtip / Gimbal)** | `+0.369 / +0.163 m` | `+0.395 / +0.207 m` | **`+0.402 m / +0.179 m` (Passing-9 min: `+0.350 / +0.155 m`)** |
| **Nominal Cruise LUMOS Torque (RMS / Peak)** | `15.2 / 30.6 N·m` | `15.5 / 31.4 N·m` | **`15.8 / 31.9 N·m`** (`60 N·m` peak limit) |
| **Nominal Live FSI (Bend / Twist / Billow)** | `15.4° / 14.1° / 24.1°` | `13.6° / 12.7° / 22.7°` | **`13.4° / 10.5° / 21.4°`** |

---

## 4. Authoritative Code & Artifact Map

### 4.1 ANSYS-Style Modular CAE Kernel (`src/fluxvortex/kernel/`)
- `materials.py`: `MaterialCard`, `MaterialLibrary`, `DEFAULT_MATERIALS` (`T700_CFRP_Tube`, `FibreSeek_X_CCF`, `Bambu_PLA_Aero`, `Bambu_ASA_Aero`, `Icarex_PC31_Ripstop`, `Mylar_PET_75um`, `Mylar_PET_50um`, `Al7075_T6`).
- `geometry.py`: `DatumFrame`, `AirfoilModel`, `WingGeometryModel`, `VTailGeometryModel`.
- `structural_model.py`: `TubeSectionStep`, `SparSpec`, `RibStationSpec`, `WingStructureModel`, `make_v42_triangulated_cloudowl_wing()`, **`make_v43_le_opt_cloudowl_wing()`**.
- `space_frame_3d.py`: `SpaceFrame3DSolver` (6-DOF/node multi-spar FEM + rib ties + Tsai-Hill / Brazier / Euler).
- `rib_frame_2d.py`: `build_general_hollowed_rib_2d`, `RibFrame2DSolver`, `OnlineRibStressOperator` (500 Hz linear superposition), `rainflow_count_astm_e1049`, `palmgren_miner_fatigue`.
- `aero_vlm_3d.py`: `AeroVLM3DSolver` (3D Biot-Savart horseshoe VLM for arbitrary wing + articulated V-tail).
- `exporters.py`: `write_binary_stl`, `make_cylinder_between`, `make_box_mesh`, `make_sphere_mesh`, `extrude_2d_truss_rib_stl`, `generate_interactive_urdf_html`.
- Regression Tests: `tests/test_ansys_cae_kernel.py` (`6/6` passing).

### 4.2 V4.3 Co-Design, Simulation, RL & CAD Scripts (`platform/codesign/`)
- `v43_le_opt_env.py`: `DesignParamsV43`, `build_v43_wing_structure`, `compute_v43_segment_le_mass_deltas`, `build_mjcf_v43_le_opt_xml`, `WholeAircraftSystemV43` (36-DOF MuJoCo FSI + 500 Hz `OnlineRibStressOperator(v43)`).
- `train_v43_le_opt_rl.py`: 16-core CEM prior alignment + 14-core On-Policy PPO + 10-core Stage C 500 Hz 18-Rib Rainflow fatigue audit.
- `render_v43_le_opt_filament.py`: MuJoCo 4.0.1 Google Filament PBR renderer (`1280×720 50 FPS` full-mission HUD video + `0.25×` slow-mo + 4-panel macro + 8-frame storyboard).
- `build_v43_urdf_and_audit.py`: V4.3 URDF/STL export, MuJoCo load check, 4-spar FEM & Pareto audit PNG.
- `build_v43_bom_and_3view.py`: Authoritative `O_boom` BOM JSON + real-scale Filament PBR 3-View & Isometric blueprint + interactive Three.js HTML viewer.
- `plot_v43_single_wing_planform.py`: 1:1 equal-aspect Left-Wing engineering planform blueprint + E378 airfoil section.

### 4.3 Verified V4.3 Deliverables (`artifacts/experiment/20261130_v43_le_opt_rl/`)
- Trained Policy & Prior: `avian_v43_le_opt_ppo.pt`, `v43_cem_prior.npy`, `bipedal_ornithopter_v43_le_opt.xml`
- Data & Specs: `v43_boom_datum_coordinates_and_bom.json`, `v43_le_opt_audit_summary.json`, `v43_rl_mission_grandslam_summary.json`
- Visuals & Blueprints: `v43_real_urdf_3view_and_iso.png`, `v43_left_wing_planform_blueprint.png`, `v43_le_opt_pareto_and_4spar_audit.png`, `v43_rl_mission_grandslam_dashboard.png`, `v43_fsi_and_4spar_wing_4panel.png`, `mission_v43_storyboard_8frames_filament.png`, `v43_full_mission_hud_check.png`
- Videos: `full_mission_v43_le_opt_filament_hd.mp4` (`9.1 MB`), `v43_le_opt_fsi_slowmo_hd.mp4` (`4.8 MB`)
- CAD / URDF: `urdf/v43_cloudowl_le_opt.urdf`, `urdf/v43_urdf_3d_viewer.html`, `urdf/meshes/`, `urdf/meshes_full/`, `v43_sim_meshes/`

---

## 5. Prioritized Backlog for Next Agent (*Physics of Fluids* `fi2027` Sprint)

> **Full Executable Roadmap**: Follow [`paper/POF_FI2027_DEVELOPMENT_PLAN.md`](paper/POF_FI2027_DEVELOPMENT_PLAN.md) (**WP1 → WP5**) in order!

### P0 — WP1: GPU `V5M-LEV` + `Q16-ANCF` Unsteady Vortex Physics (`V4.3 36%c` vs `V4.4-C3 8.2%c`)
- Quantify the 3D LEV/TEV wake, elastic-axis twist polarity flip (`-7.91°` vs `+4.97°`), $(\xi_{\mathrm{ea}}, \mathrm{Ca}, \mathrm{St})$ aeroelastic efficiency map, spatial-temporal grid convergence, and cycle/phase error ledger against 500 Hz MuJoCo FSI (`platform/pof_fi2027/wp1_fluid_physics/`).

### P1 — WP3: Residual Aeroelastic Calibration + Solve Scenario #4 (`Tailwind +1.2 m/s`) → `10/10` Grand Slam
- Fit a compact physics-informed `V5M-LEV → MuJoCo` unsteady residual correction layer (`< 30 µs/step`), and run targeted warm-start PPO from `avian_v44_coplanar30_ppo.pt` with airspeed-compensated Phase 1/3 liftoff/climb guards to lift V4.4-C3 from `9/10` to `10/10 Strict PASS` (and clean up minor `"V4.4-C2"` text strings in dashboard/CAD figure titles).

### P2 — WP2: Formalized PV-CaCP Engine & 4-Baseline Controlled Benchmark (`FLUX-CoDesign-6`)
- Execute controlled `4 baselines × 6 tasks × 5 seeds` (`CMA-ES/BO`, `Open-Loop LLM`, `Decoupled Morph-Only`, `Closed-Loop PV-CaCP`) under identical simulation budgets to produce publication-grade convergence, Pareto hypervolume, and topological discovery statistics (`platform/pof_fi2027/wp2_pvcacp_benchmark/`).

### P3 — WP4 & WP5: AIP `revtex4-2` (`aip,pof`) Manuscript, Vector Figures & Zenodo/GitHub Release
- Restructure `paper/fluxvortex_alphaxiv.tex` into `paper/pof_fi2027_manuscript.tex` (70% unsteady fluid physics + PV-CaCP benchmarks, 30% end-to-end `V4.2→V4.4-C3` co-design case study + Supplementary Material), verify every paper number programmatically against JSONs, and tag `v5.0-pof-fi2027-submission`.

---

## 6. Critical Codebase & Physics Gotchas (Save Hours!)

1. **MuJoCo `d.cfrc_int[bid]` Reference Point (CRITICAL for 500 Hz Hinge Telemetry!)**: MuJoCo's `mj_rnePostConstraint` expresses `d.cfrc_int[bid]` about the **root body subtree CoM (`d.subtree_com[self.id_torso]`)**, NOT about `d.subtree_com[bid]`. Always shift moments by `r = d.subtree_com[self.id_torso] - d.xpos[bid]` (`M_joint = M_cfrc + r × F_cfrc`), as verified in `v44_coplanar30_env.py:_update_online_hinge_loads()`.
2. **Outer-Wing Passive Pronation Twist (`GJ`)**: Never stiffen outboard (`η > 0.55`) torsional `GJ` significantly. We empirically proved in 36-DOF FSI that increasing outboard `GJ` by `+166%` (closed D-box) halves twist (`12.7° → 6.4°`) and causes takeoff climb stall.
3. **Aero Center Transfer Wrench Sync**: In `v42_triangulated_env.py:_compute_and_apply_aero` / `v44_coplanar30_env.py`, `x_sp_loc = float(self.model.body_ipos[bid, 0])` MUST dynamically read `body_ipos`! Hardcoding `-0.02 * cm_seg` when wing segment CoM moves creates a `9 mm` moment-arm bug that breaks climb trim.
4. **MJCF Torso/Contact Parity**: `v44_coplanar30_env.py` MUST maintain calibrated torso inertia, contact bitmasks (`contype/conaffinity`), runway height (`z = +0.001 m`), and `tailskid_pad` compliance (`solref="0.055 1.5"`).
5. **MuJoCo 4.0.1 API**: Use `d.M` (not `d.qM`) and `mujoco.mj_fullM(m, d, dst)` (3rd arg is `dst`, NOT `d.M`).
6. **Fatigue Helper Signature**: `fxk.palmgren_miner_fatigue(signed_sigma_mpa, mat, mission_s=dur_s)` calls `rainflow_count_astm_e1049()` internally and returns `safe_flight_hours_to_D1`. Do NOT pre-pass rainflow cycles into it.
7. **Curved Spar `local_xi_at()`**: `SparSpec.local_xi_at()` checks `if not self.use_straight_x_line:` and returns interpolated `(1-u)*xi_start + u*xi_end`. Keep `use_straight_x_line=False` for curved LE/nose tubes following the Cloud-Owl planform.
8. **Matplotlib CJK Font**: Default `DejaVu Sans` lacks CJK glyphs; use crisp English titles/annotations on Matplotlib figures to avoid `□□` missing-glyph boxes.
9. **Git Hygiene**: `artifacts/**/*.json` and `*.mp4` are ignored by `.gitignore`. Stage curated deliverables explicitly with `git add -f`; NEVER run `git add -A`.

---

## 7. Quick-Start Reproduction Commands

```bash
# 1. Verify ANSYS CAE kernel (V4.2 + V4.3 + V4.4-C3 3-Point Coaxial Hinge -> 8 passed)
PYTHONPATH=src pytest -p no:launch_testing tests/test_ansys_cae_kernel.py -v

# 2. Rebuild V4.4-C3 whole-aircraft co-design, hinge isolation & endurance audit
PYTHONPATH=src python platform/codesign/audit_v44_coplanar30_codesign.py

# 3. Re-export V4.4-C3 AP214 .stp CAD + offline wing & full-aircraft Three.js viewers + BOM
PYTHONPATH=src python platform/codesign/export_v44_c2_wing_step.py
PYTHONPATH=src python platform/codesign/build_v44_c2_threejs_viewer.py
PYTHONPATH=src python platform/codesign/build_v44_full_aircraft_threejs_and_bom.py

# 4. Re-render V4.4-C3 Filament PBR HD mission video, 0.25x slow-mo & showcases
PYTHONPATH=src python platform/codesign/render_v44_coplanar30_filament.py

# 5. Polish V4.4-C3 10-scenario RL training (uses cached v44_cem_prior.npy!)
PYTHONPATH=src python platform/codesign/train_v44_coplanar30_rl.py
```
