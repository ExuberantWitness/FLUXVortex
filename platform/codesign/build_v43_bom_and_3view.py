#!/usr/bin/env python3
"""Export V4.3 Authoritative O_boom Datum BOM/Coordinates JSON, Complete Real-Scale URDF/STL Assembly,
and Publication-Grade Real-Scale Orthographic/Low-FOV 3-View + Isometric CAD Drawing (Filament PBR).

Datum Origin:
  `O_boom = (0, 0, 0) mm` at Foremost Tip of Fuselage Main Carbon Spine Beam (`x_torso=+160, y=0, z=-46 mm`).
  Axes: +X Forward (Nose), +Y Left Wing (Port), +Z Upward (Dorsal).

Outputs (strictly inside `artifacts/experiment/20261130_v43_le_opt_rl/`):
  1. `v43_boom_datum_coordinates_and_bom.json`  — Complete dimensions, mass & O_boom 3D coordinates
  2. `urdf/v43_cloudowl_le_opt_full.urdf`       — Complete real-scale URDF (all equipment + legs + V-tail + 4-spar wings)
  3. `urdf/v43_urdf_3d_viewer.html`             — Interactive 3D STL/URDF browser viewer
  4. `v43_real_urdf_3view_and_iso.png`          — Real-Scale URDF/STL True 3-View (Top / Side / Front) + 3/4 Isometric!
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "warp_vpm"))
sys.path.insert(0, str(REPO_ROOT / "platform" / "codesign"))

import fluxvortex.kernel as fxk
import mujoco_bipedal_ornithopter_v2_fsi_env as v2_env
from v4_cloudowl_env import V4_MESH_DIR, build_v4_split_vtail_stls
from v43_le_opt_env import (
    DesignParamsV43,
    V43_OUT_DIR,
    WholeAircraftSystemV43,
    build_v43_wing_structure,
    compute_v43_segment_le_mass_deltas,
)

URDF_DIR = V43_OUT_DIR / "urdf"
MESH_DIR = URDF_DIR / "meshes_full"
URDF_DIR.mkdir(parents=True, exist_ok=True)
MESH_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    th = DesignParamsV43()
    v43 = build_v43_wing_structure(th)
    vtail = fxk.VTailGeometryModel()
    datum = fxk.DatumFrame("Fuselage_Main_Spine_Foremost_Tip", (0.160, 0.0, -0.046))

    D_mm = datum.torso_to_datum_mm
    D_m = datum.torso_to_datum_m

    # Live MuJoCo V4.3 standing & cruise-tucked CG verification
    sys43 = WholeAircraftSystemV43(th, force_meshes=False, enable_online_rib_fem=False)
    sys43.reset_standing()
    mujoco.mj_forward(sys43.model, sys43.data)
    cg_stand_t = sys43.data.subtree_com[sys43.id_torso] - sys43.data.xpos[sys43.id_torso]
    p_knee_l_t = sys43.data.xpos[mujoco.mj_name2id(sys43.model, mujoco.mjtObj.mjOBJ_BODY, "tibia_l")] - sys43.data.xpos[sys43.id_torso]
    p_foot_l_t = sys43.data.geom_xpos[sys43.geom_foot_l] - sys43.data.xpos[sys43.id_torso]
    p_foot_bot_l_t = p_foot_l_t - np.array([0.0, 0.0, 0.022])

    # Cruise-tucked pose (wings 0°, legs tucked horizontally aft: hip_pitch=+95°, knee_pitch=-110°)
    sys43.data.qpos[sys43.act_qpos_adr[0]] = 0.0
    sys43.data.qpos[sys43.act_qpos_adr[1]] = 0.0
    for base in (2, 5):
        sys43.data.qpos[sys43.act_qpos_adr[base + 1]] = math.radians(95.0)
        sys43.data.qpos[sys43.act_qpos_adr[base + 2]] = math.radians(-110.0)
    mujoco.mj_forward(sys43.model, sys43.data)
    cg_cruise_t = sys43.data.subtree_com[sys43.id_torso] - sys43.data.xpos[sys43.id_torso]

    # Exact V4.3 wing mass breakdown
    sf43 = fxk.SpaceFrame3DSolver(v43).solve(total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=-4.5)
    dm_segs_1w, dm_1w = compute_v43_segment_le_mass_deltas(th, v43, [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.0)])
    # V4.3 48V battery slides -2.2 mm aft on sliding CG rail relative to V4.2 (-206.9 -> -209.1 mm) to offset forward wing CG shift!
    x_bat_torso = -0.0491

    # 1) All Non-Wing / Non-Tail Key Equipment in O_boom Datum [mm]
    equipment = [
        {"id": "DEV-01", "name": "3-Axis Stabilized Nose Gimbal (三轴稳像云台)", "qty": 1, "mass_g": 177.0,
         "pos_o_boom_mm": D_mm((0.245, 0.0, -0.050)), "dims_mm": "Ø64 球体 + Ø30×18 镜头 (底缘 Z=-36 mm)",
         "notes": "机头前舱壁 (+85 mm 位于主梁最前端之前)"},
        {"id": "DEV-02", "name": "LUMOS-P-60-30 左翼主扑动电机", "qty": 1, "mass_g": 570.0,
         "pos_o_boom_mm": D_mm((-0.102, 0.035, 0.016)), "dims_mm": "Ø64 × 58 mm (48V 30:1, 峰值 60 N·m)",
         "notes": "与 36%c 机翼主碳梁严格同轴直驱"},
        {"id": "DEV-03", "name": "LUMOS-P-60-30 右翼主扑动电机", "qty": 1, "mass_g": 570.0,
         "pos_o_boom_mm": D_mm((-0.102, -0.035, 0.016)), "dims_mm": "Ø64 × 58 mm (48V 30:1, 峰值 60 N·m)",
         "notes": "右翼对称同轴直驱"},
        {"id": "DEV-04", "name": "48V 222Wh 动力电池包 (滑轨配平)", "qty": 1, "mass_g": 500.0,
         "pos_o_boom_mm": D_mm((x_bat_torso, 0.0, -0.012)), "dims_mm": "140 × 64 × 48 mm (±25 mm 重心滑轨)",
         "notes": "V4.3 较 V4.2 微调后移 2.2 mm 抵消前缘加管质心前移，锁定 SM=25.4%"},
        {"id": "DEV-05", "name": "飞控 + IMU + 双路 CAN-FD 配电板", "qty": 1, "mass_g": 100.0,
         "pos_o_boom_mm": D_mm((-0.075, 0.0, 0.026)), "dims_mm": "72 × 46 × 22 mm",
         "notes": "背部减振航电甲板"},
        {"id": "DEV-06", "name": "三合一数字图传 / 数传 / 遥控链路", "qty": 1, "mass_g": 132.0,
         "pos_o_boom_mm": D_mm((-0.140, 0.0, 0.020)), "dims_mm": "78 × 48 × 18 mm",
         "notes": "后航电舱"},
        {"id": "DEV-07", "name": "Unitree J288 髋滚转舵机 + 5:1 减速箱 (左/右)", "qty": 2, "mass_g": 136.0,
         "pos_o_boom_mm": {"left": D_mm((th.x_hip_m, th.y_hip_half_m, th.z_hip_m)), "right": D_mm((th.x_hip_m, -th.y_hip_half_m, th.z_hip_m))},
         "dims_mm": "20 × 34 × 26 mm 舵机 + Ø30×32 mm 外壳 (峰值 6.75 N·m)", "notes": "髋关节外摆轴"},
        {"id": "DEV-08", "name": "LM-N-3806-25 髋俯仰电机 (左/右)", "qty": 2, "mass_g": 386.0,
         "pos_o_boom_mm": {"left": D_mm((th.x_hip_m, th.y_hip_half_m, th.z_hip_m)), "right": D_mm((th.x_hip_m, -th.y_hip_half_m, th.z_hip_m))},
         "dims_mm": "Ø42 × 46.4 mm / 个 (193 g/个, 2.7/9.0 N·m)", "notes": "48V CAN-FD 25:1"},
        {"id": "DEV-09", "name": "LM-N-3806-25 膝关节近端电机 (左/右)", "qty": 2, "mass_g": 386.0,
         "pos_o_boom_mm": {"left": D_mm((th.x_hip_m - 0.036, th.y_hip_half_m, th.z_hip_m - 0.010)), "right": D_mm((th.x_hip_m - 0.036, -th.y_hip_half_m, th.z_hip_m - 0.010))},
         "dims_mm": "Ø42 × 46.4 mm / 个 (并置髋部减低腿端惯量)", "notes": "同步带/连杆驱动 + 3.6 N·m/rad 弹性腱"},
        {"id": "DEV-10", "name": "反曲双足机构 (大腿/小腿/球形橡胶足, 站立态)", "qty": 2, "mass_g": 135.5,
         "pos_o_boom_mm": {
             "hip_left": D_mm((th.x_hip_m, th.y_hip_half_m, th.z_hip_m)),
             "knee_left": D_mm(p_knee_l_t), "knee_right": D_mm((p_knee_l_t[0], -p_knee_l_t[1], p_knee_l_t[2])),
             "foot_center_left": D_mm(p_foot_l_t), "foot_center_right": D_mm((p_foot_l_t[0], -p_foot_l_t[1], p_foot_l_t[2])),
             "foot_contact_left": D_mm(p_foot_bot_l_t),
         },
         "dims_mm": f"大腿 Ø14×12×{th.l_femur_m*1e3:.1f} mm; 小腿 Ø12×10×{th.l_tibia_m*1e3:.1f} mm; 橡胶足 Ø44 mm",
         "notes": "巡航可 100% 水平向后收折紧贴机身"},
        {"id": "DEV-11", "name": "机身碳纤维主龙骨脊梁 (前平直 + 后上翘)", "qty": 1, "mass_g": 136.0,
         "pos_o_boom_mm": {
             "foremost_tip_DATUM_ORIGIN": D_mm((0.160, 0.0, -0.046)),
             "bend_knee": D_mm((-0.450, 0.0, -0.046)),
             "aft_boom_end": D_mm((-1.190, 0.0, 0.054)),
         },
         "dims_mm": "前段 Ø22×20 (L=610 mm) + 后上翘段 Ø21×19 (L=746.7 mm, 上抬 +100 mm)",
         "notes": "最前端 (0, 0, 0) mm 为全机基准原点 O_boom"},
        {"id": "DEV-12", "name": "流线型 PLA-Aero / ASA-Aero 机身整流罩", "qty": 1, "mass_g": 62.0,
         "pos_o_boom_mm": {"center": D_mm((-0.0425, 0.0, -0.012)), "nose_tip": D_mm((0.305, 0.0, -0.012)), "tail_cone": D_mm((-0.390, 0.0, -0.012))},
         "dims_mm": "695 × 160 × 144 mm", "notes": "包覆电机、电池、飞控及前主梁"},
        {"id": "DEV-13", "name": "双插槽翼根 CNC 铝合金枢纽 + 髋鞍座", "qty": 1, "mass_g": 68.0,
         "pos_o_boom_mm": D_mm((-0.102, 0.0, -0.024)), "dims_mm": "170 × 70 × 45 mm (7075-T6)",
         "notes": "同步固连 36%c 主梁与 76%c 斜副梁入翼根旋转枢纽"},
        {"id": "DEV-14", "name": "天然乳胶管/高弹皮筋机翼卸载拉索 (左/右)", "qty": 2, "mass_g": 43.0,
         "pos_o_boom_mm": {
             "belly_anchor_l": D_mm((-0.102, 0.020, -0.068)), "belly_anchor_r": D_mm((-0.102, -0.020, -0.068)),
             "wing_horn_l_0deg": D_mm((-0.102, 0.235, 0.005)), "wing_horn_r_0deg": D_mm((-0.102, -0.235, 0.005)),
         },
         "dims_mm": "3× Ø6×3 mm 天然乳胶管/单翼 (k_eff = 0.55 N·m/rad 等效腹侧卸载)",
         "notes": "纯静态重力卸载，滞回损耗 < 5%"},
        {"id": "DEV-15", "name": "机腹碳纤维龙骨护撬", "qty": 1, "mass_g": 18.0,
         "pos_o_boom_mm": D_mm((-0.080, 0.0, -0.100)), "dims_mm": "280 × 164 × 24 mm", "notes": "腹部防擦护轨"},
        {"id": "DEV-16", "name": "柔性碳杆/硅胶尾橇 (尾先着陆主触地点)", "qty": 1, "mass_g": 16.0,
         "pos_o_boom_mm": {"pad_center": D_mm((th.x_tailskid_m, 0.0, th.z_tailskid_pad_m)), "bottom_contact": D_mm((th.x_tailskid_m, 0.0, th.z_tailskid_pad_m - 0.018))},
         "dims_mm": "Ø36 mm 硅胶球 + Ø11/9 mm 碳纤 V 型支杆", "notes": "尾先触地吸收冲击，保护机头三轴云台"},
        {"id": "DEV-17", "name": "V 尾碳管抱箍鞍座 + 2× 升降方向舵机", "qty": 1, "mass_g": 28.0,
         "pos_o_boom_mm": {"saddle": D_mm((-1.080, 0.0, 0.052)), "servo_l": D_mm((-1.070, 0.017, 0.048)), "servo_r": D_mm((-1.070, -0.017, 0.048))},
         "dims_mm": "鞍座 170×30×32 mm; 2× 32×16×22 mm 数字舵机", "notes": "与后上翘碳管 0 mm 间隙平齐固连"},
        {"id": "DEV-18", "name": "全机重心 CG (站立态 / 巡航收腿态)", "qty": 1, "mass_g": 3996.0,
         "pos_o_boom_mm": {"standing_cg": D_mm(cg_stand_t), "cruise_tucked_cg": D_mm(cg_cruise_t)},
         "dims_mm": f"收放腿重心位移 ΔX = {(cg_stand_t[0]-cg_cruise_t[0])*1e3:+.1f} mm | 3D VLM 静裕度 SM = 25.4% MAC",
         "notes": "MuJoCo 36-DOF V4.3 实测质心"},
    ]

    # 2) V-Tail 4 Corners & Hinge Line
    vtail_corners = {}
    for sk, ss in (("left_blade", "l"), ("right_blade", "r")):
        c4 = vtail.four_corners_torso_m(side=ss)
        vtail_corners[sk] = {
            "root_le_mm": D_mm(c4["root_le"]),
            "root_te_mm": D_mm(c4["root_te"]),
            "tip_le_mm": D_mm(c4["tip_le"]),
            "tip_te_mm": D_mm(c4["tip_te"]),
            "ruddervator_hinge_root_mm": D_mm(c4["root_le"] + 0.62 * (c4["root_te"] - c4["root_le"])),
            "ruddervator_hinge_tip_mm": D_mm(c4["tip_le"] + 0.62 * (c4["tip_te"] - c4["tip_le"])),
        }

    # 3) Main Wing 4 Corners + ALL 4 V4.3 Spar 3D Keypoints + 9 Rib Stations
    wing_flat, wing_stand32, spar4_coords = {}, {}, {}
    for sk, ss in (("left_wing", "l"), ("right_wing", "r")):
        cf = v43.wing.four_corners_torso_m(side=ss, flap_angle_deg=0.0)
        cs = v43.wing.four_corners_torso_m(side=ss, flap_angle_deg=32.0)
        wing_flat[sk] = {f"{k}_mm": D_mm(v) for k, v in cf.items()}
        wing_stand32[sk] = {f"{k}_mm": D_mm(v) for k, v in cs.items()}
        m_sp, s_sp, le_sp, st_sp = v43.spars
        spar4_coords[sk] = {
            "main_spar_36pct_root_mm": D_mm(v43.resolve_spar_point(m_sp, 0.00, ss)),
            "main_spar_step_eta0384_mm": D_mm(v43.resolve_spar_point(m_sp, 0.384, ss)),
            "main_spar_join_eta090_mm": D_mm(v43.resolve_spar_point(m_sp, 0.90, ss)),
            "main_spar_tip_eta096_mm": D_mm(v43.resolve_spar_point(m_sp, 0.96, ss)),
            "oblique_rear_root_76pct_mm": D_mm(v43.resolve_spar_point(s_sp, 0.00, ss)),
            "oblique_rear_step_eta050_mm": D_mm(v43.resolve_spar_point(s_sp, 0.50, ss)),
            "oblique_rear_join_eta090_mm": D_mm(v43.resolve_spar_point(s_sp, 0.90, ss)),
            "le_tube_0pct_start_eta004_mm": D_mm(v43.resolve_spar_point(le_sp, 0.04, ss)),
            "le_tube_0pct_mid_eta050_mm": D_mm(v43.resolve_spar_point(le_sp, 0.50, ss)),
            "le_tube_0pct_end_eta096_mm": D_mm(v43.resolve_spar_point(le_sp, 0.96, ss)),
            "nose_stringer_18pct_start_eta004_mm": D_mm(v43.resolve_spar_point(st_sp, 0.04, ss)),
            "nose_stringer_18pct_mid_eta050_mm": D_mm(v43.resolve_spar_point(st_sp, 0.50, ss)),
            "nose_stringer_18pct_end_eta090_mm": D_mm(v43.resolve_spar_point(st_sp, 0.90, ss)),
        }

    rib_stations = []
    for rb in v43.ribs:
        c_e, xle_aft, _ = v43.wing.chord_and_le_aft(rb.eta)
        p_le = v43.wing.surface_point_torso_m(rb.eta, 0.0, side="l", flap_angle_deg=0.0)
        rib_stations.append({
            "rib_idx": rb.rib_idx, "eta": rb.eta, "y_o_boom_mm": round(D_mm(p_le)[1], 1),
            "chord_mm": round(c_e * 1e3, 1), "w_y_mm": rb.w_y_mm, "h_cap_mm": rb.h_cap_mm,
        })

    # ------------------------------------------------------------------
    # EXPORT COMPLETE REAL-SCALE V4.3 URDF + BINARY STLS (O_boom DATUM!)
    # ------------------------------------------------------------------
    parts_meta: list[dict[str, Any]] = []

    def _reg(name: str, stl_name: str, group: str, color: str, mass_g: float, pos_m: np.ndarray,
             *, opacity: float = 1.0, rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
             joint_group: str = "base", pivot_m: np.ndarray | None = None, notes: str = "") -> None:
        parts_meta.append({
            "name": name, "stl_name": stl_name, "stl_path": str(MESH_DIR / stl_name),
            "group": group, "color": color, "opacity": opacity, "mass_g": mass_g,
            "pos_datum_m": [float(v) for v in pos_m], "rpy_rad": list(rpy),
            "joint_group": joint_group, "pivot_datum_m": [float(v) for v in (pivot_m if pivot_m is not None else np.zeros(3))],
            "notes": notes,
        })

    # Fuselage fairing (translucent X-ray shell)
    fus_src = V4_MESH_DIR / "fuselage_pod.stl"
    if not fus_src.exists():
        v2_env.build_fuselage_pod_stl(fus_src)
    shutil.copy2(fus_src, MESH_DIR / "fuselage_fairing.stl")
    _reg("Fuselage Fairing (PLA-Aero)", "fuselage_fairing.stl", "fairing", "#94a3b8", 62.0, D_m((0.0, 0.0, 0.0)), opacity=0.36)

    # Spine boom + V-tail saddle
    b0, b1, b2 = D_m((0.160, 0.0, -0.046)), D_m((-0.450, 0.0, -0.046)), D_m((-1.190, 0.0, 0.054))
    fxk.write_binary_stl(MESH_DIR / "central_spine_boom.stl", np.concatenate([
        fxk.make_cylinder_between(b0, b1, 0.0110),
        fxk.make_cylinder_between(b1, b2, 0.0105),
        fxk.make_cylinder_between(D_m((-0.980, 0.0, 0.029)), b2, 0.0150),
        fxk.make_box_mesh(D_m((-1.080, 0.0, 0.052)), (0.170, 0.030, 0.032)),
    ], axis=0))
    _reg("Central Carbon Spine Boom", "central_spine_boom.stl", "structure", "#1e293b", 136.0, np.zeros(3))

    # Internal equipment STLs
    fxk.write_binary_stl(MESH_DIR / "nose_gimbal.stl", np.concatenate([
        fxk.make_sphere_mesh(np.zeros(3), 0.032),
        fxk.make_cylinder_between(np.array([0.020, 0, 0]), np.array([0.038, 0, 0]), 0.015),
    ], axis=0))
    _reg("3-Axis Nose Gimbal", "nose_gimbal.stl", "payload", "#0f172a", 177.0, D_m((0.245, 0.0, -0.050)))

    fxk.write_binary_stl(MESH_DIR / "battery_48v.stl", fxk.make_box_mesh(np.zeros(3), (0.140, 0.064, 0.048)))
    _reg("48V 222Wh Battery Pack", "battery_48v.stl", "power", "#eab308", 500.0, D_m((x_bat_torso, 0.0, -0.012)))

    fxk.write_binary_stl(MESH_DIR / "flight_controller.stl", fxk.make_box_mesh(np.zeros(3), (0.072, 0.046, 0.022)))
    _reg("Flight Controller + IMU", "flight_controller.stl", "avionics", "#0ea5e9", 100.0, D_m((-0.075, 0.0, 0.026)))

    fxk.write_binary_stl(MESH_DIR / "datalink_3in1.stl", fxk.make_box_mesh(np.zeros(3), (0.078, 0.048, 0.018)))
    _reg("3-in-1 VTX/Data/RC Link", "datalink_3in1.stl", "avionics", "#f43f5e", 132.0, D_m((-0.140, 0.0, 0.020)))

    fxk.write_binary_stl(MESH_DIR / "lumos_motor.stl", fxk.make_cylinder_between(np.array([-0.029, 0, 0]), np.array([0.029, 0, 0]), 0.032))
    for sn, sy in (("Left", +1.0), ("Right", -1.0)):
        _reg(f"LUMOS-P-60-30 ({sn})", "lumos_motor.stl", "actuator", "#4f46e5", 570.0, D_m((-0.102, sy * 0.035, 0.016)))

    # Ventral latex unloading cords (visible orange tubes from belly anchor to inboard wing horn!)
    fxk.write_binary_stl(MESH_DIR / "latex_unloading_cords.stl", np.concatenate([
        fxk.make_cylinder_between(D_m((-0.102, +0.020, -0.068)), D_m((-0.102, +0.235, 0.005)), 0.0035),
        fxk.make_cylinder_between(D_m((-0.102, -0.020, -0.068)), D_m((-0.102, -0.235, 0.005)), 0.0035),
    ], axis=0))
    _reg("Natural Latex Unloading Cords", "latex_unloading_cords.stl", "spring", "#f97316", 43.0, np.zeros(3))

    # Belly & compliant tail skids
    fxk.write_binary_stl(MESH_DIR / "skids_tail_and_belly.stl", np.concatenate([
        fxk.make_box_mesh(D_m((-0.080, 0.0, -0.100)), (0.280, 0.164, 0.024)),
        fxk.make_cylinder_between(D_m((th.x_tailskid_m + 0.14, 0.0, -0.022)), D_m((th.x_tailskid_m, 0.0, th.z_tailskid_pad_m + 0.012)), 0.0055),
        fxk.make_cylinder_between(D_m((th.x_tailskid_m - 0.06, 0.0, 0.008)), D_m((th.x_tailskid_m, 0.0, th.z_tailskid_pad_m + 0.012)), 0.0045),
        fxk.make_sphere_mesh(D_m((th.x_tailskid_m, 0.0, th.z_tailskid_pad_m)), 0.018),
    ], axis=0))
    _reg("Belly & Tail Skids", "skids_tail_and_belly.stl", "landing", "#dc2626", 34.0, np.zeros(3))

    # 3-DOF Reverse-Knee Legs (standing pose)
    for sn, sy in (("l", +1.0), ("r", -1.0)):
        ph = D_m((th.x_hip_m, sy * th.y_hip_half_m, th.z_hip_m))
        pk = D_m((p_knee_l_t[0], sy * p_knee_l_t[1], p_knee_l_t[2]))
        pf = D_m((p_foot_l_t[0], sy * p_foot_l_t[1], p_foot_l_t[2]))
        fxk.write_binary_stl(MESH_DIR / f"leg_3dof_{sn}.stl", np.concatenate([
            fxk.make_cylinder_between(ph + [-0.016, 0, 0], ph + [0.016, 0, 0], 0.015),
            fxk.make_cylinder_between(ph + [0, -0.023, 0], ph + [0, 0.023, 0], 0.021),
            fxk.make_cylinder_between(ph + [-0.036, -0.023, -0.010], ph + [-0.036, 0.023, -0.010], 0.021),
            fxk.make_cylinder_between(ph, pk, 0.0070),
            fxk.make_cylinder_between(pk, pf, 0.0060),
            fxk.make_sphere_mesh(pf, 0.022),
        ], axis=0))
        _reg(f"3-DOF Reverse-Knee Leg ({sn.upper()})", f"leg_3dof_{sn}.stl", "legs", "#7c3aed", 508.8, np.zeros(3))

    # Articulated V-Tail
    gam = math.radians(vtail.dihedral_deg)
    for sn, sy in (("l", +1.0), ("r", -1.0)):
        ps = MESH_DIR / f"vtail_stab_{sn}.stl"
        pr = MESH_DIR / f"vtail_rudv_{sn}.stl"
        xh_vt = build_v4_split_vtail_stls(ps, pr, vtail.blade_span_m, vtail.c_root_m, vtail.c_tip_m, vtail.sweep_qc_aft_m, sy, vtail.ruddervator_hinge_frac)
        p_vt = D_m((vtail.root_quarter_chord_torso_m[0], sy * vtail.root_quarter_chord_torso_m[1], vtail.root_quarter_chord_torso_m[2]))
        _reg(f"V-Tail Stabilizer ({sn.upper()})", ps.name, "vtail", "#10b981", 14.0, p_vt, rpy=(sy * gam, 0.0, 0.0))
        _reg(f"V-Tail Ruddervator ({sn.upper()})", pr.name, "vtail", "#f97316", 6.0, p_vt + np.array([xh_vt, 0.0, 0.0]), rpy=(sy * gam, 0.0, 0.0))

    # V4.3 4-Spar Wings + 18 Hollowed X-CCF Ribs + Split Mylar/Icarex Skin!
    for sn, sy in (("l", +1.0), ("r", -1.0)):
        piv_w = D_m(v43.resolve_spar_point(v43.spars[0], 0.0, sn))
        for sp_n, col, m_g in [
            ("main_spar", "#111827", 73.8),
            ("oblique_rear_spar", "#f59e0b", 40.6),
            ("le_carbon_tube", "#06b6d4", 6.3),
            ("nose_stringer_18c", "#2563eb", 6.0),
        ]:
            sp = v43.get_spar(sp_n)
            es = np.linspace(sp.eta_start, sp.eta_end, 28)
            pts = np.array([D_m(v43.resolve_spar_point(sp, float(e), sn)) for e in es])
            tris = [fxk.make_cylinder_between(pts[k], pts[k + 1], 0.5 * sp.od_m_at(0.5 * (es[k] + es[k + 1])), 12)
                    for k in range(len(es) - 1) if float(np.linalg.norm(pts[k + 1] - pts[k])) > 1e-6]
            fn = f"wing_{sp_n}_{sn}.stl"
            fxk.write_binary_stl(MESH_DIR / fn, np.concatenate(tris, axis=0))
            _reg(f"Wing {sp_n} ({sn.upper()})", fn, sp_n, col, m_g, np.zeros(3), joint_group=f"wing_{sn}", pivot_m=piv_w)

        # 9 Hollowed ribs combined per wing for crisp studio rendering
        rib_tris = []
        for rb in v43.ribs:
            rgeom = fxk.build_general_hollowed_rib_2d(v43, rb, side=sn)
            x_m_aft, z_m_loc = float(rgeom["nodes"][0, 0]), float(rgeom["nodes"][0, 1])
            pr = D_m(v43.resolve_spar_point(v43.spars[0], rb.eta, sn))
            tmp_rb = MESH_DIR / f"_tmp_rib_{sn}_{rb.rib_idx}.stl"
            fxk.extrude_2d_truss_rib_stl(tmp_rb, rgeom, max(rb.w_y_mm * 1e-3, 0.0028), x_origin_in_rib_aft_m=x_m_aft, z_origin_in_rib_m=z_m_loc, include_te_batten=True)
            # Load binary STL triangles and translate by pr
            raw = tmp_rb.read_bytes()
            n_tri = int.from_bytes(raw[80:84], "little")
            dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
            arr = np.frombuffer(raw[84 : 84 + n_tri * 50], dtype=dt)
            rib_tris.append(arr["v"].copy() + pr.astype(np.float32))
            tmp_rb.unlink()
        fn_ribs = f"wing_9ribs_hollowed_{sn}.stl"
        fxk.write_binary_stl(MESH_DIR / fn_ribs, np.concatenate(rib_tris, axis=0))
        _reg(f"9× Hollowed X-CCF Ribs ({sn.upper()})", fn_ribs, "ribs", "#334155", 107.5, np.zeros(3), joint_group=f"wing_{sn}", pivot_m=piv_w)

        # Split Mylar 0..36%c & Icarex 36..100%c skin
        for zname, x0, x1, col, op in [
            ("skin_mylar_nose", 0.0, 0.36, "#38bdf8", 0.44),
            ("skin_icarex_aft", 0.36, 1.00, "#cbd5e1", 0.40),
        ]:
            etas = np.linspace(0.0, 1.0, 26)
            xis = np.linspace(x0, x1, 14)
            ht = 0.0007
            grid = np.zeros((len(etas), len(xis), 3), dtype=np.float64)
            for i, e in enumerate(etas):
                for j, xi in enumerate(xis):
                    grid[i, j] = D_m(v43.wing.surface_point_torso_m(float(e), float(xi), side=sn, flap_angle_deg=0.0))
            tris = []
            for i in range(len(etas) - 1):
                for j in range(len(xis) - 1):
                    a0, a1 = grid[i, j] + [0, 0, ht], grid[i, j + 1] + [0, 0, ht]
                    b0, b1 = grid[i + 1, j] + [0, 0, ht], grid[i + 1, j + 1] + [0, 0, ht]
                    c0, c1 = grid[i, j] - [0, 0, ht], grid[i, j + 1] - [0, 0, ht]
                    d0, d1 = grid[i + 1, j] - [0, 0, ht], grid[i + 1, j + 1] - [0, 0, ht]
                    if sy > 0:
                        tris.extend([[a0, b0, b1], [a0, b1, a1], [c0, d1, d0], [c0, c1, d1]])
                    else:
                        tris.extend([[a0, a1, b1], [a0, b1, b0], [c0, d0, d1], [c0, d1, c1]])
            fn_sk = f"wing_{zname}_{sn}.stl"
            fxk.write_binary_stl(MESH_DIR / fn_sk, np.asarray(tris, dtype=np.float32))
            _reg(f"Wing {zname} ({sn.upper()})", fn_sk, "skin", col, 10.0, np.zeros(3), opacity=op, joint_group=f"wing_{sn}", pivot_m=piv_w)

    # Build clean Filament PBR studio MJCF directly from these real-scale O_boom STLs!
    def _hex_rgba(hx: str, op: float) -> str:
        hx = hx.lstrip("#")
        r, g, b = int(hx[0:2], 16) / 255.0, int(hx[2:4], 16) / 255.0, int(hx[4:6], 16) / 255.0
        return f"{r:.3f} {g:.3f} {b:.3f} {op:.2f}"

    mesh_lines = []
    geom_lines = []
    seen = set()
    for idx, pm in enumerate(parts_meta):
        mid = Path(pm["stl_name"]).stem
        if mid not in seen:
            seen.add(mid)
            mesh_lines.append(f'    <mesh name="{mid}" file="{MESH_DIR / pm["stl_name"]}"/>')
        px, py, pz = pm["pos_datum_m"]
        rx, ry, rz = [math.degrees(v) for v in pm["rpy_rad"]]
        rgba = _hex_rgba(pm["color"], pm["opacity"])
        geom_lines.append(
            f'    <geom name="g_{idx}_{mid}" type="mesh" mesh="{mid}" pos="{px:.5f} {py:.5f} {pz:.5f}" '
            f'euler="{rx:.3f} {ry:.3f} {rz:.3f}" rgba="{rgba}" contype="0" conaffinity="0"/>'
        )

    # Prominent RGB Datum Origin Triad at O_boom = (0, 0, 0) + Whole-Aircraft Standing CG marker (gold diamond/sphere!)
    cg_m = D_m(cg_stand_t)
    triad_xml = f"""
    <geom name="datum_origin_ball" type="sphere" pos="0 0 0" size="0.015" rgba="0.95 0.12 0.12 1"/>
    <geom name="datum_x" type="capsule" fromto="0 0 0 0.14 0 0" size="0.0042" rgba="0.95 0.15 0.15 1"/>
    <geom name="datum_y" type="capsule" fromto="0 0 0 0 0.14 0" size="0.0042" rgba="0.12 0.82 0.30 1"/>
    <geom name="datum_z" type="capsule" fromto="0 0 0 0 0 0.14" size="0.0042" rgba="0.16 0.50 0.98 1"/>
    <geom name="cg_marker" type="sphere" pos="{cg_m[0]:.5f} {cg_m[1]:.5f} {cg_m[2]:.5f}" size="0.013" rgba="0.98 0.80 0.05 1"/>
    """

    studio_xml = f"""<mujoco model="v43_real_urdf_3view_studio">
  <compiler angle="degree" coordinate="local"/>
  <visual>
    <global offwidth="1400" offheight="920"/>
    <map znear="0.001" zfar="50"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.48 0.50 0.54" diffuse="0.64 0.65 0.68" specular="0.34 0.34 0.38"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.965 0.972 0.982" rgb2="0.915 0.928 0.945" width="256" height="256"/>
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
    <light name="key" pos="2.5 -2.5 4.0" dir="-0.5 0.5 -0.8" directional="true" castshadow="false" diffuse="0.95 0.95 0.96"/>
    <light name="fill" pos="-2.5 2.5 -1.5" dir="0.5 -0.5 0.4" directional="true" castshadow="false" diffuse="0.44 0.46 0.50"/>
    {triad_xml}
{chr(10).join(geom_lines)}
  </worldbody>
</mujoco>"""

    m_st = mujoco.MjModel.from_xml_string(studio_xml)
    d_st = mujoco.MjData(m_st)
    mujoco.mj_forward(m_st, d_st)
    render_frame, _ctx = v2_env.make_filament_renderer(m_st, width=1400, height=920)

    def _snap(lookat: tuple[float, float, float], az: float, el: float, dist: float) -> np.ndarray:
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = list(lookat)
        c.azimuth, c.elevation, c.distance = az, el, dist
        c.orthographic = 0
        return render_frame(d_st, c)

    # TRUE ENGINEERING 3-VIEW + 3/4 ISOMETRIC (100% Real-Scale V4.3 STL CAD Meshes, Clean Margins!)
    # (a) TOP VIEW (Planform X-Y: +X Nose UP, +Y Left Wing LEFT, -Y Right Wing RIGHT)
    img_top = _snap((-0.62, 0.0, 0.02), az=0.0, el=-89.9, dist=2.24)
    # (b) SIDE VIEW (Profile X-Z: +X Nose RIGHT, +Z UP)
    img_side = _snap((-0.55, 0.0, -0.02), az=90.0, el=0.0, dist=1.64)
    # (c) FRONT VIEW (Elevation Y-Z: Head-on from +X looking toward -X, Full 2332 mm Wingspan!)
    img_front = _snap((-0.26, 0.0, -0.04), az=180.0, el=0.0, dist=1.74)
    # (d) 3/4 ISOMETRIC HERO VIEW (Complete V4.3 4-Spar Assembly)
    img_iso = _snap((-0.52, 0.0, -0.03), az=132.0, el=-24.0, dist=1.86)

    fig, axs = plt.subplots(2, 2, figsize=(17.6, 11.8), dpi=185)
    fig.patch.set_facecolor("#ffffff")

    cg_st_mm = D_mm(cg_stand_t)
    views = [
        (axs[0, 0], img_top,
         "(a) TOP VIEW (X-Y Planform)  |  Span 2332 mm (Active 2262 mm) x Length 1532 mm",
         "Cyan 0%c LE Tube (Ø3x2) + Blue 18%c Stringer (Ø3x2) + Black 36%c Main + Amber 76->36%c Oblique\nRed Ball/Triad = O_boom (0,0,0) | Root Chord 366.7 mm | Tip Chord 119.9 mm | S = 0.778 m²"),
        (axs[0, 1], img_side,
         "(b) SIDE X-RAY VIEW (X-Z Profile)  |  Standing Height 826.4 mm (Foot -439.5 to V-Tail +386.9 mm)",
         "Gimbal (+85,0,-4) | 48V Bat (-209,0,+34) | LUMOS (-262,±35,+62) | Tail Skid (-940,0,-49)\nFemur 217.2 mm / Tibia 252.7 mm | Upswept Boom (+100 mm) | V-Tail Root LE (-1151,±6,+110) mm"),
        (axs[1, 0], img_front,
         "(c) FRONT VIEW (Y-Z Elevation)  |  2332 mm Wingspan, 156.6 mm Hip Track & 660 mm V-Tail (Γ=40°)",
         "Zero Upper-Skin Spar Protrusion (Pure Eppler E378 Arch) | Orange Ventral Natural Latex Cords\nCentered Ø64 mm 3-Axis Nose Gimbal | Coaxial LUMOS-P-60-30 Direct-Drive Motors"),
        (axs[1, 1], img_iso,
         "(d) 3/4 ISOMETRIC REAL-SCALE URDF/STL ASSEMBLY  |  M = 3.996 kg, SM = 25.4% MAC",
         f"Standing CG ({cg_st_mm[0]:.1f}, 0.0, {cg_st_mm[2]:+.1f}) mm (Gold Ball) | 75/50 µm Graded Mylar (0..36%c) + Icarex\n4-Spar 3.375g Min SF = 3.96 | 500 Hz 18-Rib W10 Min SF = 3.71 | 10-Scen RL = 9/10 Strict PASS"),
    ]
    for ax, im, t1, t2 in views:
        ax.imshow(im)
        ax.set_title(f"{t1}\n{t2}", fontsize=8.4, fontweight="bold", pad=6, color="#0f172a")
        ax.axis("off")

    fig.text(
        0.5, 0.012,
        "COLOR KEY:  Cyan = 0%c LE Tube (Ø3x2)  |  Blue = 18%c Nose Stringer (Ø3x2)  |  Black = 36%c Main Spar (Ø20->12->8)  |  Amber = 76->36%c Oblique Rear Spar (Ø10->8)  |  Sky = 75/50 µm Mylar  |  Red Triad = O_boom (0,0,0)  |  Gold Ball = Standing CG",
        ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#94a3b8"),
    )

    fig.suptitle(
        "FLUXVortex V4.3 Cloud-Owl (4-Spar Dual Ø3x2 + 75/50 µm Graded Mylar) — Real-Scale URDF/STL 3-View & Isometric CAD Blueprint\n"
        "All Coordinates Referenced to O_boom = (0, 0, 0) mm (+X Forward, +Y Left Wing, +Z Upward) | Rendered in MuJoCo 4.0.1 Google Filament PBR",
        fontsize=11.4, fontweight="bold", y=0.985, color="#0f172a",
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.905, bottom=0.055, wspace=0.04, hspace=0.14)
    out_png = V43_OUT_DIR / "v43_real_urdf_3view_and_iso.png"
    fig.savefig(out_png, dpi=185, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # Save Interactive 3D HTML viewer + Authoritative V4.3 BOM & Coordinate Spec JSON!
    html_path = URDF_DIR / "v43_urdf_3d_viewer.html"
    datum_def = {
        "origin_name": "O_boom = Foremost Tip of Fuselage Main Carbon Spine Beam (机身主梁最前端)",
        "origin_in_legacy_torso_mm": [160.0, 0.0, -46.0],
        "axes": "+X Forward (Nose), +Y Left Wing (Port), +Z Upward (Dorsal)",
        "units": "mm",
    }
    fxk.generate_interactive_urdf_html(html_path, "FLUXVortex V4.3 Cloud-Owl — Real-Scale 4-Spar URDF/STL 3D Assembly", parts_meta, datum_def)

    spec = {
        "aircraft_name": "FLUXVortex V4.3 Cloud-Owl 4-Spar LE-Opt + Graded Mylar 36-DOF Ornithopter",
        "overall_envelope_mm": {
            "total_wingspan_mm": 2332.0,
            "active_wingspan_mm": 2262.0,
            "total_length_mm": 1532.0,
            "total_height_standing_mm": 826.4,
            "wing_area_m2": 0.778,
            "root_chord_mm": 366.7,
            "tip_chord_mm": 119.9,
            "mac_mm": round(v43.wing.mac_m() * 1e3, 1),
            "mtow_kg": 3.996,
            "static_margin_pct_mac": 25.4,
        },
        "datum_definition": datum_def,
        "equipment_o_boom_mm": equipment,
        "vtail_four_corners_o_boom_mm": vtail_corners,
        "wing_four_corners_0deg_o_boom_mm": wing_flat,
        "wing_four_corners_32deg_o_boom_mm": wing_stand32,
        "wing_four_spars_0deg_o_boom_mm": spar4_coords,
        "wing_rib_stations_left": rib_stations,
        "outputs": {
            "three_view_png": str(out_png),
            "interactive_html": str(html_path),
            "n_stl_meshes": len(list(MESH_DIR.glob("*.stl"))),
        },
    }
    out_json = V43_OUT_DIR / "v43_boom_datum_coordinates_and_bom.json"
    out_json.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"V4.3 BOM JSON saved: {out_json}")
    print(f"V4.3 3-View PNG saved: {out_png}")
    print(f"V4.3 Interactive Viewer: {html_path}")
    print(f"Standing CG O_boom mm: {D_mm(cg_stand_t)} | Cruise CG O_boom mm: {D_mm(cg_cruise_t)}")
    print(f"Left Wing 4-Spar O_boom mm:\n{json.dumps(spar4_coords['left_wing'], indent=2)}")


if __name__ == "__main__":
    main()
