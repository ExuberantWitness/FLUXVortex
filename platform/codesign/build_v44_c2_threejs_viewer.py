#!/usr/bin/env python3
"""Build a 100% Offline, Self-Contained Three.js 3D CAD Studio Viewer directly from the
FLUXVortex V4.4-C2 AP214 STEP (.stp) 19-Solid B-Rep Model!

Features:
  - Zero external CDN dependency (embeds local three.min.js + OrbitControls.js + gzipped STEP geometry)
  - Works offline via `file://` double-click OR local HTTP server
  - Real-time Spanwise Cross-Section Clipping Plane (slice live through any rib R0..R8 or joint!)
  - Interactive Exploded View slider, Skin Opacity slider, Part Group toggles, Wireframe overlay
  - 6 Engineering Camera Presets (Iso / Top / Root R0 Cross-Section / η=0.75 Y-Joint / Tip Ø1.5 / Bottom)
  - Click-to-Inspect raycaster HUD showing exact dimensions, material, mass, and O_boom coordinates
"""

from __future__ import annotations

import base64
import gzip
import json
import shutil
import struct
from pathlib import Path
from typing import Any

import cascadio
import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "artifacts" / "experiment" / "20261202_v44_wing_30mm_coplanar"
ANTI_DIR = Path("/home/exuber/ANTI")
STP_PATH = OUT_DIR / "v44_c2_left_wing_full_with_e378_skin.stp"
VENDOR_DIR = Path("/home/exuber/ANTI/FLuxKernalDEV/projects/prsi_seed_single_rear_spine_20261017/vendor3d")

# Authoritative metadata for all 19 deterministic STEP solids [0..18]
SOLID_CATALOG: list[dict[str, Any]] = [
    {"id": "main_in",    "name": "主梁内段 (普通市售 T300 碳管)",       "group": "main_spar", "color": "#1e293b", "metal": 0.42, "rough": 0.28, "opacity": 1.0,  "mass_g": 69.7, "spec": "Ø18×14 mm (2mm壁厚), η=0.00..0.39, 市售普通 T300 3K 管 (SF=4.06)", "explode": [0, 0, -15]},
    {"id": "main_mid",   "name": "主梁中段 (直插套装 T300 碳管)",       "group": "main_spar", "color": "#0f172a", "metal": 0.42, "rough": 0.28, "opacity": 1.0,  "mass_g": 50.8, "spec": "Ø14×10 mm (2mm壁厚), η=0.39..0.75, 直接套入 Ø18×14 内孔无衬套!", "explode": [0, 28, -15]},
    {"id": "main_bush",  "name": "η=0.39 套装外防裂抱箍 (Clamp Collar)", "group": "hardware",  "color": "#ef4444", "metal": 0.78, "rough": 0.24, "opacity": 1.0,  "mass_g": 2.5,  "spec": "Ø20×18 × 28 mm 套装搭接端防劈裂加强环，居中对齐 R3 (η=0.39)",   "explode": [0, 15, -35]},
    {"id": "main_tip",   "name": "主梁外段 (直插套装 T300 碳管)",       "group": "main_spar", "color": "#334155", "metal": 0.42, "rough": 0.28, "opacity": 1.0,  "mass_g": 11.4, "spec": "Ø10×8 mm (1mm壁厚), η=0.75..0.96, 直接套入 Ø14×10 内孔!",        "explode": [0, 62, -15]},
    {"id": "sec_in",     "name": "斜副梁内段 (普通市售 T300 碳管)",      "group": "rear_spar", "color": "#d97706", "metal": 0.45, "rough": 0.26, "opacity": 1.0,  "mass_g": 19.5, "spec": "Ø10×8 mm, 68%c 翼根→η=0.39, 水平共面 Z=+48 mm (SF=4.38)",       "explode": [-55, 0, -15]},
    {"id": "sec_out",    "name": "斜副梁外段 (直插套装 T300 碳管)",      "group": "rear_spar", "color": "#f59e0b", "metal": 0.45, "rough": 0.26, "opacity": 1.0,  "mass_g": 19.6, "spec": "Ø8×6 mm, η=0.39→η=0.90 (夹角 12.1°), 直接套入 Ø10×8 内孔并延伸至 R7 保护外翼肋!", "explode": [-55, 25, -15]},
    {"id": "le_rod",     "name": "Ø1.5 mm 前缘普通拉挤碳杆 (LE Rod)",   "group": "le_rod",    "color": "#06b6d4", "metal": 0.55, "rough": 0.20, "opacity": 1.0,  "mass_g": 2.9,  "spec": "Ø1.5 mm 普通市售 T300 实心拉挤碳杆, 紧贴 0%c 弯曲前缘 (η=0..0.985)", "explode": [55, 0, 0]},
    {"id": "root_hub",   "name": "7075-T6 三点同轴铰链翼根总成 (H1+H2+H3)", "group": "hardware",  "color": "#dc2626", "metal": 0.82, "rough": 0.22, "opacity": 1.0,  "mass_g": 33.0, "spec": "7075-T6 CNC 翼根同轴纵梁：H1 主梁 Ø18 夹持/6801 轴颈 + H2 副梁 Ø10 孔/Ø6 同轴耳片 + H3 后缘 92%c Ø5 同轴耳片 (307.4 mm 基线!)", "explode": [0, -65, -25]},
    {"id": "y_gusset",   "name": "η=0.90 共面 Y 型三通接头 (Y-Gusset)",  "group": "hardware",  "color": "#dc2626", "metal": 0.80, "rough": 0.22, "opacity": 1.0,  "mass_g": 5.8,  "spec": "12.1° 平面三通套筒：连接 Ø10 主外段与 Ø8 斜副梁，全包络 R0..R7!", "explode": [0, 42, -38]},
    {"id": "rib_0",      "name": "翼肋 R0 (η=0.03, Y=68.9 mm)",        "group": "ribs",      "color": "#64748b", "metal": 0.22, "rough": 0.45, "opacity": 1.0,  "mass_g": 7.7,  "spec": "FibreSeek X-CCF, 弦长 366.7 mm, 肋厚 2.0 mm, Ø18 主梁套环",      "explode": [0, 0, 32]},
    {"id": "rib_1",      "name": "翼肋 R1 (η=0.15, Y=204.7 mm)",       "group": "ribs",      "color": "#64748b", "metal": 0.22, "rough": 0.45, "opacity": 1.0,  "mass_g": 7.9,  "spec": "FibreSeek X-CCF, 弦长 367.0 mm, 肋厚 2.0 mm, 双梁镂空",          "explode": [0, 8, 32]},
    {"id": "rib_2",      "name": "翼肋 R2 (η=0.27, Y=340.4 mm)",       "group": "ribs",      "color": "#64748b", "metal": 0.22, "rough": 0.45, "opacity": 1.0,  "mass_g": 8.3,  "spec": "FibreSeek X-CCF, 弦长 367.0 mm, 肋厚 2.0 mm, 双梁镂空",          "explode": [0, 16, 32]},
    {"id": "rib_3",      "name": "翼肋 R3 (η=0.39, Y=476.1 mm 套装硬点)","group": "ribs",      "color": "#475569", "metal": 0.25, "rough": 0.42, "opacity": 1.0,  "mass_g": 8.4,  "spec": "对齐主/副梁直插套装硬点, 弦长 365.6 mm, 肋厚 2.0 mm",            "explode": [0, 24, 32]},
    {"id": "rib_4",      "name": "翼肋 R4 (η=0.51, Y=611.8 mm 峰值加强)","group": "ribs",      "color": "#475569", "metal": 0.25, "rough": 0.42, "opacity": 1.0,  "mass_g": 12.4, "spec": "扑动载荷峰值区加强肋, 弦长 363.4 mm, 肋厚 2.4 mm, 缘条 3.4 mm",  "explode": [0, 32, 32]},
    {"id": "rib_5",      "name": "翼肋 R5 (η=0.63, Y=747.5 mm 实心防屈曲)","group": "ribs",     "color": "#475569", "metal": 0.25, "rough": 0.42, "opacity": 1.0,  "mass_g": 18.7, "spec": "主/副梁短距实心抗剪腹板 (2.6mm 肋厚/3.8mm 缘条, 静力 SF=8.4/动态 SF=3.4)", "explode": [0, 40, 32]},
    {"id": "rib_6",      "name": "翼肋 R6 (η=0.75, Y=883.3 mm 套装加强)","group": "ribs",      "color": "#475569", "metal": 0.25, "rough": 0.42, "opacity": 1.0,  "mass_g": 16.5, "spec": "实心抗剪腹板 + 对齐 Ø14→Ø10 主梁套装硬点 (静力 SF=8.2/动态 SF≥3.0)", "explode": [0, 48, 32]},
    {"id": "rib_7",      "name": "翼肋 R7 (η=0.86, Y=1007.7 mm 外翼加强)","group": "ribs",     "color": "#64748b", "metal": 0.22, "rough": 0.45, "opacity": 1.0,  "mass_g": 15.1, "spec": "外翼高过载加强肋 (肋厚 3.0mm/缘条 4.8mm, 紧邻 η=0.90 三通, SF=11.5)", "explode": [0, 56, 32]},
    {"id": "rib_8",      "name": "翼肋 R8 (η=0.96, Y=1120.8 mm 翼梢肋)", "group": "ribs",      "color": "#64748b", "metal": 0.22, "rough": 0.45, "opacity": 1.0,  "mass_g": 6.4,  "spec": "强化翼梢定形肋 (肋厚 2.2mm/缘条 3.0mm, 紧贴 Ø1.5 前缘杆)",  "explode": [0, 64, 32]},
    {"id": "e378_skin",  "name": "Eppler E378 曲面气动蒙皮 (Lofted Skin)","group": "skin",     "color": "#38bdf8", "metal": 0.08, "rough": 0.18, "opacity": 0.34, "mass_g": 12.7, "spec": "精确 Eppler E378 弯度曲面放样 (Icarex PC31, 0 mm 主梁上凸)",     "explode": [0, 0, 95]},
]


def pack_step_solids(stp_path: Path) -> list[dict[str, Any]]:
    """Tessellate exact AP214 STEP solids via cascadio and pack into compact gzipped Float32/Uint32 buffers."""
    glb_tmp = stp_path.with_suffix(".three_tmp.glb")
    # Crisp CAD tolerance (0.14 mm linear, 0.28 rad angular) -> razor-sharp circular bores & smooth E378 skin!
    cascadio.step_to_glb(str(stp_path), str(glb_tmp), 0.14, 0.28)
    sc = trimesh.load(str(glb_tmp))
    glb_tmp.unlink(missing_ok=True)

    geoms = list(sc.geometry.values())
    assert len(geoms) == len(SOLID_CATALOG), f"Expected {len(SOLID_CATALOG)} solids, got {len(geoms)}"

    packed: list[dict[str, Any]] = []
    tot_raw_kb, tot_gz_kb, tot_tris = 0.0, 0.0, 0
    for meta, g in zip(SOLID_CATALOG, geoms):
        # Convert meters -> exact millimeters (O_boom datum!)
        pos = (np.asarray(g.vertices, dtype=np.float32) * 1000.0).copy()
        nrm = np.asarray(g.vertex_normals, dtype=np.float32).copy()
        idx = np.asarray(g.faces, dtype=np.uint32).reshape(-1).copy()
        bmin = pos.min(axis=0).round(2).tolist()
        bmax = pos.max(axis=0).round(2).tolist()

        # Binary layout: [uint32 n_verts, uint32 n_idx, float32 pos[3*n_v], float32 nrm[3*n_v], uint32 idx[n_i]]
        hdr = struct.pack("<II", pos.shape[0], idx.shape[0])
        raw = hdr + pos.tobytes() + nrm.tobytes() + idx.tobytes()
        gz = gzip.compress(raw, compresslevel=9)
        tot_raw_kb += len(raw) / 1024.0
        tot_gz_kb += len(gz) / 1024.0
        tot_tris += len(g.faces)

        entry = dict(meta)
        entry["n_verts"] = int(pos.shape[0])
        entry["n_tris"] = int(len(g.faces))
        entry["bounds_mm"] = [bmin, bmax]
        entry["gz_b64"] = base64.b64encode(gz).decode("ascii")
        packed.append(entry)

    print(f"Packed {len(packed)} exact STEP B-Rep solids: {tot_tris:,} tris | raw={tot_raw_kb:.0f} KB -> gzip={tot_gz_kb:.1f} KB")
    return packed


def build_html(packed_solids: list[dict[str, Any]]) -> str:
    three_js = (VENDOR_DIR / "three.min.js").read_text(encoding="utf-8")
    orbit_js = (VENDOR_DIR / "OrbitControls.js").read_text(encoding="utf-8")
    payload_json = json.dumps(packed_solids, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>FLUXVortex V4.4-C2 机翼精密 STEP 三维展厅 (Three.js)</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: rgba(15, 23, 42, 0.88);
    --border: rgba(148, 163, 184, 0.24);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --btn: #1e293b;
    --btn-hover: #0284c7;
    --card: rgba(30, 41, 59, 0.82);
  }}
  body.light {{
    --bg: #f1f5f9;
    --panel: rgba(255, 255, 255, 0.92);
    --border: rgba(100, 116, 139, 0.28);
    --text: #0f172a;
    --muted: #475569;
    --accent: #0284c7;
    --btn: #e2e8f0;
    --btn-hover: #0284c7;
    --card: rgba(241, 245, 249, 0.94);
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: var(--bg);
               font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; color: var(--text); }}
  #canvas-wrap {{ position: fixed; inset: 0; }}
  #sidebar {{
    position: fixed; top: 14px; left: 14px; width: 348px; max-height: calc(100vh - 28px);
    overflow-y: auto; background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 15px; backdrop-filter: blur(12px);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35); z-index: 20; font-size: 12.5px;
  }}
  #sidebar::-webkit-scrollbar {{ width: 5px; }}
  #sidebar::-webkit-scrollbar-thumb {{ background: rgba(148,163,184,0.35); border-radius: 4px; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; margin-bottom: 8px; }}
  h1 {{ margin: 0; font-size: 15px; font-weight: 700; color: var(--accent); line-height: 1.25; }}
  .badge {{ font-size: 10.5px; padding: 2px 7px; border-radius: 99px; background: rgba(56,189,248,0.16); color: var(--accent); border: 1px solid rgba(56,189,248,0.35); white-space: nowrap; }}
  .sub {{ font-size: 11px; color: var(--muted); line-height: 1.45; margin-bottom: 10px; }}
  .sec-title {{ font-size: 11px; font-weight: 700; letter-spacing: 0.04em; color: var(--muted); text-transform: uppercase; margin: 11px 0 6px; padding-top: 8px; border-top: 1px solid var(--border); }}
  .btn-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }}
  button {{
    background: var(--btn); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 6px; font-size: 11.5px; font-weight: 600; cursor: pointer;
    transition: all 0.14s ease;
  }}
  button:hover, button.active {{ background: var(--btn-hover); color: #fff; border-color: var(--accent); }}
  .ctrl {{ margin: 8px 0; }}
  .ctrl-hdr {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px; font-size: 12px; font-weight: 600; }}
  .ctrl-val {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--accent); font-size: 11.5px; }}
  input[type=range] {{ width: 100%; accent-color: var(--accent); cursor: pointer; }}
  .chk-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px 8px; }}
  .chk {{ display: flex; align-items: center; gap: 6px; font-size: 12px; cursor: pointer; user-select: none; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; border: 1px solid rgba(255,255,255,0.25); }}
  #inspect-card {{
    margin-top: 10px; padding: 10px 11px; background: var(--card); border-radius: 8px;
    border-left: 3px solid #f59e0b; font-size: 11.5px; line-height: 1.5;
  }}
  #inspect-card b {{ color: var(--accent); }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 8px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 6px 7px; text-align: center; }}
  .kpi .v {{ font-size: 13px; font-weight: 700; color: var(--accent); font-family: ui-monospace, monospace; }}
  .kpi .k {{ font-size: 10px; color: var(--muted); margin-top: 1px; }}
  #topbar {{
    position: fixed; top: 14px; right: 14px; display: flex; gap: 6px; z-index: 20;
  }}
  #footer-hint {{
    position: fixed; bottom: 12px; right: 14px; background: var(--panel); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 11px; font-size: 11px; color: var(--muted); backdrop-filter: blur(8px); z-index: 20;
  }}
  #loading {{
    position: fixed; inset: 0; display: flex; align-items: center; justify-content: center;
    background: var(--bg); z-index: 100; font-size: 15px; font-weight: 600; color: var(--accent);
  }}
</style>
</head>
<body>
<div id="loading">正在解压并加载 19 个 AP214 STEP B-Rep 精密实体...</div>
<div id="canvas-wrap"></div>

<div id="topbar">
  <button id="btn-panel" onclick="toggleSidebar()">收起左侧面板</button>
  <button id="btn-theme" onclick="toggleTheme()">切换亮色图纸模式</button>
  <button id="btn-wire" onclick="toggleWireframe()">CAD 线框叠加</button>
  <button id="btn-spin" onclick="toggleAutoSpin()">自动慢旋</button>
</div>

<div id="sidebar">
  <div class="hdr">
    <h1>FLUXVortex V4.4-C2<br/>30 mm 水平共面机翼 CAD</h1>
    <span class="badge">AP214 STEP · 1:1 mm</span>
  </div>
  <div class="sub">
    基准原点 <b>O<sub>boom</sub> = (0,0,0) mm</b>（机身主梁最前端）<br/>
    主梁/斜副梁/Ø1.5 前缘杆共面于水平弦面 <b>Z = +48.0 mm</b>
  </div>

  <div class="kpi-row">
    <div class="kpi"><div class="v">SF = 4.06</div><div class="k">普通 T300 碳管余量</div></div>
    <div class="kpi"><div class="v">+2.69 mm</div><div class="k">上翼面最小法向净空</div></div>
    <div class="kpi"><div class="v">91.7 min</div><div class="k">理论巡航续航 (222Wh)</div></div>
  </div>

  <div class="sec-title">工程相机视角预设</div>
  <div class="btn-grid">
    <button id="v-iso" class="active" onclick="setView('iso')">3/4 等轴测</button>
    <button id="v-top" onclick="setView('top')">1:1 俯视图</button>
    <button id="v-root" onclick="setView('root')">根肋 R0 剖面</button>
    <button id="v-yjoint" onclick="setView('yjoint')">η=0.75 三通</button>
    <button id="v-tip" onclick="setView('tip')">翼尖 Ø1.5 杆</button>
    <button id="v-bottom" onclick="setView('bottom')">仰视半管外露</button>
  </div>

  <div class="sec-title">实时剖切 · 爆炸图 · 蒙皮透明</div>
  <div class="ctrl">
    <div class="ctrl-hdr">
      <label style="display:flex;align-items:center;gap:6px;cursor:pointer;">
        <input id="chk-clip" type="checkbox" onchange="updateClip()"/> 启用展向 Y 剖切面
      </label>
      <span id="val-clip" class="ctrl-val">Y = 1160 mm</span>
    </div>
    <input id="sl-clip" type="range" min="35" max="1160" value="1160" step="1" oninput="document.getElementById('chk-clip').checked=true; updateClip();"/>
  </div>

  <div class="ctrl">
    <div class="ctrl-hdr"><span>装配爆炸图 (Exploded View)</span><span id="val-exp" class="ctrl-val">0%</span></div>
    <input id="sl-exp" type="range" min="0" max="100" value="0" step="1" oninput="updateExplode()"/>
  </div>

  <div class="ctrl">
    <div class="ctrl-hdr"><span>E378 气动蒙皮不透明度</span><span id="val-skin" class="ctrl-val">34%</span></div>
    <input id="sl-skin" type="range" min="0" max="85" value="34" step="1" oninput="updateSkinOpacity()"/>
  </div>

  <div class="sec-title">零部件显隐控制（19 个 B-Rep 实体）</div>
  <div class="chk-grid">
    <label class="chk"><input type="checkbox" checked onchange="toggleGroup('main_spar', this.checked)"/><span class="dot" style="background:#1e293b"></span>主碳梁 Ø18→14→10</label>
    <label class="chk"><input type="checkbox" checked onchange="toggleGroup('rear_spar', this.checked)"/><span class="dot" style="background:#f59e0b"></span>斜副梁 Ø10→8</label>
    <label class="chk"><input type="checkbox" checked onchange="toggleGroup('le_rod', this.checked)"/><span class="dot" style="background:#06b6d4"></span>Ø1.5 前缘细杆</label>
    <label class="chk"><input type="checkbox" checked onchange="toggleGroup('ribs', this.checked)"/><span class="dot" style="background:#64748b"></span>9× E378 镂空翼肋</label>
    <label class="chk"><input type="checkbox" checked onchange="toggleGroup('hardware', this.checked)"/><span class="dot" style="background:#dc2626"></span>CNC 枢纽 / 三通</label>
    <label class="chk"><input type="checkbox" checked onchange="toggleGroup('skin', this.checked)"/><span class="dot" style="background:#38bdf8"></span>E378 曲面蒙皮</label>
    <label class="chk"><input type="checkbox" checked onchange="toggleHelpers(this.checked)"/><span class="dot" style="background:#22c55e"></span>弦平面 Z=+48 & 轴</label>
  </div>

  <div id="inspect-card">
    <b>点击任意 3D 零部件查看精密参数</b><br/>
    数据源：<code>v44_c2_left_wing_full_with_e378_skin.stp</code><br/>
    支持左键旋转 · 右键平移 · 滚轮缩放 · 拖动 Y 剖切面直看任意翼肋截面套环。
  </div>
</div>

<div id="footer-hint">左键：旋转 | 右键：平移 | 滚轮：缩放 | 点击零件：高亮与坐标查询 | 1 单位 = 1 mm</div>

<script>{three_js}</script>
<script>{orbit_js}</script>
<script>
const SOLIDS = {payload_json};

async function decodeGzipB64(b64) {{
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const ds = new DecompressionStream('gzip');
  const stream = new Response(bytes).body.pipeThrough(ds);
  return await new Response(stream).arrayBuffer();
}}

// Scene setup (+Z Up aerospace convention matching O_boom!)
const wrap = document.getElementById('canvas-wrap');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1120);

const camera = new THREE.PerspectiveCamera(34, window.innerWidth / window.innerHeight, 2, 8000);
camera.up.set(0, 0, 1);

const renderer = new THREE.WebGLRenderer({{ antialias: true, powerPreference: 'high-performance' }});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.localClippingEnabled = true;
renderer.outputEncoding = THREE.sRGBEncoding;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;
wrap.appendChild(renderer.domElement);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxDistance = 3600;
controls.minDistance = 40;

// 3-Point Studio CAD Lighting
const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.85);
scene.add(hemi);
const keyLight = new THREE.DirectionalLight(0xffffff, 1.25);
keyLight.position.set(500, -600, 950);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.65);
fillLight.position.set(-700, 1400, 450);
scene.add(fillLight);
const rimLight = new THREE.DirectionalLight(0xfef08a, 0.45);
rimLight.position.set(200, 900, -450);
scene.add(rimLight);

// Reference helpers: Horizontal Wing Chord Symmetry Plane Z = +48.0 mm + Grid + O_boom triad
const helperGroup = new THREE.Group();
const gridPlane = new THREE.GridHelper(1600, 32, 0x334155, 0x1e293b);
gridPlane.rotation.x = Math.PI / 2;
gridPlane.position.set(-300, 580, 48.0);
helperGroup.add(gridPlane);

const chordSheet = new THREE.Mesh(
  new THREE.PlaneGeometry(460, 1180),
  new THREE.MeshBasicMaterial({{ color: 0x38bdf8, transparent: true, opacity: 0.045, side: THREE.DoubleSide, depthWrite: false }})
);
chordSheet.position.set(-310, 595, 48.0);
helperGroup.add(chordSheet);

// O_boom origin axis triad (red=+X fwd, green=+Y left wing, blue=+Z up)
const axesO = new THREE.AxesHelper(160);
helperGroup.add(axesO);
// Wing-root LE marker at (-130, 35, 48)
const leMarker = new THREE.Mesh(
  new THREE.SphereGeometry(4.5, 16, 12),
  new THREE.MeshBasicMaterial({{ color: 0x22c55e }})
);
leMarker.position.set(-130, 35, 48);
helperGroup.add(leMarker);
scene.add(helperGroup);

// Live Spanwise Clipping Plane (keeps Y <= y_clip)
const clipPlaneY = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1160);
const clipVisual = new THREE.Mesh(
  new THREE.PlaneGeometry(450, 120),
  new THREE.MeshBasicMaterial({{ color: 0xf43f5e, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }})
);
clipVisual.rotation.x = Math.PI / 2;
clipVisual.position.set(-305, 1160, 52);
clipVisual.visible = false;
scene.add(clipVisual);

// Part containers
const partMeshes = [];
const wireMeshes = [];
const groupMap = {{ main_spar: [], rear_spar: [], le_rod: [], ribs: [], hardware: [], skin: [] }};
let selectedMesh = null;
let wireVisible = false;
let autoSpin = false;

async function loadAllSolids() {{
  for (const s of SOLIDS) {{
    const buf = await decodeGzipB64(s.gz_b64);
    const dv = new DataView(buf);
    const nV = dv.getUint32(0, true);
    const nI = dv.getUint32(4, true);
    const offPos = 8;
    const offNrm = offPos + nV * 3 * 4;
    const offIdx = offNrm + nV * 3 * 4;

    const pos = new Float32Array(buf, offPos, nV * 3);
    const nrm = new Float32Array(buf, offNrm, nV * 3);
    const idx = new Uint32Array(buf, offIdx, nI);

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
    geom.setIndex(new THREE.BufferAttribute(idx, 1));
    geom.computeBoundingSphere();

    const isSkin = (s.group === 'skin');
    const mat = new THREE.MeshStandardMaterial({{
      color: new THREE.Color(s.color),
      metalness: s.metal,
      roughness: s.rough,
      transparent: isSkin,
      opacity: s.opacity,
      side: THREE.DoubleSide,
      depthWrite: !isSkin,
      clippingPlanes: [],
      clipShadows: true,
    }});

    const mesh = new THREE.Mesh(geom, mat);
    mesh.userData = {{ meta: s, baseColor: new THREE.Color(s.color), explodeVec: new THREE.Vector3(...s.explode) }};
    scene.add(mesh);
    partMeshes.push(mesh);
    groupMap[s.group].push(mesh);

    // Subtle CAD edge wireframe overlay (toggled by user)
    if (!isSkin) {{
      const edgeGeo = new THREE.EdgesGeometry(geom, 28);
      const edgeMat = new THREE.LineBasicMaterial({{ color: 0x94a3b8, transparent: true, opacity: 0.38, clippingPlanes: [] }});
      const edges = new THREE.LineSegments(edgeGeo, edgeMat);
      edges.visible = false;
      mesh.add(edges);
      wireMeshes.push(edges);
    }}
  }}
  document.getElementById('loading').style.display = 'none';
  setView('iso');
}}

// Camera animation
let camAnim = null;
function setView(mode) {{
  document.querySelectorAll('.btn-grid button').forEach(b => b.classList.remove('active'));
  const btn = document.getElementById('v-' + mode);
  if (btn) btn.classList.add('active');

  const views = {{
    iso:    {{ pos: [580, -380, 560],   tgt: [-310, 390, 52],  clip: null }},
    top:    {{ pos: [-305, 440, 1780],  tgt: [-305, 440, 48],  clip: null }},
    root:   {{ pos: [-340, 440, 72],    tgt: [-335, 69, 52],   clip: 73 }},
    yjoint: {{ pos: [-25, 650, 215],    tgt: [-215, 860, 52],  clip: null }},
    tip:    {{ pos: [25, 955, 165],     tgt: [-220, 1105, 52], clip: null }},
    bottom: {{ pos: [360, -280, -400],  tgt: [-305, 390, 48],  clip: null }},
  }};
  const v = views[mode] || views.iso;
  if (v.clip !== null) {{
    document.getElementById('chk-clip').checked = true;
    document.getElementById('sl-clip').value = String(v.clip);
    updateClip();
  }} else if (mode !== 'root' && document.getElementById('sl-clip').value == '73') {{
    document.getElementById('chk-clip').checked = false;
    document.getElementById('sl-clip').value = '1160';
    updateClip();
  }}
  camAnim = {{
    t0: performance.now(), dur: 420,
    p0: camera.position.clone(), p1: new THREE.Vector3(...v.pos),
    t_0: controls.target.clone(), t_1: new THREE.Vector3(...v.tgt),
  }};
}}

function updateClip() {{
  const en = document.getElementById('chk-clip').checked;
  const yv = parseFloat(document.getElementById('sl-clip').value);
  document.getElementById('val-clip').textContent = en ? `Y ≤ ${{yv.toFixed(0)}} mm` : '未启用 (全展长)';
  clipPlaneY.constant = yv;
  clipVisual.position.y = yv;
  clipVisual.visible = en;
  const arr = en ? [clipPlaneY] : [];
  for (const m of partMeshes) m.material.clippingPlanes = arr;
  for (const w of wireMeshes) w.material.clippingPlanes = arr;
}}

function updateExplode() {{
  const f = parseFloat(document.getElementById('sl-exp').value) / 100.0;
  document.getElementById('val-exp').textContent = Math.round(f * 100) + '%';
  for (const m of partMeshes) {{
    m.position.copy(m.userData.explodeVec).multiplyScalar(f);
  }}
}}

function updateSkinOpacity() {{
  const v = parseFloat(document.getElementById('sl-skin').value);
  document.getElementById('val-skin').textContent = Math.round(v) + '%';
  for (const m of groupMap.skin) {{
    m.material.opacity = v / 100.0;
    m.visible = v > 0 && document.querySelector("input[onchange*=\\'skin\\']").checked;
  }}
}}

function toggleGroup(grp, show) {{
  for (const m of (groupMap[grp] || [])) m.visible = show;
}}
function toggleHelpers(show) {{ helperGroup.visible = show; }}
function toggleWireframe() {{
  wireVisible = !wireVisible;
  document.getElementById('btn-wire').classList.toggle('active', wireVisible);
  for (const w of wireMeshes) w.visible = wireVisible;
}}
function toggleAutoSpin() {{
  autoSpin = !autoSpin;
  controls.autoRotate = autoSpin;
  controls.autoRotateSpeed = 1.1;
  document.getElementById('btn-spin').classList.toggle('active', autoSpin);
}}
function toggleTheme() {{
  const isLight = document.body.classList.toggle('light');
  scene.background = new THREE.Color(isLight ? 0xf1f5f9 : 0x0b1120);
  document.getElementById('btn-theme').textContent = isLight ? '切换暗色展厅模式' : '切换亮色图纸模式';
}}
function toggleSidebar() {{
  const sb = document.getElementById('sidebar');
  const hidden = sb.style.display === 'none';
  sb.style.display = hidden ? 'block' : 'none';
  document.getElementById('btn-panel').textContent = hidden ? '收起左侧面板' : '展开左侧面板';
}}

// Raycaster click-to-inspect
const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();
let downXY = [0, 0];
renderer.domElement.addEventListener('pointerdown', e => {{ downXY = [e.clientX, e.clientY]; }});
renderer.domElement.addEventListener('pointerup', e => {{
  if (Math.hypot(e.clientX - downXY[0], e.clientY - downXY[1]) > 5) return;
  mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
  mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(mouse, camera);
  const vis = partMeshes.filter(m => m.visible && m.userData.meta.group !== 'skin');
  const hits = raycaster.intersectObjects(vis, false);
  if (selectedMesh) {{
    selectedMesh.material.emissive.setHex(0x000000);
    selectedMesh = null;
  }}
  if (hits.length > 0) {{
    selectedMesh = hits[0].object;
    selectedMesh.material.emissive.setHex(0x1d4ed8);
    const md = selectedMesh.userData.meta;
    const [b0, b1] = md.bounds_mm;
    document.getElementById('inspect-card').innerHTML =
      `<b>${{md.name}}</b><br/>` +
      `规格：${{md.spec}}<br/>` +
      `估算单件质量：<b>${{md.mass_g}} g</b> | 三角面：${{md.n_tris.toLocaleString()}}<br/>` +
      `O<sub>boom</sub> 包围盒 [mm]：<br/>` +
      `X:[${{b0[0]}}, ${{b1[0]}}] · Y:[${{b0[1]}}, ${{b1[1]}}] · Z:[${{b0[2]}}, ${{b1[2]}}]`;
  }}
}});

window.addEventListener('resize', () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});

function animate(now) {{
  requestAnimationFrame(animate);
  if (camAnim) {{
    const u = Math.min((now - camAnim.t0) / camAnim.dur, 1.0);
    const e = 1 - Math.pow(1 - u, 3);
    camera.position.lerpVectors(camAnim.p0, camAnim.p1, e);
    controls.target.lerpVectors(camAnim.t_0, camAnim.t_1, e);
    if (u >= 1.0) camAnim = null;
  }}
  controls.update();
  renderer.render(scene, camera);
}}

loadAllSolids();
requestAnimationFrame(animate);
</script>
</body>
</html>
"""


def main() -> None:
    packed = pack_step_solids(STP_PATH)
    html = build_html(packed)
    out_repo = OUT_DIR / "v44_c2_wing_threejs_viewer.html"
    out_anti = ANTI_DIR / "v44_c2_wing_threejs_viewer.html"
    out_repo.write_text(html, encoding="utf-8")
    shutil.copy2(out_repo, out_anti)
    print(f"Saved 100% offline Three.js Studio HTML ({out_repo.stat().st_size / 1024:.1f} KB):")
    print(f"  - {out_repo}")
    print(f"  - {out_anti}")


if __name__ == "__main__":
    main()
