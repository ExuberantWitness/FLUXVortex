# FLUXVortex & V4.1 Cloud-Owl 36-DOF 双足扑翼飞行器工程交接手册 (`HANDOFF.md`)

> **版本状态**：`V4.1 Cloud-Owl` 冻结基线（2026-11-30）
> **仓库地址**：`https://github.com/ExuberantWitness/FLUXVortex`
> **核心交付物**：GPU 非定常涡格/前缘涡求解器（`FLUXVortex V5M-LEV`）+ Newton 1.4 零拷贝耦合 + GPU 复合梁有限元 + **500 Hz 在线 18 肋瞬态应力恢复双系统协同设计平台** + `V4.1` 36-DOF 自主奔跑起飞-巡航-尾先护云台着陆扑翼飞行器全套模型、策略、高清仿真视频与 24 页学术论文（`paper/fluxvortex_alphaxiv.pdf`）。

![V4.1 Cloud-Owl Hardware Equipment Layout 3-View](artifacts/experiment/20261130_v4_cloudowl_tailfirst/v41_cloudowl_equipment_layout_3view.png)

---

## 1. 坐标系定义与整机总体参数

### 1.1 机体坐标系约定（Torso Body Frame）
- **原点 `(0, 0, 0)`**：机翼肩部基准面中心（翼根前缘位于 `x = +30.0 mm`，左右 LUMOS 扑动主铰链位于 `(x, y, z) = (+32.0, ±35.0, +2.0) mm`）。
- **坐标轴**：`+X` 指向机头前方，`+Y` 指向左翼（Port），`+Z` 指向机背上方（Dorsal）；严格右手系（与 MuJoCo MJCF 100% 一致）。
- **单位**：表内几何位置与尺寸统一为 **`mm`**，质量为 **`g` / `kg`**，角度为 **`deg`**，力矩为 **`N·m`**。

### 1.2 整机几何、质量、重心与气动总表（实测自冻结 V4.1 MJCF）

| 参数类别 | 参数项 | 数值 | 工程说明 |
| :--- | :--- | :--- | :--- |
| **总重与载荷** | 起飞总重 $M$ | **`3.954 kg` (`3,953.9 g`)** | 较 V2.1 (`4.178 kg`) 减重 `224 g` (`-5.4%`)；V4.1 闭环加固净增重仅 `+7.7 g` |
| | 有效翼面积 $S$ / 翼载荷 | `0.778 m²` / `5.08 kg/m²` (`49.84 N/m²`) | Cloud Owl Fig. 7 数字化曲线等比例缩放 |
| **外形包络** | 有效展长 $b$ / 翼尖总展长 | `2,262.0 mm` / **`2,332.0 mm`** | 含机身肩部铰链偏置 `±35 mm`；展弦比 $\mathrm{AR}=6.577$ |
| | 全机总长 $L$ | **`1,495.0 mm`** | 机头整流罩前端 `+305 mm` 至上翘尾梁末端 `-1,190 mm` |
| | 站立机腹离地 / 机身基准高 | `z_torso = 490.7 mm`（站立翼尖 `+1,092 mm`） | 站立机翼 `+32°` 上反，全程杜绝地面触碰 |
| | 翼根弦长 / 翼尖弦长 / MAC | `366.7 mm` / `119.9 mm` / **`351.8 mm`** | 92% 弯度单面 Eppler E378（最大弯度 `7.36%c`） |
| **重心与惯量** | 站立构型重心 $\mathrm{CG}_{\mathrm{stand}}$ | **`(-54.5, 0.0, -8.7) mm`** | 机翼 `+32°`、双腿站立 |
| | 巡航收腿构型重心 $\mathrm{CG}_{\mathrm{cruise}}$ | **`(-58.9, 0.0, -34.0) mm`** | 机翼 `0°`、双腿 100% 水平后收（`Δx` 仅 `4.4 mm`） |
| | 机身主惯量 $(I_{xx}, I_{yy}, I_{zz})$ | `(0.044, 0.115, 0.128) kg·m²` | Torso 刚体自身主惯量（含电池、飞控、LUMOS、云台） |
| **自由度与驱动** | 系统自由度 / 执行器总数 | **`36-DOF` (`nq=37, nv=36`) / `10` 执行器** | 8 主电机（2 翼 + 6 腿）+ 2 个 V 尾 `38%c` 活动舵机 |
| **3D 气动稳定性** | 静稳定裕度 $\mathrm{SM}$ / 尾容积 $V_H$ | **`25.8%`** / `0.521` | 3D Biot-Savart 尾涡干扰 VLM 校核（$\varepsilon = 4.17^\circ$） |
| | 6-DOF 稳定与操纵导数 | $C_{L_\alpha}=5.302$, $C_{m_\alpha}=-1.369$, $C_{m_q}=-11.86$ | $C_{n_\beta}=+0.0301$, $C_{l_\beta}=-0.0219$, $C_{m_{\delta_e}}=+1.636$, $C_{n_{\delta_r}}=+0.1149$ (`/rad`) |

---

## 2. 关键设备布置位置、外形尺寸与机电参数明细

完整机器可读版本同步保存于 [`artifacts/experiment/20261130_v4_cloudowl_tailfirst/v41_cloudowl_hardware_layout_spec.json`](artifacts/experiment/20261130_v4_cloudowl_tailfirst/v41_cloudowl_hardware_layout_spec.json)。

### 2.1 整机关键设备安装坐标与尺寸表（Torso 坐标系，单位 `mm` / `g`）

| 编号 | 分系统 | 设备名称与型号 | 数量 | 总重 (`g`) | 安装中心坐标 `(x, y, z)` [`mm`] | 外形/几何尺寸 [`mm`] | 关键机电参数与安装约束 |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **EQ-01** | 载荷/感知 | 头部三轴增稳光电云台 | 1 | `177.0` | `(+245.0, 0.0, -50.0)` | 球体 `Ø64` + 镜头 `Ø30×18`（底部 `z=-82`） | 安装于机头隔框；由尾先着陆保护（实测最低离地 `+163 mm`，0 次触地） |
| **EQ-02** | 扑翼动力 | **LUMOS-P-60-30** 直驱扑翼电机（左/右） | 2 | `1,140.0` | `(+12.0, ±35.0, +10.0)` | 单台 `Ø64 × 58`（裸机 `570 g` / 含座 `600 g`） | `48 V`，`30:1` 行星减速，额定 `22.8 N·m` / 控限 `60 N·m` / 峰值 `102 N·m`，`160 rpm`；主铰链 `(+32, ±35, +2)`，行程 `-54°..+79°` |
| **EQ-03** | 能源系统 | **48 V 222 Wh** 高倍率动力电池（滑轨调心） | 1 | `500.0` | `(-46.9, 0.0, -12.0)` | `140 × 64 × 48`（滑轨可调 `±25 mm`） | 位于整流罩中段腹仓，可前后微调配平静稳定裕度（`SM=25.8%`） |
| **EQ-04** | 航电飞控 | 主飞控 + IMU + 双路 CAN-FD 配电板 | 1 | `100.0` | `(-75.0, 0.0, +26.0)` | `72 × 46 × 22`（减震安装板） | 置于电池上方贴近重心，运行 100 Hz PPO + 500 Hz 阻抗与在线翼肋应力监测 |
| **EQ-05** | 通信链路 | 三合一数字图数传 / 遥控链路（VTX/Data/RC） | 1 | `132.0` | `(-140.0, 0.0, +20.0)` | `78 × 48 × 18` | 位于飞控后方航电舱，双偶极子天线由机背整流罩引出 |
| **EQ-06** | 腿部作动 | **宇树 YS-342026-J288** 髋滚转舵机 + `5:1` 外减速（左/右） | 2 | `136.0` | `(-71.0, ±78.3, -83.4)` | 舵机 `20 × 34 × 26` + 减速壳 `Ø30×32`（`68 g`/侧） | `25.2 V`，峰值 `6.75 N·m`（`η=0.90`），行程 `±32°`；负责站立侧倾与侧风抗滚（地面饱和率 `2.8%`） |
| **EQ-07** | 腿部作动 | **LM-N-3806-25** 髋俯仰关节电机（左/右） | 2 | `386.0` | `(-71.0, ±78.3, -83.4)` | 单台 `Ø42 × 46.4`（`193 g`/台） | `48 V CAN FD`，`25:1`，额定 `2.7 N·m` / 峰值 `9.0 N·m`，空载 `239.7 rpm`，行程 `-85°..+112°`（地面饱和率 `6.5%`, RMS `3.56 N·m`） |
| **EQ-08** | 腿部作动 | **LM-N-3806-25** 近端膝俯仰电机 + 同步带/连杆（左/右） | 2 | `386.0` | `(-107.0, ±78.3, -93.4)` | 单台 `Ø42 × 46.4`（`193 g`/台，集束于髋部） | 89% 腿重集中于髋部降低腿惯量；行程 `-138°..-3°`；配 `3.6 N·m/rad` 膝腱卸载（地面饱和率 `12.1%`, RMS `4.28 N·m`） |
| **EQ-09** | 双足起落 | 3-DOF 反膝点足碳纤双腿 + 单向并行膝卸载腱（左/右） | 2 | `135.5` | `(-71.0, ±78.3, -83.4 → -553.3)` | 大腿 `Ø14×12×217.2`；小腿 `Ø12×10×252.7`；硅胶球足 `Ø44` | 已删 `ankle_pitch` & `hip_yaw` 减重 `216 g`；`14 g`/对单向膝腱（`q_eq=-15°`，巡航水平后收时 100% 松弛无阻力） |
| **EQ-10** | 弹性卸载 | 腹侧扑翼弹性卸载乳胶绳组件（左/右） | 2 | `43.0` | 机身 `(+10, ±20, -68)` → 翼面 `(+32, ±235, -8)` | 单翼 `3× Ø6×3 mm` 天然乳胶管（`k=0.55 N·m/rad, φ_eq=-12°`） | 辅助下扑产生升力、削峰 LUMOS 瞬态与均方根力矩 |
| **EQ-11** | 机身主结构 | 流线型 PLA-Aero 整流罩 + 加长上翘碳纤脊梁 | 1 | `266.0` | `x: +305 → -1,190`, `y: 0`, `z: -84 → +60` | 罩 `695×160×144`（`62 g`）；前梁 `Ø22×20` (`+160..-450, z=-46`)；后上翘梁 `Ø21×19` (`-450..-1190, z=-46..+54`) | 含 `68 g` CNC 电机/髋部中央鞍座与 `~136 g` 全长 `1,354 mm` 主脊梁（尾部抬升 `+86 mm` 彻底杜绝大迎角拉平擦地） |
| **EQ-12** | 着陆保护 | 弹性碳纤/硅胶尾橇 + 腹侧碳纤龙骨滑橇 | 1 | `34.0` | 尾橇 `(-780.0, 0.0, -95.0)`；腹橇 `(-80.0, 0.0, -100.0)` | 尾橇球垫 `Ø36`（底面 `z=-113`）+ V 形碳撑杆；腹橇 `280×164×24` | `+22°..+28°` 拉平时尾橇率先吸能触地，形成稳定 `+14.8°` 后三点停机姿态护头 |
| **EQ-13** | 紧凑 V 尾 | 零间隙加长臂 V 尾 + 两片 `38%c` 活动方向升降舵 + 2 舵机 | 1 | `68.0` | 翼面根 `(-1050.0, ±6.0, +64.0)`；舵机 `(-1070, ±17, +48)` | 尾臂 `L_vt=1,080`；投影展 `660`（单叶 `430.8 @ Γ=40°`）；根弦 `236` / 梢弦 `164`（均弦 `200`）；活动舵 `38%c`（`±38°`）；舵机 `32×16×22` | 经 `x=-980..-1190` 碳抱箍鞍座与尾梁 **0 mm 贴合**；较 V3 投影面积缩小 **`-42.0%`**，尾表面 `40 g` + 2 舵机 `28 g` |
| **EQ-14** | 柔性扑翼 | Cloud-Owl 曲线双碳梁柔性机翼 + 18 镂空 X-CCF 翼肋 | 2 | `428.4` | 根铰链 `(+32.0, ±35.0 → ±1,166.0, +2.0)` | 主梁 `Ø22×20 (η≤0.384) → Ø12×10`（位于 `4.5%c`）；副梁 `Ø8×6 (η≤0.66) → Ø6×4.5 (η≤0.90)`（位于 `33%c`）；`1.2 mm` Icarex PC31 膜 | 全部 18 肋统一单卷 `FibreSeek X-CCF`（`173.0 g`/双翼）；500 Hz 在线 FEM 10 工况最劣 $\min_t \mathrm{SF}=2.73$，疲劳寿命 $\ge 6.86\times 10^6\text{ h}$ |

> **质量总计校验**：`177.0 + 1140.0 + 500.0 + 100.0 + 132.0 + 136.0 + 386.0 + 386.0 + 135.5 + 43.0 + 266.0 + 34.0 + 68.0 + 428.4 = 3,931.9 g`（另含线束、紧固件、胶接余量 `22.0 g`，精确闭环至 MJCF 模型总重 **`3,953.9 g = 3.954 kg`**）。

---

### 2.2 V4.1 机翼 18 根镂空 Warren 桁架 3D 打印翼肋制造与在线 FEM 参数表（单翼 9 站，左右对称）

全部 18 根翼肋均采用单卷连续碳纤维 FDM 耗材 **`FibreSeek X-CCF`**（实测各向异性折减许用参数：$E=22.0\text{ GPa}$，$\sigma_t=180\text{ MPa}$，$\sigma_c=135\text{ MPa}$，$\tau=36\text{ MPa}$，$\rho=1,280\text{ kg/m}^3$；5 孔 Warren 桁架减重窗，圆角应力集中 $K_t=1.45$）。直接打印用 STL 位于 [`artifacts/experiment/20261130_v4_cloudowl_tailfirst/v4_meshes/rib_v4_0.stl` .. `rib_v4_8.stl`](artifacts/experiment/20261130_v4_cloudowl_tailfirst/v4_meshes/)。

| 肋站 | 无量纲展向 $\eta$ | 距机轴 $y$ [`mm`] | 弦长 $c$ [`mm`] | 前缘主梁 / 33%c 副梁 [`mm`] | 截面尺寸 `w_y / h_cap / h_web / h_bat` [`mm`] | 单肋重 [`g`] | 静态 $3.375g$ SF | **在线 500 Hz 10 工况最劣 SF** | 实测峰值气动/惯性载荷 & 加速度 | ASTM E1049 疲劳寿命 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** | `0.04` | `80.2` | `366.7` | `Ø22` / `Ø8` (2-spar) | `2.8 / 3.2 / 2.0 / 2.6` | `10.61` | `8.83` | **`15.76`** | `5.7 N` / `1.6 N` (`14.4g`) | `> 1.0×10^7 h` |
| **R1** | `0.16` | `216.0` | `367.0` | `Ø22` / `Ø8` (2-spar) | `2.8 / 3.2 / 2.0 / 2.6` | `10.62` | `8.95` | **`13.01`** | `6.9 N` / `4.8 N` (`42.3g`) | `> 1.0×10^7 h` |
| **R2** | `0.28` | `351.7` | `367.0` | `Ø22` / `Ø8` (2-spar) | `2.8 / 3.2 / 2.0 / 2.6` | `10.62` | `9.20` | **`8.48`** | `10.3 N` / `6.6 N` (`58.4g`) | `> 1.0×10^7 h` |
| **R3** | `0.40` | `487.4` | `365.1` | `Ø12` / `Ø8` (2-spar) | `2.8 / 3.2 / 2.0 / 2.6` | `9.91` | `9.92` | **`8.23`** | `10.9 N` / `6.7 N` (`60.6g`) | `> 1.0×10^7 h` |
| **R4** | `0.52` | `623.1` | `363.5` | `Ø12` / `Ø8` (2-spar) | `2.4 / 3.2 / 2.0 / 2.6` | `8.45` | `10.31` | **`6.18`** | `13.9 N` / `5.4 N` (`55.8g`) | `> 1.0×10^7 h` |
| **R5** | `0.64` | `758.8` | `370.5` | `Ø12` / `Ø8` (2-spar) | `2.4 / 3.2 / 2.0 / 2.6` | `8.61` | `11.72` | **`5.56`** | `15.7 N` / `4.9 N` (`49.6g`) | `> 1.0×10^7 h` |
| **R6** | `0.76` | `894.6` | `357.1` | `Ø12` / `Ø6` (2-spar) | `2.8 / 3.9 / 2.0 / 3.0` | `11.29` | `9.22` | **`2.88`** (`54.3 MPa`) | `20.2 N` / `5.5 N` (`45.3g`) | `> 1.0×10^7 h` |
| **R7** | `0.87` | `1,019.0` | `299.3` | `Ø12` / `Ø6` (2-spar) | `2.8 / 3.9 / 2.0 / 3.0` | `9.59` | `11.50` | **`2.73`** (`58.4 MPa`) | `20.1 N` / `4.8 N` (`48.1g`) | **`6.86×10^6 h`** |
| **R8** | `0.96` | `1,120.8` | `192.6` | `Ø12` / `无` (1-spar) | `2.8 / 4.0 / 2.0 / 3.0` | `6.82` | `15.10` | **`3.78`** (`39.9 MPa`) | `10.9 N` / `3.6 N` (`54.2g`) | `> 1.0×10^7 h` |

---

## 3. 如何使用 FLUXVortex 与当前 V4.1 飞行器模型

### 3.1 环境依赖与快速安装

推荐使用 Python `3.10+` 与 NVIDIA CUDA 12/13 GPU（全部基准已于单张消费级 RTX 4090 D 验证通过）：

```bash
# 1. 克隆仓库（拉取包含 V4.1 与协同设计平台的分支）并安装 FLUXVortex 核心包
git clone -b run/q16-lev-tev-pc-fsi-20260821 https://github.com/ExuberantWitness/FLUXVortex.git
cd FLUXVortex
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[gpu]"

# 2. 安装 V4.1 协同设计、RL、物理仿真与 Google Filament PBR 渲染依赖
pip install torch mujoco>=4.0.1 warp-lang>=1.14 pillow matplotlib pytest
# (可选，用于 Newton 1.4 零拷贝耦合与 N=128 GPU 并行基准):
# pip install newton-physics usd-core
# 系统工具（用于 MP4 编码）: sudo apt-get install -y ffmpeg
```

---

### 3.2 模块 A：运行 FLUXVortex 核心非定常气动 / FSI 求解器

FLUXVortex 核心源码位于 `src/fluxvortex/`（含 GPU 聚合 Biot-Savart 涡格核 `V5M-LEV`、LESP 前缘涡脱落、Q16-ANCF 柔性薄膜壳 FSI、3-DOF 模态气弹、精确三段折叠与飞轮 BLDC 推进配平器）：

```bash
# 1. 运行核心 CPU 单元测试（翼/尾几何、Eq. S1 FSF 折叠、飞轮 BLDC 推进与配平）
pytest -q tests/test_research_kinematics_cpu.py tests/test_propulsion_and_cruise_cpu.py tests/test_flexible_avian_fsi_cpu.py

# 2. 运行 GPU 聚合 Biot-Savart 核与 FSI 事务契约测试（需 CUDA GPU）
pytest -q tests/test_ring_kernel_v3_gpu.py tests/test_u1_fsi_transaction_gpu.py
```

---

### 3.3 模块 B：操作当前 V4.1 Cloud-Owl 飞行器全套工程流水线

全部 V4/V4.1 协同设计脚本位于 `platform/codesign/`，按以下 6 条命令即可端到端复现每一项结构、气动、控制与渲染交付物：

```bash
# Step 1: 运行 2D Frame/Truss 翼肋有限元 + 3D VLM 紧凑加长臂 V 尾稳定性审计 (~0.5 s)
python platform/codesign/v4_rib_fem_and_aero_audit.py

# Step 2: 从零重建全部 18 根镂空翼肋 STL、薄 E378 翼膜 STL、分离式 V 尾舵面 STL 与 V4.1 36-DOF MJCF (~2 s)
python platform/codesign/v4_cloudowl_env.py

# Step 3: 运行 500 Hz 在线 18 肋瞬态应力恢复 + 全 10 工况 SF(t) 与 ASTM E1049 Rainflow 疲劳审计 (~40 s)
python platform/codesign/v4_online_rib_stress_audit.py

# Step 4: 导出当前硬件布置 JSON 规格书与三视图工程蓝图 PNG (~2 s)
python platform/codesign/export_v41_hardware_layout.py

# Step 5: 渲染 MuJoCo 4.0.1 Google Filament PBR 高清全任务视频 + 0.25x 慢动作微距视频（含实时 18 肋 FEM 应力条 HUD，~33 s）
python platform/codesign/render_v4_cloudowl_filament.py

# Step 6 (可选): 从零复训 V4 尾先着陆 PPO 强化学习策略（16 核 CPU ~11 分钟；预训练权重已直接提供）
python platform/codesign/train_v4_cloudowl_policy.py
```

---

### 3.4 模块 C：双系统协同设计 Python API（二次开发 / RL 训练 / MDAO 接入）

当前平台严格解耦为两个标准子系统，便于直接接入外部 RL 框架、MDAO 优化器或 CAD/PCB 链路（FluxKernal / FLUXworkbenchDEV / FluxWeave / fluxpcb）：

$$\mathbf{u}_t = \mathcal{C}_{\mathrm{int}}(\mathbf{o}_t), \qquad \bigl(\mathrm{perf}_t,\;\mathbf{s}_t^{\mathrm{key}},\;\mathbf{o}_{t+1},\;d_t\bigr) = \mathcal{S}_{\mathrm{whole}}(\boldsymbol{\theta}_{\mathrm{design}},\,\mathbf{u}_t)$$

最小可运行调用示例（修改设计参数 $\boldsymbol{\theta}$、加载预训练策略并实时读取 500 Hz 18 肋安全系数）：

```python
import sys, torch, numpy as np
sys.path.insert(0, "platform/codesign")

from v4_cloudowl_env import DesignParamsV4, V4_OUT_DIR
from train_v4_cloudowl_policy import CoDesignEnvV4
import codesign_rl_platform_v3 as v3

# 1. 加载冻结设计参数与预训练 PPO 策略
ckpt = torch.load(V4_OUT_DIR / "avian_v4_cloudowl_tailfirst_ppo.pt", map_location="cpu", weights_only=False)
theta = DesignParamsV4(**ckpt["design_params"])
# 示例：可在此修改任何形态参数进行 MDAO 探索，例如 theta.vt_span_m = 0.71
prior_params = np.asarray(ckpt["prior_params"], dtype=np.float64)

policy = v3.PPOActorCriticV3()
policy.load_state_dict(ckpt["model_state_dict"])
policy.eval()

# 2. 构建整机系统（支持任意风场、跑道摩擦与质量扰动）
env = CoDesignEnvV4(theta, prior_params, wind_world=(-1.5, 0.0, 0.0), friction_scale=1.0, mass_scale=1.0)
env.ctrl_prior.res_scale = float(ckpt.get("res_scale", 0.22))
obs = env.reset()

# 3. 100 Hz 控制闭环（内部自动执行 500 Hz 2-Way FSI + 在线 18 肋 FEM 应力恢复！）
min_sf_mission = 99.0
while True:
    with torch.no_grad():
        act, _, _, _ = policy.get_action_and_value(torch.from_numpy(obs).unsqueeze(0), deterministic=True)
    perf, kstate, obs, done = env.step(act.squeeze(0).numpy())
    min_sf_mission = min(min_sf_mission, kstate.min_rib_sf)
    if done:
        break

print(f"结束时间={kstate.t:.2f}s | 停机俯仰={kstate.pitch_deg:+.1f}° | 云台离地={kstate.gimbal_z_m:+.3f}m | 全程最劣18肋SF={min_sf_mission:.2f}")
```

---

### 3.5 模块 D：GPU Newton 1.4 耦合与高速复合梁有限元（M1 / M2 / V3 基准）

```bash
# 1. GPU Warp 16 单元阶梯复合梁 Timoshenko FEM 筛选（101.85M evals/s，0.00005% 误差）
python platform/codesign/warp_structural_fem_m2.py

# 2. 100% GPU Newton 1.4 N=128 并行 34-DOF 扩展基准（175,378 env-substeps/s）
python platform/codesign/v3_gpu_newton_128_benchmark.py

# 3. 零拷贝 GPU Newton 1.4 <-> FLUXVortex 3D 涡粒子仿真 + 原生 OpenUSD 导出
python platform/codesign/run_newton_fluxvortex_v3_usd.py
```

---

## 4. 关键验证指标总览与已知边界

| 评估维度 | V3（34-DOF 腹橇基准） | **V4.1（36-DOF Cloud-Owl 尾先护云台）** | 备注 |
| :--- | :---: | :---: | :--- |
| **10 工况域随机化通过率** | `10/10` 严格通过 | **`8/10`**（水平尾梁 `9/10`） | 全部通过工况 **100% 尾先触地**、**0 次云台/翼尖触地**；暴露 `-42%` 小尾翼在 `+1.2 m/s` 顺风起飞时的低空速抬头力矩物理边界（需逆风起飞或尾展 `+8%`） |
| **名义腿部电机地面饱和率** | 髋 `5.0%` / 膝 `6.9%` / 滚 `0.0%` | 髋 `6.5%` / 膝 `12.1%` / 滚 `2.8%` | 较 V2.1 (`31.0% / 59.6% / 55.9% 踝`) 全面脱饱和 |
| **名义巡航 LUMOS 力矩** | `17.17 N·m` (饱和 `0.0%`) | `30.58 N·m` 峰 / `15.21 N·m` RMS (`0.0%` 饱和) | 100% 水平后收双腿 |
| **实时双向 FSI 变形幅度** | 弯 `6.5°` / 扭 `10.7°` / 鼓 `3.6°` | **弯 `15.4°` / 扭 `14.1°` / 鼓 `24.1°`** | 真实 Cloud-Owl 薄单面翼膜剧烈弹性呼吸 |
| **500 Hz 在线 18 肋最劣 SF** | 静态校核（未在线求解） | **名义 `2.76` / 10 工况最劣 `2.73`** | 彻底消除静态定型 V4.0 在真实扑动下的 `SF=0.77` 外翼失效 |
| **翼肋高周疲劳寿命** | 仅主梁 $10^6$ 周 | **全 18 肋 $\ge 6.86\times 10^6$ 飞行小时** | ASTM E1049 四点雨流计数 + Goodman-Miner 累积损伤 |

---

## 5. 仓库核心目录与交付物索引

```text
FLUXVortex/
├── HANDOFF.md                                             # 本文档（硬件布置、参数与全套使用手册）
├── src/fluxvortex/                                        # FLUXVortex 核心 GPU UVLM/LEV、Q16-ANCF FSI、翼/尾几何与飞轮 BLDC 求解器
├── tests/                                                 # CPU/GPU 单元测试与论文基准验证套件
├── platform/codesign/                                     # 协同设计与多物理场耦合平台
│   ├── v4_rib_fem_and_aero_audit.py                       # 2D 镂空翼肋 FEM、OnlineRibStressRecoveryV4、Rainflow 疲劳与 3D VLM 审计
│   ├── v4_cloudowl_env.py                                 # V4.1 36-DOF MJCF + 镂空肋/薄翼膜/分体舵面 STL 生成器 + WholeAircraftSystemV4
│   ├── train_v4_cloudowl_policy.py                        # 双系统解耦 CoDesignEnvV4 与 PPO 强化学习训练器
│   ├── v4_online_rib_stress_audit.py                      # 500 Hz 全 10 工况 18 肋瞬态应力与疲劳自动化审计
│   ├── export_v41_hardware_layout.py                      # 整机硬件布置 JSON 与三视图工程蓝图生成器
│   ├── render_v4_cloudowl_filament.py                     # MuJoCo 4.0.1 Google Filament PBR 1280×720 50 FPS 渲染器（含实时 FEM HUD）
│   ├── warp_structural_fem_m2.py                          # 100% GPU Warp 复合梁 Timoshenko FEM (101.85M evals/s)
│   └── newton_fluxvortex_m1.py / v3_gpu_newton_128_benchmark.py  # 零拷贝 Newton 1.4 耦合与 N=128 GPU 基准
├── artifacts/experiment/20261130_v4_cloudowl_tailfirst/   # V4.1 冻结模型、蓝图、视频与审计证据
│   ├── bipedal_ornithopter_v4_cloudowl.xml               # V4.1 36-DOF 完整 MuJoCo MJCF 模型
│   ├── avian_v4_cloudowl_tailfirst_ppo.pt                 # 预训练 PyTorch PPO 飞行控制策略权重
│   ├── v41_cloudowl_hardware_layout_spec.json             # 完整机器可读硬件布置/尺寸/质量/FEM 规格书
│   ├── v41_cloudowl_equipment_layout_3view.png            # 三视图工程布置与质量分解蓝图
│   ├── full_mission_v4_cloudowl_filament_hd.mp4           # 21.04 s 全任务高清视频（含实时 18 肋 FEM 应力条 HUD）
│   ├── v4_fsi_membrane_deformation_slowmo_hd.mp4          # 11.00 s 0.25x 超慢动作 FSI 变形与尾先触地微距视频
│   ├── m5_v4_online_rib_stress_history.png / .json        # 500 Hz 在线 18 肋瞬态应力与 V4.0->V4.1 闭环对比看板与数据
│   ├── m5_v4_rib_fem_and_vtail_dashboard.png / .json      # 静态 3.375g 2D FEM 与紧凑 V 尾 3D VLM 看板与数据
│   ├── v4_fsi_and_hardware_closeup_4panel.png             # 4 格硬件与实时 FSI 微距验证图
│   ├── mission_v4_storyboard_8frames_filament.png         # 8 阶段完整任务故事板
│   └── v4_meshes/ & v4_textures/                          # 18 镂空翼肋、薄翼膜、分离式 V 尾与整流罩二进制 STL + PBR 贴图
└── paper/
    ├── fluxvortex_alphaxiv.pdf                            # 24 页最新学术论文 PDF（含 V4.1 500 Hz 在线 FEM 章节与图 16）
    ├── fluxvortex_alphaxiv.tex & figures/                 # 完整 LaTeX 源码与全部 18 张高清矢量/位图
    └── fluxvortex_alphaxiv_submission.tar.gz              # arXiv / alphaXiv 一键投稿打包源码
```
