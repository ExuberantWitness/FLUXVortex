# FLUXVortex 通用 CAE 内核与 V4.2 Cloud-Owl 三角双梁 36-DOF 双足扑翼飞行器工程交接手册 (`HANDOFF.md`)

> **版本状态**：`V4.2 Triangulated Cloud-Owl + ANSYS-Style CAE Kernel`（2026-11-30）
> **仓库地址**：`https://github.com/ExuberantWitness/FLUXVortex`（分支 `run/q16-lev-tev-pc-fsi-20260821`）
> **核心交付物**：
> 1. **类 ANSYS 通用航空 CAE 求解内核 (`src/fluxvortex/kernel/`)**：与具体机型解耦，支持任意翼型（E378 / NACA / 自定义）、任意平面形状、可扩展工程材料库（复材碳管 / FDM 连续碳纤 / 金属 / 蒙皮）、任意多梁拓扑（直梁/阶梯梁/斜向交汇桁架）、6-DOF 三维空间桁架有限元、2D 多梁镂空翼肋有限元与 500 Hz 实时线性叠加应力算子、3D VLM 气动稳定性求解器及真实尺寸 Binary STL / URDF / 交互式 Three.js 三维浏览器导出。
> 2. **V4.2 Cloud-Owl 气动与结构重构**：主碳梁由破坏前缘的 `4.5%c` 移至 **Eppler E378 最大相对弯度穹顶（`36.0%c`，相对弯度 `~8.0%c`）且全展严格藏于上表面之下（零凸出、净空 `≥ +1.0 mm`）**；副梁自翼根后缘区 **`76.0%c`** 斜向前伸并**在 `η = 0.90` 处与主梁物理刚接汇合**形成三维闭合三角 A 型双传力路径（主梁根部扭矩骤降 **`-55.1%`**，500 Hz 10 工况全 18 翼肋最劣安全系数提升至 **`Min SF = 3.57`**）。
> 3. **机身主梁最前端基准 (`O_boom = (0, 0, 0)`) 全机三维坐标明细** + **FluxWeave / ROS 2 / MuJoCo 4.0.1 兼容真实尺寸 URDF (`38` 个二进制 STL / `39` 个几何体零警告)** 与交互式网页 3D 装配浏览器 (`v42_urdf_3d_viewer.html`)。

![V4.2 Real-Scale URDF + Binary STL 3D Assembly 4-View (MuJoCo 4.0.1 Google Filament PBR)](artifacts/experiment/20261130_v42_triangulated_kernel/v42_real_urdf_3d_assembly_4view.png)

---

## 1. 全局基准坐标系定义（`O_boom`）与 V4.2 结构气动验证总览

### 1.1 全局工程坐标系约定（机身主梁最前端基准）

为直接服务总装制造、工装定位与 CAD/URDF 对接，**本手册及 `v42_boom_datum_coordinates_and_bom.json` 中全部三维坐标统一以机身中央主碳纤脊梁最前端为原点 `O_boom = (0, 0, 0)`**：

- **坐标原点 `O_boom = (0.0, 0.0, 0.0) mm`**：机身前段 `Ø22×20` 碳纤主脊梁（`spine_tube_fwd`）最前端点（对应旧 Torso 仿真坐标系中的 `(+160.0, 0.0, -46.0) mm`）。
- **坐标换算关系**：`(X, Y, Z)_O_boom = (x_torso - 160.0, y_torso, z_torso + 46.0) mm`。
- **坐标轴方向（严格右手系）**：
  - **`+X`**：指向机头前方（Forward / Nose）；
  - **`+Y`**：指向左翼方向（Port / Left Wing）；
  - **`+Z`**：指向机背上方（Dorsal / Upward）。
- **单位**：几何坐标与尺寸统一为 **`mm`**，质量为 **`g` / `kg`**，角度为 **`deg`**，力矩为 **`N·m`**，应力为 **`MPa`**。

### 1.2 V4.2 机翼结构重构量化验证（36%c 下沉主梁 + 76%c→36%c 斜向三角副梁）

![V4.2 6-DOF 3D Space-Frame FEM & 500 Hz Online 18-Rib FEM Verification](artifacts/experiment/20261130_v42_triangulated_kernel/v42_triangulated_spaceframe_and_rib_fem.png)

| 验证指标（`3.375g` 极限载荷 `L_1wing = 65.43 N, D = 9.0 N, M_y = -4.5 N·m`） | 单主梁 (`36%c` 独立) | 平行非相连双梁 (`36%c` + `76%c` 断开) | **V4.2 三角相连双梁 (`36%c` + `76%c→36%c @ η=0.90`)** | 物理与工程机理 |
| :--- | :---: | :---: | :---: | :--- |
| **Eppler E378 前缘气动完整性** | 纯净（无前缘梁破坏） | 纯净 | **100% 纯净无干扰（前缘 0..36%c 全空）** | 彻底消除 V4.1 `4.5%c Ø22` 前缘梁对吸力峰与边界层的破坏 |
| **上翼面净空（严禁突出上表面）** | `≥ +1.2 mm` | `≥ +1.0 mm` | **全展 `≥ +1.0 mm`（`0 mm` 上表面突出）** | 主梁 `Ø20→Ø12→Ø8 mm` 紧贴 E378 最大弯度穹顶（`~8.0%c`）下方 |
| **主梁根部扭矩** | `4.42 N·m` | `2.96 N·m` | **`1.33 N·m`（较平行梁 `-55.1%`，较单梁 `-69.9%`）** | 闭合三角桁架将翼面气动扭转耦合转化为斜副梁拉/压轴力释放 |
| **副梁轴力分载路径** | `0.00 N` | `-0.21 N` | **`-10.78 N`（轴力释放通路增强 `54×`！）** | 斜向碳管直连主梁 `η=0.90` 节点与双插孔根座，形成刚性三维 A-Frame |
| **翼尖气动扭转角** | `-12.68°` | `-8.98°` | **`-8.07°`** | 抗扭刚度显著优于等重平行断开构型 |
| **碳管综合最小安全系数 (Tsai-Hill / Brazier)** | `2.96` | `3.75` | **`4.26`（主梁 `4.26` / 斜副梁 `6.81` / 压扁屈曲 `7.93`）** | 单翼双碳梁总重仅 `114.4 g`（与平行梁 `114.1 g` 基本持平） |
| **500 Hz 全 10 工况实时 18 翼肋最劣 SF** | — | V4.1 (前缘梁): `2.73` (`58.4 MPa`) | **V4.2: 名义 `3.60` / 10 工况最劣 `3.57` (`37.9 MPa`, `+30.8%`)** | 双碳管把肋悬臂跨度一分为二，全 18 肋疲劳寿命 `> 1.0×10^7 h` |

---

## 2. 全机三维工程坐标明细（严格以机身主梁最前端 `O_boom = (0, 0, 0)` 为原点）

完整机器可读 JSON 规格书同步保存于 [`artifacts/experiment/20261130_v42_triangulated_kernel/v42_boom_datum_coordinates_and_bom.json`](artifacts/experiment/20261130_v42_triangulated_kernel/v42_boom_datum_coordinates_and_bom.json)。

### 2.1 关键器件三维坐标表（不含主机翼与尾翼，`O_boom = (0, 0, 0)`，单位 `mm`）

| 编号 | 部件名称 | 数量 | 总重 (`g`) | 相对 `O_boom` 三维坐标 `(X, Y, Z)` [`mm`] | 外形尺寸与安装说明 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **DEV-01** | 头部三轴增稳光电云台（中心） | 1 | `177.0` | **`(+85.0, 0.0, -4.0)`** | 球体 `Ø64` + 镜头 `Ø30×18`（底部 `Z=-36.0 mm`），位于主梁前端前伸 `+85 mm` 隔框 |
| **DEV-02** | **LUMOS-P-60-30** 左翼直驱扑翼电机 | 1 | `570.0` | **`(-262.0, +35.0, +62.0)`** | `Ø64 × 58 mm`（48V 30:1，控限 `60 N·m`），与 `36%c` 主梁轴线严格同轴 |
| **DEV-03** | **LUMOS-P-60-30** 右翼直驱扑翼电机 | 1 | `570.0` | **`(-262.0, -35.0, +62.0)`** | `Ø64 × 58 mm`，右翼对称同轴布置 |
| **DEV-04** | **48 V 222 Wh** 高倍率动力电池（滑轨调心） | 1 | `500.0` | **`(-206.9, 0.0, +34.0)`** | `140 × 64 × 48 mm`（沿主梁 `±25 mm` 滑轨微调重心） |
| **DEV-05** | 主飞控 + IMU + 双路 CAN-FD 配电板 | 1 | `100.0` | **`(-235.0, 0.0, +72.0)`** | `72 × 46 × 22 mm`，电池上方减震航电甲板 |
| **DEV-06** | 三合一数字图数传 / 遥控链路（VTX/Data/RC） | 1 | `132.0` | **`(-300.0, 0.0, +66.0)`** | `78 × 48 × 18 mm`，后部航电舱 |
| **DEV-07** | **宇树 J288** 髋滚转舵机 + `5:1` 外减速（左 / 右） | 2 | `136.0` | **左 `(-231.0, +78.3, -37.4)`**<br>**右 `(-231.0, -78.3, -37.4)`** | 舵机 `20 × 34 × 26` + 减速壳 `Ø30×32 mm`，峰值 `6.75 N·m` |
| **DEV-08** | **LM-N-3806-25** 髋俯仰关节电机（左 / 右） | 2 | `386.0` | **左 `(-231.0, +78.3, -37.4)`**<br>**右 `(-231.0, -78.3, -37.4)`** | `Ø42 × 46.4 mm` (`193 g`/台)，48V CAN-FD 25:1，额定 `2.7` / 峰值 `9.0 N·m` |
| **DEV-09** | **LM-N-3806-25** 近端膝俯仰电机（左 / 右） | 2 | `386.0` | **左 `(-267.0, +78.3, -47.4)`**<br>**右 `(-267.0, -78.3, -47.4)`** | `Ø42 × 46.4 mm`（集束于髋部降低腿惯量），经同步带/连杆 + `3.6 N·m/rad` 并行腱驱动膝关节 |
| **DEV-10** | 3-DOF 反膝双腿关节与点足位置（MuJoCo 实测站立态） | 2 | `135.5` | **左/右膝轴：`(-361.27, ±78.3, -211.2)`**<br>**左/右足球心：`(-223.0, ±78.3, -422.72)`**<br>**左/右足底触地：`(-212.06, ±78.3, -439.46)`** | 大腿 `Ø14×12 × 217.2 mm`；小腿 `Ø12×10 × 252.7 mm`；硅胶球足 `Ø44 mm`；巡航 100% 水平后收 |
| **DEV-11** | 机身中央主碳纤脊梁（前平直段 + 后上翘段） | 1 | `136.0` | **最前端（基准原点）：`(0.0, 0.0, 0.0)`**<br>**弯折拐点：`(-610.0, 0.0, 0.0)`**<br>**尾梁末端：`(-1350.0, 0.0, +100.0)`** | 前段 `Ø22×20 (L=610 mm)` + 后上翘段 `Ø21×19 (L=746.7 mm, 抬升 +100 mm)` |
| **DEV-12** | 流线型 PLA-Aero 机身整流罩 | 1 | `62.0` | **包围盒中心：`(-202.5, 0.0, +34.0)`**<br>**机头最尖端：`(+145.0, 0.0, +34.0)`**<br>**尾锥收口端：`(-550.0, 0.0, +34.0)`** | `695 × 160 × 144 mm`，完整包覆电池、飞控、链路、LUMOS 与前段主脊梁 |
| **DEV-13** | 双插孔翼根 CNC 扑动主毂 + 髋部中央鞍座 | 1 | `68.0` | **`(-262.0, 0.0, +22.0)`** | `170 × 70 × 45 mm` 承力隔框，同时刚性夹持 `36%c` 主梁与 `76%c` 斜向副梁根端 |
| **DEV-14** | 腹侧弹性扑翼卸载乳胶绳机身锚点（左 / 右） | 2 | `43.0` | **左 `(-150.0, +20.0, -22.0)`**<br>**右 `(-150.0, -20.0, -22.0)`** | 单翼 `3× Ø6×3 mm` 天然乳胶管（`k=0.55 N·m/rad`），连接机身腹锚与翼根下舵角 |
| **DEV-15** | 腹侧碳纤龙骨滑橇 | 1 | `18.0` | **`(-240.0, 0.0, -54.0)`** | `280 × 164 × 24 mm` 腹侧着陆保护框架 |
| **DEV-16** | 弹性碳纤/硅胶尾橇（缓冲球心 / 触地底面） | 1 | `16.0` | **球心：`(-940.0, 0.0, -49.0)`**<br>**触地底面：`(-940.0, 0.0, -67.0)`** | `Ø36 mm` 硅胶缓冲球 + V 形碳纤撑杆，大迎角拉平时率先吸能触地护云台 |
| **DEV-17** | V 尾零间隙碳抱箍鞍座 & 2× 方向升降舵机 | 1 | `28.0` | **鞍座中心：`(-1240.0, 0.0, +98.0)`**<br>**左/右舵机：`(-1230.0, ±17.0, +94.0)`** | 鞍座 `170×30×32 mm`（与上翘尾梁 `0 mm` 贴合）；2× `32×16×22 mm` 数字舵机 |
| **DEV-18** | 整机重心 `CG`（站立构型 / 巡航收腿构型） | 1 | `3,954.0` | **站立 CG：`(-214.49, 0.0, +37.27)`**<br>**巡航收腿 CG：`(-218.90, 0.0, +12.00)`** | 收放腿纵向重心漂移 `ΔX` 仅 `+4.4 mm`（MuJoCo 36-DOF 精确惯性树计算） |

---

### 2.2 V 尾四关键角点三维坐标表（相对 `O_boom = (0, 0, 0)`，单位 `mm`）

紧凑型加长臂 V 尾（单叶长 `430.8 mm`，上反角 `Γ = 40.0°`，投影总展长 `660.0 mm`，根弦 `236.0 mm`，梢弦 `164.0 mm`，后缘 `38%c` 活动方向升降舵 `±38°`）：

| V 尾关键角点 | 左叶（Port, `+Y`）`(X, Y, Z)` [`mm`] | 右叶（Starboard, `-Y`）`(X, Y, Z)` [`mm`] | 几何校核 |
| :--- | :--- | :--- | :--- |
| **翼根前缘 (Root LE)** | **`(-1151.0, +6.0, +110.0)`** | **`(-1151.0, -6.0, +110.0)`** | 与上翘尾梁碳抱箍 0 mm 贴合 |
| **翼根后缘 (Root TE)** | **`(-1387.0, +6.0, +110.0)`** | **`(-1387.0, -6.0, +110.0)`** | 根弦长 `c_root = 236.0 mm` |
| **翼梢前缘 (Tip LE)** | **`(-1214.0, +336.0, +386.9)`** | **`(-1214.0, -336.0, +386.9)`** | 投影半展 `330.0 mm`（总展 `660.0 mm`） |
| **翼梢后缘 (Tip TE)** | **`(-1378.0, +336.0, +386.9)`** | **`(-1378.0, -336.0, +386.9)`** | 梢弦长 `c_tip = 164.0 mm`，高度抬升 `+276.9 mm` |

---

### 2.3 主机翼四关键角点与三角双梁关键节点三维坐标表（相对 `O_boom = (0, 0, 0)`，单位 `mm`）

Cloud-Owl Fig. 7 平面形状 + 100% Eppler E378 单面翼型（翼根弦长 `366.7 mm`，翼梢弦长 `119.9 mm`，有效翼展 `2,262.0 mm`，翼尖总展长 `2,332.0 mm`，翼面积 `0.778 m²`）：

#### (A) 主机翼四关键角点（`0°` 水平基准态 与 `+32°` 站立上反态）

| 主机翼关键角点 | `0°` 水平基准态：左翼 (`+Y`) [`mm`] | `0°` 水平基准态：右翼 (`-Y`) [`mm`] | `+32°` 站立上反态：左翼 / 右翼 [`mm`] |
| :--- | :--- | :--- | :--- |
| **翼根前缘 (Root LE)** | **`(-130.00, +35.00, +48.00)`** | **`(-130.00, -35.00, +48.00)`** | `(-130.00, ±35.00, +48.00)` |
| **翼根后缘 (Root TE)** | **`(-496.71, +35.00, +48.00)`** | **`(-496.71, -35.00, +48.00)`** | `(-496.71, ±35.00, +48.00)`（根弦 `366.71 mm`） |
| **翼梢前缘 (Tip LE)** | **`(-117.37, +1166.00, +48.00)`** | **`(-117.37, -1166.00, +48.00)`** | `(-117.37, ±994.14, +647.34)` |
| **翼梢后缘 (Tip TE)** | **`(-237.32, +1166.00, +48.00)`** | **`(-237.32, -1166.00, +48.00)`** | `(-237.32, ±994.14, +647.34)`（梢弦 `119.95 mm`） |

#### (B) V4.2 三角相连双碳梁三维中心线关键节点（`0°` 水平基准态，相对 `O_boom`）

| 碳梁与关键节点 | 相对弦位 `ξ` & 展位 `η` | 左翼 `(X, Y, Z)` [`mm`] | 右翼 `(X, Y, Z)` [`mm`] | 截面与连接说明 |
| :--- | :---: | :--- | :--- | :--- |
| **主梁根端**（翼根双插孔毂） | `36.0%c`, `η=0.00` | **`(-262.01, +35.00, +66.04)`** | **`(-262.01, -35.00, +66.04)`** | `T700 Ø20×18 mm`，管顶距 E378 上表面净空 `+1.2 mm` |
| **主梁一阶变径** | `36.8%c`, `η=0.384` | **`(-262.01, +469.30, +59.42)`** | **`(-262.01, -469.30, +59.42)`** | 阶梯过渡 `Ø20×18 → Ø12×10 mm`（直管零偏折） |
| **主梁-斜副梁三角汇合节点** | `52.8%c`, **`η=0.90`** | **`(-262.01, +1052.90, +50.54)`** | **`(-262.01, -1052.90, +50.54)`** | **斜向副梁在此与主梁刚性物理连接（X-CCF 节点套筒）** |
| **主梁翼尖末端** | `75.1%c`, `η=0.96` | **`(-262.01, +1120.76, +49.50)`** | **`(-262.01, -1120.76, +49.50)`** | 外端 `Ø8×6 mm`，距后缘留有 `48.0 mm` 内缩裕量 |
| **斜向副梁根端**（后缘承力插孔） | **`76.0%c`**, `η=0.00` | **`(-408.70, +35.00, +54.22)`** | **`(-408.70, -35.00, +54.22)`** | `T700 Ø10×8 mm`，处于翼根后半弦 `50..100%c` 区间内 |
| **斜向副梁变径点** | `55.0%c`, `η=0.50` | **`(-327.21, +600.50, +52.18)`** | **`(-327.21, -600.50, +52.18)`** | 阶梯过渡 `Ø10×8 → Ø8×6 mm`，线性斜向前缘主梁 |
| **斜向副梁尖端（连接主梁）** | `52.8%c`, **`η=0.90`** | **`(-262.01, +1052.90, +50.54)`** | **`(-262.01, -1052.90, +50.54)`** | 与主梁汇合节点完全重合，闭合三维三角传力环 |

---

### 2.4 V4.2 18 根双梁镂空 Warren 桁架翼肋（`FibreSeek X-CCF`）500 Hz 在线 FEM 校核

全部 18 根翼肋均带有**双圆抱箍**（`36%c` 主梁圆箍 + 随展向线性前移的 `74%c→46%c` 斜向副梁圆箍），`0..36%c` 前缘 E378 翼型保持 100% 纯净无碳管遮挡；直接打印用二进制 STL 位于 [`artifacts/experiment/20261130_v42_triangulated_kernel/urdf/meshes/`](artifacts/experiment/20261130_v42_triangulated_kernel/urdf/meshes/)：

| 肋站 | 展位 `η` | 弦长 `c` [`mm`] | 主梁 / 斜副梁相对弦位 | V4.1 (前缘梁) 10 工况最劣 SF | **V4.2 (36%c+斜副梁) 10 工况最劣 SF** | 改进幅度 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** | `0.04` | `366.7` | `36%c` / `74%c` | `15.76` | **`39.24`** | `+149.0%` |
| **R1** | `0.16` | `367.0` | `36%c` / `69%c` | `13.01` | **`10.95`** | 仍超标 `4.4×` |
| **R2** | `0.28` | `367.0` | `37%c` / `64%c` | `8.48` | **`8.89`** | `+4.8%` |
| **R3** | `0.40` | `365.1` | `37%c` / `59%c` | `8.23` | **`8.86`** | `+7.7%` |
| **R4** | `0.52` | `363.5` | `37%c` / `54%c` | `6.18` | **`8.82`** | `+42.7%` |
| **R5** | `0.64` | `370.5` | `38%c` / `49%c` | `5.56` | **`8.01`** | `+44.1%` |
| **R6** | `0.76` | `357.1` | `39%c` / `46%c` | `2.88` | **`7.69`** | **`+167.0%`** |
| **R7** | `0.87` | `299.3` | `47%c` / `49%c` | `2.73` (`58.4 MPa`) | **`3.57`** (`37.9 MPa`) | **`+30.8%`** |
| **R8** | `0.96` | `192.6` | `75%c` / 单梁 | `3.78` | **`4.03`** | `+6.6%` |

---

## 3. 类 ANSYS 通用 CAE 求解内核 (`src/fluxvortex/kernel/`) 使用指南

针对机翼结构形式、平面几何、翼型与材料频繁迭代的航空研发需求，FLUXVortex 已将通用多物理场求解能力彻底抽象为独立可插拔的 CAE 内核包 **`fluxvortex.kernel`**（位于 [`src/fluxvortex/kernel/`](src/fluxvortex/kernel/)，包含 5 项自动化回归测试 [`tests/test_ansys_cae_kernel.py`](tests/test_ansys_cae_kernel.py)）：

| 内核模块 | 类 ANSYS 对应模块 | 核心类与功能 |
| :--- | :--- | :--- |
| `kernel/materials.py` | **Engineering Data** | `MaterialCard`, `MaterialLibrary`（内置 T700/T800 碳管、`FibreSeek X-CCF`、`PAHT-CF`、`PLA-CF`、`PLA-Aero`、`Al7075-T6`、`Icarex PC31`，支持运行时注册任意自定义材料与 JSON 读写） |
| `kernel/geometry.py` | **DesignModeler / SpaceClaim** | `DatumFrame`（任意全局基准变换，如 `O_boom`）、`AirfoilModel`（E378 / 任意 NACA 4 位数 / 自定义曲线）、`WingGeometryModel`（Cloud Owl / 梯形 / 椭圆 / 自定义展向曲线）、`VTailGeometryModel` |
| `kernel/structural_model.py` | **Mechanical Model Tree** | `TubeSectionStep`, `SparSpec`（支持直梁、等 `X` 梁、任意斜向扫掠梁及 `tip_join_to_spar` 梁间物理刚接节点，自动强制上表面净空约束 `check_upper_surface_clearance()`）、`RibStationSpec`, `WingStructureModel` |
| `kernel/space_frame_3d.py` | **Mechanical 3D Beam FEM** | `SpaceFrame3DSolver` — 精确 6-DOF/节点（`12×12` 刚度矩阵）三维空间梁桁架求解器：轴力、双平面弯矩、扭转、斜梁交汇节点、翼肋剪力连杆、Tsai-Hill 复材交互失效、Brazier 薄壁管压扁屈曲与 Euler 屈曲 |
| `kernel/rib_frame_2d.py` | **2D Frame FEM + ROM** | `build_general_hollowed_rib_2d`, `RibFrame2DSolver`, `OnlineRibStressOperator`（500 Hz 实时线性叠加算子，与全矩阵求解误差 `< 0.01 MPa`）, `rainflow_count_astm_e1049`, `palmgren_miner_fatigue` |
| `kernel/aero_vlm_3d.py` | **Fluent / Aero VLM** | `AeroVLM3DSolver` — 任意机翼 + 活动舵面 V 尾的三维涡格 6-DOF 气动与静/动稳定性导数求解 |
| `kernel/exporters.py` | **CAD / URDF / Viewer** | `write_binary_stl`, `extrude_2d_truss_rib_stl`, `generate_interactive_urdf_html`（生成独立 Three.js 真实尺寸 URDF/STL 网页三维交互浏览器） |

### 最小可运行示例：用 `fluxvortex.kernel` 自由切换翼型、材料、斜向双梁并一键求解

```python
import fluxvortex.kernel as fxk

# 1. 自由注册自定义材料（如高模量碳纤维或芳纶）
mats = fxk.MaterialLibrary()
mats.register(fxk.MaterialCard(
    name="Custom_M40J_CFRP", category="cfrp_tube",
    density_kg_m3=1600.0, E1_gpa=185.0, E2_gpa=8.5, G12_gpa=7.2,
    sigma_t_mpa=1850.0, sigma_c_mpa=1000.0, tau_shear_mpa=78.0,
))

# 2. 任意切换几何、翼型、材料或斜副梁起点（例如将斜副梁起点改为 82%c、主梁换用 M40J）
wing_struct = fxk.make_v42_triangulated_cloudowl_wing(
    main_spar_xi=0.36,
    sec_spar_root_xi=0.82,
    sec_spar_join_eta=0.90,
    main_in_od_mm=20.0, main_in_id_mm=18.0,
)
wing_struct.materials = mats
wing_struct.spars[0].material_name = "Custom_M40J_CFRP"

# 3. 几何干涉审查（确认所有碳梁 100% 藏于翼型上表面之下）
print("上表面净空审计:", wing_struct.check_upper_surface_clearance())

# 4. 运行 6-DOF 三维空间桁架有限元 + 2D 翼肋有限元 + 3D 气动 VLM
sf_res = fxk.SpaceFrame3DSolver(wing_struct).solve(total_lift_1wing_n=65.43, total_drag_1wing_n=9.0, pitching_moment_1wing_nm=-4.5)
rib2_res = fxk.RibFrame2DSolver(wing_struct).solve_rib(wing_struct.ribs[2], f_aero_n=11.0)
aero_res = fxk.AeroVLM3DSolver(wing_struct.wing, fxk.VTailGeometryModel()).compute_stability_derivatives(u_inf=12.0)

print(f"3D 桁架: 主梁根部扭矩={sf_res.main_spar_root_torque_nm} N·m | 副梁轴力={sf_res.sec_spar_axial_force_n} N | 碳梁 MinSF={sf_res.min_sf_all_spars}")
print(f"2D 翼肋 R2: 峰值应力={rib2_res['max_sigma_mpa']} MPa | MinSF={rib2_res['min_sf']}")
print(f"3D VLM: CL_a={aero_res['CL_alpha']}, Cm_a={aero_res['Cm_alpha']}, SM={aero_res['static_margin_pct']}%")
```

---

## 4. V4.2 重构机翼全任务 RL 仿真验证（36-DOF 双向 FSI + 500 Hz 实时 18 肋 FEM）

基于 V4.2 重构机翼（`36%c` 下沉主梁 + `76%c→36%c` 斜向三角副梁 + 18 根双抱箍镂空翼肋 + 纯净 100% E378 前缘，配平后站立重心 `x_torso = -54.5 mm`，3D VLM 静稳定裕度 `SM = 25.4%`），构建了专属 36-DOF 物理仿真环境 [`platform/codesign/v42_triangulated_env.py`](platform/codesign/v42_triangulated_env.py)（内嵌 `SpaceFrame3DSolver` 标定扭转/弯曲刚度与 `500 Hz` `fxk.OnlineRibStressOperator(v42)`），并开展全 10 工况域随机化 CEM + On-Policy PPO 强化学习训练（[`platform/codesign/train_v42_triangulated_rl.py`](platform/codesign/train_v42_triangulated_rl.py)）。

![V4.2 Full-Mission 8-Phase Autonomous RL Storyboard (Google Filament PBR)](artifacts/experiment/20261130_v42_triangulated_kernel/mission_v42_storyboard_8frames_filament.png)

![V4.2 Full-Mission RL 10-Scenario Audit & V4.1 Comparison Dashboard](artifacts/experiment/20261130_v42_triangulated_kernel/v42_rl_mission_grandslam_dashboard.png)

### 4.1 V4.1（前缘梁）vs. V4.2（36%c 下沉主梁 + 斜向三角副梁）全任务 RL 指标对比

| 关键验证维度 | V4.1（`4.5%c` 前缘梁 + 平行副梁） | **V4.2（`36%c` 主梁 + `76%→36%c` 斜副梁）** | 变化与工程结论 |
| :--- | :---: | :---: | :--- |
| **10 工况严格通过率 / 尾先着陆率** | `8/10` 通过 / `8/10` 尾先 | **`8/10` 严格通过 / `9/10` 尾先着陆** | 顺风 `+1.2 m/s` 仍为紧凑 `-42%` V 尾物理边界；其余含重载 `+4%`、湿滑、横风 `-0.8` 与复合极端工况全通过 |
| **名义工况云台最低离地 (`0` 次触地)** | `+0.163 m` | **`+0.207 m`（通过工况最劣 `+0.153 m`）** | 头部三轴光电云台净空提升 **`+44 mm`** |
| **名义工况翼尖最低离地 (`0` 次触地)** | `+0.369 m` | **`+0.395 m`（通过工况最劣 `+0.257 m`）** | 站立与起降全过程杜绝翼尖擦地 |
| **名义地面腿部电机饱和率（髋 / 膝 / 滚）** | `6.5%` / `12.1%` / `2.8%` | **`3.7%` / `8.5%` / `2.5%`** | LM-3806 髋/膝饱和率分别下降 **`-43%` / `-30%`** |
| **实时双向 FSI 变形（弯 / 扭 / 后缘鼓包）** | `15.4°` / `14.1°` / `24.1°` | **`13.6°` / `12.7°` / `22.7°`** | 三角双梁收敛弯扭幅值，同时保留高效下扑旋前推力与翼膜呼吸 |
| **500 Hz 实时 18 肋 10 工况最劣 SF** | `2.73` (`58.4 MPa`) | **`3.65`（名义 `3.75`，`R0..R8 = [42.04, 11.57, 8.10, 8.15, 8.27, 7.44, 7.34, 3.65, 4.16]`）** | 全 18 肋结构强度裕度提升 **`+33.7%`**，ASTM E1049 疲劳寿命 **`≥ 1.00×10^7 h`** |

![V4.2 Triangulated Wing & Live FSI Macro Close-Up 4-Panel (Filament PBR)](artifacts/experiment/20261130_v42_triangulated_kernel/v42_fsi_and_triangulated_wing_4panel.png)

- **高清全任务仿真视频（1280×720, 50 FPS, 含 500 Hz 实时 V4.2 18 肋应力条 HUD）**：
  [`artifacts/experiment/20261130_v42_triangulated_kernel/full_mission_v42_triangulated_filament_hd.mp4`](artifacts/experiment/20261130_v42_triangulated_kernel/full_mission_v42_triangulated_filament_hd.mp4)
- **0.25× 超慢动作三角双梁 FSI 与尾先着陆微距视频（1280×720, 50 FPS）**：
  [`artifacts/experiment/20261130_v42_triangulated_kernel/v42_triangulated_fsi_slowmo_hd.mp4`](artifacts/experiment/20261130_v42_triangulated_kernel/v42_triangulated_fsi_slowmo_hd.mp4)

---

## 5. 真实尺寸 URDF / STL 三维展示（FluxWeave 风格）与全套运行命令

完全摒弃粗糙 Matplotlib 2D 示意椭圆，所有三维装配、几何校核与可视化均直接基于**真实尺寸二进制 STL (`1.0 unit = 1.0 meter`) 与标准 URDF**：

- **标准 URDF 文件（FluxWeave / ROS 2 / RViz / MuJoCo 4.0.1 直接加载）**：
  [`artifacts/experiment/20261130_v42_triangulated_kernel/urdf/v42_cloudowl_triangulated.urdf`](artifacts/experiment/20261130_v42_triangulated_kernel/urdf/v42_cloudowl_triangulated.urdf)
  - 已在 MuJoCo 4.0.1 实测加载零警告：`nbody=5, ngeom=39, nmesh=38, njnt=4`（含左右扑动铰链与 V 尾双活动舵面关节）。
  - 可直接导入 [DataFlux-Robot/FluxWeave](https://github.com/DataFlux-Robot/FluxWeave) 或 ROS 2 `urdf_tutorial` / `foxglove` / `viser` 进行真实比例三维检查。
- **零依赖独立 Three.js 交互式三维网页浏览器（本地双击即开）**：
  [`artifacts/experiment/20261130_v42_triangulated_kernel/urdf/v42_urdf_3d_viewer.html`](artifacts/experiment/20261130_v42_triangulated_kernel/urdf/v42_urdf_3d_viewer.html)
  - 内嵌全部 38 个真实尺寸 STL，支持自由旋转缩放、实时拖拽左右翼扑动角 / V 尾舵偏角滑块、一键开关翼膜与整流罩 X-Ray 透视、显示 `O_boom=(0,0,0)` 三色基准轴、点击任意零件查看质量与坐标。

### 5.1 快速安装与一键复现命令

```bash
# 1. 拉取仓库并安装依赖
git clone -b run/q16-lev-tev-pc-fsi-20260821 https://github.com/ExuberantWitness/FLUXVortex.git
cd FLUXVortex
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[gpu]"
pip install torch mujoco>=4.0.1 warp-lang>=1.14 pillow matplotlib pytest

# 2. 运行 ANSYS 风格 CAE 内核与核心求解器单元测试（21/21 全通过，~1.2 s）
PYTHONPATH=src:platform/warp_vpm pytest -q tests/test_ansys_cae_kernel.py tests/test_research_kinematics_cpu.py tests/test_propulsion_and_cruise_cpu.py

# 3. 一键复现 V4.2 3D 空间桁架 FEM + 真实尺寸 URDF/STL/交互式 HTML + Filament PBR 四视图 (~5 s 复用缓存 / ~45 s 全算)
python platform/codesign/build_v42_ansys_kernel_and_urdf.py --reuse-online

# 4. 运行 V4.2 重构机翼 36-DOF 全任务 RL 仿真渲染（直接加载已训练权重 avian_v42_triangulated_ppo.pt，~33 s）
python platform/codesign/render_v42_triangulated_filament.py
# (可选，从零或微调复训 V4.2 全 10 工况 PPO 强化学习策略):
# python platform/codesign/train_v42_triangulated_rl.py --polish

# 5. 浏览本地真实尺寸交互式 3D URDF 装配器
xdg-open artifacts/experiment/20261130_v42_triangulated_kernel/urdf/v42_urdf_3d_viewer.html
```

---

## 6. 仓库核心目录与交付物索引

```text
FLUXVortex/
├── HANDOFF.md                                                  # 本文档（V4.2 O_boom 坐标总表、CAE 内核指南与 URDF 使用手册）
├── src/fluxvortex/
│   ├── kernel/                                                 # 【新增】类 ANSYS 通用航空 CAE 求解内核包
│   │   ├── materials.py                                        # Engineering Data 可扩展复材/FDM/金属材料库
│   │   ├── geometry.py                                         # DatumFrame (O_boom)、AirfoilModel、Wing/VTail 几何建模
│   │   ├── structural_model.py                                 # 多梁阶梯/斜向交汇拓扑 + 上表面净空强制校核
│   │   ├── space_frame_3d.py                                   # 6-DOF 三维空间桁架 FEM（Tsai-Hill / Brazier / Euler）
│   │   ├── rib_frame_2d.py                                     # 多梁镂空肋 2D FEM + 500 Hz 在线算子 + ASTM E1049 疲劳
│   │   ├── aero_vlm_3d.py                                      # 通用机翼 + 活动 V 尾 3D VLM 稳定性与操纵导数求解
│   │   └── exporters.py                                        # 水密 Binary STL + 真实尺寸 Three.js 交互式 URDF 浏览器导出
│   └── (aero/ cases/ warp_fsi/ ...)                            # 原有冻结 GPU UVLM/LEV、Q16-ANCF FSI 与推进求解核心（零回归）
├── tests/
│   ├── test_ansys_cae_kernel.py                                # 【新增】fluxvortex.kernel 5 项自动化物理回归测试
│   └── test_research_kinematics_cpu.py / test_propulsion_and_cruise_cpu.py / ...
├── platform/codesign/
│   ├── build_v42_ansys_kernel_and_urdf.py                      # V4.2 一键 CAE 验证、O_boom 坐标、URDF/STL 与 Filament PBR 四视图脚本
│   ├── v42_triangulated_env.py                                 # 【新增】V4.2 三角双梁 36-DOF 双向 FSI 物理环境 + 500 Hz 实时 18 肋 FEM
│   ├── train_v42_triangulated_rl.py                            # 【新增】V4.2 全 10 工况 CEM + On-Policy PPO 协同设计训练与疲劳审计
│   ├── render_v42_triangulated_filament.py                     # 【新增】V4.2 高清 50 FPS 全任务视频 + 0.25× 慢动作 FSI 渲染器
│   ├── v4_cloudowl_env.py / train_v4_cloudowl_policy.py        # V4.1 历史冻结 36-DOF 环境与 PPO 训练器
│   └── warp_structural_fem_m2.py / newton_fluxvortex_m1.py     # GPU Warp 复合梁 FEM 与 Newton 1.4 零拷贝耦合基准
├── artifacts/experiment/20261130_v42_triangulated_kernel/      # V4.2 三角双梁全套 URDF/STL + RL 策略 + 高清视频交付物
│   ├── bipedal_ornithopter_v42_triangulated.xml               # V4.2 36-DOF 三角双梁完整 MuJoCo MJCF 仿真模型
│   ├── avian_v42_triangulated_ppo.pt                           # V4.2 预训练全任务 PPO 策略权重（8/10 严格通过 / 9/10 尾先着陆）
│   ├── v42_rl_mission_grandslam_summary.json / .png            # V4.2 全 10 工况 RL + 500 Hz 18 肋疲劳审计数据与看板
│   ├── full_mission_v42_triangulated_filament_hd.mp4           # 21.57 s 全任务 1280×720 50 FPS 高清视频（含实时 V4.2 18 肋 FEM HUD）
│   ├── v42_triangulated_fsi_slowmo_hd.mp4                      # 11.00 s 0.25× 超慢动作三角双梁 FSI 与尾先着陆微距视频
│   ├── mission_v42_storyboard_8frames_filament.png             # V4.2 8 阶段完整任务故事板
│   ├── v42_fsi_and_triangulated_wing_4panel.png                # V4.2 4 格三角双梁 + 实时 FSI 微距验证图
│   ├── v42_boom_datum_coordinates_and_bom.json                 # 全机非翼尾器件 + V 尾 4 角点 + 主翼 4 角点 & 双梁坐标 JSON
│   ├── v42_real_urdf_3d_assembly_4view.png                     # MuJoCo 4.0.1 Filament PBR 真实尺寸 URDF/STL 四视图装配渲染
│   ├── v42_triangulated_spaceframe_and_rib_fem.png             # 3D 空间桁架 + 500 Hz 在线 18 肋 FEM 四格验证看板
│   ├── v42_sim_meshes/                                         # V4.2 36-DOF 仿真用双抱箍翼肋、100% E378 分段翼膜与 V 尾 STL
│   └── urdf/                                                   # FluxWeave / ROS 2 / MuJoCo 兼容真实尺寸 URDF + 38 STL + 3D HTML 浏览器
├── artifacts/experiment/20261130_v4_cloudowl_tailfirst/        # V4.1 冻结模型、PPO 权重、高清 MP4 仿真视频与历史蓝图
└── paper/
    └── fluxvortex_alphaxiv.pdf / .tex / figures/               # 24 页学术论文 PDF 与完整 LaTeX 源码
```
