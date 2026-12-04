# FLUXVortex × PV-CaCP：面向 *Physics of Fluids* `fi2027` 专刊的开发与投稿计划

> **目标期刊与专刊**：AIP *Physics of Fluids* — Special Topic **`fi2027`: "Flow Intelligence: Learning Flow Physics from Data"**（`https://pubs.aip.org/cfp/pages/fi2027`）  
> **精准切入子方向**：**"AI-enabled aerodynamic design, optimization, and digital twins"**  
> **拟定英文题目**：*Physics-Verified Code-as-Co-Design-Policy over a Multi-Fidelity Unsteady Aeroelastic Digital Twin: Closed-Loop Morphology–Control Co-Design of Bio-Inspired Flapping-Wing Flight*  
> **仓库与当前基线**：[`ExuberantWitness/FLUXVortex`](https://github.com/ExuberantWitness/FLUXVortex)（分支 `run/q16-lev-tev-pc-fsi-20260821`，已验证全机工程基线 **`V4.4-C3`**，`pytest 8/8 PASS`）  
> **文档版本**：`v1.0`（2026-12-04）  
> **待确认事项**：因 `pubs.aip.org` 页面受 Cloudflare 人机挑战保护，最终截稿日期与专刊特邀编辑要求需由作者从浏览器页面核对后填入本计划第 3 节截止线。

---

## 0. 科学定位与核心叙事（为什么能打动 *Physics of Fluids* 审稿人）

### 0.1 核心科学问题（Scientific Gap）
面向高柔性、强非定常流固耦合（FSI）的仿生扑翼飞行器，其“气动外形–柔性结构–驱动铰链–飞行控制”存在剧烈的**跨物理场强耦合**（如主梁弦向位置 $\xi_{\mathrm{ea}}$ 改变会同时翻转被动气弹扭转极性、重构前缘涡 LEV 脱落相位、改变 500 Hz 翼根非轴向倾覆力矩并导致原有控制策略从 `8/10` 骤降至 `3/10`）。现有两类方法均存在根本瓶颈：
1. **固定拓扑黑盒优化（CMA-ES / 贝叶斯优化 / 可微参数寻优）**：只能在人工预设的固定连续参数空间内调参，**无法自主发明新的结构拓扑与边界条件**（例如：在斜副梁处闭合 `η=0.90` 三角节点、针对薄翼尖改用实心腹板、或针对 500 Hz 非轴向倾覆载荷发明“三点同轴铰链 + 柔性联轴器”解耦机构）。
2. **开环 LLM / 常规 Code-as-Policies (CaP)**：将大语言模型直接用于生成几何或控制代码时，因缺乏非定常流固耦合与结构疲劳硬约束，极易产出违反气动稳定性、Brazier 压扁屈曲或高周疲劳寿命的“幻觉设计”。

### 0.2 本文核心方法：**PV-CaCP**（Physics-Verified Agentic Code-as-Co-Design-Policy）
我们将 `FLUXVortex` 多保真非定常流固耦合数字孪生与“代码即协同设计策略”结合，形式化为闭环算子：

$$\mathcal{T}_{k+1} = \mathcal{V}_{\mathrm{DT}}\!\Big(\Pi_{\mathrm{LLM}}\big(\mathcal{T}_k,\; \mathcal{D}_k,\; \mathcal{R}\big)\Big)$$

其中：
- **可执行状态 $\mathcal{T}_k = (\mathcal{M}_k, \mathcal{C}_k)$**：本体形态代码 $\mathcal{M}_k$（`fluxvortex.kernel` 参数化翼型/拓扑/材料/铰链运动学 + MJCF/STEP 生成代码）与控制策略代码 $\mathcal{C}_k$（物理先验 + 36-DOF PPO 残差策略 + 阶段安全护栏）统一表达为可微分/可审计的 Python 代码；
- **多保真数字孪生诊断向量 $\mathcal{D}_k$**：由 `FLUXVortex` 确定性输出的结构化物理诊断（含 GPU `V5M-LEV` + `Q16-ANCF` 非定常涡核与气弹分布、3D VLM 静稳定裕度 `SM`、6-DOF 空间梁系 Tsai-Hill/Brazier `SF`、500 Hz 18 翼肋雨流计数疲劳寿命、6-DOF 翼根约束反力与三点铰链轴承 `L10` 寿命、以及 10 工况全任务起飞–巡航–着陆包线）；
- **确定性物理校验闸门 $\mathcal{V}_{\mathrm{DT}}$**：所有代码变异必须通过单元守恒测试、几何无凸出/无干涉校核、极限静载与 500 Hz 动态安全系数及闭环飞行测试，未通过者自动回滚并将精确物理失效归因写回 $\mathcal{D}_k$ 驱动下一轮拓扑/控制协同变异。

### 0.3 期刊学科配比原则（避免被归类为“纯机器人/纯 LLM 工程稿”）
严格遵循 *Physics of Fluids* 审稿标准，全篇按 **70% 流体物理与多保真数字孪生科学 + 30% 全机闭环协同设计实证** 组织：
- **主体正文（Main Text）**：聚焦非定常 LEV/TEV 涡动力学、弹性轴 $\xi_{\mathrm{ea}}$–柯西数 $\mathrm{Ca}$–斯特劳哈尔数 $\mathrm{St}$ 无量纲气弹律、多保真数字孪生误差界与残差校准、以及 **PV-CaCP 四基线受控消融基准实验**。
- **补充材料（Supplementary Material）**：完整收录工程制造级交付物（AP214 `.stp` CAD、全机 `O_boom` BOM、离线 Three.js 交互数字孪生浏览器、Filament PBR 高清飞行与 FSI 慢放视频、PV-CaCP 诊断与变异轨迹日志）。

---

## 1. 现有已验证科学基线资产清单（Verified Baseline Inventory）

### 1.1 高保真非定常流固耦合求解器基线（已收录于 [`paper/fluxvortex_alphaxiv.tex`](fluxvortex_alphaxiv.tex)）

| 核心模块 | 关键方法与代码位置 | 已验证定量指标 |
| :--- | :--- | :--- |
| **GPU 非定常涡格 + LESP 门控前缘涡 (`V5M-LEV`)** | `platform/warp_vpm/flux_v5m_gpu.py`, `src/fluxvortex/warp_vpm.py` | Warp 合并核函数加速 **`41.2×`**；Neumann 边界残差 **`10⁻¹⁵`**；Kelvin 环量守恒 **`10⁻¹⁶`** |
| **非线性柔性膜壳双向流固耦合 (`Q16-ANCF`)** | `src/fluxvortex/q16_ancf_shell.py`, `platform/warp_vpm/q16_real_fsi_coupling.py` | Izraelevitz Fig. 14 推力系数 **`MAE(C_T) = 0.0162`**；Rojratsirikul `ROJ11-A16` 柔性膜翼 **`C_N = 0.895`** |
| **8 种已发表鸟类/扑翼机平台整机标定** | `paper/fluxvortex_alphaxiv.tex` §4–§5 | 跨物种巡航与起飞功率误差 **`-9.2% .. +2.6%`** |
| **零拷贝 GPU 多体/梁系耦合** | `src/fluxvortex/beam_fe.py`, Newton 1.4 耦合 | **`175,378` env-substeps/s**；GPU Timoshenko 梁 FEM **`101.85M` evals/s** |

### 1.2 最新全机形态–控制协同设计基线（`V4.3 → V4.4-C3`，2026-12-04 全量验证）
全部指标来自磁盘实测 JSON（[`v44_coplanar30_codesign_audit.json`](../artifacts/experiment/20261202_v44_wing_30mm_coplanar/v44_coplanar30_codesign_audit.json)、[`v44_rl_mission_grandslam_summary.json`](../artifacts/experiment/20261202_v44_wing_30mm_coplanar/v44_rl_mission_grandslam_summary.json)）且 `tests/test_ansys_cae_kernel.py` **`8/8 PASS`**：

| 验证维度 | V4.3 (`36%c` 四梁 T700) | **V4.4-C3 (`8.2%c` 普通 T300 共面 + 三点同轴铰链)** | 物理/工程演化意义（PV-CaCP 实证发现） |
| :--- | :---: | :---: | :--- |
| **起飞全重 / 单翼总重** | `3.996 kg` / `266.8 g` | **`4.217 kg` / `297.6 g`**（含 `+118 g` `F1/F2/F3` 隔框与三点铰链） | 零定制衬套直插普通 T300 (`Ø18×14→14×10→10×8`) |
| **弹性轴与翼尖静态扭转 (`3.375g`)** | `36%c` / **`-7.91°`（低头减载）** | **`8.2%c` (`30 mm`) / `+4.97°`（抬头洗入）** | **重大气弹极性翻转现象** → WP1 重点流场机理解剖 |
| **3D 梁系最小安全系数 (`3.375g`)** | `4.20` (Brazier `7.92`) | **`4.06`**（主梁 `4.06` / 副梁 `4.27` / Brazier **`22.68`**；低标 T300 仍 `3.42`） | 普通市售 T300 厚壁直插反而把压扁屈曲裕度提升 **`2.86×`** |
| **3D VLM 静稳定裕度 `SM`** | `25.4% MAC` | **`25.3% MAC`**（MuJoCo 惯性树 `25.00% MAC`, `Cm_α=-1.317`） | 零配重实现全舱零干涉重排（双 LUMOS 中心净空 `+8.0 mm`） |
| **500 Hz 18 翼肋最劣 SF / 疲劳寿命** | `3.71` / `≥1.0×10⁷ h` | **`2.92`**（通过 9 工况 `2.96..3.05`）/ **`8.25×10⁶ h`**（9 工况 `1.0×10⁷ h`） | 500 Hz 暴露外翼梢肋承载集中 → 触发 `η=0.90` 副梁延伸与梢肋实心腹板 |
| **扑动电机非轴向弯矩（`3.375g` 静 / `500 Hz` 峰）** | 悬臂直连未隔离 | **静载 `9.89 → 0.29 / 0.0058 N·m` (`-99.94%`)**<br>**500 Hz `55.20 → 4.44 / 0.089 N·m` (`-99.84%`)** | 500 Hz 实测发现 `55.2 N·m` 起跳冲击 → 自主升级 `H1 6802 + H2 608 + H3 625`，最劣耳片轴承 **`SF = 4.13`**（静 `33.16`） |
| **巡航电机转矩与续航 (`k=4.5, q_eq=-35°`)** | `15.8 / 31.9 N·m` (RMS/Pk) | **`12.80–13.88 / 27.33–28.50 N·m`** (`RMS -14%~-22%`)<br>解析续航 `85.5 / 66.7 min`；36-DOF 全任务 `50.8 min` (`222.7 W`) | 弹性卸载绳重调谐显著降低铜损并补偿重翼惯量 |
| **10 工况全任务闭环 RL 表现** | `9/10` Strict PASS | 零样本迁移骤降至 `3/10` → **重训练 (`755,323` 步) 恢复 `9/10` Strict PASS**（`0` 次翼尖/云台触地，9 工况 `Tip≥+0.358 m, Gimb≥+0.141 m`） | 直接量化证明“仅改本体不协同演化控制”会引发策略失稳（WP2 基线 B3 的真实物理对照） |

---

## 2. 五大核心工作包开发计划（Work Packages WP1–WP5）

全部新增科研脚本统一归档于 `platform/pof_fi2027/`，输出数据统一归档于 `artifacts/experiment/202612_pof_fi2027/`，确保与现有 V4.4-C3 工程目录解耦且可一键全量复现。

---

### WP1：三维非定常涡动力学与多保真数字孪生一致性研究（*PoF* 流体物理核心支柱）

**科学目标**：彻底补齐“流体物理纵深”，用高保真 GPU `V5M-LEV` + `Q16-ANCF` 解释 `V4.3 (ξ_ea=0.36)` 到 `V4.4-C3 (ξ_ea=0.082)` 架构演化背后的三维非定常涡结构与被动气弹机理，并给出多保真数字孪生的严格数学误差界。

#### 具体开发任务
1. **`platform/pof_fi2027/wp1_fluid_physics/run_v43_vs_v44_v5m_lev_fsi.py`**
   - 将 V4.3（`36%c` 四梁）与 V4.4-C3（`8.2%c` 普通 T300 三角梁 + `307 mm` 三点同轴根部约束）的真实翼型（Eppler E378）、展向刚度矩阵 $(EI(\eta), GJ(\eta), \xi_{\mathrm{ea}}(\eta))$ 与巡航/爬升运动学导入 GPU `V5M-LEV` + `Q16-ANCF` 耦合求解器。
   - 提取完整扑动周期（`t/T ∈ [0, 1]`，至少 4 个周期达周期稳态）的三维 LEV/TEV 涡丝/涡核云图、展向 LESP 分布、截面环量 $\Gamma(\eta, t)$、气弹弯扭响应 $(\theta_{\mathrm{bend}}, \alpha_{\mathrm{twist}})$、以及根部 6-DOF 非定常气动载荷谱 $(F_x, F_z, M_x, M_y, M_z)$。
   - **重点物理解剖**：定量揭示弹性轴从 `36%c` 前移至 `8.2%c` 后，下扑气动中心（`~25%c`）相对弹性轴力臂变号所引发的**被动气弹扭转极性翻转（`-7.91° → +4.97°`）**，及其对前缘有效迎角 $\alpha_{\mathrm{eff}}(\eta, t)$、LESP 阈值穿越时机、LEV 附着持续时间与推力效率 $\eta_p = \overline{T} U_\infty / \overline{P}_{\mathrm{aero}}$ 的决定性影响。
2. **`platform/pof_fi2027/wp1_fluid_physics/sweep_dimensionless_aeroelastic_map.py`**
   - 构建三维无量纲参数相图：
     - 弹性轴位置 $\xi_{\mathrm{ea}} \in \{0.08, 0.16, 0.25, 0.36\}$
     - 折合柯西数（柔性度）$\mathrm{Ca} = \frac{\rho U_\infty^2 c^3 b}{EI_{\mathrm{ref}}}$（跨越刚性翼、V4.3 T700、V4.4 T300、低标 T300 共 5 档）
     - 斯特劳哈尔数 $\mathrm{St} = \frac{f A}{U_\infty} \in [0.18, 0.40]$（覆盖巡航 `11 m/s` 到大迎角爬升 `5.5 m/s`）
   - 绘制 $(\xi_{\mathrm{ea}}, \mathrm{Ca}, \mathrm{St})$ 相图上的最优气弹推进效率脊线（Optimal Aeroelastic Efficiency Ridge）、LEV 失速/过早脱落边界、以及根部非轴向弯矩放大区。
3. **`platform/pof_fi2027/wp1_fluid_physics/audit_multifidelity_consistency.py`**
   - **网格与时间步收敛性验证**：至少 3 档时空网格（粗 `N_c×N_s = 8×18, N_t=60`、中 `12×28, N_t=90`、细 `16×36, N_t=120`），计算 Richardson 外推收敛阶与相对误差 `< 2.5%`。
   - **物理模型消融**：对比 `Full V5M-LEV + Q16-ANCF` vs `No-LEV (纯 TEV)` vs `Rigid Wing (刚性 E378)`，量化 LEV 涡升力与被动柔性扭转各自的贡献占比。
   - **跨保真度误差审计**：逐相位对比 High-Fidelity (`V5M-LEV+Q16`) 与 Fast-Fidelity (`500 Hz MuJoCo FSI` 叶片条带法) 的 $(C_L, C_T, C_M, P_{\mathrm{aero}}, M_{\mathrm{root}})$，输出周期均值误差、相位滞后角与 RMS 残差分布（直接喂给 WP3 残差校准层）。

#### WP1 验收标准
- `V4.3` vs `V4.4-C3` 的周期稳态 `V5M-LEV+Q16` 收敛残差 `< 1%`，网格加密误差 `< 2.5%`；
- 明确给出 $\xi_{\mathrm{ea}}$ 翻转效应的定量机理图谱（**Fig. 2, Fig. 3, Fig. 4**）；
- 生成机器可读的跨保真误差审计文件 `wp1_multifidelity_error_ledger.json`。

---

### WP2：PV-CaCP 形式化引擎与四基线受控定量消融基准（AI-Enabled Design 科学支柱）

**科学目标**：把“LLM + Code-as-Policy + FLUXVortex”从一个单次工程故事升级为**可重复、具统计显著性、四方法受控对比的科学基准实验**，正面回答 *PoF* 审稿人“为什么需要 LLM+代码闭环而不是 CMA-ES/BO 或开环 LLM”。

#### 具体开发任务
1. **`platform/pof_fi2027/wp2_pvcacp_benchmark/pvcacp_protocol.py`**
   - 定义标准化的 **Physics Diagnostic Schema (`DiagnosticPacketV1`)**：将 `FLUXVortex` 所有失效信号结构化为无歧义 JSON（气动静裕度、各梁 Tsai-Hill/Brazier SF、18 肋最劣疲劳肋号与主导应力类型、三点铰链 500 Hz 冲击峰值与主导失效轴承、RL 10 工况失效阶段与最小净空）。
   - 实现 **AST 沙盒代码变异执行器 + 确定性验证闸门 $\mathcal{V}_{\mathrm{DT}}$**：允许策略层修改形态代码（参数 + 拓扑原语：梁数、节点闭合、腹板实心化、铰链支承数与联轴器解耦、材料牌号）与控制策略代码（卸载绳刚度、阶段前馈增益、PPO 奖励权重与状态护栏），每次提交均运行确定性验证并记录完整 `(iteration, eval_cost, feasible, sf_min, eta_p, pass_10, topology_hash, diff_patch)`。
2. **`platform/pof_fi2027/wp2_pvcacp_benchmark/benchmark_suite_tasks.py`**
   - 构建 **6 项标准化仿生气弹协同设计基准任务（FLUX-CoDesign-6）**，均基于相同物理核但施加不同任务约束：
     - `T1 (Standard Cloud-Owl 4.0 kg)`: 标准载荷 + E378 上翼面零凸出 + `SM ∈ [20%, 28%]`
     - `T2 (Low-Cost Commercial T300 Shift)`: 强制降级普通 T300 (`E1=60–70 GPa`) + 零定制衬套直插（复现 V4.4 挑战）
     - `T3 (High-Gust 500 Hz Root Shock)`: 强阵风起跳 + 强制电机非轴向载荷 `< 1.0 N·m`（检验拓扑发现三点铰链/联轴器解耦能力）
     - `T4 (Heavy Payload +15% & Long Endurance)`: 增重 `4.6 kg` 下优化巡航能耗与弹性卸载绳谐振匹配
     - `T5 (Strong Tailwind +1.8 m/s Launch)`: 强顺风低空速起飞与尾先着陆控制协同约束
     - `T6 (Cross-Material Multi-Objective Pareto)`: 碳管/玻纤混合 + `FibreSeek X-CCF` 肋拓扑轻量化帕累托搜索
3. **`platform/pof_fi2027/wp2_pvcacp_benchmark/run_4baseline_comparison.py`**
   - 在 `FLUX-CoDesign-6` 上以 **相同仿真预算（如每任务 `N=40` 次多物理评估，每组 `5` 个独立随机种子）** 受控对比 4 种范式：
     - **B1 — Fixed-Topology Black-Box Optimization (`CMA-ES` & `NSGA-II / BoTorch`)**：在 V4.2 固定拓扑连续参数空间上优化；
     - **B2 — Open-Loop LLM Code-as-Policy (No Digital Twin Feedback)**：仅根据任务自然语言规范一次性/多次独立生成设计代码，不接收 $\mathcal{D}_k$ 物理诊断反馈；
     - **B3 — Decoupled Sequential Co-Design (Morphology-Only + Frozen Controller)**：允许形态闭环优化但冻结控制策略不协同重训；
     - **B4 — Closed-Loop `FLUXVortex` PV-CaCP (Ours)**：完整物理诊断反馈 + 本体/控制联合代码变异 + 确定性验证闸门。
   - **统计输出**（`wp2_benchmark_statistics.json` + Mann-Whitney U 显著性检验）：
     - 物理可行率（Feasibility Rate, %）
     - 硬约束违背率（Safety/Stability Violation Rate, %）
     - 达标样本效率（Evaluations to First All-Pass Design）
     - 多目标帕累托超体积（Hypervolume over `η_p`, `Min SF`, `1/M_nonax`, `Pass/10`）
     - **结构拓扑突破率（Topological Discovery Rate）**：统计成功自主生成“副梁尖端闭合 / 梢肋实心腹板 / 多点同轴铰链解耦”的比例。

#### WP2 验收标准
- 4 基线 × 6 任务 × 5 种子 = 120 组受控实验全量跑通并存档原始轨迹日志；
- B4 (PV-CaCP) 在可行率、帕累托超体积与拓扑突破率上相对 B1/B2/B3 均达统计显著优势（`p < 0.01`），且无任何手动干预特例；
- 生成论文核心基准图 **Fig. 5**（收敛曲线 + 帕累托前沿 + 违背率柱状图）与 **Table II**（定量消融总表）。

---

### WP3：多保真数字孪生残差校准与 `10/10` 全包线飞行闭环（Digital Twin Fidelity & Grand Slam）

**科学目标**：把 WP1 的高保真非定常涡动力学真正闭环回灌到 500 Hz 实时数字孪生中（回应 *"Learning Flow Physics from Data"* 专刊核心命题），并攻克当前 V4.4-C3 唯一未通过场景（`#4 Tailwind +1.2 m/s`）实现 **`10/10 Strict PASS`**。

#### 具体开发任务
1. **`platform/pof_fi2027/wp3_digital_twin_polish/fit_v5m_to_mujoco_residual.py`**
   - 基于 WP1 产出的 `V5M-LEV + Q16-ANCF` 高保真数据集，训练一个轻量级、满足物理对称性与有界性的**非定常气弹残差校正模型** $\Delta \mathbf{f}_{\mathrm{LEV}}(\alpha_{\mathrm{eff}}, \dot{\alpha}, \mathrm{St}, \xi_{\mathrm{ea}}, \theta_{\mathrm{twist}})$（纯 NumPy 2 层紧凑 MLP 或截断傅里叶–多项式基底，单步推理 `< 30 µs`），嵌入 `WholeAircraftSystemV44` 的 500 Hz 气动力步进中。
   - 量化验证：嵌入残差层后，500 Hz 实时数字孪生相对 `V5M-LEV+Q16` 的周期升力/推力/俯仰力矩误差降低 `≥ 60%`，同时仿真吞吐仍维持实时训练速率。
2. **`platform/pof_fi2027/wp3_digital_twin_polish/polish_v44c3_tailwind_10of10.py`**
   - 针对 `4. Tailwind +1.2 m/s` 在 Phase 3（`CLIMB_TUCK`）因顺风空速偏低（地速 `~5.1 m/s` → 空速仅 `~3.9 m/s`）导致低头高度跌落至 `z=0.16 m` 的精确根因：
     - 在 `Phase 1` 助跑离地判据中引入**空速补偿（Airspeed-Compensated Liftoff Gate）**与 `Phase 3` 低空速抬头前馈；
     - 从现有 `avian_v44_coplanar30_ppo.pt` 热启动微调 PPO（加重 Scenario #4 采样权重，不破坏其余 9 场景的裕度），目标达到 **`10/10 Strict PASS`、`10/10 Zero-Crash`、`10/10 Tail-First`、`0` 次翼尖/云台触地**。
   - 重新运行全 10 场景 500 Hz 18 翼肋雨流疲劳与三点同轴铰链载荷审计，并同步更新高清 Filament PBR 视频与看板图。
3. **细节修正（零瑕疵交付）**
   - 修正 `train_v44_coplanar30_rl.py` 与 `export_v44_c2_wing_step.py` 绘图标题中残余的 `"V4.4-C2"` / `"η=0.75"` 文本标签，统一为 `"V4.4-C3"` 与 `"η=0.90"`。

#### WP3 验收标准
- 校准后的 500 Hz 数字孪生与 `V5M-LEV+Q16` 的气动力一致性误差显著收敛（给出校准前后对照曲线）；
- V4.4-C3 达到 **`10/10 Strict PASS`**，最劣 `Rib SF ≥ 2.95`、最劣 `Hinge SF ≥ 4.0`、全 10 工况 `0` 次触地碰撞；
- 所有更新图件经人工/视觉逐张复核无标签遮挡。

---

### WP4：*Physics of Fluids* (`revtex4-2`, `aip,pof`) 论文撰写、矢量出版图与补充材料打包

**科学目标**：将现有 [`paper/fluxvortex_alphaxiv.tex`](fluxvortex_alphaxiv.tex) 重构为符合 AIP *Physics of Fluids* 审稿习惯的高水准双栏论文，并生成 600 DPI / 矢量 PDF 全套出版级插图与可交互补充材料。

#### 论文推荐章节结构（`paper/pof_fi2027_manuscript.tex`，`\documentclass[aip,pof,reprint]{revtex4-2}`）
1. **Abstract & Sec. I. Introduction**：高柔性仿生扑翼的非定常流固耦合设计难题；数据驱动流场智能与数字孪生（Flow Intelligence & Digital Twins）；现有固定拓扑优化与开环 LLM 的局限；本文 **FLUXVortex + PV-CaCP** 贡献总览（3 点精炼声明）。
2. **Sec. II. Multi-Fidelity Unsteady Aeroelastic Digital Twin (`FLUXVortex`)**：
   - `II.A` GPU `V5M-LEV` 非定常涡格与 LESP 门控 LEV 模型；
   - `II.B` `Q16-ANCF` 柔性膜壳与 6-DOF 梁/肋/三点同轴铰链结构求解器；
   - `II.C` 基于 WP1 数据的轻量化物理残差层与 500 Hz 36-DOF 多体数字孪生闭环。
3. **Sec. III. Physics-Verified Code-as-Co-Design-Policy (PV-CaCP) Methodology**：
   - 闭环算子形式化、结构化物理诊断协议 $\mathcal{D}_k$、本体–控制联合代码变异空间、确定性验证闸门 $\mathcal{V}_{\mathrm{DT}}$。
4. **Sec. IV. Unsteady Vortex Physics and Aeroelastic Scaling Results (WP1)**：
   - Fundamental FSI validation (`Izraelevitz Fig. 14`, `ROJ11-A16`, 8 avian platforms 精简提炼为 1 节高密度验证)；
   - `V4.3 (36%c)` vs `V4.4-C3 (8.2%c)` 三维 LEV/TEV 涡动力学与扭转极性翻转机理；
   - $(\xi_{\mathrm{ea}}, \mathrm{Ca}, \mathrm{St})$ 无量纲气弹效率相图、网格收敛性与多保真误差界。
5. **Sec. V. Controlled Multi-Baseline Co-Design Benchmarks (WP2)**：
   - `FLUX-CoDesign-6` 任务设计；B1–B4 四基线统计对比、帕累托前沿、拓扑突破率与消融分析。
6. **Sec. VI. End-to-End Bio-Inspired Flapping-Wing Co-Design Case Study (`V4.2 → V4.4-C3`, WP3)**：
   - 展示 4 次真实跨物理场发现（普通 T300 选型、500 Hz 翼梢 `η=0.90` 副梁与实心腹板、500 Hz `55.2 N·m` 冲击催生三点同轴铰链 `-99.84%`、质量漂移 `3/10→10/10` 本体–控制协同演化）及全任务 10/10 包线验证。
7. **Sec. VII. Discussion, Limitations, and Future Wind-Tunnel Validation**：
   - 坦诚讨论纯势流+粘性核在高雷诺数深度失速下的适用边界、实物风洞 PIV/六维力天平验证计划、以及数字孪生 Sim-to-Real 迁移路线。
8. **Sec. VIII. Conclusion + Supplementary Material + Author Declarations + Data Availability Statement**。

#### 论文核心图表总蓝图（8 图 + 4 表）

| 编号 | 图表内容 | 数据来源 | 对应章节 |
| :---: | :--- | :--- | :---: |
| **Fig. 1** | **FLUXVortex × PV-CaCP 总体架构图**：多保真数字孪生（GPU `V5M-LEV+Q16` ⇄ 残差校准 ⇄ 500 Hz 36-DOF FSI）与本体–控制代码闭环反馈环路 | 系统架构矢量绘制 | Sec. II–III |
| **Fig. 2** | **高保真求解器基准与跨保真校准图**：(a) Izraelevitz Fig. 14 推力曲线；(b) ROJ11-A16 柔性膜翼；(c) 网格收敛率；(d) 500 Hz 数字孪生残差校准前后相位对比 | WP1 + WP3 | Sec. IV |
| **Fig. 3** | **`V4.3 (36%c)` vs `V4.4-C3 (8.2%c)` 三维非定常 LEV/TEV 涡结构与扭转极性翻转对比**：瞬态等值面/涡丝、展向 LESP 时程、气弹弯扭与根部 6-DOF 载荷分解 | WP1 | Sec. IV |
| **Fig. 4** | **$(\xi_{\mathrm{ea}}, \mathrm{Ca}, \mathrm{St})$ 无量纲气弹推进效率相图与消融分析**：高效脊线、LEV 脱落边界、No-LEV / Rigid 消融柱状图 | WP1 | Sec. IV |
| **Fig. 5** | **`FLUX-CoDesign-6` 四基线定量对比（B1–B4）**：(a) 样本效率收敛曲线（均值±95% CI）；(b) 多目标帕累托前沿；(c) 可行率与拓扑突破率对比 | WP2 | Sec. V |
| **Fig. 6** | **端到端演化谱系（`V4.2 → V4.3 → V4.4-C2 → V4.4-C3`）**：4 次跨物理场诊断触发的拓扑代码变异、安全系数与三点同轴铰链载荷衰减（`-99.84%`） | V4.2–V4.4 实测 + WP3 | Sec. VI |
| **Fig. 7** | **500 Hz 全任务 10/10 飞行包线与瞬态多物理遥测**：10 场景起飞–巡航–尾先着陆轨迹、18 肋雨流疲劳分布、三点铰链 500 Hz 载荷谱与 LUMOS 转矩曲线 | WP3 | Sec. VI |
| **Fig. 8** | **真实尺度 3D 数字孪生与 PBR 全任务关键帧序列**：Filament PBR 8 帧起飞/收腿巡航/尾先着陆 + 翼根三点同轴铰链微距剖视 | V4.4-C3 + WP3 | Sec. VI |
| **Table I** | 多保真物理场求解器耦合层级、计算开销与跨保真误差界汇总 | WP1 + WP3 | Sec. II/IV |
| **Table II** | `FLUX-CoDesign-6` 四基线（B1–B4）统计对比与显著性检验总表 | WP2 | Sec. V |
| **Table III** | `V4.2 → V4.3 → V4.4-C3` 全机质量、气弹、3D VLM 稳定性、铰链隔离与 RL 指标演化表 | V4.2–V4.4 实测 | Sec. VI |
| **Table IV** | V4.4-C3 10 工况全任务包线、500 Hz 翼肋/铰链最劣 SF 与续航实测明细 | WP3 | Sec. VI |

---

### WP5：投稿前科学审计、自动化复现冻结与 GitHub/Zenodo 发布

1. **数值一致性自动审计脚本 (`platform/pof_fi2027/audit_paper_numbers.py`)**：自动解析 `.tex` 中的所有定量数字与 `artifacts/experiment/202612_pof_fi2027/*.json` 逐一核对，杜绝手抄笔误。
2. **完整回归测试扩容 (`tests/test_ansys_cae_kernel.py` + `tests/test_pof_fi2027_gates.py`)**：从当前 `8/8` 扩展至 `≥ 16` 项确定性测试（覆盖 `V5M-LEV` 守恒性、残差校准有界性、PV-CaCP 闸门拦截非法拓扑、三点铰链静/动态平衡）。
3. **一键复现与发布**：编写 `scripts/reproduce_pof_fi2027.sh`，打 Release Tag `v5.0-pof-fi2027-submission`，同步归档 Zenodo 获取永久 DOI 填入 AIP *Data Availability Statement*。

---

## 3. 8 周冲刺里程碑路线图与算力规范

| 周次 | 阶段 | 核心交付物 | 退出闸门（Exit Gate） |
| :---: | :--- | :--- | :--- |
| **W1** | WP1 启动 | `run_v43_vs_v44_v5m_lev_fsi.py` + 3 档网格收敛性验证 | `V4.3` vs `V4.4-C3` 周期稳态误差 `< 1%`，网格误差 `< 2.5%` |
| **W2** | WP1 深化 | `sweep_dimensionless_aeroelastic_map.py` + `audit_multifidelity_consistency.py` | 输出 $(\xi_{\mathrm{ea}}, \mathrm{Ca}, \mathrm{St})$ 相图与 `wp1_multifidelity_error_ledger.json` |
| **W3** | WP3 校准与 10/10 | `fit_v5m_to_mujoco_residual.py` + `polish_v44c3_tailwind_10of10.py` | 500 Hz 误差降 `≥ 60%`；V4.4-C3 达成 **`10/10 Strict PASS`** |
| **W4** | WP2 框架搭建 | `pvcacp_protocol.py` + `benchmark_suite_tasks.py` + B1/B2/B3 跑通 | 沙盒校验闸门单测全绿，基线 B1–B3 完整日志落盘 |
| **W5** | WP2 全量消融 | B4 (PV-CaCP) 全 6 任务 × 5 种子跑完 + 统计检验与 Fig. 5 / Table II | `p < 0.01` 显著性确认，拓扑突破率量化闭环 |
| **W6** | WP4 图表与正文初稿 | `build_pof_fi2027_figures.py`（600 DPI 矢量 Fig. 1–8）+ `pof_fi2027_manuscript.tex` 全文初稿 | LaTeX 零错误编译，所有图片逐张视觉检查零遮挡 |
| **W7** | WP4 补充材料与精修 | SM-1..SM-5 打包（STEP/BOM/Three.js/视频/日志）+ 面向流体物理审稿人的语言与公式精修 | 内部模拟审稿（3 视角：流体物理 / AI 优化 / 航空结构）全部闭环 |
| **W8** | WP5 审计与正式投稿 | `audit_paper_numbers.py` 100% 匹配 + GitHub Release / Zenodo DOI + AIP 平台提交 | 论文 PDF + Cover Letter + SM + DOI 全部归档提交 |

### 算力与运行安全硬约束（Hard Guardrails）
- **严禁干扰宿主机 GPU 上运行的 `llama-server`**：任何 GPU `V5M-LEV` / `Q16-ANCF` 任务必须先检测空闲显存并以可控批大小运行，绝不重启或杀掉 `llama-server`。
- **多核 CPU 强化学习与 FEM 规范**：MuJoCo 4.0.1 + PyTorch PPO 统一使用 `OMP_NUM_THREADS=1` + 多进程 CPU 并行，避免 GPU 争抢。
- **测试命令约定**：所有 `pytest` 统一加 `-p no:launch_testing` 以兼容 ROS 2 环境。

---

## 4. *Physics of Fluids* 审稿人潜在质疑与预先反制矩阵

| 潜在审稿质疑 | 预先反制证据（对应工作包） |
| :--- | :--- |
| **Q1: “这更像机器人/LLM 工程论文，流体物理贡献在哪？”** | **WP1** 提供完整的三维非定常 LEV/TEV 涡动力学分析、弹性轴前移触发的扭转极性翻转机理、以及 $(\xi_{\mathrm{ea}}, \mathrm{Ca}, \mathrm{St})$ 无量纲气弹推进效率相图；**WP3** 直接实现数据驱动非定常流场残差学习回灌数字孪生，紧扣 `fi2027` 主题。 |
| **Q2: “LLM 是否只是靠记忆或人工提示调出来的个案？”** | **WP2** 在 6 项全新约束任务 × 5 种子上开展 B1–B4 受控实验，完整公开无删减的诊断 JSON 与代码 diff 日志，量化证明反馈闸门 $\mathcal{V}_{\mathrm{DT}}$ 是可行率与拓扑突破的核心驱动力（对比 B2 开环 LLM 坍塌）。 |
| **Q3: “500 Hz MuJoCo 条带气动力太粗糙，不能代表真实非定常流场？”** | **WP1 + WP3** 正面量化 `V5M-LEV+Q16` 与 500 Hz 模型的逐相位误差界，并用 `V5M-LEV+Q16` 学习的轻量化残差层校准 500 Hz 求解器，在正文中同时报告高保真复核结果与实时闭环结果。 |
| **Q4: “缺少实物风洞或试飞实验验证？”** | (1) `FLUXVortex` 流体/FSI 核心已在 Izraelevitz、Rojratsirikul 柔性膜翼及 8 种已发表真实鸟类/扑翼机风洞与飞行实测数据上完成交叉标定（功率误差 `-9.2%..+2.6%`）；(2) V4.4-C3 已产出可直接 CNC/碳管直插加工的 AP214 `.stp` 与 `O_boom` BOM，可在 Discussion 中给出清晰的台架六维力传感器与户外首飞验证路径（如投稿周期允许，亦可补入单翼扑动台架静/动推力与铰链应变片实测）。 |
| **Q5: “LLM 闭环实验是否可复现？”** | **WP5** 冻结完整代码仓、确定性 `FLUXVortex` 物理核、全部诊断/变异轨迹 JSON 与回放脚本，并申请 Zenodo DOI；即便不调用外部大模型 API，审稿人也可通过回放轨迹验证 100% 物理结果与图表。 |

---

## 5. 立即可执行的启动清单（Next-Session Kickoff）

接手执行的开发者或 AI Agent 可直接按以下 3 条命令验证环境并进入 **W1 / WP1**：

```bash
# 1. 10 秒基线健康检查（预期: 8 passed）
PYTHONPATH=src pytest -p no:launch_testing tests/test_ansys_cae_kernel.py -v

# 2. 复核当前 V4.4-C3 静态多物理审计与三点同轴铰链报告
PYTHONPATH=src python platform/codesign/audit_v44_coplanar30_codesign.py

# 3. 检查高保真 GPU V5M-LEV 与 Q16-ANCF 入口准备 WP1 移植
ls platform/warp_vpm/flux_v5m_gpu.py platform/warp_vpm/q16_real_fsi_coupling.py
```

---

## 6. 关联文档与核心交付物索引

- **最新 V4.4-C3 工程交接与 BOM 总览**：[`../HANDOFF.md`](../HANDOFF.md) | [`../AGENT_HANDOFF.md`](../AGENT_HANDOFF.md)
- **现有论文初稿底稿（`FLUXVortex` 求解器与 8 平台验证基础）**：[`fluxvortex_alphaxiv.tex`](fluxvortex_alphaxiv.tex)
- **V4.4-C3 完整审计与 10 场景 RL 实测数据**：
  - [`v44_coplanar30_codesign_audit.json`](../artifacts/experiment/20261202_v44_wing_30mm_coplanar/v44_coplanar30_codesign_audit.json)
  - [`v44_rl_mission_grandslam_summary.json`](../artifacts/experiment/20261202_v44_wing_30mm_coplanar/v44_rl_mission_grandslam_summary.json)
  - [`v44_boom_datum_coordinates_and_bom.json`](../artifacts/experiment/20261202_v44_wing_30mm_coplanar/v44_boom_datum_coordinates_and_bom.json)
- **可制造 AP214 `.stp` CAD 与离线 Three.js 数字孪生交互视图**：
  - [`v44_c2_left_wing_structure_30mm_coplanar.stp`](../artifacts/experiment/20261202_v44_wing_30mm_coplanar/v44_c2_left_wing_structure_30mm_coplanar.stp)
  - [`v44_full_aircraft_threejs_viewer.html`](../artifacts/experiment/20261202_v44_wing_30mm_coplanar/v44_full_aircraft_threejs_viewer.html)
