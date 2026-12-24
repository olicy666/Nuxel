<div align="center">

# Nuxel

**面向物理 AI 的交互原生、多部件 3D 世界表征（Interaction-Native, Multi-Part 3D World Representation）**<br/>
*外观交给 3DGS，仿真交给 MuJoCo；Nuxel 是夹在两者之间亚千字节、可微、原生支持主动安全探测的物理大脑。*

[![License: MIT](https://img.shields.io/badge/License-MIT-0284c7.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-38bdf8.svg)](pyproject.toml)
[![MuJoCo 4.1](https://img.shields.io/badge/Physics-MuJoCo%204.1-0d9488.svg)](nuxel/bridges/mujoco_bridge.py)
[![3DGS 物理引擎](https://img.shields.io/badge/3DGS%E2%86%94Nuxel%E2%86%94MuJoCo-72%20FPS%20%7C%204.45%20KiB%20(2675%C3%97)-0ea5e9.svg)](experiments/run_v26_3dgs_physics.py)
[![杂乱场景对决](https://img.shields.io/badge/%E6%9D%82%E4%B9%B1%E5%A4%9A%E7%89%A9%E4%BD%93%E5%9C%BA%E6%99%AF-4.46%20mm%20%7C%2069.4%25%20%E7%A8%B3%E6%8A%93-0284c7.svg)](experiments/run_v26_scene_showdown.py)
[![Multi-Part Real2Nuxel](https://img.shields.io/badge/%E5%A4%9A%E9%83%A8%E4%BB%B6%20Real2Nuxel-4.40%20mm%20%7C%2010.7%C3%97%20C99%20%E5%8A%A0%E9%80%9F-0284c7.svg)](experiments/run_v26_c99_24ycb_speedup.py)
[![PhysAI-Bench](https://img.shields.io/badge/PhysAI--Bench-89.4%25%20%E4%BB%BF%E7%9C%9F%E5%8F%AF%E9%AA%8C%E8%AF%81%20%7C%20267%20B-0d9488.svg)](experiments/run_v24_physai_showdown.py)
[![Bench-Interact](https://img.shields.io/badge/Bench--Interact-100%25%20%E5%AE%89%E5%85%A8%20%7C%20334%20B%20%7C%200%20%E5%A4%96%E6%8C%82-059669.svg)](experiments/run_v20_bench_interact.py)
[![Audit](https://img.shields.io/badge/%E6%B5%8B%E8%AF%95%E4%B8%8E%E5%AE%A1%E8%AE%A1-152%20%E9%80%9A%E8%BF%87%20(17%2F17%20v2.6)%20%7C%20Astra%200%2F0%2F0-10b981.svg)](PROGRESS.md)
[![Project Page](https://img.shields.io/badge/%E4%BA%A4%E4%BA%92%E9%A1%B9%E7%9B%AE%E4%B8%BB%E9%A1%B5-olicy666.github.io%2FNuxel-f472b6.svg)](https://olicy666.github.io/Nuxel/)
[![English README](https://img.shields.io/badge/Docs-English-fbbf24.svg)](README.md)

<p>
  <a href="https://olicy666.github.io/Nuxel/"><strong>&#x1F310; 点击打开交互式项目主页（场景级 PBR ↔ X 光拉幕对比 + 实时 3D 基元交互实验室）</strong></a>
</p>

</div>

---

<div align="center">
  <img src="docs/assets/hero4_scene_workbench.gif" width="96%" alt="场景级 11 物体 Nuxel 物理工作台：写实 Cycles PBR 与 X 光物理大脑实时切换 + 真实 MuJoCo 4.1.0 仿真" />
  <br/>
  <em><strong>场景级多物体物理工作台 —— 完整 11 个物体、18 个基元、3 条交互约束仅用 <code>2,361 字节</code> 唯一规范 Token 流表达（精确 Qwen3-VL <code>2,228 BPE</code> · 真实 MuJoCo 4.1.0 <code>10,035 steps/s</code>）。</strong><br/>前往 <a href="https://olicy666.github.io/Nuxel/">交互项目主页</a> 亲手拖动分屏拉幕与 3D 基元对比实验室：Barr 锥形弯柄真开口空心杯内稳稳盛着 2 颗彩色弹珠、红陶空心碗内嵌黄铜球、双层铰链木盒自动旋转打开 <code>42.4&deg;</code>、桦木空心抽屉滑出阳极氧化机柜 <code>120.0 mm</code>、砂岩盲盒内部隐藏钨钢偏心配重（质心偏移 <code>+48.5 mm</code>）、弹性冰球反弹 <code>43.1 mm</code> 后滑过局部湿油斑（<code>&mu;=0.05</code>）。</em>
</div>

<br/>

<div align="center">
  <img src="docs/assets/fig27_nuxel_v20_scene_workbench.png" width="96%" alt="场景级写实 PBR 外观与像素级对齐的 Nuxel 物理大脑 X 光并排展示" />
</div>

---

## 场景级 C99 加速引擎与真实 `3DGS ↔ Nuxel ↔ MuJoCo 4.1.0` 交互物理驱动

Nuxel 能否从单物体平滑扩展到**杂乱多物体桌面场景**，并直接为**真实 3D Gaussian Splatting (`.ply`) 照片级场景**注入可碰撞、可盛放弹珠、可改写物理规律的实时交互物理大脑？

**Nuxel v2.6** 以纯增量方式新增三个核心模块（`nuxel/_native/nuxel_scene_fast.c`、`nuxel/multipart_fast.py`、`nuxel/scene_fit.py`、`nuxel/gs_bridge.py`），对全部冻结的 `v2.2–v2.5` 代码与结果文件**零修改**；经 Linux x86\_64 全量核验（`17/17` v2.6 GPU+CPU pytest 全绿，全仓 `152` 通过 / `1` macOS 门控跳过，`68/68` 源码 SHA-256 逐字节吻合，**独立只读 Astra High Round 7 正式签核 `0 P0 / 0 P1 / 0 P2` PASS**）：

### 1. 原生 C99 + OpenMP 多部件加速引擎（`nuxel/multipart_fast.py`）

同进程串行、严格匹配线程预算（`OMP_NUM_THREADS=1`，含线协议序列化）实测全部 24 个真 YCB 激光扫描物体：
- **`simple_13` 零退化位级一致**：**`13/13` 与 `v2.5` 逐位一致**（`2.95 mm` Chamfer，`88.6%` F@5mm，`99.2%` F@10mm，`0/13` 误拆，C99 与 Python 最大 SDF 误差仅 **`1.11e-16 m`**）。
- **`multipart_11` 加速**：实时 `v2.5 1w` **`2,908.9 ms`** → `v2.6 C99 1w` **`698.3 ms`（`4.17×`）** → `v2.6 C99 4w` **`271.0 ms`（`10.73×`）**，平均 Chamfer `6.11 mm`（`64.0%` F@5mm）。
- **`all_24` 加速**：**`1,387.9 ms`** → **`370.5 ms`（`3.75×`, 1w）** → **`174.7 ms`（`7.94×`, 4w）**，平均 Chamfer **`4.40 mm`**（`77.3%` F@5mm，`93.8%` F@10mm）。*（诚实披露：均值略有改善 `4.404 → 4.400 mm`，但受 384 点 C99 MDL / top-2 空腔加速权衡影响，有 5/11 个单物体误差略有微升。）*

### 2. 12 场景 × 6 物体杂乱桌面全景对决（`72` 真 YCB 物体 · 匹配 6 线程预算）

基于带噪 4 视角深度（`1.1 mm` 噪声、`1.2%` 离群点、实例掩码引导、`scene_cache_hits=0`）重建 12 个 6 物体杂乱场景，评测**完整 6 物体杂乱场景空心接球**（严苛 `360/360` `1°` 水平密闭射线检验、`0` 缺口）与外部 CoACD 真值下的 **`N = 36` 杂乱邻物安全 80 mm 稳抓提升**（全程轨迹任意邻物最大位移 `< 35 mm`）：

| 场景级 3D 表征（`12` 场景 × `6` 物体 = `72` 物体） | 整场 Chamfer / F@5mm | 整场拟合 + 线协议耗时 *(6 线程)* | 整场 UTF-8 体积 | 6 物体仿真 FPS *(碰撞体)* | 统一质心沉降漂移 *(均最值 / 全局最值)* | 完整 6 物体空心接球 (`360/360`) | 杂乱安全 80 mm 稳抓提升 (`N=36`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Scene_OBB` | 11.25 mm / 24.6% | **0.04 s** | **2.10 KiB** | **25.7 kFPS** *(7)* | 49.63 / 299.38 mm | 0/24 (0.0%) | 7/36 *(19.4%)* |
| `Scene_Voxel_Closed` *(6 mm)* | 4.96 mm / 68.2% | 0.07 s | 226.35 KiB | 1.5 kFPS *(3,924)* | **4.75** / 9.87 mm | 0/24 (0.0%) | 8/36 *(22.2%)* |
| `Scene_Mesh_CoACD` | 6.63 mm / 38.0% | 120.00 s | 875.99 KiB | 17.1 kFPS *(121)* | 14.65 / 57.04 mm | 0/24 (0.0%) | 7/36 *(19.4%)* |
| `Scene_Nuxel_Fast` *(开环 `SurfaceThin`)* | **4.46 mm / 75.4%** | **8.31 s** *（比 CoACD 快 `14.4×`）* | **4.56 KiB** *（比 CoACD 小 `192×`）* | **18.9 kFPS** *(23)* | 5.81 / **9.49 mm** | **14/24 (58.3%)** | 12/36 *(33.3%)* |
| **`Scene_Nuxel_TwinSelect`（Ours）** | **4.46 mm / 75.4%** | **8.31 s** *(+1.92 s 规划)* | **4.56 KiB** *（比 CoACD 小 `192×`）* | **18.9 kFPS** *(23)* | 5.81 / **9.49 mm** | **14/24 (58.3%)** | **25/36 *(69.4% · 均值抬升 78.0 mm)*** |

- **显著超越全部基线**：**`Scene_Nuxel_TwinSelect`（`25/36 = 69.4%`）** 在回合级 McNemar 与场景级精确 `2^12` 符号翻转检验上均显著击败 `Scene_Mesh_CoACD`（`21–3`, $p=2.77\times 10^{-4}$ / 场景级 $p=3.42\times 10^{-3}$）、`Scene_Voxel_Closed`（`19–2`, $p=2.21\times 10^{-4}$ / $p=3.91\times 10^{-3}$）、`Scene_OBB`（`20–2`, $p=1.21\times 10^{-4}$ / $p=1.95\times 10^{-3}$）及开环 `Scene_Nuxel_SurfaceThin`（`18–5`, $p=0.0106$ / $p=0.0215$）；全部 `14/14` 成功接球空心容器均通过 `360/360` 射线零缺口验证。

<div align="center">
  <img src="docs/assets/fig38_nuxel_scene_showdown.png" width="96%" alt="C99 OpenMP 24-YCB 加速与 12 场景 6 物体杂乱桌面全景对决" />
</div>

### 3. 真实 `3DGS (.ply) ↔ Nuxel ↔ MuJoCo 4.1.0` 实时交互物理引擎（`nuxel/gs_bridge.py`）

从 48 视角标定合成 Blender 5.0.1 Cycles 桌面场景（42 训练 / 6 留出视角，噪声训练视角 Z-buffer RGB-D 初始化）训练真实 **`gsplat 1.5.3` SH3 3DGS `.ply`**（`49,112` 个高斯球，`11.62 MiB`，训练 `141.4 s`，**训练 PSNR `33.15 dB` / 6 留出视角测试 PSNR `31.06 dB`**），随后**无监督直接从 `.ply` 提取物理大脑**（零 GT 网格顶点、匹配 6 线程预算；空中 8 mm 弹珠 100% 无监督提取，中心误差仅 **`0.41 mm`**、零回退），在 **`154.2 ms`** 内完成全部 `49,112` 个高斯球绑定与 `4,429` 个桌面烘焙阴影球修复，并在**经验证严格相等的世界系质心冲量**（`v_com_diff = 0.0 m/s`, `omega_diff = 5.33e-15 rad/s`）下实时驱动 MuJoCo `4.1.0` + 原生 C99 精确 Wigner-D SH3 旋转蒙皮 + `gsplat` 渲染：

| 3DGS 物理驱动方案（`11.62 MiB .ply`） | 无监督提取耗时 | Chamfer / F@5mm | 5 物体线协议体积 *(较 `.ply`)* | Suite-A 空心接球 | MuJoCo + C99 SH3 + `gsplat` 端到端 FPS | 实时耦合接球 (`Earth`) |
|---|---:|---:|---:|---:|---:|---|
| `3DGS + Voxel_Closed` *(6 mm)* | **0.66 s** | 4.90 mm / 63.3% | 371.83 KiB *(32×)* | 0/2 *(穿底漏出)* | — | — |
| `3DGS + Mesh_CoACD` | 230.59 s | 7.03 mm / 34.8% | 844.31 KiB *(14×)* | 0/2 *(穿底漏出)* | 67.8 FPS *(mj 1.17 ms)* | **失败** *(z=9.3 mm 落桌)* |
| **`3DGS + Nuxel`（Ours）** | **16.45 s** *（比 CoACD 快 `14.0×`）* | **4.48 mm / 72.4%** | **4.45 KiB *(2,675×)*** *（完整 7 物体 NuxIR: 9.09 KiB / 1,309×）* | **2/2 *(稳稳接住)*** | **72.1 FPS** *(mj 0.53 + fwd 0.05 + SH3 8.71 + gsplat 4.74 ms)* | **稳稳接住** *(z=61.6 mm, up_con=1)* |

- **在真实 3DGS 上直接做序列化 NuxIR 反事实物理律编辑**：仅修改 `9.09 KiB` 序列化 NuxIR 中的 **`1` 个重力 Token**（`-9.81 → -1.62`）即可将同一份 `.ply` 切换至**月球低重力**（`73.2 FPS` E2E，饼干盒腾空飞移 `597.6 mm` vs 地球 `69.6 mm`，弹珠仍被稳接在 `z=64.4 mm`）；修改 **`15` 个摩擦系数 Token**（`0.65 → 0.04`）即可切换为**冰面油渍桌面**（`71.9 FPS` E2E，汤罐滑出 `444.0 mm`、锤子滑出 `492.7 mm` vs 地球 `2.9 / 0.4 mm`）。

<div align="center">
  <img src="docs/assets/nuxel_3dgs_physics_showcase.gif" width="96%" alt="真实 3DGS (.ply) 由 Nuxel + MuJoCo 4.1.0 以 72 FPS 实时驱动及反事实重力/摩擦编辑实景" />
</div>

<br/>

<div align="center">
  <img src="docs/assets/fig39_nuxel_3dgs_physics_proof.png" width="96%" alt="真实 3DGS-Nuxel-MuJoCo 提取指标、空心杯接球对比 CoACD 穿底与反事实推演证据图" />
</div>

---

## 自适应多部件 `Real2Nuxel` 与真 YCB 80 mm 稳抓提升对决

亚千字节的超二次曲面 CSG 表征能否直接从带噪 3 视角 RealSense D435 深度点云重建**真实复杂非凸多部件工具**（电钻、带柄马克杯、水壶、平底锅、锤子、铲子、挂锁、G 形夹、剪刀），同时对简单物体做到零退化？

**Nuxel 自适应多部件 `Real2Nuxel`（`nuxel/multipart_fit.py` / `multipart_bench.py`）**对简单物体保持**`13/13` 逐位一致（`0` 误拆）**，对复杂非凸物体自动分解为 `2–5` 个超二次曲面基元 + 真开口 CSG 空腔（平均仅 `1.1 KiB` UTF-8），并借助自身编译的 MuJoCo 孪生体完成候选抓取闭环验证（`TwinSelect`）。经 Linux x86\_64 全量核验（`137/137` 服务端 pytest 全绿、`900/900` 独立 MuJoCo `4.1.0` 重放、`0/296` 成功回合超过 `80.000 mm`、YCB 网格 `CC-BY 4.0`；**Astra High Round 30 正式签核 `0 P0 / 0 P1 / 0 P2`**）：

### Suite M-A：24 个真实激光扫描 YCB 物体 × 7 种 3D 表征（3 视角带噪深度）

| 3D 表征方法 | `simple_13` Chamfer | `multipart_11` Chamfer / F@5mm | **`all_24` Chamfer**（`MJ` 代理） | `all_24` F@5 / F@10 | 拟合耗时 (`all_24`) | UTF-8 体积 (`all_24`) | 仿真 FPS (`all_24`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `OBB_SOR` | 10.42 mm | 18.76 mm / 16.0% | 14.24 mm | 21.8% / 48.1% | **18.6 ms** | **364 B** | 52.8k |
| `Raw_L2_SQ` | 4.23 mm | 18.68 mm / 26.3% | 10.85 mm | 57.4% / 73.2% | 5.75 s | 392 B | 57.1k |
| `Real2Nuxel_Single` | **2.95 mm** | 12.97 mm / 42.4% | 7.55 mm *（8.07）* | 67.4% / 84.5% | 94.9 ms | 516 B | **59.6k** |
| `ConvexHull_SOR` | 5.32 mm | 9.15 mm / 43.0% | 7.08 mm | 55.8% / 78.6% | 60.4 ms | 5.96 KiB | 50.4k |
| `Mesh_CoACD` *(5 mm MC + CoACD)* | 6.05 mm | 7.07 mm / 37.1% | 6.52 mm | 41.2% / 83.0% | 77.19 s | 157.50 KiB | 36.4k |
| `Voxel_Closed` *(6 mm)* | 4.54 mm | **5.58 mm** / 59.4% | 5.02 mm | 67.5% / 91.2% | 25.4 ms | 23.35 KiB | 12.8k |
| **`Real2Nuxel_MultiPart`（Ours）** | **2.95 mm** *（13/13 逐位一致）* | **6.12 mm** / **63.6%** *（较单基元紧 `2.12×`）* | **4.40 mm** *（5.16）* | **77.1% / 94.0%** | **2.93 s** *（比 CoACD 快 `26.3×`）* | **826 B** *（比 CoACD 小 `195.3×`）* | **57.8k** |

- **全 24 物体 Chamfer 全场第一（`4.40 mm`）**，`simple_13` **`13/13` 逐位零退化**，`multipart_11` 误差减半（`12.97 → 6.12 mm`，`2.12×`），相对 `Mesh_CoACD` 快 **`26.3×`**、体积小 **`195.3×`**。*诚实权衡*：单看 `multipart_11` 几何 Chamfer，`Voxel_Closed` 更快且达 `5.58 mm`（`19.6 ms`），但需 `345.0` 个碰撞盒（`11.5k FPS` 对比 Nuxel `45.7k FPS`）、`18.51 KiB` 体积，且下游稳抓提升仅 `30.0%`。

### Suite M-B：零循环真 YCB CoACD 80 mm 平行夹爪稳抓提升（`N = 90` 配对回合 × 10 条管线）

外部真值环境完全由 **96 个真实 YCB CoACD 凸包 STL** 构建（真值侧零 Nuxel；`6` 个复杂多部件物体 × `15` 种子 = `90` 配对回合；全部检验为双侧、未校正精确 McNemar 与精确 DP-Wilcoxon 检验）：

| 评测管线（`N = 90` 配对真 YCB 回合） | 稳抓提升率 | 平均抬升 | 拟合 + 规划总耗时 | UTF-8 体积 | 分物体（`杯 / 水壶 / 锅 / 电钻 / 锤 / 铲`） |
|---|---:|---:|---:|---:|---|
| `Single_Analytical` / `Single_SurfaceThin` | 1.1% *(1/90)* | 8.3 / 7.9 mm | 1.00 / 2.05 s | 454 B | `0 / 0 / 0 / 0 / 0 / 1` |
| `ConvexHull_SurfaceThin` | 21.1% *(19/90)* | 33.9 mm | 0.19 s | 4.56 KiB | `0 / 0 / 0 / 0 / 5 / 14` |
| `Voxel_Closed_SurfaceThin` | 30.0% *(27/90)* | 36.4 mm | 0.16 s | 18.61 KiB | `0 / 0 / 1 / 1 / 11 / 14` |
| `OBB_Analytical` / `OBB_SurfaceThin` | 33.3% *(30/90)* | 34.8 mm | **0.01 / 0.15 s** | **351 B** | `0 / 0 / 1 / 0 / 15 / 14` |
| `Mesh_CoACD_SurfaceThin` | 43.3% *(39/90)* | 43.3 mm | 42.04 s *(41.89+0.15)* | 147.77 KiB | `0 / 0 / 3 / 7 / 15 / 14` |
| `Nuxel_MultiPart_SurfaceThin` *(开环)* | 50.0% *(45/90)* | 48.4 mm | 23.12 s *(18.17+4.95)* | 1.11 KiB | `0 / 0 / 5 / 12 / 15 / 13` |
| **`Nuxel_MultiPart_TwinSelect`（Ours）** | **62.2% *(56/90)*** | **61.0 mm** | **25.45 s** *(18.17+7.28)* | **1.11 KiB** *（比 CoACD 小 `133.3×`）* | **`6 / 2 / 6 / 14 / 15 / 13`** |
| *`GT_Oracle_Reference`（单候选真值）* | *53.3% (48/90)* | *54.6 mm* | *0.14 s* | *174.70 KiB* | *`0 / 0 / 4 / 14 / 15 / 15`* |

- **自孪生闭环验证带来显著优势**：**`Nuxel_MultiPart_TwinSelect`（`56/90 = 62.2%`，均值抬升 `61.0 mm`）** 显著超越 **`Mesh_CoACD_SurfaceThin`（`39/90 = 43.3%`）**（**`21–4`**，精确 McNemar $p = 9.11 \times 10^{-4}$，抬升 Wilcoxon $p = 1.45 \times 10^{-3}$，总耗时 Wilcoxon $p = 2.87 \times 10^{-5}$）、**`Nuxel_MultiPart_SurfaceThin`（`45/90 = 50.0%`）**（**`11–0`**，McNemar $p = 9.77 \times 10^{-4}$，抬升 $p = 2.56 \times 10^{-6}$；校验器 `TP=44, FP=8, FN=12, TN=26`，`26` 次换选实现 **`11` 次变好 / `0` 次变差**）、`Voxel_Closed`（`30–1`, $p=2.98\times 10^{-8}$）、`OBB`（`27–1`, $p=2.16\times 10^{-7}$）、`ConvexHull`（`38–1`, $p=1.46\times 10^{-10}$）与单基元（`55–0`, $p=5.55\times 10^{-17}$），同时比 `Mesh_CoACD` 体积小 **`133.3×`**、总耗时快 **`1.65×`**（拟合快 **`2.31×`**）。
- **诚实未显著披露**：不开启 `TwinSelect` 时，开环 `Nuxel_MultiPart_SurfaceThin`（`50.0%`）与 `Mesh_CoACD_SurfaceThin`（`43.3%`）在成功率与抬升高度上**无统计显著差异**（`10–4`, McNemar $p = 0.1796$，抬升 $p = 0.1625$，总耗时显著更快 $p=7.61\times 10^{-6}$）；`TwinSelect`（`62.2%`）相对无闭环校验的单候选 `GT_Oracle_Reference`（`53.3%`）同样**未达统计显著**（`14–6`, McNemar $p = 0.1153$，抬升 $p = 0.1287$）。

<div align="center">
  <img src="docs/assets/fig36_nuxel_v25_multipart_showdown.png" width="96%" alt="自适应多部件 Real2Nuxel Suite M-A 与 Suite M-B 80 mm 稳抓提升全景对决" />
</div>

<br/>

<div align="center">
  <img src="docs/assets/fig37_nuxel_v25_multipart_visual_proof.png" width="96%" alt="自适应多部件 Real2Nuxel 几何重建与真实 MuJoCo 80 mm 稳抓提升实景证据" />
</div>

---

## `Nuxel-PhysAI-Bench`：6 种 3D 表征真 YCB 多维对决（`fast_fit.py` / `physai_bench.py`）

在基于 192 个真 YCB 24-hull CoACD 网格构建的零循环闭环基准上（Suite A `14` 个真实物体 + Suite B `160` 配对回合 × `12` 条实时重建管线 = `1,920` 次 MuJoCo `4.1.0` 评测，严格遵守 `max_ee_x <= 105.0 mm`；**Astra High Round 6 `0 P0 / 0 P1 / 0 P2`**）：

- **Suite A（原生 C99 IRLS LM 拟合器 `nuxel_fit_fast.c`）**：`Real2Nuxel_Fast` 在 6 种表征中 Chamfer 全场第一（**`3.01 mm` 全量 / `3.33 mm` 空心**；编译 MuJoCo 代理 `3.35 / 3.62 mm`），且是**唯一**实现 **`8/8 (100%)`** 严格向上接触空心接球（`0/6` 实心误报）的方案——对比 `Mesh_CoACD`（`6.03 mm`, `1/8` 接球, `83.37 s` 慢 **`679.7×`**, `76.4 KiB` UTF-8 / `68.5 KiB` 二进制大 **`339.2× / 550.2×`** 于 Nuxel 的 **`230.5 B / 127.4 B`**）、`Voxel_Closed`（`4.49 mm`, `1/8` + `2/6` 误报, `9.5k FPS` 对比 Nuxel `71.4k FPS`）与凸基线（`0/8`）。
- **Suite B（`N=160` 逐回合实时重建 + 等预算 `JointID`）**：
  - **`Nuxel_Full_JointID_MPC`** 取得 **`99.4% (159/160)`** 实时内部空腔通过、**`89.4% (143/160)`** 端到端 `Sim-Verified`（对比等预算 `Mesh_CoACD_JointID` **`13.1% [21/160]`**, $p=3.76\times 10^{-37}$；`Voxel_Closed_JointID` **`5.0% [8/160]`**, $p=4.59\times 10^{-41}$）、**`64.4% (103/160)`** `Sim-Verified ≤10 mm`（对比 `8.8%` / `4.4%`, $p \le 4.57\times 10^{-23}$），`0.0%` 压坏/倾倒，每回合仅 **`258.6 ms`**（比 CoACD `204.2 s` 快 **`789.5×`**）与 **`267 B`**（小 **`329.4×`**）。
  - *诚实盲执行披露*：若忽略内部物理孪生验证，仅看盲执行总成功率，`Nuxel_Full_JointID_MPC`（`89.4%`）与等预算 `Mesh_CoACD_JointID`（`91.9%`, $p=0.388$）及 `Voxel_Closed_JointID`（`86.2%`, $p=0.302$）**无显著差异**；但在盲执行高精度放置上 Nuxel 显著优于 CoACD（`≤10 mm` `64.4%` vs `52.5%`, $p=0.0271$；均值误差 `9.44` vs `11.08 mm`, $p=0.0086$）。

<div align="center">
  <img src="docs/assets/fig34_nuxel_v24_physai_showdown.png" width="96%" alt="Nuxel-PhysAI-Bench 六种 3D 表征多维权衡与 160 回合真 YCB 物理 AI 对决" />
</div>

<br/>

<div align="center">
  <img src="docs/assets/fig35_nuxel_v24_multirep_visual_proof.png" width="96%" alt="025_mug 多表征落球物理实拍与 Suite B 官方非 Oracle 第 21 回合全流程实录" />
</div>

---

## 可微几何世界模型 `GeoWM`、真实点云 `Real2Nuxel` 与在线梯度辨识

Nuxel 同时充当**可微几何世界模型（`world_model.py` / `online_id.py` / `real_fit.py`）**，通过在线梯度联合辨识隐式摩擦、质量、偏心质心与手眼几何失配（**Astra High Round 16 `0 P0 / 0 P1 / 0 P2`**）：

<div align="center">
  <img src="docs/assets/nuxel_v22_geowm_showcase.gif" width="96%" alt="可微 Nuxel GeoWM 与在线梯度辨识在 MuJoCo 4.1.0 中的操作轨迹演示" />
</div>

- **可微 `GeoWM`（3 种子 RTX 4090，4 类操作任务）**：`fragile_cup` 域内 **`72.9±6.0%`**（压溃 `5.7%`）大幅领先 `PPO_Oracle_120k`（`22.9±3.9%`, 压溃 `30.7%`）与 `MLP_WM`（`59.4±7.1%`, 压溃 `24.0%`）；`eccentric_box` 域内 **`97.4±0.7%`** / 域外 **`46.9±7.6%`**（对比 `PriorOnly 2.1%` / `PPO 11.5%`）；`articulated_drawer` 域内 **`99.0±0.7%`** / 域外 **`96.9±1.3%`**（对比 `PPO 23.4%`）。*诚实边界*：`oil_patch_slide` 域外 `OnlineGradID`（`38.0±5.1%`）落后于 `KnownPhi`（`66.1%`）与 `MLP_WM_KnownPhi`（`72.9%`）。
- **真实深度点云 `Real2Nuxel_Adaptive`（`300` 个 ScanObjectNN + `24` 个真 YCB）**：在真实含 `26.07%` 背景杂波的 **ScanObjectNN** 上，`OBJ_ONLY` 达 **`84.6 mm (5.37% diag)`**、`OBJ_BG` 达 **`104.8 mm (6.60% diag)`**（对比 `Raw_L2_SQ 114.3 / 130.3 mm`、`OBB_SOR 119.7 / 165.8 mm`），体积仅 **`189–198 B`**（比原始点云小 `124×–130×`，解码 `sim_valid 100%`）；真 **YCB (`N=24`)** 达 **`4.57 mm`** 浮点 / **`4.59 mm`** 解码（`6/6` 空心接球、`0/12` 误报、`206 B` = 比真值网格小 `304×`）。
- **零样本感知几何迁移 `Real2GeoWM`（`N=156` 真 YCB 回合，`0%` 压杯）**：`GeoWM_JointGradID_Real2Nuxel` 将旧版 `LegacyGradID` 从 `54.49%` 拯救至 **`67.31%`（`105/156`，误差 `26.41 mm`）**，接触后轴长误差削减 **`-48.1%`**（`7.22 → 3.75 mm`），并领先 `Joint OBB`（`52.56%`）与 `MLP+Joint`（`52.56%`）。*诚实披露*：在总成功率上 `JointGradID` 与 `GeoWM_PriorOnly_Real2Nuxel` **持平**（均为 `105/156 = 67.31%`，均值误差 `26.41 vs 26.48 mm`，净胜 `0` 局：`10–10`）。

<div align="center">
  <img src="docs/assets/fig32_nuxel_v23_real_to_nuxel.png" width="96%" alt="ScanObjectNN 与真 YCB 点云 Real2Nuxel 重建及零样本 GeoWM 迁移汇总图" />
</div>

---

### 真实 MuJoCo 4.1.0 全 8 项物理现象实景展示 &amp; 极致 RL 性能引擎

<div align="center">
  <img src="docs/assets/nuxel_mujoco_physics_zoo.gif" width="96%" alt="真实 MuJoCo 4.1.0 全 8 项物理现象同步动图（含原生 3D 接触力矢量、质心球与关节轴）" />
  <br/>
  <em><strong>100% 真实 MuJoCo 4.1.0 物理现象全景（原生 3D 接触力箭头 / 质心球 / 关节轴直拍）：</strong>全部 8 宫格均从规范 Nuxel Token（293&ndash;994 B，8/8 无损往返）直接编译运行——多米诺碰撞（<code>106.1 N</code>，4/4 倾倒）、弹性恢复系数反弹（<code>7.1 / 133.4 / 311.8 mm</code>）、干摩擦 vs 局部油斑（<code>138.3 vs 667.1 mm</code>）、空心 CSG 封闭包络 vs 真多壁面（<code>0/3 vs 3/3</code>）、偏心质心悬崖平衡（<code>-54.9 mm</code>）、铰链/滑轨/锁止关节（<code>79.3&deg; / 145.2 mm / 0.00 mm</code>）、屈服压溃实时告警（<code>61.2 N &gt; 18 N</code>）与跨重力月球/地球/2G（<code>373.4 / 126.0 / 101.5 mm</code>）。</em>
</div>

- **零精度损失 RL 性能引擎（`137/137` Linux `pytest` 全绿 · 零 GPU 占用）**：
  - **`NuxelMuJoCoSession` 原地热更新**：质量、惯量、偏心质心、几何尺寸、摩擦、恢复系数、刚度、关节阻尼/限位、油斑 `SP` 与重力免重编译直接写入 `MjModel`（配合几何键空心惯量缓存），域随机化更新提速 **`36.8×`（`35.24 → 0.96 ms` · `1,044 次 reset/秒`，双精度轨迹误差 `<1e-11 m`）**，拓扑变化时自动无缝重编译。
  - **`NuxelBatchSimulator` &amp; `NuxelVecEnv`（无 GIL 多核并行 RL 池）**：结合 MuJoCo 4.1 C 级 `mj_step(m, d, nstep)` 与多线程槽位，32 核 CPU 跑出 **`3,751 次/秒`（`937,693 mj_steps/s`，`1,875×` 实时，0 GPU）**；32 路域随机化 Gymnasium 风格并行环境实测 **`2,352 env_steps/s`**（内置实时 `F_yield` 压溃监测）。
  - **去冗余规范编码器 + 零依赖 ANSI C99 内核（`nuxel_fast.c` / `nuxel_fit_fast.c`）**：规范编码提速 **`4.0×`（`19.80 → 4.89 ms` 热态 / `5.55 ms` 冷态 / `0.37 ms` 无规范化，`254/254` SHA-256 逐字节一致）**；Barr 弯柄空心杯 SDF 提速 **`4.2×`（`12.12 → 2.86 ms`）**、空心杯提速 **`1.9×`（`2.87 → 1.49 ms`）**，严格 IEEE-754 误差 **`< 1e-16 m`**（未编译时自动静默回退纯 NumPy）。

<div align="center">
  <img src="docs/assets/fig29_nuxel_v21_rl_speedup.png" width="96%" alt="Nuxel 极致 RL 性能引擎加速实测图" />
</div>

### 一个 Nuxel 基元到底和点云、3DGS 高斯、Mesh、URDF 有什么本质区别？

| 3D 表征的最小基元 | 单个元素编码了什么？ | 内外之分与真开口空腔 | 隐藏物性、关节与不确定性 | 单物体体量 / 大模型可读性 |
|---|---|---|---|---|
| **点云 Point** (`x,y,z,rgb`) | 无面积、无体积的离散表面采样点 | ❌ 无内外拓扑，无法表达空心壁厚 | ❌ 无任何质量、摩擦、关节 | ~336 KiB / 4k 点 *（大模型无法直接读写）* |
| **3DGS 高斯椭球** (`μ,Σ,α,SH`) | 面向渲染的半透明辐射场椭球 | ❌ 软密度外壳（空腔代理精度仅 `29.7%`） | ❌ 仅视觉外观，无物理参数 | ~784 KiB / 4k SH0 椭球 *（完整 SH3 约 `4.2×`）* |
| **三角网格 Mesh / GLB** | 无序的 `(顶点, 三角面)` 多边形汤 | ⚠️ 需外部 BVH 射线求交（SDF 慢 `311×–1,250×`） | ❌ 只有几何外壳，无物性/不确定性 | 68.9–270.8 KiB *（拓扑不唯一）* |
| **URDF / MJCF XML** | 手工编写的刚体连杆与惯性 XML 标签 | ❌ 基元导出丢弃 `47/47` 空心 CSG 内腔 | ⚠️ 静态点估计；无屈服上限、不确定性与局部油斑 | `1.9–3.2 KiB`（VLM 生成多耗 **`2.87×`** Token） |
| **Nuxel 基元（`P + D + M + JP + SP`）** | **1 个可变形超二次曲面（`ε₁,ε₂,taper,bend`）+ CSG `sign∈{+1,-1}` + 解析 SDF + `(m,μ,k,F_yield,e)` + `±σ` 信念 + 关节 + 局部斑块** | **✅ 解析隐式场 `F(x)=0`、`100%` 空心 CSG 与真开口多壁面 MuJoCo 碰撞（速度仅 `-3.39%`）** | **✅ 原生承载质量、偏心质心、压溃上限、恢复系数、铰链/滑轨 `JP`、油斑 `SP` 与 CBF `TokenPatch` 增量补丁** | **约 `110 B`/基元 · `334 B`/任务 · 整张 11 物体场景仅 `2,361 B`（`1.0×`）** |

---

**为什么物理 AI 需要一套全新的 3D 中间表征？**

- **3DGS / 点云 / Mesh**：视觉极其逼真，但只是**没有物理大脑的一层皮**（缺质量、摩擦、压溃极限、关节），且体量高达数百 KB 到数 MB（比 Nuxel 大 **`134×–1,526×`**），视觉大模型根本吐不出来。
- **URDF / MJCF / USD**：仿真器喜欢，但实测 URDF XML **冗长（生成长 `2.87×`、批量推理慢 `2.73×–2.78×`、训练慢 `1.49×`）、非规范**，且基元导出器丢弃空心 CSG 内腔（`47/47`）、屈服上限与不确定性信念；在共享中立任务前缀的 `N=2,400` 公平正面对决中（双臂均 `100%` 合法且 `0` 截断），Nuxel 在 URDF 原生联合指标领先 **`+39 至 +43 pp`**（**`96.0%/97.0%` vs `57.0%/54.0%`**，精确 McNemar Hard $p=3.64\times 10^{-12}$ / SI $p=2.27\times 10^{-13}$），即便在双方 GT 上限均为 `100%` 的 `Solid-Only 56` 子集也领先 **`+32.1 至 +33.9 pp`**（**`94.6%/96.4%` vs `62.5%/62.5%`**，Hard $p=7.63\times 10^{-6}$ / SI $p=3.81\times 10^{-6}$）。
- **主流离散 3D / VLA 分桶 Tokenizer**：看似对大模型友好，但我们的大规模 Scaling Law 实证其存在**域外反缩放（OOD 物理泛化 `0.0%`，数据越多反而越差）**。

**Nuxel**（源于拉丁语 *nux*“固态内核” + *element*）专打这个空白：**一套约 311 Token（100 场景域外均值）、唯一规范化、连续十进制的物理世界中间语言**——让 **4B 视觉大模型** 从 2 张图**自回归生成** **`2.44 mm`** 级可交互世界（`v1.0.2` 巩固版，`RGB-Shuffle` 追踪 **`100.0%`**；v0.7 终点 `2.58 mm`），靠内联空间锚点实现**文本输入 `K=8` 杂乱场景零样本 `89.0%`（纯 SI `96.0%`）** 外推，解析接触 SDF 比 Trimesh 纯 Python/Rtree BVH **快 `311×–1,250×`**，在 **单线程 CPU MuJoCo `4.1.0`** 上以 **`112×` 实时速度（`224` 次 `0.5 s` 推演/秒）** 仿真，并支持与 **URDF / GLB / Blender** 双向互转。

<div align="center">
  <img src="docs/assets/hero3_xray_physical_brain.gif" width="96%" alt="写实 Cycles PBR 外观 + X 光 Nuxel 物理内核与 7-DoF 防塌方闭环演示" />
  <br/>
  <em><strong>外观 = 写实 Cycles PBR 皮肤 · 物理大脑 = 441 Token Nuxel 内核（仅 476 字节）。</strong><br/>精选代表性仿真示例（MuJoCo 4.1.0，seed 13）：X 光扫描揭示表面之下的空心 CSG 内腔、质量、摩擦与压溃极限；纯几何基线直接抽走底座导致赤陶空心杯倾倒 90.0&deg; 并承受 364.5 N 撞击压溃（左），Nuxel 通过 52 ms 独立脑内预演自动先轻柔拆叠再搬运（0.0&deg; 倾倒、峰值夹力 5.8 N &lt; 10.7 N 屈服上限、零压溃，右）。</em>
</div>

---

## 交互原生架构与主动安全探测

仅靠纯视觉永远无法观测隐藏质心偏移、内部空腔、壁厚刚度、屈服压溃极限、铰链轴线、恢复系数或桌面局部油渍。**Nuxel** 将“安全主动交互获取隐式物性”直接内建为 3D 表征的一等公民——同时保持 **全部历史标杆场景 `16/16` 逐字节兼容（`0` 条额外扩展行）**：

- **四类物理属性可观测性分层（`nuxel/interact.py`）**：严格区分视觉先验初始化层（`C0`：外形、位姿、Barr 锥度/弯曲变形 `D`、待确认空腔）与必须通过安全交互识别的隐式属性层（`C1`：被动触觉刚度/空腔轻捏；`C2`：动力/运动学主动试探偏心质心、质量、摩擦与铰链/滑轨关节 `JP`；`C3`：碰撞恢复系数 `M` 与局部摩擦油斑 `SP`）。
- **真开口空心 MuJoCo 碰撞壁 + Barr 变形 + 低摩擦椭圆锥稳定性（`mujoco_bridge.py` / `blender_bridge.py`）**：开口空心容器现已编译为真实多壁面碰撞几何（`__nuxel_hw*`，支持弹珠落入锥形弯柄杯内与双层铰链盒开合），吞吐代价仅 **`-3.39%`（`61,333.3 steps/s` = `122.7×` 实时，对比封闭外包络 `63,485.8 steps/s`）**；并启用显式 `cone="elliptic"`、`condim="1"` 零摩擦模式与超低摩擦过阻尼接触稳定（实测低至 $\mu = 0.0$ 均无接触力尖峰）。
- **CBF 守护主动探测 → 可回放 `TokenPatch` 闭环（`nuxel/interact.py` / `nuxel/tokenizer.py`）**：`plan_safe_probe` → `execute_probe_in_mujoco`（覆盖第 0 步预沉降、主动探测与 `2.5 s` 滑行余震安全监测）→ `ingest_interaction` → `apply_unified_token_patch` 原地更新规范 Token 流（中位补丁仅 **`224 B`**、**`0` 外挂文件**），并基于 Knaster–Tarski 单调固定点完备搜索与独立隔离 `Decimal` 上下文**数学保证编解码永不放松安全下界**（Linux **`93/93` pytest 零警告通过**，历经 **17 轮 `gpt-6.3-astra --effort high` 独立对抗审计获最终 `APPROVE` — 0 P0 / 0 P1 / 0 P2**）。

<div align="center">
  <img src="docs/assets/fig25_nuxel_v20_blender_showcase.png" width="96%" alt="Nuxel Blender 5.0.1 Cycles 展示：锥形弯柄真开口空心杯、2-Hop 铰链盒与偏心质心 X 光透视" />
  <br/>
  <em><strong>Nuxel 几何表达与内部结构实拍（Blender 5.0.1 Cycles）：</strong>(1) Barr 锥度+弯柄真开口空心陶杯，橙色弹珠稳稳停在真实内腔底部；(2) 双层嵌套铰链木盒绕探测恢复的红色背边转轴开合；(3) 半透明 X 光盒清晰揭示隐藏偏心金属配重与 +62 mm 质心偏移。</em>
</div>

### Bench-Interact v2.13（`N = 96` 场景/方法 × 双赛道 = `768` 次真实 MuJoCo `4.1.0` 独立评测）

在 Linux x86\_64（MuJoCo `4.1.0`，纯 CPU、`CUDA_VISIBLE_DEVICES=""`）下对 4 类视觉外观完全歧义的物理任务评测（**T1** 四象限空心/实心脆/硬容器、**T2** 偏心 vs 对称质心抬升、**T3** 外观全同铰链/滑轨/固定箱、**T4** 局部油斑 SWAP + 弹跳恢复系数投放）：

| 评测赛道（`每组 N = 96 场景`） | 方案 | 探测安全率 | 参数/四象限识别 | 编译模型保真 | 纯物理操作成功 | 完整状态字节 | 增量补丁字节 | 外挂文件数 | 单轮中位耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **赛道 A（原生体系对比）** | `mesh_trimesh` | 93.8% | 56.2% | 47.9% | 54.2% | 43,824 B | 0 B | 0 | 38.64 ms |
| **赛道 A（原生体系对比）** | `particles_3dgs` | 93.8% | 79.2% | 70.8% | 77.1% | 40,960 B | 8,192 B | 0 | 37.07 ms |
| **赛道 A（原生体系对比）** | `urdf_xml` | 93.8% | 75.0% | 75.0% | 81.2% | 1,902 B | 188 B | 0 | 35.79 ms |
| **赛道 A（原生体系对比）** | **`nuxel_v2`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **334 B** | **224 B** | **0** | 46.08 ms |
| **赛道 B（等策略表征消融）** | `mesh_sidecar` | 100.0% | 100.0% | 100.0% | 100.0% | 43,878 B *(`131.4×`)* | 71 B *(T1: 1,838.5 B)* | 3 | 41.81 ms |
| **赛道 B（等策略表征消融）** | `particles_sidecar` | 100.0% | 100.0% | 100.0% | 100.0% | 40,960 B *(`122.6×`)* | 8,192 B | 3 | 40.57 ms |
| **赛道 B（等策略表征消融）** | `urdf_sidecar` | 100.0% | 100.0% | 100.0% | 100.0% | 1,971.5 B *(`5.9×`)* | 184 B | 2 | 38.42 ms |
| **赛道 B（等策略表征消融）** | **`nuxel_v2`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **334 B（`1.0×`）** | **224 B** | **0** | 43.98 ms |

- **显著性检验（赛道 A 纯物理操作成功率，Holm–Bonferroni）**：`nuxel_v2` 相对 `urdf_xml` **`18–0`**（$p_{\text{holm}}=7.63\times 10^{-6}$，聚类分层 95% CI `[13.54, 23.96]%`）、相对 `particles_3dgs` **`22–0`**（$p_{\text{holm}}=9.54\times 10^{-7}$，CI `[17.71, 27.08]%`）、相对 `mesh_trimesh` **`44–0`**（$p_{\text{holm}}=3.41\times 10^{-13}$，CI `[37.50, 53.12]%`）。连续识别精度：**T1 四象限 `100.0%`**、**T2 质心 MAE `2.79 mm`**、**T3 铰链轴向误差 `0.0°` / 轴线距 `1.42 mm`**、**T4 油斑 `TPR 1.0 / FPR 0.0`** 及恢复系数 $e$ MAE **`0.033`**。
- **赛道 B 公平消融与诚实代价披露**：当给 Mesh/3DGS/URDF 同样配上安全探测策略并外挂 `2–3` 个自定义 sidecar 文件后，各基线同样可达到 `100.0%` 成功率，从而纯净剥离出 Nuxel 的表征优势：**单一可读文本仅 `334 B`、`0` 外挂（比基线紧凑 `5.9×–131.4×`）**；诚实代价在于规范十进制序列化耗时 `3.29 ms`（基线 `0.04–0.54 ms`），使全链路中位延迟为 `43.98 ms` 对比基线 `38.42–41.81 ms`（其中约 `33–35 ms` 为各组共有的 MuJoCo 模型编译开销）。

<div align="center">
  <img src="docs/assets/fig24_nuxel_v20_interact_bench.png" width="96%" alt="Nuxel Bench-Interact 双赛道基准评测结果" />
</div>

### 单卡真实 VLM 全量实证（`Qwen3-VL-4B` · 3 阶段单卡串行：`GPU 2 → GPU 1 → GPU 1`）

三阶段全部严格**每次仅占 1 张 RTX 4090** 串行执行（全流程 **`0` 截断**，Linux x86\_64 MuJoCo `4.1.0` CPU 评测，结束后 GPU 1 释放至 `18 MiB / 0%`）：

1. **Stage 1（`2B`）— 3D Hungarian 抗先验视觉巩固（`9.6k` 基座 + `1.6k` 巩固）**：
   - `MM-Hard-100 / MM-SI-100`：`S_joint_full_vis` 达 **`100.0% / 100.0%`**（`[96.3, 100.0]%`），`PosMAE = 2.43 / 2.44 mm`（中位 `2.00 / 1.75 mm`），`Hollow F1 = 100.0%`，`Mat<5% = 100.0%`，`MuJoCo Stable = 100.0%`；分开报告的严格动力学指标 `s_joint_full` 为 **`71.0% / 63.0%`**（`GT 受控 rollout = 98.0% / 97.0%`，Linux x86\_64 重跑 100% 逐项复现；macOS ARM64 重放因临界滑碰浮点敏感为 `67%/61%` 与 `92%/94%`）。
   - **视觉因果与 `Vis-CF-60`**：`RGB-Shuffle` **`100/100 (100.0%)`** 追踪图像（物体数匹配 `100.0%`、严格 `<25 mm` `97.0%`）；`Color-Perm` 漂移 `1.83 mm`、空心不变 `48/48 (100.0%)`；`Binding-Swap` **`48/48 (100.0%)`** 全四项严苛通过；`Vis-CF-60` 总计 **`40/60 (66.7%)`**（空心 `20/20`、堆叠 `20/20`，诚实边界：薄壁 vs 厚壁 strict **`0/20`**, 方向 `>0.5 mm` **`8/20 [40%]`**）。
2. **Stage 2（`2A`）— 共享中立任务前缀、等构型 `URDF vs. Nuxel` 正面对决（`N=2,400`）**：
   - 相同 Qwen3-VL-4B、图像、物理信息、LoRA 与共享中立任务前缀，后接各自格式专属 schema 指令（Nuxel `1,259` 字符 / 上限 `640` tok 对比 URDF `1,645` 字符 / 上限 `1,536` tok；双臂均 `100%` 语法解析通过、`0` 截断；样本数相同 `N=2,400`，监督 token 分别为 `751k` vs `2.20M`）：
   - **主指标 URDF 原生联合通过率（`All 100`，`Hard / SI`）**：Nuxel **`96.0% / 97.0%`** vs URDF **`57.0% / 54.0%`**（精确 McNemar `39–0` $p=3.64\times 10^{-12}$ / `43–0` $p=2.27\times 10^{-13}$）。
   - **双方 GT 上限均为 `100%` 的 `Solid-Only 56` 子集**：Nuxel **`94.6% / 96.4%`** vs URDF **`62.5% / 62.5%`**（`18–0` $p=7.63\times 10^{-6}$ / `19–0` $p=3.81\times 10^{-6}$）；**`GT-Feasible 92`**：**`95.7% / 96.7%`** vs **`62.0% / 58.7%`**（Hard $p=9.31\times 10^{-10}$ / SI $p=5.82\times 10^{-11}$）。
   - **表达能力与效率**：全物理 `S_joint_full_vis` `79.0%/81.0%` vs `0.0%/0.0%` *（URDF GT 往返上限即 `0%`，反映协议表达差异而非学习能力为零）*；生成少 **`2.87×`** token（`328.4 vs 942.3/941.9`）、推理快 **`2.73×–2.78×`**（`7.71/7.53 vs 21.03/20.93 s/w`）、训练快 **`1.49×`**（`27.14 vs 40.45 min`，显存 `11.61 vs 14.43 GiB`）、3D 定位误差低 **`2.35×–2.38×`**（`9.69/9.70 vs 22.77/23.05 mm`，双侧 Wilcoxon 符号秩检验 $p=5.12\times 10^{-15} / 7.16\times 10^{-15}$）。
3. **Stage 3（`1`）— `Bench-V2-VLM` 缩放实验（`N=600, 1,200, 2,400`，单种子）与端到端主动探测闭环**：
   - 基于 `6,500` 张全新 OIDN 去噪 Blender `5.0.1` Cycles 图像（留出参数区间 `0/13` 重叠）。
   - **Mode-1 留出区间泛化缩放** *（材料/恢复系数/油斑摩擦含文本测量输入，非纯视觉推断）*：`语法与 MuJoCo 稳定` `94.2% → 96.7%/95.8% → 100.0%`，`OOD Val NLL` `0.1149 → 0.0966 → 0.0814`，`PosMAE` `69.84 → 38.61 → 16.23 mm`（`-76.8%`，覆盖 `113/116/120`），`Barr Taper` `0.268 → 0.250 → 0.170`，`SP A4-only F1` **`100.0%`**（`0` 误报，中心误差 `74.69 → 24.08 mm`）。*诚实失败边界*：`Barr Bend MAE`（`0.878 → 1.013 → 1.118 m⁻¹`）与 `SP Radius MAE`（`8.00 → 14.11 → 19.24 mm`）随规模增大在留出区间上退化；`N=2,400` 关节分类 `73.3%` 实为全部 30 场景预测 Revolute（`22/22` 铰链、**`0/8` 滑轨召回**）。
   - **Mode-2 端到端闭环（`N=600 → 1,200 → 2,400`，`n=120` 场景）**：VLM C0 视觉初始化与探测通道选择**无任何 GT 位姿输入**，执行层为模拟器辅助（最近 GT 目标关联与 `<=80 mm` 可达判定、A1 夹持轴用 GT 几何、A2 下游控制器用仿真位姿速度反馈）。严格闭环随规模跃升：`N=600` `13.3% → 18.3%`（`7–1`, 精确 McNemar $p=0.0703$ 未显著）→ `N=1,200` `32.5% → 45.0%`（`18–3`, $p=1.49\times 10^{-3}$）→ **`N=2,400` `44.2% (53/120) → 73.3% (88/120)`**（**`+29.2 pp`**，单种子测试抽样分层 bootstrap 95% CI `[+20.83, +37.50] pp`，精确 McNemar **`36–1`, $p=5.53\times 10^{-10}$**；不含安全门控的下游操作成功率 **`81.7% [98/120]`**；TokenPatch 中位数在 `119` 有效场景累计 **`386 B`**，单次补丁中位数 **`262 B`**）。
   - **分任务表现（`N=2,400`，所有 $p$ 值均相对 C0 开环，Holm 校正后均 `<0.05`）**：`A1 40.0% → 70.0%`（$p=3.91\times 10^{-3}$，`30/30` 安全）、`A2 63.3% → 96.7%`（$p=6.35\times 10^{-3}$，`30/30` 安全）、`A3 73.3% → 100.0%`（$p=7.81\times 10^{-3}$，`30/30` 安全，纯无提示中性图关节类型 `0% → 100%`）。**`A4` 诚实边界**：开环 `0.0% (0/30)` → **严格闭环 `26.7% (8/30)`**（相对开环 $p=7.81\times 10^{-3}$）vs **最佳固定先验 `43.3% (13/30)`**（`dead_matte_e010_mu053`；训练集经验均值基线 `0.0%`）vs **纯下游操作 `60.0% (18/30)`**（与事后最佳固定先验差异均未显著：`4–9` $p=0.267$ / `6–1` $p=0.125$）；该任务 **逐探测安全率为 `56/75 (74.7%)`、逐场景全安全为 `9/30 (30.0%)`**，同期 C0 执行场景定位误差为 **`18.03 mm`**（9 个安全场景 `9.37 mm` 对比 19 个不安全场景 `22.13 mm`；全 29 有效场景 `29.43 mm`）。

<div align="center">
  <img src="docs/assets/fig26_nuxel_v20_gpu_scaling_closedloop.png" width="96%" alt="Nuxel 单卡真实 VLM 评估：中立提示词 URDF 对决、3D-Hungarian 视觉巩固、Bench-V2-VLM 缩放与端到端闭环" />
</div>

---

## 四大阵营正面对决：Nuxel 不可替代的位置

| 物理 AI 核心能力 | 3DGS / 点云 / Mesh | URDF / MJCF XML | 离散 3D / VLA 码本 | **Nuxel** |
|---|:---:|:---:|:---:|:---:|
| **场景存储体量** *（4 场景均值 / Bench-Interact）* | 40.9–784.0 KiB *（123–1,526×；SH0 布局）* | 1.9–3.2 KiB *（5.9–6.3×）* | ~0.5 KiB | **334–526 B（`1.0×`，`0` 外挂）** |
| **大模型 Token 开销** *（100 域外场景精确 Qwen3-VL BPE）* | 无法塞进 VLM 上下文 | 895 BPE *（2.88×，基元导出器）* | ~259 BPE | **311 BPE（`1.0×`）** |
| **空心 CSG + Barr `D` + 屈服 + 不确定性信念** | ❌ 仅几何表面 | ❌ 基元导出跳过 `47/47` 空腔体 | 部分 | **✅ 原生内置（`sign=-1`, `D`, `M`, `SP`, `JP`, `μ±σ`, `F_yield`）** |
| **真深度 24-YCB 重建与 80 mm 稳抓提升** | `Mesh_CoACD`：`6.52 mm` / `43.3%`（`147.8 KiB`, `42.0 s`） | ❌ 无法从深度重建 | ❌ 无 | **✅ `4.40 mm` / `62.2%` TwinSelect（$p=9.11\times 10^{-4}$, `1.1 KiB`, `25.5 s`）** |
| **零循环仿真可验证物理 AI（`N=160`）** | `CoACD`：`13.1%` SV（`85.9 KiB`, `204 s`）· `Voxel`：`5.0%` | ❌ 手工静态文件 | ❌ 无 | **✅ `89.4%` SV / `64.4%` SV-10mm（`267 B`, `259 ms`, $p\le 4.57\times 10^{-23}$）** |
| **空心杯接触 SDF + 法向查询** *（4,096 点，单线程 CPU）* | 17.2 ms *（3DGS 代理 30%）* · **0.97–3.88 s** *（Trimesh BVH）* | ❌ 无原生 SDF | ❌ 需先解码 | **1.49–3.10 ms（比 Trimesh BVH 快 `311×–1,250×`；C99 `<1e-16 m`）** |
| **MuJoCo 4.1.0 物理推演吞吐** *（纯 CPU，0 GPU）* | 7.76–9.48 ms *（Mesh / 17 块空心）* | 取决于绑定基元或网格 | — | **4.46 ms（`224/s` 单核）· `3,751 次/秒`（32 核）· `0.96 ms` 热更新** |
| **4B VLM 端到端 `双视角 RGB → 3D 物理世界`** | ❌ 多模块割裂流水线 | **54%–57%** 原生联合（`62.5%` 实心子集、`22.8–23.1 mm`、慢 `2.78×`） | ❌ 域外崩盘（`0%`） | **✅ `96%–97%` 原生联合（`94.6%–96.4%` 实心子集）· `2.43 mm` &amp; `100%` RGB-Shuffle** |
| **域外物理规律外推** *（未见重力/质量/摩擦/刚度）* | ❌ 无物理量 | ❌ 手工静态文件 | ❌ **`0.0%`** *（反缩放）* | **✅ `93.0%–95.0%`** *（触及 93/100 理论上限）* |

---

## 速度与压缩硬指标实测（`Bench-Speed` · 单线程 CPU + MuJoCo `4.1.0`）

<div align="center">
  <img src="docs/assets/fig22_nuxel_v10_speed_footprint.png" width="96%" alt="Nuxel v1.0 Bench-Speed 速度、压缩率与闭环延迟基准图" />
</div>

- **体量压缩 `134×–1,526×`**：4 类标准物理场景 `full_decimal` 均长仅 **`526 B`**（`489 BPE`；v1.0 anchored 为 `528 B` / `491 BPE`），100 个真实域外场景（`val_mm_ood_200.jsonl`）均值 **`310.7`** 精确 Qwen3-VL BPE，而本仓库 URDF 导出器需 **`894.7 BPE`（`2.88×`）** 且基元导出跳过 `47/47` 空心物体（标准 URDF 需依赖外部网格或复合连杆并缺少屈服力/不确定性原生标签）；Mesh GLB 为 `68.9–270.8 KiB`，4k 点云为 `336.0 KiB`，极简 SH0 3DGS 参数布局为 `784.0 KiB`（完整 SH3 约 `4.2×` 更大）且均无物性。*（注：简化版 `BlenderCodeRep` 为 `261 BPE` 是因其省略了不确定性、屈服力、阻尼与减法 CSG 空腔。）*
- **接触 SDF 查询比 Trimesh BVH 快 `311×–1,250×`**：在水密开口空心陶杯的 `4,096` 个分层 3D 查询点上（单线程 CPU），Nuxel 解析 CSG SDF 仅 **`3.10 ms`**（`0.00 ms` 建索引，`100.0%` 符号与空腔匹配）；8 步 KKT 欧氏细化 **`14.96 ms`**；4k 点云 `cKDTree` **`7.84 ms`**（+`1.16 ms` 建树）；1.2k 表面采样 3DGS 密度代理 **`17.24 ms`**（空腔精度仅 `29.7%`）；Trimesh 纯 Python/Rtree BVH（`on_surface + contains`，实际 **`1,152` / `4,352`** 三角面）需 **`965.9–3,876.4 ms`**（注：C++ 优化 BVH 引擎会快于 Trimesh）。
- **MuJoCo `4.1.0` 物理推演快 `1.69×–2.36×`（终态平衡位置差 `0.04–1.40 mm`）**：
  - **7-DoF 机械臂 `0.5 s` 推演（250 步 `mj_step`）**：Nuxel 原生解析体元仅 **`4.46 ms`（`112.1×` 实时，单线程 `224 次/秒`）**，对比 17 块空心分解网格 `7.76 ms`（慢 `1.74×`）、单凸包网格 `8.45 ms`（慢 `1.89×`）与高密 17 块网格 `9.48 ms`（慢 `2.13×`）（`fragile_cup` 与 `target_block` 终态位置差 `0.04–0.12 mm`；注：17 块分解保留开口空腔碰撞，Nuxel 与单凸包为封闭外包络）。
  - **6 物体杂乱桌面**：Nuxel **`7.01 ms`（`71.3×` 实时）** + `29.6 ms` 内联 XML 编译，对比网格基线 `11.88–16.52 ms`（慢 **`1.69×–2.36×`**）+ `37.6–62.1 ms` 内联 XML 编译（慢至 `2.10×`；二进制 STL 可降低文本解析开销；终态位置差 `1.39–1.40 mm`）。
- **单线程端到端冷编译闭环实测 `82.9 ms`（`12.1 Hz`）**：在 6 物体场景中用单段计时器完整实测 `Token 解析规范化 + 在线 MuJoCo 编译 + 4 候选力 MPC 推演与屈服惩罚 argmin 择优 + 带噪观测贝叶斯更新与 CBF 安全探测`，全程**单线程 CPU、零 GPU 占用**（与预编译后的 `224 次/秒` 步进吞吐区分报告）。

---

## 三行代码快速上手

```bash
git clone https://github.com/olicy666/Nuxel.git
cd Nuxel
pip install -e ".[sim,playground]"
```

```python
from pathlib import Path
import numpy as np
import nuxel
from nuxel.multipart_fit import fit_real_pointcloud_to_nuxel_multipart

# 1. 像改代码一样编辑物理规律，直接编译 MuJoCo / URDF / GLB
world = nuxel.demo_world("stack")                              # 或 nuxel.from_images("v1.png", "v2.png", adapter_path="...")
lunar = world.edit("fragile_cup", friction=0.08).edit(gravity=1.62)
print(lunar.to_tokens(codec="full_decimal_anchored"))          # 空间锚定规范化 Nuxel Token
lunar.export_mesh("lunar_stack.glb")                           # 导出标准 3D 网格 (.glb / .obj / .stl)
Path("lunar_stack.urdf").write_text(lunar.to_urdf())           # 导出 ROS / Isaac / PyBullet URDF
res = lunar.simulate(duration_s=0.8, video_path="rollout.mp4") # 直接在 MuJoCo 4.1.0 中运行物理仿真

# 2. 真实带噪深度点云 -> 自适应多部件 Real2Nuxel（简单物体零误拆，复杂工具自动 2-5 部件）
pts = np.random.uniform(-0.04, 0.04, size=(2048, 3))           # 替换为真实 RGB-D 深度点云 (N, 3)，单位米
fit = fit_real_pointcloud_to_nuxel_multipart(pts)
```

```bash
nuxel demo --scene drawer --sim --export-glb drawer.glb --export-urdf drawer.urdf
nuxel convert drawer.urdf --to mjcf -o drawer.xml
nuxel playground --port 7860   # 启动 Gradio 交互工作台
```

---

## 核心具身与 Scaling Law 实证结果

### 1. 7-DoF Panda 风格机械臂具身闭环基准（`480 次真实 MuJoCo 4.1.0 仿真`）
在 **4 类物理关键任务 × 30 个随机种子 × 4 种方法** 下闭环实测。除真值组（`88.3%`）外，注入合成高斯感知噪声（主目标均值 `3.90 mm`，全场景 180 动体 `3.79 mm`）的鲁棒性组达 **`92.5%`**（与真值组差异不显著，双侧精确 McNemar $p=0.0625$）：

| 具身操作任务（`每任务 30 随机种子`） | 纯几何启发式基线 | 无脑内预演（物性+关节） | Nuxel v1.0（真值） | **Nuxel v1.0（+3.9mm 合成噪声）** |
|---|---:|---:|---:|---:|
| **防塌方堆叠抓取** *（脑内 MuJoCo 预演）* | 30.0% | 30.0% | 93.3% | **96.7%** |
| **跨物理条件搬运** *（月球 / 火星 / 冰面 / 超重）* | 10.0% | 73.3% | 73.3% | **80.0%** |
| **空心脆杯 vs 实心重块抓握** *（屈服力上限控制）* | 16.7% | 93.3% | 93.3% | **96.7%** |
| **关节抽屉操控** *（JointEdge + 柔顺拉动）* | 0.0% | 93.3% | 93.3% | **96.7%** |
| **综合表现（每方法 120 次真实闭环）** | **14.2%** *（压溃 45.0%）* | **72.5%** *（压溃 27.5%）* | **88.3%** *（压溃 11.7%）* | **92.5%** *（压溃 7.5%）* |

### 2. 单卡 30-Checkpoint Scaling Law 实证（4 大缩放轴 · 2.078 亿 Token）
- **双视角视觉 Scaling 击穿厘米瓶颈**：`Qwen3-VL-4B` 数据从 `1.2k → 9.6k`，`MM-Hard-100` 3D 定位误差从 **`36.36 mm` 降至 `2.58 mm`**（中位 `1.50 mm`，$\alpha=1.31, R^2=0.980$），视觉联合成功率 **`10% → 100%`**，严苛毫米级物理重构 **`0% → 63%`**。
- **物理规范化是规模化生死开关**：杂乱桌面 `K=6` 多物体下，规范化 **`97.0%`** vs 无规范化 **`2.0%`**（`+95.0 pp`）；样本效率下界 **`>5.20×–9.0×`**。
- **连续十进制碾压离散黑盒码本**：域外带噪物理反演上 `FullDecimal` 达 **`93.0%`**（触及 `93/100` 观测商 Bayes Oracle 上限），且比 `CompactJSON` 训练快 **`1.43×–1.56×`**；10-bit 离散码本全线 **`0.0%`** 且出现域外反缩放。
- **v1.0.2 单卡 GPU 实证（附独立对抗审计诚实边界）**：
  - **`RGB → Qwen3-VL-4B → Nuxel vs URDF XML` 首轮对决（`N=2,400`，`100%` 语法合法、`0` 截断）***：URDF 原生子集 **Nuxel `95.0% / 96.0%` vs URDF `65.0% / 68.0%`**（`+30/+28 pp`, McNemar $p < 1.95\times 10^{-6}$），固定长度 `bs=1` 解码快 **`3.65×`**（`16.24 s vs 59.33 s`）。*（已由上方共享中立前缀的 Stage 2 (`2A`) 干净重跑全面替代：**`96.0%/97.0%` vs `57.0%/54.0%`**，`Solid-Only 56` `94.6%/96.4%` vs `62.5%`。）*
  - **文本输入 `K=8` 零样本外推（`v10_4B_mo_anchored_N4000`，仅训 `K≤6` 共 4,000 场景）**：内联空间锚点 `J` 将逐样本对齐的 `K=8` 整场成功率从 **`15.0%` 拉升至 `89.0%`**（**`+74.0 pp`**, McNemar `75–1`, $p=2.04\times 10^{-21}$；全套 500 场景 **`82.2% → 97.0%`**, $p=7.61\times 10^{-19}$；纯 SI `K=8` 达 **`96.0%`**），`body_pair_mismatch` 从 **`80/100` 清零至 `0/100`**。*范围披露：该测试集全部 `83/100` 条 `K=8` 关节共享固定桌面父节点 `b0 (0,0,-0.05)` 平动 `+X`，多层/旋转关节外推待后续验证。*
  - **首轮 17.8 分钟抗先验巩固（`v10_4B_mm_grounded_v1`）†**：`RGB-Shuffle-100` 追踪 **`89.0% → 100.0%`**（$p=9.8\times 10^{-4}$）、PosMAE **`2.58/2.64 → 2.44/2.41 mm`**。*（首轮 `17/240` 干扰样本颜色索引错配已用 3D Hungarian 匹配与断言彻底修复，并在上方 Stage 1 (`2B`) 完成干净重跑：**`100.0%` `S_joint_full_vis`**、**`2.43/2.44 mm` PosMAE**、**`100.0%` `RGB-Shuffle`**、**`48/48` `Binding-Swap`**。）*

<div align="center">
  <img src="docs/assets/fig23_nuxel_v10_gpu_showdown.png" width="96%" alt="Nuxel v1.0.2 单卡 GPU 正面对决、K=8 空间锚点外推与抗先验视觉巩固图" />
</div>

---

## 诚实能力边界与路线图

1. **合成视觉与纯仿真触觉边界**：当前视觉权重训于标定 Blender 5.0.1 Cycles 渲染图并验证于 MuJoCo 4.1.0；v2.0 的 T1 刚度轻捏基于 MuJoCo 柔顺壁面弹簧模型与全程 `mj_contactForce` 压溃监测，而非有限元壳体断裂仿真；真实相机域随机化与真机机械臂触觉闭环属于下一阶段目标。
2. **`448×448` 纯视觉薄壁底线与留出区间泛化边界**：约 `2.23 mm/px` 下被动双视角 `Vis-CF-60` 薄壁 vs 厚壁严格精度为 `0/20 (0%)`（方向 `>0.5 mm` 为 `8/20 [40%]`）；`Bench-V2-VLM` Mode 1 中 `Barr Bend MAE`（`0.878 → 1.118 m⁻¹`）与 `SP Radius MAE`（`8.00 → 19.24 mm`）随规模增大在留出区间上退化，且 `N=2,400` 关节分类将全部 30 场景预测为 Revolute（`0/8` 滑轨召回）；Mode 2 中 `A4` 在 `18.03 mm` C0 执行场景定位误差下逐探测安全率降至 `56/75 (74.7%)`（逐场景全安全 `9/30 [30.0%]`，严格闭环 `26.7%` vs 事后最佳固定先验 `43.3%` vs 纯下游操作 `60.0%`）。
3. **模拟器辅助执行与单种子评测范围**：`Bench-V2-VLM` Mode 2 中 VLM C0 初始化与探测通道选择完全无 GT 位姿输入，但执行层依赖最近 GT 目标关联（`<=80 mm` 可达门限）、A1 夹持轴 GT 几何以及 A2 下游控制器仿真位姿/速度反馈；Stage 3 三个规模为单种子训练（分层 bootstrap 置信区间仅反映测试场景抽样不确定性）；Stage 1 严格动力学（Linux x86\_64 `71%/63%` vs macOS ARM64 `67%/61%`）在临界滑碰场景存在跨平台浮点敏感性。
4. **固定配方下的 `4B` 甜点与非刚体边界**：统一 `lr=2e-4` 单遍 LoRA 配方下，`8B` 在高难精密除法上占优（`80% vs 69%`），但在预注册 `H4`（`8B 49% vs 2B 38%`，Holm $p=0.0895$）未达显著。Nuxel 已覆盖刚体、Barr 锥度/弯曲变形（`D`）、真开口多壁面空心碰撞（吞吐代价 `-3.39%`）、自适应多部件复杂非凸工具（`2–5` 基元）、局部油斑（`SP`）、恢复系数（`M`）与铰链/滑轨转轴（`JP`）；高频褶皱布料、树叶毛发与精细浮雕仍在核心 IR 之外。
5. **真实深度多部件、PhysAI-Bench 与 Real2GeoWM 的诚实统计边界**：
   - 多部件 `Real2Nuxel` Suite M-B（`N=90`）中，开环 `Nuxel_MultiPart_SurfaceThin`（`50.0%`）相对 `Mesh_CoACD_SurfaceThin`（`43.3%`）差异**未达统计显著**（`10–4`, $p=0.1796$），统计显著优势来源于闭环自孪生筛选 **`TwinSelect`**（`62.2%` vs `43.3%`, $p=9.11\times 10^{-4}$）；同时 `TwinSelect` 相对无闭环校验的单候选 `GT_Oracle_Reference`（`53.3%`）亦未达显著（$p=0.1153$），大宽柄/薄口容器（`019_pitcher_base`: `2/15`、`025_mug`: `6/15`）在 `80 mm` 夹爪行程下仍具挑战。
   - `Nuxel-PhysAI-Bench` Suite B（`N=160`）中，若刻意忽略内部物理仿真验证，仅看盲执行总成功率，`Nuxel_Full_JointID_MPC`（`89.4%`）与等预算 `Mesh_CoACD_JointID`（`91.9%`, $p=0.388$）或 `Voxel_Closed_JointID`（`86.2%`, $p=0.302$）无显著差异；Nuxel 的核心优势体现在 **`Sim-Verified` 端到端可用性（`89.4%` vs `13.1%` / `5.0%`）**、高精度 `≤10 mm` 盲执行（对比 CoACD `64.4%` vs `52.5%`, $p=0.0271$）及 `329×–790×` 体积/耗时优势。
   - 零样本 YCB `Real2GeoWM`（`N=156`）中，`GeoWM_JointGradID_Real2Nuxel` 将轴向误差削减 `-48.1%` 并显著修复 `LegacyGradID`（`+12.82 pp`），但总成功率与 `GeoWM_PriorOnly_Real2Nuxel` 持平（均 `105/156 = 67.31%`，`10–10`）；`GeoWM` 域外 `oil_patch_slide` 上 `OnlineGradID`（`38.0%`）落后于 `KnownPhi`（`66.1%`）与 `MLP_WM_KnownPhi`（`72.9%`）。
   - `v2.6` 杂乱场景与 3DGS 基准诚实边界：12 场景杂乱桌面基准使用带噪 4 视角深度与真值实例掩码引导（`gt_instance_masks_provided`），`nuxel/scene_fit.py` 中的无监督聚类仅适用于空间分离物体（物理紧贴场景仍需实例分割）；3DGS `.ply` 物理基准采用 48 视角标定合成 Blender 5.0.1 Cycles 渲染与带噪训练视角 Z-buffer RGB-D 初始化，`.ply` 物理提取零 GT 网格顶点但使用已知桌面 `table_z=0.0`、桌面范围与最近训练相机可见射线，动态仿真对 Nuxel 与 CoACD 均等赋予已知 YCB 物体质量（统一摩擦 `0.65`），真实手机/COLMAP 拍摄 3DGS 与端到端实例分割属后续方向；24-YCB C99 加速基准总均值略优（`4.404 → 4.400 mm`），但有 5/11 个多部件单物体误差有轻微权衡浮动。
   - *数据集归属声明*：真实物体扫描评测使用 **YCB Object and Model Set**（Calli et al., `CC-BY 4.0`）与 **ScanObjectNN**（Uy et al., ICCV 2019）。
