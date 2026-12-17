<div align="center">

# Nuxel

**外观交给 3DGS，仿真交给 MuJoCo；<br/>Nuxel 是夹在两者之间的 300-Token 物理大脑。**

[![License: MIT](https://img.shields.io/badge/License-MIT-0284c7.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-38bdf8.svg)](pyproject.toml)
[![MuJoCo 4.1](https://img.shields.io/badge/Physics-MuJoCo%204.1-0d9488.svg)](nuxel/bridges/mujoco_bridge.py)
[![Bench-Speed](https://img.shields.io/badge/%E9%80%9F%E5%BA%A6%E4%B8%8E%E5%8E%8B%E7%BC%A9-224%20%E6%AC%A1%E9%A2%84%E6%BC%94%2F%E7%A7%92%20%7C%201526x%20%E6%9B%B4%E5%B0%8F-14b8a6.svg)](experiments/run_v10_speed_benchmark.py)
[![Project Page](https://img.shields.io/badge/%E9%A1%B9%E7%9B%AE%E4%B8%BB%E9%A1%B5-docs%2Findex.html-f472b6.svg)](docs/index.html)
[![English README](https://img.shields.io/badge/Docs-English-fbbf24.svg)](README.md)

</div>

---

**为什么物理 AI 需要一套全新的 3D 中间表征？**

- **3DGS / 点云 / Mesh**：视觉极其逼真，但只是**没有物理大脑的一层皮**（缺质量、摩擦、压溃极限、关节），且体量高达数百 KB 到数 MB（比 Nuxel 大 **`134×–1,526×`**），视觉大模型根本吐不出来。
- **URDF / MJCF / USD**：仿真器喜欢，但**冗长（`2.88×` 更多 Token）、非规范（同一场景有无数种写法）**，且标准 URDF 原生丢失空心 CSG 内腔（`47/47` 全部丢失）、抗压屈服上限与不确定性信念，VLM 极难端到端生成。
- **主流离散 3D / VLA 分桶 Tokenizer**：看似对大模型友好，但我们的大规模 Scaling Law 实证其存在**域外反缩放（OOD 物理泛化 `0.0%`，数据越多反而越差）**。

**Nuxel**（源于拉丁语 *nux*“固态内核” + *element*）专打这个空白：**一套约 311 Token（100 场景域外均值）、唯一规范化、连续十进制的物理世界中间语言**——让 **4B 视觉大模型** 从 2 张图一次前向推理直接输出毫米级（**`2.58 mm` 均值 / `1.50 mm` 中位**）可交互世界，解析接触 SDF 比 Trimesh 纯 Python/Rtree BVH **快 `311×–1,250×`**，在 **单线程 CPU MuJoCo `4.1.0`** 上以 **`112×` 实时速度（`224` 次 `0.5 s` 推演/秒）** 仿真，并支持与 **URDF / GLB / Blender** 双向互转。

<div align="center">
  <img src="docs/assets/hero3_xray_physical_brain.gif" width="96%" alt="写实 Cycles PBR 外观 + X 光 Nuxel 物理内核与 7-DoF 防塌方闭环演示" />
  <br/>
  <em><strong>外观 = 写实 Cycles PBR 皮肤 · 物理大脑 = 441 Token Nuxel 内核（仅 476 字节）。</strong><br/>精选代表性仿真示例（MuJoCo 4.1.0，seed 13）：X 光扫描揭示表面之下的空心 CSG 内腔、质量、摩擦与压溃极限；纯几何基线直接抽走底座导致赤陶空心杯倾倒 90.0&deg; 并承受 364.5 N 撞击压溃（左），Nuxel 通过 52 ms 独立脑内预演自动先轻柔拆叠再搬运（0.0&deg; 倾倒、峰值夹力 5.8 N &lt; 10.7 N 屈服上限、零压溃，右）。</em>
</div>

---

## 四大阵营正面对决：Nuxel 不可替代的位置

| 物理 AI 核心能力 | 3DGS / 点云 / Mesh | URDF / MJCF XML | 离散 3D / VLA 码本 | **Nuxel v1.0** |
|---|:---:|:---:|:---:|:---:|
| **场景存储体量** *（4 场景 `full_decimal` 均值）* | 68.9–784.0 KiB *（134–1,526×；SH0 参数布局）* | 2.0–3.2 KiB *（3.8–6.3×）* | ~0.5 KiB | **526 B（`1.0×`；v1.0 anchored 528 B）** |
| **大模型 Token 开销** *（100 域外场景精确 Qwen3-VL BPE）* | 无法塞进 VLM 上下文 | 895 BPE *（2.88×，基元导出器）* | ~259 BPE *（v0.6.1）* | **311 BPE（`1.0×`）** |
| **空心 CSG 内腔 + 屈服上限 + 不确定性信念** | ❌ 仅几何表面 | ❌ 基元导出跳过 `47/47` 空腔体 | 部分 | **✅ 原生内置（`sign=-1`, `μ±σ`, `F_yield`）** |
| **空心杯接触 SDF + 法向查询** *（4,096 点，单线程 CPU）* | 17.2 ms *（3DGS 代理空腔 30%）* · **0.97–3.88 s** *（Trimesh BVH）* | ❌ 无原生 SDF | ❌ 需先解码 | **3.10 ms（比 Trimesh BVH 快 `311×–1,250×`；8 步 KKT 15.0 ms）** |
| **MuJoCo 4.1.0 7-DoF `0.5 s` 推演** *（250 步，单线程 CPU）* | 7.76–9.48 ms *（Mesh / 17 块空心分解）* | 取决于绑定基元或网格 | — | **4.46 ms（`112.1×` 实时 · `224 次/秒`，快 `1.74×–2.13×`）** |
| **4B VLM 端到端 `双视角 RGB → 3D 物理世界`** | ❌ 多模块割裂流水线 | ❌ 非规范 XML 极难学 | ❌ 域外崩盘（`0%`） | **✅ `2.58 mm` MAE（中位 `1.50 mm`，一次前向）** |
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
pip install -e ".[sim,playground]"
```

```python
from pathlib import Path
import nuxel

world = nuxel.demo_world("stack")                              # 或 world, raw = nuxel.from_images("v1.png", "v2.png", adapter_path="...")
lunar = world.edit("fragile_cup", friction=0.08).edit(gravity=1.62)
print(lunar.to_tokens(codec="full_decimal_anchored"))          # v1.0 空间锚定规范化 Nuxel Token
lunar.export_mesh("lunar_stack.glb")                           # 导出标准 3D 网格 (.glb / .obj / .stl)
Path("lunar_stack.urdf").write_text(lunar.to_urdf())           # 导出 ROS / Isaac / PyBullet URDF
res = lunar.simulate(duration_s=0.8, video_path="rollout.mp4") # 直接在 MuJoCo 4.1.0 中运行物理仿真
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
- **v1.0 内联空间锚定关节 & URDF 正面对决脚本已就绪**：协议层 `full_decimal_anchored` 已完成严格单测；服务端 GPU 重训（[`experiments/run_v10_milestone1.py`](experiments/run_v10_milestone1.py)）与 `RGB → Nuxel vs URDF` 单卡同条件对决/推理延迟实测（[`experiments/run_v10_urdf_head2head.py`](experiments/run_v10_urdf_head2head.py)）均已就绪，待空闲单卡一键启动。

---

## 诚实能力边界与 v2 路线图

1. **合成视觉与纯仿真范围**：当前视觉模型训于标定 Blender 5.0.1 Cycles 渲染图并验证于 MuJoCo 4.1.0；真实相机域随机化与真机机械臂闭环属于 v2 目标。
2. **`448×448` 薄壁像素底线**：约 `2.23 mm/px` 下精细薄壁（`8 vs 13 mm`）严格 `<3 mm` 恢复率为 `0.0%`，后续需局部高分辨率裁剪或主动触觉探测。
3. **固定配方下的 `4B` 甜点 vs `8B`**：统一 `lr=2e-4` 单遍 LoRA 配方下，`8B` 在高难精密除法显著领先（`80% vs 69%`），但在预注册 `H4`（`8B 49% vs 2B 38%`，Holm $p=0.0895$）未达显著。
4. **刚体 + 空心 + 关节核心边界**：v1.0 聚焦刚体、CSG 内腔与轴对齐关节；褶皱布料、树叶毛发与精细浮雕计划在 v2 分层表征中兼容。
