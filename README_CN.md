<div align="center">

# Nuxel

**面向物理 AI 与具身智能的规范化、大模型原生 3D 世界表征**

[![License: MIT](https://img.shields.io/badge/License-MIT-0284c7.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-38bdf8.svg)](pyproject.toml)
[![MuJoCo 4.1](https://img.shields.io/badge/Physics-MuJoCo%204.1-0d9488.svg)](nuxel/bridges/mujoco_bridge.py)
[![Bridges](https://img.shields.io/badge/生态互转-MJCF%20%7C%20URDF%20%7C%20GLB%20%7C%20Blender-34d399.svg)](nuxel/bridges/)
[![Project Page](https://img.shields.io/badge/项目主页-docs%2Findex.html-f472b6.svg)](docs/index.html)
[![English README](https://img.shields.io/badge/Docs-English-fbbf24.svg)](README.md)

</div>

---

**Nuxel**（源于拉丁语 *nux*“固态内核” + *element*）是一种专为**物理 AI（Physical AI）与具身智能**设计的紧凑、规范化、大模型原生 3D 世界表征。

点云、网格、NeRF 和 3DGS 为“渲染像素”而生——它们没有解析内外体积、缺少质量/摩擦/屈服强度等物理属性、也无法直接被多模态大模型生成或编译进物理引擎。**Nuxel** 将解析超二次曲面实体、CSG 空心内腔、带不确定性的物性信念与关节约束压缩为 **~314 个规范化十进制 Token**，既可由视觉大模型直接从图像吐出，也能一行代码直接编译进 **MuJoCo、URDF、GLB 与 Blender** 仿真执行。

<div align="center">
  <img src="docs/assets/hero1_vision_to_physics.gif" width="96%" alt="双视角图像到 Nuxel 再到实时 MuJoCo 物理仿真" />
  <br/>
  <em>真实 Qwen3-VL-4B（N=9.6k）双视角推理预测 &rarr; 规范化 Nuxel Token 流 &rarr; 实时 MuJoCo 4.1.0 物理仿真。</em>
  <br/><br/>
  <img src="docs/assets/embodied_anti_collapse_stack_compare.gif" width="96%" alt="7-DoF Panda 风格机械臂防塌方脑内物理预演对比" />
  <br/>
  <em>自建 7-DoF Panda 风格机械臂（MuJoCo 4.1.0）：纯几何启发式基线直接把堆叠脆杯拉塌（左），Nuxel 脑内预演自动先安全拆叠再搬运（右）。</em>
</div>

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

### CLI 与交互式 Web Playground
```bash
nuxel demo --scene drawer --sim --export-glb drawer.glb --export-urdf drawer.urdf
nuxel convert drawer.urdf --to mjcf -o drawer.xml
nuxel playground --port 7860   # 启动 Gradio 交互工作台（实时拖滑块改重力/摩擦/质量 + 7-DoF 机械臂实跑）
```

---

## 核心实证结果

### 1. 7-DoF Panda 风格机械臂具身闭环基准（`480 次真实 MuJoCo 4.1.0 仿真`）
在 **4 类物理关键任务 × 30 个随机种子 × 4 种方法** 下进行闭环实测（自建 Panda 风格 7-DoF 运动学模型、真实手掌/指垫碰撞体、`136 mm` 夹爪行程、库仑摩擦锥、屈服力上限夹持控制与 `mj_contactForce > yield_force` 压溃检测）。除真值组（`88.3%`）外，还测试了**注入合成高斯感知噪声（目标物体 3D 位置均值误差 `3.90 mm`，全部 180 个动态物体均值 `3.79 mm`）**的鲁棒性组（`92.5%`，与真值组差异未达统计显著，双侧精确 McNemar $p=0.0625$）。注：脑内预演仅作用于任务 1（堆叠防塌方），任务 2–4 的 `无脑内预演` 组同样使用 Nuxel 物性与 `JointEdge`，用于隔离显式物性/关节相对纯几何固定力启发式基线的增益：

| 具身操作任务（`每任务 30 随机种子`） | 纯几何启发式基线 | 无脑内预演（物性+关节） | Nuxel v1.0（真值） | **Nuxel v1.0（+3.9mm 合成噪声）** |
|---|---:|---:|---:|---:|
| **防塌方堆叠抓取** *（脑内 MuJoCo 预演）* | 30.0% | 30.0% | 93.3% | **96.7%** |
| **跨物理条件搬运** *（月球 / 火星 / 冰面 / 超重）* | 10.0% | 73.3% | 73.3% | **80.0%** |
| **空心脆杯 vs 实心重块抓握** *（屈服力上限控制）* | 16.7% | 93.3% | 93.3% | **96.7%** |
| **关节抽屉操控** *（JointEdge + 柔顺拉动）* | 0.0% | 93.3% | 93.3% | **96.7%** |
| **综合表现（每方法 120 次真实闭环）** | **14.2%** *（压溃 45.0%）* | **72.5%** *（压溃 27.5%）* | **88.3%** *（压溃 11.7%）* | **92.5%** *（压溃 7.5%）* |

### 2. 单卡 30-Checkpoint Scaling Law 实证（4 大缩放轴 · 2.078 亿 Token）
- **双视角视觉 Scaling 击穿厘米瓶颈**：`Qwen3-VL-4B` 数据从 `1.2k → 9.6k`，`MM-Hard-100` 3D 定位均值误差遵循干净幂律从 **`36.36 mm` 降至 `2.58 mm`**（$\alpha=1.31, R^2=0.980$），视觉联合成功率 **`10% → 100%`**，严苛毫米级物理重构从 **`0% → 63%`**（模型架构不变，未增加后处理步骤）。
- **物理规范化是规模化生死开关**：杂乱桌面 `K=6` 多物体下，规范化达 **`97.0%`**，无规范化崩至 **`2.0%`**（`+95.0 pp`）；文本域右删失样本效率下界为 **`>5.20×`**（90% 阈值）与 **`>9.0×`**（80% 阈值）。
- **连续十进制碾压离散黑盒码本**：域外带噪物理反演上 `FullDecimal` 达 **`93.0%`**（触及 `93/100` 带噪观测商 Bayes Oracle 上限；原始 GT 为 `99/100`，FullDecimal GT 为 `97/100`），而 10-bit 离散码本全线 **`0.0%`** 且出现域外反缩放（`val_ood_nll 0.285 → 0.473`）。
- **v1.0 内联空间锚定关节（`full_decimal_anchored`）**：协议层将 v0.7 导致 `K=8` 跌至 `15%` 的全局序数编号 `EJ 0 ba bb` 升级为子物体块内联空间锚定 `J 0 px py pz ...`，已完成 `K=1..10` 严格编解码与防歧义单元测试；服务端重训脚本已就绪待空闲单卡执行（当前尚未宣称重训后的 `K=8` 实测分）。

---

## 诚实能力边界与 v2 路线图

我们坚持将真实局限与核心成果同等透明地披露：
1. **合成视觉与纯仿真范围**：当前视觉模型训于标定 Blender 5.0.1 Cycles 渲染图并验证于 MuJoCo 4.1.0；真实相机域随机化与真机机械臂闭环属于 v2 目标。
2. **`448×448` 薄壁像素底线**：在约 `2.23 mm/px` 分辨率下，即便视觉数据扩至 8 倍，精细薄壁（`8 vs 13 mm`）严格 `<3 mm` 恢复率仍为 `0.0%`，受限于光学 Nyquist 分辨率极限，后续需引入局部高分辨率裁剪或主动触觉探测。
3. **固定配方下的 `4B` 甜点 vs `8B`**：统一 `lr=2e-4` 单遍 LoRA 配方下，`8B` 在高难精密除法（`UnseenIrregDx Exact`：`80% vs 69%`）显著领先，但在预注册 `H4`（**`8B 49% vs 2B 38%`**，Holm $p=0.0895$）未达显著，且在 `Noisy15 Exact`（`49% vs 57%`）和多模态定位（`9.43 vs 4.34 mm`）落后于 `4B`，独立学习率缩放留待后续探索。
4. **刚体 + 空心 + 关节核心边界**：v1.0 聚焦刚体、CSG 内腔（MuJoCo 采用网格数值积分修正惯量/质心、Blender 采用精确布尔网格，MuJoCo 碰撞体仍为封闭外包络）与轴对齐关节机制；褶皱布料、树叶毛发与精细浮雕计划在 v2 分层表征中兼容。
