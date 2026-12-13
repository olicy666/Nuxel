# Physel-3D v0.2 架构设计规范：可规则化、可词元化与可 Scaling 的物理 3D 表达

**版本**：RFC v0.2（在 v0.1 [physel_3d_representation_design.md](file:///Users/nahida/.gemini/antigravity/brain/5fbbe186-8af9-4583-b81b-b679d6abb180/physel_3d_representation_design.md) 之上演进）  
**核心目标**：消除 v0.1 在大规模训练与端到端生成中的 4 项规则化瓶颈（对称性非唯一、浮点文本熵高、扁平无腔体结构、手动指定图元数），使 **Physel-3D 成为通用大模型能够不经过 Blender 等中间建模软件、直接自回归吐出的原生离散物理世界词表（Physical World Token Grammar）**，并天然支持 **MuJoCo 可验证奖励（RLVR）驱动的 Scaling Law**。

---

## 1. 为什么 v0.2 要做“规则化 Scaling”？

v0.1 已经验证了冻结大模型通过文本 `PhysIR`（YAML）+ 编译器闭环在物理推理、安全探测和跨重力迁移上显著超越传统 3D 表达。但如果希望未来大模型**原生生成完整物理世界**（从文本或图像直接吐出几何、质量、刚度、摩擦、屈服力、关节与重力场，绕开 Blender 代码转述），必须解决 4 个结构性障碍：

```mermaid
flowchart TD
    A["v0.1 原型瓶颈"] --> B1["1. 对称性与排序不唯一 (q/-q, 轴置换, 排列无序)"]
    A --> B2["2. 连续浮点 YAML 文本 (BPE 切碎, 跨 6 个数量级)"]
    A --> B3["3. 扁平并集无布尔内腔 (空心杯/碗与多层级细节受限)"]
    A --> B4["4. 手动 n_physels 与串行拟合 (难以批量造数据)"]

    B1 --> C1["canonical.py: 唯一规范化 (拓扑序 + Morton序 + 半球四元数 + 群商规范)"]
    B2 --> C2["tokenizer.py: 固定槽位离散词表 (20 tokens/Physel, 对数物性分桶)"]
    B3 --> C3["primitives.py: 层级 LOD 树 + 正负 CSG 减法内腔 (sign ∈ {+1,-1})"]
    B4 --> C4["fitting.py + factory.py: 自适应分裂拟合 + MuJoCo RLVR 数据工厂"]

    C1 & C2 & C3 & C4 --> D["大模型直接自回归输出 Physel-3D Token -> 零 Blender -> MuJoCo 自动验证"]
```

---

## 2. 模块一：确定性唯一规范化（`physel3d/canonical.py`）

**核心不变式（Canonical Uniqueness Invariant）**：对任意等价扰动 $T$（打乱物体顺序、打乱 Physel 顺序、四元数取反 $q \to -q$、立方体/椭球 24 阶八面体手性轴置换 $O$、轴对称圆柱绕 $Z$ 轴任意自旋、一般超二次曲面 $D_2$ $180^\circ$ 对称翻转），规范化算子 $\mathcal{C}$ 必须同时满足：
1. **几何严格不变**：$\max_{x} |d_{\mathcal{C}(W)}(x) - d_W(x)| < 10^{-8}\text{ m}$；
2. **表达比特级唯一**：$\mathcal{C}(T(W)) \equiv \mathcal{C}(W)$（序列化文本与 Token 序列完全一致）。

### 2.1 单 Physel 局部姿态与对称群商规范化
1. **四元数半球规范化**：取首个绝对值 $> 10^{-7}$ 的分量强制为正（即默认 $q_w > 0$；若 $q_w \approx 0$ 则按 $q_x, q_y, q_z$ 字典序取正），保证单位四元数唯一代表且满足 $q_w = \sqrt{1 - q_x^2 - q_y^2 - q_z^2}$。
2. **三类对称群消歧**：
   - **近似立方/椭球体**（$|\varepsilon_1 - \varepsilon_2| < 0.04$ 且二者同时 $< 0.45$ 或同时 $> 0.85$）：在 24 个右手正交轴置换矩阵 $P \in O$（$\det(P) = +1$）中，筛出满足新半轴非递增（$a'_x \ge a'_y \ge a'_z$，容差 $10^{-4}$）的候选集合，在其中选择规范四元数 $q(R P)$ 字典序最大者。
   - **轴对称回转体**（$\varepsilon_2 > 0.85$ 且 $|a_x - a_y| / \max(a_x, a_y) < 0.04$，如圆柱/胶囊/圆台）：消除绕局部 $Z$ 轴的自由自旋自由度——先固定局部 $Z$ 轴在世界坐标正半球（若 $z$-轴非垂直，令 $Z$ 轴首个显著分量为正），再将世界 $+X$ 轴（若共线则取 $+Y$）投影到局部 $XY$ 平面作为唯一局部 $+X$ 轴，$Y = Z \times X$，同时令 $a'_x = a'_y = \frac{1}{2}(a_x + a_y)$。
   - **一般各向异性超二次曲面**：遍历 4 阶二面体群 $D_2 = \{I, R_x(\pi), R_y(\pi), R_z(\pi)\}$ 及保持 $\varepsilon_2$ 不变的 $R_z(\pm \pi/2)$ 交换（使 $a'_x \ge a'_y$），选择规范四元数字典序最大者。

### 2.2 物体内与跨物体确定性排序
1. **物体内 Physel 排序**：按 `(level asc, -sign asc [+1 实体在前, -1 空腔在后], -volume_rounded, quantized_pos_lex)` 排序，并规范重命名为 `p0, p1, ...`（同时同步更新 `parent_pid` 与 `interactions` 边端点引用！）。
2. **跨物体支撑拓扑 + 3D Morton 排序**：
   - 构建有向依赖图：
     - 固定基座（`regime == "fixed"`）优先级最高；
     - 容器体 `container_id` 排在被盛装流体之前；
     - 关节父体排在关节子体之前；
     - 竖直支撑关系（若体 $B$ 质心位于体 $A$ 水平投影内且底部高度 $\ge A$ 顶部高度 $-\delta$，则 $A \prec B$）。
   - 执行 Kahn 拓扑排序；同层无依赖物体按 `(regime_rank, morton3d(com_quantized), -total_volume)` 确定性打破平局。
3. **交互边规范化**：对称边（`contact`/`bond`）按排序后端点字典序归一化 `(a, b)`，所有边按 `(edge_type, body_rank_a, body_rank_b, pid_a, pid_b)` 排序。

---

## 3. 模块二：层级 LOD 树与布尔 CSG 内腔（`primitives.py` + `bridges/`）

向后兼容扩展 `Physel` 数据结构（新增字段均有默认值，100% 不破坏 v0.1 全部 26 项单测）：
- `sign: int = +1`：`+1` 表示正实体基元，`-1` 表示**减法 CSG 空腔基元**（如空心杯内腔、碗内壁、抽屉储物槽）。
- `level: int = 0`：多分辨率层级（`0` 为粗包络物理主干，`1+` 为细粒度部件/把手/内腔）。
- `parent_pid: str | None = None`：指向所属粗层级父基元，构成 Coarse-to-Fine 树。

### 3.1 精确可微 CSG SDF 与梯度
设正实体集合为 $\mathcal{P}^+ = \{i : \text{sign}_i = +1\}$，负空腔集合为 $\mathcal{P}^- = \{j : \text{sign}_j = -1\}$（可按 `max_level` 截断做多分辨率查询）：
$$d_+(x) = -\frac{1}{k}\log \sum_{i \in \mathcal{P}^+} \exp(-k \, d_i(x)), \qquad d_-(x) = -\frac{1}{k}\log \sum_{j \in \mathcal{P}^-} \exp(-k \, d_j(x))$$
组合体带内腔的精确可微 SDF 为平滑交/差：
$$d_{\text{body}}(x) = \text{smax}_k\big(d_+(x),\; -d_-(x)\big) = \frac{1}{k}\log\Big(\exp(k \, d_+(x)) + \exp(-k \, d_-(x))\Big)$$
解析梯度通过对应 Softmax 权重精确合成，无需数值差分即可直接用于 PyTorch 反向传播和碰撞法向计算。

### 3.2 下游真仿真与真渲染桥接升级
- **Blender 5.0.1 (`blender_bridge.py`)**：对 `sign == -1` 的空腔基元，自动对其所属 `body` 的正实体网格施加真实的 Blender **`BOOLEAN (DIFFERENCE)` 修改器**并应用网格，直接渲染出带真实内部空腔的空心水杯与空心碗。
- **MuJoCo 4.1.0 (`mujoco_bridge.py`)**：正实体编译为标准碰撞几何；若某物体含轴对称圆柱空腔（`sign == -1`），可选择保留外包络碰撞或按需自动展开为多片组合壁面（底板 + 环壁薄片），同时在惯量计算中剔除空腔体积，杜绝负质量或空腔穿透错误。

---

## 4. 模块三：固定槽位物理世界离散词表（`physel3d/tokenizer.py`）

核心设计原则：**固定宽度槽位（Fixed-Arity Slots）+ 对数物理标度（Log-Scale Physics Buckets）+ 无量纲归一化（Dimensionless Coordinates）**，彻底消除浮点文本熵。

### 4.1 词表与结构语法
词表总规模极小且可按量化精度 $B \in \{64, 256, 1024, 4096\}$（6/8/10/12 bit）参数化，同时支持**纯整数 ID 流**与**LLM 原生可读紧凑 Token 文本流**（如 `<BOS_W> <F> ... <B:rigid> <P:L0:+> ... <EOS_W>`）：

| 块类型 | 固定 Token 数 | 编码字段与量化规则 |
| :--- | ---: | :--- |
| **World Field (`<FIELD>`)** | **7** | `<FIELD>`, `g_x, g_y, g_z`（`[-20, 20] m/s²` 分段细粒度量化）, `log10(L_ref)`（`[-2, 1]`）, `log10(m_ref)`（`[-3, 3]`）, `log10(damping+1e-3)` |
| **Body Header (`<BODY>`)** | **4** | `<BODY>`, `regime_id` (6 类), `container_idx` (`none` 或规范体序号), `fill_ratio_bin` (`0..1`) |
| **Physel Slot (`<PHYSEL>`)** | **20 (定长)** | `<PHYSEL>`(1) + `(level, sign)`(1) + 无量纲中心 `pos / L_ref` in `[-12, 12]`(3) + 半球规范四元数 `(qx, qy, qz)` in `[-1, 1]`(3) + `log10(size / L_ref)` in `[-2, 1.5]`(3) + `(eps1, eps2)` in `[0.12, 1.95]`(2) + 物性对数均值 `(log10 m, log10 mu, log10 k, log10 F_y)`(4) + 物性相对不确定度 `(rel_m, rel_mu, rel_k)` in `[0, 1.5]`(3) |
| **Interaction Edge (`<EDGE>`)** | **8 (定长)** | `<EDGE>`, `edge_type` (joint/bond), `src_body`, `dst_body`, `axis_id` (X/Y/Z/-X/-Y/-Z), `limit_hi_bin`, `log10(static_fric)`, `log10(damping)` |

- **单物体压缩比**：1 个 Physel 固定 **20 个离散 Token**（对比 YAML 约 180–250 Token 压缩 **~10×**；对比 3DGS/Mesh 压缩 **10³–10⁴×**）。
- **无量纲坐标共享词表**：由于位置与尺寸均先除以 `L_ref`，无论场景是 5 cm 桌面微操作还是 2 m 仓库搬运，都复用同一套高分辨率量化桶，天然继承白金汉 $\Pi$ 尺度不变性。

---

## 5. 模块四：自适应 Auto-LOD 拟合与 RLVR 物理数据工厂（`fitting.py` + `factory.py`）

1. **自适应图元分裂拟合（`fit_physel_body_adaptive`）**：
   - 输入仅需 3D 表面点云、法向与自由空间点，**无需手工指定 `n_physels`**。
   - 从 `n = 1`（Level 0 粗包络）开始在 RTX 4090 上拟合；若 `surface_rmse > rmse_tol` 且 `n < max_physels`：
     - 检测是否存在明显内凹空腔（例如空心杯/碗的内壁点位于粗包络内部且法向指向中心轴）；若检出内腔簇，则直接拟合一个 `level=1, sign=-1` 的 CSG 减法空腔基元！
     - 否则定位残差最大的空间点簇，分裂增加一个 `level=1, sign=+1` 的子实体基元并联合微调。
   - 满足精度阈值自动停止，输出自带多分辨率层级的规范化 `PhyselBody`。
2. **MuJoCo-Verified 物理数据工厂（`physel3d/factory.py`）**：
   - 面向未来 Scaling 的核心基础设施：程序化生成覆盖多重力场（地球/火星/月球）、多材质（脆弱软杯、重钢块、低摩擦滑块、带空腔碗杯、带静摩擦铰接抽屉、双层堆叠物块）的物理场景，自动执行 **`canonicalize_world()` → 真实 MuJoCo 4.1.0 稳定性过滤（0 穿透、0 倾倒、0 屈服违例）→ `PhyselTokenizer` 编码 → 配对自然语言描述**。
   - 这套工厂输出的数据集可直接用于单张 RTX 4090 上的 **Direct LLM-to-Physel-3D Token SFT/LoRA 实验**。

---

## 6. v0.2 新增验证实验规划（Bench 5 – Bench 8）

在保持原有 v0.1 全部 26 项单测与 Bench 1–4 完全兼容的前提下，新增 4 组专门检验“规则化与 Scaling 能力”的实测实验（全部在 `hznu-server` RTX 4090 + 真实 MuJoCo 4.1.0 + 真实 Blender 5.0.1 + 本地 `Qwen/Qwen3-VL-4B-Instruct` 上运行）：

| 基准 | 核心验证问题 | 关键量化指标 |
| :--- | :--- | :--- |
| **Bench 5: Canonicalization 不变性与唯一性** | 对 200 组随机排列、$q \to -q$、24 阶八面体旋转、圆柱任意自旋扰动，规范化是否 100% 比特唯一且几何零失真？ | 规范化前后唯一性一致率 (%)、Token 比特一致率 (%)、SDF 最大偏差 (m) |
| **Bench 6: 离散 Token 率失真与 MuJoCo 物理保持** | 在 6 / 8 / 10 / 12-bit 量化下，压缩 10× 后的离散 Token 解码回 `PhyselWorld`，几何误差、物性误差及**真实 MuJoCo 仿真稳定性**能否保持？ | Token 压缩比、几何 RMSE (mm)、物性相对误差 (%)、MuJoCo 稳定性/落体/滑动保持率 (%) |
| **Bench 7: Auto-LOD 自适应分裂、CSG 空腔重建与工厂吞吐** | 不给 `n_physels`，能否自动重建空心杯、空心碗、非凸 L/T 型构件，并在 Blender 5 渲染真实空腔？数据工厂的 MuJoCo 过滤吞吐是多少？ | 自动选中图元数、内外准确度 (%)、空腔点内外判定准确率 (%)、工厂吞吐 (scenes/s) 与过滤前后 MuJoCo 稳定率 (%) |
| **Bench 8: 单卡 RTX 4090 端到端“零 Blender 直接吐出 Physel-3D Token”及 Mini Scaling 曲线** | 给定未见过的自然语言物理场景描述（50 个留出测试集），对比 **Zero-Shot 冻结 `Qwen3-VL-4B`** vs **未规范化 LoRA (N=400)** vs **规范化 LoRA Scaling 曲线 (N=100 → 400 → 1200)** 直接吐出离散 Token 后送入真实 MuJoCo 4.1.0 的结果 | Token 语法解析率 (%)、**真实 MuJoCo 物理稳定通过率 (%)**、重力/质量/摩擦/屈服力/空腔/支撑拓扑准确率 (%)、以及模型直接生成的世界在 Blender & MuJoCo 中的实景渲染图 |

---

## 7. 协作审查机制（本轮角色反转）

- **编码与实测主责**：Antigravity 直接实现 v0.2 全部核心模块、单测与 Bench 5–8 实验脚本，并在 `hznu-server` 上跑通全部验证。
- **架构与代码审查官**：分两轮调用本地 Codex CLI（`gpt-6.3-astra`，只读审查模式）：
  1. **设计审查**：先请 `gpt-6.3-astra` 审阅本 v0.2 设计规范，指出潜在数学盲区或实验漏洞；
  2. **代码与实验审查**：v0.2 代码与单测落盘后，请 `gpt-6.3-astra` 审查全部 diff，提出分级建议；
  3. **独立裁决留痕**：由 Antigravity 逐条评估 `gpt-6.3-astra` 的建议，明确记录**“采纳（及改法）”**与**“不采纳（及理由）”**，全部写入最终 v0.2 验收报告。
