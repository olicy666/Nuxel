# Physel-3D：面向物理 AI 与通用大模型的双态原生 3D 物理表达设计文档

> **文档类型**：核心架构与数学设计规范（Design RFC v0.1）  
> **工作命名**：**Physel-3D**（**Phys**ical **El**ements，底层连续可微 3D 物理基元表达）及其无损序列化双态 **PhysIR**（面向通用大模型的声明式物理中间表示）  
> **设计定位**：一种数学上独立成立的新一代 3D 表达——原生为**物理交互、在线物性校准与通用大模型推理**而生，而非图形学渲染格式的外挂补丁。  
> **版本状态**：概念与数学规格初稿（实验数据表为待执行验证协议，未包含虚构数值）

---

## 一、设计愿景与第一性原理定位

### 1.1 为什么现有 3D 表达在物理 AI 时代存在结构性错位？
计算机视觉与图形学过去四十年演化出的所有主流 3D 格式，按出身可分为两代：
1. **感知优先（Sensing-First）**：点云（Point Cloud）、体素/占据栅格（Voxel / Occupancy）——回答“传感器测到哪些空间位置有东西”；
2. **渲染优先（Rendering-First）**：三角网格（Mesh）、NeRF、3D 高斯泼溅（3DGS）——回答“光线打在物体表面如何反射出逼真画面”。

物理 AI（Physical AI = **几何 + 交互**）需要的是第三代：**交互与大脑优先（Physics- & Foundation-Model-First）**。前两代格式用于物理 AI 时，会同时撞上四堵墙：
* **几何接触墙**：点云无内外之分、体素分辨率立方爆炸且锯齿严重、3DGS 是空心表面壳且存在幽灵浮点空气墙；
* **多相态力学墙**：Mesh/URDF 碰到柔体、流体、颗粒即畸变崩溃；拉格朗日粒子表面如弹珠凹凸不平；
* **隐性物性墙**：所有传统格式只存静态几何与颜色，不表达**隐性物性不确定性（`±σ`）**、**受力极限**与**接触响应**；
* **大模型接入墙**：3DGS 与点云动辄 10 万至 50 万个离散基元，通用大模型（GPT / Gemini / Claude）既读不下、也无法在其上做因果推理与反事实编辑。

### 1.2 Physel-3D 的四大设计原则
1. **实心解析边界（Solid & Analytical）**：以紧支撑实心解析核为原子基元，天然严格区分物体内外、零空气墙、解析计算毫米级精确穿透深度与接触法向量。
2. **物质-交互-场三元原生（Matter-Interaction-Field Native）**：将物质块（节点）、接触/关节（边）、全局物理场（场）写成平级的一等 3D 原语，一套表达统一刚体、铰链、柔体、颗粒与流体。
3. **信念原生与单碰校准（Belief-Native & Online Calibratable）**：所有无法从单帧视觉看穿的隐藏属性（质量、摩擦、刚度、屈服力上限）一律以概率分布 $(\mu, \sigma^2)$ 表达；一次安全微触碰即可实时更新后验并坍缩方差。
4. **双态等价与无量纲齐次（Dual-Form LLM-Native & Dimensionally Equivariant）**：
   * **数学本体态**：极度稀疏（单场景 30–150 个基元）的连续可微张量场，可独立拟合观测、算碰撞与跑动力学；
   * **大模型接口态（`PhysIR`）**：因为本体原生稀疏且物理语义解耦，可**零信息损失**序列化为几十行结构化物理代码，让通用大模型无需重新训练即可像操作 Blender 脚本一样直接读写、推理、验证和修改；
   * **无量纲齐次**：所有几何与力学量基于全局参考标尺归一化，从结构上强制满足尺度等变性与跨重力泛化（例如地球 `1g` 直接切至月球 `1/6g`）。

### 1.3 系统双态全景架构

```mermaid
flowchart TD
    Real["多模态真实观测 (RGB-D / VGGT点图 / 触觉 / 六维力)"] --> Decomp["感知反编译与在线校准器"]
    Decomp --> Core["Physel-3D 数学本体 (稀疏实心解析基元 + 柔度信念 + 交互边 + 无量纲场)"]
    Core <-->|"零损双向序列化"| IR["PhysIR 声明式原语 (30-150行, 大模型原生可读可写)"]
    IR <-->|"推理 / 主动探针决策 / 反事实编辑"| LLM["通用基础大模型 (GPT / Gemini / Claude, 零微调或轻适配)"]
    Core -->|"向下编译: 解析SDF + 本构动力学"| Sim["原生可微内核 / MuJoCo / Genesis / 真机控制"]
    Sim -->|"力与位移反馈 + 结构化物理报错"| Decomp
    Sim -->|"PhysicsDiagnostics (穿模/倾倒/压溃报错)"| IR
    Core -->|"皮骨分离绑定 (可选皮肤)"| Render["视觉渲染层 (Blender / 3DGS Skin)"]
```

---

## 二、数学本体定义（Mathematical Formulation）

一个完整的三维物理交互世界在时刻 $t$ 定义为五元组：

$$\mathcal{W}_t = \left(\mathcal{F},\; \mathcal{P}_t,\; \mathcal{B}_t,\; \mathcal{E}_t,\; \mathcal{S}_{\text{opt}}\right)$$

分别对应：**全局物理场 $\mathcal{F}$**、**原子力元集合 $\mathcal{P}_t$**、**多相态复合实体集合 $\mathcal{B}_t$**、**显式交互与约束边集合 $\mathcal{E}_t$**，以及**可选解耦视觉皮肤 $\mathcal{S}_{\text{opt}}$**。

### 2.1 全局无量纲物理场 $\mathcal{F}$（解决尺度盲与跨重力泛化）
$$\mathcal{F} = \left(L_0,\; M_0,\; T_0,\; \mathbf{g},\; \gamma_{\text{env}}\right)$$
* $(L_0, M_0, T_0)$ 为场景参考长度、参考质量与参考时间（或由 $L_0, M_0, \|\mathbf{g}\|$ 自动导出特征时间 $T_0 = \sqrt{L_0 / \|\mathbf{g}\|}$）；
* $\mathbf{g} \in \mathbb{R}^3$ 为全局重力加速度向量（默认地球 $[0, 0, -9.81]\text{ m/s}^2$，可一键改为月球 $[0, 0, -1.62]$ 或微重力 $[0, 0, 0]$）；
* $\gamma_{\text{env}}$ 为环境介质阻尼（空气/水下/真空）。

**无量纲齐次变换（基于白金汉 $\Pi$ 定理）**：内部物理演化算子与神经网络推理模块一律在无量纲空间内运算：

$$\tilde{\mathbf{x}} = \frac{\mathbf{x}}{L_0},\quad \tilde{m} = \frac{m}{M_0},\quad \tilde{\mathbf{v}} = \frac{\mathbf{v} T_0}{L_0},\quad \tilde{\mathbf{f}} = \frac{\mathbf{f} T_0^2}{M_0 L_0},\quad \tilde{k} = \frac{k T_0^2}{M_0}$$

输入时统一除以特征标尺，输出动作或控制指令时乘回真实米/牛顿/秒。该结构保证模型无法死记“地球日常物体的平均尺寸和重力”，天然满足尺度等变性与跨重力外推。

---

### 2.2 原子基元：实心解析力元（Physel Atom $p_i \in \mathcal{P}_t$）

对比 3DGS 的视觉基元 $g_i = (\boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i, \alpha_i, \text{SH}_i)$，一个 **Physel** 原子定义为：

$$p_i = \left(\mathbf{T}_i,\; \mathbf{a}_i,\; \boldsymbol{\epsilon}_i,\; h_i,\; \dot{\mathbf{q}}_i,\; \boldsymbol{\theta}_i,\; \mathbf{R}_i\right)$$

各分量定义如下：

#### （1）紧支撑解析实心几何（Solid Analytical Kernel）
* **刚体位姿**：$\mathbf{T}_i = (\mathbf{r}_i, \mathbf{q}_i) \in SE(3)$，其中 $\mathbf{r}_i \in \mathbb{R}^3$ 为局部中心，$\mathbf{q}_i \in \mathbb{H}_1$ 为单位四元数姿态；
* **半轴尺度与形状幂次**：$\mathbf{a}_i = (a_x, a_y, a_z) \in \mathbb{R}_+^3$，$\boldsymbol{\epsilon}_i = (\epsilon_1, \epsilon_2) \in [0.1, 2.0]^2$。仅靠两个形状幂次即可连续平滑地覆盖**椭球、长方体、圆柱、圆角块、菱柱、双锥**等绝大部分常见物体部件；
* **局部坐标映射**：对任意世界空间查询点 $\mathbf{x} \in \mathbb{R}^3$，转换到基元局部系 $\mathbf{x}_{\text{loc}} = \mathbf{R}(\mathbf{q}_i)^\top (\mathbf{x} - \mathbf{r}_i)$；
* **超二次曲面隐函数与径向解析 SDF**：

$$F_i(\mathbf{x}_{\text{loc}}) = \left( \left|\frac{x_{\text{loc}}}{a_x}\right|^{2/\epsilon_2} + \left|\frac{y_{\text{loc}}}{a_y}\right|^{2/\epsilon_2} \right)^{\epsilon_2 / \epsilon_1} + \left|\frac{z_{\text{loc}}}{a_z}\right|^{2/\epsilon_1}$$

$$d_i^{\text{solid}}(\mathbf{x}) = \|\mathbf{x}_{\text{loc}}\|_2 \left(1 - F_i(\mathbf{x}_{\text{loc}})^{-\epsilon_1 / 2}\right)$$

* **可选薄壳变体（容器/杯壁）**：若壁厚参数 $h_i > 0$，解析定义空腔薄壳：
  $$d_i^{\text{shell}}(\mathbf{x}) = \left|d_i^{\text{solid}}(\mathbf{x})\right| - \frac{h_i}{2}$$
* **精确解析属性**：
  * $d_i(\mathbf{x}) < 0$ 严格位于物质内部，$d_i(\mathbf{x}) = 0$ 为封闭外表面，$d_i(\mathbf{x}) > 0$ 为外部空气，彻底消灭点云“无内外之分”和 3DGS“空心壳/浮点空气墙”；
  * 表面外法向量全局解析可微：$\mathbf{n}_i(\mathbf{x}) = \nabla_{\mathbf{x}} d_i(\mathbf{x}) / \|\nabla_{\mathbf{x}} d_i(\mathbf{x})\|_2$；
  * 当极少数精细部件（如异形手柄、凹槽）超出解析核表达力时，允许附加有界轻量局部隐式残差 $d_i(\mathbf{x}) \leftarrow d_i(\mathbf{x}) + \delta_{\phi_i}(\mathbf{x}_{\text{loc}})$，仅在近接触窄带内激活。

#### （2）运动学状态
* $\dot{\mathbf{q}}_i = (\mathbf{v}_i, \boldsymbol{\omega}_i) \in \mathbb{R}^6$：线速度与角速度（拉格朗日视角随物质块移动，遮挡下凭惯性守恒）。

#### （3）物性信念状态（Explicit Material Belief State）
$$\boldsymbol{\theta}_i \sim \mathcal{N}\!\left(\boldsymbol{\mu}_{\theta, i},\; \boldsymbol{\Sigma}_{\theta, i}\right), \quad \boldsymbol{\theta}_i = \left[\log m_i,\; \log \mu_{f,i},\; \log k_i,\; \log \zeta_i,\; \log F_{\text{yield}, i}\right]^\top$$
* 分别在对数正实数空间中编码**质量 $m_i$、表面摩擦系数 $\mu_{f,i}$、等效刚度 $k_i$、阻尼比 $\zeta_i$、以及结构屈服/损坏力上限 $F_{\text{yield}, i}$**；
* **关键特性**：同时显式保存均值与协方差矩阵 $\boldsymbol{\Sigma}_{\theta, i}$。例如一个不透明水杯被初次看到时，$\sigma_{m}$ 很大；当机器人轻提一次后，$\sigma_{m}$ 迅速收敛。

#### （4）局部冲量响应算子（Local Compliance / Impulse-Response Operator $\mathbf{R}_i$）
$$\Delta \mathbf{u}_i = \mathbf{R}_i(\mathbf{c}) \, \Delta \mathbf{f} \in \mathbb{R}^6$$
* $\mathbf{R}_i \succeq 0$ 为 $6 \times 6$ 对称半正定（或低秩因子化 $\mathbf{U}_i \boldsymbol{\Lambda}_i \mathbf{U}_i^\top$）的局部柔度/导纳张量，刻画在该基元施加微小冲量/力矩 $\Delta \mathbf{f}$ 后产生的瞬时运动与弹性退让主模态；
* **统一全部物体本构的数学直觉**：
  * **固定障碍/墙面**：$\boldsymbol{\Lambda}_i \to \mathbf{0}$；
  * **自由刚体**：$\mathbf{R}_i$ 退化为逆广义质量矩阵 $\mathbf{M}_i^{-1}$ 的 6 维刚体模态；
  * **铰链/滑轨受限物体**：$\mathbf{R}_i$ 的非零特征空间自动投影到 1 维旋转轴或滑移轴上；
  * **弹塑性柔体**：附加局域形变模态（沿主轴的径向/轴向弹性退让斜率）。

---

### 2.3 复合多相态实体 $\mathcal{B}_t$（平滑融合与统一本构）
一个物理物体 $B_k \in \mathcal{B}_t$ 由少量（通常 $4\text{--}30$ 个）原子力元通过 **Smooth-Min** 平滑并集构成：

$$d_{B_k}(\mathbf{x}) = -\frac{1}{\kappa_k} \log \sum_{i \in B_k} \exp\!\left(-\kappa_k \, d_i(\mathbf{x})\right)$$

* $\kappa_k > 0$ 控制拼接圆角平滑度；
* **解决粒子“弹珠锯齿”**：相邻 Physel 融合处 $C^\infty$ 光滑，杯底贴桌面滑动不会出现离散弹珠互相卡顿的虚假数值摩擦。
* **多相态统一表征（`regime`）**：
  * `fixed` / `rigid`：基元间相对位姿锁定（刚性变换同步更新）；
  * `articulated`：子刚体群之间通过显式关节边 $\mathcal{E}_{\text{joint}}$ 连接；
  * `elastoplastic`：相邻 Physel 之间通过可微弹塑性连键 $\mathcal{E}_{\text{bond}}$（带拉伸/弯曲刚度与塑性屈服阈值）耦合，实现布料、绳索、软杯捏扁与海绵挤压；
  * `granular` / `fluid`：容器内液体或局域松软颗粒（如沙土/月壤）在宏观层用**耦合质心-液面/包络代理 Physel**（含填充率、晃动阻尼、沉陷刚度）表达给大模型，底层编译时自动展开为局部 MPM / SPH 粒子群。

---

### 2.4 一等交互边 $\mathcal{E}_t = \mathcal{E}_{\text{joint}} \cup \mathcal{E}_{\text{bond}} \cup \mathcal{E}_{\text{contact}}$
物理世界绝大多数状态突变发生在接触界面。Physel-3D 将“交互”显式提升为动态图边：
* **关节约束边 $e \in \mathcal{E}_{\text{joint}}$**：`(parent, child, type ∈ {revolute, prismatic, spherical}, axis, limits, damping ± σ)`；
* **内部力学连键 $e \in \mathcal{E}_{\text{bond}}$**：`(p_i, p_j, rest_transform, stiffness_matrix, yield_strain, fracture_flag)`，当形变超过阈值时可动态断键以模拟断裂/撕裂；
* **动态接触边 $e \in \mathcal{E}_{\text{contact}}$**（仅在两实体距离 $d_{AB} < \tau_{\text{prox}}$ 时瞬时激活）：
  $$e_{ij}^{\text{contact}} = \left(\mathbf{c}_{ij},\; \mathbf{n}_{ij},\; \delta_{ij},\; s_{ij},\; f_{n,ij},\; \mathbf{f}_{t,ij}\right)$$
  其中包含精确接触点 $\mathbf{c}_{ij}$、解析单位法向 $\mathbf{n}_{ij}$、穿透深度 $\delta_{ij}$、**离散接触相态码** $s_{ij} \in \{\text{approaching}, \text{stick}, \text{slip}, \text{yielding}\}$（精确刻画混合动力学的非连续切换），以及满足库仑摩擦锥 $\|\mathbf{f}_{t,ij}\|_2 \le \mu_f f_{n,ij}$ 的接触力向量。

---

### 2.5 可选视觉皮肤 $\mathcal{S}_{\text{opt}}$（严格“皮骨分离”）
每个原子力元 $p_i$ 允许挂载可选的轻量渲染皮肤（PBR 材质/纹理映射，或绑定在局部坐标系 $\mathbf{T}_i$ 下的小型 3DGS 高斯簇）。
* **推理/控制时**：彻底卸载 $\mathcal{S}_{\text{opt}}$，纯物理骨架仅占几十 KB 内存，毫秒级运行；
* **渲染/视觉校验/合成数据时**：随物理骨架 $\mathbf{T}_i$ 与局部形变同步驱动渲染皮肤，实现“画质对标 3DGS，物理与紧凑度全面超越 3DGS”。

---

## 三、三大核心算法管线

### 3.1 感知反编译管线（Perception → Physel-3D）
1. **几何抬升与语义切分**：输入单/多视角 RGB-D 或前馈 3D 几何估计（如 VGGT / 深度相机点图），经实例/部件分割得到每个物体的局部表面点云 $\mathcal{X}_k$ 与观测射线可见性；
2. **解析基元可微拟合**：通过极少量随机初始化或聚类种子，最小化以下复合损失拟合出 $M_k \in [4, 30]$ 个 Physel：
   $$\mathcal{L}_{\text{fit}} = \underbrace{\frac{1}{|\mathcal{X}_k|}\sum_{\mathbf{x}\in\mathcal{X}_k} |d_{B_k}(\mathbf{x})|^2}_{\text{表面贴合}} + \lambda_n \underbrace{\sum_{\mathbf{x}\in\mathcal{X}_k} \left(1 - \mathbf{n}_{B_k}(\mathbf{x})^\top \hat{\mathbf{n}}(\mathbf{x})\right)}_{\text{法向对齐}} + \lambda_{\text{fs}} \underbrace{\sum_{\mathbf{x}\in\mathcal{X}_{\text{free}}} \max(0, -d_{B_k}(\mathbf{x}))^2}_{\text{自由空间防空气墙}} + \lambda_{\text{sp}} \underbrace{M_k}_{\text{基元稀疏正则}}$$
   * **防空气墙保证**：$\mathcal{L}_{\text{fs}}$ 沿相机到表面的可见光束采样空腔点，惩罚任何非法负值，从数学上杜绝 3DGS 常见的幽灵浮点；
   * **补全不可见背面**：结合对称性先验或轻量 3D 形状先验闭合背面实心体积，彻底解决单视角残缺问题。
3. **物性宽先验注入**：调用 VLM 根据物体类别与视觉材质（如“半透明薄塑料杯”“铸铁锅”“海绵”）输出初始物性区间 $(\boldsymbol{\mu}_{\theta,0}, \boldsymbol{\Sigma}_{\theta,0})$——看得清外观但看不穿内部的量（如不透明瓶子总重量、接触面真实摩擦）一律显式赋予**高方差 $\sigma$**。

### 3.2 前向解析碰撞与可微物理推进
* **两阶段接触检测**：
  1. 粗筛：基于每个 Physel 外接椭球包围球做 $O(N)$ 稀疏近邻筛选（由于 $N \approx 50\text{--}150$，CPU 亦可在微秒级完成）；
  2. 精算：对近邻基元对 $(p_i, p_j)$，在最小化 $d_i(\mathbf{x}) + d_j(\mathbf{x})$ 的几步牛顿迭代中直接求得最深穿透点 $\mathbf{c}_{ij}$、穿透量 $\delta_{ij}$ 和解析法向 $\mathbf{n}_{ij}$，激活接触边 $e_{ij}^{\text{contact}}$。
* **双引擎前向推进**：
  * **轻量原生模式（供高速规划/梯度反传）**：基于接触互补约束（LCP / 投影高斯-赛德尔）与柔度张量 $\mathbf{R}_i$ 在无量纲空间内一步可微推进；
  * **高精度编译模式（供严苛验证/多物理仿真）**：通过第 4 节的编译桥导出至 MuJoCo / MJX 或 Genesis（启用 MPM 展开液体/柔体），并返回精确碰撞、过载与稳定性诊断。

### 3.3 交互式在线贝叶斯校准与安全主动探针（核心壁垒）
为解决现有接触世界模型（如 `One Touch, Two Futures` 与 `How Force Enters Matters` 揭示的）**“单次触碰过度外推”**与**“全局物性信念不更新”**两大痛点，设计层级化在线校准机制：

1. **区分局部扰动与全局本征物性**：将实测接触观测分解为全局物性响应与局域接触噪声：
   $$\mathbf{y}_t = h(\mathcal{W}_t, \mathbf{a}_t; \boldsymbol{\theta}_{\text{global}}) + \boldsymbol{\eta}_{\text{local}} + \boldsymbol{\varepsilon}_{\text{sensor}}$$
   其中 $\mathbf{y}_t$ 可来自六维腕部力矩、指尖触觉阵列、或视觉位移/加速度。
2. **一阶可微拉普拉斯 / 扩展卡尔曼在线更新**：利用前向物理核对隐性物性的雅可比矩阵 $\mathbf{J}_t = \partial h / \partial \boldsymbol{\theta}$ 与反事实方差加权，毫秒级刷新信念：
   $$\boldsymbol{\Sigma}_{t+1}^{-1} = \boldsymbol{\Sigma}_t^{-1} + \mathbf{J}_t^\top \mathbf{Q}_{\text{eff}}^{-1} \mathbf{J}_t, \qquad \boldsymbol{\mu}_{t+1} = \boldsymbol{\mu}_t + \boldsymbol{\Sigma}_{t+1} \mathbf{J}_t^\top \mathbf{Q}_{\text{eff}}^{-1}\left(\mathbf{y}_t - \hat{\mathbf{y}}_t\right)$$
   当且仅当多点/多方向交互显示一致偏差时，全局 $\boldsymbol{\theta}_{\text{global}}$ 才大幅更新；单次异常滑移被 $\mathbf{Q}_{\text{eff}}$ 中的局域噪声方差吸收，防止灾难性过拟合。
3. **安全约束下的主动物理探针（Active Probing）**：
   * 只要任务关键物理量的后验不确定性超过阈值（或预演失败风险高于安全红线），系统不盲目执行主任务，而是选择使信息增益最大且严格满足安全屏障（CBF）的微探针动作 $\mathbf{a}_{\text{probe}}^*$：
     $$\mathbf{a}_{\text{probe}}^* = \arg\max_{\mathbf{a}} \; \frac{1}{2}\log\frac{\det(\boldsymbol{\Sigma}_t)}{\det(\boldsymbol{\Sigma}_{t+1}(\mathbf{a}))} \quad \text{s.t.}\quad \mathbb{E}[f_n(\mathbf{a})] + 2\sigma_{f} \le \mu_{F_{\text{yield}}} - 2\sigma_{F_{\text{yield}}}$$
   * 直观效果：面对未知装水量和软硬的杯子，机器人先以极低安全力轻捏 1 毫米（坍缩刚度与屈服极限方差）并微提 2 毫米（坍缩质量与重心方差），再正式执行高速稳健抓取。

---

## 四、双态等价规范（`PhysIR v0.1`）与三向转换桥

### 4.1 面向通用大模型的无损序列化规范 `PhysIR v0.1`
`PhysIR` 不是近似摘要，而是 Physel-3D 数学张量的**1:1 无损双态编码**（采用严格类型化的 YAML / JSON Schema，支持直接放进任意 LLM/VLM 的 Prompt 或 Tool-Call 上下文）：

```yaml
physir_version: "0.1"
frame: "world_z_up"

# 1. 全局无量纲物理场（一行切换地球/月球/尺度）
field:
  scale_ref_m: 0.10
  mass_ref_kg: 0.50
  gravity_mps2: [0.0, 0.0, -9.81]
  env_damping: 0.01

# 2. 实体与实心解析力元（带显式均值 ± 标准差信念与局部柔度签名）
bodies:
  - id: "soft_cup"
    regime: "elastoplastic"
    smooth_min_k: 40.0
    physels:
      - pid: "cup_wall"
        shape: {type: "superquadric", size: [0.04, 0.04, 0.06], eps: [0.2, 1.0], shell: 0.0025}
        pose: {pos: [0.30, 0.10, 0.06], quat: [1.0, 0.0, 0.0, 0.0]}
        vel: {lin: [0.0, 0.0, 0.0], ang: [0.0, 0.0, 0.0]}
        belief:
          mass_kg: [0.025, 0.005]        # [mean, std]
          friction: [0.35, 0.15]
          stiffness_npm: [1200.0, 600.0]
          yield_force_n: [6.0, 2.0]      # 超过此力发生不可逆压扁
        compliance_modes:                # 局部冲量响应主轴签名
          - {axis: "radial", gain_mpn: [0.0008, 0.0004]}
          - {axis: "axial",  gain_mpn: [0.00005, 0.00002]}
    skin_ref: {type: "optional_3dgs", uri: "assets/soft_cup_skin.ply", bound: true}

  - id: "cup_liquid"
    regime: "fluid"
    container_id: "soft_cup"
    proxy_physel:
      shape: {type: "superquadric", size: [0.037, 0.037, 0.03], eps: [0.2, 1.0], shell: 0.0}
      pose: {pos: [0.30, 0.10, 0.032], quat: [1.0, 0.0, 0.0, 0.0]}
      belief:
        fill_ratio: [0.50, 0.30]         # 视觉遮挡导致高不确定性
        mass_kg: [0.15, 0.09]
        viscosity_pas: [0.001, 0.0002]

# 3. 显式交互与约束边
interactions:
  - eid: "c_cup_table"
    kind: "contact"
    pair: ["soft_cup.cup_wall", "table.top"]
    mode: "stick"                        # free | approaching | stick | slip | yielding
    point: [0.30, 0.10, 0.00]
    normal: [0.0, 0.0, 1.0]
    penetration_m: 0.0
    force_n: {normal: 1.72, tangential: 0.0}

  - eid: "j_drawer"
    kind: "joint"
    pair: ["cabinet.frame", "drawer.box"]
    joint_type: "prismatic"
    axis: [1.0, 0.0, 0.0]
    limits_m: [0.0, 0.35]
    belief: {damping: [2.0, 1.0], static_friction_n: [3.5, 1.5]}

# 4. 结构化物理编译报错与风险诊断（由转换层回写给大模型）
diagnostics:
  high_uncertainty_vars: ["cup_liquid.mass_kg", "soft_cup.cup_wall.yield_force_n"]
  safety_warnings: []
```

### 4.2 三向转换桥（Bridge Layer）核心 Python 接口设计

```python
class PhyselWorld:
    """Physel-3D 数学本体与三向转换桥统一接口"""

    # --- 1. 数学本体独立能力（不依赖外部软件即可成立） ---
    def query_sdf_and_normal(self, points_xyz): ...        # 解析精确 SDF 与法向量
    def detect_contacts(self, prox_thresh=0.01): ...       # 零空气墙解析接触检测
    def step_differentiable(self, actions, dt=0.005): ...  # 无量纲可微前向推演
    def bayesian_update(self, force_obs, motion_obs): ...  # 单碰在线拉普拉斯/EKF校准
    def plan_safe_probe(self, target_body_id): ...         # CBF 安全约束主动信息增益探针

    # --- 2. 面向通用大模型的无损双态转换 ---
    def to_physir(self, include_diagnostics=True) -> str: ...
    @classmethod
    def from_physir(cls, physir_yaml: str) -> "PhyselWorld": ...
    def apply_llm_patch(self, patch_ops: list[dict]) -> dict:
        """应用大模型提出的场景编辑/动作规划，运行物理校验并返回结构化报错"""
        ...

    # --- 3. 面向外部生态的三向编译器 ---
    def compile_to_mujoco(self) -> str: ...                # 导出 MJCF (刚体/铰链/接触)
    def compile_to_genesis(self) -> dict: ...              # 导出 Genesis 场景 (含MPM柔体/流体)
    def compile_to_blender(self, out_py: str) -> str: ...  # 导出可编辑 Blender Python 建模脚本
    @classmethod
    def decompile_from_rgbd(cls, rgbd_frames, vlm_priors) -> "PhyselWorld": ...
```

### 4.3 通用大模型闭环交互时序（Physics-as-a-Compiler Loop）

```mermaid
sequenceDiagram
    participant Sensor as 真实感知与真机
    participant Bridge as Physel-3D 本体与转换桥
    participant Sim as 物理内核 (原生/Genesis/MuJoCo)
    participant LLM as 通用大模型 (冻结权重)

    Sensor->>Bridge: 输入多视角 RGB-D / 初始图像
    Bridge->>Bridge: 解析拟合实心 Physel + 注入宽方差先验 (±σ)
    Bridge->>LLM: 发送 50 行 PhysIR (暴露高不确定性变量)
    LLM->>Bridge: 决策: 先发安全微探针动作 (最大力 2N 轻捏+微提)
    Bridge->>Sim: 编译预演探针动作 (校验不会压溃/打翻)
    Sim-->>Bridge: 校验通过 (最大应力 1.8N < 屈服下限 2.0N)
    Bridge->>Sensor: 真机执行微探针, 回收六维力与位移反馈
    Sensor-->>Bridge: 真实响应: 质量 0.22kg, 径向刚度偏软
    Bridge->>Bridge: 在线贝叶斯更新 (坍缩 ±σ, 更新柔度张量)
    Bridge->>LLM: 推送校准后的最新 PhysIR
    LLM->>Bridge: 输出正式抓取力控轨迹与目标位姿
    Bridge->>Sim: 物理编译校验 (若报错如"倾倒/超限", 打回 LLM 自修)
    Sim-->>Bridge: 物理校验通过
    Bridge->>Sensor: 下发正式轨迹闭环执行
```

---

## 五、与现有主流 3D 表达的正面全面对比

为了在论文与宣传中堂堂正正立住“新一代物理 AI 3D 表达”的定位，下表给出 Physel-3D 与所有经典/前沿 3D 表达的逐项能力对照：

| 对比维度 | Point Cloud | Voxel / Occ | Mesh | Neural SDF / NeRF | 3DGS / PhysGaussian | URDF / Blender Code | **Physel-3D (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **原生设计目标** | 传感器测距 | 空间占据 | 图形渲染 | 视图合成/静态几何 | 实时照片渲染 | 刚体配置/视觉建模 | **物理交互 + 大模型大脑** |
| **严格区分内外 & 精确法向** | 极弱 | 锯齿粗糙 | 仅闭合刚体 | 极强 | 弱（空心+浮点空气墙） | 依赖外部 Mesh | **强（解析实心平滑 SDF）** |
| **多相态统一（刚/铰/柔/流）** | 仅几何无力学 | 差 | 柔/流破面 | 动态更新极慢 | 可接 MPM 但极重 | 仅刚体铰链 / 无物理 | **统一（本构+柔度+代理展开）** |
| **单场景基元数（紧凑度）** | $10^4\text{--}10^5$ | $10^6\text{--}10^8$ | $10^4\text{--}10^6$ | 百万权重 | $10^5\text{--}10^6$ | 几十组件（缺柔体） | **$30\text{--}150$ 个实心基元** |
| **隐性物性不确定性 (`±σ`)** | 无 | 无 | 无 | 无 | 极少（离线为主） | 无（静态死常量） | **一等原生支持** |
| **单次触碰在线实时校准** | 不支持 | 不支持 | 极难 | 极慢 | 极慢（需重优化） | 不支持（静态单向） | **支持（毫秒级 EKF/拉普拉斯）** |
| **尺度等变与跨重力泛化** | 无力学 | 无力学 | 需手动调参 | 无力学 | 无内建无量纲化 | 需人工重配 | **架构内建无量纲场** |
| **通用大模型零训练直接读写** | 不可读 | 不可读 | 不可读 | 不可读 | 不可读 | 可读但缺动态物理 | **无损双态 `PhysIR` 原生读写** |
| **照片级视觉画质（裸表达）** | 差 | 差 | 中（需贴图） | 强 | **极强** | 强（Blender 渲染） | 中（**外挂可选 3DGS 皮肤追平**） |

### 针对审稿人高频质疑的预设防御边界
1. **质疑：“这不就是加了字段的 URDF / JSON 包装器吗？”**  
   * **事实区分**：URDF 自身既不能从 RGB-D 反向可微拟合几何，也不能不靠 Mesh 解析算任意点 SDF 与光滑接触法向，更不支持弹塑性柔体连键和在线力觉贝叶斯校准。Physel-3D 的数学本体（超二次曲面 Smooth-Min SDF + 柔度张量 + 信念状态）完全独立于外部仿真器成立；`PhysIR` 只是它因极度稀疏而天然获得的无损文本视图。
2. **质疑：“为什么画质不如 3DGS？”**  
   * **事实区分**：采用**皮骨分离**架构——明确证明在物理操作与空间推理任务中，决定成败的是接触几何、隐性物性与不确定性而非纹理 PSNR；同时提供一键 3DGS/Blender 皮肤绑定机制，兼得高保真视觉渲染与 1000 倍物理压缩。
3. **质疑：“和 2026 年最新的 `ContactWM`、`IPE`、`PhysX-Anything`、`LL3M` 怎么区分？”**  
   * `LL3M` / `3D-CoS`：纯 Blender 视觉脚本，无力学、无接触信念、无传感器反编译；
   * `PhysX-Anything` / `URDF-Anything`：单向静态刚体/铰链导出，无柔体柔度与在线校准；
   * `ContactWM`：纯仿真成对几何接触 Token，不含物性不确定性分布，也不能供通用大模型可读可编；
   * `IPE`：被动视频像素级物性反演，不产生紧凑 3D 物理表达，无主动安全探针闭环；
   * **Physel-3D** 首次将**解析实心 3D 基元 + 隐性物性信念 + 局部柔度响应 + 无量纲物理场 + 通用大模型双向编译环**统一在同一数学基元之中。

---

## 六、分阶段落地路线图与公平验证实验协议

### 6.1 分阶段开发路线（面向个人或小团队，无需从零训大模型）

| 阶段 | 目标与交付物 | 技术栈建议 | 预计周期 |
| :--- | :--- | :--- | :--- |
| **Phase 1：最小数学内核与双态编译** | 实现 PyTorch/Warp 可微 Physel（Superquadric + Smooth-Min SDF + 解析法向 + 自由空间防空气墙拟合），完成 `to_physir()` / `from_physir()` 零损转换与 MuJoCo / Genesis / Blender 单向导出。 | Python, PyTorch, NVIDIA Warp / Taichi, MuJoCo, Blender Python API | 2–3 周 |
| **Phase 2：接触动力学与在线单碰校准** | 实现两阶段解析接触检测、可微前向推进、层级贝叶斯 EKF 在线更新（区分局部接触噪声与全局物性）及 CBF 安全主动微探针。 | PyTorch 自动微分 / Warp 可微内核, Genesis (对照验证) | 3–4 周 |
| **Phase 3：通用大模型闭环与横向对比** | 冻结同一前沿通用大模型，仅替换输入 3D 表达（2D / 点云 / 3DGS / URDF / Blender / **Physel-3D**），在标准化任务集上跑完定量主表与消融实验。 | 公开多模态大模型 API 或开源 VLM + 开源仿真/可选真机 | 3–4 周 |

### 6.2 论文级公平对比实验协议（待执行填充表）

#### 核心基准任务设计（4 类专治传统 3D 表达痛点的场景）
1. **Bench-1 接触几何与防空气墙测试**：使用带精确激光扫描真值的 YCB / 柔体数据集，测穿透深度误差、表面法向角误差、幽灵空气墙碰撞率、单场景存储/Token 数。
2. **Bench-2 “同外观异物理”视觉欺骗操作（Counterfactual Twin Suite）**：构造外观完全一致但内部隐藏不同配重（偏心/满空液位）、不同壁厚屈服力、不同底面摩擦的物体对，测**不捏碎率、单次轻探后物性估计误差下降幅度、跨未试动作外推误差（对接 `One Touch, Two Futures` SWAP 思路）**。
3. **Bench-3 跨重力与跨尺度零样本迁移**：在地球 `1g` / 标准尺度下建立策略或提示，直接将重力切至月球 `1/6g`、火星 `0.38g` 或物体尺度缩放 `0.5x–2.0x`（对接 `PhysQuant` 与尺度等变测试），测零样本成功率与轨迹物理守恒误差。
4. **Bench-4 通用大模型零训练闭环操控**：冻结同一通用大模型权重，仅改变输入给它的 3D 表达形式，对比长程富接触任务（开阻尼抽屉、端装水软杯、推偏心箱子）端到端成功率。

#### 主实验对比结果登记模板（待实测填入，严禁预填虚构数据）

| 3D 表达基线 | 基元/Token 数 ↓ | 空气墙误碰率 (%) ↓ | 接触法向误差 (°) ↓ | 单碰后物性 MAE ↓ | 跨重力 `1g→1/6g` 成功率 (%) ↑ | 同冻结 LLM 任务成功率 (%) ↑ | 闭环推演 FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2D RGB / Video | — | — | — | TBD | TBD | TBD | — |
| Point Cloud | TBD | TBD | TBD | N/A | TBD | TBD | TBD |
| Voxel / Occupancy | TBD | TBD | TBD | N/A | TBD | TBD | TBD |
| 3DGS + MPM (`PhysGaussian` 类) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| 静态 URDF (`PhysX-Anything` 类) | TBD | TBD | TBD | N/A | TBD | TBD | TBD |
| Blender Code (`LL3M` 类) | TBD | N/A | N/A | N/A | N/A | TBD | N/A |
| **Physel-3D (Ours, 完整版)** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

#### 必做核心消融实验（证明每个设计都不可或缺）
* `w/o Dimensionless Field`（去掉无量纲化）：验证跨尺度与 `1g→1/6g` 泛化是否剧烈掉点；
* `w/o Explicit Uncertainty (±σ) & Active Probe`（去掉不确定性与主动微探针）：验证视觉欺骗物体上的捏碎率与失败率变化；
* `w/o Hierarchical Noise Separation`（去掉局部/全局贝叶斯分离）：验证在单次异常滑移扰动下跨动作外推是否过拟合；
* `w/o Smooth-Min`（退化为离散无平滑基元）：验证滑动接触法向抖动与虚假摩擦是否恶化；
* `w/o Compiler Feedback Loop`（大模型开环生成 `PhysIR` 动作不经物理校验报错）：验证物理编译器闭环的纠错收益。

---

## 七、当前已知设计边界与开放技术挑战

为保持工程与科研严谨性，明确列出 Physel-3D 在 v0.1 阶段尚未完全覆盖的硬边界及后续演进方向：

1. **高亏格镂空与极薄多层褶皱的表达上限**：少量超二次曲面难以在 30 个基元内精确表达雕花镂空、精细齿轮齿牙或反复折叠 5 层的柔软衣物。  
   * *缓解路线*：对超精细局部允许在接触窄带内开启轻量局部隐式残差 $\delta_{\phi}(\mathbf{x}_{\text{loc}})$，并在布料大折叠时引入自适应基元分裂（Adaptive Splitting）。
2. **剧烈断裂与拓扑撕裂**：当脆性物体碎成数十块或食品被切割为两半时，预设的连键拓扑需要动态重划分。  
   * *缓解路线*：基于 $\mathcal{E}_{\text{bond}}$ 的屈服断裂标记触发子基元动态分裂，并在事件发生后向 `PhysIR` 发出增量 Diff 通知大模型。
3. **大尺度开放室外场景的层级管理（LOD）**：房间或野外地形不可能把每一块碎石都实例化为独立 Physel。  
   * *缓解路线*：引入交互距离驱动的多分辨率层级（远景静态地形用粗高度场/少量大基元，机器人工作半径 2 米内按需动态细化）。
4. **真机多传感器外参与异步标定噪声**：真实机械臂的视觉-力觉时间错位和外参漂移会污染在线贝叶斯更新的雅可比矩阵。  
   * *缓解路线*：在在线校准器中把接触时间偏移与传感器偏置作为增广状态变量联合估计，并在早期实机部署中结合准静态慢速探针降低动力学噪声。
