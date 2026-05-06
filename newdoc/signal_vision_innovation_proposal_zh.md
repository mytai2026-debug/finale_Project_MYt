# 面向航拍/遥感监测的“信号-视觉”融合增强技术方案

**版本**：1.0
**日期**：2026-02-25
**状态**：拟定中
**适用场景**：无人机航拍监测、遥感侦察、极小目标跟踪
**核心理念**：将经典信号处理（Signal Processing）中的时频分析、滤波理论与现代深度学习（Deep Learning）相结合，解决传统 CNN 在“极小目标”、“强杂波背景”和“多模态视差”下的固有缺陷。

---

## 1. 背景与挑战分析

基于对 `datasets/labels` 和 `data.yaml` 的深入特征画像，本项目面临以下核心挑战，这些挑战是传统 YOLO 架构难以直接解决的：

| 挑战维度 | 数据集特征 | 传统 CNN 的缺陷 | 信号处理视角的解决方案 |
| :--- | :--- | :--- | :--- |
| **极小目标** | 目标仅占图像 1%-3% (e.g., $6 \times 6$ 像素) | Pooling/Stride=2 下采样导致高频信息混叠或直接丢失（奈奎斯特采样定理限制）。 | **小波变换 (Wavelet)**：无损下采样，显式保留高频子带（边缘/细节）。 |
| **强背景杂波** | 城市/野外纹理复杂，SCR (信杂比) 低 | CNN 难以区分“高频背景”（如瓦砾）与“高频目标”。 | **CFAR (恒虚警率) 检测**：基于局部信噪比的自适应阈值与加权。 |
| **多模态视差** | RGB 与 IR 存在物理视差，且非刚性对齐 | 空域卷积（如 Deformable Conv）难以在无纹理区域（IR）学准偏移量。 | **相位一致性 (Phase Consistency)**：利用频域相位谱的结构不变性进行对齐。 |

---

## 2. 核心算法创新定义

### 2.1 创新一：基于离散小波变换 (DWT) 的无损下采样骨干
**目的**：解决 P1$\to$P2$\to$P3 过程中小目标信息丢失的问题。

#### 理论基础
传统下采样丢弃了 75% 的像素信息。离散小波变换（如 Haar 小波）将图像分解为四个频率子带，总像素数不变，信息零损失：
$$
I \xrightarrow{DWT} \{LL, LH, HL, HH\}
$$
- $LL$ (Low-Low): 低频近似图 $\rightarrow$ 继续传入下一层 Backbone。
- $LH, HL, HH$: 高频细节图（水平/垂直/对角边缘） $\rightarrow$ **包含小目标的关键信号**。

#### 模块定义：`WaveletDownsample`
替代 YOLO Backbone 中的前两个 `Conv(stride=2)` 模块。
1.  **输入**：$B \times C \times H \times W$
2.  **变换**：执行 DWT，输出 $B \times 4C \times H/2 \times W/2$。
3.  **处理**：
    - $LL$ 分量经 $1\times 1$ 卷积降维后，作为下一层输入。
    - $LH, HL, HH$ 分量通过 **High-Freq Skip Connection** 直接跳跃连接到 Neck 层的 P3 节点，强制注入小目标特征。

### 2.2 创新二：频域相位一致性融合 (Phase-Consistent Fusion)
**目的**：解决 RGB-IR 多模态对齐难题，替代或增强 `DeformCAT`。

#### 理论基础
在傅里叶域中，幅度谱 $A(\omega)$ 包含能量信息（易受光照/热辐射影响），相位谱 $\phi(\omega)$ 包含结构位置信息（具有跨模态不变性）。
**相位相关性 (Phase Correlation)** 是这一领域最鲁棒的对齐方法：
$$
R = \frac{F_{rgb} \cdot F_{ir}^*}{|F_{rgb} \cdot F_{ir}^*|} = e^{j(\phi_{rgb} - \phi_{ir})}
$$

#### 模块定义：`PhaseAttention`
1.  **变换**：对 RGB 和 IR 特征图分别进行 FFT。
2.  **相关性计算**：计算跨模态的相位一致性图 $M_{phase}$。
    - $M_{phase}$ 接近 1 的区域：表示两模态结构对齐（也就是真实的物体边缘）。
    - $M_{phase}$ 杂乱的区域：表示单模态噪声（如烟雾、阴影）。
3.  **加权**：将 $M_{phase}$ 逆变换回空域，作为空间注意力 Map，对特征融合进行加权。只融合“结构共识”区域，抑制“模态冲突”噪声。

### 2.3 创新三：Soft-CFAR Loss (软恒虚警率损失)
**目的**：在密集杂波中提升小目标的 Recall，抑制虚警。

#### 理论基础
雷达信号处理中的 CA-CFAR (Cell-Averaging Constant False Alarm Rate) 通过估计待检测单元周围的杂波功率来动态设置阈值。我们将此思想引入 Loss 函数。

#### 算法定义
1.  **局部 SCR 计算**：
    对于 Feature Map 上的每个位置 $(i,j)$，定义目标窗口 $W_T$ 和保护窗口外的背景环形窗口 $W_B$。
    $$ SCR_{i,j} = \frac{\mu(W_T)}{\mu(W_B) + \epsilon} $$
2.  **动态加权**：
    修改 Focal Loss 或 CIoU Loss：
    $$ L_{total} = (1 + \lambda \cdot e^{-SCR}) \cdot L_{det} $$
    - 当 SCR 低（目标淹没在背景中）时，Loss 权重增大，迫使网络专注学习难样本。
    - 当 SCR 高（目标显著）时，权重维持正常。

---

## 3. 现有项目集成方案

术语约定：本文档用于描述“现有项目基线”的集成路径；后续讨论中的“原方案/本方案”统一指代 `newdoc/deep_signal_vision_hybrid_scheme_zh.md` 所定义的 Deep Signal-Vision Hybrid Scheme。

本方案设计为 **"Plug-and-Play" (即插即用)** 模式，最小化对现有 `ultralytics` 核心库的侵入。

### 3.1 文件结构规划
在 `ultralytics/nn/AddModules` 下新增以下模块文件：

```text
ultralytics/nn/AddModules/
├── SignalUtils.py      # [新增] 通用信号处理工具 (FFT, DWT, 窗函数)
├── Wavelet.py          # [新增] Learnable Lifting Wavelet 下采样模块（包含 WaveletDownsampleLL 兼容封装）
├── SpectralGate.py     # [新增] 频域谱门控模块 (Spectral Gating Unit)
├── PhaseFusion.py      # [新增] 基于相位相关性的跨模态对齐/融合模块
└── CFARLoss.py         # [规划] 基于 SCR 的 Loss 增强逻辑（当前未落地到代码）
```

### 3.2 架构修改路径 (YAML 配置)

当前以 YOLO11 为主线推进，使用以下 YAML 配置进行逐步验证与集成：

- `improve_multimodal/yolo_signal/yolo11-signal.yaml`
  - 单模态对照版本，用于验证 `WaveletDownsampleLL` + `SpectralGate` 的最小可跑链路。
- `improve_multimodal/yolo11/mid-p2-G1-TAE.yaml`
  - 多模态主配置（RGB+IR），已集成三模块：
    - P2/4 下采样：两路分支替换为 `WaveletDownsampleLL`
    - P2/P3 融合：`PhaseFusion`
    - P5 融合后：共享 `SpectralGate`（方案 B）
- `improve_multimodal/yolo11/mid-p2-G1-TAE_sgA.yaml`
  - `SpectralGate` 的对照变体（方案 A）：在融合前对 RGB/IR 分支分别做 gating。

1.  **Backbone 修改**：
    - 将两路分支的 P2/4 下采样层替换为 `WaveletDownsampleLL`（保持图结构为单输出 Tensor，便于 YAML 直接接入）。

2.  **Neck 修改**：
    - 多模态融合节点已在 Backbone 侧先引入 `PhaseFusion`（P2/P3）。
    - 高频子带（LH/HL/HH）的显式 Skip Connection 尚未接入 Neck（属于下一步结构增强）。

3.  **Head 修改**：
    - (可选) 修改 Head 代码以支持 SCR-Aware Loss，或在 Head 前插入一个 SCR 增强层。

### 3.4 当前实现状态 (Implementation Status)

- **已实现并跑通 (构图 + dummy forward)**：`WaveletDownsampleLL`、`SpectralGate`、`PhaseFusion`
- **已提供可选对照**：`SpectralGate` 方案 A/B 两种放置方式（通过两份 YAML 文件选择）
- **尚未实现**：`CFARLoss.py` 与基于 SCR 的 Loss 加权逻辑；高频子带 Skip Connection 接入 Neck

### 3.3 开发路线图 (Roadmap)

1.  **阶段一：基建 (Infrastructure)** [当前阶段]
    - 实现 `SignalUtils.py` 和 `Wavelet.py`。
    - 验证 DWT 的可导性与重构误差。

2.  **阶段二：小目标突破 (Tiny Object Breakthrough)**
    - 替换 Backbone 下采样，训练验证小目标 Recall 提升。
    - **预期收益**：mAP@50-95 (small) 提升 2-4%。

3.  **阶段三：多模态对齐 (Alignment)**
    - 实现 `PhaseFusion.py`。
    - 在 RGB-IR 融合层集成。
    - **预期收益**：解决“重影”问题，夜间/恶劣天气下 mAP 显著提升。

4.  **阶段四：系统级调优**
    - 集成 Soft-CFAR Loss。
    - 针对航拍视频流引入时序关联（可选）。

---

## 4. 可行性评估与风险控制

| 风险点 | 应对策略 |
| :--- | :--- |
| **推理延迟** | FFT/DWT 虽有优化，但仍比 Conv 慢。**对策**：仅在低分辨率层（P4/P5）或输入端做一次，避免在中间层频繁做 FFT。利用 PyTorch 优化的 `torch.fft`。 |
| **显存占用** | DWT 会增加通道数（4倍）。**对策**：在 DWT 后立即接 $1\times 1$ 卷积降维，控制通道膨胀。 |
| **梯度消失** | 频域操作可能导致梯度不稳定。**对策**：使用 Residual Connection（残差连接），即 $y = x + \text{SignalModule}(x)$。 |
