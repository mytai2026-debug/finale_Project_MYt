# “深度学习+信号处理”融合增强技术方案 (Deep Signal-Vision Hybrid Scheme)

**版本**：1.0
**日期**：2026-02-26
**状态**：拟定中
**核心理念**：从“固定数学变换”进阶为“**可微信号处理 (Differentiable Signal Processing)**”。不强制使用固定的小波或傅里叶变换参数，而是让神经网络在信号处理的数学框架下，**自主学习**最适合航拍小目标的频域滤波器和波形基。

术语约定：后续讨论中的“原方案/本方案”统一指代本文档所定义的 Deep Signal-Vision Hybrid Scheme；“现有项目方案/基线”指当前工程中已有的 YOLO11 多模态融合结构与配置（如 `improve_multimodal/yolo11/*.yaml`）。

---

## 1. 可行性分析：为什么选择“深度+信号”？

传统的 YOLO 是纯空域（Spatial Domain）网络，而传统的信号处理是纯频域（Frequency Domain）数学工具。将两者结合（Deep Signal Processing）在学术界和工业界已被证明可行且高效，特别适合本项目的航拍场景：

| 维度 | 纯深度学习 (YOLO) | 固定信号处理 (DWT/FFT) | **深度信号融合 (Proposed)** |
| :--- | :--- | :--- | :--- |
| **特征提取** | 依靠大量数据“死记硬背”纹理特征。 | 依靠人工设计的滤波器（如 Haar 小波），泛化性差。 | **可学习的频域滤波**：网络自动学习“什么样的频率是目标，什么样的频率是杂波”。 |
| **全局感受野** | 依靠堆叠深层卷积，低层感受野小，易丢目标。 | FFT 天然具有全局感受野，但缺乏语义。 | **谱图门控 (Spectral Gating)**：在频域一次性捕捉全局上下文，同时保留语义。 |
| **抗噪能力** | 容易过拟合背景纹理（如树叶）。 | 可以滤除高频噪声，但可能误伤小目标。 | **软阈值去噪 (Soft-Thresholding)**：网络动态学习去噪阈值，保留目标信号。 |

**结论**：完全可行。通过将信号处理算子（FFT/DWT）实现为 PyTorch 的 `nn.Module`，它们就变成了**可导层**，可以随 YOLO 一起进行端到端（End-to-End）训练。

---

## 2. 深度信号融合架构设计

我们定义三个核心的可学习模块，分别对应“下采样”、“特征增强”和“模态对齐”。

### 2.1 模块一：可学习小波下采样 (Learnable Wavelet Downsampling, LWD)

**设计痛点**：固定 Haar 小波虽然无损，但对某些特定形状的目标（如非水平/垂直方向的车辆）特征提取不够强。

**技术方案**：
不使用固定的 Haar 矩阵，而是使用**可学习的提升小波方案 (Learnable Lifting Scheme)**。
1.  **Split**：将输入图像 $X$ 切分为偶数行 $X_e$ 和奇数行 $X_o$。
2.  **Predict (预测)**：用一个可学习的小卷积网络 $P$（预测器）来根据偶数行预测奇数行。
    $$ D = X_o - P(X_e) $$
    此时 $D$ (Detail) 包含高频细节（预测误差）。
3.  **Update (更新)**：用另一个可学习的小卷积网络 $U$（更新器）来平滑数据。
    $$ S = X_e + U(D) $$
    此时 $S$ (Smooth) 包含低频近似。
4.  **输出**：$S$ 作为下一层 Feature Map，$D$ 作为高频跳跃连接。

**优势**：保证了信息的无损可逆性（数学上保证），同时 $P$ 和 $U$ 的参数是训练出来的，能自适应地提取航拍车辆的边缘特征。

### 2.2 模块二：频域谱门控单元 (Spectral Gating Unit, SGU)

**设计痛点**：小目标在空域上只是几个像素，但在频域上可能对应特定的高频分量。普通卷积很难抓这种“全局分布的微弱信号”。

**技术方案**：
利用 FFT 实现高效的全局注意力（Global Filter）。
1.  **FFT**：$X_{freq} = \text{FFT2D}(X)$
2.  **Learnable Gating**：
    $$ Y_{freq} = X_{freq} \odot \mathbf{W}_{complex} $$
    其中 $\mathbf{W}_{complex}$ 是一个可学习的复数权重矩阵（参数量很小，与 H, W 无关，通常只学习 Top-K 频率或分块频率）。
3.  **IFFT**：$Y = \text{IFFT2D}(Y_{freq})$

**优势**：这相当于在频域做了一个**自适应带通滤波器**。网络会自动学会“屏蔽”掉城市背景的杂波频率，增强目标的频率。

### 2.3 模块三：复数域相位回归 (Complex Phase Regression, CPR)

**设计痛点**：RGB 和 IR 的物理视差导致“相位不一致”。

**技术方案**：
不强求物理对齐，而是学习一个“相位校正场”。
1.  **提取相位**：$\phi_{rgb}, \phi_{ir} = \text{Angle}(\text{FFT}(X_{rgb})), \text{Angle}(\text{FFT}(X_{ir}))$
2.  **差分学习**：输入 $(\phi_{rgb} - \phi_{ir})$ 进入一个小型的 Complex-Valued CNN。
3.  **校正**：网络输出一个相位偏移量 $\Delta \phi$，施加在 IR 特征上，使其在频域与 RGB 对齐。

---

## 3. 集成与训练策略

### 3.1 渐进式集成路线 (Progressive Integration)

直接把所有模块加上去可能导致训练不收敛。建议分步走：

1.  **Step 1: 静态替换 (Static Replacement)**
    *   先用**固定参数**的 Haar 小波替换 YOLO 下采样。
    *   验证模型是否能跑通，指标不下降即可。
    *   *目的：打通数据流 pipeline。*

2.  **Step 2: 引入可学习参数 (Enable Learning)**
    *   将 Haar 小波改为 **Learnable Lifting (LWD)**。
    *   让网络在训练中微调小波参数。
    *   *目的：提升小目标 Recall。*

3.  **Step 3: 频域增强 (Frequency Enhancement)**
    *   在 Backbone 的深层（P4/P5）加入 **SGU (谱门控)**。
    *   *目的：利用全局信息消除背景误报。*

### 3.2 训练注意事项

*   **初始化**：可学习小波层 $P$ 和 $U$ 必须初始化为近似 Haar 小波的权重，而不是随机初始化。否则训练初期图像会崩坏。
*   **学习率**：信号处理层的参数通常需要较小的学习率（0.1x Base LR），以保持数值稳定性。
*   **数据增强**：频域对旋转非常敏感，建议在训练时慎用大幅度旋转增强，或在旋转后重新对齐频域特征。

---

## 4. 下一步执行计划

1.  **编码 `LearnableWavelet.py`**：实现基于 Lifting Scheme 的下采样模块。
2.  **编码 `SpectralGate.py`**：实现基于 FFT 的轻量级频域滤波层。
3.  **集成测试**：在 `yolov8n.yaml` 中替换一层 Conv，跑通 forward pass。

此方案将使您的算法具有极高的学术创新性（"Differentiable Signal Processing for Aerial Detection"），同时也具有很强的工程实用价值（参数量极少，推理速度快）。

---

## 5. 方案落地核对 (Implementation Audit)

下表用于核对本文档定义的“原方案/本方案”与当前代码实现进展的一致性。

| 模块/步骤 | 方案要求 | 当前实现状态 | 代码/配置位置 |
| :--- | :--- | :--- | :--- |
| Learnable Wavelet Downsampling (LWD) | Learnable Lifting，输出 Smooth/Detail，并可用于后续网络 | **已实现（但主干当前使用 LL 单输出兼容接入）** | `ultralytics/nn/AddModules/Wavelet.py`（`LiftingScheme2D`、`WaveletDownsample`、`WaveletDownsampleLL`） |
| Wavelet 在 Backbone 下采样替换 | 替换早期 stride=2 下采样 | **已实现** | `improve_multimodal/yolo11/mid-p2-G1-TAE.yaml`；`improve_multimodal/yolo11/mid-p2-G1-TAE_sgA.yaml` |
| 高频子带 Skip Connection 接入 Neck | 将 LH/HL/HH 显式注入 FPN (P3/P2) | **主配置已实现**（`mid-p2-G1-TAE.yaml` 使用 `WaveletHighFreq` 接入 P2）；sgA 配置（`mid-p2-G1-TAE_sgA.yaml`）未接入 | `improve_multimodal/yolo11/mid-p2-G1-TAE.yaml`（P2 + HF concat）；sgA 无 HF 分支 |
| Spectral Gating Unit (SGU) | FFT -> learnable complex gating -> IFFT + residual | **已实现** | `ultralytics/nn/AddModules/SpectralGate.py` |
| SGU 放置策略 | 建议 P4/P5（可做对照） | **已实现（A/B 两种 YAML 方案）** | 方案 B：`improve_multimodal/yolo11/mid-p2-G1-TAE.yaml`；方案 A：`improve_multimodal/yolo11/mid-p2-G1-TAE_sgA.yaml` |
| Phase-Consistent Fusion / CPR | 基于相位一致性/相位相关指导跨模态融合 | **已实现（以 PhaseFusion 形式落地）** | `ultralytics/nn/AddModules/PhaseFusion.py`；并在 `ultralytics/nn/tasks.py` 做了通道推断与输入校验 |
| PhaseFusion 集成点 | 在多模态融合节点（优先 P2/P3） | **已实现** | `improve_multimodal/yolo11/mid-p2-G1-TAE.yaml`（P2/P3） |
| 渐进式集成路线 | Step1 静态替换、Step2 enable learning、Step3 SGU | **部分实现**（已完成 Step2/3 的代码与最小验证；训练策略尚未固化为脚本/配置） | 文档策略已存在；工程侧已验证 forward/shape/grad |
| 单元测试/可导性验证 | 模块 shape + gradient + basic forward | **已实现** | `tests/test_signal_modules.py` |
| 可选依赖鲁棒性 | optional deps 不应阻断主库 import | **已处理**（try/except 导入 + parse_model 安全判断） | `ultralytics/nn/AddModules/__init__.py`；`ultralytics/nn/tasks.py` |
| Soft-CFAR Loss | SCR-aware loss reweighting | **未实现** | （待新增 `CFARLoss.py` 与训练 loss 逻辑接入） |
