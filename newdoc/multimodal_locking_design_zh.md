# 多模态（RGB+IR）侦察监视与目标锁定——方案与开发设计

## 1. 范围与目标

本文档给出面向**星载/机载**侦察监视任务的最终技术方案与工程开发设计，目标是利用 **RGB + IR** 多传感器实现**目标锁定（稳定跟踪）**。

- **主要目标**：在平台运动、模糊、遮挡、以及模态质量波动条件下，实现稳定目标锁定。
- **次要目标**：提升帧级检测精度（尤其小目标），从而提高锁定可靠性。

最终策略为：

- **B（主线）**：系统级锁定链路（关联 + 自适应滤波 + 锁定管理）
- **A（辅线）**：检测/融合增强（面向小目标的多模态融合与门控）

## 2. 数据集观察（工作区实证）

根据当前工作区的数据集组织结构：

- RGB 图像：`datasets/images/{train,val,val2}/xxxx.jpg`
- IR 图像 ：`datasets/image/{train,val,val2}/xxxx.jpg`
- 标签    ：`datasets/labels/{train,val,val2}/xxxx.txt`

从抽样样本可观察到：

- **RGB/IR 同名一一对应配对**。
- **小目标 + 密集场景**特征明显（典型航拍俯视）：标注框归一化宽高常见 `w,h ~ 0.01–0.03`。
- 数据组织为**帧级**较清晰；时间连续性呈现**弱连续 / 非均匀采样**（同一地点可能多张相似帧，但不保证固定帧率/严格序列索引）。

含义：

- 对 **帧级检测 + 多模态融合** 有强支撑。
- 若要做**学习型时序模型**（端到端视频网络），建议补充序列元数据或连续视频。
- 对于 **系统级锁定（track-by-detect）**，不一定需要严格序列标注；可采用业务KPI驱动的评估。

## 3. 目标架构（系统级）

### 3.1 ASCII 架构图（推荐，Markdown 预览最稳定）

```
  RGB 流     IR 流
    |         |
    +---[帧缓存/时间对齐]*
                 |
            [预处理]*
                 |
          +------+-------+
          |              |
    [质量评估 QE]         |
   q_rgb,q_ir,特征        |
          |              |
          +----> [检测器] ------------------+
                 (多模态YOLO)              |
                                           v
                                  [测量融合 MF]
                                  (质量感知)
                                           |
                                           v
                                  [数据关联 DA]
                                  (门控+IoU+外观*)
                                           |
                                           v
                                  [自适应滤波/IMM]
                                  (R,Q 自适应)
                                           |
                                           v
                                  [锁定管理 LM]
                                  (状态机)
                                           |
                                           v
                                  输出：锁定框/轨迹
                                  置信度/事件/时延

  * 取决于传感器同步情况与部署约束的可选模块
```

### 3.2 每帧处理时序（ASCII 时序图，开发实现参考）

```
  时间轴(每帧/每个时间步 k)
 
  输入: RGB_k, IR_k, meta_k
        |
        v
  (可选)帧缓存/时间对齐
        |
        v
  QE: 质量评估
      q_rgb,q_ir, qe_feats
        |
        v
  DET: 多模态检测(单头融合) 或 双头检测(RGB/IR)
        |
        v
  (可选)MF: 测量融合/置信度校准(质量感知)
        |
        v
  DA: 数据关联
      - 预测门控(gating)
      - IoU/距离代价
      - (可选)外观embedding
        |
        v
  AF/IMM: 自适应滤波更新
      - 根据 q 与小目标尺度自适应 R
      - 输出 track state + covariance
        |
        v
  LM: 锁定管理状态机
      - acquire/hold/lost/reacquire/switch
        |
        v
  输出: LockOutput_k (锁定框/轨迹/事件/置信度)
```

### 3.3 系统模块说明

- **帧缓存/时间对齐（可选）**
  - 处理异步传感器、掉帧、不同帧率。
  - 可采用“保留最近值 + 有界延迟”策略。

- **预处理（可选）**
  - IR 归一化、轻量去噪/动态范围稳定。

- **质量评估 QE（Quality Estimation）**
  - 输出 `q_rgb`、`q_ir ∈ [0,1]` 及质量诊断特征。

- **检测器（Detector）**
  - 当前基线：Ultralytics YOLO 多模态融合（6通道输入切双流 + 多尺度融合模块）。

- **测量融合 MF（Measurement Fusion）**
  - 融合多传感器测量或进行置信度校准。

- **数据关联 DA（Data Association）**
  - 将当前帧检测匹配到历史轨迹（基于运动门控与匹配代价）。

- **自适应滤波/IMM AF（Adaptive Filter / IMM）**
  - 状态估计（位置/速度/尺度）与平滑。
  - 根据质量、目标尺度、模糊、遮挡等自适应测量噪声。

- **锁定管理 LM（Lock Manager）**
  - 锁定获取、维持、丢失处理、再捕获的状态机。

## 4. 模型架构（检测器级）

### 4.1 当前多模态检测器概念

- 输入 `ch=6`（RGB3 + IR3）
- `Multiin` 将输入切为 RGB 分支与 IR 分支
- 双流 backbone 提取多尺度特征
- 在多个金字塔层（P2/P3/P4/P5，具体由 YAML 决定）进行融合
- YOLO head 输出 boxes/scores/classes

### 4.2 面向小目标的结构指导

结合数据集特征（密集小目标）：

- P2/P3 是关键。
- 在高分辨率层使用过重 attention 可能代价过高；建议 P2 采用**轻量融合**，主要的跨模态对齐/融合放在 P3/P4。

## 5. 算法设计（关键细节定义）

### 5.1 质量评估 QE

**目的**：输出每帧每模态质量分，用于融合与滤波自适应。

推荐的快速传统CV/信号特征：

- **模糊度**：Laplacian 方差（越小越模糊）
- **对比度/动态范围**：直方图跨度、局部对比度
- **噪声代理指标**：高频能量占比
- **饱和比例**：过曝/欠曝（RGB）或热饱和（IR）

输出：

- `q_rgb ∈ [0,1]`、`q_ir ∈ [0,1]`
- `qe_feats`：用于监控与诊断的结构化特征

### 5.2 测量融合 MF

两种部署模式：

- **模式1（检测器已做内部融合）**
  - 检测器输出已融合的结果。
  - QE 主要用于滤波自适应（`R`）与锁定策略。

- **模式2（双检测器/双头输出）**
  - 分别得到 RGB 与 IR 的测量（或双头输出）。
  - MF 使用质量感知权重融合 boxes/scores。

质量权重：

- `w = q_rgb / (q_rgb + q_ir + ε)`

示例：

- 置信度融合：`s = w*s_rgb + (1-w)*s_ir`
- 框融合（匹配对）：`b = w*b_rgb + (1-w)*b_ir`

### 5.3 数据关联 DA

**目标**：将检测结果与轨迹匹配。

推荐分层匹配：

- **运动门控**：利用滤波预测门控（Kalman gate）缩小候选
- **几何代价**：IoU / 中心距离
- **外观代价（可选）**：embedding 的余弦距离

代价函数示例：

- `C = α*(1-IoU) + β*Mahalanobis + γ*(1-cos_sim)`

### 5.4 自适应滤波/IMM AF

状态向量建议：

- `x = [cx, cy, vx, vy, w, h, vw, vh]`

关键创新：**测量噪声 `R` 自适应**

- 小目标、质量差 → `R` 更大（更信预测，抑制跳变）。

缩放示例：

- `R = R0 * (k_q/(q+ε)) * k_a*(1/(area_norm+ε))`

IMM（可选）用于平台/目标机动：

- CV（匀速）
- CA（匀加速）
- Scale-change（尺度变化更快）

### 5.5 锁定管理 LM

状态机：

- `SEARCH` → `CANDIDATE` → `LOCKED` →（`LOST` ↔ `REACQUIRE`）→ `LOCKED`

核心参数：

- `N_confirm`：确认帧数
- `T_hold`：最大无测量保持时长
- `gate_expand_rate`：丢失时门控扩大策略
- `switch_penalty`：密集目标下防止频繁误切换

## 6. 指标与评估协议

### 6.1 检测指标（帧级）

- mAP50-95
- 按尺度分桶的 AP（small/medium/large）
- 按场景切片（昼/夜/模糊/密集）的误警与漏警

### 6.2 锁定指标（业务化）

即便没有完整序列GT，也可定义可度量KPI：

- **锁定保持率**：锁定时长 / 目标存在时长
- **断锁频率**：每分钟断锁次数
- **再捕获时间**：从丢失到再锁定耗时
- **误锁率**：锁错/漂移事件比例
- **抖动**：中心点与尺度方差
- **端到端时延**：ms/帧

## 7. 开发计划（里程碑）

### M1 — 锁定 MVP（不改训练）

- 打通：检测输出 → 关联 → 滤波 → 锁定管理。
- 产出可视化视频与 KPI 报表。

### M2 — 质量感知 + 自适应滤波

- 实现 QE，将质量用于 `R` 自适应与锁定策略。
- 验证夜间/模糊/密集场景下稳定性提升。

### M3 — 检测侧改进（小目标 + 高效融合）

- 降低 P2 融合代价并稳定性能。
- 探索单向 cross-attn / 减少采样点等轻量化。

## 8. 工程接口（建议）

### 8.1 数据结构

#### 8.1.1 FrameInput（输入帧）

| 字段 | 类型 | 单位/范围 | 必选 | 说明 |
| --- | --- | --- | --- | --- |
| `frame_id` | int/str | - | 是 | 帧序号或文件名主键 |
| `timestamp` | float | s | 否 | 时间戳（缺省可用帧序号替代） |
| `sensor_id` | str | - | 否 | 传感器来源标识（RGB/IR/融合） |
| `sync_group_id` | str | - | 否 | 同步组ID（用于异步传感器对齐） |
| `rgb` | ndarray(H,W,3) | uint8/float | 是 | RGB 图像（BGR/RGB需统一约定） |
| `ir` | ndarray(H,W) 或 (H,W,3) | uint8/float | 否 | IR 图像（缺失时走 hold-last 或降权） |
| `meta` | dict | - | 否 | 平台姿态/焦距/高度等（若可用） |

#### 8.1.2 DetectionResult（检测测量）

| 字段 | 类型 | 单位/范围 | 必选 | 说明 |
| --- | --- | --- | --- | --- |
| `bbox_xyxy` | ndarray(N,4) | pixel | 是 | `[x1,y1,x2,y2]`，与输入图像同坐标 |
| `score` | ndarray(N,) | [0,1] | 是 | 置信度（建议后续做校准） |
| `class_id` | ndarray(N,) | int | 是 | 类别ID |
| `embedding` | ndarray(N,D) | - | 否 | 外观向量（用于密集目标关联） |
| `source` | str | - | 否 | `rgb/ir/fused`（用于调试与融合策略） |

#### 8.1.3 TrackState（轨迹状态）

| 字段 | 类型 | 单位/范围 | 必选 | 说明 |
| --- | --- | --- | --- | --- |
| `track_id` | int | - | 是 | 轨迹ID |
| `state_vector` | ndarray(M,) | pixel/pixel·frame | 是 | 默认建议 `[cx,cy,vx,vy,w,h,vw,vh]` |
| `covariance` | ndarray(M,M) | - | 是 | 状态协方差 |
| `age` | int | frame | 是 | 轨迹生存帧数 |
| `time_since_update` | int | frame | 是 | 距离上次测量更新的帧数 |
| `class_id` | int | - | 否 | 轨迹类别（多数情况保持与测量一致） |

#### 8.1.4 LockOutput（锁定输出）

| 字段 | 类型 | 单位/范围 | 必选 | 说明 |
| --- | --- | --- | --- | --- |
| `lock_state` | str | 枚举 | 是 | `SEARCH/CANDIDATE/LOCKED/LOST/REACQUIRE` |
| `primary_track_id` | int | - | 否 | 锁定目标轨迹ID（无锁定可为空） |
| `bbox_xyxy` | list/ndarray(4) | pixel | 否 | 锁定框（可用滤波预测框） |
| `confidence` | float | [0,1] | 否 | 锁定置信度（融合质量、稳定性等） |
| `events` | list[str] | - | 否 | `LOCK_ACQUIRED/LOCK_LOST/REACQUIRED/SWITCHED/...` |

### 8.2 异常处理

- RGB 有帧但 IR 缺失：允许 hold-last 或降低 IR 权重。
- 质量分异常：钳制并记录诊断日志。

### 8.3 默认参数表（建议初始值，可按场景调参）

#### 8.3.1 QE（质量评估）

| 参数 | 建议默认值 | 说明 |
| --- | --- | --- |
| `qe.blur_method` | `lap_var` | 模糊度：Laplacian 方差 |
| `qe.blur_norm_clip` | `[p05,p95]` | 用分位数做归一化（避免极值） |
| `qe.contrast_method` | `hist_spread` | 对比度/动态范围 |
| `qe.noise_method` | `hf_energy_ratio` | 噪声代理：高频能量比 |
| `qe.q_clamp` | `[0.05, 0.95]` | 质量分钳制，避免极端不稳定 |

#### 8.3.2 MF（测量融合/校准）

| 参数 | 建议默认值 | 说明 |
| --- | --- | --- |
| `mf.enabled` | `false` | 单头融合模型可先关闭 MF |
| `mf.weight_eps` | `1e-6` | 权重稳定项 `w=q_rgb/(q_rgb+q_ir+eps)` |
| `mf.match_iou` | `0.5` | 双头测量匹配融合的 IoU 阈值 |

#### 8.3.3 DA（数据关联）

| 参数 | 建议默认值 | 说明 |
| --- | --- | --- |
| `da.gate_sigma` | `3.0` | 卡尔曼门控椭圆的 sigma 倍数 |
| `da.iou_threshold` | `0.1` | 最低 IoU 门槛（小目标可偏低） |
| `da.cost_alpha` | `1.0` | `1-IoU` 权重 |
| `da.cost_beta` | `1.0` | Mahalanobis 距离权重 |
| `da.cost_gamma` | `0.0` | 外观代价权重（没 embedding 时为 0） |

#### 8.3.4 AF/IMM（自适应滤波）

| 参数 | 建议默认值 | 说明 |
| --- | --- | --- |
| `af.state_model` | `CV+scale` | 匀速 + 尺度变化的状态模型 |
| `af.r0_pos` | `4.0` | 位置测量噪声基值（像素^2） |
| `af.r0_size` | `9.0` | 尺度测量噪声基值（像素^2） |
| `af.q0_vel` | `1.0` | 过程噪声基值（速度项） |
| `af.adapt_kq` | `1.0` | 质量对 R 的缩放系数 |
| `af.adapt_ka` | `1.0` | 面积(小目标)对 R 的缩放系数 |
| `af.area_min_norm` | `1e-4` | 面积归一化下限，防止除零 |
| `imm.enabled` | `false` | 初期可关闭 IMM |

#### 8.3.5 LM（锁定管理）

| 参数 | 建议默认值 | 说明 |
| --- | --- | --- |
| `lm.n_confirm` | `3` | 连续命中帧数才进入 LOCKED |
| `lm.t_hold` | `10` | 允许丢测量保持的最大帧数 |
| `lm.gate_expand_rate` | `1.25` | LOST/REACQUIRE 时逐步放宽门控 |
| `lm.switch_penalty` | `0.5` | 目标切换惩罚（越大越不易切换） |
| `lm.min_lock_conf` | `0.4` | 进入 LOCKED 的最低锁定置信度 |

## 9. 附录：工作区相关配置与代码位置

- 训练入口：`train.py`
- 推理入口：`predict.py`
- 多模态模块：
  - `ultralytics/nn/AddModules/TAEBlock.py`
  - `ultralytics/nn/AddModules/AlignmentCAT.py`
  - `ultralytics/nn/AddModules/multimodal.py`
- 示例模型 YAML：
  - `improve_multimodal/yolo11/mid-p2-G1-TAE.yaml`
