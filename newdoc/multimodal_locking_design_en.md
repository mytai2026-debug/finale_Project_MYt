# Multimodal (RGB+IR) Reconnaissance Surveillance & Target Locking — Solution and Development Design

## 1. Scope

This document defines the final technical solution and the engineering design for a starborne/airborne reconnaissance surveillance mission focusing on **target locking** (stable tracking) with **RGB + IR** sensors.

- **Primary goal**: stable target lock under platform motion, blur, occlusion, and modality quality fluctuations.
- **Secondary goal**: improve frame-level detection accuracy (especially small objects) to enhance lock reliability.

The final strategy is:

- **B (primary)**: system-level locking pipeline (association + adaptive filtering + lock manager)
- **A (secondary)**: detection/fusion improvements (small-object oriented multimodal fusion and gating)

## 2. Dataset Observations (Workspace)

Based on the current workspace dataset layout:

- RGB images: `datasets/images/{train,val,val2}/xxxx.jpg`
- IR images : `datasets/image/{train,val,val2}/xxxx.jpg`
- Labels    : `datasets/labels/{train,val,val2}/xxxx.txt`

Key properties observed from samples:

- **One-to-one pairing** by identical filename between RGB and IR.
- **Small objects & dense scenes** (typical UAV top-down): labels frequently have normalized `w,h ~ 0.01–0.03`.
- **Frame-level organization** is clear; temporal continuity appears **weak / non-uniform** (may contain near-duplicate viewpoints but not guaranteed fixed-rate sequences).

Implication:

- Strong support for **frame-level detection + multimodal fusion**.
- For **learning-based temporal models**, additional sequence metadata/continuous video is recommended.
- For **system-level lock (track-by-detect)**, strict sequence labels are not mandatory; evaluation can be business-metric driven.

## 3. Target Architecture (System-Level)

### 3.1 ASCII Architecture Diagram (preferred for robust Markdown preview)

```
  RGB Stream  IR Stream
      |         |
      +----[Frame Buffer / Time Align]*
                    |
               [Preprocess]*
                    |
            +-------+--------+
            |                |
      [Quality Estimation]   |
     q_rgb,q_ir,features     |
            |                |
            +-------> [Detector] -------------------+
                     (multimodal YOLO)             |
                                                    v
                                           [Measurement Fusion]
                                           (quality-aware)
                                                    |
                                                    v
                                           [Data Association]
                                           (gating + IoU + emb*)
                                                    |
                                                    v
                                           [Adaptive Filter / IMM]
                                           (R,Q adaptive)
                                                    |
                                                    v
                                           [Lock Manager]
                                           (state machine)
                                                    |
                                                    v
                                           Outputs: lock box/track,
                                           confidence, events, latency

  * optional modules depending on sensor sync / deployment constraints
```

### 3.2 Per-frame Processing Sequence (ASCII, implementation reference)

```
  Timeline (per frame / time step k)
 
  Input: RGB_k, IR_k, meta_k
        |
        v
  (optional)Frame Buffer / Time Align
        |
        v
  QE: Quality Estimation
      q_rgb, q_ir, qe_feats
        |
        v
  DET: Multimodal Detection (single fused head) OR dual-head (RGB/IR)
        |
        v
  (optional)MF: Measurement Fusion / confidence calibration (quality-aware)
        |
        v
  DA: Data Association
      - motion gating
      - IoU / distance costs
      - (optional)appearance embedding
        |
        v
  AF/IMM: Adaptive Filter update
      - adapt R by quality and small-object scale
      - output track state + covariance
        |
        v
  LM: Lock Manager state machine
      - acquire/hold/lost/reacquire/switch
        |
        v
  Output: LockOutput_k (lock box/track/events/confidence)
```

### 3.3 System Modules

- **Frame Buffer / Time Align (optional)**
  - Handles asynchronous sensors, dropped frames, differing frame rates.
  - Can operate with last-value hold and bounded delay.

- **Preprocess (optional)**
  - IR normalization, lightweight denoise / dynamic range stabilization.

- **Quality Estimation (QE)**
  - Computes `q_rgb`, `q_ir` in `[0,1]` and quality features.

- **Detector**
  - Current baseline: Ultralytics-based YOLO with RGB+IR fusion (6-channel input split into two streams + fusion blocks).

- **Measurement Fusion (MF)**
  - Fuses multi-sensor measurements or calibrates confidence.

- **Data Association (DA)**
  - Assign detections to existing tracks using motion gating and matching costs.

- **Adaptive Filter / IMM (AF)**
  - Performs state estimation (position/velocity/size) and smoothing.
  - Adapts measurement noise using quality, target size, blur, occlusion.

- **Lock Manager (LM)**
  - State machine controlling lock acquisition, lock maintenance, loss handling, reacquisition.

## 4. Model Architecture (Detector-Level)

### 4.1 Current Multimodal Detector Concept

- Input `ch=6` (RGB3 + IR3)
- `Multiin` splits to RGB stream and IR stream
- Two-stream backbone extracts features
- Fusion at multiple pyramid levels (P2/P3/P4/P5 depending on YAML)
- YOLO head predicts boxes/scores/classes

### 4.2 Small-Object-Oriented Guidance

Given the dataset characteristics (dense small targets):

- P2/P3 are critical.
- Heavy attention at high resolutions may be costly; favor **lightweight** fusion at P2 and focus heavier fusion at P3/P4.

## 5. Algorithms (Detailed Definitions)

### 5.1 Quality Estimation (QE)

**Purpose**: produce a modality quality score per frame to drive fusion and filtering.

Recommended feature set (fast, classical CV/signal):

- **Blur**: variance of Laplacian (lower means blurrier)
- **Contrast / dynamic range**: histogram spread, local contrast
- **Noise proxy**: high-frequency energy ratio
- **Saturation ratio**: over/under-exposure (RGB) or thermal saturation (IR)

Outputs:

- `q_rgb ∈ [0,1]`, `q_ir ∈ [0,1]`
- `qe_feats`: structured diagnostics for monitoring

### 5.2 Measurement Fusion (MF)

Two deployment modes:

- **Mode 1 (single fused detector output)**
  - Detector already fuses RGB+IR internally.
  - QE is used mainly for adaptive filtering (`R`) and lock policy.

- **Mode 2 (two detectors / two heads)**
  - Separate RGB and IR measurements (or dual-head outputs).
  - MF fuses boxes/scores using quality-aware weights.

Quality-aware weight:

- `w = q_rgb / (q_rgb + q_ir + ε)`

Examples:

- Score fusion: `s = w*s_rgb + (1-w)*s_ir`
- Box fusion (for matched pairs): `b = w*b_rgb + (1-w)*b_ir`

### 5.3 Data Association (DA)

**Goal**: match detections to tracks.

Recommended layered approach:

- **Motion gating**: restrict candidates by predicted region (Kalman gate)
- **Geometric cost**: IoU / center distance
- **Appearance cost (optional)**: cosine distance of embeddings

Cost example:

- `C = α*(1-IoU) + β*Mahalanobis + γ*(1-cos_sim)`

### 5.4 Adaptive Filtering / IMM (AF)

State vector suggestion:

- `x = [cx, cy, vx, vy, w, h, vw, vh]`

Key innovation: **adaptive measurement noise** `R`:

- Smaller targets and lower quality → larger `R`.

Example scaling:

- `R = R0 * (k_q/(q+ε)) * k_a*(1/(area_norm+ε))`

IMM (optional) for maneuvering platform/targets:

- CV (constant velocity)
- CA (constant acceleration)
- Scale-change model

### 5.5 Lock Manager (LM)

State machine:

- `SEARCH` → `CANDIDATE` → `LOCKED` → (`LOST` ↔ `REACQUIRE`) → `LOCKED`

Core parameters:

- `N_confirm`: confirmation frames
- `T_hold`: max hold time without measurement
- `gate_expand_rate`: when lost, expand gating progressively
- `switch_penalty`: prevent frequent target switching in dense scenes

## 6. Metrics and Evaluation Protocol

### 6.1 Detection Metrics

- mAP50-95
- AP by size bucket (small/medium/large)
- false alarm / miss rate per scene slice (day/night, blur, dense)

### 6.2 Locking Metrics (Business-Oriented)

Even without sequence ground-truth, define measurable KPIs:

- **Lock retention ratio**: average time locked / total time target present
- **Lock break frequency**: breaks per minute
- **Reacquisition time**: time from loss to re-lock
- **Wrong-lock rate**: lock on incorrect target / drift events
- **Jitter**: variance of center and size
- **End-to-end latency**: ms per frame

## 7. Development Plan (Milestones)

### M1 — Locking MVP (no training changes)

- Integrate detector output with association + filtering + lock manager.
- Produce qualitative videos and KPI dashboard.

### M2 — Quality-aware adaptive filtering

- Implement QE and drive `R` adaptation + lock policy adaptation.
- Verify improvements in night/blur/dense cases.

### M3 — Detector-side improvements (small-object + efficient fusion)

- Reduce cost and stabilize P2 fusion.
- Explore one-way cross-attn / reduced sampling points.

## 8. Interfaces (Engineering)

### 8.1 Data Structures

#### 8.1.1 FrameInput

| Field | Type | Unit/Range | Required | Notes |
| --- | --- | --- | --- | --- |
| `frame_id` | int/str | - | Yes | Frame index or filename key |
| `timestamp` | float | s | No | Timestamp (optional; frame index can substitute) |
| `sensor_id` | str | - | No | Sensor source tag (rgb/ir/fused) |
| `sync_group_id` | str | - | No | Group id for async alignment |
| `rgb` | ndarray(H,W,3) | uint8/float | Yes | RGB image (define BGR/RGB convention) |
| `ir` | ndarray(H,W) or (H,W,3) | uint8/float | No | IR image; if missing use hold-last or down-weight |
| `meta` | dict | - | No | Platform pose/focal/altitude etc. if available |

#### 8.1.2 DetectionResult

| Field | Type | Unit/Range | Required | Notes |
| --- | --- | --- | --- | --- |
| `bbox_xyxy` | ndarray(N,4) | pixel | Yes | `[x1,y1,x2,y2]` in image coordinates |
| `score` | ndarray(N,) | [0,1] | Yes | Confidence (recommend calibration later) |
| `class_id` | ndarray(N,) | int | Yes | Class id |
| `embedding` | ndarray(N,D) | - | No | Appearance vector for dense association |
| `source` | str | - | No | `rgb/ir/fused` for debugging and fusion policy |

#### 8.1.3 TrackState

| Field | Type | Unit/Range | Required | Notes |
| --- | --- | --- | --- | --- |
| `track_id` | int | - | Yes | Track id |
| `state_vector` | ndarray(M,) | pixel/pixel·frame | Yes | Suggested: `[cx,cy,vx,vy,w,h,vw,vh]` |
| `covariance` | ndarray(M,M) | - | Yes | State covariance |
| `age` | int | frame | Yes | Track age in frames |
| `time_since_update` | int | frame | Yes | Frames since last measurement update |
| `class_id` | int | - | No | Track class (usually inherited from measurement) |

#### 8.1.4 LockOutput

| Field | Type | Unit/Range | Required | Notes |
| --- | --- | --- | --- | --- |
| `lock_state` | str | enum | Yes | `SEARCH/CANDIDATE/LOCKED/LOST/REACQUIRE` |
| `primary_track_id` | int | - | No | Locked track id (nullable when unlocked) |
| `bbox_xyxy` | list/ndarray(4) | pixel | No | Lock box (can be predicted by filter) |
| `confidence` | float | [0,1] | No | Lock confidence (quality + stability) |
| `events` | list[str] | - | No | `LOCK_ACQUIRED/LOCK_LOST/REACQUIRED/SWITCHED/...` |

### 8.2 Error Handling

- Missing IR for an RGB frame: allow hold-last or degrade weights.
- Quality score outliers: clamp, log diagnostics.

### 8.3 Default Parameter Table (recommended starting values)

#### 8.3.1 QE (Quality Estimation)

| Parameter | Default | Notes |
| --- | --- | --- |
| `qe.blur_method` | `lap_var` | Blur score by Laplacian variance |
| `qe.blur_norm_clip` | `[p05,p95]` | Quantile clipping for robust normalization |
| `qe.contrast_method` | `hist_spread` | Contrast / dynamic range proxy |
| `qe.noise_method` | `hf_energy_ratio` | Noise proxy via high-frequency energy ratio |
| `qe.q_clamp` | `[0.05, 0.95]` | Clamp quality to avoid extremes |

#### 8.3.2 MF (Measurement Fusion / Calibration)

| Parameter | Default | Notes |
| --- | --- | --- |
| `mf.enabled` | `false` | For single fused-head detector, start with MF disabled |
| `mf.weight_eps` | `1e-6` | Stabilizer for `w=q_rgb/(q_rgb+q_ir+eps)` |
| `mf.match_iou` | `0.5` | IoU threshold to match RGB/IR measurements for fusion |

#### 8.3.3 DA (Data Association)

| Parameter | Default | Notes |
| --- | --- | --- |
| `da.gate_sigma` | `3.0` | Sigma multiplier for Kalman gating |
| `da.iou_threshold` | `0.1` | Minimal IoU (can be lower for tiny objects) |
| `da.cost_alpha` | `1.0` | Weight for `1-IoU` |
| `da.cost_beta` | `1.0` | Weight for Mahalanobis distance |
| `da.cost_gamma` | `0.0` | Weight for appearance cost (0 if no embedding) |

#### 8.3.4 AF/IMM (Adaptive Filtering)

| Parameter | Default | Notes |
| --- | --- | --- |
| `af.state_model` | `CV+scale` | Constant-velocity + scale dynamics |
| `af.r0_pos` | `4.0` | Base measurement noise for position (px^2) |
| `af.r0_size` | `9.0` | Base measurement noise for size (px^2) |
| `af.q0_vel` | `1.0` | Base process noise for velocity |
| `af.adapt_kq` | `1.0` | Quality scaling for R |
| `af.adapt_ka` | `1.0` | Area(small-object) scaling for R |
| `af.area_min_norm` | `1e-4` | Min normalized area to avoid division by zero |
| `imm.enabled` | `false` | Start with IMM disabled |

#### 8.3.5 LM (Lock Manager)

| Parameter | Default | Notes |
| --- | --- | --- |
| `lm.n_confirm` | `3` | Confirm hits before entering LOCKED |
| `lm.t_hold` | `10` | Max frames to hold without measurement |
| `lm.gate_expand_rate` | `1.25` | Expand gating during LOST/REACQUIRE |
| `lm.switch_penalty` | `0.5` | Penalize frequent switching in dense scenes |
| `lm.min_lock_conf` | `0.4` | Minimum lock confidence to enter LOCKED |

## 9. Appendix: Model Config References (Workspace)

- Example multimodal training entry: `train.py`
- Example inference entry: `predict.py`
- Multimodal modules:
  - `ultralytics/nn/AddModules/TAEBlock.py`
  - `ultralytics/nn/AddModules/AlignmentCAT.py`
  - `ultralytics/nn/AddModules/multimodal.py`
- Example multimodal YAML:
  - `improve_multimodal/yolo11/mid-p2-G1-TAE.yaml`
