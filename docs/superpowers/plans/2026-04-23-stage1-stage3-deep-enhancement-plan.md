# Stage1-Stage3 深化增强 Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 完成 Stage1 几何深耦合与 Stage3 每任务不确定性校准，并输出融合 Cobb 作为可选最终结果。

**Architecture:** 在现有模型结构内增量改造：Stage1 在 Flow 内注入几何条件并保留外层几何损失，Stage3 新增校准头和融合 Cobb 头；损失与训练脚本通过开关控制，确保可回退与可消融。

**Tech Stack:** Python, PyTorch, argparse, 项目现有训练与推理脚本

---

## Chunk 1: Stage1 几何深耦合

### Task 1: Flow 层支持几何条件输入

**Files:**
- Modify: `unified_spine_analysis/models/unified_model.py`

- [ ] 在 coupling/flow 结构中增加可选 `geom_cond` 输入。
- [ ] 确保 `geom_cond=None` 时与旧逻辑兼容。
- [ ] 在 `DenoiseFlowBackbone.encode/forward` 计算并传递几何条件。
- [ ] 本地前向冒烟验证：输出维度与旧模型一致。

### Task 2: 产出 Stage1 内部几何损失

**Files:**
- Modify: `unified_spine_analysis/models/unified_model.py`

- [ ] 在 Stage1 输出中增加 `geometry_inner_loss`。
- [ ] 与现有 `geometry_loss`/`geometry_loss_center` 并存，不覆盖。

---

## Chunk 2: Stage3 任务级校准与融合 Cobb

### Task 3: 增加任务级校准输出

**Files:**
- Modify: `unified_spine_analysis/models/unified_model.py`

- [ ] 在多任务头中新增四任务校准不确定性输出。
- [ ] 保留旧字段，避免破坏下游兼容。

### Task 4: 新增融合 Cobb 输出与最终 Cobb 开关

**Files:**
- Modify: `unified_spine_analysis/models/unified_model.py`
- Modify: `unified_spine_analysis/inference.py`

- [ ] 新增 `cobb_angle_fused`。
- [ ] 新增 `cobb_angle_final`（受 `use_fused_cobb_as_final` 控制）。
- [ ] 推理默认读取 `cobb_angle_final`（若存在）。

---

## Chunk 3: 损失与训练参数接入

### Task 5: 统一损失接入新增项

**Files:**
- Modify: `unified_spine_analysis/losses/unified_loss.py`

- [ ] 接入 `geometry_inner_loss`（`geo_inner_weight`）。
- [ ] 接入 `calibration_loss`（`calibration_weight`）。
- [ ] 接入 `cobb_fused_loss`（`fused_cobb_weight`）。

### Task 6: 训练脚本参数与配置接入

**Files:**
- Modify: `unified_spine_analysis/train.py`
- Modify: `unified_spine_analysis/quick_train.py`
- Modify: `unified_spine_analysis/configs/default_config.yaml`

- [ ] 增加 Stage1/Stage3 新开关与权重参数。
- [ ] 参数传入模型与 loss 构建处。
- [ ] 日志输出新增损失项与融合 Cobb 指标。

---

## Chunk 4: 消融与回归

### Task 7: 消融脚本扩展

**Files:**
- Modify: `unified_spine_analysis/ablation_run.py`

- [ ] 增加 `+Stage1InnerGeo`、`+Stage3CalibFusion`、`+Full` 变体。

### Task 8: 最小回归验证

**Files:**
- Modify: `unified_spine_analysis/README.md`（必要时）

- [ ] 运行最小训练前向检查。
- [ ] 运行最小推理检查（`cobb_angle_final` 路径）。
- [ ] 确认旧配置开关关闭时可复现旧行为。

---

## 完成定义

- [ ] Stage1 几何深耦合已生效；
- [ ] Stage3 每任务校准与融合 Cobb 输出可用；
- [ ] 训练/推理/消融脚本已对齐；
- [ ] 新旧路径可切换，且默认行为可控。

