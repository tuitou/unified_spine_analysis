# Stage1-Stage3 深化增强设计（几何深耦合 + 任务级不确定性校准）

**日期**: 2026-04-23  
**项目**: `dev-unified_spine_analysis/unified_spine_analysis`  
**目标**: 完成 Stage1 约束深耦合化与 Stage3 每任务不确定性校准，并输出融合 Cobb

---

## 1. 目标与范围

本次增强聚焦两点：

1. **Stage1 深耦合化**  
   将几何先验从“外部损失约束”为主，升级为“Flow 内部条件参与变换 + 外部约束”双路径。

2. **Stage3 任务级校准与融合 Cobb**  
   对 Cobb/端椎/keypoint/centerline 四任务分别进行不确定性校准，并以校准置信度融合输出 `cobb_angle_fused` 作为最终 Cobb。

非目标：

- 不新增人工标注协议；
- 不重写数据集结构；
- 不拆分大规模文件结构。

---

## 2. 架构方案

### 2.1 Stage1 深耦合（Flow 内部）

- 在 Flow 的 coupling 变换中引入 `geom_cond` 条件输入。
- `geom_cond` 来自脊柱几何描述符（`y_relative`, `curvature`, `continuity`）。
- 每层 flow 变换显式使用几何条件，提升结构先验内生性。

双重约束：

- `L_geo_inner`: Stage1 层内几何一致性损失（新）
- `L_geo_outer`: 现有点级几何损失（保留）

### 2.2 Stage3 任务级校准 + 融合输出

- 四任务输出各自不确定性与校准不确定性：
  - `uncertainty_cobb_cal`
  - `uncertainty_vertebrae_cal`
  - `uncertainty_keypoint_cal`
  - `uncertainty_centerline_cal`
- 将校准后置信度输入融合模块，输出 `cobb_angle_fused`。
- 最终输出通过开关控制：
  - `use_fused_cobb_as_final=True` 时 `cobb_angle_final = cobb_angle_fused`
  - 否则保持原始 `cobb_angle`

---

## 3. 损失定义

总损失：

`L_total = L_existing + lambda_gi * L_geo_inner + lambda_cal * L_calibration + lambda_fuse * L_fused_cobb`

其中：

- `L_geo_inner`：Flow 层内几何耦合一致性损失
- `L_calibration`：多任务不确定性校准项（每任务可见）
- `L_fused_cobb`：融合 Cobb 与真值监督项

推荐初值：

- `lambda_gi = 0.02`
- `lambda_cal = 0.03`
- `lambda_fuse = 0.5`

---

## 4. 代码改动边界

- `models/unified_model.py`
  - Flow 条件输入与几何耦合
  - 多任务校准输出与融合 Cobb 输出
  - 增加 `cobb_angle_final`
- `losses/unified_loss.py`
  - 聚合 `geometry_inner_loss`, `calibration_loss`, `cobb_fused_loss`
- `train.py` / `quick_train.py`
  - 新增开关与权重参数
- `inference.py`
  - 支持 `cobb_angle_final` 作为主输出
- `configs/default_config.yaml`
  - 增加默认配置
- `ablation_run.py`
  - 新增 Stage1/Stage3 组合消融

---

## 5. 验收标准

1. Stage1：几何条件进入 Flow 内部，非旁路；
2. Stage3：四任务校准与 `cobb_angle_fused` 可训练可输出；
3. 推理可切换 `cobb_angle_final` 输出策略；
4. 至少产出 Baseline / +Stage1 / +Stage3 / +Full 四组结果。

