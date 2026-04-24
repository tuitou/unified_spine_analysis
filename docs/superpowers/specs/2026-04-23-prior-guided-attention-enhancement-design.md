# Prior-guided Attention 医学先验增强设计

**日期**: 2026-04-23  
**项目**: `dev-unified_spine_analysis/unified_spine_analysis`  
**目标模块**: `Prior-guided Transformer`（Stage 2）  
**范围**: 结构增强 + 训练约束（方案 2）

---

## 1. 背景与目标

当前模型已实现基于纵向相对位置的注意力先验（`-alpha * (y_i - y_j)^2`），但该先验表达能力偏弱，尚未充分编码脊柱解剖中的邻接连续性与顺序一致性。

本设计目标是在不破坏现有训练/推理主干的前提下，增强 Prior-guided Attention 的医学先验表达，并通过配套正则项提升鲁棒性与可解释性：

1. 将单一距离先验升级为复合先验偏置（Composite Prior Bias）
2. 引入邻接一致性正则（Adjacency Consistency Loss）
3. 引入顺序单调正则（Order Monotonicity Loss）
4. 保持开关化设计，支持一键回退和消融

---

## 2. 架构评审结论（Architecture Review）

### 2.1 Architecture summary

- `models/unified_model.py` 已承担 Stage 1-3 的主流程，包含去噪、编码器、多任务头与部分几何约束。
- `losses/unified_loss.py` 已形成统一损失聚合点，适合挂载新正则项而不改动训练循环主逻辑。
- `train.py` 与 `quick_train.py` 分别覆盖标准训练和快速迭代训练，适合新增同构参数开关。

### 2.2 Problems detected

- 先验注意力仅依赖纵向距离，缺少显式邻接拓扑偏置。
- 训练目标没有直接约束 token 邻接平滑与顺序一致性。
- 先验相关实验开关不完整，消融对比不够系统。

### 2.3 Suggested structure

- 在 `TransformerEncoderBlock` 内新增复合注意力偏置构造器，不新增跨模块依赖。
- 在 `UnifiedSpineAnalysisModel.forward()` 内计算并输出先验正则项（训练态）。
- 在 `UnifiedSpineLoss` 统一聚合新正则，保持损失入口单一。

### 2.4 Implementation recommendation

- 采用最小侵入式演进：保留现有 `y_relative` 机制，增量引入 `B_adj` 与 `L_adj/L_order`。
- 全部改动使用显式配置开关，默认值保守，确保历史实验可复现。

---

## 3. 方案定义（确认版）

### 3.1 Composite Prior Bias（结构侧）

在注意力 logits 上叠加复合偏置：

`B_prior = w_dist * B_dist + w_adj * B_adj + w_cls * B_cls`

- `B_dist`: 纵向距离偏置（保留现有机制）
- `B_adj`: 邻接先验偏置（序列邻近 token 额外增强）
- `B_cls`: CLS 相关偏置（避免全局 token 被过度局部化）
- `w_dist, w_adj, w_cls`: 可学习参数或配置初始化

新增核心配置：

- `use_composite_prior: bool`
- `prior_adj_k: int`（邻接带宽）
- `prior_w_dist: float`
- `prior_w_adj: float`
- `prior_w_cls: float`

### 3.2 Adjacency Consistency Loss（训练侧）

约束相邻 patch token 特征平滑变化：

`L_adj = mean(||f_i - f_{i+1}||_2^2)`

用途：强化局部解剖连续性，抑制噪声引起的邻接不稳定。

### 3.3 Order Monotonicity Loss（训练侧）

基于 patch center 纵向坐标，惩罚顺序反转：

`L_order = mean(relu(y_i - y_{i+1} + margin))`

用途：强化脊柱上-下方向的序列一致性。

### 3.4 总损失

`L_total_new = L_total_existing + lambda_adj * L_adj + lambda_order * L_order`

推荐默认值：

- `lambda_adj = 0.05`
- `lambda_order = 0.03`
- `margin = 0.0`

---

## 4. 代码改动边界

### 4.1 `models/unified_model.py`

1. `TransformerEncoderBlock`
   - 增加复合先验偏置构造逻辑
   - 注意力中支持 `B_dist/B_adj/B_cls` 组合
2. `PointDifEncoder.forward()`
   - 输出可用于正则项的中间信息（如 patch token 或 center）
3. `UnifiedSpineAnalysisModel.forward()`
   - 在训练态输出 `prior_reg`（`adj_loss`, `order_loss`）
   - 仅在 `use_prior_regularization` 开启时计算

### 4.2 `losses/unified_loss.py`

- 在统一损失中挂载：
  - `prior_adj_loss`
  - `prior_order_loss`
- 支持配置：
  - `use_prior_regularization`
  - `prior_adj_weight`
  - `prior_order_weight`

### 4.3 `train.py` / `quick_train.py`

- 增加 CLI 参数并传递到模型与损失构建：
  - `--use_composite_prior`
  - `--prior_adj_k`
  - `--prior_w_dist --prior_w_adj --prior_w_cls`
  - `--use_prior_regularization`
  - `--prior_adj_weight --prior_order_weight`

### 4.4 `configs/default_config.yaml`

- 增加上述配置默认值，保证脚本和配置入口一致。

### 4.5 `ablation_run.py`

- 增加 Prior 增强相关消融开关：
  - 基础先验 vs 复合先验
  - 是否叠加 `L_adj` / `L_order`

---

## 5. 实验与验收

### 5.1 消融矩阵

- `E0`: Baseline（现有 y-distance prior）
- `E1`: Composite Prior only
- `E2`: Composite Prior + `L_adj`
- `E3`: Composite Prior + `L_adj + L_order`
- `E4`: `w_adj/w_order` 超参扫描

### 5.2 主指标

- Cobb: `MAE`, `RMSE`
- 端椎检测: `det_acc`
- 关键点/中心线: `L2` 误差（或 PCK）
- 置信度一致性: `|error|` 与 `uncertainty` 的相关性

### 5.3 验收标准

1. 训练稳定，无 NaN，收敛曲线正常
2. 完整方案（`E3`）在多 seed 下对基线有稳定正收益
3. 先验可解释图与消融结果形成闭环

---

## 6. 风险与回退

- 若 `L_order` 过强导致收敛变慢：降低 `prior_order_weight` 或延迟启用
- 若复合 bias 过强抑制全局信息：降低 `prior_w_adj`，保留 `prior_w_cls`
- 保持全部开关化，支持一键回退至当前稳定版本

---

## 7. 非目标（当前阶段不做）

- 不引入新的数据标注体系（如新增人工椎体标注）
- 不进行大规模模型重构或拆文件
- 不在本阶段引入跨层动态先验课程学习

