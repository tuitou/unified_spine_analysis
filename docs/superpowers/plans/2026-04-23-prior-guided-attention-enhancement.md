# Prior-guided Attention 医学先验增强 Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有统一脊柱分析模型中落地 Composite Prior Bias 与先验正则（`L_adj`/`L_order`），并完成可复现实验开关与消融入口。

**Architecture:** 在 `TransformerEncoderBlock` 内增量扩展注意力 bias，保持现有编码器接口稳定；在 `UnifiedSpineAnalysisModel.forward()` 计算先验正则并输出到 `outputs`；在 `UnifiedSpineLoss` 统一聚合新正则，训练脚本通过 CLI 参数开关控制。该方案不改数据标注协议，优先确保低风险可回退。

**Tech Stack:** Python, PyTorch, argparse, 项目现有训练脚本与配置系统

---

## Chunk 1: 模型侧复合先验偏置

### Task 1: 为 `TransformerEncoderBlock` 增加 Composite Prior Bias

**Files:**
- Modify: `unified_spine_analysis/models/unified_model.py`
- Test: `unified_spine_analysis/tests/test_prior_attention.py`

- [ ] **Step 1: 写失败测试（bias 构造与形状）**

```python
def test_composite_prior_bias_shape():
    block = TransformerEncoderBlock(embed_dim=64, num_heads=4)
    y_rel = torch.rand(2, 17)  # B=2, L=17
    bias = block.build_composite_prior_bias(y_rel)
    assert bias.shape == (2 * 4, 17, 17)
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest unified_spine_analysis/tests/test_prior_attention.py::test_composite_prior_bias_shape -v`  
Expected: FAIL，提示 `build_composite_prior_bias` 不存在。

- [ ] **Step 3: 最小实现通过测试**

```python
def build_composite_prior_bias(self, y_rel_seq):
    # B_dist + B_adj + B_cls (additive mask)
    ...
```

- [ ] **Step 4: 重跑测试并确认通过**

Run: `pytest unified_spine_analysis/tests/test_prior_attention.py::test_composite_prior_bias_shape -v`  
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add unified_spine_analysis/models/unified_model.py unified_spine_analysis/tests/test_prior_attention.py
git commit -m "feat: add composite prior bias in transformer attention"
```

### Task 2: 将复合先验接入注意力前向路径

**Files:**
- Modify: `unified_spine_analysis/models/unified_model.py`
- Test: `unified_spine_analysis/tests/test_prior_attention.py`

- [ ] **Step 1: 写失败测试（先验开关行为）**

```python
def test_attention_forward_with_composite_prior_flag():
    block = TransformerEncoderBlock(embed_dim=64, num_heads=4, use_composite_prior=True)
    x = torch.randn(2, 17, 64)
    y_rel = torch.linspace(0, 1, 17).repeat(2, 1)
    out = block(x, y_rel_seq=y_rel)
    assert out.shape == x.shape
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest unified_spine_analysis/tests/test_prior_attention.py::test_attention_forward_with_composite_prior_flag -v`  
Expected: FAIL，提示构造参数或前向逻辑缺失。

- [ ] **Step 3: 最小实现通过测试**

```python
if self.use_composite_prior and y_rel_seq is not None:
    attn_mask = self.build_composite_prior_bias(y_rel_seq)
```

- [ ] **Step 4: 重跑测试并确认通过**

Run: `pytest unified_spine_analysis/tests/test_prior_attention.py::test_attention_forward_with_composite_prior_flag -v`  
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add unified_spine_analysis/models/unified_model.py unified_spine_analysis/tests/test_prior_attention.py
git commit -m "feat: wire composite prior bias into attention forward path"
```

---

## Chunk 2: 训练侧先验正则输出

### Task 3: 在模型前向中计算并输出 `prior_reg`

**Files:**
- Modify: `unified_spine_analysis/models/unified_model.py`
- Test: `unified_spine_analysis/tests/test_prior_regularization.py`

- [ ] **Step 1: 写失败测试（训练态输出先验正则）**

```python
def test_model_outputs_prior_regularization_in_training():
    model = UnifiedSpineAnalysisModel({"use_prior_regularization": True})
    pts = torch.randn(2, 256, 3)
    out = model(pts, clean_pts=pts, training=True)
    assert "prior_reg" in out
    assert "adj_loss" in out["prior_reg"] and "order_loss" in out["prior_reg"]
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest unified_spine_analysis/tests/test_prior_regularization.py::test_model_outputs_prior_regularization_in_training -v`  
Expected: FAIL，`prior_reg` 不存在。

- [ ] **Step 3: 最小实现通过测试**

```python
outputs["prior_reg"] = {
    "adj_loss": adj_loss,
    "order_loss": order_loss,
}
```

- [ ] **Step 4: 重跑测试并确认通过**

Run: `pytest unified_spine_analysis/tests/test_prior_regularization.py::test_model_outputs_prior_regularization_in_training -v`  
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add unified_spine_analysis/models/unified_model.py unified_spine_analysis/tests/test_prior_regularization.py
git commit -m "feat: emit prior regularization terms from model forward"
```

---

## Chunk 3: 损失聚合与训练参数

### Task 4: 在统一损失中聚合 `prior_adj_loss` 与 `prior_order_loss`

**Files:**
- Modify: `unified_spine_analysis/losses/unified_loss.py`
- Test: `unified_spine_analysis/tests/test_unified_loss_prior_reg.py`

- [ ] **Step 1: 写失败测试（loss 聚合）**

```python
def test_unified_loss_adds_prior_regularization():
    loss_fn = UnifiedSpineLoss(use_prior_regularization=True, prior_adj_weight=0.05, prior_order_weight=0.03)
    outputs = {"cobb_angle": torch.zeros(2, 1), "prior_reg": {"adj_loss": torch.tensor(1.0), "order_loss": torch.tensor(2.0)}}
    targets = {"cobb_angle": torch.zeros(2, 1)}
    loss_dict = loss_fn(outputs, targets)
    assert "prior_adj_loss" in loss_dict and "prior_order_loss" in loss_dict
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest unified_spine_analysis/tests/test_unified_loss_prior_reg.py::test_unified_loss_adds_prior_regularization -v`  
Expected: FAIL，`UnifiedSpineLoss` 暂不支持该配置/字段。

- [ ] **Step 3: 最小实现通过测试**

```python
if self.use_prior_regularization and "prior_reg" in outputs:
    ...
    total_loss = total_loss + self.prior_adj_weight * adj_loss + self.prior_order_weight * order_loss
```

- [ ] **Step 4: 重跑测试并确认通过**

Run: `pytest unified_spine_analysis/tests/test_unified_loss_prior_reg.py::test_unified_loss_adds_prior_regularization -v`  
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add unified_spine_analysis/losses/unified_loss.py unified_spine_analysis/tests/test_unified_loss_prior_reg.py
git commit -m "feat: add prior regularization aggregation into unified loss"
```

### Task 5: 为训练脚本与配置文件增加先验开关参数

**Files:**
- Modify: `unified_spine_analysis/train.py`
- Modify: `unified_spine_analysis/quick_train.py`
- Modify: `unified_spine_analysis/configs/default_config.yaml`
- Test: `unified_spine_analysis/tests/test_cli_prior_flags.py`

- [ ] **Step 1: 写失败测试（CLI 参数可解析）**

```python
def test_train_parser_accepts_prior_flags():
    parser = build_parser()
    args = parser.parse_args(["--use_composite_prior", "--use_prior_regularization"])
    assert args.use_composite_prior is True
    assert args.use_prior_regularization is True
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest unified_spine_analysis/tests/test_cli_prior_flags.py::test_train_parser_accepts_prior_flags -v`  
Expected: FAIL，未知参数。

- [ ] **Step 3: 最小实现通过测试**

```python
parser.add_argument("--use_composite_prior", action="store_true")
parser.add_argument("--prior_adj_k", type=int, default=2)
...
parser.add_argument("--use_prior_regularization", action="store_true")
```

- [ ] **Step 4: 重跑测试并确认通过**

Run: `pytest unified_spine_analysis/tests/test_cli_prior_flags.py::test_train_parser_accepts_prior_flags -v`  
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add unified_spine_analysis/train.py unified_spine_analysis/quick_train.py unified_spine_analysis/configs/default_config.yaml unified_spine_analysis/tests/test_cli_prior_flags.py
git commit -m "feat: expose prior-guided enhancement flags in training configs"
```

---

## Chunk 4: 消融入口与回归验证

### Task 6: 在消融脚本中增加 Prior 增强对比变体

**Files:**
- Modify: `unified_spine_analysis/ablation_run.py`
- Test: `unified_spine_analysis/tests/test_ablation_variants_prior.py`

- [ ] **Step 1: 写失败测试（变体注册）**

```python
def test_ablation_variants_include_prior_options():
    names = [v[0] for v in VARIANTS]
    assert "M6 +CompositePrior" in names
    assert "M7 +CompositePrior+PriorReg" in names
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest unified_spine_analysis/tests/test_ablation_variants_prior.py::test_ablation_variants_include_prior_options -v`  
Expected: FAIL，未注册新变体。

- [ ] **Step 3: 最小实现通过测试**

```python
VARIANTS.append(("M6 +CompositePrior", ...))
VARIANTS.append(("M7 +CompositePrior+PriorReg", ...))
```

- [ ] **Step 4: 重跑测试并确认通过**

Run: `pytest unified_spine_analysis/tests/test_ablation_variants_prior.py::test_ablation_variants_include_prior_options -v`  
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add unified_spine_analysis/ablation_run.py unified_spine_analysis/tests/test_ablation_variants_prior.py
git commit -m "feat: add ablation variants for prior-guided enhancement"
```

### Task 7: 端到端冒烟与回归检查

**Files:**
- Modify: `unified_spine_analysis/README.md`（如需补参数说明）
- Test: `unified_spine_analysis/tests/test_smoke_prior_pipeline.py`

- [ ] **Step 1: 写失败测试（最小前向链路）**

```python
def test_smoke_prior_pipeline_forward():
    model = create_unified_model({
        "use_composite_prior": True,
        "use_prior_regularization": True
    })
    pts = torch.randn(1, 256, 3)
    out = model(pts, clean_pts=pts, training=True)
    assert "cobb_angle" in out and "prior_reg" in out
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest unified_spine_analysis/tests/test_smoke_prior_pipeline.py::test_smoke_prior_pipeline_forward -v`  
Expected: FAIL（若链路缺字段或参数未透传）。

- [ ] **Step 3: 最小实现通过测试并补文档**

```python
# 以最小改动修复链路字段透传
```

- [ ] **Step 4: 运行最小回归集**

Run: `pytest unified_spine_analysis/tests/test_prior_attention.py unified_spine_analysis/tests/test_prior_regularization.py unified_spine_analysis/tests/test_unified_loss_prior_reg.py -v`  
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add unified_spine_analysis/README.md unified_spine_analysis/tests/test_smoke_prior_pipeline.py
git commit -m "test/docs: add smoke validation and docs for prior-guided pipeline"
```

---

## 执行前检查

- [ ] 确认所有新增参数默认关闭或保守，确保老实验命令可复现。
- [ ] 确认 `use_composite_prior=False` 时行为与现版本一致。
- [ ] 确认 `use_prior_regularization=False` 时 `UnifiedSpineLoss` 不引入新增项。

## 完成定义（Definition of Done）

- [ ] 复合先验 bias、`L_adj`、`L_order` 全部可开关。
- [ ] `train.py`、`quick_train.py`、`default_config.yaml` 参数一致。
- [ ] 新增消融变体可运行并输出指标。
- [ ] 单元测试与冒烟测试通过。
- [ ] 关键指标可生成 E0-E3 对比表（至少单 seed + 多 seed 两组）。

