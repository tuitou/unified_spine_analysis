# 将验证集 MAE 降至 2° 以下

## 已做改动

1. **早停 + 最佳 checkpoint**：按验证 MAE 保存最佳模型，训练结束加载最佳参数再保存。
2. **学习率**：Warmup 5 轮 + 余弦退火至 1e-6，更稳、后期更细调。
3. **Cobb 损失**：Huber delta 设为 2.0，小误差惩罚更重，利于压 MAE。
4. **去噪权重**：recon_weight=0.02，弱化去噪、突出 Cobb 回归。
5. **数据增强**：点云抖动、旋转 ±15°、缩放 0.9–1.1、小平移，增强泛化。
6. **Cobb 头**：模型内 Cobb 回归头加深（256→256→128→1），提升回归能力。
7. **目标 MAE**：支持 --target_mae 2.0，达到即停。

## 推荐命令（目标 MAE ≤ 2°）

```bash
# 1. 生成真实标签列表
python build_real_label_list.py --data_root "/path/to/spine data"

# 2. 使用真实标签训练，目标验证 MAE ≤ 2°
CUDA_VISIBLE_DEVICES=0 python -u quick_train.py \
  --data_root "/path/to/spine data" \
  --train_list datalists/train_real_labels.json \
  --val_list datalists/val_real_labels.json \
  --num_epochs 200 --patience 50 --target_mae 2.0 \
  --batch_size 8 --lr 2e-4
```

## 若难以到 2°

当前约 72 训练/16 验证，样本少时验证 MAE 易卡在 4°–5°。要稳定 <2°，建议至少 200+ 条带真实 Cobb 的样本：扩充 数据对应规则 与点云匹配，或合并其他站点数据。

## 查看验证 MAE

```bash
python scripts/parse_val_mae.py train_real_log.txt
```
