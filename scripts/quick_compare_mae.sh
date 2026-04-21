#!/bin/bash
# 快速对比 MAE：有不对称约束 vs 无不对称约束（短训 5 epoch，对比三指标）
set -e
cd "$(dirname "$0")/.."
VAL_LIST="datalists/val_real_labels.json"
TRAIN_LIST="datalists/train_real_labels.json"
MAX_TRAIN=40
MAX_VAL=15
EPOCHS=5
PATIENCE=5

echo "========== 1/2 训练：无不对称约束 (--no_asymmetry)，${EPOCHS} epoch =========="
python quick_train.py \
  --train_list "$TRAIN_LIST" --val_list "$VAL_LIST" \
  --max_train $MAX_TRAIN --max_val $MAX_VAL \
  --num_epochs $EPOCHS --patience $PATIENCE \
  --no_asymmetry \
  --save_name quick_model_no_asymmetry

echo ""
echo "========== 2/2 训练：有不对称约束（默认），${EPOCHS} epoch =========="
python quick_train.py \
  --train_list "$TRAIN_LIST" --val_list "$VAL_LIST" \
  --max_train $MAX_TRAIN --max_val $MAX_VAL \
  --num_epochs $EPOCHS --patience $PATIENCE \
  --save_name quick_model_with_asymmetry

echo ""
echo "========== 3/3 对比三指标 MAE =========="
python compare_mae_sources.py \
  --checkpoint quick_model_no_asymmetry.pth quick_model_with_asymmetry.pth \
  --names "无不对称约束" "有不对称约束" \
  --val_list "$VAL_LIST"

echo ""
echo "完成。若「有不对称约束」的 MAE(回归) 或 MAE(融合) 更低，说明不对称约束有效。"
