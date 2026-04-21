#!/usr/bin/env python3
"""
从训练日志中解析验证集 MAE，输出最佳及每 epoch 的 Val MAE（方便关注验证集表现）
用法: python scripts/parse_val_mae.py [train_real_log.txt]
"""

import re
import sys
import os

def parse_log(path):
    # 匹配: Epoch  Loss  Train MAE  Val MAE  ...
    # 例如: 49       -1201.1031   4.82        ° 5.41        ° 0.3463
    epoch_pattern = re.compile(r'^\s*(\d+)\s+')
    maes_pattern = re.compile(r'°\s+([\d.]+)')
    epochs = []
    val_maes = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            em = epoch_pattern.match(line)
            maes = maes_pattern.findall(line)
            if em and len(maes) >= 1:
                ep = int(em.group(1))
                # 行格式: ... Train_MAE  ° Val_MAE  ° Recon_Err ...，° 后第一个数是 Val MAE
                val_mae = float(maes[0])
                epochs.append(ep)
                val_maes.append(val_mae)
    return epochs, val_maes

def main():
    log_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(__file__)), 'train_real_log.txt'
    )
    if not os.path.isfile(log_path):
        print(f"文件不存在: {log_path}")
        return
    epochs, val_maes = parse_log(log_path)
    if not val_maes:
        print("未解析到 Val MAE")
        return
    best_idx = min(range(len(val_maes)), key=lambda i: val_maes[i])
    print(f"日志: {log_path}")
    print(f"总 Epoch 数: {len(epochs)}")
    print(f"最佳 验证集 MAE: {val_maes[best_idx]:.2f}° (Epoch {epochs[best_idx]})")
    print(f"验证集 MAE 范围: [{min(val_maes):.2f}°, {max(val_maes):.2f}°]")
    print("\n各 Epoch 验证集 MAE:")
    for ep, mae in zip(epochs, val_maes):
        mark = " <- best" if mae == val_maes[best_idx] else ""
        print(f"  Epoch {ep:3d}: {mae:.2f}°{mark}")

if __name__ == '__main__':
    main()
