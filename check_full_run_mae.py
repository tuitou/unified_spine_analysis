#!/usr/bin/env python3
"""读取全量数据+固定种子两轮训练保存的 best_val_mae，用于对比。"""
import os
import torch

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    results = []
    for name, path in [
        ("无额外几何约束 (no_extra_geom)", os.path.join(base, "quick_model_no_extra.pth")),
        ("有额外几何约束 (full)", os.path.join(base, "quick_model.pth")),
    ]:
        if not os.path.isfile(path):
            print(f"[未找到] {name}: {path}")
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        mae = ckpt.get("best_val_mae")
        epoch = ckpt.get("best_epoch")
        if mae is not None:
            print(f"{name}: 最佳验证 MAE = {mae:.2f}° (Epoch {epoch})")
            results.append((name, mae, epoch))
        else:
            print(f"{name}: 文件中无 best_val_mae")
    if len(results) == 2:
        a, b = results[0][1], results[1][1]
        print(f"\n对比: 无额外约束 {a:.2f}° vs 有额外约束 {b:.2f}° (差值 {b - a:+.2f}°)")

if __name__ == "__main__":
    main()
