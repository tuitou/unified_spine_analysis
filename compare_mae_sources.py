#!/usr/bin/env python3
"""
对比验证集上三种 Cobb 来源的 MAE：
  1. 回归头 alone（pred_cobb）
  2. 几何 Cobb alone（由 centerline 计算的 cobb_geom）
  3. 融合 Cobb（与 quick_train 中 validate 一致：w_reg * pred + (1-w_reg) * cobb_geom）

用法（建议在 unified_spine_analysis 目录下执行）：
  # 单 checkpoint
  python compare_mae_sources.py --checkpoint quick_model.pth --val_list val_list.json --data_root /path/to/data

  # 多 checkpoint 对比（无几何约束 vs 有几何约束）
  python compare_mae_sources.py \\
    --checkpoint quick_model_no_extra.pth quick_model.pth \\
    --names "无几何约束" "有几何约束" \\
    --val_list val_list.json \\
    --data_root /path/to/data

  # 不传 --data_root 时使用 quick_train 中 CONFIG 的 data_root

  # 简单实验（无需 checkpoint，用随机初始化模型验证流程）
  python compare_mae_sources.py --demo --val_list datalists/val_real_labels.json [--data_root /path]
"""

import os
import sys
import json
import argparse
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quick_train import CONFIG, QuickSpineDataset
from models.unified_model import UnifiedSpineAnalysisModel
from utils.geometry_utils import compute_cobb_from_centerline_torch


def evaluate_mae_sources(model, dataloader, device):
    """
    在验证集上计算三种 MAE。
    Returns:
        dict: mae_reg, mae_geom, mae_fused, n_samples
    """
    model.eval()
    sum_abs_reg = 0.0
    sum_abs_geom = 0.0
    n_geom = 0
    sum_abs_fused = 0.0
    n_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            noisy_pts = batch['noisy_points'].to(device)
            clean_pts = batch['clean_points'].to(device)
            true_cobb = batch['targets']['cobb_angle'].squeeze(-1).to(device)

            outputs = model(noisy_pts, clean_pts, training=False)
            pred_cobb = outputs['cobb_angle'].squeeze(-1)

            # 1) 回归头 MAE
            sum_abs_reg += torch.abs(pred_cobb - true_cobb).sum().item()

            # 2) 几何 Cobb（centerline）MAE
            if 'centerline_points' in outputs:
                cobb_geom = compute_cobb_from_centerline_torch(outputs['centerline_points'])
                sum_abs_geom += torch.abs(cobb_geom - true_cobb).sum().item()
                n_geom += true_cobb.shape[0]
                # 3) 融合 Cobb MAE（与 quick_train validate 一致）
                unc = outputs.get('uncertainty')
                if unc is not None:
                    unc = unc.squeeze(-1).clamp(0.0, 5.0)
                    w_reg = 1.0 / (1.0 + unc)
                    pred_fused = w_reg * pred_cobb + (1.0 - w_reg) * cobb_geom
                else:
                    pred_fused = 0.5 * pred_cobb + 0.5 * cobb_geom
                sum_abs_fused += torch.abs(pred_fused - true_cobb).sum().item()
            else:
                sum_abs_fused += torch.abs(pred_cobb - true_cobb).sum().item()

            n_samples += true_cobb.shape[0]

    return {
        'mae_reg': sum_abs_reg / n_samples if n_samples else float('nan'),
        'mae_geom': sum_abs_geom / n_geom if n_geom else float('nan'),
        'mae_fused': sum_abs_fused / n_samples if n_samples else float('nan'),
        'n_samples': n_samples,
    }


def load_model_from_checkpoint(checkpoint_path, device):
    """从 checkpoint 加载模型（使用 checkpoint 内保存的 config）。"""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = ckpt.get('config')
    if model_config is None:
        raise ValueError(f"Checkpoint 中无 'config'，请用 quick_train 保存的 .pth: {checkpoint_path}")
    model = UnifiedSpineAnalysisModel(model_config).to(device)
    state = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
    model.load_state_dict(state, strict=True)
    return model


def main():
    parser = argparse.ArgumentParser(
        description='对比验证集上：回归头 MAE / 几何 Cobb MAE / 融合 Cobb MAE'
    )
    parser.add_argument('--checkpoint', nargs='+', default=None,
                        help='一个或多个 .pth 路径；与 --demo 二选一')
    parser.add_argument('--names', nargs='+', default=None,
                        help='可选：与 checkpoint 一一对应的显示名称')
    parser.add_argument('--val_list', type=str, required=True,
                        help='验证集 JSON（每项含 point_cloud, cobb_angle）')
    parser.add_argument('--data_root', type=str, default=None,
                        help='数据根目录，默认用 quick_train CONFIG 的 data_root')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='默认用 CONFIG 的 batch_size')
    parser.add_argument('--num_points', type=int, default=None,
                        help='采样点数，默认 CONFIG 的 num_points')
    parser.add_argument('--demo', action='store_true',
                        help='简单实验：用随机初始化模型计算三指标，无需 checkpoint')
    args = parser.parse_args()

    if not args.demo and not args.checkpoint:
        parser.error("请指定 --checkpoint 或 --demo")
    if args.demo and args.checkpoint:
        parser.error("--demo 与 --checkpoint 二选一")

    data_root = args.data_root or CONFIG['data_root']
    if not os.path.isdir(data_root):
        print(f"错误: data_root 不存在: {data_root}")
        sys.exit(1)
    if not os.path.isfile(args.val_list):
        print(f"错误: val_list 不存在: {args.val_list}")
        sys.exit(1)

    with open(args.val_list, 'r', encoding='utf-8') as f:
        val_data_list = json.load(f)
    val_data_list = [
        {'point_cloud': x['point_cloud'], 'cobb_angle': float(x['cobb_angle'])}
        for x in val_data_list
    ]

    num_points = args.num_points or CONFIG['num_points']
    batch_size = args.batch_size or CONFIG['batch_size']

    val_dataset = QuickSpineDataset(
        data_root=data_root,
        data_list=val_data_list,
        num_points=num_points,
        noise_std=CONFIG['noise_std'],
        augment=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device(CONFIG['device'])

    if args.demo:
        # 随机初始化模型，与 quick_train 相同 config
        model_config = {
            'num_points': num_points,
            'num_group': CONFIG['num_group'],
            'group_size': CONFIG['group_size'],
            'embed_dim': CONFIG['embed_dim'],
            'depth': CONFIG['depth'],
            'num_heads': CONFIG['num_heads'],
            'use_denoising': CONFIG['use_denoising'],
            'use_spine_aware': CONFIG['use_spine_aware'],
            'use_kalman': CONFIG['use_kalman'],
            'nflow_module': CONFIG['nflow_module'],
            'aug_channel': CONFIG['aug_channel'],
            'use_encoder_mask': False,
        }
        model = UnifiedSpineAnalysisModel(model_config).to(device)
        names = ["Demo(随机初始化)"]
        checkpoints_to_run = [None]
    else:
        names = args.names if args.names and len(args.names) == len(args.checkpoint) else [
            os.path.splitext(os.path.basename(p))[0] for p in args.checkpoint
        ]
        checkpoints_to_run = list(zip(args.checkpoint, names))

    print("=" * 70)
    print("验证集 Cobb MAE 对比（回归头 / 几何 Cobb / 融合）")
    print("=" * 70)
    print(f"验证样本数: {len(val_dataset)}")
    print(f"data_root: {data_root}")
    print()

    rows = []
    for item in checkpoints_to_run:
        if args.demo:
            ckpt_path, name = None, "Demo(随机初始化)"
        else:
            ckpt_path, name = item
        if ckpt_path is not None and not os.path.isfile(ckpt_path):
            print(f"[跳过] 文件不存在: {ckpt_path}")
            continue
        if args.demo:
            print(f"运行: {name}（无 checkpoint）")
        else:
            print(f"加载: {name} <- {ckpt_path}")
            model = load_model_from_checkpoint(ckpt_path, device)
        metrics = evaluate_mae_sources(model, val_loader, device)
        rows.append((name, metrics))
        print(f"  MAE(回归头) = {metrics['mae_reg']:.2f}°")
        print(f"  MAE(几何Cobb) = {metrics['mae_geom']:.2f}°")
        print(f"  MAE(融合)    = {metrics['mae_fused']:.2f}°")
        print()

    if not rows:
        print("没有成功评估任何 checkpoint。")
        return

    # 汇总表
    print("-" * 70)
    print(f"{'模型/Checkpoint':<28} {'MAE(回归)':>12} {'MAE(几何)':>12} {'MAE(融合)':>12}")
    print("-" * 70)
    for name, m in rows:
        reg = f"{m['mae_reg']:.2f}°" if not (m['mae_reg'] != m['mae_reg']) else "N/A"
        geom = f"{m['mae_geom']:.2f}°" if not (m['mae_geom'] != m['mae_geom']) else "N/A"
        fused = f"{m['mae_fused']:.2f}°" if not (m['mae_fused'] != m['mae_fused']) else "N/A"
        print(f"{name:<28} {reg:>12} {geom:>12} {fused:>12}")
    print("-" * 70)
    print("\n说明: 融合 MAE 与 quick_train 验证时一致；若 MAE(融合) > MAE(回归)，说明几何分支拉高了误差。")


if __name__ == '__main__':
    main()
