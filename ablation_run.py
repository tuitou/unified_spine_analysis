"""
消融实验脚本 - 三项改进的逐项消融

实验变体（6组，控制变量法）：
  M0  Baseline          全部三项改进关闭
  M1  +Kalman           仅开启 RTS 卡尔曼平滑（改进3 之一）
  M2  +GeoConstraint    仅开启几何约束损失（改进1）
  M3  +LongFPS          仅开启纵向感知 FPS（改进2）
  M4  +UncFusion        仅开启 Uncertainty-Fusion 精化 Cobb（改进3 之一）
  M5  Full              全部改进开启（完整模型）

指标：
  - Cobb 角 MAE（主预测 / refined 预测）
  - Cobb 角 RMSE
  - 端椎分类准确率
  - 每轮训练时间

运行：
  python ablation_run.py                      # 合成数据（无需真实数据）
  python ablation_run.py --epochs 50          # 更多轮次
"""

import argparse
import json
import os
import sys
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.unified_model import create_unified_model
from losses.unified_loss import UnifiedSpineLoss


# ─────────────────────────────────────────────────────────────────────────────
#  合成脊柱点云数据集
# ─────────────────────────────────────────────────────────────────────────────

class SyntheticSpineDataset(Dataset):
    """
    合成脊柱点云，满足几何先验：
      - 沿 Y 轴（纵向）排布
      - 侧弯以正弦曲线建模，振幅与 Cobb 角成正比
      - 加入高斯噪声模拟临床扫描噪声
    """

    def __init__(self, n_samples: int, n_points: int = 256,
                 num_group: int = 16, noise_std: float = 0.05, seed: int = 42):
        self.n_points = n_points
        self.num_group = num_group
        self.noise_std = noise_std
        rng = np.random.default_rng(seed)
        self.samples = [self._make_one(rng) for _ in range(n_samples)]

    def _make_one(self, rng: np.random.Generator) -> Dict:
        cobb = float(rng.uniform(5.0, 60.0))
        # 正弦振幅 ≈ 脊柱弯曲程度
        amp = np.tan(np.radians(cobb / 2)) * 0.4
        freq = rng.uniform(0.8, 1.2)  # 轻微频率扰动

        t = np.linspace(0, 1, self.n_points).astype(np.float32)
        x = (amp * np.sin(np.pi * freq * t)).astype(np.float32)
        y = (t * 2.0 - 1.0).astype(np.float32)
        z = (rng.normal(0, 0.015, self.n_points)).astype(np.float32)

        clean = np.stack([x, y, z], axis=1)            # (N, 3)
        noisy = clean + rng.normal(0, self.noise_std, clean.shape).astype(np.float32)

        # FPS 伪标签：等间距采样 num_group 个中心点
        idx = np.linspace(0, self.n_points - 1, self.num_group, dtype=int)
        centerline = clean[idx]                         # (G, 3)
        keypoint_offsets = rng.normal(0, 0.01, (self.num_group, 3)).astype(np.float32)

        labels = np.zeros(self.num_group, dtype=np.int64)
        labels[0] = 1                                   # 上端椎
        labels[-1] = 2                                  # 下端椎
        labels[self.num_group // 2] = 3                 # 顶椎

        return {
            'points':       torch.from_numpy(noisy),
            'clean_points': torch.from_numpy(clean),
            'targets': {
                'cobb_angle':           torch.tensor([cobb], dtype=torch.float32),
                'end_vertebrae_labels': torch.from_numpy(labels),
                'keypoint_offsets':     torch.from_numpy(keypoint_offsets),
                'centerline_points':    torch.from_numpy(centerline.astype(np.float32)),
            },
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    pts   = torch.stack([b['points'] for b in batch])
    clean = torch.stack([b['clean_points'] for b in batch])
    targets = {k: torch.stack([b['targets'][k] for b in batch]) for k in batch[0]['targets']}
    return pts, clean, targets


# ─────────────────────────────────────────────────────────────────────────────
#  消融变体定义
# ─────────────────────────────────────────────────────────────────────────────

VARIANTS = [
    # (label,               kalman, geo,   lfps,  uf)
    ('M0 Baseline',         False,  False, False, False),
    ('M1 +Kalman(RTS)',     True,   False, False, False),
    ('M2 +GeoConstraint',   False,  True,  False, False),
    ('M3 +LongFPS',         False,  False, True,  False),
    ('M4 +UncFusion',       False,  False, False, True),
    ('M5 Full',             True,   True,  True,  True),
]


def build_variant(base_cfg: Dict, use_kalman: bool, use_geo: bool,
                  use_lfps: bool, use_uf: bool):
    cfg = dict(base_cfg)
    cfg.update({
        'use_kalman':              use_kalman,
        'use_geometry_constraint': use_geo,
        'use_longitudinal_fps':    use_lfps,
        'use_uncertainty_fusion':  use_uf,
    })
    loss_kw = {
        'geometry_weight':     0.1 if use_geo  else 0.0,
        'cobb_refined_weight': 0.5 if use_uf   else 0.0,
    }
    return cfg, loss_kw


# ─────────────────────────────────────────────────────────────────────────────
#  训练 / 评估
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, loss_fn, optimizer, device, use_uf: bool) -> float:
    model.train()
    total, n = 0.0, 0
    for pts, clean, targets in loader:
        pts, clean = pts.to(device), clean.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}

        optimizer.zero_grad()
        out = model(pts, clean, training=True)
        if not use_uf:
            out.pop('cobb_angle_refined', None)
        losses = loss_fn(out, targets, clean)
        losses['total_loss'].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += losses['total_loss'].item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device) -> Dict[str, float]:
    model.eval()
    base_errs, ref_errs = [], []
    det_correct = det_total = 0

    for pts, clean, targets in loader:
        pts            = pts.to(device)
        tgt_cobb       = targets['cobb_angle'].to(device).squeeze(-1)
        tgt_labels     = targets['end_vertebrae_labels'].to(device)

        out = model(pts, training=False)

        pred = out['cobb_angle'].squeeze(-1)
        base_errs.extend((pred - tgt_cobb).abs().cpu().tolist())

        if 'cobb_angle_refined' in out:
            ref_errs.extend(
                (out['cobb_angle_refined'].squeeze(-1) - tgt_cobb).abs().cpu().tolist()
            )

        logits = out['end_vertebrae_logits']              # (B, G, 3)
        det_correct += (logits.argmax(-1) == tgt_labels).sum().item()
        det_total   += tgt_labels.numel()

    e = np.array(base_errs)
    m = {
        'cobb_mae':  float(e.mean()),
        'cobb_rmse': float(np.sqrt((e ** 2).mean())),
        'det_acc':   float(det_correct / max(det_total, 1)),
    }
    if ref_errs:
        er = np.array(ref_errs)
        m['cobb_mae_ref']  = float(er.mean())
        m['cobb_rmse_ref'] = float(np.sqrt((er ** 2).mean()))
    return m


# ─────────────────────────────────────────────────────────────────────────────
#  主流程
# ─────────────────────────────────────────────────────────────────────────────

def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── 数据 ──────────────────────────────────────────────────────────────────
    train_ds = SyntheticSpineDataset(args.n_train, args.num_points,
                                     args.num_group, args.noise_std, seed=42)
    val_ds   = SyntheticSpineDataset(args.n_val,   args.num_points,
                                     args.num_group, args.noise_std, seed=99)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate_fn, num_workers=0)

    base_cfg = {
        'num_points':       args.num_points,
        'num_group':        args.num_group,
        'group_size':       args.group_size,
        'embed_dim':        args.embed_dim,
        'depth':            args.depth,
        'num_heads':        args.num_heads,
        'use_denoising':    True,
        'use_spine_aware':  True,
        'use_encoder_mask': False,        # 关闭 mask 保证 group 数固定
        'nflow_module':     args.nflow_module,
        'aug_channel':      args.aug_channel,
    }

    all_results: Dict[str, Dict] = {}
    os.makedirs(args.output_dir, exist_ok=True)

    for (label, use_kal, use_geo, use_lfps, use_uf) in VARIANTS:
        print(f"\n{'='*65}")
        print(f"  运行变体: {label}")
        flags = (f"kalman={use_kal}  geo={use_geo}  "
                 f"long_fps={use_lfps}  unc_fusion={use_uf}")
        print(f"  标志: {flags}")
        print(f"{'='*65}")

        torch.manual_seed(0)
        np.random.seed(0)

        model_cfg, loss_kw = build_variant(base_cfg, use_kal, use_geo, use_lfps, use_uf)
        model = create_unified_model(model_cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  参数量: {n_params:,}")

        loss_fn = UnifiedSpineLoss(
            use_uncertainty=True,
            use_focal_loss=True,
            use_huber_loss=True,
            **loss_kw,
        )
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
        )

        best: Dict = {'cobb_mae': float('inf'), 'epoch': 0}
        t0 = time.time()
        epoch_times = []

        print(f"  {'Epoch':>5}  {'Loss':>8}  {'MAE':>7}  {'RMSE':>7}  "
              f"{'DetAcc':>7}  {'MAE_ref':>8}")
        print(f"  {'-'*55}")

        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            tr_loss = train_epoch(model, train_loader, loss_fn, optimizer, device, use_uf)
            scheduler.step()
            epoch_times.append(time.time() - t_ep)

            if ep % args.eval_every == 0 or ep == args.epochs:
                m = evaluate(model, val_loader, device)
                ref_str = f"{m.get('cobb_mae_ref', float('nan')):>8.2f}" \
                          if 'cobb_mae_ref' in m else "    N/A "
                print(f"  {ep:>5}  {tr_loss:>8.4f}  {m['cobb_mae']:>6.2f}°  "
                      f"{m['cobb_rmse']:>6.2f}°  {m['det_acc']:>7.3f}  {ref_str}")

                if m['cobb_mae'] < best['cobb_mae']:
                    best = dict(m)
                    best['epoch'] = ep

        best['train_time_s']         = round(time.time() - t0, 1)
        best['avg_epoch_s']          = round(float(np.mean(epoch_times)), 2)
        best['n_params']             = n_params
        all_results[label] = best

        print(f"\n  ★ Best  MAE={best['cobb_mae']:.2f}°  "
              f"RMSE={best['cobb_rmse']:.2f}°  "
              f"DetAcc={best['det_acc']:.3f}  "
              f"epoch={best['epoch']}/{args.epochs}  "
              f"time={best['train_time_s']:.0f}s")

    # ── 汇总表 ─────────────────────────────────────────────────────────────────
    print(f"\n\n{'='*75}")
    print("  消融实验汇总表")
    print(f"{'='*75}")
    fmt_h = f"  {'变体':<22} {'MAE':>7} {'Δ':>7} {'RMSE':>7} {'DetAcc':>8} {'MAE_ref':>9} {'时间(s)':>8}"
    print(fmt_h)
    print(f"  {'-'*72}")

    base_mae = all_results['M0 Baseline']['cobb_mae']
    for (label, *_) in VARIANTS:
        m = all_results[label]
        delta = m['cobb_mae'] - base_mae
        delta_s = f"({delta:+.2f})" if label != 'M0 Baseline' else "(base)"
        ref_s = f"{m.get('cobb_mae_ref', float('nan')):>8.2f}" \
                if 'cobb_mae_ref' in m else "     N/A"
        print(f"  {label:<22} {m['cobb_mae']:>6.2f}° {delta_s:<8} "
              f"{m['cobb_rmse']:>6.2f}°  {m['det_acc']:>7.3f}  "
              f"{ref_s}  {m['train_time_s']:>7.0f}")

    print(f"{'='*75}")

    # ── 单独贡献分析 ──────────────────────────────────────────────────────────
    print("\n  单独贡献（相对 Baseline，越负越好）：")
    kal_gain  = all_results['M0 Baseline']['cobb_mae'] - all_results['M1 +Kalman(RTS)']['cobb_mae']
    geo_gain  = all_results['M0 Baseline']['cobb_mae'] - all_results['M2 +GeoConstraint']['cobb_mae']
    fps_gain  = all_results['M0 Baseline']['cobb_mae'] - all_results['M3 +LongFPS']['cobb_mae']
    uf_gain   = all_results['M0 Baseline']['cobb_mae'] - all_results['M4 +UncFusion']['cobb_mae']
    full_gain = all_results['M0 Baseline']['cobb_mae'] - all_results['M5 Full']['cobb_mae']
    print(f"    卡尔曼平滑  (M1): {kal_gain:+.2f}°")
    print(f"    几何约束    (M2): {geo_gain:+.2f}°")
    print(f"    纵向FPS     (M3): {fps_gain:+.2f}°")
    print(f"    不确定融合  (M4): {uf_gain:+.2f}°")
    print(f"    全部改进    (M5): {full_gain:+.2f}°  (协同增益: "
          f"{full_gain - kal_gain - geo_gain - fps_gain - uf_gain:+.2f}°)")

    # ── 保存 ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(args.output_dir, 'ablation_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n  结果 JSON 已保存至: {out_path}")

    return all_results


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser(description='脊柱分析三项改进消融实验')

    # 数据
    p.add_argument('--n_train',   type=int,   default=400,  help='合成训练样本数')
    p.add_argument('--n_val',     type=int,   default=100,  help='合成验证样本数')
    p.add_argument('--noise_std', type=float, default=0.05, help='点云噪声标准差')

    # 模型（小尺寸，加速消融）
    p.add_argument('--num_points',   type=int, default=256)
    p.add_argument('--num_group',    type=int, default=16)
    p.add_argument('--group_size',   type=int, default=16)
    p.add_argument('--embed_dim',    type=int, default=64)
    p.add_argument('--depth',        type=int, default=2)
    p.add_argument('--num_heads',    type=int, default=4)
    p.add_argument('--nflow_module', type=int, default=3)
    p.add_argument('--aug_channel',  type=int, default=16)

    # 训练
    p.add_argument('--epochs',     type=int,   default=30)
    p.add_argument('--batch_size', type=int,   default=16)
    p.add_argument('--lr',         type=float, default=2e-4)
    p.add_argument('--eval_every', type=int,   default=5,
                   help='每几个 epoch 做一次验证')

    # 输出
    p.add_argument('--output_dir', default='./ablation_outputs')

    return p.parse_args()


if __name__ == '__main__':
    run(get_args())
