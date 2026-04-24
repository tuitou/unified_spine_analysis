"""
消融实验脚本 - 三项改进的逐项消融

实验变体（9组，控制变量法）：
  M0  Baseline          全部三项改进关闭
  M1  +Kalman           仅开启 RTS 卡尔曼平滑（改进3 之一）
  M2  +GeoConstraint    仅开启几何约束损失（改进1）
  M3  +LongFPS          仅开启纵向感知 FPS（改进2）
  M4  +UncFusion        仅开启 Uncertainty-Fusion 精化 Cobb（改进3 之一）
  M5  Full              全部改进开启（完整模型）
  M6  +Stage1InnerGeo   在 M5 上开启 Stage1 Flow 层内几何深耦合
  M7  +Stage3CalibFusion在 M5 上开启 Stage3 任务不确定性校准+融合 Cobb
  M8  +FullDeep         Stage1 深耦合 + Stage3 校准融合 全部开启

指标：
  - Cobb 角 MAE（主预测 / refined 预测）
  - Cobb 角 RMSE
  - 端椎分类准确率
  - 每轮训练时间

运行：
  python ablation_run.py                      # 默认使用真实标注数据
  python ablation_run.py --epochs 50          # 更多轮次
"""

import argparse
import json
import os
import sys
import random
import time
from contextlib import nullcontext
from typing import Dict, List, Optional

import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.unified_model import create_unified_model
from losses.unified_loss import UnifiedSpineLoss


# ─────────────────────────────────────────────────────────────────────────────
#  真实标注点云数据集（禁用合成数据）
# ─────────────────────────────────────────────────────────────────────────────


class RealLabeledSpineDataset(Dataset):
    def __init__(self, data_root: str, split_json: str, n_points: int = 256,
                 num_group: int = 16, noise_std: float = 0.01, augment: bool = False,
                 items: Optional[List[Dict]] = None):
        self.data_root = data_root
        self.n_points = n_points
        self.num_group = num_group
        self.noise_std = noise_std
        self.augment = augment
        if items is not None:
            self.items = items
        else:
            with open(split_json, 'r', encoding='utf-8') as f:
                self.items = json.load(f)

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _normalize(points: np.ndarray) -> np.ndarray:
        centroid = np.mean(points, axis=0)
        points = points - centroid
        max_dist = np.max(np.sqrt((points ** 2).sum(axis=1)))
        if max_dist > 1e-8:
            points = points / max_dist
        return points.astype(np.float32)

    def _sample(self, points: np.ndarray) -> np.ndarray:
        n = len(points)
        if n >= self.n_points:
            idx = np.random.choice(n, self.n_points, replace=False)
        else:
            idx = np.random.choice(n, self.n_points, replace=True)
        return points[idx]

    @staticmethod
    def _build_centerline(points: np.ndarray, num_group: int) -> np.ndarray:
        order = np.argsort(points[:, 1])
        sorted_pts = points[order]
        bins = np.array_split(np.arange(len(sorted_pts)), num_group)
        centerline = []
        for b in bins:
            if len(b) == 0:
                centerline.append(centerline[-1] if centerline else sorted_pts[0])
            else:
                centerline.append(sorted_pts[b].mean(axis=0))
        return np.asarray(centerline, dtype=np.float32)

    @staticmethod
    def _build_end_labels(num_group: int) -> np.ndarray:
        labels = np.zeros(num_group, dtype=np.int64)
        labels[0] = 2     # 下端椎
        labels[-1] = 1    # 上端椎
        labels[num_group // 2] = 3  # 顶椎（延续旧训练标签定义）
        return labels

    def __getitem__(self, idx):
        item = self.items[idx]
        path = os.path.join(self.data_root, item['point_cloud'])
        pcd = o3d.io.read_point_cloud(path)
        points = np.asarray(pcd.points, dtype=np.float32)
        if len(points) == 0:
            raise RuntimeError(f"empty point cloud: {path}")

        points = self._normalize(points)
        points = self._sample(points)
        clean = points.copy()
        if self.augment:
            clean = clean + np.random.randn(*clean.shape).astype(np.float32) * 0.003
        noisy = clean + np.random.randn(*clean.shape).astype(np.float32) * self.noise_std

        centerline = self._build_centerline(clean, self.num_group)
        end_labels = self._build_end_labels(self.num_group)
        keypoint_offsets = np.zeros((self.num_group, 3), dtype=np.float32)
        cobb = float(item.get('cobb_angle', 0.0))

        return {
            'points': torch.from_numpy(noisy.astype(np.float32)),
            'clean_points': torch.from_numpy(clean.astype(np.float32)),
            'targets': {
                'cobb_angle': torch.tensor([cobb], dtype=torch.float32),
                'end_vertebrae_labels': torch.from_numpy(end_labels),
                'keypoint_offsets': torch.from_numpy(keypoint_offsets),
                'centerline_points': torch.from_numpy(centerline),
            },
        }


def collate_fn(batch):
    pts   = torch.stack([b['points'] for b in batch])
    clean = torch.stack([b['clean_points'] for b in batch])
    targets = {k: torch.stack([b['targets'][k] for b in batch]) for k in batch[0]['targets']}
    return pts, clean, targets


def _cobb_bucket(cobb: float) -> int:
    if cobb < 10.0:
        return 0
    if cobb < 25.0:
        return 1
    if cobb < 40.0:
        return 2
    return 3


def select_subset(items: List[Dict], max_samples: int, seed: int,
                  stratified: bool = False) -> List[Dict]:
    """从样本列表中抽取可复现子集，可选按 Cobb 分桶分层抽样。"""
    if max_samples <= 0 or max_samples >= len(items):
        return items

    rng = random.Random(seed)
    if not stratified:
        idx = list(range(len(items)))
        rng.shuffle(idx)
        idx = idx[:max_samples]
        return [items[i] for i in idx]

    buckets = {0: [], 1: [], 2: [], 3: []}
    for item in items:
        cobb = float(item.get('cobb_angle', 0.0))
        buckets[_cobb_bucket(cobb)].append(item)

    total = len(items)
    selected = []
    remainders = []
    for b in [0, 1, 2, 3]:
        group = buckets[b]
        if not group:
            continue
        raw_quota = max_samples * (len(group) / total)
        quota = min(len(group), int(raw_quota))
        if quota > 0:
            selected.extend(rng.sample(group, quota))
        remainders.append((raw_quota - quota, b))

    left = max_samples - len(selected)
    if left > 0:
        remainders.sort(reverse=True)
        used_ids = {id(x) for x in selected}
        for _, b in remainders:
            if left <= 0:
                break
            candidates = [x for x in buckets[b] if id(x) not in used_ids]
            if not candidates:
                continue
            pick_n = min(left, len(candidates))
            picks = rng.sample(candidates, pick_n)
            selected.extend(picks)
            used_ids.update(id(x) for x in picks)
            left -= pick_n

    if len(selected) > max_samples:
        selected = rng.sample(selected, max_samples)
    return selected


# ─────────────────────────────────────────────────────────────────────────────
#  消融变体定义
# ─────────────────────────────────────────────────────────────────────────────

VARIANTS = [
    # (label,                 kalman, geo,   lfps,  uf,    inner_geo, task_calib)
    ('M0 Baseline',           False,  False, False, False, False,     False),
    ('M1 +Kalman(RTS)',       True,   False, False, False, False,     False),
    ('M2 +GeoConstraint',     False,  True,  False, False, False,     False),
    ('M3 +LongFPS',           False,  False, True,  False, False,     False),
    ('M4 +UncFusion',         False,  False, False, True,  False,     False),
    ('M5 Full',               True,   True,  True,  True,  False,     False),
    ('M6 +Stage1InnerGeo',    True,   True,  True,  True,  True,      False),
    ('M7 +Stage3CalibFusion', True,   True,  True,  True,  False,     True),
    ('M8 +FullDeep',          True,   True,  True,  True,  True,      True),
]

VARIANT_ID_MAP = {v[0].split()[0]: v for v in VARIANTS}


def resolve_variants(variants_arg: str):
    """按 M0/M1/... 或完整标签筛选要运行的变体。"""
    if not variants_arg:
        return list(VARIANTS)

    selected = []
    seen = set()
    for raw in variants_arg.split(','):
        token = raw.strip()
        if not token:
            continue

        if token in VARIANT_ID_MAP:
            variant = VARIANT_ID_MAP[token]
        else:
            exact = [v for v in VARIANTS if v[0] == token]
            if not exact:
                raise ValueError(
                    f"未知变体标识: {token}。可用: {', '.join(VARIANT_ID_MAP.keys())}"
                )
            variant = exact[0]

        if variant[0] not in seen:
            selected.append(variant)
            seen.add(variant[0])

    if not selected:
        raise ValueError("未解析到任何有效变体，请检查 --variants 参数。")
    return selected


def build_variant(base_cfg: Dict, use_kalman: bool, use_geo: bool,
                  use_lfps: bool, use_uf: bool,
                  use_inner_geo: bool, use_task_calib: bool):
    cfg = dict(base_cfg)
    cfg.update({
        'use_kalman':              use_kalman,
        'use_geometry_constraint': use_geo,
        'use_longitudinal_fps':    use_lfps,
        'use_uncertainty_fusion':  use_uf,
        'use_flow_geo_condition':  use_inner_geo,
        'use_task_uncertainty_calibration': use_task_calib,
        'use_fused_cobb_as_final': use_task_calib,
    })
    loss_kw = {
        'geometry_weight':     0.1 if use_geo  else 0.0,
        'cobb_refined_weight': 0.5 if use_uf   else 0.0,
        'geo_inner_weight':    0.05 if use_inner_geo else 0.0,
        'use_task_uncertainty_calibration': use_task_calib,
        'calibration_weight':  0.03 if use_task_calib else 0.0,
        'fused_cobb_weight':   0.5 if use_task_calib else 0.0,
    }
    return cfg, loss_kw


# ─────────────────────────────────────────────────────────────────────────────
#  训练 / 评估
# ─────────────────────────────────────────────────────────────────────────────

def _autocast_context(device: torch.device, use_amp: bool):
    if use_amp and device.type == 'cuda':
        return torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()


def train_epoch(model, loader, loss_fn, optimizer, device, use_uf: bool,
                use_amp: bool = False, scaler=None) -> float:
    model.train()
    total, n = 0.0, 0
    for pts, clean, targets in loader:
        pts, clean = pts.to(device, non_blocking=True), clean.to(device, non_blocking=True)
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}

        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, use_amp):
            out = model(pts, clean, training=True)
            if not use_uf:
                out.pop('cobb_angle_refined', None)
            losses = loss_fn(out, targets, clean)
        if scaler is not None and use_amp:
            scaler.scale(losses['total_loss']).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            losses['total_loss'].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total += losses['total_loss'].item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, use_amp: bool = False) -> Dict[str, float]:
    model.eval()
    raw_errs, final_errs, fused_errs, ref_errs = [], [], [], []
    det_correct = det_total = 0

    for pts, clean, targets in loader:
        pts            = pts.to(device, non_blocking=True)
        tgt_cobb       = targets['cobb_angle'].to(device, non_blocking=True).squeeze(-1)
        tgt_labels     = targets['end_vertebrae_labels'].to(device, non_blocking=True)

        with _autocast_context(device, use_amp):
            out = model(pts, training=False)

        pred_raw = out['cobb_angle'].squeeze(-1)
        raw_errs.extend((pred_raw - tgt_cobb).abs().cpu().tolist())

        pred_final = out.get('cobb_angle_final', out['cobb_angle']).squeeze(-1)
        final_errs.extend((pred_final - tgt_cobb).abs().cpu().tolist())

        if 'cobb_angle_fused' in out:
            fused_errs.extend(
                (out['cobb_angle_fused'].squeeze(-1) - tgt_cobb).abs().cpu().tolist()
            )

        if 'cobb_angle_refined' in out:
            ref_errs.extend(
                (out['cobb_angle_refined'].squeeze(-1) - tgt_cobb).abs().cpu().tolist()
            )

        logits = out['end_vertebrae_logits']              # (B, G, 3)
        det_correct += (logits.argmax(-1) == tgt_labels).sum().item()
        det_total   += tgt_labels.numel()

    e_raw = np.array(raw_errs)
    e_final = np.array(final_errs)
    m = {
        'cobb_mae_raw':   float(e_raw.mean()),
        'cobb_rmse_raw':  float(np.sqrt((e_raw ** 2).mean())),
        'cobb_mae_final': float(e_final.mean()),
        'cobb_rmse_final': float(np.sqrt((e_final ** 2).mean())),
        'det_acc':   float(det_correct / max(det_total, 1)),
    }
    # 默认主指标：优先 final，兼容旧字段名。
    m['cobb_mae'] = m['cobb_mae_final']
    m['cobb_rmse'] = m['cobb_rmse_final']

    if fused_errs:
        ef = np.array(fused_errs)
        m['cobb_mae_fused'] = float(ef.mean())
        m['cobb_rmse_fused'] = float(np.sqrt((ef ** 2).mean()))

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
    use_amp = (args.amp if args.amp is not None else True) and device.type == 'cuda'
    pin_memory = (args.pin_memory if args.pin_memory is not None else device.type == 'cuda')
    num_workers = max(0, args.num_workers)
    if num_workers == 0:
        prefetch_factor = None
    else:
        prefetch_factor = max(2, args.prefetch_factor)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision('high')

    print(f"Device: {device}")
    if device.type == 'cuda':
        n_gpu = torch.cuda.device_count()
        print(f"Visible GPUs: {n_gpu}")
        for i in range(n_gpu):
            print(f"  GPU[{i}]: {torch.cuda.get_device_name(i)}")
    print(
        f"Accel config: amp={use_amp}, num_workers={num_workers}, "
        f"pin_memory={pin_memory}, prefetch_factor={prefetch_factor}"
    )

    # ── 数据（真实标注） ──────────────────────────────────────────────────────
    if not os.path.isfile(args.train_list) or not os.path.isfile(args.val_list):
        raise FileNotFoundError("train_list/val_list 不存在，请检查真实数据划分文件路径。")

    with open(args.train_list, 'r', encoding='utf-8') as f:
        train_items = json.load(f)
    with open(args.val_list, 'r', encoding='utf-8') as f:
        val_items = json.load(f)

    train_items = select_subset(
        train_items,
        args.max_train_samples,
        seed=args.subset_seed,
        stratified=args.stratified_subset,
    )
    val_items = select_subset(
        val_items,
        args.max_val_samples,
        seed=args.subset_seed + 1,
        stratified=args.stratified_subset,
    )

    train_ds = RealLabeledSpineDataset(
        data_root=args.data_root,
        split_json=args.train_list,
        n_points=args.num_points,
        num_group=args.num_group,
        noise_std=args.noise_std,
        augment=True,
        items=train_items,
    )
    val_ds = RealLabeledSpineDataset(
        data_root=args.data_root,
        split_json=args.val_list,
        n_points=args.num_points,
        num_group=args.num_group,
        noise_std=0.0,
        augment=False,
        items=val_items,
    )
    subset_mode = "stratified" if args.stratified_subset else "random"
    print(
        f"Real dataset loaded: train={len(train_ds)}, val={len(val_ds)} "
        f"(subset={subset_mode}, subset_seed={args.subset_seed})"
    )
    train_loader_kwargs = {
        'batch_size': args.batch_size,
        'shuffle': True,
        'collate_fn': collate_fn,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
    }
    val_loader_kwargs = {
        'batch_size': args.batch_size,
        'shuffle': False,
        'collate_fn': collate_fn,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
    }
    if num_workers > 0:
        train_loader_kwargs['persistent_workers'] = True
        val_loader_kwargs['persistent_workers'] = True
        train_loader_kwargs['prefetch_factor'] = prefetch_factor
        val_loader_kwargs['prefetch_factor'] = prefetch_factor
    train_loader = DataLoader(train_ds, **train_loader_kwargs)
    val_loader = DataLoader(val_ds, **val_loader_kwargs)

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

    selected_variants = resolve_variants(args.variants)
    print("Selected variants:", ", ".join(v[0] for v in selected_variants))

    for (label, use_kal, use_geo, use_lfps, use_uf, use_inner_geo, use_task_calib) in selected_variants:
        print(f"\n{'='*65}")
        print(f"  运行变体: {label}")
        flags = (f"kalman={use_kal}  geo={use_geo}  "
                 f"long_fps={use_lfps}  unc_fusion={use_uf}  "
                 f"inner_geo={use_inner_geo}  task_calib={use_task_calib}")
        print(f"  标志: {flags}")
        print(f"{'='*65}")

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        model_cfg, loss_kw = build_variant(
            base_cfg, use_kal, use_geo, use_lfps, use_uf, use_inner_geo, use_task_calib
        )
        model = create_unified_model(model_cfg)
        if device.type == 'cuda' and torch.cuda.device_count() > 1:
            # Use all visible GPUs when multiple cards are exposed.
            model = nn.DataParallel(model)
        model = model.to(device)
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
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        best: Dict = {'cobb_mae': float('inf'), 'epoch': 0}
        t0 = time.time()
        epoch_times = []

        print(f"  {'Epoch':>5}  {'Loss':>8}  {'MAE':>7}  {'RMSE':>7}  "
              f"{'MAE_raw':>8}  {'DetAcc':>7}  {'MAE_ref':>8}")
        print(f"  {'-'*72}")

        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            tr_loss = train_epoch(
                model, train_loader, loss_fn, optimizer, device, use_uf,
                use_amp=use_amp, scaler=scaler
            )
            scheduler.step()
            epoch_times.append(time.time() - t_ep)

            if ep % args.eval_every == 0 or ep == args.epochs:
                m = evaluate(model, val_loader, device, use_amp=use_amp)
                ref_str = f"{m.get('cobb_mae_ref', float('nan')):>8.2f}" \
                          if 'cobb_mae_ref' in m else "    N/A "
                print(f"  {ep:>5}  {tr_loss:>8.4f}  {m['cobb_mae']:>6.2f}°  "
                      f"{m['cobb_rmse']:>6.2f}°  {m['cobb_mae_raw']:>7.2f}°  "
                      f"{m['det_acc']:>7.3f}  {ref_str}")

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
    fmt_h = (
        f"  {'变体':<22} {'MAE(final)':>10} {'Δ':>7} {'RMSE':>8} "
        f"{'MAE(raw)':>9} {'DetAcc':>8} {'MAE_ref':>9} {'时间(s)':>8}"
    )
    print(fmt_h)
    print(f"  {'-'*72}")

    base_label = 'M0 Baseline' if 'M0 Baseline' in all_results else selected_variants[0][0]
    base_mae = all_results[base_label]['cobb_mae']
    for (label, *_) in selected_variants:
        m = all_results[label]
        delta = m['cobb_mae'] - base_mae
        delta_s = f"({delta:+.2f})" if label != base_label else "(base)"
        ref_s = f"{m.get('cobb_mae_ref', float('nan')):>8.2f}" \
                if 'cobb_mae_ref' in m else "     N/A"
        print(
            f"  {label:<22} {m['cobb_mae']:>9.2f}° {delta_s:<8} "
            f"{m['cobb_rmse']:>7.2f}°  {m.get('cobb_mae_raw', float('nan')):>8.2f}° "
            f"{m['det_acc']:>7.3f}  {ref_s}  {m['train_time_s']:>7.0f}"
        )

    print(f"{'='*75}")

    # ── 单独贡献分析 ──────────────────────────────────────────────────────────
    required_labels = [v[0] for v in VARIANTS]
    if all(label in all_results for label in required_labels):
        print("\n  单独贡献（相对 Baseline，越负越好）：")
        kal_gain   = all_results['M0 Baseline']['cobb_mae'] - all_results['M1 +Kalman(RTS)']['cobb_mae']
        geo_gain   = all_results['M0 Baseline']['cobb_mae'] - all_results['M2 +GeoConstraint']['cobb_mae']
        fps_gain   = all_results['M0 Baseline']['cobb_mae'] - all_results['M3 +LongFPS']['cobb_mae']
        uf_gain    = all_results['M0 Baseline']['cobb_mae'] - all_results['M4 +UncFusion']['cobb_mae']
        full_gain  = all_results['M0 Baseline']['cobb_mae'] - all_results['M5 Full']['cobb_mae']
        s1_gain    = all_results['M0 Baseline']['cobb_mae'] - all_results['M6 +Stage1InnerGeo']['cobb_mae']
        s3_gain    = all_results['M0 Baseline']['cobb_mae'] - all_results['M7 +Stage3CalibFusion']['cobb_mae']
        deep_gain  = all_results['M0 Baseline']['cobb_mae'] - all_results['M8 +FullDeep']['cobb_mae']
        print(f"    卡尔曼平滑  (M1): {kal_gain:+.2f}°")
        print(f"    几何约束    (M2): {geo_gain:+.2f}°")
        print(f"    纵向FPS     (M3): {fps_gain:+.2f}°")
        print(f"    不确定融合  (M4): {uf_gain:+.2f}°")
        print(f"    全部改进    (M5): {full_gain:+.2f}°  (协同增益: "
              f"{full_gain - kal_gain - geo_gain - fps_gain - uf_gain:+.2f}°)")
        print(f"    Stage1深耦合 (M6): {s1_gain:+.2f}°")
        print(f"    Stage3校准融 (M7): {s3_gain:+.2f}°")
        print(f"    深化全开    (M8): {deep_gain:+.2f}°")
    else:
        print("\n  单独贡献分析已跳过（当前仅运行了部分变体）。")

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
    p.add_argument('--data_root', type=str,
                   default='/group/public_datasets/liubohan/code/dev-unified_spine_analysis/unified_spine_analysis/data',
                   help='真实数据根目录')
    p.add_argument('--train_list', type=str,
                   default='/group/public_datasets/liubohan/code/dev-unified_spine_analysis/unified_spine_analysis/data/splits/train_real_labels.json',
                   help='训练集标签 JSON')
    p.add_argument('--val_list', type=str,
                   default='/group/public_datasets/liubohan/code/dev-unified_spine_analysis/unified_spine_analysis/data/splits/val_real_labels.json',
                   help='验证集标签 JSON')
    p.add_argument('--noise_std', type=float, default=0.01, help='训练时加性噪声标准差')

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
    p.add_argument('--num_workers', type=int,   default=4)
    p.add_argument('--prefetch_factor', type=int, default=2,
                   help='DataLoader 预取因子（num_workers>0 时生效）')
    p.add_argument('--pin_memory', dest='pin_memory', action='store_true',
                   help='启用 pin_memory（CUDA 推荐）')
    p.add_argument('--no_pin_memory', dest='pin_memory', action='store_false',
                   help='禁用 pin_memory')
    p.set_defaults(pin_memory=None)
    p.add_argument('--amp', dest='amp', action='store_true',
                   help='启用 AMP 混合精度（CUDA 默认推荐）')
    p.add_argument('--no_amp', dest='amp', action='store_false',
                   help='禁用 AMP 混合精度')
    p.set_defaults(amp=None)
    p.add_argument('--lr',         type=float, default=2e-4)
    p.add_argument('--eval_every', type=int,   default=5,
                   help='每几个 epoch 做一次验证')
    p.add_argument('--seed',       type=int,   default=0,
                   help='随机种子（用于多种子复现实验）')
    p.add_argument('--max_train_samples', type=int, default=0,
                   help='训练集最多样本数（0 表示用全量）')
    p.add_argument('--max_val_samples', type=int, default=0,
                   help='验证集最多样本数（0 表示用全量）')
    p.add_argument('--subset_seed', type=int, default=0,
                   help='子集抽样随机种子')
    p.add_argument('--stratified_subset', action='store_true',
                   help='按 Cobb 分桶做分层抽样，减少小样本分布波动')

    # 输出
    p.add_argument('--output_dir', default='./ablation_outputs')
    p.add_argument('--variants', type=str, default='',
                   help='仅运行指定变体，逗号分隔，如 M0,M3,M5')

    return p.parse_args()


if __name__ == '__main__':
    run(get_args())
