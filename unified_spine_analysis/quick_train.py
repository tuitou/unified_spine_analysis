"""
快速训练脚本
使用真实脊柱点云数据进行快速训练验证
"""

import os
import sys
import time
import json
import random
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from typing import Dict, List, Tuple
import glob

# 禁用输出缓冲
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.unified_model import UnifiedSpineAnalysisModel
from utils.geometry_utils import (
    compute_cobb_from_centerline_torch,
    compute_cobb_from_keypoints_torch_soft,
)
from utils.asymmetry_utils import compute_asymmetry_index, cobb_from_asymmetry

# ==================== 配置 ====================

CONFIG = {
    # 数据配置
    'data_root': '/group/public_datasets/liubohan/code/dev-unified_spine_analysis/unified_spine_analysis/data',
    'num_samples': 1500,  # 增加样本数
    'num_points': 1024,   # 适中点数
    'train_ratio': 0.85,
    
    # 模型配置（平衡）
    'num_group': 32,
    'group_size': 32,
    'embed_dim': 256,
    'depth': 3,
    'num_heads': 4,
    'use_denoising': True,
    'use_spine_aware': True,
    'use_kalman': True,
    'use_flow_geo_condition': True,
    'use_task_uncertainty_calibration': True,
    'use_fused_cobb_as_final': True,
    'nflow_module': 4,
    'aug_channel': 16,
    
    # 训练配置（面向低 MAE：更多 epoch、小学习率、早停）
    'batch_size': 16,
    'num_epochs': 200,
    'lr': 2e-4,
    'weight_decay': 1e-4,
    'noise_std': 0.008,
    'patience': 40,       # 早停：验证 MAE 连续 patience 轮未改善则停
    'lr_warmup': 5,       # warmup 轮数
    'lr_min': 1e-6,       # 余弦退火最低学习率
    'cobb_huber_delta': 2.0,  # Huber 更紧，利于压 MAE
    'recon_weight': 0.02,     # 降低去噪权重，突出 Cobb
    'geom_consist_weight': 0.1,  # 几何一致性：回归 Cobb 与 centerline 几何 Cobb 的约束
    'geom_sup_weight': 0.2,   # 几何监督：由中心线算出的 Cobb 与真实 Cobb 一致，约束脊柱几何结构
    'use_geom_fusion_val': True, # 验证时用 centerline+uncertainty 融合 Cobb 算 MAE
    
    # 扩展几何约束：端椎/关键点/不确定性
    'use_uncertainty_heteroscedastic': False,  # True 时用 0.5*(pred-true)^2/sigma^2+0.5*log(sigma^2) 替代/补充 Huber
    'use_uncertainty_align': True,   # 不确定性对齐：uncertainty 大时应对应 |pred_cobb - cobb_geom| 大
    'uncertainty_align_weight': 0.05,
    'use_keypoint_cobb': True,       # 由关键点+端椎软权重算出的 Cobb 与真实/回归一致
    'keypoint_cobb_weight': 0.1,
    'use_keypoint_centerline_consist': True,  # 关键点位置与中心线一致（同一条脊柱曲线）
    'keypoint_centerline_consist_weight': 0.05,
    # 不对称指数约束：回归 Cobb 与 体表不对称指数→Cobb 一致（需 pdflow2 可调用）
    'use_asymmetry_constraint': True,
    'asymmetry_weight': 0.15,
    'asymmetry_calibration': None,  # None 则用数据拟合 slope/intercept；或 {"slope": float, "intercept": float}
    'fit_asymmetry_calibration': True,
    'asymmetry_fit_max_samples': 200,
    
    # 设备
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}


def _cobb_bucket(cobb: float) -> int:
    if cobb < 10.0:
        return 0
    if cobb < 25.0:
        return 1
    if cobb < 40.0:
        return 2
    return 3


def stratified_sample(data_list: List[dict], max_n: int, seed: int) -> List[dict]:
    """按 Cobb 分桶做分层抽样，避免直接截断造成分布偏差。"""
    if max_n is None or max_n <= 0 or len(data_list) <= max_n:
        return list(data_list)

    rng = random.Random(seed)
    buckets = {0: [], 1: [], 2: [], 3: []}
    for item in data_list:
        buckets[_cobb_bucket(float(item.get('cobb_angle', 0.0)))].append(item)

    total = len(data_list)
    selected = []
    remainders = []
    for b in [0, 1, 2, 3]:
        group = buckets[b]
        if not group:
            continue
        raw_quota = max_n * (len(group) / total)
        quota = min(len(group), int(raw_quota))
        if quota > 0:
            selected.extend(rng.sample(group, quota))
        remainders.append((raw_quota - quota, b))

    left = max_n - len(selected)
    if left > 0:
        remainders.sort(reverse=True)
        used_ids = {id(x) for x in selected}
        for _, b in remainders:
            if left <= 0:
                break
            candidates = [x for x in buckets[b] if id(x) not in used_ids]
            if not candidates:
                continue
            k = min(left, len(candidates))
            picks = rng.sample(candidates, k)
            selected.extend(picks)
            used_ids.update(id(x) for x in picks)
            left -= k

    if len(selected) > max_n:
        selected = rng.sample(selected, max_n)
    rng.shuffle(selected)
    return selected


# ==================== 数据集 ====================

class QuickSpineDataset(Dataset):
    """快速脊柱点云数据集。支持：1）仅 PLY 路径列表（合成标签）；2）带真实 Cobb 的 data_list（JSON 加载）"""
    
    def __init__(self, ply_files: List[str] = None, data_root: str = None,
                 data_list: List[dict] = None, num_points: int = 1024, 
                 noise_std: float = 0.02, augment: bool = True):
        """
        Args:
            ply_files: PLY 绝对路径列表（使用合成标签时）
            data_root: 数据根目录（与 data_list 配合）
            data_list: [{"point_cloud": "相对路径", "cobb_angle": float}, ...]，真实标签
            num_points, noise_std, augment: 同前
        """
        if data_list is not None and data_root is not None:
            self.ply_files = [os.path.join(data_root, x['point_cloud']) for x in data_list]
            self.cobb_labels = [float(x['cobb_angle']) for x in data_list]
            self.use_real_labels = True
        else:
            self.ply_files = ply_files or []
            self.cobb_labels = None
            self.use_real_labels = False
        self.data_root = data_root or ''
        self.num_points = num_points
        self.noise_std = noise_std
        self.augment = augment
        
    def __len__(self):
        return len(self.ply_files)
    
    def __getitem__(self, idx):
        ply_path = self.ply_files[idx]
        
        # 加载点云
        points = self._load_ply(ply_path)
        
        # 归一化
        points = self._normalize(points)
        
        # 采样
        points = self._sample(points)
        
        # 数据增强
        if self.augment:
            points = self._augment(points)
        
        # 添加噪声（用于去噪训练）
        noisy_points = points + np.random.randn(*points.shape).astype(np.float32) * self.noise_std
        
        # Cobb 角：优先使用真实标签，否则用几何估计（合成）
        if self.use_real_labels and self.cobb_labels is not None:
            cobb_angle = self.cobb_labels[idx]
        else:
            cobb_angle = self._estimate_cobb(points)
        
        # 生成多任务标签
        num_group = CONFIG['num_group']
        targets = {
            'cobb_angle': torch.tensor([cobb_angle], dtype=torch.float32),
            'end_vertebrae_labels': torch.zeros(num_group, dtype=torch.long),
            'keypoint_offsets': torch.zeros(num_group, 3, dtype=torch.float32),
            'centerline_points': torch.zeros(num_group, 3, dtype=torch.float32),
        }
        
        return {
            'noisy_points': torch.tensor(noisy_points, dtype=torch.float32),
            'clean_points': torch.tensor(points, dtype=torch.float32),
            'targets': targets,
            'file': os.path.basename(ply_path)
        }
    
    def _load_ply(self, path: str) -> np.ndarray:
        """加载 PLY 文件（使用 plyfile 或 numpy）"""
        try:
            # 尝试使用 plyfile
            from plyfile import PlyData
            plydata = PlyData.read(path)
            vertex = plydata['vertex']
            points = np.vstack([vertex['x'], vertex['y'], vertex['z']]).T.astype(np.float32)
            if len(points) == 0:
                return np.random.randn(self.num_points, 3).astype(np.float32)
            return points
        except:
            try:
                # 备用：使用 open3d
                import open3d as o3d
                pcd = o3d.io.read_point_cloud(path)
                points = np.asarray(pcd.points, dtype=np.float32)
                if len(points) == 0:
                    return np.random.randn(self.num_points, 3).astype(np.float32)
                return points
            except:
                return np.random.randn(self.num_points, 3).astype(np.float32)
    
    def _normalize(self, points: np.ndarray) -> np.ndarray:
        """归一化点云"""
        centroid = np.mean(points, axis=0)
        points = points - centroid
        max_dist = np.max(np.sqrt(np.sum(points ** 2, axis=1)))
        if max_dist > 0:
            points = points / max_dist
        return points.astype(np.float32)
    
    def _sample(self, points: np.ndarray) -> np.ndarray:
        """采样到固定点数"""
        n = len(points)
        if n >= self.num_points:
            indices = np.random.choice(n, self.num_points, replace=False)
        else:
            indices = np.random.choice(n, self.num_points, replace=True)
        return points[indices]
    
    def _augment(self, points: np.ndarray) -> np.ndarray:
        """数据增强（加强版，利于泛化与低 MAE）"""
        # 点云抖动
        if random.random() > 0.3:
            points = points + np.random.randn(*points.shape).astype(np.float32) * 0.008
        
        # 绕 Y 轴旋转 ±15°
        if random.random() > 0.4:
            angle = random.uniform(-np.pi / 12, np.pi / 12)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            R = np.array([
                [cos_a, 0, sin_a],
                [0, 1, 0],
                [-sin_a, 0, cos_a]
            ], dtype=np.float32)
            points = points @ R.T
        
        # 随机缩放 0.9–1.1
        if random.random() > 0.4:
            scale = random.uniform(0.9, 1.1)
            points = points * scale
        
        # 小范围平移
        if random.random() > 0.5:
            points = points + np.random.uniform(-0.02, 0.02, size=(1, 3)).astype(np.float32)
        
        return points
    
    def _estimate_cobb(self, points: np.ndarray) -> float:
        """从点云估计 Cobb 角（简化方法）"""
        # 按 Y 轴排序
        sorted_idx = np.argsort(points[:, 1])
        sorted_points = points[sorted_idx]
        
        # 分段计算 X 偏移
        n = len(sorted_points)
        n_segments = 10
        segment_size = n // n_segments
        
        x_offsets = []
        for i in range(n_segments):
            start = i * segment_size
            end = start + segment_size
            segment = sorted_points[start:end]
            x_offsets.append(np.mean(segment[:, 0]))
        
        x_offsets = np.array(x_offsets)
        
        # 估计曲率 -> Cobb 角
        curvature = np.max(np.abs(np.diff(x_offsets)))
        cobb_angle = curvature * 100 + random.gauss(10, 5)  # 添加噪声
        cobb_angle = max(0, min(60, cobb_angle))  # 限制范围
        
        return float(cobb_angle)


def fit_asymmetry_calibration(
    data_root: str,
    data_list: List[dict],
    max_samples: int = 200,
    seed: int = 42,
) -> dict:
    """
    在当前训练子集上拟合 Cobb = slope * asymmetry + intercept。
    若样本不足或 pdflow2 不可用，则回退默认值。
    """
    if not data_list:
        return {"slope": 4.0, "intercept": 6.0}

    subset = stratified_sample(data_list, max_samples, seed=seed)
    dataset = QuickSpineDataset(
        data_root=data_root,
        data_list=subset,
        num_points=CONFIG['num_points'],
        noise_std=CONFIG['noise_std'],
        augment=False,
    )

    xs, ys = [], []
    for i in range(len(dataset)):
        sample = dataset[i]
        pts = sample['clean_points'].numpy()
        A = compute_asymmetry_index(pts)
        if A is None:
            continue
        xs.append(float(A))
        ys.append(float(sample['targets']['cobb_angle'].item()))

    if len(xs) < 12:
        return {"slope": 4.0, "intercept": 6.0}

    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)

    # 去除极端样本提高拟合稳定性
    x_low, x_high = np.percentile(x, [5, 95])
    y_low, y_high = np.percentile(y, [5, 95])
    mask = (x >= x_low) & (x <= x_high) & (y >= y_low) & (y <= y_high)
    x_fit, y_fit = x[mask], y[mask]
    if len(x_fit) < 8:
        x_fit, y_fit = x, y

    slope, intercept = np.polyfit(x_fit, y_fit, deg=1)
    slope = float(np.clip(slope, 0.5, 15.0))
    intercept = float(np.clip(intercept, -10.0, 30.0))
    return {"slope": slope, "intercept": intercept}


# ==================== 训练函数 ====================

def _autocast_context(device: torch.device, use_amp: bool):
    if use_amp and device.type == 'cuda':
        return torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()


def _reduce_sum_triplet(v1: float, v2: float, v3: float, device: torch.device):
    t = torch.tensor([v1, v2, v3], dtype=torch.float64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t[0].item(), t[1].item(), t[2].item()


def _is_main_process(rank: int) -> bool:
    return rank == 0


def _init_distributed(args):
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    use_ddp = (world_size > 1) if args.ddp is None else bool(args.ddp)
    if not use_ddp:
        return False, 0, 1, 0

    if not torch.cuda.is_available():
        raise RuntimeError("DDP 需要 CUDA 环境。请在 GPU 机器上使用 torchrun 启动。")

    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    if world_size <= 1:
        raise RuntimeError("已启用 DDP，但 WORLD_SIZE<=1。请使用 torchrun --nproc_per_node=... 启动。")

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl', init_method='env://')
    return True, rank, world_size, local_rank


def _cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def train_epoch(model, dataloader, optimizer, device, use_amp: bool = False, scaler=None):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    total_cobb_mae = 0
    num_batches = 0
    
    for batch in dataloader:
        noisy_pts = batch['noisy_points'].to(device, non_blocking=True)
        clean_pts = batch['clean_points'].to(device, non_blocking=True)
        targets = {k: v.to(device, non_blocking=True) for k, v in batch['targets'].items()}
        
        optimizer.zero_grad(set_to_none=True)
        
        with _autocast_context(device, use_amp):
            outputs = model(noisy_pts, clean_pts, targets=targets, training=True)

            # 计算损失
            loss = 0

            # Cobb 角损失（小 delta 收紧误差，利于 MAE <2°）
            pred_cobb = outputs['cobb_angle'].squeeze(-1)
            true_cobb = targets['cobb_angle'].squeeze(-1)
            if CONFIG.get('use_uncertainty_heteroscedastic', False) and 'uncertainty' in outputs:
                sigma_sq = outputs['uncertainty'].squeeze(-1).clamp(min=1e-4) + 1e-6
                cobb_loss = (0.5 * (pred_cobb - true_cobb) ** 2 / sigma_sq + 0.5 * torch.log(sigma_sq)).mean()
            else:
                delta = CONFIG.get('cobb_huber_delta', 2.0)
                cobb_loss = nn.functional.huber_loss(pred_cobb, true_cobb, delta=delta)
            loss = loss + cobb_loss

            # 几何约束（脊柱点云具有几何结构，预测侧弯需满足几何约束以降低 MAE）
            cobb_geom = None
            if 'centerline_points' in outputs:
                cobb_geom = compute_cobb_from_centerline_torch(outputs['centerline_points'])
                if cobb_geom.shape[0] == pred_cobb.shape[0]:
                    # 1）几何监督：中心线隐含的 Cobb 与真实 Cobb 一致，直接约束几何结构
                    if CONFIG.get('geom_sup_weight', 0) > 0:
                        geom_sup_loss = nn.functional.mse_loss(cobb_geom, true_cobb)
                        loss = loss + CONFIG['geom_sup_weight'] * geom_sup_loss
                    # 2）几何一致性：回归头与几何 Cobb 一致，避免两路预测冲突
                    if CONFIG.get('geom_consist_weight', 0) > 0:
                        consist_loss = nn.functional.mse_loss(pred_cobb, cobb_geom)
                        loss = loss + CONFIG['geom_consist_weight'] * consist_loss

            # 不确定性对齐：让 uncertainty 反映 pred_cobb 与 cobb_geom 的差异，便于推理时融合
            if CONFIG.get('use_uncertainty_align', False) and cobb_geom is not None and 'uncertainty' in outputs:
                unc = outputs['uncertainty'].squeeze(-1).clamp(0.0, 10.0)
                target_unc = (pred_cobb - cobb_geom).abs().detach()
                loss = loss + CONFIG.get('uncertainty_align_weight', 0.05) * nn.functional.mse_loss(unc, target_unc)

            # 关键点 + 端椎软权重 得到的 Cobb 与真实/回归一致（需 patch 数与 center 一致，训练时 mask 会导致 shape 不一致则跳过）
            if CONFIG.get('use_keypoint_cobb', False) and 'center' in outputs and 'keypoint_offsets' in outputs and 'end_vertebrae_logits' in outputs:
                if outputs['keypoint_offsets'].shape[1] == outputs['center'].shape[1]:
                    cobb_kp, valid = compute_cobb_from_keypoints_torch_soft(
                        outputs['center'], outputs['keypoint_offsets'], outputs['end_vertebrae_logits']
                    )
                    if valid.any():
                        cobb_kp_v = cobb_kp[valid].flatten()
                        true_v = true_cobb[valid].flatten()
                        pred_v = pred_cobb[valid].flatten()
                        loss = loss + CONFIG.get('keypoint_cobb_weight', 0.1) * (
                            nn.functional.mse_loss(cobb_kp_v, true_v) +
                            nn.functional.mse_loss(cobb_kp_v, pred_v)
                        )

            # 关键点与中心线一致（同样需 shape 一致时才计算）
            if CONFIG.get('use_keypoint_centerline_consist', False) and 'center' in outputs and 'keypoint_offsets' in outputs and 'centerline_points' in outputs:
                if outputs['keypoint_offsets'].shape[1] == outputs['center'].shape[1] == outputs['centerline_points'].shape[1]:
                    keypoints = outputs['center'] + outputs['keypoint_offsets']
                    loss = loss + CONFIG.get('keypoint_centerline_consist_weight', 0.05) * nn.functional.mse_loss(keypoints, outputs['centerline_points'])

            # 不对称指数约束：回归 Cobb 与「体表不对称指数→Cobb」一致（非可微，仅约束 pred_cobb）
            if CONFIG.get('use_asymmetry_constraint', False) and CONFIG.get('asymmetry_weight', 0) > 0:
                cal = CONFIG.get('asymmetry_calibration') or {}
                slope = cal.get('slope', 4.0)
                intercept = cal.get('intercept', 6.0)
                clean_np = clean_pts.detach().float().cpu().numpy()
                B = clean_np.shape[0]
                valid_idx, cobb_asym_list = [], []
                for b in range(B):
                    A = compute_asymmetry_index(clean_np[b])
                    if A is not None:
                        valid_idx.append(b)
                        cobb_asym_list.append(cobb_from_asymmetry(A, slope, intercept))
                if len(cobb_asym_list) > 0:
                    cobb_asym = torch.tensor(cobb_asym_list, dtype=pred_cobb.dtype, device=pred_cobb.device)
                    loss = loss + CONFIG['asymmetry_weight'] * nn.functional.mse_loss(pred_cobb[valid_idx], cobb_asym)

            # 去噪损失（权重降低，突出 Cobb）
            if 'denoised_points' in outputs:
                denoised = outputs['denoised_points']
                diff = denoised - clean_pts
                recon_loss = (diff ** 2).sum(dim=-1).mean()
                loss = loss + CONFIG.get('recon_weight', 0.02) * recon_loss

            # NLL 损失（轻量）
            if 'nll' in outputs:
                loss = loss + 0.005 * outputs['nll']

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        # 统计
        total_loss += loss.item()
        cobb_mae = torch.abs(pred_cobb - true_cobb).mean().item()
        total_cobb_mae += cobb_mae
        num_batches += 1
    
    total_loss, total_cobb_mae, num_batches = _reduce_sum_triplet(
        total_loss, total_cobb_mae, float(num_batches), device
    )
    num_batches = max(1.0, num_batches)
    return total_loss / num_batches, total_cobb_mae / num_batches


def validate(model, dataloader, device, use_amp: bool = False):
    """验证；若开启 use_geom_fusion_val 则用几何融合 Cobb 算 MAE（与推理一致）"""
    model.eval()
    total_cobb_mae = 0
    total_recon_error = 0
    num_batches = 0
    use_fusion = CONFIG.get('use_geom_fusion_val', False)
    
    with torch.no_grad():
        for batch in dataloader:
            noisy_pts = batch['noisy_points'].to(device, non_blocking=True)
            clean_pts = batch['clean_points'].to(device, non_blocking=True)
            targets = {k: v.to(device, non_blocking=True) for k, v in batch['targets'].items()}

            with _autocast_context(device, use_amp):
                outputs = model(noisy_pts, clean_pts, training=False)
            
            pred_cobb = outputs['cobb_angle'].squeeze(-1)
            true_cobb = targets['cobb_angle'].squeeze(-1)
            
            if use_fusion and 'centerline_points' in outputs:
                cobb_geom = compute_cobb_from_centerline_torch(outputs['centerline_points'])
                unc = outputs.get('uncertainty')
                if unc is not None:
                    unc = unc.squeeze(-1).clamp(0.0, 5.0)
                    w_reg = 1.0 / (1.0 + unc)
                    pred_cobb = w_reg * pred_cobb + (1.0 - w_reg) * cobb_geom
                else:
                    pred_cobb = 0.5 * pred_cobb + 0.5 * cobb_geom
            
            cobb_mae = torch.abs(pred_cobb - true_cobb).mean().item()
            total_cobb_mae += cobb_mae
            
            if 'denoised_points' in outputs:
                denoised = outputs['denoised_points']
                diff = denoised - clean_pts
                recon_error = torch.sqrt((diff ** 2).sum(dim=-1)).mean().item()
                total_recon_error += recon_error
            
            num_batches += 1
    
    total_cobb_mae, total_recon_error, num_batches = _reduce_sum_triplet(
        total_cobb_mae, total_recon_error, float(num_batches), device
    )
    num_batches = max(1.0, num_batches)
    return total_cobb_mae / num_batches, total_recon_error / num_batches


# ==================== 主函数 ====================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='统一脊柱分析模型训练（支持真实Cobb标签）')
    parser.add_argument('--data_root', type=str, default=CONFIG['data_root'], help='数据根目录')
    parser.add_argument('--train_list', type=str,
                        default='/group/public_datasets/liubohan/code/dev-unified_spine_analysis/unified_spine_analysis/data/splits/train_real_labels.json',
                        help='训练集 JSON（每项含 point_cloud, cobb_angle），使用真实标签')
    parser.add_argument('--val_list', type=str,
                        default='/group/public_datasets/liubohan/code/dev-unified_spine_analysis/unified_spine_analysis/data/splits/val_real_labels.json',
                        help='验证集 JSON')
    parser.add_argument('--num_epochs', type=int, default=CONFIG['num_epochs'])
    parser.add_argument('--batch_size', type=int, default=CONFIG['batch_size'])
    parser.add_argument('--lr', type=float, default=CONFIG['lr'])
    parser.add_argument('--patience', type=int, default=CONFIG.get('patience', 40), help='早停轮数')
    parser.add_argument('--target_mae', type=float, default=None, help='达到该验证 MAE 可提前结束（如 2.0）')
    parser.add_argument('--max_train', type=int, default=None, help='最多使用的训练样本数（快速验证时减小）')
    parser.add_argument('--max_val', type=int, default=None, help='最多使用的验证样本数')
    parser.add_argument('--subset_seed', type=int, default=42, help='分层抽样随机种子')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader worker 数（建议 4-8）')
    parser.add_argument('--prefetch_factor', type=int, default=2, help='DataLoader 预取因子（num_workers>0 时生效）')
    parser.add_argument('--pin_memory', dest='pin_memory', action='store_true', help='启用 pin_memory（CUDA 推荐）')
    parser.add_argument('--no_pin_memory', dest='pin_memory', action='store_false', help='禁用 pin_memory')
    parser.set_defaults(pin_memory=None)
    parser.add_argument('--amp', dest='amp', action='store_true', help='启用 AMP 混合精度（CUDA 默认推荐）')
    parser.add_argument('--no_amp', dest='amp', action='store_false', help='禁用 AMP 混合精度')
    parser.set_defaults(amp=None)
    parser.add_argument('--quick', action='store_true', help='快速验证：少数据、少 epoch、短 patience')
    parser.add_argument('--no_extra_geom', action='store_true', help='关闭端椎/关键点/不确定性/不对称指数几何约束（仅用 cobb+centerline 做对比）')
    parser.add_argument('--no_asymmetry', action='store_true', help='仅关闭不对称指数约束（其它几何约束保留）')
    parser.add_argument('--no_fit_asymmetry_calibration', action='store_true',
                        help='关闭不对称指数校准拟合，使用默认 slope/intercept')
    parser.add_argument('--save_name', type=str, default='quick_model', help='保存的模型文件名（不含 .pth），便于对比实验')
    parser.add_argument('--ddp', dest='ddp', action='store_true', help='强制启用 DDP（需 torchrun）')
    parser.add_argument('--no_ddp', dest='ddp', action='store_false', help='强制关闭 DDP')
    parser.set_defaults(ddp=None)
    args = parser.parse_args()

    ddp_enabled, rank, world_size, local_rank = _init_distributed(args)
    
    if args.quick:
        if args.max_train is None:
            args.max_train = 80
        if args.max_val is None:
            args.max_val = 20
        if args.num_epochs == CONFIG['num_epochs']:
            args.num_epochs = 15
        if args.patience == CONFIG.get('patience', 40):
            args.patience = 5
        print("  [快速验证模式] max_train=%s, max_val=%s, epochs=%s, patience=%s" % (args.max_train, args.max_val, args.num_epochs, args.patience))
    
    if args.no_extra_geom:
        CONFIG['use_uncertainty_align'] = False
        CONFIG['use_keypoint_cobb'] = False
        CONFIG['use_keypoint_centerline_consist'] = False
        CONFIG['use_asymmetry_constraint'] = False
        print("  [无额外几何约束] 仅用 cobb 回归 + centerline 几何监督/一致性")
    if args.no_asymmetry:
        CONFIG['use_asymmetry_constraint'] = False
        print("  [关闭不对称指数约束]")
    if args.no_fit_asymmetry_calibration:
        CONFIG['fit_asymmetry_calibration'] = False
        print("  [关闭不对称指数校准拟合]")
    
    # 覆盖 CONFIG
    CONFIG['data_root'] = args.data_root
    CONFIG['num_epochs'] = args.num_epochs
    CONFIG['batch_size'] = args.batch_size
    CONFIG['lr'] = args.lr
    CONFIG['patience'] = args.patience
    CONFIG['target_mae'] = args.target_mae
    
    if _is_main_process(rank):
        print("=" * 60)
        print("统一脊柱侧弯分析模型 - 快速训练")
        print("=" * 60)
    
    if ddp_enabled:
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device(CONFIG['device'])
    use_amp = (args.amp if args.amp is not None else True) and device.type == 'cuda'
    pin_memory = (args.pin_memory if args.pin_memory is not None else device.type == 'cuda')
    num_workers = max(0, args.num_workers)
    batch_size_per_card = CONFIG['batch_size']
    global_batch_size = batch_size_per_card * world_size
    if num_workers == 0:
        prefetch_factor = None
    else:
        prefetch_factor = max(2, args.prefetch_factor)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision('high')

    if _is_main_process(rank):
        print(f"\n设备: {device}")
        if device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(device)}")
        print(
            f"加速配置: amp={use_amp}, num_workers={num_workers}, "
            f"pin_memory={pin_memory}, prefetch_factor={prefetch_factor}, "
            f"ddp={ddp_enabled}, world_size={world_size}"
        )
        print(f"Batch 配置: per_gpu_batch_size={batch_size_per_card}, global_batch_size={global_batch_size}")
    
    data_root = CONFIG['data_root']
    use_real_labels = False
    if not (args.train_list and os.path.isfile(args.train_list) and args.val_list and os.path.isfile(args.val_list)):
        raise RuntimeError(
            "必须提供真实标签列表 train_list/val_list，当前脚本已禁用合成数据模式。"
        )

    # 1. 加载数据：仅使用真实标签列表
    if _is_main_process(rank):
        print("\n[1/4] 使用真实 Cobb 角标签...")
    with open(args.train_list, 'r', encoding='utf-8') as f:
        train_data_list = json.load(f)
    with open(args.val_list, 'r', encoding='utf-8') as f:
        val_data_list = json.load(f)
    train_data_list = [{'point_cloud': x['point_cloud'], 'cobb_angle': float(x['cobb_angle'])} for x in train_data_list]
    val_data_list = [{'point_cloud': x['point_cloud'], 'cobb_angle': float(x['cobb_angle'])} for x in val_data_list]
    if args.max_train is not None and len(train_data_list) > args.max_train:
        train_data_list = stratified_sample(train_data_list, args.max_train, seed=args.subset_seed)
        if _is_main_process(rank):
            print(f"  训练集分层抽样为: {len(train_data_list)} 条")
    if args.max_val is not None and len(val_data_list) > args.max_val:
        val_data_list = stratified_sample(val_data_list, args.max_val, seed=args.subset_seed + 1)
        if _is_main_process(rank):
            print(f"  验证集分层抽样为: {len(val_data_list)} 条")
    if CONFIG.get('use_asymmetry_constraint', False) and CONFIG.get('fit_asymmetry_calibration', True):
        calib = fit_asymmetry_calibration(
            data_root=data_root,
            data_list=train_data_list,
            max_samples=CONFIG.get('asymmetry_fit_max_samples', 200),
            seed=args.subset_seed,
        )
        CONFIG['asymmetry_calibration'] = calib
    use_real_labels = True
    if _is_main_process(rank):
        print(f"  训练集: {len(train_data_list)} 条（真实标签）, 验证集: {len(val_data_list)} 条")
        if CONFIG.get('use_asymmetry_constraint', False) and CONFIG.get('fit_asymmetry_calibration', True):
            print(f"  不对称指数校准: slope={calib['slope']:.4f}, intercept={calib['intercept']:.4f}")
    
    # 2. 创建数据加载器
    if _is_main_process(rank):
        print("\n[2/4] 创建数据加载器...")
    if use_real_labels:
        train_dataset = QuickSpineDataset(
            data_root=data_root,
            data_list=train_data_list,
            num_points=CONFIG['num_points'],
            noise_std=CONFIG['noise_std'],
            augment=True
        )
        val_dataset = QuickSpineDataset(
            data_root=data_root,
            data_list=val_data_list,
            num_points=CONFIG['num_points'],
            noise_std=CONFIG['noise_std'],
            augment=False
        )
    else:
        train_dataset = QuickSpineDataset(
            ply_files=train_files,
            num_points=CONFIG['num_points'],
            noise_std=CONFIG['noise_std'],
            augment=True
        )
        val_dataset = QuickSpineDataset(
            ply_files=val_files,
            num_points=CONFIG['num_points'],
            noise_std=CONFIG['noise_std'],
            augment=False
        )
    
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if ddp_enabled else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if ddp_enabled else None

    train_loader_kwargs = {
        'batch_size': CONFIG['batch_size'],
        'shuffle': (train_sampler is None),
        'sampler': train_sampler,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
    }
    val_loader_kwargs = {
        'batch_size': CONFIG['batch_size'],
        'shuffle': False,
        'sampler': val_sampler,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
    }
    if num_workers > 0:
        train_loader_kwargs['persistent_workers'] = True
        val_loader_kwargs['persistent_workers'] = True
        train_loader_kwargs['prefetch_factor'] = prefetch_factor
        val_loader_kwargs['prefetch_factor'] = prefetch_factor

    train_loader = DataLoader(train_dataset, **train_loader_kwargs)
    val_loader = DataLoader(val_dataset, **val_loader_kwargs)
    
    if CONFIG.get('use_asymmetry_constraint', False):
        try:
            sample = train_dataset[0]
            pts = sample['clean_points'].numpy()
            A = compute_asymmetry_index(pts)
            if A is not None:
                if _is_main_process(rank):
                    print("  不对称指数约束: 可用（pdflow2）")
            else:
                if _is_main_process(rank):
                    print("  不对称指数约束: 不可用（计算返回 None），将跳过该损失")
        except Exception as e:
            if _is_main_process(rank):
                print(f"  不对称指数约束: 不可用（{e}），将跳过该损失")
    
    # 3. 创建模型
    if _is_main_process(rank):
        print("\n[3/4] 创建模型...")
    model_config = {
        'num_points': CONFIG['num_points'],
        'num_group': CONFIG['num_group'],
        'group_size': CONFIG['group_size'],
        'embed_dim': CONFIG['embed_dim'],
        'depth': CONFIG['depth'],
        'num_heads': CONFIG['num_heads'],
        'use_denoising': CONFIG['use_denoising'],
        'use_spine_aware': CONFIG['use_spine_aware'],
        'use_kalman': CONFIG['use_kalman'],
        'use_flow_geo_condition': CONFIG.get('use_flow_geo_condition', True),
        'use_task_uncertainty_calibration': CONFIG.get('use_task_uncertainty_calibration', True),
        'use_fused_cobb_as_final': CONFIG.get('use_fused_cobb_as_final', True),
        'nflow_module': CONFIG['nflow_module'],
        'aug_channel': CONFIG['aug_channel'],
        'use_encoder_mask': False,  # 关闭 encoder mask，使 keypoint/centerline 与 center 维度一致，几何损失可参与训练
    }
    
    model = UnifiedSpineAnalysisModel(model_config).to(device)
    if ddp_enabled:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    params = sum(p.numel() for p in model.parameters())
    if _is_main_process(rank):
        print(f"  模型参数量: {params:,}")
    
    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=CONFIG['lr'],
        weight_decay=CONFIG['weight_decay']
    )
    # Warmup + 余弦退火
    warmup = CONFIG.get('lr_warmup', 5)
    lr_min = CONFIG.get('lr_min', 1e-6)
    def _lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, CONFIG['num_epochs'] - warmup)
        return lr_min / CONFIG['lr'] + (1 - lr_min / CONFIG['lr']) * 0.5 * (1 + np.cos(np.pi * progress))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    
    # 4. 训练（早停 + 只保存最佳）
    if _is_main_process(rank):
        print("\n[4/4] 开始训练（早停 + 最佳 checkpoint）...")
        print("-" * 60)
        print(f"{'Epoch':<8} {'Loss':<12} {'Train MAE':<12} {'Val MAE':<12} {'Recon Err':<12} {'Time':<10}")
        print("-" * 60)
    
    best_val_mae = float('inf')
    best_epoch = 0
    patience = CONFIG.get('patience', 40)
    epochs_no_improve = 0
    best_state = None
    
    for epoch in range(1, CONFIG['num_epochs'] + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        start_time = time.time()
        
        train_loss, train_mae = train_epoch(model, train_loader, optimizer, device, use_amp=use_amp, scaler=scaler)
        val_mae, recon_error = validate(model, val_loader, device, use_amp=use_amp)
        scheduler.step()
        
        elapsed = time.time() - start_time
        
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            epochs_no_improve = 0
            state_to_save = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
            best_state = {k: v.cpu().clone() for k, v in state_to_save.items()}
            marker = " *"
        else:
            epochs_no_improve += 1
            marker = ""
        
        if _is_main_process(rank):
            print(f"{epoch:<8} {train_loss:<12.4f} {train_mae:<12.2f}° {val_mae:<12.2f}° {recon_error:<12.4f} {elapsed:<10.1f}s{marker}")
        
        target = CONFIG.get('target_mae')
        if target is not None and best_val_mae <= target:
            if _is_main_process(rank):
                print(f"\n已达成目标验证 MAE ≤ {target}°。")
            break
        if epochs_no_improve >= patience:
            if _is_main_process(rank):
                print(f"\n早停：验证 MAE 连续 {patience} 轮未改善。")
            break
    
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    # 恢复最佳参数并保存（仅主进程）
    if _is_main_process(rank):
        if best_state is not None:
            if isinstance(model, DDP):
                model.module.load_state_dict(best_state)
            else:
                model.load_state_dict(best_state)
        save_name = getattr(args, 'save_name', 'quick_model')
        if not save_name.endswith('.pth'):
            save_name = save_name + '.pth'
        save_path = os.path.join(os.path.dirname(__file__), save_name)
        state_to_save = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
        torch.save({
            'model_state_dict': state_to_save,
            'config': model_config,
            'best_val_mae': best_val_mae,
            'best_epoch': best_epoch
        }, save_path)
        print("-" * 60)
        print(f"\n✓ 训练完成！最佳验证 MAE: {best_val_mae:.2f}° (Epoch {best_epoch})")
        print(f"模型已保存到: {save_path}")
        
        # 测试推理
        print("\n[测试推理]")
        model.eval()
        with torch.no_grad():
            sample = val_dataset[0]
            noisy = sample['noisy_points'].unsqueeze(0).to(device, non_blocking=True)
            clean = sample['clean_points'].unsqueeze(0).to(device, non_blocking=True)

            with _autocast_context(device, use_amp):
                outputs = model(noisy, clean, training=False)
            
            pred_cobb = outputs['cobb_angle'].item()
            true_cobb = sample['targets']['cobb_angle'].item()
            
            print(f"  文件: {sample['file']}")
            print(f"  预测 Cobb 角: {pred_cobb:.2f}°")
            print(f"  真实 Cobb 角: {true_cobb:.2f}°")
            print(f"  误差: {abs(pred_cobb - true_cobb):.2f}°")

    _cleanup_distributed()


if __name__ == '__main__':
    rank_seed_offset = int(os.environ.get('RANK', '0'))
    seed = 42 + rank_seed_offset
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    try:
        main()
    finally:
        _cleanup_distributed()
