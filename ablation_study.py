"""
消融实验脚本
对比不同去噪方法和模块组合的效果

实验设计：
1. 去噪方法对比：PD-Flow vs PointDif Diffusion vs 联合使用
2. 特征编码器对比：KNN卷积 vs Transformer vs 联合
3. 脊柱感知模块消融
4. 卡尔曼滤波消融
5. 多任务学习消融
6. 损失函数消融
"""

import os
import sys
import json
import argparse
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.unified_model import (
    UnifiedSpineAnalysisModel,
    DenoiseFlowBackbone,
    PointDifEncoder,
    SpineAwareDiffusionOperator,
    KalmanSmoother,
    MultiTaskHead,
    Disentanglement
)
from datasets.unified_spine_dataset import UnifiedSpineDataset
from losses.unified_loss import UnifiedSpineLoss, create_loss_function


# ==================== 去噪方法实现 ====================

class DiffusionDenoiser(nn.Module):
    """
    PointDif 风格的扩散去噪器
    基于 CPDM (Conditional Point Diffusion Model)
    """
    
    def __init__(self, 
                 num_steps: int = 1000,
                 beta_start: float = 0.0001,
                 beta_end: float = 0.02,
                 cond_dim: int = 384,
                 use_local_aware: bool = True):
        super().__init__()
        
        self.num_steps = num_steps
        self.cond_dim = cond_dim
        self.use_local_aware = use_local_aware
        
        # 噪声调度
        betas = torch.linspace(beta_start, beta_end, num_steps)
        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        
        # 去噪网络
        self.denoising_net = nn.Sequential(
            nn.Linear(3 + cond_dim + 3, 256),  # point + condition + time
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 3)
        )
        
        # 条件编码器
        self.cond_encoder = nn.Sequential(
            nn.Linear(3, 128),
            nn.ReLU(),
            nn.Linear(128, cond_dim)
        )
        
        # 局部感知（可选）
        if use_local_aware:
            self.local_net = nn.Sequential(
                nn.Linear(6, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Softplus()
            )
    
    def get_loss(self, clean_points: torch.Tensor) -> torch.Tensor:
        """训练损失"""
        B, N, _ = clean_points.shape
        device = clean_points.device
        
        # 随机时间步
        t = torch.randint(0, self.num_steps, (B,), device=device)
        
        # 获取 alpha_bar
        alpha_bar = self.alphas_cumprod[t].view(-1, 1, 1)
        
        # 添加噪声
        noise = torch.randn_like(clean_points)
        noisy_points = torch.sqrt(alpha_bar) * clean_points + torch.sqrt(1 - alpha_bar) * noise
        
        # 条件
        cond = self.cond_encoder(clean_points.mean(dim=1))  # 简单的全局条件
        
        # 时间嵌入
        t_emb = torch.stack([
            t.float() / self.num_steps,
            torch.sin(t.float() / self.num_steps * 3.14159),
            torch.cos(t.float() / self.num_steps * 3.14159)
        ], dim=-1)  # (B, 3)
        
        # 预测噪声
        cond_expanded = cond.unsqueeze(1).expand(-1, N, -1)
        t_expanded = t_emb.unsqueeze(1).expand(-1, N, -1)
        
        net_input = torch.cat([noisy_points, cond_expanded, t_expanded], dim=-1)
        pred_noise = self.denoising_net(net_input)
        
        # MSE 损失
        loss = torch.mean((pred_noise - noise) ** 2)
        
        return loss
    
    @torch.no_grad()
    def denoise(self, noisy_points: torch.Tensor, num_inference_steps: int = 50) -> torch.Tensor:
        """去噪采样"""
        B, N, _ = noisy_points.shape
        device = noisy_points.device
        
        x = noisy_points
        
        # 条件
        cond = self.cond_encoder(noisy_points.mean(dim=1))
        
        # 简化的 DDIM 采样
        step_size = self.num_steps // num_inference_steps
        timesteps = list(range(self.num_steps - 1, 0, -step_size))
        
        for t in timesteps:
            t_tensor = torch.full((B,), t, device=device)
            alpha_bar = self.alphas_cumprod[t]
            
            # 时间嵌入
            t_emb = torch.stack([
                t_tensor.float() / self.num_steps,
                torch.sin(t_tensor.float() / self.num_steps * 3.14159),
                torch.cos(t_tensor.float() / self.num_steps * 3.14159)
            ], dim=-1)
            
            cond_expanded = cond.unsqueeze(1).expand(-1, N, -1)
            t_expanded = t_emb.unsqueeze(1).expand(-1, N, -1)
            
            net_input = torch.cat([x, cond_expanded, t_expanded], dim=-1)
            pred_noise = self.denoising_net(net_input)
            
            # 预测 x0
            pred_x0 = (x - torch.sqrt(1 - alpha_bar) * pred_noise) / torch.sqrt(alpha_bar)
            
            # 下一步
            if t > step_size:
                alpha_bar_prev = self.alphas_cumprod[t - step_size]
                x = torch.sqrt(alpha_bar_prev) * pred_x0 + \
                    torch.sqrt(1 - alpha_bar_prev) * pred_noise
            else:
                x = pred_x0
        
        return x


class NoDenoiser(nn.Module):
    """无去噪基线"""
    
    def forward(self, x):
        return x, torch.tensor(0.0), torch.tensor(0.0)
    
    def denoise(self, x):
        return x


# ==================== 消融模型变体 ====================

class AblationModel(nn.Module):
    """
    消融实验模型
    可以灵活开关各个模块
    """
    
    def __init__(self, config: dict):
        super().__init__()
        
        self.config = config
        
        # 去噪方法选择
        self.denoise_method = config.get('denoise_method', 'pdflow')  # 'pdflow', 'diffusion', 'both', 'none'
        
        # 模块开关
        self.use_spine_aware = config.get('use_spine_aware', True)
        self.use_kalman = config.get('use_kalman', True)
        self.use_transformer = config.get('use_transformer', True)
        self.use_multitask = config.get('use_multitask', True)
        
        # 参数
        self.num_points = config.get('num_points', 1024)
        self.num_group = config.get('num_group', 64)
        self.embed_dim = config.get('embed_dim', 384)
        
        # 初始化模块
        self._build_modules()
    
    def _build_modules(self):
        """构建模块"""
        
        # 1. 去噪模块
        if self.denoise_method == 'pdflow':
            self.denoiser = DenoiseFlowBackbone(
                disentangle=Disentanglement.LCC,
                nflow_module=8
            )
        elif self.denoise_method == 'diffusion':
            self.denoiser = DiffusionDenoiser(
                num_steps=1000,
                cond_dim=self.embed_dim,
                use_local_aware=self.use_spine_aware
            )
        elif self.denoise_method == 'both':
            self.denoiser_flow = DenoiseFlowBackbone(
                disentangle=Disentanglement.LCC,
                nflow_module=8
            )
            self.denoiser_diff = DiffusionDenoiser(
                num_steps=500,
                cond_dim=self.embed_dim
            )
        else:
            self.denoiser = NoDenoiser()
        
        # 2. 脊柱感知模块
        if self.use_spine_aware:
            self.spine_operator = SpineAwareDiffusionOperator(dim=3)
        
        # 3. 卡尔曼滤波
        if self.use_kalman:
            self.kalman = KalmanSmoother(dim=3, use_adaptive=True)
        
        # 4. 编码器
        if self.use_transformer:
            self.encoder = PointDifEncoder(
                num_group=self.num_group,
                embed_dim=self.embed_dim
            )
        else:
            # 简单的 PointNet 编码器
            self.encoder = SimplePointNetEncoder(
                num_group=self.num_group,
                embed_dim=self.embed_dim
            )
        
        # 5. 输出头
        if self.use_multitask:
            self.output_head = MultiTaskHead(
                embed_dim=self.embed_dim,
                num_group=self.num_group
            )
        else:
            # 仅 Cobb 角回归
            self.output_head = SimpleCobbHead(embed_dim=self.embed_dim)
    
    def forward(self, pts, clean_pts=None, targets=None, training=True):
        outputs = {}
        
        # 1. 去噪
        if self.denoise_method == 'pdflow':
            denoised, nll, disentangle_loss = self.denoiser(pts, clean_pts)
            outputs['nll'] = nll
            outputs['disentangle_loss'] = disentangle_loss
        elif self.denoise_method == 'diffusion':
            if training and clean_pts is not None:
                diff_loss = self.denoiser.get_loss(clean_pts)
                outputs['diffusion_loss'] = diff_loss
            denoised = self.denoiser.denoise(pts)
        elif self.denoise_method == 'both':
            # 先用 Flow 去噪，再用 Diffusion 精细化
            flow_denoised, nll, disentangle_loss = self.denoiser_flow(pts, clean_pts)
            if training and clean_pts is not None:
                diff_loss = self.denoiser_diff.get_loss(clean_pts)
                outputs['diffusion_loss'] = diff_loss
            denoised = self.denoiser_diff.denoise(flow_denoised)
            outputs['nll'] = nll
            outputs['disentangle_loss'] = disentangle_loss
        else:
            denoised = pts
        
        # 2. 卡尔曼滤波
        if self.use_kalman:
            denoised = self.kalman(pts, denoised)
        
        outputs['denoised_points'] = denoised
        
        # 3. 脊柱感知特征
        if self.use_spine_aware:
            noise_weights, spine_info = self.spine_operator(denoised)
            outputs['spine_info'] = spine_info
        
        # 4. 编码
        tokens, center, mask = self.encoder(denoised, use_mask=training)
        
        cls_token = tokens[:, 0]
        patch_tokens = tokens[:, 1:]
        
        outputs['center'] = center
        
        # 5. 输出
        if self.use_multitask:
            task_outputs = self.output_head(cls_token, patch_tokens)
            outputs.update(task_outputs)
        else:
            cobb = self.output_head(cls_token)
            outputs['cobb_angle'] = cobb
        
        return outputs


class SimplePointNetEncoder(nn.Module):
    """简单的 PointNet 编码器（消融对比用）"""
    
    def __init__(self, num_group: int = 64, embed_dim: int = 384):
        super().__init__()
        self.num_group = num_group
        self.embed_dim = embed_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim)
        )
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
    
    def forward(self, pts, use_mask=False):
        B, N, _ = pts.shape
        
        # 简单编码
        feat = self.mlp(pts)  # (B, N, embed_dim)
        
        # 下采样到 num_group
        idx = torch.linspace(0, N-1, self.num_group, dtype=torch.long, device=pts.device)
        patch_tokens = feat[:, idx]  # (B, num_group, embed_dim)
        center = pts[:, idx]
        
        # 添加 CLS
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, patch_tokens], dim=1)
        
        return tokens, center, None


class SimpleCobbHead(nn.Module):
    """简单的 Cobb 角回归头（消融对比用）"""
    
    def __init__(self, embed_dim: int = 384):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    
    def forward(self, cls_token):
        return self.head(cls_token)


# ==================== 消融实验配置 ====================

ABLATION_EXPERIMENTS = {
    # 实验1：去噪方法对比
    'denoise_comparison': [
        {'name': 'no_denoise', 'denoise_method': 'none', 'use_spine_aware': True, 'use_kalman': False},
        {'name': 'pdflow_only', 'denoise_method': 'pdflow', 'use_spine_aware': True, 'use_kalman': False},
        {'name': 'diffusion_only', 'denoise_method': 'diffusion', 'use_spine_aware': True, 'use_kalman': False},
        {'name': 'pdflow_kalman', 'denoise_method': 'pdflow', 'use_spine_aware': True, 'use_kalman': True},
        {'name': 'diffusion_kalman', 'denoise_method': 'diffusion', 'use_spine_aware': True, 'use_kalman': True},
        {'name': 'both_denoisers', 'denoise_method': 'both', 'use_spine_aware': True, 'use_kalman': True},
    ],
    
    # 实验2：脊柱感知模块消融
    'spine_aware_ablation': [
        {'name': 'without_spine_aware', 'denoise_method': 'pdflow', 'use_spine_aware': False, 'use_kalman': True},
        {'name': 'with_spine_aware', 'denoise_method': 'pdflow', 'use_spine_aware': True, 'use_kalman': True},
    ],
    
    # 实验3：卡尔曼滤波消融
    'kalman_ablation': [
        {'name': 'without_kalman', 'denoise_method': 'pdflow', 'use_spine_aware': True, 'use_kalman': False},
        {'name': 'with_kalman', 'denoise_method': 'pdflow', 'use_spine_aware': True, 'use_kalman': True},
    ],
    
    # 实验4：编码器对比
    'encoder_comparison': [
        {'name': 'pointnet_encoder', 'denoise_method': 'pdflow', 'use_transformer': False},
        {'name': 'transformer_encoder', 'denoise_method': 'pdflow', 'use_transformer': True},
    ],
    
    # 实验5：多任务学习消融
    'multitask_ablation': [
        {'name': 'cobb_only', 'denoise_method': 'pdflow', 'use_multitask': False},
        {'name': 'full_multitask', 'denoise_method': 'pdflow', 'use_multitask': True},
    ],
    
    # 实验6：噪声级别敏感性
    'noise_sensitivity': [
        {'name': 'noise_0.01', 'denoise_method': 'pdflow', 'noise_std': 0.01},
        {'name': 'noise_0.02', 'denoise_method': 'pdflow', 'noise_std': 0.02},
        {'name': 'noise_0.05', 'denoise_method': 'pdflow', 'noise_std': 0.05},
        {'name': 'noise_0.10', 'denoise_method': 'pdflow', 'noise_std': 0.10},
    ],
    
    # 实验7：完整消融（逐步添加模块）
    'progressive_ablation': [
        {'name': 'baseline', 'denoise_method': 'none', 'use_spine_aware': False, 'use_kalman': False, 'use_transformer': False, 'use_multitask': False},
        {'name': '+transformer', 'denoise_method': 'none', 'use_spine_aware': False, 'use_kalman': False, 'use_transformer': True, 'use_multitask': False},
        {'name': '+pdflow', 'denoise_method': 'pdflow', 'use_spine_aware': False, 'use_kalman': False, 'use_transformer': True, 'use_multitask': False},
        {'name': '+spine_aware', 'denoise_method': 'pdflow', 'use_spine_aware': True, 'use_kalman': False, 'use_transformer': True, 'use_multitask': False},
        {'name': '+kalman', 'denoise_method': 'pdflow', 'use_spine_aware': True, 'use_kalman': True, 'use_transformer': True, 'use_multitask': False},
        {'name': '+multitask (full)', 'denoise_method': 'pdflow', 'use_spine_aware': True, 'use_kalman': True, 'use_transformer': True, 'use_multitask': True},
    ],
}


# ==================== 评估指标 ====================

def compute_metrics(outputs: Dict, targets: Dict, clean_points: torch.Tensor = None) -> Dict:
    """计算评估指标"""
    metrics = {}
    
    # Cobb 角误差
    if 'cobb_angle' in outputs and 'cobb_angle' in targets:
        pred = outputs['cobb_angle'].squeeze()
        target = targets['cobb_angle'].squeeze()
        
        mae = torch.abs(pred - target).mean().item()
        rmse = torch.sqrt(((pred - target) ** 2).mean()).item()
        
        metrics['cobb_mae'] = mae
        metrics['cobb_rmse'] = rmse
        
        # 分级准确率
        pred_severity = classify_severity(pred)
        target_severity = classify_severity(target)
        accuracy = (pred_severity == target_severity).float().mean().item()
        metrics['severity_accuracy'] = accuracy
    
    # 去噪质量（如果有干净点云）
    if 'denoised_points' in outputs and clean_points is not None:
        denoised = outputs['denoised_points']
        cd = chamfer_distance(denoised, clean_points)
        metrics['chamfer_distance'] = cd.item()
    
    # 端椎检测准确率
    if 'end_vertebrae_logits' in outputs and 'end_vertebrae_labels' in targets:
        pred_labels = outputs['end_vertebrae_logits'].argmax(dim=-1)
        target_labels = targets['end_vertebrae_labels']
        accuracy = (pred_labels == target_labels).float().mean().item()
        metrics['vertebrae_accuracy'] = accuracy
    
    return metrics


def classify_severity(cobb_angle: torch.Tensor) -> torch.Tensor:
    """Cobb 角分级"""
    severity = torch.zeros_like(cobb_angle, dtype=torch.long)
    severity[cobb_angle >= 10] = 1
    severity[cobb_angle >= 25] = 2
    severity[cobb_angle >= 40] = 3
    return severity


def chamfer_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Chamfer Distance"""
    diff = pred.unsqueeze(2) - target.unsqueeze(1)
    dist = (diff ** 2).sum(dim=-1)
    
    min_pred = dist.min(dim=2)[0].mean()
    min_target = dist.min(dim=1)[0].mean()
    
    return min_pred + min_target


# ==================== 训练和评估 ====================

def train_ablation_model(config: dict, 
                         train_loader: DataLoader,
                         val_loader: DataLoader,
                         epochs: int = 50,
                         device: str = 'cuda') -> Dict:
    """训练单个消融模型"""
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = AblationModel(config).to(device)
    
    # 损失函数
    if config.get('use_multitask', True):
        loss_fn = UnifiedSpineLoss()
    else:
        loss_fn = nn.HuberLoss(delta=5.0)
    
    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_mae = float('inf')
    history = {'train_loss': [], 'val_mae': [], 'val_rmse': []}
    
    for epoch in range(epochs):
        # 训练
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            points = batch['points'].to(device)
            clean_points = batch['clean_points'].to(device)
            targets = {k: v.to(device) for k, v in batch['targets'].items()}
            
            outputs = model(points, clean_points, targets, training=True)
            
            if config.get('use_multitask', True):
                losses = loss_fn(outputs, targets, clean_points)
                loss = losses['total_loss']
            else:
                loss = loss_fn(outputs['cobb_angle'], targets['cobb_angle'])
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        history['train_loss'].append(avg_loss)
        
        # 验证
        model.eval()
        all_metrics = []
        
        with torch.no_grad():
            for batch in val_loader:
                points = batch['points'].to(device)
                clean_points = batch['clean_points'].to(device)
                targets = {k: v.to(device) for k, v in batch['targets'].items()}
                
                outputs = model(points, clean_points, targets, training=False)
                metrics = compute_metrics(outputs, targets, clean_points)
                all_metrics.append(metrics)
        
        # 汇总指标
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
        
        history['val_mae'].append(avg_metrics.get('cobb_mae', 0))
        history['val_rmse'].append(avg_metrics.get('cobb_rmse', 0))
        
        if avg_metrics.get('cobb_mae', float('inf')) < best_mae:
            best_mae = avg_metrics['cobb_mae']
        
        if epoch % 10 == 0:
            print(f"  Epoch {epoch}: Loss={avg_loss:.4f}, MAE={avg_metrics.get('cobb_mae', 0):.4f}")
    
    return {
        'best_mae': best_mae,
        'final_metrics': avg_metrics,
        'history': history
    }


def run_ablation_study(experiment_name: str,
                       data_root: str,
                       train_list: str,
                       val_list: str,
                       output_dir: str,
                       epochs: int = 50,
                       batch_size: int = 16):
    """运行消融实验"""
    
    print(f"\n{'='*60}")
    print(f"运行消融实验: {experiment_name}")
    print(f"{'='*60}\n")
    
    # 创建输出目录
    exp_dir = os.path.join(output_dir, experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    
    # 获取实验配置
    if experiment_name not in ABLATION_EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment_name}")
    
    experiment_configs = ABLATION_EXPERIMENTS[experiment_name]
    
    # 基础数据配置
    base_config = {
        'num_points': 1024,
        'num_group': 64,
        'embed_dim': 384,
        'use_transformer': True,
        'use_multitask': True
    }
    
    results = {}
    
    for exp_config in experiment_configs:
        name = exp_config['name']
        print(f"\n--- 配置: {name} ---")
        
        # 合并配置
        config = {**base_config, **exp_config}
        noise_std = config.pop('noise_std', 0.02)
        
        # 创建数据集
        train_dataset = UnifiedSpineDataset(
            data_root=data_root,
            data_list_path=train_list,
            npoints=config['num_points'],
            noise_std=noise_std,
            augment=True
        )
        
        val_dataset = UnifiedSpineDataset(
            data_root=data_root,
            data_list_path=val_list,
            npoints=config['num_points'],
            noise_std=noise_std,
            augment=False
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # 训练
        result = train_ablation_model(
            config, train_loader, val_loader, epochs=epochs
        )
        
        results[name] = {
            'config': config,
            'best_mae': result['best_mae'],
            'final_metrics': result['final_metrics']
        }
        
        print(f"  最佳 MAE: {result['best_mae']:.4f}")
    
    # 保存结果
    results_path = os.path.join(exp_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # 打印对比表
    print(f"\n{'='*60}")
    print(f"实验结果对比: {experiment_name}")
    print(f"{'='*60}")
    print(f"{'配置名称':<30} {'Cobb MAE':<12} {'CD':<12} {'分级准确率':<12}")
    print("-" * 66)
    
    for name, result in results.items():
        metrics = result['final_metrics']
        mae = metrics.get('cobb_mae', 0)
        cd = metrics.get('chamfer_distance', 0)
        acc = metrics.get('severity_accuracy', 0)
        print(f"{name:<30} {mae:<12.4f} {cd:<12.6f} {acc:<12.4f}")
    
    return results


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description='消融实验')
    
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--train_list', type=str, required=True)
    parser.add_argument('--val_list', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./ablation_results')
    
    parser.add_argument('--experiment', type=str, default='all',
                       choices=['all', 'denoise_comparison', 'spine_aware_ablation',
                               'kalman_ablation', 'encoder_comparison', 
                               'multitask_ablation', 'noise_sensitivity',
                               'progressive_ablation'])
    
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=16)
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.experiment == 'all':
        experiments = list(ABLATION_EXPERIMENTS.keys())
    else:
        experiments = [args.experiment]
    
    all_results = {}
    
    for exp_name in experiments:
        results = run_ablation_study(
            experiment_name=exp_name,
            data_root=args.data_root,
            train_list=args.train_list,
            val_list=args.val_list,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size
        )
        all_results[exp_name] = results
    
    # 保存所有结果
    with open(os.path.join(args.output_dir, 'all_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print("\n消融实验完成！")


if __name__ == '__main__':
    main()
