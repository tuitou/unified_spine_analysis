"""
统一脊柱侧弯分析模型训练脚本

支持：
1. 端到端训练（去噪 + 多任务）
2. 分阶段训练（先去噪预训练，再微调多任务）
3. 多种训练策略
"""

import os
import sys
import argparse
import json
import logging
from datetime import datetime
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.unified_model import UnifiedSpineAnalysisModel, create_unified_model
from datasets.unified_spine_dataset import UnifiedSpineDataset, SpineDataModule
from losses.unified_loss import UnifiedSpineLoss, DenoiseOnlyLoss, create_loss_function


def setup_logging(log_dir: str) -> logging.Logger:
    """设置日志"""
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger('train')
    logger.setLevel(logging.INFO)
    
    # 文件处理器
    fh = logging.FileHandler(os.path.join(log_dir, 'train.log'))
    fh.setLevel(logging.INFO)
    
    # 控制台处理器
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # 格式化器
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer,
                    scheduler, epoch: int, best_metric: float,
                    save_path: str, is_best: bool = False):
    """保存检查点"""
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_metric': best_metric
    }
    
    torch.save(state, save_path)
    
    if is_best:
        best_path = save_path.replace('.pth', '_best.pth')
        torch.save(state, best_path)


def load_checkpoint(model: nn.Module, optimizer: optim.Optimizer,
                    scheduler, checkpoint_path: str, device: torch.device):
    """加载检查点"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint['epoch'], checkpoint['best_metric']


def train_one_epoch(model: nn.Module, 
                    dataloader: DataLoader,
                    loss_fn: nn.Module,
                    optimizer: optim.Optimizer,
                    device: torch.device,
                    epoch: int,
                    logger: logging.Logger,
                    writer: SummaryWriter,
                    grad_clip: float = 1.0) -> Dict[str, float]:
    """训练一个 epoch"""
    model.train()
    
    total_loss = 0.0
    total_cobb_mae = 0.0
    total_detection_acc = 0.0
    num_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
        # 数据移动到设备
        points = batch['points'].to(device)
        clean_points = batch['clean_points'].to(device)
        targets = {k: v.to(device) for k, v in batch['targets'].items()}
        
        # 前向传播
        outputs = model(points, clean_points, targets, training=True)
        
        # 计算损失
        losses = loss_fn(outputs, targets, clean_points)
        loss = losses['total_loss']
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        if 'cobb_mae' in losses:
            total_cobb_mae += losses['cobb_mae'].item()
        if 'detection_accuracy' in losses:
            total_detection_acc += losses['detection_accuracy'].item()
        num_batches += 1
        
        # 日志
        if batch_idx % 10 == 0:
            logger.info(f'Epoch {epoch} [{batch_idx}/{len(dataloader)}] '
                       f'Loss: {loss.item():.4f}')
        
        # TensorBoard
        global_step = epoch * len(dataloader) + batch_idx
        writer.add_scalar('Train/Loss', loss.item(), global_step)
        
        for key, value in losses.items():
            if isinstance(value, torch.Tensor) and key != 'total_loss':
                writer.add_scalar(f'Train/{key}', value.item(), global_step)
    
    metrics = {
        'loss': total_loss / num_batches,
        'cobb_mae': total_cobb_mae / num_batches,
        'detection_acc': total_detection_acc / num_batches
    }
    
    return metrics


@torch.no_grad()
def validate(model: nn.Module,
             dataloader: DataLoader,
             loss_fn: nn.Module,
             device: torch.device,
             epoch: int,
             logger: logging.Logger,
             writer: SummaryWriter) -> Dict[str, float]:
    """验证"""
    model.eval()
    
    total_loss = 0.0
    total_cobb_mae = 0.0
    total_detection_acc = 0.0
    all_cobb_pred = []
    all_cobb_target = []
    num_batches = 0
    
    for batch in dataloader:
        points = batch['points'].to(device)
        clean_points = batch['clean_points'].to(device)
        targets = {k: v.to(device) for k, v in batch['targets'].items()}
        
        # 前向传播
        outputs = model(points, clean_points, targets, training=False)
        
        # 计算损失
        losses = loss_fn(outputs, targets, clean_points)
        
        total_loss += losses['total_loss'].item()
        if 'cobb_mae' in losses:
            total_cobb_mae += losses['cobb_mae'].item()
        if 'detection_accuracy' in losses:
            total_detection_acc += losses['detection_accuracy'].item()
        
        # 收集 Cobb 角预测
        if 'cobb_angle' in outputs:
            all_cobb_pred.append(outputs['cobb_angle'].cpu())
            all_cobb_target.append(targets['cobb_angle'].cpu())
        
        num_batches += 1
    
    # 计算整体指标
    metrics = {
        'loss': total_loss / num_batches,
        'cobb_mae': total_cobb_mae / num_batches,
        'detection_acc': total_detection_acc / num_batches
    }
    
    # 计算 Cobb 角相关指标
    if all_cobb_pred:
        cobb_pred = torch.cat(all_cobb_pred, dim=0).squeeze()
        cobb_target = torch.cat(all_cobb_target, dim=0).squeeze()
        
        # MAE
        mae = torch.abs(cobb_pred - cobb_target).mean().item()
        metrics['cobb_mae'] = mae
        
        # RMSE
        rmse = torch.sqrt(((cobb_pred - cobb_target) ** 2).mean()).item()
        metrics['cobb_rmse'] = rmse
        
        # 相关系数
        if len(cobb_pred) > 1:
            correlation = np.corrcoef(cobb_pred.numpy(), cobb_target.numpy())[0, 1]
            metrics['cobb_correlation'] = correlation
    
    # TensorBoard
    for key, value in metrics.items():
        writer.add_scalar(f'Val/{key}', value, epoch)
    
    logger.info(f'Validation Epoch {epoch}: '
               f'Loss: {metrics["loss"]:.4f}, '
               f'Cobb MAE: {metrics["cobb_mae"]:.4f}')
    
    return metrics


def train(args):
    """主训练函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    if not args.train_list or not args.val_list:
        raise RuntimeError("train/val 模式必须提供真实标签列表 --train_list 和 --val_list。")
    if not os.path.isfile(args.train_list) or not os.path.isfile(args.val_list):
        raise FileNotFoundError("train_list 或 val_list 文件不存在，请检查路径。")
    
    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'run_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logging(output_dir)
    logger.info(f"Arguments: {args}")
    
    # TensorBoard
    writer = SummaryWriter(os.path.join(output_dir, 'tensorboard'))
    
    # 保存配置
    config = vars(args)
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # 创建模型配置
    model_config = {
        'num_points': args.num_points,
        'num_group': args.num_group,
        'group_size': args.group_size,
        'embed_dim': args.embed_dim,
        'depth': args.depth,
        'num_heads': args.num_heads,
        'use_denoising': args.use_denoising,
        'use_spine_aware': args.use_spine_aware,
        'use_kalman': args.use_kalman,
        'use_flow_geo_condition': args.use_flow_geo_condition,
        'use_task_uncertainty_calibration': args.use_task_uncertainty_calibration,
        'use_fused_cobb_as_final': args.use_fused_cobb_as_final,
        'nflow_module': args.nflow_module,
        'aug_channel': args.aug_channel,
        'mask_ratio': args.mask_ratio
    }
    
    # 创建模型
    model = create_unified_model(model_config)
    model = model.to(device)
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建数据集
    train_dataset = UnifiedSpineDataset(
        data_root=args.data_root,
        data_list_path=args.train_list,
        h5_path=args.h5_path,
        npoints=args.num_points,
        num_group=args.num_group,
        split='train',
        noise_std=args.noise_std,
        augment=True
    )
    
    val_dataset = UnifiedSpineDataset(
        data_root=args.data_root,
        data_list_path=args.val_list,
        h5_path=args.h5_path,
        npoints=args.num_points,
        num_group=args.num_group,
        split='val',
        noise_std=0.0,
        augment=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # 创建损失函数
    loss_fn = create_loss_function(
        loss_type=args.loss_type,
        use_uncertainty=args.use_uncertainty,
        use_focal_loss=args.use_focal_loss,
        use_huber_loss=args.use_huber_loss,
        use_task_uncertainty_calibration=args.use_task_uncertainty_calibration,
        cobb_weight=args.cobb_weight,
        detection_weight=args.detection_weight,
        keypoint_weight=args.keypoint_weight,
        centerline_weight=args.centerline_weight,
        geo_inner_weight=args.geo_inner_weight,
        calibration_weight=args.calibration_weight,
        fused_cobb_weight=args.fused_cobb_weight
    )
    
    # 创建优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器
    if args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
        )
    elif args.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=args.step_size, gamma=args.gamma
        )
    else:
        scheduler = None
    
    # 加载检查点
    start_epoch = 0
    best_metric = float('inf')
    
    if args.resume:
        start_epoch, best_metric = load_checkpoint(
            model, optimizer, scheduler, args.resume, device
        )
        logger.info(f"Resumed from epoch {start_epoch}, best metric: {best_metric:.4f}")
    
    # 训练循环
    for epoch in range(start_epoch, args.epochs):
        logger.info(f"\n{'='*50}")
        logger.info(f"Epoch {epoch + 1}/{args.epochs}")
        logger.info(f"{'='*50}")
        
        # 训练
        train_metrics = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device,
            epoch, logger, writer, args.grad_clip
        )
        
        # 验证
        val_metrics = validate(
            model, val_loader, loss_fn, device, epoch, logger, writer
        )
        
        # 更新学习率
        if scheduler:
            scheduler.step()
            writer.add_scalar('Train/LR', scheduler.get_last_lr()[0], epoch)
        
        # 保存检查点
        is_best = val_metrics['cobb_mae'] < best_metric
        if is_best:
            best_metric = val_metrics['cobb_mae']
            logger.info(f"New best Cobb MAE: {best_metric:.4f}")
        
        save_checkpoint(
            model, optimizer, scheduler, epoch + 1, best_metric,
            os.path.join(output_dir, 'checkpoint.pth'), is_best
        )
        
        # 定期保存
        if (epoch + 1) % args.save_freq == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch + 1, best_metric,
                os.path.join(output_dir, f'checkpoint_epoch{epoch+1}.pth')
            )
    
    logger.info(f"\nTraining completed. Best Cobb MAE: {best_metric:.4f}")
    writer.close()
    
    return best_metric


def pretrain_denoising(args):
    """预训练去噪模块"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'pretrain_denoise_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    logger = setup_logging(output_dir)
    writer = SummaryWriter(os.path.join(output_dir, 'tensorboard'))
    
    # 创建模型（仅使用去噪部分）
    model_config = {
        'num_points': args.num_points,
        'use_denoising': True,
        'use_spine_aware': False,
        'use_kalman': args.use_kalman,
        'use_flow_geo_condition': args.use_flow_geo_condition,
        'use_task_uncertainty_calibration': args.use_task_uncertainty_calibration,
        'use_fused_cobb_as_final': args.use_fused_cobb_as_final,
        'nflow_module': args.nflow_module
    }
    
    model = create_unified_model(model_config)
    model = model.to(device)
    
    # 创建数据集
    train_dataset = UnifiedSpineDataset(
        data_root=args.data_root,
        h5_path=args.h5_path,
        npoints=args.num_points,
        split='train',
        noise_std=args.noise_std,
        augment=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # 去噪专用损失
    loss_fn = DenoiseOnlyLoss(
        nll_weight=1e-6,
        emd_weight=0.1,
        consistency_weight=10.0
    )
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_loss = float('inf')
    
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            points = batch['points'].to(device)
            clean_points = batch['clean_points'].to(device)
            
            # 前向传播（仅去噪）
            outputs = model(points, clean_points, training=True)
            
            # 损失
            losses = loss_fn(outputs, clean_points)
            loss = losses['total_loss']
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                logger.info(f'Pretrain Epoch {epoch} [{batch_idx}/{len(train_loader)}] '
                           f'Loss: {loss.item():.4f}')
        
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        writer.add_scalar('Pretrain/Loss', avg_loss, epoch)
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(output_dir, 'pretrain_best.pth'))
    
    logger.info(f"Pretraining completed. Best loss: {best_loss:.4f}")
    return os.path.join(output_dir, 'pretrain_best.pth')


def main():
    parser = argparse.ArgumentParser(description='统一脊柱侧弯分析模型训练')
    
    # 数据参数
    parser.add_argument(
        '--data_root',
        type=str,
        default='/group/public_datasets/liubohan/code/dev-unified_spine_analysis/unified_spine_analysis/data',
        help='数据根目录'
    )
    parser.add_argument(
        '--train_list',
        type=str,
        default='/group/public_datasets/liubohan/code/dev-unified_spine_analysis/unified_spine_analysis/data/splits/train_real_labels.json',
        help='训练数据列表'
    )
    parser.add_argument(
        '--val_list',
        type=str,
        default='/group/public_datasets/liubohan/code/dev-unified_spine_analysis/unified_spine_analysis/data/splits/val_real_labels.json',
        help='验证数据列表'
    )
    parser.add_argument('--h5_path', type=str, help='H5数据路径')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='输出目录')
    
    # 模型参数
    parser.add_argument('--num_points', type=int, default=1024, help='点云点数')
    parser.add_argument('--num_group', type=int, default=64, help='分组数')
    parser.add_argument('--group_size', type=int, default=32, help='组大小')
    parser.add_argument('--embed_dim', type=int, default=384, help='嵌入维度')
    parser.add_argument('--depth', type=int, default=4, help='Transformer深度')
    parser.add_argument('--num_heads', type=int, default=6, help='注意力头数')
    parser.add_argument('--nflow_module', type=int, default=8, help='Flow模块数')
    parser.add_argument('--aug_channel', type=int, default=32, help='增广通道数')
    parser.add_argument('--mask_ratio', type=float, default=0.6, help='掩码比例')
    
    # 特性开关
    parser.add_argument('--use_denoising', action='store_true', default=True, help='使用去噪')
    parser.add_argument('--use_spine_aware', action='store_true', default=True, help='使用脊柱感知')
    parser.add_argument('--use_kalman', action='store_true', default=True, help='使用卡尔曼滤波')
    parser.add_argument('--use_uncertainty', action='store_true', default=True, help='使用不确定性估计')
    parser.add_argument('--use_focal_loss', action='store_true', default=True, help='使用Focal Loss')
    parser.add_argument('--use_huber_loss', action='store_true', default=True, help='使用Huber Loss')
    parser.add_argument('--use_flow_geo_condition', action='store_true', default=True, help='Stage1中在Flow层内使用几何条件')
    parser.add_argument('--use_task_uncertainty_calibration', action='store_true', default=True, help='启用Stage3多任务不确定性校准')
    parser.add_argument('--use_fused_cobb_as_final', action='store_true', default=True, help='将融合Cobb作为最终Cobb输出')
    
    # 损失权重
    parser.add_argument('--loss_type', type=str, default='unified', choices=['unified', 'denoise', 'cobb'])
    parser.add_argument('--cobb_weight', type=float, default=1.0)
    parser.add_argument('--detection_weight', type=float, default=1.0)
    parser.add_argument('--keypoint_weight', type=float, default=0.5)
    parser.add_argument('--centerline_weight', type=float, default=0.3)
    parser.add_argument('--geo_inner_weight', type=float, default=0.05, help='Stage1层内几何损失权重')
    parser.add_argument('--calibration_weight', type=float, default=0.03, help='Stage3不确定性校准损失权重')
    parser.add_argument('--fused_cobb_weight', type=float, default=0.5, help='融合Cobb监督损失权重')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-3, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=0.05, help='权重衰减')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='梯度裁剪')
    parser.add_argument('--noise_std', type=float, default=0.02, help='噪声标准差')
    
    # 学习率调度
    parser.add_argument('--scheduler', type=str, default='cosine', choices=['cosine', 'step', 'none'])
    parser.add_argument('--step_size', type=int, default=30)
    parser.add_argument('--gamma', type=float, default=0.1)
    
    # 其他
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--save_freq', type=int, default=10, help='保存频率')
    parser.add_argument('--resume', type=str, help='恢复训练的检查点路径')
    parser.add_argument('--pretrain', action='store_true', help='预训练去噪模块')
    parser.add_argument('--pretrain_ckpt', type=str, help='去噪预训练检查点')
    
    args = parser.parse_args()
    
    if args.pretrain:
        pretrain_denoising(args)
    else:
        train(args)


if __name__ == '__main__':
    main()
