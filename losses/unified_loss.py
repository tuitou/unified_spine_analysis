"""
统一损失函数
整合 PD-Flow 去噪损失 + PointDif 多任务损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import numpy as np


class FocalLoss(nn.Module):
    """
    Focal Loss - 处理类别不平衡问题
    用于端椎检测任务
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class EMDLoss(nn.Module):
    """
    Earth Mover's Distance 损失
    用于点云重建质量评估
    """
    
    def __init__(self, eps: float = 0.005, max_iters: int = 50):
        super().__init__()
        self.eps = eps
        self.max_iters = max_iters
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: 预测点云 (B, N, 3)
            target: 目标点云 (B, N, 3)
        """
        try:
            from pytorch3d.loss import chamfer_distance
            loss, _ = chamfer_distance(pred, target)
            return loss
        except ImportError:
            return self._chamfer_distance(pred, target)
    
    def _chamfer_distance(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """简化的 Chamfer Distance 实现"""
        diff = pred.unsqueeze(2) - target.unsqueeze(1)  # (B, N, N, 3)
        dist = torch.sum(diff ** 2, dim=-1)  # (B, N, N)
        
        min_dist_pred = torch.min(dist, dim=2)[0]  # (B, N)
        min_dist_target = torch.min(dist, dim=1)[0]  # (B, N)
        
        loss = min_dist_pred.mean() + min_dist_target.mean()
        return loss


class ChamferDistance(nn.Module):
    """Chamfer Distance 损失"""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: 预测点云 (B, N, 3)
            target: 目标点云 (B, N, 3)
        """
        diff = pred.unsqueeze(2) - target.unsqueeze(1)
        dist = torch.sum(diff ** 2, dim=-1)
        
        min_dist_pred = torch.min(dist, dim=2)[0].mean()
        min_dist_target = torch.min(dist, dim=1)[0].mean()
        
        return min_dist_pred + min_dist_target


class ConsistencyLoss(nn.Module):
    """
    潜在码一致性损失
    用于 PD-Flow 的 LCC 解耦方法
    """
    
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
    
    def forward(self, z_noisy: torch.Tensor, z_clean: torch.Tensor) -> torch.Tensor:
        return self.mse(z_noisy, z_clean)


class UncertaintyLoss(nn.Module):
    """
    不确定性感知损失（异方差回归）
    
    L = 0.5 * (pred - target)^2 / sigma^2 + 0.5 * log(sigma^2)
    """
    
    def __init__(self, reg_weight: float = 0.1):
        super().__init__()
        self.reg_weight = reg_weight
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor, 
                uncertainty: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: 预测值 (B,)
            target: 目标值 (B,)
            uncertainty: 不确定性 sigma^2 (B,)
        """
        sigma_sq = uncertainty + 1e-6
        squared_error = (pred - target) ** 2
        
        nll = 0.5 * (squared_error / sigma_sq + torch.log(sigma_sq))
        
        # 不确定性正则化
        reg = self.reg_weight * torch.log(sigma_sq).mean()
        
        return nll.mean() + reg


class UnifiedSpineLoss(nn.Module):
    """
    统一脊柱侧弯分析损失函数
    
    整合：
    1. 去噪损失（Chamfer/EMD + 一致性损失 + NLL）
    2. Cobb角回归损失（可选不确定性）
    3. 端椎检测损失（Focal Loss）
    4. 关键点定位损失
    5. 中心线回归损失
    
    总损失：
    L = λ_denoise * L_denoise + λ_cobb * L_cobb + λ_detect * L_detect 
        + λ_keypoint * L_keypoint + λ_centerline * L_centerline
    """
    
    def __init__(self,
                 # 去噪损失权重
                 denoise_weight: float = 1.0,
                 nll_weight: float = 1e-6,
                 consistency_weight: float = 10.0,
                 emd_weight: float = 0.1,
                 # 几何约束权重（Stage 1 + Stage 2）
                 geometry_weight: float = 0.1,
                 geo_inner_weight: float = 0.05,
                 calibration_weight: float = 0.03,
                 fused_cobb_weight: float = 0.5,
                 # 多任务损失权重
                 cobb_weight: float = 1.0,
                 cobb_refined_weight: float = 0.5,
                 detection_weight: float = 1.0,
                 keypoint_weight: float = 0.5,
                 centerline_weight: float = 0.3,
                 # 特性开关
                 use_uncertainty: bool = True,
                 use_task_uncertainty_calibration: bool = True,
                 use_focal_loss: bool = True,
                 use_huber_loss: bool = True,
                 use_dynamic_weighting: bool = False,
                 huber_delta: float = 5.0):
        super().__init__()

        # 权重
        self.denoise_weight = denoise_weight
        self.nll_weight = nll_weight
        self.consistency_weight = consistency_weight
        self.emd_weight = emd_weight
        self.geometry_weight = geometry_weight
        self.geo_inner_weight = geo_inner_weight
        self.calibration_weight = calibration_weight
        self.fused_cobb_weight = fused_cobb_weight
        self.cobb_weight = cobb_weight
        self.cobb_refined_weight = cobb_refined_weight
        self.detection_weight = detection_weight
        self.keypoint_weight = keypoint_weight
        self.centerline_weight = centerline_weight

        # 特性
        self.use_uncertainty = use_uncertainty
        self.use_task_uncertainty_calibration = use_task_uncertainty_calibration
        self.use_focal_loss = use_focal_loss
        self.use_huber_loss = use_huber_loss
        self.use_dynamic_weighting = use_dynamic_weighting
        
        # 损失函数
        self.chamfer = ChamferDistance()
        self.consistency = ConsistencyLoss()
        self.uncertainty_loss = UncertaintyLoss()
        
        if use_focal_loss:
            self.focal = FocalLoss(alpha=0.25, gamma=2.0)
        else:
            self.ce = nn.CrossEntropyLoss()
        
        if use_huber_loss:
            self.huber = nn.HuberLoss(delta=huber_delta)
        else:
            self.mse = nn.MSELoss()
        
        self.l1 = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        
        # 动态权重
        if use_dynamic_weighting:
            self.register_buffer('loss_ema', torch.ones(5))
            self.ema_decay = 0.9
    
    def forward(self, 
                outputs: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor],
                clean_points: torch.Tensor = None) -> Dict[str, torch.Tensor]:
        """
        计算统一损失
        
        Args:
            outputs: 模型输出字典
            targets: 标签字典
            clean_points: 干净点云（用于去噪损失）
        
        Returns:
            损失字典
        """
        losses = {}
        total_loss = torch.tensor(0.0, device=next(iter(outputs.values())).device)
        
        # ==================== 1. 去噪损失 ====================
        if 'denoised_points' in outputs and clean_points is not None:
            denoised = outputs['denoised_points']
            
            # Chamfer/EMD 距离
            recon_loss = self.chamfer(denoised, clean_points)
            losses['reconstruction_loss'] = recon_loss
            total_loss = total_loss + self.emd_weight * recon_loss
            
            # 负对数似然
            if 'nll' in outputs:
                nll = outputs['nll']
                losses['nll_loss'] = nll
                total_loss = total_loss + self.nll_weight * nll
            
            # 一致性损失
            if 'disentangle_loss' in outputs and outputs['disentangle_loss'] is not None:
                consistency_loss = outputs['disentangle_loss']
                losses['consistency_loss'] = consistency_loss
                total_loss = total_loss + self.consistency_weight * consistency_loss
        
        # ==================== 2. Cobb角回归损失 ====================
        if 'cobb_angle' in outputs and 'cobb_angle' in targets:
            cobb_pred = outputs['cobb_angle'].squeeze(-1)
            cobb_target = targets['cobb_angle'].squeeze(-1)
            
            if self.use_uncertainty and 'uncertainty' in outputs:
                uncertainty = outputs['uncertainty'].squeeze(-1)
                cobb_loss = self.uncertainty_loss(cobb_pred, cobb_target, uncertainty)
                losses['uncertainty_mean'] = uncertainty.mean()
            else:
                if self.use_huber_loss:
                    cobb_loss = self.huber(cobb_pred, cobb_target)
                else:
                    cobb_loss = self.mse_loss(cobb_pred, cobb_target)
            
            losses['cobb_loss'] = cobb_loss
            total_loss = total_loss + self.cobb_weight * cobb_loss
            
            # 计算 MAE 用于监控
            with torch.no_grad():
                mae = torch.abs(cobb_pred - cobb_target).mean()
                losses['cobb_mae'] = mae
        
        # ==================== 3. 端椎检测损失 ====================
        if 'end_vertebrae_logits' in outputs and 'end_vertebrae_labels' in targets:
            logits = outputs['end_vertebrae_logits']  # (B, num_group, 3)
            labels = targets['end_vertebrae_labels']  # (B, num_group)
            
            B, G, C = logits.shape
            logits_flat = logits.view(-1, C)
            labels_flat = labels.view(-1).long()
            
            if self.use_focal_loss:
                detection_loss = self.focal(logits_flat, labels_flat)
            else:
                detection_loss = self.ce(logits_flat, labels_flat)
            
            losses['detection_loss'] = detection_loss
            total_loss = total_loss + self.detection_weight * detection_loss
            
            # 计算准确率
            with torch.no_grad():
                pred_labels = logits.argmax(dim=-1)
                accuracy = (pred_labels == labels).float().mean()
                losses['detection_accuracy'] = accuracy
        
        # ==================== 4. 关键点定位损失 ====================
        if 'keypoint_offsets' in outputs and 'keypoint_offsets' in targets:
            pred_offsets = outputs['keypoint_offsets']
            target_offsets = targets['keypoint_offsets']
            
            # 只对端椎点计算损失
            if 'end_vertebrae_labels' in targets:
                mask = (targets['end_vertebrae_labels'] > 0).unsqueeze(-1).float()
                if mask.sum() > 0:
                    masked_pred = pred_offsets * mask
                    masked_target = target_offsets * mask
                    keypoint_loss = self.l1(masked_pred, masked_target)
                else:
                    keypoint_loss = torch.tensor(0.0, device=pred_offsets.device)
            else:
                keypoint_loss = self.l1(pred_offsets, target_offsets)
            
            losses['keypoint_loss'] = keypoint_loss
            total_loss = total_loss + self.keypoint_weight * keypoint_loss
        
        # ==================== 5. 中心线回归损失 ====================
        if 'centerline_points' in outputs and 'centerline_points' in targets:
            pred_centerline = outputs['centerline_points']
            target_centerline = targets['centerline_points']

            centerline_loss = self.mse_loss(pred_centerline, target_centerline)
            losses['centerline_loss'] = centerline_loss
            total_loss = total_loss + self.centerline_weight * centerline_loss

        # ==================== 6. 几何约束损失（连续性 + 曲率平滑）====================
        # 贯穿 Stage 1（去噪点云）和 Stage 2（encoder中心点）
        geo_loss = torch.tensor(0.0, device=total_loss.device)
        if 'geometry_loss' in outputs:
            geo_loss = geo_loss + outputs['geometry_loss']
            losses['geometry_loss_pts'] = outputs['geometry_loss']
        if 'geometry_loss_center' in outputs:
            geo_loss = geo_loss + outputs['geometry_loss_center']
            losses['geometry_loss_center'] = outputs['geometry_loss_center']
        if geo_loss.item() > 0:
            losses['geometry_loss'] = geo_loss
            total_loss = total_loss + self.geometry_weight * geo_loss
        if 'geometry_inner_loss' in outputs:
            losses['geometry_inner_loss'] = outputs['geometry_inner_loss']
            total_loss = total_loss + self.geo_inner_weight * outputs['geometry_inner_loss']

        # ==================== 7. Uncertainty-Fusion 精化 Cobb 角损失 ====================
        if 'cobb_angle_refined' in outputs and 'cobb_angle' in targets:
            cobb_refined_pred = outputs['cobb_angle_refined'].squeeze(-1)
            cobb_target = targets['cobb_angle'].squeeze(-1)
            refined_loss = self.huber(cobb_refined_pred, cobb_target) if self.use_huber_loss \
                else self.mse_loss(cobb_refined_pred, cobb_target)
            losses['cobb_refined_loss'] = refined_loss
            total_loss = total_loss + self.cobb_refined_weight * refined_loss
            with torch.no_grad():
                losses['cobb_refined_mae'] = torch.abs(cobb_refined_pred - cobb_target).mean()

        # ==================== 8. 融合 Cobb 监督 ====================
        if 'cobb_angle_fused' in outputs and 'cobb_angle' in targets:
            cobb_fused_pred = outputs['cobb_angle_fused'].squeeze(-1)
            cobb_target = targets['cobb_angle'].squeeze(-1)
            fused_loss = self.huber(cobb_fused_pred, cobb_target) if self.use_huber_loss \
                else self.mse_loss(cobb_fused_pred, cobb_target)
            losses['cobb_fused_loss'] = fused_loss
            total_loss = total_loss + self.fused_cobb_weight * fused_loss
            with torch.no_grad():
                losses['cobb_fused_mae'] = torch.abs(cobb_fused_pred - cobb_target).mean()

        # ==================== 9. 多任务不确定性校准损失 ====================
        if self.use_task_uncertainty_calibration:
            cal_terms = []
            if 'uncertainty_cobb_cal' in outputs and 'cobb_angle' in outputs and 'cobb_angle' in targets:
                cobb_err = torch.abs(outputs['cobb_angle'].squeeze(-1) - targets['cobb_angle'].squeeze(-1)).detach()
                cal_terms.append(self.mse_loss(outputs['uncertainty_cobb_cal'].squeeze(-1), cobb_err))
            if 'uncertainty_vertebrae_cal' in outputs and 'end_vertebrae_logits' in outputs and 'end_vertebrae_labels' in targets:
                logits = outputs['end_vertebrae_logits']
                labels = targets['end_vertebrae_labels'].long()
                B, G, C = logits.shape
                ce = F.cross_entropy(logits.view(-1, C), labels.view(-1), reduction='none').view(B, G).mean(dim=1).detach()
                cal_terms.append(self.mse_loss(outputs['uncertainty_vertebrae_cal'].squeeze(-1), ce))
            if 'uncertainty_keypoint_cal' in outputs and 'keypoint_offsets' in outputs and 'keypoint_offsets' in targets:
                kpt_err = torch.norm(outputs['keypoint_offsets'] - targets['keypoint_offsets'], dim=-1).mean(dim=1).detach()
                cal_terms.append(self.mse_loss(outputs['uncertainty_keypoint_cal'].squeeze(-1), kpt_err))
            if 'uncertainty_centerline_cal' in outputs and 'centerline_points' in outputs and 'centerline_points' in targets:
                cl_err = torch.norm(outputs['centerline_points'] - targets['centerline_points'], dim=-1).mean(dim=1).detach()
                cal_terms.append(self.mse_loss(outputs['uncertainty_centerline_cal'].squeeze(-1), cl_err))
            if len(cal_terms) > 0:
                calibration_loss = torch.stack(cal_terms).mean()
                losses['calibration_loss'] = calibration_loss
                total_loss = total_loss + self.calibration_weight * calibration_loss

        # ==================== 动态权重调整 ====================
        if self.use_dynamic_weighting and self.training:
            task_losses = [
                losses.get('reconstruction_loss', torch.tensor(0.0)),
                losses.get('cobb_loss', torch.tensor(0.0)),
                losses.get('detection_loss', torch.tensor(0.0)),
                losses.get('keypoint_loss', torch.tensor(0.0)),
                losses.get('centerline_loss', torch.tensor(0.0))
            ]
            
            with torch.no_grad():
                for i, loss_val in enumerate(task_losses):
                    if isinstance(loss_val, torch.Tensor) and loss_val.item() > 0:
                        self.loss_ema[i] = self.ema_decay * self.loss_ema[i] + \
                                          (1 - self.ema_decay) * loss_val.item()
                
                # 计算动态权重
                weights = 1.0 / (self.loss_ema + 1e-6)
                weights = weights / weights.mean()
                
                losses['dynamic_weights'] = weights.clone()
        
        losses['total_loss'] = total_loss
        return losses


class DenoiseOnlyLoss(nn.Module):
    """
    仅去噪损失
    用于预训练去噪模块
    """
    
    def __init__(self, 
                 nll_weight: float = 1e-6,
                 emd_weight: float = 0.1,
                 consistency_weight: float = 10.0):
        super().__init__()
        self.nll_weight = nll_weight
        self.emd_weight = emd_weight
        self.consistency_weight = consistency_weight
        
        self.chamfer = ChamferDistance()
    
    def forward(self, outputs: Dict[str, torch.Tensor], 
                clean_points: torch.Tensor) -> Dict[str, torch.Tensor]:
        losses = {}
        total_loss = torch.tensor(0.0, device=clean_points.device)
        
        # 重建损失
        if 'denoised_points' in outputs:
            recon_loss = self.chamfer(outputs['denoised_points'], clean_points)
            losses['reconstruction_loss'] = recon_loss
            total_loss = total_loss + self.emd_weight * recon_loss
        
        # NLL
        if 'nll' in outputs:
            losses['nll_loss'] = outputs['nll']
            total_loss = total_loss + self.nll_weight * outputs['nll']
        
        # 一致性
        if 'disentangle_loss' in outputs and outputs['disentangle_loss'] is not None:
            losses['consistency_loss'] = outputs['disentangle_loss']
            total_loss = total_loss + self.consistency_weight * outputs['disentangle_loss']
        
        losses['total_loss'] = total_loss
        return losses


class CobbOnlyLoss(nn.Module):
    """
    仅 Cobb 角损失
    用于快速评估
    """
    
    def __init__(self, use_uncertainty: bool = True):
        super().__init__()
        self.use_uncertainty = use_uncertainty
        self.huber = nn.HuberLoss(delta=5.0)
        self.uncertainty_loss = UncertaintyLoss()
    
    def forward(self, outputs: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        cobb_pred = outputs['cobb_angle'].squeeze(-1)
        cobb_target = targets['cobb_angle'].squeeze(-1)
        
        if self.use_uncertainty and 'uncertainty' in outputs:
            uncertainty = outputs['uncertainty'].squeeze(-1)
            loss = self.uncertainty_loss(cobb_pred, cobb_target, uncertainty)
        else:
            loss = self.huber(cobb_pred, cobb_target)
        
        mae = torch.abs(cobb_pred - cobb_target).mean()
        
        return {
            'total_loss': loss,
            'cobb_loss': loss,
            'cobb_mae': mae
        }


def create_loss_function(loss_type: str = 'unified', **kwargs) -> nn.Module:
    """
    创建损失函数的工厂函数
    
    Args:
        loss_type: 损失函数类型 ('unified', 'denoise', 'cobb')
        **kwargs: 额外参数
    """
    if loss_type == 'unified':
        return UnifiedSpineLoss(**kwargs)
    elif loss_type == 'denoise':
        return DenoiseOnlyLoss(**kwargs)
    elif loss_type == 'cobb':
        return CobbOnlyLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == '__main__':
    # 测试代码
    print("测试 UnifiedSpineLoss...")
    
    loss_fn = UnifiedSpineLoss(use_uncertainty=True, use_focal_loss=True)
    
    B, N, G = 2, 1024, 64
    
    # 模拟输出
    outputs = {
        'denoised_points': torch.randn(B, N, 3),
        'nll': torch.tensor(100.0),
        'disentangle_loss': torch.tensor(0.1),
        'cobb_angle': torch.randn(B, 1) * 20 + 15,
        'uncertainty': torch.ones(B, 1) * 0.5,
        'end_vertebrae_logits': torch.randn(B, G, 3),
        'keypoint_offsets': torch.randn(B, G, 3),
        'centerline_points': torch.randn(B, G, 3)
    }
    
    # 模拟标签
    targets = {
        'cobb_angle': torch.randn(B, 1) * 20 + 15,
        'end_vertebrae_labels': torch.randint(0, 3, (B, G)),
        'keypoint_offsets': torch.randn(B, G, 3),
        'centerline_points': torch.randn(B, G, 3)
    }
    
    clean_points = torch.randn(B, N, 3)
    
    # 计算损失
    losses = loss_fn(outputs, targets, clean_points)
    
    print("\n损失值:")
    for key, value in losses.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.item():.4f}")
    
    print("\n测试完成！")
