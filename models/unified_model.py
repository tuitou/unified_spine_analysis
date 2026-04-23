"""
统一脊柱侧弯分析模型
整合 PD-Flow 的归一化流去噪 + PointDif 的多任务学习

架构设计：
1. PD-Flow 去噪骨干：使用 Normalizing Flow 进行点云去噪
2. PointDif 特征编码器：使用 Transformer Mask Encoder 提取深度特征
3. 脊柱感知扩散算子：考虑脊柱纵向结构的特殊处理
4. 多任务输出头：同时输出 Cobb角、端椎检测、关键点定位、中心线回归
5. 卡尔曼滤波平滑：增强点云结构连续性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, List, Tuple
from enum import Enum

# 自定义 KNN 实现（不依赖 pytorch3d）
def knn_points(p1: torch.Tensor, p2: torch.Tensor, K: int, return_sorted: bool = False):
    """
    简单的 KNN 实现
    Args:
        p1: 查询点 (B, N, 3)
        p2: 参考点 (B, M, 3)
        K: 近邻数
    Returns:
        dists: 距离 (B, N, K)
        idx: 索引 (B, N, K)
        nn: 近邻点 (B, N, K, 3)
    """
    # 计算距离矩阵
    diff = p1.unsqueeze(2) - p2.unsqueeze(1)  # (B, N, M, 3)
    dists = (diff ** 2).sum(dim=-1)  # (B, N, M)
    
    # 获取 K 近邻
    dists_k, idx = torch.topk(dists, K, dim=-1, largest=False, sorted=return_sorted)
    
    # 获取近邻点
    B, N, _ = p1.shape
    idx_expanded = idx.unsqueeze(-1).expand(-1, -1, -1, 3)
    p2_expanded = p2.unsqueeze(1).expand(-1, N, -1, -1)
    nn = torch.gather(p2_expanded, 2, idx_expanded)
    
    return dists_k, idx, nn


class Disentanglement(Enum):
    """噪声解耦方法"""
    FBM = 1  # Fixed Binary Mask - 固定二值掩码
    LBM = 2  # Learnable Binary Mask - 可学习二值掩码
    LCC = 3  # Latent Code Consistency - 潜在码一致性


# ==================== PD-Flow 去噪模块 ====================

class KnnConvUnit(nn.Module):
    """基于 KNN 的点云卷积单元（来自 PD-Flow）"""
    
    def __init__(self, in_channel: int, hidden_channel: int, out_channel: int, k: int = 16):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(
            nn.Linear(in_channel * 3, hidden_channel),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channel, hidden_channel),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channel, out_channel * 2)
        )
    
    def forward(self, x: torch.Tensor, knn_idx: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: 输入特征 (B, N, C)
            knn_idx: KNN 索引 (B, N, K)
        """
        B, N, C = x.shape
        
        if knn_idx is None:
            _, knn_idx, _ = knn_points(x[..., :3], x[..., :3], K=self.k, return_sorted=False)
        
        # 获取邻居特征 - 正确的索引方式
        # knn_idx: (B, N, K) - 每个点的K个邻居在N个点中的索引
        knn_idx_flat = knn_idx.view(B, -1)  # (B, N*K)
        knn_idx_expanded = knn_idx_flat.unsqueeze(-1).expand(-1, -1, C)  # (B, N*K, C)
        knn_feat = torch.gather(x, 1, knn_idx_expanded)  # (B, N*K, C)
        knn_feat = knn_feat.view(B, N, self.k, C)  # (B, N, K, C)
        
        # 特征拼接：[自身特征, 邻居特征, 相对特征]
        x_tiled = x.unsqueeze(2).expand(-1, -1, self.k, -1)
        feat = torch.cat([x_tiled, knn_feat, knn_feat - x_tiled], dim=-1)
        
        # MLP 处理
        out = self.mlp(feat)
        out = out.max(dim=2)[0]  # 最大池化
        
        return out


class LinearUnit(nn.Module):
    """线性单元（用于后续 Flow 层）"""
    
    def __init__(self, in_channel: int, hidden_channel: int, out_channel: int, batch_norm: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(in_channel, hidden_channel)
        self.fc2 = nn.Linear(hidden_channel, hidden_channel)
        self.fc3 = nn.Linear(hidden_channel, out_channel * 2)
        self.use_norm = batch_norm
        if batch_norm:
            self.ln1 = nn.LayerNorm(hidden_channel)
            self.ln2 = nn.LayerNorm(hidden_channel)
    
    def forward(self, x: torch.Tensor, knn_idx: torch.Tensor = None) -> torch.Tensor:
        x = self.fc1(x)
        if self.use_norm:
            x = self.ln1(x)
        x = F.relu(x)
        x = self.fc2(x)
        if self.use_norm:
            x = self.ln2(x)
        x = F.relu(x)
        x = self.fc3(x)
        return x


class ActNorm(nn.Module):
    """激活归一化层"""
    
    def __init__(self, num_features: int, dim: int = 2):
        super().__init__()
        self.dim = dim
        self.num_features = num_features
        self.is_inited = False
        
        self.bias = nn.Parameter(torch.zeros(1, 1, num_features))
        self.logs = nn.Parameter(torch.zeros(1, 1, num_features))
    
    def initialize(self, x: torch.Tensor):
        if not self.training:
            return
        with torch.no_grad():
            # 计算均值和标准差
            flatten = x.view(-1, self.num_features)
            mean = flatten.mean(0).unsqueeze(0).unsqueeze(0)
            std = flatten.std(0).unsqueeze(0).unsqueeze(0)
            
            self.bias.data.copy_(-mean)
            self.logs.data.copy_(-torch.log(std + 1e-6))
        self.is_inited = True
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.is_inited:
            self.initialize(x)
        
        # 归一化
        y = (x + self.bias) * torch.exp(self.logs)
        
        # 计算 log determinant
        ldj = self.logs.sum() * x.shape[1]
        
        return y, ldj
    
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        x = y * torch.exp(-self.logs) - self.bias
        return x


class SoftClampling(nn.Module):
    """软钳制函数"""
    
    def __init__(self, alpha: float = 1.9):
        super().__init__()
        self.alpha = alpha
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.alpha * torch.tanh(x / self.alpha)


class AffineCouplingLayer(nn.Module):
    """仿射耦合层"""
    
    def __init__(self, net_class, split_dim: int, clamp: nn.Module, params: dict,
                 use_geom_condition: bool = False):
        super().__init__()
        self.split_dim = split_dim
        self.clamp = clamp
        self.net = net_class(**params)
        self.use_geom_condition = use_geom_condition
        self.geom_proj = None
        if self.use_geom_condition:
            out_dim = params['out_channel'] * 2
            self.geom_proj = nn.Sequential(
                nn.Linear(3, out_dim),
                nn.Tanh()
            )
    
    def forward(self, x: torch.Tensor, c: torch.Tensor = None, 
                knn_idx: torch.Tensor = None,
                geom_cond: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # 分割通道
        x1, x2 = x.chunk(2, dim=self.split_dim)
        
        # 计算仿射参数
        params = self.net(x1, knn_idx)
        if self.use_geom_condition and geom_cond is not None and self.geom_proj is not None:
            params = params + self.geom_proj(geom_cond)
        s, t = params.chunk(2, dim=self.split_dim)
        s = self.clamp(s)
        
        # 仿射变换
        y2 = x2 * torch.exp(s) + t
        y = torch.cat([x1, y2], dim=self.split_dim)
        
        # log determinant
        ldj = s.sum(dim=[1, 2])
        
        return y, ldj
    
    def inverse(self, y: torch.Tensor, c: torch.Tensor = None, 
                knn_idx: torch.Tensor = None,
                geom_cond: torch.Tensor = None) -> torch.Tensor:
        y1, y2 = y.chunk(2, dim=self.split_dim)
        
        params = self.net(y1, knn_idx)
        if self.use_geom_condition and geom_cond is not None and self.geom_proj is not None:
            params = params + self.geom_proj(geom_cond)
        s, t = params.chunk(2, dim=self.split_dim)
        s = self.clamp(s)
        
        x2 = (y2 - t) * torch.exp(-s)
        x = torch.cat([y1, x2], dim=self.split_dim)
        
        return x


class FlowAssembly(nn.Module):
    """Flow 组件（一个完整的 Flow 单元）"""
    
    def __init__(self, idim: int, hdim: int, layer_id: int, pre_ks: List[int],
                 use_geom_condition: bool = False):
        super().__init__()
        
        channel1 = idim - idim // 2
        channel2 = idim // 2
        
        self.actnorm = ActNorm(idim, dim=2)
        
        # 选择网络类型
        if layer_id < len(pre_ks):
            self.k = pre_ks[layer_id]
            self.coupling1 = AffineCouplingLayer(
                KnnConvUnit, split_dim=2, clamp=SoftClampling(),
                params={'in_channel': channel1, 'hidden_channel': hdim, 
                       'out_channel': channel2, 'k': self.k},
                use_geom_condition=use_geom_condition
            )
            self.coupling2 = AffineCouplingLayer(
                LinearUnit, split_dim=2, clamp=SoftClampling(),
                params={'in_channel': channel1, 'hidden_channel': hdim, 
                       'out_channel': channel2},
                use_geom_condition=use_geom_condition
            )
        else:
            self.k = None
            self.coupling1 = AffineCouplingLayer(
                LinearUnit, split_dim=2, clamp=SoftClampling(),
                params={'in_channel': channel1, 'hidden_channel': hdim, 
                       'out_channel': channel2, 'batch_norm': True},
                use_geom_condition=use_geom_condition
            )
            self.coupling2 = AffineCouplingLayer(
                LinearUnit, split_dim=2, clamp=SoftClampling(),
                params={'in_channel': channel1, 'hidden_channel': hdim, 
                       'out_channel': channel2, 'batch_norm': True},
                use_geom_condition=use_geom_condition
            )
    
    def forward(self, x: torch.Tensor, knn_idx: torch.Tensor = None,
                geom_cond: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # 通道反转
        x = x.flip(dims=[-1])
        
        x, ldj0 = self.actnorm(x)
        x, ldj1 = self.coupling1(x, knn_idx=knn_idx, geom_cond=geom_cond)
        
        # 再次反转
        x = x.flip(dims=[-1])
        
        x, ldj2 = self.coupling2(x, knn_idx=knn_idx, geom_cond=geom_cond)
        
        return x, ldj0 + ldj1 + ldj2
    
    def inverse(self, z: torch.Tensor, knn_idx: torch.Tensor = None,
                geom_cond: torch.Tensor = None) -> torch.Tensor:
        z = self.coupling2.inverse(z, knn_idx=knn_idx, geom_cond=geom_cond)
        z = z.flip(dims=[-1])
        z = self.coupling1.inverse(z, knn_idx=knn_idx, geom_cond=geom_cond)
        z = self.actnorm.inverse(z)
        z = z.flip(dims=[-1])
        return z


class AugmentLayer(nn.Module):
    """数据增广层：将 3D 点云扩展到更高维度"""
    
    def __init__(self, in_channel: int = 3, aug_channel: int = 32):
        super().__init__()
        self.aug_channel = aug_channel
        
        # 浅层编码器
        self.shallow_encoder = nn.Sequential(
            nn.Linear(in_channel, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 64),
            nn.ReLU(inplace=True)
        )
        
        # 增广步骤
        self.augment_net = nn.Sequential(
            nn.Linear(64, aug_channel * 2),
            nn.ReLU(inplace=True),
            nn.Linear(aug_channel * 2, aug_channel)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: 输入点云 (B, N, 3)
        Returns:
            增广特征 (B, N, aug_channel), log det jacobian
        """
        feat = self.shallow_encoder(x)
        aug_feat = self.augment_net(feat)
        
        # 简化的 ldj
        ldj = torch.zeros(x.shape[0], device=x.device)
        
        return aug_feat, ldj


class DenoiseFlowBackbone(nn.Module):
    """
    PD-Flow 去噪骨干网络
    基于 Normalizing Flow 的点云去噪
    """
    
    def __init__(self, 
                 disentangle: Disentanglement = Disentanglement.LCC,
                 pc_channel: int = 3,
                 nflow_module: int = 8,
                 aug_channel: int = 32,
                 cut_channel: int = 6,
                 hidden_dim: int = 64,
                 pre_ks: List[int] = [32, 16, 32, 16, 32],
                 use_flow_geo_condition: bool = True):
        super().__init__()
        
        self.nflow_module = nflow_module
        self.in_channel = pc_channel
        self.aug_channel = aug_channel
        self.cut_channel = cut_channel
        self.disentangle = disentangle
        self.pre_ks = pre_ks
        self.use_flow_geo_condition = use_flow_geo_condition
        
        # 增广层
        self.augment = AugmentLayer(pc_channel, aug_channel)
        
        # Flow 组件
        full_channel = pc_channel + aug_channel
        self.flow_assemblies = nn.ModuleList([
            FlowAssembly(full_channel, hidden_dim, i, pre_ks, use_geom_condition=use_flow_geo_condition)
            for i in range(nflow_module)
        ])
        
        # 解耦方法
        if disentangle == Disentanglement.FBM:
            self.channel_mask = nn.Parameter(
                torch.ones((1, 1, full_channel)), requires_grad=False
            )
            self.channel_mask[:, :, -cut_channel:] = 0.0
            
        elif disentangle == Disentanglement.LBM:
            theta = torch.rand((1, 1, full_channel))
            self.theta = nn.Parameter(theta, requires_grad=True)
            
        elif disentangle == Disentanglement.LCC:
            w_init = np.random.randn(full_channel, full_channel)
            w_init = np.linalg.qr(w_init)[0].astype(np.float32)
            self.channel_mask = nn.Parameter(torch.from_numpy(w_init), requires_grad=True)
    
    def _build_geom_condition(self, xyz: torch.Tensor) -> torch.Tensor:
        """构建 Flow 层内几何条件: [y_relative, curvature, continuity]"""
        B, N, _ = xyz.shape
        y = xyz[..., 1]
        y_min = y.min(dim=1, keepdim=True)[0]
        y_max = y.max(dim=1, keepdim=True)[0]
        y_rel = (y - y_min) / (y_max - y_min + 1e-6)

        # curvature: 与局部 KNN 均值的偏差
        _, knn_idx, _ = knn_points(xyz, xyz, K=min(8, N), return_sorted=False)
        idx_flat = knn_idx.view(B, -1)
        idx_expanded = idx_flat.unsqueeze(-1).expand(-1, -1, 3)
        knn_feat = torch.gather(xyz, 1, idx_expanded).view(B, N, -1, 3)
        local_mean = knn_feat.mean(dim=2)
        curvature = torch.norm(xyz - local_mean, dim=-1)
        curvature = curvature / (curvature.mean(dim=1, keepdim=True) + 1e-6)

        # continuity: 邻近点变化幅度（按 y 排序后回填）
        sort_idx = torch.argsort(y, dim=1)
        gather_idx = sort_idx.unsqueeze(-1).expand(-1, -1, 3)
        xyz_sorted = torch.gather(xyz, 1, gather_idx)
        step = torch.norm(xyz_sorted[:, 1:, :] - xyz_sorted[:, :-1, :], dim=-1)
        step = torch.cat([step[:, :1], step], dim=1)
        inv_idx = torch.argsort(sort_idx, dim=1)
        continuity = torch.gather(step, 1, inv_idx)
        continuity = continuity / (continuity.mean(dim=1, keepdim=True) + 1e-6)

        return torch.stack([y_rel, curvature, continuity], dim=-1)

    def _compute_inner_geometry_loss(self, z_layers: List[torch.Tensor], xyz: torch.Tensor,
                                     geom_cond: torch.Tensor) -> torch.Tensor:
        if len(z_layers) == 0:
            return torch.tensor(0.0, device=xyz.device)
        y = xyz[..., 1]
        sort_idx = torch.argsort(y, dim=1)
        gather_idx = sort_idx.unsqueeze(-1).expand(-1, -1, 3)
        xyz_sorted = torch.gather(xyz, 1, gather_idx)
        base_step = torch.norm(xyz_sorted[:, 1:, :] - xyz_sorted[:, :-1, :], dim=-1).detach()

        geom_sorted = torch.gather(geom_cond, 1, sort_idx.unsqueeze(-1).expand(-1, -1, 3))
        smooth_weight = torch.exp(-geom_sorted[:, 1:, 2]).detach()

        total = torch.tensor(0.0, device=xyz.device)
        for z in z_layers:
            z_sorted = torch.gather(z[..., :3], 1, gather_idx)
            z_step = torch.norm(z_sorted[:, 1:, :] - z_sorted[:, :-1, :], dim=-1)
            total = total + (((z_step - base_step) ** 2) * smooth_weight).mean()
        return total / max(len(z_layers), 1)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List, List, torch.Tensor]:
        """编码：点云 -> 潜在空间"""
        xyz = x[..., :3]
        geom_cond = self._build_geom_condition(xyz) if self.use_flow_geo_condition else None
        
        # 增广
        aug_feat, aug_ldj = self.augment(xyz)
        x_aug = torch.cat([xyz, aug_feat], dim=-1)
        
        # Flow 前向
        z = x_aug
        ldj = aug_ldj
        knn_idxes = []
        z_layers = []
        
        for i, flow in enumerate(self.flow_assemblies):
            if i < len(self.pre_ks):
                _, knn_idx, _ = knn_points(xyz, xyz, K=self.pre_ks[i], return_sorted=False)
            else:
                knn_idx = None
            knn_idxes.append(knn_idx)
            
            z, flow_ldj = flow(z, knn_idx, geom_cond=geom_cond)
            ldj = ldj + flow_ldj
            z_layers.append(z)
        
        return z, ldj, knn_idxes, z_layers, geom_cond
    
    def decode(self, z: torch.Tensor, knn_idxes: List, geom_cond: torch.Tensor = None) -> torch.Tensor:
        """解码：潜在空间 -> 点云"""
        for i, flow in reversed(list(enumerate(self.flow_assemblies))):
            knn_idx = knn_idxes[i] if i < len(knn_idxes) else None
            z = flow.inverse(z, knn_idx, geom_cond=geom_cond)
        
        # 只返回点云坐标
        clean_x = z[..., :self.in_channel]
        return clean_x
    
    def forward(self, x: torch.Tensor, y: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        去噪前向传播
        
        Args:
            x: 噪声点云 (B, N, 3)
            y: 干净点云 (B, N, 3) - 训练时使用
        
        Returns:
            去噪后的点云, 负对数似然, 解耦损失
        """
        # 编码
        z, ldj, knn_idxes, z_layers, geom_cond = self.encode(x)
        
        # 计算负对数似然
        # 假设潜在空间为标准正态分布
        log_pz = -0.5 * (z ** 2 + np.log(2 * np.pi)).sum(dim=[1, 2])
        nll = -(log_pz + ldj).mean()
        
        # 解耦
        disentangle_loss = torch.tensor(0.0, device=x.device)
        
        if self.disentangle == Disentanglement.FBM:
            z_denoised = z * self.channel_mask
            
        elif self.disentangle == Disentanglement.LBM:
            mask = 1.0 - (-self.theta).exp()
            mask = torch.clamp(mask, 0.0, 1.0)
            z_denoised = z * mask
            disentangle_loss = torch.abs(mask * (1 - mask)).sum()
            
        elif self.disentangle == Disentanglement.LCC:
            z_denoised = torch.einsum('ij,bnj->bni', self.channel_mask, z)
            if y is not None:
                z_clean, _, _, _, _ = self.encode(y)
                disentangle_loss = F.mse_loss(z_denoised, z_clean)
        
        # 解码
        clean_x = self.decode(z_denoised, knn_idxes, geom_cond=geom_cond)
        geometry_inner_loss = self._compute_inner_geometry_loss(z_layers, xyz=x[..., :3], geom_cond=geom_cond) \
            if self.use_flow_geo_condition else torch.tensor(0.0, device=x.device)
        
        return clean_x, nll, disentangle_loss, geometry_inner_loss
    
    def denoise(self, noisy_pc: torch.Tensor) -> torch.Tensor:
        """简化的去噪接口"""
        clean_pc, _, _, _ = self(noisy_pc)
        return clean_pc


# ==================== PointDif 特征编码器 ====================

class TransformerEncoderBlock(nn.Module):
    """Transformer 编码器块"""
    
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout)
        )
        
        # Prior bias scale (learnable). It controls the strength of the additive attention bias.
        # Larger values -> stronger tendency for tokens with similar y_relative to attend each other.
        self.prior_alpha = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
    
    def forward(self, x: torch.Tensor, y_rel_seq: torch.Tensor = None) -> torch.Tensor:
        # Self-attention
        x_norm = self.norm1(x)
        
        attn_mask = None
        if y_rel_seq is not None:
            # y_rel_seq: (B, L), where L is the sequence length including CLS.
            # Build an additive bias prior for attention logits:
            #   B_prior[i,j] = -alpha * (y_rel_i - y_rel_j)^2
            # attn_mask is additive for float masks in PyTorch MultiheadAttention.
            B, L = y_rel_seq.shape
            diff = y_rel_seq.unsqueeze(2) - y_rel_seq.unsqueeze(1)  # (B, L, L)
            bias = -self.prior_alpha * (diff ** 2)  # (B, L, L)
            # Expand to (B*num_heads, L, L) so every head shares the same bias.
            attn_mask = bias.unsqueeze(1).repeat(1, self.num_heads, 1, 1).view(B * self.num_heads, L, L)
            
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_mask)
        x = x + attn_out
        
        # MLP
        x = x + self.mlp(self.norm2(x))
        
        return x


class PointPatchEmbed(nn.Module):
    """点云 Patch 嵌入"""

    def __init__(self, num_group: int = 64, group_size: int = 32,
                 in_channel: int = 3, embed_dim: int = 384,
                 use_longitudinal_fps: bool = True):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        self.use_longitudinal_fps = use_longitudinal_fps

        # 点云编码器
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channel, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, embed_dim, 1),
        )
        
        # 位置嵌入
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, embed_dim)
        )
    
    def fps(self, xyz: torch.Tensor, npoint: int) -> torch.Tensor:
        """最远点采样"""
        B, N, _ = xyz.shape
        centroids = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
        distance = torch.ones(B, N, device=xyz.device) * 1e10
        farthest = torch.randint(0, N, (B,), device=xyz.device)

        for i in range(npoint):
            centroids[:, i] = farthest
            centroid = xyz[torch.arange(B, device=xyz.device), farthest].unsqueeze(1)
            dist = torch.sum((xyz - centroid) ** 2, dim=-1)
            mask = dist < distance
            distance[mask] = dist[mask]
            farthest = torch.max(distance, dim=-1)[1]

        return centroids

    def longitudinal_fps(self, xyz: torch.Tensor, npoint: int) -> torch.Tensor:
        """
        纵向感知 FPS：在标准 FPS 距离中混入纵向(Y轴)均匀覆盖项，
        确保采样中心沿脊柱全长均匀分布，而不仅依赖 3D 欧氏距离。
        weight=0.5 时，纵向覆盖和空间覆盖各占一半。
        """
        B, N, _ = xyz.shape
        device = xyz.device
        y = xyz[..., 1]                                          # (B, N)
        y_min = y.min(dim=1, keepdim=True)[0]
        y_max = y.max(dim=1, keepdim=True)[0]
        y_norm = (y - y_min) / (y_max - y_min + 1e-6)           # (B, N) 归一化纵向位置

        centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
        dist_3d = torch.ones(B, N, device=device) * 1e10
        dist_y = torch.ones(B, N, device=device) * 1e10
        farthest = torch.randint(0, N, (B,), device=device)

        for i in range(npoint):
            centroids[:, i] = farthest
            centroid_xyz = xyz[torch.arange(B, device=device), farthest].unsqueeze(1)
            centroid_y = y_norm[torch.arange(B, device=device), farthest].unsqueeze(1)

            d3 = torch.sum((xyz - centroid_xyz) ** 2, dim=-1)
            dy = (y_norm - centroid_y) ** 2

            # 更新最小距离（保留各类最近的）
            mask3 = d3 < dist_3d
            dist_3d[mask3] = d3[mask3]
            masky = dy < dist_y
            dist_y[masky] = dy[masky]

            # 混合距离：0.5 * 3D距离 + 0.5 * 纵向距离
            combined = 0.5 * dist_3d + 0.5 * dist_y
            farthest = torch.max(combined, dim=-1)[1]

        return centroids

    def forward(self, pts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pts: 点云 (B, N, 3)
        
        Returns:
            patch_tokens: (B, num_group, embed_dim)
            center: (B, num_group, 3)
        """
        B, N, C = pts.shape

        # FPS 采样中心点：可选纵向感知模式（保证沿脊柱全长均匀覆盖）
        if self.use_longitudinal_fps:
            center_idx = self.longitudinal_fps(pts, self.num_group)
        else:
            center_idx = self.fps(pts, self.num_group)
        center = pts[torch.arange(B, device=pts.device).unsqueeze(1), center_idx]  # (B, num_group, 3)
        
        # KNN 分组
        _, knn_idx, _ = knn_points(center, pts, K=self.group_size, return_sorted=False)
        
        # 获取邻域点（相对坐标）
        neighborhood = pts[torch.arange(B, device=pts.device).unsqueeze(1).unsqueeze(2), 
                          knn_idx]  # (B, num_group, group_size, 3)
        neighborhood = neighborhood - center.unsqueeze(2)
        
        # 编码每个 patch
        neighborhood = neighborhood.view(B * self.num_group, self.group_size, C)
        neighborhood = neighborhood.transpose(1, 2)  # (B*num_group, 3, group_size)
        patch_feat = self.encoder(neighborhood)  # (B*num_group, embed_dim, group_size)
        patch_feat = patch_feat.max(dim=-1)[0]  # (B*num_group, embed_dim)
        patch_feat = patch_feat.view(B, self.num_group, -1)  # (B, num_group, embed_dim)
        
        # 添加位置嵌入
        pos_embed = self.pos_embed(center)
        patch_tokens = patch_feat + pos_embed
        
        return patch_tokens, center


class PointDifEncoder(nn.Module):
    """
    PointDif 风格的 Transformer 编码器
    包含 Mask 预训练机制
    """
    
    def __init__(self,
                 num_group: int = 64,
                 group_size: int = 32,
                 embed_dim: int = 384,
                 depth: int = 4,
                 num_heads: int = 6,
                 mlp_ratio: float = 4.0,
                 mask_ratio: float = 0.6,
                 use_longitudinal_fps: bool = True):
        super().__init__()

        self.num_group = num_group
        self.group_size = group_size
        self.embed_dim = embed_dim
        self.mask_ratio = mask_ratio

        # Patch 嵌入（可选纵向感知FPS）
        self.patch_embed = PointPatchEmbed(num_group, group_size, 3, embed_dim,
                                           use_longitudinal_fps=use_longitudinal_fps)
        
        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Transformer 编码器
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        nn.init.trunc_normal_(self.cls_token, std=0.02)
    
    def random_masking(
        self,
        x: torch.Tensor,
        mask_ratio: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """随机掩码"""
        B, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        
        # 生成随机噪声并排序
        noise = torch.rand(B, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        # 保留 tokens
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
        
        # 生成掩码
        mask = torch.ones(B, L, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, 1, ids_restore)
        
        return x_masked, mask, ids_restore, ids_keep
    
    def forward(self, pts: torch.Tensor, use_mask: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            pts: 点云 (B, N, 3)
            use_mask: 是否使用掩码
        
        Returns:
            tokens: (B, L_tokens, embed_dim) where L_tokens = num_group+1 (no mask) or (len_keep+1) (with mask)
            center: (B, num_group, 3) (FPS centers before masking; used for downstream geometry)
            mask: (B, num_group) (token mask over the original num_group)
        """
        B = pts.shape[0]
        
        # Patch 嵌入
        patch_tokens, center = self.patch_embed(pts)
        
        # Token-level longitudinal prior from patch centers.
        # y_relative is normalized within the sample by its min/max along the longitudinal axis (Y).
        y_coords = pts[..., 1]  # (B, N)
        y_min = y_coords.min(dim=1, keepdim=True)[0]
        y_max = y_coords.max(dim=1, keepdim=True)[0]
        y_rel_center = (center[..., 1] - y_min) / (y_max - y_min + 1e-6)  # (B, num_group)
        
        # 可选掩码
        mask = None
        ids_keep = None
        if use_mask and self.training:
            patch_tokens, mask, _, ids_keep = self.random_masking(patch_tokens, self.mask_ratio)
            y_rel_center = torch.gather(y_rel_center, 1, ids_keep)  # (B, len_keep)
        
        # 添加 CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        cls_y = torch.full((B, 1), 0.5, device=pts.device, dtype=y_rel_center.dtype)
        y_rel_seq = torch.cat([cls_y, y_rel_center], dim=1)  # (B, L_tokens)
        tokens = torch.cat([cls_tokens, patch_tokens], dim=1)
        
        # Transformer 编码
        for block in self.blocks:
            tokens = block(tokens, y_rel_seq=y_rel_seq)
        
        tokens = self.norm(tokens)
        
        return tokens, center, mask


# ==================== 脊柱感知模块 ====================

class SpineAwareDiffusionOperator(nn.Module):
    """
    脊柱感知的扩散算子
    考虑脊柱的纵向连续性和曲率特征
    """
    
    def __init__(self, dim: int = 3, hidden_dim: int = 64):
        super().__init__()
        
        # 纵向位置编码器
        self.longitudinal_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # 曲率估计网络
        self.curvature_net = nn.Sequential(
            nn.Linear(dim + 3, hidden_dim),  # 位置 + 法向量
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # 自适应噪声权重网络
        self.noise_weight_net = nn.Sequential(
            nn.Linear(dim + 2, hidden_dim),  # 位置 + 纵向权重 + 曲率
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )
    
    def compute_local_features(self, points: torch.Tensor) -> Dict[str, torch.Tensor]:
        """计算局部几何特征"""
        B, N, _ = points.shape
        
        # 计算法向量（使用 PCA）
        _, knn_idx, _ = knn_points(points, points, K=16, return_sorted=False)
        knn_points_gathered = points[torch.arange(B, device=points.device).unsqueeze(1).unsqueeze(2), knn_idx]
        
        # 中心化
        centered = knn_points_gathered - points.unsqueeze(2)
        
        # 协方差矩阵
        cov = torch.matmul(centered.transpose(-1, -2), centered) / 16
        
        # 特征值分解（AMP 下 eigh 不支持 Half/BFloat16，先转 float32 计算再转回）
        eigenvalues, eigenvectors = torch.linalg.eigh(cov.float())
        if eigenvalues.dtype != points.dtype:
            eigenvalues = eigenvalues.to(points.dtype)
            eigenvectors = eigenvectors.to(points.dtype)
        normals = eigenvectors[..., 0]  # 最小特征值对应的特征向量
        
        # 估计曲率（特征值比）
        curvature = eigenvalues[..., 0] / (eigenvalues.sum(dim=-1) + 1e-6)
        
        # 纵向位置（Y 轴相对位置）
        y_coords = points[..., 1]  # 假设 Y 轴是脊柱纵向
        y_min = y_coords.min(dim=1, keepdim=True)[0]
        y_max = y_coords.max(dim=1, keepdim=True)[0]
        y_relative = (y_coords - y_min) / (y_max - y_min + 1e-6)
        
        return {
            'normals': normals,
            'curvature': curvature,
            'y_relative': y_relative
        }
    
    def forward(self, points: torch.Tensor, t: int = None) -> Tuple[torch.Tensor, Dict]:
        """
        计算自适应噪声权重
        
        Args:
            points: 点云 (B, N, 3)
            t: 扩散时间步
        
        Returns:
            noise_weights: (B, N, 1)
            info: 特征信息
        """
        B, N, _ = points.shape
        
        # 计算局部特征
        features = self.compute_local_features(points)
        
        # 纵向权重
        y_relative = features['y_relative'].unsqueeze(-1)
        longitudinal_weight = self.longitudinal_encoder(y_relative)
        
        # 曲率权重
        pos_normal = torch.cat([points, features['normals']], dim=-1)
        curvature_weight = self.curvature_net(pos_normal)
        
        # 综合噪声权重
        combined_features = torch.cat([
            points,
            longitudinal_weight,
            curvature_weight
        ], dim=-1)
        noise_weights = self.noise_weight_net(combined_features)
        
        # 归一化（均值为 1）
        noise_weights = noise_weights / (noise_weights.mean(dim=1, keepdim=True) + 1e-6)
        
        info = {
            'longitudinal_weight': longitudinal_weight,
            'curvature_weight': curvature_weight,
            'curvature': features['curvature'],
            'y_relative': features['y_relative']
        }

        return noise_weights, info

    def compute_geometry_loss(self, points: torch.Tensor) -> torch.Tensor:
        """
        几何约束损失，同时惩罚：
          1. 连续性违反：沿纵向排序后相邻椎体的间距方差（鼓励等间距）
          2. 曲率不平滑：相邻段曲率突变（鼓励平滑弯曲）

        Args:
            points: (B, N, 3) 去噪后或平滑后的点云

        Returns:
            scalar loss（均值，可直接加入总损失）
        """
        B, N, _ = points.shape

        # 按纵向(Y轴)排序，构造脊柱序列
        y_vals = points[..., 1]                                  # (B, N)
        sort_idx = torch.argsort(y_vals, dim=1)                  # (B, N)
        si = sort_idx.unsqueeze(-1).expand(-1, -1, 3)
        pts_sorted = torch.gather(points, 1, si)                 # (B, N, 3)

        # ---- 1. 连续性约束：相邻点间距方差 ----
        diffs = pts_sorted[:, 1:, :] - pts_sorted[:, :-1, :]    # (B, N-1, 3)
        step_dist = torch.norm(diffs, dim=-1)                    # (B, N-1)
        # 鼓励间距均匀：惩罚相邻步长之差的平方
        step_var = (step_dist[:, 1:] - step_dist[:, :-1]) ** 2  # (B, N-2)
        continuity_loss = step_var.mean()

        # ---- 2. 曲率平滑约束：三点曲率变化量 ----
        # 使用离散 Menger 曲率近似：对三点 (p_{t-1}, p_t, p_{t+1}) 计算叉积模长
        p0 = pts_sorted[:, :-2, :]                              # (B, N-2, 3)
        p1 = pts_sorted[:, 1:-1, :]
        p2 = pts_sorted[:, 2:, :]
        v1 = p1 - p0
        v2 = p2 - p1
        cross = torch.cross(v1, v2, dim=-1)                     # (B, N-2, 3)
        curvature_seq = torch.norm(cross, dim=-1)               # (B, N-2)
        # 惩罚曲率突变
        curv_change = (curvature_seq[:, 1:] - curvature_seq[:, :-1]) ** 2  # (B, N-3)
        curvature_loss = curv_change.mean()

        return continuity_loss + curvature_loss


class KalmanSmoother(nn.Module):
    """
    序列卡尔曼平滑器（Rauch-Tung-Striebel smoother）
    对脊柱点云按纵向(Y轴)排序后做前向滤波+后向平滑，
    自适应学习过程噪声和测量噪声。
    """

    def __init__(self, dim: int = 3, use_adaptive: bool = True):
        super().__init__()
        self.dim = dim
        self.use_adaptive = use_adaptive

        # 可学习的对数噪声参数（初始值对应 Q≈0.01, R≈0.1）
        self.log_q = nn.Parameter(torch.tensor(-4.6))   # log(0.01)
        self.log_r = nn.Parameter(torch.tensor(-2.3))   # log(0.1)

        if use_adaptive:
            # 根据局部点云密度自适应调整 R
            self.noise_adapter = nn.Sequential(
                nn.Linear(dim, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
                nn.Softplus()
            )

    def forward(self, noisy_points: torch.Tensor, denoised_points: torch.Tensor,
                num_steps: int = 1) -> torch.Tensor:
        """
        Args:
            noisy_points:   (B, N, 3) 原始噪声点云，用于自适应噪声估计
            denoised_points:(B, N, 3) Flow去噪后点云，作为卡尔曼观测序列

        Returns:
            smoothed: (B, N, 3) 卡尔曼平滑后的点云
        """
        B, N, D = denoised_points.shape
        device = denoised_points.device

        # 按脊柱纵向 (Y轴) 对点排序，构造时间序列
        y_vals = denoised_points[..., 1]                      # (B, N)
        sort_idx = torch.argsort(y_vals, dim=1)               # (B, N)
        inv_idx = torch.argsort(sort_idx, dim=1)              # (B, N) 用于还原顺序

        # gather排序后的观测序列
        si = sort_idx.unsqueeze(-1).expand(-1, -1, D)
        obs = torch.gather(denoised_points, 1, si)            # (B, N, 3)

        Q = torch.exp(self.log_q)   # 标量过程噪声方差
        R_base = torch.exp(self.log_r)

        if self.use_adaptive:
            # 用噪声点云估计局部观测噪声
            ni = sort_idx.unsqueeze(-1).expand(-1, -1, D)
            noisy_sorted = torch.gather(noisy_points, 1, ni)  # (B, N, 3)
            R_adapt = self.noise_adapter(noisy_sorted).squeeze(-1)  # (B, N)
            R_seq = R_base * R_adapt                          # (B, N)
        else:
            R_seq = R_base * torch.ones(B, N, device=device)

        # ---- 前向卡尔曼滤波 ----
        # 状态 x̂: (B, N, 3)；协方差 P: (B, N, 1)（各维独立标量协方差）
        x_pred = obs[:, 0:1, :]                               # 初始预测 = 第一个观测
        P_pred = torch.ones(B, 1, 1, device=device) * 0.1

        xf = torch.zeros(B, N, D, device=device)             # 前向滤波均值
        Pf = torch.zeros(B, N, 1, device=device)             # 前向滤波协方差

        for t in range(N):
            R_t = R_seq[:, t:t+1, None]                       # (B, 1, 1)
            z_t = obs[:, t:t+1, :]                            # (B, 1, 3)

            # 更新（H=I, 观测直接是位置）
            K = P_pred / (P_pred + R_t)                       # (B, 1, 1) Kalman gain
            x_upd = x_pred + K * (z_t - x_pred)              # (B, 1, 3)
            P_upd = (1 - K) * P_pred                          # (B, 1, 1)

            xf[:, t:t+1, :] = x_upd
            Pf[:, t:t+1, :] = P_upd

            # 预测下步（匀速模型：x_{t+1|t} = x_{t|t}）
            x_pred = x_upd
            P_pred = P_upd + Q

        # ---- 后向 RTS 平滑 ----
        xs = xf.clone()
        Ps = Pf.clone()

        for t in range(N - 2, -1, -1):
            P_next_pred = Pf[:, t:t+1, :] + Q               # (B, 1, 1)
            G = Pf[:, t:t+1, :] / (P_next_pred + 1e-8)      # 平滑增益 (B, 1, 1)
            xs[:, t:t+1, :] = xf[:, t:t+1, :] + G * (xs[:, t+1:t+2, :] - xf[:, t:t+1, :])
            Ps[:, t:t+1, :] = Pf[:, t:t+1, :] + G ** 2 * (Ps[:, t+1:t+2, :] - P_next_pred)

        # 还原原始点顺序
        ii = inv_idx.unsqueeze(-1).expand(-1, -1, D)
        smoothed = torch.gather(xs, 1, ii)                    # (B, N, 3)
        return smoothed


# ==================== 多任务输出头 ====================

class UncertaintyFusion(nn.Module):
    """
    不确定性融合模块：将各任务的不确定性作为软权重对全局特征进行加权融合，
    输出更可靠的最终表示（Final Output），供 Cobb 角精化使用。

    各任务不确定性越低 → 该任务特征权重越大 → 对最终输出贡献越大。
    """

    def __init__(self, feat_dim: int, num_tasks: int = 4):
        super().__init__()
        self.num_tasks = num_tasks
        # 将每个任务的不确定性标量映射为 feat_dim 维加权向量
        self.uncertainty_proj = nn.Linear(num_tasks, feat_dim)
        self.gate = nn.Sigmoid()
        self.output_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, shared_feat: torch.Tensor,
                uncertainties: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            shared_feat: (B, feat_dim)  共享特征
            uncertainties: list of (B, 1) tensors, one per task

        Returns:
            fused: (B, feat_dim)  融合后的最终特征
        """
        # 堆叠为 (B, num_tasks)
        unc = torch.cat(uncertainties, dim=-1)                # (B, num_tasks)
        # 不确定性越小 → 置信度权重越大，用 exp(-unc) 软化
        conf = torch.exp(-unc)                                 # (B, num_tasks)
        conf = conf / (conf.sum(dim=-1, keepdim=True) + 1e-8) # 归一化
        gate_vec = self.gate(self.uncertainty_proj(conf))      # (B, feat_dim)
        fused = self.output_proj(shared_feat * gate_vec)
        return fused


class MultiTaskHead(nn.Module):
    """
    多任务输出头
    同时输出：Cobb角、端椎检测、关键点定位、中心线回归、不确定性估计
    并通过 UncertaintyFusion 将各任务不确定性融合为可靠的 Final Output。
    """

    def __init__(self, embed_dim: int = 384, num_group: int = 64,
                 use_uncertainty: bool = True,
                 use_task_calibration: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_group = num_group
        self.use_uncertainty = use_uncertainty
        self.use_task_calibration = use_task_calibration

        # 共享特征层
        self.shared = nn.Sequential(
            nn.Linear(embed_dim * 2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        )

        # Cobb角回归（基础预测，后续会被 uncertainty-fused 版本精化）
        self.cobb_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1)
        )

        # 各任务不确定性头（每任务独立预测置信度）
        if use_uncertainty:
            def _unc_head():
                return nn.Sequential(
                    nn.Linear(256, 64),
                    nn.ReLU(inplace=True),
                    nn.Linear(64, 1),
                    nn.Softplus()
                )
            self.cobb_uncertainty = _unc_head()
            self.vertebrae_uncertainty = _unc_head()
            self.keypoint_uncertainty = _unc_head()
            self.centerline_uncertainty = _unc_head()

            # 不确定性融合模块 (4 tasks)
            self.uncertainty_fusion = UncertaintyFusion(feat_dim=256, num_tasks=4)

            # Cobb 角精化头（基于融合后的 final feature）
            self.cobb_fused_head = nn.Sequential(
                nn.Linear(256, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 1)
            )
            self.cobb_refined_head = self.cobb_fused_head
            if self.use_task_calibration:
                self.log_temp_cobb = nn.Parameter(torch.zeros(1))
                self.log_temp_vert = nn.Parameter(torch.zeros(1))
                self.log_temp_kpt = nn.Parameter(torch.zeros(1))
                self.log_temp_cl = nn.Parameter(torch.zeros(1))

        # 端椎检测（4类：0=正常, 1=上端椎, 2=下端椎, 3=顶椎）
        self.vertebrae_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4)
        )

        # 关键点偏移
        self.keypoint_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 3)
        )

        # 中心线回归
        self.centerline_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 3)
        )

    def forward(self, cls_token: torch.Tensor, patch_tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            cls_token: (B, embed_dim)
            patch_tokens: (B, num_group, embed_dim)
        """
        B = cls_token.shape[0]

        # 全局特征
        global_feat = torch.cat([
            cls_token,
            patch_tokens.max(dim=1)[0]
        ], dim=-1)

        shared_feat = self.shared(global_feat)

        outputs = {}

        # 各任务预测
        outputs['cobb_angle'] = self.cobb_head(shared_feat)
        outputs['end_vertebrae_logits'] = self.vertebrae_head(patch_tokens)
        outputs['keypoint_offsets'] = self.keypoint_head(patch_tokens)
        outputs['centerline_points'] = self.centerline_head(patch_tokens)

        if self.use_uncertainty:
            def _calibrate_uncertainty(u: torch.Tensor, log_temp: torch.Tensor) -> torch.Tensor:
                temp = F.softplus(log_temp) + 1e-4
                return u * temp

            # 各任务不确定性
            u_cobb = self.cobb_uncertainty(shared_feat)                           # (B, 1)
            u_vert = self.vertebrae_uncertainty(shared_feat)                      # (B, 1)
            u_kpt = self.keypoint_uncertainty(shared_feat)                        # (B, 1)
            u_cl = self.centerline_uncertainty(shared_feat)                       # (B, 1)

            outputs['uncertainty'] = u_cobb                                       # 保持兼容
            outputs['uncertainty_vertebrae'] = u_vert
            outputs['uncertainty_keypoint'] = u_kpt
            outputs['uncertainty_centerline'] = u_cl

            if self.use_task_calibration:
                u_cobb_cal = _calibrate_uncertainty(u_cobb, self.log_temp_cobb)
                u_vert_cal = _calibrate_uncertainty(u_vert, self.log_temp_vert)
                u_kpt_cal = _calibrate_uncertainty(u_kpt, self.log_temp_kpt)
                u_cl_cal = _calibrate_uncertainty(u_cl, self.log_temp_cl)
            else:
                u_cobb_cal, u_vert_cal, u_kpt_cal, u_cl_cal = u_cobb, u_vert, u_kpt, u_cl

            outputs['uncertainty_cobb_cal'] = u_cobb_cal
            outputs['uncertainty_vertebrae_cal'] = u_vert_cal
            outputs['uncertainty_keypoint_cal'] = u_kpt_cal
            outputs['uncertainty_centerline_cal'] = u_cl_cal

            # Uncertainty-Fusion → 精化 Cobb 角
            final_feat = self.uncertainty_fusion(shared_feat, [u_cobb_cal, u_vert_cal, u_kpt_cal, u_cl_cal])
            outputs['cobb_angle_fused'] = self.cobb_fused_head(final_feat)
            outputs['cobb_angle_refined'] = outputs['cobb_angle_fused']
            outputs['final_feature'] = final_feat

        return outputs


# ==================== 统一模型 ====================

class UnifiedSpineAnalysisModel(nn.Module):
    """
    统一脊柱侧弯分析模型
    
    整合：
    1. PD-Flow 去噪骨干
    2. PointDif Transformer 编码器
    3. 脊柱感知扩散算子
    4. 卡尔曼滤波平滑
    5. 多任务输出头
    """
    
    def __init__(self, config: dict = None):
        super().__init__()
        
        # 默认配置
        if config is None:
            config = {}
        
        self.num_points = config.get('num_points', 1024)
        self.num_group = config.get('num_group', 64)
        self.group_size = config.get('group_size', 32)
        self.embed_dim = config.get('embed_dim', 384)
        self.depth = config.get('depth', 4)
        self.num_heads = config.get('num_heads', 6)
        self.use_denoising = config.get('use_denoising', True)
        self.use_spine_aware = config.get('use_spine_aware', True)
        self.use_kalman = config.get('use_kalman', True)
        self.use_encoder_mask = config.get('use_encoder_mask', True)
        self.use_longitudinal_fps = config.get('use_longitudinal_fps', True)
        self.use_geometry_constraint = config.get('use_geometry_constraint', True)
        self.use_uncertainty_fusion = config.get('use_uncertainty_fusion', True)
        self.use_flow_geo_condition = config.get('use_flow_geo_condition', True)
        self.use_task_uncertainty_calibration = config.get('use_task_uncertainty_calibration', True)
        self.use_fused_cobb_as_final = config.get('use_fused_cobb_as_final', True)

        # 1. PD-Flow 去噪骨干
        if self.use_denoising:
            self.deflow = DenoiseFlowBackbone(
                disentangle=Disentanglement.LCC,
                nflow_module=config.get('nflow_module', 8),
                aug_channel=config.get('aug_channel', 32),
                use_flow_geo_condition=self.use_flow_geo_condition
            )

        # 2. PointDif Transformer 编码器（含纵向感知FPS开关）
        self.encoder = PointDifEncoder(
            num_group=self.num_group,
            group_size=self.group_size,
            embed_dim=self.embed_dim,
            depth=self.depth,
            num_heads=self.num_heads,
            mask_ratio=config.get('mask_ratio', 0.6),
            use_longitudinal_fps=self.use_longitudinal_fps
        )
        
        # 3. 脊柱感知扩散算子
        if self.use_spine_aware:
            self.spine_operator = SpineAwareDiffusionOperator(dim=3)
        
        # 4. 卡尔曼平滑器
        if self.use_kalman:
            self.kalman = KalmanSmoother(dim=3, use_adaptive=True)
        
        # 5. 多任务输出头
        self.output_head = MultiTaskHead(
            embed_dim=self.embed_dim,
            num_group=self.num_group,
            use_uncertainty=True,
            use_task_calibration=self.use_task_uncertainty_calibration
        )
    
    def forward(self, pts: torch.Tensor, 
                clean_pts: torch.Tensor = None,
                targets: Dict = None,
                training: bool = True) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            pts: 输入点云 (B, N, 3)
            clean_pts: 干净点云用于训练去噪 (B, N, 3)
            targets: 标签字典
            training: 是否训练模式
        
        Returns:
            输出字典（预测结果或损失）
        """
        outputs = {}

        # 1. 点云去噪 (Stage 1: Flow-based denoising)
        if self.use_denoising:
            denoised_pts, nll, disentangle_loss, geometry_inner_loss = self.deflow(pts, clean_pts)
            outputs['nll'] = nll
            outputs['disentangle_loss'] = disentangle_loss
            if training:
                outputs['geometry_inner_loss'] = geometry_inner_loss

            # Stage 1 → Stage 2-3 过渡：卡尔曼平滑
            if self.use_kalman:
                denoised_pts = self.kalman(pts, denoised_pts)

            outputs['denoised_points'] = denoised_pts
            encoder_input = denoised_pts
        else:
            encoder_input = pts

        # 2. 脊柱感知特征 + 几何约束（Stage 1 输出上施加）
        if self.use_spine_aware:
            noise_weights, spine_info = self.spine_operator(encoder_input)
            outputs['spine_info'] = spine_info
            # 几何约束损失（可通过 use_geometry_constraint 关闭，用于消融）
            if training and self.use_geometry_constraint:
                outputs['geometry_loss'] = self.spine_operator.compute_geometry_loss(encoder_input)

        # 3. Transformer 编码（Prior-guided，FPS 采样策略由 use_longitudinal_fps 控制）
        use_mask = training and getattr(self, 'use_encoder_mask', True)
        tokens, center, mask = self.encoder(encoder_input, use_mask=use_mask)

        cls_token = tokens[:, 0]
        patch_tokens = tokens[:, 1:]

        outputs['center'] = center
        outputs['mask'] = mask

        # Stage 2 几何约束：施加于 encoder 的 patch 中心点
        if training and self.use_spine_aware and self.use_geometry_constraint:
            outputs['geometry_loss_center'] = self.spine_operator.compute_geometry_loss(center)

        # 4. 多任务输出（含 Uncertainty-Fusion 精化 Cobb）
        task_outputs = self.output_head(cls_token, patch_tokens)
        # 若关闭 uncertainty_fusion，将 refined 输出移除，避免 loss 计入
        if not self.use_uncertainty_fusion and 'cobb_angle_refined' in task_outputs:
            task_outputs.pop('cobb_angle_refined', None)
            task_outputs.pop('cobb_angle_fused', None)
            task_outputs.pop('final_feature', None)
        if self.use_fused_cobb_as_final and 'cobb_angle_fused' in task_outputs:
            task_outputs['cobb_angle_final'] = task_outputs['cobb_angle_fused']
        else:
            task_outputs['cobb_angle_final'] = task_outputs['cobb_angle']
        outputs.update(task_outputs)

        return outputs
    
    def denoise(self, noisy_pts: torch.Tensor) -> torch.Tensor:
        """简化的去噪接口"""
        if self.use_denoising:
            denoised = self.deflow.denoise(noisy_pts)
            if self.use_kalman:
                denoised = self.kalman(noisy_pts, denoised)
            return denoised
        return noisy_pts
    
    def predict_cobb(self, pts: torch.Tensor) -> Dict[str, torch.Tensor]:
        """预测 Cobb 角"""
        with torch.no_grad():
            outputs = self.forward(pts, training=False)
        return {
            'cobb_angle': outputs.get('cobb_angle_final', outputs['cobb_angle']),
            'uncertainty': outputs.get('uncertainty'),
            'end_vertebrae_logits': outputs['end_vertebrae_logits'],
            'centerline_points': outputs['centerline_points']
        }


def create_unified_model(config: dict = None) -> UnifiedSpineAnalysisModel:
    """创建统一模型的工厂函数"""
    return UnifiedSpineAnalysisModel(config)


if __name__ == '__main__':
    # 测试代码
    config = {
        'num_points': 1024,
        'num_group': 64,
        'group_size': 32,
        'embed_dim': 384,
        'depth': 4,
        'num_heads': 6,
        'use_denoising': True,
        'use_spine_aware': True,
        'use_kalman': True
    }
    
    model = create_unified_model(config)
    
    # 测试输入
    B, N = 2, 1024
    pts = torch.randn(B, N, 3)
    clean_pts = torch.randn(B, N, 3)
    
    # 前向传播
    outputs = model(pts, clean_pts, training=True)
    
    print("模型输出:")
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
        elif isinstance(value, dict):
            print(f"  {key}: {list(value.keys())}")
