"""
几何约束工具：从 centerline / keypoint / vertebrae 输出计算 Cobb 角，用于与回归头融合或一致性约束。
Cobb 角定义为冠状面（X-Y，Y 为脊柱高度）内上、下段拟合直线夹角。
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional, Union


# 脊柱高度轴（点云归一化后通常 Y 为竖直）
DEFAULT_HEIGHT_AXIS = 1


def _fit_line_least_squares_np(y: np.ndarray, x: np.ndarray) -> Tuple[float, float]:
    """(y, x) 最小二乘直线 x = a*y + b。返回 (a, b)。"""
    if len(y) < 2 or np.var(y) < 1e-8:
        return 0.0, float(np.mean(x))
    cov = np.cov(y, x)[0, 1]
    var_y = np.var(y)
    a = cov / (var_y + 1e-8)
    b = np.mean(x) - a * np.mean(y)
    return float(a), float(b)


def compute_cobb_from_centerline_np(
    centerline: np.ndarray,
    axis: int = DEFAULT_HEIGHT_AXIS,
    top_ratio: float = 1.0 / 3.0,
    bottom_ratio: float = 1.0 / 3.0,
    min_points: int = 3,
) -> Tuple[float, bool]:
    """
    从中心线点（冠状面）拟合上下两段直线，计算夹角作为 Cobb 角（度）。

    Args:
        centerline: (G, 3) 中心线点
        axis: 高度轴索引，0=X, 1=Y, 2=Z
        top_ratio / bottom_ratio: 取顶部/底部比例的点做拟合
        min_points: 每段最少点数

    Returns:
        (cobb_degrees, valid)
    """
    if centerline is None or len(centerline) < 2 * min_points:
        return 0.0, False
    centerline = np.asarray(centerline, dtype=np.float64)
    if centerline.ndim == 1:
        centerline = centerline.reshape(-1, 3)
    G = centerline.shape[0]
    h = centerline[:, axis]
    # 冠状面：高度 vs 侧向（选与高度轴正交的一个轴，通常 0 或 2）
    lateral_axis = 0 if axis != 0 else 2
    x = centerline[:, lateral_axis]

    order = np.argsort(h)
    h_sorted = h[order]
    x_sorted = x[order]

    n_top = max(min_points, int(G * top_ratio))
    n_bottom = max(min_points, int(G * bottom_ratio))
    n_top = min(n_top, G - n_bottom)
    n_bottom = min(n_bottom, G - n_top)
    if n_top < min_points or n_bottom < min_points:
        return 0.0, False

    y_top = h_sorted[-n_top:]
    x_top = x_sorted[-n_top:]
    y_bot = h_sorted[:n_bottom]
    x_bot = x_sorted[:n_bottom]

    a_top, _ = _fit_line_least_squares_np(y_top, x_top)
    a_bot, _ = _fit_line_least_squares_np(y_bot, x_bot)

    angle_top = np.arctan(a_top)
    angle_bot = np.arctan(a_bot)
    cobb_rad = np.abs(angle_top - angle_bot)
    cobb_deg = np.degrees(cobb_rad)
    # 限制在合理范围
    cobb_deg = float(np.clip(cobb_deg, 0.0, 90.0))
    return cobb_deg, True


def _fit_line_least_squares_torch(
    y: torch.Tensor, x: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """可微：(y, x) 最小二乘斜率 a，x = a*y + b。返回 (B,) 的 a。"""
    # y, x: (B, N)
    mean_y = y.mean(dim=dim, keepdim=True)
    mean_x = x.mean(dim=dim, keepdim=True)
    var_y = ((y - mean_y) ** 2).sum(dim=dim) + 1e-8
    cov_yx = ((y - mean_y) * (x - mean_x)).sum(dim=dim)
    a = cov_yx / var_y
    return a


def compute_cobb_from_centerline_torch(
    centerline: torch.Tensor,
    axis: int = DEFAULT_HEIGHT_AXIS,
    top_ratio: float = 1.0 / 3.0,
    bottom_ratio: float = 1.0 / 3.0,
    min_points: int = 3,
) -> torch.Tensor:
    """
    可微：从 centerline (B, G, 3) 计算每样本的 Cobb 角（度），用于训练中的几何一致性损失。
    """
    B, G, _ = centerline.shape
    if G < 2 * min_points:
        return torch.zeros(B, device=centerline.device, dtype=centerline.dtype)

    h = centerline[:, :, axis]
    lateral_axis = 0 if axis != 0 else 2
    x = centerline[:, :, lateral_axis]

    # 按高度排序（每样本独立）
    _, order = torch.sort(h, dim=1)
    batch_idx = torch.arange(B, device=centerline.device).unsqueeze(1).expand(-1, G)
    h_sorted = h[batch_idx, order]
    x_sorted = x[batch_idx, order]

    n_top = max(min_points, int(G * top_ratio))
    n_bottom = max(min_points, int(G * bottom_ratio))
    n_top = min(n_top, G - n_bottom)
    n_bottom = min(n_bottom, G - n_top)

    y_top = h_sorted[:, -n_top:]
    x_top = x_sorted[:, -n_top:]
    y_bot = h_sorted[:, :n_bottom]
    x_bot = x_sorted[:, :n_bottom]

    a_top = _fit_line_least_squares_torch(y_top, x_top)
    a_bot = _fit_line_least_squares_torch(y_bot, x_bot)

    angle_top = torch.atan(a_top)
    angle_bot = torch.atan(a_bot)
    cobb_rad = torch.abs(angle_top - angle_bot)
    cobb_deg = torch.rad2deg(cobb_rad)
    cobb_deg = torch.clamp(cobb_deg, 0.0, 90.0)
    return cobb_deg


def compute_cobb_from_keypoints_torch(
    center: torch.Tensor,
    keypoint_offsets: torch.Tensor,
    end_vertebrae_logits: torch.Tensor,
    axis: int = DEFAULT_HEIGHT_AXIS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    利用端椎/顶椎关键点位置估计 Cobb（可微）。
    keypoint_pos = center + keypoint_offsets；(B, G, 3)。
    end_vertebrae_logits: (B, G, 3)，类别 0/1/2 表示 background/upper/lower 或 0/1/2/3 表示 上端椎/下端椎/顶椎 等。

    若某样本未检测到明确的上下段，返回该样本的 valid=False。
    Returns:
        cobb_deg: (B,), 几何 Cobb 角
        valid: (B,) bool，该样本几何 Cobb 是否有效
    """
    B, G, _ = center.shape
    device = center.device
    keypoints = center + keypoint_offsets
    h = keypoints[:, :, axis]
    lateral_axis = 0 if axis != 0 else 2
    x = keypoints[:, :, lateral_axis]

    # 假设 logits 最后一维 3：0=其他, 1=上端椎, 2=下端椎（或 1=上, 2=下, 3=顶椎）
    pred = end_vertebrae_logits.argmax(dim=-1)
    # 上端椎索引 1，下端椎索引 2
    upper_mask = pred == 1
    lower_mask = pred == 2

    cobb_deg = torch.zeros(B, device=device, dtype=center.dtype)
    valid = torch.zeros(B, device=device, dtype=torch.bool)

    for b in range(B):
        upper_idx = torch.where(upper_mask[b])[0]
        lower_idx = torch.where(lower_mask[b])[0]
        if len(upper_idx) < 1 or len(lower_idx) < 1:
            continue
        h_upper = h[b, upper_idx].mean()
        x_upper = x[b, upper_idx].mean()
        h_lower = h[b, lower_idx].mean()
        x_lower = x[b, lower_idx].mean()
        if (h_upper - h_lower).abs() < 1e-6:
            continue
        # 两点连线斜率（冠状面）
        slope = (x_upper - x_lower) / (h_upper - h_lower + 1e-8)
        # 单段斜率近似 Cobb：用角度表示弯曲程度
        angle = torch.abs(torch.rad2deg(torch.atan(slope)))
        cobb_deg[b] = torch.clamp(angle, 0.0, 90.0)
        valid[b] = True

    return cobb_deg, valid


def compute_cobb_from_keypoints_torch_soft(
    center: torch.Tensor,
    keypoint_offsets: torch.Tensor,
    end_vertebrae_logits: torch.Tensor,
    axis: int = DEFAULT_HEIGHT_AXIS,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    可微：用端椎 logits 的 softmax 权重对关键点做加权平均，再算 Cobb（用于训练中的几何约束）。
    logits 最后一维 3：0=其他, 1=上端椎, 2=下端椎。
    keypoint_pos = center + keypoint_offsets。

    Returns:
        cobb_deg: (B,) 几何 Cobb 角（度）
        valid: (B,) 权重是否足够（上/下段权重和均 > 1e-3）
    """
    B, G, _ = center.shape
    device = center.device
    keypoints = center + keypoint_offsets
    h = keypoints[:, :, axis]
    lateral_axis = 0 if axis != 0 else 2
    x = keypoints[:, :, lateral_axis]

    # softmax 得到软权重，(B, G, 3)
    probs = torch.softmax(end_vertebrae_logits / max(temperature, 1e-6), dim=-1)
    w_upper = probs[:, :, 1]
    w_lower = probs[:, :, 2]

    # 加权平均得到上/下代表点的高度与侧向坐标，保证 (B,) 或 (B,1)
    wu_sum = w_upper.sum(dim=1, keepdim=True).clamp(min=1e-8)
    wl_sum = w_lower.sum(dim=1, keepdim=True).clamp(min=1e-8)
    h_upper = (h * w_upper).sum(dim=1, keepdim=True) / wu_sum
    x_upper = (x * w_upper).sum(dim=1, keepdim=True) / wu_sum
    h_lower = (h * w_lower).sum(dim=1, keepdim=True) / wl_sum
    x_lower = (x * w_lower).sum(dim=1, keepdim=True) / wl_sum

    # 冠状面斜率与角度，保证输出 (B,)
    dh = (h_upper - h_lower).squeeze(-1) + 1e-8
    slope = (x_upper - x_lower).squeeze(-1) / dh
    cobb_rad = torch.atan(torch.abs(slope))
    cobb_deg = torch.rad2deg(cobb_rad)
    cobb_deg = torch.clamp(cobb_deg, 0.0, 90.0).squeeze()
    if cobb_deg.dim() > 1:
        cobb_deg = cobb_deg.mean(dim=-1)
    cobb_deg = cobb_deg.view(B)

    valid = (w_upper.sum(dim=1) > 1e-3) & (w_lower.sum(dim=1) > 1e-3)
    return cobb_deg, valid


def fuse_cobb_with_geometry(
    cobb_reg: float,
    cobb_geom: float,
    uncertainty: float,
    max_uncertainty: float = 5.0,
) -> float:
    """
    用不确定性加权融合回归 Cobb 与几何 Cobb。
    不确定性高时更信任几何约束，降低回归噪声对 MAE 的影响。

    w_reg = 1 / (1 + uncertainty), w_geom = 1 - w_reg
    即 uncertainty 越大，几何权重越大。
    """
    u = min(float(uncertainty), max_uncertainty)
    w_reg = 1.0 / (1.0 + u)
    w_geom = 1.0 - w_reg
    return w_reg * cobb_reg + w_geom * cobb_geom
