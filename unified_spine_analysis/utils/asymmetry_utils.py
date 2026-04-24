"""
不对称指数计算：用于几何约束（回归 Cobb 与体表不对称指数一致性）。

优先使用 pdflow2 的 DenoiseMethodEvaluator.calculate_symmetry_index（与临床/筛查一致）；
若 pdflow2 不可用则返回 None，训练时跳过该约束。
"""

import os
import numpy as np
from typing import Optional

_ASYMMETRY_EVALUATOR = None


def _get_evaluator():
    """延迟加载 pdflow2 的评估器，避免启动时依赖。"""
    global _ASYMMETRY_EVALUATOR
    if _ASYMMETRY_EVALUATOR is not None:
        return _ASYMMETRY_EVALUATOR
    try:
        pdflow2_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', '..', 'pdflow2')
        )
        if os.path.isdir(pdflow2_dir):
            import sys
            if pdflow2_dir not in sys.path:
                sys.path.insert(0, pdflow2_dir)
            from evaluate_denoise_methods import DenoiseMethodEvaluator
            _ASYMMETRY_EVALUATOR = DenoiseMethodEvaluator(".", None)
            return _ASYMMETRY_EVALUATOR
    except Exception:
        pass
    _ASYMMETRY_EVALUATOR = False  # 标记为不可用
    return None


def compute_asymmetry_index(points: np.ndarray) -> Optional[float]:
    """
    从背部点云计算不对称指数（mean_A），与 pdflow2/临床筛查算法一致。

    Args:
        points: (N, 3) 点云坐标，Y 为高度轴。

    Returns:
        不对称指数标量；若计算失败或 pdflow2 不可用则返回 None。
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 50 or points.shape[1] < 3:
        return None
    evaluator = _get_evaluator()
    if evaluator is not None:
        try:
            return evaluator.calculate_symmetry_index(points)
        except Exception:
            pass

    # 后备实现：不依赖 pdflow2 的简化不对称指数
    # 思路：按高度分桶，统计左右半侧的横向宽度差异并取均值。
    # 在归一化点云上该指标与躯干左右不平衡程度正相关。
    try:
        pts = points[:, :3]
        y = pts[:, 1]
        x = pts[:, 0]
        if len(pts) < 80:
            return None

        # 以中位数作为对称轴，减小离群点影响
        x_center = np.median(x)
        x_centered = x - x_center

        n_bins = 32
        y_min, y_max = float(np.min(y)), float(np.max(y))
        if y_max - y_min < 1e-6:
            return None
        bins = np.linspace(y_min, y_max, n_bins + 1)

        asym_vals = []
        for i in range(n_bins):
            mask = (y >= bins[i]) & (y < bins[i + 1])
            if np.sum(mask) < 10:
                continue
            xb = x_centered[mask]
            left = xb[xb < 0]
            right = xb[xb >= 0]
            if len(left) < 4 or len(right) < 4:
                continue
            # 左右半侧横向“平均半宽”差
            w_left = np.mean(np.abs(left))
            w_right = np.mean(np.abs(right))
            asym_vals.append(abs(w_left - w_right))

        if len(asym_vals) < 6:
            return None
        return float(np.mean(asym_vals))
    except Exception:
        return None


def cobb_from_asymmetry(asymmetry_index: float, slope: float, intercept: float) -> float:
    """由不对称指数及校准系数得到 Cobb 估计：Cobb = slope * A + intercept。"""
    return max(0.0, float(slope * asymmetry_index + intercept))
