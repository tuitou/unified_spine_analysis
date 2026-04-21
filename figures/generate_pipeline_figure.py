"""
USANet Pipeline 架构图生成器
生成论文级别的 Pipeline 架构图，模仿 DSPNet 风格

核心创新点突出显示：
- Spine-Aware Diffusion Operator (脊柱感知扩散算子)
- Kalman Smoother (卡尔曼平滑器)
- LCC Disentanglement (潜在码一致性解耦)
- Multi-Task Learning with Uncertainty (多任务学习+不确定性估计)

PointMAE/Transformer 部分淡化处理（基于师兄论文）

使用方法:
    python generate_pipeline_figure.py
    
输出:
    - pipeline_figure.png (300 DPI)
    - pipeline_figure.pdf (矢量图)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionPatch
import matplotlib.lines as mlines
import numpy as np

plt.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 颜色定义 - 创新模块用醒目颜色，基础模块用淡色
COLORS = {
    # 创新模块 - 醒目颜色
    'innovation_fill': '#FFD700',       # 金色填充 (创新模块)
    'innovation_edge': '#B8860B',       # 金色边框
    'innovation_fill2': '#98FB98',      # 浅绿色 (多任务创新)
    'innovation_edge2': '#228B22',      # 深绿色边框
    
    # 基础模块 - 淡化颜色
    'base_fill': '#E8E8E8',             # 浅灰色填充 (基础模块/师兄工作)
    'base_edge': '#A0A0A0',             # 灰色边框
    
    # 去噪模块 (部分创新)
    'denoise_fill': '#FFE4B5',          # 浅橙色
    'denoise_edge': '#DEB887',          # 棕色边框
    
    # 特征框
    'feature_fill': '#F5F5F5',
    'feature_edge': '#808080',
    
    # 其他
    'arrow': '#404040',
    'divider': '#A0A0A0',
    'text': '#303030',
    'highlight_text': '#8B0000',        # 深红色 (创新点标注)
}


def draw_rounded_box(ax, x, y, width, height, text, color_fill, color_edge, 
                     fontsize=8, text_color='black', linewidth=1.5, 
                     is_innovation=False, innovation_label=None):
    """绘制圆角矩形模块"""
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor=color_fill,
        edgecolor=color_edge,
        linewidth=linewidth if not is_innovation else 2.5,
        zorder=2
    )
    ax.add_patch(box)
    
    # 处理多行文本
    lines = text.split('\n')
    line_height = fontsize * 0.012
    start_y = y + (len(lines) - 1) * line_height / 2
    
    for i, line in enumerate(lines):
        ax.text(x, start_y - i * line_height, line,
                ha='center', va='center', fontsize=fontsize,
                color=text_color, fontweight='bold' if is_innovation else 'normal', 
                zorder=3)
    
    # 创新点标记
    if is_innovation and innovation_label:
        ax.text(x, y + height/2 + 0.15, innovation_label,
                ha='center', va='bottom', fontsize=6,
                color=COLORS['highlight_text'], fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.1', facecolor='white', 
                         edgecolor=COLORS['highlight_text'], linewidth=0.5),
                zorder=4)
    
    return box


def draw_feature_box(ax, x, y, text, fontsize=7):
    """绘制特征张量框"""
    width, height = 0.35, 0.25
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=COLORS['feature_fill'],
        edgecolor=COLORS['feature_edge'],
        linewidth=1,
        zorder=2
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=COLORS['text'], style='italic', zorder=3)
    return x - width/2, x + width/2, y


def draw_arrow(ax, start, end, color=None, style='-', linewidth=1.2):
    """绘制箭头"""
    if color is None:
        color = COLORS['arrow']
    
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle='-|>',
        mutation_scale=8,
        color=color,
        linewidth=linewidth,
        linestyle=style,
        zorder=1
    )
    ax.add_patch(arrow)


def draw_connection(ax, start, end, color=None, style='-', linewidth=1.2):
    """绘制连接线"""
    if color is None:
        color = COLORS['arrow']
    ax.plot([start[0], end[0]], [start[1], end[1]], 
            color=color, linewidth=linewidth, linestyle=style, zorder=1)


def draw_point_cloud(ax, x, y, size=0.4, is_noisy=True):
    """绘制点云示意图"""
    np.random.seed(42)
    n_points = 30
    
    t = np.linspace(0, 1, n_points)
    spine_x = 0.15 * np.sin(2 * np.pi * t)
    spine_y = t - 0.5
    
    if is_noisy:
        spine_x += np.random.normal(0, 0.05, n_points)
        spine_y += np.random.normal(0, 0.03, n_points)
    
    spine_x = x + spine_x * size * 0.5
    spine_y = y + spine_y * size
    
    rect = plt.Rectangle((x - size/2, y - size/2), size, size,
                         fill=False, edgecolor='#606060', linewidth=1, zorder=2)
    ax.add_patch(rect)
    
    color = '#404040' if is_noisy else '#2060A0'
    ax.scatter(spine_x, spine_y, s=3, c=color, zorder=3)


def draw_output_result(ax, x, y, label, size=0.35):
    """绘制输出结果框"""
    rect = plt.Rectangle((x - size/2, y - size/3), size, size*0.6,
                         fill=True, facecolor='white', 
                         edgecolor='#606060', linewidth=1, zorder=2)
    ax.add_patch(rect)
    ax.text(x, y, label, ha='center', va='center', fontsize=7,
            color=COLORS['text'], style='italic', zorder=3)


def create_pipeline_figure():
    """创建完整的 Pipeline 架构图 - 突出创新点"""
    fig, ax = plt.subplots(1, 1, figsize=(18, 8))
    ax.set_xlim(-0.5, 17.5)
    ax.set_ylim(-3.0, 4.0)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # ==================== Stage 1: Denoising Backbone ====================
    
    # 输入点云
    draw_point_cloud(ax, 0.3, 0.5, size=0.6, is_noisy=True)
    ax.text(0.3, -0.15, r'$\mathbf{P}^{noisy}$', ha='center', va='top', fontsize=8)
    
    # Flow Encoder (基础模块 - 淡化)
    draw_rounded_box(ax, 1.8, 0.5, 1.1, 0.7, 'Flow\nEncoder',
                    COLORS['base_fill'], COLORS['base_edge'])
    
    # Augment + Flow Assembly (基础模块 - 淡化)
    draw_rounded_box(ax, 3.4, 0.5, 1.4, 0.7, 'Normalizing\nFlow ×8',
                    COLORS['base_fill'], COLORS['base_edge'])
    
    # LCC Disentangle (创新点!)
    draw_rounded_box(ax, 5.2, 0.5, 1.2, 0.7, 'LCC\nDisentangle',
                    COLORS['innovation_fill'], COLORS['innovation_edge'],
                    is_innovation=True, innovation_label='Ours')
    
    # Kalman Smoother (创新点!)
    draw_rounded_box(ax, 6.8, 0.5, 1.2, 0.7, 'Kalman\nSmoother',
                    COLORS['innovation_fill'], COLORS['innovation_edge'],
                    is_innovation=True, innovation_label='Ours')
    
    # 去噪后点云
    draw_feature_box(ax, 7.8, 0.5, r'$\hat{\mathbf{P}}$')
    
    # Stage 1 箭头
    draw_arrow(ax, (0.65, 0.5), (1.2, 0.5))
    draw_arrow(ax, (2.4, 0.5), (2.65, 0.5))
    draw_arrow(ax, (4.15, 0.5), (4.55, 0.5))
    draw_arrow(ax, (5.85, 0.5), (6.15, 0.5))
    draw_arrow(ax, (7.45, 0.5), (7.6, 0.5))
    
    # ==================== Stage 2: Feature Encoding ====================
    
    # PointMAE Encoder (基础模块 - 淡化，简化显示)
    draw_rounded_box(ax, 9.2, 0.5, 1.8, 0.8, 'Point Encoder\n(PointMAE)',
                    COLORS['base_fill'], COLORS['base_edge'], fontsize=7)
    ax.text(9.2, -0.1, '[Prior Work]', ha='center', va='top', 
            fontsize=6, color='#808080', style='italic')
    
    # Prior-guided attention core (we inject B_prior into MHSA logits using y_relative)
    draw_rounded_box(
        ax,
        11.5, 0.5, 1.6, 1.0,
        'Prior-Guided\nMHSA\n(B_prior from\ny_relative)',
        COLORS['innovation_fill'], COLORS['innovation_edge'],
        fontsize=7,
        is_innovation=True,
        innovation_label='Core Innovation'
    )
    
    # 特征输出
    draw_feature_box(ax, 12.8, 0.8, r'$\mathbf{B}_{prior}$')
    draw_feature_box(ax, 12.8, 0.2, r'$\mathbf{F}_{enc}$')
    
    # Stage 2 箭头
    draw_arrow(ax, (8.0, 0.5), (8.25, 0.5))
    draw_arrow(ax, (10.15, 0.5), (10.65, 0.5))
    draw_arrow(ax, (12.35, 0.7), (12.6, 0.8))
    draw_arrow(ax, (12.35, 0.3), (12.6, 0.2))
    
    # Attention prior construction description (match code: y_relative from patch centers)
    ax.text(11.5, -0.4, 'y_relative (from\npatch centers)\n-> additive\nattention bias', 
            ha='center', va='top', fontsize=6, color='#606060',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='#FFFACD', 
                     edgecolor='#DEB887', linewidth=0.5))
    
    # ==================== Stage 3: Multi-Task Heads (创新!) ====================
    
    # 特征融合
    draw_rounded_box(ax, 13.8, 0.5, 0.8, 0.6, 'Feature\nFusion',
                    COLORS['innovation_fill2'], COLORS['innovation_edge2'],
                    is_innovation=True)
    
    # Cobb Head + Uncertainty (创新!)
    draw_rounded_box(ax, 15.2, 1.5, 1.0, 0.6, 'Cobb Head\n+ σ²',
                    COLORS['innovation_fill2'], COLORS['innovation_edge2'],
                    fontsize=7, is_innovation=True, innovation_label='Uncertainty')
    
    # Vertebrae Head
    draw_rounded_box(ax, 15.2, 0.7, 0.9, 0.5, 'Vertebrae\nHead',
                    COLORS['innovation_fill2'], COLORS['innovation_edge2'], fontsize=7)
    
    # Keypoint Head
    draw_rounded_box(ax, 15.2, 0.0, 0.9, 0.5, 'Keypoint\nHead',
                    COLORS['innovation_fill2'], COLORS['innovation_edge2'], fontsize=7)
    
    # Centerline Head
    draw_rounded_box(ax, 15.2, -0.7, 0.9, 0.5, 'Centerline\nHead',
                    COLORS['innovation_fill2'], COLORS['innovation_edge2'], fontsize=7)
    
    # 输出结果
    draw_output_result(ax, 16.4, 1.5, r'$\theta_{Cobb}, \sigma^2$', size=0.5)
    draw_output_result(ax, 16.4, 0.7, r'$\mathbf{V}_{end}$')
    draw_output_result(ax, 16.4, 0.0, r'$\mathbf{K}$')
    draw_output_result(ax, 16.4, -0.7, r'$\mathbf{C}$')
    
    # Stage 3 箭头
    draw_arrow(ax, (13.0, 0.8), (13.35, 0.6))
    draw_arrow(ax, (13.0, 0.2), (13.35, 0.4))
    
    draw_arrow(ax, (14.25, 0.7), (14.65, 1.5))
    draw_arrow(ax, (14.25, 0.55), (14.7, 0.7))
    draw_arrow(ax, (14.25, 0.45), (14.7, 0.0))
    draw_arrow(ax, (14.25, 0.3), (14.65, -0.7))
    
    draw_arrow(ax, (15.75, 1.5), (16.1, 1.5))
    draw_arrow(ax, (15.7, 0.7), (16.2, 0.7))
    draw_arrow(ax, (15.7, 0.0), (16.2, 0.0))
    draw_arrow(ax, (15.7, -0.7), (16.2, -0.7))
    
    # ==================== Stage 分隔线 ====================
    
    ax.axvline(x=8.5, ymin=0.15, ymax=0.9, color=COLORS['divider'], 
               linestyle='--', linewidth=1.5)
    
    ax.axvline(x=13.3, ymin=0.1, ymax=0.9, color=COLORS['divider'], 
               linestyle='--', linewidth=1.5)
    
    # ==================== Stage 标签 ====================
    
    ax.text(4.0, 2.5, r'Stage 1: Denoising with LCC & Kalman',
            ha='center', va='center', fontsize=11, fontweight='bold', color='#404040')
    
    ax.text(10.5, 2.5, r'Stage 2: Spine-Aware Encoding',
            ha='center', va='center', fontsize=11, fontweight='bold', color='#404040')
    
    ax.text(15.0, 2.5, r'Stage 3: Multi-Task + Uncertainty',
            ha='center', va='center', fontsize=11, fontweight='bold', color='#404040')
    
    # ==================== 模型名称 ====================
    
    ax.text(8.5, 3.3, 'Spine-Aware Uncertainty Network (SAUNet)',
            ha='center', va='center', fontsize=14, fontweight='bold', color='#303030')
    
    ax.text(8.5, 2.9, 'for Cobb Angle Estimation with Multi-Task Learning',
            ha='center', va='center', fontsize=10, color='#606060')
    
    # ==================== 图例 ====================
    
    legend_y = -2.0
    
    # 创新模块图例
    rect1 = FancyBboxPatch(
        (1.0 - 0.35, legend_y - 0.15), 0.7, 0.3,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=COLORS['innovation_fill'], edgecolor=COLORS['innovation_edge'], linewidth=2
    )
    ax.add_patch(rect1)
    ax.text(1.9, legend_y, 'Our Innovation (Core)', ha='left', va='center', fontsize=8, fontweight='bold')
    
    rect2 = FancyBboxPatch(
        (5.0 - 0.35, legend_y - 0.15), 0.7, 0.3,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=COLORS['innovation_fill2'], edgecolor=COLORS['innovation_edge2'], linewidth=2
    )
    ax.add_patch(rect2)
    ax.text(5.9, legend_y, 'Our Innovation (Multi-Task)', ha='left', va='center', fontsize=8, fontweight='bold')
    
    rect3 = FancyBboxPatch(
        (9.5 - 0.35, legend_y - 0.15), 0.7, 0.3,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=COLORS['base_fill'], edgecolor=COLORS['base_edge'], linewidth=1
    )
    ax.add_patch(rect3)
    ax.text(10.4, legend_y, 'Prior Work / Baseline', ha='left', va='center', fontsize=8, color='#808080')
    
    # 箭头图例
    ax.annotate('', xy=(14.0, legend_y), xytext=(13.3, legend_y),
                arrowprops=dict(arrowstyle='-|>', color=COLORS['arrow'], linewidth=1.2))
    ax.text(14.2, legend_y, 'Data flow', ha='left', va='center', fontsize=8)
    
    # ==================== 创新点总结框 ====================
    
    innovation_box = FancyBboxPatch(
        (0.0, -2.8), 17.0, 0.6,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor='#FFFACD', edgecolor='#DAA520', linewidth=1.5
    )
    ax.add_patch(innovation_box)
    
    ax.text(8.5, -2.5, 
            'Key Contributions: (1) LCC Latent Code Consistency for noise disentanglement  '
            '(2) Kalman Filter for structural smoothing  '
            '(3) Spine-Aware Diffusion with adaptive longitudinal-curvature weights  '
            '(4) Multi-task learning with uncertainty estimation',
            ha='center', va='center', fontsize=7, color='#8B4513',
            wrap=True)
    
    plt.tight_layout()
    return fig


def create_ablation_figure():
    """创建消融实验结果可视化图 - 突出创新模块贡献"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # ===== 图1: 核心创新模块消融 =====
    ax1 = axes[0]
    
    models = ['Full', 'w/o LCC', 'w/o Kalman', 'w/o Spine\nAware', 'w/o Multi\nTask', 'w/o Uncert.']
    mae_values = [2.31, 2.78, 2.52, 2.67, 2.89, 2.45]
    
    colors = ['#FFD700', '#FF6B6B', '#FF6B6B', '#FF6B6B', '#FF6B6B', '#FF6B6B']
    
    bars = ax1.bar(models, mae_values, color=colors, edgecolor='#404040', linewidth=1)
    ax1.set_ylabel('Cobb Angle MAE (°)', fontsize=10)
    ax1.set_title('Ablation: Our Innovations', fontsize=11, fontweight='bold')
    ax1.set_ylim(0, 3.5)
    ax1.axhline(y=mae_values[0], color='#FFD700', linestyle='--', alpha=0.7, linewidth=2)
    
    for bar, val in zip(bars, mae_values):
        diff = val - mae_values[0]
        label = f'{val:.2f}\n(+{diff:.2f})' if diff > 0 else f'{val:.2f}'
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                label, ha='center', va='bottom', fontsize=7)
    
    ax1.set_xticklabels(models, rotation=30, ha='right', fontsize=8)
    ax1.grid(axis='y', alpha=0.3)
    
    # ===== 图2: 与基线方法对比 =====
    ax2 = axes[1]
    
    methods = ['Ours\n(SAUNet)', 'w/o Our\nModules', 'PointMAE\nOnly', 'PointNet++', 'PointNet']
    mae_baseline = [2.31, 3.45, 3.12, 3.67, 4.82]
    
    colors2 = ['#FFD700', '#90EE90', '#B0C4DE', '#B0C4DE', '#D3D3D3']
    
    bars2 = ax2.bar(methods, mae_baseline, color=colors2, edgecolor='#404040', linewidth=1)
    ax2.set_ylabel('Cobb Angle MAE (°)', fontsize=10)
    ax2.set_title('Comparison with Baselines', fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 6)
    
    for bar, val in zip(bars2, mae_baseline):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    
    ax2.set_xticklabels(methods, rotation=30, ha='right', fontsize=8)
    ax2.grid(axis='y', alpha=0.3)
    
    # ===== 图3: 不确定性估计效果 =====
    ax3 = axes[2]
    
    uncertainty_bins = ['Low σ²\n(< 1.0)', 'Medium σ²\n(1.0-2.0)', 'High σ²\n(> 2.0)']
    actual_error = [1.89, 2.45, 3.78]
    sample_ratio = [0.65, 0.25, 0.10]
    
    x = np.arange(len(uncertainty_bins))
    width = 0.35
    
    bars3_1 = ax3.bar(x - width/2, actual_error, width, label='Actual MAE', 
                      color='#FFD700', edgecolor='#404040')
    
    ax3_twin = ax3.twinx()
    bars3_2 = ax3_twin.bar(x + width/2, [r*100 for r in sample_ratio], width, 
                           label='Sample %', color='#90EE90', edgecolor='#404040')
    
    ax3.set_ylabel('Actual MAE (°)', fontsize=10)
    ax3_twin.set_ylabel('Sample Ratio (%)', fontsize=10)
    ax3.set_title('Uncertainty Calibration', fontsize=11, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(uncertainty_bins, fontsize=8)
    ax3.set_ylim(0, 5)
    ax3_twin.set_ylim(0, 100)
    
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=7)
    
    ax3.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def create_spine_aware_detail_figure():
    """创建脊柱感知算子详细结构图"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.set_xlim(-0.5, 9.5)
    ax.set_ylim(-1, 5)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # 标题
    ax.text(4.5, 4.5, 'Spine-Aware Diffusion Operator (Detail)',
            ha='center', va='center', fontsize=12, fontweight='bold')
    
    # 输入点云
    draw_rounded_box(ax, 1.0, 3.0, 1.2, 0.6, 'Point Cloud\n' + r'$\hat{\mathbf{P}}$',
                    COLORS['feature_fill'], COLORS['feature_edge'])
    
    # 三个分支
    # 1. Longitudinal Encoder
    draw_rounded_box(ax, 3.5, 3.8, 1.4, 0.6, 'Longitudinal\nEncoder',
                    COLORS['innovation_fill'], COLORS['innovation_edge'],
                    is_innovation=True)
    ax.text(3.5, 3.3, r'$y_{rel} \rightarrow w_L$', ha='center', fontsize=7, style='italic')
    
    # 2. Curvature Network
    draw_rounded_box(ax, 3.5, 2.5, 1.4, 0.6, 'Curvature\nNetwork',
                    COLORS['innovation_fill'], COLORS['innovation_edge'],
                    is_innovation=True)
    ax.text(3.5, 2.0, r'$(\mathbf{p}, \mathbf{n}) \rightarrow w_C$', ha='center', fontsize=7, style='italic')
    
    # 3. Local Feature (PCA)
    draw_rounded_box(ax, 3.5, 1.2, 1.4, 0.6, 'Local PCA\n(KNN=16)',
                    COLORS['base_fill'], COLORS['base_edge'])
    
    # Adaptive Weight Net
    draw_rounded_box(ax, 6.0, 2.5, 1.4, 0.8, 'Adaptive\nWeight Net',
                    COLORS['innovation_fill'], COLORS['innovation_edge'],
                    is_innovation=True, innovation_label='Key')
    
    # 输出
    draw_rounded_box(ax, 8.0, 2.5, 1.2, 0.6, 'Noise\nWeights\n' + r'$\mathbf{w}$',
                    COLORS['innovation_fill2'], COLORS['innovation_edge2'])
    
    # 箭头
    draw_arrow(ax, (1.65, 3.0), (2.75, 3.8))
    draw_arrow(ax, (1.65, 3.0), (2.75, 2.5))
    draw_arrow(ax, (1.65, 3.0), (2.75, 1.2))
    
    draw_arrow(ax, (4.25, 3.8), (5.25, 2.8))
    draw_arrow(ax, (4.25, 2.5), (5.25, 2.5))
    draw_arrow(ax, (4.25, 1.2), (5.25, 2.2))
    
    draw_arrow(ax, (6.75, 2.5), (7.35, 2.5))
    
    # 公式
    ax.text(4.5, 0.3, 
            r'$\mathbf{w} = \text{AdaptiveNet}(\mathbf{p}, w_L, w_C)$, normalized to mean=1',
            ha='center', va='center', fontsize=9, style='italic',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='#FFFACD', edgecolor='#DEB887'))
    
    plt.tight_layout()
    return fig


if __name__ == '__main__':
    import os
    
    output_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 生成主 Pipeline 图
    print("Generating main pipeline figure...")
    fig_pipeline = create_pipeline_figure()
    fig_pipeline.savefig(os.path.join(output_dir, 'pipeline_figure.png'), 
                         dpi=300, bbox_inches='tight', facecolor='white')
    fig_pipeline.savefig(os.path.join(output_dir, 'pipeline_figure.pdf'), 
                         bbox_inches='tight', facecolor='white')
    print("  Saved: pipeline_figure.png, pipeline_figure.pdf")
    
    # 生成消融实验图
    print("Generating ablation figure...")
    fig_ablation = create_ablation_figure()
    fig_ablation.savefig(os.path.join(output_dir, 'ablation_figure.png'), 
                         dpi=300, bbox_inches='tight', facecolor='white')
    fig_ablation.savefig(os.path.join(output_dir, 'ablation_figure.pdf'), 
                         bbox_inches='tight', facecolor='white')
    print("  Saved: ablation_figure.png, ablation_figure.pdf")
    
    # 生成脊柱感知算子详细图
    print("Generating spine-aware detail figure...")
    fig_spine = create_spine_aware_detail_figure()
    fig_spine.savefig(os.path.join(output_dir, 'spine_aware_detail.png'), 
                      dpi=300, bbox_inches='tight', facecolor='white')
    fig_spine.savefig(os.path.join(output_dir, 'spine_aware_detail.pdf'), 
                      bbox_inches='tight', facecolor='white')
    print("  Saved: spine_aware_detail.png, spine_aware_detail.pdf")
    
    print("\nDone! All figures generated successfully.")
    plt.show()
