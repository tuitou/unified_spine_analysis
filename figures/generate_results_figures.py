#!/usr/bin/env python3
"""
汇报用结果可视化脚本
生成高大上的 MAE 对比图、故事线示意图等，用于 PPT 或报告

用法:
  cd unified_spine_analysis && python figures/generate_results_figures.py

输出:
  figures/output/mae_comparison.png (.pdf)
  figures/output/mae_comparison_asymmetry.png (.pdf)
  figures/output/story_flow.png (.pdf)
  figures/output/severity_pie.png (.pdf)  [示例数据]
"""

import os
import sys

# 项目根目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 使用非交互后端便于无 GUI 环境
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 统一风格：偏学术/汇报风；优先中文字体便于汇报
try:
    import matplotlib.font_manager as fm
    candidates = ["Noto Sans SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"]
    for f in candidates:
        if any(f in x.name for x in fm.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f] + plt.rcParams["font.sans-serif"]
            break
except Exception:
    pass
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _color_bar(ax, bars, highlight_idx=None):
    """为柱状图设置颜色：深色强调，其余浅色"""
    colors = ["#2E86AB", "#A23B72", "#F18F01"]  # 蓝、玫红、橙
    for i, b in enumerate(bars):
        if highlight_idx is not None and i == highlight_idx:
            b.set_facecolor(colors[i % len(colors)])
            b.set_edgecolor(colors[i % len(colors)])
            b.set_linewidth(1.5)
        else:
            b.set_facecolor(plt.cm.Blues(0.4 + 0.3 * (i % 3)))
            b.set_edgecolor("none")
    return bars


def fig_mae_geometry():
    """实验一：几何约束对 MAE 的影响"""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    models = ["无几何约束", "有几何约束"]
    x = np.arange(len(models))
    width = 0.25

    # 数据来源：组会实验总结
    mae_reg = [7.07, 5.81]
    mae_geom = [5.57, 6.26]
    mae_fuse = [5.27, 6.02]

    bars1 = ax.bar(x - width, mae_reg, width, label="MAE(回归头)")
    bars2 = ax.bar(x, mae_geom, width, label="MAE(几何Cobb)")
    bars3 = ax.bar(x + width, mae_fuse, width, label="MAE(融合)")

    _color_bar(ax, bars1)
    _color_bar(ax, bars2)
    _color_bar(ax, bars3)

    ax.set_ylabel("MAE (°)")
    ax.set_title("实验一：几何约束对 Cobb 预测误差的影响")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="gray")
    ax.set_ylim(0, max(mae_reg + mae_geom + mae_fuse) * 1.15)
    ax.axhline(y=0, color="gray", linewidth=0.5)
    fig.tight_layout()
    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(OUTPUT_DIR, f"mae_comparison.{fmt}"), dpi=200)
    plt.close(fig)
    print(f"  saved mae_comparison.png / .pdf")


def fig_mae_asymmetry():
    """实验二：不对称指数约束对 MAE 的影响（快速验证 5 epoch）"""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    models = ["无不对称约束", "有不对称约束"]
    x = np.arange(len(models))
    width = 0.25

    mae_reg = [13.66, 13.66]
    mae_geom = [18.27, 17.67]
    mae_fuse = [10.91, 8.66]

    bars1 = ax.bar(x - width, mae_reg, width, label="MAE(回归头)")
    bars2 = ax.bar(x, mae_geom, width, label="MAE(几何Cobb)")
    bars3 = ax.bar(x + width, mae_fuse, width, label="MAE(融合)")

    _color_bar(ax, bars1)
    _color_bar(ax, bars2)
    _color_bar(ax, bars3)

    ax.set_ylabel("MAE (°)")
    ax.set_title("实验二：体表不对称约束对融合 MAE 的影响（5 epoch）")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="gray")
    ax.set_ylim(0, max(mae_reg + mae_geom + mae_fuse) * 1.15)
    ax.axhline(y=0, color="gray", linewidth=0.5)
    # 标注下降
    ax.annotate("↓ 2.25°", xy=(1, 8.66), xytext=(1, 11.5),
                fontsize=10, color="#A23B72", ha="center",
                arrowprops=dict(arrowstyle="->", color="#A23B72", lw=1.2))
    fig.tight_layout()
    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(OUTPUT_DIR, f"mae_comparison_asymmetry.{fmt}"), dpi=200)
    plt.close(fig)
    print(f"  saved mae_comparison_asymmetry.png / .pdf")


def fig_story_flow():
    """故事线流程图：问题 → 缺口 → 方案 → 验证 → 结论"""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    steps = [
        (1.2, "问题", "噪声点云\n可解释性\n先验未用"),
        (3.2, "缺口", "去噪与多任务\n未统一\n先验未系统化"),
        (5.2, "方案", "统一建模\n+ 几何\n+ 不对称"),
        (7.2, "验证", "几何↑回归头\n不对称↓融合MAE"),
        (9.0, "结论", "自圆其说\n可复现"),
    ]
    colors = ["#3d5a80", "#ee6c4d", "#2e86ab", "#a23b72", "#2d6a4f"]
    for i, (x, title, text) in enumerate(steps):
        box = plt.Rectangle((x - 0.5, 1.2), 1.4, 1.8, facecolor=colors[i], alpha=0.85, edgecolor="white", linewidth=1.5)
        ax.add_patch(box)
        ax.text(x + 0.2, 2.5, title, fontsize=12, fontweight="bold", color="white", ha="center")
        ax.text(x + 0.2, 1.85, text, fontsize=8, color="white", ha="center", va="top")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.0, 2.1), xytext=(x + 0.9, 2.1),
                        arrowprops=dict(arrowstyle="->", color="gray", lw=2))
    ax.text(5, 0.5, "统一脊柱侧弯分析 · 汇报故事线", fontsize=11, ha="center", color="gray")
    fig.tight_layout()
    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(OUTPUT_DIR, f"story_flow.{fmt}"), dpi=200)
    plt.close(fig)
    print(f"  saved story_flow.png / .pdf")


def fig_severity_example():
    """侧弯程度分布示例（用于展示输出形态，可替换为真实筛查结果）"""
    fig, ax = plt.subplots(figsize=(4.5, 4))
    labels = ["正常\n(<10°)", "轻度\n(10°–25°)", "中度\n(25°–40°)", "重度\n(>40°)"]
    sizes = [35, 40, 18, 7]
    colors = ["#4CAF50", "#8BC34A", "#FFC107", "#F44336"]
    explode = (0, 0.02, 0.02, 0.02)
    ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct="%1.0f%%",
           startangle=90, textprops={"fontsize": 10}, pctdistance=0.75)
    ax.set_title("筛查输出示例：侧弯程度分布")
    fig.tight_layout()
    for fmt in ["png", "pdf"]:
        fig.savefig(os.path.join(OUTPUT_DIR, f"severity_pie.{fmt}"), dpi=200)
    plt.close(fig)
    print(f"  saved severity_pie.png / .pdf")


def main():
    print("Generating result figures in:", OUTPUT_DIR)
    fig_mae_geometry()
    fig_mae_asymmetry()
    fig_story_flow()
    fig_severity_example()
    print("Done. Outputs in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
