#!/usr/bin/env python3
"""
脊柱侧弯筛查高级示意图
生成可用于 PPT/汇报的「点云 → 去噪与中心线 → Cobb 角」三栏示意图（PNG/PDF）

用法:
  cd unified_spine_analysis && python figures/generate_spine_screening_figure.py

输出:
  figures/output/spine_screening_pipeline.png (.pdf)  三栏流程图
  figures/output/spine_screening_single.png (.pdf)     单图版（中心线 + Cobb 角）
"""

import os
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Arc
from matplotlib.collections import LineCollection

# 中文字体
try:
    import matplotlib.font_manager as fm
    for f in ["Noto Sans SC", "WenQuanYi Micro Hei", "SimHei"]:
        if any(f in x.name for x in fm.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f]
            break
except Exception:
    pass
plt.rcParams["axes.unicode_minus"] = False


def _spine_curve(t, cobb_deg=18):
    """参数化脊柱侧弯曲线（Y 向上，X 为左右），轻度 S 形"""
    # t in [0,1], 曲线从下到上
    y = t * 2 - 1
    # 侧弯：中间偏左再回正
    bend = cobb_deg * 0.02
    x = bend * np.sin(np.pi * t)
    return x, y


def _points_around_curve(n_curve=80, n_noise=800, cobb_deg=18, noise=0.03):
    """沿脊柱曲线生成两侧点云 + 噪声，模拟背部点云"""
    t = np.linspace(0, 1, n_curve)
    cx, cy = _spine_curve(t, cobb_deg)
    # 曲线两侧加点
    points_x, points_y = [], []
    for i in range(len(t)):
        width = 0.15 + 0.1 * (1 - abs(t[i] - 0.5) * 2)
        for _ in range(n_noise // n_curve):
            u = np.random.uniform(-width, width)
            v = np.random.normal(0, 0.02)
            points_x.append(cx[i] + u + v)
            points_y.append(cy[i] + np.random.normal(0, 0.01))
    # 曲线上的点
    for i in range(len(cx)):
        points_x.append(cx[i])
        points_y.append(cy[i])
    return np.array(points_x), np.array(points_y), np.array(cx), np.array(cy)


def draw_pipeline_three_panels():
    """三栏：原始点云 | 去噪+中心线 | Cobb角标注"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    fig.patch.set_facecolor("#fafafa")
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")

    # 共用一条脊柱曲线与点
    px, py, cx, cy = _points_around_curve(cobb_deg=20, n_noise=1200)
    # 找 Cobb 角位置：曲率最大处约在 t=0.5
    t = np.linspace(0, 1, len(cx))
    apex_idx = len(cx) // 2
    upper_idx = len(cx) // 4
    lower_idx = 3 * len(cx) // 4

    # ----- 栏 1：原始/噪声点云 -----
    ax1 = axes[0]
    ax1.scatter(px, py, s=2, c="#4a90a4", alpha=0.6, edgecolors="none")
    ax1.set_xlim(-0.6, 0.6)
    ax1.set_ylim(-1.2, 1.2)
    ax1.set_title("背部点云输入\nBack point cloud", fontsize=12, pad=8)
    ax1.add_patch(FancyBboxPatch((-0.65, -1.25), 1.3, 2.5, boxstyle="round,pad=0.02",
                                  facecolor="white", edgecolor="#ccc", linewidth=1.2))

    # ----- 栏 2：去噪 + 中心线 -----
    ax2 = axes[1]
    # 模拟“去噪后”点更集中
    px2 = px + np.random.normal(0, 0.008, size=px.shape)
    py2 = py + np.random.normal(0, 0.008, size=py.shape)
    ax2.scatter(px2, py2, s=1.5, c="#7eb8da", alpha=0.4, edgecolors="none")
    ax2.plot(cx, cy, color="#c23a2b", linewidth=3, label="Spine centerline", zorder=5)
    ax2.scatter(cx, cy, c="#c23a2b", s=18, zorder=6, edgecolors="white", linewidths=0.5)
    ax2.set_xlim(-0.6, 0.6)
    ax2.set_ylim(-1.2, 1.2)
    ax2.set_title("去噪与脊柱中心线\nDenoised + centerline", fontsize=12, pad=8)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.add_patch(FancyBboxPatch((-0.65, -1.25), 1.3, 2.5, boxstyle="round,pad=0.02",
                                 facecolor="white", edgecolor="#ccc", linewidth=1.2))

    # ----- 栏 3：Cobb 角 -----
    ax3 = axes[2]
    ax3.plot(cx, cy, color="#2d6a4f", linewidth=2.5, zorder=2)
    ax3.scatter(cx, cy, c="#2d6a4f", s=12, zorder=3, alpha=0.8)
    # 上端椎、下端椎、顶椎
    ax3.scatter(cx[upper_idx], cy[upper_idx], s=120, c="#e63946", marker="o", zorder=5,
                edgecolors="white", linewidths=2, label="Upper end")
    ax3.scatter(cx[lower_idx], cy[lower_idx], s=120, c="#e63946", marker="o", zorder=5,
                edgecolors="white", linewidths=2, label="Lower end")
    ax3.scatter(cx[apex_idx], cy[apex_idx], s=100, c="#f4a261", marker="s", zorder=5,
                edgecolors="white", linewidths=2, label="Apex")
    # Cobb 角弧线（示意）
    theta = np.linspace(-0.4, 0.4, 40)
    r_arc = 0.35
    ax3.plot(cx[apex_idx] + r_arc * np.cos(theta), cy[apex_idx] + r_arc * np.sin(theta),
             color="#1d3557", linewidth=2, zorder=4)
    ax3.text(0.5, -1.35, "Cobb ≈ 18.5°", fontsize=14, fontweight="bold", ha="center",
             color="#1d3557")
    ax3.set_xlim(-0.6, 0.6)
    ax3.set_ylim(-1.2, 1.2)
    ax3.set_title("Cobb 角与端椎\nCobb angle", fontsize=12, pad=8)
    ax3.legend(loc="upper right", fontsize=8)
    ax3.add_patch(FancyBboxPatch((-0.65, -1.25), 1.3, 2.5, boxstyle="round,pad=0.02",
                                 facecolor="white", edgecolor="#ccc", linewidth=1.2))

    plt.tight_layout()
    for fmt in ["png", "pdf"]:
        path = os.path.join(OUTPUT_DIR, f"spine_screening_pipeline.{fmt}")
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"  saved {path}")
    plt.close(fig)


def draw_single_premium():
    """单图版：中心线 + Cobb 角 + 端椎，适合做 PPT 主图"""
    fig, ax = plt.subplots(figsize=(6, 7))
    fig.patch.set_facecolor("#1a2332")
    ax.set_facecolor("#1a2332")
    ax.set_aspect("equal")
    ax.axis("off")

    px, py, cx, cy = _points_around_curve(cobb_deg=22, n_noise=600)
    t = np.linspace(0, 1, len(cx))
    apex_idx = len(cx) // 2
    upper_idx = len(cx) // 4
    lower_idx = 3 * len(cx) // 4

    # 背景点云（淡）
    ax.scatter(px, py, s=3, c="#3d5a80", alpha=0.35, edgecolors="none")
    # 中心线
    ax.plot(cx, cy, color="#00d4aa", linewidth=3.5, zorder=5)
    ax.scatter(cx, cy, c="#00d4aa", s=25, zorder=6, alpha=0.9, edgecolors="#0f1419", linewidths=0.8)
    # 端椎与顶椎
    ax.scatter(cx[upper_idx], cy[upper_idx], s=200, c="#e63946", marker="o", zorder=8,
               edgecolors="white", linewidths=2.5)
    ax.scatter(cx[lower_idx], cy[lower_idx], s=200, c="#e63946", marker="o", zorder=8,
               edgecolors="white", linewidths=2.5)
    ax.scatter(cx[apex_idx], cy[apex_idx], s=150, c="#f4a261", marker="s", zorder=8,
               edgecolors="white", linewidths=2)
    # Cobb 弧
    theta = np.linspace(-0.5, 0.5, 50)
    r_arc = 0.4
    ax.plot(cx[apex_idx] + r_arc * np.cos(theta), cy[apex_idx] + r_arc * np.sin(theta),
            color="#00d4aa", linewidth=2, linestyle="--", alpha=0.9, zorder=7)
    ax.set_xlim(-0.65, 0.65)
    ax.set_ylim(-1.3, 1.3)
    ax.text(0, -1.42, "Cobb Angle ≈ 18.5°  |  脊柱侧弯筛查", fontsize=13, ha="center",
            color="#8b949e", fontweight="500")
    ax.text(0, 1.38, "Unified Spine Analysis", fontsize=11, ha="center", color="#00d4aa", alpha=0.9)
    plt.tight_layout()
    for fmt in ["png", "pdf"]:
        path = os.path.join(OUTPUT_DIR, f"spine_screening_single.{fmt}")
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"  saved {path}")
    plt.close(fig)


def main():
    print("Generating spine screening figures in:", OUTPUT_DIR)
    draw_pipeline_three_panels()
    draw_single_premium()
    print("Done.")


if __name__ == "__main__":
    main()
