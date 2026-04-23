#!/usr/bin/env python3
"""
批量生成脊柱点云伪标注。

默认行为：
- 读取 datalists/train_real_labels.json, val_real_labels.json, test_real_labels.json
- 对每个 point_cloud 生成几何伪标注
- 输出为单个 pseudo_labels.json
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d


DEFAULT_DATA_ROOT = "/group/public_datasets/liubohan/code/Point-MAE-main/data/spine data"
DEFAULT_DATALIST_DIR = "./datalists"
DEFAULT_OUTPUT = "./datalists/pseudo_labels.json"


def load_point_cloud_xyz(path: str) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(path)
    points = np.asarray(pcd.points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"invalid point shape: {points.shape}")
    if len(points) == 0:
        raise ValueError("empty point cloud")
    return points


def fit_line_slope(y: np.ndarray, x: np.ndarray) -> float:
    if len(y) < 2 or np.var(y) < 1e-8:
        return 0.0
    cov = np.cov(y, x)[0, 1]
    var_y = np.var(y) + 1e-8
    return float(cov / var_y)


def compute_cobb_from_centerline(centerline: np.ndarray, top_ratio: float = 1.0 / 3.0) -> float:
    pts = np.asarray(centerline, dtype=np.float32)
    y = pts[:, 1]
    x = pts[:, 0]
    order = np.argsort(y)
    y = y[order]
    x = x[order]
    g = len(pts)
    n_top = max(3, int(g * top_ratio))
    n_bottom = max(3, int(g * top_ratio))
    n_top = min(n_top, g - n_bottom)
    n_bottom = min(n_bottom, g - n_top)

    slope_top = fit_line_slope(y[-n_top:], x[-n_top:])
    slope_bottom = fit_line_slope(y[:n_bottom], x[:n_bottom])
    angle_top = np.arctan(slope_top)
    angle_bottom = np.arctan(slope_bottom)
    cobb = float(np.degrees(np.abs(angle_top - angle_bottom)))
    return float(np.clip(cobb, 0.0, 90.0))


def build_centerline(points: np.ndarray, n_centerline: int = 64) -> np.ndarray:
    order = np.argsort(points[:, 1])  # 按 Y 轴排序（脊柱纵向）
    sorted_pts = points[order]
    bins = np.array_split(np.arange(len(sorted_pts)), n_centerline)
    centerline = []
    for b in bins:
        if len(b) == 0:
            centerline.append(centerline[-1] if centerline else sorted_pts[0])
        else:
            centerline.append(sorted_pts[b].mean(axis=0))
    return np.asarray(centerline, dtype=np.float32)


def estimate_three_keypoints(centerline: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    upper = centerline[-1]
    lower = centerline[0]

    y = centerline[:, 1]
    x = centerline[:, 0]
    if abs(upper[1] - lower[1]) < 1e-6:
        apex_idx = len(centerline) // 2
    else:
        x_line = lower[0] + (upper[0] - lower[0]) * ((y - lower[1]) / (upper[1] - lower[1]))
        apex_idx = int(np.argmax(np.abs(x - x_line)))
    apex = centerline[apex_idx]
    return upper, apex, lower, apex_idx


def build_end_vertebrae_labels(n_centerline: int, apex_idx: int, end_span: int = 3) -> List[int]:
    labels = np.zeros(n_centerline, dtype=np.int64)
    labels[:end_span] = 2   # lower
    labels[-end_span:] = 1  # upper
    labels[apex_idx] = 3    # apex
    return labels.tolist()


def point_count_confidence(n_points: int) -> float:
    # 简单置信度：点数越多置信度越高（封顶）
    return float(np.clip(n_points / 2000.0, 0.1, 1.0))


def load_items_from_labeled_lists(datalist_dir: str) -> List[Dict]:
    names = ["train_real_labels.json", "val_real_labels.json", "test_real_labels.json"]
    merged = []
    for n in names:
        path = os.path.join(datalist_dir, n)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            merged.extend(json.load(f))

    # 去重（同一 point_cloud 仅保留一条）
    seen = set()
    unique = []
    for item in merged:
        rel = item.get("point_cloud", "")
        if rel and rel not in seen:
            seen.add(rel)
            unique.append(item)
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pseudo labels for spine point clouds")
    parser.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT, help="Root dir of spine data")
    parser.add_argument("--datalist_dir", type=str, default=DEFAULT_DATALIST_DIR, help="Dir containing *_real_labels.json")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output pseudo label json")
    parser.add_argument("--n_centerline", type=int, default=64, help="Number of centerline points")
    args = parser.parse_args()

    items = load_items_from_labeled_lists(args.datalist_dir)
    if not items:
        raise RuntimeError("No labeled items found in datalist_dir")

    pseudo = []
    total = len(items)
    ok = 0
    failed = 0

    for i, item in enumerate(items, start=1):
        rel = item["point_cloud"]
        src = os.path.join(args.data_root, rel)
        if not os.path.isfile(src):
            failed += 1
            continue
        try:
            points = load_point_cloud_xyz(src)
            centerline = build_centerline(points, n_centerline=args.n_centerline)
            upper, apex, lower, apex_idx = estimate_three_keypoints(centerline)
            cobb_geom = compute_cobb_from_centerline(centerline)
            labels = build_end_vertebrae_labels(args.n_centerline, apex_idx)
            keypoint_offsets = np.zeros((args.n_centerline, 3), dtype=np.float32).tolist()

            pseudo.append(
                {
                    "point_cloud": rel,
                    "subject_id": item.get("subject_id", os.path.basename(rel)),
                    "cobb_angle": float(item.get("cobb_angle", 0.0)),
                    "pseudo": {
                        "cobb_angle_geom": float(cobb_geom),
                        "upper_point": np.asarray(upper, dtype=np.float32).tolist(),
                        "apex_point": np.asarray(apex, dtype=np.float32).tolist(),
                        "lower_point": np.asarray(lower, dtype=np.float32).tolist(),
                        "centerline_points": centerline.tolist(),
                        "end_vertebrae_labels": labels,
                        "keypoint_offsets": keypoint_offsets,
                        "confidence": point_count_confidence(len(points)),
                        "n_points": int(len(points)),
                    },
                }
            )
            ok += 1
        except Exception:
            failed += 1

        if i % 100 == 0 or i == total:
            print(f"[{i}/{total}] done, success={ok}, failed={failed}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(pseudo, f, ensure_ascii=False, indent=2)

    print(f"Saved pseudo labels: {args.output}")
    print(f"Total={total}, Success={ok}, Failed={failed}")


if __name__ == "__main__":
    main()
