#!/usr/bin/env python3
"""
用真实背部点云 + 模型推理结果导出可视化数据，供 spine_screening_visual.html 使用。

用法:
  # 使用模型推理（推荐）：得到点云 + 中心线 + Cobb 角等
  python figures/export_visual_data.py --input /path/to/back.ply --checkpoint /path/to/model.pth --output figures/output/visual_data.json

  # 仅导出点云（不跑模型）：只生成点云用于预览
  python figures/export_visual_data.py --input /path/to/back.ply --output figures/output/visual_data.json

  # 生成内嵌数据的独立 HTML，可直接双击打开
  python figures/export_visual_data.py --input /path/to/back.ply --checkpoint /path/to/model.pth --standalone figures/output/spine_visual_standalone.html
"""

import os
import sys
import json
import argparse
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def load_point_cloud(path: str) -> np.ndarray:
    """加载点云（与 inference 同逻辑）"""
    ext = path.rsplit(".", 1)[-1].lower()
    if ext == "ply":
        try:
            from plyfile import PlyData
            with open(path, "rb") as f:
                ply = PlyData.read(f)
            v = ply["vertex"]
            return np.vstack([v["x"], v["y"], v["z"]]).T.astype(np.float32)
        except Exception:
            try:
                import open3d as o3d
                pcd = o3d.io.read_point_cloud(path)
                return np.asarray(pcd.points, dtype=np.float32)
            except Exception:
                pass
        # 文本 PLY
        pts = []
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3 and parts[0] not in ("ply", "format", "element", "property", "end_header"):
                    try:
                        pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    except ValueError:
                        pass
        return np.array(pts, dtype=np.float32) if pts else np.zeros((0, 3))
    elif ext == "npy":
        return np.load(path).astype(np.float32)
    elif ext == "xyz":
        return np.loadtxt(path, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported format: {ext}")


def downsample(points: np.ndarray, max_points: int = 3000) -> np.ndarray:
    """下采样便于 JSON 体积可控"""
    n = len(points)
    if n <= max_points:
        return points
    idx = np.random.choice(n, max_points, replace=False)
    return points[idx]


def main():
    parser = argparse.ArgumentParser(description="导出可视化数据供 HTML 使用")
    parser.add_argument("--input", "-i", required=True, help="背部点云路径 (.ply / .npy / .xyz)")
    parser.add_argument("--checkpoint", "-c", default=None, help="模型权重路径（可选，不填则只导出点云）")
    parser.add_argument("--output", "-o", default=None, help="输出 JSON 路径，默认 figures/output/visual_data.json")
    parser.add_argument("--standalone", "-s", default=None, help="若指定，则生成内嵌数据的独立 HTML 路径")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)
    if args.output is None:
        args.output = os.path.join(out_dir, "visual_data.json")

    points = load_point_cloud(args.input)
    if len(points) == 0:
        print("Error: no points loaded from", args.input)
        sys.exit(1)
    print(f"Loaded {len(points)} points from {args.input}")

    # 无模型时：中心化+缩放后导出点云，便于前端显示
    centroid = np.mean(points, axis=0)
    pts_centered = points - centroid
    scale = np.max(np.sqrt(np.sum(pts_centered ** 2, axis=1)))
    if scale > 0:
        pts_centered = pts_centered / scale
    point_cloud = downsample(pts_centered, 3000).tolist()

    data = {
        "point_cloud": point_cloud,
        "centerline_points": None,
        "cobb_angle": None,
        "severity": None,
        "confidence": None,
        "upper_idx": None,
        "lower_idx": None,
        "apex_idx": None,
        "source_file": os.path.basename(args.input),
    }

    if args.checkpoint and os.path.exists(args.checkpoint):
        try:
            from inference import SpineAnalyzer
            analyzer = SpineAnalyzer(args.checkpoint, config=None, device=args.device)
            result = analyzer.analyze(points)
            # 模型输出的去噪点云与中心线已在同一归一化空间，直接导出
            if "denoised_points" in result and result["denoised_points"] is not None:
                denoised = result["denoised_points"].squeeze()
                if hasattr(denoised, "numpy"):
                    denoised = denoised.numpy()
                data["point_cloud"] = downsample(denoised, 3000).tolist()
            if "centerline_points" in result and result["centerline_points"]:
                cl = np.array(result["centerline_points"]).reshape(-1, 3)
                data["centerline_points"] = cl.tolist()
            data["cobb_angle"] = result.get("cobb_angle")
            data["severity"] = result.get("severity")
            data["confidence"] = result.get("confidence")
            if "upper_vertebrae_indices" in result and result["upper_vertebrae_indices"]:
                data["upper_idx"] = result["upper_vertebrae_indices"]
            if "lower_vertebrae_indices" in result and result["lower_vertebrae_indices"]:
                data["lower_idx"] = result["lower_vertebrae_indices"]
            if "apex_indices" in result and result["apex_indices"]:
                data["apex_idx"] = result["apex_indices"]
            cobb = data["cobb_angle"]
            sev = data["severity"]
            conf = data["confidence"]
            print(f"Cobb: {cobb:.2f}°  {sev}  confidence: {conf}")
        except Exception as e:
            print("Model inference failed:", e)
            print("Exporting point cloud only.")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Saved to {args.output}")

    if args.standalone:
        # 生成内嵌 JSON 的独立 HTML，便于直接打开
        html_path = os.path.join(os.path.dirname(__file__), "spine_screening_visual.html")
        if not os.path.exists(html_path):
            html_path = os.path.join(PROJECT_ROOT, "figures", "spine_screening_visual.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        # 内嵌 JSON 时避免出现 </script> 破坏 HTML
        inline_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
        insert = f'<script id="visualData" type="application/json">{inline_json}</script>\n  '
        if "<script id=\"visualData\"" not in html:
            html = html.replace("</body>", insert + "</body>")
        os.makedirs(os.path.dirname(args.standalone) or ".", exist_ok=True)
        with open(args.standalone, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"Standalone HTML saved to {args.standalone}")


if __name__ == "__main__":
    main()
