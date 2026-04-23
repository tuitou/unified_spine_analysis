"""
统一脊柱侧弯分析模型推理脚本

支持：
1. 单文件推理
2. 批量推理
3. 可视化输出
4. 导出结果
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.unified_model import UnifiedSpineAnalysisModel, create_unified_model
from utils.geometry_utils import (
    compute_cobb_from_centerline_np,
    fuse_cobb_with_geometry,
)


class SpineAnalyzer:
    """
    脊柱侧弯分析器
    提供完整的点云分析流程
    """
    
    def __init__(self, 
                 checkpoint_path: str,
                 config: dict = None,
                 device: str = 'cuda'):
        """
        初始化分析器
        
        Args:
            checkpoint_path: 模型检查点路径
            config: 模型配置
            device: 计算设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 优先从 checkpoint 读取 config，保证与训练一致
        checkpoint = None
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            if config is None and 'config' in checkpoint:
                config = checkpoint['config']
                print("Using config from checkpoint")
        if config is None:
            config = {
                'num_points': 1024,
                'num_group': 32,
                'group_size': 32,
                'embed_dim': 256,
                'depth': 3,
                'num_heads': 4,
                'use_denoising': True,
                'use_spine_aware': True,
                'use_kalman': True,
                'nflow_module': 4,
                'aug_channel': 16
            }
        
        self.config = config
        self.model = create_unified_model(config)
        
        if checkpoint is not None:
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                self.model.load_state_dict(checkpoint, strict=False)
            print(f"Loaded checkpoint from {checkpoint_path}")
        
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def load_point_cloud(self, path: str) -> np.ndarray:
        """加载点云文件"""
        ext = path.rsplit('.', 1)[-1].lower()
        
        if ext == 'ply':
            return self._load_ply(path)
        elif ext == 'npy':
            return np.load(path)
        elif ext == 'xyz':
            return np.loadtxt(path)
        elif ext == 'pcd':
            return self._load_pcd(path)
        else:
            raise ValueError(f"Unsupported format: {ext}")
    
    def _load_ply(self, path: str) -> np.ndarray:
        """加载 PLY 文件（支持二进制与文本，优先 plyfile 再 open3d）"""
        # 1) plyfile（二进制用 rb）
        try:
            from plyfile import PlyData
            with open(path, 'rb') as f:
                plydata = PlyData.read(f)
            vertex = plydata['vertex']
            return np.vstack([vertex['x'], vertex['y'], vertex['z']]).T.astype(np.float32)
        except Exception:
            pass
        # 2) open3d（常见于点云，支持二进制 PLY）
        try:
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(path)
            pts = np.asarray(pcd.points, dtype=np.float32)
            if len(pts) > 0:
                return pts
        except Exception:
            pass
        # 3) 文本 PLY 回退
        points = []
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                in_vertex = False
                vertex_count = 0
                for line in f:
                    if line.startswith('element vertex'):
                        vertex_count = int(line.split()[-1])
                    elif line.strip() == 'end_header':
                        in_vertex = True
                    elif in_vertex and len(points) < vertex_count:
                        parts = line.strip().split()
                        if len(parts) >= 3:
                            try:
                                points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                            except ValueError:
                                pass
        except Exception:
            pass
        return np.array(points, dtype=np.float32) if points else np.zeros((0, 3), dtype=np.float32)
    
    def _load_pcd(self, path: str) -> np.ndarray:
        """加载 PCD 文件"""
        points = []
        with open(path, 'r') as f:
            in_data = False
            for line in f:
                if line.startswith('DATA'):
                    in_data = True
                    continue
                if in_data:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        points.append([float(parts[0]), float(parts[1]), float(parts[2])])
        return np.array(points, dtype=np.float32)
    
    def preprocess(self, points: np.ndarray) -> torch.Tensor:
        """预处理点云"""
        # 采样到固定数量
        n = len(points)
        if n > self.config['num_points']:
            idx = np.random.choice(n, self.config['num_points'], replace=False)
        else:
            idx = np.random.choice(n, self.config['num_points'], replace=True)
        points = points[idx]
        
        # 中心化和归一化
        centroid = np.mean(points, axis=0)
        points = points - centroid
        max_dist = np.max(np.sqrt(np.sum(points ** 2, axis=1)))
        if max_dist > 0:
            points = points / max_dist
        
        # 转换为 tensor
        points_tensor = torch.from_numpy(points.astype(np.float32)).unsqueeze(0)
        return points_tensor
    
    @torch.no_grad()
    def analyze(self, points: np.ndarray) -> Dict:
        """
        分析点云
        
        Args:
            points: 点云 numpy 数组 (N, 3)
        
        Returns:
            分析结果字典
        """
        # 预处理
        points_tensor = self.preprocess(points)
        points_tensor = points_tensor.to(self.device)
        
        # 推理
        outputs = self.model(points_tensor, training=False)
        
        # 解析结果
        result = {}
        
        # Cobb 角（基础回归头）
        cobb_reg = float(outputs['cobb_angle'].cpu().numpy().squeeze())
        result['cobb_angle_reg'] = cobb_reg
        if 'cobb_angle_fused' in outputs:
            result['cobb_angle_fused'] = float(outputs['cobb_angle_fused'].cpu().numpy().squeeze())
        
        # 几何约束：从 centerline / keypoint / vertebrae 估计 Cobb，与回归头融合以降低 MAE
        cobb_geom, geom_valid = 0.0, False
        if 'centerline_points' in outputs:
            centerline = outputs['centerline_points'].cpu().numpy().squeeze()
            if centerline is not None and getattr(centerline, 'size', 0) >= 6:
                cobb_geom, geom_valid = compute_cobb_from_centerline_np(
                    np.asarray(centerline).reshape(-1, 3)
                )
        uncertainty = float(outputs.get('uncertainty', 0.0).cpu().numpy().squeeze()) if 'uncertainty' in outputs else 0.0
        
        if 'cobb_angle_final' in outputs:
            cobb_angle = float(outputs['cobb_angle_final'].cpu().numpy().squeeze())
        elif geom_valid:
            cobb_angle = fuse_cobb_with_geometry(cobb_reg, cobb_geom, uncertainty)
            result['cobb_angle_geom'] = cobb_geom
        else:
            cobb_angle = cobb_reg
        result['cobb_angle'] = float(cobb_angle)
        
        # 不确定性
        if 'uncertainty' in outputs:
            result['uncertainty'] = uncertainty
            result['confidence'] = float(1.0 / (1.0 + uncertainty))
        if 'uncertainty_cobb_cal' in outputs:
            result['uncertainty_cobb_cal'] = float(outputs['uncertainty_cobb_cal'].cpu().numpy().squeeze())
        if 'uncertainty_vertebrae_cal' in outputs:
            result['uncertainty_vertebrae_cal'] = float(outputs['uncertainty_vertebrae_cal'].cpu().numpy().squeeze())
        if 'uncertainty_keypoint_cal' in outputs:
            result['uncertainty_keypoint_cal'] = float(outputs['uncertainty_keypoint_cal'].cpu().numpy().squeeze())
        if 'uncertainty_centerline_cal' in outputs:
            result['uncertainty_centerline_cal'] = float(outputs['uncertainty_centerline_cal'].cpu().numpy().squeeze())
        
        # 端椎检测
        if 'end_vertebrae_logits' in outputs:
            logits = outputs['end_vertebrae_logits'].cpu()
            pred_labels = logits.argmax(dim=-1).numpy().squeeze()
            result['end_vertebrae_labels'] = pred_labels.tolist()
            
            # 找到端椎位置
            upper_idx = np.where(pred_labels == 1)[0]
            lower_idx = np.where(pred_labels == 2)[0]
            apex_idx = np.where(pred_labels == 3)[0]
            
            result['upper_vertebrae_indices'] = upper_idx.tolist()
            result['lower_vertebrae_indices'] = lower_idx.tolist()
            result['apex_indices'] = apex_idx.tolist()
        
        # 中心线
        if 'centerline_points' in outputs:
            centerline = outputs['centerline_points'].cpu().numpy().squeeze()
            result['centerline_points'] = np.asarray(centerline).reshape(-1, 3).tolist()
        
        # 去噪后的点云
        if 'denoised_points' in outputs:
            denoised = outputs['denoised_points'].cpu().numpy().squeeze()
            result['denoised_points'] = denoised
        
        # 脊柱感知信息
        if 'spine_info' in outputs:
            spine_info = outputs['spine_info']
            result['spine_info'] = {
                'curvature': spine_info['curvature'].cpu().numpy().squeeze().tolist(),
                'y_relative': spine_info['y_relative'].cpu().numpy().squeeze().tolist()
            }
        
        # 侧弯程度判定
        result['severity'] = self._classify_severity(cobb_angle)
        
        return result
    
    def _classify_severity(self, cobb_angle: float) -> str:
        """侧弯程度分类"""
        if cobb_angle < 10:
            return "正常"
        elif cobb_angle < 25:
            return "轻度侧弯"
        elif cobb_angle < 40:
            return "中度侧弯"
        else:
            return "重度侧弯"
    
    def analyze_file(self, file_path: str) -> Dict:
        """分析点云文件"""
        points = self.load_point_cloud(file_path)
        result = self.analyze(points)
        result['file_path'] = file_path
        return result
    
    def analyze_batch(self, file_paths: List[str]) -> List[Dict]:
        """批量分析"""
        results = []
        for path in file_paths:
            try:
                result = self.analyze_file(path)
                results.append(result)
            except Exception as e:
                results.append({
                    'file_path': path,
                    'error': str(e)
                })
        return results
    
    def denoise(self, points: np.ndarray) -> np.ndarray:
        """点云去噪"""
        points_tensor = self.preprocess(points)
        points_tensor = points_tensor.to(self.device)
        
        with torch.no_grad():
            denoised = self.model.denoise(points_tensor)
        
        return denoised.cpu().numpy().squeeze()
    
    def save_result(self, result: Dict, output_path: str):
        """保存结果"""
        # 处理 numpy 数组
        save_result = {}
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                save_result[key] = value.tolist()
            else:
                save_result[key] = value
        
        with open(output_path, 'w') as f:
            json.dump(save_result, f, indent=2, ensure_ascii=False)
    
    def save_denoised_points(self, points: np.ndarray, output_path: str):
        """保存去噪后的点云"""
        ext = output_path.rsplit('.', 1)[-1].lower()
        
        if ext == 'npy':
            np.save(output_path, points)
        elif ext == 'xyz':
            np.savetxt(output_path, points, fmt='%.6f')
        elif ext == 'ply':
            self._save_ply(points, output_path)
        else:
            np.save(output_path + '.npy', points)
    
    def _save_ply(self, points: np.ndarray, path: str):
        """保存 PLY 文件"""
        with open(path, 'w') as f:
            f.write('ply\n')
            f.write('format ascii 1.0\n')
            f.write(f'element vertex {len(points)}\n')
            f.write('property float x\n')
            f.write('property float y\n')
            f.write('property float z\n')
            f.write('end_header\n')
            for p in points:
                f.write(f'{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n')


def visualize_result(result: Dict, points: np.ndarray = None, save_path: str = None):
    """可视化分析结果"""
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError:
        print("matplotlib not available, skipping visualization")
        return
    
    fig = plt.figure(figsize=(15, 5))
    
    # 1. 点云可视化
    if points is not None or 'denoised_points' in result:
        ax1 = fig.add_subplot(131, projection='3d')
        
        display_points = result.get('denoised_points', points)
        if display_points is not None:
            ax1.scatter(display_points[:, 0], display_points[:, 1], display_points[:, 2],
                       c=display_points[:, 1], cmap='viridis', s=1)
            ax1.set_title('Point Cloud')
            ax1.set_xlabel('X')
            ax1.set_ylabel('Y')
            ax1.set_zlabel('Z')
    
    # 2. 中心线可视化
    if 'centerline_points' in result:
        ax2 = fig.add_subplot(132, projection='3d')
        centerline = np.array(result['centerline_points'])
        ax2.plot(centerline[:, 0], centerline[:, 1], centerline[:, 2], 
                'r-', linewidth=2, label='Centerline')
        ax2.scatter(centerline[:, 0], centerline[:, 1], centerline[:, 2], 
                   c='red', s=20)
        ax2.set_title('Spine Centerline')
        ax2.legend()
    
    # 3. 分析结果文本
    ax3 = fig.add_subplot(133)
    ax3.axis('off')
    
    text = f"Cobb Angle: {result['cobb_angle']:.2f}°\n"
    text += f"Severity: {result['severity']}\n"
    if 'uncertainty' in result:
        text += f"Uncertainty: {result['uncertainty']:.4f}\n"
        text += f"Confidence: {result.get('confidence', 0):.2%}\n"
    
    ax3.text(0.1, 0.5, text, fontsize=14, verticalalignment='center',
            fontfamily='monospace', transform=ax3.transAxes)
    ax3.set_title('Analysis Results')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='脊柱侧弯分析推理')
    
    parser.add_argument('--input', type=str, required=True, 
                       help='输入点云文件或目录')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型检查点路径')
    parser.add_argument('--output', type=str, default='./output',
                       help='输出目录')
    parser.add_argument('--device', type=str, default='cuda',
                       help='计算设备')
    
    # 模型配置
    parser.add_argument('--num_points', type=int, default=1024)
    parser.add_argument('--num_group', type=int, default=64)
    parser.add_argument('--embed_dim', type=int, default=384)
    parser.add_argument('--use_denoising', action='store_true', default=True)
    parser.add_argument('--use_spine_aware', action='store_true', default=True)
    parser.add_argument('--use_kalman', action='store_true', default=True)
    
    # 输出选项
    parser.add_argument('--save_denoised', action='store_true',
                       help='保存去噪后的点云')
    parser.add_argument('--visualize', action='store_true',
                       help='生成可视化图像')
    parser.add_argument('--format', type=str, default='json',
                       choices=['json', 'csv'], help='输出格式')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    
    # 模型配置
    config = {
        'num_points': args.num_points,
        'num_group': args.num_group,
        'group_size': 32,
        'embed_dim': args.embed_dim,
        'depth': 4,
        'num_heads': 6,
        'use_denoising': args.use_denoising,
        'use_spine_aware': args.use_spine_aware,
        'use_kalman': args.use_kalman
    }
    
    # 创建分析器
    analyzer = SpineAnalyzer(args.checkpoint, config, args.device)
    
    # 获取输入文件列表
    input_path = Path(args.input)
    if input_path.is_file():
        file_paths = [str(input_path)]
    else:
        extensions = ['*.ply', '*.npy', '*.xyz', '*.pcd']
        file_paths = []
        for ext in extensions:
            file_paths.extend([str(p) for p in input_path.glob(ext)])
    
    print(f"Found {len(file_paths)} files to analyze")
    
    # 分析
    all_results = []
    
    for file_path in file_paths:
        print(f"\nAnalyzing: {file_path}")
        
        try:
            # 加载点云
            points = analyzer.load_point_cloud(file_path)
            
            # 分析
            result = analyzer.analyze(points)
            result['file_path'] = file_path
            all_results.append(result)
            
            # 打印结果
            print(f"  Cobb Angle: {result['cobb_angle']:.2f}°")
            print(f"  Severity: {result['severity']}")
            if 'uncertainty' in result:
                print(f"  Confidence: {result.get('confidence', 0):.2%}")
            
            # 保存单个结果
            file_name = Path(file_path).stem
            result_path = os.path.join(args.output, f'{file_name}_result.json')
            analyzer.save_result(result, result_path)
            
            # 保存去噪后的点云
            if args.save_denoised and 'denoised_points' in result:
                denoised_path = os.path.join(args.output, f'{file_name}_denoised.ply')
                analyzer.save_denoised_points(result['denoised_points'], denoised_path)
            
            # 可视化
            if args.visualize:
                vis_path = os.path.join(args.output, f'{file_name}_visualization.png')
                visualize_result(result, points, vis_path)
        
        except Exception as e:
            print(f"  Error: {e}")
            all_results.append({
                'file_path': file_path,
                'error': str(e)
            })
    
    # 保存汇总结果
    if len(all_results) > 1:
        summary_path = os.path.join(args.output, 'summary.json')
        
        # 统计信息
        valid_results = [r for r in all_results if 'error' not in r]
        if valid_results:
            cobb_angles = [r['cobb_angle'] for r in valid_results]
            summary = {
                'total_files': len(all_results),
                'successful': len(valid_results),
                'failed': len(all_results) - len(valid_results),
                'statistics': {
                    'mean_cobb_angle': float(np.mean(cobb_angles)),
                    'std_cobb_angle': float(np.std(cobb_angles)),
                    'min_cobb_angle': float(np.min(cobb_angles)),
                    'max_cobb_angle': float(np.max(cobb_angles))
                },
                'severity_distribution': {
                    '正常': sum(1 for r in valid_results if r['severity'] == '正常'),
                    '轻度侧弯': sum(1 for r in valid_results if r['severity'] == '轻度侧弯'),
                    '中度侧弯': sum(1 for r in valid_results if r['severity'] == '中度侧弯'),
                    '重度侧弯': sum(1 for r in valid_results if r['severity'] == '重度侧弯')
                },
                'results': all_results
            }
            
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            
            print(f"\n{'='*50}")
            print("Summary:")
            print(f"  Total files: {summary['total_files']}")
            print(f"  Successful: {summary['successful']}")
            print(f"  Mean Cobb angle: {summary['statistics']['mean_cobb_angle']:.2f}°")
            print(f"  Results saved to: {summary_path}")
    
    print("\nAnalysis completed!")


if __name__ == '__main__':
    main()
