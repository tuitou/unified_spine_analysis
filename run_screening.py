#!/usr/bin/env python3
"""
脊柱侧弯筛查入口
对指定点云目录或文件运行筛查，输出 Cobb 角与程度分类。
"""

import os
import sys
import argparse
import csv
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference import SpineAnalyzer


def main():
    parser = argparse.ArgumentParser(description='脊柱侧弯筛查')
    parser.add_argument('--input', type=str, 
                        default='/group/public_datasets/liubohan/code/dev-unified_spine_analysis/unified_spine_analysis/data/point_clouds',
                        help='点云文件或目录')
    parser.add_argument('--checkpoint', type=str, 
                        default=os.path.join(os.path.dirname(__file__), 'quick_model.pth'),
                        help='模型权重路径')
    parser.add_argument('--output', type=str, default='./screening_output',
                        help='结果输出目录')
    parser.add_argument('--max_files', type=int, default=None, help='最多处理文件数（默认全部）')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--format', type=str, default='csv', choices=['csv', 'json'])
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    
    # 收集待筛查文件
    input_path = Path(args.input)
    if input_path.is_file():
        file_paths = [str(input_path)]
    else:
        file_paths = []
        for ext in ['*.ply', '*.npy', '*.xyz', '*.pcd']:
            file_paths.extend([str(p) for p in input_path.glob(ext)])
        file_paths = sorted(file_paths)
    
    if args.max_files:
        file_paths = file_paths[:args.max_files]
    
    if not file_paths:
        print(f"未找到点云文件: {args.input}")
        return
    
    print(f"待筛查文件数: {len(file_paths)}")
    print(f"模型: {args.checkpoint}")
    print(f"输出: {args.output}\n")
    
    # 加载分析器（config 从 checkpoint 自动读取）
    analyzer = SpineAnalyzer(args.checkpoint, config=None, device=args.device)
    
    results = []
    for i, file_path in enumerate(file_paths):
        name = Path(file_path).name
        try:
            result = analyzer.analyze_file(file_path)
            row = {
                'file': name,
                'path': file_path,
                'cobb_angle': result['cobb_angle'],
                'severity': result['severity'],
                'confidence': result.get('confidence', 0),
            }
            results.append(row)
            print(f"  [{i+1}/{len(file_paths)}] {name}  Cobb={result['cobb_angle']:.2f}°  {result['severity']}")
        except Exception as e:
            print(f"  [{i+1}/{len(file_paths)}] {name}  失败: {e}")
            results.append({'file': name, 'path': file_path, 'cobb_angle': None, 'severity': 'Error', 'error': str(e)})
    
    # 汇总保存
    summary_path = os.path.join(args.output, 'screening_summary.csv')
    with open(summary_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['file', 'path', 'cobb_angle', 'severity', 'confidence'])
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, '') for k in w.fieldnames})
    
    print(f"\n汇总已保存: {summary_path}")
    
    # 统计
    valid = [r for r in results if r.get('cobb_angle') is not None]
    if valid:
        angles = [r['cobb_angle'] for r in valid]
        from collections import Counter
        sev = Counter(r['severity'] for r in valid)
        print(f"有效样本: {len(valid)}")
        print(f"Cobb 角 范围: [{min(angles):.2f}°, {max(angles):.2f}°]  均值: {sum(angles)/len(angles):.2f}°")
        print("程度分布:", dict(sev))


if __name__ == '__main__':
    main()
