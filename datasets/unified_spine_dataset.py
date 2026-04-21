"""
统一脊柱点云数据集
支持多种数据格式和数据增强
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple, Union
import h5py


class UnifiedSpineDataset(Dataset):
    """
    统一脊柱点云数据集
    
    支持的数据格式：
    1. PLY 点云文件 + JSON 标签
    2. H5 格式（PD-Flow 风格）
    3. NPY 格式
    
    标签包含：
    - cobb_angle: Cobb 角度数
    - end_vertebrae_labels: 端椎标签 (0: 普通点, 1: 上端椎, 2: 下端椎, 3: 顶椎)
    - keypoint_offsets: 关键点偏移
    - centerline_points: 中心线点坐标
    """
    
    def __init__(self,
                 data_root: str,
                 data_list_path: str = None,
                 h5_path: str = None,
                 npoints: int = 1024,
                 num_group: int = 64,
                 split: str = 'train',
                 noise_std: float = 0.0,
                 augment: bool = True,
                 normalize: bool = True):
        """
        Args:
            data_root: 数据根目录
            data_list_path: JSON 格式的数据列表路径
            h5_path: H5 格式数据路径
            npoints: 采样点数
            num_group: 分组数（用于生成端椎标签）
            split: 数据集划分 ('train', 'val', 'test')
            noise_std: 添加的噪声标准差（数据增强用）
            augment: 是否进行数据增强
            normalize: 是否进行归一化
        """
        self.data_root = data_root
        self.npoints = npoints
        self.num_group = num_group
        self.split = split
        self.noise_std = noise_std
        self.augment = augment and (split == 'train')
        self.normalize = normalize
        
        self.data_list = []
        
        # 加载数据列表
        if data_list_path is not None and os.path.exists(data_list_path):
            self._load_from_json(data_list_path)
        elif h5_path is not None and os.path.exists(h5_path):
            self._load_from_h5(h5_path)
        else:
            self._scan_directory(data_root)
    
    def _load_from_json(self, json_path: str):
        """从 JSON 文件加载数据列表"""
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            self.data_list = data
        elif isinstance(data, dict) and self.split in data:
            self.data_list = data[self.split]
        else:
            self.data_list = data
    
    def _load_from_h5(self, h5_path: str):
        """从 H5 文件加载数据"""
        self.h5_path = h5_path
        self.use_h5 = True
        
        with h5py.File(h5_path, 'r') as f:
            if self.split in f:
                self.h5_length = len(f[self.split])
            else:
                self.h5_length = len(f['train'])
    
    def _scan_directory(self, data_root: str):
        """扫描目录获取数据文件"""
        for root, dirs, files in os.walk(data_root):
            for file in files:
                if file.endswith(('.ply', '.npy', '.xyz', '.pcd')):
                    file_path = os.path.join(root, file)
                    # 尝试找到对应的标签文件
                    label_path = file_path.rsplit('.', 1)[0] + '.json'
                    
                    item = {
                        'point_cloud': file_path,
                        'cobb_angle': 0.0  # 默认值
                    }
                    
                    if os.path.exists(label_path):
                        with open(label_path, 'r') as f:
                            labels = json.load(f)
                        item.update(labels)
                    
                    self.data_list.append(item)
    
    def __len__(self) -> int:
        if hasattr(self, 'use_h5') and self.use_h5:
            return self.h5_length
        return len(self.data_list)
    
    def _load_point_cloud(self, path: str) -> np.ndarray:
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
            raise ValueError(f"Unsupported file format: {ext}")
    
    def _load_ply(self, path: str) -> np.ndarray:
        """加载 PLY 文件"""
        try:
            from plyfile import PlyData
            plydata = PlyData.read(path)
            vertex = plydata['vertex']
            points = np.vstack([vertex['x'], vertex['y'], vertex['z']]).T
            return points.astype(np.float32)
        except ImportError:
            # 简单的 PLY 解析
            points = []
            with open(path, 'r') as f:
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
                            points.append([float(parts[0]), float(parts[1]), float(parts[2])])
            return np.array(points, dtype=np.float32)
    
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
    
    def _normalize(self, points: np.ndarray) -> np.ndarray:
        """点云归一化"""
        centroid = np.mean(points, axis=0)
        points = points - centroid
        max_dist = np.max(np.sqrt(np.sum(points ** 2, axis=1)))
        if max_dist > 0:
            points = points / max_dist
        return points
    
    def _sample_points(self, points: np.ndarray, npoints: int) -> np.ndarray:
        """采样点云到固定数量"""
        n = len(points)
        if n >= npoints:
            # 随机采样
            idx = np.random.choice(n, npoints, replace=False)
        else:
            # 重复采样
            idx = np.random.choice(n, npoints, replace=True)
        return points[idx]
    
    def _augment(self, points: np.ndarray) -> np.ndarray:
        """数据增强"""
        # 随机旋转（绕 Y 轴，保持脊柱纵向不变）
        if np.random.random() > 0.5:
            angle = np.random.uniform(-np.pi / 6, np.pi / 6)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rotation = np.array([
                [cos_a, 0, sin_a],
                [0, 1, 0],
                [-sin_a, 0, cos_a]
            ])
            points = points @ rotation.T
        
        # 随机缩放
        if np.random.random() > 0.5:
            scale = np.random.uniform(0.8, 1.2)
            points = points * scale
        
        # 随机平移
        if np.random.random() > 0.5:
            shift = np.random.uniform(-0.1, 0.1, size=(1, 3))
            points = points + shift
        
        # 随机抖动
        if np.random.random() > 0.5:
            jitter = np.random.normal(0, 0.01, size=points.shape)
            points = points + jitter
        
        return points
    
    def _add_noise(self, points: np.ndarray, std: float) -> np.ndarray:
        """添加噪声"""
        if std > 0:
            noise = np.random.normal(0, std, size=points.shape)
            return points + noise
        return points
    
    def _generate_group_labels(self, points: np.ndarray, 
                               cobb_angle: float) -> Dict[str, np.ndarray]:
        """
        生成分组级别的标签
        
        基于 Y 坐标（脊柱纵向）生成端椎标签
        """
        n = len(points)
        
        # 按 Y 坐标排序
        y_coords = points[:, 1]
        sorted_idx = np.argsort(y_coords)
        
        # 初始化标签
        end_vertebrae_labels = np.zeros(self.num_group, dtype=np.int64)
        keypoint_offsets = np.zeros((self.num_group, 3), dtype=np.float32)
        centerline_points = np.zeros((self.num_group, 3), dtype=np.float32)
        
        # 简化的标签生成：
        # - 最上部 10% 为上端椎区域
        # - 最下部 10% 为下端椎区域
        # - 中间的极值点为顶椎区域
        
        upper_threshold = int(self.num_group * 0.1)
        lower_threshold = int(self.num_group * 0.9)
        
        # 上端椎
        end_vertebrae_labels[:upper_threshold] = 1
        
        # 下端椎
        end_vertebrae_labels[lower_threshold:] = 2
        
        # 顶椎（中间位置，根据 Cobb 角大小调整）
        if cobb_angle > 10:
            apex_pos = self.num_group // 2
            end_vertebrae_labels[apex_pos - 1:apex_pos + 2] = 3
        
        # 计算中心线（简化：使用分组中心）
        points_per_group = n // self.num_group
        for i in range(self.num_group):
            start_idx = i * points_per_group
            end_idx = min((i + 1) * points_per_group, n)
            group_points = points[sorted_idx[start_idx:end_idx]]
            if len(group_points) > 0:
                centerline_points[i] = np.mean(group_points, axis=0)
        
        return {
            'end_vertebrae_labels': end_vertebrae_labels,
            'keypoint_offsets': keypoint_offsets,
            'centerline_points': centerline_points
        }
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if hasattr(self, 'use_h5') and self.use_h5:
            return self._getitem_h5(idx)
        return self._getitem_files(idx)
    
    def _getitem_h5(self, idx: int) -> Dict[str, torch.Tensor]:
        """从 H5 文件获取数据"""
        with h5py.File(self.h5_path, 'r') as f:
            key = self.split if self.split in f else 'train'
            points = f[key][idx]
            
            # 获取干净点云（如果存在）
            clean_key = f'{key}_clean'
            if clean_key in f:
                clean_points = f[clean_key][idx]
            else:
                clean_points = points.copy()
        
        # 采样和预处理
        if len(points) > self.npoints:
            idx_sample = np.random.choice(len(points), self.npoints, replace=False)
            points = points[idx_sample]
            clean_points = clean_points[idx_sample]
        
        if self.normalize:
            points = self._normalize(points)
            clean_points = self._normalize(clean_points)
        
        if self.augment:
            points = self._augment(points)
            clean_points = self._augment(clean_points)
        
        if self.noise_std > 0:
            points = self._add_noise(points, self.noise_std)
        
        # 生成标签
        targets = self._generate_group_labels(points, cobb_angle=0.0)
        targets['cobb_angle'] = np.array([0.0], dtype=np.float32)
        
        return {
            'points': torch.from_numpy(points.astype(np.float32)),
            'clean_points': torch.from_numpy(clean_points.astype(np.float32)),
            'targets': {k: torch.from_numpy(v) for k, v in targets.items()},
            'subject_id': f'h5_{idx}'
        }
    
    def _getitem_files(self, idx: int) -> Dict[str, torch.Tensor]:
        """从文件获取数据"""
        item = self.data_list[idx]
        
        # 加载点云
        if isinstance(item.get('point_cloud'), str):
            pc_path = item['point_cloud']
            if not os.path.isabs(pc_path):
                pc_path = os.path.join(self.data_root, pc_path)
            points = self._load_point_cloud(pc_path)
        else:
            points = np.array(item['point_cloud'], dtype=np.float32)
        
        # 采样
        points = self._sample_points(points, self.npoints)
        
        # 归一化
        if self.normalize:
            points = self._normalize(points)
        
        # 保存干净点云
        clean_points = points.copy()
        
        # 数据增强
        if self.augment:
            points = self._augment(points)
        
        # 添加噪声
        if self.noise_std > 0:
            points = self._add_noise(points, self.noise_std)
        
        # 获取标签
        cobb_angle = float(item.get('cobb_angle', 0.0))
        
        # 生成分组标签
        targets = self._generate_group_labels(points, cobb_angle)
        targets['cobb_angle'] = np.array([cobb_angle], dtype=np.float32)
        
        return {
            'points': torch.from_numpy(points.astype(np.float32)),
            'clean_points': torch.from_numpy(clean_points.astype(np.float32)),
            'targets': {k: torch.from_numpy(v) for k, v in targets.items()},
            'subject_id': item.get('subject_id', f'sample_{idx}'),
            'cobb_angle': cobb_angle
        }


class SpineDataModule:
    """数据模块：管理训练/验证/测试数据加载器"""
    
    def __init__(self,
                 data_root: str,
                 train_list: str = None,
                 val_list: str = None,
                 test_list: str = None,
                 h5_path: str = None,
                 batch_size: int = 16,
                 num_workers: int = 4,
                 npoints: int = 1024,
                 noise_std: float = 0.02):
        
        self.data_root = data_root
        self.train_list = train_list
        self.val_list = val_list
        self.test_list = test_list
        self.h5_path = h5_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.npoints = npoints
        self.noise_std = noise_std
    
    def train_dataloader(self) -> DataLoader:
        dataset = UnifiedSpineDataset(
            data_root=self.data_root,
            data_list_path=self.train_list,
            h5_path=self.h5_path,
            npoints=self.npoints,
            split='train',
            noise_std=self.noise_std,
            augment=True
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True
        )
    
    def val_dataloader(self) -> DataLoader:
        dataset = UnifiedSpineDataset(
            data_root=self.data_root,
            data_list_path=self.val_list,
            h5_path=self.h5_path,
            npoints=self.npoints,
            split='val',
            noise_std=0.0,
            augment=False
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self) -> DataLoader:
        dataset = UnifiedSpineDataset(
            data_root=self.data_root,
            data_list_path=self.test_list,
            h5_path=self.h5_path,
            npoints=self.npoints,
            split='test',
            noise_std=0.0,
            augment=False
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )


if __name__ == '__main__':
    # 测试代码
    print("测试 UnifiedSpineDataset...")
    
    # 创建模拟数据
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # 创建模拟点云文件
        points = np.random.randn(2048, 3).astype(np.float32)
        np.save(os.path.join(tmpdir, 'test.npy'), points)
        
        # 创建数据列表
        data_list = [
            {
                'point_cloud': 'test.npy',
                'cobb_angle': 15.5,
                'subject_id': 'test_001'
            }
        ]
        
        with open(os.path.join(tmpdir, 'data_list.json'), 'w') as f:
            json.dump(data_list, f)
        
        # 测试数据集
        dataset = UnifiedSpineDataset(
            data_root=tmpdir,
            data_list_path=os.path.join(tmpdir, 'data_list.json'),
            npoints=1024,
            augment=False
        )
        
        print(f"数据集大小: {len(dataset)}")
        
        sample = dataset[0]
        print(f"点云形状: {sample['points'].shape}")
        print(f"干净点云形状: {sample['clean_points'].shape}")
        print(f"Cobb角: {sample['cobb_angle']}")
        print(f"端椎标签形状: {sample['targets']['end_vertebrae_labels'].shape}")
        print(f"中心线形状: {sample['targets']['centerline_points'].shape}")
        
        print("\n测试完成！")
