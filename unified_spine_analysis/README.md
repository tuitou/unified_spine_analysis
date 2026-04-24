# 统一脊柱侧弯分析模型 (Unified Spine Analysis)

本项目整合了 **PD-Flow** 和 **PointDif** 两个点云处理框架，构建了一个完整的脊柱侧弯点云分析系统。

## 特性

### 核心技术整合

| 模块 | 来源 | 功能 |
|------|------|------|
| **DenoiseFlow 骨干** | PD-Flow | 基于 Normalizing Flow 的点云去噪 |
| **Transformer 编码器** | PointDif | 基于 Mask Encoder 的深度特征提取 |
| **脊柱感知算子** | PointDif | 考虑脊柱纵向结构的特殊处理 |
| **卡尔曼滤波平滑** | PointDif | 增强点云结构连续性 |
| **多任务输出头** | PointDif | 同时输出 Cobb角、端椎检测等 |
| **LCC 解耦方法** | PD-Flow | 潜在码一致性噪声分离 |

### 功能特点

- **端到端学习**：从噪声点云直接预测 Cobb 角
- **多任务学习**：同时完成去噪、Cobb角回归、端椎检测、中心线提取
- **不确定性估计**：提供预测置信度
- **灵活配置**：支持分阶段训练和端到端训练

### 近期关键更新（2026-04）

- **Stage 1 深耦合几何先验**：在 Flow 的 coupling 变换中引入几何条件（`y_relative` / `curvature` / `continuity`），并新增 `geometry_inner_loss`，实现“层内约束 + 层外约束”双路径。
- **Stage 3 任务级不确定性校准**：为 Cobb/端椎/关键点/中心线新增校准不确定性输出（`uncertainty_*_cal`），用于跨任务置信度融合。
- **融合 Cobb 最终输出**：新增 `cobb_angle_fused` 与 `cobb_angle_final`，可通过开关选择是否将融合结果作为最终 Cobb。
- **损失函数增强**：`UnifiedSpineLoss` 新增 `geo_inner_weight`、`calibration_weight`、`fused_cobb_weight` 对应的训练项聚合。
- **消融扩展**：`ablation_run.py` 新增 `M6 +Stage1InnerGeo`、`M7 +Stage3CalibFusion`、`M8 +FullDeep`，用于验证深耦合与校准融合增益。

## 项目结构

```
unified_spine_analysis/
├── models/
│   ├── __init__.py
│   └── unified_model.py      # 统一模型架构
├── datasets/
│   ├── __init__.py
│   └── unified_spine_dataset.py  # 数据集接口
├── losses/
│   ├── __init__.py
│   └── unified_loss.py       # 损失函数
├── train.py                  # 训练脚本
├── inference.py              # 推理脚本
├── requirements.txt          # 依赖列表
└── README.md                 # 说明文档
```

## 安装

```bash
# 克隆项目
cd /group/public_datasets/liubohan/projects/unified_spine_analysis

# 安装依赖
pip install -r requirements.txt

# 安装 pytorch3d（根据 CUDA 版本选择）
pip install pytorch3d
```

## 使用方法

### 1. 数据准备

支持的数据格式：
- PLY 点云文件
- NPY 数组文件
- XYZ 文本文件
- H5 批量数据文件

数据列表 JSON 格式：
```json
[
    {
        "point_cloud": "path/to/file.ply",
        "cobb_angle": 15.5,
        "subject_id": "patient_001"
    }
]
```

### 2. 训练

```bash
# 端到端训练
python train.py \
    --data_root /path/to/data \
    --train_list train.json \
    --val_list val.json \
    --output_dir ./outputs \
    --epochs 100 \
    --batch_size 16 \
    --lr 1e-3 \
    --use_denoising \
    --use_spine_aware \
    --use_kalman

# 预训练去噪模块
python train.py \
    --data_root /path/to/data \
    --h5_path data.h5 \
    --output_dir ./outputs \
    --pretrain \
    --epochs 50

# 使用预训练权重微调
python train.py \
    --data_root /path/to/data \
    --train_list train.json \
    --val_list val.json \
    --pretrain_ckpt ./pretrain_best.pth \
    --epochs 100
```

### 3. 推理

```bash
# 单文件推理
python inference.py \
    --input /path/to/spine.ply \
    --checkpoint ./outputs/checkpoint_best.pth \
    --output ./results \
    --visualize

# 批量推理
python inference.py \
    --input /path/to/data_dir \
    --checkpoint ./outputs/checkpoint_best.pth \
    --output ./results \
    --save_denoised \
    --visualize
```

### 4. Python API

```python
from models import create_unified_model
from inference import SpineAnalyzer

# 创建分析器
analyzer = SpineAnalyzer(
    checkpoint_path='checkpoint.pth',
    config={
        'num_points': 1024,
        'use_denoising': True,
        'use_spine_aware': True
    }
)

# 分析点云
result = analyzer.analyze_file('spine.ply')
print(f"Cobb角: {result['cobb_angle']:.2f}°")
print(f"侧弯程度: {result['severity']}")
print(f"置信度: {result['confidence']:.2%}")

# 去噪
denoised_points = analyzer.denoise(noisy_points)
```

## 模型配置

### 完整配置参数

```python
config = {
    # 点云参数
    'num_points': 1024,      # 输入点数
    'num_group': 64,         # 分组数
    'group_size': 32,        # 每组点数
    
    # Transformer 参数
    'embed_dim': 384,        # 嵌入维度
    'depth': 4,              # Transformer 层数
    'num_heads': 6,          # 注意力头数
    'mask_ratio': 0.6,       # 掩码比例
    
    # Flow 参数
    'nflow_module': 8,       # Flow 模块数
    'aug_channel': 32,       # 增广通道数
    
    # 特性开关
    'use_denoising': True,   # 使用去噪
    'use_spine_aware': True, # 使用脊柱感知
    'use_kalman': True       # 使用卡尔曼滤波
}
```

## 输出说明

### 分析结果

```json
{
    "cobb_angle": 18.5,
    "uncertainty": 0.15,
    "confidence": 0.87,
    "severity": "轻度侧弯",
    "end_vertebrae_labels": [1, 1, 0, 0, ..., 2, 2],
    "upper_vertebrae_indices": [0, 1, 2],
    "lower_vertebrae_indices": [61, 62, 63],
    "apex_indices": [31, 32],
    "centerline_points": [[x1,y1,z1], [x2,y2,z2], ...]
}
```

### 侧弯程度分级

| Cobb 角 | 分级 |
|---------|------|
| < 10° | 正常 |
| 10° - 25° | 轻度侧弯 |
| 25° - 40° | 中度侧弯 |
| > 40° | 重度侧弯 |

## 损失函数

统一损失函数整合了多个任务：

```
L_total = λ_denoise * L_denoise + λ_cobb * L_cobb + λ_detect * L_detect 
        + λ_keypoint * L_keypoint + λ_centerline * L_centerline
```

| 损失项 | 描述 | 默认权重 |
|--------|------|---------|
| L_denoise | Chamfer + NLL + 一致性 | 1.0 |
| L_cobb | Huber/不确定性损失 | 1.0 |
| L_detect | Focal Loss | 1.0 |
| L_keypoint | L1 Loss | 0.5 |
| L_centerline | MSE Loss | 0.3 |

## 技术细节

### PD-Flow 去噪原理

1. **增广层**：将 3D 点云扩展到高维特征空间
2. **Flow 组件**：8 个串联的可逆 Flow 模块
3. **LCC 解耦**：在潜在空间中分离信号和噪声
4. **逆变换**：重建干净点云

### PointDif 编码原理

1. **FPS 采样**：最远点采样获取中心点
2. **KNN 分组**：构建局部邻域
3. **Patch 嵌入**：编码每个局部 patch
4. **Transformer**：全局特征聚合

### 脊柱感知机制

1. **纵向位置编码**：考虑 Y 轴（脊柱纵向）位置
2. **曲率感知**：高曲率区域更多关注
3. **自适应噪声权重**：根据局部几何调整

## 引用

如果本项目对您有帮助，请引用：

```bibtex
@misc{unified_spine_analysis,
    title={Unified Spine Analysis: Integrating PD-Flow and PointDif for Scoliosis Screening},
    year={2024}
}
```

## 相关项目

- [PD-Flow](https://github.com/unknownue/pdflow) - Point Cloud Denoising with Normalizing Flows
- [PointDif](https://github.com/xxx/pointdif) - Point Cloud Diffusion Model

## 许可证

MIT License
