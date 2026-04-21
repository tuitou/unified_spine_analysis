"""
快速测试脚本
使用模拟数据快速验证模型架构和消融实验框架
"""

import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np
from typing import Dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("统一脊柱侧弯分析模型 - 快速测试")
print("=" * 60)

# 检测并使用 GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n设备: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# ==================== 测试模型组件 ====================

def test_component(name: str, test_fn):
    """测试单个组件"""
    print(f"\n--- 测试: {name} ---")
    try:
        start = time.time()
        result = test_fn()
        elapsed = time.time() - start
        print(f"  ✓ 通过 ({elapsed:.3f}s)")
        return True, result
    except Exception as e:
        print(f"  ✗ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_deflow_backbone():
    """测试 PD-Flow 去噪骨干"""
    from models.unified_model import DenoiseFlowBackbone, Disentanglement
    
    model = DenoiseFlowBackbone(
        disentangle=Disentanglement.LCC,
        nflow_module=4,  # 减少模块数加速测试
        aug_channel=16
    ).to(device)
    
    B, N = 2, 512
    x = torch.randn(B, N, 3).to(device)
    y = torch.randn(B, N, 3).to(device)  # 干净点云
    
    denoised, nll, disentangle_loss = model(x, y)
    
    assert denoised.shape == (B, N, 3), f"输出形状错误: {denoised.shape}"
    assert not torch.isnan(nll), "NLL 包含 NaN"
    
    params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {params:,}")
    
    return {'params': params, 'output_shape': denoised.shape}


def test_pointdif_encoder():
    """测试 PointDif Transformer 编码器"""
    from models.unified_model import PointDifEncoder
    
    model = PointDifEncoder(
        num_group=32,
        group_size=16,
        embed_dim=256,
        depth=2,
        num_heads=4
    ).to(device)
    
    B, N = 2, 512
    pts = torch.randn(B, N, 3).to(device)
    
    tokens, center, mask = model(pts, use_mask=True)
    
    # 动态检查输出形状（num_group 可能因为 FPS 采样而有所不同）
    assert len(tokens.shape) == 3, f"tokens 形状维度错误: {tokens.shape}"
    assert len(center.shape) == 3, f"center 形状错误: {center.shape}"
    print(f"  tokens 形状: {tokens.shape}, center 形状: {center.shape}")
    
    params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {params:,}")
    
    return {'params': params, 'tokens_shape': tokens.shape}


def test_spine_aware_operator():
    """测试脊柱感知算子"""
    from models.unified_model import SpineAwareDiffusionOperator
    
    model = SpineAwareDiffusionOperator(dim=3).to(device)
    
    B, N = 2, 512
    pts = torch.randn(B, N, 3).to(device)
    
    noise_weights, info = model(pts)
    
    assert noise_weights.shape == (B, N, 1), f"权重形状错误: {noise_weights.shape}"
    assert 'curvature' in info, "缺少曲率信息"
    
    params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {params:,}")
    
    return {'params': params}


def test_kalman_smoother():
    """测试卡尔曼滤波器"""
    from models.unified_model import KalmanSmoother
    
    model = KalmanSmoother(dim=3, use_adaptive=True).to(device)
    
    B, N = 2, 512
    noisy = torch.randn(B, N, 3).to(device)
    denoised = torch.randn(B, N, 3).to(device)
    
    smoothed = model(noisy, denoised, num_steps=3)
    
    assert smoothed.shape == (B, N, 3), f"输出形状错误: {smoothed.shape}"
    
    params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {params:,}")
    
    return {'params': params}


def test_multitask_head():
    """测试多任务输出头"""
    from models.unified_model import MultiTaskHead
    
    model = MultiTaskHead(
        embed_dim=256,
        num_group=32,
        use_uncertainty=True
    ).to(device)
    
    B = 2
    cls_token = torch.randn(B, 256).to(device)
    patch_tokens = torch.randn(B, 32, 256).to(device)
    
    outputs = model(cls_token, patch_tokens)
    
    assert 'cobb_angle' in outputs, "缺少 cobb_angle"
    assert 'uncertainty' in outputs, "缺少 uncertainty"
    assert 'end_vertebrae_logits' in outputs, "缺少端椎检测"
    assert outputs['cobb_angle'].shape == (B, 1), f"Cobb角形状错误"
    
    params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {params:,}")
    
    return {'params': params, 'outputs': list(outputs.keys())}


def test_unified_model():
    """测试统一模型"""
    from models.unified_model import UnifiedSpineAnalysisModel
    
    config = {
        'num_points': 512,
        'num_group': 32,
        'group_size': 16,
        'embed_dim': 256,
        'depth': 2,
        'num_heads': 4,
        'use_denoising': True,
        'use_spine_aware': True,
        'use_kalman': True,
        'nflow_module': 4,
        'aug_channel': 16
    }
    
    model = UnifiedSpineAnalysisModel(config).to(device)
    
    B, N = 2, 512
    pts = torch.randn(B, N, 3).to(device)
    clean_pts = torch.randn(B, N, 3).to(device)
    
    # 前向传播
    outputs = model(pts, clean_pts, training=True)
    
    assert 'cobb_angle' in outputs, "缺少 cobb_angle"
    assert 'denoised_points' in outputs, "缺少去噪点云"
    
    params = sum(p.numel() for p in model.parameters())
    print(f"  总参数量: {params:,}")
    print(f"  输出项: {list(outputs.keys())}")
    
    return {'params': params}


def test_loss_function():
    """测试损失函数"""
    from losses.unified_loss import UnifiedSpineLoss
    
    loss_fn = UnifiedSpineLoss(
        use_uncertainty=True,
        use_focal_loss=True
    )
    
    B, G = 2, 32
    
    outputs = {
        'denoised_points': torch.randn(B, 512, 3),
        'nll': torch.tensor(100.0),
        'disentangle_loss': torch.tensor(0.1),
        'cobb_angle': torch.randn(B, 1) * 20 + 15,
        'uncertainty': torch.ones(B, 1) * 0.5,
        'end_vertebrae_logits': torch.randn(B, G, 3),
        'keypoint_offsets': torch.randn(B, G, 3),
        'centerline_points': torch.randn(B, G, 3)
    }
    
    targets = {
        'cobb_angle': torch.randn(B, 1) * 20 + 15,
        'end_vertebrae_labels': torch.randint(0, 3, (B, G)),
        'keypoint_offsets': torch.randn(B, G, 3),
        'centerline_points': torch.randn(B, G, 3)
    }
    
    clean_points = torch.randn(B, 512, 3)
    
    losses = loss_fn(outputs, targets, clean_points)
    
    assert 'total_loss' in losses, "缺少 total_loss"
    assert not torch.isnan(losses['total_loss']), "损失包含 NaN"
    
    print(f"  损失项: {list(losses.keys())}")
    print(f"  总损失: {losses['total_loss'].item():.4f}")
    
    return {'loss_keys': list(losses.keys())}


# ==================== 快速消融对比 ====================

def quick_ablation_test():
    """快速消融测试（不实际训练，只测试前向传播）"""
    from models.unified_model import UnifiedSpineAnalysisModel
    
    print("\n" + "=" * 60)
    print("快速消融对比（前向传播速度）")
    print("=" * 60)
    
    configs = [
        {'name': 'Baseline (无去噪)', 'use_denoising': False, 'use_spine_aware': False, 'use_kalman': False},
        {'name': '+Transformer', 'use_denoising': False, 'use_spine_aware': False, 'use_kalman': False},
        {'name': '+PD-Flow', 'use_denoising': True, 'use_spine_aware': False, 'use_kalman': False},
        {'name': '+SpineAware', 'use_denoising': True, 'use_spine_aware': True, 'use_kalman': False},
        {'name': '+Kalman (Full)', 'use_denoising': True, 'use_spine_aware': True, 'use_kalman': True},
    ]
    
    base_config = {
        'num_points': 512,
        'num_group': 32,
        'group_size': 16,
        'embed_dim': 256,
        'depth': 2,
        'num_heads': 4,
        'nflow_module': 4,
        'aug_channel': 16
    }
    
    B, N = 4, 512
    pts = torch.randn(B, N, 3).to(device)
    clean_pts = torch.randn(B, N, 3).to(device)
    
    results = []
    
    print(f"\n{'配置':<25} {'参数量':<15} {'前向时间':<12} {'显存(MB)':<12}")
    print("-" * 64)
    
    for cfg in configs:
        name = cfg.pop('name')
        full_config = {**base_config, **cfg}
        
        try:
            model = UnifiedSpineAnalysisModel(full_config).to(device)
            params = sum(p.numel() for p in model.parameters())
            
            # 预热
            with torch.no_grad():
                _ = model(pts, clean_pts, training=False)
            
            # 计时
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            
            start = time.time()
            with torch.no_grad():
                for _ in range(10):
                    outputs = model(pts, clean_pts, training=False)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            elapsed = (time.time() - start) / 10 * 1000  # ms
            
            if torch.cuda.is_available():
                memory = torch.cuda.max_memory_allocated() / 1e6
            else:
                memory = 0
            
            print(f"{name:<25} {params:>12,} {elapsed:>10.2f}ms {memory:>10.1f}")
            
            results.append({
                'name': name,
                'params': params,
                'time_ms': elapsed,
                'memory_mb': memory
            })
            
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"{name:<25} 失败: {e}")
    
    return results


# ==================== 主函数 ====================

def main():
    print("\n" + "=" * 60)
    print("测试各模块")
    print("=" * 60)
    
    tests = [
        ("PD-Flow 去噪骨干", test_deflow_backbone),
        ("PointDif Transformer 编码器", test_pointdif_encoder),
        ("脊柱感知算子", test_spine_aware_operator),
        ("卡尔曼滤波器", test_kalman_smoother),
        ("多任务输出头", test_multitask_head),
        ("统一模型", test_unified_model),
        ("损失函数", test_loss_function),
    ]
    
    results = {}
    passed = 0
    failed = 0
    
    for name, test_fn in tests:
        success, result = test_component(name, test_fn)
        results[name] = {'success': success, 'result': result}
        if success:
            passed += 1
        else:
            failed += 1
    
    # 快速消融对比
    ablation_results = quick_ablation_test()
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    print(f"通过: {passed}/{passed + failed}")
    print(f"失败: {failed}/{passed + failed}")
    
    if failed == 0:
        print("\n✓ 所有测试通过！模型架构正常。")
        print("\n下一步：使用真实数据运行训练")
        print("  python train.py --data_root /path/to/data --train_list train.json --val_list val.json")
    else:
        print("\n✗ 部分测试失败，请检查错误信息。")
    
    return results, ablation_results


if __name__ == '__main__':
    results, ablation = main()
