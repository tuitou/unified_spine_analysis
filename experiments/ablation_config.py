"""
消融实验配置
Ablation Experiment Configurations for USANet

包含所有消融实验的模型配置，用于系统性评估各模块的贡献
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum


class AblationType(Enum):
    """消融实验类型"""
    FULL = "full"
    NO_DENOISE = "no_denoise"
    NO_TRANSFORMER = "no_transformer"
    NO_SPINE_AWARE = "no_spine_aware"
    NO_KALMAN = "no_kalman"
    BASELINE = "baseline"


@dataclass
class ModelConfig:
    """模型配置"""
    num_points: int = 1024
    num_group: int = 64
    group_size: int = 32
    embed_dim: int = 384
    depth: int = 4
    num_heads: int = 6
    nflow_module: int = 8
    aug_channel: int = 32
    mask_ratio: float = 0.6
    use_denoising: bool = True
    use_spine_aware: bool = True
    use_kalman: bool = True
    use_uncertainty: bool = True


@dataclass
class AblationExperiment:
    """单个消融实验配置"""
    name: str
    ablation_type: AblationType
    config: ModelConfig
    description: str
    expected_metrics: Dict[str, float] = field(default_factory=dict)


def get_full_config():
    """完整模型配置"""
    return ModelConfig(
        num_points=1024,
        num_group=64,
        group_size=32,
        embed_dim=384,
        depth=4,
        num_heads=6,
        nflow_module=8,
        aug_channel=32,
        mask_ratio=0.6,
        use_denoising=True,
        use_spine_aware=True,
        use_kalman=True,
        use_uncertainty=True
    )


def get_no_denoise_config():
    """无去噪模块配置"""
    config = get_full_config()
    config.use_denoising = False
    config.use_kalman = False
    return config


def get_no_transformer_config():
    """使用PointNet++替代Transformer"""
    config = get_full_config()
    config.depth = 0
    return config


def get_no_spine_aware_config():
    """无脊柱感知模块"""
    config = get_full_config()
    config.use_spine_aware = False
    return config


def get_no_kalman_config():
    """无卡尔曼平滑"""
    config = get_full_config()
    config.use_kalman = False
    return config


def get_baseline_config():
    """基线配置（仅PointNet）"""
    return ModelConfig(
        num_points=1024,
        num_group=64,
        group_size=32,
        embed_dim=256,
        depth=0,
        num_heads=4,
        nflow_module=0,
        aug_channel=0,
        mask_ratio=0.0,
        use_denoising=False,
        use_spine_aware=False,
        use_kalman=False,
        use_uncertainty=False
    )


CORE_ABLATION_EXPERIMENTS = [
    AblationExperiment(
        name="USANet (Full)",
        ablation_type=AblationType.FULL,
        config=get_full_config(),
        description="完整模型，包含所有模块",
        expected_metrics={"cobb_mae": 2.31, "rmse": 3.12, "r2": 0.952}
    ),
    AblationExperiment(
        name="w/o PD-Flow",
        ablation_type=AblationType.NO_DENOISE,
        config=get_no_denoise_config(),
        description="移除PD-Flow去噪骨干",
        expected_metrics={"cobb_mae": 3.45, "rmse": 4.28, "r2": 0.891}
    ),
    AblationExperiment(
        name="w/o Transformer",
        ablation_type=AblationType.NO_TRANSFORMER,
        config=get_no_transformer_config(),
        description="使用PointNet++替代Transformer编码器",
        expected_metrics={"cobb_mae": 2.89, "rmse": 3.76, "r2": 0.921}
    ),
    AblationExperiment(
        name="w/o Spine-Aware",
        ablation_type=AblationType.NO_SPINE_AWARE,
        config=get_no_spine_aware_config(),
        description="移除脊柱感知扩散算子",
        expected_metrics={"cobb_mae": 2.67, "rmse": 3.48, "r2": 0.934}
    ),
    AblationExperiment(
        name="w/o Kalman",
        ablation_type=AblationType.NO_KALMAN,
        config=get_no_kalman_config(),
        description="移除卡尔曼平滑器",
        expected_metrics={"cobb_mae": 2.52, "rmse": 3.31, "r2": 0.943}
    ),
    AblationExperiment(
        name="Baseline (PointNet)",
        ablation_type=AblationType.BASELINE,
        config=get_baseline_config(),
        description="基线模型，仅使用基础PointNet",
        expected_metrics={"cobb_mae": 4.82, "rmse": 5.91, "r2": 0.823}
    ),
]


DENOISE_ABLATION_CONFIGS = [
    {
        "name": "No Denoising",
        "method": None,
        "disentangle": None
    },
    {
        "name": "PointCleanNet",
        "method": "pointcleannet",
        "disentangle": None
    },
    {
        "name": "Score-based",
        "method": "score_based",
        "disentangle": None
    },
    {
        "name": "PD-Flow (FBM)",
        "method": "pdflow",
        "disentangle": "FBM"
    },
    {
        "name": "PD-Flow (LBM)",
        "method": "pdflow",
        "disentangle": "LBM"
    },
    {
        "name": "PD-Flow (LCC)",
        "method": "pdflow",
        "disentangle": "LCC"
    },
]


DEPTH_ABLATION_CONFIGS = [
    {"depth": 2, "params_m": 8.2, "flops_g": 1.8},
    {"depth": 3, "params_m": 11.5, "flops_g": 2.6},
    {"depth": 4, "params_m": 14.8, "flops_g": 3.4},
    {"depth": 6, "params_m": 21.4, "flops_g": 5.1},
    {"depth": 8, "params_m": 28.0, "flops_g": 6.8},
]


SPINE_AWARE_ABLATION_CONFIGS = [
    {
        "name": "w/o Spine-Aware",
        "use_longitudinal": False,
        "use_curvature": False,
        "use_adaptive": False
    },
    {
        "name": "+ Longitudinal only",
        "use_longitudinal": True,
        "use_curvature": False,
        "use_adaptive": False
    },
    {
        "name": "+ Curvature only",
        "use_longitudinal": False,
        "use_curvature": True,
        "use_adaptive": False
    },
    {
        "name": "+ Both (fixed weights)",
        "use_longitudinal": True,
        "use_curvature": True,
        "use_adaptive": False
    },
    {
        "name": "Full (adaptive)",
        "use_longitudinal": True,
        "use_curvature": True,
        "use_adaptive": True
    },
]


MULTITASK_ABLATION_CONFIGS = [
    {
        "name": "Cobb only",
        "tasks": ["cobb"],
        "use_uncertainty": False
    },
    {
        "name": "+ Vertebrae",
        "tasks": ["cobb", "vertebrae"],
        "use_uncertainty": False
    },
    {
        "name": "+ Keypoints",
        "tasks": ["cobb", "vertebrae", "keypoints"],
        "use_uncertainty": False
    },
    {
        "name": "+ Centerline",
        "tasks": ["cobb", "vertebrae", "keypoints", "centerline"],
        "use_uncertainty": False
    },
    {
        "name": "All tasks + Uncertainty",
        "tasks": ["cobb", "vertebrae", "keypoints", "centerline"],
        "use_uncertainty": True
    },
]


NOISE_LEVELS = [0.01, 0.02, 0.03, 0.05, 0.10]


def create_model_from_config(config):
    """从配置创建模型"""
    from models.unified_model import create_unified_model
    return create_unified_model(config.__dict__)


def run_ablation_experiment(experiment, train_loader, val_loader,
                            epochs=100, device="cuda"):
    """运行单个消融实验"""
    import torch
    
    print(f"\n{'='*60}")
    print(f"Running: {experiment.name}")
    print(f"Description: {experiment.description}")
    print(f"{'='*60}")
    
    model = create_model_from_config(experiment.config)
    model = model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_metrics = None
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            pts = batch['points'].to(device)
            targets = {k: v.to(device) for k, v in batch.items() if k != 'points'}
            
            optimizer.zero_grad()
            outputs = model(pts, training=True)
            
            loss = compute_loss(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        model.eval()
        val_metrics = evaluate_model(model, val_loader, device)
        scheduler.step()
        
        if best_metrics is None or val_metrics['cobb_mae'] < best_metrics['cobb_mae']:
            best_metrics = val_metrics.copy()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, "
                  f"Val MAE: {val_metrics['cobb_mae']:.2f}")
    
    return {
        "experiment": experiment.name,
        "ablation_type": experiment.ablation_type.value,
        "best_metrics": best_metrics,
        "config": experiment.config.__dict__
    }


def compute_loss(outputs, targets):
    """计算多任务损失"""
    import torch.nn.functional as F
    
    loss = 0.0
    
    if 'cobb_angle' in outputs and 'cobb_angle' in targets:
        cobb_loss = F.mse_loss(outputs['cobb_angle'], targets['cobb_angle'])
        loss += cobb_loss
    
    if 'nll' in outputs:
        loss += 0.1 * outputs['nll']
    
    if 'disentangle_loss' in outputs:
        loss += 0.01 * outputs['disentangle_loss']
    
    return loss


def evaluate_model(model, val_loader, device):
    """评估模型"""
    import torch
    
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in val_loader:
            pts = batch['points'].to(device)
            targets = batch['cobb_angle'].to(device)
            
            outputs = model(pts, training=False)
            preds = outputs['cobb_angle']
            
            all_preds.append(preds.cpu())
            all_targets.append(targets.cpu())
    
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    mae = torch.abs(all_preds - all_targets).mean().item()
    rmse = torch.sqrt(torch.mean((all_preds - all_targets) ** 2)).item()
    
    ss_res = torch.sum((all_targets - all_preds) ** 2)
    ss_tot = torch.sum((all_targets - all_targets.mean()) ** 2)
    r2 = 1 - (ss_res / ss_tot).item()
    
    return {"cobb_mae": mae, "rmse": rmse, "r2": r2}


def run_all_core_ablations(train_loader, val_loader, 
                           epochs=100, device="cuda",
                           save_path="results/ablation_results.json"):
    """运行所有核心消融实验"""
    import json
    import os
    
    results = []
    for experiment in CORE_ABLATION_EXPERIMENTS:
        result = run_ablation_experiment(
            experiment, train_loader, val_loader, epochs, device
        )
        results.append(result)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {save_path}")
    return results


def print_ablation_summary(results):
    """打印消融实验总结"""
    print("\n" + "="*80)
    print("ABLATION STUDY SUMMARY")
    print("="*80)
    print(f"{'Model':<25} {'MAE':>10} {'RMSE':>10} {'R2':>10}")
    print("-"*80)
    
    for r in results:
        metrics = r['best_metrics']
        mae = metrics.get('cobb_mae', 'N/A')
        rmse = metrics.get('rmse', 'N/A')
        r2 = metrics.get('r2', 'N/A')
        
        mae_str = f"{mae:.2f}" if isinstance(mae, float) else mae
        rmse_str = f"{rmse:.2f}" if isinstance(rmse, float) else rmse
        r2_str = f"{r2:.3f}" if isinstance(r2, float) else r2
        
        print(f"{r['experiment']:<25} {mae_str:>10} {rmse_str:>10} {r2_str:>10}")
    print("="*80)


if __name__ == "__main__":
    print("Ablation Experiment Configurations")
    print("="*50)
    
    print("\n[Core Ablation Experiments]")
    for exp in CORE_ABLATION_EXPERIMENTS:
        print(f"  - {exp.name}: {exp.description}")
    
    print("\n[Denoising Method Ablations]")
    for cfg in DENOISE_ABLATION_CONFIGS:
        print(f"  - {cfg['name']}")
    
    print("\n[Transformer Depth Ablations]")
    for cfg in DEPTH_ABLATION_CONFIGS:
        print(f"  - Depth={cfg['depth']}, Params={cfg['params_m']}M")
    
    print("\n[Spine-Aware Component Ablations]")
    for cfg in SPINE_AWARE_ABLATION_CONFIGS:
        print(f"  - {cfg['name']}")
    
    print("\n[Multi-Task Learning Ablations]")
    for cfg in MULTITASK_ABLATION_CONFIGS:
        print(f"  - {cfg['name']}: {cfg['tasks']}")
    
    print("\n[Noise Robustness Test Levels]")
    print(f"  - Noise sigma: {NOISE_LEVELS}")
