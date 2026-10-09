#!/usr/bin/env python3
"""
检查预训练模型是否适合真实环境
"""

import os
import sys
import torch
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.sac_lagrangian import SacLagrangian, SacCfg


def check_model_compatibility(model_path: str):
    """检查模型兼容性"""
    print(f"检查模型: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"[ERROR] 模型文件不存在")
        return False
    
    try:
        # 加载检查点
        checkpoint = torch.load(model_path, map_location="cpu")
        print(f"[INFO] 模型文件大小: {os.path.getsize(model_path) / 1024:.1f} KB")
        
        # 检查关键字段
        required_keys = ["obs_dim", "act_dim", "actor_state_dict"]
        missing_keys = [k for k in required_keys if k not in checkpoint]
        
        if missing_keys:
            print(f"[WARNING] 模型缺少关键字段: {missing_keys}")
            print(f"现有字段: {list(checkpoint.keys())}")
        else:
            print(f"[OK] 模型包含所有关键字段")
            print(f"  状态维度: {checkpoint['obs_dim']}")
            print(f"  动作维度: {checkpoint['act_dim']}")
        
        # 检查模型结构
        if "actor_state_dict" in checkpoint:
            actor_params = checkpoint["actor_state_dict"]
            print(f"[INFO] Actor参数数量: {len(actor_params)}")
            
            # 检查维度
            for key, value in actor_params.items():
                if "weight" in key and len(value.shape) == 2:
                    print(f"  层 {key}: {value.shape[1]} -> {value.shape[0]}")
        
        # 创建代理测试推理
        try:
            obs_dim = checkpoint.get("obs_dim", 8)
            act_dim = checkpoint.get("act_dim", 3)
            
            cfg = SacCfg()
            if "sac_cfg" in checkpoint:
                cfg = SacCfg(**checkpoint["sac_cfg"])
            
            agent = SacLagrangian(obs_dim=obs_dim, act_dim=act_dim, cfg=cfg, device="cpu")
            agent.load(model_path)
            
            # 测试推理
            test_obs = np.random.randn(obs_dim).astype(np.float32)
            action = agent.act(test_obs, deterministic=True)
            
            print(f"[OK] 模型推理测试成功")
            print(f"  测试输入维度: {test_obs.shape}")
            print(f"  测试输出维度: {action.shape}")
            print(f"  动作范围: [{action.min():.3f}, {action.max():.3f}]")
            
            return True
            
        except Exception as e:
            print(f"[WARNING] 模型加载/推理失败: {e}")
            return False
        
    except Exception as e:
        print(f"[ERROR] 模型检查失败: {e}")
        return False


def suggest_model_adjustments(model_path: str):
    """建议模型调整"""
    print("\n" + "=" * 60)
    print("模型调整建议")
    print("=" * 60)
    
    checkpoint = torch.load(model_path, map_location="cpu")
    
    # 检查维度
    obs_dim = checkpoint.get("obs_dim", None)
    act_dim = checkpoint.get("act_dim", None)
    
    if obs_dim != 8:
        print(f"[ADJUST] 状态维度应为8 (当前: {obs_dim})")
        print("  真实环境状态: [S, I, U, V, Bslice, Cmec, Lbw, Qlat]")
    
    if act_dim != 3:
        print(f"[ADJUST] 动作维度应为3 (当前: {act_dim})")
        print("  真实环境动作: [alpha, theta, eta]")
    
    # 检查动作范围
    print("\n[ADJUST] 动作范围检查:")
    print("  alpha ∈ [0,1] - 诱捕强度")
    print("  theta ∈ [0,1] - 限流阈值") 
    print("  eta ∈ [0,1] - 补丁强度")
    
    # 建议的调整方法
    print("\n[ADJUST] 如果模型不兼容，建议:")
    print("  1. 重新训练仿真模型，确保状态/动作维度正确")
    print("  2. 在真实环境中使用规则控制器进行暖启动")
    print("  3. 使用在线微调逐步适应真实环境")
    
    return obs_dim == 8 and act_dim == 3


def main():
    import argparse
    parser = argparse.ArgumentParser(description="检查预训练模型")
    parser.add_argument("--model", default="model/agent.pt", help="模型路径")
    parser.add_argument("--test-inference", action="store_true", help="测试推理")
    
    args = parser.parse_args()
    
    # 检查模型
    is_compatible = check_model_compatibility(args.model)
    
    # 提供调整建议
    if is_compatible:
        print("\n" + "=" * 60)
        print("✓ 模型兼容性检查通过")
        print("可以用于真实环境评估和微调")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("✗ 模型可能存在兼容性问题")
        print("=" * 60)
        suggest_model_adjustments(args.model)
    
    # 测试推理（如果需要）
    if args.test_inference and is_compatible:
        print("\n" + "=" * 60)
        print("推理测试")
        print("=" * 60)
        
        from src.real_rl_policy import RlPolicyCfg, RlPolicy
        
        rl_cfg = RlPolicyCfg(
            actor_path=args.model,
            device="cpu",
            deterministic=True,
        )
        
        try:
            policy = RlPolicy(rl_cfg)
            
            # 生成多个测试状态
            test_states = [
                np.array([0.8, 0.1, 0.05, 0.05, 0.5, 0.3, 0.7, 0.1], dtype=np.float32),  # 低感染
                np.array([0.5, 0.4, 0.05, 0.05, 0.7, 0.6, 0.3, 0.5], dtype=np.float32),  # 高感染
                np.array([0.9, 0.05, 0.03, 0.02, 0.3, 0.2, 0.8, 0.05], dtype=np.float32),  # 正常
            ]
            
            for i, state in enumerate(test_states):
                action = policy.act(state)
                print(f"测试状态 {i+1}:")
                print(f"  状态: {state}")
                print(f"  动作: alpha={action[0]:.3f}, theta={action[1]:.3f}, eta={action[2]:.3f}")
                
        except Exception as e:
            print(f"[ERROR] 推理测试失败: {e}")


if __name__ == "__main__":
    main()
