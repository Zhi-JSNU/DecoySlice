# DecoySlice: Closed-Loop Decoy-Slice Defense Against DDoS Propagation in 5G Network Slicing

## 项目概述

DecoySlice 是面向 5G 网络切片场景的闭环主动防御框架，针对共享 RAN、核心网转发与边缘资源导致的跨切片 DDoS 传播问题。项目通过受控感染–诱饵耦合模型刻画服务切片攻击压力、诱饵切片吸收与资源恢复，并使用 SAC-Lagrangian 联合优化流量重定向、入口调节和恢复控制。

## 主要特性

- **受控感染–诱饵耦合模型**：使用 `S/I/U/V/R` 五类归一化状态描述服务侧攻击压力、诱饵资源触发以及剩余资源。
- **跨切片耦合建模**：通过耦合矩阵 `W` 表达共享接入、转发和计算资源造成的跨切片传播压力。
- **三维连续防御动作**：`a_t = [alpha, theta, eta]` 分别表示诱饵重定向、入口流量调节和恢复控制。
- **CMDP 约束优化**：奖励综合考虑攻击压力、CPU 开销、动作平滑、恢复收益和 QoS，约束代价覆盖 CPU、带宽、时延、业务损失和诱饵资源占用。
- **SAC-Lagrangian 核心实现**：保留 Actor、双 Critic、熵正则化和拉格朗日乘子更新等核心逻辑。
- **在线闭环接口抽象**：将“遥测 → 状态估计 → 策略推理 → 资源裁剪 → 动作映射”拆分为独立模块，但不直接修改 Linux 网络配置。
- **论文基线与评价指标**：保留主要对比策略的核心决策逻辑以及论文评价指标的计算方法。

## 环境要求

论文在线原型使用的主要环境包括：

- Ubuntu 20.04.6 LTS
- Python 3.8.10
- PyTorch 2.4.1+cu121
- Open5GS
- UERANSIM
- Linux TUN 网络接口
- NumPy
- PyYAML

## 项目结构

```text
DecoySliceProject/
├── README.md
├── requirements.txt
├── configs/
│   └── paper_defaults.yaml
└── decoyslice/
    ├── model/
    │   ├── dynamics.py
    │   └── action_mapping.py
    ├── cmdp/
    │   └── objective.py
    ├── rl/
    │   └── sac_lagrangian.py
    ├── online/
    │   ├── telemetry.py
    │   ├── estimator.py
    │   ├── enforcement.py
    │   └── controller.py
    ├── baselines/
    │   └── policies.py
    └── evaluation/
        └── metrics.py
```

## 核心模块

### 1. 状态演化模型

`decoyslice/model/dynamics.py` 对应论文中的受控感染–诱饵状态演化模型，核心状态为：

```text
[S_i(t), I_i(t), U_i(t), V_i(t), R_i(t)]
```

其中 `S/I` 表示服务侧正常/攻击压力质量，`U/V` 表示未触发/已触发诱饵容量，`R` 表示剩余可用资源。代码保留跨切片耦合压力、诱饵吸收、常规恢复、证据反馈恢复、资源补充/释放、诱饵失效以及平均场 churn 的核心平衡关系。

### 2. 防御动作映射

`decoyslice/model/action_mapping.py` 将策略动作映射为模型中的有效控制量：

- `alpha` → 资源约束后的诱饵吸收强度 `alpha_eff`
- `theta` → 对外部攻击注入压力的调节量
- `eta` → 证据反馈恢复增益 `g_eff`

### 3. CMDP 奖励与约束

`decoyslice/cmdp/objective.py` 对应论文中的奖励函数和统一约束代价。奖励项围绕攻击压力、CPU 超限、动作变化、恢复收益和时延超限构造；约束代价统一统计 CPU、剩余带宽、时延、业务损失以及诱饵容量违规。

### 4. SAC-Lagrangian

`decoyslice/rl/sac_lagrangian.py` 保留 SAC-Lagrangian 的核心网络与目标函数，包括：

- Gaussian Actor 与 `tanh` 动作映射
- Twin Critics 与 Target Critics
- 熵温度项
- 约束代价参与的软价值目标
- 拉格朗日乘子的非负投影更新

### 5. 遥测与冻结状态估计

`decoyslice/online/telemetry.py` 定义在线控制使用的遥测状态结构；`decoyslice/online/estimator.py` 保留“预先校准并在在线评估阶段冻结”的估计器接口。

### 6. 在线闭环控制

`decoyslice/online/controller.py` 的核心逻辑：构造当前状态与上一时刻动作、调用策略、进行资源约束处理、生成抽象执行计划并更新控制记忆。

### 7. 动作执行抽象

`decoyslice/online/enforcement.py` 根据论文原型中的动作定义，将连续动作转换为重定向概率、可疑流量速率和恢复候选数量等抽象计划。

### 8. 基线策略

`decoyslice/baselines/policies.py` 保留 Static Honeypot、Elastic Slice、Threshold Limiting、AADS 风格非诱饵调节和 MPC Predictive 的核心决策形式，用于说明论文比较方法之间的控制差异。

### 9. 评价指标

`decoyslice/evaluation/metrics.py` 提供与论文实验对应的核心指标计算，包括攻击压力统计、MSDR、估计误差、goodput drop、CPU cost per protected byte 和约束安全性指标。

## 默认设置

`configs/paper_defaults.yaml` 汇总论文和参数表中与核心模型直接相关的默认设置，包括：

- 初始状态 `(0.94, 0.02, 0.005, 0, 0.035)`
- `beta = 0.05`, `gamma = 0.10`, `phi = 0.035`, `epsilon = 0.03`, `lambda = 0.15`, `xi = 0.005`
- 决策间隔 `0.5 s`，决策步数 `800`
- 学习率 `3e-4`，折扣因子 `0.99`，batch size `256`
- 目标熵 `-3`，Replay Buffer 容量 `5e5`
- 奖励权重 `(3.5, 0.35, 0.03, 2.0, 2.0)`
- 默认约束预算 `d = 0`

## 使用与许可说明

本代码仅供学术研究使用。