# DecoySlice: Closed-loop Decoy-Slice Defense against DDoS Propagation in 5G Network Slicing

[![Paper](https://img.shields.io/badge/Paper-Computer%20Networks-blue)](https://www.sciencedirect.com/science/article/pii/S1389128626008170) [![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.comnet.2026.112805-green)](https://doi.org/10.1016/j.comnet.2026.112805)

## 项目概述

**DecoySlice** 是面向 **5G 网络切片（5G Network Slicing）** 的闭环主动防御研究项目，旨在缓解 DDoS 攻击沿共享接入、核心网转发及边缘资源在不同切片间传播的问题。项目将**受控感染传播建模、诱饵切片（Decoy Slice）流量吸收、资源约束下的强化学习决策**及**真实网络反馈执行**结合起来，在攻击抑制、业务服务质量与防御开销之间进行动态权衡。其核心代码包含两条主要路径：①基于五状态传播模型及 **SAC-Lagrangian** 的离线仿真与策略训练；②基于 **Open5GS + UERANSIM** 原型环境的在线闭环实验。真实链路部分通过网络指标采集、状态估计、控制决策和执行反馈，协调业务切片、控制切片与蜜罐/诱饵切片。

## 主要特性

- **五状态传播动力学**：使用 `S`、`I`、`U`、`V`、`R` 描述业务侧感染、诱饵捕获及恢复相关状态，并通过 `src/dynamics.py` 实现数值更新。
- **SAC-Lagrangian 资源约束控制**：通过 `src/env_cmdp.py`、`src/sac_lagrangian.py` 对诱饵重定向、流量调节、恢复控制进行联合优化；提供关闭拉格朗日乘子的消融选项。
- **仿真与真实闭环分离**：`bin/run_pipeline.py` 进行模型求解、策略训练和仿真评估；`bin/run_pipeline_real.py` 负责与 Open5GS/UERANSIM 环境交互的在线实验。
- **真实网络状态感知与执行**：支持读取 Open5GS 指标与系统资源数据，利用 `tc`、`nftables`/`iptables` 等机制执行带宽调节及蜜罐重定向，并记录业务探测结果。
- **基线与消融实验**：保留 `paper`、`static_honeypot`、`elastic_slice`、`threshold_limiting`、`aads_nondecoy`、`mpc_predictive` 六组统一 Fair 对比配置，以及 `no_lambda`、`no_online`、`throttle_only` 等消融选项。
- **实验后处理与可视化**：生成逐步轨迹、论文口径的核心指标、图表与多次实验汇总，包括诱饵捕获量、良性业务影响、服务中断和防御开销等。

## 环境要求

### Python 环境

**Python 3.9+（3.10 或 3.11 更便于配置）**，在 Linux 上创建虚拟环境；离线仿真不需要 Open5GS/UERANSIM。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

依赖主要包括 `numpy`、`torch`、`PyYAML`、`matplotlib`、`requests`、`psutil` 和 `pandas`。

### 真实 5G 闭环实验额外要求

- **Linux 隔离测试网络**、**Open5GS**、**UERANSIM**、UE/UPF、业务探测端及诱饵/蜜罐服务需事先安装、连通。
- `iproute2`（`ip`、`tc`）、`nft`、`iptables-nft`、`ss` 等系统工具与必要的管理权限。

---

## 项目结构

```text
SliceProject/
├── bin/                              # 离线/真实闭环、基线训练、敏感性与指标后处理
│   ├── run_pipeline.py               # 传播博弈 + SAC-Lagrangian 离线主入口
│   ├── run_pipeline_real.py          # Open5GS/UERANSIM 真实闭环主入口
│   ├── run_baselines_real.py         # 真实链路独立基线入口
│   ├── train_dqn.py / train_ppo.py   # DQN / PPO 比较训练
│   ├── run_all_ablations.sh          # 批量消融脚本
│   ├── prepare_biz_probe_env.sh      # 业务探测网络准备
│   ├── calc_*.py / backfill_*.py     # 服务中断、代价、良性业务影响等指标
│   └── plot_paper_figures.py         # 图表绘制
├── src/                              # 保留的核心 Python 模块
│   ├── dynamics.py / game_solver.py  # 五状态动力学与博弈求解
│   ├── env_cmdp.py / costs.py        # 约束控制环境、代价函数
│   ├── sac_lagrangian.py            # SAC-Lagrangian 智能体
│   ├── dqn_lagrangian.py / ppo_lagrangian.py
│   ├── real_controller.py           # 真实控制器与对比模式
│   ├── real_estimator.py            # 在线状态估计
│   ├── real_metrics.py              # 链路与 Open5GS 监测
│   ├── real_actuation.py            # tc / nftables / iptables 控制
│   ├── real_attack.py               # 隔离环境中的测试流量
│   ├── biz_probe.py
│   ├── benign_workload.py              # 良性业务负载
│   └── plotting_real.py                # 真实链路结果绘图
├── conf/
│   ├── experiment.yaml              # 离线默认与集成参数
│   ├── experiment_paper_fair.yaml   # DecoySlice Fair 主方法
│   ├── experiment_static_honeypot_fair.yaml
│   ├── experiment_elastic_slice_fair.yaml
│   ├── experiment_threshold_limiting_fair.yaml
│   ├── experiment_aads_fair.yaml
│   ├── experiment_mpc_predictive_fair.yaml
│   └── experiment_aads.yaml
├── model/                            # 原始预训练策略权重
├── tools/udp_echo_9100.py           # UDP echo 辅助工具
├── results/paper_stats/             # 历史汇总 CSV、Markdown、质量报告
├── figures/paper_stats/             # 5 幅历史 PNG 论文图
├── REAL_PIPELINE_EXPERIMENT_README.md
├── requirements.txt                 # 依赖列表
└── README.md                        
```

---

## 快速开始

先解压 `DecoySlice_Core_Under100.zip`，进入其中的 **`SliceProject/` 项目根目录**。下面所有命令均以该目录为工作目录；首次运行前建议先在 `conf/experiment.yaml` 中确认 `project.root` 指向本机项目路径（无该旧路径时加载器会尝试回退至配置所在项目目录）。

### 1. 离线仿真与训练（无需启动 Open5GS）

```bash
cd SliceProject
python3 bin/run_pipeline.py --config conf/experiment.yaml
```

该入口依次执行传播/博弈求解、SAC-Lagrangian 训练和评估；运行后重新生成训练权重、CSV/JSON 与曲线。**默认会写入 `model/agent.pt` 并覆盖压缩包内同名预训练文件**，如需保留原始权重请先备份，或使用 `--model-name <new_name.pt>`。执行时间取决于机器性能和 `rl.train` 配置。

关闭拉格朗日约束乘子进行消融：

```bash
python3 bin/run_pipeline.py --config conf/experiment.yaml --no-lagrangian
```

可以使用 `--model-name <filename.pt>` 指定输出模型名称。模型保存到 `model/`，新运行的离线输出写入 `logs/artifacts/pipeline/`。

### 2. 真实闭环实验（需要预先搭建隔离 5G 环境）

首先检查并修改 YAML 中的 `project.root`、Open5GS 路径、`integration.net`、`integration.actuation`、`integration.open5gs` 等配置；确认所有服务和虚拟接口已启动。然后按仓库自带实验说明准备业务探测环境：

```bash
cd SliceProject
sudo -E bash bin/prepare_biz_probe_env.sh
```

运行主方法 Fair 配置：

```bash
sudo -E python3 bin/run_pipeline_real.py \
  --config conf/experiment_paper_fair.yaml \
  --ablation paper
```

### 3. 六组 Fair 对比实验

以下配置与命令依据仓库中的 `REAL_PIPELINE_EXPERIMENT_README.md`。前五种方法的 CLI 均使用 `--ablation paper`，实际控制器由 YAML 的 `integration.controller.mode` 指定；**MPC Predictive** 使用单独的 `--ablation mpc_predictive` 标签。

| 方法 | 配置文件 | `--ablation` |
|---|---|---|
| DecoySlice（主方法） | `conf/experiment_paper_fair.yaml` | `paper` |
| Static Honeypot | `conf/experiment_static_honeypot_fair.yaml` | `paper` |
| Elastic Slice | `conf/experiment_elastic_slice_fair.yaml` | `paper` |
| Threshold Limiting | `conf/experiment_threshold_limiting_fair.yaml` | `paper` |
| AADS Non-Decoy | `conf/experiment_aads_fair.yaml` | `paper` |
| MPC Predictive | `conf/experiment_mpc_predictive_fair.yaml` | `mpc_predictive` |

示例（MPC Predictive）：

```bash
sudo -E python3 bin/run_pipeline_real.py \
  --config conf/experiment_mpc_predictive_fair.yaml \
  --ablation mpc_predictive
```

各组实验建议**串行**执行，并在每次运行前重新准备业务探测环境；更详细的对照步骤参见 `REAL_PIPELINE_EXPERIMENT_README.md`。

---

## 参数说明

### 离线入口：`bin/run_pipeline.py`

| 参数 | 类型 | 说明 | 默认值 |
|---|---|---|---|
| `--config` | 路径 | YAML 配置文件 | `conf/experiment.yaml` |
| `--no-lagrangian` | 开关 | 禁用拉格朗日约束乘子 | 关闭 |
| `--model-name` | 字符串 | 覆盖模型保存文件名 | `agent.pt`；无乘子时为 `agent_no_lambda_strict.pt` |

### 真实入口：`bin/run_pipeline_real.py`

| 参数 | 类型 | 说明 | 默认值 |
|---|---|---|---|
| `--config` | 路径 | 实验 YAML | `conf/experiment.yaml` |
| `--ablation` | 枚举 | 主实验、消融或 MPC 标签 | `paper` |
| `--dry-run` | 开关 | 不下发部分 `tc`/防火墙规则 | 关闭 |
| `--dump-every` | 浮点数 | 控制台状态打印周期（秒），`0` 为关闭 | `5.0` |
| `--freeze-actor-online` | 开关 | 强制冻结在线 actor 更新 | 关闭 |
| `--legacy-actor-online` | 开关 | 启用旧版在线 actor 更新逻辑 | 关闭 |

真实入口支持的 CLI 消融标签为 `paper`、`paper_legacy`、`no_lambda`、`no_online`、`throttle_only` 和 `mpc_predictive`。**六方法 Fair 比较中的 `static_honeypot` 等是 YAML 控制器模式，不是 CLI 的 `--ablation` 枚举值。**

### 状态与动作

| 符号/字段 | 含义 |
|---|---|
| `S`、`I`、`U`、`V`、`R` | 五状态传播/诱饵/恢复模型中的状态分量 |
| `Bslice` | 切片带宽/占用相关状态特征 |
| `Cmec` | MEC 资源占用相关状态特征 |
| `Lbw` | 带宽可用性相关特征 |
| `Qlat` | 时延/服务质量相关特征 |
| `alpha`（`α`） | 诱饵切片流量重定向/捕获控制 |
| `theta`（`θ`） | 流量限速控制强度 |
| `eta`（`η`） | 修复/恢复控制强度 |

`src/env_cmdp.py` 的观测向量为 `[S, I, U, V, Bslice, Cmec, Lbw, Qlat]`（8 维），动作向量为 `[alpha, theta, eta]`（3 维）。这属于代码的模型与控制变量，不应将估计状态直接等同于实网中人工标注的真实受感染用户比例。

## 默认仿真参数

| 参数 | 配置值 |
|---|---|
| 随机种子 `seed` | `7` |
| 仿真时长 `simulation.horizon_sec` | `400 s` |
| 仿真步长 `simulation.step_sec` | `0.5 s` |
| 初始状态 `(S, I, U, V, R)` | `(0.94, 0.02, 0.005, 0.0, 0.035)` |
| 传播参数 `beta` | `0.05` |
| 恢复参数 `gamma` | `0.10` |
| 诱饵相关参数 `phi` / `epsilon` | `0.034` / `0.028` |
| 资源上限 `cmdp.resource_model.Cmax` | `1.0` |
| 训练轮数 `rl.train.episodes` | `30` |
| 每轮训练步数 | `800` |
| 小批量大小 `batch_size` | `256` |
| 折扣因子 `gamma`（RL） | `0.99` |
| 软更新系数 `tau` | `0.005` |
| Actor / Critic 学习率 | `3e-4` / `3e-4` |
| 熵温度 / 拉格朗日乘子学习率 | `3e-4` / `3e-4` |
| 经验回放容量 `replay_size` | `500000` |
| 预热步数 `warmup_steps` | `3000` |
| 评估轮数 `rl.eval.episodes` | `5` |
| 静默期比例 `ddos.silent_frac` | `0.35` |
| 静默期 / 洪泛期攻击注入系数 | `0.02` / `0.45` |
| 实网期望 UE 数 `expected_ue_count` | `30` |
| 业务 / 控制 / 诱饵 TUN 接口 | `ogstunb` / `ogstunc` / `ogstunh` |
| 实网控制步数 `integration.pipeline_steps` | `800`（默认配置） |

真实实验还涉及端口、子网、指标端点、流量阶段与策略约束，请直接查阅 `conf/experiment_paper_fair.yaml` 等文件。

---

## 论文

本项目对应论文发表于 **Computer Networks（Elsevier）**：

> Yixin Liu, Yongjie Xiong, Qiang Zhi. “DecoySlice: Closed-loop decoy-slice defense against DDoS propagation in 5G network slicing,” *Computer Networks*, vol. 290, Article 112805, 2026.

## 引用

如果本代码或研究成果对您的工作有帮助，请引用：

```bibtex
@article{Liu2026DecoySlice,
  title   = {DecoySlice: Closed-loop decoy-slice defense against DDoS propagation in 5G network slicing},
  author  = {Yixin Liu and Yongjie Xiong and Qiang Zhi},
  journal = {Computer Networks},
  volume  = {290},
  pages   = {112805},
  year    = {2026},
  doi     = {10.1016/j.comnet.2026.112805},
  url     = {https://doi.org/10.1016/j.comnet.2026.112805}
}
```

## 许可

本代码仅供学术研究使用。
