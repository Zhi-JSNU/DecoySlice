# Real-Pipeline 六方法统一 Fair 实验 — 运行说明

本文档说明如何在已配置好的 VM 环境中，按当前仓库的 **统一 fair 配置** 启动 **6 种方法** 的 real-pipeline 实验，并完成后处理与汇总。

**适用范围**

- **实验类型**：`bin/run_pipeline_real.py` 驱动的 **real-pipeline**（集成侧真实链路）实验。
- **方法集合**：`paper`、`static_honeypot`、`elastic_slice`、`threshold_limiting`、`aads_nondecoy`（配置文件名 `experiment_aads_fair.yaml`）、`mpc_predictive`。
- **工作目录**：默认在 **`~/SliceProject`**（本仓库在磁盘上对应 **`/home/xyj/SliceProject`**）下执行；下文命令均假定已 `cd` 到项目根目录。

---

## 1. 运行前准备

### 1.1 进入项目目录

```bash
cd ~/SliceProject
```

### 1.2 每次正式 run 前的环境准备（推荐必做）

```bash
sudo -E /home/xyj/SliceProject/bin/prepare_biz_probe_env.sh
```

（若当前已是 root，可直接执行：`/home/xyj/SliceProject/bin/prepare_biz_probe_env.sh`。）

### 1.3 为何建议每次 run 前都执行一次

- **业务探测（biz probe）侧**：确保 UDP echo、监听端口与健康检查处于预期状态，避免上一次实验残留进程或路由/netns 状态不一致。
- **网络与规则环境**：减少对「偶发不通 / 口径漂移」的排查成本；与统一 fair 对比实验「同一起跑线」的目标一致。

---

## 2. 六个方法的启动命令

统一入口：

```bash
python3 bin/run_pipeline_real.py --config <YAML> --ablation <CLI_ABLATION>
```

**关于 `--ablation` 的说明（与口头习惯对齐）**

- 除 **`mpc_predictive`** 外，其余 5 个 fair 配置在 CLI 上均使用 **`--ablation paper`**；**具体方法名由配置文件** `integration.controller.mode` **决定**，并会写入产物里的 `paper_core_metrics.json` 的 `ablation` 字段（例如 `static_honeypot`、`aads_nondecoy` 等）。
- **`mpc_predictive`** 必须在 CLI 上使用 **`--ablation mpc_predictive`**，并配合 **`conf/experiment_mpc_predictive_fair.yaml`**（与 `pipeline_variant_name` / 元数据标签一致）。

---

### 2.1 `paper`（主方法）

- **配置文件**：`conf/experiment_paper_fair.yaml`
- **CLI `--ablation`**：`paper`

```bash
cd ~/SliceProject
sudo -E /home/xyj/SliceProject/bin/prepare_biz_probe_env.sh
python3 bin/run_pipeline_real.py --config conf/experiment_paper_fair.yaml --ablation paper
```

---

### 2.2 `static_honeypot`

- **配置文件**：`conf/experiment_static_honeypot_fair.yaml`
- **CLI `--ablation`**：`paper`（YAML 中 `integration.controller.mode: static_honeypot`）

```bash
cd ~/SliceProject
sudo -E /home/xyj/SliceProject/bin/prepare_biz_probe_env.sh
python3 bin/run_pipeline_real.py --config conf/experiment_static_honeypot_fair.yaml --ablation paper
```

---

### 2.3 `elastic_slice`

- **配置文件**：`conf/experiment_elastic_slice_fair.yaml`
- **CLI `--ablation`**：`paper`（YAML 中 `integration.controller.mode: elastic_slice`）

```bash
cd ~/SliceProject
sudo -E /home/xyj/SliceProject/bin/prepare_biz_probe_env.sh
python3 bin/run_pipeline_real.py --config conf/experiment_elastic_slice_fair.yaml --ablation paper
```

---

### 2.4 `threshold_limiting`

- **配置文件**：`conf/experiment_threshold_limiting_fair.yaml`
- **CLI `--ablation`**：`paper`（YAML 中 `integration.controller.mode: threshold_limiting`）

```bash
cd ~/SliceProject
sudo -E /home/xyj/SliceProject/bin/prepare_biz_probe_env.sh
python3 bin/run_pipeline_real.py --config conf/experiment_threshold_limiting_fair.yaml --ablation paper
```

---

### 2.5 `aads_nondecoy`（配置文件名不含 `nondecoy`）

- **配置文件**：`conf/experiment_aads_fair.yaml`（注释与 `integration.controller.mode` 标明为 **aads_nondecoy**）
- **CLI `--ablation`**：`paper`（YAML 中 `integration.controller.mode: aads_nondecoy`）

```bash
cd ~/SliceProject
sudo -E /home/xyj/SliceProject/bin/prepare_biz_probe_env.sh
python3 bin/run_pipeline_real.py --config conf/experiment_aads_fair.yaml --ablation paper
```

---

### 2.6 `mpc_predictive`

- **配置文件**：`conf/experiment_mpc_predictive_fair.yaml`
- **CLI `--ablation`**：`mpc_predictive`（须与 YAML 中 `integration.controller.mode: mpc_predictive` 配套）

```bash
cd ~/SliceProject
sudo -E /home/xyj/SliceProject/bin/prepare_biz_probe_env.sh
python3 bin/run_pipeline_real.py --config conf/experiment_mpc_predictive_fair.yaml --ablation mpc_predictive
```

---

## 3. 推荐的执行顺序

建议顺序：

1. **`paper`** — 主方法，优先建立「全链路正常、指标合理」的参照。
2. **`static_honeypot`** — 与主方法同属「重定向/蜜罐」一类，便于对照 decoy 行为与 `honeypot_*` 指标。
3. **`elastic_slice`** — 弱动态基线，仍带重定向；与上两者对照时问题定位较直观。
4. **`threshold_limiting`** — 纯限速型，行为与 decoy 路径差异大，单独观察 QoS/TC 侧现象更清晰。
5. **`aads_nondecoy`** — 无 decoy 路径，与 **`mpc_predictive`** 一起放在后半段，便于对比「非欺骗」两类控制器。

**原因简述**：先跑通主方法与蜜罐类，再切阈值限速与非欺骗类，**分层缩小故障面**（是探测、重定向、还是控制器模式），避免并行干扰与混排时难以归因。

---

## 4. 每跑完一条 run 后建议做的事

### 4.1 如何判断 run 是否成功

- 终端进程 **退出码为 0**。
- 产物目录下存在 **`paper_core_metrics.json`**（核心汇总）与 **`pipeline_real_trace.json`**（完整 `records` 轨迹）。

### 4.2 产物目录在哪里

每次运行会在配置的 `artifact_dir` 下新建带时间戳的目录，默认可在：

```text
~/SliceProject/logs/artifacts/pipeline-real-YYYYMMDD-HHMMSS/
```

### 4.3 记录 `run_id`

- **`run_id`** 即为上述目录名，例如：`pipeline-real-20260411-153533`。
- 建议记在实验笔记中：**方法名 ↔ 配置文件 ↔ `run_id`**，便于后处理只指向本次六条、避免与历史 run 混淆。

### 4.4 建议优先打开的文件

| 文件 | 用途 |
|------|------|
| `paper_core_metrics.json` | 单 run 论文口径核心表头字段、`measured_summary` / `estimated_summary`、以及写入后的 `ablation` / `pipeline_variant` |
| `pipeline_real_trace.json` | 逐步轨迹，用于排查异常阶段、与 CSV 互证 |
| `layered_trace.csv`（若生成） | 分层导出，便于表格分析 |

**目的**：尽早发现 **坏 run**（未写完、指标空、异常中断），避免进入统一汇总。

---

## 5. 六条 run 全部完成后的后处理流程

**目标**：在 **`logs/artifacts`** 下生成 **跨 run 的 CSV/JSON**，并把 **服务中断概率、防御代价效率、良性影响** 等后处理结果 **回写**到各 run 的 `paper_core_metrics.json`，最后生成 **总表 CSV** 供对比。

**默认输出位置（脚本未指定路径时）**

- `logs/artifacts/service_outage_runs.csv` / `service_outage_runs.json`
- `logs/artifacts/defense_cost_runs.csv` / `defense_cost_runs.json`
- `logs/artifacts/benign_impact_runs.csv` / `benign_impact_runs.json`
- 回写后仍落在各 `pipeline-real-*/paper_core_metrics.json`
- `logs/artifacts/summary_runs.csv`（汇总）

### 5.1 Service outage（服务中断/不可用概率等）

从各 run 的轨迹计算 outage 相关指标，**默认扫描** `logs/artifacts` 下所有 `pipeline-real-*`（也可只传本次六个目录）。

```bash
cd ~/SliceProject
python3 bin/calc_service_outage.py
```

常用参数（默认值一般可不改）：`--SR-fail-th`、`--GP-fail-ratio`、`--baseline-steps`；详见 `python3 bin/calc_service_outage.py --help`。

### 5.2 Defense cost（防御代价/单位保护流量 CPU 等）

```bash
cd ~/SliceProject
python3 bin/calc_defense_cost_efficiency.py
```

可选：`--protected-source honeypot|redirect`、`--baseline-steps`、`--use-biz-loss` 等；详见 `--help`。

### 5.3 Benign impact（良性业务受损：成功率/吞吐/RTT 等相对基线的变化）

```bash
cd ~/SliceProject
python3 bin/calc_benign_impact.py
```

### 5.4 Backfill（把上述三类结果写入各 run 的 `paper_core_metrics.json`）

**作用**：将 `service_outage_runs.csv`、`defense_cost_runs.csv`、`benign_impact_runs.csv` 中 **按 `run_id` 对齐**的列，合并进对应目录的 **`paper_core_metrics.json`**（并维护 `metric_layers` 等字段）；缺失对齐时会标记 `invalid_run_flag` / `invalid_reason` / `postproc_notes`。

```bash
cd ~/SliceProject
python3 bin/backfill_paper_core_metrics.py
```

可选：指定 `--artifact-root`、`--service-outage-csv`、`--defense-cost-csv`、`--benign-impact-csv`，或只处理部分目录：在命令末尾追加 **`run_dirs`（目录或 glob）**。

### 5.5 Summarize / 汇总（生成跨 run 总表）

**作用**：收集（默认）`logs/artifacts` 下所有含 **`paper_core_metrics.json`** 的 `pipeline-real-*` 目录，导出为一张 **`summary_runs.csv`**。

```bash
cd ~/SliceProject
python3 bin/summarize_runs.py
```

指定输出路径：

```bash
python3 bin/summarize_runs.py -o logs/artifacts/summary_runs.csv
```

仅汇总**本次六条**时，可显式传入六个目录，避免混入历史 run：

```bash
python3 bin/summarize_runs.py -o logs/artifacts/summary_six_methods.csv \
  logs/artifacts/pipeline-real-XXXX01 \
  logs/artifacts/pipeline-real-XXXX02 \
  ...
```

**推荐后处理顺序**：`calc_service_outage` → `calc_defense_cost_efficiency` → `calc_benign_impact` → **`backfill_paper_core_metrics`** → **`summarize_runs`**。

---

## 6. 推荐优先关注的指标

以下名称对应 `paper_core_metrics.json` 顶层或 **`measured_summary`** 内字段（业务类多在 `measured_summary`）。

### A. 业务主指标

- `measured_summary.app_goodput_bps_avg`
- `measured_summary.app_rtt_p95_ms_avg`
- `measured_summary.biz_goodput_bps_avg`
- `measured_summary.biz_rtt_p95_ms_avg`
- `measured_summary.cpu_avg`

### B. 旧体系 / 论文状态指标

- `Cmec_avg`
- `avg_I`
- `max_I`
- `B_avg`

### C. Decoy 补充指标

- `honeypot_pkts`
- `honeypot_bytes`

**说明**

- **`service_outage_prob_attack`**：当前 **不作为主表核心结论指标**（可在补充分析中使用）；该字段多由 **后处理 + backfill** 写入。
- **`cpu_cost_per_protected_byte`**：**仅作补充**，默认不作为主结论；来自 **defense cost 后处理 + backfill**。
- **`measured_summary` 中的 `biz_success_rate_avg` / `biz_delivery_ratio_avg`（及 app 侧同类）**：口径已修复后，**正常应不大于 1**；若出现异常，优先怀疑 run 质量或探测异常。

---

## 7. 常见注意事项

- **每个正式 run 前**尽量重新执行 **`prepare_biz_probe_env.sh`**，保持 biz probe 与网络侧状态一致。
- **不建议**在同一台机子上 **并行** 跑多组 real-pipeline（争用 tc/nft/探测端口与 CPU，结果难对照）。
- **及时记录**每次的 **`run_id`** 与方法对应关系。
- **`elastic_slice`** 在当前 fair 设定下作为 **已冻结的弱动态基线**，**不建议**再为其做专项调参，以免与「统一 fair 六方法对比」目标冲突。
- 后处理默认可能扫描 **全部** `pipeline-real-*`；若 artifacts 中有历史实验目录，**汇总前**应用 **显式目录列表** 或整理 artifact，避免坏 run 混入总表。

---

## 8. 相关脚本与配置索引（便于检索）

| 用途 | 路径 |
|------|------|
| 主程序 | `bin/run_pipeline_real.py` |
| 环境准备 | `bin/prepare_biz_probe_env.sh` |
| Fair 配置 | `conf/experiment_paper_fair.yaml`、`conf/experiment_static_honeypot_fair.yaml`、`conf/experiment_elastic_slice_fair.yaml`、`conf/experiment_threshold_limiting_fair.yaml`、`conf/experiment_aads_fair.yaml`、`conf/experiment_mpc_predictive_fair.yaml` |
| Service outage | `bin/calc_service_outage.py` |
| Defense cost | `bin/calc_defense_cost_efficiency.py` |
| Benign impact | `bin/calc_benign_impact.py` |
| Backfill | `bin/backfill_paper_core_metrics.py` |
| 汇总 | `bin/summarize_runs.py` |

---

*文档版本与仓库路径一致；若移动项目根目录，请同步修改本文中的绝对路径示例。*
