# BC-ACT: Behavior Cloning and ACT Practice on ManiSkill StackCube

This repository is a robotics imitation learning portfolio project built around the ManiSkill `StackCube-v1` task. It compares simple behavior cloning baselines and prepares the code structure for future ACT / LeRobot integration.

The goal is not to upload large checkpoints or private datasets, but to show a clean, reproducible robot learning workflow: simulation baseline, heuristic data collection, BC training, evaluation, experiment logging, and GitHub-based project management.

## 目标

- 先验证仿真环境与评估管线稳定可复现。
- 使用可控的数据生成方式（heuristic）训练 BC/ACT。
- 记录每次实验的配置与结果，便于回溯与对比。

## 目录结构

- `baseline_stackcube_sim.py`：官方 demo 重放基线（稳定性验证）
- `stackcube_heuristic_policy.py`：启发式策略与数据采集（可保存成功轨迹）
- `rnn_bc_simple.py`：GRU 序列式 BC（MSE 行为克隆）
- `mlp_bc_stackcube.py`：MLP BC 对照实验
- `bc_act_compare.py`：BC/ACT 对比脚本（早期版本）
- `EXPERIMENT_LOG.md`：实验记录（命令、结果、产物）
- `MODIFICATIONS_SUMMARY.md`：修改点总结
- `PROMPT_PERSISTENT.md`：上下文持久化

## 环境准备

- Python 3.9+（建议与 ManiSkill 环境一致）
- ManiSkill、Gymnasium、PyTorch
- 若使用 LeRobot 的 ACT，请确保 `lerobot` 依赖可用

## 快速开始（稳定基线）

```bash
python baseline_stackcube_sim.py --count 50 --min-success-rate 0.99 --download-if-missing
```

输出在当前目录：

- `rollout_stackcube_baseline_YYYYMMDD_HHMMSS_traj_XXXX.mp4`
- `rollout_stackcube_baseline_YYYYMMDD_HHMMSS_diagnostics.png`
- `rollout_stackcube_baseline_YYYYMMDD_HHMMSS_summary.json`

## 数据采集（Heuristic）

```bash
python stackcube_heuristic_policy.py --eval-episodes 500 --save-npz --success-only
```

- `--success-only` 仅保存成功轨迹到 `.npz`，便于干净监督学习。

## 训练 BC（推荐先用 RNN）

RNN BC：

```bash
python rnn_bc_simple.py \
  --dataset-npz stackcube_heuristic_YYYYMMDD_HHMMSS_dataset.npz \
  --epochs 60 --batch-size 256 --hidden-size 256 --num-layers 2 \
  --eval-episodes 100 --save-video
```

MLP BC（对照用，通常效果更差）：

```bash
python mlp_bc_stackcube.py \
  --dataset-npz stackcube_heuristic_YYYYMMDD_HHMMSS_dataset.npz \
  --epochs 80 --batch-size 1024 --hidden-sizes 256,256,256 \
  --eval-episodes 100 --save-video
```

## ACT（LeRobot）

本目录暂未集成完整 ACT 训练管线。LeRobot 的 ACT 模型实现位于：

- `lerobot/src/lerobot/policies/act/modeling_act.py`

若要接入 ACT，请先确认观测是否包含视觉输入（LeRobot ACT 默认更适配 `rgb+state`）。

## 评估与诊断

每次训练/评估都会保存：

- `*_summary.json`：成功率、步数等指标
- `*_state_curves.png`：tcp/cube/gripper 状态曲线
- `*_ep0.mp4`：首个 seed 的回放视频

## 实验记录

- [EXPERIMENT_LOG.md](/home/aimashi/project/pyProject/lerobot/ManiSkill/bc-act/EXPERIMENT_LOG.md)
- [MODIFICATIONS_SUMMARY.md](/home/aimashi/project/pyProject/lerobot/ManiSkill/bc-act/MODIFICATIONS_SUMMARY.md)
- [PROMPT_PERSISTENT.md](/home/aimashi/project/pyProject/lerobot/ManiSkill/bc-act/PROMPT_PERSISTENT.md)

## GitHub 与分支管理

- 详细说明见 [docs/BRANCHING.md](/home/aimashi/project/pyProject/lerobot/ManiSkill/bc-act/docs/BRANCHING.md)
- 产物（视频、模型、npz）默认不入库，见 `.gitignore`
- 推荐在 `main` 保持稳定可复现版本，实验走 `exp/*` 分支

