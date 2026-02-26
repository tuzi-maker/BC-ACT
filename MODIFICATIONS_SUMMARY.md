# Modifications Summary (StackCube BC/ACT)

This summarizes the optimization and modification steps taken so far, in order, with brief rationale and observed effect.

## 1. Stable replay baseline
- Added [baseline_stackcube_sim.py](/home/aimashi/project/pyProject/lerobot/ManiSkill/bc-act/baseline_stackcube_sim.py) to replay ManiSkill official demos for StackCube.
- Purpose: establish a deterministic, 100% success reference with videos and metrics.

## 2. BC/ACT pipeline fixes
- Fixed video saving by converting rendered frames to CPU uint8 (`render_to_uint8`) before `imageio.mimsave`.
- Ensured consistent rollout length with explicit `rollout_steps`.
- Effect: pipeline runs end‑to‑end and saves artifacts reliably.

## 3. Added failure diagnostics
- Added state-curve plots (tcp_z, cubeA_z, cubeB_z, gripper qpos, success flags) to visualize grasp/stack progression.
- Effect: confirmed BC/ACT failures were primarily at grasp stage (no `is_cubeA_grasped`).

## 4. Control/observation adjustments
- Switched to `obs_mode=state_dict` to access `extra` (poses) and `agent` (qpos) for richer state.
- Switched to `control_mode=pd_ee_delta_pose` for smoother end‑effector control.
- Effect: enabled a robust heuristic policy and better training signal.

## 5. Heuristic policy + dataset generation
- Implemented [stackcube_heuristic_policy.py](/home/aimashi/project/pyProject/lerobot/ManiSkill/bc-act/stackcube_heuristic_policy.py):
  - Phase-based policy: approach → grasp → lift → place → release.
  - Records `obs/actions` to `.npz` for training.
- Increased data collection size (20 → 200 → 500 episodes).
- Added `--success-only` option to store only successful episodes in datasets.
- Effect: heuristic achieves ~98% success over 500 eval episodes and provides clean supervised data.

## 6. Learned BC variants (behavior cloning)
- **RNN BC (GRU)** [rnn_bc_simple.py](/home/aimashi/project/pyProject/lerobot/ManiSkill/bc-act/rnn_bc_simple.py)
  - MSE loss on normalized actions, optional time feature, gripper discretized at inference.
  - Best result so far: `86%` success (100 eval episodes).
  - Longer sequence length and dropout tweaks reduced success (45%–63%).
- **MLP BC** [mlp_bc_stackcube.py](/home/aimashi/project/pyProject/lerobot/ManiSkill/bc-act/mlp_bc_stackcube.py)
  - No recurrence; performed poorly (`~7%` success).

## 7. Logging and artifacts
- All runs saved summary JSON + state curves + ep0 video to current directory.
- Experiment metadata recorded in [EXPERIMENT_LOG.md](/home/aimashi/project/pyProject/lerobot/ManiSkill/bc-act/EXPERIMENT_LOG.md).

## Current best (so far)
- Heuristic policy: ~98% success (stable baseline).
- Learned BC: best `86%` success (GRU BC). Not yet stable 100%.

## Notes on “successful videos”
- The saved `*_ep0.mp4` files are single-seed rollouts. They can succeed even when overall evaluation success is lower. Use the summary JSON to judge aggregate success.
