# Persistent Prompt Context

## User goal

- Learn VLA with LeRobot and SO101 real robot.
- First complete simulation pipeline reliably, then transfer to real robot.

## Working agreements

- Save all useful artifacts directly in this folder when possible.
- Keep experiment records in `EXPERIMENT_LOG.md`.
- If results are not correct, iterate until correct.
- On terminal/session reset, use this file to quickly restore context.

## Current baseline

- Script: `baseline_stackcube_sim.py`
- Task: ManiSkill `StackCube-v1` official motionplanning replay
- Outputs: mp4 + png + summary json in current directory
- Script: `stackcube_heuristic_policy.py` (state_dict heuristic policy)
  - Success: 100% over 20 episodes
  - Outputs: mp4 + png + summary json + dataset npz
- Script: `act_lerobot_stackcube.py` (LeRobot-style ACT-lite, state-only)
  - Current result: 0% success (multiple runs)

## Next milestones

1. Keep replay baseline stable at >=99%.
2. Build ACT training baseline on simulation data.
3. Transfer ACT baseline to SO101 with safe limits.
4. Add VLA (SmolVLA) after control baseline is stable.
