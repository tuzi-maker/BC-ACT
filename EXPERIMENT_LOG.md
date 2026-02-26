# Experiment Log

## Format

- Date/Time:
- Goal:
- Command:
- Key Outputs:
- Result:
- Decision/Next:

---
## Run 2026-02-26 09:55

- Date/Time: 2026-02-26 09:55
- Goal: Build and validate a reproducible simulation baseline for StackCube before BC/ACT/VLA training.
- Command:
  - `python baseline_stackcube_sim.py --count 50 --min-success-rate 0.99 --download-if-missing`
- Key Outputs:
  - `rollout_stackcube_baseline_20260226_095515_diagnostics.png`
  - `rollout_stackcube_baseline_20260226_095515_summary.json`
  - `rollout_stackcube_baseline_20260226_095515_traj_0000.mp4` ... `rollout_stackcube_baseline_20260226_095515_traj_0049.mp4`
- Result:
  - CLI replay success: `50/50 = 100.00%`
  - Parsed summary success_any_rate: `1.0`
  - Mean steps: `107.44`
- Decision/Next:
  - Baseline is stable and valid.
  - Next: use this as fixed reference, then add ACT training baseline script and log side-by-side metrics.

---
## Run 2026-02-26 10:01

- Date/Time: 2026-02-26 10:01
- Goal: First end-to-end BC/ACT training+evaluation pipeline run on same expert replay data.
- Command:
  - `python bc_act_compare.py --max-trajs 50 --bc-epochs 30 --act-epochs 45 --chunk-len 10 --eval-episodes 30 --rollout-steps 180`
- Key Outputs:
  - (failed before artifact write)
- Result:
  - Failed at video saving step: `TypeError: can't convert cuda:0 device type tensor to numpy`
- Decision/Next:
  - Fixed by converting rendered frames to CPU numpy (`render_to_uint8`) before `imageio.mimsave`.

---

## Run 2026-02-26 10:05

- Date/Time: 2026-02-26 10:05
- Goal: Re-run BC/ACT compare after video-saving fix and rollout-step fix.
- Command:
  - `python bc_act_compare.py --max-trajs 50 --bc-epochs 30 --act-epochs 60 --chunk-len 10 --eval-episodes 20 --rollout-steps 180`
- Key Outputs:
  - `bc_act_compare_20260226_100513_summary.json`
  - `bc_act_compare_20260226_100513_compare.png`
  - `bc_act_compare_20260226_100513_bc.mp4`
  - `bc_act_compare_20260226_100513_act.mp4`
- Result:
  - Expert replay success: `100%`
  - BC success: `0/20 = 0%`
  - ACT success: `0/20 = 0%`
- Decision/Next:
  - Pipeline is stable and reproducible, but policy quality is insufficient.
  - Next improvement options: larger replay dataset (>=500 traj), alternate control mode (`pd_ee_delta_pose`), and stronger ACT architecture/settings.

---
## Run 2026-02-26 10:15

- Date/Time: 2026-02-26 10:15
- Goal: Add robot/gripper/object state-curve diagnostics and inspect BC/ACT failure mode.
- Command:
  - `python bc_act_compare.py --max-trajs 50 --bc-epochs 12 --act-epochs 20 --chunk-len 10 --eval-episodes 8 --rollout-steps 180`
- Key Outputs:
  - `bc_act_compare_20260226_101550_summary.json`
  - `bc_act_compare_20260226_101550_bc_state_curves.png`
  - `bc_act_compare_20260226_101550_act_state_curves.png`
- Result:
  - BC success: `0/8 = 0%`
  - ACT success: `0/8 = 0%`
  - Both fail at grasp stage (no `is_cubeA_grasped` activation in first eval episode).
- Decision/Next:
  - Compare against expert state curves and treat "reach+grasp" as first optimization target.

---

## Run 2026-02-26 10:18

- Date/Time: 2026-02-26 10:18
- Goal: Build expert state-curve reference for seed=0.
- Command:
  - (inline python) replay `traj_0` actions with `obs_mode=state_dict` and plot state curves.
- Key Outputs:
  - `expert_seed0_state_curves.png`
- Result:
  - Expert shows successful grasp (`is_cubeA_grasped=1`) then stacking (`is_cubeA_on_cubeB=1`) and final success.
- Decision/Next:
  - Use expert curve as target profile to tune BC/ACT policy behavior.

---
## Run 2026-02-26 10:47

- Date/Time: 2026-02-26 10:47
- Goal: Provide a stable stacking baseline via expert replay.
- Command:
  - `python expert_replay_policy.py --episodes 20 --seed-start 0 --save-video`
- Key Outputs:
  - `expert_replay_20260226_104706_summary.json`
  - `expert_replay_20260226_104706_ep0.mp4`
- Result:
  - Success `20/20 = 100%` on demo seeds.
- Decision/Next:
  - Use this as a guaranteed-stable baseline while iterating on BC/ACT.

---

---

## Run 2026-02-26 11:06

- Date/Time: 2026-02-26 11:06
- Goal: Reference LeRobot ACT implementation and test ACT-style policy on StackCube demos.
- Command:
  - `python act_lerobot_stackcube.py --max-trajs 300 --epochs 20 --chunk-size 20 --control-mode pd_ee_delta_pose --obs-mode state`
- Key Outputs:
  - `act_lerobot_20260226_110636_summary.json`
  - `act_lerobot_20260226_110636_act.mp4`
  - `act_lerobot_20260226_110636_state_curves.png`
- Result:
  - ACT (state-only, LeRobot-style) success `0/20 = 0%`.

---

## Run 2026-02-26 11:10

- Date/Time: 2026-02-26 11:10
- Goal: ACT with longer chunk + time feature.
- Command:
  - `python act_lerobot_stackcube.py --max-trajs 300 --epochs 20 --chunk-size 50 --n-action-steps 25 --no-temporal-ensemble --no-vae --add-time --control-mode pd_ee_delta_pose --obs-mode state`
- Key Outputs:
  - `act_lerobot_20260226_111013_summary.json`
  - `act_lerobot_20260226_111013_act.mp4`
  - `act_lerobot_20260226_111013_state_curves.png`
- Result:
  - ACT success `0/20 = 0%`.

---
## Run 2026-02-26 12:08

- Date/Time: 2026-02-26 12:08
- Goal: Train RNN BC (GRU) on heuristic dataset and evaluate.
- Command:
  - `python rnn_bc_simple.py --dataset-npz stackcube_heuristic_20260226_114448_dataset.npz --epochs 60 --batch-size 256 --hidden-size 256 --num-layers 2 --seed 0 --eval-episodes 100 --save-video`
- Key Outputs:
  - `rnn_bc_simple_20260226_120837_summary.json`
  - `rnn_bc_simple_20260226_120837_state_curves.png`
  - `rnn_bc_simple_20260226_120837_ep0.mp4`
- Result:
  - BC success `86/100 = 86%`.
- Decision/Next:
  - Try larger dataset and longer sequence length.

---
## Run 2026-02-26 12:15

- Date/Time: 2026-02-26 12:15
- Goal: Generate larger heuristic dataset.
- Command:
  - `python stackcube_heuristic_policy.py --eval-episodes 500 --save-npz`
- Key Outputs:
  - `stackcube_heuristic_20260226_121531_summary.json`
  - `stackcube_heuristic_20260226_121531_state_curves.png`
  - `stackcube_heuristic_20260226_121531_dataset.npz`
- Result:
  - Heuristic success `491/500 = 98.2%`.
- Decision/Next:
  - Add success-only dataset option and retry BC.

---
## Run 2026-02-26 12:17

- Date/Time: 2026-02-26 12:17
- Goal: Generate success-only heuristic dataset.
- Command:
  - `python stackcube_heuristic_policy.py --eval-episodes 500 --save-npz --success-only`
- Key Outputs:
  - `stackcube_heuristic_20260226_121754_summary.json`
  - `stackcube_heuristic_20260226_121754_state_curves.png`
  - `stackcube_heuristic_20260226_121754_dataset.npz`
- Result:
  - Heuristic success `491/500 = 98.2%` (dataset saved only for successful episodes).
- Decision/Next:
  - Train BC on success-only dataset.

---
## Run 2026-02-26 12:19

- Date/Time: 2026-02-26 12:19
- Goal: RNN BC with longer sequence length.
- Command:
  - `python rnn_bc_simple.py --dataset-npz stackcube_heuristic_20260226_121754_dataset.npz --seq-len 30 --epochs 60 --batch-size 256 --hidden-size 256 --num-layers 2 --seed 0 --eval-episodes 100 --save-video`
- Key Outputs:
  - `rnn_bc_simple_20260226_121949_summary.json`
  - `rnn_bc_simple_20260226_121949_state_curves.png`
  - `rnn_bc_simple_20260226_121949_ep0.mp4`
- Result:
  - BC success `45/100 = 45%`.
- Decision/Next:
  - Revert sequence length; test dropout change.

---
## Run 2026-02-26 12:26

- Date/Time: 2026-02-26 12:26
- Goal: RNN BC with dropout=0.0.
- Command:
  - `python rnn_bc_simple.py --dataset-npz stackcube_heuristic_20260226_121754_dataset.npz --epochs 80 --batch-size 256 --hidden-size 256 --num-layers 2 --dropout 0.0 --seed 0 --eval-episodes 100 --save-video`
- Key Outputs:
  - `rnn_bc_simple_20260226_122638_summary.json`
  - `rnn_bc_simple_20260226_122638_state_curves.png`
  - `rnn_bc_simple_20260226_122638_ep0.mp4`
- Result:
  - BC success `63/100 = 63%`.
- Decision/Next:
  - Try non-recurrent MLP BC as a control.

---
## Run 2026-02-26 12:35

- Date/Time: 2026-02-26 12:35
- Goal: MLP BC baseline (no recurrence).
- Command:
  - `python mlp_bc_stackcube.py --dataset-npz stackcube_heuristic_20260226_121754_dataset.npz --epochs 80 --batch-size 1024 --hidden-sizes 256,256,256 --seed 0 --eval-episodes 100 --save-video`
- Key Outputs:
  - `mlp_bc_20260226_123513_summary.json`
  - `mlp_bc_20260226_123513_state_curves.png`
  - `mlp_bc_20260226_123513_ep0.mp4`
- Result:
  - BC success `7/100 = 7%`.
- Decision/Next:
  - MLP insufficient; return to sequence models or ACT.

---

## Run 2026-02-26 11:24

- Date/Time: 2026-02-26 11:24
- Goal: Fix gripper mapping and re-run ACT with time feature.
- Command:
  - `python act_lerobot_stackcube.py --max-trajs 300 --epochs 20 --chunk-size 50 --n-action-steps 25 --no-temporal-ensemble --no-vae --add-time --control-mode pd_ee_delta_pose --obs-mode state`
- Key Outputs:
  - `act_lerobot_20260226_111242_summary.json`
  - `act_lerobot_20260226_111242_act.mp4`
  - `act_lerobot_20260226_111242_state_curves.png`
- Result:
  - ACT success `0/20 = 0%`.

---

## Run 2026-02-26 11:28

- Date/Time: 2026-02-26 11:28
- Goal: Stable stacking baseline with heuristic policy (no expert demos).
- Command:
  - `python stackcube_heuristic_policy.py --eval-episodes 20 --save-video --save-npz`
- Key Outputs:
  - `stackcube_heuristic_20260226_112804_summary.json`
  - `stackcube_heuristic_20260226_112804_state_curves.png`
  - `stackcube_heuristic_20260226_112804_ep0.mp4`
  - `stackcube_heuristic_20260226_112804_dataset.npz`
- Result:
  - Heuristic success `20/20 = 100%`.
- Decision/Next:
  - Use this dataset to train ACT/BC; expand dataset size if needed.

---

## Run 2026-02-26 11:28

- Date/Time: 2026-02-26 11:28
- Goal: Train ACT on heuristic-generated dataset.
- Command:
  - `python act_lerobot_stackcube.py --dataset-npz stackcube_heuristic_20260226_112804_dataset.npz --obs-mode state_dict --control-mode pd_ee_delta_pose --epochs 30 --chunk-size 20 --n-action-steps 1 --no-temporal-ensemble --no-vae --add-time`
- Key Outputs:
  - `act_lerobot_20260226_112821_summary.json`
  - `act_lerobot_20260226_112821_act.mp4`
  - `act_lerobot_20260226_112821_state_curves.png`
- Result:
  - ACT success `0/20 = 0%`.

---

## Run 2026-02-26 11:31

- Date/Time: 2026-02-26 11:31
- Goal: ACT on heuristic dataset with gripper heuristic at inference.
- Command:
  - `python act_lerobot_stackcube.py --dataset-npz stackcube_heuristic_20260226_112804_dataset.npz --obs-mode state_dict --control-mode pd_ee_delta_pose --epochs 30 --chunk-size 20 --n-action-steps 1 --no-temporal-ensemble --no-vae --add-time --use-gripper-heuristic`
- Key Outputs:
  - `act_lerobot_20260226_113135_summary.json`
  - `act_lerobot_20260226_113135_act.mp4`
  - `act_lerobot_20260226_113135_state_curves.png`
- Result:
  - ACT success `0/20 = 0%`.
