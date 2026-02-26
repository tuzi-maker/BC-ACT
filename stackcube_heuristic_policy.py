#!/usr/bin/env python3
import argparse
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import gymnasium as gym
import imageio.v2 as imageio
import mani_skill.envs  # noqa: F401
import numpy as np
import torch


def render_to_uint8(frame):
    if torch.is_tensor(frame):
        arr = frame.detach().cpu().numpy()
    else:
        arr = np.asarray(frame)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def clip_action(action: np.ndarray, action_space: gym.Space) -> np.ndarray:
    if not isinstance(action_space, gym.spaces.Box):
        return action
    low = np.where(np.isfinite(action_space.low), action_space.low, -1e9)
    high = np.where(np.isfinite(action_space.high), action_space.high, 1e9)
    return np.clip(action, low, high)


def to_numpy_1d(x):
    if torch.is_tensor(x):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    return arr.reshape(-1)


def obs_to_flat(obs, obs_space):
    if isinstance(obs, dict):
        from gymnasium.spaces.utils import flatten

        return flatten(obs_space, obs).astype(np.float32).reshape(-1)
    if torch.is_tensor(obs):
        return obs.detach().cpu().numpy().astype(np.float32).reshape(-1)
    return np.asarray(obs, dtype=np.float32).reshape(-1)


def extract_success(info: Dict) -> bool:
    if "success" not in info:
        return False
    s = info["success"]
    if isinstance(s, (bool, np.bool_)):
        return bool(s)
    s = np.asarray(s).reshape(-1)
    if s.size == 0:
        return False
    return bool(s[0])


def read_state_metrics(obs, info):
    row = {
        "tcp_z": np.nan,
        "cubeA_z": np.nan,
        "cubeB_z": np.nan,
        "gripper_qpos_mean": np.nan,
        "is_cubeA_grasped": float(bool(info.get("is_cubeA_grasped", False))),
        "is_cubeA_on_cubeB": float(bool(info.get("is_cubeA_on_cubeB", False))),
        "success": float(bool(extract_success(info))),
    }
    if not isinstance(obs, dict):
        return row

    extra = obs.get("extra", {})
    agent = obs.get("agent", {})
    if isinstance(extra, dict):
        if "tcp_pose" in extra:
            row["tcp_z"] = float(to_numpy_1d(extra["tcp_pose"])[2])
        if "cubeA_pose" in extra:
            row["cubeA_z"] = float(to_numpy_1d(extra["cubeA_pose"])[2])
        if "cubeB_pose" in extra:
            row["cubeB_z"] = float(to_numpy_1d(extra["cubeB_pose"])[2])
    if isinstance(agent, dict) and "qpos" in agent:
        qpos = to_numpy_1d(agent["qpos"])
        if qpos.size >= 2:
            row["gripper_qpos_mean"] = float(np.mean(qpos[-2:]))
    return row


@dataclass
class Config:
    env_id: str = "StackCube-v1"
    control_mode: str = "pd_ee_delta_pose"
    obs_mode: str = "state_dict"
    max_episode_steps: int = 220
    eval_episodes: int = 50
    eval_seed_start: int = 0
    fps: int = 20


class HeuristicPolicy:
    def __init__(self):
        self.phase = 0
        self.hold = 0
        self.grasp_hold = 0

    def reset(self):
        self.phase = 0
        self.hold = 0
        self.grasp_hold = 0

    def act(self, obs, info) -> np.ndarray:
        extra = obs["extra"]
        tcp = np.asarray(extra["tcp_pose"]).reshape(-1)
        cubeA = np.asarray(extra["cubeA_pose"]).reshape(-1)
        cubeB = np.asarray(extra["cubeB_pose"]).reshape(-1)
        tcp_to_cubeB = np.asarray(extra["tcp_to_cubeB_pos"]).reshape(-1)
        cubeA_to_cubeB = np.asarray(extra["cubeA_to_cubeB_pos"]).reshape(-1)

        tcp_pos = tcp[:3]
        cubeA_pos = cubeA[:3]
        cubeB_pos = cubeB[:3]

        grasped = bool(info.get("is_cubeA_grasped", False))
        oncube = bool(info.get("is_cubeA_on_cubeB", False))

        action = np.zeros(7, dtype=np.float32)
        gain = 5.0
        z_up = 0.12

        # If we lost grasp after lifting, re-approach cubeA.
        if self.phase >= 3 and not grasped:
            self.phase = 1
            self.grasp_hold = 0

        if self.phase == 0:
            target = cubeA_pos + np.array([0, 0, 0.08], dtype=np.float32)
            delta = (target - tcp_pos) * gain
            action[:3] = delta
            action[-1] = 1.0
            if np.linalg.norm(target - tcp_pos) < 0.01:
                self.phase = 1
        elif self.phase == 1:
            target = cubeA_pos + np.array([0, 0, 0.02], dtype=np.float32)
            delta = (target - tcp_pos) * gain
            action[:3] = delta
            action[-1] = 1.0
            if np.linalg.norm(delta) < 0.01:
                self.phase = 2
        elif self.phase == 2:
            action[-1] = -1.0
            action[2] = -0.2  # small downward pressure
            if grasped:
                self.grasp_hold += 1
                if self.grasp_hold >= 6:
                    self.phase = 3
            else:
                self.grasp_hold = 0
        elif self.phase == 3:
            target = np.array([tcp_pos[0], tcp_pos[1], cubeB_pos[2] + z_up], dtype=np.float32)
            delta = (target - tcp_pos) * gain
            action[:3] = delta
            action[-1] = -1.0
            if tcp_pos[2] > cubeB_pos[2] + z_up - 0.01:
                self.phase = 4
        elif self.phase == 4:
            target = cubeB_pos + np.array([0, 0, z_up], dtype=np.float32)
            delta = (target - tcp_pos) * gain
            action[:2] = delta[:2]
            action[2] = 0
            action[-1] = -1.0
            if np.linalg.norm((target - tcp_pos)[:2]) < 0.008:
                self.phase = 5
        elif self.phase == 5:
            target_z = cubeB_pos[2] + 0.04
            action[0] = tcp_to_cubeB[0] * gain
            action[1] = tcp_to_cubeB[1] * gain
            action[2] = (target_z - tcp_pos[2]) * gain
            action[-1] = -1.0
            if oncube or (
                np.linalg.norm(cubeA_to_cubeB[:2]) < 0.01
                and abs(abs(cubeA_to_cubeB[2]) - 0.04) < 0.01
            ):
                self.hold += 1
                if self.hold >= 5:
                    self.phase = 6
        elif self.phase == 6:
            action[-1] = 1.0
            self.phase = 7
        elif self.phase == 7:
            target = cubeB_pos + np.array([0, 0, 0.12], dtype=np.float32)
            delta = (target - tcp_pos) * gain
            action[:3] = delta
            action[-1] = 1.0
        return action


def summarize(rows: List[Dict]):
    succ_any = np.array([1.0 if r["success_any"] else 0.0 for r in rows], dtype=np.float32)
    succ_last = np.array([1.0 if r["success_last"] else 0.0 for r in rows], dtype=np.float32)
    steps = np.array([r["steps"] for r in rows], dtype=np.float32)
    return {
        "episodes": int(len(rows)),
        "success_any_count": int(succ_any.sum()),
        "success_last_count": int(succ_last.sum()),
        "success_any_rate": float(succ_any.mean()) if len(succ_any) else 0.0,
        "success_last_rate": float(succ_last.mean()) if len(succ_last) else 0.0,
        "mean_steps": float(steps.mean()) if len(steps) else 0.0,
    }


def save_state_curve_png(rows: List[Dict], out_png: Path, title: str):
    import matplotlib.pyplot as plt

    if len(rows) == 0 or "curve" not in rows[0] or len(rows[0]["curve"]) == 0:
        return None

    c = rows[0]["curve"]
    x = np.arange(len(c))
    tcp_z = np.array([r["tcp_z"] for r in c], dtype=np.float32)
    cubeA_z = np.array([r["cubeA_z"] for r in c], dtype=np.float32)
    cubeB_z = np.array([r["cubeB_z"] for r in c], dtype=np.float32)
    grip = np.array([r["gripper_qpos_mean"] for r in c], dtype=np.float32)
    grasped = np.array([r["is_cubeA_grasped"] for r in c], dtype=np.float32)
    oncube = np.array([r["is_cubeA_on_cubeB"] for r in c], dtype=np.float32)
    succ = np.array([r["success"] for r in c], dtype=np.float32)

    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(x, tcp_z, label="tcp_z")
    ax[0].plot(x, cubeA_z, label="cubeA_z")
    ax[0].plot(x, cubeB_z, label="cubeB_z")
    ax[0].set_ylabel("z")
    ax[0].set_title(title)
    ax[0].legend(loc="best")
    ax[0].grid(alpha=0.3)

    ax[1].plot(x, grip, label="gripper_qpos_mean")
    ax[1].set_ylabel("gripper")
    ax[1].legend(loc="best")
    ax[1].grid(alpha=0.3)

    ax[2].plot(x, grasped, label="is_cubeA_grasped")
    ax[2].plot(x, oncube, label="is_cubeA_on_cubeB")
    ax[2].plot(x, succ, label="success")
    ax[2].set_ylabel("flags")
    ax[2].set_xlabel("step")
    ax[2].set_ylim(-0.1, 1.1)
    ax[2].legend(loc="best")
    ax[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def run_episode(env, policy, seed: int, max_steps: int, save_video_path: Optional[Path]):
    obs, info = env.reset(seed=seed)
    policy.reset()

    frames = []
    if save_video_path is not None:
        frames.append(render_to_uint8(env.render()))

    success_any = False
    success_last = False
    steps = 0
    curve = []

    obs_buf = []
    act_buf = []

    for t in range(max_steps):
        obs_flat = obs_to_flat(obs, env.observation_space)
        action = policy.act(obs, info)
        action = clip_action(action, env.action_space)

        obs_buf.append(obs_flat)
        act_buf.append(action)

        obs, _, terminated, truncated, info = env.step(action)
        success_step = extract_success(info)
        success_any = success_any or success_step
        success_last = success_step
        steps = t + 1
        curve.append(read_state_metrics(obs, info))

        if save_video_path is not None:
            frames.append(render_to_uint8(env.render()))

        if terminated or truncated:
            break

    if save_video_path is not None and len(frames) > 0:
        imageio.mimsave(save_video_path, frames, fps=20)

    return {
        "seed": seed,
        "steps": steps,
        "success_any": bool(success_any),
        "success_last": bool(success_last),
        "curve": curve,
        "obs": np.asarray(obs_buf, dtype=np.float32),
        "actions": np.asarray(act_buf, dtype=np.float32),
    }


def main():
    p = argparse.ArgumentParser(description="Heuristic policy baseline for StackCube and dataset collection.")
    p.add_argument("--control-mode", type=str, default=Config.control_mode)
    p.add_argument("--obs-mode", type=str, default=Config.obs_mode)
    p.add_argument("--eval-episodes", type=int, default=Config.eval_episodes)
    p.add_argument("--eval-seed-start", type=int, default=Config.eval_seed_start)
    p.add_argument("--max-episode-steps", type=int, default=Config.max_episode_steps)
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--save-npz", action="store_true")
    p.add_argument("--success-only", action="store_true", help="only store successful episodes in dataset")
    args = p.parse_args()

    cfg = Config(
        control_mode=args.control_mode,
        obs_mode=args.obs_mode,
        eval_episodes=args.eval_episodes,
        eval_seed_start=args.eval_seed_start,
        max_episode_steps=args.max_episode_steps,
    )

    env = gym.make(
        cfg.env_id,
        obs_mode=cfg.obs_mode,
        control_mode=cfg.control_mode,
        render_mode="rgb_array",
        max_episode_steps=cfg.max_episode_steps,
    )

    policy = HeuristicPolicy()

    run_tag = f"stackcube_heuristic_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    rows = []

    obs_all = []
    act_all = []
    episode_ends = []

    video_path = Path(f"{run_tag}_ep0.mp4") if args.save_video else None

    for i in range(cfg.eval_episodes):
        seed = cfg.eval_seed_start + i
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  eval {i + 1}/{cfg.eval_episodes} (seed={seed})")
        row = run_episode(env, policy, seed, cfg.max_episode_steps, video_path if i == 0 else None)
        rows.append(row)

        if args.save_npz:
            if (not args.success_only) or row["success_last"]:
                obs_all.append(row["obs"])
                act_all.append(row["actions"])
                total = sum(len(x) for x in act_all)
                episode_ends.append(total)

    env.close()

    summary = summarize(rows)
    curve_png = save_state_curve_png(
        rows,
        Path(f"{run_tag}_state_curves.png"),
        f"Heuristic State Curves ({run_tag}, seed={cfg.eval_seed_start})",
    )
    out_json = Path(f"{run_tag}_summary.json")

    report = {
        "run_tag": run_tag,
        "config": cfg.__dict__,
        "summary": summary,
        "video": str(video_path) if video_path is not None else None,
        "state_curves_png": str(curve_png) if curve_png is not None else None,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    dataset_path = None
    if args.save_npz:
        obs_cat = np.concatenate(obs_all, axis=0) if obs_all else np.zeros((0,))
        act_cat = np.concatenate(act_all, axis=0) if act_all else np.zeros((0,))
        dataset_path = Path(f"{run_tag}_dataset.npz")
        np.savez_compressed(dataset_path, obs=obs_cat, actions=act_cat, episode_ends=np.asarray(episode_ends))

    print("\n=== Heuristic Result ===")
    print(
        f"Success rate (last): {summary['success_last_rate'] * 100.0:.2f}% ({summary['success_last_count']}/{summary['episodes']})"
    )
    print(f"Mean steps          : {summary['mean_steps']:.2f}")
    print(f"Artifacts           : {out_json}, {curve_png}, {video_path}")
    if dataset_path is not None:
        print(f"Dataset             : {dataset_path}")


if __name__ == "__main__":
    main()
