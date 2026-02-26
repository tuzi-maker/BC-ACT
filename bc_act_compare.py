#!/usr/bin/env python3
import argparse
import datetime as dt
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import gymnasium as gym
import h5py
import imageio.v2 as imageio
import mani_skill.envs  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
from gymnasium.spaces.utils import flatten
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clip_action(action: np.ndarray, action_space: gym.Space) -> np.ndarray:
    if not isinstance(action_space, gym.spaces.Box):
        return action
    low = np.where(np.isfinite(action_space.low), action_space.low, -1e9)
    high = np.where(np.isfinite(action_space.high), action_space.high, 1e9)
    return np.clip(action, low, high)


def read_obs_group_at_t(obs_group: h5py.Group, t: int):
    out = {}
    for k, v in obs_group.items():
        if isinstance(v, h5py.Dataset):
            out[k] = v[t]
        else:
            out[k] = read_obs_group_at_t(v, t)
    return out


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


def to_numpy_1d(x):
    if torch.is_tensor(x):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    return arr.reshape(-1)


def obs_to_flat(obs, obs_space):
    if isinstance(obs, dict):
        return flatten(obs_space, obs).astype(np.float32).reshape(-1)
    if torch.is_tensor(obs):
        return obs.detach().cpu().numpy().astype(np.float32).reshape(-1)
    return np.asarray(obs, dtype=np.float32).reshape(-1)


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


def apply_gripper_discrete(act: np.ndarray) -> np.ndarray:
    # Force last action dim to {-1, 1} based on sign.
    out = act.copy()
    out[-1] = 1.0 if out[-1] >= 0.0 else -1.0
    return out


def heuristic_gripper_from_obs(obs) -> float:
    # Simple rule: close when TCP is near cubeA; open when cubeA is aligned above cubeB.
    if not isinstance(obs, dict):
        return None
    extra = obs.get("extra", {})
    if not isinstance(extra, dict):
        return None
    if "tcp_to_cubeA_pos" not in extra or "cubeA_to_cubeB_pos" not in extra:
        return None
    tcp_to_cube = to_numpy_1d(extra["tcp_to_cubeA_pos"])
    cubeA_to_cubeB = to_numpy_1d(extra["cubeA_to_cubeB_pos"])
    d_tcp = float(np.linalg.norm(tcp_to_cube))
    d_xy = float(np.linalg.norm(cubeA_to_cubeB[:2]))
    dz = float(cubeA_to_cubeB[2])

    # thresholds tuned for Panda stackcube
    if d_tcp < 0.035:
        return -1.0  # close
    if dz > 0.03 and d_xy < 0.03:
        return 1.0  # open
    return 1.0  # default open


@dataclass
class Config:
    env_id: str = "StackCube-v1"
    control_mode: str = "pd_joint_pos"
    obs_mode: str = "state_dict"

    traj_path: str = os.path.expanduser(
        "~/.maniskill/demos/StackCube-v1/motionplanning/trajectory.state.pd_joint_pos.physx_cpu.h5"
    )
    max_trajs: int = 50

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    batch_size: int = 512

    bc_epochs: int = 40
    bc_lr: float = 3e-4

    act_epochs: int = 60
    act_lr: float = 2e-4
    chunk_len: int = 10
    act_decay: float = 0.7

    eval_episodes: int = 30
    eval_seed_start: int = 0
    rollout_steps: int = 180
    fps: int = 20
    gripper_discrete: bool = True
    gripper_heuristic: bool = False


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def load_demo_samples(cfg: Config):
    path = Path(cfg.traj_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"trajectory not found: {path}")

    # For obs-group compatibility only.
    env_for_flatten = gym.make(cfg.env_id, obs_mode=cfg.obs_mode, control_mode=cfg.control_mode)

    bc_obs, bc_act = [], []
    act_obs, act_chunk = [], []
    k = cfg.chunk_len

    with h5py.File(path, "r") as f:
        traj_keys = [k0 for k0 in f.keys() if k0.startswith("traj_")]
        traj_keys = sorted(traj_keys, key=lambda x: int(x.split("_")[-1]))
        traj_keys = traj_keys[: cfg.max_trajs]
        if len(traj_keys) == 0:
            raise RuntimeError("no trajectories found")

        for tk in traj_keys:
            grp = f[tk]
            actions = grp["actions"][:].astype(np.float32)
            T = int(actions.shape[0])
            obs_data = grp["obs"]

            if isinstance(obs_data, h5py.Dataset):
                obs_all = obs_data[:]
                if len(obs_all.shape) != 2:
                    raise ValueError(f"obs dataset shape unexpected: {obs_all.shape}")
                if obs_all.shape[0] >= T + 1:
                    obs_seq = obs_all[:T]
                else:
                    obs_seq = obs_all[:T]

                for t in range(T):
                    bc_obs.append(obs_seq[t])
                    bc_act.append(actions[t])
                    if t + k <= T:
                        act_obs.append(obs_seq[t])
                        act_chunk.append(actions[t : t + k].reshape(-1))

            else:
                # Group obs case (dict), flatten by env observation_space
                for t in range(T):
                    obs_t = read_obs_group_at_t(obs_data, t)
                    flat_obs = flatten(env_for_flatten.observation_space, obs_t).astype(np.float32)
                    bc_obs.append(flat_obs)
                    bc_act.append(actions[t])
                    if t + k <= T:
                        act_obs.append(flat_obs)
                        act_chunk.append(actions[t : t + k].reshape(-1))

    env_for_flatten.close()

    bc_obs = np.asarray(bc_obs, dtype=np.float32)
    bc_act = np.asarray(bc_act, dtype=np.float32)
    act_obs = np.asarray(act_obs, dtype=np.float32)
    act_chunk = np.asarray(act_chunk, dtype=np.float32)

    if len(bc_obs) == 0 or len(act_obs) == 0:
        raise RuntimeError("empty dataset after parsing trajectories")

    stats = {
        "obs_mean": bc_obs.mean(axis=0, keepdims=True),
        "obs_std": bc_obs.std(axis=0, keepdims=True) + 1e-6,
        "act_mean": bc_act.mean(axis=0, keepdims=True),
        "act_std": bc_act.std(axis=0, keepdims=True) + 1e-6,
    }

    # Normalize inputs/targets.
    bc_x = (bc_obs - stats["obs_mean"]) / stats["obs_std"]
    bc_y = (bc_act - stats["act_mean"]) / stats["act_std"]

    act_x = (act_obs - stats["obs_mean"]) / stats["obs_std"]
    act_y = act_chunk.reshape(len(act_chunk), cfg.chunk_len, -1)
    act_y = (act_y - stats["act_mean"]) / stats["act_std"]
    act_y = act_y.reshape(len(act_chunk), -1)

    return bc_x, bc_y, act_x, act_y, stats


def train_model(model: nn.Module, ds: Dataset, epochs: int, lr: float, device: str, batch_size: int):
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    model.to(device)

    for e in range(epochs):
        model.train()
        batch_losses = []
        for x, y in dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model(x)
            loss = ((pred - y) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            batch_losses.append(float(loss.item()))
        losses.append(float(np.mean(batch_losses)))
        print(f"  epoch {e + 1:03d}/{epochs} loss={losses[-1]:.6f}")
    return losses


@torch.no_grad()
def rollout_bc(cfg: Config, model: nn.Module, stats: Dict[str, np.ndarray], seed: int, save_video_path: Path = None):
    env = gym.make(
        cfg.env_id,
        obs_mode=cfg.obs_mode,
        control_mode=cfg.control_mode,
        render_mode="rgb_array",
        max_episode_steps=cfg.rollout_steps,
    )
    obs, _ = env.reset(seed=seed)
    frames = []
    if save_video_path is not None:
        frames.append(render_to_uint8(env.render()))

    success_any = False
    success_last = False
    steps = 0
    curve = []

    ema = None
    for t in range(cfg.rollout_steps):
        obs_np = obs_to_flat(obs, env.observation_space)
        obs_n = (obs_np[None, :] - stats["obs_mean"]) / stats["obs_std"]
        x = torch.from_numpy(obs_n).float().to(cfg.device)
        pred_n = model(x).cpu().numpy()[0]
        act = pred_n * stats["act_std"][0] + stats["act_mean"][0]

        # Small smoothing for stability.
        if ema is None:
            ema = act
        else:
            ema = 0.3 * ema + 0.7 * act
        act = clip_action(ema, env.action_space)
        if cfg.gripper_heuristic:
            g = heuristic_gripper_from_obs(obs)
            if g is not None:
                act[-1] = g
        elif cfg.gripper_discrete:
            act = apply_gripper_discrete(act)

        obs, _, terminated, truncated, info = env.step(act)
        success_step = extract_success(info)
        success_any = success_any or success_step
        success_last = success_step
        steps = t + 1
        curve.append(read_state_metrics(obs, info))

        if save_video_path is not None:
            frames.append(render_to_uint8(env.render()))

        if terminated or truncated:
            break

    env.close()

    if save_video_path is not None and len(frames) > 0:
        imageio.mimsave(save_video_path, frames, fps=cfg.fps)

    return {
        "seed": seed,
        "steps": steps,
        "success_any": bool(success_any),
        "success_last": bool(success_last),
        "curve": curve,
    }


@torch.no_grad()
def rollout_act(cfg: Config, model: nn.Module, stats: Dict[str, np.ndarray], seed: int, save_video_path: Path = None):
    env = gym.make(
        cfg.env_id,
        obs_mode=cfg.obs_mode,
        control_mode=cfg.control_mode,
        render_mode="rgb_array",
        max_episode_steps=cfg.rollout_steps,
    )
    obs, _ = env.reset(seed=seed)
    frames = []
    if save_video_path is not None:
        frames.append(render_to_uint8(env.render()))

    success_any = False
    success_last = False
    steps = 0
    curve = []

    chunk_hist: List[Tuple[int, np.ndarray]] = []
    ema = None
    act_dim = int(np.prod(env.action_space.shape))

    for t in range(cfg.rollout_steps):
        obs_np = obs_to_flat(obs, env.observation_space)
        obs_n = (obs_np[None, :] - stats["obs_mean"]) / stats["obs_std"]
        x = torch.from_numpy(obs_n).float().to(cfg.device)
        pred_n = model(x).cpu().numpy()[0]
        chunk_n = pred_n.reshape(cfg.chunk_len, act_dim)
        chunk = chunk_n * stats["act_std"][0] + stats["act_mean"][0]
        chunk_hist.append((t, chunk))

        # Temporal ensemble.
        cands = []
        weights = []
        for st, ch in chunk_hist:
            d = t - st
            if 0 <= d < cfg.chunk_len:
                cands.append(ch[d])
                weights.append(cfg.act_decay ** d)
        if len(cands) == 0:
            act = chunk[0]
        else:
            cands = np.stack(cands, axis=0)
            w = np.asarray(weights, dtype=np.float32)
            w = w / (w.sum() + 1e-8)
            act = (cands * w[:, None]).sum(axis=0)

        if ema is None:
            ema = act
        else:
            ema = 0.25 * ema + 0.75 * act
        act = clip_action(ema, env.action_space)
        if cfg.gripper_heuristic:
            g = heuristic_gripper_from_obs(obs)
            if g is not None:
                act[-1] = g
        elif cfg.gripper_discrete:
            act = apply_gripper_discrete(act)

        obs, _, terminated, truncated, info = env.step(act)
        success_step = extract_success(info)
        success_any = success_any or success_step
        success_last = success_step
        steps = t + 1
        curve.append(read_state_metrics(obs, info))

        if save_video_path is not None:
            frames.append(render_to_uint8(env.render()))

        if terminated or truncated:
            break

    env.close()

    if save_video_path is not None and len(frames) > 0:
        imageio.mimsave(save_video_path, frames, fps=cfg.fps)

    return {
        "seed": seed,
        "steps": steps,
        "success_any": bool(success_any),
        "success_last": bool(success_last),
        "curve": curve,
    }


def evaluate(cfg: Config, bc_model: nn.Module, act_model: nn.Module, stats: Dict[str, np.ndarray], run_tag: str):
    bc_rows = []
    act_rows = []
    bc_video = Path(f"{run_tag}_bc.mp4")
    act_video = Path(f"{run_tag}_act.mp4")

    for i in range(cfg.eval_episodes):
        seed = cfg.eval_seed_start + i
        if (i + 1) % 5 == 0 or i == 0:
            print(f"  eval {i + 1}/{cfg.eval_episodes} (seed={seed})")
        bc_rows.append(
            rollout_bc(
                cfg,
                bc_model,
                stats,
                seed,
                save_video_path=bc_video if i == 0 else None,
            )
        )
        act_rows.append(
            rollout_act(
                cfg,
                act_model,
                stats,
                seed,
                save_video_path=act_video if i == 0 else None,
            )
        )

    return bc_rows, act_rows, bc_video, act_video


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


def read_latest_expert_rate() -> float:
    cands = sorted(Path(".").glob("rollout_stackcube_baseline_*_summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        return float("nan")
    with open(cands[0], "r", encoding="utf-8") as f:
        d = json.load(f)
    s = d.get("summary", {})
    if "cli_success_rate" in s:
        return float(s["cli_success_rate"])
    return float(s.get("success_last_rate", float("nan")))


def save_compare_png(run_tag: str, bc_losses: List[float], act_losses: List[float], expert_rate: float, bc_rows: List[Dict], act_rows: List[Dict]):
    import matplotlib.pyplot as plt

    bc_s = summarize(bc_rows)
    act_s = summarize(act_rows)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    ax[0, 0].plot(bc_losses, label="BC train loss")
    ax[0, 0].plot(act_losses, label="ACT train loss")
    ax[0, 0].set_title("Train Loss")
    ax[0, 0].set_xlabel("Epoch")
    ax[0, 0].grid(alpha=0.3)
    ax[0, 0].legend()

    labels = ["Expert", "BC", "ACT"]
    vals = [expert_rate * 100.0 if np.isfinite(expert_rate) else np.nan, bc_s["success_last_rate"] * 100.0, act_s["success_last_rate"] * 100.0]
    ax[0, 1].bar(labels, vals)
    ax[0, 1].set_title("Success Rate (last step)")
    ax[0, 1].set_ylabel("%")
    ax[0, 1].set_ylim(0, 105)
    ax[0, 1].grid(axis="y", alpha=0.3)

    bc_steps = [r["steps"] for r in bc_rows]
    act_steps = [r["steps"] for r in act_rows]
    bins = min(20, max(5, len(bc_steps) // 2))
    ax[1, 0].hist(bc_steps, bins=bins, alpha=0.6, label="BC")
    ax[1, 0].hist(act_steps, bins=bins, alpha=0.6, label="ACT")
    ax[1, 0].set_title("Episode Steps")
    ax[1, 0].set_xlabel("Steps")
    ax[1, 0].set_ylabel("Count")
    ax[1, 0].legend()
    ax[1, 0].grid(alpha=0.3)

    bc_cum = np.cumsum([1.0 if r["success_last"] else 0.0 for r in bc_rows]) / (np.arange(len(bc_rows)) + 1.0)
    act_cum = np.cumsum([1.0 if r["success_last"] else 0.0 for r in act_rows]) / (np.arange(len(act_rows)) + 1.0)
    ax[1, 1].plot(bc_cum * 100.0, label="BC cumulative")
    ax[1, 1].plot(act_cum * 100.0, label="ACT cumulative")
    ax[1, 1].set_title("Cumulative Success")
    ax[1, 1].set_xlabel("Episode")
    ax[1, 1].set_ylabel("%")
    ax[1, 1].set_ylim(0, 105)
    ax[1, 1].legend()
    ax[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    out = Path(f"{run_tag}_compare.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser(description="Train and compare BC vs ACT on StackCube expert demos")
    p.add_argument("--traj-path", type=str, default=Config.traj_path)
    p.add_argument("--control-mode", type=str, default=Config.control_mode)
    p.add_argument("--obs-mode", type=str, default=Config.obs_mode)
    p.add_argument("--max-trajs", type=int, default=50)
    p.add_argument("--bc-epochs", type=int, default=40)
    p.add_argument("--act-epochs", type=int, default=60)
    p.add_argument("--chunk-len", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--eval-episodes", type=int, default=30)
    p.add_argument("--rollout-steps", type=int, default=180)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gripper-discrete", action="store_true")
    p.add_argument("--no-gripper-discrete", dest="gripper_discrete", action="store_false")
    p.add_argument("--gripper-heuristic", action="store_true")
    p.add_argument("--no-gripper-heuristic", dest="gripper_heuristic", action="store_false")
    p.set_defaults(gripper_discrete=True)
    p.set_defaults(gripper_heuristic=False)
    args = p.parse_args()

    cfg = Config(
        traj_path=args.traj_path,
        control_mode=args.control_mode,
        obs_mode=args.obs_mode,
        max_trajs=args.max_trajs,
        bc_epochs=args.bc_epochs,
        act_epochs=args.act_epochs,
        chunk_len=args.chunk_len,
        batch_size=args.batch_size,
        eval_episodes=args.eval_episodes,
        rollout_steps=args.rollout_steps,
        seed=args.seed,
        gripper_discrete=args.gripper_discrete,
        gripper_heuristic=args.gripper_heuristic,
    )

    set_seed(cfg.seed)
    run_tag = f"bc_act_compare_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print("[1/5] Loading dataset...")
    bc_x, bc_y, act_x, act_y, stats = load_demo_samples(cfg)
    obs_dim = int(bc_x.shape[1])
    act_dim = int(bc_y.shape[1])
    print(f"  BC samples: {bc_x.shape}, ACT samples: {act_x.shape}, obs_dim={obs_dim}, act_dim={act_dim}")

    print("[2/5] Training BC...")
    bc_model = MLP(obs_dim, act_dim)
    bc_losses = train_model(
        bc_model,
        ArrayDataset(bc_x, bc_y),
        epochs=cfg.bc_epochs,
        lr=cfg.bc_lr,
        device=cfg.device,
        batch_size=cfg.batch_size,
    )

    print("[3/5] Training ACT...")
    act_model = MLP(obs_dim, act_dim * cfg.chunk_len)
    act_losses = train_model(
        act_model,
        ArrayDataset(act_x, act_y),
        epochs=cfg.act_epochs,
        lr=cfg.act_lr,
        device=cfg.device,
        batch_size=cfg.batch_size,
    )

    print("[4/5] Evaluating BC/ACT...")
    bc_rows, act_rows, bc_video, act_video = evaluate(cfg, bc_model, act_model, stats, run_tag)
    bc_summary = summarize(bc_rows)
    act_summary = summarize(act_rows)

    expert_rate = read_latest_expert_rate()

    print("[5/5] Saving reports...")
    compare_png = save_compare_png(run_tag, bc_losses, act_losses, expert_rate, bc_rows, act_rows)
    bc_curve_png = save_state_curve_png(
        bc_rows,
        Path(f"{run_tag}_bc_state_curves.png"),
        f"BC State Curves ({run_tag}, seed={cfg.eval_seed_start})",
    )
    act_curve_png = save_state_curve_png(
        act_rows,
        Path(f"{run_tag}_act_state_curves.png"),
        f"ACT State Curves ({run_tag}, seed={cfg.eval_seed_start})",
    )
    out_json = Path(f"{run_tag}_summary.json")

    report = {
        "run_tag": run_tag,
        "config": cfg.__dict__,
        "dataset": {
            "bc_samples": int(len(bc_x)),
            "act_samples": int(len(act_x)),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
        },
        "expert": {"success_rate": None if not np.isfinite(expert_rate) else float(expert_rate)},
        "bc": {
            "summary": bc_summary,
            "video": str(bc_video),
            "last_train_loss": float(bc_losses[-1]),
        },
        "act": {
            "summary": act_summary,
            "video": str(act_video),
            "last_train_loss": float(act_losses[-1]),
        },
        "artifacts": {
            "compare_png": str(compare_png),
            "bc_state_curves_png": str(bc_curve_png) if bc_curve_png is not None else None,
            "act_state_curves_png": str(act_curve_png) if act_curve_png is not None else None,
            "summary_json": str(out_json),
        },
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save checkpoints for reuse.
    torch.save(
        {
            "state_dict": bc_model.state_dict(),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "stats": stats,
            "cfg": cfg.__dict__,
            "losses": bc_losses,
        },
        f"{run_tag}_bc.pt",
    )
    torch.save(
        {
            "state_dict": act_model.state_dict(),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "chunk_len": cfg.chunk_len,
            "stats": stats,
            "cfg": cfg.__dict__,
            "losses": act_losses,
        },
        f"{run_tag}_act.pt",
    )

    print("\n=== Compare Result ===")
    print(f"Expert success_rate : {expert_rate * 100.0:.2f}%" if np.isfinite(expert_rate) else "Expert success_rate : N/A")
    print(f"BC success_rate     : {bc_summary['success_last_rate'] * 100.0:.2f}% ({bc_summary['success_last_count']}/{bc_summary['episodes']})")
    print(f"ACT success_rate    : {act_summary['success_last_rate'] * 100.0:.2f}% ({act_summary['success_last_count']}/{act_summary['episodes']})")
    print(f"BC mean_steps       : {bc_summary['mean_steps']:.2f}")
    print(f"ACT mean_steps      : {act_summary['mean_steps']:.2f}")
    print(f"Artifacts           : {out_json}, {compare_png}, {bc_video}, {act_video}")
    if bc_curve_png is not None and act_curve_png is not None:
        print(f"State curves        : {bc_curve_png}, {act_curve_png}")


if __name__ == "__main__":
    main()
