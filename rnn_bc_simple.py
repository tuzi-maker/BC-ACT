#!/usr/bin/env python3
import argparse
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import imageio.v2 as imageio
import mani_skill.envs  # noqa: F401
import numpy as np
import torch
import torch.nn as nn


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


def apply_gripper_discrete(act: np.ndarray) -> np.ndarray:
    out = act.copy()
    out[-1] = 1.0 if out[-1] >= 0.0 else -1.0
    return out


@dataclass
class Config:
    env_id: str = "StackCube-v1"
    control_mode: str = "pd_ee_delta_pose"
    obs_mode: str = "state_dict"

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0

    seq_len: int = 20
    hidden_size: int = 256
    num_layers: int = 2
    dropout: float = 0.1

    epochs: int = 60
    batch_size: int = 256
    lr: float = 3e-4

    eval_episodes: int = 20
    eval_seed_start: int = 0
    rollout_steps: int = 200
    fps: int = 20

    add_time: bool = True
    gripper_discrete: bool = True


class SequenceDataset(torch.utils.data.Dataset):
    def __init__(self, obs_seq: np.ndarray, act_seq: np.ndarray):
        self.obs = obs_seq.astype(np.float32)
        self.act = act_seq.astype(np.float32)

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        return self.obs[idx], self.act[idx]


class GRUPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=obs_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, act_dim)

    def forward(self, x, h=None):
        y, h = self.rnn(x, h)
        a = self.head(y)
        return a, h


def load_npz(path: Path):
    data = np.load(path)
    obs = data["obs"].astype(np.float32)
    actions = data["actions"].astype(np.float32)
    ends = data["episode_ends"].astype(np.int64).tolist()
    trajs = []
    start = 0
    for end in ends:
        end = int(end)
        if end <= start:
            continue
        trajs.append((obs[start:end], actions[start:end]))
        start = end
    return trajs


def build_sequences(trajs: List[Tuple[np.ndarray, np.ndarray]], seq_len: int, add_time: bool):
    obs_seqs = []
    act_seqs = []
    for obs, actions in trajs:
        T = int(actions.shape[0])
        if T < seq_len:
            continue
        for t in range(T - seq_len + 1):
            obs_chunk = obs[t : t + seq_len]
            if add_time:
                time_feat = np.linspace(0, 1, seq_len, dtype=np.float32).reshape(-1, 1)
                obs_chunk = np.concatenate([obs_chunk, time_feat], axis=1)
            obs_seqs.append(obs_chunk)
            act_seqs.append(actions[t : t + seq_len])
    obs_arr = np.asarray(obs_seqs, dtype=np.float32)
    act_arr = np.asarray(act_seqs, dtype=np.float32)
    if len(obs_arr) == 0:
        raise RuntimeError("empty dataset after sequence sampling")
    return obs_arr, act_arr


def compute_stats(trajs: List[Tuple[np.ndarray, np.ndarray]], add_time: bool):
    obs_all = []
    act_all = []
    for obs, actions in trajs:
        T = int(actions.shape[0])
        obs_use = obs[:T]
        if add_time:
            time_feat = np.linspace(0, 1, T, dtype=np.float32).reshape(-1, 1)
            obs_use = np.concatenate([obs_use, time_feat], axis=1)
        obs_all.append(obs_use)
        act_all.append(actions)
    obs_all = np.concatenate(obs_all, axis=0)
    act_all = np.concatenate(act_all, axis=0)
    return {
        "obs_mean": obs_all.mean(axis=0),
        "obs_std": obs_all.std(axis=0) + 1e-6,
        "act_mean": act_all.mean(axis=0),
        "act_std": act_all.std(axis=0) + 1e-6,
    }


def normalize_obs(obs: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    return (obs - stats["obs_mean"]) / stats["obs_std"]


def unnormalize_action(act_n: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    return act_n * stats["act_std"] + stats["act_mean"]


@torch.no_grad()
def rollout(
    cfg: Config,
    model: GRUPolicy,
    stats: Dict[str, np.ndarray],
    seed: int,
    save_video_path: Optional[Path] = None,
):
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

    h = None
    for t in range(cfg.rollout_steps):
        obs_vec = obs_to_flat(obs, env.observation_space)
        if cfg.add_time:
            obs_vec = np.concatenate(
                [obs_vec, np.array([t / max(1, cfg.rollout_steps - 1)], dtype=np.float32)], axis=0
            )
        obs_n = normalize_obs(obs_vec, stats)
        x = torch.from_numpy(obs_n).float().view(1, 1, -1).to(cfg.device)
        pred, h = model(x, h)
        act_n = pred[0, 0].cpu().numpy()
        act = unnormalize_action(act_n, stats)
        if cfg.gripper_discrete:
            act = apply_gripper_discrete(act)
        act = clip_action(act, env.action_space)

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


def main():
    p = argparse.ArgumentParser(description="RNN BC (simple MSE) for StackCube.")
    p.add_argument("--dataset-npz", type=str, required=True)
    p.add_argument("--control-mode", type=str, default=Config.control_mode)
    p.add_argument("--obs-mode", type=str, default=Config.obs_mode)
    p.add_argument("--seq-len", type=int, default=Config.seq_len)
    p.add_argument("--hidden-size", type=int, default=Config.hidden_size)
    p.add_argument("--num-layers", type=int, default=Config.num_layers)
    p.add_argument("--dropout", type=float, default=Config.dropout)
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--batch-size", type=int, default=Config.batch_size)
    p.add_argument("--lr", type=float, default=Config.lr)
    p.add_argument("--eval-episodes", type=int, default=Config.eval_episodes)
    p.add_argument("--rollout-steps", type=int, default=Config.rollout_steps)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--add-time", action="store_true")
    p.add_argument("--no-add-time", dest="add_time", action="store_false")
    p.add_argument("--gripper-discrete", action="store_true")
    p.add_argument("--no-gripper-discrete", dest="gripper_discrete", action="store_false")
    p.add_argument("--save-video", action="store_true")
    p.set_defaults(add_time=Config.add_time)
    p.set_defaults(gripper_discrete=Config.gripper_discrete)
    args = p.parse_args()

    cfg = Config(
        control_mode=args.control_mode,
        obs_mode=args.obs_mode,
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        eval_episodes=args.eval_episodes,
        rollout_steps=args.rollout_steps,
        seed=args.seed,
        add_time=args.add_time,
        gripper_discrete=args.gripper_discrete,
    )

    set_seed(cfg.seed)
    run_tag = f"rnn_bc_simple_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print("[1/4] Loading dataset...")
    trajs = load_npz(Path(args.dataset_npz).expanduser().resolve())
    obs_seq, act_seq = build_sequences(trajs, cfg.seq_len, cfg.add_time)
    stats = compute_stats(trajs, cfg.add_time)

    obs_dim = int(obs_seq.shape[2])
    act_dim = int(act_seq.shape[2])
    print(f"  sequences: obs={obs_seq.shape}, act={act_seq.shape}, obs_dim={obs_dim}, act_dim={act_dim}")

    obs_n = normalize_obs(obs_seq, stats)
    act_n = (act_seq - stats["act_mean"]) / stats["act_std"]

    ds = SequenceDataset(obs_n, act_n)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=2)

    print("[2/4] Building model...")
    model = GRUPolicy(obs_dim, act_dim, cfg.hidden_size, cfg.num_layers, cfg.dropout).to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()

    print("[3/4] Training...")
    losses = []
    for epoch in range(cfg.epochs):
        model.train()
        batch_losses = []
        for x, y in dl:
            x = x.to(cfg.device)
            y = y.to(cfg.device)
            pred, _ = model(x)
            loss = loss_fn(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            batch_losses.append(float(loss.item()))
        mean_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")
        losses.append(mean_loss)
        print(f"  epoch {epoch + 1:03d}/{cfg.epochs} loss={mean_loss:.6f}")

    print("[4/4] Evaluating...")
    rows = []
    video_path = Path(f"{run_tag}_ep0.mp4") if args.save_video else None
    for i in range(cfg.eval_episodes):
        seed = cfg.eval_seed_start + i
        if (i + 1) % 5 == 0 or i == 0:
            print(f"  eval {i + 1}/{cfg.eval_episodes} (seed={seed})")
        rows.append(rollout(cfg, model, stats, seed, save_video_path=video_path if i == 0 else None))

    summary = summarize(rows)
    curve_png = save_state_curve_png(
        rows,
        Path(f"{run_tag}_state_curves.png"),
        f"RNN BC Simple State Curves ({run_tag}, seed={cfg.eval_seed_start})",
    )

    out_json = Path(f"{run_tag}_summary.json")
    report = {
        "run_tag": run_tag,
        "config": cfg.__dict__,
        "dataset": {
            "sequences": int(len(obs_seq)),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
        },
        "summary": summary,
        "video": str(video_path) if video_path is not None else None,
        "state_curves_png": str(curve_png) if curve_png is not None else None,
        "losses": losses,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    ckpt_path = Path(f"{run_tag}_model.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "stats": stats,
            "config": cfg.__dict__,
            "losses": losses,
        },
        ckpt_path,
    )

    print("\n=== RNN BC Simple Result ===")
    print(
        f"Success rate (last): {summary['success_last_rate'] * 100.0:.2f}% ({summary['success_last_count']}/{summary['episodes']})"
    )
    print(f"Mean steps          : {summary['mean_steps']:.2f}")
    print(f"Artifacts           : {out_json}, {curve_png}, {video_path}, {ckpt_path}")


if __name__ == "__main__":
    main()
