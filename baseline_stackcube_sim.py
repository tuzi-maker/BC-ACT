#!/usr/bin/env python3
import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd):
    print('[RUN]', ' '.join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.stdout:
        print(p.stdout, end='' if p.stdout.endswith('\n') else '\n')
    if p.stderr:
        print(p.stderr, end='' if p.stderr.endswith('\n') else '\n', file=sys.stderr)
    if p.returncode != 0:
        joined = ' '.join(cmd)
        raise RuntimeError(f'Command failed ({p.returncode}): {joined}')
    return p.stdout + '\n' + p.stderr


def parse_success(text):
    m = re.search(r'Replayed\s+(\d+)\s+episodes,\s+(\d+)/(\d+)=([0-9.]+)%\s+demos saved', text)
    if not m:
        raise RuntimeError('Cannot parse replay success summary from output.')
    replayed = int(m.group(1))
    ok = int(m.group(2))
    total = int(m.group(3))
    ratio = float(m.group(4)) / 100.0
    return replayed, ok, total, ratio


def find_latest_replayed_h5(traj_path: Path, obs_mode: str, control_mode: str) -> Path:
    base = traj_path.stem.split('.')[0]
    pattern = f'{base}.{obs_mode}.{control_mode}.*.h5'
    cands = sorted(traj_path.parent.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f'No replayed h5 found with pattern: {pattern}')
    return cands[0]


def load_metrics(h5_path: Path):
    import h5py
    import numpy as np

    traj_keys = []
    with h5py.File(h5_path, 'r') as f:
        for k in f.keys():
            if k.startswith('traj_'):
                traj_keys.append(k)

        def kidx(k):
            try:
                return int(k.split('_')[-1])
            except ValueError:
                return 10**9

        traj_keys.sort(key=kidx)

        rows = []
        for tk in traj_keys:
            g = f[tk]
            n = int(g['actions'].shape[0])
            succ = g['success'][:] if 'success' in g else np.zeros((n,), dtype=bool)
            term = g['terminated'][:] if 'terminated' in g else np.zeros((n,), dtype=bool)
            trunc = g['truncated'][:] if 'truncated' in g else np.zeros((n,), dtype=bool)
            rows.append({
                'traj_key': tk,
                'steps': n,
                'success_any': bool(succ.any()) if n > 0 else False,
                'success_last': bool(succ[-1]) if n > 0 else False,
                'terminated_last': bool(term[-1]) if n > 0 else False,
                'truncated_last': bool(trunc[-1]) if n > 0 else False,
            })

    steps = np.array([r['steps'] for r in rows], dtype=np.float32) if rows else np.zeros((0,), dtype=np.float32)
    succ_any = np.array([r['success_any'] for r in rows], dtype=np.float32) if rows else np.zeros((0,), dtype=np.float32)
    succ_last = np.array([r['success_last'] for r in rows], dtype=np.float32) if rows else np.zeros((0,), dtype=np.float32)

    summary = {
        'episodes': int(len(rows)),
        'success_any_count': int(succ_any.sum()) if len(succ_any) else 0,
        'success_any_rate': float(succ_any.mean()) if len(succ_any) else 0.0,
        'success_last_count': int(succ_last.sum()) if len(succ_last) else 0,
        'success_last_rate': float(succ_last.mean()) if len(succ_last) else 0.0,
        'mean_steps': float(steps.mean()) if len(steps) else 0.0,
    }
    return summary, rows


def save_plot(rows, out_png: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(rows))
    steps = np.array([r['steps'] for r in rows], dtype=np.float32)
    succ = np.array([1.0 if r['success_any'] else 0.0 for r in rows], dtype=np.float32)
    cum = np.cumsum(succ) / (np.arange(len(succ)) + 1.0)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(x, steps)
    ax[0].set_title('Episode Steps')
    ax[0].set_xlabel('Episode')
    ax[0].set_ylabel('Steps')
    ax[0].grid(alpha=0.3)

    ax[1].plot(x, cum * 100.0)
    ax[1].set_title('Cumulative Success Rate')
    ax[1].set_xlabel('Episode')
    ax[1].set_ylabel('Success (%)')
    ax[1].set_ylim(-5, 105)
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def copy_videos(src_dir: Path, dst_dir: Path, count: int, run_tag: str):
    copied = []
    for i in range(count):
        src = src_dir / f'{i}.mp4'
        if src.exists():
            dst = dst_dir / f'{run_tag}_traj_{i:04d}.mp4'
            shutil.copy2(src, dst)
            copied.append(dst)
    return copied


def main():
    p = argparse.ArgumentParser(description='Stable StackCube simulation baseline by replaying ManiSkill official demo.')
    p.add_argument('--traj-path', type=str, default='~/.maniskill/demos/StackCube-v1/motionplanning/trajectory.h5')
    p.add_argument('--count', type=int, default=50)
    p.add_argument('--min-success-rate', type=float, default=0.99)
    p.add_argument('--obs-mode', type=str, default='state')
    p.add_argument('--control-mode', type=str, default='pd_joint_pos')
    p.add_argument('--sim-backend', type=str, default='auto')
    p.add_argument('--prefix', type=str, default='rollout_stackcube_baseline')
    p.add_argument('--download-if-missing', action='store_true')
    p.add_argument('--save-video', dest='save_video', action='store_true')
    p.add_argument('--no-save-video', dest='save_video', action='store_false')
    p.set_defaults(save_video=True)
    args = p.parse_args()

    traj_path = Path(os.path.expanduser(args.traj_path)).resolve()
    if not traj_path.exists():
        if not args.download_if_missing:
            raise FileNotFoundError(f'Missing trajectory: {traj_path}. Use --download-if-missing.')
        run_cmd([sys.executable, '-m', 'mani_skill.utils.download_demo', 'StackCube-v1'])
        if not traj_path.exists():
            raise FileNotFoundError(f'Still missing trajectory after download: {traj_path}')

    replay_cmd = [
        sys.executable,
        '-m',
        'mani_skill.trajectory.replay_trajectory',
        '--traj-path', str(traj_path),
        '-b', args.sim_backend,
        '-o', args.obs_mode,
        '-c', args.control_mode,
        '--save-traj',
        '--use-env-states',
        '--count', str(args.count),
    ]
    if args.save_video:
        replay_cmd.append('--save-video')

    text = run_cmd(replay_cmd)
    replayed, ok, total, ratio = parse_success(text)

    replayed_h5 = find_latest_replayed_h5(traj_path, args.obs_mode, args.control_mode)
    run_tag = f"{args.prefix}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    summary, rows = load_metrics(replayed_h5)
    summary.update({
        'run_tag': run_tag,
        'source_traj': str(traj_path),
        'replayed_h5': str(replayed_h5),
        'cli_success_replayed': replayed,
        'cli_success_ok': ok,
        'cli_success_total': total,
        'cli_success_rate': ratio,
    })

    out_json = Path(f'{run_tag}_summary.json').resolve()
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'per_episode': rows}, f, indent=2)

    out_png = Path(f'{run_tag}_diagnostics.png').resolve()
    save_plot(rows, out_png)

    copied = []
    if args.save_video:
        copied = copy_videos(replayed_h5.parent, Path.cwd(), args.count, run_tag)

    print(f'[RESULT] success={ok}/{total} ({ratio*100:.2f}%)')
    print(f'[RESULT] replayed_h5={replayed_h5}')
    print(f'[RESULT] summary_json={out_json}')
    print(f'[RESULT] diagnostics_png={out_png}')
    if args.save_video:
        print(f'[RESULT] copied_videos={len(copied)} in {Path.cwd()}')

    if ratio < args.min_success_rate:
        raise RuntimeError(
            f'Success rate {ratio:.4f} below threshold {args.min_success_rate:.4f}'
        )


if __name__ == '__main__':
    main()
