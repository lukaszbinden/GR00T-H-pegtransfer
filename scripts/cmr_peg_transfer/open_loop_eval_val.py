"""Open-loop evaluation of fine-tune checkpoints on the validation episodes, for checkpoint selection.

The procedure is that of the GR00T-H N1.6 project (``scripts/deployment/server_client_validation.py``
in versius_hq_gr00t_n1.6): every validation episode is replayed in full, the policy is queried every
``--action-horizon`` rows, the first ``--action-horizon`` predicted steps are kept, and the decoded
(absolute, unnormalized) actions are compared with the recorded action rows. Per checkpoint the
episode means of MSE and MAE are averaged. The policy is loaded in this process instead of behind
the inference server; the numbers it returns are the same.

Two sets of numbers are written:

``n16``      the N1.6 metric as it is: predicted step j of a query at row t is compared with row t+j.
``aligned``  predicted step j is compared with the row it was trained to predict, t + delta[j]
             (cmr_versius: t + 2(j+1), 30 Hz steps on 60 Hz rows), for the first ``--action-horizon``
             steps and for the whole chunk.

Episodes of the test split are refused: checkpoints are never selected on test data.

Usage:
  python scripts/cmr_peg_transfer/open_loop_eval_val.py --run-dir <outputs/run> --dataset-path <dataset> \
      --output-dir <dir> [--shard 0 --num-shards 8]
  python scripts/cmr_peg_transfer/open_loop_eval_val.py --summarize --output-dir <dir>
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import time

import numpy as np


EMBODIMENT = "cmr_versius"
METRIC_NAMES = ("mse", "mae", "translation_mse", "rotation_geodesic", "non_eef_mse")


def split_episodes(dataset: Path, name: str) -> list[int]:
    """Episodes of a split in meta/info.json; ranges are "a:b" with b included."""
    spec = json.loads((dataset / "meta/info.json").read_text())["splits"][name]
    episodes = []
    for part in str(spec).split(","):
        a, b = part.strip().split(":")
        episodes += list(range(int(a), int(b) + 1))
    return episodes


def quat_geodesic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation angle between unit quaternions (rad); the sign of a quaternion does not matter."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return 2.0 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=-1)), 0.0, 1.0))


def metrics(pred: np.ndarray, gt: np.ndarray, slices: dict[str, slice]) -> dict[str, float]:
    """MSE and MAE over all action dimensions (N1.6 definition) and their parts.

    Poses are xyz + quaternion (xyzw), as the policy returns them and as the dataset stores them.
    """
    diff = pred - gt
    pose = [s for k, s in slices.items() if k.endswith("_pose")]
    other = [s for k, s in slices.items() if not k.endswith("_pose")]
    translation = np.concatenate([diff[:, s][:, :3] for s in pose], axis=1)
    angles = np.concatenate([quat_geodesic(pred[:, s][:, 3:7], gt[:, s][:, 3:7]) for s in pose])
    non_eef = np.concatenate([diff[:, s] for s in other], axis=1)
    return {
        "mse": float(np.mean(diff**2)),
        "mae": float(np.mean(np.abs(diff))),
        "translation_mse": float(np.mean(translation**2)),
        "rotation_geodesic": float(np.mean(angles)),
        "non_eef_mse": float(np.mean(non_eef**2)),
    }


def evaluate_episode(policy, loader, episode: int, horizon: int) -> dict:
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.eval.open_loop_eval import parse_action_gr00t, parse_observation_gr00t

    tag = EmbodimentTag.resolve(EMBODIMENT)
    traj = loader[episode]
    length = len(traj)
    action_cfg = loader.modality_configs["action"]
    skipped = set(action_cfg.pass_through_keys or [])
    keys = [k for k in action_cfg.modality_keys if k not in skipped]
    deltas = list(action_cfg.delta_indices)
    obs_cfg = deepcopy(loader.modality_configs)
    obs_cfg.pop("action")

    gt = np.concatenate([np.vstack(list(traj[f"action.{k}"])) for k in keys], axis=-1)
    sizes = [np.vstack(list(traj[f"action.{k}"])).shape[1] for k in keys]
    starts = np.cumsum([0] + sizes)
    slices = {k: slice(int(starts[i]), int(starts[i + 1])) for i, k in enumerate(keys)}

    rows = {"n16": ([], []), "aligned": ([], []), "aligned_full": ([], [])}
    for t in range(0, length, horizon):
        step = extract_step_data(traj, t, obs_cfg, tag)
        obs = {f"state.{k}": v for k, v in step.states.items()}
        obs.update({f"video.{k}": np.array(v) for k, v in step.images.items()})
        for key in loader.modality_configs["language"].modality_keys:
            obs[key] = step.text
        chunk, _ = policy.get_action(parse_observation_gr00t(obs, loader.modality_configs))
        chunk = parse_action_gr00t(chunk)
        pred = np.concatenate(
            [np.asarray(chunk[f"action.{k}"]).reshape(len(deltas), -1) for k in keys], axis=-1
        )
        for j in range(len(deltas)):
            if j < horizon and t + j < length:
                rows["n16"][0].append(pred[j])
                rows["n16"][1].append(gt[t + j])
            if t + deltas[j] < length:
                rows["aligned_full"][0].append(pred[j])
                rows["aligned_full"][1].append(gt[t + deltas[j]])
                if j < horizon:
                    rows["aligned"][0].append(pred[j])
                    rows["aligned"][1].append(gt[t + deltas[j]])

    result = {"episode": episode, "length": length}
    for name, (p, g) in rows.items():
        result[name] = metrics(np.array(p), np.array(g), slices) if p else None
    return result


def evaluate_checkpoint(checkpoint: Path, dataset: Path, episodes: list[int], horizon: int) -> dict:
    import torch

    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    start = time.time()
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.resolve(EMBODIMENT),
        model_path=str(checkpoint),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    loader = LeRobotEpisodeLoader(
        dataset_path=str(dataset),
        modality_configs=policy.get_modality_config(),
        video_backend="torchcodec",
        video_backend_kwargs=None,
    )
    per_episode = []
    for episode in episodes:
        per_episode.append(evaluate_episode(policy, loader, episode, horizon))
        print(f"{checkpoint.name} episode {episode}: {per_episode[-1]['n16']}", flush=True)
    result = {
        "checkpoint": str(checkpoint),
        "step": int(re.search(r"checkpoint-(\d+)", checkpoint.name).group(1)),
        "dataset": str(dataset),
        "episodes": episodes,
        "action_horizon": horizon,
        "seconds": round(time.time() - start, 1),
        "per_episode": per_episode,
    }
    # N1.6: the checkpoint's number is the mean over episodes of the episode means.
    for name in ("n16", "aligned", "aligned_full"):
        values = [e[name] for e in per_episode if e[name] is not None]
        result[name] = {m: float(np.mean([v[m] for v in values])) for m in METRIC_NAMES}
    del policy
    torch.cuda.empty_cache()
    return result


def summarize(output_dir: Path) -> None:
    results = sorted(
        (json.loads(p.read_text()) for p in output_dir.glob("checkpoint-*.json")),
        key=lambda r: r["step"],
    )
    if not results:
        raise SystemExit(f"no results in {output_dir}")
    lines = [
        f"Open-loop evaluation, episodes {results[0]['episodes']}, action horizon "
        f"{results[0]['action_horizon']}, {len(results)} checkpoints",
        "",
        "| step | N1.6 MSE | N1.6 MAE | aligned MSE | aligned MAE | aligned transl. MSE "
        "| aligned rot. (rad) | aligned gripper MSE | full-chunk MSE | full-chunk MAE |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        n, a, f = r["n16"], r["aligned"], r["aligned_full"]
        lines.append(
            f"| {r['step']} | {n['mse']:.6f} | {n['mae']:.6f} | {a['mse']:.6f} | {a['mae']:.6f} "
            f"| {a['translation_mse']:.3e} | {a['rotation_geodesic']:.5f} | {a['non_eef_mse']:.6f} "
            f"| {f['mse']:.6f} | {f['mae']:.6f} |"
        )
    lines.append("")
    best = {}
    for name in ("n16", "aligned", "aligned_full"):
        for m in ("mse", "mae"):
            step = min(results, key=lambda r: r[name][m])["step"]
            best[f"{name}_{m}"] = step
            lines.append(f"best {name} {m}: checkpoint-{step}")
    text = "\n".join(lines) + "\n"
    (output_dir / "summary.md").write_text(text)
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "best": best,
                "checkpoints": [
                    {k: r[k] for k in ("step", "n16", "aligned", "aligned_full")} for r in results
                ],
            },
            indent=1,
        )
    )
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, help="training output folder with checkpoint-<step> folders")
    p.add_argument("--dataset-path", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--split", default="val", help="split of meta/info.json to evaluate on")
    p.add_argument("--episodes", type=int, nargs="*", help="subset of the split (smoke tests)")
    p.add_argument("--steps", type=int, nargs="*", help="checkpoint steps (default: all)")
    p.add_argument("--action-horizon", type=int, default=16, help="rows between queries (N1.6: 16)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.output_dir)
        return

    episodes = split_episodes(args.dataset_path, args.split)
    test = set(split_episodes(args.dataset_path, "test"))
    if args.episodes:
        outside = set(args.episodes) - set(episodes)
        if outside:
            raise SystemExit(f"episodes {sorted(outside)} are not in split {args.split}")
        episodes = args.episodes
    if test & set(episodes):
        raise SystemExit("refusing to evaluate on test episodes: no checkpoint selection on test data")

    checkpoints = sorted(
        (c for c in args.run_dir.glob("checkpoint-*") if (c / "config.json").exists()),
        key=lambda c: int(c.name.split("-")[1]),
    )
    if args.steps:
        checkpoints = [c for c in checkpoints if int(c.name.split("-")[1]) in args.steps]
    checkpoints = checkpoints[args.shard :: args.num_shards]
    print(f"shard {args.shard}/{args.num_shards}: {[c.name for c in checkpoints]}, episodes {episodes}")
    for checkpoint in checkpoints:
        out = args.output_dir / f"{checkpoint.name}.json"
        if out.exists():
            print(f"{out} exists, skipped")
            continue
        result = evaluate_checkpoint(checkpoint, args.dataset_path, episodes, args.action_horizon)
        out.write_text(json.dumps(result, indent=1))
        print(f"{checkpoint.name}: n16 {result['n16']} ({result['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
