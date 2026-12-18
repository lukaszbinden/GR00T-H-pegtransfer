"""Query the GR00T-H N1.7 peg-transfer checkpoint on recorded sample observations.

    python run_inference_example.py --checkpoint <checkpoint folder> --samples <sample folder>

Run it inside the GR00T-H environment; ``peg_transfer_prompts.py`` is next to this file.
``build_observation`` is the part to reuse on the robot: it turns one endoscope frame and the
current telemetry rows into the policy's input, exactly as the training data was built.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import peg_transfer_prompts as prompts
from PIL import Image
import torch

EMBODIMENT = "cmr_versius"
LANGUAGE_KEY = "annotation.human.task_description"
SUFFIX = {"L2R": prompts.PROMPT_SUFFIX_L2R, "R2L": prompts.PROMPT_SUFFIX_R2L}
# Where each input sits in the recorded rows (meta/modality.json of the training data).
# The poses and grippers are the current hand-controller values, taken from the ``action`` row.
FROM_ACTION_ROW = {"left_pose": (0, 7), "left_gripper": (10, 11), "right_pose": (13, 20), "right_gripper": (23, 24)}
FROM_STATE_ROW = {
    "translation_scaling": (12, 13),
    "rotation_scaling": (13, 14),
    "hapticengaged_left": (16, 17),
    "hapticengaged_right": (17, 18),
}


def build_observation(frame_rgb: np.ndarray, action_row, state_row, direction: str) -> dict:
    """One policy input.

    Args:
        frame_rgb: The current endoscope frame, uint8 RGB of shape (480, 854, 3), without any overlay
            added after recording.
        action_row: The current hand-controller row (``action`` of the recordings): xyz, quaternion
            xyzw, buttons, pince and thumbstick per hand.
        state_row: The current ``observation.state`` row of the recordings.
        direction: ``"L2R"`` (left gripper picks up, right gripper places) or ``"R2L"``.

    Returns:
        The observation for ``Gr00tPolicy.get_action``, with batch and time dimensions of 1.
    """
    if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"Expected a uint8 RGB frame (H, W, 3), got {frame_rgb.dtype} {frame_rgb.shape}")
    action = np.asarray(action_row, dtype=np.float32)
    state = np.asarray(state_row, dtype=np.float32)
    values = {name: action[a:b][None, None] for name, (a, b) in FROM_ACTION_ROW.items()}
    values.update({name: state[a:b][None, None] for name, (a, b) in FROM_STATE_ROW.items()})
    prompt = f"{prompts.state_prefix(state_row)}. {SUFFIX[direction]}"
    return {
        "video": {"endoscope": frame_rgb[None, None]},
        "state": values,
        "language": {LANGUAGE_KEY: [[prompt]]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True, help="folder with samples.json and its frames")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0, help="seed of the sampling noise, set before every query")
    args = parser.parse_args()

    from gr00t.policy.gr00t_policy import Gr00tPolicy

    start = time.time()
    policy = Gr00tPolicy(embodiment_tag=EMBODIMENT, model_path=str(args.checkpoint), device=args.device)
    print(f"policy loaded in {time.time() - start:.0f} s")

    samples = json.loads((args.samples / "samples.json").read_text())
    for sample in samples:
        frame = np.asarray(Image.open(args.samples / sample["frame"]).convert("RGB"))
        obs = build_observation(frame, sample["action_row"], sample["observation_state_row"], sample["direction"])
        prompt = obs["language"][LANGUAGE_KEY][0][0]
        if prompt != sample["prompt"]:
            raise ValueError(f"prompt differs from the training data's:\n  built:    {prompt}\n  recorded: {sample['prompt']}")
        torch.manual_seed(args.seed)
        action, _ = policy.get_action(obs)
        print(f"\nepisode {sample['episode']}, row {sample['row']} ({sample['time_s']:.2f} s), frame {frame.shape}")
        print(f"  prompt: {prompt}")
        print("  output: " + ", ".join(f"{key} {value.shape}" for key, value in action.items()))
        for arm in ("left", "right"):
            pose, grip = action[f"{arm}_pose"][0], action[f"{arm}_gripper"][0, :, 0]
            now = obs["state"][f"{arm}_pose"][0, 0]
            moved = np.linalg.norm(pose[:, :3] - now[:3], axis=1)
            line = f"  {arm}: target {moved[0]:.5f} from the current pose at step 1, {moved[-1]:.5f} at step 50; pince {grip[0]:.2f} -> {grip[-1]:.2f}"
            recorded = sample.get("recorded_future")
            if recorded:
                rec_pose, rec_grip = np.asarray(recorded[f"{arm}_pose"]), np.asarray(recorded[f"{arm}_gripper"]).reshape(-1)
                error = np.linalg.norm(pose[:, :3] - rec_pose[:, :3], axis=1).mean()
                travel = np.linalg.norm(rec_pose[-1, :3] - now[:3])
                line += f" | recorded: {travel:.5f} at step 50, pince {rec_grip[0]:.2f} -> {rec_grip[-1]:.2f}; mean position error {error:.5f}"
            print(line)

    obs = build_observation(frame, sample["action_row"], sample["observation_state_row"], sample["direction"])
    times = []
    for _ in range(5):
        start = time.time()
        policy.get_action(obs)
        times.append(time.time() - start)
    print(f"\nseconds per query (5 repeats): {', '.join(f'{t:.3f}' for t in times)}")
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB on {torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
