# GR00T-H N1.7 fine-tuned on aligned CMR peg transfer — handover for the RLinf pipeline

Written 2026-12-14. `UH` is the work root of the setup (`slurm/env.sh`).

## Checkpoint

```
$UH/gr00t_h_peg_transfer/outputs/cmr_peg_transfer_p005_n17/checkpoint-17000
```

- Model class `Gr00tN1d7` (backbone `nvidia/Cosmos-Reason2-2B`), 31 GB folder including optimizer state.
- **This is an N1.7 checkpoint.** The policy used so far (mp1, exp294 `checkpoint-16000`) is N1.6 (`Gr00tN1d6`, Eagle
  backbone). It loads only with the N1.7 code: `$UH/git/gr00t-h` (commit d8369db plus the untracked
  `scripts/cmr_peg_transfer/`), environment `$UH/git/gr00t-h/.venv` (Python 3.10, torch 2.7.1+cu128).
  Whether RLinf's GR00T-H wrapper can load it has not been checked.
- Loading asks the Hugging Face Hub once for the backbone's tokenizer, even with a full cache: `HF_HUB_OFFLINE=0`
  and `HF_TOKEN` set (never print it). Cache used here: `HF_HOME=$UH/gr00t_h_peg_transfer/hf_home`.

## How it was trained

| | |
|---|---|
| Start | `nvidia/GR00T-H-N1.7` (`$UH/checkpoints/GR00T-H-N1.7`, revision 04938f86) |
| Data | Second realigned root (target lag +0.050 s), converted to LeRobot v2.1: `$UH/datasets/cmr_clinical_v30_realigned_p005_gr00t/drybox_peg_transfer` |
| Episodes | Train split only: 7–214 and 239–292 (262 episodes). **Val 0–6 and test 215–238 were not trained on** (mp1 was trained on all 293). |
| Failure data | None. Teleop episodes only. |
| Settings | 20,000 steps, global batch 32 on 8 GPUs, lr 2e-5 cosine, no warmup, backbone frozen; checkpoint taken at step 17,000 |
| Embodiment | `cmr_versius`; 60 Hz rows, action chunk 50 steps at 30 Hz (rows t+2 … t+100) |
| State | State dropout 1.0: the model does not use the proprioceptive state (as for mp1) |
| Video | 854×480 frames **without overlay**, resized to 236×414 and cropped to 224×392 by the processor |
| Normalization | `temporal_meanstd`, statistics of the train split, stored in the checkpoint's `statistics.json` |

## Prompts

Generated with the N1.6 project's logic (checked identical on 172,800 prompts): `"<state prefix>. <suffix>"`.

- Prefix from the row's own `observation.state` (arm linkage, instrument type and colour).
- Suffix from the phase label: left-to-right `pick up the peg with the left gripper, pass it to the right gripper, and
  place it with the right gripper`, right-to-left mirrored, otherwise `do the peg transfer task`.
- Code: `scripts/cmr_peg_transfer/peg_transfer_prompts.py`; the prompts are the column `instruction.text_with_state`
  of the dataset above.
- **These differ from `rlinf_policy_prompts_p005.json` in 8,200 frames** (4,824 train, 96 val, 3,280 test): the prefix
  follows the realigned state rows, and episode 215 has the other direction (3,098 of the test frames). Prompt this
  checkpoint with the dataset's column, or regenerate the table from it.

## Checkpoint selection

Open-loop evaluation as in the N1.6 project, on val episodes 0–6 only (query every 16 rows, MSE and MAE of the decoded
actions). `checkpoint-17000` has the best MAE (0.0322) and is within 2 % of the best MSE (0.01425; best is
`checkpoint-10000` with 0.01393). The curve is flat from step 8,000; the total is dominated by gripper open/close timing.
Table: `$UH/gr00t_h_peg_transfer/eval/cmr_peg_transfer_p005_n17/open_loop_val/summary.md`.

Not measured: success in the world model or on the robot, and any comparison with mp1.

## More detail

`scripts/cmr_peg_transfer/README.md` in `$UH/git/gr00t-h` (conversion, alignment checks, jobs, evaluation).
