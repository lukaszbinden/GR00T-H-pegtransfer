# Fine-tuning GR00T-H-N1.7 on the realigned CMR Versius peg-transfer data

Setup of 12 December 2026. The fine-tune uses the teleoperated peg-transfer
recordings **with the command-video realignment applied** and no failure-rig data.

## The alignment fix and how it reaches GR00T-H

In the source root (`datasets/cmr_clinical_v30/drybox_peg_transfer`) the video runs ahead of the commands by
0.53 s in the median. The fix is the **second realigned root** (target lag +0.050 s), built and cross-checked
on 11 December 2026 (`30Hz-peg-transfer_c3hen/handoff_peg_transfer_second_realignment.md`); the world model
wm14 was trained on it. This setup reuses that root, so policy and world model see the same pairing.

That root is LeRobot v3.0 (several episodes per MP4, 1080p). GR00T-H's loader reads v2.1 and decodes row `r`
of an episode as **frame `r` of the episode's own file**, so the pairing depends on where each video is cut.
`convert_realigned_to_gr00t.py` therefore:

- cuts every episode by decoded frame count and re-encodes it (854 x 480, H.264, keyframe every 15 frames).
  The repo's `scripts/lerobot_conversion/convert_v3_to_v2.py` cuts with a stream copy, which starts at a
  keyframe and would shift the pairing again; it is not used here;
- writes the telemetry rows unchanged and checks them against the source rows;
- checks the pairing through the loader's decoder: 12 sampled frames of each new file are compared with the
  source frames 8 before to 8 after the expected one; the expected frame must be the closest, unless the
  scene is still (`meta/conversion.json`). `--verify-only` repeats the checks on a finished dataset;
- refuses an existing output folder, so files of two builds are never mixed.

Nothing else is shifted. `cmr_versius_config.py` reads the state at row `t` and the actions at rows
`t+2 ... t+100` (30 Hz, 50 steps), with the frame of row `t`.

## Paths

`UH` is the work root of the setup. Export it in the shell before submitting a job (`export UH=<work root>`); `slurm/env.sh` derives every other path from it.

| What | Path |
|---|---|
| Realigned source (v3.0, 1080p) | `$UH/datasets/cmr_clinical_v30_realigned_p005/drybox_peg_transfer` |
| **Training dataset (v2.1, 480p)** | `$UH/datasets/cmr_clinical_v30_realigned_p005_gr00t/drybox_peg_transfer` |
| **Warm start** `nvidia/GR00T-H-N1.7`, revision `04938f8` | `$UH/checkpoints/GR00T-H-N1.7` |
| `nvidia/GR00T-H` (N1.6-based, revision `2143f15`); not loadable by this checkout | `$UH/checkpoints/GR00T-H` |
| Work area: uv, caches, backbone, logs, outputs | `$UH/gr00t_h_peg_transfer` |
| Python environment | `.venv` of this checkout (Python 3.10, built in the container) |

`nvidia/GR00T-H` is a `Gr00tN1d6` model (Eagle backbone) and needs the `GR00T-H-N1.6` branch. GR00T-H-N1.7 was chosen
for this checkout on 12 December 2026.

## Data decisions

- **Episodes:** all 293 are kept, including the nine with a residual lag of up to 0.15 s (the view of both
  sides in the realignment handover).
- **Split:** wm14's and wm15's (`c3hen_peg_transfer/split_wm14b/split_manifest.json`; it equals
  `30Hz-peg-transfer_c3hen/cmr_pt_split_doc.md`: train 7-214 and 239-292, val 0-6, test 215-238), written into `meta/info.json` as
  `splits`: train 262 episodes, val 7, test 24. Training and the statistics use `--include-splits train`.
  The test episodes stay unseen, as for the world model. Ranges follow `gr00t/data/split_utils.py`
  (`a:b` includes `b`).
- **Prompts:** identical to the previous GR00T-H (N1.6) peg-transfer fine-tune, because the RL pipeline
  depends on them. `peg_transfer_prompts.py` reproduces that checkout's logic
  (`cmr_state_prompt_prefix.py` + `create_peg_transfer_extra_clean_segments.py`): state prefix from the row's
  own `observation.state`, with its instrument names ("Fenestrated Grasper"), then the phase suffix of the
  frame's L2R / R2L label ("pick up the peg with the left gripper, pass it to the right gripper, and place it
  with the right gripper"). `check_prompt_parity.py` compares the module with the N1.6 checkout: 172,800
  prompts identical. The root's own text is kept as `instruction.text`. This repo's public helper
  (`open_h/.../cmr_state_prompt_prefix.py`) writes "Tool #13" and is not used.
  - Text handling at training time is the same in both repos (lower-cased, punctuation removed), and the
    modality mapping (`modality.json`) is byte-identical.
  - Against the RL pipeline's prompt table (`rlinf_policy_prompts_p005.json`, the N1.6 training prompts kept
    with their video frame) 8,200 of 657,194 frames differ: 4,824 train, 96 val, 3,280 test. Two causes.
    (1) The prefix follows the row's state, which the realignment moved against the video, so around each
    arm-linkage change about 0.6 s of frames carry the other prefix (5,102 frames). (2) Episode 215 (test):
    the labels say right-to-left, as in the N1.6 training data; the table corrects it to left-to-right
    (3,098 frames). The table is only compared against (`meta/conversion.json`), not used.
- **No failure data:** the dataset holds the teleoperated root only. None of the failure-rig roots of the
  world-model training (`drybox_peg_transfer_failures_*`) and no recovery set is included. (The N1.6 run
  exp294 also trained on `drybox_pegs_recoveries_clean_labels_w_overlays`; that is left out on purpose.)
- **Normalization:** `stats.json`, `relative_stats.json` and `temporal_stats.json` are computed on the train
  episodes of this dataset and replace the checkpoint's `cmr_versius` statistics during the fine-tune
  (the repo's default, `override_pretraining_statistics`). The run saves them with its checkpoints.

## Jobs

All in `slurm/`, settings in `slurm/env.sh`. One node with 8 GPUs each; the container is
`pytorch26.01-ffmpeg6.1`, with the user root mounted at its host path. Submit from the repository root with `UH`
exported. The scripts name no Slurm account and write their log into the submission folder; pass
`--account=<account>` and `--output=<folder>/%x-%j.out --error=<folder>/%x-%j.out` to `sbatch` as the cluster needs.

| Script | What it does |
|---|---|
| `setup_env.sbatch` | `uv sync` in the container; downloads the backbone `nvidia/Cosmos-Reason2-2B` (gated) into `$WH/hf_home`. Done. |
| `prep_data.sbatch` | conversion, pairing check, statistics (`STEPS="verify stats"` re-checks an existing dataset). Done. |
| `train.sbatch` | the fine-tune. Needs `HF_TOKEN` in the submitting shell: transformers 4.57.3 queries the Hub for the gated backbone's model card even with a full cache, so the jobs cannot run with `HF_HUB_OFFLINE=1`. |

```bash
cd $UH/git/gr00t-h
# smoke test
sbatch --export=ALL,NAME=smoke,MAX_STEPS=20,SAVE_STEPS=10 --time=00:30:00 scripts/cmr_peg_transfer/slurm/train.sbatch
# the run; submit again after a time limit, it resumes from the last checkpoint
sbatch scripts/cmr_peg_transfer/slurm/train.sbatch
```

Defaults of `train.sbatch` (all overridable, see its header): 20,000 steps, global batch 32 on 8 GPUs,
learning rate 2e-5 without warm-up (the values of the earlier N1.6 peg-transfer fine-tune), checkpoint every
1,000 steps, backbone frozen, projector and action head trained. Image size 236 x 414 with a 224 x 392 crop,
rotation 5 degrees, colour jitter and state dropout 1.0 for `cmr_versius` are GR00T-H's own training values.
Outputs: `$WH/outputs/<NAME>`.

## Differences from the N1.6 fine-tune (exp294) that remain

- Data: realigned, 1080p source scaled to 854 x 480 without the text-box overlay of exp294's videos (the RL
  pipeline feeds the policy frames without overlay); teleoperated successes only; train split only.
- `coarse_pixel_dropout_prob: 0.5` of exp294 does not exist in this repo and is not applied.
- 20,000 steps instead of 40,000 (exp294's used checkpoint was 16,000). Action normalization is this repo's
  `temporal_meanstd`, as for GR00T-H-N1.7 itself.

## Checks done (12 and 13 December 2026)

- Both checkpoints: sha256 of the weight files equals the Hub's.
- Conversion (jobs 2577304 and 2577333, `meta/conversion.json`): 293 episodes, 657,194 rows; telemetry of
  every episode equals the realigned source rows; 3,516 sampled frames: 3,477 closest to their own source
  frame, 39 in still scenes, 0 mismatches; every file starts at time 0, has its episode's frame count, and
  returns the same frame by index and by timestamp; source timestamps equal index / 60 throughout. Neither
  the source nor the new videos carry colour tags, so both decode with the same matrix.
- The statistics have the shapes of the checkpoint's own `cmr_versius` statistics (pose actions: 50 x 3,
  translation only).
- Smoke test (job 2577387): 20 steps on 8 H100, 262 train episodes, clutch filter removes 2.2 % of 559,152
  start rows, loss 0.22 -> 0.21, checkpoints written; the run's saved statistics are the dataset's. About
  1.3 steps/s. Its outputs are deleted.
- A first build of 12 December used the RL prompt table as prompts; it was replaced by the build above.

## The run

`cmr_peg_transfer_p005_n17`, started 13 December 2026: jobs 2580151, 2580152, 2580153 (chained with
`afterany`; each resumes from the last checkpoint). Outputs: `$WH/outputs/cmr_peg_transfer_p005_n17`,
checkpoint every 1,000 steps, all 20 kept. No checkpoint selection has been done; select on the val episodes
(0-6), never on the test episodes (215-238).

Not done: nothing is committed, and `ruff` was not run on the new files (the dev extras are not installed in
`.venv`).

## Checkpoint selection (open loop, validation episodes)

`open_loop_eval_val.py` (job `slurm/eval_val.sbatch`) follows the N1.6 project's
`scripts/deployment/server_client_validation.py`: every validation episode (0–6) is replayed in full, the
policy is queried every 16 rows, the first 16 predicted steps are compared with the recorded actions
(decoded, absolute), and the episode means of MSE and MAE are averaged per checkpoint. The policy is loaded
in the process instead of behind the inference server. Test episodes are refused.

- `n16` is the N1.6 number as it is: predicted step j against row t+j. For cmr_versius the model predicts
  row t+2(j+1), so `aligned` compares with that row; both rank the checkpoints almost the same.
- The total is dominated by the gripper (MSE about 0.11 on a 0-to-1 signal, translation about 6e-5): the
  gripper opens and closes abruptly and the model, which does not see the state, times these events
  differently from the recording. Decoding was checked and is fine; on a train episode the error is 2–4
  times lower.
- Results: `$WH/eval/cmr_peg_transfer_p005_n17/open_loop_val/summary.md`. Best N1.6 MSE checkpoint-10000,
  best N1.6 MAE checkpoint-17000; flat from about step 8000. Checkpoints 1000 and 2000 were deleted by the
  checkpoint limit when the two spare chained jobs resumed the finished run (checkpoint-20001/20002 are
  those one-step resumptions and are not evaluated); `train.sbatch` now exits for a finished run.
- The sampling noise of the policy is not seeded, so repeated evaluations differ slightly.

## Inference example

`run_inference_example.py` loads a checkpoint with `Gr00tPolicy` and queries it on sample observations (one
frame with its `action` and `observation.state` rows per sample, listed in `samples.json`). Its
`build_observation` builds the policy input from one endoscope frame and the current telemetry rows, with the
prompt from `peg_transfer_prompts.py`; it gives the same states and prompt as the training loader for the same
step.

```bash
uv run python scripts/cmr_peg_transfer/run_inference_example.py \
  --checkpoint <checkpoint folder> --samples <sample folder>
```
