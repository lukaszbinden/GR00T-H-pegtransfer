"""Convert the realigned CMR peg-transfer root (LeRobot v3.0) to the layout GR00T-H trains on (v2.1).

The source is the *second realigned root* (`cmr_clinical_v30_realigned_p005/drybox_peg_transfer`): row ``r`` of an
episode stores the frame ``r`` together with the commands that produced it (command-video lag +0.050 s). In that
root one MP4 holds several episodes; an episode's first frame is ``from_timestamp * fps`` of its file.

GR00T-H's loader (`gr00t/data/dataset/lerobot_episode_loader.py`) reads LeRobot v2.1: one parquet and one MP4 per
episode, and it addresses the video by *frame index*: row ``r`` is decoded as frame ``r`` of the episode's file.
The pairing fixed by the realignment therefore lives in the cut of the video. This script cuts by decoded frame
count and re-encodes (no stream copy: a copy starts at a keyframe and would shift the pairing by up to a GOP),
and then checks the pairing through the loader's own decoder.

What it writes under ``--dst``:

- ``data/chunk-000/episode_XXXXXX.parquet``: the episode's rows; telemetry, indices and timestamps unchanged.
  The language column ``instruction.text_with_state`` is rewritten with the prompt logic of the GR00T-H N1.6
  peg-transfer fine-tune (``peg_transfer_prompts.py``): state prefix from the row's own ``observation.state``
  + phase suffix from the frame's L2R/R2L label (``provenance/episode_mapping.json``). The root's own text
  ("Transfer a peg from left to right.") is kept as ``instruction.text``. ``--compare-prompt-table`` reports
  how these prompts differ from a per-frame prompt table (the RL pipeline's), without using it.
- ``videos/chunk-000/observation.images.endoscope/episode_XXXXXX.mp4``: frames ``[start, start + length)`` of
  the source file, scaled to ``--height`` (default 480; the model sees 224 x 392), H.264, constant frame rate.
- ``meta/``: ``info.json`` (v2.1, with ``splits`` taken from the world-model split manifest), ``episodes.jsonl``,
  ``tasks.jsonl``, ``modality.json`` (the repo's CMR Versius mapping) and ``conversion.json``.
- ``provenance/``: copied from the source root.

Statistics (``stats.json``, ``relative_stats.json``, ``temporal_stats.json``) are not written here; see
``scripts/cmr_peg_transfer/README.md``.

Usage::

    python scripts/cmr_peg_transfer/convert_realigned_to_gr00t.py \
        --src  <realigned v3.0 root> --dst <new v2.1 root> \
        --split-manifest <split_manifest.json> --workers 64

``--dst`` must not exist: a rerun never mixes files of two builds.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from peg_transfer_prompts import CASE_L2R, CASE_R2L, build_prompts, cases_per_frame  # noqa: E402

VIDEO_KEY = "observation.images.endoscope"
PROMPT_COLUMN = "instruction.text_with_state"  # the language key of open_h/embodiments/cmr_versius/modality.json
ORIGINAL_TEXT_COLUMN = "instruction.text"
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
CHUNKS_SIZE = 1000
REPO_ROOT = Path(__file__).resolve().parents[2]
MODALITY_JSON = REPO_ROOT / "open_h/embodiments/cmr_versius/modality.json"


def to_ranges(indices: list[int]) -> str:
    """Episode indices as the range list `gr00t/data/split_utils.py` parses ("a:b" with b inclusive)."""
    indices = sorted(set(int(i) for i in indices))
    parts, start, prev = [], indices[0], indices[0]
    for i in indices[1:] + [None]:
        if i is not None and i == prev + 1:
            prev = i
            continue
        parts.append(f"{start}:{prev}")
        if i is not None:
            start = prev = i
    return ", ".join(parts)


def load_splits(manifest_path: Path, src: Path, total_episodes: int) -> dict[str, list[int]]:
    """The train/val/test episodes of this root from the world-model split manifest."""
    manifest = json.loads(manifest_path.read_text())
    entries = [e for key, e in manifest["roots"].items() if Path(key).parts[-2:] == src.parts[-2:]]
    if len(entries) != 1:
        raise ValueError(f"{manifest_path}: expected one entry for {'/'.join(src.parts[-2:])}, got {len(entries)}")
    entry = entries[0]
    if entry["total_episodes"] != total_episodes:
        raise ValueError(f"Split manifest lists {entry['total_episodes']} episodes, the root has {total_episodes}")
    splits = {name: sorted(int(i) for i in eps) for name, eps in entry["splits"].items()}
    seen = sorted(i for eps in splits.values() for i in eps)
    if seen != list(range(total_episodes)):
        raise ValueError("The splits of the manifest do not cover every episode exactly once")
    return splits


def encode_episode(job: dict) -> dict:
    """Write one episode's video: frames [start, start + length) of the source file, by decoded frame count."""
    import av
    from av.video.reformatter import Interpolation

    dst = Path(job["dst"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    fps, start, length = job["fps"], job["start"], job["length"]
    max_err, written = 0.0, 0
    with av.open(job["src"]) as src, av.open(str(tmp), "w") as out:
        in_stream = src.streams.video[0]
        in_stream.thread_type = "AUTO"
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = job["width"], job["height"], "yuv420p"
        stream.time_base = Fraction(1, fps)
        stream.options = {"crf": str(job["crf"]), "preset": "medium", "g": str(job["gop"]), "bf": "0"}
        first_time = None
        for index, frame in enumerate(src.decode(in_stream)):
            if first_time is None:
                first_time = frame.time
            if index >= start + length:
                break
            if index < start:
                continue
            # The source root addresses frames as index / fps; a file with gaps or a variable rate would break
            # that, so every frame's timestamp is compared with its index.
            max_err = max(max_err, abs((frame.time - first_time) - index / fps))
            scaled = frame.reformat(
                width=job["width"], height=job["height"], format="yuv420p", interpolation=Interpolation.AREA
            )
            scaled.pts, scaled.time_base = written, Fraction(1, fps)
            for packet in stream.encode(scaled):
                out.mux(packet)
            written += 1
        for packet in stream.encode():
            out.mux(packet)
    if written != length:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Episode {job['episode_index']}: wrote {written} frames, expected {length} ({job['src']})")
    if max_err > 0.5 / fps:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Episode {job['episode_index']}: source timestamps deviate from index / fps by {max_err:.4f} s")
    os.replace(tmp, dst)
    return {"episode_index": job["episode_index"], "max_pts_error_s": max_err, "first_time_s": float(first_time)}


SEARCH = 8  # frames searched on either side of the expected source frame


def verify_episode(job: dict) -> dict:
    """Check one episode's video against the source through the loader's decoder (torchcodec, by frame index).

    For sampled rows r, frame r of the new file is compared with the source frames start + r - 8 ... + 8
    (scaled the same way). Outcomes per row:

    - "match": the expected source frame start + r is the closest one;
    - "static": another source frame is closest, but that frame and the expected one differ from each other
      by less than the encoding error, so the comparison cannot tell them apart. This happens where the
      scene does not move (x264 also copies still regions from earlier frames, which favours them);
    - mismatch: anything else, or an expected-frame PSNR below 30 dB.

    The new file must also hold exactly `length` frames, start at time 0 and return the same frame by index
    and by timestamp.
    """
    import cv2
    from torchcodec.decoders import VideoDecoder

    start, length = job["start"], job["length"]
    new = VideoDecoder(job["dst"], device="cpu", dimension_order="NHWC", num_ffmpeg_threads=1)
    old = VideoDecoder(job["src"], device="cpu", dimension_order="NHWC", num_ffmpeg_threads=1)
    result = {"episode_index": job["episode_index"], "match": 0, "static": 0, "mismatch": [], "psnr": [], "offsets": []}
    if new.metadata.num_frames != length:
        result["mismatch"].append(f"frame count {new.metadata.num_frames} != length {length}")
        return result
    if abs(new.metadata.begin_stream_seconds) > 1e-6:
        result["mismatch"].append(f"video starts at {new.metadata.begin_stream_seconds} s, not 0")
    source_frames = old.metadata.num_frames
    rows = sorted(set(int(r) for r in np.linspace(0, length - 1, job["samples"]).round()))
    for row in rows:
        frame = new.get_frames_at(indices=[row]).data.numpy()[0]
        by_time = new.get_frames_played_at(seconds=[row / job["fps"] + 1e-4]).data.numpy()[0]
        if not np.array_equal(frame, by_time):
            result["mismatch"].append(f"row {row}: frame by timestamp differs from frame by index")
        got = frame.astype(np.float32)
        low, high = max(0, start + row - SEARCH), min(source_frames - 1, start + row + SEARCH)
        candidates = old.get_frames_at(indices=list(range(low, high + 1))).data.numpy()
        scaled = [
            cv2.resize(f, (got.shape[1], got.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
            for f in candidates
        ]
        mse = np.array([np.mean((got - f) ** 2) for f in scaled])
        source_gap = float(np.mean((scaled[int(np.argmin(mse))] - scaled[start + row - low]) ** 2))
        expected = float(mse[start + row - low])
        offset = int(np.argmin(mse)) + low - (start + row)
        psnr = 10 * np.log10(255.0**2 / max(expected, 1e-9))
        result["psnr"].append(psnr)
        result["offsets"].append(offset)
        if psnr < 30:
            result["mismatch"].append(f"row {row}: PSNR to its source frame {psnr:.1f} dB")
        elif offset == 0:
            result["match"] += 1
        elif source_gap <= expected:
            result["static"] += 1
        else:
            result["mismatch"].append(
                f"row {row}: closest source frame is {offset:+d} (mse {mse.min():.2f} against {expected:.2f}; "
                f"the two source frames differ by {source_gap:.2f})"
            )
    return result


def load_prompt_table(path: Path, src: Path, lengths: dict[int, int]) -> dict[int, list[str]]:
    """Per-frame prompts of every episode from a run-length table (runs: [start, end_exclusive, prompt_index])."""
    table = json.loads(path.read_text())
    if Path(table["rl_dataset"]).parts[-2:] != src.parts[-2:]:
        raise ValueError(f"{path} was built for {table['rl_dataset']}, not for {src}")
    prompts, result = table["prompts"], {}
    for index, length in lengths.items():
        entry = table["episodes"][str(index)]
        if entry["length"] != length:
            raise ValueError(f"Prompt table: episode {index} has {entry['length']} frames, the root has {length}")
        frames: list[str] = []
        for start, end, prompt_index in entry["runs"]:
            if start != len(frames) or end <= start:
                raise ValueError(f"Prompt table: episode {index} has a gap or an empty run at frame {start}")
            frames.extend([prompts[prompt_index]] * (end - start))
        if len(frames) != length:
            raise ValueError(f"Prompt table: the runs of episode {index} cover {len(frames)} of {length} frames")
        result[index] = frames
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", type=Path, required=True, help="Realigned LeRobot v3.0 root")
    parser.add_argument("--dst", type=Path, required=True, help="New LeRobot v2.1 root")
    parser.add_argument("--split-manifest", type=Path, required=True, help="split_manifest.json of the world model")
    parser.add_argument("--compare-prompt-table", type=Path, default=None,
                        help="Report the differences to this per-frame prompt table (it is not used)")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--gop", type=int, default=15, help="Keyframe interval; short, the loader reads single frames")
    parser.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 8))
    parser.add_argument("--verify-samples", type=int, default=12, help="Rows checked per episode")
    parser.add_argument("--verify-only", action="store_true",
                        help="Re-run the checks on an existing --dst and update meta/conversion.json")
    parser.add_argument("--max-episodes", type=int, default=None, help="Only the first N episodes (smoke test)")
    args = parser.parse_args()
    src, dst = args.src.resolve(), args.dst.resolve()
    began = time.time()
    build = not args.verify_only
    if build and dst.exists():
        raise SystemExit(f"{dst} exists. Give a new --dst; files of two builds are never mixed.")
    if not build and not (dst / "meta/conversion.json").exists():
        raise SystemExit(f"--verify-only: {dst} holds no finished conversion")

    info = json.loads((src / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError(f"{src} is {info['codebase_version']}, expected v3.0")
    if "realignment" not in info:
        raise ValueError(f"{src} is not a realigned root (meta/info.json has no 'realignment' entry)")
    fps = int(info["fps"])
    video_feature = info["features"][VIDEO_KEY]
    src_h, src_w = video_feature["shape"][:2]
    height = args.height
    width = int(round(src_w * height / src_h / 2)) * 2

    episodes = pd.concat(
        [pd.read_parquet(p) for p in sorted((src / "meta/episodes").glob("*/*.parquet"))]
    ).sort_values("episode_index")
    episodes = episodes.to_dict("records")
    if [e["episode_index"] for e in episodes] != list(range(info["total_episodes"])):
        raise ValueError("Episode metadata is not 0..total_episodes-1")
    splits = load_splits(args.split_manifest, src, info["total_episodes"])
    if args.max_episodes:
        episodes = episodes[: args.max_episodes]

    tasks = pd.read_parquet(src / "meta/tasks.parquet")
    task_names = tasks["task"] if "task" in tasks.columns else pd.Series(tasks.index, index=tasks.index)
    task_of = {int(i): str(t) for i, t in zip(tasks["task_index"], task_names)}

    # --- telemetry: one parquet per episode, rows unchanged ---------------------------------------------------
    table = pa.concat_tables([pq.read_table(p) for p in sorted((src / "data").glob("*/*.parquet"))])
    if table.num_rows != info["total_frames"]:
        raise ValueError(f"Data files hold {table.num_rows} rows, info.json says {info['total_frames']}")
    if not np.array_equal(table["index"].to_numpy(), np.arange(table.num_rows)):
        raise ValueError("The dataset index is not contiguous")
    mapping = {int(m["episode_index"]): m for m in json.loads((src / "provenance/episode_mapping.json").read_text())}
    table_of = None
    if args.compare_prompt_table:
        table_of = load_prompt_table(
            args.compare_prompt_table, src, {int(e["episode_index"]): int(e["length"]) for e in episodes}
        )
    prompt_counts: dict[str, int] = {}
    table_diff = {"frames": 0, "episodes": {}}
    text_disagrees = 0
    jobs, episode_lines, total = [], [], 0
    for episode in episodes:
        index, length = int(episode["episode_index"]), int(episode["length"])
        rows = table.slice(int(episode["dataset_from_index"]), length)
        if not np.all(rows["episode_index"].to_numpy() == index):
            raise ValueError(f"Episode {index}: rows of another episode in its index range")
        if not np.array_equal(rows["frame_index"].to_numpy(), np.arange(length)):
            raise ValueError(f"Episode {index}: frame_index is not 0..length-1")
        # Prompts, as in the N1.6 fine-tune: prefix from the row's state, suffix from the frame's phase label.
        # Row r shows the source recording's frame source_start_frame + r.
        entry = mapping[index]
        if int(entry["length"]) != length:
            raise ValueError(f"Episode {index}: provenance/episode_mapping.json has another length")
        cases = cases_per_frame(length, int(entry["source_start_frame"]), entry["source_label_intervals"])
        states = np.stack(rows["observation.state"].to_numpy(zero_copy_only=False))
        prompts = build_prompts(states, cases)
        original = rows[PROMPT_COLUMN].to_pylist()
        # The root's own text is derived from the same labels; a disagreement means the mapping is off.
        for text, case in zip(original, cases):
            direction = {CASE_L2R: "left to right", CASE_R2L: "right to left"}.get(int(case))
            text_disagrees += direction is not None and direction not in text
        position = rows.schema.get_field_index(PROMPT_COLUMN)
        rows = rows.append_column(ORIGINAL_TEXT_COLUMN, rows[PROMPT_COLUMN])
        rows = rows.set_column(position, PROMPT_COLUMN, pa.array(prompts, type=pa.string()))
        for prompt in prompts:
            prompt_counts[prompt] = prompt_counts.get(prompt, 0) + 1
        if table_of is not None:
            differing = sum(a != b for a, b in zip(prompts, table_of[index]))
            if differing:
                table_diff["frames"] += differing
                table_diff["episodes"][index] = differing
        path = dst / DATA_PATH.format(episode_chunk=index // CHUNKS_SIZE, episode_index=index)
        if build:
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(rows, path)
        elif pd.read_parquet(path, columns=[PROMPT_COLUMN])[PROMPT_COLUMN].tolist() != prompts:
            raise SystemExit(f"Episode {index}: the prompts on disk are not those of peg_transfer_prompts.py")
        task_indices = sorted(set(rows["task_index"].to_pylist()))
        episode_lines.append({"episode_index": index, "tasks": [task_of[i] for i in task_indices], "length": length})

        start_exact = float(episode[f"videos/{VIDEO_KEY}/from_timestamp"]) * fps
        start = int(round(start_exact))
        if abs(start_exact - start) > 1e-3:
            raise ValueError(f"Episode {index}: from_timestamp is not a whole frame ({start_exact})")
        source_video = src / info["video_path"].format(
            video_key=VIDEO_KEY,
            chunk_index=int(episode[f"videos/{VIDEO_KEY}/chunk_index"]),
            file_index=int(episode[f"videos/{VIDEO_KEY}/file_index"]),
        )
        jobs.append(
            {
                "episode_index": index, "src": str(source_video), "start": start, "length": length, "fps": fps,
                "dst": str(dst / VIDEO_PATH.format(episode_chunk=index // CHUNKS_SIZE, video_key=VIDEO_KEY, episode_index=index)),
                "width": width, "height": height, "crf": args.crf, "gop": args.gop, "samples": args.verify_samples,
            }
        )
        total += length
    del table
    if text_disagrees:
        raise SystemExit(f"{text_disagrees} frames: the phase label and the root's instruction text disagree")
    print(f"telemetry: {len(jobs)} episodes, {total} rows {'written' if build else 'planned; prompts on disk checked'}", flush=True)

    # --- videos -------------------------------------------------------------------------------------------------
    max_err, max_first_time, done = 0.0, 0.0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(encode_episode, job) for job in jobs] if build else []):
            encoded = future.result()
            max_err = max(max_err, encoded["max_pts_error_s"])
            max_first_time = max(max_first_time, abs(encoded["first_time_s"]))
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"videos: {done}/{len(jobs)} ({time.time() - began:.0f} s)", flush=True)

    # --- meta ---------------------------------------------------------------------------------------------------
    meta = dst / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    features = json.loads(json.dumps(info["features"]))
    features[VIDEO_KEY]["shape"] = [height, width, 3]
    features[VIDEO_KEY]["info"].update({"video.height": height, "video.width": width, "video.codec": "h264"})
    features[ORIGINAL_TEXT_COLUMN] = dict(features[PROMPT_COLUMN])
    kept = {e["episode_index"] for e in episode_lines}
    new_info = {
        "codebase_version": "v2.1",
        "robot_type": info["robot_type"],
        "total_episodes": len(episode_lines),
        "total_frames": total,
        "total_tasks": len(task_of),
        "total_videos": len(episode_lines),
        "total_chunks": (len(episode_lines) - 1) // CHUNKS_SIZE + 1,
        "chunks_size": CHUNKS_SIZE,
        "fps": fps,
        # Ranges as gr00t/data/split_utils.py reads them: "a:b" includes b.
        "splits": {name: to_ranges([i for i in eps if i in kept]) for name, eps in splits.items() if kept & set(eps)},
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": features,
        "converted_from": str(src),
        "realigned_from": info.get("realigned_from"),
        "realignment": info["realignment"],
        "split_source": str(args.split_manifest),
        "prompt_source": "scripts/cmr_peg_transfer/peg_transfer_prompts.py (GR00T-H N1.6 logic: state prefix of "
        "the row + phase suffix of the frame's label)",
    }
    if build:
        (meta / "info.json").write_text(json.dumps(new_info, indent=2) + "\n")
        (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episode_lines))
        (meta / "tasks.jsonl").write_text(
            "".join(json.dumps({"task_index": i, "task": t}) + "\n" for i, t in sorted(task_of.items()))
        )
        shutil.copyfile(MODALITY_JSON, meta / "modality.json")
        if (src / "provenance").is_dir():
            shutil.copytree(src / "provenance", dst / "provenance", dirs_exist_ok=True)
    elif json.loads((meta / "info.json").read_text()) != json.loads(json.dumps(new_info)):
        raise SystemExit("--verify-only: meta/info.json is not what this conversion would write")

    # --- checks -------------------------------------------------------------------------------------------------
    # Telemetry: the written files, read the way the loader reads them, equal the source rows.
    source_table = pa.concat_tables(
        [pq.read_table(p, columns=["action", "observation.state"]) for p in sorted((src / "data").glob("*/*.parquet"))]
    )
    for episode, line in zip(episodes, episode_lines):
        index = line["episode_index"]
        frame = pd.read_parquet(dst / DATA_PATH.format(episode_chunk=index // CHUNKS_SIZE, episode_index=index))
        want = source_table.slice(int(episode["dataset_from_index"]), line["length"])
        for name in ("action", "observation.state"):
            if not np.array_equal(np.stack(frame[name].to_numpy()), np.stack(want[name].to_numpy(zero_copy_only=False))):
                raise AssertionError(f"Episode {index}: {name} differs from the source rows")
    print(f"telemetry check: {len(episode_lines)} episodes equal the source rows", flush=True)
    del source_table

    counts = {"match": 0, "static": 0, "mismatch": 0}
    psnr, problems, offsets = [], [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(verify_episode, job) for job in jobs]):
            result = future.result()
            counts["match"] += result["match"]
            counts["static"] += result["static"]
            counts["mismatch"] += len(result["mismatch"])
            psnr.extend(result["psnr"])
            for offset in result["offsets"]:
                offsets[offset] = offsets.get(offset, 0) + 1
            problems.extend(f"episode {result['episode_index']}: {m}" for m in result["mismatch"])
    report = {
        "source": str(src),
        "episodes": len(episode_lines),
        "frames": total,
        "video": {"width": width, "height": height, "codec": "h264 (libx264)", "crf": args.crf, "gop": args.gop, "fps": fps},
        "max_source_timestamp_error_s": max_err,
        "max_source_first_frame_time_s": max_first_time,
        "pairing_check": {
            "method": f"frame r of each episode file (torchcodec, by index) against source frames start+r-{SEARCH} ... start+r+{SEARCH}",
            "rows_checked": sum(counts.values()),
            **counts,
            "closest_source_frame_offsets": {str(k): v for k, v in sorted(offsets.items())},
            "psnr_db_min": float(np.min(psnr)) if psnr else None,
            "psnr_db_median": float(np.median(psnr)) if psnr else None,
        },
        "splits": {name: len([i for i in eps if i in kept]) for name, eps in splits.items()},
        "prompt_source": new_info["prompt_source"],
        "prompt_frames": dict(sorted(prompt_counts.items(), key=lambda kv: -kv[1])),
        "prompt_table_comparison": None
        if table_of is None
        else {
            "table": str(args.compare_prompt_table),
            "frames_differing": table_diff["frames"],
            "episodes_differing": len(table_diff["episodes"]),
            "by_split": {
                name: sum(n for i, n in table_diff["episodes"].items() if i in set(eps)) for name, eps in splits.items()
            },
            "largest": dict(sorted(table_diff["episodes"].items(), key=lambda kv: -kv[1])[:10]),
        },
        "seconds": round(time.time() - began),
    }
    if not build:  # the encoding figures are those of the build
        previous = json.loads((meta / "conversion.json").read_text())
        for key in ("max_source_timestamp_error_s", "max_source_first_frame_time_s", "seconds"):
            report[key] = previous[key]
        report["verified_again"] = time.strftime("%Y-%m-%d %H:%M")
        max_first_time = report["max_source_first_frame_time_s"]
    (meta / "conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if max_first_time > 1e-6:
        problems.append(f"a source file starts at {max_first_time} s; frames are addressed as index / fps from 0")
    if problems:
        raise SystemExit("PAIRING CHECK FAILED:\n" + "\n".join(problems[:40]))
    print("conversion complete", flush=True)


if __name__ == "__main__":
    main()
