"""Per-frame prompts of the CMR peg-transfer data, as the GR00T-H N1.6 peg-transfer fine-tune wrote them.

This reproduces the prompt logic of the previous fine-tune (checkout `versius_hq_gr00t_n1.6`, exp294), because
the downstream RL pipeline prompts the policy with these strings:

- `examples/CMR_Versius/utils/cmr_state_prompt_prefix.py`: the state prefix, built from the row's own
  `observation.state` (arm linkage, instrument type, arm colour);
- `examples/CMR_Versius/utils/create_peg_transfer_extra_clean_segments.py`: the suffix, chosen by the phase
  label of the frame (L2R / R2L; other labels and unlabelled frames as there).

    prompt = "<prefix>. <suffix>"

The instrument names are those of that checkout ("Fenestrated Grasper"). This repo's public helper
(`open_h/embodiments/cmr_versius/utils/cmr_state_prompt_prefix.py`) writes "Tool #13" instead and must not be
used for this data. The tables below are copied from the N1.6 checkout; keep them identical.
"""

from __future__ import annotations

import numpy as np


ARM_COLOR_START_IDX = 2  # observation.state[2:6]: arm_0_color .. arm_3_color
LINKED_LEFT_IDX, LINKED_RIGHT_IDX = 20, 21  # armlinkedtohaptic_left / right
INSTRTYPE_LEFT_IDX, INSTRTYPE_RIGHT_IDX = 22, 23

INSTRTYPE_NAMES: dict[int, str] = {
    0: "Cadiere Grasper",
    1: "Bipolar Maryland Grasper",
    2: "Needle Holder",
    3: "No instrument attached",
    4: "Fenestrated Grasper",
    5: "Instrument attached but not recognised",
    6: "Needle Driver",
    7: "Curved Scissors",
    8: "Monopolar Hook",
    9: "Monopolar Curved Scissor",
    10: "Ultrasonic Dissector",
    11: "Monopolar Hook",
    12: "Bipolar Fenestrated Grasper",
    13: "Fenestrated Grasper",
    14: "Monopolar Spatula",
    15: "Instrument",
    16: "Endoscope",
    17: "Endoscope",
    18: "Bipolar Maryland Grasper",
}
COLOR_NAMES: dict[int, str] = {
    0: "None", 1: "Green", 2: "Blue", 3: "Cyan", 4: "Orange", 5: "Purple", 6: "White", 7: "Pink",
}  # fmt: skip

# Phase labels of the labelling tool (meta/labels.json of the source recordings).
CASE_L2R, CASE_R2L, CASE_L, CASE_R, CASE_ERR = 1, 2, 3, 4, 5
PROMPT_SUFFIX_L2R = (
    "pick up the peg with the left gripper, pass it to the right gripper, "
    "and place it with the right gripper"
)
PROMPT_SUFFIX_R2L = (
    "pick up the peg with the right gripper, pass it to the left gripper, "
    "and place it with the left gripper"
)
PROMPT_SUFFIX_GENERIC = "do the peg transfer task"
CASE_TO_SUFFIX: dict[int, str] = {
    CASE_L2R: PROMPT_SUFFIX_L2R,
    CASE_R2L: PROMPT_SUFFIX_R2L,
    CASE_L: PROMPT_SUFFIX_GENERIC,
    CASE_R: PROMPT_SUFFIX_GENERIC,
}


def _controller_color(linked: int, arm_colors: list[int]) -> int:
    return int(arm_colors[linked]) if 0 <= linked < len(arm_colors) else 0


def state_prefix(state) -> str:
    """The CMR state prefix of one `observation.state` row (N1.6 `build_state_prefix_from_fields`)."""
    if len(state) < INSTRTYPE_RIGHT_IDX + 1:
        raise ValueError(f"Expected observation.state length >= {INSTRTYPE_RIGHT_IDX + 1}, got {len(state)}")
    linked_left, linked_right = int(round(state[LINKED_LEFT_IDX])), int(round(state[LINKED_RIGHT_IDX]))
    instr_left, instr_right = int(round(state[INSTRTYPE_LEFT_IDX])), int(round(state[INSTRTYPE_RIGHT_IDX]))
    arm_colors = [int(round(state[ARM_COLOR_START_IDX + i])) for i in range(4)]
    left_color = COLOR_NAMES.get(_controller_color(linked_left, arm_colors), "None")
    right_color = COLOR_NAMES.get(_controller_color(linked_right, arm_colors), "None")
    return ". ".join(
        [
            f"arm left: {linked_left}",
            f"left instrument: {INSTRTYPE_NAMES.get(instr_left, 'Instrument')} ({left_color})",
            f"arm right: {linked_right}",
            f"right instrument: {INSTRTYPE_NAMES.get(instr_right, 'Instrument')} ({right_color})",
        ]
    )


def cases_per_frame(length: int, first_frame: int, label_intervals: list[dict]) -> np.ndarray:
    """Phase label of every frame of an episode (N1.6 `assign_case_per_frame`).

    `label_intervals` are `{start_frame, end_frame, case}` in the frame numbering of the source recording, and
    `first_frame` is the episode's first frame in that numbering. Frames without a label get L2R, as in N1.6.
    """
    cases = np.full(length, CASE_L2R, dtype=np.int32)
    for interval in label_intervals:
        start = max(0, int(interval["start_frame"]) - first_frame)
        end = min(length, int(interval["end_frame"]) - first_frame)
        if end > start:
            cases[start:end] = int(interval["case"])
    if np.any(cases == CASE_ERR):
        raise ValueError("An ERR-labelled frame is inside the episode; ERR spans must have been removed")
    return cases


def build_prompts(states: np.ndarray, cases: np.ndarray) -> list[str]:
    """`"<prefix>. <suffix>"` for every row: prefix from the row's state, suffix from the frame's label."""
    if len(states) != len(cases):
        raise ValueError(f"{len(states)} state rows but {len(cases)} frame labels")
    cache: dict[tuple, str] = {}
    prompts = []
    for state, case in zip(states, cases):
        key = (*(int(round(v)) for v in state[ARM_COLOR_START_IDX : ARM_COLOR_START_IDX + 4]),
               *(int(round(v)) for v in state[LINKED_LEFT_IDX : INSTRTYPE_RIGHT_IDX + 1]), int(case))  # fmt: skip
        if key not in cache:
            cache[key] = f"{state_prefix(state)}. {CASE_TO_SUFFIX.get(int(case), PROMPT_SUFFIX_GENERIC)}"
        prompts.append(cache[key])
    return prompts
