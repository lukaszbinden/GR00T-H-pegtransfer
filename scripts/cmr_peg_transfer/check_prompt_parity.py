"""Check that peg_transfer_prompts.py writes what the GR00T-H N1.6 checkout writes.

    python scripts/cmr_peg_transfer/check_prompt_parity.py <path to the versius_hq_gr00t_n1.6 checkout>

Compares the state prefix on every combination of linkage and instrument values, the phase suffixes, and the
complete prompt of the N1.6 builder (`create_peg_transfer_extra_clean_segments.build_prompt`).
"""

import importlib.util
import itertools
from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
import peg_transfer_prompts as new  # noqa: E402


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    utils = Path(sys.argv[1]) / "examples/CMR_Versius/utils"
    sys.path.insert(0, str(utils))
    old_prefix = load(utils / "cmr_state_prompt_prefix.py", "old_prefix")
    old_builder = load(utils / "create_peg_transfer_extra_clean_segments.py", "old_builder")
    assert new.INSTRTYPE_NAMES == old_prefix.INSTRTYPE_NAMES and new.COLOR_NAMES == old_prefix.COLOR_NAMES
    assert new.CASE_TO_SUFFIX == old_builder.CASE_TO_SUFFIX
    checked = 0
    for linked_left, linked_right, instr_left, instr_right in itertools.product(
        range(-1, 5), range(-1, 5), range(0, 20), range(0, 20)
    ):
        for colors in ((6, 4, 5, 0), (1, 2, 3, 7), (0, 0, 0, 9)):
            state = np.zeros(70)
            state[2:6] = colors
            state[20:24] = [linked_left, linked_right, instr_left, instr_right]
            for case in (1, 2, 3, 4):
                want = old_builder.build_prompt(state, case)
                got = new.build_prompts(state[None], np.array([case]))[0]
                assert got == want, (got, want)
                checked += 1
    segments = [(10, 40, 2), (40, 70, 1), (90, 120, 4)]
    want = old_builder.assign_case_per_frame(20, 110, segments)
    got = new.cases_per_frame(90, 20, [{"start_frame": a, "end_frame": b, "case": c} for a, b, c in segments])
    assert np.array_equal(got, want)
    print(f"prompt parity with the N1.6 checkout: {checked} prompts identical; frame labels identical")


if __name__ == "__main__":
    main()
