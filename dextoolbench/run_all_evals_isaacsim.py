"""Batch DexToolBench evaluation over all 24 combinations — Isaac Sim backend.

Clone of ``run_all_evals_isaacgym.py`` driving ``eval_isaacsim.py``. Each combination
runs in a fresh subprocess (Kit cannot cleanly tear down within a process,
same constraint as Isaac Gym). Run from the repo root:

    scripts/lab3.sh python dextoolbench/run_all_evals_isaacsim.py
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from termcolor import colored
from tqdm import tqdm


def log_info(text):
    print(colored(text, "cyan"))


script_path = Path(__file__).parent / "eval_isaacsim.py"
assert script_path.exists(), f"Script not found: {script_path}"
DATE_STR = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

object_category_to_object_names = {
    "hammer": ["claw_hammer", "mallet_hammer"],
    "spatula": ["flat_spatula", "spoon_spatula"],
    "eraser": ["flat_eraser", "handle_eraser"],
    "screwdriver": ["long_screwdriver", "short_screwdriver"],
    "marker": ["sharpie_marker", "staples_marker"],
    "brush": ["blue_brush", "red_brush"],
}

object_category_to_task_names = {
    "hammer": ["swing_down", "swing_side"],
    "spatula": ["serve_plate", "flip_over"],
    "eraser": ["wipe_smile", "wipe_c"],
    "screwdriver": ["spin_vertical", "spin_horizontal"],
    "marker": ["draw_smile", "write_c"],
    "brush": ["sweep_forward", "sweep_right"],
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--policy-dir", type=Path, default=Path("outputs/tianji_policy"),
                    help="Directory containing Tianji config.yaml and model.pth")
parser.add_argument("--sapg-block", "--sapg_block", type=int, help="Zero-based SAPG group (default: last)")
args = parser.parse_args()
POLICY_NAME_TO_PATH = {args.policy_dir.name: args.policy_dir}
DOWNSAMPLE_FACTOR = 1
NUM_EPISODES = 10

for policy_path in POLICY_NAME_TO_PATH.values():
    assert policy_path.exists(), f"Policy path not found: {policy_path}"

ALL_COMBINATIONS = []
for object_category, object_names in object_category_to_object_names.items():
    task_names = object_category_to_task_names[object_category]
    for object_name in object_names:
        for task_name in task_names:
            for policy_name in POLICY_NAME_TO_PATH:
                ALL_COMBINATIONS.append(
                    (object_category, object_name, task_name, policy_name)
                )

trajectories_dir = Path(__file__).parent / "trajectories"
for object_category, object_name, task_name, _ in ALL_COMBINATIONS:
    trajectory_path = (
        trajectories_dir / object_category / object_name / f"{task_name}.json"
    )
    assert trajectory_path.exists(), f"Trajectory path not found: {trajectory_path}"

print(
    f"Will evaluate {len(ALL_COMBINATIONS)} combinations for {NUM_EPISODES} episodes each"
)

total = len(ALL_COMBINATIONS)
for i, (object_category, object_name, task_name, policy_name) in tqdm(
    enumerate(ALL_COMBINATIONS), desc="Running evaluations", total=total
):
    start_time = time.time()
    log_info(
        f"{i}/{total} Running evaluation for {object_category} {object_name} {task_name} {policy_name}"
    )
    output_dir = Path(
        f"evals_isaacsim/{DATE_STR}/{object_category}/{object_name}/{task_name}/{policy_name}"
    )
    if args.sapg_block is not None:
        output_dir = output_dir / f"block_{args.sapg_block}"
    policy_path = POLICY_NAME_TO_PATH[policy_name]
    checkpoint_path = policy_path / "model.pth"
    config_path = policy_path / "config.yaml"

    output_dir.mkdir(parents=True, exist_ok=True)
    # Fresh subprocess per combination: Kit does not tear down cleanly in-process.
    cmd = [
        sys.executable, str(script_path),
        "--object_category", object_category,
        "--object_name", object_name,
        "--task_name", task_name,
        "--checkpoint_path", str(checkpoint_path),
        "--config_path", str(config_path),
        "--output_dir", str(output_dir),
        "--num_episodes", str(NUM_EPISODES),
        "--downsample_factor", str(DOWNSAMPLE_FACTOR),
    ]
    if args.sapg_block is not None:
        cmd.extend(["--sapg-block", str(args.sapg_block)])
    log_info(f"Running command: {cmd}")
    subprocess.run(cmd, check=True)
    log_info(f"{i}/{total} Done")
    log_info(f"Time taken for evaluation: {time.time() - start_time:.2f} seconds")
