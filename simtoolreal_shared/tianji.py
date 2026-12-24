"""Right Tianji M6 + REVO3. Positions in metres, joint targets in radians."""

from pathlib import Path

WORKSPACE_FILE = Path(__file__).resolve().parents[1] / "assets/tianji/workspace.npz"
ROBOT_USD = "assets/tianji/usd/TianjiRevo3Right.usdc"
# Pedestal origin is the plate underside. Casters extend 82 mm below it.
ROBOT_POS = (0.0, 0.65, 0.082)
# Clockwise 90 degrees from above. Pedestal +X points toward the table (-Y).
ROBOT_QUAT_XYZW = (0.0, 0.0, -0.7071067811865476, 0.7071067811865476)
ARM_NAMES = tuple(f"Joint{i}_R" for i in range(1, 8))
DIGITS = ("thumb", "index", "middle", "ring", "little")
FINGERTIP_LINK_NAMES = tuple(f"right_{digit}_DIP_link" for digit in DIGITS)
JOINT_NAMES_CANONICAL = ARM_NAMES + tuple(
    f"right_{digit}_{joint}_joint"
    for digit in DIGITS
    for joint in (("CMP", "CMR", "MCP", "PIP", "DIP") if digit == "thumb" else ("MPR", "MCP", "PIP", "DIP"))
)
# The table URDF origin is at the centre of its 0.30 m thick box.
TABLE_Y = 0.08
# Recorded brush strokes extend beyond the far edge of the training workspace.
DEXTOOLBENCH_TABLE_Y = TABLE_Y + 0.06
TABLE_TOP_Z = 0.80
TABLE_CENTER_Z = TABLE_TOP_Z - 0.15
# Goal centres above the 47.5 x 40 cm tabletop. Keep the original task's
# 7 cm nominal clearance and cap height at 1.50 m above the floor.
FIRST_GOAL_Z = 0.99
GOAL_MIN = (-0.2375, -0.12, 0.87)
GOAL_MAX = (0.2375, 0.28, 1.50)
GOAL_STEP_LIMIT = 0.40  # per axis, in metres


# Palm-down IK over the table centre, at 1.00 m and 1.06 m respectively.
ARM_DEFAULT = (-0.334717, -1.050605, -0.123588, -1.451352, -0.155899, 0.324408, -0.333682)
ARM_HIGH = (-0.217621, -1.002841, -0.106012, -1.558579, -0.099130, 0.361516, -0.238532)


def align_dextoolbench_trajectory(trajectory: dict, start_clearance: float) -> None:
    """Shift a freshly loaded recording with its table, preserving tool motion and rotations."""
    dz = TABLE_TOP_Z - 0.53  # All original recordings use a 53 cm surface.
    for pose in (trajectory["start_pose"], *trajectory["goals"]):
        pose[1] += DEXTOOLBENCH_TABLE_Y
        pose[2] += dz
    trajectory["start_pose"][2] += start_clearance


def goal_spacing(tolerance, keypoint_scale):
    """Separate consecutive success regions, allowing another 3 mm for rounding."""
    return 2 * tolerance * keypoint_scale + 0.003
