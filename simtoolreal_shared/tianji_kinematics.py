"""Offline right arm kinematics in the task frame (metres, radians)."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simtoolreal_shared import tianji

# Approximate object centre and axes in right_hand_base_link at grasp.
GRIP = np.array([0.075, 0.008, 0.124])
TOOL_AXES = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]])
ROTATION_WEIGHT = 0.16


def arm_chain(source: Path):
    robot = ET.parse(source / "robot/optimized/urdf/TianjiRevo3.urdf")
    parents = {j.find("child").get("link"): j for j in robot.findall("joint")}
    chain = []
    child = "right_hand_base_link"
    while child != "Link_Base":
        joint = parents[child]
        chain.append(joint)
        child = joint.find("parent").get("link")
    transforms, limits = [], []
    for joint in reversed(chain):
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz"), sep=" ")
        rotation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        axis = None
        if joint.get("type") != "fixed":
            assert joint.get("name") == tianji.ARM_NAMES[len(limits)]
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            axis /= np.linalg.norm(axis)
            limit = joint.find("limit")
            limits.append((float(limit.get("lower")), float(limit.get("upper"))))
        transforms.append((xyz, rotation, axis))
    lo, hi = np.array(limits).T
    return transforms, lo.copy(), hi.copy()


def forward(chain, q):
    pos = np.broadcast_to(tianji.ROBOT_POS, (len(q), 3))
    rot = np.broadcast_to(Rotation.from_quat(tianji.ROBOT_QUAT_XYZW).as_matrix(), (len(q), 3, 3))
    origins, axes = [], []
    for xyz, rotation, axis in chain:
        pos = pos + rot @ xyz
        rot = rot @ rotation
        if axis is not None:
            origins.append(pos)
            axes.append(rot @ axis)
            rot = rot @ Rotation.from_rotvec(q[:, len(axes) - 1, None] * axis).as_matrix()
    centre = pos + rot @ GRIP
    axes = np.stack(axes, axis=1)
    linear = np.cross(axes, centre[:, None] - np.stack(origins, axis=1))
    jacobian = np.concatenate([linear, ROTATION_WEIGHT * axes], axis=-1).transpose(0, 2, 1)
    return centre, rot @ TOOL_AXES, jacobian
