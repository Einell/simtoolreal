"""Build a collision-checked workspace from the optimized Tianji model on CPU."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from simtoolreal_shared import tianji
from simtoolreal_shared.tianji_kinematics import GRIP, arm_chain, forward


def collision_model(source):
    spec = mj.MjSpec.from_file(str(source / "robot/optimized/mjcf/TianjiRevo3.xml"))
    spec.delete(spec.body("Base_L"))
    # Base_R is welded to world, so MuJoCo's automatic parent exclusion
    # needs this explicit counterpart to the adjacent-joint USD exclusion.
    spec.add_exclude(bodyname1="Base_R", bodyname2="Link1_R")
    # Work in the pedestal frame. Cover the entire default table height noise.
    spec.worldbody.add_geom(
        name="table", type=mj.mjtGeom.mjGEOM_BOX, pos=[0.65 - tianji.TABLE_Y, 0, tianji.TABLE_CENTER_Z - 0.082],
        size=[0.2, 0.2375, 0.16], contype=1, conaffinity=2 | 4,
    )
    spec.worldbody.add_geom(name="ground", type=mj.mjtGeom.mjGEOM_PLANE, pos=[0, 0, -0.082],
                            size=[0, 0, 0.01], contype=1, conaffinity=2 | 4)
    # Conservative envelope along either direction of the handle axis.
    # Finger/tool contacts are intentional. Check the tool against the arm,
    # pedestal, ground and table independently from the robot collision mask.
    spec.body("right_hand_base_link").add_geom(
        name="payload", type=mj.mjtGeom.mjGEOM_BOX, pos=GRIP, size=[0.08, 0.255, 0.08],
        contype=4, conaffinity=0, mass=0,
    )
    model = spec.compile()
    data = mj.MjData(model)
    for i in np.flatnonzero(model.geom_group == 3):
        name = model.body(model.geom_bodyid[i]).name
        model.geom_conaffinity[i] = 3 if name.startswith("right_") else 7
        model.geom_margin[i] = 0.0
    model.body_conaffinity[:] = 7
    # Same closing command as the physical pickup test. All hand-hand pairs
    # participate, apart from fixed and directly connected links.
    closed = [1.74, 1.45, -0.065, 1.54, -0.14]
    for flex in (0.84, 0.905, 0.875, 0.77):
        closed.extend((0, flex, 0.63, 0.73))
    for name, value in zip(tianji.JOINT_NAMES_CANONICAL[7:], closed):
        data.qpos[model.joint(name).qposadr[0]] = value
    assert [model.joint(i).name for i in range(7)] == list(tianji.ARM_NAMES)
    return model, data


def screen(model, data, q):
    """Separate robot collisions from collisions of the carried tool envelope."""
    payload = model.geom("payload").id
    clear = np.ones(len(q), dtype=bool)
    carrying = clear.copy()
    for i, angles in enumerate(q):
        data.qpos[:7] = angles
        mj.mj_fwdPosition(model, data)
        if data.ncon:
            carrying[i] = False
            clear[i] = all(payload in c.geom for c in data.contact)
    return clear, carrying


def pickup_ik(chain, lo, hi, targets, q):
    """Position IK with a horizontal handle. Yaw and wrist approach are free."""
    active = np.arange(len(q))
    for _ in range(36):
        xyz, rotation, jac = forward(chain, q[active])
        axis = rotation[:, :, 0]
        error = np.column_stack((targets[active] - xyz, -0.16 * axis[:, 2]))
        todo = np.linalg.norm(error, axis=1) > 0.0001
        active = active[todo]
        if not len(active):
            break
        # d(axis.z) = (angular_velocity x axis).z
        jac[:, 3] = jac[:, 3] * axis[:, 1:2] - jac[:, 4] * axis[:, :1]
        j = jac[todo, :4]
        jt = j.transpose(0, 2, 1)
        step = jt @ np.linalg.solve(j @ jt + 1e-4 * np.eye(4), error[todo, :, None])
        q[active] = np.clip(q[active] + np.clip(step[..., 0], -0.3, 0.3), lo, hi)
    xyz, rot, _ = forward(chain, q)
    ok = (np.linalg.norm(xyz - targets, axis=1) < 0.0002) & (np.abs(rot[:, 2, 0]) < 0.001)
    return q[ok]


def scan(args):
    chain, lo, hi = arm_chain(args.source)
    model, data = collision_model(args.source)
    np.testing.assert_allclose(model.jnt_range[:7], np.stack((lo, hi), axis=1), atol=1e-6)
    rng = np.random.default_rng(731)
    samples = qmc.Sobol(7, seed=731).random_base2(args.power)
    q = (lo + samples * (hi - lo)).astype(np.float32)
    clear, carrying = screen(model, data, q)
    print("sampled / robot clear / payload clear", len(q), clear.sum(), carrying.sum())
    free = q[clear]
    xyz = np.vstack([forward(chain, b)[0] for b in np.array_split(free, 32)])
    print("grip min / max", xyz.min(0), xyz.max(0))
    # Keep one joint-space witness for each occupied 2 cm cell.
    _, unique = np.unique(np.floor(xyz / 0.02).astype(int), axis=0, return_index=True)
    print("occupied cells", len(unique))
    # Restrict endpoints before linking so neighbours stay available even
    # where most of the full arm workspace lies beyond the table edges.
    above_table = ((xyz >= tianji.GOAL_MIN) & (xyz <= tianji.GOAL_MAX)).all(axis=1)
    valid = carrying[clear] & above_table
    goals = free[valid]
    print("goals", len(goals), xyz[valid].min(0), xyz[valid].max(0))
    # Mix local seeds with configurations throughout the full joint range.
    pickups = []
    near = free[(xyz[:, 2] < 1.10) & (np.abs(xyz[:, 0]) < 0.4) & (xyz[:, 1] < 0.4)]
    for _ in range(args.pick_batches):
        n = 4096
        targets = rng.uniform([-.232, -.115, .835], [.232, .275, .835], (n, 3))
        seeds = np.vstack((near[rng.integers(len(near), size=n // 2)], rng.uniform(lo, hi, (n // 2, 7))))
        solved = pickup_ik(chain, lo, hi, targets, seeds).astype(np.float32)
        pickups.append(solved[screen(model, data, solved)[0]])
    pickups = np.vstack(pickups)
    p, _, _ = forward(chain, pickups)
    print("pickups", len(p), p.min(0), p.max(0))
    return dict(reach=free[unique], goals=goals, pickups=pickups)


def poses(chain, q):
    rows = []
    for block in np.array_split(q, 1 + len(q) // 8192):
        pos, rot, _ = forward(chain, block)
        rows.append(np.column_stack((pos, Rotation.from_matrix(rot).as_quat())))
    return np.vstack(rows).astype(np.float32)


def link_pickups(args, chain, bank):
    """Connect pickups to screened lift targets without fixing an approach angle."""
    model, data = collision_model(args.source)
    q = bank["goal_q"]
    pick = bank["pickup_q"]
    first = np.flatnonzero(bank["goals"][:, 2] >= tianji.FIRST_GOAL_Z)
    tree = cKDTree(q[first])
    links = []
    for rows in np.array_split(np.arange(len(pick)), 16):
        _, nearest = tree.query(pick[rows], k=min(96, len(first)))
        ids = first[nearest]
        step = q[ids] - pick[rows, None]
        valid = (np.abs(step).max(2) < 1.5)
        # Require upward motion and clearance for the robot through the lift.
        # The payload box overestimates tabletop thickness early in the lift.
        a, b = np.where(valid & (valid.cumsum(axis=1) <= 6))
        i, j = rows[a], ids[a, b]
        for t in (0.5, 0.25, 0.75):
            mid = (1 - t) * pick[i] + t * q[j]
            clear = screen(model, data, mid)[0]
            clear &= forward(chain, mid)[0][:, 2] > 0.835
            i, j = i[clear], j[clear]
        links.append(np.column_stack((i, j)))
    links = np.vstack(links).astype(np.int32)
    print("pickup links / connected pickups", len(links), len(np.unique(links[:, 0])))
    np.savez_compressed(args.out, **bank, lifts=links)


def connect(args, samples):
    """Keep a connected set of goal poses with reversible, screened transitions."""
    model, data = collision_model(args.source)
    q = samples["goals"]
    chain = arm_chain(args.source)[0]
    goal = poses(chain, q)
    tree = cKDTree(q)
    pairs = []
    # Prefer nearby configurations. Cap each joint step at 1.5 rad
    # and keep successive success regions disjoint.
    for block in np.array_split(np.arange(len(q)), 1 + len(q) // 2048):
        _, ids = tree.query(q[block], k=min(96, len(q)))
        delta = goal[ids, :3] - goal[block, None, :3]
        valid = ((np.linalg.norm(delta, axis=2) >= 0.229)
                 & (np.abs(delta).max(2) <= tianji.GOAL_STEP_LIMIT)
                 & (np.abs(q[ids] - q[block, None]).max(2) < 1.5))
        row, col = np.where(valid & (valid.cumsum(axis=1) <= 4))
        pairs.append(np.column_stack((block[row], ids[row, col])))
    pairs = np.unique(np.sort(np.vstack(pairs), axis=1), axis=0)
    print("candidate edges", len(pairs))
    for t in (0.5, 0.25, 0.75):
        mid = (1 - t) * q[pairs[:, 0]] + t * q[pairs[:, 1]]
        pairs = pairs[screen(model, data, mid)[1]]
        print("clear at", t, len(pairs))
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(q), len(q)))
    _, labels = connected_components(graph, directed=False)
    keep = labels == np.argmax(np.bincount(labels))
    pairs = pairs[keep[pairs[:, 0]]]
    edges = (keep.cumsum() - 1)[pairs].astype(np.int32)
    print("connected goals", keep.sum(), goal[keep, :3].min(0), goal[keep, :3].max(0))
    pick_q = samples["pickups"]
    link_pickups(args, chain, dict(reach=samples["reach"], goals=goal[keep], goal_q=q[keep],
                            edges=edges, pickups=poses(chain, pick_q), pickup_q=pick_q))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--power", type=int, default=20)
    parser.add_argument("--pick-batches", type=int, default=32)
    args = parser.parse_args()
    connect(args, scan(args))
