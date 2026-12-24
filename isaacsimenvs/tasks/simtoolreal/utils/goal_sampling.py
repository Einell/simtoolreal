"""Sample only poses with an offline joint-space and collision witness."""

import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab.utils.math import quat_mul
from simtoolreal_shared import tianji


def _tool_extent(path):
    """Conservative local bounds of the generated handle and head (including capsule ends)."""
    lower = np.full(3, np.inf)
    upper = -lower
    for shape in ET.parse(path).findall(".//collision"):
        box = shape.find("geometry/box")
        cylinder = shape.find("geometry/cylinder")
        origin = shape.find("origin")
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
        rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
        rot = np.abs(Rotation.from_euler("xyz", rpy).as_matrix())
        if box is not None:
            half = rot @ np.fromstring(box.get("size"), sep=" ") / 2
        elif cylinder is not None:
            half = rot[:, 2] * float(cylinder.get("length")) / 2 + float(cylinder.get("radius"))
        else:
            # Mesh tools in DexToolBench have explicit start poses. For custom
            # mesh-only random resets use the maximum procedural footprint.
            return np.array([-.17, -.08, -.045]), np.array([.255, .08, .045])
        lower = np.minimum(lower, xyz - half)
        upper = np.maximum(upper, xyz + half)
    if not np.isfinite(lower).all():
        raise ValueError(f"No collision geometry in {path}")
    return lower, upper


def _pickup_choices(paths, xy, yaw, reset, assets):
    # A handle can point in either direction for a given wrist configuration.
    # AABB in the table frame for each oriented, asymmetric tool footprint.
    axes = np.stack((np.cos(yaw), np.sin(yaw)), axis=1)
    across = np.column_stack((-axes[:, 1], axes[:, 0]))
    eligible = (np.abs(xy - [0, reset.table_reset_y]) <=
                [reset.reset_position_noise_x, reset.reset_position_noise_y]).all(1)
    table = np.array([.2375 * assets.table_scale_range_x[0], .20 * assets.table_scale_range_y[0]])
    table -= np.asarray(reset.table_reset_xy_range_m) + .002
    rng = np.random.default_rng(71)
    choices = []
    for path in paths:
        lo, hi = _tool_extent(path)
        centre = (hi + lo) / 2
        half = (hi - lo) / 2
        offset = xy + axes * centre[0] + across * centre[1] - [0, reset.table_reset_y]
        span = abs(axes) * half[0] + abs(across) * half[1]
        valid = eligible & (abs(offset) + span <= table).all(1)
        if not valid.any():
            raise ValueError(f"No verified pickup fits the configured table and reset bounds for {path}")
        ids = np.flatnonzero(valid)
        choices.append(rng.choice(ids, 1024, replace=len(ids) < 1024))
    return np.array(choices)


class Workspace:
    """Build lookup tables once. Reset and goal changes use only batched Torch indexing."""

    def __init__(self, cfg, paths, device):
        reset = cfg.reset
        with np.load(tianji.WORKSPACE_FILE) as bank:
            goals, edges, lifts = bank["goals"], bank["edges"], bank["lifts"]
            pickups = bank["pickups"]
        lo, hi = np.asarray(reset.target_volume_mins), np.asarray(reset.target_volume_maxs)
        centre = (lo + hi) / 2
        allowed = (np.abs(goals[:, :3] - centre) <= (hi - lo) * reset.target_volume_region_scale / 2).all(1)
        a, b = edges.T
        step = goals[a, :3] - goals[b, :3]
        gap = tianji.goal_spacing(cfg.termination.success_tolerance, cfg.reward.keypoint_scale)
        valid = allowed[a] & allowed[b] & (np.linalg.norm(step, axis=1) >= gap)
        valid &= np.abs(step).max(1) <= reset.delta_goal_distance
        if reset.delta_rotation_degrees < 180:
            dot = np.abs((goals[a, 3:] * goals[b, 3:]).sum(1))
            valid &= dot >= np.cos(np.deg2rad(reset.delta_rotation_degrees / 2))
        edges = edges[valid]
        if not len(edges):
            raise ValueError("No collision-checked transitions fit the configured workspace and step limits")
        edges = np.vstack((edges, edges[:, ::-1]))
        edges = edges[edges[:, 0].argsort(kind="stable")]
        counts = np.bincount(edges[:, 0], minlength=len(goals))
        self.offset = torch.as_tensor(counts.cumsum() - counts, device=device)
        self.count = torch.as_tensor(counts, device=device)
        self.neighbours = torch.as_tensor(edges[:, 1], device=device, dtype=torch.long)
        self.nodes = torch.as_tensor(np.flatnonzero(counts), device=device)
        first_nodes = np.flatnonzero((counts > 0) & (goals[:, 2] >= tianji.FIRST_GOAL_Z))
        if not len(first_nodes):
            raise ValueError("No verified first goal reaches the required lift height")
        self.first_nodes = torch.as_tensor(first_nodes, device=device)
        self.goals = torch.as_tensor(goals, device=device)
        self.goal_id = torch.zeros(cfg.scene.num_envs, device=device, dtype=torch.long)
        self.grasp = torch.zeros(cfg.scene.num_envs, 4, device=device)
        self.grasp[:, 3] = 1
        self.reset = reset
        if reset.fixed_start_pose is not None:
            return

        # Keep just the lift links that lead to the requested sub-workspace.
        lifts = lifts[counts[lifts[:, 1]] > 0]
        if not len(lifts):
            raise ValueError("No verified lift reaches the configured goal region")
        pick_ids, first, count = np.unique(lifts[:, 0], return_index=True, return_counts=True)
        picks = pickups[pick_ids]
        palm = Rotation.from_quat(picks[:, 3:])
        axis = palm.as_matrix()[:, :, 0]
        yaw = np.arctan2(axis[:, 1], axis[:, 0])
        yaw = np.concatenate((yaw, yaw + np.pi))
        xy = np.tile(picks[:, :2], (2, 1))
        flat = Rotation.from_euler("z", yaw[:, None])
        # Preserve the tool-to-hand rotation of the chosen pickup for the episode.
        relative = Rotation.from_quat(np.tile(palm.as_quat(), (2, 1))).inv() * flat
        self.pickups = torch.as_tensor(np.column_stack((xy, flat.as_quat())), device=device, dtype=torch.float32)
        self.relative = torch.as_tensor(relative.as_quat(), device=device, dtype=torch.float32)
        self.lift = torch.as_tensor(lifts[:, 1], device=device, dtype=torch.long)
        self.lift_start = torch.as_tensor(np.tile(first, 2), device=device)
        self.lift_count = torch.as_tensor(np.tile(count, 2), device=device)
        choices = _pickup_choices(paths, xy, yaw, reset, cfg.assets)
        self.choices = torch.as_tensor(choices, device=device)

    def pickup(self, ids, asset_ids):
        col = torch.randint(self.choices.shape[1], ids.shape, device=ids.device)
        row = self.choices[asset_ids, col]
        self.grasp[ids] = self.relative[row]
        link = self.lift_start[row] + (torch.rand(ids.shape, device=ids.device) * self.lift_count[row]).long()
        self.goal_id[ids] = self.lift[link]
        return self.pickups[row]

    def advance(self, previous, fraction):
        column = (fraction * self.count[previous]).long().minimum(self.count[previous] - 1)
        return self.neighbours[self.offset[previous] + column]

    def sample(self, ids, initial, mode, gap):
        previous = self.goal_id[ids]
        if initial:
            index = previous
            if self.reset.fixed_start_pose is not None:
                # A debug run can switch to a fixed start between resets.
                self.grasp[ids] = self.grasp.new_tensor([0, 0, 0, 1])
                index = self.first_nodes[torch.randint(len(self.first_nodes), ids.shape, device=ids.device)]
        else:
            index = self.advance(previous, torch.rand(ids.shape, device=ids.device))
            if mode == "absolute":
                candidate = self.nodes[torch.randint(len(self.nodes), ids.shape, device=ids.device)]
                distance = (self.goals[candidate, :3] - self.goals[previous, :3]).norm(dim=1)
                index = torch.where(distance >= gap, candidate, index)
            elif mode != "delta":
                raise ValueError(f"Unknown goal sampling mode {mode}")
        self.goal_id[ids] = index
        pose = self.goals[index]
        return pose[:, :3], quat_mul(pose[:, 3:], self.grasp[ids])

    def map_pool(self, pos, quat_xyzw, metadata):
        """Use the bundled samples as deterministic choices of nodes and graph edges."""
        lo, hi = pos.new_tensor(metadata["workspace_mins"]), pos.new_tensor(metadata["workspace_maxs"])
        unit = ((pos - lo) / (hi - lo)).clamp(0, 1)
        fraction = (unit.sum(-1) + quat_xyzw[..., 0]).remainder(1)
        start = (fraction[:, 0] * len(self.first_nodes)).long().clamp_max(len(self.first_nodes) - 1)
        route = [self.first_nodes[start]]
        for column in fraction[:, 1:].unbind(1):
            route.append(self.advance(route[-1], column))
        return self.goals[torch.stack(route, dim=1)]
