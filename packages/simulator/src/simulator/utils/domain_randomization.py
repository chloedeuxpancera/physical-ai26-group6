from __future__ import annotations

import hashlib
import random
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.assets import NVIDIA_NUCLEUS_DIR

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

DEFAULT_HDR_TEXTURES = [
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/abandoned_parking_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/evening_road_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/lakeside_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/autoshop_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/carpentry_shop_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/hospital_room_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/hotel_room_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/old_bus_depot_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/small_empty_house_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/surgery_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Studio/photo_studio_01_4k.hdr",
]


class randomize_light(ManagerTermBase):
    """Randomize a USD light (DomeLight, RectLight, ...) on each reset.

    Normal collection samples come from a private RNG seeded with
    ``env.cfg.seed`` and the asset name. Rollout supplies counted episode ids;
    in that mode each sample is keyed by the seed and counted episode id, and
    auto-resets restore the current value instead of advancing the sequence.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        asset_name = cfg.params["asset_cfg"].name
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:{asset_name}")

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        intensity_range: tuple[float, float],
        color_variation: float,
        textures: list[str],
        color_temperature_range: tuple[float, float] | None = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("light"),
    ):
        from .scene_factors import env_prims, is_env_scoped

        ids = list(range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()))
        prims = env_prims(env.scene, asset_cfg.name, ids)
        # A global (non env-scoped) light has a single prim shared by all envs: sample it once.
        if not is_env_scoped(env.scene, asset_cfg.name):
            ids = ids[:1]
            prims = prims[:1]

        stored = getattr(env, "_rollout_light_values", {})
        for env_id, prim in zip(ids, prims):
            episode_id = _rollout_episode_id(env, env_id)
            previous = stored.get((asset_cfg.name, env_id))
            if episode_id is not None and not _is_explicit_rollout_reset(env):
                if previous is not None:
                    intensity, color, enabled, temperature, texture = previous
                    prim.GetAttribute("inputs:intensity").Set(intensity)
                    prim.GetAttribute("inputs:color").Set(color)
                    prim.GetAttribute("inputs:enableColorTemperature").Set(enabled)
                    if enabled:
                        prim.GetAttribute("inputs:colorTemperature").Set(temperature)
                    if texture is not None:
                        prim.GetAttribute("inputs:texture:file").Set(texture)
                continue

            rng = self._rng if episode_id is None else _episode_rng(env, f"light:{asset_cfg.name}", episode_id)
            intensity = rng.uniform(*intensity_range)
            prim.GetAttribute("inputs:intensity").Set(intensity)

            offsets = [rng.uniform(-color_variation, color_variation) for _ in range(3)]
            avg = sum(offsets) / 3
            color = tuple(max(0.0, min(1.0, 0.75 + o - avg)) for o in offsets)
            prim.GetAttribute("inputs:color").Set(color)

            enabled = color_temperature_range is not None
            temperature = None
            if color_temperature_range is not None:
                prim.GetAttribute("inputs:enableColorTemperature").Set(True)
                temperature = rng.uniform(*color_temperature_range)
                prim.GetAttribute("inputs:colorTemperature").Set(temperature)

            texture = None
            if textures:
                texture = rng.choice(textures)
                prim.GetAttribute("inputs:texture:file").Set(texture)
            if episode_id is not None:
                stored[(asset_cfg.name, env_id)] = (intensity, color, enabled, temperature, texture)
        if stored:
            env._rollout_light_values = stored


def randomize_light_conditions(
    name: str = "light",
    intensity_range: tuple[float, float] = (1500.0, 3000.0),
    color_variation: float = 0.4,
    textures: list[str] | None = None,
    color_temperature_range: tuple[float, float] | None = None,
) -> EventTerm:
    return EventTerm(
        func=randomize_light,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name),
            "intensity_range": intensity_range,
            "color_variation": color_variation,
            "textures": textures if textures is not None else DEFAULT_HDR_TEXTURES,
            "color_temperature_range": color_temperature_range,
        },
    )


class choose_object_references(ManagerTermBase):
    """Pick the episode's reference form on each reset (STAR-Gen S-PROP, Object Properties).

    A form (``"name"``, ``"color"``, ...) says how the task text refers to the objects of
    ``env.cfg.object_references``: by name ("the fork") or by a property ("the pink object"). The
    objects themselves never change. One form per episode, for every object, drawn with ``weights``
    (``env.cfg.reference_weights``) from a private RNG seeded with ``env.cfg.seed``. Rollout
    instead keys the form by the counted episode id, so auto-resets cannot shift later episodes.
    The chosen form is kept in ``env.object_reference_forms[env_id]``, which
    ``SingleArmFrankaTaskEnvCfg.task_text`` reads.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        from simulator.utils.scene_factors import reference_form_errors

        errors = reference_form_errors(env.cfg.object_references, cfg.params["weights"])
        if errors:
            raise ValueError("; ".join(errors))
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:object_references")
        weights = cfg.params["weights"]
        env.object_reference_forms = [max(weights, key=weights.get)] * env.num_envs

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, weights: dict[str, float]):
        from simulator.utils.scene_factors import pick_reference_form

        ids = list(range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()))
        stored = getattr(env, "_rollout_reference_forms", {})
        for env_id in ids:
            episode_id = _rollout_episode_id(env, env_id)
            if episode_id is not None and not _is_explicit_rollout_reset(env):
                if env_id in stored:
                    env.object_reference_forms[env_id] = stored[env_id]
                continue
            rng = self._rng if episode_id is None else _episode_rng(env, "object_references", episode_id)
            env.object_reference_forms[env_id] = pick_reference_form(rng, weights)
            if episode_id is not None:
                stored[env_id] = env.object_reference_forms[env_id]
        if stored:
            env._rollout_reference_forms = stored


def choose_object_reference_forms(weights: dict[str, float]) -> EventTerm:
    """Reset event: each episode's task text refers to the objects in one form (see ``choose_object_references``)."""
    return EventTerm(func=choose_object_references, mode="reset", params={"weights": weights})


_POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def _rollout_episode_id(env, env_id: int) -> int | None:
    """Stable counted-episode id installed by ``scripts/rollout.py``."""
    episode_ids = getattr(env, "_rollout_episode_ids", None)
    return None if episode_ids is None else int(episode_ids[env_id])


def _is_explicit_rollout_reset(env) -> bool:
    return bool(getattr(env, "_rollout_explicit_reset", False))


def _episode_seed(env, factor: str, episode_id: int) -> int:
    base = env.cfg.seed if env.cfg.seed is not None else 0
    payload = f"{base}:{factor}:{episode_id}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") & ((1 << 63) - 1)


def _episode_rng(env, factor: str, episode_id: int) -> random.Random:
    return random.Random(_episode_seed(env, factor, episode_id))


def _episode_torch_sample(env, factor: str, episode_id: int, low, high) -> torch.Tensor:
    generator = torch.Generator(device=env.device)
    generator.manual_seed(_episode_seed(env, factor, episode_id))
    low = torch.as_tensor(low, device=env.device)
    high = torch.as_tensor(high, device=env.device)
    return low + (high - low) * torch.rand((6,), generator=generator, device=env.device)


def _box_corners(box, device) -> torch.Tensor:
    """The 8 corners (8, 3) of an axis-aligned box ``((xmin, ymin, zmin), (xmax, ymax, zmax))``."""
    lo, hi = box
    return torch.tensor(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        device=device,
        dtype=torch.float32,
    )


def _footprint_gap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Lower bound on the distance between the convex hulls of two point sets in the plane, per env.

    ``a`` and ``b`` are (n, k, 2). Every axis perpendicular to a segment between two points of the same set is
    tried (this includes every hull edge normal); the largest gap between the two projections is returned.
    A gap on any axis never exceeds the true distance, so the result is a safe lower bound; it is negative or
    zero when the hulls overlap.
    """
    axes, valid = [], []
    for pts in (a, b):
        d = pts.unsqueeze(2) - pts.unsqueeze(1)  # (n, k, k, 2)
        normal = torch.stack([-d[..., 1], d[..., 0]], dim=-1).flatten(1, 2)
        length = normal.norm(dim=-1, keepdim=True)
        axes.append(normal / length.clamp_min(1e-9))
        valid.append(length.squeeze(-1) > 1e-6)  # pairs of coinciding points give no axis
    axes, valid = torch.cat(axes, dim=1), torch.cat(valid, dim=1)  # (n, m, 2), (n, m)
    pa = torch.einsum("nkd,nmd->nmk", a, axes)
    pb = torch.einsum("nkd,nmd->nmk", b, axes)
    gap = torch.maximum(pb.min(-1).values - pa.max(-1).values, pa.min(-1).values - pb.max(-1).values)
    gap = torch.where(valid, gap, torch.full_like(gap, -float("inf")))
    return gap.max(dim=1).values


def reset_objects_apart(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_ranges: dict[str, dict[str, tuple[float, float]]],
    min_distance: float,
    max_retries: int,
    body_boxes: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
    min_gap: float = 0.0,
):
    """Reset several objects to uniform random poses that keep them apart.

    Each object is offset from its default root pose by a sample from its ``pose_ranges`` entry, like
    ``reset_root_state_uniform``. An env whose objects end up closer than ``min_distance`` (xy distance
    between root positions) is resampled, up to ``max_retries`` times. If it is still too close after
    that, the last sample is used.

    With ``body_boxes`` (object name -> its box in its own body frame), two objects also count as too close
    when their footprints on the table (the box posed with the sampled pose, seen from above) are less than
    ``min_gap`` apart. Objects can then stand close together without overlapping.
    """
    names = list(pose_ranges)
    device = env.device
    num = len(env_ids)
    ranges = {
        name: torch.tensor([pose_ranges[name].get(key, (0.0, 0.0)) for key in _POSE_KEYS], device=device)
        for name in names
    }
    defaults = {name: env.scene[name].data.default_root_state[env_ids].clone() for name in names}
    rollout_ids = [_rollout_episode_id(env, int(env_id)) for env_id in env_ids.tolist()]

    def sample(row_episode_ids, attempt: int = 0) -> dict[str, torch.Tensor]:
        result = {}
        for name in names:
            rows = []
            for episode_id in row_episode_ids:
                if episode_id is None:
                    rows.append(
                        math_utils.sample_uniform(
                            ranges[name][:, 0], ranges[name][:, 1], (1, 6), device=device
                        )[0]
                    )
                else:
                    rows.append(
                        _episode_torch_sample(
                            env,
                            f"object:{name}:attempt:{attempt}",
                            episode_id,
                            ranges[name][:, 0],
                            ranges[name][:, 1],
                        )
                    )
            result[name] = torch.stack(rows)
        return result

    corners = None
    if body_boxes:
        corners = {name: _box_corners(body_boxes[name], device) for name in names}

    def too_close(offsets: dict[str, torch.Tensor], idx: torch.Tensor) -> torch.Tensor:
        xy = torch.stack([defaults[name][idx, :2] + offsets[name][:, :2] for name in names], dim=1)
        dist = torch.cdist(xy, xy)
        dist = dist + torch.eye(len(names), device=device) * min_distance
        close = (dist < min_distance).flatten(1).any(dim=1)
        if corners is None:
            return close
        # Footprints: each object's body box, posed like the reset below, projected onto the table.
        foot = {}
        for name in names:
            root = defaults[name][idx]
            rot = math_utils.quat_from_euler_xyz(offsets[name][:, 3], offsets[name][:, 4], offsets[name][:, 5])
            quat = math_utils.quat_mul(root[:, 3:7], rot)
            c = corners[name].unsqueeze(0).expand(len(idx), -1, -1)
            pts = math_utils.quat_apply(quat.unsqueeze(1).expand(-1, c.shape[1], -1), c)
            foot[name] = pts[..., :2] + (root[:, :2] + offsets[name][:, :2]).unsqueeze(1)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                close = close | (_footprint_gap(foot[a], foot[b]) < min_gap)
        return close

    stored = getattr(env, "_rollout_object_offsets", {})
    if rollout_ids and rollout_ids[0] is not None and not _is_explicit_rollout_reset(env):
        for name in names:
            offsets = stored[name][env_ids]
            asset = env.scene[name]
            root = defaults[name]
            positions = root[:, 0:3] + env.scene.env_origins[env_ids] + offsets[:, 0:3]
            rotations = math_utils.quat_from_euler_xyz(offsets[:, 3], offsets[:, 4], offsets[:, 5])
            orientations = math_utils.quat_mul(root[:, 3:7], rotations)
            asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
            asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)
        return

    offsets = sample(rollout_ids)
    redo = torch.nonzero(too_close(offsets, torch.arange(num, device=device))).flatten()
    for attempt in range(1, max_retries + 1):
        if len(redo) == 0:
            break
        selected_episode_ids = [rollout_ids[index] for index in redo.tolist()]
        resampled = sample(selected_episode_ids, attempt)
        for name in names:
            offsets[name][redo] = resampled[name]
        redo = redo[too_close(resampled, redo)]
    if len(redo) and corners is not None:
        print(f"[reset_objects_apart] WARNING: {len(redo)} env(s) still too close after {max_retries} retries.")

    for name in names:
        asset = env.scene[name]
        root = defaults[name]
        positions = root[:, 0:3] + env.scene.env_origins[env_ids] + offsets[name][:, 0:3]
        rotations = math_utils.quat_from_euler_xyz(offsets[name][:, 3], offsets[name][:, 4], offsets[name][:, 5])
        orientations = math_utils.quat_mul(root[:, 3:7], rotations)
        asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)
    if rollout_ids and rollout_ids[0] is not None:
        if not stored:
            stored = {name: torch.zeros((env.num_envs, 6), device=device) for name in names}
        for name in names:
            stored[name][env_ids] = offsets[name]
        env._rollout_object_offsets = stored


def randomize_objects_apart(
    pose_ranges: dict[str, dict[str, tuple[float, float]]],
    min_distance: float,
    max_retries: int = 5,
    body_boxes: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
    min_gap: float = 0.0,
) -> EventTerm:
    """Reset event: uniform random poses for several objects, resampled when two spawn too close.

    Args:
        pose_ranges: Object name -> pose range (keys ``x``, ``y``, ``z``, ``roll``, ``pitch``, ``yaw``), as offsets
            from the object's ``init_state``.
        min_distance: Smallest allowed xy distance (m) between any two of these objects' root positions.
        max_retries: How many times an env with objects too close is resampled.
        body_boxes: Optional object name -> box ``((xmin, ymin, zmin), (xmax, ymax, zmax))`` in the object's body
            frame. When given, footprints on the table must also be at least ``min_gap`` (m) apart.
        min_gap: Smallest allowed gap between two footprints, used with ``body_boxes``.
    """
    params = {"pose_ranges": pose_ranges, "min_distance": min_distance, "max_retries": max_retries}
    if body_boxes:
        params.update(body_boxes=body_boxes, min_gap=min_gap)
    return EventTerm(func=reset_objects_apart, mode="reset", params=params)
