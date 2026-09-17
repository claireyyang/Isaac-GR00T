#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-axis style response curve: does the policy actually use the style code?

Holds an observation fixed, sweeps one axis of the style vector, and measures how the
predicted motion changes. This is the test that separates "the head is conditioned on
style" from "the head learned to ignore a channel it was handed" -- a flat response is the
collapse signature, and the auxiliary probe loss alone cannot rule it out.

Primary metric: predicted end-effector speed in m/s, obtained by differencing the
un-normalized predicted EEF xyz over the action chunk. Reported against the conditioned
speed z-score, whose ground-truth slope is known from the dataset's own normalization
(sigma m/s per z-unit), so the measured slope can be read as a fraction of the real effect.

    python scripts/eval/style_response_curve.py \
        --model-path <checkpoint> \
        --dataset-path <lerobot_style root> \
        --traj-ids 0 1 2 3 \
        --guidance-scales 1.0 1.5 3.0

⚠️ On the hand axis. In the lerobot_style dataset, `style_hand` is a *visible cue*, not an
independent style axis: HSV segmentation of frame 0 of ego_view over all 304 episodes gives
r=+0.888 / AUC=0.996 between lateral cube position and the hand label, with only 13
episodes in a lateral bin where both hands occur. A policy that appears to follow the hand
conditioning may simply be reading the scene, and guiding the hand against a visible cube
position is out of distribution. This script therefore reports the hand axis as a
diagnostic and makes no steering claim on it. The speed axis has no such problem
(corr(hand, speed) = -0.125, wide within-hand variation).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.utils import parse_observation_gr00t
from gr00t.policy.gr00t_policy import Gr00tPolicy


logger = logging.getLogger(__name__)

# Style layout produced by examples/G1Dex3/g1_dex3_style_modality_config.py.
HAND_ONEHOT = {"LEFT": (1.0, 0.0), "RIGHT": (0.0, 1.0)}
# The 3D translation prefix of the 9D [x, y, z, rot6d] EEF action blocks. Rotation is
# excluded: speed is defined on translation upstream, and mixing rad into a metre norm
# would make the units meaningless.
EEF_XYZ_SLICE = slice(0, 3)


@dataclass
class ArgsConfig:
    model_path: str
    """Path to the finetuned checkpoint."""

    dataset_path: str
    """LeRobot dataset root (the dir holding meta/ data/ videos/)."""

    embodiment_tag: str = "new_embodiment"
    """Embodiment tag (name or value, case-insensitive)."""

    traj_ids: list[int] = field(default_factory=lambda: [0])
    """Held-out episode indices to evaluate. Use episodes the model did NOT train on."""

    step_indices: list[int] = field(default_factory=lambda: [0])
    """Frame indices within each episode to use as the fixed observation."""

    speed_sweep: list[float] = field(
        default_factory=lambda: [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    )
    """Conditioned speed z-scores to sweep. The dataset spans -2.17 .. +4.81, so this stays
    in distribution except at the top end."""

    guidance_scales: list[float] = field(default_factory=lambda: [1.0, 1.5, 3.0])
    """Classifier-free guidance weights. 1.0 is unguided (the conditional branch alone)."""

    eef_keys: list[str] = field(
        default_factory=lambda: ["left_arm_eef", "right_arm_eef"]
    )
    """Action keys whose leading 3 dims are EEF xyz in metres."""

    denoising_steps: int = 4
    """Flow-matching integration steps."""

    seed: int = 0
    """Fixed so the sampler's initial noise is identical across sweep points -- otherwise
    the response curve measures sampling variance rather than the style effect."""

    output_json: str | None = None
    """Optional path to write the full result table as JSON."""


def _load_style_stats(dataset_path: Path) -> dict[str, float] | None:
    """Read the dataset's own speed normalization; never refit it here."""
    stats_path = dataset_path / "meta" / "style_stats.json"
    if not stats_path.exists():
        logger.warning(
            "No meta/style_stats.json at %s -- speeds will be reported in z-units only.",
            stats_path,
        )
        return None
    with open(stats_path) as f:
        stats = json.load(f)
    return {"mean": float(stats["speed_mean"]), "std": float(stats["speed_std"])}


def _build_observation(
    loader: LeRobotEpisodeLoader,
    traj_id: int,
    step_index: int,
    embodiment_tag: EmbodimentTag,
) -> dict[str, Any]:
    """One fixed observation, with the action modality dropped (inference has no actions)."""
    traj = loader[traj_id]
    modality_configs = deepcopy(loader.modality_configs)
    modality_configs.pop("action", None)
    # Style comes from the sweep, not from the episode's own label.
    modality_configs.pop("style", None)
    data_point = extract_step_data(traj, step_index, modality_configs, embodiment_tag)

    obs: dict[str, Any] = {}
    for key, value in data_point.states.items():
        obs[f"state.{key}"] = value  # (T, D)
    for key, value in data_point.images.items():
        obs[f"video.{key}"] = np.array(value)  # (T, H, W, C)
    for language_key in loader.modality_configs["language"].modality_keys:
        obs[language_key] = data_point.text
    return parse_observation_gr00t(obs, loader.modality_configs)


def _predicted_speed(
    action_chunk: dict[str, np.ndarray], eef_keys: list[str], fps: float
) -> dict[str, float]:
    """Mean per-step EEF speed (m/s) and total path length (m) over the predicted chunk.

    The actions are relative EEF deltas in metres per control step, so the per-step
    displacement is the delta itself and speed is displacement * fps.
    """
    out: dict[str, float] = {}
    speeds, lengths = [], []
    for key in eef_keys:
        if key not in action_chunk:
            continue
        # (B, horizon, dim) -> the single batch element's xyz block.
        xyz = np.asarray(action_chunk[key])[0][:, EEF_XYZ_SLICE]
        step_norms = np.linalg.norm(xyz, axis=-1)  # (horizon,) metres per step
        out[f"speed_{key}"] = float(step_norms.mean() * fps)
        out[f"path_len_{key}"] = float(step_norms.sum())
        speeds.append(out[f"speed_{key}"])
        lengths.append(out[f"path_len_{key}"])
    # The acting arm dominates the motion; max is a better summary than mean, which the
    # idle arm would halve.
    out["speed_max_arm"] = max(speeds) if speeds else float("nan")
    out["path_len_max_arm"] = max(lengths) if lengths else float("nan")
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation, without pulling in scipy."""
    if len(x) < 2:
        return float("nan")

    def ranks(values: np.ndarray) -> np.ndarray:
        order = values.argsort()
        out = np.empty(len(values), dtype=float)
        out[order] = np.arange(len(values), dtype=float)
        return out

    rx, ry = ranks(np.asarray(x, float)), ranks(np.asarray(y, float))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _predict(
    policy: Gr00tPolicy,
    observation: dict[str, Any],
    style: np.ndarray,
    guidance_scale: float,
    seed: int,
) -> dict[str, np.ndarray]:
    obs = dict(observation)
    obs["style"] = style[None].astype(np.float32)  # (1, style_dim)
    # Same initial noise at every sweep point, so differences are attributable to the
    # conditioning rather than to the sampler.
    torch.manual_seed(seed)
    action_chunk, _ = policy.get_action(
        obs, options={"style_guidance_scale": guidance_scale}
    )
    return action_chunk


def main(args: ArgsConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    embodiment_tag = EmbodimentTag.resolve(args.embodiment_tag)
    dataset_path = Path(args.dataset_path)

    policy = Gr00tPolicy(
        embodiment_tag=embodiment_tag,
        model_path=args.model_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    policy.model.action_head.num_inference_timesteps = args.denoising_steps

    style_dim = getattr(policy.processor, "style_dim", 0)
    if style_dim == 0:
        raise SystemExit(
            f"{args.model_path} was trained without style conditioning (style_dim=0); "
            "there is no style code to sweep."
        )
    if style_dim != 3:
        raise SystemExit(
            f"This script assumes the 3-dim [is_left, is_right, speed_norm] layout, but the "
            f"checkpoint has style_dim={style_dim}."
        )

    style_stats = _load_style_stats(dataset_path)
    loader = LeRobotEpisodeLoader(
        dataset_path=args.dataset_path,
        modality_configs=policy.get_modality_config(),
    )
    fps = float(loader.info_meta.get("fps", 30))

    rows: list[dict[str, Any]] = []
    for traj_id in args.traj_ids:
        for step_index in args.step_indices:
            observation = _build_observation(loader, traj_id, step_index, embodiment_tag)
            for hand_name, hand_onehot in HAND_ONEHOT.items():
                for speed_z in args.speed_sweep:
                    style = np.array([*hand_onehot, speed_z], dtype=np.float32)
                    for scale in args.guidance_scales:
                        chunk = _predict(policy, observation, style, scale, args.seed)
                        row = {
                            "traj_id": traj_id,
                            "step_index": step_index,
                            "hand": hand_name,
                            "speed_z": speed_z,
                            "guidance_scale": scale,
                            **_predicted_speed(chunk, args.eef_keys, fps),
                        }
                        if style_stats:
                            row["speed_conditioned_ms"] = (
                                speed_z * style_stats["std"] + style_stats["mean"]
                            )
                        rows.append(row)
                        logger.info(
                            "traj=%d step=%d hand=%-5s z=%+.1f cfg=%.1f -> speed=%.4f m/s",
                            traj_id,
                            step_index,
                            hand_name,
                            speed_z,
                            scale,
                            row["speed_max_arm"],
                        )

    _report(rows, args, style_stats)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(rows, indent=2))
        logger.info("Wrote %d rows to %s", len(rows), args.output_json)


def _report(
    rows: list[dict[str, Any]],
    args: ArgsConfig,
    style_stats: dict[str, float] | None,
) -> None:
    logger.info("\n" + "=" * 78)
    logger.info("SPEED AXIS -- the primary result")
    logger.info("=" * 78)
    if style_stats:
        logger.info(
            "Ground-truth effect size: %.4f m/s per z-unit "
            "(sigma from meta/style_stats.json; mu=%.5f m/s).",
            style_stats["std"],
            style_stats["mean"],
        )
    logger.info(
        "%-6s %-8s %8s %8s %10s", "cfg", "hand", "spearman", "slope", "range(m/s)"
    )

    for scale in args.guidance_scales:
        for hand in HAND_ONEHOT:
            subset = [
                r
                for r in rows
                if r["guidance_scale"] == scale and r["hand"] == hand
            ]
            if not subset:
                continue
            # Average over episodes/steps at each sweep point so the curve reflects the
            # conditioning rather than which episode happened to be sampled.
            by_z: dict[float, list[float]] = {}
            for r in subset:
                by_z.setdefault(r["speed_z"], []).append(r["speed_max_arm"])
            zs = np.array(sorted(by_z), dtype=float)
            speeds = np.array([float(np.mean(by_z[z])) for z in zs])
            slope = float(np.polyfit(zs, speeds, 1)[0]) if len(zs) > 1 else float("nan")
            logger.info(
                "%-6.1f %-8s %8.3f %8.4f %10.4f",
                scale,
                hand,
                _spearman(zs, speeds),
                slope,
                float(speeds.max() - speeds.min()),
            )

    logger.info("")
    logger.info("How to read this:")
    logger.info(
        "  * spearman near +1 and a non-flat slope => the style code is being used."
    )
    logger.info(
        "  * slope near 0 is the collapse signature: the head ignored the code, and the"
    )
    logger.info(
        "    auxiliary probe loss alone would not have revealed it."
    )
    if style_stats:
        logger.info(
            "  * compare slope against the ground-truth %.4f m/s per z-unit; a meaningful",
            style_stats["std"],
        )
        logger.info("    fraction of it is the result to report.")
    logger.info(
        "  * rising slope with guidance scale => CFG amplifies adherence, which is only"
    )
    logger.info("    possible because of the style-dropout training.")

    logger.info("\n" + "=" * 78)
    logger.info("HAND AXIS -- diagnostic only, NOT a steering result")
    logger.info("=" * 78)
    logger.info(
        "In lerobot_style the hand label is a visible cue: r=+0.888 / AUC=0.996 against"
    )
    logger.info(
        "lateral cube position over all 304 episodes, with only 13 free-choice episodes."
    )
    logger.info(
        "A response here cannot be distinguished from the policy reading the scene, and"
    )
    logger.info(
        "guiding hand against a visible cube position is out of distribution. Establishing"
    )
    logger.info(
        "a hand result needs new data: cube centred, hand chosen by coin flip."
    )
    for scale in args.guidance_scales:
        left = [
            r["speed_max_arm"]
            for r in rows
            if r["guidance_scale"] == scale and r["hand"] == "LEFT"
        ]
        right = [
            r["speed_max_arm"]
            for r in rows
            if r["guidance_scale"] == scale and r["hand"] == "RIGHT"
        ]
        if left and right:
            logger.info(
                "  cfg=%.1f  mean predicted speed  LEFT=%.4f  RIGHT=%.4f  (m/s)",
                scale,
                float(np.mean(left)),
                float(np.mean(right)),
            )


if __name__ == "__main__":
    main(tyro.cli(ArgsConfig))
