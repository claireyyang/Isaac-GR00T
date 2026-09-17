# SPDX-License-Identifier: Apache-2.0
"""GR00T modality config for the style-conditioned Unitree G1 (Dex3) dataset.

Identical to ``g1_dex3_modality_config.py`` plus a ``style`` modality that carries the
per-episode motion-quality label used as global conditioning in the DiT action head.

Use it *instead of* the plain config -- not alongside it. Both register under
``EmbodimentTag.NEW_EMBODIMENT`` and ``register_modality_config`` asserts a tag is only
registered once, so importing both raises.

    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path examples/G1Dex3/g1_dex3_style_modality_config.py \
    --style-dim 3

Style layout (order matters -- it must match ``style_keys`` and sum to ``style_dim``):

    [is_left, is_right, speed_norm]   # 3-dim, dimensionless
     └── one-hot from episodes.jsonl `style_hand` (0=LEFT, 1=RIGHT)
                       └── episodes.jsonl `style_speed_norm`

``speed_norm`` is a z-score fit once by the upstream extractor and persisted in
``meta/style_stats.json`` (mu=0.09700707 m/s, sigma=0.03179748). It is passed through
verbatim -- GR00T never normalizes the style vector, and eval must reuse that same file
rather than refitting. De-normalize with ``speed = z * sigma + mu`` to report m/s.

⚠️ The hand axis is a *visible cue* in this dataset, not an independent style axis: an
HSV segmentation of frame 0 of ego_view over all 304 episodes gives r=+0.888 / AUC=0.996
between lateral cube position and `style_hand`, with only 13 episodes in a lateral bin
where both hands occur. It is trained (CFG dropout must cover the whole vector) but no
steering claim should be made on it. The speed axis is near-independent of hand
(corr = -0.125) and is the axis the response-curve eval reports.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


ACTION_HORIZON = 16  # number of future steps the model predicts

g1_dex3_style_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["ego_view", "left_wrist", "right_wrist"],
    ),
    # Proprioception: absolute EEF poses (9D each) + Dex3 joint positions (7D each).
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["left_arm_eef", "left_hand", "right_arm_eef", "right_hand"],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(ACTION_HORIZON)),
        modality_keys=["left_arm_eef", "left_hand", "right_arm_eef", "right_hand"],
        action_configs=[
            # left_arm_eef: relative end-effector (9D xyz+rot6d), delta vs left_arm_eef state
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROT6D,
                state_key="left_arm_eef",
            ),
            # left_hand: absolute Dex3 joint targets (following the G1 hand convention)
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
                state_key="left_hand",
            ),
            # right_arm_eef: relative end-effector (9D xyz+rot6d)
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROT6D,
                state_key="right_arm_eef",
            ),
            # right_hand: absolute Dex3 joint targets
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
                state_key="right_hand",
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
    # Episode-level, read from meta/episodes.jsonl (not the per-frame parquet) and
    # broadcast constant across the episode. hand -> 2 dims, speed -> 1 dim.
    "style": ModalityConfig(
        delta_indices=[0],
        modality_keys=["hand", "speed"],
    ),
}

register_modality_config(g1_dex3_style_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
