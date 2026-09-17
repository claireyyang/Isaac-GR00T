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

"""Modality config for RoboCasa365 v1.0 LeRobot datasets (PandaOmron).

The built-in ``robocasa_panda_omron`` config targets NVIDIA's
``PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/single_panda_gripper.*`` datasets, whose
``observation.state`` carries 12 groups (absolute EEF pose, joint pos/cos/sin/vel,
``gripper_qvel``). RoboCasa's own v1.0 export (`convert_hdf5_lerobot.py`, see
``robocasa/models/assets/groot_dataset_assets/PandaOmron_modality.json``) writes a reduced
16-D state with 5 groups, raw camera names for video, and ``annotation.human.task_description``
for language. Training such a dataset under ``ROBOCASA_PANDA_OMRON`` fails with
``KeyError: 'gripper_qvel'``.

Usage:
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path examples/robocasa365/robocasa365_panda_omron_config.py

Key order below mirrors the built-in ``robocasa_panda_omron`` config for the groups the two
schemas share, so state/action vector layout stays comparable across the two tags.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig


robocasa365_panda_omron_config = {
    # Video keys are the raw RoboCasa camera names used by the v1.0 export. The RoboCasa365
    # eval wrapper publishes these as `video.<camera_name>` alongside its `res256_image_*`
    # aliases, so closed-loop eval needs no changes.
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "robot0_agentview_left",
            "robot0_agentview_right",
            "robot0_eye_in_hand",
        ],
    ),
    # 16-D observation.state: gripper_qpos(2) + base_position(3) + base_rotation(4)
    # + end_effector_position_relative(3) + end_effector_rotation_relative(4).
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "gripper_qpos",
            "base_position",
            "base_rotation",
            "end_effector_position_relative",
            "end_effector_rotation_relative",
        ],
    ),
    # 12-D action, 8-step horizon to match the closed-loop RoboCasa eval (--n-action-steps 8).
    # `action_configs` is intentionally omitted (as in the built-in robocasa_panda_omron config):
    # RoboCasa's recorded EEF action is already a delta command, so no re-referencing against
    # state is wanted, and no relative-action stats need generating.
    "action": ModalityConfig(
        delta_indices=list(range(8)),
        modality_keys=[
            "gripper_close",
            "end_effector_position",
            "end_effector_rotation",
            "base_motion",
            "control_mode",
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(
    robocasa365_panda_omron_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT
)
