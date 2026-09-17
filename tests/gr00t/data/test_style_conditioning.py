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

"""Style conditioning on the data side: episodes.jsonl -> VLAStepData -> batch.

Covers the four hard-coded gates a new per-sample field has to pass through, plus the
StyleEncoder's initialization and null-embedding contract. Model-side behaviour (injection,
CFG dropout rate, guided sampling, freezing) lives in tests/gr00t/model/test_action_head.py.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from gr00t.data.dataset.lerobot_episode_loader import (
    ALLOWED_MODALITIES,
    STYLE_KEY_WIDTHS,
    STYLE_KEYS,
    LeRobotEpisodeLoader,
)
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.types import EmbodimentTag, ModalityConfig
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
from gr00t.model.modules.style import StyleEncoder, StyleProbe


# A representative episodes.jsonl line from the lerobot_style dataset (episode 0).
EPISODE_META = {
    "episode_index": 0,
    "tasks": ["place cube in hand"],
    "length": 372,
    "strategy": "left",
    "style_hand": 0,
    "style_hand_name": "LEFT",
    "style_speed_norm": 0.5458669609187105,
    "style_speed_raw_mean": 0.11436425839306248,
    "style_speed_raw_peak": 0.26152787143446987,
    "style_valid": True,
    "style_schema_version": 1,
}


def _loader_stub(modality_configs=None):
    """A bare LeRobotEpisodeLoader for exercising create_style_from_meta.

    __init__ requires a real dataset on disk, so this bypasses it: the method under test
    only reads self.modality_configs.
    """
    loader = LeRobotEpisodeLoader.__new__(LeRobotEpisodeLoader)
    loader.modality_configs = modality_configs or {
        "style": ModalityConfig(delta_indices=[0], modality_keys=list(STYLE_KEYS))
    }
    return loader


class TestStyleModalityIsRecognized:
    def test_style_is_an_allowed_modality(self):
        """ALLOWED_MODALITIES is the first gate: an unlisted modality is dropped with only
        a logging.debug, so a missing entry here fails silently rather than loudly."""
        assert "style" in ALLOWED_MODALITIES

    def test_key_widths_cover_every_key(self):
        assert set(STYLE_KEY_WIDTHS) == set(STYLE_KEYS)


class TestCreateStyleFromMeta:
    def test_hand_is_one_hot_and_speed_passes_through(self):
        loader = _loader_stub()
        style = loader.create_style_from_meta(EPISODE_META, nframes=3, style_keys=STYLE_KEYS)

        assert set(style) == {"hand", "speed"}
        # style_hand=0 is LEFT -> [1, 0]
        np.testing.assert_array_equal(style["hand"][0], np.array([1.0, 0.0], dtype=np.float32))
        # speed_norm is a z-score fit once upstream and must not be re-normalized here.
        assert style["speed"][0][0] == pytest.approx(0.5458669609187105, rel=1e-6)

    def test_right_hand_flips_the_one_hot(self):
        loader = _loader_stub()
        meta = {**EPISODE_META, "style_hand": 1, "style_hand_name": "RIGHT", "strategy": "right"}
        style = loader.create_style_from_meta(meta, nframes=1, style_keys=["hand"])
        np.testing.assert_array_equal(style["hand"][0], np.array([0.0, 1.0], dtype=np.float32))

    def test_values_are_constant_across_the_episode(self):
        """Style labels describe the whole demonstration, so every frame gets the same
        value -- the same treatment create_language_from_meta gives the `task` key."""
        loader = _loader_stub()
        style = loader.create_style_from_meta(EPISODE_META, nframes=5, style_keys=STYLE_KEYS)
        for key, values in style.items():
            assert len(values) == 5, key
            for value in values[1:]:
                np.testing.assert_array_equal(value, values[0])

    def test_dtype_is_float32(self):
        loader = _loader_stub()
        style = loader.create_style_from_meta(EPISODE_META, nframes=1, style_keys=STYLE_KEYS)
        for key, values in style.items():
            assert values[0].dtype == np.float32, key

    def test_schema_version_mismatch_raises(self):
        """The label layout is versioned; silently training on a changed layout would
        produce a model conditioned on the wrong axes."""
        loader = _loader_stub()
        meta = {**EPISODE_META, "style_schema_version": 2}
        with pytest.raises(ValueError, match="style_schema_version"):
            loader.create_style_from_meta(meta, nframes=1, style_keys=STYLE_KEYS)

    def test_invalid_episode_raises(self):
        loader = _loader_stub()
        meta = {**EPISODE_META, "style_valid": False}
        with pytest.raises(ValueError, match="style_valid=False"):
            loader.create_style_from_meta(meta, nframes=1, style_keys=STYLE_KEYS)

    def test_out_of_range_hand_raises(self):
        loader = _loader_stub()
        meta = {**EPISODE_META, "style_hand": 2}
        with pytest.raises(ValueError, match="style_hand"):
            loader.create_style_from_meta(meta, nframes=1, style_keys=STYLE_KEYS)

    def test_unknown_key_raises(self):
        loader = _loader_stub()
        with pytest.raises(ValueError, match="not supported"):
            loader.create_style_from_meta(EPISODE_META, nframes=1, style_keys=["jerk"])

    def test_non_finite_speed_raises(self):
        loader = _loader_stub()
        meta = {**EPISODE_META, "style_speed_norm": float("nan")}
        with pytest.raises(ValueError, match="non-finite"):
            loader.create_style_from_meta(meta, nframes=1, style_keys=["speed"])


class TestExtractStepData:
    """The dataset -> VLAStepData hop."""

    @staticmethod
    def _episode_frame(nframes=4):
        return pd.DataFrame(
            {
                "state.arm": [np.zeros(7, dtype=np.float32) for _ in range(nframes)],
                "action.arm": [np.zeros(7, dtype=np.float32) for _ in range(nframes)],
                "language.task": ["place cube in hand"] * nframes,
                "style.hand": [np.array([1.0, 0.0], dtype=np.float32)] * nframes,
                "style.speed": [np.array([0.5458670], dtype=np.float32)] * nframes,
            }
        )

    @staticmethod
    def _modality_configs():
        return {
            "state": ModalityConfig(delta_indices=[0], modality_keys=["arm"]),
            "action": ModalityConfig(delta_indices=[0, 1], modality_keys=["arm"]),
            "language": ModalityConfig(delta_indices=[0], modality_keys=["task"]),
            "style": ModalityConfig(delta_indices=[0], modality_keys=list(STYLE_KEYS)),
        }

    def test_style_reaches_vla_step_data(self):
        step = extract_step_data(
            self._episode_frame(), 0, self._modality_configs(), EmbodimentTag.NEW_EMBODIMENT
        )
        assert step.style is not None
        # Stacked like state/action: (T, d) with T == 1 for delta_indices=[0].
        assert step.style["hand"].shape == (1, 2)
        assert step.style["speed"].shape == (1, 1)
        assert step.style["hand"].dtype == np.float32

    def test_style_is_none_when_not_configured(self):
        """A dataset that declares no style modality must still load -- style_dim=0 models
        are the default."""
        configs = self._modality_configs()
        configs.pop("style")
        step = extract_step_data(
            self._episode_frame(), 0, configs, EmbodimentTag.NEW_EMBODIMENT
        )
        assert step.style is None


class _ProcessorStub:
    """Just the two attributes _build_style_vector reads.

    Constructing a real Gr00tN1d7Processor would download a VLM, so the method is invoked
    unbound against this stand-in.
    """

    def __init__(self, style_dim=3, style_keys=None):
        self.style_dim = style_dim
        self.style_keys = style_keys or list(STYLE_KEYS)


_STYLE_DATA = {
    "hand": np.array([[1.0, 0.0]], dtype=np.float32),
    "speed": np.array([[0.5458670]], dtype=np.float32),
}


def _build_style(stub, style_data):
    return Gr00tN1d7Processor._build_style_vector(stub, style_data)


class TestProcessorStyleVector:
    """The VLAStepData -> flat batch vector hop."""

    def test_concatenates_in_style_keys_order(self):
        style = _build_style(_ProcessorStub(), _STYLE_DATA)
        assert style.shape == (3,)
        assert style.dtype == np.float32
        np.testing.assert_allclose(style, [1.0, 0.0, 0.5458670], rtol=1e-6)

    def test_reversed_key_order_reverses_the_layout(self):
        """The key order is part of the trained model's contract, not a detail."""
        style = _build_style(_ProcessorStub(style_keys=["speed", "hand"]), _STYLE_DATA)
        np.testing.assert_allclose(style, [0.5458670, 1.0, 0.0], rtol=1e-6)

    def test_missing_style_raises_with_actionable_message(self):
        with pytest.raises(ValueError, match="style_dim=3"):
            _build_style(_ProcessorStub(), None)

    def test_missing_key_raises(self):
        with pytest.raises(ValueError, match="missing from sample"):
            _build_style(_ProcessorStub(), {"hand": _STYLE_DATA["hand"]})

    def test_width_mismatch_raises(self):
        with pytest.raises(ValueError, match="does not match style_dim"):
            _build_style(_ProcessorStub(style_dim=5), _STYLE_DATA)


class TestStyleEncoderModule:
    STYLE = torch.tensor([[1.0, 0.0, 0.55], [0.0, 1.0, -1.20]])

    def test_output_projections_are_zero_init(self):
        """So the style path is a no-op at step 0 and a finetune starts exactly at the
        pretrained policy -- random style noise cannot destabilize it."""
        encoder = StyleEncoder(style_dim=3, embedding_dim=16, hidden_dim=8)
        adaln, token = encoder(self.STYLE)
        assert torch.count_nonzero(adaln) == 0
        assert torch.count_nonzero(token) == 0

    def test_shapes(self):
        encoder = StyleEncoder(style_dim=3, embedding_dim=16, hidden_dim=8)
        adaln, token = encoder(self.STYLE)
        assert adaln.shape == (2, 16)
        assert token.shape == (2, 16)

    def test_null_embedding_is_learnable(self):
        """It has to be a parameter: a frozen zero vector is not an unconditional branch,
        it is just the origin of the embedding space."""
        encoder = StyleEncoder(style_dim=3, embedding_dim=16, hidden_dim=8)
        assert encoder.null_embedding.requires_grad
        assert encoder.null_embedding.shape == (1, 8)

    def test_drop_mask_selects_per_sample(self):
        encoder = StyleEncoder(style_dim=3, embedding_dim=16, hidden_dim=8)
        with torch.no_grad():
            torch.nn.init.normal_(encoder.to_adaln.weight, std=0.5)
            encoder.null_embedding.normal_(std=1.0)
        mixed = torch.tensor([True, False])
        adaln, _ = encoder(self.STYLE, mixed)
        all_null, _ = encoder(self.STYLE, torch.tensor([True, True]))
        none_null, _ = encoder(self.STYLE, torch.tensor([False, False]))
        # Row 0 was dropped, row 1 kept.
        torch.testing.assert_close(adaln[0], all_null[0])
        torch.testing.assert_close(adaln[1], none_null[1])
        assert not torch.allclose(adaln[0], none_null[0])

    def test_wrong_width_raises(self):
        encoder = StyleEncoder(style_dim=3, embedding_dim=16, hidden_dim=8)
        with pytest.raises(ValueError, match="width 3"):
            encoder(torch.zeros(2, 4))

    def test_zero_style_dim_raises(self):
        with pytest.raises(ValueError, match="must be positive"):
            StyleEncoder(style_dim=0, embedding_dim=16)

    def test_probe_shape(self):
        probe = StyleProbe(input_dim=16, hidden_dim=8, style_dim=3)
        assert probe(torch.randn(4, 16)).shape == (4, 3)
