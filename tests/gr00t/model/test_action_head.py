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

"""
Test Gr00tN1d7ActionHead: flow matching forward, get_action, feature encoding.

These tests instantiate the action head directly (no backbone required)
and feed it synthetic backbone output tensors.
"""

import math

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature


def _small_config(**overrides) -> Gr00tN1d7Config:
    defaults = dict(
        backbone_embedding_dim=64,
        hidden_size=64,
        input_embedding_dim=64,
        max_state_dim=7,
        max_action_dim=7,
        action_horizon=4,
        state_history_length=1,
        num_inference_timesteps=2,
        max_num_embodiments=4,
        add_pos_embed=True,
        use_vlln=True,
        max_seq_len=32,
        use_alternate_vl_dit=False,
        attend_text_every_n_blocks=2,
        tune_projector=True,
        tune_diffusion_model=True,
        tune_vlln=True,
        state_dropout_prob=0.0,
        noise_beta_alpha=1.5,
        noise_beta_beta=1.0,
        noise_s=0.999,
        num_timestep_buckets=1000,
        attn_dropout=0.0,
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": 2,
            "num_attention_heads": 2,
            "attention_head_dim": 32,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "output_dim": 64,
            "interleave_self_attention": True,
        },
    )
    defaults.update(overrides)
    return Gr00tN1d7Config(**defaults)


@pytest.fixture
def action_head():
    config = _small_config()
    head = Gr00tN1d7ActionHead(config)
    head.eval()
    return head, config


def _make_backbone_output(config, batch_size=2, seq_len=8):
    return BatchFeature(
        data={
            "backbone_features": torch.randn(batch_size, seq_len, config.backbone_embedding_dim),
            "backbone_attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long),
            "image_mask": torch.ones(batch_size, seq_len, dtype=torch.bool),
        }
    )


def _make_action_input(config, batch_size=2):
    return BatchFeature(
        data={
            "state": torch.randn(batch_size, config.state_history_length, config.max_state_dim),
            "action": torch.randn(batch_size, config.action_horizon, config.max_action_dim),
            "embodiment_id": torch.zeros(batch_size, dtype=torch.long),
            "action_mask": torch.ones(batch_size, config.action_horizon, config.max_action_dim),
        }
    )


class TestActionHeadForward:
    """Test training forward pass."""

    def test_forward_returns_loss(self, action_head):
        head, config = action_head
        head.train()
        out = head.forward(_make_backbone_output(config), _make_action_input(config))
        assert "loss" in out
        assert out["loss"].dim() == 0
        assert torch.isfinite(out["loss"])

    def test_forward_loss_shape(self, action_head):
        head, config = action_head
        head.train()
        out = head.forward(_make_backbone_output(config), _make_action_input(config))
        assert out["action_loss"].shape == (2, config.action_horizon, config.max_action_dim)

    def test_forward_with_state_dropout(self):
        config = _small_config(state_dropout_prob=0.5)
        head = Gr00tN1d7ActionHead(config)
        head.train()
        out = head.forward(_make_backbone_output(config), _make_action_input(config))
        assert torch.isfinite(out["loss"])


class TestActionHeadGetAction:
    """Test inference (denoising loop)."""

    def test_get_action_output_shape(self, action_head):
        head, config = action_head
        action_input = _make_action_input(config)
        del action_input["action"]  # get_action doesn't need ground-truth action
        out = head.get_action(_make_backbone_output(config), action_input)
        assert "action_pred" in out
        assert out["action_pred"].shape == (2, config.action_horizon, config.max_action_dim)

    def test_get_action_no_grad(self, action_head):
        head, config = action_head
        action_input = _make_action_input(config)
        del action_input["action"]
        out = head.get_action(_make_backbone_output(config), action_input)
        assert not out["action_pred"].requires_grad

    def test_get_action_single_sample(self, action_head):
        head, config = action_head
        action_input = _make_action_input(config, batch_size=1)
        del action_input["action"]
        out = head.get_action(
            _make_backbone_output(config, batch_size=1),
            action_input,
        )
        assert out["action_pred"].shape[0] == 1


class TestActionHeadEncodeFeatures:
    """Test feature encoding helper."""

    def test_encode_features_shapes(self, action_head):
        head, config = action_head
        result = head._encode_features(
            _make_backbone_output(config),
            _make_action_input(config),
        )
        assert result["backbone_features"].shape == (2, 8, config.backbone_embedding_dim)
        assert result["state_features"].shape == (2, 1, config.input_embedding_dim)


def _beta_time_moments(alpha: float, beta: float, noise_s: float) -> tuple[float, float]:
    """Closed-form mean/variance of sample_time's output, derived from config.

    sample_time draws ``b ~ Beta(alpha, beta)`` and returns ``s = (1 - b) * noise_s``.
    The moments are re-derived here from the config values (not hand-picked
    constants and not a fingerprint of whatever the code currently emits), so
    the assertions are an independent oracle for the sampler rather than an
    author-vs-author restatement.
    """
    mean_b = alpha / (alpha + beta)
    var_b = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1.0))
    mean_s = (1.0 - mean_b) * noise_s
    var_s = (noise_s**2) * var_b
    return mean_s, var_s


class TestActionHeadTimeSamplingMetaSafe:
    """Oracle tests for sample_time under meta / no_init_weights construction.

    Regression guard: when the action head is built while the default device is
    meta (as happens inside a nested from_pretrained), sample_time must still
    produce a valid, correctly-distributed noise schedule on the requested
    device — not a crash or uninitialized values from a meta-backed Beta.
    """

    @pytest.mark.parametrize(
        "alpha,beta,noise_s",
        [(1.5, 1.0, 0.999), (2.0, 3.0, 0.95)],
    )
    def test_sample_time_under_meta_construction(self, alpha, beta, noise_s):
        config = _small_config(noise_beta_alpha=alpha, noise_beta_beta=beta, noise_s=noise_s)
        # Reproduce the production failure condition: the whole action head is
        # instantiated while the default device is meta.
        with torch.device("meta"):
            head = Gr00tN1d7ActionHead(config)

        torch.manual_seed(0)
        n = 200_000
        sample = head.sample_time(n, device="cpu", dtype=torch.float32)

        # Requested device/dtype honored even though the module was built on meta.
        assert sample.device.type == "cpu"
        assert sample.dtype == torch.float32
        # No uninitialized / nan / inf leakage from a meta-backed distribution.
        assert torch.isfinite(sample).all()
        # Transformed-Beta support: s = (1 - b) * noise_s with b in [0, 1].
        assert (sample >= 0).all()
        assert (sample <= noise_s + 1e-6).all()

        # Distribution matches Beta(alpha, beta) transformed; RHS from config.
        mean_s, var_s = _beta_time_moments(alpha, beta, noise_s)
        assert math.isclose(sample.mean().item(), mean_s, abs_tol=5e-3)
        assert math.isclose(sample.var(unbiased=False).item(), var_s, rel_tol=0.1)

    def test_sample_time_construction_device_invariant(self):
        """Construction device must not change the sampled noise stream."""
        config = _small_config()
        head_real = Gr00tN1d7ActionHead(config)
        with torch.device("meta"):
            head_meta = Gr00tN1d7ActionHead(config)

        n = 200_000
        torch.manual_seed(1234)
        s_real = head_real.sample_time(n, device="cpu", dtype=torch.float32)
        torch.manual_seed(1234)
        s_meta = head_meta.sample_time(n, device="cpu", dtype=torch.float32)

        # Same seed + config-derived sampler ⇒ byte-identical stream regardless
        # of whether the head was constructed on a real device or on meta.
        assert torch.equal(s_real, s_meta)


class TestActionHeadTrainableParams:
    """Test parameter freezing."""

    def test_all_trainable_by_default(self, action_head):
        head, _ = action_head
        head.set_trainable_parameters(True, True, True)
        assert all(p.requires_grad for p in head.parameters())

    def test_freeze_projector(self):
        config = _small_config()
        head = Gr00tN1d7ActionHead(config)
        head.set_trainable_parameters(False, True, True)
        for p in head.state_encoder.parameters():
            assert not p.requires_grad
        for p in head.action_encoder.parameters():
            assert not p.requires_grad

    def test_freeze_diffusion(self):
        config = _small_config()
        head = Gr00tN1d7ActionHead(config)
        head.set_trainable_parameters(True, False, True)
        for p in head.model.parameters():
            assert not p.requires_grad


STYLE_DIM = 3
# [is_left, is_right, speed_norm] -- the layout produced by the G1-Dex3 style config.
STYLE_BATCH = torch.tensor([[1.0, 0.0, 0.55], [0.0, 1.0, -1.20]])


def _style_config(**overrides) -> Gr00tN1d7Config:
    """Small config with style conditioning on.

    input_embedding_dim must equal the DiT inner dim (heads * head_dim = 2 * 32 = 64) --
    the action head asserts this, since one embedding width feeds both injection sites.
    """
    defaults = dict(
        style_dim=STYLE_DIM,
        style_hidden_dim=16,
        style_inject_mode="both",
        style_dropout_prob=0.1,
        style_aux_loss_weight=0.1,
        style_onehot_groups=[2],
    )
    defaults.update(overrides)
    return _small_config(**defaults)


def _make_style_action_input(config, batch_size=2, with_action=True):
    data = _make_action_input(config, batch_size).data
    if not with_action:
        data.pop("action")
    data["style"] = STYLE_BATCH[:batch_size].clone()
    return BatchFeature(data=data)


class TestStyleConditioning:
    """Style conditioning: injection, CFG dropout, aux loss, guided sampling."""

    def test_style_disabled_builds_no_parameters(self):
        """style_dim=0 must be a complete no-op -- the regression guarantee for every
        embodiment that does not use style."""
        head = Gr00tN1d7ActionHead(_small_config())
        assert head.style_encoder is None
        assert head.style_probe is None
        assert not [n for n, _ in head.named_parameters() if "style" in n]

    def test_style_disabled_forward_has_no_style_outputs(self):
        config = _small_config()
        head = Gr00tN1d7ActionHead(config)
        head.train()
        out = head.forward(_make_backbone_output(config), _make_action_input(config))
        assert not [k for k in out if k.startswith("style")]

    def test_forward_returns_finite_style_losses(self):
        config = _style_config()
        head = Gr00tN1d7ActionHead(config)
        head.train()
        out = head.forward(
            _make_backbone_output(config), _make_style_action_input(config)
        )
        for key in ("loss", "style_aux_loss", "style_cat_loss", "style_reg_loss"):
            assert key in out, f"missing {key}"
            assert torch.isfinite(out[key]).all(), f"{key} is not finite"
        # The categorical and regression terms are reported separately on purpose: pooling
        # them hides a dimension that is recoverable from the observation alone.
        assert out["style_aux_loss"].item() == pytest.approx(
            out["style_cat_loss"].item() + out["style_reg_loss"].item(), rel=1e-5
        )

    def test_missing_style_key_raises_clearly(self):
        config = _style_config()
        head = Gr00tN1d7ActionHead(config)
        head.train()
        with pytest.raises(ValueError, match="no 'style' key"):
            head.forward(_make_backbone_output(config), _make_action_input(config))

    def test_style_projections_are_zero_init(self):
        """Zero-init output projections make the style path a no-op at step 0, so a
        finetune starts exactly at the pretrained policy."""
        head = Gr00tN1d7ActionHead(_style_config())
        adaln, token = head.style_encoder(STYLE_BATCH, None)
        assert torch.count_nonzero(adaln) == 0
        assert torch.count_nonzero(token) == 0

    def test_dropout_substitutes_the_learned_null(self):
        head = Gr00tN1d7ActionHead(_style_config())
        # Break the zero-init so conditional and null outputs are distinguishable.
        with torch.no_grad():
            torch.nn.init.normal_(head.style_encoder.to_adaln.weight, std=0.5)
            head.style_encoder.null_embedding.normal_(std=1.0)
        all_dropped = torch.ones(len(STYLE_BATCH), dtype=torch.bool)
        none_dropped = torch.zeros(len(STYLE_BATCH), dtype=torch.bool)

        dropped, _ = head.style_encoder(STYLE_BATCH, all_dropped)
        kept, _ = head.style_encoder(STYLE_BATCH, none_dropped)
        assert not torch.allclose(dropped, kept)
        # Every dropped sample collapses onto the same unconditional embedding, regardless
        # of what its style vector was.
        assert torch.allclose(dropped[0], dropped[1], atol=1e-6)

    def test_dropout_rate_matches_config(self):
        """Without dropout there is no unconditional branch and CFG is impossible, so the
        rate actually firing is worth pinning."""
        config = _style_config(style_dropout_prob=0.25)
        head = Gr00tN1d7ActionHead(config)
        head.train()
        torch.manual_seed(0)
        batch = 2048
        _, _, drop_mask = head._style_conditioning(
            BatchFeature(data={"style": torch.zeros(batch, STYLE_DIM)}),
            batch,
            torch.device("cpu"),
            torch.float32,
        )
        assert drop_mask.float().mean().item() == pytest.approx(0.25, abs=0.03)

    def test_no_dropout_in_eval_mode(self):
        config = _style_config(style_dropout_prob=1.0)
        head = Gr00tN1d7ActionHead(config)
        head.eval()
        _, _, drop_mask = head._style_conditioning(
            BatchFeature(data={"style": torch.zeros(8, STYLE_DIM)}),
            8,
            torch.device("cpu"),
            torch.float32,
        )
        assert not drop_mask.any()

    def test_force_null_drops_everything(self):
        head = Gr00tN1d7ActionHead(_style_config())
        head.eval()
        _, _, drop_mask = head._style_conditioning(
            BatchFeature(data={"style": torch.zeros(8, STYLE_DIM)}),
            8,
            torch.device("cpu"),
            torch.float32,
            force_null=True,
        )
        assert drop_mask.all()

    @pytest.mark.parametrize(
        "mode,expect_temb,expect_token",
        [("adaln", True, False), ("token", False, True), ("both", True, True)],
    )
    def test_inject_mode_selects_sites(self, mode, expect_temb, expect_token):
        config = _style_config(style_inject_mode=mode)
        head = Gr00tN1d7ActionHead(config)
        extra_temb, style_token, _ = head._style_conditioning(
            BatchFeature(data={"style": STYLE_BATCH}),
            len(STYLE_BATCH),
            torch.device("cpu"),
            torch.float32,
        )
        assert (extra_temb is not None) == expect_temb
        assert (style_token is not None) == expect_token
        if expect_token:
            assert style_token.shape == (
                len(STYLE_BATCH),
                1,
                config.input_embedding_dim,
            )

    def test_invalid_inject_mode_raises(self):
        with pytest.raises(ValueError, match="style_inject_mode"):
            Gr00tN1d7ActionHead(_style_config(style_inject_mode="adalnn"))

    def test_style_token_does_not_shift_the_action_slice(self):
        """The style token is prepended, and the action slice is taken from the tail, so
        the predicted action shape must be unchanged by the extra token."""
        config = _style_config(style_inject_mode="both")
        head = Gr00tN1d7ActionHead(config)
        head.train()
        out = head.forward(
            _make_backbone_output(config), _make_style_action_input(config)
        )
        assert out["action_loss"].shape == (
            2,
            config.action_horizon,
            config.max_action_dim,
        )

    def test_guidance_scale_changes_the_prediction(self):
        config = _style_config()
        head = Gr00tN1d7ActionHead(config)
        # Zero-init means cond == uncond, so CFG is a no-op until the projections move.
        with torch.no_grad():
            torch.nn.init.normal_(head.style_encoder.to_adaln.weight, std=0.1)
            torch.nn.init.normal_(head.style_encoder.to_token.weight, std=0.1)
            head.style_encoder.null_embedding.normal_(std=1.0)
        head.eval()

        backbone_output = _make_backbone_output(config)
        action_input = _make_style_action_input(config, with_action=False)
        with torch.no_grad():
            torch.manual_seed(7)
            unguided = head.get_action(backbone_output, action_input)["action_pred"]
            torch.manual_seed(7)
            guided = head.get_action(
                backbone_output, action_input, options={"style_guidance_scale": 3.0}
            )["action_pred"]
        # The attention kernel is not bitwise deterministic (~1e-7 between identical
        # calls), so require an effect comfortably above that floor.
        assert (guided - unguided).abs().max() > 1e-4

    def test_freeze_style_leaves_diffusion_trainable(self):
        """The style modules are siblings of self.model, so the two freeze independently."""
        head = Gr00tN1d7ActionHead(_style_config())
        head.set_trainable_parameters(True, True, True, tune_style=False)
        assert not any(p.requires_grad for p in head.style_encoder.parameters())
        assert not any(p.requires_grad for p in head.style_probe.parameters())
        assert all(p.requires_grad for p in head.model.parameters())

    def test_freeze_diffusion_leaves_style_trainable(self):
        head = Gr00tN1d7ActionHead(_style_config())
        head.set_trainable_parameters(True, False, True, tune_style=True)
        assert not any(p.requires_grad for p in head.model.parameters())
        assert all(p.requires_grad for p in head.style_encoder.parameters())

    def test_style_gradients_flow_after_first_step(self):
        """The zero-init projections give the trunk no gradient at step 0 (grad wrt the
        trunk output is W.T @ grad_out == 0). It must start training once the projection
        weights move, or the encoder would be permanently dead.

        Dropout is off here on purpose: the trunk only receives gradient from samples that
        actually kept their style code, so a dropped-out batch legitimately contributes
        nothing and would make this test flaky rather than wrong.
        """
        config = _style_config(style_dropout_prob=0.0)
        head = Gr00tN1d7ActionHead(config)
        head.train()
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-2)
        torch.manual_seed(0)

        trunk = head.style_encoder.trunk[0].weight
        grad_norms = []
        for _ in range(3):
            optimizer.zero_grad()
            # Rebuild inputs each step: process_backbone_output mutates the dict it is
            # given, so reusing one would backward through a freed graph.
            head.forward(
                _make_backbone_output(config), _make_style_action_input(config, 2)
            )["loss"].backward()
            grad_norms.append(0.0 if trunk.grad is None else float(trunk.grad.norm()))
            optimizer.step()

        assert grad_norms[0] == 0.0, "expected zero-init to yield no trunk gradient at step 0"
        assert grad_norms[-1] > 0.0, "style trunk never started training"

    def test_aux_loss_survives_an_all_dropped_batch(self):
        """At small batch sizes every sample can be dropped; the probe has nothing to
        reconstruct and must not divide by zero."""
        config = _style_config(style_dropout_prob=1.0)
        head = Gr00tN1d7ActionHead(config)
        head.train()
        out = head.forward(
            _make_backbone_output(config), _make_style_action_input(config)
        )
        assert out["style_drop_frac"] == 1.0
        assert out["style_aux_loss"] == 0.0
        assert torch.isfinite(out["loss"]).all()
