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

"""Style conditioning for the flow-matching DiT action head.

A low-dimensional, dimensionless style vector (extracted from a human demonstrative
gesture) is projected into the head's conditioning path, where it acts as a mode selector
over the multimodal action distribution the head already represents: language selects the
task, the style vector selects the execution mode within it.
"""

import torch
from torch import nn


class StyleEncoder(nn.Module):
    """Projects a style vector into DiT conditioning, with a learned null for CFG.

    Produces two embeddings from one shared trunk:
      * ``adaln_emb`` -- added to the DiT's timestep embedding, so it modulates every
        block's AdaLN scale/shift plus the final output shift/scale.
      * ``token_emb`` -- prepended to the state+action token stream as a style token, so
        each action token can attend to it independently (per-region re-grounding, which
        AdaLN alone cannot provide since it modulates all tokens identically).

    Two design points that matter:

    **The learned null sits at the trunk output**, not at the input. One null vector is
    therefore shared by both injection sites, and dropping the condition is a genuine
    substitution of a learned unconditional state rather than feeding a zero vector (which
    the trunk would map to an arbitrary, meaningful-looking embedding).

    **Both output projections are zero-initialized**, so the entire style path is a no-op
    at step 0 and a finetune starts exactly at the pretrained policy -- random style noise
    cannot destabilize it. Gradients still flow: the projection weights receive
    ``grad_out @ h.T != 0``, so the symmetry breaks after the first optimizer step. This
    mirrors the standard adaLN-zero initialization used by DiT-family models.
    """

    def __init__(self, style_dim: int, embedding_dim: int, hidden_dim: int = 512):
        super().__init__()
        if style_dim <= 0:
            raise ValueError(f"style_dim must be positive, got {style_dim}")
        self.style_dim = style_dim
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        self.trunk = nn.Sequential(
            nn.Linear(style_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.to_adaln = nn.Linear(hidden_dim, embedding_dim)
        self.to_token = nn.Linear(hidden_dim, embedding_dim)

        # The unconditional embedding, learned jointly with the conditional path via the
        # style-dropout samples. Initialized to zeros so that at step 0 it coincides with
        # the (also zero-output) conditional path.
        self.null_embedding = nn.Parameter(torch.zeros(1, hidden_dim))

        for proj in (self.to_adaln, self.to_token):
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    def forward(
        self, style: torch.Tensor, drop_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            style: (B, style_dim) float style vectors.
            drop_mask: (B,) bool. True entries are replaced by the learned null embedding.
                None means condition on every sample.

        Returns:
            (adaln_emb, token_emb), each (B, embedding_dim).
        """
        if style.shape[-1] != self.style_dim:
            raise ValueError(
                f"expected style of width {self.style_dim}, got {tuple(style.shape)}"
            )
        h = self.trunk(style)
        if drop_mask is not None:
            null = self.null_embedding.to(dtype=h.dtype).expand_as(h)
            h = torch.where(drop_mask[:, None], null, h)
        return self.to_adaln(h), self.to_token(h)


class StyleProbe(nn.Module):
    """Auxiliary head that reconstructs the style vector from DiT hidden states.

    Serves two purposes: as a regularizer it penalizes the head for ignoring the style
    code (mode collapse onto the marginal action distribution), and as a probe its loss is
    a directly readable measure of how much style information the hidden states carry.

    Note it can only be trained on samples that actually received the style code -- see the
    ``~drop_mask`` gating at the call site. And a style dimension that is independently
    recoverable from the observation (e.g. a hand label that vision already reveals) can be
    reconstructed without using the code at all, so per-dimension losses should be reported
    separately rather than pooled into one number.
    """

    def __init__(self, input_dim: int, hidden_dim: int, style_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, style_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, input_dim) pooled hidden states.

        Returns:
            (B, style_dim) predictions -- logits for one-hot groups, values for regression
            dimensions. The split is applied by the loss, not here.
        """
        return self.net(features)
