"""
feed_forward.py

Implements the Position-wise Feed Forward Network (FFN)
used inside each Transformer Decoder Block.

The FFN is applied independently to every token after
the attention layer.
"""

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """
    Position-wise Feed Forward Network.

    Architecture:

        Linear
           ↓
         GELU
           ↓
        Linear

    Expands the embedding dimension into a larger hidden space,
    applies a non-linear activation, then projects it back to the
    original embedding dimension.
    """

    def __init__(
        self,
        embed_dim: int,
        ff_hidden_dim: int,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden_dim),
            nn.GELU(),
            nn.Linear(ff_hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)