"""
attention.py

Implements Multi-Head Self Attention with causal (masked) attention,
which is the core mechanism that lets decoder-only models
(GPT, Llama, Mistral, etc.) generate text one token at a time.
"""

import math

import torch
import torch.nn as nn

from config import DROPOUT


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self Attention with Causal Masking.

    Splits embeddings into multiple attention heads so the model can
    learn different relationships in parallel.

    A causal mask ensures each token can only attend to itself and
    previous tokens, never future tokens.
    """

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()

        assert (
            embed_dim % num_heads == 0
        ), "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Linear projections for Query, Key and Value
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # Dropout applied to attention weights
        self.attention_dropout = nn.Dropout(DROPOUT)

    def _split_heads(
        self,
        x: torch.Tensor,
        batch_size: int,
        seq_len: int,
    ) -> torch.Tensor:
        """
        Reshape:
        (batch_size, seq_len, embed_dim)
                    ↓
        (batch_size, num_heads, seq_len, head_dim)
        """
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        # Compute Query, Key and Value
        Q = self._split_heads(self.q_proj(x), batch_size, seq_len)
        K = self._split_heads(self.k_proj(x), batch_size, seq_len)
        V = self._split_heads(self.v_proj(x), batch_size, seq_len)

        # Scaled Dot-Product Attention
        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        # Causal Mask (prevent attention to future tokens)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device),
            diagonal=1,
        ).bool()

        scores = scores.masked_fill(causal_mask, float("-inf"))

        # Convert scores to probabilities
        attn_weights = torch.softmax(scores, dim=-1)

        # Attention Dropout
        attn_weights = self.attention_dropout(attn_weights)

        # Weighted sum of Values
        attn_output = torch.matmul(attn_weights, V)

        # Merge attention heads
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.embed_dim)
        )

        # Final projection
        return self.out_proj(attn_output)