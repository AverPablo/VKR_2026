"""
Temporal Transformer for sequential analysis of security events.

Based on the CSAT-DRM (Cross-Sequence Aligned Transformer) concept for
analyzing temporal dependencies and correlating events from different
sources even when they occur asynchronously.

Architecture reference: Section 2.1.2, Section 2.2 Level 3 (Sequential Analysis Layer).

Key features:
- Temporal positional encoding for event timestamps
- Cross-sequence alignment for multi-source event correlation
- Kill chain pattern detection
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class TemporalPositionalEncoding(nn.Module):
    """
    Positional encoding based on actual event timestamps.

    Unlike standard positional encoding that uses position indices,
    this uses actual time deltas between events to preserve temporal
    information critical for attack chain detection.
    """

    def __init__(self, d_model: int, max_timedelta: float = 3600.0):
        super().__init__()
        self.d_model = d_model
        self.max_timedelta = max_timedelta
        self.time_proj = nn.Linear(1, d_model)

    def forward(
        self, x: torch.Tensor, timestamps: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, d_model) event embeddings
            timestamps: (batch_size, seq_len) event timestamps in seconds

        Returns:
            (batch_size, seq_len, d_model) time-enhanced embeddings
        """
        # Compute relative time deltas from first event
        t0 = timestamps[:, :1]
        deltas = (timestamps - t0) / self.max_timedelta
        deltas = deltas.clamp(-1.0, 1.0)

        # Project time deltas to d_model dimensions
        time_encoding = self.time_proj(deltas.unsqueeze(-1))

        # Standard sinusoidal encoding as additive component
        seq_len = x.shape[1]
        position = torch.arange(seq_len, device=x.device).float().unsqueeze(0)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, device=x.device).float()
            * (-math.log(10000.0) / self.d_model)
        )
        pe = torch.zeros(1, seq_len, self.d_model, device=x.device)
        pe[0, :, 0::2] = torch.sin(position.unsqueeze(-1) * div_term)
        pe[0, :, 1::2] = torch.cos(position.unsqueeze(-1) * div_term)

        return x + time_encoding + pe


class CrossSequenceAlignment(nn.Module):
    """
    Cross-sequence alignment mechanism (inspired by CSAT-DRM).

    Aligns events from different sources (e.g., network logs and OS logs)
    to find temporal correlations even when events are asynchronous.
    Uses cross-attention between source-specific subsequences.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        seq_a: torch.Tensor,
        seq_b: torch.Tensor,
    ) -> torch.Tensor:
        """
        Cross-attend from seq_a to seq_b.

        Args:
            seq_a: (batch_size, seq_len_a, d_model) query sequence
            seq_b: (batch_size, seq_len_b, d_model) key/value sequence

        Returns:
            (batch_size, seq_len_a, d_model) aligned representation
        """
        aligned, _ = self.cross_attn(seq_a, seq_b, seq_b)
        return self.norm(seq_a + aligned)


class TemporalTransformerBlock(nn.Module):
    """Transformer block with temporal awareness."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.self_attn(normed, normed, normed, attn_mask=mask)
        x = x + attn_out
        normed = self.norm2(x)
        x = x + self.ff(normed)
        return x


class TemporalTransformer(nn.Module):
    """
    Temporal Transformer for event sequence analysis.

    Analyzes sequences of event embeddings (from FT-Transformer)
    to detect temporal patterns indicative of attack kill chains.

    Pipeline:
    1. Project FT-Transformer embeddings to temporal space
    2. Add temporal positional encoding (using real timestamps)
    3. Apply self-attention Transformer blocks
    4. Optionally apply cross-sequence alignment for multi-source correlation
    5. Output behavioral pattern features and sequence-level embedding

    Outputs:
    - sequence_embedding: summary of the behavioral pattern
    - temporal_features: per-event temporal context features
    - pattern_score: confidence that the sequence matches an attack pattern
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        n_blocks: int = 3,
        n_heads: int = 4,
        d_ff_factor: float = 2.0,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        n_attack_patterns: int = 14,
        use_cross_alignment: bool = True,
    ):
        """
        Args:
            input_dim: Dimension of input embeddings (from FT-Transformer).
            d_model: Internal model dimension.
            n_blocks: Number of Transformer blocks.
            n_heads: Number of attention heads.
            d_ff_factor: Feed-forward dimension multiplier.
            dropout: Dropout rate.
            max_seq_len: Maximum sequence length.
            n_attack_patterns: Number of MITRE ATT&CK tactics to classify.
            use_cross_alignment: Whether to use cross-sequence alignment.
        """
        super().__init__()
        self.d_model = d_model
        self.use_cross_alignment = use_cross_alignment

        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)

        # Temporal positional encoding
        self.temporal_pe = TemporalPositionalEncoding(d_model)

        # Transformer blocks
        d_ff = int(d_model * d_ff_factor)
        self.blocks = nn.ModuleList([
            TemporalTransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_blocks)
        ])

        # Cross-sequence alignment (for multi-source correlation)
        if use_cross_alignment:
            self.cross_alignment = CrossSequenceAlignment(d_model, n_heads, dropout)

        # Sequence-level pooling
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True,
        )
        self.pool_norm = nn.LayerNorm(d_model)

        # Output heads
        self.pattern_classifier = nn.Linear(d_model, n_attack_patterns)
        self.anomaly_head = nn.Linear(d_model, 1)

        logger.info(
            "TemporalTransformer initialized: d=%d, %d blocks, "
            "cross_alignment=%s, %d patterns",
            d_model, n_blocks, use_cross_alignment, n_attack_patterns,
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        timestamps: torch.Tensor,
        source_mask: torch.Tensor = None,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            embeddings: (batch_size, seq_len, input_dim) from FT-Transformer
            timestamps: (batch_size, seq_len) event timestamps in seconds
            source_mask: (batch_size, seq_len) source type indices for
                        cross-sequence alignment (0=source_a, 1=source_b)

        Returns:
            Dict with:
            - 'sequence_embedding': (batch_size, d_model)
            - 'temporal_features': (batch_size, seq_len, d_model)
            - 'pattern_logits': (batch_size, n_attack_patterns)
            - 'pattern_score': (batch_size,) overall anomaly score
        """
        # Project to model dimension
        x = self.input_proj(embeddings)

        # Add temporal encoding
        x = self.temporal_pe(x, timestamps)

        # Apply Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Cross-sequence alignment for multi-source events
        if self.use_cross_alignment and source_mask is not None:
            mask_a = (source_mask == 0).unsqueeze(-1).float()
            mask_b = (source_mask == 1).unsqueeze(-1).float()

            # Weighted extraction of source-specific sequences
            seq_a = x * mask_a
            seq_b = x * mask_b

            # Cross-align source A with context from source B
            x_aligned = self.cross_alignment(seq_a, seq_b)
            x = x + x_aligned

        temporal_features = x

        # Attention-based pooling for sequence embedding
        batch_size = x.shape[0]
        pool_q = self.pool_query.expand(batch_size, -1, -1)
        pooled, _ = self.pool_attn(pool_q, x, x)
        sequence_embedding = self.pool_norm(pooled.squeeze(1))

        # Classification
        pattern_logits = self.pattern_classifier(sequence_embedding)
        pattern_score = torch.sigmoid(self.anomaly_head(sequence_embedding)).squeeze(-1)

        return {
            "sequence_embedding": sequence_embedding,
            "temporal_features": temporal_features,
            "pattern_logits": pattern_logits,
            "pattern_score": pattern_score,
        }

    def get_embedding_dim(self) -> int:
        return self.d_model
