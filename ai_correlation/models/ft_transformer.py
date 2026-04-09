"""
FT-Transformer (Feature Tokenizer Transformer) for event classification.

Specialized adaptation of Transformer for tabular data (normalized security events).
Each feature is converted into an embedding ("feature tokenization"), then processed
by self-attention to capture complex non-linear feature interactions.

Architecture reference: Section 2.1.1, Section 2.2 Level 2 (Event Classification Layer).

Key idea: tokenize each feature (numeric or categorical) into an embedding,
then apply Transformer encoder blocks with self-attention.
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class NumericFeatureTokenizer(nn.Module):
    """
    Tokenize numeric features into embeddings.

    Each numeric feature x_i is transformed into an embedding:
        e_i = x_i * w_i + b_i
    where w_i and b_i are learnable parameters.
    """

    def __init__(self, n_numeric_features: int, d_token: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_numeric_features, d_token))
        self.bias = nn.Parameter(torch.zeros(n_numeric_features, d_token))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, n_numeric_features) float tensor
        Returns:
            (batch_size, n_numeric_features, d_token) embeddings
        """
        return x.unsqueeze(-1) * self.weight + self.bias


class CategoricalFeatureTokenizer(nn.Module):
    """
    Tokenize categorical features into embeddings using lookup tables.

    Each categorical feature is mapped to an embedding via nn.Embedding.
    """

    def __init__(self, category_sizes: list[int], d_token: int):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=size + 1, embedding_dim=d_token)
            for size in category_sizes
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, n_categorical_features) int tensor
        Returns:
            (batch_size, n_categorical_features, d_token) embeddings
        """
        return torch.stack(
            [emb(x[:, i]) for i, emb in enumerate(self.embeddings)],
            dim=1,
        )


class TransformerBlock(nn.Module):
    """Standard Transformer encoder block with pre-norm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm self-attention
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out

        # Pre-norm feed-forward
        normed = self.norm2(x)
        ff_out = self.ff(normed)
        x = x + ff_out

        return x


class FTTransformer(nn.Module):
    """
    FT-Transformer for security event classification.

    Pipeline:
    1. Tokenize numeric features (linear projection per feature)
    2. Tokenize categorical features (embedding lookup per feature)
    3. Add [CLS] token
    4. Apply Transformer encoder blocks with self-attention
    5. Use [CLS] token output for classification and embedding extraction

    Outputs:
    - anomaly_score: probability that the event is anomalous
    - embedding: rich feature representation for downstream models
    """

    def __init__(
        self,
        n_numeric_features: int,
        category_sizes: list[int],
        d_token: int = 64,
        n_blocks: int = 3,
        n_heads: int = 4,
        d_ff_factor: float = 4.0 / 3.0,
        dropout: float = 0.1,
        n_classes: int = 2,
    ):
        super().__init__()
        self.d_token = d_token
        n_total_features = n_numeric_features + len(category_sizes)

        # Feature tokenizers
        self.numeric_tokenizer = NumericFeatureTokenizer(n_numeric_features, d_token)
        self.categorical_tokenizer = CategoricalFeatureTokenizer(category_sizes, d_token)

        # [CLS] token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.02)

        # Transformer blocks
        d_ff = int(d_token * d_ff_factor)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_token, n_heads, d_ff, dropout)
            for _ in range(n_blocks)
        ])

        # Output heads
        self.norm = nn.LayerNorm(d_token)
        self.classifier = nn.Linear(d_token, n_classes)

        logger.info(
            "FTTransformer initialized: %d features, d=%d, %d blocks, %d heads",
            n_total_features, d_token, n_blocks, n_heads,
        )

    def forward(
        self,
        x_numeric: torch.Tensor,
        x_categorical: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x_numeric: (batch_size, n_numeric) float tensor
            x_categorical: (batch_size, n_categorical) int tensor

        Returns:
            Dict with:
            - 'logits': (batch_size, n_classes) classification logits
            - 'anomaly_score': (batch_size,) anomaly probability [0,1]
            - 'embedding': (batch_size, d_token) rich event representation
        """
        # Tokenize features
        num_tokens = self.numeric_tokenizer(x_numeric)
        cat_tokens = self.categorical_tokenizer(x_categorical)

        # Concatenate all tokens + CLS
        tokens = torch.cat([num_tokens, cat_tokens], dim=1)
        batch_size = tokens.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)

        # Apply Transformer blocks
        for block in self.blocks:
            tokens = block(tokens)

        # Extract CLS output
        cls_output = self.norm(tokens[:, 0])

        # Classification
        logits = self.classifier(cls_output)
        anomaly_score = F.softmax(logits, dim=-1)[:, 1]

        return {
            "logits": logits,
            "anomaly_score": anomaly_score,
            "embedding": cls_output,
        }

    def get_embedding_dim(self) -> int:
        """Return the dimension of output embeddings."""
        return self.d_token
