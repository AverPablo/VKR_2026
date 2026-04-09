"""
Event preprocessing and feature extraction pipeline.

Transforms raw Wazuh JSON events into numerical feature vectors
suitable for AI model input. Implements the normalization layer
described in Section 3.1.

Architecture reference: Section 2.2, Level 1 (Data Collection & Normalization).
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


# Standard Wazuh event fields for feature extraction
NUMERIC_FEATURES = [
    "rule.level",
    "data.srcport",
    "data.dstport",
]

CATEGORICAL_FEATURES = [
    "rule.id",
    "decoder.name",
    "data.protocol",
    "agent.name",
    "data.win.system.eventID",
]

IP_FEATURES = [
    "data.srcip",
    "data.dstip",
    "agent.ip",
]

TEXT_FEATURES = [
    "rule.description",
    "location",
]


def _safe_get_nested(event: dict, key: str, default=None):
    """Safely get a nested key like 'rule.level' from a dict."""
    parts = key.split(".")
    current = event
    for part in parts:
        if isinstance(current, dict):
            current = current.get(part, default)
        else:
            return default
    return current


def ip_to_numeric(ip_str: Optional[str]) -> list[float]:
    """Convert IP address to numeric octets [0-1 normalized]."""
    if not ip_str or not isinstance(ip_str, str):
        return [0.0, 0.0, 0.0, 0.0]
    try:
        parts = ip_str.split(".")
        if len(parts) == 4:
            return [int(p) / 255.0 for p in parts]
    except (ValueError, AttributeError):
        pass
    return [0.0, 0.0, 0.0, 0.0]


@dataclass
class FeatureExtractorConfig:
    """Configuration for feature extraction."""

    numeric_features: list = field(default_factory=lambda: list(NUMERIC_FEATURES))
    categorical_features: list = field(default_factory=lambda: list(CATEGORICAL_FEATURES))
    ip_features: list = field(default_factory=lambda: list(IP_FEATURES))
    max_categories_per_feature: int = 500
    unknown_category_token: str = "__UNKNOWN__"


class FeatureExtractor:
    """
    Extracts and normalizes features from Wazuh events for AI model input.

    Handles:
    - Numeric features: StandardScaler normalization
    - Categorical features: LabelEncoder + embedding index
    - IP addresses: Octet-based numeric encoding
    - Missing values: Imputation with defaults

    Usage:
        extractor = FeatureExtractor()
        extractor.fit(training_events)
        features = extractor.transform(new_events)
    """

    def __init__(self, config: Optional[FeatureExtractorConfig] = None):
        self.config = config or FeatureExtractorConfig()
        self._label_encoders: dict[str, LabelEncoder] = {}
        self._scaler = StandardScaler()
        self._is_fitted = False
        self._feature_dim: int = 0

    def _extract_raw_features(self, events: list[dict]) -> pd.DataFrame:
        """Extract raw feature values from a list of Wazuh events."""
        rows = []
        for event in events:
            row = {}
            for feat in self.config.numeric_features:
                val = _safe_get_nested(event, feat)
                try:
                    row[feat] = float(val) if val is not None and val != "" else 0.0
                except (ValueError, TypeError):
                    row[feat] = 0.0

            for feat in self.config.categorical_features:
                val = _safe_get_nested(event, feat)
                row[feat] = str(val) if val is not None else self.config.unknown_category_token

            for feat in self.config.ip_features:
                val = _safe_get_nested(event, feat)
                octets = ip_to_numeric(val)
                for i, octet in enumerate(octets):
                    row[f"{feat}_oct{i}"] = octet

            rows.append(row)

        return pd.DataFrame(rows)

    def fit(self, events: list[dict]) -> "FeatureExtractor":
        """
        Fit the feature extractor on training events.

        Learns encoding mappings for categorical features
        and normalization parameters for numeric features.
        """
        df = self._extract_raw_features(events)

        # Fit label encoders for categorical features
        for feat in self.config.categorical_features:
            le = LabelEncoder()
            unique_vals = df[feat].unique().tolist()
            if self.config.unknown_category_token not in unique_vals:
                unique_vals.append(self.config.unknown_category_token)
            if len(unique_vals) > self.config.max_categories_per_feature:
                top_vals = df[feat].value_counts().head(
                    self.config.max_categories_per_feature - 1
                ).index.tolist()
                unique_vals = top_vals + [self.config.unknown_category_token]
            le.fit(unique_vals)
            self._label_encoders[feat] = le

        # Fit scaler for numeric + IP features
        numeric_cols = self.config.numeric_features + [
            f"{feat}_oct{i}"
            for feat in self.config.ip_features
            for i in range(4)
        ]
        if numeric_cols:
            self._scaler.fit(df[numeric_cols].values)

        # Compute total feature dimension
        n_numeric = len(numeric_cols)
        n_categorical = len(self.config.categorical_features)
        self._feature_dim = n_numeric + n_categorical
        self._is_fitted = True

        logger.info(
            "FeatureExtractor fitted: %d numeric, %d categorical, dim=%d",
            n_numeric, n_categorical, self._feature_dim,
        )
        return self

    def transform(self, events: list[dict]) -> dict[str, np.ndarray]:
        """
        Transform events into model-ready feature arrays.

        Returns:
            Dict with:
            - 'numeric': np.ndarray of shape (n_events, n_numeric_features)
            - 'categorical': np.ndarray of shape (n_events, n_categorical_features) as int indices
            - 'combined': np.ndarray of shape (n_events, total_feature_dim) as float
        """
        if not self._is_fitted:
            raise RuntimeError("FeatureExtractor must be fitted before transform()")

        df = self._extract_raw_features(events)

        # Transform numeric features
        numeric_cols = self.config.numeric_features + [
            f"{feat}_oct{i}"
            for feat in self.config.ip_features
            for i in range(4)
        ]
        numeric_arr = self._scaler.transform(df[numeric_cols].values)

        # Transform categorical features
        cat_indices = []
        for feat in self.config.categorical_features:
            le = self._label_encoders[feat]
            values = df[feat].values
            encoded = []
            for val in values:
                if val in le.classes_:
                    encoded.append(le.transform([val])[0])
                else:
                    encoded.append(
                        le.transform([self.config.unknown_category_token])[0]
                    )
            cat_indices.append(encoded)

        cat_arr = np.array(cat_indices, dtype=np.int64).T

        # Combined representation (numeric + categorical as float)
        combined = np.hstack([numeric_arr, cat_arr.astype(np.float32)])

        return {
            "numeric": numeric_arr.astype(np.float32),
            "categorical": cat_arr,
            "combined": combined.astype(np.float32),
        }

    @property
    def feature_dim(self) -> int:
        """Total feature dimension after transformation."""
        return self._feature_dim

    @property
    def num_categories(self) -> dict[str, int]:
        """Number of unique categories per categorical feature."""
        return {
            feat: len(le.classes_)
            for feat, le in self._label_encoders.items()
        }
