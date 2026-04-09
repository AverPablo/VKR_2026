"""
Fusion & Decision module for combining outputs from all AI models.

Combines anomaly scores and embeddings from FT-Transformer,
Temporal Transformer, and Dynamic GNN to make final incident decisions.

Architecture reference: Section 2.2 Level 5 (Fusion & Decision Layer).

The fusion approach generates incidents only when anomaly indicators
from multiple levels converge, significantly reducing false positives.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# MITRE ATT&CK tactic mapping (subset relevant to the thesis scenarios)
MITRE_TACTICS = {
    0: {"id": "TA0001", "name": "Initial Access", "technique_examples": ["T1566 Phishing"]},
    1: {"id": "TA0002", "name": "Execution", "technique_examples": ["T1059 Command and Scripting"]},
    2: {"id": "TA0003", "name": "Persistence", "technique_examples": ["T1053 Scheduled Task"]},
    3: {"id": "TA0004", "name": "Privilege Escalation", "technique_examples": ["T1068 Exploitation"]},
    4: {"id": "TA0005", "name": "Defense Evasion", "technique_examples": ["T1070 Indicator Removal"]},
    5: {"id": "TA0006", "name": "Credential Access", "technique_examples": ["T1110 Brute Force"]},
    6: {"id": "TA0007", "name": "Discovery", "technique_examples": ["T1046 Network Service Scan"]},
    7: {"id": "TA0008", "name": "Lateral Movement", "technique_examples": ["T1021 Remote Services"]},
    8: {"id": "TA0009", "name": "Collection", "technique_examples": ["T1005 Data from Local System"]},
    9: {"id": "TA0010", "name": "Exfiltration", "technique_examples": ["T1041 Exfiltration Over C2"]},
    10: {"id": "TA0011", "name": "Command and Control", "technique_examples": ["T1071 Application Layer"]},
    11: {"id": "TA0040", "name": "Impact", "technique_examples": ["T1486 Data Encrypted for Impact"]},
    12: {"id": "TA0043", "name": "Reconnaissance", "technique_examples": ["T1595 Active Scanning"]},
    13: {"id": "TA0042", "name": "Resource Development", "technique_examples": ["T1583 Acquire Infrastructure"]},
}


@dataclass
class CorrelationIncident:
    """Represents a correlated security incident."""

    severity: str  # "low", "medium", "high", "critical"
    confidence: float  # 0.0 - 1.0
    mitre_tactics: list[dict]
    description: str
    event_classification_score: float
    temporal_pattern_score: float
    structural_anomaly_score: float
    fusion_score: float
    contributing_events: list[dict]
    kill_chain_phase: Optional[str] = None


class FusionNetwork(nn.Module):
    """
    Neural network for fusing multi-model outputs into incident decisions.

    Combines:
    - FT-Transformer embedding + anomaly score (event classification)
    - Temporal Transformer embedding + pattern score (sequential analysis)
    - Dynamic GNN embedding + structural anomaly score (graph analysis)

    Uses a lightweight MLP classifier to produce:
    - Final anomaly score (incident vs. benign)
    - MITRE ATT&CK tactic probabilities
    - Severity estimation
    """

    def __init__(
        self,
        ft_dim: int = 64,
        temporal_dim: int = 64,
        gnn_dim: int = 64,
        hidden_dim: int = 128,
        n_tactics: int = 14,
        n_severity_levels: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        # Total input: embeddings + scalar scores
        total_input_dim = ft_dim + temporal_dim + gnn_dim + 3  # +3 for scalar scores

        self.fusion_net = nn.Sequential(
            nn.Linear(total_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Output heads
        self.incident_head = nn.Linear(hidden_dim // 2, 1)
        self.tactic_head = nn.Linear(hidden_dim // 2, n_tactics)
        self.severity_head = nn.Linear(hidden_dim // 2, n_severity_levels)

        logger.info(
            "FusionNetwork initialized: input_dim=%d, hidden=%d",
            total_input_dim, hidden_dim,
        )

    def forward(
        self,
        ft_embedding: torch.Tensor,
        ft_anomaly_score: torch.Tensor,
        temporal_embedding: torch.Tensor,
        temporal_pattern_score: torch.Tensor,
        gnn_embedding: torch.Tensor,
        gnn_anomaly_score: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Fuse all model outputs.

        All inputs can be batched (batch_size, dim) or single (dim,).

        Returns:
            Dict with:
            - 'fusion_score': probability of real incident
            - 'tactic_probs': MITRE tactic probabilities
            - 'severity_logits': severity level logits
        """
        # Ensure scores are properly shaped
        if ft_anomaly_score.dim() == 0:
            ft_anomaly_score = ft_anomaly_score.unsqueeze(0)
        if temporal_pattern_score.dim() == 0:
            temporal_pattern_score = temporal_pattern_score.unsqueeze(0)
        if gnn_anomaly_score.dim() == 0:
            gnn_anomaly_score = gnn_anomaly_score.unsqueeze(0)

        # Ensure embeddings have batch dimension
        if ft_embedding.dim() == 1:
            ft_embedding = ft_embedding.unsqueeze(0)
        if temporal_embedding.dim() == 1:
            temporal_embedding = temporal_embedding.unsqueeze(0)
        if gnn_embedding.dim() == 1:
            gnn_embedding = gnn_embedding.unsqueeze(0)

        # Concatenate all features
        combined = torch.cat([
            ft_embedding,
            ft_anomaly_score.unsqueeze(-1),
            temporal_embedding,
            temporal_pattern_score.unsqueeze(-1),
            gnn_embedding,
            gnn_anomaly_score.unsqueeze(-1),
        ], dim=-1)

        # Fusion
        fused = self.fusion_net(combined)

        # Outputs
        fusion_score = torch.sigmoid(self.incident_head(fused)).squeeze(-1)
        tactic_probs = torch.sigmoid(self.tactic_head(fused))
        severity_logits = self.severity_head(fused)

        return {
            "fusion_score": fusion_score,
            "tactic_probs": tactic_probs,
            "severity_logits": severity_logits,
        }


class DecisionEngine:
    """
    High-level decision engine that interprets fusion outputs
    and generates structured CorrelationIncident objects.
    """

    SEVERITY_LEVELS = ["low", "medium", "high", "critical"]
    INCIDENT_THRESHOLD = 0.5

    def __init__(
        self,
        fusion_network: FusionNetwork,
        incident_threshold: float = 0.5,
        tactic_threshold: float = 0.3,
    ):
        self.fusion_network = fusion_network
        self.incident_threshold = incident_threshold
        self.tactic_threshold = tactic_threshold

    @torch.no_grad()
    def evaluate(
        self,
        ft_embedding: torch.Tensor,
        ft_anomaly_score: torch.Tensor,
        temporal_embedding: torch.Tensor,
        temporal_pattern_score: torch.Tensor,
        gnn_embedding: torch.Tensor,
        gnn_anomaly_score: torch.Tensor,
        contributing_events: Optional[list[dict]] = None,
    ) -> Optional[CorrelationIncident]:
        """
        Evaluate model outputs and decide whether to generate an incident.

        Returns:
            CorrelationIncident if anomaly detected, None otherwise.
        """
        self.fusion_network.eval()

        result = self.fusion_network(
            ft_embedding, ft_anomaly_score,
            temporal_embedding, temporal_pattern_score,
            gnn_embedding, gnn_anomaly_score,
        )

        fusion_score = result["fusion_score"].item()

        if fusion_score < self.incident_threshold:
            logger.debug(
                "No incident (fusion_score=%.3f < threshold=%.3f)",
                fusion_score, self.incident_threshold,
            )
            return None

        # Determine tactics
        tactic_probs = result["tactic_probs"].squeeze(0)
        detected_tactics = []
        for idx, prob in enumerate(tactic_probs):
            if prob.item() >= self.tactic_threshold and idx in MITRE_TACTICS:
                tactic = MITRE_TACTICS[idx].copy()
                tactic["confidence"] = round(prob.item(), 3)
                detected_tactics.append(tactic)

        # Determine severity
        severity_idx = result["severity_logits"].argmax(dim=-1).item()
        severity = self.SEVERITY_LEVELS[min(severity_idx, len(self.SEVERITY_LEVELS) - 1)]

        # Build description
        tactic_names = [t["name"] for t in detected_tactics]
        description = (
            f"AI Correlation: detected anomalous activity pattern "
            f"(confidence: {fusion_score:.1%}). "
            f"Suspected tactics: {', '.join(tactic_names) or 'Unknown'}."
        )

        incident = CorrelationIncident(
            severity=severity,
            confidence=fusion_score,
            mitre_tactics=detected_tactics,
            description=description,
            event_classification_score=ft_anomaly_score.mean().item(),
            temporal_pattern_score=temporal_pattern_score.item(),
            structural_anomaly_score=gnn_anomaly_score.item(),
            fusion_score=fusion_score,
            contributing_events=contributing_events or [],
        )

        logger.info(
            "Incident generated: severity=%s, confidence=%.3f, tactics=%s",
            severity, fusion_score, tactic_names,
        )

        return incident
