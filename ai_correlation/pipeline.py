"""
Main pipeline orchestrator for the AI correlation system.

Coordinates all components:
1. Wazuh Indexer Connector (data ingestion)
2. Batch Processor (time windowing)
3. Feature Extractor (normalization)
4. FT-Transformer (event classification)
5. Temporal Transformer (sequential analysis)
6. Dynamic GNN (graph analysis)
7. Fusion & Decision (incident generation)
8. Wazuh API (alert creation)

Architecture reference: Section 3.1 (Overall Integration Architecture).
"""

import logging
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
import numpy as np

from ai_correlation.connectors.wazuh_indexer import WazuhIndexerConfig, WazuhIndexerConnector
from ai_correlation.preprocessing.batch_processor import BatchProcessor
from ai_correlation.preprocessing.feature_extractor import FeatureExtractor, FeatureExtractorConfig
from ai_correlation.models.ft_transformer import FTTransformer
from ai_correlation.models.temporal_transformer import TemporalTransformer
from ai_correlation.models.dynamic_gnn import DynamicGNN, GraphBuilder
from ai_correlation.fusion.decision_engine import (
    FusionNetwork, DecisionEngine, CorrelationIncident,
)
from ai_correlation.integration.wazuh_api import WazuhAPIConfig, WazuhAPIClient

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the AI correlation pipeline."""

    # Model dimensions
    d_token: int = 64
    n_ft_blocks: int = 3
    n_temporal_blocks: int = 3
    n_gnn_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.1

    # Pipeline parameters
    window_seconds: float = 60.0
    max_seq_len: int = 256
    min_events_for_analysis: int = 5
    n_graph_snapshots: int = 5
    incident_threshold: float = 0.5

    # Device
    device: str = "cpu"

    # Feature extraction
    feature_config: FeatureExtractorConfig = field(
        default_factory=FeatureExtractorConfig
    )


class CorrelationPipeline:
    """
    Main AI correlation pipeline.

    Orchestrates the full flow from raw Wazuh events to correlated incidents.

    Usage:
        config = PipelineConfig()
        indexer_config = WazuhIndexerConfig(host="wazuh-indexer")

        pipeline = CorrelationPipeline(config, indexer_config)
        pipeline.initialize()
        pipeline.run()  # Continuous processing loop
    """

    def __init__(
        self,
        config: PipelineConfig,
        indexer_config: Optional[WazuhIndexerConfig] = None,
        wazuh_api_config: Optional[WazuhAPIConfig] = None,
    ):
        self.config = config
        self.device = torch.device(config.device)
        self.indexer_config = indexer_config
        self.wazuh_api_config = wazuh_api_config

        # Components (initialized in initialize())
        self.connector: Optional[WazuhIndexerConnector] = None
        self.batch_processor: Optional[BatchProcessor] = None
        self.feature_extractor: Optional[FeatureExtractor] = None
        self.ft_transformer: Optional[FTTransformer] = None
        self.temporal_transformer: Optional[TemporalTransformer] = None
        self.dynamic_gnn: Optional[DynamicGNN] = None
        self.fusion_network: Optional[FusionNetwork] = None
        self.decision_engine: Optional[DecisionEngine] = None
        self.graph_builder: Optional[GraphBuilder] = None
        self.wazuh_client: Optional[WazuhAPIClient] = None

        self._running = False
        self._incidents_generated = 0
        self._events_processed = 0

    def initialize(self, training_events: Optional[list[dict]] = None):
        """
        Initialize all pipeline components.

        Args:
            training_events: Optional list of events to fit the feature extractor.
                If not provided, uses synthetic defaults.
        """
        logger.info("Initializing AI Correlation Pipeline...")

        # 1. Connector
        if self.indexer_config:
            self.connector = WazuhIndexerConnector(self.indexer_config)

        # 2. Batch processor
        self.batch_processor = BatchProcessor(
            window_seconds=self.config.window_seconds,
        )

        # 3. Feature extractor
        self.feature_extractor = FeatureExtractor(self.config.feature_config)
        if training_events:
            self.feature_extractor.fit(training_events)
        else:
            self.feature_extractor.fit(self._get_synthetic_events())

        # 4. FT-Transformer
        n_numeric = len(self.config.feature_config.numeric_features) + len(
            self.config.feature_config.ip_features
        ) * 4
        category_sizes = list(self.feature_extractor.num_categories.values())

        self.ft_transformer = FTTransformer(
            n_numeric_features=n_numeric,
            category_sizes=category_sizes,
            d_token=self.config.d_token,
            n_blocks=self.config.n_ft_blocks,
            n_heads=self.config.n_heads,
            dropout=self.config.dropout,
        ).to(self.device)

        # 5. Temporal Transformer
        self.temporal_transformer = TemporalTransformer(
            input_dim=self.config.d_token,
            d_model=self.config.d_token,
            n_blocks=self.config.n_temporal_blocks,
            n_heads=self.config.n_heads,
            dropout=self.config.dropout,
            max_seq_len=self.config.max_seq_len,
        ).to(self.device)

        # 6. Dynamic GNN
        self.dynamic_gnn = DynamicGNN(
            node_feature_dim=32,
            hidden_dim=self.config.d_token,
            output_dim=self.config.d_token,
            n_conv_layers=self.config.n_gnn_layers,
            n_snapshots=self.config.n_graph_snapshots,
            dropout=self.config.dropout,
        ).to(self.device)
        self.graph_builder = GraphBuilder()

        # 7. Fusion & Decision
        self.fusion_network = FusionNetwork(
            ft_dim=self.config.d_token,
            temporal_dim=self.config.d_token,
            gnn_dim=self.config.d_token,
            dropout=self.config.dropout,
        ).to(self.device)

        self.decision_engine = DecisionEngine(
            fusion_network=self.fusion_network,
            incident_threshold=self.config.incident_threshold,
        )

        # 8. Wazuh API client
        if self.wazuh_api_config:
            self.wazuh_client = WazuhAPIClient(self.wazuh_api_config)

        logger.info("Pipeline initialized successfully")

    def process_window(self, events: list[dict]) -> Optional[CorrelationIncident]:
        """
        Process a single time window of events through the full pipeline.

        Args:
            events: List of Wazuh events in a time window.

        Returns:
            CorrelationIncident if anomaly detected, None otherwise.
        """
        if len(events) < self.config.min_events_for_analysis:
            logger.debug(
                "Skipping window with %d events (min=%d)",
                len(events), self.config.min_events_for_analysis,
            )
            return None

        self._events_processed += len(events)

        # === Level 2: Event Classification (FT-Transformer) ===
        features = self.feature_extractor.transform(events)
        x_numeric = torch.tensor(features["numeric"], device=self.device)
        x_categorical = torch.tensor(features["categorical"], device=self.device)

        with torch.no_grad():
            ft_result = self.ft_transformer(x_numeric, x_categorical)
            ft_embeddings = ft_result["embedding"]
            ft_anomaly_scores = ft_result["anomaly_score"]

        # Average event-level anomaly score
        ft_mean_anomaly = ft_anomaly_scores.mean()

        # === Level 3: Sequential Analysis (Temporal Transformer) ===
        # Prepare sequence: batch of embeddings with timestamps
        seq_embeddings = ft_embeddings.unsqueeze(0)  # (1, n_events, d_token)

        # Extract timestamps as float seconds
        timestamps = []
        for event in events:
            ts = event.get("timestamp", "")
            try:
                from datetime import datetime
                if isinstance(ts, str) and ts:
                    if ts.endswith("Z"):
                        ts = ts[:-1] + "+00:00"
                    dt = datetime.fromisoformat(ts)
                    timestamps.append(dt.timestamp())
                else:
                    timestamps.append(0.0)
            except (ValueError, TypeError):
                timestamps.append(0.0)

        timestamps_tensor = torch.tensor(
            [timestamps], dtype=torch.float32, device=self.device,
        )

        with torch.no_grad():
            temporal_result = self.temporal_transformer(
                seq_embeddings, timestamps_tensor,
            )
            temporal_embedding = temporal_result["sequence_embedding"]
            temporal_score = temporal_result["pattern_score"]

        # === Level 4: Graph Analysis (Dynamic GNN) ===
        node_types, adjacency = self.graph_builder.build_graph(events)
        node_types = node_types.to(self.device)
        adjacency = adjacency.to(self.device)

        # For single window, use same graph as all snapshots
        # (in production, this would use a sliding window of snapshots)
        snapshot_features = [node_types] * self.config.n_graph_snapshots
        snapshot_adjacencies = [adjacency] * self.config.n_graph_snapshots

        with torch.no_grad():
            gnn_result = self.dynamic_gnn(snapshot_features, snapshot_adjacencies)
            gnn_embedding = gnn_result["graph_embedding"]
            gnn_anomaly = gnn_result["structural_anomaly_score"]

        # === Level 5: Fusion & Decision ===
        incident = self.decision_engine.evaluate(
            ft_embedding=ft_embeddings.mean(dim=0),
            ft_anomaly_score=ft_mean_anomaly,
            temporal_embedding=temporal_embedding.squeeze(0),
            temporal_pattern_score=temporal_score,
            gnn_embedding=gnn_embedding,
            gnn_anomaly_score=gnn_anomaly,
            contributing_events=events,
        )

        if incident:
            self._incidents_generated += 1
            if self.wazuh_client:
                try:
                    self.wazuh_client.send_custom_alert(incident)
                except Exception as e:
                    logger.error("Failed to send alert: %s", e)

        return incident

    def run(self):
        """
        Run the continuous processing loop.

        Streams events from Wazuh Indexer, processes them through
        the AI pipeline, and generates incidents.
        """
        if not self.connector:
            raise RuntimeError("No Wazuh Indexer connector configured")

        self._running = True

        def signal_handler(sig, frame):
            logger.info("Shutdown signal received, stopping...")
            self._running = False

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        logger.info("Starting continuous processing loop...")

        try:
            for batch in self.connector.stream_events():
                if not self._running:
                    break

                # Form time windows
                windows = self.batch_processor.add_batch(batch)

                for window in windows:
                    incident = self.process_window(window.events)
                    if incident:
                        logger.info(
                            "INCIDENT: %s (confidence=%.3f)",
                            incident.description, incident.confidence,
                        )

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            # Flush remaining events
            final_window = self.batch_processor.flush()
            if final_window:
                self.process_window(final_window.events)

            if self.connector:
                self.connector.close()

            logger.info(
                "Pipeline stopped. Events processed: %d, Incidents: %d",
                self._events_processed, self._incidents_generated,
            )

    @staticmethod
    def _get_synthetic_events() -> list[dict]:
        """Generate synthetic events for initial feature extractor fitting."""
        events = []
        for i in range(100):
            events.append({
                "timestamp": f"2024-01-01T00:{i % 60:02d}:00.000Z",
                "rule": {
                    "id": str(500 + i % 50),
                    "level": i % 15,
                    "description": f"Test event {i}",
                    "mitre": {"id": [], "tactic": [], "technique": []},
                },
                "agent": {
                    "id": str(i % 5),
                    "name": f"agent-{i % 5}",
                    "ip": f"192.168.1.{10 + i % 5}",
                },
                "data": {
                    "srcip": f"10.0.0.{i % 50}",
                    "dstip": f"192.168.1.{i % 20}",
                    "srcport": str(1024 + i),
                    "dstport": str(80 + (i % 5) * 100),
                    "protocol": ["tcp", "udp", "icmp"][i % 3],
                    "srcuser": f"user{i % 10}",
                    "dstuser": f"admin{i % 3}",
                    "win": {"system": {"eventID": str(4624 + i % 10)}},
                    "audit": {"command": "test", "exe": f"/usr/bin/prog{i % 8}"},
                },
                "decoder": {"name": ["json", "syslog", "windows"][i % 3]},
                "location": f"/var/log/test{i % 5}.log",
            })
        return events

    @property
    def stats(self) -> dict:
        """Return pipeline statistics."""
        return {
            "events_processed": self._events_processed,
            "incidents_generated": self._incidents_generated,
            "windows_produced": (
                self.batch_processor.total_windows_produced
                if self.batch_processor else 0
            ),
            "pending_events": (
                self.batch_processor.pending_events
                if self.batch_processor else 0
            ),
        }
