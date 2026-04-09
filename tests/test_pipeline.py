"""
Tests for the AI Correlation Pipeline.

Tests all pipeline components using synthetic data without
requiring a running Wazuh instance.
"""

import unittest

import numpy as np
import torch

from ai_correlation.preprocessing.feature_extractor import (
    FeatureExtractor, FeatureExtractorConfig, ip_to_numeric,
)
from ai_correlation.preprocessing.batch_processor import BatchProcessor, TimeWindow
from ai_correlation.models.ft_transformer import FTTransformer
from ai_correlation.models.temporal_transformer import TemporalTransformer
from ai_correlation.models.dynamic_gnn import DynamicGNN, GraphBuilder
from ai_correlation.fusion.decision_engine import FusionNetwork, DecisionEngine
from ai_correlation.pipeline import PipelineConfig, CorrelationPipeline


def _make_synthetic_events(n: int = 20) -> list[dict]:
    """Create synthetic Wazuh events for testing."""
    events = []
    for i in range(n):
        events.append({
            "timestamp": f"2024-01-15T10:{i % 60:02d}:{(i * 3) % 60:02d}.000Z",
            "rule": {
                "id": str(500 + i % 20),
                "level": 3 + i % 12,
                "description": f"Test event {i}",
            },
            "agent": {
                "id": str(i % 3),
                "name": f"agent-{i % 3}",
                "ip": f"192.168.1.{10 + i % 3}",
            },
            "data": {
                "srcip": f"10.0.0.{i % 30}",
                "dstip": f"192.168.1.{i % 10}",
                "srcport": str(1024 + i * 7),
                "dstport": str([80, 443, 22, 3389, 8080][i % 5]),
                "protocol": ["tcp", "udp", "icmp"][i % 3],
                "srcuser": f"user{i % 5}",
                "dstuser": f"admin{i % 2}",
                "win": {"system": {"eventID": str(4624 + i % 5)}},
                "audit": {"command": "cmd", "exe": f"/bin/proc{i % 4}"},
            },
            "decoder": {"name": ["json", "syslog", "windows"][i % 3]},
            "location": f"/var/log/test{i % 3}.log",
        })
    return events


class TestIPConversion(unittest.TestCase):
    def test_valid_ip(self):
        result = ip_to_numeric("192.168.1.10")
        self.assertEqual(len(result), 4)
        self.assertAlmostEqual(result[0], 192 / 255.0, places=4)

    def test_invalid_ip(self):
        result = ip_to_numeric(None)
        self.assertEqual(result, [0.0, 0.0, 0.0, 0.0])

    def test_empty_ip(self):
        result = ip_to_numeric("")
        self.assertEqual(result, [0.0, 0.0, 0.0, 0.0])


class TestFeatureExtractor(unittest.TestCase):
    def setUp(self):
        self.events = _make_synthetic_events(50)
        self.extractor = FeatureExtractor()

    def test_fit_transform(self):
        self.extractor.fit(self.events)
        result = self.extractor.transform(self.events[:10])

        self.assertIn("numeric", result)
        self.assertIn("categorical", result)
        self.assertIn("combined", result)
        self.assertEqual(result["numeric"].shape[0], 10)
        self.assertEqual(result["categorical"].shape[0], 10)

    def test_feature_dim(self):
        self.extractor.fit(self.events)
        self.assertGreater(self.extractor.feature_dim, 0)

    def test_unknown_category(self):
        self.extractor.fit(self.events)
        # Event with unknown values
        unknown_events = [{
            "rule": {"id": "99999", "level": 10},
            "agent": {"name": "unknown_agent", "ip": "10.10.10.10"},
            "data": {"srcip": "1.2.3.4", "dstip": "5.6.7.8",
                     "srcport": "9999", "dstport": "80",
                     "protocol": "unknown_proto",
                     "srcuser": "x", "dstuser": "y",
                     "win": {"system": {"eventID": "99999"}},
                     "audit": {"command": "x", "exe": "x"}},
            "decoder": {"name": "unknown"},
            "location": "/unknown",
        }]
        result = self.extractor.transform(unknown_events)
        self.assertEqual(result["combined"].shape[0], 1)


class TestBatchProcessor(unittest.TestCase):
    def test_window_formation(self):
        processor = BatchProcessor(window_seconds=10)
        events = _make_synthetic_events(20)
        all_windows = processor.add_batch(events)
        self.assertGreater(len(all_windows), 0)

    def test_flush(self):
        processor = BatchProcessor(window_seconds=3600)
        events = _make_synthetic_events(5)
        processor.add_batch(events)
        window = processor.flush()
        self.assertIsNotNone(window)
        self.assertGreater(window.event_count, 0)


class TestFTTransformer(unittest.TestCase):
    def test_forward(self):
        model = FTTransformer(
            n_numeric_features=15,
            category_sizes=[20, 5, 3, 5, 10],
            d_token=32,
            n_blocks=2,
            n_heads=2,
        )
        x_num = torch.randn(8, 15)
        x_cat = torch.randint(0, 3, (8, 5))

        result = model(x_num, x_cat)

        self.assertIn("logits", result)
        self.assertIn("anomaly_score", result)
        self.assertIn("embedding", result)
        self.assertEqual(result["logits"].shape, (8, 2))
        self.assertEqual(result["anomaly_score"].shape, (8,))
        self.assertEqual(result["embedding"].shape, (8, 32))

    def test_anomaly_score_range(self):
        model = FTTransformer(
            n_numeric_features=5,
            category_sizes=[10],
            d_token=16,
            n_blocks=1,
            n_heads=2,
        )
        x_num = torch.randn(4, 5)
        x_cat = torch.randint(0, 5, (4, 1))

        result = model(x_num, x_cat)
        scores = result["anomaly_score"]

        self.assertTrue(torch.all(scores >= 0))
        self.assertTrue(torch.all(scores <= 1))


class TestTemporalTransformer(unittest.TestCase):
    def test_forward(self):
        model = TemporalTransformer(
            input_dim=32,
            d_model=32,
            n_blocks=2,
            n_heads=2,
            use_cross_alignment=False,
        )
        embeddings = torch.randn(2, 10, 32)
        timestamps = torch.arange(10).float().unsqueeze(0).expand(2, -1)

        result = model(embeddings, timestamps)

        self.assertIn("sequence_embedding", result)
        self.assertIn("temporal_features", result)
        self.assertIn("pattern_score", result)
        self.assertEqual(result["sequence_embedding"].shape, (2, 32))
        self.assertEqual(result["temporal_features"].shape, (2, 10, 32))

    def test_cross_alignment(self):
        model = TemporalTransformer(
            input_dim=16,
            d_model=16,
            n_blocks=1,
            n_heads=2,
            use_cross_alignment=True,
        )
        embeddings = torch.randn(1, 8, 16)
        timestamps = torch.arange(8).float().unsqueeze(0)
        source_mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])

        result = model(embeddings, timestamps, source_mask)
        self.assertEqual(result["sequence_embedding"].shape, (1, 16))


class TestDynamicGNN(unittest.TestCase):
    def test_forward(self):
        model = DynamicGNN(
            node_feature_dim=16,
            hidden_dim=32,
            output_dim=32,
            n_conv_layers=2,
            n_snapshots=3,
        )
        n_nodes = 10
        node_types = torch.randint(0, 5, (n_nodes,))
        adj = torch.zeros(n_nodes, n_nodes)
        adj[0, 1] = adj[1, 0] = 1.0
        adj[2, 3] = adj[3, 2] = 1.0
        adj[1, 4] = adj[4, 1] = 1.0

        result = model(
            [node_types] * 3,
            [adj] * 3,
        )

        self.assertIn("graph_embedding", result)
        self.assertIn("structural_anomaly_score", result)
        self.assertEqual(result["graph_embedding"].shape, (32,))

    def test_graph_builder(self):
        builder = GraphBuilder()
        events = _make_synthetic_events(10)
        node_types, adjacency = builder.build_graph(events)

        self.assertGreater(node_types.shape[0], 0)
        self.assertEqual(adjacency.shape[0], adjacency.shape[1])


class TestFusionNetwork(unittest.TestCase):
    def test_forward(self):
        model = FusionNetwork(
            ft_dim=32, temporal_dim=32, gnn_dim=32,
            hidden_dim=64,
        )
        result = model(
            ft_embedding=torch.randn(1, 32),
            ft_anomaly_score=torch.tensor([0.7]),
            temporal_embedding=torch.randn(1, 32),
            temporal_pattern_score=torch.tensor([0.8]),
            gnn_embedding=torch.randn(1, 32),
            gnn_anomaly_score=torch.tensor([0.6]),
        )

        self.assertIn("fusion_score", result)
        self.assertIn("tactic_probs", result)
        self.assertEqual(result["tactic_probs"].shape[1], 14)


class TestDecisionEngine(unittest.TestCase):
    def test_evaluate_generates_incident(self):
        fusion = FusionNetwork(ft_dim=16, temporal_dim=16, gnn_dim=16, hidden_dim=32)
        engine = DecisionEngine(fusion, incident_threshold=0.0)

        incident = engine.evaluate(
            ft_embedding=torch.randn(16),
            ft_anomaly_score=torch.tensor(0.9),
            temporal_embedding=torch.randn(16),
            temporal_pattern_score=torch.tensor(0.8),
            gnn_embedding=torch.randn(16),
            gnn_anomaly_score=torch.tensor(0.7),
            contributing_events=[{"test": True}],
        )
        # With threshold 0.0, should always generate an incident
        self.assertIsNotNone(incident)
        self.assertGreater(incident.confidence, 0)


class TestFullPipeline(unittest.TestCase):
    def test_pipeline_initialization(self):
        config = PipelineConfig(d_token=16, n_ft_blocks=1, n_temporal_blocks=1)
        pipeline = CorrelationPipeline(config=config)
        pipeline.initialize()

        self.assertIsNotNone(pipeline.ft_transformer)
        self.assertIsNotNone(pipeline.temporal_transformer)
        self.assertIsNotNone(pipeline.dynamic_gnn)
        self.assertIsNotNone(pipeline.fusion_network)

    def test_process_window(self):
        config = PipelineConfig(
            d_token=16, n_ft_blocks=1, n_temporal_blocks=1,
            min_events_for_analysis=3,
        )
        pipeline = CorrelationPipeline(config=config)
        pipeline.initialize()

        events = _make_synthetic_events(20)
        # This should not raise
        result = pipeline.process_window(events)
        # Result can be None or CorrelationIncident
        self.assertGreater(pipeline.stats["events_processed"], 0)

    def test_skip_small_window(self):
        config = PipelineConfig(
            d_token=16, n_ft_blocks=1, n_temporal_blocks=1,
            min_events_for_analysis=10,
        )
        pipeline = CorrelationPipeline(config=config)
        pipeline.initialize()

        events = _make_synthetic_events(3)
        result = pipeline.process_window(events)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
