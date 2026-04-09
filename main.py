"""
Entry point for the AI Correlation System.

Usage:
    python main.py                    # Run with default config
    python main.py --config path.yaml # Run with custom config
    python main.py --demo             # Run demo with synthetic data
"""

import argparse
import logging
import sys

import yaml

from ai_correlation.connectors.wazuh_indexer import WazuhIndexerConfig
from ai_correlation.integration.wazuh_api import WazuhAPIConfig
from ai_correlation.pipeline import PipelineConfig, CorrelationPipeline
from ai_correlation.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def run_pipeline(config_dict: dict):
    """Initialize and run the full pipeline."""
    # Setup logging
    log_config = config_dict.get("logging", {})
    setup_logging(
        level=log_config.get("level", "INFO"),
        log_file=log_config.get("file"),
    )

    # Build configs
    indexer_dict = config_dict.get("wazuh_indexer", {})
    indexer_config = WazuhIndexerConfig(**indexer_dict) if indexer_dict else None

    api_dict = config_dict.get("wazuh_api", {})
    api_config = WazuhAPIConfig(**api_dict) if api_dict else None

    pipeline_dict = config_dict.get("pipeline", {})
    pipeline_config = PipelineConfig(**pipeline_dict) if pipeline_dict else PipelineConfig()

    # Initialize pipeline
    pipeline = CorrelationPipeline(
        config=pipeline_config,
        indexer_config=indexer_config,
        wazuh_api_config=api_config,
    )
    pipeline.initialize()

    logger.info("AI Correlation Pipeline starting...")
    pipeline.run()


def run_demo():
    """Run a demo with synthetic data to verify the pipeline works."""
    setup_logging(level="INFO")
    logger.info("Running demo with synthetic data...")

    config = PipelineConfig(device="cpu")
    pipeline = CorrelationPipeline(config=config)
    pipeline.initialize()

    # Generate synthetic events simulating a brute-force scenario
    events = _generate_brute_force_scenario()

    logger.info("Processing %d synthetic events...", len(events))
    incident = pipeline.process_window(events)

    if incident:
        logger.info("=== INCIDENT DETECTED ===")
        logger.info("  Severity: %s", incident.severity)
        logger.info("  Confidence: %.3f", incident.confidence)
        logger.info("  Description: %s", incident.description)
        logger.info("  MITRE Tactics: %s",
                     [t["name"] for t in incident.mitre_tactics])
        logger.info("  FT-Transformer score: %.3f",
                     incident.event_classification_score)
        logger.info("  Temporal score: %.3f",
                     incident.temporal_pattern_score)
        logger.info("  GNN structural score: %.3f",
                     incident.structural_anomaly_score)
        logger.info("  Fusion score: %.3f", incident.fusion_score)
    else:
        logger.info("No incident generated (below threshold)")

    logger.info("Pipeline stats: %s", pipeline.stats)
    logger.info("Demo completed successfully")


def _generate_brute_force_scenario() -> list[dict]:
    """Generate synthetic events simulating a distributed brute-force attack."""
    events = []
    target_user = "admin"
    target_host = "dc01.corp.local"

    for i in range(50):
        events.append({
            "timestamp": f"2024-06-15T14:{i // 2:02d}:{(i % 2) * 30:02d}.000Z",
            "rule": {
                "id": "18106",
                "level": 5 + (i % 3),
                "description": f"Windows logon failure (EventID 4625)",
                "mitre": {
                    "id": ["T1110"],
                    "tactic": ["Credential Access"],
                    "technique": ["Brute Force"],
                },
            },
            "agent": {
                "id": "001",
                "name": target_host,
                "ip": "192.168.1.10",
            },
            "data": {
                "srcip": f"10.0.{i % 10}.{100 + i % 50}",
                "dstip": "192.168.1.10",
                "srcport": str(40000 + i),
                "dstport": "3389",
                "protocol": "tcp",
                "srcuser": f"attacker_{i % 15}" if i % 5 != 0 else target_user,
                "dstuser": target_user,
                "win": {
                    "system": {
                        "eventID": "4625",
                        "providerName": "Microsoft-Windows-Security-Auditing",
                    },
                },
                "audit": {"command": "", "exe": ""},
            },
            "decoder": {"name": "windows"},
            "location": "WinEvtLog",
        })

    return events


def main():
    parser = argparse.ArgumentParser(
        description="AI Security Event Correlation System for Wazuh SIEM",
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run demo with synthetic data",
    )
    args = parser.parse_args()

    if args.demo:
        run_demo()
    else:
        config_dict = load_config(args.config)
        run_pipeline(config_dict)


if __name__ == "__main__":
    main()
