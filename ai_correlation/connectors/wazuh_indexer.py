"""
Connector to Wazuh Indexer (OpenSearch) for real-time event ingestion.

This module implements Step 1 of the behavioral correlation pipeline:
reading normalized security events from Wazuh Indexer in real-time
using the OpenSearch scroll API and optional OpenSearch Dashboards
streaming capabilities.

Architecture reference: Section 3.1, Component 1 (Connector to Wazuh Indexer).
"""

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Generator, Optional

from opensearchpy import OpenSearch, helpers

logger = logging.getLogger(__name__)


@dataclass
class WazuhIndexerConfig:
    """Configuration for connecting to Wazuh Indexer (OpenSearch)."""

    host: str = "localhost"
    port: int = 9200
    username: str = "admin"
    password: str = "admin"
    use_ssl: bool = True
    verify_certs: bool = False
    ca_certs: Optional[str] = None
    index_pattern: str = "wazuh-alerts-*"
    scroll_size: int = 1000
    scroll_timeout: str = "5m"
    poll_interval_seconds: float = 5.0
    fields: list = field(default_factory=lambda: [
        "timestamp", "rule.id", "rule.level", "rule.description",
        "rule.mitre.id", "rule.mitre.tactic", "rule.mitre.technique",
        "agent.id", "agent.name", "agent.ip",
        "data.srcip", "data.dstip", "data.srcport", "data.dstport",
        "data.protocol", "data.srcuser", "data.dstuser",
        "data.win.system.eventID", "data.win.system.providerName",
        "data.audit.command", "data.audit.exe",
        "decoder.name", "location", "full_log",
    ])


class WazuhIndexerConnector:
    """
    Connects to Wazuh Indexer (OpenSearch) and streams normalized events.

    Supports two modes:
    1. Polling mode: periodically queries for new events using timestamp-based cursor
    2. Batch mode: retrieves events for a specific time range

    Usage:
        config = WazuhIndexerConfig(host="wazuh-indexer", port=9200)
        connector = WazuhIndexerConnector(config)

        # Stream events in real-time
        for batch in connector.stream_events():
            process_batch(batch)

        # Or fetch a specific time range
        events = connector.fetch_time_range(start, end)
    """

    def __init__(self, config: WazuhIndexerConfig):
        self.config = config
        self.client = self._create_client()
        self._last_timestamp: Optional[str] = None

    def _create_client(self) -> OpenSearch:
        """Create OpenSearch client with Wazuh Indexer connection parameters."""
        client_kwargs = {
            "hosts": [{"host": self.config.host, "port": self.config.port}],
            "http_auth": (self.config.username, self.config.password),
            "use_ssl": self.config.use_ssl,
            "verify_certs": self.config.verify_certs,
            "ssl_show_warn": False,
        }
        if self.config.ca_certs:
            client_kwargs["ca_certs"] = self.config.ca_certs

        client = OpenSearch(**client_kwargs)
        logger.info(
            "Connected to Wazuh Indexer at %s:%d",
            self.config.host, self.config.port,
        )
        return client

    def health_check(self) -> dict:
        """Check connection health and return cluster info."""
        try:
            info = self.client.cluster.health()
            logger.info("Cluster health: %s", info.get("status", "unknown"))
            return info
        except Exception as e:
            logger.error("Health check failed: %s", e)
            raise

    def _build_query(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        min_rule_level: int = 0,
        extra_filters: Optional[list] = None,
    ) -> dict:
        """
        Build OpenSearch query for fetching Wazuh alerts.

        Args:
            start_time: ISO timestamp for range start (inclusive).
            end_time: ISO timestamp for range end (exclusive).
            min_rule_level: Minimum Wazuh rule level to include (0-15).
            extra_filters: Additional OpenSearch filter clauses.

        Returns:
            OpenSearch query body dict.
        """
        must_clauses = []

        if start_time or end_time:
            range_clause = {"range": {"timestamp": {}}}
            if start_time:
                range_clause["range"]["timestamp"]["gte"] = start_time
            if end_time:
                range_clause["range"]["timestamp"]["lt"] = end_time
            must_clauses.append(range_clause)

        if min_rule_level > 0:
            must_clauses.append(
                {"range": {"rule.level": {"gte": min_rule_level}}}
            )

        if extra_filters:
            must_clauses.extend(extra_filters)

        query = {
            "query": {
                "bool": {
                    "must": must_clauses if must_clauses else [{"match_all": {}}]
                }
            },
            "sort": [{"timestamp": {"order": "asc"}}],
            "_source": self.config.fields,
        }
        return query

    def fetch_time_range(
        self,
        start_time: str,
        end_time: str,
        min_rule_level: int = 0,
    ) -> list[dict]:
        """
        Fetch all events within a specific time range.

        Args:
            start_time: ISO format start timestamp.
            end_time: ISO format end timestamp.
            min_rule_level: Minimum rule level filter.

        Returns:
            List of event dicts from Wazuh Indexer.
        """
        query = self._build_query(start_time, end_time, min_rule_level)
        events = []

        try:
            response = helpers.scan(
                self.client,
                query=query,
                index=self.config.index_pattern,
                scroll=self.config.scroll_timeout,
                size=self.config.scroll_size,
                preserve_order=True,
            )
            for hit in response:
                event = hit["_source"]
                event["_id"] = hit["_id"]
                event["_index"] = hit["_index"]
                events.append(event)

            logger.info(
                "Fetched %d events from %s to %s",
                len(events), start_time, end_time,
            )
        except Exception as e:
            logger.error("Error fetching events: %s", e)
            raise

        return events

    def stream_events(
        self,
        min_rule_level: int = 0,
        lookback_seconds: int = 60,
    ) -> Generator[list[dict], None, None]:
        """
        Continuously stream new events from Wazuh Indexer.

        Uses a polling approach with timestamp-based cursor to avoid
        duplicate processing. Yields batches of events.

        Args:
            min_rule_level: Minimum rule level to include.
            lookback_seconds: How far back to look on first poll.

        Yields:
            List of new event dicts per polling cycle.
        """
        if not self._last_timestamp:
            start = datetime.now(timezone.utc) - timedelta(seconds=lookback_seconds)
            self._last_timestamp = start.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        logger.info(
            "Starting event stream from %s (polling every %.1fs)",
            self._last_timestamp, self.config.poll_interval_seconds,
        )

        while True:
            try:
                now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                events = self.fetch_time_range(
                    start_time=self._last_timestamp,
                    end_time=now,
                    min_rule_level=min_rule_level,
                )

                if events:
                    self._last_timestamp = events[-1].get("timestamp", now)
                    logger.debug("Yielding batch of %d events", len(events))
                    yield events
                else:
                    logger.debug("No new events, waiting...")

            except Exception as e:
                logger.error("Stream error (will retry): %s", e)

            time.sleep(self.config.poll_interval_seconds)

    def get_index_stats(self) -> dict:
        """Get statistics about Wazuh alert indices."""
        try:
            stats = self.client.indices.stats(index=self.config.index_pattern)
            total_docs = stats["_all"]["primaries"]["docs"]["count"]
            total_size = stats["_all"]["primaries"]["store"]["size_in_bytes"]
            result = {
                "total_documents": total_docs,
                "total_size_bytes": total_size,
                "total_size_mb": round(total_size / (1024 * 1024), 2),
            }
            logger.info("Index stats: %s", json.dumps(result))
            return result
        except Exception as e:
            logger.error("Failed to get index stats: %s", e)
            raise

    def close(self):
        """Close the OpenSearch connection."""
        if self.client:
            self.client.close()
            logger.info("Connection closed")
