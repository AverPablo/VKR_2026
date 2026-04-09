"""
Integration with Wazuh API for creating alerts and enriching events.

Sends AI-generated incidents back to Wazuh via its RESTful API
so they appear in the Wazuh Dashboard alongside standard alerts.

Architecture reference: Section 3.1, Component 7 (Wazuh API Integration).
"""

import json
import logging
from dataclasses import dataclass
from typing import Optional

import requests
from requests.auth import HTTPBasicAuth

logger = logging.getLogger(__name__)


@dataclass
class WazuhAPIConfig:
    """Configuration for Wazuh Manager API connection."""

    host: str = "localhost"
    port: int = 55000
    username: str = "wazuh-wui"
    password: str = "wazuh-wui"
    use_ssl: bool = True
    verify_certs: bool = False
    api_version: str = "v4"


class WazuhAPIClient:
    """
    Client for Wazuh Manager RESTful API.

    Used to:
    - Create custom alerts from AI-generated incidents
    - Enrich existing events with AI analysis results
    - Retrieve agent information and system state
    """

    def __init__(self, config: WazuhAPIConfig):
        self.config = config
        self.base_url = (
            f"{'https' if config.use_ssl else 'http'}://"
            f"{config.host}:{config.port}"
        )
        self._token: Optional[str] = None

    def authenticate(self) -> str:
        """Authenticate with Wazuh API and obtain JWT token."""
        url = f"{self.base_url}/security/user/authenticate"
        try:
            response = requests.post(
                url,
                auth=HTTPBasicAuth(self.config.username, self.config.password),
                verify=self.config.verify_certs,
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()
            self._token = data["data"]["token"]
            logger.info("Authenticated with Wazuh API at %s", self.base_url)
            return self._token
        except Exception as e:
            logger.error("Wazuh API authentication failed: %s", e)
            raise

    def _get_headers(self) -> dict:
        """Get request headers with authentication token."""
        if not self._token:
            self.authenticate()
        return {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }

    def _request(self, method: str, endpoint: str, **kwargs) -> dict:
        """Make an authenticated API request."""
        url = f"{self.base_url}/{endpoint}"
        headers = self._get_headers()
        try:
            response = requests.request(
                method, url,
                headers=headers,
                verify=self.config.verify_certs,
                timeout=30,
                **kwargs,
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 401:
                logger.warning("Token expired, re-authenticating...")
                self.authenticate()
                headers = self._get_headers()
                response = requests.request(
                    method, url,
                    headers=headers,
                    verify=self.config.verify_certs,
                    timeout=30,
                    **kwargs,
                )
                response.raise_for_status()
                return response.json()
            raise

    def get_agents(self) -> list[dict]:
        """Get list of registered Wazuh agents."""
        result = self._request("GET", "agents")
        return result.get("data", {}).get("affected_items", [])

    def get_agent(self, agent_id: str) -> dict:
        """Get details for a specific agent."""
        result = self._request("GET", f"agents?agents_list={agent_id}")
        items = result.get("data", {}).get("affected_items", [])
        return items[0] if items else {}

    def send_custom_alert(self, incident) -> dict:
        """
        Send an AI-generated incident as a custom event to Wazuh.

        Uses the Wazuh logtest/events API or custom integration
        to inject AI correlation results.

        Args:
            incident: CorrelationIncident object from the fusion module.

        Returns:
            API response dict.
        """
        # Build Wazuh-compatible alert payload
        alert_data = {
            "rule": {
                "level": self._severity_to_level(incident.severity),
                "description": incident.description,
                "id": "100100",  # Custom rule range for AI correlation
                "groups": ["ai_correlation"],
                "mitre": {
                    "id": [t.get("id", "") for t in incident.mitre_tactics],
                    "tactic": [t.get("name", "") for t in incident.mitre_tactics],
                    "technique": [],
                },
            },
            "data": {
                "ai_correlation": {
                    "confidence": round(incident.confidence, 4),
                    "fusion_score": round(incident.fusion_score, 4),
                    "event_classification_score": round(
                        incident.event_classification_score, 4
                    ),
                    "temporal_pattern_score": round(
                        incident.temporal_pattern_score, 4
                    ),
                    "structural_anomaly_score": round(
                        incident.structural_anomaly_score, 4
                    ),
                    "severity": incident.severity,
                    "contributing_events_count": len(incident.contributing_events),
                },
            },
        }

        logger.info(
            "Sending AI correlation alert: severity=%s, confidence=%.3f",
            incident.severity, incident.confidence,
        )

        # Post to Wazuh custom events endpoint
        try:
            result = self._request(
                "POST",
                "events",
                json=alert_data,
            )
            return result
        except Exception as e:
            logger.error("Failed to send alert to Wazuh: %s", e)
            # Fallback: write to local file for Wazuh logcollector pickup
            self._write_local_alert(alert_data)
            return {"status": "fallback_local", "error": str(e)}

    def _write_local_alert(self, alert_data: dict):
        """
        Write alert to local JSON file for Wazuh logcollector pickup.

        Wazuh can be configured to monitor a log file and process
        JSON events from it using custom decoders.
        """
        import os
        alert_file = os.environ.get(
            "AI_CORRELATION_ALERT_FILE",
            "/var/ossec/logs/ai_correlation.json",
        )
        try:
            with open(alert_file, "a") as f:
                f.write(json.dumps(alert_data) + "\n")
            logger.info("Alert written to local file: %s", alert_file)
        except OSError as e:
            logger.error("Failed to write local alert file: %s", e)

    @staticmethod
    def _severity_to_level(severity: str) -> int:
        """Map severity string to Wazuh rule level (0-15)."""
        mapping = {
            "low": 5,
            "medium": 8,
            "high": 12,
            "critical": 15,
        }
        return mapping.get(severity, 5)
