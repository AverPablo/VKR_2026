"""
Demo: Three attack scenarios from the thesis (Chapter 2.3).

Demonstrates how the hybrid AI correlation architecture processes:
1. Spear-Phishing attack (targeted phishing)
2. Distributed Brute-Force attack
3. Man-in-the-Middle (MITM) attack

Each scenario generates synthetic Wazuh events and runs them
through the full pipeline to show incident detection.
"""

import logging
import sys

sys.path.insert(0, ".")

from ai_correlation.pipeline import PipelineConfig, CorrelationPipeline
from ai_correlation.utils.logging_config import setup_logging


def scenario_spear_phishing() -> list[dict]:
    """
    Scenario 1: Targeted Spear-Phishing Attack.

    Kill chain:
    1. Phishing email received
    2. User clicks malicious link
    3. PowerShell execution with suspicious parameters
    4. DNS queries to rare external domain (C2)
    """
    events = []
    base_time = "2024-06-15T09"
    target_host = "ws-finance-01"
    target_user = "j.smith"
    target_ip = "192.168.10.45"
    c2_ip = "185.220.101.42"

    # Email gateway event
    events.append({
        "timestamp": f"{base_time}:15:30.000Z",
        "rule": {"id": "3601", "level": 3, "description": "Email received from external domain"},
        "agent": {"id": "010", "name": "mail-gw-01", "ip": "192.168.1.5"},
        "data": {
            "srcip": "93.184.216.34", "dstip": target_ip,
            "srcport": "25", "dstport": "25", "protocol": "tcp",
            "srcuser": "hr-update@legit-looking-domain.com",
            "dstuser": target_user,
            "win": {"system": {"eventID": ""}},
            "audit": {"command": "", "exe": ""},
        },
        "decoder": {"name": "json"}, "location": "mail-gateway",
    })

    # Web request to malicious URL
    events.append({
        "timestamp": f"{base_time}:16:05.000Z",
        "rule": {"id": "31100", "level": 5, "description": "Web request to uncategorized URL"},
        "agent": {"id": "003", "name": target_host, "ip": target_ip},
        "data": {
            "srcip": target_ip, "dstip": "93.184.216.34",
            "srcport": "49152", "dstport": "443", "protocol": "tcp",
            "srcuser": target_user, "dstuser": "",
            "win": {"system": {"eventID": ""}},
            "audit": {"command": "", "exe": "chrome.exe"},
        },
        "decoder": {"name": "windows"}, "location": "WinEvtLog",
    })

    # PowerShell execution
    for i in range(5):
        events.append({
            "timestamp": f"{base_time}:16:{10 + i * 2:02d}.000Z",
            "rule": {
                "id": "91050", "level": 10,
                "description": "PowerShell suspicious command execution",
            },
            "agent": {"id": "003", "name": target_host, "ip": target_ip},
            "data": {
                "srcip": target_ip, "dstip": "",
                "srcport": "", "dstport": "", "protocol": "",
                "srcuser": target_user, "dstuser": "",
                "win": {"system": {
                    "eventID": "4688",
                    "providerName": "Microsoft-Windows-Security-Auditing",
                }},
                "audit": {
                    "command": f"-EncodedCommand {chr(65 + i) * 20}",
                    "exe": "powershell.exe",
                },
            },
            "decoder": {"name": "windows"}, "location": "WinEvtLog",
        })

    # DNS queries to rare domain (C2 beaconing)
    for i in range(8):
        events.append({
            "timestamp": f"{base_time}:16:{20 + i * 5:02d}.000Z",
            "rule": {"id": "87700", "level": 6, "description": "DNS query to rare domain"},
            "agent": {"id": "003", "name": target_host, "ip": target_ip},
            "data": {
                "srcip": target_ip, "dstip": c2_ip,
                "srcport": str(50000 + i), "dstport": "53", "protocol": "udp",
                "srcuser": target_user, "dstuser": "",
                "win": {"system": {"eventID": ""}},
                "audit": {"command": "", "exe": ""},
            },
            "decoder": {"name": "syslog"}, "location": "dns-proxy",
        })

    return events


def scenario_distributed_brute_force() -> list[dict]:
    """
    Scenario 2: Distributed Brute-Force Attack.

    Multiple source IPs targeting a single account.
    """
    events = []
    target_user = "admin"
    target_host = "dc01.corp.local"
    target_ip = "192.168.1.10"

    for i in range(50):
        events.append({
            "timestamp": f"2024-06-15T14:{i // 2:02d}:{(i % 2) * 30:02d}.000Z",
            "rule": {
                "id": "18106", "level": 5 + (i % 3),
                "description": "Windows logon failure (EventID 4625)",
            },
            "agent": {"id": "001", "name": target_host, "ip": target_ip},
            "data": {
                "srcip": f"10.0.{i % 10}.{100 + i % 50}",
                "dstip": target_ip,
                "srcport": str(40000 + i), "dstport": "3389", "protocol": "tcp",
                "srcuser": f"attacker_{i % 15}" if i % 5 != 0 else target_user,
                "dstuser": target_user,
                "win": {"system": {
                    "eventID": "4625",
                    "providerName": "Microsoft-Windows-Security-Auditing",
                }},
                "audit": {"command": "", "exe": ""},
            },
            "decoder": {"name": "windows"}, "location": "WinEvtLog",
        })

    return events


def scenario_mitm_attack() -> list[dict]:
    """
    Scenario 3: Man-in-the-Middle (MITM) Attack via ARP Spoofing.

    Attacker performs ARP spoofing to intercept traffic.
    """
    events = []
    attacker_ip = "192.168.1.100"
    victim_a_ip = "192.168.1.20"
    victim_b_ip = "192.168.1.30"
    attacker_mac = "aa:bb:cc:dd:ee:ff"

    # Normal ARP traffic
    for i in range(5):
        events.append({
            "timestamp": f"2024-06-15T11:{i:02d}:00.000Z",
            "rule": {"id": "5500", "level": 2, "description": "ARP response detected"},
            "agent": {"id": "005", "name": "switch-core-01", "ip": "192.168.1.1"},
            "data": {
                "srcip": victim_a_ip, "dstip": victim_b_ip,
                "srcport": "", "dstport": "", "protocol": "arp",
                "srcuser": "", "dstuser": "",
                "win": {"system": {"eventID": ""}},
                "audit": {"command": "", "exe": ""},
            },
            "decoder": {"name": "json"}, "location": "network-monitor",
        })

    # ARP spoofing begins
    for i in range(15):
        events.append({
            "timestamp": f"2024-06-15T11:05:{i * 4:02d}.000Z",
            "rule": {
                "id": "5501", "level": 8,
                "description": "Duplicate IP detected - possible ARP spoofing",
            },
            "agent": {"id": "005", "name": "switch-core-01", "ip": "192.168.1.1"},
            "data": {
                "srcip": attacker_ip, "dstip": victim_a_ip,
                "srcport": "", "dstport": "", "protocol": "arp",
                "srcuser": "", "dstuser": "",
                "win": {"system": {"eventID": ""}},
                "audit": {"command": "", "exe": ""},
            },
            "decoder": {"name": "json"}, "location": "network-monitor",
        })

    # Traffic rerouting through attacker
    for i in range(10):
        events.append({
            "timestamp": f"2024-06-15T11:06:{i * 3:02d}.000Z",
            "rule": {"id": "5710", "level": 7, "description": "Unexpected network path change"},
            "agent": {"id": "005", "name": "switch-core-01", "ip": "192.168.1.1"},
            "data": {
                "srcip": victim_a_ip, "dstip": attacker_ip,
                "srcport": str(1024 + i), "dstport": "80", "protocol": "tcp",
                "srcuser": "", "dstuser": "",
                "win": {"system": {"eventID": ""}},
                "audit": {"command": "", "exe": ""},
            },
            "decoder": {"name": "json"}, "location": "netflow-collector",
        })

    return events


def run_scenario(name: str, events: list[dict], pipeline: CorrelationPipeline):
    """Run a single scenario and print results."""
    print(f"\n{'='*60}")
    print(f"  SCENARIO: {name}")
    print(f"  Events: {len(events)}")
    print(f"{'='*60}")

    incident = pipeline.process_window(events)

    if incident:
        print(f"\n  [INCIDENT DETECTED]")
        print(f"  Severity:       {incident.severity}")
        print(f"  Confidence:     {incident.confidence:.3f}")
        print(f"  MITRE Tactics:  {[t['name'] for t in incident.mitre_tactics]}")
        print(f"  Description:    {incident.description}")
        print(f"  ---")
        print(f"  FT-Transformer score:     {incident.event_classification_score:.3f}")
        print(f"  Temporal pattern score:    {incident.temporal_pattern_score:.3f}")
        print(f"  GNN structural score:      {incident.structural_anomaly_score:.3f}")
        print(f"  Fusion score:              {incident.fusion_score:.3f}")
    else:
        print(f"\n  [No incident generated - below threshold]")

    print()


def main():
    setup_logging(level="WARNING")

    print("AI Security Event Correlation System - Attack Scenario Demo")
    print("Based on Chapter 2.3 of the thesis")
    print("=" * 60)

    # Initialize pipeline with small model for demo
    config = PipelineConfig(
        d_token=32,
        n_ft_blocks=2,
        n_temporal_blocks=2,
        n_gnn_layers=2,
        min_events_for_analysis=3,
        incident_threshold=0.0,  # Low threshold to show results
    )
    pipeline = CorrelationPipeline(config=config)
    pipeline.initialize()

    # Run all three scenarios
    run_scenario(
        "Targeted Spear-Phishing Attack (T1566, T1059)",
        scenario_spear_phishing(),
        pipeline,
    )

    run_scenario(
        "Distributed Brute-Force (T1110)",
        scenario_distributed_brute_force(),
        pipeline,
    )

    run_scenario(
        "Man-in-the-Middle / ARP Spoofing",
        scenario_mitm_attack(),
        pipeline,
    )

    print(f"\nPipeline statistics: {pipeline.stats}")


if __name__ == "__main__":
    main()
