"""
Dynamic Graph Neural Network for entity relationship analysis.

Builds and analyzes entity interaction graphs (users, hosts, IPs, processes)
to detect structural anomalies indicative of coordinated attacks,
lateral movement, and botnet activity.

Architecture reference: Section 2.1.3, Section 2.2 Level 4 (Graph Analysis Layer).

Key concepts:
- Graph snapshots: sequences of interaction graphs over time windows
- GraphSAGE-style aggregation for learning node representations
- Anomaly detection through structural change analysis
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class GraphSAGEConv(nn.Module):
    """
    GraphSAGE convolution layer.

    Aggregates neighbor features and combines with self-features
    to produce updated node representations.
    """

    def __init__(self, in_dim: int, out_dim: int, aggregator: str = "mean"):
        super().__init__()
        self.aggregator = aggregator
        self.self_linear = nn.Linear(in_dim, out_dim, bias=False)
        self.neigh_linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            node_features: (n_nodes, in_dim) node feature matrix
            adjacency: (n_nodes, n_nodes) adjacency matrix (0/1 or weighted)

        Returns:
            (n_nodes, out_dim) updated node features
        """
        # Normalize adjacency for mean aggregation
        degree = adjacency.sum(dim=1, keepdim=True).clamp(min=1)
        norm_adj = adjacency / degree

        # Aggregate neighbor features
        neigh_agg = torch.matmul(norm_adj, node_features)

        # Combine self and neighbor
        out = self.self_linear(node_features) + self.neigh_linear(neigh_agg) + self.bias
        return F.relu(out)


class TemporalGraphEncoder(nn.Module):
    """
    Encodes a sequence of graph snapshots into temporal-structural features.

    Uses GRU over graph snapshot embeddings to capture how the graph
    structure evolves over time.
    """

    def __init__(self, node_dim: int, hidden_dim: int):
        super().__init__()
        self.gru = nn.GRU(
            input_size=node_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

    def forward(self, snapshot_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            snapshot_embeddings: (batch_size, n_snapshots, node_dim)
                graph-level embeddings for each time snapshot

        Returns:
            (batch_size, hidden_dim) temporal-structural embedding
        """
        output, hidden = self.gru(snapshot_embeddings)
        return hidden.squeeze(0)


class DynamicGNN(nn.Module):
    """
    Dynamic Graph Neural Network for security event graph analysis.

    Pipeline:
    1. Build entity interaction graph from events
    2. Apply GraphSAGE convolutions for node embeddings
    3. Pool graph to get snapshot-level embedding
    4. Apply temporal encoder over graph snapshots
    5. Detect structural anomalies

    Entity types: users, hosts (IPs), processes, network connections
    Edge types: authentication, network flow, process spawn, file access

    Outputs:
    - graph_embedding: structural representation of the entity graph
    - node_embeddings: per-entity embeddings for detailed analysis
    - structural_anomaly_score: score indicating structural anomaly
    """

    def __init__(
        self,
        node_feature_dim: int = 32,
        hidden_dim: int = 64,
        output_dim: int = 64,
        n_conv_layers: int = 2,
        n_snapshots: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_snapshots = n_snapshots

        # Node type embedding
        self.node_type_emb = nn.Embedding(
            num_embeddings=10,  # user, host, ip, process, service, etc.
            embedding_dim=node_feature_dim,
        )

        # Node feature projection
        self.node_proj = nn.Linear(node_feature_dim, hidden_dim)

        # GraphSAGE convolution layers
        self.conv_layers = nn.ModuleList()
        self.conv_layers.append(GraphSAGEConv(hidden_dim, hidden_dim))
        for _ in range(n_conv_layers - 1):
            self.conv_layers.append(GraphSAGEConv(hidden_dim, hidden_dim))

        # Graph-level readout
        self.readout_gate = nn.Linear(hidden_dim, 1)
        self.readout_proj = nn.Linear(hidden_dim, hidden_dim)

        # Temporal encoder for graph snapshot sequences
        self.temporal_encoder = TemporalGraphEncoder(hidden_dim, output_dim)

        # Anomaly detection heads
        self.anomaly_head = nn.Sequential(
            nn.Linear(output_dim, output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim // 2, 1),
        )

        logger.info(
            "DynamicGNN initialized: node_dim=%d, hidden=%d, output=%d, "
            "%d conv layers, %d snapshots",
            node_feature_dim, hidden_dim, output_dim, n_conv_layers, n_snapshots,
        )

    def _graph_readout(self, node_features: torch.Tensor) -> torch.Tensor:
        """
        Attention-weighted graph-level pooling.

        Args:
            node_features: (n_nodes, hidden_dim)

        Returns:
            (hidden_dim,) graph-level embedding
        """
        gate = torch.sigmoid(self.readout_gate(node_features))
        projected = self.readout_proj(node_features)
        return (gate * projected).sum(dim=0)

    def encode_snapshot(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a single graph snapshot.

        Args:
            node_features: (n_nodes, node_feature_dim) or (n_nodes,) type indices
            adjacency: (n_nodes, n_nodes) adjacency matrix

        Returns:
            Tuple of:
            - (hidden_dim,) graph embedding
            - (n_nodes, hidden_dim) node embeddings
        """
        # Project node features
        if node_features.dim() == 1:
            # Node type indices -> embeddings
            x = self.node_type_emb(node_features.long())
        else:
            x = node_features

        x = self.node_proj(x)

        # Apply GraphSAGE layers
        for conv in self.conv_layers:
            x = conv(x, adjacency)

        # Graph-level readout
        graph_emb = self._graph_readout(x)

        return graph_emb, x

    def forward(
        self,
        snapshot_node_features: list[torch.Tensor],
        snapshot_adjacencies: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass over a sequence of graph snapshots.

        Args:
            snapshot_node_features: list of (n_nodes_t, node_feature_dim)
                tensors for each snapshot t
            snapshot_adjacencies: list of (n_nodes_t, n_nodes_t) adjacency
                matrices for each snapshot t

        Returns:
            Dict with:
            - 'graph_embedding': (output_dim,) temporal-structural embedding
            - 'snapshot_embeddings': list of (hidden_dim,) per-snapshot embeddings
            - 'structural_anomaly_score': scalar anomaly score
        """
        snapshot_embs = []
        all_node_embs = []

        for node_feat, adj in zip(snapshot_node_features, snapshot_adjacencies):
            graph_emb, node_emb = self.encode_snapshot(node_feat, adj)
            snapshot_embs.append(graph_emb)
            all_node_embs.append(node_emb)

        # Stack snapshots and add batch dimension
        snapshot_seq = torch.stack(snapshot_embs).unsqueeze(0)

        # Temporal encoding over snapshot sequence
        temporal_emb = self.temporal_encoder(snapshot_seq)
        temporal_emb = temporal_emb.squeeze(0)

        # Anomaly score
        anomaly_score = torch.sigmoid(self.anomaly_head(temporal_emb)).squeeze(-1)

        return {
            "graph_embedding": temporal_emb,
            "snapshot_embeddings": snapshot_embs,
            "node_embeddings": all_node_embs,
            "structural_anomaly_score": anomaly_score,
        }

    def get_embedding_dim(self) -> int:
        return self.output_dim


class GraphBuilder:
    """
    Builds entity interaction graphs from Wazuh events.

    Extracts entities (nodes) and relationships (edges) from events
    and constructs adjacency matrices for GNN processing.
    """

    # Entity type mappings
    ENTITY_TYPES = {
        "user": 0,
        "host": 1,
        "ip": 2,
        "process": 3,
        "service": 4,
        "port": 5,
    }

    def __init__(self, max_nodes: int = 200):
        self.max_nodes = max_nodes
        self._entity_index: dict[str, int] = {}
        self._entity_types: dict[str, int] = {}

    def _get_or_create_node(self, entity_id: str, entity_type: str) -> int:
        """Get or create a node index for an entity."""
        if entity_id not in self._entity_index:
            if len(self._entity_index) >= self.max_nodes:
                return -1
            idx = len(self._entity_index)
            self._entity_index[entity_id] = idx
            self._entity_types[entity_id] = self.ENTITY_TYPES.get(entity_type, 0)
        return self._entity_index[entity_id]

    def build_graph(
        self, events: list[dict],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build an interaction graph from a batch of events.

        Extracts entities and relationships:
        - src_ip -> dst_ip (network connection)
        - user -> host (authentication)
        - host -> process (process execution)

        Args:
            events: List of Wazuh event dicts.

        Returns:
            Tuple of:
            - node_types: (n_nodes,) int tensor of entity type indices
            - adjacency: (n_nodes, n_nodes) float tensor
        """
        self._entity_index = {}
        self._entity_types = {}
        edges = []

        for event in events:
            # Extract entities from event fields
            src_ip = _nested_get(event, "data.srcip")
            dst_ip = _nested_get(event, "data.dstip")
            agent_ip = _nested_get(event, "agent.ip")
            agent_name = _nested_get(event, "agent.name")
            src_user = _nested_get(event, "data.srcuser")
            dst_user = _nested_get(event, "data.dstuser")
            exe = _nested_get(event, "data.audit.exe")

            # Build edges
            if src_ip and dst_ip:
                src_idx = self._get_or_create_node(f"ip:{src_ip}", "ip")
                dst_idx = self._get_or_create_node(f"ip:{dst_ip}", "ip")
                if src_idx >= 0 and dst_idx >= 0:
                    edges.append((src_idx, dst_idx))

            if src_user and agent_name:
                user_idx = self._get_or_create_node(f"user:{src_user}", "user")
                host_idx = self._get_or_create_node(f"host:{agent_name}", "host")
                if user_idx >= 0 and host_idx >= 0:
                    edges.append((user_idx, host_idx))

            if agent_name and exe:
                host_idx = self._get_or_create_node(f"host:{agent_name}", "host")
                proc_idx = self._get_or_create_node(f"proc:{exe}", "process")
                if host_idx >= 0 and proc_idx >= 0:
                    edges.append((host_idx, proc_idx))

            if agent_ip and not src_ip:
                host_idx = self._get_or_create_node(f"ip:{agent_ip}", "ip")

        n_nodes = max(len(self._entity_index), 1)
        adjacency = torch.zeros(n_nodes, n_nodes)
        for src, dst in edges:
            adjacency[src, dst] = 1.0
            adjacency[dst, src] = 1.0  # undirected

        node_types = torch.zeros(n_nodes, dtype=torch.long)
        for entity_id, idx in self._entity_index.items():
            node_types[idx] = self._entity_types.get(entity_id, 0)

        return node_types, adjacency


def _nested_get(d: dict, key: str, default=None):
    """Get nested dict value using dot notation."""
    parts = key.split(".")
    current = d
    for part in parts:
        if isinstance(current, dict):
            current = current.get(part, default)
        else:
            return default
    return current
