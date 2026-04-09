"""
Experiment: Verify all model input/output shapes are consistent.

Tests that data flows correctly through the entire pipeline
from raw events to fusion output.
"""

import sys
sys.path.insert(0, ".")

import torch
from ai_correlation.models.ft_transformer import FTTransformer
from ai_correlation.models.temporal_transformer import TemporalTransformer
from ai_correlation.models.dynamic_gnn import DynamicGNN
from ai_correlation.fusion.decision_engine import FusionNetwork


def test_shapes():
    d_token = 32
    batch_size = 4
    seq_len = 10
    n_numeric = 15
    category_sizes = [20, 5, 3, 5, 10]
    n_nodes = 8

    print("Testing model shape consistency...")

    # FT-Transformer
    ft = FTTransformer(n_numeric, category_sizes, d_token=d_token, n_blocks=2, n_heads=2)
    x_num = torch.randn(batch_size, n_numeric)
    x_cat = torch.randint(0, 3, (batch_size, len(category_sizes)))
    ft_out = ft(x_num, x_cat)
    print(f"FT-Transformer: embedding={ft_out['embedding'].shape}, "
          f"anomaly={ft_out['anomaly_score'].shape}")
    assert ft_out["embedding"].shape == (batch_size, d_token)

    # Temporal Transformer
    tt = TemporalTransformer(d_token, d_model=d_token, n_blocks=2, n_heads=2,
                              use_cross_alignment=False)
    seq = ft_out["embedding"].unsqueeze(0).expand(2, -1, -1)  # (2, batch, d_token)
    ts = torch.arange(batch_size).float().unsqueeze(0).expand(2, -1)
    tt_out = tt(seq, ts)
    print(f"Temporal Transformer: seq_emb={tt_out['sequence_embedding'].shape}, "
          f"pattern_score={tt_out['pattern_score'].shape}")
    assert tt_out["sequence_embedding"].shape == (2, d_token)

    # Dynamic GNN
    gnn = DynamicGNN(node_feature_dim=16, hidden_dim=d_token, output_dim=d_token,
                      n_conv_layers=2, n_snapshots=3)
    node_types = torch.randint(0, 5, (n_nodes,))
    adj = torch.zeros(n_nodes, n_nodes)
    adj[0, 1] = adj[1, 0] = 1.0
    adj[2, 3] = adj[3, 2] = 1.0
    gnn_out = gnn([node_types]*3, [adj]*3)
    print(f"Dynamic GNN: graph_emb={gnn_out['graph_embedding'].shape}, "
          f"anomaly={gnn_out['structural_anomaly_score'].shape}")
    assert gnn_out["graph_embedding"].shape == (d_token,)

    # Fusion
    fusion = FusionNetwork(ft_dim=d_token, temporal_dim=d_token, gnn_dim=d_token,
                           hidden_dim=64)
    fusion_out = fusion(
        ft_embedding=ft_out["embedding"][:1],
        ft_anomaly_score=ft_out["anomaly_score"][:1],
        temporal_embedding=tt_out["sequence_embedding"][:1],
        temporal_pattern_score=tt_out["pattern_score"][:1],
        gnn_embedding=gnn_out["graph_embedding"].unsqueeze(0),
        gnn_anomaly_score=gnn_out["structural_anomaly_score"].unsqueeze(0),
    )
    print(f"Fusion: score={fusion_out['fusion_score'].shape}, "
          f"tactics={fusion_out['tactic_probs'].shape}")

    print("\nAll shapes consistent!")


if __name__ == "__main__":
    test_shapes()
