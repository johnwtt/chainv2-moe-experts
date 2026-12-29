"""
Hybrid Ensemble Model: 1D-CNN (Flow-Local Specialist) + GNN (Cross-Node Specialist).

Architecture Motivation:
  1. 1D-CNN Branch:
     Specializes in flow-local, volumetric, and high-distinction attacks
     (DDoS, DoS, Brute-force, Benign baseline).
     - Directly consumes raw 41-dim NetFlow features.
     - Operates in O(1) per-flow complexity with ZERO graph walk or neighbor sampling.
     - Captures local kernel correlations: packet-to-byte ratios, TCP flag
       combinations, window size & TTL interactions that neighbor averaging blurs out.

  2. GNN Branch (SAGELayer / E-GraphSAGE):
     Specializes in topological, cross-node, and relationship-driven attacks
     (Worms, MITM, Scanning/Reconnaissance, C2 beacons, Lateral Movement).
     - Operates over the dynamic communication graph (IP nodes, flow edges).
     - Aggregates multi-hop structural context: node fan-out, bipartite graph
       positioning, and host infection paths.

  3. Adaptive Gating Fusion / Mixture of Experts (MoE):
     Computes dynamic gating weights:
       g = sigmoid(W_g [z_cnn || z_gnn] + b_g)
       z_fused = g * z_cnn + (1 - g) * z_gnn
     Provides built-in interpretability: g indicates whether a decision was
     driven by flow-local burst metrics (CNN) or cross-node graph context (GNN).
"""
import torch
import torch.nn as nn

from models.graphids import SAGELayer


class FlowCNN(nn.Module):
    """1D-CNN feature extractor operating directly on individual flow attributes.

    Input shape:  [batch_size, in_features] (e.g. 41 NetFlow features)
    Output shape: [batch_size, out_dim]     (e.g. 128 embedding dimensions)
    """

    def __init__(self, in_features=41, hidden_channels=32, out_dim=128, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels=1, out_channels=hidden_channels, kernel_size=3, padding=1
        )
        self.bn1 = nn.GroupNorm(1, hidden_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(
            in_channels=hidden_channels,
            out_channels=hidden_channels * 2,
            kernel_size=3,
            padding=1,
        )
        self.bn2 = nn.GroupNorm(1, hidden_channels * 2)
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.fc = nn.Linear(hidden_channels * 2 * 8, out_dim)
        self.dropout = nn.Dropout(dropout)

        # Parameter initialization
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.conv2.bias)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        # x: [batch_size, in_features] -> reshape to [batch_size, 1, in_features]
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.relu(self.bn2(self.conv2(h)))
        h = self.pool(h)
        h = h.view(h.size(0), -1)
        return self.dropout(self.fc(h))


class GatedFusion(nn.Module):
    """Adaptive gating network that blends CNN and GNN representations."""

    def __init__(self, edim_out):
        super().__init__()
        self.gate_fc = nn.Linear(edim_out * 2, edim_out)
        self.sigmoid = nn.Sigmoid()
        nn.init.xavier_uniform_(self.gate_fc.weight)
        nn.init.zeros_(self.gate_fc.bias)

    def forward(self, z_cnn, z_gnn):
        concat = torch.cat([z_cnn, z_gnn], dim=-1)
        gate = self.sigmoid(self.gate_fc(concat))  # [batch_size, edim_out]
        z_fused = gate * z_cnn + (1.0 - gate) * z_gnn
        return z_fused, gate


class HybridCNNGNN(nn.Module):
    """Joint Gated Hybrid Ensemble combining FlowCNN and GNN (SAGELayer)."""

    def __init__(
        self,
        ndim_in=128,
        edim_in=41,
        edim_out=128,
        agg_type="mean",
        dropout=0.2,
        classifier_hidden_dim=64,
        num_classes=6,
        fusion_mode="gated",  # 'gated', 'concat', or 'cnn_only', 'gnn_only'
    ):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.edim_out = edim_out

        # Branch 1: 1D-CNN flow-local specialist
        self.cnn_encoder = FlowCNN(
            in_features=edim_in,
            hidden_channels=32,
            out_dim=edim_out,
            dropout=dropout,
        )

        # Branch 2: GNN cross-node structural specialist
        self.gnn_encoder = SAGELayer(
            ndim_in=ndim_in,
            edim_in=edim_in,
            edim_out=edim_out,
            agg_type=agg_type,
            dropout_rate=dropout,
        )

        # Fusion layer
        if fusion_mode == "gated":
            self.fusion = GatedFusion(edim_out)
            classifier_in = edim_out
        elif fusion_mode == "concat":
            classifier_in = edim_out * 2
        elif fusion_mode in ("cnn_only", "gnn_only"):
            classifier_in = edim_out
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

        # Standalone specialized auxiliary heads for targeted attack routing
        self.cnn_aux_head = nn.Linear(edim_out, num_classes)
        self.gnn_aux_head = nn.Linear(edim_out, num_classes)

    def forward(
        self,
        edge_index,
        edge_attr,
        edge_couples,
        num_nodes,
        raw_edge_features=None,
        return_details=False,
    ):
        batch_size = edge_couples.size(0)

        # If raw target edge features aren't passed separately, slice from edge_attr
        if raw_edge_features is None:
            raw_edge_features = edge_attr[:batch_size]

        # 1. CNN Branch: local flow attributes
        z_cnn = self.cnn_encoder(raw_edge_features)

        # 2. GNN Branch: cross-node neighborhood aggregation
        z_gnn = self.gnn_encoder(edge_index, edge_attr, edge_couples, num_nodes)

        # 3. Fusion
        gate = None
        if self.fusion_mode == "gated":
            z_fused, gate = self.fusion(z_cnn, z_gnn)
        elif self.fusion_mode == "concat":
            z_fused = torch.cat([z_cnn, z_gnn], dim=-1)
        elif self.fusion_mode == "cnn_only":
            z_fused = z_cnn
        elif self.fusion_mode == "gnn_only":
            z_fused = z_gnn

        logits = self.classifier(z_fused)

        if return_details:
            cnn_logits = self.cnn_aux_head(z_cnn)
            gnn_logits = self.gnn_aux_head(z_gnn)
            return {
                "logits": logits,
                "cnn_logits": cnn_logits,
                "gnn_logits": gnn_logits,
                "gate": gate,
                "z_cnn": z_cnn,
                "z_gnn": z_gnn,
            }
        return logits

    def save_checkpoint(self, path, optimizer=None, epoch=0):
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "epoch": epoch,
            "fusion_mode": self.fusion_mode,
        }
        if optimizer:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        torch.save(checkpoint, path)

    def load_checkpoint(self, path, optimizer=None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.load_state_dict(checkpoint["model_state_dict"])
        if optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return checkpoint.get("epoch", 0)
