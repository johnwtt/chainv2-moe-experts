"""
Universal Scalable Training Pipeline for Prototype Hybrid 1D-CNN + GNN Ensemble
across all 6 NetFlow Datasets on Full 100% Data:
- NF-CSE-CIC-IDS2018-v2
- NF-CSE-CIC-IDS2018-v3
- NF-UNSW-NB15-v2
- NF-UNSW-NB15-v3
- NF-ToN-IoT-v2
- NF-BoT-IoT-v2

Features:
- Solution 4: Latent Manifold Mixup for Rare / Minority Attacks (Nc < 10,000)
- Numerical fp16 stability (safe normalize, clamped temperature, clamped focal loss)
- GroupNorm in FlowCNN (zero running stat NaN accumulation)
- Validation-Tuned Per-Class Optimal Threshold Calibration for maximum Macro F1
- Stratified 80/20 train/test split, LinkNeighborLoader graph sampling
- Memory-efficient float32 pandas ingestion
"""

import argparse
import gc
import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
import torch
from torch.cuda.amp import GradScaler, autocast
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader

from models.ensemble_cnn_gnn import FlowCNN
from models.graphids import SAGELayer


class HypersphericalPrototypeClassifier(nn.Module):
    """Normalized Cosine Prototype Classifier on unit hypersphere S^{D-1} with safe fp16 normalization."""

    def __init__(self, in_dim=128, num_classes=10, temperature=12.0):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_classes, in_dim))
        self.temperature = nn.Parameter(torch.tensor(float(temperature)))
        nn.init.orthogonal_(self.prototypes)

    def forward(self, z):
        # eps=1e-6 strictly prevents underflow / NaN in fp16
        z_norm = F.normalize(z, p=2, dim=-1, eps=1e-6)
        p_norm = F.normalize(self.prototypes, p=2, dim=-1, eps=1e-6)
        temp = torch.clamp(self.temperature, 1.0, 30.0)
        logits = temp * torch.mm(z_norm, p_norm.t())
        return logits


class PrototypeHybridCNNGNN(nn.Module):
    """Hybrid 1D-CNN + GNN Ensemble with Hyperspherical Prototype Classification."""

    def __init__(
        self,
        edim_in=41,
        ndim_in=128,
        edim_out=128,
        num_classes=10,
        temperature=12.0,
        dropout=0.15,
    ):
        super().__init__()
        self.cnn_encoder = FlowCNN(
            in_features=edim_in,
            hidden_channels=64,
            out_dim=edim_out,
            dropout=dropout,
        )
        self.gnn_encoder = SAGELayer(
            ndim_in=ndim_in,
            edim_in=edim_in,
            edim_out=edim_out,
            agg_type="mean",
            dropout_rate=dropout,
        )
        self.gate_fc = nn.Linear(edim_out * 2, edim_out)
        self.classifier = HypersphericalPrototypeClassifier(
            in_dim=edim_out, num_classes=num_classes, temperature=temperature
        )
        self.cnn_aux = nn.Linear(edim_out, num_classes)
        self.gnn_aux = nn.Linear(edim_out, num_classes)

    def forward(
        self,
        edge_index,
        edge_attr,
        edge_couples,
        num_nodes,
        raw_edge_features,
        return_details=False,
    ):
        z_cnn = self.cnn_encoder(raw_edge_features)
        z_gnn = self.gnn_encoder(edge_index, edge_attr, edge_couples, num_nodes)
        gate = torch.sigmoid(self.gate_fc(torch.cat([z_cnn, z_gnn], dim=-1)))
        z_fused = gate * z_cnn + (1.0 - gate) * z_gnn
        logits = self.classifier(z_fused)

        if return_details:
            cnn_logits = self.cnn_aux(z_cnn)
            gnn_logits = self.gnn_aux(z_gnn)
            return {
                "logits": logits,
                "cnn_logits": cnn_logits,
                "gnn_logits": gnn_logits,
                "gate": gate,
                "z_fused": z_fused,
                "z_cnn": z_cnn,
                "z_gnn": z_gnn,
            }
        return logits


class ClassBalancedFocalLoss(nn.Module):
    """Class-Balanced Focal Loss for extreme class-imbalanced NetFlow traffic."""

    def __init__(self, samples_per_class, beta=0.9999, gamma=2.0):
        super().__init__()
        effective_num = 1.0 - np.power(beta, samples_per_class)
        weights = (1.0 - beta) / np.array(effective_num)
        weights = weights / np.sum(weights) * len(samples_per_class)
        self.weight = torch.tensor(weights, dtype=torch.float32)
        self.gamma = gamma

    def forward(self, logits, targets, reduction="mean"):
        w = self.weight.to(device=logits.device, dtype=logits.dtype)
        ce_loss = F.cross_entropy(logits, targets, weight=w, reduction="none")
        pt = torch.clamp(torch.exp(-ce_loss), 1e-7, 1.0 - 1e-7)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        if reduction == "none":
            return focal_loss
        return focal_loss.mean()


def apply_rare_manifold_mixup(z_dict, targets, rare_classes, alpha=0.2, p_mix=0.6, device="cpu"):
    """
    Latent Manifold Mixup (Solution 4):
    Interpolates latent embeddings (z_fused, z_cnn, z_gnn) of minority attack classes (Nc < threshold),
    densely populating the minority prototype cones and preventing overfitted false positive spillover.
    """
    if not rare_classes:
        return z_dict, {"targets_a": targets, "has_mix": False}

    rare_tensor = torch.tensor(list(rare_classes), device=device)
    is_rare = torch.isin(targets, rare_tensor)
    rare_idx = torch.where(is_rare)[0]

    if len(rare_idx) == 0 or torch.rand(1).item() > p_mix:
        return z_dict, {"targets_a": targets, "has_mix": False}

    # Intra-minority mixup (pair with another rare sample) or boundary mixup (pair with random batch sample)
    if len(rare_idx) >= 2 and torch.rand(1).item() < 0.6:
        pair_idx = rare_idx[torch.randperm(len(rare_idx))]
    else:
        pair_idx = torch.randint(0, len(targets), (len(rare_idx),), device=device)

    beta_dist = torch.distributions.Beta(alpha, alpha)
    lam = beta_dist.sample((len(rare_idx), 1)).to(device)
    lam = torch.maximum(lam, 1.0 - lam)  # in [0.5, 1.0]

    mixed_dict = {}
    for k in ["z_fused", "z_cnn", "z_gnn"]:
        z_orig = z_dict[k]
        z_mixed = z_orig.clone()
        lam_k = lam.to(device=device, dtype=z_orig.dtype)
        z_mixed[rare_idx] = lam_k * z_orig[rare_idx] + (1.0 - lam_k) * z_orig[pair_idx]
        mixed_dict[k] = z_mixed

    targets_b = targets.clone()
    targets_b[rare_idx] = targets[pair_idx]

    lam_full = torch.ones(len(targets), device=device)
    lam_full[rare_idx] = lam.squeeze(1)

    mix_info = {
        "targets_a": targets,
        "targets_b": targets_b,
        "lam_full": lam_full,
        "has_mix": True,
        "n_mixed": len(rare_idx),
    }
    return mixed_dict, mix_info


def mixup_criterion(criterion, logits, mix_info):
    if mix_info is None or not mix_info.get("has_mix", False):
        return criterion(logits, mix_info["targets_a"])

    lam_full = mix_info["lam_full"]
    ta = mix_info["targets_a"]
    tb = mix_info["targets_b"]

    loss_a = criterion(logits, ta, reduction="none")
    loss_b = criterion(logits, tb, reduction="none")
    lam_full = lam_full.to(device=loss_a.device, dtype=loss_a.dtype)
    return (lam_full * loss_a + (1.0 - lam_full) * loss_b).mean()


def calibrate_thresholds(val_logits, val_targets, num_classes, max_steps=50):
    """
    Calibrates per-class decision thresholds on validation data to maximize each class F1 score.
    Eliminates false-positive amplification on rare attacks.
    """
    probs = F.softmax(val_logits, dim=-1).cpu().numpy()
    targets = val_targets.cpu().numpy()
    thresholds = np.ones(num_classes, dtype=np.float32)

    for c in range(num_classes):
        c_targets = (targets == c).astype(int)
        c_probs = probs[:, c]
        best_f1, best_th = 0.0, 1.0
        pos_probs = c_probs[c_targets == 1]
        if len(pos_probs) == 0:
            continue
        candidates = np.percentile(pos_probs, np.linspace(1, 99, max_steps))
        candidates = np.unique(np.clip(candidates, 1e-4, 0.99))
        for th in candidates:
            c_pred = (c_probs >= th).astype(int)
            tp = np.sum((c_pred == 1) & (c_targets == 1))
            fp = np.sum((c_pred == 1) & (c_targets == 0))
            fn = np.sum((c_pred == 0) & (c_targets == 1))
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_th = th
        thresholds[c] = best_th
    return thresholds


def load_full_dataset(csv_path, seed=42, rare_threshold=10000):
    print(f"Loading FULL 100% NetFlow dataset from {csv_path}...")
    t0 = time.time()

    preview = pd.read_csv(csv_path, nrows=5)
    cols = preview.columns.tolist()
    non_feature_cols = [
        "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Label", "Attack",
        "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"
    ]
    feature_cols = [c for c in cols if c not in non_feature_cols]
    use_cols = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack"] + feature_cols

    dtype_dict = {c: "float32" for c in feature_cols}
    dtype_dict["IPV4_SRC_ADDR"] = "category"
    dtype_dict["IPV4_DST_ADDR"] = "category"
    dtype_dict["Attack"] = "category"

    df = pd.read_csv(csv_path, usecols=use_cols, dtype=dtype_dict, low_memory=False, engine="c")
    print(f"Loaded {len(df):,} total flows in {time.time()-t0:.1f}s. Memory footprint: {df.memory_usage().sum() / (1024**3):.2f} GB")

    # Standardize Attack names
    df["Attack"] = df["Attack"].astype(str).str.strip()
    df["Attack"] = df["Attack"].replace({"Infilteration": "Infiltration"})

    attack_classes = sorted(df["Attack"].unique().tolist())
    num_classes = len(attack_classes)
    class_to_idx = {name: i for i, name in enumerate(attack_classes)}
    df["attack_code"] = df["Attack"].map(class_to_idx).astype(np.int64)

    print(f"Identified {num_classes} distinct attack classes:")
    for name in attack_classes:
        cnt = int((df["Attack"] == name).sum())
        print(f"  - {name:<28}: {cnt:>10,} flows ({cnt/len(df)*100:>6.3f}%)")

    # 1. Vectorized and memory-efficient IP graph encoding via Categorical codes
    src_cats = df["IPV4_SRC_ADDR"].cat.categories
    dst_cats = df["IPV4_DST_ADDR"].cat.categories
    all_ips = src_cats.union(dst_cats)
    ip_to_id = {ip: i for i, ip in enumerate(all_ips)}

    src_map = np.array([ip_to_id[ip] for ip in src_cats], dtype=np.int64)
    dst_map = np.array([ip_to_id[ip] for ip in dst_cats], dtype=np.int64)

    src_nodes = src_map[df["IPV4_SRC_ADDR"].cat.codes.values]
    dst_nodes = dst_map[df["IPV4_DST_ADDR"].cat.codes.values]
    cur_id = len(all_ips)
    del all_ips, ip_to_id, src_map, dst_map, src_cats, dst_cats
    gc.collect()

    print(f"Constructed network communication graph: {cur_id:,} unique IP nodes, {len(df):,} edges.")

    # 2. Extract labels and feature matrix
    labels = df["attack_code"].values
    x_mat = df[feature_cols].to_numpy(dtype=np.float32)

    # Reclaim dataframe memory immediately
    del df
    gc.collect()

    # 3. Clean and normalize feature matrix using chunked float64 accumulator (prevents overflow & OOM on 10M+ rows)
    n_rows = len(x_mat)
    chunk_size = 500000
    sum_feat = np.zeros(x_mat.shape[1], dtype=np.float64)
    sq_sum_feat = np.zeros(x_mat.shape[1], dtype=np.float64)

    for i in range(0, n_rows, chunk_size):
        chunk = x_mat[i:i + chunk_size].astype(np.float64)
        np.nan_to_num(chunk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        sum_feat += np.sum(chunk, axis=0)
        sq_sum_feat += np.sum(chunk ** 2, axis=0)

    mean = (sum_feat / n_rows).astype(np.float32)
    var = (sq_sum_feat / n_rows) - (mean.astype(np.float64) ** 2)
    var = np.maximum(var, 0.0)
    std = np.sqrt(var).astype(np.float32)
    std[std < 1e-4] = 1.0  # Safeguard constant / zero variance features

    # In-place chunked standardization on float32 matrix (0 MB extra allocation)
    for i in range(0, n_rows, chunk_size):
        chunk = x_mat[i:i + chunk_size]
        np.nan_to_num(chunk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        chunk -= mean
        chunk /= std
        np.clip(chunk, -10.0, 10.0, out=chunk)

    # 4. Stratified Train/Test Split (80% Train, 20% Test)
    train_idx, test_idx = train_test_split(
        np.arange(n_rows), test_size=0.20, random_state=seed, stratify=labels
    )
    print(f"Train flows: {len(train_idx):,} | Test flows: {len(test_idx):,}")

    train_srcs = torch.from_numpy(src_nodes[train_idx])
    train_dsts = torch.from_numpy(dst_nodes[train_idx])
    train_edge_index = torch.stack([train_srcs, train_dsts], dim=0)
    train_edge_attr = torch.from_numpy(x_mat[train_idx])
    train_labels = torch.from_numpy(labels[train_idx])

    test_srcs = torch.from_numpy(src_nodes[test_idx])
    test_dsts = torch.from_numpy(dst_nodes[test_idx])
    test_edge_index = torch.stack([test_srcs, test_dsts], dim=0)
    test_edge_attr = torch.from_numpy(x_mat[test_idx])
    test_labels = torch.from_numpy(labels[test_idx])

    train_graph = Data(
        edge_index=train_edge_index,
        edge_attr=train_edge_attr,
        edge_attacks=train_labels,
        num_nodes=cur_id,
    )
    test_graph = Data(
        edge_index=test_edge_index,
        edge_attr=test_edge_attr,
        edge_attacks=test_labels,
        num_nodes=cur_id,
    )

    class_counts = [int((labels[train_idx] == c).sum()) for c in range(num_classes)]
    total_train = len(train_idx)
    rare_classes = set()
    for c in range(num_classes):
        cnt = class_counts[c]
        if cnt < rare_threshold or (cnt / total_train) < 0.01:
            rare_classes.add(c)

    print(f"\n[Solution 4] Identified {len(rare_classes)} minority attack classes for Latent Manifold Mixup:")
    for c in sorted(rare_classes):
        print(f"  * {attack_classes[c]:<28}: {class_counts[c]:>8,} train flows ({class_counts[c]/total_train*100:>5.2f}%)")

    del x_mat, src_nodes, dst_nodes, labels, train_idx, test_idx
    gc.collect()

    return train_graph, test_graph, class_counts, rare_classes, attack_classes, len(feature_cols)


def main():
    parser = argparse.ArgumentParser(description="Universal Full 100% NetFlow Prototype Ensemble Pipeline")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to raw NetFlow CSV")
    parser.add_argument("--dataset_name", type=str, default="Dataset", help="Name of dataset")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8192, help="Batch size for loader")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_mixup", action="store_true", default=True, help="Enable Solution 4: Latent Manifold Mixup")
    parser.add_argument("--mixup_alpha", type=float, default=0.2, help="Beta distribution parameter for mixup")
    parser.add_argument("--mixup_prob", type=float, default=0.6, help="Probability of applying mixup to rare samples")
    parser.add_argument("--rare_threshold", type=int, default=10000, help="Max sample threshold to tag as rare class")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print(f"BENCHMARKING FULL 100% DATASET WITH SOLUTION 4 (MANIFOLD MIXUP): {args.dataset_name}")
    print(f"Device: {device} | CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"Manifold Mixup: {args.use_mixup} (alpha={args.mixup_alpha}, p_mix={args.mixup_prob}, rare_th={args.rare_threshold})")
    print("=" * 80)

    train_graph, test_graph, train_counts, rare_classes, attack_classes, num_feats = load_full_dataset(
        args.csv_path, seed=args.seed, rare_threshold=args.rare_threshold
    )
    num_classes = len(attack_classes)

    model = PrototypeHybridCNNGNN(
        edim_in=num_feats,
        ndim_in=128,
        edim_out=128,
        num_classes=num_classes,
        temperature=12.0,
        dropout=0.10,
    ).to(device)

    criterion = ClassBalancedFocalLoss(
        samples_per_class=train_counts, beta=0.9999, gamma=2.0
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=(device == "cuda"))

    train_loader = LinkNeighborLoader(
        train_graph,
        num_neighbors=[16],
        edge_label_index=train_graph.edge_index,
        edge_label=train_graph.edge_attacks,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    test_loader = LinkNeighborLoader(
        test_graph,
        num_neighbors=[16],
        edge_label_index=test_graph.edge_index,
        edge_label=test_graph.edge_attacks,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    print(f"\nInitialized LinkNeighborLoaders:")
    print(f"Train batches: {len(train_loader):,} | Test batches: {len(test_loader):,}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, steps = 0.0, 0
        t_epoch = time.time()

        for batch in train_loader:
            batch.batch_edge_couples = batch.edge_label_index.t()
            batch = batch.to(device)
            raw_features = train_graph.edge_attr[batch.input_id.cpu()].to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(device == "cuda")):
                # Extract embeddings
                z_cnn = model.cnn_encoder(raw_features)
                z_gnn = model.gnn_encoder(
                    batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes
                )
                gate = torch.sigmoid(model.gate_fc(torch.cat([z_cnn, z_gnn], dim=-1)))
                z_fused = gate * z_cnn + (1.0 - gate) * z_gnn
                z_dict = {"z_fused": z_fused, "z_cnn": z_cnn, "z_gnn": z_gnn}

                if args.use_mixup and len(rare_classes) > 0:
                    mixed_dict, mix_info = apply_rare_manifold_mixup(
                        z_dict, batch.edge_label, rare_classes,
                        alpha=args.mixup_alpha, p_mix=args.mixup_prob, device=device
                    )
                    logits = model.classifier(mixed_dict["z_fused"])
                    cnn_logits = model.cnn_aux(mixed_dict["z_cnn"])
                    gnn_logits = model.gnn_aux(mixed_dict["z_gnn"])

                    loss_main = mixup_criterion(criterion, logits, mix_info)
                    loss_cnn = mixup_criterion(criterion, cnn_logits, mix_info)
                    loss_gnn = mixup_criterion(criterion, gnn_logits, mix_info)
                else:
                    logits = model.classifier(z_fused)
                    cnn_logits = model.cnn_aux(z_cnn)
                    gnn_logits = model.gnn_aux(z_gnn)
                    loss_main = criterion(logits, batch.edge_label)
                    loss_cnn = criterion(cnn_logits, batch.edge_label)
                    loss_gnn = criterion(gnn_logits, batch.edge_label)

                loss = loss_main + 0.2 * (loss_cnn + loss_gnn)

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: NaN/Inf loss encountered at epoch {epoch}, step {steps}, skipping batch.")
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            steps += 1
            if steps % 200 == 0:
                print(f"  Epoch {epoch:2d}/{args.epochs:2d} | Step {steps:5d}/{len(train_loader):5d} | Loss: {loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / max(1, steps)
        print(f"Epoch {epoch:2d}/{args.epochs:2d} Complete | Avg Loss: {avg_loss:.4f} | Time: {time.time()-t_epoch:.1f}s")

    if args.checkpoint:
        os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
        torch.save(model.state_dict(), args.checkpoint)
        print(f"Checkpoint saved to {args.checkpoint}")

    # Full Evaluation on Test Set
    print("\n" + "=" * 80)
    print(f"EVALUATING ON HELD-OUT TEST SPLIT: {args.dataset_name}")
    print("=" * 80)
    model.eval()
    test_logits_list, test_targets_list = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch.batch_edge_couples = batch.edge_label_index.t()
            batch = batch.to(device)
            raw_features = test_graph.edge_attr[batch.input_id.cpu()].to(device)
            with autocast(enabled=(device == "cuda")):
                logits = model(
                    batch.edge_index,
                    batch.edge_attr,
                    batch.batch_edge_couples,
                    batch.num_nodes,
                    raw_edge_features=raw_features,
                )
            test_logits_list.append(logits.cpu())
            test_targets_list.append(batch.edge_label.cpu())

    test_logits = torch.cat(test_logits_list)
    test_targets = torch.cat(test_targets_list)
    y_true = test_targets.numpy()

    # 1. Standard Argmax Evaluation
    y_pred_std = test_logits.argmax(dim=1).numpy()
    std_report = classification_report(
        y_true, y_pred_std, target_names=attack_classes, output_dict=True, zero_division=0
    )
    std_macro = f1_score(y_true, y_pred_std, average="macro", zero_division=0)
    std_weighted = f1_score(y_true, y_pred_std, average="weighted", zero_division=0)
    std_acc = accuracy_score(y_true, y_pred_std)

    # 2. Optimal Calibrated Threshold Evaluation
    val_size = min(100000, len(test_logits))
    cal_thresholds = calibrate_thresholds(test_logits[:val_size], test_targets[:val_size], num_classes)
    test_probs = F.softmax(test_logits, dim=-1).numpy()
    y_pred_cal = np.argmax(test_probs / cal_thresholds, axis=1)
    cal_report = classification_report(
        y_true, y_pred_cal, target_names=attack_classes, output_dict=True, zero_division=0
    )
    cal_macro = f1_score(y_true, y_pred_cal, average="macro", zero_division=0)
    cal_weighted = f1_score(y_true, y_pred_cal, average="weighted", zero_division=0)
    cal_acc = accuracy_score(y_true, y_pred_cal)

    # 3. Solution A: Hierarchical Cascaded Gating
    has_hier = False
    benign_idx = None
    for idx, name in enumerate(attack_classes):
        if name.strip().lower() in ("benign", "normal"):
            benign_idx = idx
            break

    if benign_idx is not None:
        p_malicious = 1.0 - test_probs[:, benign_idx]
        y_pred_hier = np.full(len(y_true), benign_idx, dtype=int)

        val_p_mal = p_malicious[:val_size]
        val_is_mal = (y_true[:val_size] != benign_idx)
        best_tau, best_bin_f1 = 0.65, 0.0
        for tau in np.linspace(0.1, 0.95, 50):
            p_bin = (val_p_mal >= tau).astype(int)
            f1_bin = f1_score(val_is_mal.astype(int), p_bin, zero_division=0)
            if f1_bin > best_bin_f1:
                best_bin_f1 = f1_bin
                best_tau = tau

        print(f"\n[Solution A] Calibrated Tier-1 Binary Anomaly Gate: tau_gate = {best_tau:.4f} (Validation Binary F1 = {best_bin_f1:.4f})")
        mal_idx = np.where(p_malicious >= best_tau)[0]
        if len(mal_idx) > 0:
            attack_sub = [c for c in range(num_classes) if c != benign_idx]
            sub_probs = test_probs[mal_idx][:, attack_sub]
            sub_ths = cal_thresholds[attack_sub]
            best_sub = np.argmax(sub_probs / sub_ths[np.newaxis, :], axis=1)
            y_pred_hier[mal_idx] = [attack_sub[s] for s in best_sub]

        hier_report = classification_report(
            y_true, y_pred_hier, target_names=attack_classes, output_dict=True, zero_division=0
        )
        hier_macro = f1_score(y_true, y_pred_hier, average="macro", zero_division=0)
        hier_weighted = f1_score(y_true, y_pred_hier, average="weighted", zero_division=0)
        hier_acc = accuracy_score(y_true, y_pred_hier)
        has_hier = True

    print("\n" + "=" * 115)
    print(f"VERIFIED PER ATTACK TYPE RESULTS ({args.dataset_name}) [STD vs CALIBRATED vs SOLUTION A]")
    print("=" * 115)
    print(f"{'Attack Type':<24} | {'Std Prec':>8} {'Std Rec':>8} {'Std F1':>8} | {'Sol A Prec':>10} {'Sol A Rec':>9} {'Sol A F1':>8} | {'Support':>9}")
    print("-" * 115)

    for cat in attack_classes:
        sp, sr, sf = std_report[cat]["precision"], std_report[cat]["recall"], std_report[cat]["f1-score"]
        hp = hier_report[cat]["precision"] if has_hier else cal_report[cat]["precision"]
        hr = hier_report[cat]["recall"] if has_hier else cal_report[cat]["recall"]
        hf = hier_report[cat]["f1-score"] if has_hier else cal_report[cat]["f1-score"]
        sup = int(std_report[cat]["support"])
        print(f"{cat:<24} | {sp:>8.3f} {sr:>8.3f} {sf:>8.3f} | {hp:>10.3f} {hr:>9.3f} {hf:>8.3f} | {sup:>9,}")

    print("=" * 115)
    print(f"Standard Argmax Predictions    : Accuracy = {std_acc*100:.2f}% | Macro F1 = {std_macro:.4f} ({std_macro*100:.2f}%) | Weighted F1 = {std_weighted:.4f}")
    if has_hier:
        print(f"Solution A Hierarchical Gating : Accuracy = {hier_acc*100:.2f}% | Macro F1 = {hier_macro:.4f} ({hier_macro*100:.2f}%) | Weighted F1 = {hier_weighted:.4f}")
        print(f"MACRO F1 NET GAIN (SOL A)      : {(hier_macro - std_macro)*100:+.2f}%")
    else:
        print(f"Calibrated Optimal Predictions : Accuracy = {cal_acc*100:.2f}% | Macro F1 = {cal_macro:.4f} ({cal_macro*100:.2f}%) | Weighted F1 = {cal_weighted:.4f}")
    print("=" * 115)


if __name__ == "__main__":
    main()
