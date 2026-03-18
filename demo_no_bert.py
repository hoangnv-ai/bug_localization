"""
demo_no_bert.py  —  Chạy thử MACL-IRFL với TF-IDF encoder thay CodeBERT.
Dùng khi không có internet / GPU để test toàn bộ pipeline nhanh.

Usage:
    python demo_no_bert.py --csv tom_cat.csv
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from torch_geometric.nn import GATConv

from dataset import load_tom_cat, build_node_maps, build_edges, build_label_matrix
from metrics import evaluate, print_metrics
from trainer import Trainer


# ─────────────────────────────────────────────
# Lightweight TF-IDF encoder (no BERT needed)
# ─────────────────────────────────────────────
class TFIDFEncoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32):
        super().__init__()
        self.proj = nn.Linear(vocab_size, embed_dim)

    def forward(self, tfidf_matrix: torch.Tensor) -> torch.Tensor:
        return self.proj(tfidf_matrix)   # [N, embed_dim]


# ─────────────────────────────────────────────
# Minimal GAT stack
# ─────────────────────────────────────────────
class SimpleGAT(nn.Module):
    def __init__(self, embed_dim=32, num_layers=3, heads=4):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_ch  = embed_dim * heads if i > 0 else embed_dim
            out_ch = embed_dim
            self.layers.append(
                GATConv(in_ch, out_ch, heads=heads, concat=(i < num_layers-1), dropout=0.1)
            )

    def forward(self, x, edge_index):
        # Handle empty graph
        if edge_index.numel() == 0:
            # Return last linear projection
            return x if x.size(-1) == self.layers[-1].out_channels else \
                   F.relu(nn.Linear(x.size(-1), self.layers[-1].out_channels)(x))
        for layer in self.layers:
            x = F.elu(layer(x, edge_index))
        return x


# ─────────────────────────────────────────────
# Minimal MACL-IRFL (no CodeBERT)
# ─────────────────────────────────────────────
class LightMACL(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.encoder = TFIDFEncoder(vocab_size, embed_dim)
        self.gat_rr  = SimpleGAT(embed_dim)
        self.gat_rc  = SimpleGAT(embed_dim)
        self.gat_cc  = SimpleGAT(embed_dim)
        self.mlp_p   = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim))
        self.mlp_q   = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim))

    def info_nce(self, zp, zq):
        zp = F.normalize(zp, dim=-1)
        zq = F.normalize(zq, dim=-1)
        logits = torch.mm(zp, zq.T) / self.temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

    def forward(self, tfidf, edge_rr, edge_rc, edge_cc, report_idx, file_idx, fl_labels):
        h0 = self.encoder(tfidf)
        h_rr = self.gat_rr(h0, edge_rr)
        h_rc = self.gat_rc(h0, edge_rc)
        h_cc = self.gat_cc(h0, edge_cc)

        h_rr_r = h_rr[report_idx]
        h_rc_r = h_rc[report_idx]
        h_rc_f = h_rc[file_idx]

        zp = self.mlp_p(h_rr_r)
        zq = self.mlp_q(h_rc_r)
        loss_acl = self.info_nce(zp, zq)

        scores = torch.mm(h_rc_r, h_rc_f.T)
        loss_fl = F.binary_cross_entropy_with_logits(scores, fl_labels.float())

        return loss_acl + loss_fl, scores


# ─────────────────────────────────────────────
# Quick train/eval loop
# ─────────────────────────────────────────────
def run(csv_path, epochs=30, embed_dim=32, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cpu")

    df = load_tom_cat(csv_path)
    r2i, f2i, rids, fpaths = build_node_maps(df)
    edge_rr, edge_rc, edge_cc = build_edges(df, r2i, f2i)
    label_mat = build_label_matrix(df, rids, fpaths)

    # TF-IDF features for all nodes
    r_text_map = df.drop_duplicates("report_id").set_index("report_id")["report_text"].to_dict()
    f_text_map = df.drop_duplicates("file_path").set_index("file_path")["file_text"].to_dict()
    texts = [str(r_text_map.get(r, "")) for r in rids] + \
            [str(f_text_map.get(f, "")) for f in fpaths]

    vec = TfidfVectorizer(max_features=2000, sublinear_tf=True)
    X   = torch.tensor(vec.fit_transform(texts).toarray(), dtype=torch.float).to(device)

    n_reports = len(rids)
    n_files   = len(fpaths)
    report_idx = torch.arange(n_reports).to(device)
    file_idx   = torch.arange(n_reports, n_reports + n_files).to(device)
    label_mat  = label_mat.to(device)
    edge_rr    = edge_rr.to(device)
    edge_rc    = edge_rc.to(device)
    edge_cc    = edge_cc.to(device)

    # Train / val / test split
    from sklearn.model_selection import train_test_split
    all_idx = list(range(n_reports))
    train_idx, test_idx = train_test_split(all_idx, test_size=0.2, random_state=seed)
    train_idx, val_idx  = train_test_split(train_idx, test_size=0.1, random_state=seed)
    train_t = torch.tensor(train_idx)
    val_t   = torch.tensor(val_idx)
    test_t  = torch.tensor(test_idx)

    model = LightMACL(vocab_size=X.size(1), embed_dim=embed_dim).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)

    best_mrr, best_state = -1, None
    print(f"\nTraining LightMACL (no CodeBERT) for {epochs} epochs...\n")

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss, _ = model(X, edge_rr, edge_rc, edge_cc, report_idx, file_idx, label_mat)
        loss.backward()
        opt.step()

        if ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                _, val_scores = model(X, edge_rr, edge_rc, edge_cc, report_idx, file_idx, label_mat)
            val_scores_sub = val_scores[val_t]
            val_labels_sub = label_mat[val_t]
            m = evaluate(val_scores_sub.cpu(), val_labels_sub.cpu())
            print(f"Ep {ep:3d} | Loss {loss.item():.4f} | Val MRR {m['mrr']:.4f} Hit@10 {m['hit@10']:.4f}")
            if m["mrr"] > best_mrr:
                best_mrr   = m["mrr"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Test
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        _, test_scores = model(X, edge_rr, edge_rc, edge_cc, report_idx, file_idx, label_mat)
    test_metrics = evaluate(test_scores[test_t].cpu(), label_mat[test_t].cpu())
    print("\n══ Test Results ══")
    print_metrics(test_metrics, "Test")
    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",    type=str, default="tom_cat.csv")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    run(args.csv, epochs=args.epochs)
