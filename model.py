"""
MACL-IRFL: Multi-view Adaptive Contrastive Learning for IR-based Fault Localization
Architecture:
  1. CodeBERT → Linear Projection (768d → 32d)
  2. Multi-View GNN (GAT): Report-Report, Report-Code, Code-Code views
  3. Joint Learning: ACL Branch (InfoNCE) + FL Branch (Inner Product)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from transformers import AutoModel


# ─────────────────────────────────────────────
# 1. Feature Extractor: CodeBERT + Projection
# ─────────────────────────────────────────────
class CodeBERTEncoder(nn.Module):
    """
    Encodes raw text (bug reports / source code) via CodeBERT,
    then projects 768-d CLS token → embed_dim (32-d).
    """
    def __init__(self, embed_dim: int = 32, model_name: str = "microsoft/codebert-base"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.projection = nn.Linear(768, embed_dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids      : [N, seq_len]
            attention_mask : [N, seq_len]
        Returns:
            h : [N, embed_dim]
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_vec = outputs.last_hidden_state[:, 0, :]   # [N, 768]
        h = self.projection(cls_vec)                    # [N, 32]
        return h


# ─────────────────────────────────────────────
# 2. Multi-View GAT
# ─────────────────────────────────────────────
class MultiViewGAT(nn.Module):
    """
    Three independent GAT encoders, one per graph view:
      - Report-Report  (RR)
      - Report-Code    (RC)
      - Code-Code      (CC)
    Each GAT stacks `num_layers` GATConv layers.
    """
    def __init__(self, embed_dim: int = 32, num_layers: int = 3, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_layers = num_layers

        def build_gat():
            layers = nn.ModuleList()
            for i in range(num_layers):
                in_ch  = embed_dim * heads if i > 0 else embed_dim
                out_ch = embed_dim
                layers.append(
                    GATConv(in_ch, out_ch, heads=heads, dropout=dropout, concat=(i < num_layers - 1))
                )
            return layers

        self.gat_rr = build_gat()   # Report-Report view
        self.gat_rc = build_gat()   # Report-Code view  (shared encoder for both node types)
        self.gat_cc = build_gat()   # Code-Code view

    def _forward_gat(self, gat_layers, x, edge_index):
        for layer in gat_layers:
            x = layer(x, edge_index)
            x = F.elu(x)
        return x  # [N, embed_dim]

    def forward(self, h0, edge_rr, edge_rc, edge_cc):
        """
        Args:
            h0       : [N_total, embed_dim]  initial node embeddings (reports + code files)
            edge_rr  : [2, E_rr]  edges between similar bug reports
            edge_rc  : [2, E_rc]  edges between bug reports and fixed files
            edge_cc  : [2, E_cc]  edges between co-changed / co-fixed files

        Returns:
            h_rr : [N_report, embed_dim]
            h_rc : [N_total,  embed_dim]   (reports and code share RC graph)
            h_cc : [N_file,   embed_dim]
        """
        h_rr = self._forward_gat(self.gat_rr, h0, edge_rr)
        h_rc = self._forward_gat(self.gat_rc, h0, edge_rc)
        h_cc = self._forward_gat(self.gat_cc, h0, edge_cc)
        return h_rr, h_rc, h_cc


# ─────────────────────────────────────────────
# 3. ACL Branch: MLP Mappers for Contrastive Alignment
# ─────────────────────────────────────────────
class MLPMapper(nn.Module):
    """
    Maps a node embedding to the shared contrastive space:
    Linear → ReLU → Linear
    """
    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────
# 4. Full MACL-IRFL Model
# ─────────────────────────────────────────────
class MACL_IRFL(nn.Module):
    def __init__(
        self,
        embed_dim: int = 32,
        num_gat_layers: int = 3,
        gat_heads: int = 4,
        dropout: float = 0.1,
        temperature: float = 0.07,
        model_name: str = "microsoft/codebert-base",
    ):
        super().__init__()
        self.embed_dim   = embed_dim
        self.temperature = temperature

        # Feature extraction
        self.encoder = CodeBERTEncoder(embed_dim=embed_dim, model_name=model_name)

        # Multi-view GNN
        self.gnn = MultiViewGAT(embed_dim=embed_dim, num_layers=num_gat_layers, heads=gat_heads, dropout=dropout)

        # ACL branch: two MLP mappers (P for RR-view, Q for RC-view)
        self.mlp_p = MLPMapper(embed_dim)
        self.mlp_q = MLPMapper(embed_dim)

    # ── Losses ──────────────────────────────

    def info_nce_loss(self, z_p: torch.Tensor, z_q: torch.Tensor) -> torch.Tensor:
        """
        InfoNCE / NT-Xent contrastive loss between RR-view and RC-view report embeddings.
        Args:
            z_p : [B, D]  embeddings from RR-view mapper
            z_q : [B, D]  embeddings from RC-view mapper
        """
        z_p = F.normalize(z_p, dim=-1)
        z_q = F.normalize(z_q, dim=-1)
        logits = torch.mm(z_p, z_q.T) / self.temperature   # [B, B]
        labels = torch.arange(logits.size(0), device=logits.device)
        loss = F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
        return loss / 2

    def fl_loss(
        self,
        h_report: torch.Tensor,   # [B, D]  report embeddings from RC-view
        h_code: torch.Tensor,     # [M, D]  all file embeddings from RC-view
        labels: torch.Tensor,     # [B, M]  binary matrix; 1 = file is buggy for that report
    ) -> torch.Tensor:
        """
        Fault Localization loss: inner-product ranking with binary cross-entropy.
        """
        scores = torch.mm(h_report, h_code.T)   # [B, M]
        return F.binary_cross_entropy_with_logits(scores, labels.float())

    # ── Forward ─────────────────────────────

    def forward(
        self,
        input_ids:      torch.Tensor,   # [N, seq_len]
        attention_mask: torch.Tensor,   # [N, seq_len]
        edge_rr:        torch.Tensor,   # [2, E_rr]
        edge_rc:        torch.Tensor,   # [2, E_rc]
        edge_cc:        torch.Tensor,   # [2, E_cc]
        report_idx:     torch.Tensor,   # [N_report] indices of report nodes in h0
        code_idx:       torch.Tensor,   # [N_file]   indices of code-file nodes in h0
        fl_labels:      torch.Tensor,   # [N_report, N_file]  ground truth
    ):
        # ── Step 1: Initial embeddings ──────
        h0 = self.encoder(input_ids, attention_mask)   # [N, 32]

        # ── Step 2: Multi-view GNN ──────────
        h_rr, h_rc, h_cc = self.gnn(h0, edge_rr, edge_rc, edge_cc)

        # Split RC embeddings into reports vs code
        h_rc_report = h_rc[report_idx]   # [N_report, 32]
        h_rc_code   = h_rc[code_idx]     # [N_file,   32]
        h_rr_report = h_rr[report_idx]   # [N_report, 32]

        # ── Step 3: ACL branch ───────────────
        z_p = self.mlp_p(h_rr_report)   # [N_report, 32]
        z_q = self.mlp_q(h_rc_report)   # [N_report, 32]
        loss_acl = self.info_nce_loss(z_p, z_q)

        # ── Step 4: FL branch ────────────────
        loss_fl = self.fl_loss(h_rc_report, h_rc_code, fl_labels)

        total_loss = loss_fl + loss_acl

        # ── Scores for ranking (inference) ──
        scores = torch.mm(h_rc_report, h_rc_code.T)   # [N_report, N_file]

        return {
            "loss":      total_loss,
            "loss_acl":  loss_acl,
            "loss_fl":   loss_fl,
            "scores":    scores,       # higher = more likely buggy
        }

    @torch.no_grad()
    def predict(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        edge_rr:        torch.Tensor,
        edge_rc:        torch.Tensor,
        edge_cc:        torch.Tensor,
        report_idx:     torch.Tensor,
        code_idx:       torch.Tensor,
    ) -> torch.Tensor:
        """
        Inference: returns ranked file scores per report.
        Returns:
            scores : [N_report, N_file]  (not softmax-ed; use argsort for ranking)
        """
        h0 = self.encoder(input_ids, attention_mask)
        _, h_rc, _ = self.gnn(h0, edge_rr, edge_rc, edge_cc)
        h_rc_report = h_rc[report_idx]
        h_rc_code   = h_rc[code_idx]
        scores = torch.mm(h_rc_report, h_rc_code.T)
        return scores
