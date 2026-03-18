"""
Trainer for MACL-IRFL.
Runs full-graph training (the whole graph is one batch per epoch)
— standard practice for transductive GNN setups.
"""

import os
import time
import torch
import torch.optim as optim
from typing import Dict, Any

from model   import MACL_IRFL
from metrics import evaluate, print_metrics


class Trainer:
    def __init__(
        self,
        model:          MACL_IRFL,
        meta:           Dict[str, Any],
        train_report_idx: list,
        val_report_idx:   list,
        test_report_idx:  list,
        device:         torch.device,
        lr:             float = 1e-3,
        bert_lr:        float = 2e-5,
        weight_decay:   float = 1e-4,
        save_dir:       str   = "checkpoints",
        patience:       int   = 10,
    ):
        self.model   = model.to(device)
        self.device  = device
        self.save_dir = save_dir
        self.patience = patience
        os.makedirs(save_dir, exist_ok=True)

        # Move graph data to device
        self.input_ids      = meta["input_ids"].to(device)
        self.attention_mask = meta["attention_mask"].to(device)
        self.edge_rr        = meta["edge_rr"].to(device)
        self.edge_rc        = meta["edge_rc"].to(device)
        self.edge_cc        = meta["edge_cc"].to(device)
        self.label_matrix   = meta["label_matrix"].to(device)
        self.n_reports      = meta["n_reports"]
        self.n_files        = meta["n_files"]

        self.train_idx = torch.tensor(train_report_idx, dtype=torch.long)
        self.val_idx   = torch.tensor(val_report_idx,   dtype=torch.long)
        self.test_idx  = torch.tensor(test_report_idx,  dtype=torch.long)

        # Report and file indices in global node space
        self.all_report_idx = torch.arange(self.n_reports, dtype=torch.long).to(device)
        self.all_file_idx   = torch.arange(
            self.n_reports, self.n_reports + self.n_files, dtype=torch.long
        ).to(device)

        # Separate LR for BERT params vs rest
        bert_params  = list(model.encoder.bert.parameters())
        other_params = [p for p in model.parameters()
                        if not any(p is b for b in bert_params)]
        self.optimizer = optim.AdamW([
            {"params": bert_params,  "lr": bert_lr},
            {"params": other_params, "lr": lr},
        ], weight_decay=weight_decay)

        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=50)

    # ─────────────────────────────────────────
    def _step(self, report_subset_idx: torch.Tensor, train: bool):
        """Single forward pass over a subset of reports."""
        self.model.train(train)
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            fl_labels = self.label_matrix[report_subset_idx]   # [B, N_file]

            out = self.model(
                input_ids      = self.input_ids,
                attention_mask = self.attention_mask,
                edge_rr        = self.edge_rr,
                edge_rc        = self.edge_rc,
                edge_cc        = self.edge_cc,
                report_idx     = self.all_report_idx,
                code_idx       = self.all_file_idx,
                fl_labels      = self.label_matrix,   # full matrix for loss
            )

            # Subset scores/labels for evaluation
            scores = out["scores"][report_subset_idx]       # [B, N_file]
            labels = fl_labels

        return out["loss"], out["loss_acl"], out["loss_fl"], scores, labels

    # ─────────────────────────────────────────
    def train(self, epochs: int = 100):
        best_mrr     = -1.0
        no_improve   = 0
        train_idx_dev = self.train_idx.to(self.device)
        val_idx_dev   = self.val_idx.to(self.device)

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            # ── Train ──────────────────────────
            loss, loss_acl, loss_fl, _, _ = self._step(train_idx_dev, train=True)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()

            # ── Validate ───────────────────────
            _, _, _, val_scores, val_labels = self._step(val_idx_dev, train=False)
            val_metrics = evaluate(val_scores.cpu(), val_labels.cpu())

            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Loss {loss.item():.4f} (ACL {loss_acl.item():.4f}, FL {loss_fl.item():.4f}) | "
                f"Val MRR {val_metrics['mrr']:.4f} Hit@10 {val_metrics['hit@10']:.4f} | "
                f"{elapsed:.1f}s"
            )

            # ── Early stopping & checkpoint ───
            if val_metrics["mrr"] > best_mrr:
                best_mrr   = val_metrics["mrr"]
                no_improve = 0
                ckpt_path  = os.path.join(self.save_dir, "best_model.pt")
                torch.save(self.model.state_dict(), ckpt_path)
                print(f"  ✓ Saved best model (MRR={best_mrr:.4f})")
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    print(f"  Early stopping at epoch {epoch}.")
                    break

    # ─────────────────────────────────────────
    def test(self, checkpoint: str = None):
        if checkpoint:
            self.model.load_state_dict(torch.load(checkpoint, map_location=self.device))
            print(f"[Test] Loaded checkpoint: {checkpoint}")

        test_idx_dev = self.test_idx.to(self.device)
        _, _, _, scores, labels = self._step(test_idx_dev, train=False)

        metrics = evaluate(scores.cpu(), labels.cpu(), k_list=[1, 5, 10])
        print("\n══ Test Results ══")
        print_metrics(metrics, "Test")
        return metrics
