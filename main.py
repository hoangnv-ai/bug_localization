"""
Main entry point for MACL-IRFL Bug Localization.

Usage:
    python main.py --csv tom_cat.csv --epochs 50
    python main.py --csv tom_cat.csv --mode test --checkpoint checkpoints/best_model.pt
"""

import argparse
import torch
from transformers import AutoTokenizer

from dataset import build_dataset
from model   import MACL_IRFL
from trainer import Trainer


# ─────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser(description="MACL-IRFL Bug Localization")
    p.add_argument("--csv",          type=str,   default="tom_cat.csv",          help="Path to tom_cat.csv")
    p.add_argument("--model_name",   type=str,   default="microsoft/codebert-base")
    p.add_argument("--embed_dim",    type=int,   default=32)
    p.add_argument("--gat_layers",   type=int,   default=3)
    p.add_argument("--gat_heads",    type=int,   default=4)
    p.add_argument("--dropout",      type=float, default=0.1)
    p.add_argument("--temperature",  type=float, default=0.07)
    p.add_argument("--max_length",   type=int,   default=128)
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--bert_lr",      type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience",     type=int,   default=10)
    p.add_argument("--test_size",    type=float, default=0.2)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--save_dir",     type=str,   default="checkpoints")
    p.add_argument("--mode",         type=str,   default="train", choices=["train", "test"])
    p.add_argument("--checkpoint",   type=str,   default=None,    help="Path to .pt checkpoint for test mode")
    p.add_argument("--no_bert",      action="store_true",          help="Use random encoder (no CodeBERT download)")
    return p.parse_args()


# ─────────────────────────────────────────────
def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Config] Device: {device}")
    print(f"[Config] CSV: {args.csv}")

    # ── Tokeniser ──────────────────────────
    print(f"[Init] Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # ── Dataset ────────────────────────────
    train_ds, val_ds, test_ds, meta = build_dataset(
        csv_path   = args.csv,
        tokenizer  = tokenizer,
        max_length = args.max_length,
        test_size  = args.test_size,
        seed       = args.seed,
    )

    # ── Model ──────────────────────────────
    model = MACL_IRFL(
        embed_dim    = args.embed_dim,
        num_gat_layers = args.gat_layers,
        gat_heads    = args.gat_heads,
        dropout      = args.dropout,
        temperature  = args.temperature,
        model_name   = args.model_name,
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Trainable parameters: {total_params:,}")

    # ── Trainer ────────────────────────────
    trainer = Trainer(
        model             = model,
        meta              = meta,
        train_report_idx  = train_ds.report_indices,
        val_report_idx    = val_ds.report_indices,
        test_report_idx   = test_ds.report_indices,
        device            = device,
        lr                = args.lr,
        bert_lr           = args.bert_lr,
        weight_decay      = args.weight_decay,
        save_dir          = args.save_dir,
        patience          = args.patience,
    )

    if args.mode == "train":
        trainer.train(epochs=args.epochs)
        trainer.test(checkpoint=f"{args.save_dir}/best_model.pt")

    elif args.mode == "test":
        assert args.checkpoint, "--checkpoint is required for test mode"
        trainer.test(checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
