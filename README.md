# MACL-IRFL: Bug Localization

Implementation of **Multi-view Adaptive Contrastive Learning for IR-based Fault Localization**.

## Kiến trúc

```
Text Input (Bug Report / Source Code)
        │
    CodeBERT  →  Linear Projection  →  h₀ [N, 32]
        │
  ┌─────┼─────┐
  ▼     ▼     ▼
GAT_RR GAT_RC GAT_CC   (Multi-View GNN)
  │     │     │
  │  h_rc_R  h_rc_C   (Report / Code from RC-view)
  │     │
  ▼     ▼
MLP_P  MLP_Q  →  InfoNCE Loss  (ACL branch)
        │
   h_rc_R · h_rc_C  →  BCE Loss  (FL branch)
        │
  Ranked File List
```

## Cài đặt

```bash
pip install -r requirements.txt
# PyTorch Geometric (chọn đúng CUDA version):
pip install torch-geometric
```

## Cấu trúc file CSV

File `tom_cat.csv` cần có các cột (tên linh hoạt, tự động detect):

| Cột | Tên thay thế | Mô tả |
|-----|-------------|-------|
| `report_id` | `bug_id`, `id`, `issue_id` | ID của bug report |
| `report_text` | `bug_report`, `description`, `summary` | Nội dung bug report |
| `file_path` | `file`, `source_file`, `filename` | Đường dẫn file nguồn |
| `label` | `is_buggy`, `buggy`, `fixed` | 1 = file bị lỗi, 0 = không |
| `file_content` | `code`, `source_code` | (tuỳ chọn) Nội dung source code |

## Chạy nhanh (không cần CodeBERT)

```bash
# Dùng TF-IDF encoder thay CodeBERT — chạy được trên CPU, không cần internet
python demo_no_bert.py --csv tom_cat.csv --epochs 30
```

## Chạy full (CodeBERT)

```bash
# Train
python main.py --csv tom_cat.csv --epochs 100

# Chỉ evaluate
python main.py --csv tom_cat.csv --mode test --checkpoint checkpoints/best_model.pt
```

## Tham số chính

| Tham số | Mặc định | Mô tả |
|---------|---------|-------|
| `--embed_dim` | 32 | Kích thước embedding GNN |
| `--gat_layers` | 3 | Số lớp GAT |
| `--gat_heads` | 4 | Số attention heads |
| `--temperature` | 0.07 | Nhiệt độ InfoNCE |
| `--lr` | 1e-3 | Learning rate (non-BERT) |
| `--bert_lr` | 2e-5 | Learning rate (CodeBERT) |
| `--patience` | 10 | Early stopping patience |

## Metrics

- **Hit@K**: Tỷ lệ report có ít nhất 1 buggy file trong top-K
- **MRR**: Mean Reciprocal Rank
- **MAP**: Mean Average Precision
