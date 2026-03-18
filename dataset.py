"""
Data loading and graph construction for MACL-IRFL.

Expected tom_cat.csv columns (flexible — auto-detected):
    report_id   : unique bug report ID
    report_text : natural language bug description
    file_path   : source file path (one row per <report, file> pair)
    label       : 1 = buggy file, 0 = not buggy
    [optional] file_content : raw source code of the file

If file_content is absent, file_path is used as a proxy text.
"""

import os
import ast
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from typing import Dict, List, Tuple, Optional

# ─────────────────────────────────────────────
# Utility: safe column detection
# ─────────────────────────────────────────────

REPORT_ID_CANDIDATES   = ["report_id", "bug_id", "id", "issue_id"]
REPORT_TEXT_CANDIDATES = ["report_text", "bug_report", "description", "summary", "title"]
FILE_PATH_CANDIDATES   = ["file_path", "file", "source_file", "filename", "changed_file"]
LABEL_CANDIDATES       = ["label", "is_buggy", "buggy", "target", "fixed"]
FILE_CODE_CANDIDATES   = ["file_content", "code", "source_code", "content"]


def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    # fuzzy
    for col in df.columns:
        for c in candidates:
            if c in col.lower():
                return col
    return None


# ─────────────────────────────────────────────
# 1. Raw data loading
# ─────────────────────────────────────────────

def load_tom_cat(csv_path: str) -> pd.DataFrame:
    """
    Load tom_cat.csv and normalise to standard columns:
        report_id | report_text | file_path | label | file_text
    """
    df = pd.read_csv(csv_path)
    print(f"[Data] Loaded {len(df)} rows, columns: {list(df.columns)}")

    rename = {}

    rid  = _find_col(df, REPORT_ID_CANDIDATES)
    rtxt = _find_col(df, REPORT_TEXT_CANDIDATES)
    fp   = _find_col(df, FILE_PATH_CANDIDATES)
    lbl  = _find_col(df, LABEL_CANDIDATES)
    fcode= _find_col(df, FILE_CODE_CANDIDATES)

    assert rid  is not None, f"Cannot find report_id column. Available: {list(df.columns)}"
    assert rtxt is not None, f"Cannot find report_text column. Available: {list(df.columns)}"
    assert fp   is not None, f"Cannot find file_path column. Available: {list(df.columns)}"
    assert lbl  is not None, f"Cannot find label column. Available: {list(df.columns)}"

    rename[rid]  = "report_id"
    rename[rtxt] = "report_text"
    rename[fp]   = "file_path"
    rename[lbl]  = "label"
    if fcode:
        rename[fcode] = "file_text"

    df = df.rename(columns=rename)
    df["label"] = df["label"].astype(int)

    # If no source code column, use file_path as proxy text
    if "file_text" not in df.columns:
        df["file_text"] = df["file_path"].fillna("")
        print("[Data] No file_content column found; using file_path as code proxy text.")

    df["report_text"] = df["report_text"].fillna("").astype(str)
    df["file_text"]   = df["file_text"].fillna("").astype(str)
    df["report_id"]   = df["report_id"].astype(str)
    df["file_path"]   = df["file_path"].astype(str)

    print(f"[Data] {df['report_id'].nunique()} unique reports, {df['file_path'].nunique()} unique files")
    print(f"[Data] Positive rate: {df['label'].mean():.3f}")
    return df


# ─────────────────────────────────────────────
# 2. Build node index maps
# ─────────────────────────────────────────────

def build_node_maps(df: pd.DataFrame) -> Tuple[Dict, Dict, List[str], List[str]]:
    """
    Returns:
        report_to_idx : {report_id -> global node index}
        file_to_idx   : {file_path -> global node index}
        report_ids    : ordered list of report IDs
        file_paths    : ordered list of file paths
    Node layout: [reports (0..R-1), files (R..R+F-1)]
    """
    report_ids  = df["report_id"].unique().tolist()
    file_paths  = df["file_path"].unique().tolist()
    R = len(report_ids)

    report_to_idx = {r: i     for i, r in enumerate(report_ids)}
    file_to_idx   = {f: R + i for i, f in enumerate(file_paths)}
    return report_to_idx, file_to_idx, report_ids, file_paths


# ─────────────────────────────────────────────
# 3. Build multi-view edges
# ─────────────────────────────────────────────

def build_edges(
    df: pd.DataFrame,
    report_to_idx: Dict,
    file_to_idx:   Dict,
    sim_threshold: float = 0.3,
    tokenizer=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Construct three edge sets:
        edge_rr : Report-Report (text similarity or same component)
        edge_rc : Report-Code   (historical fix links, label=1 rows)
        edge_cc : Code-Code     (co-occurrence in same bug report)

    Returns tensors of shape [2, E_x].
    """

    # ── Report-Code edges (from ground-truth labels) ──
    rc_src, rc_dst = [], []
    for _, row in df[df["label"] == 1].iterrows():
        r_idx = report_to_idx[str(row["report_id"])]
        f_idx = file_to_idx[str(row["file_path"])]
        rc_src.extend([r_idx, f_idx])
        rc_dst.extend([f_idx, r_idx])   # undirected
    edge_rc = torch.tensor([rc_src, rc_dst], dtype=torch.long) if rc_src else torch.zeros(2, 0, dtype=torch.long)

    # ── Code-Code edges (files co-fixed in same report) ──
    cc_src, cc_dst = [], []
    for rid, group in df[df["label"] == 1].groupby("report_id"):
        files = [file_to_idx[f] for f in group["file_path"]]
        for i in range(len(files)):
            for j in range(i + 1, len(files)):
                cc_src.extend([files[i], files[j]])
                cc_dst.extend([files[j], files[i]])
    edge_cc = torch.tensor([cc_src, cc_dst], dtype=torch.long) if cc_src else torch.zeros(2, 0, dtype=torch.long)

    # ── Report-Report edges (shared buggy files as proxy for similarity) ──
    # Two reports are connected if they share at least one common buggy file.
    from collections import defaultdict
    file_to_reports: Dict[str, List[int]] = defaultdict(list)
    for _, row in df[df["label"] == 1].iterrows():
        r_idx = report_to_idx[str(row["report_id"])]
        f_key = str(row["file_path"])
        file_to_reports[f_key].append(r_idx)

    rr_pairs = set()
    for reports in file_to_reports.values():
        for i in range(len(reports)):
            for j in range(i + 1, len(reports)):
                a, b = reports[i], reports[j]
                rr_pairs.add((min(a, b), max(a, b)))

    rr_src = [p[0] for p in rr_pairs] + [p[1] for p in rr_pairs]
    rr_dst = [p[1] for p in rr_pairs] + [p[0] for p in rr_pairs]
    edge_rr = torch.tensor([rr_src, rr_dst], dtype=torch.long) if rr_src else torch.zeros(2, 0, dtype=torch.long)

    print(f"[Edges] RR: {edge_rr.shape[1]}, RC: {edge_rc.shape[1]}, CC: {edge_cc.shape[1]}")
    return edge_rr, edge_rc, edge_cc


# ─────────────────────────────────────────────
# 4. Tokenise all nodes
# ─────────────────────────────────────────────

def tokenise_nodes(
    report_ids:    List[str],
    file_paths:    List[str],
    df:            pd.DataFrame,
    tokenizer,
    max_length:    int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Tokenises every node (report + file) in global order.
    Returns:
        input_ids      : [N_total, max_length]
        attention_mask : [N_total, max_length]
    """
    # Build text lookup
    report_text_map = df.drop_duplicates("report_id").set_index("report_id")["report_text"].to_dict()
    file_text_map   = df.drop_duplicates("file_path").set_index("file_path")["file_text"].to_dict()

    texts = (
        [str(report_text_map.get(r, "")) for r in report_ids] +
        [str(file_text_map.get(f, ""))   for f in file_paths]
    )

    enc = tokenizer(
        texts,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    print(f"[Tokenise] {len(texts)} nodes tokenised (seq_len={max_length})")
    return enc["input_ids"], enc["attention_mask"]


# ─────────────────────────────────────────────
# 5. Build FL label matrix
# ─────────────────────────────────────────────

def build_label_matrix(
    df:            pd.DataFrame,
    report_ids:    List[str],
    file_paths:    List[str],
) -> torch.Tensor:
    """
    Returns binary matrix [N_report, N_file].
    """
    r_idx_map = {r: i for i, r in enumerate(report_ids)}
    f_idx_map = {f: i for i, f in enumerate(file_paths)}

    mat = torch.zeros(len(report_ids), len(file_paths), dtype=torch.float)
    for _, row in df[df["label"] == 1].iterrows():
        ri = r_idx_map.get(str(row["report_id"]))
        fi = f_idx_map.get(str(row["file_path"]))
        if ri is not None and fi is not None:
            mat[ri, fi] = 1.0
    return mat


# ─────────────────────────────────────────────
# 6. Dataset wrapper (for train/val split)
# ─────────────────────────────────────────────

class BugLocDataset(Dataset):
    """
    One sample = one bug report (with all candidate files).
    """
    def __init__(
        self,
        report_indices: List[int],
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        label_matrix:  torch.Tensor,
        edge_rr:       torch.Tensor,
        edge_rc:       torch.Tensor,
        edge_cc:       torch.Tensor,
        n_reports:     int,
        n_files:       int,
    ):
        self.report_indices = report_indices
        self.input_ids      = input_ids
        self.attention_mask = attention_mask
        self.label_matrix   = label_matrix
        self.edge_rr        = edge_rr
        self.edge_rc        = edge_rc
        self.edge_cc        = edge_cc
        self.n_reports      = n_reports
        self.n_files        = n_files

    def __len__(self):
        return len(self.report_indices)

    def __getitem__(self, idx):
        return self.report_indices[idx]


# ─────────────────────────────────────────────
# 7. Full pipeline builder
# ─────────────────────────────────────────────

def build_dataset(
    csv_path:   str,
    tokenizer,
    max_length: int = 128,
    test_size:  float = 0.2,
    seed:       int = 42,
):
    df = load_tom_cat(csv_path)

    report_to_idx, file_to_idx, report_ids, file_paths = build_node_maps(df)

    edge_rr, edge_rc, edge_cc = build_edges(df, report_to_idx, file_to_idx)

    input_ids, attention_mask = tokenise_nodes(
        report_ids, file_paths, df, tokenizer, max_length
    )

    label_matrix = build_label_matrix(df, report_ids, file_paths)

    n_reports = len(report_ids)
    n_files   = len(file_paths)
    all_report_idx = list(range(n_reports))

    train_idx, test_idx = train_test_split(all_report_idx, test_size=test_size, random_state=seed)
    train_idx, val_idx  = train_test_split(train_idx,      test_size=0.1,       random_state=seed)

    common_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        label_matrix=label_matrix,
        edge_rr=edge_rr,
        edge_rc=edge_rc,
        edge_cc=edge_cc,
        n_reports=n_reports,
        n_files=n_files,
    )

    train_ds = BugLocDataset(train_idx, **common_kwargs)
    val_ds   = BugLocDataset(val_idx,   **common_kwargs)
    test_ds  = BugLocDataset(test_idx,  **common_kwargs)

    print(f"[Split] Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)} reports")

    meta = {
        "n_reports":     n_reports,
        "n_files":       n_files,
        "report_ids":    report_ids,
        "file_paths":    file_paths,
        "report_to_idx": report_to_idx,
        "file_to_idx":   file_to_idx,
        "input_ids":     input_ids,
        "attention_mask":attention_mask,
        "label_matrix":  label_matrix,
        "edge_rr":       edge_rr,
        "edge_rc":       edge_rc,
        "edge_cc":       edge_cc,
    }

    return train_ds, val_ds, test_ds, meta
