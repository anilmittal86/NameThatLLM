#!/usr/bin/env python
"""
CPU Validation for Pure Content-Word Prompt Clustering & Damped Cluster Repulsion
==================================================================================
Auto-discovers local train.csv (2,699 rows, 150 prompts) or accepts --train-path,
masks prompt_id during clustering, and sweeps 5 TF-IDF settings across 7 hierarchical
thresholds with max_cluster_size=18.

Also sweeps cluster_repulsion_strength on cached OOF predictions (--oof-npz or
auto-discovered stage2_oof_predictions.npz under local_reports/ or local_data/) across
predicted clusters (by config & threshold) vs. oracle prompt_id with/without Sinkhorn.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from namethatllm.config import K, LAB2I, LABELS, align_cols, softmax
from namethatllm.postprocess import apply_cluster_uniqueness_repulsion, damped_sinkhorn
from namethatllm.wpca_gaussian import compute_topic_distance_matrix, split_oversized_clusters_dist


TFIDF_CONFIGS: Tuple[Tuple[str, Dict[str, object]], ...] = (
    ("unigram_full", {"ngram_range": (1, 1), "max_df": 1.0, "min_df": 1}),
    ("unigram_df15", {"ngram_range": (1, 1), "max_df": 0.15, "min_df": 2}),
    ("unigram_df08", {"ngram_range": (1, 1), "max_df": 0.08, "min_df": 2}),
    ("bigram_df15", {"ngram_range": (1, 2), "max_df": 0.15, "min_df": 2}),
    ("bigram_df08", {"ngram_range": (1, 2), "max_df": 0.08, "min_df": 2}),
)
THRESHOLDS: Tuple[float, ...] = (0.65, 0.72, 0.78, 0.82, 0.85, 0.90, 0.94)
REPULSION_STRENGTHS: Tuple[float, ...] = (0.0, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50)
REPULSION_THRESHOLDS: Tuple[float, ...] = (0.72, 0.78, 0.82, 0.85, 0.90)


def auto_discover_train_path(cli_path: Path | None = None) -> Path:
    if cli_path is not None:
        return Path(cli_path)
    candidates = [
        REPO_ROOT / "local_data" / "train.csv",
        REPO_ROOT / "train.csv",
        Path("/kaggle/input/name-that-llm/train.csv"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    for hit in REPO_ROOT.rglob("train.csv"):
        return hit
    raise FileNotFoundError("Could not auto-discover train.csv; pass --train-path explicitly.")


def auto_discover_oof_npz(cli_path: Path | None = None) -> Path | None:
    if cli_path is not None:
        p = Path(cli_path)
        return p if p.is_file() else None
    for base in (REPO_ROOT / "local_reports", REPO_ROOT / "local_data"):
        if base.exists():
            hits = sorted(base.rglob("stage2_oof_predictions.npz"))
            if hits:
                return hits[-1]
    return None


def build_clusters_from_distance(
    D_mat: np.ndarray,
    thresholds: Tuple[float, ...] = THRESHOLDS,
    max_cluster_size: int = 18,
) -> Dict[float, np.ndarray]:
    """Build multi-resolution hierarchical average-linkage clusters with size capping."""
    n = D_mat.shape[0]
    if n < 2:
        return {t: np.ones(max(n, 1), dtype=int) for t in thresholds}
    cond_d = squareform(D_mat, checks=False)
    Z_link = linkage(cond_d, method="average")
    return {
        t: split_oversized_clusters_dist(
            D_mat,
            fcluster(Z_link, t=t, criterion="distance"),
            max_cluster_size=int(max_cluster_size),
        )
        for t in thresholds
    }


def evaluate_clustering_metrics(
    groups: np.ndarray,
    true_prompts: np.ndarray,
) -> Dict[str, float]:
    """Compute cluster counts, coverage (3..18 and 4..18), weighted purity, and ARI."""
    n = len(groups)
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    n_clusters = int(len(counts))
    row_sz = counts[inv]
    singleton_pct = 100.0 * float(np.mean(row_sz == 1))
    cov_3_18_pct = 100.0 * float(np.mean((row_sz >= 3) & (row_sz <= 18)))
    cov_4_18_pct = 100.0 * float(np.mean((row_sz >= 4) & (row_sz <= 18)))

    correct_all = 0
    correct_ge2 = 0
    total_ge2 = 0
    _, prompt_int = np.unique(true_prompts, return_inverse=True)
    for c_idx, c_sz in enumerate(counts):
        members = prompt_int[inv == c_idx]
        top_cnt = int(np.bincount(members).max())
        correct_all += top_cnt
        if c_sz >= 2:
            correct_ge2 += top_cnt
            total_ge2 += int(c_sz)

    purity_all = 100.0 * float(correct_all) / max(1, n)
    purity_ge2 = 100.0 * float(correct_ge2) / max(1, total_ge2) if total_ge2 > 0 else 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ari = float(adjusted_rand_score(prompt_int, inv))
    return {
        "n_clusters": n_clusters,
        "singleton_pct": singleton_pct,
        "cov_3_18_pct": cov_3_18_pct,
        "cov_4_18_pct": cov_4_18_pct,
        "purity_ge2": purity_ge2,
        "purity_all": purity_all,
        "ari": ari,
    }


def _extract_oof_arrays(
    oof_path: Path,
    df_train: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Load OOF probabilities, y_true, aligned texts, and prompt_ids from an .npz file."""
    with np.load(str(oof_path), allow_pickle=True) as z:
        keys = set(z.files)
        classes = [str(x) for x in z["classes"].tolist()] if "classes" in keys else list(LABELS)

        if "oof_blend_lp" in keys:
            arr = np.asarray(z["oof_blend_lp"], dtype=np.float64)
            is_probs = False
        elif "oof_plain_lp" in keys:
            arr = np.asarray(z["oof_plain_lp"], dtype=np.float64)
            is_probs = False
        elif "oof_probs" in keys or "probs" in keys or "P_mix" in keys or "oof_sink_probs" in keys:
            pkey = next(k for k in ("oof_probs", "probs", "P_mix", "oof_sink_probs") if k in keys)
            arr = np.asarray(z[pkey], dtype=np.float64)
            is_probs = True
        elif "logits" in keys or "log_probs" in keys or "logits_plain" in keys:
            lkey = next(k for k in ("logits", "log_probs", "logits_plain") if k in keys)
            arr = np.asarray(z[lkey], dtype=np.float64)
            is_probs = False
        else:
            raise ValueError(f"Unsupported OOF npz keys {sorted(keys)} in {oof_path}")

        if len(classes) == K and set(classes) == set(LABELS) and classes != list(LABELS):
            arr = align_cols(arr, classes)

        if is_probs:
            P0 = np.clip(arr, 1e-12, 1.0)
            P0 /= np.maximum(P0.sum(axis=1, keepdims=True), 1e-12)
        else:
            P0 = softmax(arr, axis=1)

        y_raw = z["y_true"] if "y_true" in keys else (z["y"] if "y" in keys else z["labels"])
        y_arr = np.asarray(y_raw)
        if y_arr.dtype.kind in ("U", "S", "O"):
            y_true = np.array([LAB2I[str(m)] for m in y_arr], dtype=int)
        else:
            y_true = y_arr.astype(int)
            if classes != list(LABELS) and set(classes) == set(LABELS):
                y_true = np.array([LAB2I[classes[int(idx)]] for idx in y_true], dtype=int)

        oof_prompts = z["prompts"] if "prompts" in keys else None

    if len(P0) == len(df_train):
        texts = df_train["text"].fillna("").astype(str).tolist()
        prompts = df_train["prompt_id"].values
        return P0, y_true, texts, prompts

    if oof_prompts is not None:
        df_y = np.array([LAB2I[str(m)] for m in df_train["model"]], dtype=int)
        lookup: Dict[Tuple[str, int], str] = {}
        for row_text, p_val, y_val in zip(
            df_train["text"].fillna("").astype(str),
            df_train["prompt_id"].astype(str),
            df_y,
        ):
            lookup.setdefault((p_val, int(y_val)), row_text)
        matched_texts: List[str] = []
        keep_idx: List[int] = []
        for idx, (p_val, y_val) in enumerate(zip(oof_prompts, y_true)):
            t_hit = lookup.get((str(p_val), int(y_val)))
            if t_hit is not None:
                keep_idx.append(idx)
                matched_texts.append(t_hit)
        if len(keep_idx) >= 50:
            sel = np.asarray(keep_idx, dtype=int)
            return P0[sel], y_true[sel], matched_texts, np.asarray(oof_prompts)[sel]

    raise ValueError(
        f"OOF length {len(P0)} could not be aligned with train.csv ({len(df_train)} rows)."
    )


def run_validation(
    train_csv: Path,
    max_cluster_size: int = 18,
    oof_npz: Path | None = None,
) -> None:
    df_train = pd.read_csv(train_csv)
    texts = df_train["text"].fillna("").astype(str).tolist()
    prompt_ids = df_train["prompt_id"].values
    n_prompts = int(df_train["prompt_id"].nunique())

    print(
        f"Loaded {train_csv} ({len(df_train)} rows, {n_prompts} unique prompts; "
        f"prompt_id MASKED during clustering, max_cluster_size={max_cluster_size})\n"
    )

    header = (
        f"{'Config':<14} | {'Thr':>4} | {'Clusters':>8} | {'Sing%':>6} | "
        f"{'Cov(3..18)':>10} | {'Cov(4..18)':>10} | {'Pur(>=2)%':>9} | {'Pur(All)%':>9} | {'ARI':>7}"
    )
    print(header)
    print("-" * len(header))

    dist_cache: Dict[str, np.ndarray] = {}
    best_winner = None  # (ari, cov_4_18, purity_ge2, cfg_name, thr)
    for cfg_name, kw in TFIDF_CONFIGS:
        D = compute_topic_distance_matrix(texts, **kw)  # type: ignore[arg-type]
        dist_cache[cfg_name] = D
        groups_map = build_clusters_from_distance(D, THRESHOLDS, max_cluster_size=max_cluster_size)
        for thr in THRESHOLDS:
            m = evaluate_clustering_metrics(groups_map[thr], prompt_ids)
            print(
                f"{cfg_name:<14} | {thr:>4.2f} | {m['n_clusters']:>8d} | {m['singleton_pct']:>5.1f}% | "
                f"{m['cov_3_18_pct']:>9.2f}% | {m['cov_4_18_pct']:>9.2f}% | {m['purity_ge2']:>8.2f}% | "
                f"{m['purity_all']:>8.2f}% | {m['ari']:>7.4f}"
            )
            if m["purity_ge2"] >= 88.0:
                score = (m["ari"], m["cov_4_18_pct"], m["purity_ge2"])
                if best_winner is None or score > best_winner[:3]:
                    best_winner = (m["ari"], m["cov_4_18_pct"], m["purity_ge2"], cfg_name, thr)
        print("-" * len(header))

    if best_winner is not None:
        print(
            f"\nTop clustering winner (Pur>=88%, max ARI/Cov4..18): config={best_winner[3]}, "
            f"thr={best_winner[4]:.2f}, ARI={best_winner[0]:.4f}, Cov(4..18)={best_winner[1]:.2f}%, Pur(>=2)={best_winner[2]:.2f}%"
        )

    if oof_npz is None:
        print("\n[Note] No OOF .npz found/provided; skipping cluster_repulsion_strength sweep.")
        return

    print(f"\nEvaluating cluster uniqueness repulsion sweep on {oof_npz} ...")
    P0, y_oof, texts_oof, oracle_prompts = _extract_oof_arrays(oof_npz, df_train)
    base_nosink = float(balanced_accuracy_score(y_oof, P0.argmax(axis=1)))
    P0_sink = damped_sinkhorn(P0, alpha=0.50, iters=100)
    base_sink = float(balanced_accuracy_score(y_oof, P0_sink.argmax(axis=1)))
    print(f"OOF N={len(P0)} | Baseline Raw BAcc={base_nosink:.4f}, DampedSinkhorn(alpha=0.50)={base_sink:.4f}\n")

    winner_cfg_name = best_winner[3] if best_winner is not None else "unigram_df15"
    winner_kw = dict(TFIDF_CONFIGS)[winner_cfg_name]
    D_oof = compute_topic_distance_matrix(texts_oof, **winner_kw)  # type: ignore[arg-type]
    groups_oof = build_clusters_from_distance(D_oof, REPULSION_THRESHOLDS, max_cluster_size=max_cluster_size)

    _, oracle_int = np.unique(oracle_prompts, return_inverse=True)
    rep_sets: List[Tuple[str, np.ndarray]] = [("oracle_prompt_id", oracle_int + 1)] + [
        (f"{winner_cfg_name}@{thr:.2f}", groups_oof[thr]) for thr in REPULSION_THRESHOLDS
    ]

    rep_header = (
        f"{'ClusterSource':<20} | {'Strength':>8} | {'NoSink BAcc':>11} | {'Delta Raw':>9} | "
        f"{'+Sink(0.50) BAcc':>16} | {'Delta Sink':>10}"
    )
    print(rep_header)
    print("-" * len(rep_header))
    for src_name, g_arr in rep_sets:
        for strength in REPULSION_STRENGTHS:
            P_rep = apply_cluster_uniqueness_repulsion(
                P0,
                groups=g_arr,
                strength=strength,
                iters=6,
                damping=0.5,
                min_cluster_size=3,
                max_cluster_size=max_cluster_size,
            )
            P_rep_sink = damped_sinkhorn(P_rep, alpha=0.50, iters=100)
            b_raw = float(balanced_accuracy_score(y_oof, P_rep.argmax(axis=1)))
            b_sk = float(balanced_accuracy_score(y_oof, P_rep_sink.argmax(axis=1)))
            print(
                f"{src_name:<20} | {strength:>8.2f} | {b_raw:>11.4f} | {b_raw - base_nosink:>+9.4f} | "
                f"{b_sk:>16.4f} | {b_sk - base_sink:>+10.4f}"
            )
        print("-" * len(rep_header))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate test-time prompt clustering on masked train.csv.")
    parser.add_argument("--train-path", "--train-csv", dest="train_path", type=Path, default=None)
    parser.add_argument("--max-cluster-size", type=int, default=18)
    parser.add_argument("--oof-npz", type=Path, default=None)
    args = parser.parse_args()
    train_csv = auto_discover_train_path(args.train_path)
    oof_npz = auto_discover_oof_npz(args.oof_npz)
    run_validation(train_csv, max_cluster_size=args.max_cluster_size, oof_npz=oof_npz)


if __name__ == "__main__":
    main()
