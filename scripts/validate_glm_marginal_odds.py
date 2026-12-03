#!/usr/bin/env python
"""
CPU Validation: GLM-5.3 / GLM-5.3-Flash Dual-View Marginal Log-Odds Fusion
===========================================================================
Evaluates leak-free 5-fold GroupKFold(prompt_id) GLM-18 and GLM-3 (derived &
dedicated) log-likelihood-ratio fusion on top of Stage-2 train.csv OOF predictions,
including exact token-truncation parity, test-time candidate queue gating, v93
Curly Quote Shield, v93 Damped Cavity Repulsion (bigram_df15 @ 0.85, strength=0.35),
and v93 Damped Sinkhorn (alpha=0.50).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import squareform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from namethatllm.config import K, LAB2I, LABELS, align_cols, log_softmax, softmax
from namethatllm.postprocess import (
    apply_cluster_uniqueness_repulsion,
    apply_unified_handwriting_shield,
    damped_sinkhorn,
)
from namethatllm.wpca_gaussian import compute_topic_distance_matrix, split_oversized_clusters_dist


MAX_TOKENS_LIST: Tuple[int, ...] = (160, 256, 384)
HYBRID_ALPHAS: Tuple[float, ...] = (0.0, 0.20, 0.35, 0.50, 0.70, 1.00)
COVERAGES: Tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.40, 1.00)
C_VALUES: Tuple[float, ...] = (0.02, 0.05, 0.10)

I_53 = LAB2I["glm-5.3"]
I_FL = LAB2I["glm-5.3-flash"]
I_FABLE = LAB2I["claude-fable-5"]
I_KIMI = LAB2I["kimi-k3"]


def _trimmed_mean_10(x: np.ndarray) -> float:
    n = len(x)
    if n == 0:
        return 0.0
    k = int(np.floor(0.10 * n))
    if k <= 0 or 2 * k >= n:
        return float(np.mean(x))
    return float(np.mean(np.sort(x)[k : n - k]))


def _make_ded_clf():
    try:
        from lightgbm import LGBMClassifier

        return "LGBMClassifier", lambda: LGBMClassifier(
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            verbosity=-1,
            n_jobs=2,
        )
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier

        return "HistGradientBoostingClassifier", lambda: HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=5.0,
            random_state=42,
        )


def auto_discover_train_path(cli_path: Optional[Path] = None) -> Path:
    if cli_path is not None:
        return Path(cli_path)
    for cand in (
        REPO_ROOT / "local_data" / "train.csv",
        REPO_ROOT / "train.csv",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("Could not find local_data/train.csv; pass --train-path.")


def auto_discover_oof_npz(cli_path: Optional[Path] = None) -> Path:
    if cli_path is not None:
        p = Path(cli_path)
        if not p.is_file():
            raise FileNotFoundError(f"Specified OOF archive not found: {p}")
        return p
    hits: List[Path] = []
    for base in (REPO_ROOT / "local_reports", REPO_ROOT / "local_data"):
        if base.exists():
            hits.extend(sorted(base.rglob("stage2_oof_predictions.npz")))
    if not hits:
        raise FileNotFoundError("No 2,699-row stage2_oof_predictions.npz found; pass --oof-npz.")
    preferred = [h for h in hits if "s1best_s2frozen" in str(h)]
    return preferred[-1] if preferred else hits[-1]


def load_aligned_oof_logits(oof_path: Path, df_train: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    y_train_canon = np.array([LAB2I[str(m)] for m in df_train["model"]], dtype=int)
    prompts_train = df_train["prompt_id"].values
    with np.load(str(oof_path), allow_pickle=True) as z:
        keys = set(z.files)
        classes = [str(x) for x in z["classes"].tolist()] if "classes" in keys else list(LABELS)
        lp_key = "oof_blend_lp" if "oof_blend_lp" in keys else ("oof_plain_lp" if "oof_plain_lp" in keys else None)
        if lp_key is not None:
            raw_lp = np.asarray(z[lp_key], dtype=np.float64)
        elif "oof_sink_probs" in keys:
            raw_lp = np.log(np.clip(np.asarray(z["oof_sink_probs"], dtype=np.float64), 1e-9, 1.0))
        else:
            raise ValueError(f"Unsupported OOF npz schema {sorted(keys)} in {oof_path}")

        if len(raw_lp) != len(df_train):
            raise ValueError(f"OOF row count {len(raw_lp)} != train.csv rows {len(df_train)}")
        if set(classes) != set(LABELS):
            raise ValueError("OOF classes do not match canonical LABELS.")
        if classes != list(LABELS):
            raw_lp = align_cols(raw_lp, classes)

        if "y_true" in keys:
            y_file = np.asarray(z["y_true"], dtype=int)
            if classes != list(LABELS):
                y_file = np.array([LAB2I[classes[int(idx)]] for idx in y_file], dtype=int)
            if not np.array_equal(y_file, y_train_canon):
                raise ValueError("OOF y_true row ordering does not match train.csv!")
        if "prompts" in keys:
            if not np.array_equal(np.asarray(z["prompts"], dtype=str), df_train["prompt_id"].astype(str).values):
                raise ValueError("OOF prompt_id row ordering does not match train.csv!")

    return log_softmax(raw_lp, axis=1), y_train_canon


def extract_per_token_glm_features(
    glm_dir: Path,
    train_ids: np.ndarray,
    max_tokens: int,
) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    """Extracts 54 per-token & token-aligned contrast features sliced strictly to [:max_tokens]."""
    p53 = glm_dir / "glm53_prefix_scores.npz"
    pfl = glm_dir / "glm53flash_prefix_scores.npz"
    if not (p53.is_file() and pfl.is_file()):
        raise FileNotFoundError(f"Per-token prefix NPZ files missing in {glm_dir}")

    with np.load(str(p53), allow_pickle=True) as z53, np.load(str(pfl), allow_pickle=True) as zfl:
        ids_53 = z53["ids"].astype(str)
        ids_fl = zfl["ids"].astype(str)
        sc_53 = z53["scores"]
        sc_fl = zfl["scores"]
        off_53 = z53["offsets"]
        off_fl = zfl["offsets"]

    idx_53_map = {gid: i for i, gid in enumerate(ids_53)}
    idx_fl_map = {gid: i for i, gid in enumerate(ids_fl)}
    target_ids = train_ids.astype(str)

    scalar_keys = (
        "lp_mean", "lp_std", "lp_trim10", "lp_p10", "lp_p25", "lp_p50", "lp_p90",
        "ent_mean", "ent_std", "z_mean", "z_std",
        "top1_rate", "top5_rate", "mean_log1p_rank", "early_late_delta",
    )
    feat_names: List[str] = (
        [f"glm53:{k}" for k in scalar_keys]
        + ["glm53:log1p_n_tok"]
        + [f"flash:{k}" for k in scalar_keys]
        + ["flash:log1p_n_tok"]
        + [
            "diff_tok:mean", "diff_tok:median", "diff_tok:std",
            "diff_tok:p10", "diff_tok:p90", "diff_tok:frac_glm53_gt_flash", "diff_tok:zsum",
        ]
        + [f"diff_scalar:{k}" for k in scalar_keys]
    )

    rows_out = np.zeros((len(target_ids), len(feat_names)), dtype=np.float64)
    token_counts = np.zeros(len(target_ids), dtype=np.int32)

    def _per_model_stats(seg: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        sl = seg[: int(max_tokens)]
        n = len(sl)
        lp = sl[:, 0].astype(np.float64)
        h = sl[:, 1].astype(np.float64)
        m2 = sl[:, 2].astype(np.float64)
        rank = sl[:, 3].astype(np.float64)
        var = np.maximum(m2 - h * h, 1e-4)
        z = (lp + h) / np.sqrt(var)
        qs = np.quantile(lp, [0.10, 0.25, 0.50, 0.90]) if n > 0 else np.zeros(4)
        delta_el = float(np.mean(lp[:64]) - np.mean(lp[64:])) if n > 64 else 0.0
        vals = np.array([
            float(np.mean(lp)),
            float(np.std(lp)),
            _trimmed_mean_10(lp),
            float(qs[0]),
            float(qs[1]),
            float(qs[2]),
            float(qs[3]),
            float(np.mean(h)),
            float(np.std(h)),
            float(np.mean(z)),
            float(np.std(z)),
            float(np.mean(rank == 0.0)),
            float(np.mean(rank < 5.0)),
            float(np.mean(np.log1p(np.maximum(rank, 0.0)))),
            delta_el,
        ], dtype=np.float64)
        return vals, float(np.log1p(n)), lp

    for r_i, gid in enumerate(target_ids):
        i53 = idx_53_map[gid]
        ifl = idx_fl_map[gid]
        s53 = sc_53[off_53[i53] : off_53[i53 + 1]]
        sfl = sc_fl[off_fl[ifl] : off_fl[ifl + 1]]

        v53, ltok53, lp53 = _per_model_stats(s53)
        vfl, ltokfl, lpfl = _per_model_stats(sfl)
        n_common = min(len(lp53), len(lpfl))
        token_counts[r_i] = n_common
        d = lpfl[:n_common] - lp53[:n_common]
        dqs = np.quantile(d, [0.10, 0.50, 0.90]) if n_common > 0 else np.zeros(3)
        tok_contrasts = np.array([
            float(np.mean(d)),
            float(dqs[1]),
            float(np.std(d)),
            float(dqs[0]),
            float(dqs[2]),
            float(np.mean(lp53[:n_common] > lpfl[:n_common])),
            float(np.sum(d) / np.sqrt(max(n_common, 1))),
        ], dtype=np.float64)
        scalar_diffs = vfl - v53
        rows_out[r_i] = np.concatenate([v53, [ltok53], vfl, [ltokfl], tok_contrasts, scalar_diffs])

    audit = {
        "n_rows": int(len(target_ids)),
        "n_features": int(len(feat_names)),
        "min_tok": int(token_counts.min()),
        "median_tok": float(np.median(token_counts)),
        "max_tok": int(token_counts.max()),
        "n_truncated": int((np.diff(off_53) > max_tokens).sum()),
    }
    return rows_out, feat_names, audit


def extract_csv_table_features(glm_dir: Path, train_ids: np.ndarray, max_tokens: int) -> Tuple[np.ndarray, List[str]]:
    csv_path = glm_dir / f"features_{max_tokens}.csv"
    df = pd.read_csv(csv_path)
    df["id_str"] = df["id"].astype(str)
    df = df.set_index("id_str").loc[train_ids.astype(str)].reset_index()
    num_cols = [c for c in df.columns if c not in ("id", "id_str")]
    common_stats = sorted({c.split(":", 1)[1] for c in num_cols if ":" in c and not c.endswith(":n_tok")})
    base_mat = df[num_cols].to_numpy(dtype=np.float64)
    diff_cols = []
    diff_names = []
    for st in common_stats:
        c_fl, c_53 = f"flash:{st}", f"glm53:{st}"
        if c_fl in df.columns and c_53 in df.columns:
            diff_cols.append((df[c_fl] - df[c_53]).to_numpy(dtype=np.float64))
            diff_names.append(f"diff_csv:{st}")
    if diff_cols:
        mat = np.hstack([base_mat, np.column_stack(diff_cols)])
        return mat, num_cols + diff_names
    return base_mat, num_cols


def run_cv_calibrators(
    X: np.ndarray,
    y_18: np.ndarray,
    groups_prompt: np.ndarray,
    C_lr: float = 0.05,
) -> Dict[str, Any]:
    """Runs strictly GroupKFold(prompt_id) scaling + imputation + View 1 / 2A / 2B."""
    N = len(y_18)
    y_3 = np.where(y_18 == I_53, 0, np.where(y_18 == I_FL, 1, 2))
    ded_name, ded_factory = _make_ded_clf()

    P_glm18 = np.zeros((N, K), dtype=np.float64)
    LLR_18 = np.zeros((N, K), dtype=np.float64)
    LLR_3_derived = np.zeros((N, K), dtype=np.float64)
    Q3_derived = np.zeros((N, 3), dtype=np.float64)
    LLR_3_dedicated = np.zeros((N, K), dtype=np.float64)
    Q3_dedicated = np.zeros((N, 3), dtype=np.float64)

    gkf = GroupKFold(n_splits=5)
    fold_splits = list(gkf.split(X, y_18, groups=groups_prompt))

    for tr_idx, val_idx in fold_splits:
        X_tr_raw = np.where(np.isfinite(X[tr_idx]), X[tr_idx], np.nan)
        X_val_raw = np.where(np.isfinite(X[val_idx]), X[val_idx], np.nan)
        imp = SimpleImputer(strategy="median")
        X_tr_imp = imp.fit_transform(X_tr_raw)
        X_val_imp = imp.transform(X_val_raw)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_imp)
        X_val_s = scaler.transform(X_val_imp)

        pi_18_tr = (np.bincount(y_18[tr_idx], minlength=K).astype(np.float64) + 1e-6)
        pi_18_tr /= pi_18_tr.sum()
        pi_53 = float(pi_18_tr[I_53])
        pi_fl = float(pi_18_tr[I_FL])
        pi_oth = max(1.0 - pi_53 - pi_fl, 1e-9)

        # View 1: 18-way logistic regression
        clf18 = LogisticRegression(C=float(C_lr), max_iter=500, random_state=42)
        clf18.fit(X_tr_s, y_18[tr_idx])
        probs18 = clf18.predict_proba(X_val_s)
        if len(clf18.classes_) < K:
            full_p = np.full((len(val_idx), K), 1e-6, dtype=np.float64)
            full_p[:, clf18.classes_.astype(int)] = probs18
            full_p /= full_p.sum(axis=1, keepdims=True)
            probs18 = full_p
        P_glm18[val_idx] = probs18
        LLR_18[val_idx] = np.log(np.clip(probs18, 1e-6, 1.0)) - np.log(np.clip(pi_18_tr, 1e-9, 1.0))[None, :]

        # View 2A: derived 3-way marginal log-odds from P_glm18
        p53_d = np.clip(probs18[:, I_53], 1e-6, 1.0)
        pfl_d = np.clip(probs18[:, I_FL], 1e-6, 1.0)
        poth_d = np.clip(1.0 - probs18[:, I_53] - probs18[:, I_FL], 1e-6, 1.0)
        q3_d = np.column_stack([p53_d, pfl_d, poth_d])
        q3_d /= np.maximum(q3_d.sum(axis=1, keepdims=True), 1e-12)
        Q3_derived[val_idx] = q3_d
        LLR_3_derived[val_idx, I_53] = np.log(p53_d / poth_d) - np.log(pi_53 / pi_oth)
        LLR_3_derived[val_idx, I_FL] = np.log(pfl_d / poth_d) - np.log(pi_fl / pi_oth)

        # View 2B: dedicated 3-way ensemble (LogisticRegression + regularized GBDT)
        clf3_lr = LogisticRegression(C=float(C_lr), max_iter=500, random_state=42)
        clf3_lr.fit(X_tr_s, y_3[tr_idx])
        q3_lr = clf3_lr.predict_proba(X_val_s)

        clf3_gb = ded_factory()
        clf3_gb.fit(X_tr_s, y_3[tr_idx])
        q3_gb = clf3_gb.predict_proba(X_val_s)

        q3_ded = np.clip(0.5 * q3_lr + 0.5 * q3_gb, 1e-6, 1.0)
        q3_ded /= np.maximum(q3_ded.sum(axis=1, keepdims=True), 1e-12)
        Q3_dedicated[val_idx] = q3_ded
        p53_b, pfl_b, poth_b = q3_ded[:, 0], q3_ded[:, 1], q3_ded[:, 2]
        LLR_3_dedicated[val_idx, I_53] = np.log(p53_b / poth_b) - np.log(pi_53 / pi_oth)
        LLR_3_dedicated[val_idx, I_FL] = np.log(pfl_b / poth_b) - np.log(pi_fl / pi_oth)

    is_glm = (y_3 < 2).astype(int)
    p_is_glm_18 = 1.0 - Q3_derived[:, 2]
    p_is_glm_ded = 1.0 - Q3_dedicated[:, 2]
    return {
        "C_lr": float(C_lr),
        "ded_model_type": ded_name,
        "P_glm18": P_glm18,
        "LLR_18": LLR_18,
        "LLR_3_derived": LLR_3_derived,
        "Q3_derived": Q3_derived,
        "LLR_3_dedicated": LLR_3_dedicated,
        "Q3_dedicated": Q3_dedicated,
        "solo_bacc_18": float(balanced_accuracy_score(y_18, P_glm18.argmax(axis=1))),
        "solo_3way_bacc_derived": float(balanced_accuracy_score(y_3, Q3_derived.argmax(axis=1))),
        "solo_bin_auc_derived": float(roc_auc_score(is_glm, p_is_glm_18)),
        "solo_3way_bacc_dedicated": float(balanced_accuracy_score(y_3, Q3_dedicated.argmax(axis=1))),
        "solo_bin_auc_dedicated": float(roc_auc_score(is_glm, p_is_glm_ded)),
        "fold_splits": fold_splits,
    }


def calibrate_base_logits_oof(raw_lp: np.ndarray, y_18: np.ndarray, fold_splits: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Fold-level temperature calibration of base OOF log-probabilities (zero leakage)."""
    out_lp = np.zeros_like(raw_lp, dtype=np.float64)
    for tr_idx, val_idx in fold_splits:
        lp_tr = raw_lp[tr_idx]
        y_tr = y_18[tr_idx]
        idx_r = np.arange(len(tr_idx))
        res = minimize_scalar(
            lambda T: float(-np.mean(log_softmax(lp_tr / max(float(T), 0.1), axis=1)[idx_r, y_tr])),
            bounds=(0.25, 4.0),
            method="bounded",
        )
        T_opt = float(res.x)
        out_lp[val_idx] = log_softmax(raw_lp[val_idx] / T_opt, axis=1)
    return out_lp


def compute_v93_clusters(texts: List[str]) -> np.ndarray:
    """Computes exact v93 bigram_df15 @ 0.85 prompt-masked clusters with max_cluster_size=18."""
    D = compute_topic_distance_matrix(texts, max_df=0.15, min_df=2, ngram_range=(1, 2))
    Z_link = linkage(squareform(D, checks=False), method="average")
    g_raw = fcluster(Z_link, t=0.85, criterion="distance")
    return split_oversized_clusters_dist(D, g_raw, max_cluster_size=18)


def simulate_v93_downstream(
    P_curr: np.ndarray,
    groups_085: np.ndarray,
    y_18: np.ndarray,
) -> Dict[str, Any]:
    """Applies Stage 2.5 v93 damped repulsion + Stage 3 damped Sinkhorn."""
    P_rep = apply_cluster_uniqueness_repulsion(
        P_curr,
        groups=groups_085,
        strength=0.35,
        iters=6,
        damping=0.5,
        min_cluster_size=3,
        max_cluster_size=18,
    )
    P_sink = damped_sinkhorn(P_rep, alpha=0.50, iters=100)
    raw_bacc = float(balanced_accuracy_score(y_18, P_curr.argmax(axis=1)))
    raw_nll = float(-np.mean(np.log(np.clip(P_curr[np.arange(len(y_18)), y_18], 1e-12, 1.0))))
    post_bacc = float(balanced_accuracy_score(y_18, P_sink.argmax(axis=1)))
    return {
        "raw_bacc": raw_bacc,
        "raw_nll": raw_nll,
        "post_bacc": post_bacc,
        "P_post": P_sink,
    }


def evaluate_glm_fusion(
    log_P_shield: np.ndarray,
    P_shield: np.ndarray,
    LLR_18: np.ndarray,
    LLR_3: np.ndarray,
    y_18: np.ndarray,
    groups_085: np.ndarray,
    fold_splits: List[Tuple[np.ndarray, np.ndarray]],
    hybrid_alpha: float,
    coverage: float,
    queue_policy: str,
) -> Dict[str, Any]:
    """Runs fold-calibrated LLR scale beta + queue gating + Stage 2.5 Repulsion + Stage 3 Sinkhorn."""
    N = len(y_18)
    LLR_comb = (1.0 - float(hybrid_alpha)) * LLR_18 + float(hybrid_alpha) * LLR_3

    if queue_policy == "glm_mass":
        prio = P_shield[:, I_53] + P_shield[:, I_FL]
    elif queue_policy == "glm_plus_fable":
        prio = P_shield[:, I_53] + P_shield[:, I_FL] + 0.15 * P_shield[:, I_FABLE]
    else:
        raise ValueError(f"Unknown queue_policy: {queue_policy}")

    if coverage >= 1.0 - 1e-9:
        gated_mask = np.ones(N, dtype=bool)
    else:
        k_top = max(1, min(N, int(round(float(coverage) * N))))
        top_idx = np.argsort(-prio, kind="stable")[:k_top]
        gated_mask = np.zeros(N, dtype=bool)
        gated_mask[top_idx] = True

    true_glm_mask = (y_18 == I_53) | (y_18 == I_FL)
    glm_recall_in_queue = float(np.mean(gated_mask[true_glm_mask])) if true_glm_mask.any() else 0.0

    log_P_upd = log_P_shield.copy()
    betas = []
    for tr_idx, val_idx in fold_splits:
        fit_mask = tr_idx[gated_mask[tr_idx]]
        if len(fit_mask) < 20:
            fit_mask = tr_idx
        lp0_tr = log_P_shield[fit_mask]
        llr_tr = LLR_comb[fit_mask]
        y_fit = y_18[fit_mask]
        r_idx = np.arange(len(fit_mask))
        res_b = minimize_scalar(
            lambda b: float(-np.mean(log_softmax(lp0_tr + float(b) * llr_tr, axis=1)[r_idx, y_fit])),
            bounds=(0.0, 1.5),
            method="bounded",
        )
        beta_fold = float(res_b.x)
        betas.append(beta_fold)
        val_upd = val_idx[gated_mask[val_idx]]
        if len(val_upd) > 0:
            log_P_upd[val_upd] = log_softmax(log_P_shield[val_upd] + beta_fold * LLR_comb[val_upd], axis=1)

    P_upd = softmax(log_P_upd, axis=1)
    sim = simulate_v93_downstream(P_upd, groups_085, y_18)
    sim.update({
        "hybrid_alpha": float(hybrid_alpha),
        "coverage": float(coverage),
        "queue_policy": str(queue_policy),
        "n_gated": int(gated_mask.sum()),
        "glm_queue_capture": glm_recall_in_queue,
        "mean_beta": float(np.mean(betas)),
    })
    return sim


def per_class_recalls(P: np.ndarray, y_18: np.ndarray) -> Dict[str, float]:
    preds = P.argmax(axis=1)
    out = {}
    for idx, name in enumerate(LABELS):
        m = y_18 == idx
        out[name] = float(np.mean(preds[m] == idx)) if m.any() else 0.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate GLM-5.3 / Flash dual-view marginal log-odds fusion on OOF.")
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--glm-dir", type=Path, default=REPO_ROOT / "local_data" / "glm_likelihood")
    parser.add_argument("--oof-npz", type=Path, default=None)
    parser.add_argument("--c-lr", type=float, default=0.05)
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "local_reports" / "glm_marginal_odds_validation.json")
    args = parser.parse_args()

    train_path = auto_discover_train_path(args.train_path)
    oof_path = auto_discover_oof_npz(args.oof_npz)
    df_train = pd.read_csv(train_path)
    texts = df_train["text"].fillna("").astype(str).tolist()
    train_ids = df_train["id"].astype(str).values
    groups_prompt = df_train["prompt_id"].values
    raw_base_lp, y_18 = load_aligned_oof_logits(oof_path, df_train)

    print(f"Loaded train.csv: {train_path} ({len(df_train)} rows, {df_train['prompt_id'].nunique()} prompts)")
    print(f"Loaded base OOF : {oof_path}")
    print(f"Loaded GLM dir  : {args.glm_dir}")

    # Prompt-masked v93 clusters (computed once)
    groups_085 = compute_v93_clusters(texts)

    # First fold split for base calibration
    gkf_ref = list(GroupKFold(n_splits=5).split(raw_base_lp, y_18, groups=groups_prompt))
    log_P_base = calibrate_base_logits_oof(raw_base_lp, y_18, gkf_ref)
    P_base = softmax(log_P_base, axis=1)
    P_shield = apply_unified_handwriting_shield(
        P_mix=P_base,
        test_texts=texts,
        curly_quote_multiplier=float(np.exp(-1.0)),
    )
    log_P_shield = log_softmax(np.log(np.clip(P_shield, 1e-12, 1.0)), axis=1)

    base_raw_eval = simulate_v93_downstream(P_base, groups_085, y_18)
    base_v93_eval = simulate_v93_downstream(P_shield, groups_085, y_18)
    base_recalls = per_class_recalls(base_v93_eval["P_post"], y_18)
    print(
        f"\n[v93 Baseline] Base Raw BAcc={base_raw_eval['raw_bacc']:.4f} | "
        f"+CurlyShield Raw={base_v93_eval['raw_bacc']:.4f}, NLL={base_v93_eval['raw_nll']:.4f} | "
        f"+Repulsion(0.35@0.85)+Sinkhorn(0.50) BAcc={base_v93_eval['post_bacc']:.4f}\n"
    )

    # 1. Dataset & Feature Audit across max_tokens & C
    print("=" * 102)
    print("1. DATASET & SOLO GLM FEATURE AUDIT (5-Fold GroupKFold by prompt_id)")
    print("=" * 102)
    feat_cache: Dict[int, Tuple[np.ndarray, List[str], Dict[str, Any]]] = {}
    cv_by_tok_c: Dict[Tuple[int, float], Dict[str, Any]] = {}
    for mt in MAX_TOKENS_LIST:
        X_mt, fnames_mt, audit_mt = extract_per_token_glm_features(args.glm_dir, train_ids, mt)
        feat_cache[mt] = (X_mt, fnames_mt, audit_mt)
        csv_mat, csv_names = extract_csv_table_features(args.glm_dir, train_ids, mt)
        assert not np.isnan(X_mt).any() and not np.isinf(X_mt).any(), f"Non-finite values at max_tokens={mt}"
        for c_val in C_VALUES:
            cv_res = run_cv_calibrators(X_mt, y_18, groups_prompt, C_lr=c_val)
            cv_by_tok_c[(mt, c_val)] = cv_res
            if abs(c_val - args.c_lr) < 1e-9:
                cv_csv = run_cv_calibrators(csv_mat, y_18, groups_prompt, C_lr=c_val)
                print(
                    f"max_tok={mt:3d} | tok_feats={len(fnames_mt)} (csv+{len(csv_names)}) | trunc={audit_mt['n_truncated']:4d} | "
                    f"C={c_val:.2f} | 18w_BAcc={cv_res['solo_bacc_18']:.4f} | "
                    f"View2A(3w_BAcc={cv_res['solo_3way_bacc_derived']:.4f}, BinAUC={cv_res['solo_bin_auc_derived']:.4f}) | "
                    f"View2B[{cv_res['ded_model_type']}](3w_BAcc={cv_res['solo_3way_bacc_dedicated']:.4f}, BinAUC={cv_res['solo_bin_auc_dedicated']:.4f}) | "
                    f"CSV_only_BinAUC={cv_csv['solo_bin_auc_dedicated']:.4f}"
                )
            else:
                print(
                    f"          C={c_val:.2f} | 18w_BAcc={cv_res['solo_bacc_18']:.4f} | "
                    f"View2A(BinAUC={cv_res['solo_bin_auc_derived']:.4f}) | "
                    f"View2B(3w_BAcc={cv_res['solo_3way_bacc_dedicated']:.4f}, BinAUC={cv_res['solo_bin_auc_dedicated']:.4f})"
                )

    # 2. Full Coverage (100%) View 2A vs View 2B across hybrid_alpha & max_tokens
    print("\n" + "=" * 102)
    print(f"2. FULL COVERAGE (100%) DUAL-VIEW FUSION ACROSS hybrid_alpha (C={args.c_lr:.2f}, Baseline v93={base_v93_eval['post_bacc']:.4f})")
    print("=" * 102)
    full_cov_rows: List[Dict[str, Any]] = []
    header2 = (
        f"{'max_tok':>7} | {'View':<9} | {'alpha':>5} | {'beta':>5} | {'Raw BAcc':>8} | "
        f"{'Raw NLL':>7} | {'v93+Post BAcc':>13} | {'Delta v93':>9}"
    )
    print(header2)
    print("-" * len(header2))
    best_view_alpha_by_tok: Dict[int, Dict[str, Any]] = {}
    for mt in MAX_TOKENS_LIST:
        cv_mt = cv_by_tok_c[(mt, float(args.c_lr))]
        for view_name, llr3_key in (("View2A", "LLR_3_derived"), ("View2B", "LLR_3_dedicated")):
            for ha in HYBRID_ALPHAS:
                res = evaluate_glm_fusion(
                    log_P_shield, P_shield,
                    cv_mt["LLR_18"], cv_mt[llr3_key],
                    y_18, groups_085, cv_mt["fold_splits"],
                    hybrid_alpha=ha, coverage=1.00, queue_policy="glm_mass",
                )
                row_rec = {
                    "max_tokens": mt,
                    "view_type": view_name,
                    "hybrid_alpha": ha,
                    "mean_beta": res["mean_beta"],
                    "raw_bacc": res["raw_bacc"],
                    "raw_nll": res["raw_nll"],
                    "post_bacc": res["post_bacc"],
                    "delta_v93": res["post_bacc"] - base_v93_eval["post_bacc"],
                }
                full_cov_rows.append(row_rec)
                print(
                    f"{mt:>7d} | {view_name:<9} | {ha:>5.2f} | {res['mean_beta']:>5.3f} | "
                    f"{res['raw_bacc']:>8.4f} | {res['raw_nll']:>7.4f} | "
                    f"{res['post_bacc']:>13.4f} | {res['post_bacc'] - base_v93_eval['post_bacc']:>+9.4f}"
                )
                prev = best_view_alpha_by_tok.get(mt)
                if prev is None or (res["post_bacc"], -res["raw_nll"]) > (prev["post_bacc"], -prev["raw_nll"]):
                    best_view_alpha_by_tok[mt] = dict(row_rec)
        print("-" * len(header2))

    # 3. Coverage & Token Budget Trade-Off Table
    print("\n" + "=" * 102)
    print("3. COVERAGE & TOKEN BUDGET TRADE-OFF TABLE (Using winning view & hybrid_alpha per max_tokens)")
    print("=" * 102)
    cov_rows: List[Dict[str, Any]] = []
    header3 = (
        f"{'max_tok':>7} | {'View':<6} | {'alpha':>5} | {'Policy':<15} | {'Cov':>5} | {'N_q':>4} | "
        f"{'GLM_Cap%':>8} | {'beta':>5} | {'v93+Post BAcc':>13} | {'Delta v93':>9}"
    )
    print(header3)
    print("-" * len(header3))
    global_winner: Optional[Dict[str, Any]] = None
    global_winner_eval: Optional[Dict[str, Any]] = None

    for mt in MAX_TOKENS_LIST:
        cv_mt = cv_by_tok_c[(mt, float(args.c_lr))]
        best_va = best_view_alpha_by_tok[mt]
        win_view = best_va["view_type"]
        win_ha = float(best_va["hybrid_alpha"])
        llr3_arr = cv_mt["LLR_3_derived"] if win_view == "View2A" else cv_mt["LLR_3_dedicated"]
        for policy in ("glm_mass", "glm_plus_fable"):
            for cov in COVERAGES:
                res = evaluate_glm_fusion(
                    log_P_shield, P_shield,
                    cv_mt["LLR_18"], llr3_arr,
                    y_18, groups_085, cv_mt["fold_splits"],
                    hybrid_alpha=win_ha, coverage=cov, queue_policy=policy,
                )
                delta = res["post_bacc"] - base_v93_eval["post_bacc"]
                rec = {
                    "max_tokens": mt,
                    "view_type": win_view,
                    "hybrid_alpha": win_ha,
                    "queue_policy": policy,
                    "coverage": cov,
                    "n_gated": res["n_gated"],
                    "glm_queue_capture_pct": 100.0 * res["glm_queue_capture"],
                    "mean_beta": res["mean_beta"],
                    "raw_bacc": res["raw_bacc"],
                    "raw_nll": res["raw_nll"],
                    "post_bacc": res["post_bacc"],
                    "delta_v93": delta,
                }
                cov_rows.append(rec)
                print(
                    f"{mt:>7d} | {win_view:<6} | {win_ha:>5.2f} | {policy:<15} | {cov:>5.2f} | {res['n_gated']:>4d} | "
                    f"{100.0 * res['glm_queue_capture']:>7.2f}% | {res['mean_beta']:>5.3f} | "
                    f"{res['post_bacc']:>13.4f} | {delta:>+9.4f}"
                )
                if global_winner is None or (res["post_bacc"], -cov, -mt) > (
                    global_winner["post_bacc"], -global_winner["coverage"], -global_winner["max_tokens"]
                ):
                    global_winner = rec
                    global_winner_eval = res
            print("-" * len(header3))

    assert global_winner is not None and global_winner_eval is not None
    print(
        f"\nWINNING CONFIG: view_type={global_winner['view_type']}, max_tokens={global_winner['max_tokens']}, "
        f"coverage={global_winner['coverage']:.2f}, hybrid_alpha={global_winner['hybrid_alpha']:.2f}, "
        f"beta={global_winner['mean_beta']:.4f}, queue_policy={global_winner['queue_policy']} | "
        f"v93+Post BAcc={global_winner['post_bacc']:.4f} (Delta={global_winner['delta_v93']:+.4f})"
    )

    # 4. Per-Class Recall Delta Table for winning config vs v93 baseline
    win_recalls = per_class_recalls(global_winner_eval["P_post"], y_18)
    print("\n" + "=" * 78)
    print("4. PER-CLASS RECALL DELTA TABLE (Winning GLM Config vs. v93 Baseline)")
    print("=" * 78)
    print(f"{'Class':<26} | {'v93 Base':>8} | {'GLM Win':>8} | {'Delta':>8}")
    print("-" * 60)
    recall_deltas: Dict[str, Dict[str, float]] = {}
    for cname in LABELS:
        b_r = base_recalls[cname]
        w_r = win_recalls[cname]
        d_r = w_r - b_r
        recall_deltas[cname] = {"v93_base": b_r, "glm_win": w_r, "delta": d_r}
        mark = "  <-- KEY" if cname in ("glm-5.3", "glm-5.3-flash", "claude-fable-5", "kimi-k3") else ""
        print(f"{cname:<26} | {b_r*100:>7.2f}% | {w_r*100:>7.2f}% | {d_r*100:>+7.2f}%{mark}")

    worst_cls = min(LABELS, key=lambda c: recall_deltas[c]["delta"])
    print(
        f"\nWorst delta class: {worst_cls} ({recall_deltas[worst_cls]['v93_base']*100:.2f}% -> "
        f"{recall_deltas[worst_cls]['glm_win']*100:.2f}%, {recall_deltas[worst_cls]['delta']*100:+.2f}%)"
    )

    # Save full sweep JSON
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "train_path": str(train_path),
        "oof_npz": str(oof_path),
        "glm_dir": str(args.glm_dir),
        "c_lr": float(args.c_lr),
        "n_rows": int(len(df_train)),
        "n_prompts": int(df_train["prompt_id"].nunique()),
        "baseline_raw_bacc": base_raw_eval["raw_bacc"],
        "baseline_v93_raw_bacc": base_v93_eval["raw_bacc"],
        "baseline_v93_raw_nll": base_v93_eval["raw_nll"],
        "baseline_v93_post_bacc": base_v93_eval["post_bacc"],
        "feature_audit": {
            str(mt): {
                "audit": feat_cache[mt][2],
                "feature_names": feat_cache[mt][1],
                "c_sweep": {
                    str(c_val): {
                        "ded_model_type": cv_by_tok_c[(mt, c_val)]["ded_model_type"],
                        "solo_bacc_18": cv_by_tok_c[(mt, c_val)]["solo_bacc_18"],
                        "solo_3way_bacc_derived": cv_by_tok_c[(mt, c_val)]["solo_3way_bacc_derived"],
                        "solo_bin_auc_derived": cv_by_tok_c[(mt, c_val)]["solo_bin_auc_derived"],
                        "solo_3way_bacc_dedicated": cv_by_tok_c[(mt, c_val)]["solo_3way_bacc_dedicated"],
                        "solo_bin_auc_dedicated": cv_by_tok_c[(mt, c_val)]["solo_bin_auc_dedicated"],
                    }
                    for c_val in C_VALUES
                },
            }
            for mt in MAX_TOKENS_LIST
        },
        "full_coverage_sweep": full_cov_rows,
        "coverage_budget_sweep": cov_rows,
        "winning_config": global_winner,
        "per_class_recall_deltas": recall_deltas,
        "worst_regressed_class": {"class": worst_cls, **recall_deltas[worst_cls]},
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full validation report to {args.out_json}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        main()
