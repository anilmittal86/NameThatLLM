"""
Full-Rank wPCA & ExactAuthorPosterior (2^18 Bitmask DP)
======================================================
Two-way variance decomposition, Ledoit-Wolf shrinkage floors,
crash-proof cluster splitting (max_size <= 14), and exact forward-backward
bitmask DP author posteriors under the unique-authorship constraint.
"""

from functools import lru_cache
from typing import Tuple, List, Dict, Optional, Any
import numpy as np
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.special import logsumexp
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import K

def _two_way(Z: np.ndarray, y: np.ndarray, pinv: np.ndarray, G: int, K_classes: int = 18, iters: int = 4) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iterative two-way ANOVA decomposition separating author means and prompt random effects."""
    N, d = Z.shape
    mu = np.zeros((K_classes, d), dtype=np.float64)
    P = np.zeros((G, d), dtype=np.float64)
    ng = np.bincount(pinv, minlength=G).clip(min=1)
    for _ in range(iters):
        R = Z - P[pinv]
        for k in range(K_classes):
            idx = (y == k)
            if idx.any():
                mu[k] = R[idx].mean(axis=0)
        R = Z - mu[y]
        P[:] = 0.0
        np.add.at(P, pinv, R)
        P /= ng[:, None]
    return mu, P, ng

def _shrunk(S: np.ndarray, alpha: float) -> np.ndarray:
    """Shrinks covariance matrix S towards spherical target."""
    d = S.shape[0]
    tr = np.trace(S) / d
    return (1.0 - alpha) * S + alpha * tr * np.eye(d)

def fit_shared_gaussian_lowram(X_tr_f32: np.ndarray, y: np.ndarray, prompts: np.ndarray,
                               d_target: int = 256, se_floor: float = 0.10) -> dict:
    """
    Fits shared Gaussian whitener with within-prompt centering and Ledoit-Wolf shrinkage floor.
    Returns unsupervised top-64 within-prompt principal components V_top64 (zero label leakage!).
    """
    N, D = X_tr_f32.shape
    pu, pinv = np.unique(prompts, return_inverse=True)
    G = len(pu)

    mx = X_tr_f32.mean(axis=0, dtype=np.float64).astype(np.float32)
    sx = X_tr_f32.std(axis=0, dtype=np.float64).astype(np.float32)
    sx = np.where(sx > 1e-6, sx, 1.0).astype(np.float32)

    # Standardize and subtract prompt means in-place (Within-Prompt Whitened PCA!)
    R = (X_tr_f32 - mx) / sx
    Pm = np.zeros((G, D), dtype=np.float32)
    np.add.at(Pm, pinv, R)
    Pm /= np.bincount(pinv, minlength=G)[:, None].clip(min=1).astype(np.float32)
    R -= Pm[pinv]
    del Pm

    d = int(min(d_target, max(N - G - 1, 1), D))
    Gram = (R @ R.T).astype(np.float64)
    lam_r, U = np.linalg.eigh(Gram)
    idx_top = np.argsort(lam_r)[::-1][:d]
    lam_top = np.clip(lam_r[idx_top], 1e-10, None)
    U_f32 = U[:, idx_top].astype(np.float32)
    V_f32 = (R.T @ U_f32) / np.sqrt(lam_top).astype(np.float32)[None, :]
    del R, Gram, U, U_f32

    # Unsupervised within-prompt top-64 principal components (zero label leakage)
    V_top64 = V_f32[:, :min(64, d)].copy()

    Z = (((X_tr_f32 - mx) / sx) @ V_f32).astype(np.float64)

    mu, P, ng = _two_way(Z, y, pinv, G, K_classes=K, iters=4)
    E = Z - mu[y] - P[pinv]
    dof = max(N - G - len(np.unique(y)) + 1, 1)
    Se_raw = (E.T @ E) / dof
    ae = max(float(ledoit_wolf_shrinkage(E, assume_centered=True)), se_floor)
    Se = _shrunk(Se_raw, ae)

    Pc = P - P.mean(0)
    Sp_raw = (Pc.T @ Pc) / max(G - 1, 1) - np.mean(1.0 / ng) * Se_raw
    ap = float(ledoit_wolf_shrinkage(Pc, assume_centered=True))
    tr = max(np.trace(Sp_raw), 1e-8 * np.trace(Se))
    Sp = (1.0 - ap) * Sp_raw + ap * (tr / d) * np.eye(d)

    L = np.linalg.cholesky(Se)
    Li = np.linalg.inv(L)
    M = 0.5 * ((Li @ Sp @ Li.T) + (Li @ Sp @ Li.T).T)
    lam, Q = np.linalg.eigh(M)
    lam = np.clip(lam, 1e-4, None)
    A = Q.T @ Li
    W_f32 = (V_f32 @ A.T.astype(np.float32)).astype(np.float32)
    m_whitened = mu @ A.T

    return {
        "mx": mx, "sx": sx, "W": W_f32, "m": m_whitened, "lam": lam,
        "V_top64": V_top64, "T1": 2.40, "Tg": 2.35, "ae": ae
    }

def transform_lowram(X_f32: np.ndarray, prm: dict, batch_rows: int = 1000) -> np.ndarray:
    """Projects representations into whitened space."""
    N = len(X_f32)
    d = prm["W"].shape[1]
    U_out = np.empty((N, d), dtype=np.float64)
    mx, sx, W = prm["mx"], prm["sx"], prm["W"]
    for s in range(0, N, batch_rows):
        chunk = ((X_f32[s : s + batch_rows] - mx) / sx) @ W
        U_out[s : s + batch_rows] = chunk.astype(np.float64)
    return U_out

def split_oversized_clusters_dist(D: np.ndarray, groups: np.ndarray, max_cluster_size: int = 18) -> np.ndarray:
    """Recursively splits clusters with size > max_cluster_size by complete-linkage distance."""
    if len(groups) < 2:
        return groups.copy()
    max_sz = max(1, int(max_cluster_size))
    new_groups = np.zeros(len(groups), dtype=np.int64)
    next_id = 1

    def _split_rows(rows: np.ndarray):
        if len(rows) <= max_sz:
            yield rows
            return
        D_sub = D[np.ix_(rows, rows)].copy()
        np.fill_diagonal(D_sub, 0.0)
        D_sub = np.clip(0.5 * (D_sub + D_sub.T), 0.0, None)
        d_condensed = squareform(D_sub, checks=False)
        sub_labels = fcluster(linkage(d_condensed, method="complete"), t=2, criterion="maxclust")
        uniq = np.unique(sub_labels)
        if len(uniq) <= 1:
            n_chunks = int(np.ceil(len(rows) / max_sz))
            for chunk in np.array_split(rows, n_chunks):
                if len(chunk) > 0:
                    yield chunk
            return
        for sg in uniq:
            yield from _split_rows(rows[sub_labels == sg])

    for g in np.unique(groups):
        for part in _split_rows(np.flatnonzero(groups == g)):
            new_groups[part] = next_id
            next_id += 1
    return new_groups

@lru_cache(maxsize=4)
def _bitmask_levels(k: int = 18):
    """Precomputes bitmasks partitioned by population count (number of set bits)."""
    masks = np.arange(1 << k, dtype=np.int64)
    counts = np.fromiter((int(x).bit_count() for x in masks), dtype=np.uint8, count=len(masks))
    return tuple(masks[counts == n] for n in range(k + 1))

class ExactAuthorPosterior:
    """Exact shared-prompt Gaussian posteriors under author uniqueness via 2^18 bitmask DP."""
    def __init__(self, m: np.ndarray, lam: np.ndarray):
        self.m = np.asarray(m, dtype=np.float64)
        self.lam = np.asarray(lam, dtype=np.float64)
        self.K, self.d = self.m.shape
        self.levels = _bitmask_levels(self.K)
        self._subset_means = {}

    def single(self, u: np.ndarray, temperature: float = 2.40) -> np.ndarray:
        diff = u[None, :] - self.m
        dist = np.sum((diff * diff) / (1.0 + self.lam)[None, :], axis=1)
        log_p = -0.5 * dist / max(float(temperature), 1e-4)
        return log_p - logsumexp(log_p)

    def group(self, U: np.ndarray, temperature: float = 2.35) -> np.ndarray:
        U = np.asarray(U, dtype=np.float64)
        n = len(U)
        if n <= 1 or n > self.K:
            return np.vstack([self.single(U[i], temperature=temperature) for i in range(n)])

        if n not in self._subset_means:
            if len(self._subset_means) >= 3:
                self._subset_means.clear()
            masks = self.levels[n]
            membership = ((masks[:, None] >> np.arange(self.K)) & 1).astype(np.float32)
            self._subset_means[n] = membership @ self.m.astype(np.float32)

        terminal = self.levels[n]
        gamma = self.lam / (1.0 + n * self.lam)
        residual = U.sum(axis=0, keepdims=True) - self._subset_means[n].astype(np.float64)
        correction = 0.5 * np.einsum("nd,d,nd->n", residual, gamma, residual) / max(float(temperature), 1e-4)
        correction -= correction.max()

        # Passage-specific unary log-likelihoods A[i, author]
        A = -0.5 * np.sum((U[:, None, :] - self.m[None, :, :]) ** 2, axis=2) / max(float(temperature), 1e-4)
        A -= A.max(axis=1, keepdims=True)

        forward = np.full(1 << self.K, -np.inf, dtype=np.float64)
        forward[0] = 0.0
        for count in range(1, n + 1):
            masks = self.levels[count]
            for author in range(self.K):
                bit = 1 << author
                chosen = masks[(masks & bit) != 0]
                forward[chosen] = np.logaddexp(forward[chosen], forward[chosen ^ bit] + A[count - 1, author])

        backward = np.full_like(forward, -np.inf)
        backward[terminal] = correction
        for count in range(n - 1, -1, -1):
            masks = self.levels[count]
            for author in range(self.K):
                bit = 1 << author
                chosen = masks[(masks & bit) == 0]
                backward[chosen] = np.logaddexp(backward[chosen], A[count, author] + backward[chosen | bit])

        result = np.empty((n, self.K), dtype=np.float64)
        for row in range(n):
            masks = self.levels[row]
            for author in range(self.K):
                bit = 1 << author
                chosen = masks[(masks & bit) == 0]
                result[row, author] = logsumexp(forward[chosen] + A[row, author] + backward[chosen | bit]) - backward[0]

        result -= logsumexp(result, axis=1, keepdims=True)
        return result

def scores_exact_dp(U_test: np.ndarray, groups: np.ndarray, prm: dict, D_dist: np.ndarray) -> np.ndarray:
    """Wraps ExactAuthorPosterior with oversized cluster splitting guardrail."""
    N = len(U_test)
    if N == 0:
        return np.zeros((0, K), dtype=np.float64)
    if N == 1:
        solver = ExactAuthorPosterior(prm["m"], prm["lam"])
        return solver.single(U_test[0], temperature=prm.get("T1", 2.40))[None, :]

    safe_groups = split_oversized_clusters_dist(D_dist, groups, max_cluster_size=14)
    solver = ExactAuthorPosterior(prm["m"], prm["lam"])
    T1 = prm.get("T1", 2.40)
    Tg = prm.get("Tg", 2.35)

    lp_dp = np.zeros((N, K), dtype=np.float64)
    for g in np.unique(safe_groups):
        idx_g = np.where(safe_groups == g)[0]
        if len(idx_g) == 1:
            lp_dp[idx_g] = solver.single(U_test[idx_g[0]], temperature=T1)
        else:
            lp_dp[idx_g] = solver.group(U_test[idx_g], temperature=Tg)
    return lp_dp


def save_wpca_params(prm: dict, path: Any):
    """Serializes fitted wPCA Gaussian whitener parameters to safetensors."""
    from pathlib import Path
    import torch
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {
        "mx": torch.from_numpy(np.asarray(prm["mx"], dtype=np.float32)),
        "sx": torch.from_numpy(np.asarray(prm["sx"], dtype=np.float32)),
        "W": torch.from_numpy(np.asarray(prm["W"], dtype=np.float32)),
        "m": torch.from_numpy(np.asarray(prm["m"], dtype=np.float32)),
        "lam": torch.from_numpy(np.asarray(prm["lam"], dtype=np.float32)),
        "V_top64": torch.from_numpy(np.asarray(prm["V_top64"], dtype=np.float32)),
        "scalars": torch.tensor([float(prm.get("T1", 2.40)), float(prm.get("Tg", 2.35)), float(prm.get("ae", 0.10))], dtype=torch.float32),
    }
    save_file(sd, str(path))


def load_wpca_params(path: Any) -> dict:
    """Loads fitted wPCA parameters from safetensors."""
    from pathlib import Path
    from safetensors.torch import load_file

    sd = load_file(str(path))
    sc = sd["scalars"].cpu().numpy()
    return {
        "mx": sd["mx"].cpu().numpy(),
        "sx": sd["sx"].cpu().numpy(),
        "W": sd["W"].cpu().numpy(),
        "m": sd["m"].cpu().numpy().astype(np.float64),
        "lam": sd["lam"].cpu().numpy().astype(np.float64),
        "V_top64": sd["V_top64"].cpu().numpy(),
        "T1": float(sc[0]),
        "Tg": float(sc[1]),
        "ae": float(sc[2]),
    }


def train_and_save_wpca(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    prompts_train: np.ndarray,
    output_path: Any,
    d_target: int = 256,
    se_floor: float = 0.10,
) -> dict:
    """
    Fits within-prompt whitened PCA (wPCA) on pre-extracted feature matrix and saves to safetensors.
    Zero GPU requirements; executes on CPU in seconds.
    """
    print(f"[wPCA Trainer] Fitting wPCA on shape {Z_train.shape} with {len(np.unique(prompts_train))} prompt groups...")
    prm = fit_shared_gaussian_lowram(
        X_tr_f32=np.asarray(Z_train, dtype=np.float32),
        y=np.asarray(y_train, dtype=int),
        prompts=np.asarray(prompts_train),
        d_target=d_target,
        se_floor=se_floor,
    )
    save_wpca_params(prm, output_path)
    print(f"[wPCA Trainer] Saved fitted wPCA parameters to {output_path}")
    return prm


def save_wpca_bundle(bundle: Dict[str, dict], path: Any):
    """Serializes a dictionary of {model_key: wpca_params} to a single safetensors file."""
    from pathlib import Path
    import torch
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = {}
    for model_key, prm in bundle.items():
        sd[f"{model_key}__mx"] = torch.from_numpy(np.asarray(prm["mx"], dtype=np.float32))
        sd[f"{model_key}__sx"] = torch.from_numpy(np.asarray(prm["sx"], dtype=np.float32))
        sd[f"{model_key}__W"] = torch.from_numpy(np.asarray(prm["W"], dtype=np.float32))
        sd[f"{model_key}__m"] = torch.from_numpy(np.asarray(prm["m"], dtype=np.float32))
        sd[f"{model_key}__lam"] = torch.from_numpy(np.asarray(prm["lam"], dtype=np.float32))
        sd[f"{model_key}__V_top64"] = torch.from_numpy(np.asarray(prm["V_top64"], dtype=np.float32))
        sd[f"{model_key}__scalars"] = torch.tensor(
            [float(prm.get("T1", 2.40)), float(prm.get("Tg", 2.35)), float(prm.get("ae", 0.10))],
            dtype=torch.float32
        )
    save_file(sd, str(path))
    sz_mb = path.stat().st_size / (1024 * 1024)
    print(f"[wPCA] Saved {len(bundle)} models to wPCA bundle at {path} ({sz_mb:.2f} MB)")


def load_wpca_bundle(path: Any) -> Dict[str, dict]:
    """Loads all model wPCA parameters from a single safetensors file."""
    from safetensors.torch import load_file
    sd = load_file(str(path))
    model_keys = set()
    for k in sd.keys():
        if "__" in k:
            model_keys.add(k.split("__")[0])
    bundle = {}
    for mk in sorted(model_keys):
        sc = sd[f"{mk}__scalars"].cpu().numpy()
        bundle[mk] = {
            "mx": sd[f"{mk}__mx"].cpu().numpy(),
            "sx": sd[f"{mk}__sx"].cpu().numpy(),
            "W": sd[f"{mk}__W"].cpu().numpy(),
            "m": sd[f"{mk}__m"].cpu().numpy().astype(np.float64),
            "lam": sd[f"{mk}__lam"].cpu().numpy().astype(np.float64),
            "V_top64": sd[f"{mk}__V_top64"].cpu().numpy(),
            "T1": float(sc[0]),
            "Tg": float(sc[1]),
            "ae": float(sc[2]),
        }
    print(f"[wPCA] Loaded {len(bundle)} models from wPCA bundle at {path}: {list(bundle.keys())}")
    return bundle


def compute_topic_distance_matrix(
    texts: List[str],
    max_df: float = 0.15,
    min_df: int = 2,
    ngram_range: Tuple[int, int] = (1, 1),
    max_features: int = 100000,
) -> np.ndarray:
    """Computes symmetric content-word TF-IDF cosine distance matrix in [0, 1] with zero diagonal."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if n == 1:
        return np.zeros((1, 1), dtype=np.float32)
    clean_texts = [str(t or "") for t in texts]
    eff_min_df = 1 if n < 60 else int(min_df)
    eff_max_df = 1.0 if n < 60 else float(max_df)
    try:
        vec = TfidfVectorizer(
            stop_words="english",
            sublinear_tf=True,
            ngram_range=tuple(ngram_range),
            min_df=eff_min_df,
            max_df=eff_max_df,
            max_features=int(max_features),
            dtype=np.float32,
        )
        X = vec.fit_transform(clean_texts)
    except ValueError:
        try:
            vec = TfidfVectorizer(
                sublinear_tf=True,
                min_df=1,
                max_df=1.0,
                max_features=int(max_features),
                dtype=np.float32,
            )
            X = vec.fit_transform(clean_texts)
        except ValueError:
            D = np.ones((n, n), dtype=np.float32)
            np.fill_diagonal(D, 0.0)
            return D
    D = np.clip(1.0 - (X @ X.T).toarray(), 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(D, 0.0)
    return D


def load_wpca_npz(path: Any) -> dict:
    """Loads per-checkpoint wPCA_bank.npz arrays with required-key and finiteness checks."""
    required_keys = ("mx", "sx", "W", "m", "lam", "V_top64")
    with np.load(str(path), allow_pickle=False) as z:
        missing = [k for k in required_keys if k not in z]
        if missing:
            raise ValueError(f"Invalid wPCA_bank.npz at {path}: missing required keys {missing}")
        out = {
            "mx": np.asarray(z["mx"], dtype=np.float32),
            "sx": np.asarray(z["sx"], dtype=np.float32),
            "W": np.asarray(z["W"], dtype=np.float32),
            "V_top64": np.asarray(z["V_top64"], dtype=np.float32),
            "m": np.asarray(z["m"], dtype=np.float64),
            "lam": np.asarray(z["lam"], dtype=np.float64),
            "T1": float(z["T1"].item()) if "T1" in z else 2.40,
            "Tg": float(z["Tg"].item()) if "Tg" in z else 2.35,
            "ae": float(z["ae"].item()) if "ae" in z else 0.10,
        }
    for k in required_keys:
        if not np.all(np.isfinite(out[k])):
            raise ValueError(f"Non-finite values in wPCA_bank.npz key '{k}' at {path}")
    for sk in ("T1", "Tg", "ae"):
        if not np.isfinite(out[sk]):
            raise ValueError(f"Non-finite scalar '{sk}' in wPCA_bank.npz at {path}")
    return out

