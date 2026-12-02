"""
Unit and Integration Tests for namethatllm.wpca_gaussian
========================================================
"""

import unittest
import numpy as np
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster

from namethatllm.wpca_gaussian import (
    _two_way,
    _shrunk,
    fit_shared_gaussian_lowram,
    transform_lowram,
    ExactAuthorPosterior,
    split_oversized_clusters_dist,
    compute_topic_distance_matrix,
    scores_exact_dp,
    train_and_save_wpca,
    load_wpca_params,
    load_wpca_npz,
    save_wpca_bundle,
    load_wpca_bundle,
)
from namethatllm.lexical_engine import compute_topic_distance_matrix as lex_compute_topic_distance_matrix
from namethatllm.config import K

class TestWPCAGaussian(unittest.TestCase):
    def test_two_way_decomposition(self):
        np.random.seed(42)
        N = 90
        d = 32
        G = 5
        Z = np.random.randn(N, d)
        y = np.tile(np.arange(18), 5)
        pinv = np.repeat(np.arange(G), 18)

        mu, P, ng = _two_way(Z, y, pinv, G, K_classes=18, iters=4)
        self.assertEqual(mu.shape, (18, d))
        self.assertEqual(P.shape, (G, d))
        self.assertEqual(len(ng), G)

    def test_shrunk_covariance(self):
        S = np.array([[2.0, 0.5], [0.5, 3.0]])
        S_s = _shrunk(S, 0.2)
        self.assertEqual(S_s.shape, (2, 2))
        tr_orig = np.trace(S)
        tr_shrunk = np.trace(S_s)
        self.assertAlmostEqual(tr_orig, tr_shrunk)

    def test_fit_shared_gaussian_shrinkage_floors(self):
        np.random.seed(42)
        N = 180
        D = 64
        X = np.random.randn(N, D).astype(np.float32)
        prompts = np.repeat(np.arange(10), 18)
        y = np.tile(np.arange(18), 10)

        prm1 = fit_shared_gaussian_lowram(X, y, prompts, d_target=32, se_floor=0.10)
        self.assertGreaterEqual(prm1["ae"], 0.10)
        self.assertEqual(prm1["V_top64"].shape, (D, 32))

        prm2 = fit_shared_gaussian_lowram(X, y, prompts, d_target=32, se_floor=0.35)
        self.assertGreaterEqual(prm2["ae"], 0.35)

    def test_split_oversized_clusters_dist(self):
        np.random.seed(42)
        N = 100
        D = np.random.uniform(0.1, 0.9, size=(N, N))
        np.fill_diagonal(D, 0.0)
        D = 0.5 * (D + D.T)
        groups = np.array([1] * 40 + [2] * 60)
        new_groups = split_oversized_clusters_dist(D, groups, max_cluster_size=14)

        max_size = np.bincount(new_groups).max()
        self.assertLessEqual(max_size, 14)
        self.assertGreater(len(np.unique(new_groups)), 2)
        self.assertEqual(len(new_groups), N)

    def test_split_oversized_clusters_preserves_18_and_splits_recursively(self):
        # 1. Size-18 cluster remains intact when max_cluster_size=18
        D18 = np.full((18, 18), 0.1, dtype=np.float32)
        np.fill_diagonal(D18, 0.0)
        g18 = split_oversized_clusters_dist(D18, np.ones(18, dtype=int), max_cluster_size=18)
        self.assertEqual(len(np.unique(g18)), 1)

        # 2. Size-30 interleaved cluster with 2 true distance blocks splits by distance, not index order
        N = 30
        D30 = np.full((N, N), 0.9, dtype=np.float32)
        even_rows = np.arange(0, N, 2)
        odd_rows = np.arange(1, N, 2)
        D30[np.ix_(even_rows, even_rows)] = 0.05
        D30[np.ix_(odd_rows, odd_rows)] = 0.05
        np.fill_diagonal(D30, 0.0)

        g30 = split_oversized_clusters_dist(D30, np.ones(N, dtype=int), max_cluster_size=18)
        counts = np.bincount(g30)[1:]
        self.assertTrue((counts <= 18).all())
        self.assertEqual(len(np.unique(g30[even_rows])), 1)
        self.assertEqual(len(np.unique(g30[odd_rows])), 1)
        self.assertNotEqual(g30[even_rows[0]], g30[odd_rows[0]])

        # 3. Identical zero-distance 30-row fallback still respects max_cluster_size=18
        D_zero = np.zeros((N, N), dtype=np.float32)
        g_zero = split_oversized_clusters_dist(D_zero, np.ones(N, dtype=int), max_cluster_size=18)
        self.assertLessEqual(int(np.bincount(g_zero).max()), 18)

    def test_exact_author_posterior_dp(self):
        np.random.seed(42)
        d = 16
        m = np.random.randn(K, d).astype(np.float32)
        lam = np.abs(np.random.randn(d)).astype(np.float32)
        solver = ExactAuthorPosterior(m, lam)

        # Single
        u = np.random.randn(d).astype(np.float32)
        lp_single = solver.single(u)
        self.assertEqual(lp_single.shape, (K,))
        self.assertAlmostEqual(np.exp(lp_single).sum(), 1.0, places=5)

        # Group
        U = np.random.randn(4, d).astype(np.float32)
        lp_group = solver.group(U)
        self.assertEqual(lp_group.shape, (4, K))
        row_sums = np.exp(lp_group).sum(axis=1)
        self.assertTrue(np.allclose(row_sums, 1.0, atol=1e-4))
        # Differential assertion: distinct passages MUST have distinct marginal author posteriors
        self.assertFalse(np.allclose(lp_group[0], lp_group[1]), "Mean collapse bug detected: rows must not be identical!")
        self.assertFalse(np.allclose(lp_group[1], lp_group[2]), "Mean collapse bug detected: rows must not be identical!")

    def test_scores_exact_dp_guardrail(self):
        np.random.seed(42)
        N = 25
        d = 16
        U_test = np.random.randn(N, d)
        groups = np.ones(N, dtype=int)
        D = np.random.uniform(0.1, 0.9, size=(N, N))
        np.fill_diagonal(D, 0.0)
        D = 0.5 * (D + D.T)

        prm = {
            "m": np.random.randn(K, d).astype(np.float32),
            "lam": np.abs(np.random.randn(d)).astype(np.float32),
            "T1": 2.40,
            "Tg": 2.35
        }

        # Size 25 > 18: must safely split and run without bitmask DP overflow
        lp_dp = scores_exact_dp(U_test, groups, prm, D)
        self.assertEqual(lp_dp.shape, (N, K))
        self.assertFalse(np.isnan(lp_dp).any())

    def test_train_and_save_wpca_serialization(self):
        import tempfile
        from pathlib import Path

        np.random.seed(42)
        N, D = 90, 64
        Z = np.random.randn(N, D).astype(np.float32)
        y = np.tile(np.arange(18), 5)
        prompts = np.repeat(np.arange(5), 18)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "wpca_head.safetensors"
            prm = train_and_save_wpca(Z, y, prompts, out_path, d_target=32, se_floor=0.15)
            self.assertTrue(out_path.exists())

            loaded_prm = load_wpca_params(out_path)
            self.assertEqual(loaded_prm["W"].shape, prm["W"].shape)
            self.assertEqual(loaded_prm["m"].shape, prm["m"].shape)
            self.assertTrue(np.allclose(loaded_prm["mx"], prm["mx"], atol=1e-5))
            self.assertTrue(np.allclose(loaded_prm["W"], prm["W"], atol=1e-5))

    def test_save_load_wpca_bundle(self):
        import tempfile
        from pathlib import Path

        np.random.seed(42)
        bundle_to_save = {}
        for m_name in ["qwen3_14b", "deberta_v3", "bge_m3"]:
            Z = np.random.randn(36, 32).astype(np.float32)
            y = np.tile(np.arange(18), 2)
            prompts = np.repeat(np.arange(2), 18)
            bundle_to_save[m_name] = fit_shared_gaussian_lowram(Z, y, prompts, d_target=16, se_floor=0.10)

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = Path(tmpdir) / "wpca_bundle.safetensors"
            save_wpca_bundle(bundle_to_save, bundle_path)
            self.assertTrue(bundle_path.exists())

            loaded_bundle = load_wpca_bundle(bundle_path)
            self.assertEqual(set(loaded_bundle.keys()), {"qwen3_14b", "deberta_v3", "bge_m3"})
            for mk in bundle_to_save:
                self.assertEqual(loaded_bundle[mk]["W"].shape, bundle_to_save[mk]["W"].shape)
                self.assertTrue(np.allclose(loaded_bundle[mk]["W"], bundle_to_save[mk]["W"], atol=1e-5))
            self.assertAlmostEqual(loaded_bundle["qwen3_14b"]["T1"], 2.40, places=5)
            self.assertAlmostEqual(loaded_bundle["qwen3_14b"]["Tg"], 2.35, places=5)

    def test_topic_distance_matrix_small_n_and_filtering(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics import adjusted_rand_score

        self.assertEqual(compute_topic_distance_matrix([]).shape, (0, 0))
        d1 = compute_topic_distance_matrix(["single passage sample"])
        self.assertEqual(d1.shape, (1, 1))
        self.assertEqual(float(d1[0, 0]), 0.0)

        for sample in (
            ["quantum entanglement photon cavity", "classical orchestra cello sonata", "glacial moraine bedrock"],
            ["the and is", "of to in", "for with that"],
        ):
            d3 = compute_topic_distance_matrix(sample)
            self.assertEqual(d3.shape, (3, 3))
            self.assertTrue(np.allclose(d3, d3.T, atol=1e-6))
            self.assertTrue(np.allclose(np.diag(d3), 0.0))
            self.assertTrue((d3 >= 0.0).all() and (d3 <= 1.0).all())
            self.assertTrue(np.array_equal(d3, lex_compute_topic_distance_matrix(sample)))

        # 25 topics x 4 passages = 100 docs, mixed across 5 stylistic templates (20% DF each)
        author_styles = [" ".join(f"styletok{a}_{w}" for w in range(20)) for a in range(5)]
        texts, y_topic = [], []
        for t_idx in range(25):
            topic_words = f"raretopic{t_idx}a raretopic{t_idx}b"
            for v_idx in range(4):
                a_idx = (t_idx + v_idx) % 5
                texts.append(f"{author_styles[a_idx]} {topic_words} uniqtok_{t_idx}_{v_idx}")
                y_topic.append(t_idx)

        D_new = compute_topic_distance_matrix(texts, max_df=0.08, min_df=2, ngram_range=(1, 2))
        self.assertEqual(D_new.shape, (100, 100))
        self.assertTrue(np.allclose(D_new, D_new.T, atol=1e-6))
        self.assertTrue(np.allclose(np.diag(D_new), 0.0))
        self.assertTrue((D_new >= 0.0).all() and (D_new <= 1.0).all())
        self.assertTrue(np.allclose(D_new, lex_compute_topic_distance_matrix(texts, max_df=0.08, min_df=2, ngram_range=(1, 2)), atol=1e-6))

        X_leg = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 1), min_df=1, max_df=1.0).fit_transform(texts)
        D_leg = np.clip(1.0 - (X_leg @ X_leg.T).toarray(), 0.0, 1.0).astype(np.float32)
        np.fill_diagonal(D_leg, 0.0)

        g_new = fcluster(linkage(squareform(D_new, checks=False), method="average"), t=0.72, criterion="distance")
        g_leg = fcluster(linkage(squareform(D_leg, checks=False), method="average"), t=0.72, criterion="distance")

        def _non_singleton_purity(g, y_true):
            _, inv, cnts = np.unique(g, return_inverse=True, return_counts=True)
            yt = np.asarray(y_true)
            corr, tot = 0, 0
            for ci, csz in enumerate(cnts):
                if csz >= 2:
                    corr += int(np.bincount(yt[inv == ci]).max())
                    tot += int(csz)
            return corr / max(1, tot)

        self.assertGreater(_non_singleton_purity(g_new, y_topic), _non_singleton_purity(g_leg, y_topic))
        self.assertGreater(adjusted_rand_score(y_topic, g_new), adjusted_rand_score(y_topic, g_leg))

    def test_load_wpca_npz_roundtrip(self):
        import tempfile
        from pathlib import Path

        rng = np.random.RandomState(42)
        N, D = 72, 48
        Z = rng.randn(N, D).astype(np.float32)
        y = np.tile(np.arange(K), 4)
        prompts = np.repeat(np.arange(4), K)
        prm_fit = fit_shared_gaussian_lowram(Z, y, prompts, d_target=24, se_floor=0.12)

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "wPCA_bank.npz"
            np.savez_compressed(
                str(npz_path),
                mx=prm_fit["mx"].astype(np.float32),
                sx=prm_fit["sx"].astype(np.float32),
                mu=prm_fit["mx"].astype(np.float32),
                sd=prm_fit["sx"].astype(np.float32),
                W=prm_fit["W"].astype(np.float32),
                m=prm_fit["m"].astype(np.float32),
                lam=prm_fit["lam"].astype(np.float32),
                V_top64=prm_fit["V_top64"].astype(np.float32),
                layers=np.array([2, 4, 6, 8], dtype=np.int32),
            )

            loaded = load_wpca_npz(npz_path)
            self.assertEqual(loaded["mx"].dtype, np.float32)
            self.assertEqual(loaded["W"].dtype, np.float32)
            self.assertEqual(loaded["V_top64"].dtype, np.float32)
            self.assertEqual(loaded["m"].dtype, np.float64)
            self.assertEqual(loaded["lam"].dtype, np.float64)
            self.assertAlmostEqual(loaded["T1"], 2.40, places=5)
            self.assertAlmostEqual(loaded["Tg"], 2.35, places=5)
            self.assertAlmostEqual(loaded["ae"], 0.10, places=5)

            U = transform_lowram(Z[:18], loaded)
            groups = np.repeat(np.arange(1, 5), [5, 5, 5, 3])
            D_mat = np.full((18, 18), 0.2, dtype=np.float32)
            np.fill_diagonal(D_mat, 0.0)
            lp_dp = scores_exact_dp(U, groups, loaded, D_mat)
            self.assertEqual(lp_dp.shape, (18, K))
            self.assertTrue(np.all(np.isfinite(lp_dp)))

            bad_path = Path(tmpdir) / "bad_wpca.npz"
            np.savez(str(bad_path), mx=prm_fit["mx"])
            with self.assertRaises(ValueError):
                load_wpca_npz(bad_path)

if __name__ == "__main__":
    unittest.main()

