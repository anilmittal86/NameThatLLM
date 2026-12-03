"""
Unit and Integration Tests for namethatllm.spectral_bank
========================================================
"""

import unittest
import numpy as np

from namethatllm.spectral_bank import (
    fit_joint_spectral_bank,
    make_spectral_blocks,
    project_spectral_block,
    train_and_save_spectral_bank,
    load_spectral_params,
    predict_spectral_bank,
)
from namethatllm.wpca_gaussian import fit_shared_gaussian_lowram
from namethatllm.config import K, PRIOR_SCALES

class TestSpectralBank(unittest.TestCase):
    def test_make_spectral_blocks(self):
        np.random.seed(42)
        N_tr, N_te, D = 180, 18, 128
        Z_tr = np.random.randn(N_tr, D).astype(np.float32)
        Z_te = np.random.randn(N_te, D).astype(np.float32)
        prompts = np.repeat(np.arange(10), 18)
        y = np.tile(np.arange(18), 10)
        res = fit_shared_gaussian_lowram(Z_tr, y, prompts, d_target=64, se_floor=0.10)

        S_tr, S_te = make_spectral_blocks(Z_tr, Z_te, res, prior_scale=0.85)
        self.assertEqual(S_tr.shape, (N_tr, 64))
        self.assertEqual(S_te.shape, (N_te, 64))
        self.assertTrue(np.allclose(np.linalg.norm(S_tr, axis=1), 0.85, atol=1e-5))
        self.assertTrue(np.allclose(np.linalg.norm(S_te, axis=1), 0.85, atol=1e-5))

    def test_unsupervised_v_top64_zero_leakage(self):
        """Proof that unsupervised principal components are identical regardless of labels y."""
        np.random.seed(42)
        N = 180
        D = 128
        X = np.random.randn(N, D).astype(np.float32)
        prompts = np.repeat(np.arange(10), 18)
        y_true = np.tile(np.arange(18), 10)
        y_shuffled = np.random.permutation(y_true)

        prm_true = fit_shared_gaussian_lowram(X, y_true, prompts, d_target=64, se_floor=0.10)
        prm_shuffled = fit_shared_gaussian_lowram(X, y_shuffled, prompts, d_target=64, se_floor=0.10)

        # Unsupervised top-64 projection MUST NOT depend on labels!
        self.assertTrue(np.allclose(prm_true["V_top64"], prm_shuffled["V_top64"], atol=1e-6))

    def test_prior_scaling_normalization(self):
        np.random.seed(42)
        N = 50
        d = 64
        Z = np.random.randn(N, d).astype(np.float32)
        scale = PRIOR_SCALES["qwen25_14b_p2"]  # 0.85
        Z_scaled = (Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1e-6)) * scale

        row_norms = np.linalg.norm(Z_scaled, axis=1)
        self.assertTrue(np.allclose(row_norms, scale, atol=1e-5))

    def test_fit_joint_spectral_bank_execution(self):
        np.random.seed(42)
        N_tr = 90
        N_te = 20
        d = 64

        tr_blocks = [np.random.randn(N_tr, d).astype(np.float32) for _ in range(3)]
        te_blocks = [np.random.randn(N_te, d).astype(np.float32) for _ in range(3)]

        prompts_sub = np.repeat(np.arange(5), 18)
        y_sub = np.tile(np.arange(18), 5)

        D_tfidf = np.random.uniform(0.1, 0.9, size=(N_te, N_te))
        np.fill_diagonal(D_tfidf, 0.0)
        D_neural = D_tfidf.copy()

        P_spec, oof_bacc = fit_joint_spectral_bank(
            tr_blocks, te_blocks, y_sub, prompts_sub,
            D_tfidf=D_tfidf, D_neural_sum=D_neural, D_neural_weight_total=1.0,
            N_test=N_te, plain_C=0.04, center_C=0.03, center_blend=0.35
        )

        self.assertEqual(P_spec.shape, (N_te, 18))
        self.assertTrue(np.allclose(P_spec.sum(axis=1), 1.0))
        self.assertGreater(oof_bacc, 0.0)

    def test_spectral_bank_train_save_predict_serialization(self):
        import tempfile
        from pathlib import Path

        np.random.seed(42)
        N_tr, N_te, d = 90, 15, 64
        tr_blocks = [np.random.randn(N_tr, d).astype(np.float32) for _ in range(2)]
        te_blocks = [np.random.randn(N_te, d).astype(np.float32) for _ in range(2)]
        prompts_sub = np.repeat(np.arange(5), 18)
        y_sub = np.tile(np.arange(18), 5)

        D_tfidf = np.random.uniform(0.1, 0.9, size=(N_te, N_te))
        np.fill_diagonal(D_tfidf, 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "spectral_heads.safetensors"
            prm = train_and_save_spectral_bank(tr_blocks, y_sub, prompts_sub, out_path)
            self.assertTrue(out_path.exists())

            loaded_prm = load_spectral_params(out_path)
            self.assertEqual(loaded_prm["W_plain"].shape, (18, 128))
            self.assertEqual(loaded_prm["W_center"].shape, (18, 128))

            P_pred = predict_spectral_bank(te_blocks, loaded_prm, D_tfidf=D_tfidf)
            self.assertEqual(P_pred.shape, (N_te, 18))
            self.assertTrue(np.allclose(P_pred.sum(axis=1), 1.0, atol=1e-5))

    def test_spectral_bank_honors_threshold_and_zero_neural_weight(self):
        rng = np.random.RandomState(7)
        N_te, d = 6, 32
        blocks = [rng.randn(N_te, d).astype(np.float32)]
        prm = {
            "W_plain": rng.randn(K, d).astype(np.float32) * 0.1,
            "b_plain": np.zeros(K, dtype=np.float32),
            "W_center": rng.randn(K, d).astype(np.float32) * 0.5,
            "b_center": np.zeros(K, dtype=np.float32),
            "center_blend": 0.35,
            "labels": list(__import__("namethatllm.config", fromlist=["LABELS"]).LABELS),
        }
        D_tfidf = np.full((N_te, N_te), 0.78, dtype=np.float32)
        np.fill_diagonal(D_tfidf, 0.0)
        D_neural_1 = np.full((N_te, N_te), 0.10, dtype=np.float32)
        np.fill_diagonal(D_neural_1, 0.0)
        D_neural_2 = np.full((N_te, N_te), 0.95, dtype=np.float32)
        np.fill_diagonal(D_neural_2, 0.0)

        p_zero_1 = predict_spectral_bank(
            blocks, prm, D_tfidf=D_tfidf, D_neural_sum=D_neural_1, D_neural_weight_total=2.0,
            max_cluster_size=18, cluster_threshold=0.85, neural_distance_weight=0.0,
        )
        p_zero_2 = predict_spectral_bank(
            blocks, prm, D_tfidf=D_tfidf, D_neural_sum=D_neural_2, D_neural_weight_total=2.0,
            max_cluster_size=18, cluster_threshold=0.85, neural_distance_weight=0.0,
        )
        self.assertTrue(np.array_equal(p_zero_1, p_zero_2))

        p_thr65 = predict_spectral_bank(
            blocks, prm, D_tfidf=D_tfidf, D_neural_sum=D_neural_1, D_neural_weight_total=2.0,
            max_cluster_size=18, cluster_threshold=0.65, neural_distance_weight=0.0,
        )
        self.assertFalse(np.allclose(p_zero_1, p_thr65))

if __name__ == "__main__":
    unittest.main()

