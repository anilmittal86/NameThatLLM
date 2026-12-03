"""
Unit Tests for namethatllm.glm_likelihood & Stage 2.25 Wiring
==============================================================
"""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from namethatllm.config import K, LAB2I, LABELS, softmax
from namethatllm.glm_likelihood import (
    GLM_54_FEATURE_NAMES,
    apply_glm_marginal_odds,
    compute_glm_llr_3,
    extract_glm_54_features,
    fit_glm_view2b_calibrator,
    run_glm_segrun_stage,
    select_glm_candidates,
)
from namethatllm.postprocess import (
    apply_cluster_uniqueness_repulsion,
    apply_unified_handwriting_shield,
    damped_sinkhorn,
    run_full_inference_pipeline,
)


class TestGLMLikelihood(unittest.TestCase):
    def test_extract_glm_54_features_parity(self):
        rng = np.random.RandomState(42)
        seq53_short = rng.randn(40, 4).astype(np.float32)
        seq53_short[:, 1] = np.abs(seq53_short[:, 1]) + 0.5
        seq53_short[:, 2] = seq53_short[:, 1] ** 2 + 0.25
        seq53_short[:, 3] = rng.randint(0, 50, size=40).astype(np.float32)

        seqfl_short = seq53_short.copy()
        seqfl_short[:, 0] -= 0.2

        seq53_long = rng.randn(320, 4).astype(np.float32)
        seq53_long[:, 1] = np.abs(seq53_long[:, 1]) + 0.5
        seq53_long[:, 2] = seq53_long[:, 1] ** 2 + 0.25
        seq53_long[:, 3] = rng.randint(0, 50, size=320).astype(np.float32)
        seqfl_long = seq53_long.copy()

        # Mutate tokens past max_tokens=256 to verify strict prefix truncation
        seq53_long_mut = seq53_long.copy()
        seq53_long_mut[256:, 0] += 50.0
        seqfl_long_mut = seqfl_long.copy()
        seqfl_long_mut[256:, 0] -= 50.0

        X1, names1 = extract_glm_54_features([seq53_short, seq53_long], [seqfl_short, seqfl_long], max_tokens=256)
        X2, names2 = extract_glm_54_features([seq53_short, seq53_long_mut], [seqfl_short, seqfl_long_mut], max_tokens=256)

        self.assertEqual(X1.shape, (2, 54))
        self.assertEqual(X1.dtype, np.float32)
        self.assertEqual(len(names1), 54)
        self.assertListEqual(names1, GLM_54_FEATURE_NAMES)
        self.assertListEqual(names1, names2)
        self.assertTrue(np.all(np.isfinite(X1)))
        self.assertTrue(np.array_equal(X1, X2), "Tokens beyond max_tokens=256 must not affect extracted features")

        # Short passage (len=40 < 64) early_late_delta must be 0.0
        eld_idx = names1.index("glm53:early_late_delta")
        self.assertEqual(float(X1[0, eld_idx]), 0.0)

        # Verify flat offsets path matches list-of-arrays path bit-exact
        flat53 = np.vstack([seq53_short, seq53_long])
        flatfl = np.vstack([seqfl_short, seqfl_long])
        off = np.array([0, 40, 360], dtype=np.int64)
        X_off, _ = extract_glm_54_features(flat53, flatfl, max_tokens=256, offsets_glm53=off, offsets_flash=off)
        self.assertTrue(np.array_equal(X1, X_off))

    def test_select_glm_candidates_ranking_and_coverage(self):
        N = 8
        # Row 2 & Row 5 have identical GLM sum (0.30), but Row 5 concentrates remainder on claude-fable-5
        P = np.zeros((N, K), dtype=np.float64)
        P[:, 0] = 1.0
        i_53, i_fl, i_fab = LAB2I["glm-5.3"], LAB2I["glm-5.3-flash"], LAB2I["claude-fable-5"]

        P[0, :] = 0.0
        P[0, i_53], P[0, 0] = 0.60, 0.40
        P[1, :] = 0.0
        P[1, i_fl], P[1, 0] = 0.50, 0.50
        P[2, :] = 0.0
        P[2, i_53], P[2, i_fl], P[2, i_fab], P[2, 0] = 0.20, 0.10, 0.01, 0.69
        P[5, :] = 0.0
        P[5, i_53], P[5, i_fl], P[5, i_fab], P[5, 0] = 0.20, 0.10, 0.60, 0.10

        cand_3 = select_glm_candidates(P, coverage=0.375, queue_policy="glm_plus_fable")
        self.assertEqual(len(cand_3), 3)
        self.assertListEqual(list(cand_3), [0, 1, 5])

        cand_all = select_glm_candidates(P, coverage=1.0, queue_policy="glm_mass")
        self.assertEqual(len(cand_all), N)

    def test_apply_glm_marginal_odds_sparse_and_preserves_unscored(self):
        rng = np.random.RandomState(42)
        N = 6
        P0 = softmax(rng.randn(N, K), axis=1)
        llr = np.zeros((N, K), dtype=np.float64)
        i_53, i_fl = LAB2I["glm-5.3"], LAB2I["glm-5.3-flash"]
        llr[:, i_53] = 3.5
        llr[:, i_fl] = -1.2
        scored_mask = np.array([True, False, True, False, False, True], dtype=bool)

        P1 = apply_glm_marginal_odds(P0, llr, scored_mask, beta=1.0)
        self.assertTrue(np.allclose(P1.sum(axis=1), 1.0, atol=1e-6))

        # Unscored rows remain bit-exact untouched
        self.assertTrue(np.array_equal(P1[~scored_mask], P0[~scored_mask]))

        # On scored rows: GLM-5.3 boosted, non-GLM pairwise odds ratios strictly preserved
        for r in np.flatnonzero(scored_mask):
            self.assertGreater(P1[r, i_53] / P1[r, 0], P0[r, i_53] / P0[r, 0])
            ratio_before = P0[r, 1] / P0[r, 2]
            ratio_after = P1[r, 1] / P1[r, 2]
            self.assertAlmostEqual(ratio_before, ratio_after, places=6)

    def test_run_full_inference_pipeline_stage225_order(self):
        N = 4
        i_53, i_other = LAB2I["glm-5.3"], 0
        logits = np.full((N, K), -4.0, dtype=np.float64)
        logits[0, i_53], logits[0, i_other] = 1.5, 1.8  # Slightly favors class 0 until Stage 2.25 pushes it to glm-5.3
        logits[1, i_53], logits[1, i_other] = 1.6, 1.5  # Borderline glm-5.3 vs class 0
        logits[2, 5] = 4.0
        logits[3, 9] = 4.0
        P0 = softmax(logits, axis=1)

        groups = np.array([1, 1, 2, 3], dtype=int)
        llr = np.zeros((N, K), dtype=np.float64)
        llr[0, i_53] = 2.5
        scored_mask = np.array([True, False, False, False], dtype=bool)

        post_cfg = {
            "claude_specialist_weight": 0.0,
            "curly_quote_multiplier": 1.0,
            "enable_typobayes": False,
            "glm_likelihood_beta": 1.0,
            "cluster_repulsion_strength": 0.45,
            "cluster_repulsion_iters": 6,
            "cluster_repulsion_damping": 0.5,
            "cluster_repulsion_min_size": 2,
            "max_cluster_size": 18,
            "sinkhorn_mode": "damped",
            "sinkhorn_alpha": 0.50,
            "sinkhorn_iterations": 20,
        }
        texts = ["plain neutral text"] * N

        P_pipe = run_full_inference_pipeline(
            P0, texts, post_cfg, groups=groups, glm_llr_3=llr, glm_scored_mask=scored_mask
        )

        # Manual Stage 2 -> Stage 2.25 -> Stage 2.5 -> Stage 3 parity
        P_s2 = apply_unified_handwriting_shield(P0, texts, curly_quote_multiplier=1.0)
        P_s225 = apply_glm_marginal_odds(P_s2, llr, scored_mask, beta=1.0)
        P_s25 = apply_cluster_uniqueness_repulsion(
            P_s225, groups, strength=0.45, iters=6, damping=0.5, min_cluster_size=2, max_cluster_size=18
        )
        P_expected = damped_sinkhorn(P_s25, alpha=0.50, iters=20)

        self.assertTrue(np.allclose(P_pipe, P_expected, atol=1e-6))
        # Stage 2.25 pushed row 0 cleanly to glm-5.3 before repulsion resolved row 0 vs row 1
        self.assertEqual(int(P_pipe[0].argmax()), i_53)

    def test_small_test_guard_skips_segrun_cleanly(self):
        P = np.full((3, K), 1.0 / K, dtype=np.float64)
        with patch("namethatllm.glm_likelihood.subprocess.run") as mock_sub:
            llr, mask = run_glm_segrun_stage(
                P_pre_glm=P,
                test_texts=["a", "b", "c"],
                test_ids=["t0", "t1", "t2"],
                train_path=Path("nonexistent_train.csv"),
                input_dir=Path("."),
                glm_cfg={"enabled": True, "skip_on_small_test": True},
                pipeline_start_time=0.0,
            )
            mock_sub.assert_not_called()
            self.assertIsNone(llr)
            self.assertIsNone(mask)

    def test_fit_and_compute_glm_llr3_synthetic_roundtrip(self):
        import tempfile

        rng = np.random.RandomState(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            glm_dir = tmp / "glm_likelihood"
            glm_dir.mkdir(parents=True, exist_ok=True)

            rows = []
            sc53_list, scfl_list, off = [], [], [0]
            for i in range(60):
                lbl = "glm-5.3" if i < 15 else ("glm-5.3-flash" if i < 30 else LABELS[i % 15])
                gid = f"id_{i:03d}"
                rows.append({"id": gid, "prompt_id": i % 10, "model": lbl, "text": f"text {i}"})
                n_t = 50
                s53 = rng.randn(n_t, 4).astype(np.float32)
                sfl = rng.randn(n_t, 4).astype(np.float32)
                if lbl == "glm-5.3":
                    s53[:, 0] += 1.2
                elif lbl == "glm-5.3-flash":
                    sfl[:, 0] += 1.2
                s53[:, 1] = np.abs(s53[:, 1]) + 0.5
                s53[:, 2] = s53[:, 1] ** 2 + 0.25
                s53[:, 3] = np.abs(s53[:, 3])
                sfl[:, 1] = np.abs(sfl[:, 1]) + 0.5
                sfl[:, 2] = sfl[:, 1] ** 2 + 0.25
                sfl[:, 3] = np.abs(sfl[:, 3])
                sc53_list.append(s53)
                scfl_list.append(sfl)
                off.append(off[-1] + n_t)

            train_csv = tmp / "train.csv"
            pd.DataFrame(rows).to_csv(train_csv, index=False)
            ids_arr = np.array([r["id"] for r in rows])
            off_arr = np.array(off, dtype=np.int64)
            np.savez(glm_dir / "glm53_prefix_scores.npz", ids=ids_arr, scores=np.vstack(sc53_list), offsets=off_arr)
            np.savez(glm_dir / "glm53flash_prefix_scores.npz", ids=ids_arr, scores=np.vstack(scfl_list), offsets=off_arr)

            cal = fit_glm_view2b_calibrator(train_csv, input_dir=tmp, max_tokens=256)
            X_test, _ = extract_glm_54_features(sc53_list[:5], scfl_list[:5], max_tokens=256)
            llr_3 = compute_glm_llr_3(cal, X_test)
            self.assertEqual(llr_3.shape, (5, K))
            self.assertTrue(np.all(np.isfinite(llr_3)))
            other_cols = [c for c in range(K) if c not in (LAB2I["glm-5.3"], LAB2I["glm-5.3-flash"])]
            self.assertTrue(np.all(llr_3[:, other_cols] == 0.0))


if __name__ == "__main__":
    unittest.main()
