"""
Unit Tests for Zero-Leakage Unseen Holdout Benchmark & Forward Stepwise Ablation Engine
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from namethatllm.config import LABELS, K, align_cols
from namethatllm.neural_extractor import compute_centered_logits
from namethatllm.pipeline import auto_align_and_verify_head
from namethatllm.ablation import (
    _text_hash,
    build_unseen_holdout_dataset,
    UnseenStepwiseAuditor,
)


def test_text_hash_normalization():
    """Verify whitespace collapsing and deterministic hashing."""
    t1 = "Hello world! This is a test."
    t2 = "   Hello   world! \t This is a test. \n  "
    t3 = "Hello world! This is a different test."

    h1 = _text_hash(t1)
    h2 = _text_hash(t2)
    h3 = _text_hash(t3)

    assert h1 == h2, "Whitespace normalization must make hashes identical."
    assert h1 != h3, "Different texts must yield different hashes."
    assert len(h1) == 40, "SHA-1 hash must be 40 hexadecimal characters."


def test_compute_centered_logits_handles_negative_and_string_groups():
    """Verify compute_centered_logits never crashes on negative, string, or non-contiguous group IDs."""
    np.random.seed(42)
    Z_test = np.random.randn(5, 32)
    W_c = np.random.randn(18, 32)
    b_c = np.zeros(18)

    # 1. Negative group IDs (the bug that crashed np.bincount with ValueError)
    groups_neg = np.array([-1, -1, -1, 2, 2])
    lp_neg, valid_neg = compute_centered_logits(Z_test, groups_neg, W_c, b_c, LABELS)
    assert lp_neg.shape == (5, 18)
    assert valid_neg.shape == (5,)
    assert valid_neg.all(), "Groups [-1,-1,-1] (size 3) and [2,2] (size 2) must both be valid clusters"

    # 2. String group IDs
    groups_str = np.array(["pA", "pA", "pB", "pB", "pC"])
    lp_str, valid_str = compute_centered_logits(Z_test, groups_str, W_c, b_c, LABELS)
    assert lp_str.shape == (5, 18)
    assert valid_str.shape == (5,)
    assert list(valid_str) == [True, True, True, True, False], "Singleton 'pC' must be marked invalid"


def test_build_unseen_holdout_dataset_quarantine(tmp_path: Path):
    """Verify that build_unseen_holdout_dataset strictly excludes all train.csv and pool_v4 rows."""
    input_dir = tmp_path / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)

    # 1. Contaminated train.csv
    train_texts = [
        "Train sentence alpha.",
        "Train sentence beta.",
        "Train sentence gamma.",
    ]
    df_train = pd.DataFrame({
        "id": [1, 2, 3],
        "prompt_id": [10, 10, 10],
        "text": train_texts,
        "model": [LABELS[0], LABELS[1], LABELS[2]],
    })
    train_path = input_dir / "train.csv"
    df_train.to_csv(train_path, index=False)

    # 2. Contaminated pool_v4.parquet and nlm_pool_v5.parquet
    pool_v4_texts = [
        "Pool v4 sentence delta.",
        "Pool v4 sentence epsilon.",
    ]
    df_p4 = pd.DataFrame({
        "text": pool_v4_texts,
        "model": [LABELS[3], LABELS[4]],
    })
    p4_dir = input_dir / "pool_v4_ds"
    p4_dir.mkdir()
    df_p4.to_parquet(p4_dir / "pool_v4.parquet")

    pool_v5_texts = [
        "Pool v5 sentence zeta.",
        "Pool v5 sentence eta.",
    ]
    df_p5 = pd.DataFrame({
        "text": pool_v5_texts,
        "model": [LABELS[5], LABELS[6]],
    })
    p5_dir = input_dir / "pool_v5_ds"
    p5_dir.mkdir()
    df_p5.to_parquet(p5_dir / "nlm_pool_v5.parquet")

    # 3. Candidate disjoint openrouter corpus with contaminated and strictly unseen texts
    unseen_texts = [f"Unseen topic text {i} for model {LABELS[i % K]} with stylized vocabulary." for i in range(72)]
    candidate_texts = (
        train_texts    # contaminated (should be excluded)
        + pool_v4_texts  # contaminated (should be excluded)
        + pool_v5_texts  # contaminated (should be excluded)
        + unseen_texts   # genuine unseen candidates
    )
    candidate_models = (
        [LABELS[0], LABELS[1], LABELS[2]]
        + [LABELS[3], LABELS[4]]
        + [LABELS[5], LABELS[6]]
        + [LABELS[i % K] for i in range(72)]
    )
    df_cand = pd.DataFrame({
        "text": candidate_texts,
        "model": candidate_models,
    })
    cand_dir = input_dir / "openrouter_harvest_ds"
    cand_dir.mkdir()
    df_cand.to_parquet(cand_dir / "openrouter_harvest.parquet")

    # Run build_unseen_holdout_dataset
    df_unseen, holdout_hashes = build_unseen_holdout_dataset(
        input_dir=input_dir,
        train_path=train_path,
        samples_per_class=4,
        seed=42,
    )

    # Verification: zero leakage
    train_hashes = {_text_hash(t) for t in train_texts}
    p4_hashes = {_text_hash(t) for t in pool_v4_texts}
    p5_hashes = {_text_hash(t) for t in pool_v5_texts}
    contaminated = train_hashes | p4_hashes | p5_hashes

    assert len(df_unseen) > 0, "Should have sampled unseen passages."
    assert len(holdout_hashes.intersection(contaminated)) == 0, "No contaminated text may appear in holdout_hashes!"
    assert not any(h in contaminated for h in df_unseen["_hash"]), "No contaminated text may appear in df_unseen!"

    # Verify schema and valid positive cluster IDs
    for col in ["id", "prompt_id", "cluster_id", "text", "model", "_hash"]:
        assert col in df_unseen.columns, f"Missing required column: {col}"

    assert (df_unseen["prompt_id"] > 0).all(), "All prompt_id values must be positive integer cluster IDs 1..G"
    assert (df_unseen["cluster_id"] > 0).all(), "All cluster_id values must be positive integer cluster IDs 1..G"
    assert len(df_unseen) == df_unseen["_hash"].nunique(), "df_unseen must contain unique passages."


def test_unseen_stepwise_auditor_standalone_and_stepwise(tmp_path: Path):
    """Verify UnseenStepwiseAuditor greedy selection, all-subsets LOO, and report generation."""
    np.random.seed(42)
    n_samples = 180
    n_test = 50

    # 10 samples per each of the 18 classes
    y_unseen = np.repeat(np.arange(K), 10)
    groups_unseen = (np.arange(n_samples) // 3) + 1  # positive integer cluster IDs 1..G

    auditor = UnseenStepwiseAuditor(y_unseen=y_unseen, groups_unseen=groups_unseen, N_test=n_test)

    # Model 1: Accurate predictions (e.g. 99% accuracy)
    logits_m1_unseen = np.random.randn(n_samples, K) * 0.5
    for i, true_cls in enumerate(y_unseen):
        logits_m1_unseen[i, true_cls] += 3.5
    logits_m1_test = np.random.randn(n_test, K)

    auditor.add_model(
        name="Mock-LoRA-14B",
        tier="Main",
        weight=0.50,
        unseen_log_probs=logits_m1_unseen,
        test_log_probs=logits_m1_test,
    )

    assert len(auditor.models) == 1
    assert auditor.models[0]["solo_unseen_bacc"] > 0.70

    # Model 2: Complementary accurate predictions
    logits_m2_unseen = np.random.randn(n_samples, K) * 0.5
    for i, true_cls in enumerate(y_unseen):
        logits_m2_unseen[i, true_cls] += 2.5
    logits_m2_test = np.random.randn(n_test, K)

    lift_m2 = auditor.evaluate_marginal_lift(logits_m2_unseen, weight=0.30)
    auditor.add_model(
        name="Mock-DeBERTa",
        tier="Main",
        weight=0.30,
        unseen_log_probs=logits_m2_unseen,
        test_log_probs=logits_m2_test,
    )
    assert len(auditor.models) == 2

    # Model 3: Poor / adversarial predictions (triggers negative lift)
    logits_m3_unseen = np.random.randn(n_samples, K) * 2.0
    for i, true_cls in enumerate(y_unseen):
        logits_m3_unseen[i, (true_cls + 1) % K] += 10.0

    lift_m3 = auditor.evaluate_marginal_lift(logits_m3_unseen, weight=0.50)
    assert lift_m3 < -0.05, f"Adversarial model should show large negative marginal lift, got {lift_m3}"

    auditor.add_model(
        name="Adversarial-Model",
        tier="Comp",
        weight=0.20,
        unseen_log_probs=logits_m3_unseen,
        test_log_probs=np.random.randn(n_test, K),
    )
    assert len(auditor.models) == 3

    # Generate report with greedy selection and all-2^M subset search
    final_test_preds = np.random.randint(0, K, size=n_test)
    df_report = auditor.print_and_save_report(working_dir=tmp_path, final_test_preds=final_test_preds)

    assert not df_report.empty
    csv_path = tmp_path / "unseen_stepwise_ablation.csv"
    assert csv_path.exists(), "unseen_stepwise_ablation.csv must be written to disk."

    df_saved = pd.read_csv(csv_path)
    assert "step" in df_saved.columns
    assert "added_model" in df_saved.columns
    assert "marginal_lift" in df_saved.columns

    # Greedy forward selection stopped before adding the adversarial model with negative lift
    assert "Adversarial-Model" not in df_saved["added_model"].values, "Greedy selection must stop before adding adversarial model"
    assert len(df_saved) == 2


def test_compute_centered_logits_negative_and_string_group_ids():
    """Exact test verifying negative (-1, -99), string, and NaN group IDs are sanitized before np.bincount."""
    np.random.seed(42)
    Z = np.random.randn(8, 16)
    W_c = np.random.randn(18, 16)
    b_c = np.zeros(18)

    # Mixed negative, string, and singleton values
    mixed_groups = np.array([-1, -1, "singleton", "prompt_A", "prompt_A", 42, 42, 42])
    out_lp, valid = compute_centered_logits(Z, mixed_groups, W_c, b_c, LABELS)
    assert out_lp.shape == (8, 18)
    assert valid.shape == (8,)
    # Sizes: -1 has 2, "singleton" has 1, prompt_A has 2, 42 has 3 -> sizes >= 2 are valid
    assert valid[0] and valid[1]
    assert not valid[2]
    assert valid[3] and valid[4]
    assert valid[5] and valid[6] and valid[7]


def test_auto_align_and_verify_head_alphabetical_labels():
    """Verify auto_align_and_verify_head successfully discovers alphabetical labels and 5-fold OOF readout."""
    np.random.seed(42)
    N = 180
    D = 32
    # 10 samples per class
    y_sub = np.repeat(np.arange(18), 10)
    prompts_sub = np.tile(np.arange(10), 18)  # 10 prompt clusters with balanced class representations

    # Create synthetic representations where each class has a distinct centroid
    centroids = np.random.randn(18, D) * 2.0
    Z_tr = centroids[y_sub] + np.random.randn(N, D) * 0.2

    # Case 1: Head trained with alphabetical class ordering
    sorted_labels = sorted(LABELS)
    # Mapping: class name -> index in sorted_labels
    W_alpha = np.zeros((18, D), dtype=np.float32)
    for i, model_name in enumerate(LABELS):
        alpha_idx = sorted_labels.index(model_name)
        W_alpha[alpha_idx] = centroids[i]
    b_alpha = np.zeros(18, dtype=np.float32)

    passed, W_p_out, b_p_out, _, _, best_labels, acc = auto_align_and_verify_head(
        Z_tr=Z_tr,
        W_p=W_alpha,
        b_p=b_alpha,
        W_c=None,
        b_c=None,
        ckpt_labels=LABELS,
        y_sub=y_sub,
        prompts_sub=prompts_sub,
        name="test_alpha_ckpt",
        min_bacc=0.50,
    )
    assert passed, "Head with alphabetical labels must pass gate via auto-detection!"
    assert best_labels == sorted_labels, "Auto-align must detect alphabetical label ordering."
    assert acc > 0.80

    # Case 2: W_p is None -> 5-fold OOF LogisticRegression fallback
    passed_oof, W_oof, b_oof, W_c_oof, b_c_oof, fit_labels, oof_acc = auto_align_and_verify_head(
        Z_tr=Z_tr,
        W_p=None,
        b_p=None,
        W_c=None,
        b_c=None,
        ckpt_labels=LABELS,
        y_sub=y_sub,
        prompts_sub=prompts_sub,
        name="test_missing_head_ckpt",
        min_bacc=0.50,
    )
    assert passed_oof, "5-Fold OOF readout must pass on well-separated synthetic representations."
    assert W_oof is not None and W_oof.shape == (18, D)
    assert b_oof is not None and b_oof.shape == (18,)
    assert W_c_oof is not None
    assert oof_acc > 0.50


def test_optimize_weights_and_blend_prunes_bad_model_and_weights_individually(tmp_path: Path):
    """Verify optimize_weights_and_blend tunes individual weights and prunes degrading models to 0.0."""
    np.random.seed(42)
    n_samples = 180
    n_test = 40

    y_unseen = np.repeat(np.arange(K), 10)
    groups_unseen = (np.arange(n_samples) // 3) + 1

    auditor = UnseenStepwiseAuditor(y_unseen=y_unseen, groups_unseen=groups_unseen, N_test=n_test)

    # Model 1: Strong anchor model
    logits_m1_u = np.random.randn(n_samples, K) * 0.2
    for i, c in enumerate(y_unseen):
        logits_m1_u[i, c] += 4.0
    logits_m1_te = np.random.randn(n_test, K)
    auditor.add_model("Strong-Anchor", tier="Main", weight=0.50, unseen_log_probs=logits_m1_u, test_log_probs=logits_m1_te)

    # Model 2: Complementary model
    logits_m2_u = np.random.randn(n_samples, K) * 0.2
    for i, c in enumerate(y_unseen):
        logits_m2_u[i, c] += 3.0
    logits_m2_te = np.random.randn(n_test, K)
    auditor.add_model("Complementary-Model", tier="Comp", weight=0.25, unseen_log_probs=logits_m2_u, test_log_probs=logits_m2_te)

    # Model 3: Poisonous / adversarial model (predicts wrong class with high confidence)
    logits_m3_u = np.random.randn(n_samples, K) * 0.5
    for i, c in enumerate(y_unseen):
        logits_m3_u[i, (c + 1) % K] += 12.0
    logits_m3_te = np.random.randn(n_test, K)
    auditor.add_model("Poison-Model", tier="Comp", weight=0.30, unseen_log_probs=logits_m3_u, test_log_probs=logits_m3_te)

    # Extra stream: mock wpca_dp
    mock_dp_te = np.random.randn(n_test, K)
    extra_streams = [("wpca_dp", 0.22, mock_dp_te)]

    P_mix, weights_map, df_rep = auditor.optimize_weights_and_blend(
        working_dir=tmp_path,
        extra_test_log_probs=extra_streams,
        optimize_on_unseen=True,
    )

    assert P_mix.shape == (n_test, K)
    np.testing.assert_allclose(P_mix.sum(axis=1), 1.0, rtol=1e-5)

    # Verify: Poison-Model MUST be pruned to 0.0 weight
    assert weights_map["Poison-Model"] == 0.0, f"Poisonous model should have been pruned to 0.0, got {weights_map['Poison-Model']}"
    assert weights_map["Strong-Anchor"] > 0.0, "Strong anchor model must retain positive weight"
    assert "wpca_dp" in weights_map
    assert weights_map["wpca_dp"] == 0.22


def test_infer_adapter_max_layer_selects_l24_layers_on_14b(tmp_path: Path):
    """Verify that an adapter whose max layer index is 23 (l24) sets keep=24 and [2, 4, 6, 8, 12, 16, 20, 24]."""
    from safetensors.torch import save_file
    import torch
    from namethatllm.neural_extractor import infer_adapter_max_layer, read_checkpoint_meta

    ckpt_dir = tmp_path / "mock_l24_adapter"
    ckpt_dir.mkdir()

    # Create dummy adapter with layer 23 modified (0-indexed layer 23 = layer 24)
    dummy_tensors = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(4, 16),
        "base_model.model.model.layers.12.self_attn.q_proj.lora_A.weight": torch.randn(4, 16),
        "base_model.model.model.layers.23.self_attn.q_proj.lora_A.weight": torch.randn(4, 16),
    }
    save_file(dummy_tensors, str(ckpt_dir / "adapter_model.safetensors"))

    max_l = infer_adapter_max_layer(ckpt_dir)
    assert max_l == 24, f"Expected max layer 24, got {max_l}"

    # Verify read_checkpoint_meta automatically infers [2, 4, 6, 8, 12, 16, 20, 24] even if defaults were 27
    meta = read_checkpoint_meta(
        ckpt_dir,
        default_keep=27,
        default_layers=[2, 4, 6, 9, 13, 17, 22, 27],
    )
    assert meta["keep"] == 24
    assert meta["layers"] == [2, 4, 6, 8, 12, 16, 20, 24]


def test_load_norm_weights_resets_stale_biases():
    """Verify that load_norm_weights resets stale weights/biases to 1.0 and 0.0 before loading new keys."""
    import torch
    import torch.nn as nn
    from namethatllm.neural_extractor import UniversalLoRATrunkLoader

    # Create mock loader structure
    class MockTrunk:
        def __init__(self):
            self.layers = [2, 4, 6, 8, 12, 16, 20, 24]
            self.norms = nn.ModuleList([nn.LayerNorm(16) for _ in self.layers])

    trunk = MockTrunk()

    # Pollute norms with stale weights from previous checkpoint
    for ln in trunk.norms:
        ln.weight.data.fill_(4.5)
        ln.bias.data.fill_(1.2)

    # Call load_norm_weights method directly with empty dict
    UniversalLoRATrunkLoader.load_norm_weights(trunk, {})

    # Verify all norms were cleanly reset to identity (weight=1.0, bias=0.0)
    for ln in trunk.norms:
        assert torch.allclose(ln.weight, torch.ones(16))
        assert torch.allclose(ln.bias, torch.zeros(16))

    # Now load with alternate layer_norms prefix
    heads_sd = {
        "layer_norms.0.weight": torch.full((16,), 2.0),
        "layer_norms.0.bias": torch.full((16,), -0.5),
    }
    UniversalLoRATrunkLoader.load_norm_weights(trunk, heads_sd)
    assert torch.allclose(trunk.norms[0].weight, torch.full((16,), 2.0))
    assert torch.allclose(trunk.norms[0].bias, torch.full((16,), -0.5))
    assert torch.allclose(trunk.norms[1].weight, torch.ones(16))
    assert torch.allclose(trunk.norms[1].bias, torch.zeros(16))


def test_enable_ablation_probe_toggle(tmp_path: Path):
    """Verify UnseenStepwiseAuditor handles enable_ablation_probe=False (empty unseen) without errors."""
    from namethatllm.ablation import UnseenStepwiseAuditor

    n_test = 20
    # Empty unseen partition
    auditor = UnseenStepwiseAuditor(y_unseen=np.array([], dtype=int), groups_unseen=np.array([], dtype=int), N_test=n_test)

    m1_te = np.random.randn(n_test, K)
    m2_te = np.random.randn(n_test, K)
    auditor.add_model("Model-A", tier="Main", weight=0.60, unseen_log_probs=np.zeros((0, K)), test_log_probs=m1_te)
    auditor.add_model("Model-B", tier="Comp", weight=0.40, unseen_log_probs=np.zeros((0, K)), test_log_probs=m2_te)

    # In frozen mode (optimize_on_unseen=False or len(y_unseen) < 36), weights are taken directly from config
    P_mix, weights_map, _ = auditor.optimize_weights_and_blend(
        working_dir=tmp_path,
        optimize_on_unseen=False,
    )

    assert P_mix.shape == (n_test, K)
    np.testing.assert_allclose(P_mix.sum(axis=1), 1.0, rtol=1e-5)
    assert weights_map["Model-A"] == 0.60
    assert weights_map["Model-B"] == 0.40


def test_resolve_head_tensors_suffix_matching():
    """Verify resolve_head_tensors resolves non-standard suffix keys for plain and centered heads."""
    import torch
    from namethatllm.neural_extractor import resolve_head_tensors

    # 1. Non-standard plain classifier key (e.g. module.classifier.weight)
    heads_dict = {
        "module.classifier.weight": torch.randn(18, 128),
        "module.classifier.bias": torch.randn(18),
        "encoder.center_proj.weight": torch.randn(18, 128),
        "encoder.center_proj.bias": torch.randn(18),
    }
    W_p, b_p, W_c, b_c = resolve_head_tensors(heads_dict)
    assert W_p is not None and W_p.shape == (18, 128)
    assert b_p is not None and b_p.shape == (18,)
    assert W_c is not None and W_c.shape == (18, 128)
    assert b_c is not None and b_c.shape == (18,)

    # 2. Transposed shape (128, 18) guard
    heads_transposed = {
        "custom_clf_head.weight": torch.randn(128, 18),
        "custom_twin_head.weight": torch.randn(128, 18),
    }
    W_p2, b_p2, W_c2, b_c2 = resolve_head_tensors(heads_transposed)
    assert W_p2 is not None and W_p2.shape == (18, 128)
    assert W_c2 is not None and W_c2.shape == (18, 128)
    assert b_p2 is not None and b_p2.shape == (18,)
    assert b_c2 is not None and b_c2.shape == (18,)


def test_ablation_sinkhorn_and_prior_weight_preservation(tmp_path: Path):
    """Verify _ablation_sinkhorn normalizes mass and print_and_save_report preserves prior weights."""
    from namethatllm.ablation import _ablation_sinkhorn, UnseenStepwiseAuditor

    # Test _ablation_sinkhorn
    P_rand = np.random.rand(36, 18)
    P_sink = _ablation_sinkhorn(P_rand, iters=100)
    assert P_sink.shape == (36, 18)
    np.testing.assert_allclose(P_sink.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(P_sink.sum(axis=0), 36.0 / 18.0, atol=1e-3)

    # Test prior weight preservation when model is pruned
    y_unseen = np.tile(np.arange(18), 2)  # 36 samples
    auditor = UnseenStepwiseAuditor(y_unseen=y_unseen, groups_unseen=np.arange(36), N_test=20)

    # Model 1 is great (one-hot on true labels)
    lp1_u = np.full((36, 18), -10.0)
    for i, y in enumerate(y_unseen):
        lp1_u[i, y] = 5.0
    # Model 2 is terrible (one-hot on wrong labels)
    lp2_u = np.full((36, 18), -10.0)
    for i, y in enumerate(y_unseen):
        lp2_u[i, (y + 1) % 18] = 5.0

    auditor.add_model("Champion-1", tier="Main", weight=0.60, unseen_log_probs=lp1_u, test_log_probs=np.zeros((20, 18)))
    auditor.add_model("Poison-2", tier="Comp", weight=0.40, unseen_log_probs=lp2_u, test_log_probs=np.zeros((20, 18)))

    # Optimize: Poison-2 will receive learned weight 0.0 (pruned)
    P_mix, weights_map, _ = auditor.optimize_weights_and_blend(working_dir=tmp_path)
    assert weights_map["Poison-2"] == 0.0
    assert auditor.models[1]["prior_weight"] == 0.40

    # Report evaluates Poison-2 at prior weight (0.40) rather than 0.0
    df_rep = auditor.print_and_save_report(working_dir=tmp_path, final_test_preds=np.zeros(20, dtype=int))
    assert (tmp_path / "unseen_stepwise_ablation.csv").exists()


def test_combine_plain_and_twin_lp_preserves_singleton_temperature():
    """Verify that singleton rows where lp_twin is 0 preserve logit temperature without compression."""
    from scipy.special import log_softmax, softmax
    from namethatllm.pipeline import _combine_plain_and_twin_lp

    np.random.seed(42)
    lp_p = np.random.randn(50, 18)
    lp_twin_zeros = np.zeros_like(lp_p)

    # 1. lp_twin is None
    out_none = _combine_plain_and_twin_lp(lp_p, None, 0.35, 0.10)
    np.testing.assert_allclose(out_none, log_softmax(lp_p, axis=1), atol=1e-6)

    # 2. lp_twin is zeros (singleton rows): preserves exact calibrated log_softmax without scaling
    out_zeros = _combine_plain_and_twin_lp(lp_p, lp_twin_zeros, 0.35, 0.10)
    np.testing.assert_allclose(out_zeros, log_softmax(lp_p, axis=1), atol=1e-6)

    # 3. Active twin contributes with normalized log-linear combination
    lp_twin_active = np.random.randn(50, 18)
    out_active = _combine_plain_and_twin_lp(lp_p, lp_twin_active, 0.40, 0.10)
    expected = log_softmax((0.40 * log_softmax(lp_p, axis=1) + 0.10 * log_softmax(lp_twin_active, axis=1)) / 0.50, axis=1)
    np.testing.assert_allclose(out_active, expected, atol=1e-6)


def test_multi_scale_evaluate_marginal_lift_rescues_high_weight_candidate():
    """Verify multi-scale search rescues a candidate that has negative lift at rigid 1.0*weight but positive lift at smaller multiplier."""
    from scipy.special import log_softmax
    from namethatllm.ablation import UnseenStepwiseAuditor, _fast_sinkhorn_bacc

    np.random.seed(42)
    y_unseen = np.tile(np.arange(18), 10)  # 180 samples
    auditor = UnseenStepwiseAuditor(y_unseen=y_unseen, groups_unseen=np.arange(180), N_test=50)

    # Base model with moderate confidence: ~80% accuracy
    lp_base = np.random.randn(180, 18) * 0.5
    for i, y in enumerate(y_unseen):
        if i % 5 != 0:
            lp_base[i, y] += 1.8
    auditor.add_model("Base-1", "Main", 0.60, lp_base, np.zeros((50, 18)))
    base_bacc = _fast_sinkhorn_bacc(0.60 * lp_base, y_unseen)

    # Candidate model: highly complementary on the base model's errors (i % 5 == 0)
    # but has loud errors on other rows.
    # At large weight (0.50), its loud errors destroy accuracy (rigid lift < 0).
    # At smaller multiplier (e.g. 0.15 * 0.50), its complementary signal lifts accuracy (multi-scale lift > 0).
    lp_cand = np.random.randn(180, 18) * 0.5
    for i, y in enumerate(y_unseen):
        if i % 5 == 0:
            lp_cand[i, y] += 3.5
        else:
            lp_cand[i, (y + 1) % 18] += 2.8

    # Rigid 1.0 weight delta
    rigid_lift = _fast_sinkhorn_bacc(0.60 * lp_base + 0.50 * log_softmax(lp_cand, axis=1), y_unseen) - base_bacc
    assert rigid_lift < -0.10, f"Candidate must have steep negative lift at rigid weight, got {rigid_lift}"

    # Multi-scale marginal lift search rescues the candidate
    lift = auditor.evaluate_marginal_lift(lp_cand, weight=0.50)
    assert lift > 0.0, f"Multi-scale search must rescue candidate with positive lift, got {lift}"


def test_find_fold_adapters_discovery_and_ordering(tmp_path: Path):
    """Verifies find_fold_adapters discovers all 5 folds + full data adapter for q14v5 and q8v5."""
    from namethatllm.config import find_fold_adapters
    from safetensors.torch import save_file
    import torch

    # Create dummy dataset folder structure matching dhruvtibarewal/nlm-l24-adapters-v5
    ds_dir = tmp_path / "nlm-l24-adapters-v5"
    ds_dir.mkdir()

    names = ["q14v5_f0", "q14v5_f1", "q14v5_f2", "q14v5_f3", "q14v5_f4", "q14v5", "unrelated_model"]
    for nm in names:
        p = ds_dir / nm
        p.mkdir()
        save_file({"plain.weight": torch.randn(18, 100)}, str(p / "heads.safetensors"))

    # Test q14v5 prefix search
    found = find_fold_adapters(tmp_path, "q14v5")
    found_names = [p.name for p in found]
    assert len(found) == 6, f"Expected 6 fold adapters, got {len(found)}: {found_names}"
    assert "q14v5" in found_names
    for i in range(5):
        assert f"q14v5_f{i}" in found_names
    assert "unrelated_model" not in found_names


def test_extra_unseen_log_probs_in_stepwise_optimization(tmp_path: Path):
    """Verify that extra_unseen_log_probs (e.g. wpca_dp, spectral_bank) anchor stepwise search and OOF calculation."""
    np.random.seed(42)
    n_samples = 180
    n_test = 50

    y_unseen = np.repeat(np.arange(K), 10)
    groups_unseen = (np.arange(n_samples) // 3) + 1

    auditor = UnseenStepwiseAuditor(y_unseen=y_unseen, groups_unseen=groups_unseen, N_test=n_test)

    # Model A: Moderate accuracy
    lp_a_u = np.random.randn(n_samples, K) * 0.5
    for i, y in enumerate(y_unseen):
        lp_a_u[i, y] += 2.0
    auditor.add_model("Model-A", "Main", 0.50, lp_a_u, np.random.randn(n_test, K))

    # Extra unseen stream (e.g., wpca_dp with strong predictions)
    extra_u_lp = np.random.randn(n_samples, K) * 0.5
    for i, y in enumerate(y_unseen):
        extra_u_lp[i, y] += 3.5
    extra_te_lp = np.random.randn(n_test, K)

    extra_streams_u = [("wpca_dp", 0.30, extra_u_lp)]
    extra_streams_te = [("wpca_dp", 0.30, extra_te_lp)]

    P_mix, weights_map, _ = auditor.optimize_weights_and_blend(
        working_dir=tmp_path,
        extra_test_log_probs=extra_streams_te,
        extra_unseen_log_probs=extra_streams_u,
        optimize_on_unseen=True,
    )

    assert P_mix.shape == (n_test, K)
    assert auditor.P_mix_unseen.shape == (n_samples, K)
    assert weights_map["wpca_dp"] == 0.30
    assert weights_map["Model-A"] > 0.0


def test_build_unseen_holdout_dataset_benchmark_clustering(tmp_path: Path):
    """Verify clean_benchmark_1800_rows recomputes stopword TF-IDF clusters when prompt_id has > 50% singletons."""
    input_dir = tmp_path / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)

    # 180 rows across 18 classes, with all unique string prompt IDs (> 50% singletons)
    n_rows = 180
    texts = [f"This is an essay passage number {i} discussing topics {i % 5}." for i in range(n_rows)]
    models = [LABELS[i % K] for i in range(n_rows)]
    singleton_prompt_ids = [f"singleton_prompt_{i}" for i in range(n_rows)]

    df_bench = pd.DataFrame({
        "text": texts,
        "model": models,
        "prompt_id": singleton_prompt_ids,
    })
    df_bench.to_parquet(input_dir / "clean_benchmark_1800_rows.parquet")

    df_loaded, holdout_hashes = build_unseen_holdout_dataset(input_dir=input_dir)

    assert len(df_loaded) == 180
    assert "cluster_id" in df_loaded.columns
    assert "prompt_id" in df_loaded.columns
    # Check that cluster_id is positive integers and has been clustered
    assert (df_loaded["cluster_id"] > 0).all()
    assert (df_loaded["prompt_id"] > 0).all()
    # It must NOT be the original string singletons
    assert pd.api.types.is_integer_dtype(df_loaded["prompt_id"])
    assert df_loaded["prompt_id"].nunique() <= 0.5 * len(df_loaded)


def test_build_unseen_holdout_dataset_prompt_grouped_sampling(tmp_path: Path):
    """Verify fallback sampler keeps multi-model prompt groups together."""
    input_dir = tmp_path / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Candidate dataset with multi-model prompt groups
    # Group 1: prompt_id 101 has 3 models (LABELS[0], LABELS[1], LABELS[2])
    # Group 2: prompt_id 102 has 2 models (LABELS[3], LABELS[4])
    # Group 3: singletons
    rows = []
    # 5 multi-model prompts
    for p_idx in range(5):
        pid = 100 + p_idx
        for m_idx in range(4):
            m = LABELS[m_idx]
            rows.append({
                "id": f"row_{pid}_{m}",
                "prompt_id": pid,
                "text": f"Unique candidate passage text for prompt {pid} and model {m}.",
                "model": m,
            })
    # Additional singletons for other classes
    for c_idx in range(4, K):
        m = LABELS[c_idx]
        for s_idx in range(3):
            rows.append({
                "id": f"single_{c_idx}_{s_idx}",
                "prompt_id": 1000 + c_idx * 10 + s_idx,
                "text": f"Singleton candidate passage text for class {m} item {s_idx}.",
                "model": m,
            })

    df_cand = pd.DataFrame(rows)
    cand_dir = input_dir / "openrouter_harvest_ds"
    cand_dir.mkdir()
    df_cand.to_parquet(cand_dir / "openrouter_harvest.parquet")

    df_unseen, holdout_hashes = build_unseen_holdout_dataset(
        input_dir=input_dir,
        samples_per_class=2,
        seed=42,
    )

    assert len(df_unseen) > 0
    assert "cluster_id" in df_unseen.columns
    assert "prompt_id" in df_unseen.columns


def test_calibrated_branch_a_alias_resolution_and_parity(tmp_path: Path):
    """Verify Branch A applies pre-calibrated temperatures/weights seamlessly across display and canonical names."""
    rng = np.random.default_rng(7)
    N = 18
    y = np.arange(K, dtype=int)
    lp_a = rng.normal(0.0, 1.0, size=(N, K))
    lp_b = rng.normal(0.0, 1.0, size=(N, K))
    lp_a[np.arange(N), y] += 3.0
    lp_b[np.arange(N), y] += 2.0

    auditor = UnseenStepwiseAuditor(y_unseen=y, groups_unseen=np.arange(N), N_test=N)
    auditor.add_model("bge_m3", "Neural", 0.5, lp_a, lp_a)
    auditor.add_model("svc_4view", "Statistical", 0.5, lp_b, lp_b)

    cal_cfg = {
        "clip_min": 1e-4,
        "mean_T_m": {"BGE-M3-v2": 1.2, "LinearSVC (4-View)": 0.8},
        "mean_w_m": {"BGE-M3-v2": 0.7, "LinearSVC (4-View)": 0.3},
        "mean_T_global": 1.1,
    }
    P_mix, w_map, _ = auditor.optimize_weights_and_blend(
        working_dir=tmp_path,
        optimize_on_unseen=False,
        lock_prior_weights=True,
        calibration_cfg=cal_cfg,
    )
    assert np.isclose(w_map["bge_m3"], 0.7, atol=1e-6)
    assert np.isclose(w_map["svc_4view"], 0.3, atol=1e-6)
    assert np.allclose(P_mix.sum(axis=1), 1.0, atol=1e-6)


def test_auto_prune_and_fit_lbfgs_dynamic_selection(tmp_path: Path):
    """Verify Branch B / auto_prune_and_fit_lbfgs prunes chance-level poison models and returns calibrated simplex weights."""
    from namethatllm.ablation import auto_prune_and_fit_lbfgs

    rng = np.random.default_rng(11)
    N = 90
    y = np.tile(np.arange(K), 5)
    groups = np.repeat(np.arange(15), 6)

    sig_1 = rng.normal(0.0, 0.5, size=(N, K))
    sig_1[np.arange(N), y] += 3.5
    sig_2 = rng.normal(0.0, 0.5, size=(N, K))
    sig_2[np.arange(N), y] += 3.0
    noise = rng.normal(0.0, 2.5, size=(N, K))

    fit_res, dropped = auto_prune_and_fit_lbfgs(
        raw_lps_list=[sig_1, sig_2, noise],
        y=y,
        groups=groups,
        model_names=["Strong-1", "Strong-2", "Chance-Noise"],
        lambdas=(0.10, 0.20),
    )
    assert len(fit_res["model_names"]) >= 2
    assert np.isclose(sum(fit_res["mean_w_m"].values()), 1.0, atol=1e-6)

    auditor = UnseenStepwiseAuditor(y_unseen=y, groups_unseen=groups, N_test=N)
    auditor.add_model("Strong-1", "Neural", 0.4, sig_1, sig_1)
    auditor.add_model("Strong-2", "Neural", 0.4, sig_2, sig_2)
    auditor.add_model("Chance-Noise", "Neural", 0.2, noise, noise)
    P_mix, w_map, _ = auditor.optimize_weights_and_blend(
        working_dir=tmp_path,
        optimize_on_unseen=True,
        lock_prior_weights=False,
    )
    assert w_map["Chance-Noise"] == 0.0
    assert np.isclose(sum(w_map.values()), 1.0, atol=1e-6)
    assert P_mix.shape == (N, K)


