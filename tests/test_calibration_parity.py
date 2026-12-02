import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score

from namethatllm.ablation import pool_calibrated_log_probs
from namethatllm.config import find_checkpoints
from namethatllm.pipeline import load_bge_v2_blend_logits, load_v2_multires_log_probs
from namethatllm.postprocess import apply_claude_specialist_gate, damped_sinkhorn


def predict_from_artifact(lps_list, art, spec_log=None):
    """Reproduce calibrated inference blending using canonical namethatllm functions."""
    P_blend = pool_calibrated_log_probs(
        lps_list,
        art["model_names"],
        art["mean_T_m"],
        art["mean_w_m"],
        art["mean_T_global"],
        clip_min=float(art.get("clip_min", 1e-4)),
    )
    if spec_log is not None and float(art.get("mean_gw", 0.0)) > 0.0:
        P_blend = apply_claude_specialist_gate(
            P_mix=P_blend,
            R_main=P_blend,
            claude_spec_logits=spec_log,
            claude_classes=art["claude_classes"],
            gate_weight=float(art["mean_gw"]),
        )
    return damped_sinkhorn(P_blend, alpha=float(art.get("sinkhorn_alpha", 0.50)))


def test_calibration_artifact_matrix_parity():
    cache_path = (
        "kaggle_out_v88/local_eval_cache.npz"
        if os.path.exists("kaggle_out_v88/local_eval_cache.npz")
        else "kaggle_out_v87/local_eval_cache.npz"
    )
    bge_path = "reports/bge_v2_stage1_preds.npz"
    v2_path = "local_data/qwen3_14b_v2_s1best_s2frozen_bench1800_preds.npz"
    config_path = "configs/production_ensemble.json"
    if not os.path.exists(cache_path) or not os.path.exists(config_path):
        pytest.skip("Cache or config not found")

    with open(config_path, encoding="utf-8") as f:
        artifact = json.load(f)

    with np.load(cache_path, allow_pickle=True) as cache:
        y_unseen = cache["y_unseen"]
        spec_logits = cache["claude_spec_logits_u"]
        model_names_all = list(cache["model_names"])
        lp_by_name = {name: cache[f"m_{i}_unseen_lp"] for i, name in enumerate(model_names_all)}

    if "BGE-M3-v2" in artifact["model_names"]:
        if not os.path.exists(bge_path):
            pytest.skip("BGE-M3 v2 stage-1 predictions file not found")
        lp_by_name["BGE-M3-v2"] = load_bge_v2_blend_logits(bge_path, y_expected=y_unseen)

    if "Qwen3-14B-v2" in artifact["model_names"]:
        if not os.path.exists(v2_path):
            pytest.skip("Qwen3-14B-v2 predictions file not found")
        tr = float(artifact.get("twin_ratios", {}).get("qwen3_14b_inhouse_v2", 0.15))
        lp_by_name["Qwen3-14B-v2"] = load_v2_multires_log_probs(v2_path, twin_ratio=tr, y_expected=y_unseen)

    raw_lps = [lp_by_name[name] for name in artifact["model_names"]]

    P_inf_1 = predict_from_artifact(raw_lps, artifact, spec_logits)
    P_inf_2 = predict_from_artifact(raw_lps, artifact, spec_logits)

    assert np.allclose(P_inf_1.sum(axis=1), 1.0, atol=1e-6), "Row sums do not equal 1.0!"
    assert np.allclose(P_inf_1, P_inf_2, atol=1e-6), "Element-by-element probability mismatch!"

    bacc = balanced_accuracy_score(y_unseen, P_inf_1.argmax(axis=1))
    min_bacc = 0.610 if "Qwen3-14B-v2" in artifact["model_names"] else 0.595
    assert bacc > min_bacc, f"Accuracy {bacc:.4f} is below {min_bacc:.3f} threshold!"
    locked_oof = artifact.get("oof_metrics", {}).get("locked_damped_sinkhorn_bacc")
    if locked_oof is not None:
        assert abs(bacc - float(locked_oof)) < 1e-6


def test_v2_s1best_s2frozen_discovery_and_singleton_safety():
    """Verifies export_inhouse_qwen3_14b_v2_160k_s1best_s2frozen routes cleanly and singletons ignore centered_head."""
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "export_inhouse_qwen3_14b_v2_160k_s1best_s2frozen"
        ckpt.mkdir(parents=True)
        (ckpt / "adapter_model.safetensors").write_bytes(b"ok")
        (ckpt / "heads.safetensors").write_bytes(b"ok")
        ckpts = find_checkpoints(Path(td))
        assert ckpts.get("qwen3_14b_inhouse_v2") == ckpt

        npz_path = Path(td) / "v2_preds.npz"
        logits_plain = np.array([[2.0, 0.0, -1.0], [0.5, 1.5, -0.5]], dtype=np.float64)
        centered_lp = np.array([[0.0, 0.0, 0.0], [-2.0, -0.2, -3.0]], dtype=np.float64)
        active = np.array([False, True], dtype=bool)
        np.savez(
            npz_path,
            logits_plain=logits_plain,
            centered_lp_groups_085=centered_lp,
            centered_active_groups_085=active,
        )
        out = load_v2_multires_log_probs(npz_path, twin_ratio=0.15)
        from scipy.special import log_softmax

        # Row 0 is a singleton -> pure plain (exact log_softmax preservation without scaling)
        np.testing.assert_allclose(out[0], log_softmax(logits_plain[:1], axis=1)[0], atol=1e-5)
        # Row 1 is an active cluster -> normalized plain + centered log-linear blend
        expected_1 = log_softmax(0.85 * log_softmax(logits_plain[1:2], axis=1) + 0.15 * log_softmax(centered_lp[1:2], axis=1), axis=1)[0]
        np.testing.assert_allclose(out[1], expected_1, atol=1e-5)
