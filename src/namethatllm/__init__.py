"""
Name That LLM - Authorship Attribution Engine
==============================================
Ensemble package for LLM passage attribution.
"""

__version__ = "0.42.0"

from .config import (
    LABELS, K, LAB2I, FAMILIES, align_cols, log_softmax, softmax,
    resolve_dataset_paths, resolve_all_pool_files, validate_production_assets
)
from .lexical_engine import (
    run_lexical_engine,
    train_lexical_engine,
    save_lexical_bundle,
    load_lexical_bundle,
    predict_lexical_engine,
    extract_handwriting_features,
    extract_handwriting_and_orthographic_features,
    fit_handwriting_model,
    shape_text,
    function_text,
    FUNCTION_WORDS,
    STOP_WORDS
)
from .neural_extractor import (
    forward_and_pool_batch,
    load_head_file,
    resolve_head_tensors,
    merge_lora,
    in_place_copy,
    compute_centered_logits,
    UniversalLoRATrunkLoader,
    read_checkpoint_meta,
    infer_adapter_max_layer,
    extract_deberta_checkpoint
)
from .wpca_gaussian import (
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
from .spectral_bank import (
    fit_joint_spectral_bank,
    make_spectral_blocks,
    project_spectral_block,
    save_spectral_params,
    load_spectral_params,
    train_and_save_spectral_bank,
    predict_spectral_bank,
)
from .trainer import (
    MultiLayerLoRAClassifier,
    compute_two_stage_loss,
    PromptGroupBatchSampler,
    export_compatible_checkpoint,
    run_training_pipeline
)
from .postprocess import (
    blend_main_and_complementary,
    apply_claude_specialist_gate,
    build_orthographic_penalty_matrix,
    apply_unified_handwriting_shield,
    apply_curly_quote_shield,
    apply_cluster_uniqueness_repulsion,
    damped_sinkhorn,
    sinkhorn_balancing,
    generate_submission
)
from .glm_likelihood import (
    extract_glm_54_features,
    fit_glm_view2b_calibrator,
    select_glm_candidates,
    compute_glm_llr_3,
    apply_glm_marginal_odds,
    run_glm_segrun_stage,
)
from .ablation import (
    _text_hash,
    build_unseen_holdout_dataset,
    UnseenStepwiseAuditor
)
from .pipeline import run_submission_pipeline, auto_align_and_verify_head

__all__ = [
    "__version__",
    "LABELS", "K", "LAB2I", "FAMILIES", "align_cols", "log_softmax", "softmax",
    "resolve_dataset_paths", "resolve_all_pool_files", "validate_production_assets",
    "run_lexical_engine", "train_lexical_engine", "save_lexical_bundle", "load_lexical_bundle", "predict_lexical_engine",
    "extract_handwriting_features", "extract_handwriting_and_orthographic_features",
    "fit_handwriting_model", "shape_text", "function_text", "FUNCTION_WORDS", "STOP_WORDS",
    "forward_and_pool_batch", "load_head_file", "resolve_head_tensors", "merge_lora", "in_place_copy",
    "compute_centered_logits", "UniversalLoRATrunkLoader", "read_checkpoint_meta", "extract_deberta_checkpoint",
    "fit_shared_gaussian_lowram", "transform_lowram", "ExactAuthorPosterior",
    "split_oversized_clusters_dist", "compute_topic_distance_matrix", "scores_exact_dp", "train_and_save_wpca", "load_wpca_params",
    "load_wpca_npz", "save_wpca_bundle", "load_wpca_bundle",
    "fit_joint_spectral_bank", "make_spectral_blocks", "project_spectral_block", "save_spectral_params",
    "load_spectral_params", "train_and_save_spectral_bank", "predict_spectral_bank",
    "MultiLayerLoRAClassifier", "compute_two_stage_loss", "PromptGroupBatchSampler",
    "export_compatible_checkpoint", "run_training_pipeline",
    "blend_main_and_complementary", "apply_claude_specialist_gate",
    "build_orthographic_penalty_matrix", "apply_unified_handwriting_shield",
    "apply_curly_quote_shield", "apply_cluster_uniqueness_repulsion", "damped_sinkhorn", "sinkhorn_balancing", "generate_submission",
    "extract_glm_54_features", "fit_glm_view2b_calibrator", "select_glm_candidates", "compute_glm_llr_3", "apply_glm_marginal_odds", "run_glm_segrun_stage",
    "_text_hash", "build_unseen_holdout_dataset", "UnseenStepwiseAuditor",
    "run_submission_pipeline", "auto_align_and_verify_head"
]
