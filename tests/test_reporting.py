"""Tests for modular telemetry, institutional light-theme reporting, calibration, and Modal sync."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

WORKSPACE_DIR = Path(__file__).resolve().parents[1]
if str(WORKSPACE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR / "src"))
if str(WORKSPACE_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR / "scripts"))

from namethatllm.config import LABELS  # noqa: E402
from namethatllm.trainer import _step_with_grad_guard, generate_run_reports, run_training_pipeline  # noqa: E402
from namethatllm.training.evaluation import compute_detailed_metrics  # noqa: E402

EXPECTED_CHARTS = (
    "01_class_balance.png",
    "02_length_distribution.png",
    "03_centroid_similarity.png",
    "04_feature_separation.png",
    "05_layer_target_signal.png",
    "06_training_dynamics.png",
    "07_logits_calibration.png",
    "08_per_class_metrics.png",
    "09_confusion_matrix_18x18.png",
    "10_sister_confusion_zoom.png",
    "11_weight_diagnostics.png",
)


def test_generate_run_reports_end_to_end_synthetic(tmp_path: Path) -> None:
    """Synthetic end-to-end check verifying 3 Markdown reports, JSON summary, 10 PNGs, calibration, and 18-class table."""
    rng = np.random.RandomState(42)
    n_per_cls = 10
    n_samples = n_per_cls * len(LABELS)
    layers = [2, 4, 6, 9, 13, 17, 22, 27]
    h_dim = 32
    d_total = len(layers) * h_dim

    y_true = np.repeat(np.arange(len(LABELS), dtype=np.int64), n_per_cls)
    Z_eval = rng.randn(n_samples, d_total).astype(np.float32) * 0.4
    for i in range(n_samples):
        c = int(y_true[i])
        for l_idx in range(len(layers)):
            Z_eval[i, l_idx * h_dim + c] += 1.5

    logits_plain = rng.randn(n_samples, len(LABELS)).astype(np.float32) * 0.6
    for i in range(n_samples):
        logits_plain[i, y_true[i]] += 2.6

    # Deliberately over-confident logits to verify T* calibration reduces NLL
    logits_plain = logits_plain * 2.4

    m_plain = compute_detailed_metrics(logits_plain, y_true)
    step_telemetry = [
        {
            "stage": 1,
            "epoch": 1,
            "opt_step": s,
            "samples_seen": s * 32,
            "tokens_seen": s * 32 * 160,
            "loss": max(0.4, 2.8 - 0.11 * s),
            "loss_plain": max(0.4, 2.8 - 0.11 * s),
            "loss_centered": None,
            "lr": 1.5e-4 * min(1.0, s / 4.0),
            "grad_norm": 42.0 + 0.05 * s,
            "grad_norm_lora": 1.2 + 0.05 * s,
            "grad_norm_head": 41.9 + 0.05 * s,
            "skipped": s == 7,
            "step_sec": 0.45,
            "samples_per_sec": 71.1,
            "tokens_per_sec": 11377.0,
            "vram_alloc_gb": 18.4,
            "vram_peak_gb": 24.2,
            "fp16_scale": None,
        }
        for s in range(1, 16)
    ] + [
        {
            "stage": 2,
            "epoch": 1,
            "opt_step": s,
            "samples_seen": s * 18,
            "tokens_seen": s * 18 * 160,
            "loss": max(0.3, 1.5 - 0.08 * s),
            "loss_plain": max(0.3, 1.5 - 0.08 * s),
            "loss_centered": max(0.3, 1.4 - 0.07 * s),
            "lr": 1.2e-5 * (1.0 - s / 8.0),
            "grad_norm": 12.5,
            "grad_norm_lora": 0.45,
            "grad_norm_head": 12.49,
            "skipped": False,
            "step_sec": 0.60,
            "samples_per_sec": 30.0,
            "tokens_per_sec": 4800.0,
            "vram_alloc_gb": 19.0,
            "vram_peak_gb": 25.0,
            "fp16_scale": None,
        }
        for s in range(1, 6)
    ]
    milestones = [
        {"tag": "S1_OptStep5", "n_samples": 540, "samples_seen": 160, "elapsed_sec": 2.2, "bacc": 0.42, "nll": 1.75},
        {"tag": "S1_OptStep10", "n_samples": 540, "samples_seen": 320, "elapsed_sec": 4.5, "bacc": 0.49, "nll": 1.50},
        {"tag": "S1_End_Full", "n_samples": 1800, "sub_n_samples": 540, "sub_bacc": 0.53, "samples_seen": 480, "elapsed_sec": 6.8, "bacc": 0.54, "nll": 1.32},
    ]
    data_ctx = {
        "audit_report": {
            "source_files": {"clean_master_pool_v3.parquet": 188778},
            "total_raw_rows": 188778,
            "min_len_dropped": 0,
            "conflict_rows": 0,
            "deduplicated_rows": 188778,
            "quarantined_holdout_rows": 0,
            "retained_pool_rows": 188778,
            "word_length_percentiles": {"p10": 60, "p25": 90, "p50": 130, "p75": 175, "p90": 220, "p99": 265},
        },
        "pool_class_counts": {lbl: 10000 for lbl in LABELS},
        "scheduled_class_counts": {lbl: 300 if idx > 0 else 16000 for idx, lbl in enumerate(LABELS)},
        "stage2_samples": 2699,
        "stage2_class_counts": {lbl: 150 for lbl in LABELS},
        "mean_raw_match_weight": {lbl: 1.05 for lbl in LABELS},
        "mean_norm_sample_weight": {lbl: 1.0 for lbl in LABELS},
        "stage1_class_weights": {lbl: 1.02 for lbl in LABELS},
        "raw_token_lengths": rng.randint(45, 440, size=600).tolist(),
        "max_len": 384,
        "zero_leak_verified": True,
    }
    mod_ctx = {
        "backbone_name": "synthetic-14b",
        "backbone_family": "synthetic",
        "keep_layers": 27,
        "layers": layers,
        "hidden_size": h_dim,
        "total_dim": d_total,
        "total_params": 14000000000,
        "trainable_params": 115000000,
        "compute_dtype": "torch.bfloat16",
        "flash_attn": True,
        "scaler_type": "None",
        "s1_eff_batch": 32,
        "s2_eff_batch": 4,
        "s2_micro_batch": 2,
        "s2_accum_steps": 2,
        "stage1_sec": 6.75,
        "stage2_sec": 3.0,
        "s1_supcon_weight": 0.0,
        "s2_supcon_weight": 0.12,
        "per_layer_layernorm": True,
        "gpu_name": "NVIDIA A100-SXM4-80GB",
        "gpu_count": 1,
        "total_vram_gb": 79.2,
        "total_wall_sec": 300.0,
    }
    train_cfg = {
        "name": "synthetic_report_test",
        "layers": layers,
        "max_len": 384,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "lora_target_modules": ["q_proj", "v_proj"],
        "stage1": {"lr_lora": 1.5e-4, "lr_head": 8e-4, "lora_plus_ratio": 2.5, "warmup_steps": 25, "supcon_weight": 0.0},
        "stage2": {"lr_lora": 1.2e-5, "lr_head": 1.5e-4, "lora_plus_ratio": 2.5, "warmup_steps": 10, "supcon_weight": 0.12},
    }

    rep_dir = generate_run_reports(
        tmp_path,
        train_cfg=train_cfg,
        data_audit_context=data_ctx,
        model_context=mod_ctx,
        step_telemetry=step_telemetry,
        milestone_history=milestones,
        eval_results={
            "plain": m_plain,
            "plain_sinkhorn": m_plain,
            "blend_global_approx": m_plain,
            "blend_global_approx_sinkhorn": m_plain,
        },
        oof_report={"oof_sink_bacc": 0.62, "overfit_gap": 0.38},
        eval_arrays={"Z_eval": Z_eval, "logits_plain": logits_plain},
        y_true=y_true,
        class_labels=list(LABELS),
    )

    for md_name in ("01_data_audit_report.md", "02_model_report.md", "03_evaluations_report.md", "report_summary.json", "training_telemetry.jsonl"):
        p = rep_dir / md_name
        assert p.exists(), f"Missing {p}"
        assert p.stat().st_size > 0

    for chart_name in EXPECTED_CHARTS:
        cp = rep_dir / "charts" / chart_name
        assert cp.exists(), f"Missing chart {cp}"
        assert cp.stat().st_size > 0

    summary = json.loads((rep_dir / "report_summary.json").read_text(encoding="utf-8"))
    cal = summary["calibration"]
    assert cal["nll_temp_scaled"] <= cal["nll_raw"] + 1e-6
    assert 0.0 <= cal["ece"] <= 1.0
    assert len(summary["per_class"]) == len(LABELS)
    assert sum(row["preds"] for row in summary["per_class"]) == n_samples
    assert "blend_bacc" in summary["headline"]
    assert summary["health"]["learning_rate"]["p95_lora_grad_norm"] < 5.0
    assert summary["health"]["learning_rate"]["p95_head_grad_norm"] > 40.0
    assert summary["health"]["speed_cost"]["stage1"]["steps"] == 15
    assert summary["health"]["speed_cost"]["stage2"]["steps"] == 5
    assert summary["health"]["speed_cost"]["overhead_sec"] > 200.0
    assert "N=540" in summary["health"]["data_sufficiency"]["detail"]

    model_md = (rep_dir / "02_model_report.md").read_text(encoding="utf-8")
    assert "eff_bs=`~18 (accum=2 groups, micro_bs=2)`" in model_md
    assert "supcon=0.0/0.12" in model_md

    eval_md = (rep_dir / "03_evaluations_report.md").read_text(encoding="utf-8")
    for cname in LABELS:
        assert f"`{cname}`" in eval_md
    assert "### Per-Stage Speed & Time Breakdown" in eval_md
    assert "| Bench Blend(GlobalApprox) BAcc |" in eval_md
    assert "Stage 2 OOF 5-Fold Ridge Sinkhorn BAcc" in eval_md
    for line in eval_md.splitlines():
        if line.startswith("| **") and ("Convergence" in line or "Learning Rate" in line or "Data Sufficiency" in line or "Training Speed & Cost" in line):
            assert line.count("|") == 4, f"Broken 3-column Markdown row: {line}"


def test_step_with_grad_guard_records_grad_norm_and_preserves_bool_return() -> None:
    """_step_with_grad_guard keeps bool return and records finite grad_norm or nan when skipped."""
    p = nn.Parameter(torch.tensor([2.0, -3.0], dtype=torch.float32))
    m = nn.Module()
    m.p = p
    opt = torch.optim.SGD([p], lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.0)

    metrics_ok: dict[str, float] = {}
    ((m.p ** 2).sum()).backward()
    did_step = _step_with_grad_guard(m, opt, sched, max_grad_norm=10.0, metrics_out=metrics_ok)
    assert isinstance(did_step, bool) and did_step is True
    assert math.isfinite(metrics_ok["grad_norm"]) and metrics_ok["grad_norm"] > 0.0

    metrics_bad: dict[str, float] = {}
    m.p.grad = torch.tensor([float("inf"), 1.0])
    did_skip = _step_with_grad_guard(m, opt, sched, max_grad_norm=10.0, metrics_out=metrics_bad)
    assert did_skip is False
    assert math.isnan(metrics_bad["grad_norm"])


def test_smoke_run_training_pipeline_writes_all_reports_and_charts(tmp_path: Path) -> None:
    """Smoke run_training_pipeline writes Markdown reports, JSON summary, JSONL telemetry, and all 10 PNG charts."""

    class _DummyBlock(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(hidden_size)
            self.lin = nn.Linear(hidden_size, hidden_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.1 * torch.tanh(self.lin(self.norm(x)))

    class _DummyBackbone(nn.Module):
        def __init__(self, hidden_size: int = 32, num_layers: int = 8) -> None:
            from transformers import PretrainedConfig

            super().__init__()
            self.embed = nn.Embedding(256, hidden_size)
            self.layers = nn.ModuleList([_DummyBlock(hidden_size) for _ in range(num_layers)])
            self.config = PretrainedConfig(model_type="llama", hidden_size=hidden_size, num_hidden_layers=num_layers, vocab_size=256)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed

        def forward(self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None, **kwargs):
            h = self.embed(input_ids.clamp(0, 255))
            hs = [h]
            for blk in self.layers:
                h = blk(h)
                hs.append(h)
            return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(hs))

    class _SmokeTok:
        pad_token_id = 0
        cls_token_id = 1
        sep_token_id = 2
        eos_token_id = 2

        def __call__(self, text, **kwargs):
            if isinstance(text, list):
                return {"input_ids": [[ord(c) % 80 + 10 for c in str(t)[:20]] for t in text]}
            return {"input_ids": [ord(c) % 80 + 10 for c in str(text)[:20]]}

        def __len__(self) -> int:
            return 256

    inp = tmp_path / "input"
    inp.mkdir()
    pd.DataFrame(
        [{"prompt_id": f"p{r}", "model": m, "text": f"Gold train prompt {r} sample by {m} text payload."} for r in range(2) for m in LABELS]
    ).to_csv(inp / "train.csv", index=False)
    pd.DataFrame(
        [
            {"text": f"Clean pool sample {r} by {m} long valid sentence passage payload.", "model": m, "match_weight": 1.0, "priority": 1}
            for r in range(3)
            for m in LABELS
        ]
    ).to_parquet(inp / "clean_master_pool_v2.parquet", index=False)
    pd.DataFrame(
        [{"model": m, "text": f"Holdout clean row {i} by {m} verification payload text."} for i, m in enumerate(LABELS)]
    ).to_parquet(inp / "clean_benchmark_1800_rows.parquet", index=False)

    out_dir = tmp_path / "out_run"
    quotas = {m: 2 for m in LABELS}
    layers = [1, 2, 3, 4, 5, 6, 7, 8]
    run_training_pipeline({
        "pipeline_mode": "full_lora",
        "backbone_family": "llama",
        "backbone": "mock-llama",
        "name": "smoke_report_run",
        "fresh_init": True,
        "input_dir": str(inp),
        "output_dir": str(out_dir),
        "layers": layers,
        "keep_layers": 8,
        "max_len": 24,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_target_modules": ["lin"],
        "smoke": True,
        "mock_tokenizer": _SmokeTok(),
        "mock_backbone": _DummyBackbone(hidden_size=32, num_layers=8),
        "stage1": {"enabled": True, "batch_size": 4, "gradient_accumulation_steps": 1, "epochs": 1, "eval_steps": 2, "eval_subset_size": 18, "save_steps": 4, "logit_adjust_tau": 1.0, "class_quotas": quotas},
        "stage2": {"enabled": True, "batch_size": 9, "gradient_accumulation_steps": 1, "epochs": 1, "n_splits": 2, "swa": False},
    })

    # Verify both stage1_end archive and final checkpoints exist after Stage 2
    s1_end_dir = out_dir / "stage1_end"
    assert (s1_end_dir / "heads.safetensors").is_file() and (s1_end_dir / "heads.safetensors").stat().st_size > 0
    assert (s1_end_dir / "meta.json").is_file()
    assert (s1_end_dir / "adapter" / "adapter_config.json").is_file()
    assert (s1_end_dir / "adapter" / "adapter_model.safetensors").is_file()
    assert (out_dir / "heads.safetensors").is_file()
    assert (out_dir / "adapter" / "adapter_model.safetensors").is_file()
    assert (out_dir / "wPCA_bank.npz").is_file()

    # Verify JSON eval output remains compact and free of arrays
    bench_json = json.loads((out_dir / "benchmark_1800_eval.json").read_text(encoding="utf-8"))
    for k in ("Z_eval", "logits_plain", "logits_blend", "probs_plain_sinkhorn", "probs_sinkhorn"):
        assert k not in bench_json

    rep_dir = out_dir / "reports"
    for f in ("01_data_audit_report.md", "02_model_report.md", "03_evaluations_report.md", "report_summary.json", "training_telemetry.jsonl"):
        assert (rep_dir / f).exists() and (rep_dir / f).stat().st_size > 0
    for c in EXPECTED_CHARTS:
        assert (rep_dir / "charts" / c).exists() and (rep_dir / "charts" / c).stat().st_size > 0

    assert "logit_adjust_tau=1.0" in (rep_dir / "02_model_report.md").read_text(encoding="utf-8")
    assert "Stage 1 End vs. Stage 2 Final Delta" in (rep_dir / "03_evaluations_report.md").read_text(encoding="utf-8")


def test_modal_test_config_and_sync_helper(tmp_path: Path) -> None:
    """Validates train_qwen.json modal_test profile contract and local report downloader helper."""
    import modal_trainer
    from namethatllm.training.config_loader import load_training_config

    cfg = load_training_config(WORKSPACE_DIR / "configs" / "train_qwen.json", profile="modal_test")
    assert cfg["name"] == "qwen3_14b_v2_modal_test"
    assert cfg["backbone_family"] == "qwen"
    assert cfg["output_dir"] == "export_inhouse_qwen3_14b_v2_test"
    assert cfg["gradient_checkpointing"] is False
    s1 = cfg["stage1"]
    assert (s1["batch_size"], s1["gradient_accumulation_steps"], s1["eval_batch_size"]) == (16, 2, 16)
    assert (s1["lr_lora"], s1["lr_head"], s1["lora_plus_ratio"]) == (8.0e-5, 2.0e-4, 2.0)
    assert s1["max_samples"] == 5400
    assert s1["eval_steps"] == 55 and s1["warmup_steps"] == 25 and s1["save_steps"] == 100
    assert set(s1["class_quotas"].keys()) == set(LABELS)
    assert all(v == 300 for v in s1["class_quotas"].values())
    assert (cfg["stage2"]["epochs"], cfg["stage2"]["batch_size"], cfg["stage2"]["gradient_accumulation_steps"]) == (1, 9, 2)
    assert cfg["stage2"]["lora_plus_ratio"] == 2.0

    class _MockVol:
        def __init__(self) -> None:
            self.files = {
                "export_inhouse_qwen3_14b_v2_test/reports/01_data_audit_report.md": b"# Audit",
                "export_inhouse_qwen3_14b_v2_test/reports/charts/01_class_balance.png": b"PNGDATA",
            }

        def listdir(self, path: str, recursive: bool = False):
            assert path == "export_inhouse_qwen3_14b_v2_test/reports"
            assert recursive is True
            return [
                SimpleNamespace(type=2, path="export_inhouse_qwen3_14b_v2_test/reports/charts"),
                *[SimpleNamespace(type=1, path=p) for p in self.files],
            ]

        def read_file(self, path: str):
            yield self.files[path]

    synced = modal_trainer.download_run_reports(
        "/checkpoints/export_inhouse_qwen3_14b_v2_test",
        local_reports_root=tmp_path / "local_reports",
        volume=_MockVol(),
    )
    assert synced.name.startswith("export_inhouse_qwen3_14b_v2_test_")
    assert (synced / "01_data_audit_report.md").read_bytes() == b"# Audit"
    assert (synced / "charts" / "01_class_balance.png").read_bytes() == b"PNGDATA"


def test_resolve_dataset_paths_checks_input_dir_directly(tmp_path: Path) -> None:
    """resolve_dataset_paths must find train.csv/test.csv placed directly under input_dir (e.g. Modal /datasets)."""
    from namethatllm.config import resolve_dataset_paths

    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    (ds_dir / "train.csv").write_text("id,model,text\n", encoding="utf-8")
    (ds_dir / "test.csv").write_text("id,text\n", encoding="utf-8")
    tr_p, te_p, _ = resolve_dataset_paths(ds_dir)
    assert tr_p == ds_dir / "train.csv"
    assert te_p == ds_dir / "test.csv"


def test_centered_feature_geometry_removes_anisotropy_cone_while_preserving_audit() -> None:
    """Global-mean centering removes common anisotropy cone from geometry/separation without mutating raw norm audit."""
    from namethatllm.training.reporting import _compute_feature_geometry

    rng = np.random.RandomState(11)
    layers = [2, 4, 6, 9, 13, 17, 22, 27]
    h_dim = 32
    d_total = len(layers) * h_dim
    y = np.repeat(np.arange(len(LABELS), dtype=np.int64), 6)

    # Strong shared anisotropy cone (+12.0 offset along every dim) + class-specific residuals
    Z = 12.0 + 0.2 * rng.randn(len(y), d_total)
    for i in range(len(y)):
        c = int(y[i])
        Z[i, c] += 1.2
        Z[i, h_dim + (c // 5)] += 0.8

    geo = _compute_feature_geometry(Z, y, layers=layers, class_labels=list(LABELS))

    # Raw Normalization Audit L2 norm stays around sqrt(256) * 12 ≈ 192 (uncentered)
    assert geo["mean_l2_norm"] > 150.0
    assert geo["layer_rows"][0]["l2_norm_mean"] > 50.0

    # 1D Fisher d' spans high meaningful separability despite large global anisotropy offset
    d_primes = [r["d_prime"] for r in geo["separation_rows"]]
    assert min(d_primes) > 1.5
    sim = geo["centroid_sim_matrix"]
    off_diag = sim[~np.eye(len(LABELS), dtype=bool)]
    assert float(off_diag.min()) < 0.1


def test_step_with_grad_guard_clips_backbone_and_head_independently() -> None:
    """Head grad norm=100 must NOT shrink LoRA/backbone grad norm=0.5 when clipped independently."""

    class _DualGroupModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.lora_w = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
            self.plain_head = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))

    m = _DualGroupModel()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.0)
    m.backbone.lora_w.grad = torch.tensor([0.3, 0.4], dtype=torch.float32)  # exact norm 0.5
    m.plain_head.grad = torch.tensor([100.0, 0.0], dtype=torch.float32)  # exact norm 100.0

    metrics_ok: dict[str, float] = {}
    did_step = _step_with_grad_guard(m, opt, sched, max_grad_norm=1.0, metrics_out=metrics_ok)
    assert did_step is True
    assert abs(metrics_ok["grad_norm_lora"] - 0.5) < 1e-4
    assert abs(metrics_ok["grad_norm_head"] - 100.0) < 1e-3
    assert metrics_ok["grad_norm"] > 99.0
    # Unclipped LoRA stepped full (1.0 - 0.1 * 0.3 = 0.97), whereas head clipped to norm 1.0 stepped (1.0 - 0.1 * 1.0 = 0.90)
    assert abs(float(m.backbone.lora_w.data[0].item()) - 0.97) < 1e-5
    assert abs(float(m.plain_head.data[0].item()) - 0.90) < 1e-5

    # Skipped NaN step marks all three norms NaN
    metrics_bad: dict[str, float] = {}
    m.backbone.lora_w.grad = torch.tensor([float("nan"), 0.1])
    m.plain_head.grad = torch.tensor([1.0, 0.0])
    assert _step_with_grad_guard(m, opt, sched, max_grad_norm=1.0, metrics_out=metrics_bad) is False
    assert math.isnan(metrics_bad["grad_norm_lora"])
    assert math.isnan(metrics_bad["grad_norm_head"])
    assert math.isnan(metrics_bad["grad_norm"])


def test_select_stage1_pool_files_prefers_highest_version(tmp_path: Path) -> None:
    """_select_stage1_pool_files prefers v3 > v2 > v10 integer version order cleanly."""
    from namethatllm.training.data import _select_stage1_pool_files

    v2 = tmp_path / "clean_master_pool_v2.parquet"
    v3 = tmp_path / "clean_master_pool_v3.parquet"
    v10 = tmp_path / "clean_master_pool_v10.parquet"
    other = tmp_path / "extra_clean.parquet"

    assert _select_stage1_pool_files([v2, v3, other], use_v2_only=True) == [v3]
    assert _select_stage1_pool_files([v2, v3, v10], use_v2_only=True) == [v10]
    assert _select_stage1_pool_files([v2, other], use_v2_only=True) == [v2]
    assert _select_stage1_pool_files([v2, v3], use_v2_only=False) == [v2, v3]


def test_bucketed_length_batch_sampler_places_tail_batch_last() -> None:
    """Undersized tail batch must always be emitted last, never shuffled mid-epoch."""
    from namethatllm.training.data import BucketedLengthBatchSampler

    lengths = [20 + i * 3 for i in range(25)]  # 25 = 3 * 8 + 1 tail batch
    sampler = BucketedLengthBatchSampler(lengths, batch_size=8, shuffle=True, seed=7)
    for ep in range(5):
        sampler.set_epoch(ep)
        sizes = [len(b) for b in sampler]
        assert sizes == [8, 8, 8, 1], f"Unexpected batch sizes at epoch {ep}: {sizes}"


def test_health_verdict_uses_lora_norm_and_matched_data_sufficiency() -> None:
    """LoRA norm drives LR verdict (ignoring head=65) and Data Sufficiency compares matched N=540."""
    from namethatllm.training.reporting import _evaluate_run_health

    base_row = {"stage": 1, "loss": 1.0, "lr": 1e-4, "grad_norm": 65.0, "grad_norm_head": 65.0, "skipped": False, "step_sec": 0.5, "samples_per_sec": 60.0, "tokens_per_sec": 9000.0, "vram_peak_gb": 20.0}
    ms_matched = [
        {"tag": "S1_OptStep400", "n_samples": 540, "bacc": 0.450},
        {"tag": "S1_End_Full", "n_samples": 1800, "bacc": 0.480, "sub_bacc": 0.451, "sub_n_samples": 540},
    ]

    h_pass = _evaluate_run_health([{**base_row, "grad_norm_lora": 1.2}], ms_matched, {"total_wall_sec": 10.0})
    assert h_pass["learning_rate"]["status"] == "PASS"
    assert h_pass["data_sufficiency"]["verdict"] == "NEAR SATURATION"
    assert "N=540" in h_pass["data_sufficiency"]["detail"]

    h_warn = _evaluate_run_health([{**base_row, "grad_norm_lora": 14.0}], ms_matched, {"total_wall_sec": 10.0})
    assert h_warn["learning_rate"]["status"] == "WARN"

    h_fail = _evaluate_run_health([{**base_row, "grad_norm_lora": 55.0}], ms_matched, {"total_wall_sec": 10.0})
    assert h_fail["learning_rate"]["status"] == "FAIL"


def test_analyze_lora_pairs_qr_svd_matches_bruteforce_delta_w() -> None:
    """QR-SVD Frobenius norm and stable rank match brute-force (alpha/r)*(B@A) within 1e-5."""
    from namethatllm.training.reporting import _analyze_lora_pairs

    torch.manual_seed(17)
    r, alpha = 4, 16.0
    scale = alpha / r
    specs = [
        ("base_model.model.layers.0.self_attn.q_proj", 32, 24),
        ("base_model.model.layers.0.mlp.gate_proj", 40, 24),
        ("base_model.model.layers.1.self_attn.o_proj", 24, 24),
        ("base_model.model.layers.1.mlp.down_proj", 24, 40),
    ]
    sd: dict[str, torch.Tensor] = {}
    expected: dict[str, tuple[float, float]] = {}
    for prefix, d_out, d_in in specs:
        a = torch.randn(r, d_in, dtype=torch.float32) * 0.25
        b = torch.randn(d_out, r, dtype=torch.float32) * 0.20
        sd[f"{prefix}.lora_A.weight"] = a
        sd[f"{prefix}.lora_B.weight"] = b
        dw = scale * (b @ a)
        frob = float(torch.linalg.norm(dw).item())
        svals = torch.linalg.svdvals(dw)
        spec = float(svals[0].item())
        srank = float((frob ** 2) / max(spec ** 2, 1e-12))
        expected[prefix.split(".")[-1]] = (frob, srank)

    res = _analyze_lora_pairs(sd, lora_alpha=alpha, rank_default=r)
    assert res["num_pairs"] == 4
    assert res["dead_pairs"] == 0
    for mod_name, (exp_frob, exp_srank) in expected.items():
        got = res["per_module_type"][mod_name]
        assert abs(got["mean_frob"] - exp_frob) < 1e-5
        assert abs(got["mean_stable_rank"] - exp_srank) < 1e-5
    exp_frobs = np.array([v[0] for v in expected.values()])
    assert abs(res["min_frob_norm"] - float(exp_frobs.min())) < 1e-5
    assert abs(res["median_frob_norm"] - float(np.median(exp_frobs))) < 1e-5
    assert abs(res["max_frob_norm"] - float(exp_frobs.max())) < 1e-5


def test_export_compatible_checkpoint_fail_fast_when_adapter_save_fails(tmp_path: Path) -> None:
    """export_compatible_checkpoint raises immediately on adapter save errors or missing PEFT files."""
    from namethatllm.training.modeling import MultiLayerLoRAClassifier, export_compatible_checkpoint

    class _MinBB(nn.Module):
        def __init__(self, hidden_size: int = 16, num_layers: int = 2) -> None:
            super().__init__()
            self.embed = nn.Embedding(64, hidden_size)
            self.config = SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_layers, vocab_size=64)

        def forward(self, input_ids: torch.Tensor, **kwargs):
            h = self.embed(input_ids.clamp(0, 63))
            return SimpleNamespace(last_hidden_state=h, hidden_states=(h, h, h))

    # 1. save_pretrained raises -> must propagate (never swallow)
    bb_err = _MinBB()
    bb_err.save_pretrained = lambda path: (_ for _ in ()).throw(RuntimeError("disk full"))
    m_err = MultiLayerLoRAClassifier(backbone=bb_err, hidden_size=16, layers=[1, 2], num_classes=len(LABELS))
    try:
        export_compatible_checkpoint(m_err, tmp_path / "fail_err", layers=[1, 2], keep=2)
        raise AssertionError("Expected RuntimeError from save_pretrained")
    except RuntimeError as exc:
        assert "disk full" in str(exc)

    # 2. PEFT backbone whose save_pretrained leaves adapter/ empty -> fail-fast validation raises
    bb_empty = _MinBB()
    bb_empty.peft_config = {"default": SimpleNamespace(r=4, lora_alpha=8)}
    bb_empty.save_pretrained = lambda path: None
    m_empty = MultiLayerLoRAClassifier(backbone=bb_empty, hidden_size=16, layers=[1, 2], num_classes=len(LABELS))
    try:
        export_compatible_checkpoint(m_empty, tmp_path / "fail_empty", layers=[1, 2], keep=2)
        raise AssertionError("Expected RuntimeError when adapter files are missing")
    except RuntimeError as exc:
        assert "Checkpoint export validation failed" in str(exc)


def test_audit_exported_checkpoint_peft_pass_fail_and_report_rendering(tmp_path: Path) -> None:
    """Tests PASS audit on valid PEFT export + FAIL on NaN heads or dead lora_B + 02_model_report rendering."""
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file, save_file
    from namethatllm.training.backbones.base import TokenizationSpec
    from namethatllm.training.modeling import MultiLayerLoRAClassifier, export_compatible_checkpoint
    from namethatllm.training.reporting import audit_exported_checkpoint

    class _AttnMLPBlock(nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden_size, hidden_size)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(hidden_size, hidden_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.1 * torch.tanh(self.self_attn.q_proj(x) + self.mlp.gate_proj(x))

    class _PeftFriendlyBackbone(nn.Module):
        def __init__(self, hidden_size: int = 16, num_layers: int = 2) -> None:
            from transformers import PretrainedConfig

            super().__init__()
            self.embed = nn.Embedding(128, hidden_size)
            self.layers = nn.ModuleList([_AttnMLPBlock(hidden_size) for _ in range(num_layers)])
            self.config = PretrainedConfig(hidden_size=hidden_size, num_hidden_layers=num_layers, vocab_size=128)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed

        def forward(self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None, **kwargs):
            h = self.embed(input_ids.clamp(0, 127))
            hs = [h]
            for blk in self.layers:
                h = blk(h)
                hs.append(h)
            return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(hs))

    class _TinyTok:
        def __call__(self, text, **kwargs):
            return {"input_ids": [ord(c) % 60 + 5 for c in str(text)[:18]]}

    torch.manual_seed(21)
    base_bb = _PeftFriendlyBackbone(hidden_size=16, num_layers=2)
    peft_bb = get_peft_model(
        base_bb,
        LoraConfig(r=4, lora_alpha=16, target_modules=["q_proj", "gate_proj"], bias="none", task_type="FEATURE_EXTRACTION"),
    )
    # Give non-zero fine-tuned weights to LoRA A & B
    with torch.no_grad():
        for name, param in peft_bb.named_parameters():
            if "lora_" in name:
                param.normal_(0.0, 0.25)

    layers = [1, 2]
    model = MultiLayerLoRAClassifier(backbone=peft_bb, hidden_size=16, layers=layers, num_classes=len(LABELS))
    tok_spec = TokenizationSpec(max_len=24, end_id=2, cls_id=1, pad_id=0, drop_first_token=False)
    sample_texts = [f"Audit sample prompt {i} text payload for parity verification." for i in range(16)]

    # Valid export including wPCA_bank.npz
    ckpt_dir = tmp_path / "valid_ckpt"
    Z_tr = np.random.RandomState(5).randn(36, len(layers) * 16).astype(np.float32)
    y_tr = np.repeat(np.arange(len(LABELS), dtype=np.int64), 2)
    p_tr = np.array([f"p{i % 2}" for i in range(len(y_tr))])
    export_compatible_checkpoint(
        model=model,
        output_dir=ckpt_dir,
        layers=layers,
        keep=2,
        max_len=24,
        end_id=2,
        backbone_name="mock-peft-model",
        Z_train=Z_tr,
        y_train=y_tr,
        prompts_train=p_tr,
    )

    audit_ok = audit_exported_checkpoint(ckpt_dir, model, _TinyTok(), tok_spec, sample_texts, torch.device("cpu"), torch.float32)
    assert audit_ok["overall_status"] == "PASS", f"Expected PASS, got {audit_ok}"
    for k_chk in ("tensor_integrity", "lora_activity", "head_norm_balance", "adapter_contribution", "reload_parity"):
        assert audit_ok["checks"][k_chk]["status"] == "PASS"
    assert audit_ok["parity"]["rel_z_shift"] > 1e-4
    assert audit_ok["parity"]["reload_max_abs_diff"] < 1e-3
    assert audit_ok["lora"]["num_pairs"] == 4 and audit_ok["lora"]["dead_pairs"] == 0

    # Render report with weight_audit -> verify Section 3, chart 11, and JSON field
    rep_dir = generate_run_reports(
        ckpt_dir,
        train_cfg={"name": "peft_audit_report", "layers": layers},
        model_context={"layers": layers, "hidden_size": 16, "total_dim": 32, "total_params": 1000, "trainable_params": 100},
        weight_audit=audit_ok,
    )
    model_md = (rep_dir / "02_model_report.md").read_text(encoding="utf-8")
    assert "## 3. Checkpoint & Fine-Tuned Weight Audit" in model_md
    assert "| **On-Disk Tensor & Schema** | **PASS** |" in model_md
    assert "| **LoRA Update Activity (QR-SVD)** | **PASS** |" in model_md
    assert "| **Disk-Reload Parity** | **PASS** |" in model_md
    assert "LoRA Module Activity" in model_md
    assert "charts/11_weight_diagnostics.png" in model_md
    assert (rep_dir / "charts" / "11_weight_diagnostics.png").stat().st_size > 0
    summary = json.loads((rep_dir / "report_summary.json").read_text(encoding="utf-8"))
    assert summary["weight_audit"]["overall_status"] == "PASS"

    # Corrupt heads.safetensors with NaN -> must trigger FAIL (copy to avoid Windows mmap write lock)
    from safetensors import safe_open

    def _clone_safetensors(p: Path) -> dict[str, torch.Tensor]:
        with safe_open(str(p), framework="pt", device="cpu") as sf:
            return {k: sf.get_tensor(k).clone() for k in sf.keys()}

    orig_heads = _clone_safetensors(ckpt_dir / "heads.safetensors")
    bad_heads = {k: v.clone() for k, v in orig_heads.items()}
    bad_heads["plain.weight"][0, 0] = float("nan")
    save_file(bad_heads, str(ckpt_dir / "heads.safetensors"))
    audit_nan = audit_exported_checkpoint(ckpt_dir, model, _TinyTok(), tok_spec, sample_texts, torch.device("cpu"), torch.float32)
    assert audit_nan["overall_status"] == "FAIL"
    assert audit_nan["checks"]["tensor_integrity"]["status"] == "FAIL"
    assert audit_nan["counts"]["nan"] >= 1

    # Restore clean heads, zero out all lora_B on disk + in model -> must trigger FAIL
    save_file(orig_heads, str(ckpt_dir / "heads.safetensors"))
    ad_p = ckpt_dir / "adapter" / "adapter_model.safetensors"
    orig_ad = _clone_safetensors(ad_p)
    zero_b_ad = {k: (torch.zeros_like(v) if ".lora_B" in k else v) for k, v in orig_ad.items()}
    save_file(zero_b_ad, str(ad_p))
    with torch.no_grad():
        for name, param in peft_bb.named_parameters():
            if "lora_B" in name:
                param.zero_()
    audit_zero = audit_exported_checkpoint(ckpt_dir, model, _TinyTok(), tok_spec, sample_texts, torch.device("cpu"), torch.float32)
    assert audit_zero["overall_status"] == "FAIL"
    assert audit_zero["checks"]["lora_activity"]["status"] == "FAIL"


def test_claude_symmetric_sister_margins_and_logit_adjustment() -> None:
    """Verifies symmetric Claude sister boosts and Menon et al. logit adjustment equivalence."""
    from namethatllm.training.losses import _build_sister_mask, family_margin_cross_entropy

    mask = _build_sister_mask(torch.device("cpu"), boosted=True)
    assert abs(float(mask[10, 12].item()) - 1.75) < 1e-6
    assert abs(float(mask[12, 10].item()) - 1.75) < 1e-6
    assert abs(float(mask[12, 13].item()) - 1.65) < 1e-6
    assert abs(float(mask[13, 12].item()) - 1.65) < 1e-6
    assert abs(float(mask[10, 11].item()) - 1.35) < 1e-6
    assert abs(float(mask[11, 10].item()) - 1.35) < 1e-6

    torch.manual_seed(9)
    logits = torch.randn(12, len(LABELS), dtype=torch.float32)
    targets = torch.arange(12, dtype=torch.long) % len(LABELS)
    zero_adj = torch.zeros(len(LABELS), dtype=torch.float32)

    loss_none = family_margin_cross_entropy(logits, targets, family_margin=0.40, boost_hard_sisters=True, logit_adjust=None)
    loss_zero = family_margin_cross_entropy(logits, targets, family_margin=0.40, boost_hard_sisters=True, logit_adjust=zero_adj)
    assert torch.allclose(loss_none, loss_zero, atol=1e-6)

    non_zero_adj = torch.linspace(-0.8, 0.8, len(LABELS), dtype=torch.float32)
    loss_adj = family_margin_cross_entropy(logits, targets, family_margin=0.40, boost_hard_sisters=True, logit_adjust=non_zero_adj)
    loss_manual = family_margin_cross_entropy(logits + non_zero_adj.unsqueeze(0), targets, family_margin=0.40, boost_hard_sisters=True, logit_adjust=None)
    assert torch.allclose(loss_adj, loss_manual, atol=1e-6)
    assert abs(float(loss_adj.item()) - float(loss_none.item())) > 1e-3


def test_modal_full_144k_v2_config_contract() -> None:
    """Validates canonical configs/ directory consolidation (7 files, all resolving cleanly)."""
    from namethatllm.training.config_loader import load_training_config

    expected_files = {
        "train_qwen.json",
        "train_bge.json",
        "train_deberta.json",
        "phase3_gates.json",
        "phase3_specialists.json",
        "export_embeddings.json",
        "production_ensemble.json",
    }
    actual_files = {p.name for p in (WORKSPACE_DIR / "configs").iterdir() if p.is_file()}
    assert actual_files == expected_files
    for prof in ("modal_160k", "modal_test", "kaggle_36k"):
        cfg = load_training_config(WORKSPACE_DIR / "configs" / "train_qwen.json", profile=prof)
        assert cfg["active_profile"] == prof
        assert cfg["backbone_family"] == "qwen"


def test_modal_workers_fail_fast_on_missing_config_and_no_hardcoded_secrets(tmp_path: Path, monkeypatch) -> None:
    """Unified train_cloud_worker raises FileNotFoundError on missing config and supports lowercase/uppercase Kaggle keys."""
    import modal_trainer

    src_text = (WORKSPACE_DIR / "scripts" / "modal_trainer.py").read_text(encoding="utf-8")
    assert "KGAT_" not in src_text
    assert 'modal.Secret.from_name("kaggle-secret")' in src_text
    assert not hasattr(modal_trainer, "train_cloud_worker_h100")

    worker = modal_trainer.train_cloud_worker
    fn = getattr(worker, "local", worker)
    try:
        fn("configs/nonexistent_missing_cfg_999.json")
        raise AssertionError("train_cloud_worker silently accepted missing config")
    except FileNotFoundError as exc:
        assert "Config file not found" in str(exc)

    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("key", raising=False)
    monkeypatch.delenv("username", raising=False)
    try:
        modal_trainer._configure_kaggle_auth()
        raise AssertionError("Expected RuntimeError when KAGGLE_KEY is unset")
    except RuntimeError as exc:
        assert "KAGGLE_KEY" in str(exc)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("key", "tok_dummy_123")
    monkeypatch.setenv("username", "custom_user")
    modal_trainer._configure_kaggle_auth()
    assert json.loads((tmp_path / ".kaggle" / "kaggle.json").read_text(encoding="utf-8")) == {
        "username": "custom_user",
        "key": "tok_dummy_123",
    }


def test_apply_lora_respects_gradient_checkpointing_flag() -> None:
    """apply_lora enables gradient checkpointing by default and skips/disables it when gradient_checkpointing=False."""
    from transformers import PretrainedConfig
    from namethatllm.training.backbones.qwen import QwenAdapter

    class _CkptLayer(nn.Module):
        def __init__(self, hidden_size: int = 16) -> None:
            super().__init__()
            self.lin = nn.Linear(hidden_size, hidden_size)
            self.gradient_checkpointing = False

    class _CkptBackbone(nn.Module):
        def __init__(self, hidden_size: int = 16) -> None:
            super().__init__()
            self.config = PretrainedConfig(hidden_size=hidden_size, num_hidden_layers=2)
            self.layers = nn.ModuleList([_CkptLayer(hidden_size)])
            self.enable_calls = 0
            self.disable_calls = 0
            self.input_grad_calls = 0

        def enable_input_require_grads(self) -> None:
            self.input_grad_calls += 1

        def gradient_checkpointing_enable(self, **kwargs) -> None:
            self.enable_calls += 1

        def gradient_checkpointing_disable(self) -> None:
            self.disable_calls += 1

    adapter = QwenAdapter()

    bb_default = _CkptBackbone()
    peft_default = adapter.apply_lora(bb_default, {"lora_r": 4, "lora_alpha": 8, "lora_target_modules": ["lin"]}, is_eval_only=False)
    assert bb_default.enable_calls == 1
    assert bb_default.input_grad_calls >= 1
    assert any(getattr(m, "gradient_checkpointing", False) for m in peft_default.modules())

    bb_off = _CkptBackbone()
    peft_off = adapter.apply_lora(
        bb_off,
        {"lora_r": 4, "lora_alpha": 8, "lora_target_modules": ["lin"], "gradient_checkpointing": False},
        is_eval_only=False,
    )
    assert bb_off.enable_calls == 0
    # get_peft_model calls enable_input_require_grads once internally, while apply_lora's own guard skips it when False.
    assert bb_default.input_grad_calls == bb_off.input_grad_calls + 1
    assert bb_off.disable_calls == 1
    assert not any(getattr(m, "gradient_checkpointing", False) for m in peft_off.modules())


def test_stage_speed_stats_ratio_throughput_and_modal_gpu_rates() -> None:
    """_stage_speed_stats computes ratio throughput total_samples/total_step_sec and pricing supports requested_gpu."""
    from namethatllm.training.reporting import _estimate_hourly_rate_usd, _evaluate_run_health, _stage_speed_stats

    rows = [
        {"samples_seen": 32, "tokens_seen": 3200, "step_sec": 0.5, "samples_per_sec": 64.0, "tokens_per_sec": 6400.0},
        {"samples_seen": 64, "tokens_seen": 6400, "step_sec": 1.5, "samples_per_sec": 21.3333, "tokens_per_sec": 2133.33},
    ]
    stats = _stage_speed_stats(rows)
    assert abs(stats["samples_per_sec"] - 32.0) < 1e-6  # vs arithmetic mean 42.67
    assert abs(stats["tokens_per_sec"] - 3200.0) < 1e-6

    rows_no_cum = [
        {"step_sec": 0.5, "samples_per_sec": 60.0, "tokens_per_sec": 6000.0},
        {"step_sec": 1.5, "samples_per_sec": 20.0, "tokens_per_sec": 2000.0},
    ]
    fallback = _stage_speed_stats(rows_no_cum)
    assert abs(fallback["samples_per_sec"] - 40.0) < 1e-6

    assert _estimate_hourly_rate_usd("NVIDIA H100 80GB HBM3", 80.0, 1)[0] == 3.95
    assert _estimate_hourly_rate_usd("NVIDIA H200", 141.0, 1)[0] == 4.54
    assert _estimate_hourly_rate_usd("NVIDIA B200", 180.0, 1)[0] == 6.25
    assert _estimate_hourly_rate_usd("NVIDIA A100-SXM4-80GB", 80.0, 1)[0] == 2.50
    assert _estimate_hourly_rate_usd("NVIDIA L40S", 48.0, 1)[0] == 1.95
    assert _estimate_hourly_rate_usd("NVIDIA A10G", 24.0, 1)[0] == 1.10
    assert _estimate_hourly_rate_usd("NVIDIA L4", 24.0, 1)[0] == 0.80

    up_rate, up_label = _estimate_hourly_rate_usd("NVIDIA H200", 141.0, 1, requested_gpu="H100")
    assert up_rate == 3.95
    assert "billed at requested tier" in up_label
    health = _evaluate_run_health(
        step_telemetry=[
            {"stage": 1, "step": 1, "loss": 1.5, "grad_norm": 1.0, "lora_grad_norm": 0.3, "head_grad_norm": 0.9, "step_sec": 1.0, "samples_seen": 32, "tokens_seen": 3200, "samples_per_sec": 32.0, "tokens_per_sec": 3200.0},
        ],
        milestone_history=[],
        model_context={
            "gpu_name": "NVIDIA H200",
            "requested_gpu": "H100",
            "gpu_count": 1,
            "total_vram_gb": 141.0,
            "total_wall_sec": 3600.0,
        },
    )
    sc = health["speed_cost"]
    assert abs(sc["hourly_rate_usd"] - 3.95) < 1e-6
    assert abs(sc["est_cost_usd"] - 3.95) < 1e-6
    assert "NVIDIA H200" in sc["detail"]
    assert "billed at requested tier" in sc["detail"]


def test_stage1_epoch_offset_disjoint_slices(tmp_path: Path, monkeypatch) -> None:
    """stage1.epoch_offset=1 selects disjoint Epoch-2 pool rows both directly and through engine._run_stage1."""
    from transformers import PretrainedConfig
    from namethatllm.training import engine as eng_mod
    from namethatllm.training.data import build_targeted_epoch_indices

    labels_arr = np.repeat(np.arange(len(LABELS), dtype=np.int64), 4)  # 4 per class
    quotas = {m: 2 for m in LABELS}
    idx0 = build_targeted_epoch_indices(labels_arr, quotas, epoch=0, seed=42, class_labels=list(LABELS))
    idx1 = build_targeted_epoch_indices(labels_arr, quotas, epoch=1, seed=42, class_labels=list(LABELS))
    assert set(idx0.tolist()).isdisjoint(set(idx1.tolist()))

    # Also verify run_training_pipeline passes epoch = ep + epoch_offset to build_targeted_epoch_indices
    recorded_epochs: list[int] = []
    orig_builder = eng_mod.build_targeted_epoch_indices

    def _spy_builder(*args, **kwargs):
        recorded_epochs.append(int(kwargs["epoch"]))
        return orig_builder(*args, **kwargs)

    monkeypatch.setattr(eng_mod, "build_targeted_epoch_indices", _spy_builder)

    inp = tmp_path / "inp"
    inp.mkdir()
    pd.DataFrame([{"prompt_id": f"p{r}", "model": m, "text": f"Gold {r} {m} text payload."} for r in range(2) for m in LABELS]).to_csv(inp / "train.csv", index=False)
    pd.DataFrame([{"text": f"Pool row {r} by {m} valid long sequence text payload.", "model": m, "match_weight": 1.0, "priority": 1} for r in range(4) for m in LABELS]).to_parquet(inp / "clean_master_pool_v2.parquet", index=False)

    class _MinLayer(nn.Module):
        def __init__(self, h: int = 16) -> None:
            super().__init__()
            self.lin = nn.Linear(h, h)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.1 * self.lin(x)

    class _MinBB(nn.Module):
        def __init__(self, h: int = 16, n_l: int = 2) -> None:
            super().__init__()
            self.embed = nn.Embedding(128, h)
            self.layers = nn.ModuleList([_MinLayer(h) for _ in range(n_l)])
            self.config = PretrainedConfig(hidden_size=h, num_hidden_layers=n_l, vocab_size=128)

        def forward(self, input_ids, **kwargs):
            h = self.embed(input_ids.clamp(0, 127))
            hs = [h]
            for l in self.layers:
                h = l(h)
                hs.append(h)
            return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(hs))

    class _MinTok:
        pad_token_id, eos_token_id = 0, 2

        def __call__(self, text, **kwargs):
            return {"input_ids": [ord(c) % 60 + 5 for c in str(text)[:16]]}

        def __len__(self) -> int:
            return 128

    run_training_pipeline({
        "backbone_family": "qwen",
        "backbone": "mock-qwen",
        "name": "epoch_offset_smoke",
        "fresh_init": True,
        "eval_benchmark": False,
        "input_dir": str(inp),
        "output_dir": str(tmp_path / "out_off"),
        "layers": [1, 2],
        "keep_layers": 2,
        "max_len": 20,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_target_modules": ["lin"],
        "gradient_checkpointing": False,
        "smoke": True,
        "mock_tokenizer": _MinTok(),
        "mock_backbone": _MinBB(),
        "stage1": {"enabled": True, "epochs": 1, "epoch_offset": 1, "batch_size": 4, "gradient_accumulation_steps": 1, "save_steps": 0, "class_quotas": quotas},
        "stage2": {"enabled": False, "check_overfitting": False},
    })
    assert recorded_epochs == [1]


def test_modal_full_160k_v2_config_contract() -> None:
    """Validates train_qwen.json modal_160k profile quotas, gradient checkpointing, and Bench-1800 milestones."""
    from namethatllm.training.config_loader import load_training_config

    cfg = load_training_config(WORKSPACE_DIR / "configs" / "train_qwen.json", profile="modal_160k")
    assert cfg["name"] == "qwen3_14b_inhouse_v2_modal_160k"
    assert cfg["output_dir"] == "export_inhouse_qwen3_14b_v2_160k"
    assert cfg["hardware"] == {
        "gpu": "H100",
        "cpu": 4,
        "memory_mb": 32768,
        "timeout_sec": 21600,
        "gradient_checkpointing": False,
        "bf16": "auto",
        "num_workers": 2,
    }
    assert cfg["gradient_checkpointing"] is False
    assert cfg["family_margin"] == 0.40
    s1 = cfg["stage1"]
    assert set(s1["class_quotas"].keys()) == set(LABELS)
    assert sum(s1["class_quotas"].values()) == 160000 == s1["max_samples"]
    eff_bs1 = s1["batch_size"] * s1["gradient_accumulation_steps"]
    assert eff_bs1 == 32 and 160000 % eff_bs1 == 0
    assert (s1["batch_size"], s1["gradient_accumulation_steps"], s1["eval_batch_size"]) == (16, 2, 32)
    assert (s1["eval_steps"], s1["eval_subset_size"], s1["save_steps"]) == (500, 1800, 1000)
    assert s1["restore_best_before_stage2"] is False
    assert s1["logit_adjust_tau"] == 1.0
    assert s1["class_weights"] == {}
    s2 = cfg["stage2"]
    assert (s2["batch_size"], s2["gradient_accumulation_steps"], s2["epochs"], s2["swa"]) == (9, 2, 2, True)


def test_stage1_only_skips_stage2_reuses_s1_end_full_and_disables_persistent_workers(tmp_path: Path, monkeypatch) -> None:
    """When stage2.enabled=False: skips _run_stage2 (even without train.csv), reuses S1_End_Full, and disables persistent_workers on 1 epoch."""
    from transformers import PretrainedConfig
    from namethatllm.trainer import run_training_pipeline
    from namethatllm.training import engine as eng_mod

    inp = tmp_path / "input_s1_only"
    inp.mkdir()
    pd.DataFrame(
        [{"text": f"Pool row {r} by {m} valid sequence payload.", "model": m, "match_weight": 1.0, "priority": 1} for r in range(3) for m in LABELS]
    ).to_parquet(inp / "clean_master_pool_v2.parquet", index=False)
    pd.DataFrame(
        [{"model": m, "text": f"Bench clean sample {r} by {m} payload."} for r in range(2) for m in LABELS]
    ).to_parquet(inp / "clean_benchmark_1800_rows.parquet", index=False)

    s2_calls: list[int] = []
    monkeypatch.setattr(eng_mod, "_run_stage2", lambda *a, **kw: s2_calls.append(1))

    eval_tags: list[str] = []
    orig_eval = eng_mod._evaluate_bench_checkpoint

    def _spy_eval(*args, **kwargs):
        eval_tags.append(str(kwargs.get("tag", "")))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(eng_mod, "_evaluate_bench_checkpoint", _spy_eval)

    dl_records: list[dict] = []
    orig_dl = eng_mod.DataLoader

    def _spy_dl(ds, *args, **kwargs):
        if "num_workers" in kwargs:
            dl_records.append({
                "num_workers": kwargs.get("num_workers"),
                "persistent_workers": kwargs.get("persistent_workers", False),
            })
            # Avoid Windows multiprocessing spawn overhead on local mock classes while inspecting flags
            kwargs["num_workers"] = 0
            kwargs.pop("persistent_workers", None)
            kwargs.pop("prefetch_factor", None)
        return orig_dl(ds, *args, **kwargs)

    monkeypatch.setattr(eng_mod, "DataLoader", _spy_dl)

    class _MinLayer(nn.Module):
        def __init__(self, h: int = 16) -> None:
            super().__init__()
            self.lin = nn.Linear(h, h)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.1 * self.lin(x)

    class _MinBB(nn.Module):
        def __init__(self, h: int = 16, n_l: int = 2) -> None:
            super().__init__()
            self.embed = nn.Embedding(128, h)
            self.layers = nn.ModuleList([_MinLayer(h) for _ in range(n_l)])
            self.config = PretrainedConfig(hidden_size=h, num_hidden_layers=n_l, vocab_size=128)

        def forward(self, input_ids, **kwargs):
            h = self.embed(input_ids.clamp(0, 127))
            hs = [h]
            for l in self.layers:
                h = l(h)
                hs.append(h)
            return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(hs))

    class _MinTok:
        pad_token_id, eos_token_id = 0, 2

        def __call__(self, text, **kwargs):
            return {"input_ids": [ord(c) % 60 + 5 for c in str(text)[:16]]}

        def __len__(self) -> int:
            return 128

    out_dir = tmp_path / "out_s1_only"
    run_training_pipeline({
        "backbone_family": "qwen",
        "backbone": "mock-qwen",
        "name": "s1_only_smoke",
        "fresh_init": True,
        "eval_benchmark": True,
        "input_dir": str(inp),
        "output_dir": str(out_dir),
        "layers": [1, 2],
        "keep_layers": 2,
        "max_len": 20,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_target_modules": ["lin"],
        "gradient_checkpointing": False,
        "smoke": True,
        "mock_tokenizer": _MinTok(),
        "mock_backbone": _MinBB(),
        "stage1": {
            "enabled": True,
            "epochs": 1,
            "num_workers": 2,
            "batch_size": 9,
            "gradient_accumulation_steps": 1,
            "eval_batch_size": 9,
            "eval_subset_size": 18,
            "eval_steps": 0,
            "save_steps": 0,
            "class_quotas": {m: 2 for m in LABELS},
        },
        "stage2": {"enabled": False, "check_overfitting": False},
    })

    assert s2_calls == []
    assert "S1_End_Full" in eval_tags
    assert "S2_Final_Plain" not in eval_tags
    assert any(r["num_workers"] == 2 and r["persistent_workers"] is False for r in dl_records)
    assert (out_dir / "benchmark_1800_eval.json").is_file()
    rep_dir = out_dir / "reports"
    for fname in (
        "01_data_audit_report.md",
        "02_model_report.md",
        "03_evaluations_report.md",
        "report_summary.json",
        "resolved_config.json",
    ):
        assert (rep_dir / fname).is_file()
    assert len(list((rep_dir / "charts").glob("*.png"))) >= 10


def test_oof_d_prime_high_dim_noise_near_zero() -> None:
    """5-fold OOF signed d' stays near zero on isotropic high-dimensional noise."""
    from namethatllm.training.reporting import _compute_feature_geometry

    rng = np.random.RandomState(42)
    Z = rng.randn(200, 4096)
    y = np.repeat(np.arange(4, dtype=np.int64), 50)
    geo = _compute_feature_geometry(Z, y, layers=[1, 2], class_labels=["c0", "c1", "c2", "c3"])

    assert geo["separation_method"] == "oof_stratified_kfold"
    assert geo["separation_n_splits"] == 5
    for row in geo["separation_rows"]:
        assert -0.45 < row["d_prime"] < 0.45


def test_oof_d_prime_high_cosine_signal_preserved() -> None:
    """High family centroid cosine (>0.90) and genuine orthogonal signal (true d'=2.0) coexist cleanly."""
    from namethatllm.training.reporting import _compute_feature_geometry

    rng = np.random.RandomState(42)
    n_per_cls = 100
    d_total = 2048
    v_fam = np.zeros(d_total, dtype=np.float64)
    v_fam[0] = 20.0
    u_sig = np.zeros(d_total, dtype=np.float64)
    u_sig[1] = 1.0
    u_out = np.zeros(d_total, dtype=np.float64)
    u_out[2] = 10.0

    # Include outgroup classes so global-mean subtraction preserves +v_fam on the family pair,
    # and keep std=1.0 on the signal axis while avoiding D/n isotropic drowning across 2047 idle dims.
    Z = rng.randn(4 * n_per_cls, d_total) * 0.1
    Z[:, 1] = rng.randn(4 * n_per_cls) * 1.0
    Z[0:n_per_cls] += v_fam + u_sig
    Z[n_per_cls : 2 * n_per_cls] += v_fam - u_sig
    Z[2 * n_per_cls : 3 * n_per_cls] += -v_fam + u_out
    Z[3 * n_per_cls : 4 * n_per_cls] += -v_fam - u_out
    y = np.repeat(np.arange(4, dtype=np.int64), n_per_cls)

    geo = _compute_feature_geometry(Z, y, layers=[1, 2], class_labels=["fam_a", "fam_b", "out_0", "out_1"])
    assert geo["centroid_sim_matrix"][0, 1] > 0.90
    row_a, row_b = geo["separation_rows"][0], geo["separation_rows"][1]
    assert row_a["nearest_confuser"] == "fam_b"
    assert row_b["nearest_confuser"] == "fam_a"
    assert 1.4 < row_a["d_prime"] < 2.6
    assert 1.4 < row_b["d_prime"] < 2.6


def test_plot_feature_separation_handles_negative_oof_d_prime(tmp_path: Path) -> None:
    """Chart plotter handles negative/near-zero OOF d' values without matplotlib errors."""
    from namethatllm.training.reporting import _plot_feature_separation

    out_png = tmp_path / "04_feature_separation.png"
    sep_rows = [
        {"idx": 0, "model": "cls_a", "d_prime": -0.12, "nearest_confuser": "cls_b"},
        {"idx": 1, "model": "cls_b", "d_prime": 0.45, "nearest_confuser": "cls_a"},
        {"idx": 2, "model": "cls_c", "d_prime": 1.85, "nearest_confuser": "cls_b"},
    ]
    _plot_feature_separation(out_png, sep_rows)
    assert out_png.is_file() and out_png.stat().st_size > 1000


def _make_mock_qwen_env(tmp_path: Path, n_prompts: int = 5, include_singleton: bool = False):
    """Creates tiny deterministic train.csv, v2 pool, bench parquet, and mock backbone/tokenizer."""
    from transformers import PretrainedConfig

    inp = tmp_path / "inp"
    inp.mkdir(parents=True, exist_ok=True)
    train_rows = [
        {"prompt_id": f"p{r}", "model": m, "text": f"Gold {r} sample by {m} text payload."}
        for r in range(n_prompts)
        for m in LABELS
    ]
    if include_singleton:
        train_rows.append({"prompt_id": "p_singleton", "model": LABELS[0], "text": "Lonely singleton prompt text sample."})
    pd.DataFrame(train_rows).to_csv(inp / "train.csv", index=False)
    pd.DataFrame(
        [{"text": f"Pool row {r} by {m} valid sequence payload.", "model": m, "match_weight": 1.0, "priority": 1} for r in range(3) for m in LABELS]
    ).to_parquet(inp / "clean_master_pool_v2.parquet", index=False)
    pd.DataFrame(
        [{"model": m, "text": f"Bench clean sample {r} by {m} payload."} for r in range(2) for m in LABELS]
    ).to_parquet(inp / "clean_benchmark_1800_rows.parquet", index=False)

    class _MinLayer(nn.Module):
        def __init__(self, h: int = 16) -> None:
            super().__init__()
            self.lin = nn.Linear(h, h)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.1 * self.lin(x)

    class _MinBB(nn.Module):
        def __init__(self, h: int = 16, n_l: int = 2) -> None:
            super().__init__()
            self.embed = nn.Embedding(128, h)
            self.layers = nn.ModuleList([_MinLayer(h) for _ in range(n_l)])
            self.config = PretrainedConfig(hidden_size=h, num_hidden_layers=n_l, vocab_size=128)

        def forward(self, input_ids, **kwargs):
            h = self.embed(input_ids.clamp(0, 127))
            hs = [h]
            for l in self.layers:
                h = l(h)
                hs.append(h)
            return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(hs))

    class _MinTok:
        pad_token_id, eos_token_id = 0, 2

        def __call__(self, text, **kwargs):
            return {"input_ids": [ord(c) % 60 + 5 for c in str(text)[:16]]}

        def __len__(self) -> int:
            return 128

    base_cfg = {
        "backbone_family": "qwen",
        "backbone": "mock-qwen",
        "fresh_init": True,
        "eval_benchmark": True,
        "input_dir": str(inp),
        "layers": [1, 2],
        "keep_layers": 2,
        "max_len": 20,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_target_modules": ["lin"],
        "gradient_checkpointing": False,
        "smoke": True,
        "mock_tokenizer": _MinTok(),
        "mock_backbone": _MinBB(),
    }
    return inp, _MinBB, _MinTok, base_cfg


def test_frozen_stage2_preserves_plain_head_and_norms_bit_exact(tmp_path: Path) -> None:
    """Resuming into frozen Stage 2 preserves plain_head + norms bit-for-bit, trains centered_head, and writes all artifacts."""
    from safetensors.torch import load_file

    _, _MinBB, _MinTok, base_cfg = _make_mock_qwen_env(tmp_path, n_prompts=5, include_singleton=False)
    ckpt_init = tmp_path / "stage1_ckpt"
    s1_cfg = dict(base_cfg)
    s1_cfg.update({
        "name": "s1_seed",
        "output_dir": str(ckpt_init),
        "eval_benchmark": False,
        "stage1": {"enabled": True, "epochs": 1, "batch_size": 9, "gradient_accumulation_steps": 1, "save_steps": 0, "eval_steps": 0, "class_quotas": {m: 2 for m in LABELS}},
        "stage2": {"enabled": False, "check_overfitting": False},
    })
    run_training_pipeline(s1_cfg)
    before_heads = load_file(str(ckpt_init / "heads.safetensors"))

    out_s2 = tmp_path / "s2_frozen_out"
    s2_cfg = dict(base_cfg)
    s2_cfg.update({
        "name": "s2_frozen",
        "fresh_init": False,
        "resume_from_checkpoint": str(ckpt_init),
        "output_dir": str(out_s2),
        "mock_tokenizer": _MinTok(),
        "mock_backbone": _MinBB(),
        "stage1": {"enabled": False, "eval_batch_size": 9},
        "stage2": {
            "enabled": True,
            "freeze_backbone": True,
            "freeze_plain_head": True,
            "lr_lora": 0.0,
            "lr_head": 5e-3,
            "weight_decay": 0.05,
            "epochs": 2,
            "batch_size": 9,
            "gradient_accumulation_steps": 2,
            "swa": True,
            "plain_ridge_weight": 0.35,
            "centered_ridge_weight": 0.0,
            "check_overfitting": True,
            "n_splits": 5,
        },
    })
    run_training_pipeline(s2_cfg)
    after_heads = load_file(str(out_s2 / "heads.safetensors"))

    for key in before_heads:
        if key == "plain.weight" or key == "plain.bias" or key.startswith("norms."):
            assert torch.equal(after_heads[key], before_heads[key]), f"{key} mutated despite stage2.freeze_plain_head=True"

    assert torch.isfinite(after_heads["centered.weight"]).all()
    assert torch.isfinite(after_heads["centered.bias"]).all()
    assert not torch.equal(after_heads["centered.weight"], before_heads["centered.weight"])
    assert not torch.equal(after_heads["centered.bias"], before_heads["centered.bias"])

    assert (out_s2 / "wPCA_bank.npz").is_file()
    assert (out_s2 / "stage2_cv_report.json").is_file()
    rep_dir = out_s2 / "reports"
    for fname in ("01_data_audit_report.md", "02_model_report.md", "03_evaluations_report.md", "report_summary.json"):
        assert (rep_dir / fname).is_file()
    assert len(list((rep_dir / "charts").glob("*.png"))) == 11


def test_frozen_stage2_handles_singleton_prompt_groups(tmp_path: Path) -> None:
    """Frozen Stage 2 and train_prompt_group_step singleton guard handle N=1 prompt groups with zero crashes."""
    from namethatllm.training.engine import train_prompt_group_step
    from namethatllm.training.modeling import MultiLayerLoRAClassifier

    _, _MinBB, _MinTok, base_cfg = _make_mock_qwen_env(tmp_path, n_prompts=3, include_singleton=True)
    out_dir = tmp_path / "s2_singleton_out"
    cfg = dict(base_cfg)
    cfg.update({
        "name": "s2_singleton_test",
        "eval_benchmark": False,
        "output_dir": str(out_dir),
        "stage1": {"enabled": False},
        "stage2": {
            "enabled": True,
            "freeze_backbone": True,
            "freeze_plain_head": True,
            "lr_head": 1e-3,
            "epochs": 1,
            "batch_size": 9,
            "gradient_accumulation_steps": 1,
            "swa": False,
            "check_overfitting": False,
        },
    })
    run_training_pipeline(cfg)
    assert (out_dir / "heads.safetensors").is_file()

    # Also test train_prompt_group_step directly on N=1 when backbone + plain_head are frozen
    bb = _MinBB()
    for p in bb.parameters():
        p.requires_grad = False
    model = MultiLayerLoRAClassifier(bb, hidden_size=16, layers=[1, 2], num_classes=len(LABELS))
    for p in model.plain_head.parameters():
        p.requires_grad = False
    for p in model.norms.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.centered_head.parameters(), lr=1e-3)
    loss_tot, loss_p, loss_c = train_prompt_group_step(
        model=model,
        opt=opt,
        input_ids=torch.randint(1, 50, (1, 8)),
        attention_mask=torch.ones((1, 8), dtype=torch.long),
        labels=torch.tensor([0], dtype=torch.long),
    )
    assert math.isfinite(loss_tot) and math.isfinite(loss_p) and loss_c == 0.0








