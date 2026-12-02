"""Tests for unified profiled config loader, dot-path overrides, validation, and snapshots."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

from namethatllm.config import LABELS
from namethatllm.trainer import load_training_config, run_training_pipeline
from namethatllm.training.config_loader import (
    apply_dot_overrides,
    deep_merge_config,
    extract_modal_hardware_options,
    validate_training_config,
)

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORKSPACE_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_consolidated_configs_directory_and_qwen_profiles() -> None:
    """configs/ contains the 7 canonical files and all 3 train_qwen.json profiles resolve & validate cleanly."""
    cfg_dir = WORKSPACE_DIR / "configs"
    actual = sorted(p.name for p in cfg_dir.iterdir() if p.is_file())
    assert actual == sorted([
        "export_embeddings.json",
        "phase3_gates.json",
        "phase3_specialists.json",
        "production_ensemble.json",
        "train_bge.json",
        "train_deberta.json",
        "train_qwen.json",
    ])

    qwen_path = cfg_dir / "train_qwen.json"
    expected_profiles = {
        "modal_160k": ("H100", "export_inhouse_qwen3_14b_v2_160k", 160000, False, {}),
        "modal_test": ("H100", "export_inhouse_qwen3_14b_v2_test", 5400, False, None),
        "kaggle_36k": ("2xT4", "export_inhouse_qwen3_14b_v2", 36000, True, None),
    }

    default_cfg = load_training_config(qwen_path)
    assert default_cfg["active_profile"] == "modal_160k"

    for prof_name, (exp_gpu, exp_out, exp_max, exp_ckpt, exp_weights) in expected_profiles.items():
        cfg = load_training_config(qwen_path, profile=prof_name)
        assert "profiles" not in cfg
        assert "default_profile" not in cfg
        assert cfg["active_profile"] == prof_name
        assert cfg["hardware"]["gpu"] == exp_gpu
        assert cfg["output_dir"] == exp_out
        assert cfg["gradient_checkpointing"] is exp_ckpt
        assert cfg["stage1"]["max_samples"] == exp_max
        assert sum(cfg["stage1"]["class_quotas"].values()) == exp_max
        assert set(cfg["stage1"]["class_quotas"].keys()) == set(LABELS)
        if exp_weights is not None:
            assert cfg["stage1"]["class_weights"] == exp_weights
        else:
            assert len(cfg["stage1"]["class_weights"]) == 8

    for flat_name in ("train_bge.json", "train_deberta.json", "phase3_gates.json", "phase3_specialists.json", "export_embeddings.json"):
        loaded = load_training_config(cfg_dir / flat_name)
        assert "profiles" not in loaded
        assert "active_profile" not in loaded


def test_deep_merge_atomic_map_and_replace_marker() -> None:
    """Atomic keys (class_weights, class_weights/quotas) and `_replace_: true` replace instead of merging."""
    base = {
        "lr": 1e-4,
        "layers": [1, 2],
        "stage1": {
            "epochs": 1,
            "class_weights": {"kimi-k3": 1.1, "glm-5.3": 1.05},
            "class_quotas": {"kimi-k3": 100, "glm-5.3": 100},
            "nested": {"a": 1, "b": 2},
        },
        "custom": {"keep": True, "old": 42},
    }
    patch_cfg = {
        "layers": [3, 4],
        "lr": None,
        "stage1": {
            "class_weights": {},
            "class_quotas": {"gpt-5.5": 200},
            "nested": {"b": 99},
        },
        "custom": {"_replace_": True, "fresh": "yes"},
    }
    merged = deep_merge_config(base, patch_cfg)
    assert merged["layers"] == [3, 4]
    assert merged["lr"] is None
    assert merged["stage1"]["epochs"] == 1
    assert merged["stage1"]["class_weights"] == {}
    assert merged["stage1"]["class_quotas"] == {"gpt-5.5": 200}
    assert merged["stage1"]["nested"] == {"a": 1, "b": 99}
    assert merged["custom"] == {"fresh": "yes"}
    assert "_replace_" not in merged["custom"]
    # Ensure original base was not mutated
    assert base["stage1"]["class_weights"] == {"kimi-k3": 1.1, "glm-5.3": 1.05}


def test_apply_dot_overrides_parsing_and_validation_errors(tmp_path: Path) -> None:
    """Dot-path overrides handle JSON & raw strings cleanly and invalid inputs fail fast."""
    cfg = apply_dot_overrides(
        {"stage1": {"lr_lora": 1e-4}, "resume_from_checkpoint": "old"},
        [
            "stage1.lr_lora=5e-5",
            "gradient_checkpointing=false",
            "hardware.gpu=A100-80GB",
            "hardware.cpu=8",
            "resume_from_checkpoint=null",
            "layers=[2,4,6]",
            'stage1.class_weights={"kimi-k3": 1.25}',
        ],
    )
    assert cfg["stage1"]["lr_lora"] == 5e-5
    assert cfg["gradient_checkpointing"] is False
    assert cfg["hardware"]["gpu"] == "A100-80GB"
    assert cfg["hardware"]["cpu"] == 8
    assert cfg["resume_from_checkpoint"] is None
    assert cfg["layers"] == [2, 4, 6]
    assert cfg["stage1"]["class_weights"] == {"kimi-k3": 1.25}

    with pytest.raises(ValueError, match="Malformed override"):
        apply_dot_overrides({}, ["stage1.lr_lora"])
    with pytest.raises(ValueError, match="not a mapping"):
        apply_dot_overrides({"stage1": 123}, ["stage1.lr_lora=1e-4"])

    # Flat config backward compatibility + invalid profile request
    flat_p = tmp_path / "flat.json"
    flat_p.write_text(json.dumps({"name": "legacy_flat", "stage1": {"epochs": 1}}), encoding="utf-8")
    flat_loaded = load_training_config(flat_p)
    assert flat_loaded["name"] == "legacy_flat"

    with pytest.raises(ValueError, match="does not define 'profiles'"):
        load_training_config(flat_p, profile="modal_160k")
    with pytest.raises(ValueError, match="Available profiles"):
        load_training_config(WORKSPACE_DIR / "configs" / "train_qwen.json", profile="nonexistent_prof")
    with pytest.raises(FileNotFoundError):
        load_training_config(tmp_path / "does_not_exist.json")

    # Quota sum != max_samples, unknown class label, bad hardware fail validation
    with pytest.raises(ValueError, match="class_quotas sum"):
        validate_training_config({"stage1": {"max_samples": 100, "class_quotas": {"gpt-5.5": 50}}})
    with pytest.raises(ValueError, match="Unknown class labels"):
        validate_training_config({"stage1": {"class_quotas": {"unknown-llm-99": 10}}})
    with pytest.raises(ValueError, match="hardware.timeout_sec"):
        validate_training_config({"hardware": {"gpu": "H100", "timeout_sec": 0}})

    # Hardware propagation overrides & dots inside ATOMIC_REPLACE_KEYS (e.g. gpt-5.5)
    qwen_p = WORKSPACE_DIR / "configs" / "train_qwen.json"
    kg_flip = load_training_config(qwen_p, profile="kaggle_36k", overrides=["hardware.gradient_checkpointing=false"])
    assert kg_flip["gradient_checkpointing"] is False

    m_override = load_training_config(
        qwen_p,
        profile="modal_160k",
        overrides=["gradient_checkpointing=true", "hardware.bf16=false", "hardware.num_workers=4"],
    )
    assert m_override["gradient_checkpointing"] is True
    assert m_override["bf16"] is False
    assert m_override["stage1"]["num_workers"] == 4

    m_auto = load_training_config(
        qwen_p,
        profile="modal_160k",
        overrides=["hardware.bf16=auto", "hardware.num_workers=4", "stage1.num_workers=0"],
    )
    assert "bf16" not in m_auto
    assert m_auto["stage1"]["num_workers"] == 0

    cls_dot = apply_dot_overrides(
        {"stage1": {"class_quotas": {"gpt-5.5": 8500}, "class_weights": {}}},
        ["stage1.class_quotas.gpt-5.5=5000", "stage1.class_weights.gpt-5.6-sol=1.15"],
    )
    assert cls_dot["stage1"]["class_quotas"]["gpt-5.5"] == 5000
    assert "gpt-5" not in cls_dot["stage1"]["class_quotas"]
    assert cls_dot["stage1"]["class_weights"]["gpt-5.6-sol"] == 1.15


def test_extract_modal_hardware_options_and_cli_precedence() -> None:
    """Hardware block maps to Modal with_options keys, omits unset fields, and CLI --gpu takes precedence."""
    qwen_160k = load_training_config(WORKSPACE_DIR / "configs" / "train_qwen.json", profile="modal_160k")
    opts = extract_modal_hardware_options(qwen_160k, cli_gpu=None)
    assert opts == {"gpu": "H100", "cpu": 4.0, "memory": 32768, "timeout": 21600}

    opts_cli = extract_modal_hardware_options(
        {"hardware": {"gpu": "H100", "cpu": [2, 8], "memory": [16384, 32768], "timeout": 7200, "region": "us-east", "cloud": "aws"}},
        cli_gpu="a100",
    )
    assert opts_cli == {
        "gpu": "A100-80GB",
        "cpu": (2.0, 8.0),
        "memory": (16384, 32768),
        "timeout": 7200,
        "region": "us-east",
        "cloud": "aws",
    }

    assert extract_modal_hardware_options({"hardware": {"gpu": "L40S"}}, cli_gpu=None) == {"gpu": "L40S"}
    assert extract_modal_hardware_options({}, cli_gpu=None) == {}

    with pytest.raises(ValueError):
        extract_modal_hardware_options({"hardware": {"gpu": ""}}, cli_gpu=None)
    with pytest.raises(ValueError):
        extract_modal_hardware_options({"hardware": {"gpu": 123}}, cli_gpu=None)

    t4_multi = extract_modal_hardware_options({"hardware": {"gpu": "2xT4"}}, cli_gpu=None)
    assert t4_multi == {"gpu": "T4:2"}


def test_resolved_config_snapshot_and_trainer_cli(tmp_path: Path) -> None:
    """run_training_pipeline persists clean resolved_config.json without mock objects; trainer CLI forwards profile/overrides."""
    class _MinBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = PretrainedConfig(hidden_size=16, num_hidden_layers=2)
            self.layers = nn.ModuleList([nn.ModuleDict({"lin": nn.Linear(16, 16)}) for _ in range(2)])

        def forward(self, input_ids=None, attention_mask=None, output_hidden_states=False, return_dict=True, **kwargs):
            b, s = input_ids.shape
            h = torch.randn(b, s, 16)
            return SimpleNamespace(last_hidden_state=h, hidden_states=(h, h, h))

    class _MinTok:
        pad_token_id, eos_token_id = 0, 2

        def __call__(self, text, **kwargs):
            return {"input_ids": [ord(c) % 60 + 5 for c in str(text)[:16]]}

        def __len__(self) -> int:
            return 128

    inp = tmp_path / "input"
    inp.mkdir()
    pd.DataFrame([{"prompt_id": f"p{r}", "model": m, "text": f"Gold {r} sample by {m} text."} for r in range(3) for m in LABELS]).to_csv(inp / "train.csv", index=False)
    out_dir = tmp_path / "run_out"

    run_training_pipeline({
        "backbone_family": "qwen",
        "backbone": "mock-qwen",
        "active_profile": "modal_test",
        "name": "snapshot_smoke",
        "fresh_init": True,
        "eval_benchmark": False,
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
        "stage1": {"enabled": False},
        "stage2": {"enabled": False, "check_overfitting": False},
    })

    for snap_path in (out_dir / "resolved_config.json", out_dir / "reports" / "resolved_config.json"):
        assert snap_path.is_file()
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        assert snap["active_profile"] == "modal_test"
        assert snap["name"] == "snapshot_smoke"
        assert "mock_tokenizer" not in snap
        assert "mock_backbone" not in snap

    # Verify trainer.main() resolves --profile and --override cleanly
    import namethatllm.trainer as trainer_mod

    captured: dict = {}
    with (
        patch.object(
            sys,
            "argv",
            [
                "trainer.py",
                "--config",
                str(WORKSPACE_DIR / "configs" / "train_qwen.json"),
                "--profile",
                "modal_test",
                "--override",
                "stage1.lr_lora=7e-5",
                "output_dir=cli_out",
            ],
        ),
        patch.object(trainer_mod, "run_training_pipeline", side_effect=lambda c: captured.update(c)),
    ):
        trainer_mod.main()

    assert captured["active_profile"] == "modal_test"
    assert captured["stage1"]["lr_lora"] == 7e-5
    assert captured["output_dir"] == "cli_out"


def test_modal_dispatcher_uses_with_options_and_forwards_profile_overrides(tmp_path: Path) -> None:
    """Unified train_cloud_worker honors with_options, requested_gpu, and auto-precision (no forced bf16=True)."""
    import modal_trainer
    import namethatllm.trainer as trainer_mod

    from namethatllm.training.config_loader import serialize_resolved_config

    expected_resolved = serialize_resolved_config(
        load_training_config(
            WORKSPACE_DIR / "configs" / "train_qwen.json",
            profile="modal_test",
            overrides=["stage1.lr_lora=6e-5"],
        )
    )
    with patch.object(modal_trainer, "train_cloud_worker") as mock_worker, patch.object(
        modal_trainer, "download_run_reports", return_value=Path("local_reports/test")
    ):
        mock_bound = mock_worker.with_options.return_value
        mock_bound.remote.return_value = "/checkpoints/export_inhouse_qwen3_14b_v2_test"
        modal_trainer._dispatch_modal_command(
            cmd="run",
            config="configs/train_qwen.json",
            backbone="Qwen/Qwen2.5-0.5B",
            eval_data="",
            save_preds="",
            family="glm",
            samples_per_class=0,
            gpu="a100",
            profile="modal_test",
            override=["stage1.lr_lora=6e-5"],
        )
        mock_worker.with_options.assert_called_once_with(gpu="A100-80GB", timeout=3600)
        mock_bound.remote.assert_called_once_with(
            config_path="configs/train_qwen.json",
            profile="modal_test",
            overrides=["stage1.lr_lora=6e-5"],
            resolved_cfg=expected_resolved,
            requested_gpu="A100-80GB",
        )

    # Also verify lr-sweep forwards resolved_cfg and requested_gpu
    with patch.object(modal_trainer, "lr_sweep_worker") as mock_sweep:
        mock_sweep_bound = mock_sweep.with_options.return_value
        mock_sweep_bound.remote.return_value = {"trials": []}
        modal_trainer._dispatch_modal_command(
            cmd="lr-sweep",
            config="configs/train_qwen.json",
            backbone="Qwen/Qwen2.5-0.5B",
            eval_data="",
            save_preds="",
            family="glm",
            samples_per_class=0,
            gpu=None,
            profile="modal_test",
            override=["stage1.lr_lora=6e-5"],
        )
        mock_sweep.with_options.assert_called_once_with(gpu="H100", timeout=3600)
        mock_sweep_bound.remote.assert_called_once_with(
            config_path="configs/train_qwen.json",
            profile="modal_test",
            overrides=["stage1.lr_lora=6e-5"],
            resolved_cfg=expected_resolved,
            requested_gpu="H100",
        )

    # Verify unified worker does NOT force bf16=True when hardware.bf16 == "auto" and propagates runtime flags
    captured_cfg: dict = {}
    with (
        patch.object(trainer_mod, "run_training_pipeline", side_effect=lambda c, step_callback=None: captured_cfg.update(c) or Path("/tmp/out")),
        patch.object(modal_trainer, "checkpoints_volume"),
    ):
        fn = getattr(modal_trainer.train_cloud_worker, "local", modal_trainer.train_cloud_worker)
        fn("configs/train_qwen.json", profile="modal_160k")
    assert "bf16" not in captured_cfg
    assert captured_cfg["gradient_checkpointing"] is False
    assert captured_cfg["stage1"]["num_workers"] == 2
    assert captured_cfg["requested_gpu"] == "H100"


    # Also verify compare-checkpoints and eval forwarding
    with (
        patch.object(modal_trainer, "repo_root", tmp_path),
        patch.object(modal_trainer, "compare_checkpoints_worker") as mock_cmp,
        patch.object(modal_trainer, "checkpoints_volume") as mock_vol,
    ):
        mock_cmp.remote.return_value = {
            "report_dir": "/checkpoints/export_inhouse_qwen3_14b_v2_160k/reports",
            "checkpoints": [
                {
                    "checkpoint_dir": "/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_best",
                    "plain_bacc": 0.5678,
                    "plain_sinkhorn_bacc": 0.59,
                    "plain_gem4_bacc": 0.60,
                    "plain_sinkhorn_gem4_bacc": 0.62,
                    "plain_37_38_acc": 0.60,
                    "plain_sinkhorn_37_38_acc": 0.61,
                }
            ],
        }
        mock_vol.read_file.return_value = [b"{}"]
        modal_trainer._dispatch_modal_command(
            cmd="compare-checkpoints",
            config="configs/train_qwen.json",
            backbone="Qwen/Qwen2.5-0.5B",
            eval_data="",
            save_preds="",
            family="all",
            samples_per_class=0,
            checkpoint_dirs=[
                "/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_best",
                "/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_end",
            ],
        )
        mock_cmp.remote.assert_called_once_with(
            checkpoint_dirs=[
                "/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_best",
                "/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_end",
            ]
        )

    with (
        patch.object(modal_trainer, "sync_specialists_worker") as mock_sync_spec,
        patch.object(modal_trainer, "eval_cloud_worker") as mock_eval,
    ):
        mock_eval.remote.return_value = {"acc_plain": 0.56, "acc_plain_sinkhorn": 0.59, "acc_centered": 0.0, "acc_sinkhorn": 0.58}
        modal_trainer._dispatch_modal_command(
            cmd="eval",
            config="configs/train_qwen.json",
            backbone="Qwen/Qwen2.5-0.5B",
            eval_data="",
            save_preds="",
            family="all",
            samples_per_class=0,
            checkpoint_dir="/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_best",
            no_specialists=True,
        )
        mock_sync_spec.remote.assert_not_called()
        mock_eval.remote.assert_called_once_with(
            checkpoint_dir="/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_best",
            texts=None,
            labels=None,
            groups=None,
            eval_specialists=False,
        )


def test_modal_stage2_frozen_profile_loads() -> None:
    """Verifies modal_stage2_frozen profile resolution against configs/train_qwen.json."""
    cfg_dir = WORKSPACE_DIR / "configs"
    cfg = load_training_config(cfg_dir / "train_qwen.json", profile="modal_stage2_frozen")
    assert cfg["active_profile"] == "modal_stage2_frozen"
    assert cfg["max_len"] == 512
    assert cfg["fresh_init"] is False
    assert cfg["resume_from_checkpoint"] == "/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_best"
    assert cfg["stage1"]["enabled"] is False
    assert cfg["stage1"]["eval_batch_size"] == 32
    assert cfg["stage2"]["enabled"] is True
    assert cfg["stage2"]["freeze_backbone"] is True
    assert cfg["stage2"]["freeze_plain_head"] is True
    assert cfg["hardware"]["gpu"] == "A100-80GB"


def test_config_file_count_unchanged() -> None:
    """Confirms configs/ still contains the exact 7 canonical JSON files."""
    cfg_dir = WORKSPACE_DIR / "configs"
    actual = sorted(p.name for p in cfg_dir.iterdir() if p.is_file())
    assert actual == [
        "export_embeddings.json",
        "phase3_gates.json",
        "phase3_specialists.json",
        "production_ensemble.json",
        "train_bge.json",
        "train_deberta.json",
        "train_qwen.json",
    ]


def test_modal_sync_flags_resolved_cfg_and_disable_final_norm_ast() -> None:
    """Verifies _sync_hardware_runtime_flags overwrite/bf16 preservation, resolved_cfg bypass, and _disable_final_norm calls."""
    import ast
    import modal_trainer
    import namethatllm.trainer as trainer_mod

    # (a) Overwrite stale gradient_checkpointing / num_workers while preserving explicit bf16=False when hardware.bf16 is unset
    synced = modal_trainer._sync_hardware_runtime_flags({
        "gradient_checkpointing": True,
        "stage1": {"num_workers": 0},
        "bf16": False,
        "hardware": {"gradient_checkpointing": False, "num_workers": 4, "gpu": "L40S"},
    })
    assert synced["gradient_checkpointing"] is False
    assert synced["stage1"]["num_workers"] == 4
    assert synced["bf16"] is False
    assert synced["requested_gpu"] == "L40S"

    synced_auto = modal_trainer._sync_hardware_runtime_flags({"bf16": True, "hardware": {"bf16": "auto"}})
    assert "bf16" not in synced_auto

    # (b) _run_training_job with resolved_cfg skips disk config lookup
    captured_remote: dict = {}
    in_mem_cfg = load_training_config(WORKSPACE_DIR / "configs" / "train_qwen.json", profile="modal_160k")
    in_mem_cfg["name"] = "in_memory_hotfix_cfg"
    with (
        patch.object(trainer_mod, "run_training_pipeline", side_effect=lambda c, step_callback=None: captured_remote.update(c) or Path("/tmp/out")),
        patch.object(modal_trainer, "checkpoints_volume"),
    ):
        modal_trainer._run_training_job(
            config_path="configs/nonexistent_should_not_be_read.json",
            requested_gpu="H100",
            resolved_cfg=in_mem_cfg,
        )
    assert captured_remote["name"] == "in_memory_hotfix_cfg"
    assert captured_remote["requested_gpu"] == "H100"

    # (c) AST inspection confirms _disable_final_norm is invoked in all direct Qwen MultiLayerLoRAClassifier workers
    tree = ast.parse((WORKSPACE_DIR / "scripts" / "modal_trainer.py").read_text(encoding="utf-8"))
    fn_nodes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    expected_norm_calls = {
        "eval_cloud_worker": ["base_model", "base_8b"],
        "compare_checkpoints_worker": ["base_model"],
        "reexport_heads_worker": ["base_model"],
        "train_family_gate_worker": ["base_model"],
    }
    for fn_name, expected_args in expected_norm_calls.items():
        called_args = [
            node.args[0].id
            for node in ast.walk(fn_nodes[fn_name])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_disable_final_norm"
            and node.args
            and isinstance(node.args[0], ast.Name)
        ]
        assert called_args == expected_args, f"{fn_name} _disable_final_norm calls {called_args} != {expected_args}"
