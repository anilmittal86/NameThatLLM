"""
Modal Cloud Training Launcher: Two-Stage LoRA for Authorship Attribution
========================================================================
Thin cloud launcher running training on NVIDIA A100-80GB via Modal.
Mounts namethatllm and configs, delegating execution to run_training_pipeline.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Ensure local package is discoverable when launching from any working directory
repo_root = Path(__file__).resolve().parents[1]
src_dir = repo_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

try:
    from namethatllm.training.config_loader import (
        extract_modal_hardware_options,
        load_training_config,
        serialize_resolved_config,
    )
except ImportError:
    # Minimal data_image containers lack heavy ML deps imported by namethatllm.__init__
    extract_modal_hardware_options = None  # type: ignore[assignment]
    load_training_config = None  # type: ignore[assignment]
    serialize_resolved_config = None  # type: ignore[assignment]

try:
    import modal
except ImportError:
    modal = None

def download_run_reports(
    remote_run_dir: str,
    local_reports_root: Path | None = None,
    volume: Any | None = None,
) -> Path:
    """Downloads `<remote_run_dir>/reports/` from Modal Volume to `local_reports/<run_name>_<timestamp>/`."""
    clean = str(remote_run_dir).replace("\\", "/").strip().strip("/")
    if clean.startswith("checkpoints/"):
        clean = clean[len("checkpoints/") :]
    if clean.endswith("/reports"):
        clean = clean[: -len("/reports")]
    run_name = Path(clean).name or "run"
    remote_reports = f"{clean}/reports"

    vol = volume if volume is not None else modal.Volume.from_name("ntl-checkpoints")
    ts = time.strftime("%Y%m%d_%H%M%S")
    dest_root = Path(local_reports_root) if local_reports_root is not None else (repo_root / "local_reports")
    local_dir = dest_root / f"{run_name}_{ts}"
    local_dir.mkdir(parents=True, exist_ok=True)

    file_type = getattr(getattr(getattr(modal, "volume", None), "FileEntryType", None), "FILE", 1) if modal is not None else 1
    entries = vol.listdir(remote_reports, recursive=True)
    downloaded = 0
    for entry in entries:
        e_type = getattr(entry, "type", file_type)
        if e_type != file_type:
            continue
        epath = str(getattr(entry, "path", "")).replace("\\", "/")
        if not epath:
            continue
        rel_sub = epath.split("/reports/", 1)[1] if "/reports/" in epath else Path(epath).name
        target_p = local_dir / rel_sub
        target_p.parent.mkdir(parents=True, exist_ok=True)
        payload = b"".join(vol.read_file(epath))
        target_p.write_bytes(payload)
        downloaded += 1

    print(f"[Modal Sync] Downloaded {downloaded} report file(s) from '/checkpoints/{remote_reports}' -> {local_dir}")
    return local_dir


def _configure_kaggle_auth() -> None:
    """Writes Kaggle auth files from KAGGLE_KEY/KAGGLE_API_TOKEN env / Modal secret without hardcoded credentials."""
    kg_api_tok = os.environ.get("KAGGLE_API_TOKEN")
    kg_key = os.environ.get("KAGGLE_KEY") or os.environ.get("key")
    kg_user = os.environ.get("KAGGLE_USERNAME") or os.environ.get("username") or "anilmittal"
    if not (kg_api_tok or kg_key):
        raise RuntimeError(
            "Missing Kaggle API key: configure Modal Secret 'kaggle-secret' (KAGGLE_KEY / KAGGLE_API_TOKEN / key and "
            "KAGGLE_USERNAME / username) or set the KAGGLE_KEY environment variable."
        )
    kg_dir = Path.home() / ".kaggle"
    kg_dir.mkdir(parents=True, exist_ok=True)
    tok_p = kg_dir / "access_token"
    cfg_p = kg_dir / "kaggle.json"
    if kg_api_tok or (kg_key and len(str(kg_key).strip()) > 40):
        tok_val = str(kg_api_tok or kg_key)
        tok_p.write_text(tok_val, encoding="utf-8")
        tok_p.chmod(0o600)
        os.environ["KAGGLE_API_TOKEN"] = tok_val
    else:
        os.environ.pop("KAGGLE_API_TOKEN", None)
        if tok_p.exists():
            tok_p.unlink()
        cfg_p.write_text(json.dumps({"username": kg_user, "key": str(kg_key)}), encoding="utf-8")
        cfg_p.chmod(0o600)
        os.environ["KAGGLE_USERNAME"] = kg_user
        os.environ["KAGGLE_KEY"] = str(kg_key)


def _parse_modal_override_arg(override: str | list[str] | None) -> list[str] | None:
    """Normalizes `--override` from argparse (`list[str]`) or `modal run` (`str`)."""
    if override is None:
        return None
    if isinstance(override, list):
        cleaned = [str(item).strip() for item in override if str(item).strip()]
        return cleaned or None
    s = str(override).strip()
    if not s:
        return None
    if s.startswith("["):
        parsed = json.loads(s)
        return [str(x).strip() for x in parsed if str(x).strip()] or None
    return [part.strip() for part in s.split(";") if part.strip()] or None


def _resolve_modal_config_path(
    config_path: str,
    profile: str | None = None,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    """Loads JSON training config strictly; fails fast when config_path does not exist."""
    return load_training_config(config_path, profile=profile, overrides=overrides)


def _sync_hardware_runtime_flags(cfg: dict[str, Any], requested_gpu: str | None = None) -> dict[str, Any]:
    """Propagates `hardware` flags (`gradient_checkpointing`, `num_workers`, `bf16`, `gpu`) into runtime config."""
    hw = cfg.get("hardware") or {}
    if not isinstance(hw, dict):
        hw = {}
    if hw.get("gradient_checkpointing") is not None:
        cfg["gradient_checkpointing"] = bool(hw["gradient_checkpointing"])
    if hw.get("num_workers") is not None:
        cfg.setdefault("stage1", {})
        cfg["stage1"]["num_workers"] = int(hw["num_workers"])

    hw_bf16 = hw.get("bf16")
    if isinstance(hw_bf16, bool):
        cfg["bf16"] = hw_bf16
    elif hw_bf16 == "auto":
        cfg.pop("bf16", None)

    req_gpu = requested_gpu if (requested_gpu is not None and str(requested_gpu).strip()) else hw.get("gpu")
    if req_gpu is not None and str(req_gpu).strip():
        cfg["requested_gpu"] = str(req_gpu).strip()
    return cfg


def _run_training_job(
    config_path: str = "configs/train_qwen.json",
    config_overrides: dict[str, Any] | None = None,
    profile: str | None = None,
    overrides: list[str] | None = None,
    requested_gpu: str | None = None,
    resolved_cfg: dict[str, Any] | None = None,
) -> str:
    """Shared execution helper for unified Modal training worker."""
    from namethatllm.trainer import run_training_pipeline

    if resolved_cfg is not None:
        cfg = copy.deepcopy(resolved_cfg)
    else:
        cfg = _resolve_modal_config_path(config_path, profile=profile, overrides=overrides)
    if config_overrides:
        cfg.update(config_overrides)

    cfg["input_dir"] = "/datasets"
    out_sub = cfg.get("output_dir", "export_champion_qwen3_14b")
    cfg["output_dir"] = str(Path("/checkpoints") / Path(out_sub).name)
    _sync_hardware_runtime_flags(cfg, requested_gpu=requested_gpu)

    if "stage1" not in cfg:
        cfg["stage1"] = {}
    cfg["stage1"].setdefault("batch_size", 16)
    cfg["stage1"].setdefault("gradient_accumulation_steps", 2)
    cfg["stage1"].setdefault("epochs", 2)
    cfg["stage1"].setdefault("max_samples", 150000)

    def _on_checkpoint(event: str, step: Any):
        if event == "checkpoint_saved":
            try:
                checkpoints_volume.commit()
                print(f"[Modal Cloud Worker] Permanently committed intermediate checkpoint ({step}) to ntl-checkpoints volume!")
            except Exception as e:
                print(f"[Modal Cloud Worker] Checkpoint volume commit note: {e}")

    out_path = run_training_pipeline(cfg, step_callback=_on_checkpoint)
    checkpoints_volume.commit()
    print(f"[Modal Worker] Training successfully completed. Checkpoints committed to: {out_path}")
    return str(out_path)


if modal is not None:
    app = modal.App("ntl-inhouse-trainer")

    trainer_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .pip_install(
            "torch>=2.4.0,<2.5.0",
            "transformers>=4.45.0,<5.0.0",
            "peft>=0.12.0",
            "accelerate>=0.34.0",
            "pandas>=2.0.0",
            "numpy>=1.24.0",
            "scikit-learn>=1.3.0",
            "pyarrow>=14.0.0",
            "safetensors>=0.4.0",
            "huggingface_hub>=0.24.0",
            "fastparquet>=2024.5.0",
            "matplotlib>=3.8.0",
            "scipy>=1.11.0",
            "pytest>=8.0.0",
        )
        .pip_install(
            "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
        )
        .add_local_python_source("namethatllm")
        .add_local_dir(str(repo_root / "configs"), remote_path="/root/configs")
        .add_local_dir(str(repo_root / "tests"), remote_path="/root/tests")
    )

    checkpoints_volume = modal.Volume.from_name("ntl-checkpoints", create_if_missing=True)
    datasets_volume = modal.Volume.from_name("ntl-datasets", create_if_missing=True)

    bge_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.6.0",
            "transformers>=4.45.0",
            "peft>=0.12.0",
            "accelerate>=0.34.0",
            "pandas>=2.0.0",
            "numpy>=1.24.0",
            "scikit-learn>=1.3.0",
            "pyarrow>=14.0.0",
            "safetensors>=0.4.0",
            "huggingface_hub>=0.24.0",
            "fastparquet>=2024.5.0",
        )
        .add_local_python_source("namethatllm")
        .add_local_dir(str(repo_root / "configs"), remote_path="/root/configs")
    )

    data_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("kaggle", "six", "pandas", "pyarrow", "fastparquet")
        .add_local_python_source("namethatllm")
    )

    @app.function(
        image=data_image,
        volumes={"/datasets": datasets_volume},
        secrets=[modal.Secret.from_name("kaggle-secret")],
        timeout=600,
    )
    def sync_cloud_datasets() -> int:
        """Downloads official Kaggle and external pool datasets directly into /datasets on Modal."""
        import subprocess
        import zipfile
        import pandas as pd
        from pathlib import Path

        _configure_kaggle_auth()

        ds_root = Path("/datasets")
        ds_root.mkdir(parents=True, exist_ok=True)

        def _run_kg(cmd_list):
            res = subprocess.run(cmd_list, capture_output=True, text=True)
            if res.stdout:
                print(res.stdout)
            if res.stderr:
                print(res.stderr)
            if res.returncode != 0:
                print(f"[Data Sync Warning] Command failed: {' '.join(cmd_list)}")
            return res.returncode == 0

        print("[Data Sync] Downloading official competition data (train.csv, test.csv)...")
        _run_kg(["kaggle", "competitions", "download", "-c", "name-that-llm", "-p", "/datasets"])

        print("[Data Sync] Downloading nlm-matched-clean from Kaggle...")
        _run_kg(["kaggle", "datasets", "download", "-d", "dhruvtibarewal/nlm-matched-clean", "-p", "/datasets", "--unzip"])

        print("[Data Sync] Downloading pool_v4.parquet from Kaggle...")
        _run_kg(["kaggle", "datasets", "download", "-d", "nishantdahal/ntl-handwriting-blend", "-f", "pool_v4.parquet", "-p", "/datasets"])

        # Unpack any downloaded zip archives
        for z in list(ds_root.glob("*.zip")):
            print(f"[Data Sync] Extracting {z.name}...")
            with zipfile.ZipFile(z, "r") as zip_ref:
                zip_ref.extractall("/datasets")
            z.unlink()

        print("[Data Sync] Assembling canonical pool_120k.parquet from 4 pool files...")
        pool_files = ["nlm_matched_clean.parquet", "pool_v4.parquet", "nlm_pool_v5.parquet", "nlm_pool_v2.parquet"]
        dfs = []
        for fn in pool_files:
            fp = ds_root / fn
            if fp.exists():
                df = pd.read_parquet(fp)
                print(f"  [Pool Source] Ingested {fn}: {len(df):,} rows")
                dfs.append(df)
            else:
                print(f"  [Pool Source] Warning: {fn} not found in /datasets")

        if dfs:
            df_combined = pd.concat(dfs, ignore_index=True)
            raw_n = len(df_combined)
            df_dedup = df_combined.drop_duplicates(subset=["text"]).reset_index(drop=True)
            out_p = ds_root / "pool_120k.parquet"
            df_dedup.to_parquet(out_p, index=False)
            print(f"[Data Sync] Canonical pool_120k.parquet created: {raw_n:,} raw -> {len(df_dedup):,} unique passages.")
            n_rows = len(df_dedup)
        else:
            n_rows = 0

        datasets_volume.commit()
        print("[Data Sync] Datasets volume successfully committed!")
        return n_rows

    @app.function(
        image=data_image,
        volumes={"/checkpoints": checkpoints_volume},
        secrets=[modal.Secret.from_name("kaggle-secret")],
        timeout=600,
    )
    def push_kaggle_dataset_worker(
        checkpoint_dir: str = "/checkpoints/export_champion_qwen3_14b",
        heads_bytes: bytes | None = None,
        dataset_id: str | None = None,
        dataset_title: str | None = None,
        version_notes: str | None = None,
    ) -> str:
        """Uploads a Modal /checkpoints directory to a Kaggle dataset (create if new, else version)."""
        import shutil
        import subprocess
        from pathlib import Path

        ckpt = Path(checkpoint_dir)
        eff_id = dataset_id or "anilmittal/ntl-inhouse-two-stage-lora24"
        eff_title = dataset_title or "NTL In-House Two-Stage LoRA24"
        eff_notes = version_notes or "Update Modal checkpoint dataset"
        is_legacy_v1 = eff_id == "anilmittal/ntl-inhouse-two-stage-lora24"

        if heads_bytes is not None:
            heads_p = ckpt / "heads.safetensors"
            print(f"[Modal Kaggle Push] Writing {len(heads_bytes):,} bytes to {heads_p}...")
            heads_p.write_bytes(heads_bytes)
            checkpoints_volume.commit()
            print("[Modal Kaggle Push] Committed volume with restored heads.")

        _configure_kaggle_auth()

        if is_legacy_v1:
            meta_p = ckpt / "dataset-metadata.json"
            if not meta_p.exists():
                meta_content = json.dumps({"title": eff_title, "id": eff_id, "licenses": [{"name": "CC0-1.0"}]})
                meta_p.write_text(meta_content, encoding="utf-8")

            # Ensure the 4 family specialist gates are copied into family_gates/
            gates_dst = ckpt / "family_gates"
            gates_dst.mkdir(parents=True, exist_ok=True)
            for g_name in ["export_gemini_gate_clean", "export_glm_gate_clean", "export_gpt_gate_clean", "export_claude_gate_clean"]:
                src_g = Path("/checkpoints") / g_name
                dst_g = gates_dst / g_name
                dst_g.mkdir(parents=True, exist_ok=True)
                for fname in ["heads.safetensors", "meta.json"]:
                    if (src_g / fname).exists():
                        shutil.copy2(src_g / fname, dst_g / fname)
            checkpoints_volume.commit()
            print("[Modal Kaggle Push] Synced 4 family specialist gates to family_gates/ and committed volume.")
            upload_dir = ckpt
        else:
            upload_dir = Path("/tmp/kaggle_dataset_stage")
            if upload_dir.exists():
                shutil.rmtree(upload_dir, ignore_errors=True)
            upload_dir.mkdir(parents=True, exist_ok=True)
            if (ckpt / "adapter").is_dir():
                shutil.copytree(ckpt / "adapter", upload_dir / "adapter")
            for fname in (
                "adapter_model.safetensors",
                "adapter_config.json",
                "heads.safetensors",
                "heads.pt",
                "meta.json",
                "resolved_config.json",
                "wPCA_bank.npz",
                "benchmark_1800_eval.json",
                "stage2_cv_report.json",
            ):
                src_f = ckpt / fname
                if src_f.is_file():
                    shutil.copy2(src_f, upload_dir / fname)
            meta_p = upload_dir / "dataset-metadata.json"
            meta_p.write_text(json.dumps({"title": eff_title, "id": eff_id, "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")

        exists_chk = subprocess.run(["kaggle", "datasets", "status", eff_id], capture_output=True, text=True)
        if exists_chk.returncode == 0:
            print(f"[Modal Kaggle Push] Creating new version on existing dataset {eff_id} from {upload_dir}...")
            cmd = ["kaggle", "datasets", "version", "-p", str(upload_dir), "-m", eff_notes, "-r", "zip"]
        else:
            print(f"[Modal Kaggle Push] Creating new Kaggle dataset {eff_id} from {upload_dir}...")
            cmd = ["kaggle", "datasets", "create", "-p", str(upload_dir), "-r", "zip"]

        res = subprocess.run(cmd, capture_output=True, text=True)
        print("stdout:", res.stdout)
        print("stderr:", res.stderr)
        if not is_legacy_v1 and upload_dir.exists():
            shutil.rmtree(upload_dir, ignore_errors=True)
        if res.returncode != 0:
            raise RuntimeError(f"kaggle dataset upload failed ({cmd[2]}): {res.stderr}\n{res.stdout}")
        return res.stdout

    @app.function(
        image=data_image,
        volumes={"/checkpoints": checkpoints_volume},
        secrets=[modal.Secret.from_name("kaggle-secret")],
        timeout=600,
    )
    def sync_specialists_worker() -> dict[str, Any]:
        """Syncs within-family specialists from Kaggle into /checkpoints volume."""
        import subprocess
        from pathlib import Path

        _configure_kaggle_auth()

        spec_root = Path("/checkpoints/training_v14_output")
        gemini_spec_p = spec_root / "export_gemini_specialist_14b"
        if not gemini_spec_p.exists():
            print("[Modal Specialist Sync] Downloading anilmittal/name-that-llm-lora-peft-training kernel output...")
            spec_root.mkdir(parents=True, exist_ok=True)
            res_kg = subprocess.run(["kaggle", "kernels", "output", "anilmittal/name-that-llm-lora-peft-training", "-p", str(spec_root)], capture_output=True, text=True)
            print("[Modal Specialist Sync] stdout:", res_kg.stdout)
            if res_kg.stderr:
                print("[Modal Specialist Sync] stderr:", res_kg.stderr)
            checkpoints_volume.commit()
        else:
            print("[Modal Specialist Sync] 14B specialists already cached in /checkpoints.")

        claude_spec_p = Path("/checkpoints/qwen3_8b_claude")
        if not (claude_spec_p / "final").exists():
            print("[Modal Specialist Sync] Downloading zbigniewkirchner/ntl-qwen3-8b-lora-claude-head...")
            claude_spec_p.mkdir(parents=True, exist_ok=True)
            res_cl = subprocess.run(["kaggle", "datasets", "download", "-d", "zbigniewkirchner/ntl-qwen3-8b-lora-claude-head", "-p", str(claude_spec_p), "--unzip"], capture_output=True, text=True)
            print("[Modal Specialist Sync] stdout:", res_cl.stdout)
            if res_cl.stderr:
                print("[Modal Specialist Sync] stderr:", res_cl.stderr)
            checkpoints_volume.commit()
        else:
            print("[Modal Specialist Sync] Claude specialist already cached in /checkpoints.")

        return {
            "v14_exists": gemini_spec_p.exists(),
            "claude_exists": (claude_spec_p / "final").exists(),
        }

    @app.function(
        gpu="A100-80GB:1",
        timeout=600,  # 10 minutes max for test suite
        image=trainer_image,
    )
    def test_cloud_worker() -> str:
        """Runs the full pytest test suite inside the Modal container on an A100 GPU to catch any environment bugs."""
        import subprocess

        cmd = [sys.executable, "-m", "pytest", "-v", "/root/tests"]
        print(f"[Modal Test] Executing pytest inside Modal A100 container: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(res.stdout)
        if res.stderr:
            print(res.stderr)
        if res.returncode != 0:
            raise RuntimeError(f"Pytest failed on Modal cloud worker with exit code {res.returncode}")
        print("[Modal Test] All unit and integration tests passed cleanly on Modal A100!")
        return "ALL_TESTS_PASSED"

    @app.function(
        gpu="A100-80GB:1",
        timeout=1200,  # 20 minutes max for smoke run
        image=trainer_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def smoke_cloud_worker(backbone: str = "Qwen/Qwen2.5-0.5B", keep_layers: int = 4) -> str:
        """
        Runs an ultra-fast 2-minute end-to-end smoke training pipeline on A100 to catch any
        bugs (CUDA, FlashAttention-2, BF16, SWA, Ridge blending, volumes) before full training.
        """
        import pandas as pd
        from namethatllm.config import LABELS
        from namethatllm.trainer import run_training_pipeline

        smoke_dir = Path("/tmp/ntl_smoke")
        smoke_dir.mkdir(parents=True, exist_ok=True)
        train_p = smoke_dir / "train.csv"
        pool_p = smoke_dir / "pool_120k.parquet"

        dataset_root = Path("/datasets")
        if (dataset_root / "train.csv").exists():
            input_dir = str(dataset_root)
        else:
            print("[Modal Smoke] No train.csv in /datasets; synthesizing 72 smoke passages (18 classes x 4 prompts)...")
            smoke_rows = []
            for p_idx in range(4):
                p_id = f"smoke_prompt_{p_idx}"
                for c_idx in range(18):
                    model_name = LABELS[c_idx]
                    text = f"This is an automated smoke test passage for model {model_name} on prompt {p_id}. " * 5
                    smoke_rows.append({"prompt_id": p_id, "model": model_name, "text": text})
            df_smoke = pd.DataFrame(smoke_rows)
            df_smoke.to_csv(train_p, index=False)
            df_smoke.to_parquet(pool_p, index=False)
            input_dir = str(smoke_dir)

        smoke_cfg = {
            "backbone": backbone,
            "keep_layers": keep_layers,
            "layers": [2, keep_layers] if keep_layers >= 2 else [1],
            "max_len": 128,
            "input_dir": input_dir,
            "output_dir": "/checkpoints/export_smoke_test",
            "bf16": True,
            "family_margin": 0.20,
            "supcon_weight": 0.15,
            "stage1": {
                "enabled": True,
                "batch_size": 4,
                "gradient_accumulation_steps": 1,
                "epochs": 1,
                "max_samples": 72,
                "warmup_steps": 2,
            },
            "stage2": {
                "enabled": True,
                "batch_size": 2,
                "gradient_accumulation_steps": 1,
                "epochs": 1,
                "n_splits": 2,
                "check_overfitting": True,
                "warmup_steps": 2,
                "swa": True,
            },
        }

        print(f"[Modal Smoke] Launching 2-minute smoke pipeline on A100 with {backbone}...")
        out_path = run_training_pipeline(smoke_cfg)
        checkpoints_volume.commit()
        print(f"[Modal Smoke] SUCCESS! End-to-end smoke test passed cleanly. Output: {out_path}")
        return str(out_path)

    @app.function(
        gpu="A100-80GB:1",
        timeout=43200,  # 12 hours maximum execution budget
        image=trainer_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def train_cloud_worker(
        config_path: str = "configs/train_qwen.json",
        config_overrides: dict[str, Any] | None = None,
        profile: str | None = None,
        overrides: list[str] | None = None,
        requested_gpu: str | None = None,
        resolved_cfg: dict[str, Any] | None = None,
    ) -> str:
        """Executes full Two-Stage training pipeline on Modal GPU configured via hardware.with_options()."""
        return _run_training_job(
            config_path=config_path,
            config_overrides=config_overrides,
            profile=profile,
            overrides=overrides,
            requested_gpu=requested_gpu,
            resolved_cfg=resolved_cfg,
        )

    @app.function(
        gpu="H100",
        timeout=3600,
        image=trainer_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def lr_sweep_worker(
        config_path: str = "configs/train_qwen.json",
        profile: str | None = None,
        overrides: list[str] | None = None,
        requested_gpu: str | None = None,
        resolved_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Runs 3 sequential Stage-1 LR micro-sweep trials on one H100 container and summarizes results."""
        import gc
        import torch
        from namethatllm.config import LABELS
        from namethatllm.trainer import run_training_pipeline

        if resolved_cfg is not None:
            base_cfg = copy.deepcopy(resolved_cfg)
        else:
            base_cfg = _resolve_modal_config_path(config_path, profile=profile, overrides=overrides)
        sweep_root = Path("/checkpoints/lr_sweep_runs")
        sweep_root.mkdir(parents=True, exist_ok=True)
        reports_root = sweep_root / "reports"
        reports_root.mkdir(parents=True, exist_ok=True)

        trials_spec = [
            ("lr_a", 5.0e-5, 1.5e-4, 2.0),
            ("lr_b", 8.0e-5, 2.0e-4, 2.0),
            ("lr_c", 1.2e-4, 2.5e-4, 2.0),
        ]
        results: list[dict[str, Any]] = []
        for t_name, lr_lora, lr_head, lora_ratio in trials_spec:
            t_cfg = copy.deepcopy(base_cfg)
            t_cfg["name"] = f"{base_cfg.get('name', 'sweep')}_{t_name}"
            t_cfg["input_dir"] = "/datasets"
            t_out = sweep_root / t_name
            t_cfg["output_dir"] = str(t_out)
            _sync_hardware_runtime_flags(t_cfg, requested_gpu=requested_gpu)
            t_cfg["eval_benchmark"] = True
            s1 = dict(t_cfg.get("stage1", {}))
            s1.update({
                "enabled": True,
                "epochs": 1,
                "max_samples": 3600,
                "class_quotas": {c: 200 for c in LABELS},
                "batch_size": 16,
                "gradient_accumulation_steps": 2,
                "eval_batch_size": 32,
                "warmup_steps": 15,
                "eval_steps": 0,
                "save_steps": 0,
                "lr_lora": lr_lora,
                "lr_head": lr_head,
                "lora_plus_ratio": lora_ratio,
            })
            t_cfg["stage1"] = s1
            s2 = dict(t_cfg.get("stage2", {}))
            s2.update({"enabled": False, "check_overfitting": False})
            t_cfg["stage2"] = s2

            print(f"[LR Sweep] Starting trial {t_name}: lr_lora={lr_lora:.1e}, lr_head={lr_head:.1e}, ratio={lora_ratio}")
            run_training_pipeline(t_cfg)

            sum_p = t_out / "reports" / "report_summary.json"
            tel_p = t_out / "reports" / "training_telemetry.jsonl"
            rep = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {}
            s1_losses: list[float] = []
            if tel_p.is_file():
                for line in tel_p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if int(rec.get("stage", 1)) == 1 and rec.get("loss") is not None:
                        s1_losses.append(float(rec["loss"]))

            lr_h = (rep.get("health") or {}).get("learning_rate") or {}
            sc_h = (rep.get("health") or {}).get("speed_cost") or {}
            hl = rep.get("headline") or {}
            cal = rep.get("calibration") or {}
            row = {
                "trial": t_name,
                "lr_lora": lr_lora,
                "lr_head": lr_head,
                "lora_plus_ratio": lora_ratio,
                "max_warmup_loss": float(max(s1_losses[:15])) if s1_losses else 0.0,
                "final_train_loss": float(sum(s1_losses[-min(5, len(s1_losses)) :]) / max(min(5, len(s1_losses)), 1)) if s1_losses else 0.0,
                "p95_lora_gn": float(lr_h.get("p95_lora_grad_norm", 0.0)),
                "p95_head_gn": float(lr_h.get("p95_head_grad_norm", 0.0)),
                "mean_samples_per_sec": float((sc_h.get("stage1") or {}).get("samples_per_sec", sc_h.get("mean_samples_per_sec", 0.0))),
                "peak_vram_gb": float(sc_h.get("peak_vram_gb", 0.0)),
                "bench_1800_bacc": float(hl.get("plain_bacc", 0.0)),
                "bench_1800_nll": float(cal.get("nll_raw", 0.0)),
                "gem4_bacc": float(hl.get("gem4_bacc", 0.0)),
                "sister_37_38_acc": float(hl.get("sister_37_38_acc", 0.0)),
            }
            results.append(row)
            checkpoints_volume.commit()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        md_lines = [
            f"# LR Micro-Sweep Summary (`{config_path}`)",
            "",
            "| Trial | lr_lora | lr_head | Max Warmup Loss | Final Loss | p95 LoRA GN | p95 Head GN | Samples/s | Peak VRAM | Bench BAcc | Bench NLL | Gem4 BAcc | 3.7v3.8 Acc |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in results:
            md_lines.append(
                f"| `{r['trial']}` | {r['lr_lora']:.1e} | {r['lr_head']:.1e} | {r['max_warmup_loss']:.4f} | "
                f"{r['final_train_loss']:.4f} | {r['p95_lora_gn']:.2f} | {r['p95_head_gn']:.2f} | "
                f"{r['mean_samples_per_sec']:.1f} | {r['peak_vram_gb']:.2f}GB | {r['bench_1800_bacc']*100:.2f}% | "
                f"{r['bench_1800_nll']:.4f} | {r['gem4_bacc']*100:.2f}% | {r['sister_37_38_acc']*100:.2f}% |"
            )
        md_text = "\n".join(md_lines) + "\n"
        payload = {"config_path": config_path, "trials": results}
        json_text = json.dumps(payload, indent=2)
        for target_dir in (sweep_root, reports_root):
            (target_dir / "lr_sweep_summary.md").write_text(md_text, encoding="utf-8")
            (target_dir / "lr_sweep_summary.json").write_text(json_text, encoding="utf-8")
        checkpoints_volume.commit()
        print("[LR Sweep] Summary written to /checkpoints/lr_sweep_runs/lr_sweep_summary.md")
        return payload

    @app.function(
        gpu="A100-80GB:1",
        timeout=1800,
        image=trainer_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def eval_cloud_worker(
        checkpoint_dir: str = "/checkpoints/export_champion_qwen3_14b",
        texts: list[str] | None = None,
        labels: list[int] | None = None,
        groups: list[Any] | None = None,
        eval_specialists: bool = True,
        extra_groups: dict[str, list[Any]] | None = None,
    ) -> dict[str, Any]:
        """Runs fast inference on holdout texts using the champion checkpoint on an A100 GPU."""
        import functools
        import json
        import torch
        import numpy as np
        from pathlib import Path
        from peft import PeftModel
        from transformers import AutoConfig, AutoTokenizer, AutoModel
        from safetensors import safe_open
        from namethatllm.config import LABELS
        from namethatllm.neural_extractor import compute_centered_logits
        from namethatllm.trainer import (
            MultiLayerLoRAClassifier,
            _disable_final_norm,
            collate_text_batch,
            TextSequenceDataset,
            compute_grouped_inference_logits,
        )
        from torch.utils.data import DataLoader
        from sklearn.metrics import balanced_accuracy_score

        ckpt = Path(checkpoint_dir)
        meta_p = ckpt / "meta.json"
        if meta_p.exists():
            with open(meta_p, "r", encoding="utf-8") as f:
                meta = json.load(f)
        else:
            meta = {}

        backbone_name = meta.get("backbone", "Qwen/Qwen3-14B-Base")
        keep_layers = int(meta.get("cfg", {}).get("keep", 27))
        layers = meta.get("cfg", {}).get("layers", [2, 4, 6, 9, 13, 17, 22, 27])
        max_len = int(meta.get("cfg", {}).get("max_len", 384))
        end_id = int(meta.get("cfg", {}).get("end_token_id", 151643))
        classes = meta.get("classes", LABELS)
        num_classes = len(classes)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"[Modal Eval] Loading tokenizer and config for {backbone_name} (keep_layers={keep_layers})...")
        tok = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=True, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        base_cfg = AutoConfig.from_pretrained(backbone_name, trust_remote_code=True)
        base_cfg.num_hidden_layers = keep_layers
        base_cfg.use_cache = False
        if getattr(base_cfg, "layer_types", None) is not None:
            base_cfg.layer_types = base_cfg.layer_types[:keep_layers]

        print("[Modal Eval] Loading base model on A100 GPU...")
        base_model = AutoModel.from_pretrained(
            backbone_name,
            config=base_cfg,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        ).to(device)
        _disable_final_norm(base_model)

        adapter_dir = ckpt / "adapter"
        if adapter_dir.exists():
            print(f"[Modal Eval] Loading LoRA adapter from {adapter_dir}...")
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        else:
            peft_model = base_model

        model = MultiLayerLoRAClassifier(
            peft_model,
            hidden_size=base_cfg.hidden_size,
            layers=layers,
            num_classes=num_classes,
        ).to(device)

        heads_p = ckpt / "heads.safetensors"
        if heads_p.exists():
            print(f"[Modal Eval] Loading heads weights from {heads_p}...")
            with safe_open(str(heads_p), framework="pt", device="cpu") as sf:
                for i in range(len(model.norms)):
                    w_k = f"norms.{i}.weight"
                    if w_k in sf.keys():
                        model.norms[i].weight.data.copy_(sf.get_tensor(w_k).to(device))
                    b_k = f"norms.{i}.bias"
                    if b_k in sf.keys() and hasattr(model.norms[i], "bias") and model.norms[i].bias is not None:
                        model.norms[i].bias.data.copy_(sf.get_tensor(b_k).to(device))
                if "plain.weight" in sf.keys():
                    model.plain_head.weight.data.copy_(sf.get_tensor("plain.weight").to(device))
                if "plain.bias" in sf.keys():
                    model.plain_head.bias.data.copy_(sf.get_tensor("plain.bias").to(device))
                if "centered.weight" in sf.keys():
                    model.centered_head.weight.data.copy_(sf.get_tensor("centered.weight").to(device))
                if "centered.bias" in sf.keys():
                    model.centered_head.bias.data.copy_(sf.get_tensor("centered.bias").to(device))

        model.eval()

        if texts is None:
            from namethatllm.ablation import build_unseen_holdout_dataset
            df_unseen, _ = build_unseen_holdout_dataset(Path("/datasets"))
            texts = df_unseen["text"].tolist()
            lab_map = {name: i for i, name in enumerate(classes)}
            labels = [lab_map[m] for m in df_unseen["model"]]
            if groups is None and "prompt_id" in df_unseen.columns:
                groups = df_unseen["prompt_id"].tolist()

        print(f"[Modal Eval] Extracting features Z_unseen on {len(texts)} holdout texts...")
        dummy_labels = [0] * len(texts)
        ds = TextSequenceDataset(texts, dummy_labels, None, tok, max_len=max_len, end_id=end_id)
        loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=functools.partial(collate_text_batch, pad_token_id=end_id))

        Z_list = []
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for batch in loader:
                    mb_ids = batch["input_ids"].to(device)
                    mb_mask = batch["attention_mask"].to(device)
                    max_l = max(int(mb_mask.sum(dim=1).max().item()), 2)
                    z_b = model.forward_features(mb_ids[:, :max_l], mb_mask[:, :max_l], drop_first_token=True)
                    Z_list.append(z_b.float().cpu().numpy())

        Z_unseen = np.vstack(Z_list)
        print(f"[Modal Eval] Extracted Z_unseen: shape={Z_unseen.shape}, dtype={Z_unseen.dtype}")

        W_p = model.plain_head.weight.detach().cpu().float().numpy()
        b_p = model.plain_head.bias.detach().cpu().float().numpy()
        W_c = model.centered_head.weight.detach().cpu().float().numpy()
        b_c = model.centered_head.bias.detach().cpu().float().numpy()

        res_logits = compute_grouped_inference_logits(
            Z_unseen,
            plain_weight=W_p,
            plain_bias=b_p,
            centered_weight=W_c,
            centered_bias=b_c,
            groups=groups,
            blend_centered=0.20,
        )

        extra_centered: dict[str, Any] = {}
        if extra_groups:
            for g_name, g_vals in extra_groups.items():
                if len(g_vals) == len(Z_unseen):
                    lp_c, valid_mask = compute_centered_logits(Z_unseen, np.asarray(g_vals), W_c, b_c, classes)
                    grp_res = compute_grouped_inference_logits(
                        Z_unseen,
                        plain_weight=W_p,
                        plain_bias=b_p,
                        centered_weight=W_c,
                        centered_bias=b_c,
                        groups=g_vals,
                        blend_centered=0.20,
                    )
                    extra_centered[f"centered_lp_{g_name}"] = lp_c.astype(np.float32).tolist()
                    extra_centered[f"centered_active_{g_name}"] = valid_mask.astype(bool).tolist()
                    extra_centered[f"grouped_centered_logits_{g_name}"] = grp_res["logits_centered"].astype(np.float32).tolist()

        acc_plain = 0.0
        acc_centered = 0.0
        acc_blended = 0.0
        acc_plain_sinkhorn = 0.0
        acc_sinkhorn = 0.0

        if labels is not None:
            y_arr = np.array(labels)
            pred_p = res_logits["logits_plain"].argmax(axis=1)
            pred_c = res_logits["logits_centered"].argmax(axis=1)
            pred_b = res_logits["logits_blend"].argmax(axis=1)
            pred_p_sk = res_logits["probs_plain_sinkhorn"].argmax(axis=1)
            pred_sk = res_logits["probs_sinkhorn"].argmax(axis=1)

            acc_plain = float(balanced_accuracy_score(y_arr, pred_p))
            acc_centered = float(balanced_accuracy_score(y_arr, pred_c))
            acc_blended = float(balanced_accuracy_score(y_arr, pred_b))
            acc_plain_sinkhorn = float(balanced_accuracy_score(y_arr, pred_p_sk))
            acc_sinkhorn = float(balanced_accuracy_score(y_arr, pred_sk))

            print(f"[Modal Eval] Plain Head BAcc              : {acc_plain*100:.2f}%")
            print(f"[Modal Eval] Centered Head BAcc           : {acc_centered*100:.2f}%")
            print(f"[Modal Eval] Blended Head BAcc (80/20)    : {acc_blended*100:.2f}%")
            print(f"[Modal Eval] Plain + Sinkhorn BAcc        : {acc_plain_sinkhorn*100:.2f}%")
            print(f"[Modal Eval] Blended + Sinkhorn BAcc      : {acc_sinkhorn*100:.2f}%")

            print("\n" + "=" * 125)
            print(f"{'Class Name':<24} | {'True':<5} | {'Pred (Plain)':<13} | {'BAcc (Plain)':<13} | {'Pred (P-Sink)':<14} | {'BAcc (P-Sink)':<14} | {'Pred (B-Sink)':<14} | {'BAcc (B-Sink)':<14}")
            print("-" * 125)
            for idx, c_name in enumerate(classes):
                m_cls = (y_arr == idx)
                cnt_true = int(m_cls.sum())
                cnt_pred_p = int((pred_p == idx).sum())
                cnt_pred_p_sk = int((pred_p_sk == idx).sum())
                cnt_pred_sk = int((pred_sk == idx).sum())
                acc_cls_p = float((pred_p[m_cls] == idx).mean()) if cnt_true > 0 else 0.0
                acc_cls_p_sk = float((pred_p_sk[m_cls] == idx).mean()) if cnt_true > 0 else 0.0
                acc_cls_sk = float((pred_sk[m_cls] == idx).mean()) if cnt_true > 0 else 0.0
                print(f"{c_name:<24} | {cnt_true:<5} | {cnt_pred_p:<13} | {acc_cls_p*100:5.1f}%       | {cnt_pred_p_sk:<14} | {acc_cls_p_sk*100:5.1f}%        | {cnt_pred_sk:<14} | {acc_cls_sk*100:5.1f}%")
            print("=" * 125 + "\n")

        specialist_logits = {}
        specialist_classes = {}

        if eval_specialists and texts is not None and len(texts) > 0:
            import gc
            from namethatllm.config import FAMILIES
            from scipy.special import softmax as sp_softmax

            spec_root = Path("/checkpoints/training_v14_output")
            claude_spec_p = Path("/checkpoints/qwen3_8b_claude")

            # 4. Run 14B specialists (gemini, glm, gpt) using the loaded Qwen3-14B base
            P_main = sp_softmax(res_logits["logits_plain"], axis=1)

            spec_candidate_dirs = {
                "gemini": [
                    Path("/checkpoints/export_gemini_gate_mlp"),
                    Path("/checkpoints/export_champion_qwen3_14b/family_gates/export_gemini_gate_mlp"),
                    Path("/checkpoints/export_gemini_gate_clean"),
                    Path("/checkpoints/export_champion_qwen3_14b/family_gates/export_gemini_gate_clean"),
                    spec_root / "export_gemini_specialist_14b",
                ],
                "glm": [
                    Path("/checkpoints/export_glm_gate_clean"),
                    Path("/checkpoints/export_champion_qwen3_14b/family_gates/export_glm_gate_clean"),
                    spec_root / "export_glm_specialist_14b",
                ],
                "gpt": [
                    Path("/checkpoints/export_gpt_gate_clean"),
                    Path("/checkpoints/export_champion_qwen3_14b/family_gates/export_gpt_gate_clean"),
                    spec_root / "export_gpt_specialist_14b",
                ],
            }

            for fam_name, fam_cols in [("gemini", FAMILIES["gemini"]), ("glm", FAMILIES["glm"]), ("gpt", FAMILIES["gpt"])]:
                s_dir = None
                for cand in spec_candidate_dirs[fam_name]:
                    if cand.exists() and ((cand / "heads.safetensors").exists() or (cand / "adapter").exists()):
                        s_dir = cand
                        break

                if s_dir is None:
                    print(f"[Modal Specialist] Warning: No valid checkpoint found for {fam_name}; skipping.")
                    continue

                meta_s_p = s_dir / "meta.json"
                if meta_s_p.exists():
                    with open(meta_s_p, "r", encoding="utf-8") as f:
                        meta_s = json.load(f)
                else:
                    meta_s = {}
                s_classes = meta_s.get("classes", [LABELS[i] for i in fam_cols])
                specialist_classes[fam_name] = s_classes
                K_fam = len(s_classes)

                fam_prob_mass = P_main[:, fam_cols].sum(axis=1)
                cand_mask = np.isin(P_main.argmax(axis=1), fam_cols) | (fam_prob_mass >= 0.10)
                cand_idx = np.flatnonzero(cand_mask)
                print(f"[Modal Specialist {fam_name}] Running specialist from {s_dir} on {len(cand_idx)}/{len(texts)} candidate rows...")

                if len(cand_idx) > 0:
                    s_heads = s_dir / "heads.safetensors"
                    s_adapter = s_dir / "adapter"
                    has_adapter = s_adapter.exists() and (s_adapter / "adapter_config.json").exists()

                    if not has_adapter and s_heads.exists():
                        # Frozen feature gate (Non-linear MLP or Linear Ridge)
                        with safe_open(str(s_heads), framework="pt", device="cpu") as sf:
                            if "mlp_w1" in sf.keys():
                                print(f"[Modal Specialist {fam_name}] Evaluating Non-Linear MLP Head on frozen 14B features...")
                                w1 = sf.get_tensor("mlp_w1").to(device)
                                b1 = sf.get_tensor("mlp_b1").to(device)
                                w2 = sf.get_tensor("mlp_w2").to(device)
                                b2 = sf.get_tensor("mlp_b2").to(device)
                                ln_w = sf.get_tensor("ln_weight").to(device) if "ln_weight" in sf.keys() else None
                                ln_b = sf.get_tensor("ln_bias").to(device) if "ln_bias" in sf.keys() else None

                                with torch.no_grad():
                                    z_t = torch.from_numpy(Z_unseen).to(device, dtype=torch.float32)
                                    h = torch.nn.functional.gelu(z_t @ w1.T + b1)
                                    if ln_w is not None and ln_b is not None:
                                        h = torch.nn.functional.layer_norm(h, (h.shape[-1],), ln_w, ln_b)
                                    raw_logits_all = (h @ w2.T + b2)[:, :K_fam].float().cpu().numpy()
                            else:
                                print(f"[Modal Specialist {fam_name}] Evaluating Linear Ridge Head on frozen 14B features...")
                                w_plain = sf.get_tensor("plain.weight").to(device)
                                b_plain = sf.get_tensor("plain.bias").to(device)
                                with torch.no_grad():
                                    z_t = torch.from_numpy(Z_unseen).to(device, dtype=torch.float32)
                                    raw_logits_all = (z_t @ w_plain.T + b_plain)[:, :K_fam].float().cpu().numpy()

                        std_fam = float(np.std(raw_logits_all, axis=1).mean()) if len(raw_logits_all) > 0 else 1.0
                        temp_fam = max(1.0, std_fam / 4.2)
                        sc_logits_all = raw_logits_all / temp_fam

                        fam_logits_full = np.zeros((len(texts), K_fam), dtype=np.float32)
                        fam_logits_full[cand_idx] = sc_logits_all[cand_idx]
                        specialist_logits[fam_name] = fam_logits_full
                    else:
                        # Full adapter specialist
                        peft_model.load_adapter(str(s_adapter), adapter_name=fam_name)
                        peft_model.set_adapter(fam_name)

                        with safe_open(str(s_heads), framework="pt", device="cpu") as sf:
                            for i in range(len(model.norms)):
                                w_k = f"norms.{i}.weight"
                                if w_k in sf.keys():
                                    model.norms[i].weight.data.copy_(sf.get_tensor(w_k).to(device))
                                b_k = f"norms.{i}.bias"
                                if b_k in sf.keys() and hasattr(model.norms[i], "bias") and model.norms[i].bias is not None:
                                    model.norms[i].bias.data.copy_(sf.get_tensor(b_k).to(device))
                            w_plain = sf.get_tensor("plain.weight").to(device)
                            b_plain = sf.get_tensor("plain.bias").to(device)

                        cand_texts = [texts[i] for i in cand_idx]
                        cand_ds = TextSequenceDataset(cand_texts, [0] * len(cand_texts), None, tok, max_len=max_len, end_id=end_id)
                        cand_loader = DataLoader(cand_ds, batch_size=16, shuffle=False, collate_fn=collate_text_batch)

                        z_fam_list = []
                        with torch.no_grad():
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                for batch in cand_loader:
                                    mb_ids = batch["input_ids"].to(device)
                                    mb_mask = batch["attention_mask"].to(device)
                                    max_l = max(int(mb_mask.sum(dim=1).max().item()), 2)
                                    z_b = model.forward_features(mb_ids[:, :max_l], mb_mask[:, :max_l], drop_first_token=True)
                                    z_fam_list.append(z_b)

                        if z_fam_list:
                            z_fam = torch.cat(z_fam_list, dim=0)
                            raw_logits = (z_fam @ w_plain.T + b_plain).float().cpu().numpy()
                            std_fam = float(np.std(raw_logits, axis=1).mean()) if len(raw_logits) > 0 else 1.0
                            temp_fam = max(1.0, std_fam / 4.2)
                            sc_logits = raw_logits / temp_fam

                            fam_logits_full = np.zeros((len(texts), K_fam), dtype=np.float32)
                            fam_logits_full[cand_idx] = sc_logits
                            specialist_logits[fam_name] = fam_logits_full
                        else:
                            specialist_logits[fam_name] = np.zeros((len(texts), K_fam), dtype=np.float32)

                        peft_model.delete_adapter(fam_name)

                    if fam_name == "gemini" and labels is not None:
                        from namethatllm.config import LAB2I
                        y_np = np.array(labels)
                        idx_37 = LAB2I["gemini-3.7-flash"]
                        idx_38 = LAB2I["gemini-3.8-flash"]
                        gem_mask = np.isin(y_np, fam_cols)
                        pair_mask = np.isin(y_np, [idx_37, idx_38])
                        loc_37 = fam_cols.index(idx_37)
                        loc_38 = fam_cols.index(idx_38)

                        pred_gem_spec = fam_logits_full[gem_mask].argmax(axis=1)
                        y_gem_loc = np.array([fam_cols.index(y) for y in y_np[gem_mask]])
                        acc_gem_spec = float(balanced_accuracy_score(y_gem_loc, pred_gem_spec))

                        pred_gem_37 = float((pred_gem_spec[y_gem_loc == loc_37] == loc_37).mean())
                        pred_gem_38 = float((pred_gem_spec[y_gem_loc == loc_38] == loc_38).mean())

                        # Pairwise direct
                        pair_loc_preds = fam_logits_full[pair_mask][:, [loc_37, loc_38]].argmax(axis=1)
                        y_pair_loc = (y_np[pair_mask] == idx_38).astype(int)
                        acc_pair = float(balanced_accuracy_score(y_pair_loc, pair_loc_preds))

                        print("\n" + "=" * 80)
                        print(" [GEMINI SPECIALIST GATE BENCHMARK AUDIT (N=400, 100/class)]")
                        print(f"  Within-Gemini Balanced Accuracy (4 classes): {acc_gem_spec*100:.2f}%")
                        print(f"  gemini-3.7-flash Recall                    : {pred_gem_37*100:.2f}%")
                        print(f"  gemini-3.8-flash Recall                    : {pred_gem_38*100:.2f}%")
                        print(f"  Gemini 3.7 vs 3.8 Pairwise Balanced Acc    : {acc_pair*100:.2f}%")
                        print("=" * 80 + "\n")

            # 5. Free 14B model from GPU memory before loading Claude 8B
            del model, peft_model, base_model
            torch.cuda.empty_cache()
            gc.collect()

            # 6. Run Claude Specialist (Qwen3-8B)
            claude_adapter_dir = None
            for cand in [claude_spec_p / "final" / "adapter", claude_spec_p / "adapter"]:
                if (cand / "adapter_model.safetensors").exists():
                    claude_adapter_dir = cand
                    break
            if claude_adapter_dir is None:
                found = list(claude_spec_p.rglob("adapter_model.safetensors"))
                if found:
                    claude_adapter_dir = found[0].parent

            claude_readouts_p = None
            for cand in [claude_spec_p / "final" / "readouts.npz", claude_spec_p / "readouts.npz"]:
                if cand.exists():
                    claude_readouts_p = cand
                    break
            if claude_readouts_p is None:
                found = list(claude_spec_p.rglob("readouts.npz"))
                if found:
                    claude_readouts_p = found[0]

            claude_heads_p = None
            for cand in [claude_spec_p / "final" / "heads.safetensors", claude_spec_p / "heads.safetensors"]:
                if cand.exists():
                    claude_heads_p = cand
                    break
            if claude_heads_p is None:
                found = list(claude_spec_p.rglob("heads.safetensors"))
                if found:
                    claude_heads_p = found[0]

            if claude_adapter_dir is not None and claude_readouts_p is not None and claude_heads_p is not None:
                print(f"[Modal Specialist Claude] Loading Claude 8B: adapter={claude_adapter_dir}")
                rnpz = np.load(str(claude_readouts_p), allow_pickle=True)
                claude_coef = torch.from_numpy(rnpz["claude_coef"]).to(device)
                claude_intercept = torch.from_numpy(rnpz["claude_intercept"]).to(device)
                claude_cls = [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in rnpz["claude_classes"]]
                specialist_classes["claude"] = claude_cls

                claude_cols = FAMILIES["claude"]
                cand_mask_cl = np.isin(P_main.argmax(axis=1), claude_cols) | (P_main[:, claude_cols].sum(axis=1) >= 0.10)
                cand_idx_cl = np.flatnonzero(cand_mask_cl)
                print(f"[Modal Specialist Claude] Running Claude 8B on {len(cand_idx_cl)}/{len(texts)} candidate rows...")

                backbone_8b = "Qwen/Qwen3-8B-Base"
                tok_8b = AutoTokenizer.from_pretrained(backbone_8b, trust_remote_code=True, use_fast=True)
                if tok_8b.pad_token is None:
                    tok_8b.pad_token = tok_8b.eos_token
                cfg_8b = AutoConfig.from_pretrained(backbone_8b, trust_remote_code=True)
                cfg_8b.num_hidden_layers = 24
                cfg_8b.use_cache = False
                if getattr(cfg_8b, "layer_types", None) is not None:
                    cfg_8b.layer_types = cfg_8b.layer_types[:24]

                base_8b = AutoModel.from_pretrained(
                    backbone_8b,
                    config=cfg_8b,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    attn_implementation="flash_attention_2",
                ).to(device)
                _disable_final_norm(base_8b)

                peft_8b = PeftModel.from_pretrained(base_8b, str(claude_adapter_dir))
                model_8b = MultiLayerLoRAClassifier(
                    peft_8b,
                    hidden_size=cfg_8b.hidden_size,
                    layers=[2, 4, 6, 8, 12, 16, 20, 24],
                    num_classes=5,
                ).to(device)

                with safe_open(str(claude_heads_p), framework="pt", device="cpu") as sf:
                    for i in range(len(model_8b.norms)):
                        w_k = f"norms.{i}.weight"
                        if w_k in sf.keys():
                            model_8b.norms[i].weight.data.copy_(sf.get_tensor(w_k).to(device))
                        b_k = f"norms.{i}.bias"
                        if b_k in sf.keys() and hasattr(model_8b.norms[i], "bias") and model_8b.norms[i].bias is not None:
                            model_8b.norms[i].bias.data.copy_(sf.get_tensor(b_k).to(device))

                model_8b.eval()
                cand_texts_cl = [texts[i] for i in cand_idx_cl]
                cand_ds_cl = TextSequenceDataset(cand_texts_cl, [0] * len(cand_texts_cl), None, tok_8b, max_len=447, end_id=151643)
                cand_loader_cl = DataLoader(cand_ds_cl, batch_size=16, shuffle=False, collate_fn=collate_text_batch)

                z_cl_list = []
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for batch in cand_loader_cl:
                            mb_ids = batch["input_ids"].to(device)
                            mb_mask = batch["attention_mask"].to(device)
                            max_l = max(int(mb_mask.sum(dim=1).max().item()), 2)
                            z_b = model_8b.forward_features(mb_ids[:, :max_l], mb_mask[:, :max_l], drop_first_token=True)
                            z_cl_list.append(z_b)

                if z_cl_list:
                    z_cl = torch.cat(z_cl_list, dim=0)
                    raw_logits_cl = (z_cl @ claude_coef.T + claude_intercept).float().cpu().numpy()
                    cl_logits_full = np.zeros((len(texts), 5), dtype=np.float32)
                    cl_logits_full[cand_idx_cl] = raw_logits_cl
                    specialist_logits["claude"] = cl_logits_full
                else:
                    specialist_logits["claude"] = np.zeros((len(texts), 5), dtype=np.float32)

                del model_8b, peft_8b, base_8b
                torch.cuda.empty_cache()
                gc.collect()
            else:
                print(f"[Modal Specialist Claude] Warning: Claude assets missing in {claude_spec_p}")

        return {
            "acc_plain": acc_plain,
            "acc_centered": acc_centered,
            "acc_blended": acc_blended,
            "acc_plain_sinkhorn": acc_plain_sinkhorn,
            "acc_sinkhorn": acc_sinkhorn,
            "logits_plain": res_logits["logits_plain"].tolist(),
            "logits_centered": res_logits["logits_centered"].tolist(),
            "logits_blend": res_logits["logits_blend"].tolist(),
            "probs_plain_sinkhorn": res_logits["probs_plain_sinkhorn"].tolist(),
            "probs_sinkhorn": res_logits["probs_sinkhorn"].tolist(),
            "spec_logits_gemini": specialist_logits.get("gemini", np.zeros((len(texts), 4))).tolist(),
            "spec_logits_glm": specialist_logits.get("glm", np.zeros((len(texts), 2))).tolist(),
            "spec_logits_gpt": specialist_logits.get("gpt", np.zeros((len(texts), 5))).tolist(),
            "spec_logits_claude": specialist_logits.get("claude", np.zeros((len(texts), 5))).tolist(),
            "spec_classes_gemini": specialist_classes.get("gemini", []),
            "spec_classes_glm": specialist_classes.get("glm", []),
            "spec_classes_gpt": specialist_classes.get("gpt", []),
            "spec_classes_claude": specialist_classes.get("claude", []),
            "classes": classes,
            "extra_centered": extra_centered,
        }

    @app.function(
        gpu="A100-80GB:1",
        timeout=1200,
        image=trainer_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def compare_checkpoints_worker(
        checkpoint_dirs: list[str],
        eval_path: str = "/datasets/clean_benchmark_1800_rows.parquet",
        batch_size: int = 32,
        report_dir: str | None = None,
    ) -> dict[str, Any]:
        """Evaluates multiple Stage-1 checkpoints on Bench-1800 inside one GPU container (Plain vs. Plain + Sinkhorn)."""
        import functools
        import gc
        import json
        import numpy as np
        import pandas as pd
        import torch
        from pathlib import Path
        from peft import PeftModel
        from safetensors import safe_open
        from torch.utils.data import DataLoader
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        from namethatllm.config import LABELS
        from namethatllm.postprocess import apply_prior_and_sinkhorn
        from namethatllm.trainer import (
            MultiLayerLoRAClassifier,
            TextSequenceDataset,
            _disable_final_norm,
            collate_text_batch,
        )
        from namethatllm.training.evaluation import compute_detailed_metrics

        if not checkpoint_dirs:
            raise ValueError("checkpoint_dirs must contain at least one checkpoint directory.")

        eval_p = Path(eval_path)
        df_eval = pd.read_parquet(eval_p) if str(eval_p).endswith(".parquet") else pd.read_csv(eval_p)
        texts = df_eval["text"].astype(str).tolist()
        models_col = df_eval["model"].astype(str).tolist()

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        loaded_backbone: str | None = None
        loaded_keep: int | None = None
        loaded_tok_key: tuple[str, int, int] | None = None
        base_model = None
        tok = None
        loader = None

        comparisons: list[dict[str, Any]] = []
        md_lines = [
            "# Stage-1 Checkpoint Comparison (Plain vs. Plain + Sinkhorn)",
            "",
            f"* **Eval Dataset:** `{eval_path}` (`N={len(texts)}`)",
            "",
            "## 1. Summary",
            "",
            "| Checkpoint | Plain BAcc | Plain NLL | Plain+Sinkhorn BAcc | Delta | Plain Gem4 | Sinkhorn Gem4 | Plain 3.7v3.8 | Sinkhorn 3.7v3.8 | ZeroRec (P / S) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]

        for ckpt_str in checkpoint_dirs:
            ckpt = Path(ckpt_str)
            meta_p = ckpt / "meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
            cfg_m = meta.get("cfg", {})
            bb_name = str(meta.get("backbone") or cfg_m.get("backbone") or "Qwen/Qwen3-14B-Base")
            keep_layers = int(cfg_m.get("keep", 27))
            layers = [int(x) for x in cfg_m.get("layers", [2, 4, 6, 9, 13, 17, 22, 27])]
            max_len = int(cfg_m.get("max_len", 512))
            end_id = int(cfg_m.get("end_token_id", 151643))
            classes = list(meta.get("classes") or LABELS)

            if tok is None or bb_name != loaded_backbone:
                tok = AutoTokenizer.from_pretrained(bb_name, trust_remote_code=True, use_fast=True)
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token

            tok_key = (bb_name, max_len, end_id)
            if loader is None or tok_key != loaded_tok_key:
                ds = TextSequenceDataset(texts, [0] * len(texts), None, tok, max_len=max_len, end_id=end_id)
                collate_fn = functools.partial(collate_text_batch, pad_token_id=end_id)
                loader = DataLoader(ds, batch_size=int(batch_size), shuffle=False, collate_fn=collate_fn)
                loaded_tok_key = tok_key

            if base_model is None or (bb_name, keep_layers) != (loaded_backbone, loaded_keep):
                if base_model is not None:
                    del base_model
                    torch.cuda.empty_cache()
                    gc.collect()
                base_cfg = AutoConfig.from_pretrained(bb_name, trust_remote_code=True)
                base_cfg.num_hidden_layers = keep_layers
                base_cfg.use_cache = False
                if getattr(base_cfg, "layer_types", None) is not None:
                    base_cfg.layer_types = base_cfg.layer_types[:keep_layers]
                print(f"[Compare Checkpoints] Loading base model {bb_name} (keep={keep_layers}, max_len={max_len}) in BF16/FA2...")
                base_model = AutoModel.from_pretrained(
                    bb_name,
                    config=base_cfg,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                    attn_implementation="flash_attention_2",
                ).to(device)
                _disable_final_norm(base_model)
                loaded_backbone = bb_name
                loaded_keep = keep_layers

            lab_map = {name: i for i, name in enumerate(classes)}
            y_true = np.array([lab_map[m] for m in models_col], dtype=np.int64)

            adapter_dir = ckpt / "adapter"
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False) if adapter_dir.exists() else None
            model = None
            try:
                bb_wrap = peft_model if peft_model is not None else base_model
                model = MultiLayerLoRAClassifier(
                    bb_wrap,
                    hidden_size=int(base_model.config.hidden_size),
                    layers=layers,
                    num_classes=len(classes),
                ).to(device)
                heads_p = ckpt / "heads.safetensors"
                if heads_p.exists():
                    with safe_open(str(heads_p), framework="pt", device="cpu") as sf:
                        sf_keys = set(sf.keys())
                        for i in range(len(model.norms)):
                            w_k = f"norms.{i}.weight"
                            if w_k in sf_keys:
                                model.norms[i].weight.data.copy_(sf.get_tensor(w_k).to(device))
                            b_k = f"norms.{i}.bias"
                            if b_k in sf_keys and hasattr(model.norms[i], "bias") and model.norms[i].bias is not None:
                                model.norms[i].bias.data.copy_(sf.get_tensor(b_k).to(device))
                        if "plain.weight" in sf_keys:
                            model.plain_head.weight.data.copy_(sf.get_tensor("plain.weight").to(device))
                        if "plain.bias" in sf_keys:
                            model.plain_head.bias.data.copy_(sf.get_tensor("plain.bias").to(device))
                        if "centered.weight" in sf_keys:
                            model.centered_head.weight.data.copy_(sf.get_tensor("centered.weight").to(device))
                        if "centered.bias" in sf_keys:
                            model.centered_head.bias.data.copy_(sf.get_tensor("centered.bias").to(device))

                model.eval()
                logits_parts = []
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for batch in loader:
                            mb_ids = batch["input_ids"].to(device)
                            mb_mask = batch["attention_mask"].to(device)
                            max_l = max(int(mb_mask.sum(dim=1).max().item()), 2)
                            z_b = model.forward_features(mb_ids[:, :max_l], mb_mask[:, :max_l], drop_first_token=True)
                            lg_b = model.predict_plain(z_b)
                            logits_parts.append(lg_b.float().cpu().numpy())
                logits_plain = np.vstack(logits_parts)
            finally:
                if peft_model is not None:
                    base_model = peft_model.unload()
                    del peft_model
                if model is not None:
                    del model
                torch.cuda.empty_cache()
                gc.collect()

            m_plain = compute_detailed_metrics(logits_plain, y_true)
            probs_sk = apply_prior_and_sinkhorn(logits_plain)
            m_sk = compute_detailed_metrics(np.log(np.clip(probs_sk, 1e-8, 1.0)), y_true)
            delta_pp = (m_sk["bacc"] - m_plain["bacc"]) * 100.0

            print(f"\n=== Checkpoint Comparison: {ckpt_str} ===")
            print(
                f"Plain BAcc={m_plain['bacc']*100:.2f}% (NLL={m_plain['nll']:.4f}, Gem4={m_plain['gem_within_bacc']*100:.2f}%, "
                f"3.7v3.8={m_plain['sister_37_38_acc']*100:.2f}%) -> Plain+Sinkhorn BAcc={m_sk['bacc']*100:.2f}% "
                f"({delta_pp:+.2f}pp, Gem4={m_sk['gem_within_bacc']*100:.2f}%, 3.7v3.8={m_sk['sister_37_38_acc']*100:.2f}%)"
            )
            print("-" * 110)
            print(
                f"{'Class':<24} | {'True':>4} | {'P-Pred':>6} {'P-Rec':>6} {'P-Prec':>6} {'P-Bias':>6} | "
                f"{'S-Pred':>6} {'S-Rec':>6} {'S-Prec':>6} {'S-Bias':>6}"
            )
            print("-" * 110)

            pc_rows = []
            for r_p, r_s in zip(m_plain["per_class"], m_sk["per_class"]):
                print(
                    f"{r_p['model']:<24} | {r_p['true']:4d} | "
                    f"{r_p['preds']:6d} {r_p['recall']*100:5.1f}% {r_p['precision']*100:5.1f}% {r_p['bias']:5.2f}x | "
                    f"{r_s['preds']:6d} {r_s['recall']*100:5.1f}% {r_s['precision']*100:5.1f}% {r_s['bias']:5.2f}x"
                )
                pc_rows.append({
                    "idx": int(r_p["idx"]),
                    "model": str(r_p["model"]),
                    "true": int(r_p["true"]),
                    "plain_preds": int(r_p["preds"]),
                    "plain_recall": float(r_p["recall"]),
                    "plain_precision": float(r_p["precision"]),
                    "plain_bias": float(r_p["bias"]),
                    "sinkhorn_preds": int(r_s["preds"]),
                    "sinkhorn_recall": float(r_s["recall"]),
                    "sinkhorn_precision": float(r_s["precision"]),
                    "sinkhorn_bias": float(r_s["bias"]),
                })
            print("=" * 110)

            md_lines.append(
                f"| `{ckpt.name}` (`{ckpt_str}`) | {m_plain['bacc']*100:.2f}% | {m_plain['nll']:.4f} | "
                f"**{m_sk['bacc']*100:.2f}%** | {delta_pp:+.2f}% | {m_plain['gem_within_bacc']*100:.2f}% | "
                f"{m_sk['gem_within_bacc']*100:.2f}% | {m_plain['sister_37_38_acc']*100:.2f}% | "
                f"{m_sk['sister_37_38_acc']*100:.2f}% | {len(m_plain['zero_recall_classes'])} / {len(m_sk['zero_recall_classes'])} |"
            )

            comparisons.append({
                "checkpoint_dir": ckpt_str,
                "name": ckpt.name,
                "plain_bacc": float(m_plain["bacc"]),
                "plain_nll": float(m_plain["nll"]),
                "plain_gem4_bacc": float(m_plain["gem_within_bacc"]),
                "plain_37_38_acc": float(m_plain["sister_37_38_acc"]),
                "plain_zero_recall": list(m_plain["zero_recall_classes"]),
                "plain_sinkhorn_bacc": float(m_sk["bacc"]),
                "plain_sinkhorn_nll": float(m_sk["nll"]),
                "plain_sinkhorn_gem4_bacc": float(m_sk["gem_within_bacc"]),
                "plain_sinkhorn_37_38_acc": float(m_sk["sister_37_38_acc"]),
                "plain_sinkhorn_zero_recall": list(m_sk["zero_recall_classes"]),
                "per_class": pc_rows,
            })

        for comp in comparisons:
            md_lines.extend([
                "",
                f"## 2. Per-Class Recovery — `{comp['checkpoint_dir']}`",
                "",
                "| Class | True | Plain Pred | Plain Rec | Plain Prec | Plain Bias | Sink Pred | Sink Rec | Sink Prec | Sink Bias |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ])
            for r in comp["per_class"]:
                md_lines.append(
                    f"| `{r['model']}` | {r['true']} | {r['plain_preds']} | {r['plain_recall']*100:.1f}% | "
                    f"{r['plain_precision']*100:.1f}% | {r['plain_bias']:.2f}x | {r['sinkhorn_preds']} | "
                    f"{r['sinkhorn_recall']*100:.1f}% | {r['sinkhorn_precision']*100:.1f}% | {r['sinkhorn_bias']:.2f}x |"
                )

        out_rep_dir = Path(report_dir) if report_dir else (Path(checkpoint_dirs[0]).parent / "reports")
        out_rep_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "eval_path": eval_path,
            "n_samples": len(texts),
            "report_dir": str(out_rep_dir),
            "checkpoints": comparisons,
        }
        (out_rep_dir / "stage1_checkpoint_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        (out_rep_dir / "stage1_checkpoint_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        checkpoints_volume.commit()
        print(f"[Compare Checkpoints] Saved report to {out_rep_dir / 'stage1_checkpoint_comparison.md'}")
        return payload

    @app.function(
        gpu="A100-80GB:1",
        timeout=1800,  # 30 minutes max
        image=trainer_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def reexport_heads_worker(
        checkpoint_dir: str = "/checkpoints/export_champion_qwen3_14b",
        unseen_texts: list[str] | None = None,
        y_unseen: list[int] | None = None,
        groups_unseen: list[Any] | None = None,
    ) -> dict[str, Any]:
        """
        Re-exports classification heads using the patched _blend_head formula with centered & scaled bias:
        1. Loads the frozen 14B LoRA model from checkpoint_dir/adapter.
        2. Loads /datasets/train.csv (5,000 samples) and extracts features Z_train.
        3. Runs 5-fold GroupKFold OOF CV with trace-scaled Ridge heads to verify regularization.
        4. Fits exact closed-form trace-scaled Ridge heads: fit_ridge_heads(Z_train, y_train, prompts_train).
        5. Recovers pure neural weights (W_n, b_n) and blends with centered and scaled bias.
        6. Evaluates holdout accuracy with compute_grouped_inference_logits before vs after.
        7. Backs up legacy heads.safetensors and writes the new corrected heads.safetensors.
        8. Commits volume permanently.
        """
        import json
        import shutil
        import torch
        import numpy as np
        import pandas as pd
        from pathlib import Path
        from peft import PeftModel
        from transformers import AutoConfig, AutoTokenizer, AutoModel
        from safetensors import safe_open
        from safetensors.torch import save_file
        from torch.utils.data import DataLoader
        from sklearn.metrics import balanced_accuracy_score

        from namethatllm.config import LABELS, LAB2I
        from namethatllm.trainer import (
            MultiLayerLoRAClassifier,
            _disable_final_norm,
            collate_text_batch,
            TextSequenceDataset,
            fit_ridge_heads,
            _blend_head,
            evaluate_stage2_oof_cv,
            compute_grouped_inference_logits,
        )
        from namethatllm.ablation import build_unseen_holdout_dataset

        ckpt = Path(checkpoint_dir)
        meta_p = ckpt / "meta.json"
        if not meta_p.exists():
            raise FileNotFoundError(f"meta.json not found in {checkpoint_dir}")
        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)

        backbone_name = meta.get("backbone", "Qwen/Qwen3-14B-Base")
        keep_layers = int(meta.get("cfg", {}).get("keep", 27))
        layers = meta.get("cfg", {}).get("layers", [2, 4, 6, 9, 13, 17, 22, 27])
        max_len = int(meta.get("cfg", {}).get("max_len", 384))
        end_id = int(meta.get("cfg", {}).get("end_token_id", 151643))
        classes = meta.get("classes", LABELS)
        num_classes = len(classes)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"[Modal Re-Export] Initializing Qwen3-14B ({keep_layers} layers) on A100 GPU...")
        tok = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=True, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        base_cfg = AutoConfig.from_pretrained(backbone_name, trust_remote_code=True)
        base_cfg.num_hidden_layers = keep_layers
        base_cfg.use_cache = False
        if getattr(base_cfg, "layer_types", None) is not None:
            base_cfg.layer_types = base_cfg.layer_types[:keep_layers]

        base_model = AutoModel.from_pretrained(
            backbone_name,
            config=base_cfg,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        ).to(device)
        _disable_final_norm(base_model)

        adapter_dir = ckpt / "adapter"
        print(f"[Modal Re-Export] Loading LoRA adapter from {adapter_dir}...")
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))

        model = MultiLayerLoRAClassifier(
            peft_model,
            hidden_size=base_cfg.hidden_size,
            layers=layers,
            num_classes=num_classes,
        ).to(device)

        backup_p = ckpt / "heads_legacy_unscaled_bias.safetensors"
        heads_p = ckpt / "heads.safetensors"
        if backup_p.exists():
            print(f"[Modal Re-Export] Reading untouched legacy heads from backup: {backup_p}...")
            source_p = backup_p
        else:
            print(f"[Modal Re-Export] Backing up untouched heads.safetensors to {backup_p}...")
            shutil.copyfile(heads_p, backup_p)
            source_p = backup_p

        heads_sd_raw = {}
        with safe_open(str(source_p), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                heads_sd_raw[k] = sf.get_tensor(k)

        # Load norm layers
        for i in range(len(model.norms)):
            w_k = f"norms.{i}.weight"
            if w_k in heads_sd_raw:
                model.norms[i].weight.data.copy_(heads_sd_raw[w_k].to(device))
            b_k = f"norms.{i}.bias"
            if b_k in heads_sd_raw and hasattr(model.norms[i], "bias") and model.norms[i].bias is not None:
                model.norms[i].bias.data.copy_(heads_sd_raw[b_k].to(device))

        # Copy existing heads into model
        if "plain.weight" in heads_sd_raw:
            model.plain_head.weight.data.copy_(heads_sd_raw["plain.weight"].to(device))
        if "plain.bias" in heads_sd_raw:
            model.plain_head.bias.data.copy_(heads_sd_raw["plain.bias"].to(device))
        if "centered.weight" in heads_sd_raw:
            model.centered_head.weight.data.copy_(heads_sd_raw["centered.weight"].to(device))
        if "centered.bias" in heads_sd_raw:
            model.centered_head.bias.data.copy_(heads_sd_raw["centered.bias"].to(device))

        model.eval()

        # Step 1: Load train.csv dataset to extract Z_train
        ds_root = Path("/datasets")
        train_p = ds_root / "train.csv"
        if not train_p.exists():
            raise FileNotFoundError("train.csv not found in /datasets")

        df_train = pd.read_csv(train_p)
        print(f"[Modal Re-Export] Loaded train.csv with {len(df_train)} rows.")
        y_train = np.array([LAB2I[m] for m in df_train["model"]])
        prompts_train = df_train["prompt_id"].values
        texts_train = df_train["text"].tolist()

        # Step 2: Extract representations Z_train using model.forward_features
        print(f"[Modal Re-Export] Extracting Z_train representations on {len(texts_train)} samples...")
        ds_tr = TextSequenceDataset(texts_train, y_train.tolist(), None, tok, max_len=max_len, end_id=end_id)
        loader_tr = DataLoader(ds_tr, batch_size=16, shuffle=False, collate_fn=collate_text_batch)

        Z_list = []
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for batch in loader_tr:
                    mb_ids = batch["input_ids"].to(device)
                    mb_mask = batch["attention_mask"].to(device)
                    max_l = max(int(mb_mask.sum(dim=1).max().item()), 2)
                    z_b = model.forward_features(mb_ids[:, :max_l], mb_mask[:, :max_l], drop_first_token=True)
                    Z_list.append(z_b.cpu().float().numpy())

        Z_train = np.vstack(Z_list)
        print(f"[Modal Re-Export] Extracted Z_train: shape={Z_train.shape}, dtype={Z_train.dtype}")

        # Step 2b: Run 5-fold GroupKFold OOF CV with trace-scaled Ridge heads
        print("[Modal Re-Export] Running 5-fold GroupKFold OOF CV with trace-scaled Ridge heads...")
        oof_cv_res = evaluate_stage2_oof_cv(
            Z_train,
            y_train,
            prompts_train,
            alpha=10.0,
            label_smoothing=0.10,
            num_classes=num_classes,
        )

        # Step 3: Reconstruct exact legacy unscaled Ridge heads originally blended into backup_p
        print("[Modal Re-Export] Fitting exact legacy unscaled Ridge heads on Z_train (scale_by_trace=False)...")
        W_p_r_old, b_p_r_old, W_c_r_old, b_c_r_old = fit_ridge_heads(
            Z_train, y_train, prompts_train, alpha=10.0, label_smoothing=0.10, num_classes=num_classes, scale_by_trace=False
        )

        # Step 4: Extract unseen holdout texts if available to benchmark before vs after
        if unseen_texts is None:
            df_unseen, _ = build_unseen_holdout_dataset(ds_root)
            unseen_texts = df_unseen["text"].tolist() if len(df_unseen) > 0 else []
            y_unseen = [LAB2I[m] for m in df_unseen["model"]] if len(df_unseen) > 0 else []
            if groups_unseen is None and "prompt_id" in df_unseen.columns:
                groups_unseen = df_unseen["prompt_id"].tolist()
        y_u_arr = np.array(y_unseen) if y_unseen is not None and len(y_unseen) > 0 else np.array([])
        print(f"[Modal Re-Export] Extracting Z_unseen on {len(unseen_texts)} holdout samples...")

        Z_unseen = None
        if len(unseen_texts) > 0:
            ds_u = TextSequenceDataset(unseen_texts, y_u_arr.tolist(), None, tok, max_len=max_len, end_id=end_id)
            loader_u = DataLoader(ds_u, batch_size=16, shuffle=False, collate_fn=collate_text_batch)

            Z_u_list = []
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for batch in loader_u:
                        mb_ids = batch["input_ids"].to(device)
                        mb_mask = batch["attention_mask"].to(device)
                        max_l = max(int(mb_mask.sum(dim=1).max().item()), 2)
                        z_b = model.forward_features(mb_ids[:, :max_l], mb_mask[:, :max_l], drop_first_token=True)
                        Z_u_list.append(z_b.cpu().float().numpy())
            if Z_u_list:
                Z_unseen = np.vstack(Z_u_list)

        # Benchmark BEFORE: evaluation using backup_p weights
        bacc_old = 0.0
        if Z_unseen is not None and len(y_u_arr) > 0:
            W_p_old = heads_sd_raw["plain.weight"].float().numpy()
            b_p_old = heads_sd_raw["plain.bias"].float().numpy()
            logits_old = Z_unseen @ W_p_old.T + b_p_old
            bacc_old = float(balanced_accuracy_score(y_u_arr, logits_old.argmax(axis=1)))
            print(f"[Modal Re-Export] BEFORE (Legacy Plain Head) Unseen BAcc: {bacc_old:.4f} ({bacc_old*100:.2f}%)")

        # Step 5: Invert the legacy blend from heads_sd_raw to recover pure neural heads (W_n, b_n)
        W_p_saved = heads_sd_raw["plain.weight"].float().numpy()
        b_p_saved = heads_sd_raw["plain.bias"].float().numpy()
        W_c_saved = heads_sd_raw["centered.weight"].float().numpy()
        b_c_saved = heads_sd_raw["centered.bias"].float().numpy()

        norm_p_saved = float(np.linalg.norm(W_p_saved))
        norm_p_r_old = float(np.linalg.norm(W_p_r_old))
        scale_p_old = (norm_p_saved / norm_p_r_old) if (norm_p_r_old > 1e-6 and norm_p_saved > 1e-6) else 1.0
        W_p_r_scaled = W_p_r_old * scale_p_old
        W_p_n = (W_p_saved - 0.25 * W_p_r_scaled) / 0.75
        b_p_n = (b_p_saved - 0.25 * b_p_r_old) / 0.75

        norm_c_saved = float(np.linalg.norm(W_c_saved))
        norm_c_r_old = float(np.linalg.norm(W_c_r_old))
        scale_c_old = (norm_c_saved / norm_c_r_old) if (norm_c_r_old > 1e-6 and norm_c_saved > 1e-6) else 1.0
        W_c_r_scaled = W_c_r_old * scale_c_old
        W_c_n = (W_c_saved - 0.25 * W_c_r_scaled) / 0.75
        b_c_n = (b_c_saved - 0.25 * b_c_r_old) / 0.75

        # Check pure neural BAcc
        bacc_pure_n = 0.0
        if Z_unseen is not None and len(y_u_arr) > 0:
            logits_pure_n = Z_unseen @ W_p_n.T + b_p_n
            bacc_pure_n = float(balanced_accuracy_score(y_u_arr, logits_pure_n.argmax(axis=1)))
            print(f"[Modal Re-Export] PURE NEURAL (No Ridge) Unseen Plain Head BAcc: {bacc_pure_n:.4f} ({bacc_pure_n*100:.2f}%)")

        # Step 6: Fit new trace-scaled Ridge heads (scale_by_trace=True) and blend
        print("[Modal Re-Export] Fitting new trace-scaled Ridge heads on Z_train (scale_by_trace=True)...")
        W_p_r_new, b_p_r_new, W_c_r_new, b_c_r_new = fit_ridge_heads(
            Z_train, y_train, prompts_train, alpha=10.0, label_smoothing=0.10, num_classes=num_classes, scale_by_trace=True
        )

        plain_linear = torch.nn.Linear(W_p_n.shape[1], W_p_n.shape[0])
        plain_linear.weight.data.copy_(torch.from_numpy(W_p_n))
        plain_linear.bias.data.copy_(torch.from_numpy(b_p_n))
        _blend_head(plain_linear, W_p_r_new, b_p_r_new, w_neural=0.75, w_ridge=0.25)

        centered_linear = torch.nn.Linear(W_c_n.shape[1], W_c_n.shape[0])
        centered_linear.weight.data.copy_(torch.from_numpy(W_c_n))
        centered_linear.bias.data.copy_(torch.from_numpy(b_c_n))
        _blend_head(centered_linear, W_c_r_new, b_c_r_new, w_neural=0.75, w_ridge=0.25)

        # Benchmark AFTER: evaluation with corrected centered & scaled bias
        bacc_new = 0.0
        acc_cent_new = 0.0
        acc_blend_new = 0.0
        acc_p_sink_new = 0.0
        acc_sink_new = 0.0
        if Z_unseen is not None and len(y_u_arr) > 0:
            W_p_new = plain_linear.weight.detach().cpu().float().numpy()
            b_p_new = plain_linear.bias.detach().cpu().float().numpy()
            W_c_new = centered_linear.weight.detach().cpu().float().numpy()
            b_c_new = centered_linear.bias.detach().cpu().float().numpy()

            eval_res = compute_grouped_inference_logits(
                Z_unseen,
                plain_weight=W_p_new,
                plain_bias=b_p_new,
                centered_weight=W_c_new,
                centered_bias=b_c_new,
                groups=groups_unseen,
                blend_centered=0.20,
            )
            bacc_new = float(balanced_accuracy_score(y_u_arr, eval_res["logits_plain"].argmax(axis=1)))
            acc_cent_new = float(balanced_accuracy_score(y_u_arr, eval_res["logits_centered"].argmax(axis=1)))
            acc_blend_new = float(balanced_accuracy_score(y_u_arr, eval_res["logits_blend"].argmax(axis=1)))
            acc_p_sink_new = float(balanced_accuracy_score(y_u_arr, eval_res["probs_plain_sinkhorn"].argmax(axis=1)))
            acc_sink_new = float(balanced_accuracy_score(y_u_arr, eval_res["probs_sinkhorn"].argmax(axis=1)))
            print("[Modal Re-Export] AFTER (Trace-Scaled Ridge & Centered Bias):")
            print(f"  Plain Head BAcc          : {bacc_new:.4f} ({bacc_new*100:.2f}%)")
            print(f"  Centered Head BAcc       : {acc_cent_new:.4f} ({acc_cent_new*100:.2f}%)")
            print(f"  Blended Head BAcc (80/20): {acc_blend_new:.4f} ({acc_blend_new*100:.2f}%)")
            print(f"  Plain + Sinkhorn BAcc    : {acc_p_sink_new:.4f} ({acc_p_sink_new*100:.2f}%)")
            print(f"  Blended + Sinkhorn BAcc  : {acc_sink_new:.4f} ({acc_sink_new*100:.2f}%)")
            print(f"  NET LIFT (Plain)         : {bacc_new - bacc_old:+.4f} ({(bacc_new - bacc_old)*100:+.2f}%)")

        # Step 7: Save new heads.safetensors
        new_heads_dict = {}
        for k, v in heads_sd_raw.items():
            if k == "plain.weight":
                new_heads_dict[k] = plain_linear.weight.detach().cpu().contiguous()
            elif k == "plain.bias":
                new_heads_dict[k] = plain_linear.bias.detach().cpu().contiguous()
            elif k == "centered.weight":
                new_heads_dict[k] = centered_linear.weight.detach().cpu().contiguous()
            elif k == "centered.bias":
                new_heads_dict[k] = centered_linear.bias.detach().cpu().contiguous()
            else:
                new_heads_dict[k] = v.contiguous()

        save_file(new_heads_dict, str(heads_p))
        print(f"[Modal Re-Export] Saved new blended heads to {heads_p}")

        checkpoints_volume.commit()
        print("[Modal Re-Export] checkpoints_volume committed successfully!")

        return {
            "bacc_old": bacc_old,
            "bacc_pure_n": bacc_pure_n,
            "bacc_new": bacc_new,
            "acc_centered": acc_cent_new,
            "acc_blended": acc_blend_new,
            "acc_sinkhorn": acc_sink_new,
            "lift": bacc_new - bacc_old,
            "oof_cv": oof_cv_res,
        }

    @app.function(
        gpu="A100-80GB:1",
        timeout=1800,  # 30 minutes max
        image=trainer_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def train_family_gate_worker(
        target_family: str = "glm",
        checkpoint_dir: str = "/checkpoints/export_champion_qwen3_14b",
        samples_per_class: int = 0,
        negative_ratio: float = 0.10,
        eval_texts: list[str] | None = None,
        eval_labels: list[int] | None = None,
        eval_groups: list[Any] | None = None,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """
        Trains an L2-regularized Plain Head for any target model family (HB-WRH):
        1. Loads frozen Qwen3-14B trunk from checkpoint_dir.
        2. Quarantines eval_texts to ensure 0% benchmark leakage.
        3. Samples balanced target family passages + 10% negative distractors from other families.
        4. Extracts Z_train and Z_eval representations through the frozen trunk on A100.
        5. Fits (K_fam + 1)-class Ridge Head on Z_train using optimal primal/dual formulation.
        6. Evaluates within-family balanced accuracy on benchmark passages.
        7. Evaluates full 1,800-sample pipeline balanced accuracy with logit blending.
        8. Exports export_{target_family}_gate_clean/heads.safetensors and commits volume.
        """
        import json
        import torch
        import pandas as pd
        from pathlib import Path
        from peft import PeftModel
        from transformers import AutoConfig, AutoTokenizer, AutoModel
        from safetensors import safe_open
        from namethatllm.config import FAMILIES, LABELS
        from namethatllm.trainer import MultiLayerLoRAClassifier, _disable_final_norm

        target_family = target_family.lower()
        assert target_family in FAMILIES, f"Unknown family {target_family}. Must be one of {list(FAMILIES.keys())}"
        family_cols = FAMILIES[target_family]
        family_classes = [LABELS[i] for i in family_cols]
        num_family_classes = len(family_classes)
        num_gate_classes = num_family_classes + 1  # Last class is __OTHER__ distractors

        if samples_per_class <= 0:
            default_samples = {
                "glm": 4000,
                "gemini": 3800,
                "gpt": 3000,
                "claude": 3000,
            }
            samples_per_class = default_samples.get(target_family, 3000)

        ckpt = Path(checkpoint_dir)
        meta_p = ckpt / "meta.json"
        if not meta_p.exists():
            raise FileNotFoundError(f"meta.json not found in {checkpoint_dir}")
        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)

        backbone_name = meta.get("backbone", "Qwen/Qwen3-14B-Base")
        keep_layers = int(meta.get("cfg", {}).get("keep", 27))
        layers = meta.get("cfg", {}).get("layers", [2, 4, 6, 9, 13, 17, 22, 27])
        max_len = int(meta.get("cfg", {}).get("max_len", 384))
        end_id = int(meta.get("cfg", {}).get("end_token_id", 151643))
        classes = meta.get("classes", LABELS)
        num_classes = len(classes)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"[{target_family.upper()} Gate Worker] Initializing Qwen3-14B ({keep_layers} layers) on A100 GPU...")
        tok = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=True, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        base_cfg = AutoConfig.from_pretrained(backbone_name, trust_remote_code=True)
        base_cfg.num_hidden_layers = keep_layers
        base_cfg.use_cache = False
        if getattr(base_cfg, "layer_types", None) is not None:
            base_cfg.layer_types = base_cfg.layer_types[:keep_layers]

        base_model = AutoModel.from_pretrained(
            backbone_name,
            config=base_cfg,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        ).to(device)
        _disable_final_norm(base_model)

        adapter_dir = ckpt / "adapter"
        if adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
            print(f"[{target_family.upper()} Gate Worker] Loading LoRA adapter from {adapter_dir}...")
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        else:
            peft_model = base_model

        model = MultiLayerLoRAClassifier(
            peft_model,
            hidden_size=base_cfg.hidden_size,
            layers=layers,
            num_classes=num_classes,
        ).to(device)

        heads_p = ckpt / "heads.safetensors"
        with safe_open(str(heads_p), framework="pt", device="cpu") as sf:
            for i in range(len(model.norms)):
                w_k = f"norms.{i}.weight"
                if w_k in sf.keys():
                    model.norms[i].weight.data.copy_(sf.get_tensor(w_k).to(device))
                b_k = f"norms.{i}.bias"
                if b_k in sf.keys() and hasattr(model.norms[i], "bias") and model.norms[i].bias is not None:
                    model.norms[i].bias.data.copy_(sf.get_tensor(b_k).to(device))
            if "plain.weight" in sf.keys():
                model.plain_head.weight.data.copy_(sf.get_tensor("plain.weight").to(device))
            if "plain.bias" in sf.keys():
                model.plain_head.bias.data.copy_(sf.get_tensor("plain.bias").to(device))

        model.eval()

        # Step 1: Load pool and train datasets from /datasets (prefer v3 > v2 > pool_120k > nlm_pool_v5)
        ds_root = Path("/datasets")
        pool_candidates = (
            "clean_master_pool_v3.parquet",
            "clean_master_pool_v2.parquet",
            "pool_120k.parquet",
            "nlm_pool_v5.parquet",
        )
        pool_p = next((ds_root / fn for fn in pool_candidates if (ds_root / fn).exists()), ds_root / "nlm_pool_v5.parquet")
        df_pool = pd.read_parquet(pool_p)
        train_p = ds_root / "train.csv"
        df_train = pd.read_csv(train_p) if train_p.exists() else None

        from namethatllm.trainer import train_family_gate

        export_dir = Path(f"/checkpoints/export_{target_family}_gate_clean")
        return train_family_gate(
            model=model,
            tok=tok,
            df_pool=df_pool,
            df_train=df_train,
            target_family=target_family,
            samples_per_class=samples_per_class,
            negative_ratio=negative_ratio,
            eval_texts=eval_texts,
            eval_labels=eval_labels,
            batch_size=batch_size,
            max_len=max_len,
            end_id=end_id,
            device=device,
            output_dir=export_dir,
            checkpoints_volume=checkpoints_volume,
        )

    @app.function(
        gpu="A100-80GB:1",
        timeout=1800,
        image=trainer_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def train_gemini_gate_worker(
        checkpoint_dir: str = "/checkpoints/export_champion_qwen3_14b",
        samples_per_class: int = 3800,
        negative_ratio: float = 0.10,
        eval_texts: list[str] | None = None,
        eval_labels: list[int] | None = None,
        eval_groups: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Backward-compatible wrapper for train_family_gate_worker."""
        res = train_family_gate_worker.local(
            target_family="gemini",
            checkpoint_dir=checkpoint_dir,
            samples_per_class=samples_per_class,
            negative_ratio=negative_ratio,
            eval_texts=eval_texts,
            eval_labels=eval_labels,
            eval_groups=eval_groups,
        )
        res["gemini_balanced_acc"] = res.get("within_family_balanced_acc", 0.0)
        res["spec_logits_gemini"] = res.get("spec_logits", [])
        res["gemini_classes"] = res.get("spec_classes", [])
        return res

    @app.function(
        gpu="A10G",
        timeout=14400,
        image=bge_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def train_bge_cloud_worker(
        config_path: str = "configs/train_bge.json",
        max_samples: int | None = None,
        profile: str | None = None,
        overrides: list[str] | None = None,
    ) -> dict[str, Any]:
        """Thin Modal cloud wrapper executing unified encoder Stage-1 LoRA training in trainer.py."""
        import os

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        from namethatllm.trainer import run_encoder_stage1

        cfg = load_training_config(config_path, profile=profile, overrides=overrides)
        if max_samples is not None:
            cfg.setdefault("stage1", {})["max_samples"] = max_samples

        res = run_encoder_stage1(
            config=cfg,
            datasets_dir=Path("/datasets"),
            on_checkpoint_saved=checkpoints_volume.commit,
        )
        checkpoints_volume.commit()
        return res

    @app.function(
        gpu="A10G",
        timeout=1200,
        image=bge_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def package_bge_cloud_worker(
        config_path: str = "configs/train_bge.json",
        profile: str | None = None,
        overrides: list[str] | None = None,
    ) -> dict[str, Any]:
        """Thin Modal cloud wrapper packaging merged FP16 encoder + Ridge heads in trainer.py."""
        from namethatllm.trainer import package_encoder_ridge_checkpoint

        cfg = load_training_config(config_path, profile=profile, overrides=overrides)
        res = package_encoder_ridge_checkpoint(
            cfg=cfg,
            datasets_dir=Path("/datasets"),
            on_checkpoint_saved=checkpoints_volume.commit,
        )
        checkpoints_volume.commit()
        return res

    @app.function(
        gpu="A10G",
        timeout=1200,
        image=bge_image,
        volumes={
            "/checkpoints": checkpoints_volume,
            "/datasets": datasets_volume,
        },
    )
    def eval_bge_cloud_worker(
        checkpoint_dir: str = "/checkpoints/export_bge_m3_v2/final",
        eval_path: str = "/datasets/clean_benchmark_1800_rows.parquet",
    ) -> dict[str, Any]:
        """Thin Modal cloud wrapper evaluating multi-layer encoder checkpoints via trainer.py."""
        import numpy as np
        import pandas as pd
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer
        from namethatllm.config import K, LAB2I, LABELS, FAMILIES
        from namethatllm.postprocess import damped_sinkhorn
        from namethatllm.trainer import MultiLayerLoRAClassifier, compute_detailed_metrics, extract_features_and_logits

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ckpt = Path(checkpoint_dir)
        meta = json.loads((ckpt / "meta.json").read_text(encoding="utf-8")) if (ckpt / "meta.json").exists() else {}
        cfg_m = meta.get("cfg", {})
        tap_layers = [int(x) for x in cfg_m.get("layers", [5, 6, 8, 10, 11, 15, 17, 20])]
        max_len = int(cfg_m.get("max_len", 512))
        backbone_src = str(ckpt) if (ckpt / "config.json").exists() else str(meta.get("backbone", "BAAI/bge-m3"))

        tok = AutoTokenizer.from_pretrained(backbone_src)
        base = AutoModel.from_pretrained(backbone_src, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32).to(device).eval()
        hidden_size = int(getattr(base.config, "hidden_size", 1024))
        model = MultiLayerLoRAClassifier(backbone=base, hidden_size=hidden_size, layers=tap_layers, num_classes=K).to(device).eval()
        model.norms.float()
        model.plain_head.float()

        hd = load_file(str(ckpt / "heads.safetensors"), device=str(device))
        with torch.no_grad():
            for i in range(len(tap_layers)):
                model.norms[i].weight.copy_(hd[f"norms.{i}.weight"].float())
                model.norms[i].bias.copy_(hd[f"norms.{i}.bias"].float())
            model.plain_head.weight.copy_(hd["plain.weight"].float())
            model.plain_head.bias.copy_(hd["plain.bias"].float())

        p_eval = Path(eval_path) if Path(eval_path).exists() else Path("/root") / eval_path
        df_eval = pd.read_parquet(p_eval) if str(p_eval).endswith(".parquet") else pd.read_csv(p_eval)
        y_true = np.array([LAB2I[m] for m in df_eval["model"].tolist()], dtype=np.int64)
        _, logits_p = extract_features_and_logits(model, df_eval["text"].astype(str).tolist(), tok, max_len=max_len, device=device)

        metrics = compute_detailed_metrics(logits_p, y_true)
        shifted = logits_p - logits_p.max(axis=1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
        probs_sinkhorn = damped_sinkhorn(probs, alpha=0.50, iters=100)
        return {
            "bacc_plain": metrics["bacc"],
            "nll_plain": metrics["nll"],
            "gemini_within_bacc": metrics["gem_within_bacc"],
            "gemini_confusion_matrix": metrics["gemini_4x4"],
            "gemini_classes": [LABELS[i] for i in FAMILIES["gemini"]],
            "probs_sinkhorn_shape": list(probs_sinkhorn.shape),
        }

    def _dispatch_modal_command(
        cmd: str,
        config: str,
        backbone: str,
        eval_data: str,
        save_preds: str,
        family: str,
        samples_per_class: int,
        gpu: str | None = None,
        profile: str | None = None,
        override: str | list[str] | None = None,
        checkpoint_dirs: list[str] | None = None,
        checkpoint_dir: str = "/checkpoints/export_champion_qwen3_14b",
        no_specialists: bool = False,
        groups_cache: str | None = None,
        dataset_id: str | None = None,
        dataset_title: str | None = None,
        dataset_notes: str | None = None,
    ) -> None:
        import numpy as np
        import pandas as pd
        from namethatllm.config import LAB2I

        ovr_list = _parse_modal_override_arg(override)

        if cmd == "test":
            print(f"[Modal Launcher] Test result: {test_cloud_worker.remote()}")
        elif cmd == "smoke":
            print(f"[Modal Launcher] Smoke test succeeded! Checkpoint: {smoke_cloud_worker.remote(backbone=backbone)}")
        elif cmd == "sync":
            print(f"[Modal Launcher] Deduplicated pool rows: {sync_cloud_datasets.remote():,}")
        elif cmd == "push-dataset":
            if dataset_id and dataset_id != "anilmittal/ntl-inhouse-two-stage-lora24":
                res = push_kaggle_dataset_worker.remote(
                    checkpoint_dir=checkpoint_dir,
                    dataset_id=dataset_id,
                    dataset_title=dataset_title,
                    version_notes=dataset_notes,
                )
            else:
                heads_p = Path("checkpoints/export_champion_qwen3_14b/heads.safetensors")
                res = push_kaggle_dataset_worker.remote(heads_bytes=heads_p.read_bytes() if heads_p.exists() else None)
            print(f"[Modal Launcher] Dataset push result:\n{res}")
        elif cmd == "compare-checkpoints":
            target_dirs = checkpoint_dirs or [
                "/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_best",
                "/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_end",
            ]
            payload = compare_checkpoints_worker.remote(checkpoint_dirs=target_dirs)
            for item in payload.get("checkpoints", []):
                print(
                    f"[Compare Checkpoints] {item['checkpoint_dir']}: Plain={item['plain_bacc']*100:.2f}% | "
                    f"Plain+Sink={item['plain_sinkhorn_bacc']*100:.2f}% | "
                    f"Gem4={item['plain_gem4_bacc']*100:.2f}%->{item['plain_sinkhorn_gem4_bacc']*100:.2f}% | "
                    f"3.7v3.8={item['plain_37_38_acc']*100:.2f}%->{item['plain_sinkhorn_37_38_acc']*100:.2f}%"
                )
            try:
                ts = time.strftime("%Y%m%d_%H%M%S")
                local_cmp_dir = repo_root / "local_reports" / f"compare_checkpoints_{ts}"
                local_cmp_dir.mkdir(parents=True, exist_ok=True)
                remote_rep = str(payload.get("report_dir") or str(Path(target_dirs[0]).parent / "reports"))
                remote_rel = remote_rep.replace("\\", "/").removeprefix("/checkpoints").strip("/")
                for fname in ("stage1_checkpoint_comparison.md", "stage1_checkpoint_comparison.json"):
                    rpath = f"{remote_rel}/{fname}" if remote_rel else fname
                    (local_cmp_dir / fname).write_bytes(b"".join(checkpoints_volume.read_file(rpath)))
                print(f"[Modal Launcher] Open comparison report at: {local_cmp_dir / 'stage1_checkpoint_comparison.md'}")
            except Exception as e:
                print(f"[Modal Sync Warning] Could not auto-download comparison report ({e}).")
        elif cmd == "eval":
            texts, labels, groups = None, None, None
            extra_groups: dict[str, list[Any]] = {}
            if eval_data and Path(eval_data).exists():
                df_eval = pd.read_parquet(eval_data) if str(eval_data).endswith(".parquet") else pd.read_csv(eval_data)
                texts = df_eval["text"].tolist()
                labels = [LAB2I[m] for m in df_eval["model"].tolist()]
                groups = df_eval["prompt_canon"].tolist() if "prompt_canon" in df_eval.columns else (df_eval["prompt_id"].tolist() if "prompt_id" in df_eval.columns else None)
                if "prompt_id" in df_eval.columns:
                    extra_groups["prompt_id"] = df_eval["prompt_id"].tolist()
                if groups_cache and Path(groups_cache).exists():
                    with np.load(groups_cache, allow_pickle=True) as gz:
                        for g_key, alias in (("groups_085_u", "groups_085"), ("groups_072_u", "groups_072"), ("groups_060_u", "groups_060")):
                            if g_key in gz and len(gz[g_key]) == len(texts):
                                extra_groups[alias] = gz[g_key].tolist()
            if not no_specialists:
                sync_specialists_worker.remote()
            eval_kwargs: dict[str, Any] = {
                "checkpoint_dir": checkpoint_dir,
                "texts": texts,
                "labels": labels,
                "groups": groups,
                "eval_specialists": not no_specialists,
            }
            if extra_groups:
                eval_kwargs["extra_groups"] = extra_groups
            res = eval_cloud_worker.remote(**eval_kwargs)
            print(
                f"[Modal Launcher] Plain={res.get('acc_plain', 0.0)*100:.2f}% | "
                f"Plain+Sink={res.get('acc_plain_sinkhorn', 0.0)*100:.2f}% | "
                f"Centered={res.get('acc_centered', 0.0)*100:.2f}% | "
                f"Sinkhorn={res.get('acc_sinkhorn', 0.0)*100:.2f}%"
            )
            if save_preds:
                out_p = Path(save_preds)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                extra_save = {k: np.array(v) for k, v in (res.get("extra_centered") or {}).items()}
                np.savez_compressed(
                    out_p,
                    labels=np.array(labels) if labels is not None else np.array([]),
                    groups=np.array(groups) if groups is not None else np.array([]),
                    logits_plain=np.array(res.get("logits_plain", [])),
                    logits_centered=np.array(res.get("logits_centered", [])),
                    logits_blend=np.array(res.get("logits_blend", [])),
                    probs_plain_sinkhorn=np.array(res.get("probs_plain_sinkhorn", [])),
                    probs_sinkhorn=np.array(res.get("probs_sinkhorn", [])),
                    **extra_save,
                )
        elif cmd == "reexport":
            res = reexport_heads_worker.remote(checkpoint_dir="/checkpoints/export_champion_qwen3_14b")
            print(f"[Modal Launcher] Re-export complete! Centered={res.get('acc_centered', 0.0)*100:.2f}% | Sinkhorn={res.get('acc_sinkhorn', 0.0)*100:.2f}%")
        elif cmd in ("train-family-gate", "train-gemini-gate"):
            target_fam = "gemini" if cmd == "train-gemini-gate" else family
            fams_to_train = ["glm", "gpt", "claude"] if target_fam == "all" else [target_fam]
            eval_p = Path(eval_data)
            df_eval = pd.read_parquet(eval_p) if str(eval_p).endswith(".parquet") else pd.read_csv(eval_p)
            texts = df_eval["text"].tolist()
            labels = [LAB2I[m] for m in df_eval["model"].tolist()]
            groups = df_eval["prompt_canon"].tolist() if "prompt_canon" in df_eval.columns else None
            for fam_name in fams_to_train:
                res = train_family_gate_worker.remote(
                    target_family=fam_name,
                    checkpoint_dir="/checkpoints/export_champion_qwen3_14b",
                    samples_per_class=samples_per_class,
                    negative_ratio=0.10,
                    eval_texts=texts,
                    eval_labels=labels,
                    eval_groups=groups,
                )
                pipe = res.get("pipe_results", {})
                print(f"[Modal Launcher] {fam_name.upper()} Gate BAcc={pipe.get('best_pipe_bacc', 0.0)*100:.2f}% (gw={pipe.get('best_gate_weight', 0.0)})")
        elif cmd == "train-bge":
            cfg_p = "configs/train_bge.json" if config == "configs/train_qwen.json" else config
            local_cfg = load_training_config(cfg_p, profile=profile, overrides=ovr_list)
            hw_opts = extract_modal_hardware_options(local_cfg, cli_gpu=gpu)
            print(f"[Modal Launcher] Dispatching with hardware options: {hw_opts}")
            bound_bge = train_bge_cloud_worker.with_options(**hw_opts) if hw_opts else train_bge_cloud_worker
            res = bound_bge.remote(
                config_path=cfg_p,
                profile=profile,
                overrides=ovr_list,
            )
            arrays = res.pop("arrays", {})
            out_json = repo_root / "reports" / "bge_v2_stage1_report.json"
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
            if arrays:
                np.savez_compressed(
                    repo_root / "reports" / "bge_v2_stage1_preds.npz",
                    y_bench=np.array(arrays["y_bench"], dtype=np.int64),
                    bench_neural_logits=np.array(arrays["bench_neural_logits"], dtype=np.float32),
                    bench_ridge_logits=np.array(arrays["bench_ridge_logits"], dtype=np.float32),
                    y_gold=np.array(arrays["y_gold"], dtype=np.int64),
                    gold_oof_centered_logits=np.array(arrays["gold_oof_centered_logits"], dtype=np.float32),
                )
            print(f"[Modal Launcher] Encoder Stage-1 Complete! Best Neural BAcc={res.get('best_neural_bench_bacc', 0.0)*100:.2f}%")
        elif cmd == "package-bge":
            cfg_p = "configs/train_bge.json" if config == "configs/train_qwen.json" else config
            local_cfg = load_training_config(cfg_p, profile=profile, overrides=ovr_list)
            hw_opts = extract_modal_hardware_options(local_cfg, cli_gpu=gpu)
            print(f"[Modal Launcher] Dispatching with hardware options: {hw_opts}")
            bound_pkg = package_bge_cloud_worker.with_options(**hw_opts) if hw_opts else package_bge_cloud_worker
            res = bound_pkg.remote(
                config_path=cfg_p,
                profile=profile,
                overrides=ovr_list,
            )
            print(f"[Modal Launcher] Packaged checkpoint metrics: {res.get('metrics', {})}")
        elif cmd == "eval-bge":
            res = eval_bge_cloud_worker.remote(eval_path="/datasets/clean_benchmark_1800_rows.parquet")
            print(f"[Modal Launcher] BGE Eval Plain BAcc={res.get('bacc_plain', 0.0)*100:.2f}% | NLL={res.get('nll_plain', 0.0):.4f}")
        elif cmd == "lr-sweep":
            local_cfg = load_training_config(config, profile=profile, overrides=ovr_list)
            hw_opts = extract_modal_hardware_options(local_cfg, cli_gpu=gpu)
            print(f"[Modal Launcher] Dispatching with hardware options: {hw_opts}")
            bound_sweep = lr_sweep_worker.with_options(**hw_opts) if hw_opts else lr_sweep_worker
            sweep_kwargs: dict[str, Any] = {
                "config_path": config,
                "profile": profile,
                "overrides": ovr_list,
                "resolved_cfg": serialize_resolved_config(local_cfg),
            }
            if hw_opts.get("gpu"):
                sweep_kwargs["requested_gpu"] = hw_opts["gpu"]
            payload = bound_sweep.remote(**sweep_kwargs)
            print(f"[Modal Launcher] LR Sweep finished ({len(payload.get('trials', []))} trials).")
            try:
                ts = time.strftime("%Y%m%d_%H%M%S")
                local_sweep_dir = repo_root / "local_reports" / f"lr_sweep_{ts}"
                local_sweep_dir.mkdir(parents=True, exist_ok=True)
                for fname in ("lr_sweep_summary.md", "lr_sweep_summary.json"):
                    rpath = f"lr_sweep_runs/{fname}"
                    (local_sweep_dir / fname).write_bytes(b"".join(checkpoints_volume.read_file(rpath)))
                print(f"[Modal Launcher] Open LR sweep summary at: {local_sweep_dir / 'lr_sweep_summary.md'}")
            except Exception as e:
                print(
                    f"[Modal Sync Warning] Could not auto-download LR sweep summary ({e}). "
                    "Re-run with: python scripts/modal_trainer.py --sync-reports-only /checkpoints/lr_sweep_runs"
                )
        else:
            local_cfg = load_training_config(config, profile=profile, overrides=ovr_list)
            hw_opts = extract_modal_hardware_options(local_cfg, cli_gpu=gpu)
            print(f"[Modal Launcher] Dispatching with hardware options: {hw_opts}")
            bound_worker = train_cloud_worker.with_options(**hw_opts) if hw_opts else train_cloud_worker
            call_kwargs: dict[str, Any] = {
                "config_path": config,
                "profile": profile,
                "overrides": ovr_list,
                "resolved_cfg": serialize_resolved_config(local_cfg),
            }
            if hw_opts.get("gpu"):
                call_kwargs["requested_gpu"] = hw_opts["gpu"]
            remote_out = str(bound_worker.remote(**call_kwargs))
            print(f"[Modal Launcher] Cloud training finished: {remote_out}")
            try:
                local_rep_dir = download_run_reports(remote_out, volume=checkpoints_volume)
                print(f"[Modal Launcher] Open reports at: {local_rep_dir}")
            except Exception as e:
                print(
                    f"[Modal Sync Warning] Could not auto-download reports ({e}). "
                    f"Re-run anytime with: python scripts/modal_trainer.py --sync-reports-only {remote_out}"
                )

    @app.local_entrypoint()
    def main(
        mode: str = "run",
        config: str = "configs/train_qwen.json",
        backbone: str = "Qwen/Qwen2.5-0.5B",
        eval_data: str = "local_data/clean_benchmark_1800_rows.parquet",
        save_preds: str = "local_data/clean_benchmark_1800_predictions.npz",
        family: str = "glm",
        samples_per_class: int = 0,
        gpu: str | None = None,
        profile: str | None = None,
        override: str | None = None,
    ):
        """Entrypoint for Modal CLI dispatch."""
        _dispatch_modal_command(
            mode, config, backbone, eval_data, save_preds, family, samples_per_class,
            gpu=gpu, profile=profile, override=override,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Modal Cloud Launcher for NameThatLLM Training")
    parser.add_argument(
        "cmd",
        nargs="?",
        default="run",
        choices=["run", "lr-sweep", "smoke", "test", "sync", "eval", "compare-checkpoints", "reexport", "push-dataset", "train-gemini-gate", "train-family-gate", "train-bge", "package-bge", "eval-bge"],
    )
    parser.add_argument("--family", default="all", choices=["all", "glm", "gpt", "claude", "gemini"])
    parser.add_argument("--samples-per-class", type=int, default=0)
    parser.add_argument("--config", default="configs/train_qwen.json")
    parser.add_argument("--profile", default=None, help="Named profile inside profiled config JSON")
    parser.add_argument("--override", nargs="*", default=None, help="Dot-path key=value config overrides")
    parser.add_argument("--gpu", default=None, help="Optional Modal GPU override (e.g. H100, A100-80GB, L40S)")
    parser.add_argument("--backbone", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--eval-data", default="local_data/clean_benchmark_1800_rows.parquet")
    parser.add_argument("--save-preds", default="local_data/clean_benchmark_1800_predictions.npz")
    parser.add_argument("--checkpoint-dir", default="/checkpoints/export_champion_qwen3_14b", help="Checkpoint path for eval")
    parser.add_argument(
        "--checkpoint-dirs",
        nargs="+",
        default=[
            "/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_best",
            "/checkpoints/export_inhouse_qwen3_14b_v2_160k/stage1_end",
        ],
        help="Checkpoint paths for compare-checkpoints",
    )
    parser.add_argument("--no-specialists", action="store_true", help="Skip loading specialist gates during eval")
    parser.add_argument("--groups-cache", default=None, help="Optional local_eval_cache.npz supplying multi-res clusters during eval")
    parser.add_argument("--dataset-id", default=None, help="Target Kaggle dataset slug for push-dataset")
    parser.add_argument("--dataset-title", default=None, help="Target Kaggle dataset title for push-dataset")
    parser.add_argument("--dataset-notes", default=None, help="Version notes for push-dataset")
    parser.add_argument("--spawn", action="store_true")
    parser.add_argument(
        "--sync-reports-only",
        type=str,
        default=None,
        help="Download <remote_run_dir>/reports/ from Modal ntl-checkpoints Volume without starting a GPU",
    )
    args = parser.parse_args()

    if modal is None:
        print("Error: modal package not installed. Run 'pip install modal' and 'modal setup'.")
        sys.exit(1)

    if args.sync_reports_only:
        local_dir = download_run_reports(args.sync_reports_only)
        print(f"[Modal Launcher] Reports synced locally to: {local_dir}")
        sys.exit(0)

    if args.spawn:
        local_cfg = load_training_config(args.config, profile=args.profile, overrides=args.override)
        hw_opts = extract_modal_hardware_options(local_cfg, cli_gpu=args.gpu)
        print(f"[Modal Launcher] Dispatching with hardware options: {hw_opts}")
        base_worker = modal.Function.from_name("ntl-inhouse-trainer", "train_cloud_worker")
        bound_worker = base_worker.with_options(**hw_opts) if hw_opts else base_worker
        spawn_kwargs: dict[str, Any] = {
            "config_path": args.config,
            "profile": args.profile,
            "overrides": args.override,
            "resolved_cfg": serialize_resolved_config(local_cfg),
        }
        if hw_opts.get("gpu"):
            spawn_kwargs["requested_gpu"] = hw_opts["gpu"]
        call = bound_worker.spawn(**spawn_kwargs)
        print(f"[Modal] Spawned detached training task on {hw_opts.get('gpu', 'default')} GPU! Call ID: {call.object_id}")
        sys.exit(0)

    with modal.enable_output(), app.run():
        _dispatch_modal_command(
            args.cmd,
            args.config,
            args.backbone,
            args.eval_data,
            args.save_preds,
            args.family,
            args.samples_per_class,
            gpu=args.gpu,
            profile=args.profile,
            override=args.override,
            checkpoint_dirs=args.checkpoint_dirs,
            checkpoint_dir=args.checkpoint_dir,
            no_specialists=args.no_specialists,
            groups_cache=args.groups_cache,
            dataset_id=args.dataset_id,
            dataset_title=args.dataset_title,
            dataset_notes=args.dataset_notes,
        )
