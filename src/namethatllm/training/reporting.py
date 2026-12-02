"""
Automated Training Telemetry, Feature Geometry, Calibration Diagnostics,
Institutional Light-Theme Charting, and Markdown Reporting Suite.
"""

from __future__ import annotations

import functools
import json
import math
import re
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from scipy.optimize import minimize_scalar
from sklearn.feature_selection import f_classif
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from ..config import FAMILIES, LAB2I, LABELS, K
from .data import TextSequenceDataset, collate_text_batch
from .modeling import load_and_slice_champion_heads

try:
    from peft import set_peft_model_state_dict
except ImportError:
    set_peft_model_state_dict = None

# Institutional minimalist light palette
BG_COLOR = "#FFFFFF"
TEXT_COLOR = "#0F172A"
MUTED_COLOR = "#475569"
GRID_COLOR = "#E2E8F0"
PALETTE = ("#1D4ED8", "#0D9488", "#D97706", "#DC2626", "#64748B")
CHART_DPI = 180


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.clip(np.sum(exp_x, axis=1, keepdims=True), 1e-12, None)


def _apply_ax_style(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#CBD5E1")
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.9)
    ax.set_axisbelow(True)


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(BG_COLOR)
    fig.savefig(str(out_path), dpi=CHART_DPI, bbox_inches="tight", facecolor=BG_COLOR)


def _save_placeholder_chart(out_path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    try:
        ax.set_facecolor(BG_COLOR)
        ax.axis("off")
        ax.set_title(title, fontsize=11, fontweight="bold", color=TEXT_COLOR, pad=10)
        ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=10, color=MUTED_COLOR, transform=ax.transAxes)
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


_LORA_LAYER_RE = re.compile(r"\.(?:layers|layer|h|blocks)\.(\d+)\.")
_NORM_WEIGHT_RE = re.compile(r"^norms\.(\d+)\.weight$")
_NORM_BIAS_RE = re.compile(r"^norms\.(\d+)\.bias$")


def _classify_lora_module(key: str) -> tuple[int | None, str, str]:
    """Parses layer index, leaf module name, and Attn/MLP/Other group from a LoRA parameter key."""
    m = _LORA_LAYER_RE.search(key)
    layer_idx = int(m.group(1)) if m else None
    mod_path = key.split(".lora_A", 1)[0]
    mod_name = mod_path.split(".")[-1]
    p_low = mod_path.lower()
    m_low = mod_name.lower()
    mlp_tokens = {
        "gate_proj", "up_proj", "down_proj", "gate_up_proj",
        "w1", "w2", "w3", "fc1", "fc2", "intermediate", "wi", "wo", "wi_0", "wi_1",
    }
    attn_tokens = {
        "q_proj", "k_proj", "v_proj", "o_proj", "query_proj", "key_proj",
        "value_proj", "out_proj", "qkv_proj", "query", "key", "value", "c_attn", "c_proj",
    }
    if m_low in mlp_tokens or ".mlp." in p_low or ".ffn." in p_low or ".intermediate." in p_low:
        group = "mlp"
    elif m_low in attn_tokens or ".self_attn." in p_low or ".attention." in p_low or ".attn." in p_low:
        group = "attn"
    else:
        group = "other"
    return layer_idx, mod_name, group


def _analyze_lora_pairs(
    adapter_sd: dict[str, torch.Tensor],
    lora_alpha: float,
    rank_default: int,
) -> dict[str, Any]:
    """Computes exact r x r QR-SVD Frobenius norm, spectral norm, and stable rank per LoRA pair."""
    pairs: list[dict[str, Any]] = []
    for k_a, t_a in adapter_sd.items():
        if ".lora_A." not in k_a:
            continue
        parts_a = k_a.rsplit(".lora_A.", 1)
        k_b = ".lora_B.".join(parts_a)
        t_b = adapter_sd.get(k_b)
        if t_b is None or t_a.ndim != 2 or t_b.ndim != 2:
            continue
        r_pair = int(rank_default) if rank_default > 0 else int(t_a.shape[0])
        scale = float(lora_alpha) / max(float(r_pair), 1.0)
        _, r_b = torch.linalg.qr(t_b.detach().cpu().float(), mode="r")
        _, r_a = torch.linalg.qr(t_a.detach().cpu().float().T, mode="r")
        m_mat = scale * (r_b @ r_a.T)
        frob = float(torch.linalg.norm(m_mat).item())
        svals = torch.linalg.svdvals(m_mat)
        spec = float(svals[0].item()) if svals.numel() > 0 else 0.0
        srank = float((frob ** 2) / max(spec ** 2, 1e-12)) if frob > 0.0 else 0.0
        layer_idx, mod_name, group = _classify_lora_module(k_a)
        pairs.append({
            "key": parts_a[0],
            "layer": layer_idx,
            "module": mod_name,
            "group": group,
            "frob_norm": frob,
            "spectral_norm": spec,
            "stable_rank": srank,
        })

    if not pairs:
        return {
            "num_pairs": 0,
            "dead_pairs": 0,
            "min_frob_norm": 0.0,
            "median_frob_norm": 0.0,
            "max_frob_norm": 0.0,
            "mean_stable_rank": 0.0,
            "attn_mean_frob": 0.0,
            "attn_mean_srank": 0.0,
            "mlp_mean_frob": 0.0,
            "mlp_mean_srank": 0.0,
            "per_layer": [],
            "per_module_type": {},
        }

    frobs = np.array([p["frob_norm"] for p in pairs], dtype=np.float64)
    sranks = np.array([p["stable_rank"] for p in pairs], dtype=np.float64)
    dead_cnt = int(np.sum(frobs < 1e-5))

    layer_buckets: dict[int, dict[str, list[float]]] = {}
    mod_buckets: dict[str, dict[str, Any]] = {}
    attn_frobs, attn_sranks = [], []
    mlp_frobs, mlp_sranks = [], []
    for p in pairs:
        grp = p["group"]
        if grp == "attn":
            attn_frobs.append(p["frob_norm"])
            attn_sranks.append(p["stable_rank"])
        elif grp == "mlp":
            mlp_frobs.append(p["frob_norm"])
            mlp_sranks.append(p["stable_rank"])
        if p["layer"] is not None:
            lb = layer_buckets.setdefault(int(p["layer"]), {"attn": [], "mlp": [], "other": [], "all": []})
            lb[grp].append(p["frob_norm"])
            lb["all"].append(p["frob_norm"])
        mb = mod_buckets.setdefault(p["module"], {"group": grp, "frobs": [], "sranks": []})
        mb["frobs"].append(p["frob_norm"])
        mb["sranks"].append(p["stable_rank"])

    per_layer = [
        {
            "layer": l_idx,
            "attn_mean_frob": float(np.mean(b["attn"])) if b["attn"] else None,
            "mlp_mean_frob": float(np.mean(b["mlp"])) if b["mlp"] else None,
            "other_mean_frob": float(np.mean(b["other"])) if b["other"] else None,
            "all_mean_frob": float(np.mean(b["all"])),
        }
        for l_idx, b in sorted(layer_buckets.items())
    ]
    per_module_type = {
        m_name: {
            "count": len(b["frobs"]),
            "group": b["group"],
            "mean_frob": float(np.mean(b["frobs"])),
            "mean_stable_rank": float(np.mean(b["sranks"])),
        }
        for m_name, b in sorted(mod_buckets.items())
    }
    return {
        "num_pairs": len(pairs),
        "dead_pairs": dead_cnt,
        "min_frob_norm": float(np.min(frobs)),
        "median_frob_norm": float(np.median(frobs)),
        "max_frob_norm": float(np.max(frobs)),
        "mean_stable_rank": float(np.mean(sranks)),
        "attn_mean_frob": float(np.mean(attn_frobs)) if attn_frobs else 0.0,
        "attn_mean_srank": float(np.mean(attn_sranks)) if attn_sranks else 0.0,
        "mlp_mean_frob": float(np.mean(mlp_frobs)) if mlp_frobs else 0.0,
        "mlp_mean_srank": float(np.mean(mlp_sranks)) if mlp_sranks else 0.0,
        "per_layer": per_layer,
        "per_module_type": per_module_type,
    }


def _count_nonfinite_torch(sd: dict[str, torch.Tensor]) -> tuple[int, int]:
    nans, infs = 0, 0
    for t in sd.values():
        if isinstance(t, torch.Tensor) and (t.is_floating_point() or t.is_complex()):
            nans += int(torch.isnan(t).sum().item())
            infs += int(torch.isinf(t).sum().item())
    return nans, infs


def _safe_finite(val: float | None) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return float(val)


def _load_safetensors_cpu(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        return {k: sf.get_tensor(k).clone() for k in sf.keys()}


def audit_exported_checkpoint(
    out_dir: Path | str,
    model: Any,
    tok: Any,
    tok_spec: Any,
    sample_texts: list[str] | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    *,
    class_labels: list[str] | None = None,
    fam_cols: list[int] | None = None,
) -> dict[str, Any]:
    """Audits saved adapter, head/norm weights, wPCA bank, adapter delta contribution, and disk-reload parity."""
    out_p = Path(out_dir)
    adapter_dir = out_p / "adapter"
    adapter_cfg_p = adapter_dir / "adapter_config.json"
    adapter_st_p = adapter_dir / "adapter_model.safetensors"
    adapter_bin_p = adapter_dir / "adapter_model.bin"
    heads_p = out_p / "heads.safetensors"
    meta_p = out_p / "meta.json"
    wpca_p = out_p / "wPCA_bank.npz"

    backbone = getattr(model, "backbone", model)
    adapter_expected = hasattr(backbone, "peft_config")
    errors: list[str] = []

    meta_data: dict[str, Any] = {}
    if not meta_p.is_file():
        errors.append("missing meta.json")
    else:
        try:
            meta_data = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception as e:
            errors.append(f"invalid meta.json ({e})")

    heads_sd: dict[str, torch.Tensor] = {}
    if not heads_p.is_file():
        errors.append("missing heads.safetensors")
    else:
        try:
            heads_sd = _load_safetensors_cpu(heads_p)
        except Exception as e:
            errors.append(f"invalid heads.safetensors ({e})")

    adapter_sd: dict[str, torch.Tensor] = {}
    adapter_cfg: dict[str, Any] = {}
    adapter_file_used = None
    if adapter_cfg_p.is_file():
        try:
            adapter_cfg = json.loads(adapter_cfg_p.read_text(encoding="utf-8"))
        except Exception as e:
            errors.append(f"invalid adapter_config.json ({e})")
    elif adapter_expected:
        errors.append("missing adapter/adapter_config.json")

    if adapter_st_p.is_file():
        adapter_file_used = adapter_st_p.name
        try:
            adapter_sd = _load_safetensors_cpu(adapter_st_p)
        except Exception as e:
            errors.append(f"invalid {adapter_st_p.name} ({e})")
    elif adapter_bin_p.is_file():
        adapter_file_used = adapter_bin_p.name
        try:
            adapter_sd = torch.load(str(adapter_bin_p), map_location="cpu", weights_only=True)
        except Exception as e:
            errors.append(f"invalid {adapter_bin_p.name} ({e})")
    elif adapter_expected:
        errors.append("missing adapter weights")

    nan_ad, inf_ad = _count_nonfinite_torch(adapter_sd)
    nan_hd, inf_hd = _count_nonfinite_torch(heads_sd)
    nan_wpca, inf_wpca = 0, 0
    wpca_info: dict[str, Any] = {"present": False}
    required_wpca = ("mx", "sx", "W", "m", "lam", "V_top64", "layers")
    if wpca_p.is_file():
        wpca_info["present"] = True
        try:
            with np.load(str(wpca_p)) as wpca_npz:
                avail_keys = set(wpca_npz.files)
                missing_keys = [k for k in required_wpca if k not in avail_keys]
                for k_name in avail_keys:
                    arr = np.asarray(wpca_npz[k_name])
                    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
                        nan_wpca += int(np.isnan(arr).sum())
                        inf_wpca += int(np.isinf(arr).sum())
                sx_arr = np.asarray(wpca_npz["sx"], dtype=np.float64) if "sx" in avail_keys else np.array([])
                lam_arr = np.asarray(wpca_npz["lam"], dtype=np.float64) if "lam" in avail_keys else np.array([])
                min_sx = float(np.nanmin(sx_arr)) if sx_arr.size > 0 else 0.0
                min_lam = float(np.nanmin(lam_arr)) if lam_arr.size > 0 else -1.0
                wpca_info.update({
                    "keys_present": len(required_wpca) - len(missing_keys),
                    "keys_required": len(required_wpca),
                    "missing_keys": missing_keys,
                    "min_sx": _safe_finite(min_sx),
                    "min_lam": _safe_finite(min_lam),
                })
                if missing_keys:
                    errors.append(f"wPCA missing keys {missing_keys}")
                if not math.isfinite(min_sx) or min_sx <= 1e-6:
                    errors.append(f"wPCA min(sx)={min_sx} <= 1e-6")
                if not math.isfinite(min_lam) or min_lam < 0.0:
                    errors.append(f"wPCA min(lam)={min_lam} < 0")
        except Exception as e:
            errors.append(f"invalid wPCA_bank.npz ({e})")

    total_nan = nan_ad + nan_hd + nan_wpca
    total_inf = inf_ad + inf_hd + inf_wpca
    if total_nan > 0 or total_inf > 0:
        errors.append(f"non-finite weights detected (NaN={total_nan}, Inf={total_inf})")

    if errors:
        tensor_status = "FAIL"
    elif not adapter_sd and not adapter_expected:
        tensor_status = "WARN"
    else:
        tensor_status = "PASS"
    wpca_desc = (
        f"wPCA keys={wpca_info['keys_present']}/{wpca_info['keys_required']}, min(sx)={wpca_info.get('min_sx')}, min(lam)={wpca_info.get('min_lam')}"
        if wpca_info.get("present") and "keys_present" in wpca_info
        else "wPCA=absent"
    )
    tensor_detail = (
        f"NaN={total_nan}, Inf={total_inf}; adapter={adapter_file_used or 'none'}, heads={'ok' if heads_sd else 'missing'}; {wpca_desc}"
        + (f" [{'; '.join(errors)}]" if errors else "")
    )

    # 2. Exact r x r QR-SVD LoRA Update Analysis
    lora_alpha = float(adapter_cfg.get("lora_alpha", adapter_cfg.get("r", 1)))
    lora_r = int(adapter_cfg.get("r", 0))
    lora_info = _analyze_lora_pairs(adapter_sd, lora_alpha=lora_alpha, rank_default=lora_r)
    n_pairs = lora_info["num_pairs"]
    dead_pairs = lora_info["dead_pairs"]
    if n_pairs == 0 and not adapter_expected and not adapter_sd:
        lora_status = "WARN"
        lora_detail = "No PEFT LoRA adapter pairs on disk (non-PEFT backbone)"
    elif n_pairs == 0 or dead_pairs == n_pairs or lora_info["max_frob_norm"] < 1e-5:
        lora_status = "FAIL"
        lora_detail = (
            f"pairs={n_pairs}, dead={dead_pairs}, max ||dW||_F={lora_info['max_frob_norm']:.2e} (adapter inactive/dead)"
        )
    elif dead_pairs > 0 or lora_info["mean_stable_rank"] < 1.05:
        lora_status = "WARN"
        lora_detail = (
            f"pairs={n_pairs} (dead={dead_pairs}), ||dW||_F min/med/max="
            f"{lora_info['min_frob_norm']:.3f}/{lora_info['median_frob_norm']:.3f}/{lora_info['max_frob_norm']:.3f}, "
            f"mean_srank={lora_info['mean_stable_rank']:.2f}"
        )
    else:
        lora_status = "PASS"
        lora_detail = (
            f"pairs={n_pairs} (dead=0), ||dW||_F min/med/max="
            f"{lora_info['min_frob_norm']:.3f}/{lora_info['median_frob_norm']:.3f}/{lora_info['max_frob_norm']:.3f}, "
            f"mean_srank={lora_info['mean_stable_rank']:.2f}"
        )

    # 3. Head & LayerNorm Balance
    def _head_stats(w_key: str, b_key: str) -> dict[str, Any]:
        w_t = heads_sd.get(w_key)
        b_t = heads_sd.get(b_key)
        if w_t is None or w_t.ndim != 2 or w_t.shape[0] == 0:
            return {"present": False}
        rn = torch.linalg.norm(w_t.float(), dim=1).numpy()
        b_np = b_t.float().numpy() if (b_t is not None and b_t.shape[0] == w_t.shape[0]) else np.zeros(w_t.shape[0], dtype=np.float32)
        finite_rn = rn[np.isfinite(rn)]
        r_min = float(finite_rn.min()) if finite_rn.size > 0 else 0.0
        r_max = float(finite_rn.max()) if finite_rn.size > 0 else 0.0
        return {
            "present": True,
            "norm_min": _safe_finite(r_min),
            "norm_max": _safe_finite(r_max),
            "max_min_ratio": _safe_finite(r_max / max(r_min, 1e-12)) if finite_rn.size > 0 else None,
            "bias_min": _safe_finite(float(np.min(b_np))),
            "bias_max": _safe_finite(float(np.max(b_np))),
            "bias_std": _safe_finite(float(np.std(b_np))),
            "row_norms": [float(x) if math.isfinite(float(x)) else 0.0 for x in rn],
            "biases": [float(x) if math.isfinite(float(x)) else 0.0 for x in b_np],
        }

    plain_st = _head_stats("plain.weight", "plain.bias")
    cent_st = _head_stats("centered.weight", "centered.bias")
    p_c_cos = None
    if plain_st.get("present") and cent_st.get("present"):
        wp_t, wc_t = heads_sd["plain.weight"].float(), heads_sd["centered.weight"].float()
        if wp_t.shape == wc_t.shape:
            p_c_cos = _safe_finite(float(F.cosine_similarity(wp_t, wc_t, dim=1).mean().item()))

    gammas = [heads_sd[k].float().reshape(-1) for k in sorted(heads_sd) if _NORM_WEIGHT_RE.match(k)]
    betas = [heads_sd[k].float().reshape(-1) for k in sorted(heads_sd) if _NORM_BIAS_RE.match(k)]
    g_all = torch.cat(gammas).numpy() if gammas else np.array([], dtype=np.float32)
    b_all = torch.cat(betas).numpy() if betas else np.array([], dtype=np.float32)
    ln_stats = {
        "num_layers": len(gammas),
        "gamma_min": _safe_finite(float(np.min(g_all))) if g_all.size > 0 else None,
        "gamma_mean": _safe_finite(float(np.mean(g_all))) if g_all.size > 0 else None,
        "gamma_max": _safe_finite(float(np.max(g_all))) if g_all.size > 0 else None,
        "beta_min": _safe_finite(float(np.min(b_all))) if b_all.size > 0 else None,
        "beta_mean": _safe_finite(float(np.mean(b_all))) if b_all.size > 0 else None,
        "beta_max": _safe_finite(float(np.max(b_all))) if b_all.size > 0 else None,
    }
    meta_labels = list(meta_data.get("labels") or (class_labels or LABELS))
    heads_info = {
        "plain": {k: v for k, v in plain_st.items() if k not in ("row_norms", "biases")},
        "centered": {k: v for k, v in cent_st.items() if k not in ("row_norms", "biases")},
        "mean_plain_centered_cos": p_c_cos,
        "layer_norms": ln_stats,
        "plain_row_norms": plain_st.get("row_norms", []),
        "plain_biases": plain_st.get("biases", []),
        "class_labels": meta_labels[: len(plain_st.get("row_norms", []))],
    }

    p_ratio = plain_st.get("max_min_ratio")
    p_min = plain_st.get("norm_min")
    c_ratio = cent_st.get("max_min_ratio")
    g_min, g_max = ln_stats["gamma_min"], ln_stats["gamma_max"]
    if (not plain_st.get("present")) or nan_hd > 0 or inf_hd > 0 or p_min is None or p_min < 1e-8 or p_ratio is None:
        head_status = "FAIL"
    elif (
        p_ratio > 3.0
        or (c_ratio is not None and c_ratio > 5.0)
        or (g_max is not None and g_max > 10.0)
        or (g_min is not None and g_min < 0.05)
    ):
        head_status = "WARN"
    else:
        head_status = "PASS"
    cos_str = f"{p_c_cos:.3f}" if p_c_cos is not None else "n/a"
    g_rng = f"[{g_min:.2f}, {g_max:.2f}]" if (g_min is not None and g_max is not None) else "n/a"
    head_detail = (
        f"plain max/min={p_ratio:.2f}x, bias=[{plain_st.get('bias_min', 0.0):.3f}, {plain_st.get('bias_max', 0.0):.3f}], "
        f"p-c cos={cos_str}, LN gamma={g_rng}"
        if plain_st.get("present") and p_ratio is not None
        else "plain head missing or non-finite"
    )

    # 4 & 5. Adapter-On vs. Off & Disk-Reload Parity on 16 deterministic samples
    texts_eval = [str(t) for t in (sample_texts or [])[:16]]
    rel_z_shift: float | None = None
    mean_logit_shift: float | None = None
    reload_max_abs_diff: float | None = None

    def _run_16_forward(texts_batch: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ds_sub = TextSequenceDataset(texts_batch, None, None, tok, tok_spec=tok_spec)
        collate_sub = functools.partial(collate_text_batch, pad_token_id=tok_spec.pad_id)
        loader_sub = DataLoader(ds_sub, batch_size=min(8, max(len(texts_batch), 1)), shuffle=False, collate_fn=collate_sub)
        z_parts, lg_parts = [], []
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=compute_dtype):
                for batch in loader_sub:
                    b_ids = batch["input_ids"].to(device)
                    b_mask = batch["attention_mask"].to(device)
                    max_l = max(int(b_mask.sum(dim=1).max().item()), 2)
                    z_b = model.forward_features(b_ids[:, :max_l], b_mask[:, :max_l], drop_first_token=tok_spec.drop_first_token)
                    lg_b = model.predict_plain(z_b)
                    z_parts.append(z_b.float().cpu().numpy())
                    lg_parts.append(lg_b.float().cpu().numpy())
        return np.vstack(z_parts), np.vstack(lg_parts)

    if texts_eval and tok is not None and tok_spec is not None:
        model.eval()
        try:
            z_mem, lg_mem = _run_16_forward(texts_eval)
            if hasattr(backbone, "disable_adapter"):
                try:
                    with backbone.disable_adapter():
                        z_base, lg_base = _run_16_forward(texts_eval)
                    denom = np.clip(np.linalg.norm(z_base, axis=1), 1e-8, None)
                    rel_z_shift = _safe_finite(float(np.mean(np.linalg.norm(z_mem - z_base, axis=1) / denom)))
                    mean_logit_shift = _safe_finite(float(np.mean(np.abs(lg_mem - lg_base))))
                except Exception as e:
                    contrib_status = "FAIL"
                    contrib_detail = f"disable_adapter check raised: {e}"
                else:
                    if rel_z_shift is None or rel_z_shift <= 1e-6:
                        contrib_status = "FAIL"
                    elif rel_z_shift <= 1e-4:
                        contrib_status = "WARN"
                    else:
                        contrib_status = "PASS"
                    contrib_detail = (
                        f"rel ||dZ||/||Z||={rel_z_shift:.4f}, mean |dlogit|={mean_logit_shift:.4f} (N={len(texts_eval)})"
                        if rel_z_shift is not None and mean_logit_shift is not None
                        else "non-finite adapter shift"
                    )
            else:
                contrib_status = "WARN"
                contrib_detail = f"disable_adapter unavailable (non-PEFT backbone, N={len(texts_eval)})"

            # Reload saved disk adapter & heads onto model and re-run exact 16 samples
            try:
                if adapter_sd and adapter_expected and set_peft_model_state_dict is not None:
                    peft_cfgs = getattr(backbone, "peft_config", {})
                    ad_name = next(iter(peft_cfgs.keys()), "default") if isinstance(peft_cfgs, dict) else "default"
                    set_peft_model_state_dict(backbone, adapter_sd, adapter_name=ad_name)
                heads_ok = bool(heads_p.is_file() and load_and_slice_champion_heads(heads_p, model, fam_cols=fam_cols))
                if not heads_ok:
                    reload_status = "FAIL"
                    reload_detail = "load_and_slice_champion_heads failed from disk"
                else:
                    model.eval()
                    _, lg_rel = _run_16_forward(texts_eval)
                    raw_diff = float(np.max(np.abs(lg_mem - lg_rel)))
                    reload_max_abs_diff = _safe_finite(raw_diff)
                    if reload_max_abs_diff is None:
                        reload_status = "FAIL"
                        reload_detail = f"Non-finite reload logits (N={len(texts_eval)})"
                    elif reload_max_abs_diff < 1e-3:
                        reload_status = "PASS"
                        reload_detail = f"max |dlogit|={reload_max_abs_diff:.2e} (N={len(texts_eval)})"
                    elif reload_max_abs_diff < 1e-2:
                        reload_status = "WARN"
                        reload_detail = f"max |dlogit|={reload_max_abs_diff:.2e} (N={len(texts_eval)})"
                    else:
                        reload_status = "FAIL"
                        reload_detail = f"max |dlogit|={reload_max_abs_diff:.2e} >= 1e-2 (N={len(texts_eval)})"
            except Exception as e:
                reload_status = "FAIL"
                reload_detail = f"Disk reload check raised: {e}"
        except Exception as e:
            contrib_status = "FAIL"
            contrib_detail = f"Forward evaluation raised: {e}"
            reload_status = "FAIL"
            reload_detail = f"Skipped due to forward failure: {e}"
    else:
        contrib_status = "WARN"
        contrib_detail = "No sample_texts provided for adapter check"
        reload_status = "WARN"
        reload_detail = "No sample_texts provided for reload parity check"

    checks = {
        "tensor_integrity": {"status": tensor_status, "detail": tensor_detail},
        "lora_activity": {"status": lora_status, "detail": lora_detail},
        "head_norm_balance": {"status": head_status, "detail": head_detail},
        "adapter_contribution": {"status": contrib_status, "detail": contrib_detail},
        "reload_parity": {"status": reload_status, "detail": reload_detail},
    }
    statuses = [c["status"] for c in checks.values()]
    overall = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")

    return {
        "overall_status": overall,
        "checks": checks,
        "counts": {"nan": total_nan, "inf": total_inf},
        "wpca": wpca_info,
        "lora": lora_info,
        "heads": heads_info,
        "parity": {
            "n_samples": len(texts_eval),
            "rel_z_shift": rel_z_shift,
            "mean_logit_shift": mean_logit_shift,
            "reload_max_abs_diff": reload_max_abs_diff,
        },
    }


def _lookup_gpu_hourly_rate_usd(gpu_name: str, vram_gb: float, gpu_count: int) -> tuple[float, str]:
    name_u = str(gpu_name).upper()
    cnt = max(int(gpu_count), 1)
    if "B200" in name_u:
        return 6.25 * cnt, "$6.25/hr/GPU GPU-only base rate (B200, excl. CPU/RAM)"
    if "H200" in name_u:
        return 4.54 * cnt, "$4.54/hr/GPU GPU-only base rate (H200, excl. CPU/RAM)"
    if "H100" in name_u:
        return 3.95 * cnt, "$3.95/hr/GPU GPU-only base rate (H100, excl. CPU/RAM)"
    if "A100" in name_u:
        if "40" in name_u:
            return 2.10 * cnt, "$2.10/hr/GPU GPU-only base rate (A100-40GB, excl. CPU/RAM)"
        if "80" in name_u or vram_gb >= 70.0:
            return 2.50 * cnt, "$2.50/hr/GPU GPU-only base rate (A100-80GB, excl. CPU/RAM)"
        return 2.10 * cnt, "$2.10/hr/GPU GPU-only base rate (A100-40GB, excl. CPU/RAM)"
    if "L40S" in name_u:
        return 1.95 * cnt, "$1.95/hr/GPU GPU-only base rate (L40S, excl. CPU/RAM)"
    if "A10" in name_u:
        return 1.10 * cnt, "$1.10/hr/GPU GPU-only base rate (A10, excl. CPU/RAM)"
    if "L4" in name_u:
        return 0.80 * cnt, "$0.80/hr/GPU GPU-only base rate (L4, excl. CPU/RAM)"
    if "T4" in name_u:
        return 0.59 * cnt, "$0.59/hr/GPU GPU-only base rate (T4, excl. CPU/RAM)"
    if "CPU" in name_u or cnt == 0:
        return 0.0, "CPU ($0.00/hr)"
    return 0.0, f"Unmapped GPU ({gpu_name})"


def _estimate_hourly_rate_usd(
    gpu_name: str,
    vram_gb: float,
    gpu_count: int,
    requested_gpu: str | None = None,
) -> tuple[float, str]:
    """Resolves hourly Modal rate, preferring `requested_gpu` when provided and flagging tier upgrades."""
    req_clean = str(requested_gpu).strip() if requested_gpu is not None else ""
    if req_clean:
        req_rate, req_label = _lookup_gpu_hourly_rate_usd(req_clean, vram_gb, gpu_count)
        act_rate, _ = _lookup_gpu_hourly_rate_usd(gpu_name, vram_gb, gpu_count)
        if req_rate > 0.0:
            if abs(req_rate - act_rate) > 1e-6:
                return req_rate, f"{req_label} (billed at requested tier)"
            return req_rate, req_label
    return _lookup_gpu_hourly_rate_usd(gpu_name, vram_gb, gpu_count)


def _family_block_boundaries(class_labels: list[str]) -> list[float]:
    """Computes divider line coordinates separating consecutive provider families."""
    prefixes = [str(lbl).split("-", 1)[0] for lbl in class_labels]
    return [i - 0.5 for i in range(1, len(prefixes)) if prefixes[i] != prefixes[i - 1]]


def _resolve_hard_cluster_indices(class_labels: list[str]) -> list[int]:
    """Selects hard cross-family indices matching target problem classes cleanly."""
    targets = ["glm-5.3", "glm-5.3-flash", "kimi-k3", "claude-fable-5"]
    idx_map = {lbl: i for i, lbl in enumerate(class_labels)}
    found = [idx_map[t] for t in targets if t in idx_map]
    if len(found) >= 2:
        return found
    return list(range(min(4, len(class_labels))))


def _fit_temperature_and_calibration(
    logits: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Computes logit summary, optimal scalar temperature T*, Brier score, and ECE."""
    n_samples, num_classes = logits.shape
    labels_all = list(range(num_classes))
    probs_raw = _softmax_np(logits)
    nll_raw = float(log_loss(y_true, probs_raw, labels=labels_all))

    def _nll_at_temp(temp: float) -> float:
        p_t = _softmax_np(logits / float(temp))
        return float(log_loss(y_true, p_t, labels=labels_all))

    opt_res = minimize_scalar(_nll_at_temp, bounds=(0.2, 5.0), method="bounded")
    t_cand = float(opt_res.x)
    nll_cand = float(opt_res.fun)
    if nll_raw <= nll_cand:
        t_opt, nll_temp_scaled = 1.0, nll_raw
    else:
        t_opt, nll_temp_scaled = t_cand, nll_cand

    preds = np.argmax(logits, axis=1)
    correct_mask = preds == y_true
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs_raw - one_hot) ** 2, axis=1)))

    confs = np.max(probs_raw, axis=1)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_summary: list[dict[str, float | int]] = []
    ece = 0.0
    for b_idx in range(n_bins):
        lo, hi = float(bin_edges[b_idx]), float(bin_edges[b_idx + 1])
        if b_idx == n_bins - 1:
            in_bin = (confs >= lo) & (confs <= hi)
        else:
            in_bin = (confs >= lo) & (confs < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            avg_conf = float(confs[in_bin].mean())
            emp_acc = float(correct_mask[in_bin].mean())
            ece += (cnt / max(n_samples, 1)) * abs(emp_acc - avg_conf)
        else:
            avg_conf = 0.5 * (lo + hi)
            emp_acc = 0.0
        bins_summary.append({"lo": lo, "hi": hi, "count": cnt, "conf": avg_conf, "acc": emp_acc})

    sorted_lg = np.sort(logits, axis=1)
    margins = sorted_lg[:, -1] - (sorted_lg[:, -2] if num_classes >= 2 else 0.0)
    margin_correct = float(margins[correct_mask].mean()) if correct_mask.any() else 0.0
    margin_wrong = float(margins[~correct_mask].mean()) if (~correct_mask).any() else 0.0
    conf_correct = float(confs[correct_mask].mean()) if correct_mask.any() else 0.0
    conf_wrong = float(confs[~correct_mask].mean()) if (~correct_mask).any() else 0.0

    return {
        "logit_mean": float(np.mean(logits)),
        "logit_global_std": float(np.std(logits)),
        "logit_sample_std": float(np.std(logits, axis=1).mean()),
        "margin_correct": margin_correct,
        "margin_wrong": margin_wrong,
        "margins_correct_arr": margins[correct_mask],
        "margins_wrong_arr": margins[~correct_mask],
        "nll_raw": nll_raw,
        "t_opt": float(t_opt),
        "nll_temp_scaled": float(nll_temp_scaled),
        "nll_reduction": float(nll_raw - nll_temp_scaled),
        "brier_score": brier,
        "ece": float(ece),
        "conf_correct": conf_correct,
        "conf_wrong": conf_wrong,
        "bins": bins_summary,
    }


def _compute_feature_geometry(
    Z_eval: np.ndarray,
    y_true: np.ndarray,
    layers: list[int],
    class_labels: list[str],
) -> dict[str, Any]:
    """Computes normalization health, 18x18 centroid cosine similarity, separation, and per-layer signal."""
    n_samples, total_dim = Z_eval.shape
    non_finite_count = int((~np.isfinite(Z_eval)).sum())
    Z_safe = np.nan_to_num(Z_eval.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    col_stds = np.std(Z_safe, axis=0)
    dead_dims = int((col_stds < 1e-6).sum())
    sample_norms = np.linalg.norm(Z_safe, axis=1)
    mean_l2 = float(sample_norms.mean()) if len(sample_norms) > 0 else 0.0
    is_global_l2 = abs(mean_l2 - 1.0) <= 1e-2

    num_layers = max(len(layers), 1)
    hidden_dim = total_dim // num_layers if total_dim >= num_layers else total_dim
    layer_rows: list[dict[str, Any]] = []
    min_cls_cnt = min((int((y_true == c).sum()) for c in np.unique(y_true)), default=0)
    n_splits = min(5, min_cls_cnt) if min_cls_cnt >= 2 else 0

    for l_idx, layer_id in enumerate(layers[: max(total_dim // max(hidden_dim, 1), 1)]):
        s_col = l_idx * hidden_dim
        e_col = min((l_idx + 1) * hidden_dim, total_dim) if l_idx < len(layers) - 1 else total_dim
        Z_l = Z_safe[:, s_col:e_col]
        q1, q3 = np.percentile(Z_l, [25.0, 75.0])
        iqr = float(q3 - q1)
        if iqr > 1e-12:
            outliers = (Z_l < (q1 - 3.0 * iqr)) | (Z_l > (q3 + 3.0 * iqr))
            outlier_pct = float(outliers.mean() * 100.0)
        else:
            outlier_pct = 0.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                f_vals, _ = f_classif(Z_l, y_true)
                f_clean = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)
                k_top = min(64, len(f_clean))
                anova_top64 = float(np.mean(np.sort(f_clean)[-k_top:])) if k_top > 0 else 0.0
            except Exception:
                anova_top64 = 0.0

        probe_bacc = 0.0
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            fold_preds = np.zeros(n_samples, dtype=np.int64)
            for tr_i, val_i in skf.split(Z_l, y_true):
                clf = RidgeClassifier(alpha=10.0)
                clf.fit(Z_l[tr_i], y_true[tr_i])
                fold_preds[val_i] = clf.predict(Z_l[val_i])
            probe_bacc = float(balanced_accuracy_score(y_true, fold_preds))
        else:
            try:
                clf = RidgeClassifier(alpha=10.0)
                clf.fit(Z_l, y_true)
                probe_bacc = float(balanced_accuracy_score(y_true, clf.predict(Z_l)))
            except Exception:
                probe_bacc = 0.0

        layer_rows.append({
            "layer": int(layer_id),
            "mean": float(Z_l.mean()),
            "std": float(Z_l.std()),
            "l2_norm_mean": float(np.linalg.norm(Z_l, axis=1).mean()),
            "outlier_pct": outlier_pct,
            "anova_top64_f": anova_top64,
            "ridge_probe_bacc": probe_bacc,
        })

    # Remove common-direction anisotropy cone before computing class residual geometry
    Z_centered = Z_safe - Z_safe.mean(axis=0, keepdims=True)
    num_c = len(class_labels)
    centroids = np.zeros((num_c, total_dim), dtype=np.float64)
    present_mask = np.zeros(num_c, dtype=bool)
    for c_idx in range(num_c):
        m = y_true == c_idx
        if m.any():
            present_mask[c_idx] = True
            mu_c = Z_centered[m].mean(axis=0)
            centroids[c_idx] = mu_c / max(float(np.linalg.norm(mu_c)), 1e-12)
    sim_matrix = centroids @ centroids.T

    # Pairwise 5-Fold Stratified OOF Signed 1D Separability (d') on fold-centered Z_safe
    sep_rows: list[dict[str, Any]] = []
    present_indices = [idx for idx in range(num_c) if present_mask[idx]]
    use_oof = n_splits >= 2 and len(present_indices) >= 2
    if use_oof:
        scores_i: dict[tuple[int, int], list[np.ndarray]] = {}
        scores_j: dict[tuple[int, int], list[np.ndarray]] = {}
        for pos, i in enumerate(present_indices):
            for j in present_indices[pos + 1 :]:
                scores_i[(i, j)] = []
                scores_j[(i, j)] = []

        skf_sep = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        for tr_i, val_i in skf_sep.split(Z_safe, y_true):
            tr_mean = Z_safe[tr_i].mean(axis=0, keepdims=True)
            Z_tr_c = Z_safe[tr_i] - tr_mean
            Z_val_c = Z_safe[val_i] - tr_mean
            y_tr = y_true[tr_i]
            y_val = y_true[val_i]

            mu_tr = np.zeros((num_c, total_dim), dtype=np.float64)
            for c_idx in present_indices:
                m_c = y_tr == c_idx
                if m_c.any():
                    mu_tr[c_idx] = Z_tr_c[m_c].mean(axis=0)
            mu_sq = np.sum(mu_tr * mu_tr, axis=1)

            dist_mat = np.zeros((num_c, num_c), dtype=np.float64)
            for pos, i in enumerate(present_indices):
                for j in present_indices[pos + 1 :]:
                    dist_mat[i, j] = float(np.linalg.norm(mu_tr[i] - mu_tr[j]))

            G_val = Z_val_c @ mu_tr.T
            val_masks = {c_idx: (y_val == c_idx) for c_idx in present_indices}
            for pos, i in enumerate(present_indices):
                m_val_i = val_masks[i]
                for j in present_indices[pos + 1 :]:
                    denom_u = dist_mat[i, j] + 1e-8
                    shift_ij = 0.5 * (mu_sq[i] - mu_sq[j])
                    s_ij = (G_val[:, i] - G_val[:, j] - shift_ij) / denom_u
                    if m_val_i.any():
                        scores_i[(i, j)].append(s_ij[m_val_i])
                    m_val_j = val_masks[j]
                    if m_val_j.any():
                        scores_j[(i, j)].append(s_ij[m_val_j])

        d_mat = np.zeros((num_c, num_c), dtype=np.float64)
        for pos, i in enumerate(present_indices):
            for j in present_indices[pos + 1 :]:
                si = np.concatenate(scores_i[(i, j)]) if scores_i[(i, j)] else np.empty(0, dtype=np.float64)
                sj = np.concatenate(scores_j[(i, j)]) if scores_j[(i, j)] else np.empty(0, dtype=np.float64)
                if len(si) > 0 and len(sj) > 0:
                    var_i = float(si.var(ddof=1)) if len(si) > 1 else 0.0
                    var_j = float(sj.var(ddof=1)) if len(sj) > 1 else 0.0
                    d_ij = (float(si.mean()) - float(sj.mean())) / math.sqrt(0.5 * (var_i + var_j) + 1e-8)
                else:
                    d_ij = 0.0
                d_mat[i, j] = d_ij
                d_mat[j, i] = d_ij

        for c_idx, cname in enumerate(class_labels):
            if not present_mask[c_idx]:
                sep_rows.append({"idx": c_idx, "model": cname, "d_prime": 0.0, "nearest_confuser": cname})
                continue
            best_j = min((j for j in present_indices if j != c_idx), key=lambda j: d_mat[c_idx, j])
            d_best = float(d_mat[c_idx, best_j])
            sep_rows.append({
                "idx": c_idx,
                "model": cname,
                "d_prime": float(d_best if math.isfinite(d_best) else 0.0),
                "nearest_confuser": class_labels[best_j],
            })
    else:
        for c_idx, cname in enumerate(class_labels):
            if present_mask[c_idx] and len(present_indices) >= 2:
                best_j = max((j for j in present_indices if j != c_idx), key=lambda j: float(sim_matrix[c_idx, j]))
                nearest = class_labels[best_j]
            else:
                nearest = cname
            sep_rows.append({"idx": c_idx, "model": cname, "d_prime": 0.0, "nearest_confuser": nearest})

    return {
        "total_dim": int(total_dim),
        "non_finite_count": non_finite_count,
        "dead_dims": dead_dims,
        "mean_l2_norm": mean_l2,
        "is_global_l2": is_global_l2,
        "layer_rows": layer_rows,
        "centroid_sim_matrix": sim_matrix,
        "separation_rows": sep_rows,
        "separation_method": "oof_stratified_kfold" if use_oof else "insufficient_samples",
        "separation_n_splits": int(n_splits),
    }


def _stage_total_count(rows: list[dict[str, Any]], key: str, rate_key: str) -> float | None:
    pts = [
        (r, float(r[key]))
        for r in rows
        if r.get(key) is not None and math.isfinite(float(r[key]))
    ]
    if not pts:
        return None
    segments: list[list[tuple[dict[str, Any], float]]] = [[pts[0]]]
    for item in pts[1:]:
        if item[1] < segments[-1][-1][1]:
            segments.append([item])
        else:
            segments[-1].append(item)

    total = 0.0
    for seg in segments:
        if len(seg) == 1:
            r0, v0 = seg[0]
            if r0.get(rate_key) is not None and r0.get("step_sec") is not None:
                step_est = max(0.0, float(r0[rate_key]) * float(r0["step_sec"]))
                total += step_est if step_est > 0.0 and v0 > 1.5 * step_est else max(v0, 0.0)
            else:
                total += max(v0, 0.0)
            continue
        span = seg[-1][1] - seg[0][1]
        avg_inc = span / float(len(seg) - 1)
        r0, v0 = seg[0]
        first_est = 0.0
        if r0.get(rate_key) is not None and r0.get("step_sec") is not None:
            first_est = max(0.0, float(r0[rate_key]) * float(r0["step_sec"]))
        if v0 <= max(1.5 * max(avg_inc, first_est), 1.0):
            total += max(seg[-1][1], 0.0)
        else:
            total += span + (first_est if first_est > 0.0 else avg_inc)
    return total


def _stage_speed_stats(rows: list[dict[str, Any]], explicit_sec: Any = None) -> dict[str, Any]:
    sps = [float(r["samples_per_sec"]) for r in rows if r.get("samples_per_sec") is not None]
    tps = [float(r["tokens_per_sec"]) for r in rows if r.get("tokens_per_sec") is not None]
    sec = [float(r["step_sec"]) for r in rows if r.get("step_sec") is not None]
    step_sum = float(sum(sec))
    exp_val = float(explicit_sec) if explicit_sec is not None else 0.0
    wall_sec = exp_val if exp_val > 0.0 else step_sum
    denom_sec = step_sum if step_sum > 0.0 else wall_sec
    tot_samples = _stage_total_count(rows, "samples_seen", "samples_per_sec")
    tot_tokens = _stage_total_count(rows, "tokens_seen", "tokens_per_sec")
    mean_sps = (tot_samples / denom_sec) if (tot_samples is not None and denom_sec > 0.0) else (float(np.mean(sps)) if sps else 0.0)
    mean_tps = (tot_tokens / denom_sec) if (tot_tokens is not None and denom_sec > 0.0) else (float(np.mean(tps)) if tps else 0.0)
    return {
        "steps": int(len(rows)),
        "samples_per_sec": float(mean_sps),
        "tokens_per_sec": float(mean_tps),
        "step_sec": float(np.mean(sec)) if sec else 0.0,
        "wall_sec": wall_sec,
        "wall_min": wall_sec / 60.0,
    }


def _evaluate_run_health(
    step_telemetry: list[dict[str, Any]],
    milestone_history: list[dict[str, Any]],
    model_context: dict[str, Any],
) -> dict[str, Any]:
    """Computes PASS/WARN/FAIL verdicts across Convergence, LR/Grad, Data Sufficiency, and Speed/Cost."""
    s1_steps = [r for r in step_telemetry if int(r.get("stage", 1)) == 1]
    s2_steps = [r for r in step_telemetry if int(r.get("stage", 1)) == 2]
    all_steps = s1_steps if s1_steps else list(step_telemetry)

    # 1. Convergence
    losses = np.array([float(r.get("loss", float("nan"))) for r in all_steps], dtype=np.float64)
    finite_losses = losses[np.isfinite(losses)]
    if len(finite_losses) >= 2:
        n10 = max(1, len(finite_losses) // 10)
        n15 = max(1, (len(finite_losses) * 15) // 100)
        first10 = float(finite_losses[:n10].mean())
        last10 = float(finite_losses[-n10:].mean())
        tail_std = float(finite_losses[-n15:].std())
        drop = first10 - last10
        if np.any(~np.isfinite(losses)) or last10 > first10 + 0.05:
            conv_status = "FAIL"
        elif drop <= 0.05 or tail_std > max(1.0, first10 * 0.6):
            conv_status = "WARN"
        else:
            conv_status = "PASS"
        conv_detail = f"first10%={first10:.4f}, last10%={last10:.4f} (delta={-drop:+.4f}), tail15% std={tail_std:.3f}"
    else:
        conv_status = "WARN"
        conv_detail = "Too few steps to measure loss convergence"

    # 2. Learning rate & gradient stability (prefer LoRA grad norm when split norms are recorded)
    total_opt = len(step_telemetry)
    skipped_cnt = sum(1 for r in step_telemetry if bool(r.get("skipped", False)))
    skip_rate = skipped_cnt / max(total_opt, 1)
    comb_gn = np.array([float(r.get("grad_norm", float("nan"))) for r in step_telemetry], dtype=np.float64)
    lora_gn = np.array([float(r.get("grad_norm_lora", float("nan"))) for r in step_telemetry], dtype=np.float64)
    head_gn = np.array([float(r.get("grad_norm_head", float("nan"))) for r in step_telemetry], dtype=np.float64)
    finite_comb = comb_gn[np.isfinite(comb_gn)]
    finite_lora = lora_gn[np.isfinite(lora_gn)]
    finite_head = head_gn[np.isfinite(head_gn)]
    eval_lora = finite_lora if len(finite_lora) > 0 else finite_comb
    max_gn = float(finite_comb.max()) if len(finite_comb) > 0 else 0.0
    p95_gn = float(np.percentile(finite_comb, 95)) if len(finite_comb) > 0 else 0.0
    max_lora_gn = float(eval_lora.max()) if len(eval_lora) > 0 else 0.0
    p95_lora_gn = float(np.percentile(eval_lora, 95)) if len(eval_lora) > 0 else 0.0
    max_head_gn = float(finite_head.max()) if len(finite_head) > 0 else 0.0
    p95_head_gn = float(np.percentile(finite_head, 95)) if len(finite_head) > 0 else 0.0
    if skip_rate > 0.10 or max_lora_gn > 50.0:
        lr_status = "FAIL"
    elif skip_rate > 0.02 or p95_lora_gn > 10.0 or total_opt == 0:
        lr_status = "WARN"
    else:
        lr_status = "PASS"
    head_note = f", p95_head_gn={p95_head_gn:.2f}" if len(finite_head) > 0 else f", max_gn={max_gn:.2f}"
    lr_detail = (
        f"skipped={skipped_cnt}/{total_opt} ({skip_rate*100:.2f}%), "
        f"p95_lora_gn={p95_lora_gn:.2f}, max_lora_gn={max_lora_gn:.2f}{head_note}"
    )

    # 3. Data sufficiency (compare matched sample set N across consecutive S1 milestones)
    s1_ms = [m for m in milestone_history if str(m.get("tag", "")).startswith("S1_")]
    ms_for_scale = s1_ms if len(s1_ms) >= 2 else milestone_history
    if len(ms_for_scale) < 2:
        data_status = "WARN"
        data_verdict = "INSUFFICIENT MILESTONES"
        data_detail = f"Only {len(ms_for_scale)} milestone(s) recorded"
    else:
        prev_m, last_m = ms_for_scale[-2], ms_for_scale[-1]
        prev_n = prev_m.get("n_samples")
        last_n = last_m.get("n_samples")
        prev_bacc = float(prev_m.get("bacc", 0.0))
        if last_n is not None and prev_n is not None and int(last_n) == int(prev_n):
            last_bacc = float(last_m.get("bacc", 0.0))
            n_note = f"N={int(prev_n)}"
        elif last_m.get("sub_bacc") is not None:
            last_bacc = float(last_m["sub_bacc"])
            sub_n = last_m.get("sub_n_samples", prev_n)
            n_note = f"N={int(sub_n)}" if sub_n is not None else "matched sub-bench"
        elif len(ms_for_scale) >= 3 and prev_n is not None and ms_for_scale[-3].get("n_samples") == prev_n:
            prev_m, last_m = ms_for_scale[-3], ms_for_scale[-2]
            prev_bacc = float(prev_m.get("bacc", 0.0))
            last_bacc = float(last_m.get("bacc", 0.0))
            n_note = f"N={int(prev_n)}"
        else:
            last_bacc = float(last_m.get("bacc", 0.0))
            n_note = f"N={prev_n} vs {last_n}" if (prev_n is not None and last_n is not None) else "unmatched N"
        delta_bacc = last_bacc - prev_bacc
        if delta_bacc > 0.010:
            data_status = "PASS"
            data_verdict = "DATA-HUNGRY: more samples likely help"
        elif delta_bacc >= 0.003:
            data_status = "PASS"
            data_verdict = "SCALING"
        else:
            data_status = "PASS"
            data_verdict = "NEAR SATURATION"
        data_detail = (
            f"{data_verdict} ({n_note}: {prev_m.get('tag')}: {prev_bacc*100:.2f}% -> "
            f"{last_m.get('tag')}: {last_bacc*100:.2f}%, delta={delta_bacc*100:+.2f}%)"
        )

    # 4. Speed & Cost (per-stage compute vs eval/IO overhead)
    s1_speed = _stage_speed_stats(s1_steps, model_context.get("stage1_sec"))
    s2_speed = _stage_speed_stats(s2_steps, model_context.get("stage2_sec"))
    overall_steps = list(step_telemetry) if step_telemetry else list(all_steps)
    overall_speed = _stage_speed_stats(overall_steps)
    peak_vram = max((float(r.get("vram_peak_gb", 0.0)) for r in step_telemetry), default=0.0)
    mean_sps = s1_speed["samples_per_sec"] if s1_steps else overall_speed["samples_per_sec"]
    mean_tps = s1_speed["tokens_per_sec"] if s1_steps else overall_speed["tokens_per_sec"]
    mean_sec_step = s1_speed["step_sec"] if s1_steps else overall_speed["step_sec"]
    train_sum_sec = s1_speed["wall_sec"] + s2_speed["wall_sec"]
    total_wall_sec = float(model_context.get("total_wall_sec") or train_sum_sec)
    overhead_sec = max(0.0, total_wall_sec - train_sum_sec)
    gpu_name = str(model_context.get("gpu_name", "CPU")).replace("|", "/")
    requested_gpu = model_context.get("requested_gpu")
    gpu_count = int(model_context.get("gpu_count", 0))
    total_vram_gb = float(model_context.get("total_vram_gb", 0.0))
    hourly_usd, rate_label = _estimate_hourly_rate_usd(
        gpu_name, total_vram_gb, gpu_count, requested_gpu=requested_gpu
    )
    est_cost_usd = (total_wall_sec / 3600.0) * hourly_usd
    speed_status = "PASS" if total_opt > 0 else "WARN"
    gpu_disp = f"{gpu_name}x{gpu_count}"
    if "(billed at requested tier)" in rate_label and requested_gpu:
        gpu_disp = f"{gpu_disp} (billed at requested tier: {requested_gpu})"
    s2_summary = (
        f"S2={s2_speed['samples_per_sec']:.1f} samples/s ({s2_speed['wall_min']:.1f}m); "
        if s2_steps
        else ""
    )
    speed_detail = (
        f"S1={s1_speed['samples_per_sec']:.1f} samples/s, {s1_speed['tokens_per_sec']:.0f} tok/s, "
        f"{s1_speed['step_sec']:.2f}s/step ({s1_speed['wall_min']:.1f}m); "
        f"{s2_summary}"
        f"GPU={gpu_disp}, PeakVRAM={peak_vram:.2f}GB, "
        f"Wall={total_wall_sec/60.0:.1f}m (Eval/IO {overhead_sec/60.0:.1f}m), EstCost=${est_cost_usd:.2f}"
    )

    return {
        "convergence": {"status": conv_status, "detail": conv_detail},
        "learning_rate": {
            "status": lr_status,
            "detail": lr_detail,
            "skipped": skipped_cnt,
            "total_opt": total_opt,
            "max_grad_norm": max_gn,
            "p95_grad_norm": p95_gn,
            "p95_lora_grad_norm": p95_lora_gn,
            "max_lora_grad_norm": max_lora_gn,
            "p95_head_grad_norm": p95_head_gn,
            "max_head_grad_norm": max_head_gn,
        },
        "data_sufficiency": {"status": data_status, "verdict": data_verdict, "detail": data_detail},
        "speed_cost": {
            "status": speed_status,
            "detail": speed_detail,
            "mean_samples_per_sec": mean_sps,
            "mean_tokens_per_sec": mean_tps,
            "mean_step_sec": mean_sec_step,
            "peak_vram_gb": peak_vram,
            "total_wall_sec": total_wall_sec,
            "total_wall_min": total_wall_sec / 60.0,
            "overhead_sec": overhead_sec,
            "overhead_min": overhead_sec / 60.0,
            "stage1": s1_speed,
            "stage2": s2_speed,
            "hourly_rate_usd": hourly_usd,
            "rate_label": rate_label,
            "est_cost_usd": est_cost_usd,
        },
    }


def _plot_class_balance(
    out_path: Path,
    class_labels: list[str],
    pool_counts: dict[str, int],
    sched_counts: dict[str, int],
) -> None:
    y_pos = np.arange(len(class_labels))
    avail = np.array([float(pool_counts.get(c, 0)) for c in class_labels])
    sched = np.array([float(sched_counts.get(c, 0)) for c in class_labels])
    ratios = np.array([sched[i] / avail[i] if avail[i] > 0 else 0.0 for i in range(len(class_labels))])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.8, 1.0]})
    try:
        h = 0.36
        ax1.barh(y_pos - h / 2, avail, height=h, color="#CBD5E1", edgecolor="#94A3B8", label="Clean Pool Available")
        ax1.barh(y_pos + h / 2, sched, height=h, color=PALETTE[0], label="Stage 1 Scheduled")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(class_labels, fontsize=8.5, color=TEXT_COLOR)
        ax1.invert_yaxis()
        ax1.set_xlabel("Sample Count", fontsize=9.5, color=TEXT_COLOR)
        ax1.set_title("Available Clean Pool vs. Stage 1 Scheduled Quotas", fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
        ax1.legend(loc="lower right", frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8.5)
        _apply_ax_style(ax1, grid_axis="x")

        bar_colors = [PALETTE[3] if r > 1.5 else (PALETTE[2] if r > 1.0 else PALETTE[1]) for r in ratios]
        ax2.barh(y_pos, ratios, height=0.6, color=bar_colors)
        ax2.axvline(1.0, color=MUTED_COLOR, linestyle="--", linewidth=1.0, label="1.0x (1 epoch)")
        ax2.axvline(1.5, color=PALETTE[3], linestyle=":", linewidth=1.1, label="1.5x oversample")
        for i, r in enumerate(ratios):
            ax2.text(r + 0.03, y_pos[i], f"{r:.2f}x", va="center", fontsize=8, color=TEXT_COLOR)
        ax2.set_xlim(0.0, max(float(ratios.max()) * 1.25, 1.8))
        ax2.set_xlabel("Quota / Pool Multiplier", fontsize=9.5, color=TEXT_COLOR)
        ax2.set_title("Oversampling Multiplier", fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
        ax2.legend(loc="lower right", frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8)
        _apply_ax_style(ax2, grid_axis="x")

        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def _plot_length_distribution(out_path: Path, tok_lens: np.ndarray, max_len: int) -> None:
    if len(tok_lens) == 0:
        _save_placeholder_chart(out_path, "Token Length Distribution", "No sequence length records available.")
        return
    trunc_pct = float((tok_lens > max_len).mean() * 100.0)
    p50, p90 = np.percentile(tok_lens, [50.0, 90.0])

    fig, ax = plt.subplots(figsize=(9, 4.5))
    try:
        ax.hist(tok_lens, bins=40, color=PALETTE[0], alpha=0.82, edgecolor=BG_COLOR)
        ax.axvline(max_len, color=PALETTE[3], linestyle="--", linewidth=1.5, label=f"max_len={max_len} (Truncated: {trunc_pct:.2f}%)")
        ax.axvline(p50, color=PALETTE[1], linestyle="-.", linewidth=1.2, label=f"p50={p50:.0f}")
        ax.axvline(p90, color=PALETTE[2], linestyle=":", linewidth=1.2, label=f"p90={p90:.0f}")
        ax.set_xlabel("Token Length (uncapped)", fontsize=9.5, color=TEXT_COLOR)
        ax.set_ylabel("Passage Count", fontsize=9.5, color=TEXT_COLOR)
        ax.set_title("Stage 1 Sequence Token Length Distribution & Truncation Rate", fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
        ax.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8.5)
        _apply_ax_style(ax, grid_axis="y")
        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def _plot_centroid_similarity(out_path: Path, sim_matrix: np.ndarray, class_labels: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 8.8))
    try:
        sim_plot = np.array(sim_matrix, dtype=np.float64, copy=True)
        np.fill_diagonal(sim_plot, np.nan)
        off_abs = np.abs(sim_plot[np.isfinite(sim_plot)])
        vlim = min(1.0, max(0.35, float(off_abs.max()))) if off_abs.size > 0 else 0.35
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#F8FAFC")
        im = ax.imshow(sim_plot, cmap=cmap, vmin=-vlim, vmax=vlim)
        n = len(class_labels)
        ticks = np.arange(n)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_labels, rotation=45, ha="right", fontsize=8, color=TEXT_COLOR)
        ax.set_yticklabels(class_labels, fontsize=8, color=TEXT_COLOR)
        for b in _family_block_boundaries(class_labels):
            ax.axhline(b, color="#334155", linewidth=1.0)
            ax.axvline(b, color="#334155", linewidth=1.0)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                val = float(sim_plot[i, j])
                if np.isfinite(val) and abs(val) >= 0.25:
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6.8,
                        color="#FFFFFF" if abs(val) > 0.6 * vlim else TEXT_COLOR,
                        fontweight="bold",
                    )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8, colors=TEXT_COLOR)
        ax.set_title("18x18 Centered Class Centroid Cosine Similarity (Global Mean Removed)", fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def _plot_feature_separation(out_path: Path, sep_rows: list[dict[str, Any]]) -> None:
    rows_sorted = sorted(sep_rows, key=lambda r: r["d_prime"], reverse=True)
    names = [r["model"] for r in rows_sorted]
    d_vals = np.array([float(r["d_prime"]) for r in rows_sorted], dtype=np.float64)
    y_pos = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(11, 6.4))
    try:
        bar_colors = [PALETTE[3] if v < 0.8 else (PALETTE[2] if v < 1.5 else PALETTE[1]) for v in d_vals]
        ax.barh(y_pos, d_vals, height=0.62, color=bar_colors)
        ax.invert_yaxis()
        ax.axvline(0.8, color=PALETTE[3], linestyle="--", linewidth=1.2, label="d' = 0.8 (Overlap threshold)")
        ax.axvline(1.5, color=PALETTE[0], linestyle="--", linewidth=1.2, label="d' = 1.5 (Strong separation)")
        min_d = float(d_vals.min(initial=0.0))
        max_d = float(d_vals.max(initial=0.0))
        x_min = min(0.0, min_d - 0.15)
        x_max = max(2.0, max_d * 1.42)
        if x_min < 0.0:
            ax.axvline(0.0, color=MUTED_COLOR, linewidth=0.9)
        x_span = x_max - x_min
        for i, r in enumerate(rows_sorted):
            ax.text(max(float(r["d_prime"]), 0.0) + 0.015 * x_span, y_pos[i], f"d'={r['d_prime']:.2f} vs {r['nearest_confuser']}", va="center", fontsize=7.8, color=TEXT_COLOR)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8.5, color=TEXT_COLOR)
        ax.set_xlim(x_min, x_max)
        ax.set_xlabel("5-Fold OOF 1D Separability (d' vs. Nearest Confuser)", fontsize=9.5, color=TEXT_COLOR)
        ax.set_title("Per-Class 5-Fold OOF 1D Separability (d') on Centered Embeddings", fontsize=10.5, fontweight="bold", color=TEXT_COLOR)
        ax.legend(loc="lower right", frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8.5)
        _apply_ax_style(ax, grid_axis="x")
        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def _plot_layer_target_signal(out_path: Path, layer_rows: list[dict[str, Any]]) -> None:
    if not layer_rows:
        _save_placeholder_chart(out_path, "Per-Layer Target Signal & Stability", "No layer statistics available.")
        return
    xs = [str(r["layer"]) for r in layer_rows]
    bacc = [r["ridge_probe_bacc"] * 100.0 for r in layer_rows]
    anova_f = [r["anova_top64_f"] for r in layer_rows]
    l2_norm = [r["l2_norm_mean"] for r in layer_rows]
    stds = [r["std"] for r in layer_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    try:
        x_idx = np.arange(len(xs))
        ln1 = ax1.plot(x_idx, bacc, marker="o", color=PALETTE[0], linewidth=2.0, label="Single-Layer Probe BAcc (%)")
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels([f"L{x}" for x in xs], fontsize=8.5)
        ax1.set_ylabel("5-Fold Ridge Probe BAcc (%)", fontsize=9, color=PALETTE[0])
        ax1_r = ax1.twinx()
        ln2 = ax1_r.plot(x_idx, anova_f, marker="s", linestyle="--", color=PALETTE[2], linewidth=1.6, label="Mean Top-64 ANOVA F")
        ax1_r.set_ylabel("Mean Top-64 ANOVA F-Score", fontsize=9, color=PALETTE[2])
        ax1_r.spines["top"].set_visible(False)
        ax1.set_title("Layer Discriminative Power vs. Target", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
        lns = ln1 + ln2
        ax1.legend(lns, [l.get_label() for l in lns], loc="best", frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8)
        _apply_ax_style(ax1)

        ln3 = ax2.plot(x_idx, l2_norm, marker="o", color=PALETTE[1], linewidth=2.0, label="Mean L2 Norm")
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels([f"L{x}" for x in xs], fontsize=8.5)
        ax2.set_ylabel("Mean Layer L2 Norm", fontsize=9, color=PALETTE[1])
        ax2_r = ax2.twinx()
        ln4 = ax2_r.plot(x_idx, stds, marker="^", linestyle="--", color=PALETTE[4], linewidth=1.6, label="Feature Std")
        ax2_r.set_ylabel("Feature Std", fontsize=9, color=PALETTE[4])
        ax2_r.spines["top"].set_visible(False)
        ax2.set_title("Per-Layer Normalization Stability Check", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
        lns2 = ln3 + ln4
        ax2.legend(lns2, [l.get_label() for l in lns2], loc="best", frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8)
        _apply_ax_style(ax2)

        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def _plot_training_dynamics(
    out_path: Path,
    step_telemetry: list[dict[str, Any]],
    milestone_history: list[dict[str, Any]],
) -> None:
    if not step_telemetry and not milestone_history:
        _save_placeholder_chart(out_path, "Training Dynamics", "No step telemetry recorded.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    try:
        ax_loss, ax_lr, ax_spd, ax_ms = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
        if step_telemetry:
            steps = np.arange(1, len(step_telemetry) + 1)
            stages = np.array([int(r.get("stage", 1)) for r in step_telemetry])
            losses = np.array([float(r.get("loss", float("nan"))) for r in step_telemetry])
            lrs = np.array([float(r.get("lr", 0.0)) for r in step_telemetry])
            gns_comb = np.array([float(r.get("grad_norm", float("nan"))) for r in step_telemetry])
            gns_lora = np.array([float(r.get("grad_norm_lora", float("nan"))) for r in step_telemetry])
            use_lora_gn = bool(np.isfinite(gns_lora).any())
            gns = gns_lora if use_lora_gn else gns_comb
            gn_label = "LoRA Grad Norm" if use_lora_gn else "Grad Norm"
            skipped = np.array([bool(r.get("skipped", False)) for r in step_telemetry])
            sps = np.array([float(r.get("samples_per_sec", 0.0)) for r in step_telemetry])
            vram = np.array([float(r.get("vram_peak_gb", 0.0)) for r in step_telemetry])
            s2_starts = np.where(stages == 2)[0]
            split_x = float(steps[s2_starts[0]]) - 0.5 if len(s2_starts) > 0 and s2_starts[0] > 0 else None

            # EMA helper
            ema = np.empty_like(losses)
            prev = losses[0] if np.isfinite(losses[0]) else 0.0
            for idx_i, val in enumerate(losses):
                if np.isfinite(val):
                    prev = val if idx_i == 0 else (0.15 * val + 0.85 * prev)
                ema[idx_i] = prev

            ax_loss.plot(steps, losses, color="#93C5FD", linewidth=0.9, alpha=0.8, label="Train Loss")
            ax_loss.plot(steps, ema, color=PALETTE[0], linewidth=1.8, label="Loss EMA")
            if split_x is not None:
                for ax_item in (ax_loss, ax_lr, ax_spd):
                    ax_item.axvline(split_x, color=MUTED_COLOR, linestyle="--", linewidth=1.0)
                y_label_pos = float(np.nanmax(losses)) * 0.95 if np.isfinite(losses).any() else 1.0
                ax_loss.text(split_x + 0.5, y_label_pos, "Stage 2", fontsize=8, color=MUTED_COLOR)
            ax_loss.set_title("(a) Training Loss & EMA", fontsize=10, fontweight="bold", color=TEXT_COLOR)
            ax_loss.set_xlabel("Cumulative Opt Step", fontsize=8.5)
            ax_loss.set_ylabel("Loss", fontsize=8.5)
            ax_loss.legend(fontsize=8, loc="best")
            _apply_ax_style(ax_loss)

            l1 = ax_lr.plot(steps, lrs, color=PALETTE[1], linewidth=1.7, label="Learning Rate")
            ax_lr_r = ax_lr.twinx()
            l2 = ax_lr_r.plot(steps, gns, color=PALETTE[2], linewidth=1.0, alpha=0.8, label=gn_label)
            if skipped.any():
                sk_y = np.nanmax(gns) if np.isfinite(gns).any() else 1.0
                ax_lr_r.scatter(steps[skipped], np.full(int(skipped.sum()), sk_y), marker="x", color=PALETTE[3], s=36, label="Skipped Step", zorder=5)
            ax_lr_r.spines["top"].set_visible(False)
            ax_lr.set_title(f"(b) Learning Rate Schedule & {gn_label}", fontsize=10, fontweight="bold", color=TEXT_COLOR)
            ax_lr.set_xlabel("Cumulative Opt Step", fontsize=8.5)
            ax_lr.set_ylabel("LR", fontsize=8.5, color=PALETTE[1])
            ax_lr_r.set_ylabel(gn_label, fontsize=8.5, color=PALETTE[2])
            lns_lr = l1 + l2
            ax_lr.legend(lns_lr, [l.get_label() for l in lns_lr], fontsize=8, loc="best")
            _apply_ax_style(ax_lr)

            s1_l = ax_spd.plot(steps, sps, color=PALETTE[0], linewidth=1.5, label="Samples / sec")
            ax_spd_r = ax_spd.twinx()
            v1_l = ax_spd_r.plot(steps, vram, color=PALETTE[3], linewidth=1.4, linestyle="--", label="Peak VRAM (GB)")
            ax_spd_r.spines["top"].set_visible(False)
            ax_spd.set_title("(c) Throughput & Peak VRAM", fontsize=10, fontweight="bold", color=TEXT_COLOR)
            ax_spd.set_xlabel("Cumulative Opt Step", fontsize=8.5)
            ax_spd.set_ylabel("Samples/s", fontsize=8.5, color=PALETTE[0])
            ax_spd_r.set_ylabel("Peak VRAM (GB)", fontsize=8.5, color=PALETTE[3])
            ax_spd.legend(s1_l + v1_l, [l.get_label() for l in s1_l + v1_l], fontsize=8, loc="best")
            _apply_ax_style(ax_spd)
        else:
            for ax_i, t_str in ((ax_loss, "(a) Training Loss"), (ax_lr, "(b) LR & Grad Norm"), (ax_spd, "(c) Throughput & VRAM")):
                ax_i.axis("off")
                ax_i.set_title(t_str, fontsize=10, fontweight="bold", color=TEXT_COLOR)
                ax_i.text(0.5, 0.5, "No step telemetry available", ha="center", va="center", color=MUTED_COLOR, transform=ax_i.transAxes)

        if milestone_history:
            s1_ms_idx = [i for i, m in enumerate(milestone_history) if str(m.get("tag", "")).startswith("S1_")]
            other_ms_idx = [i for i, m in enumerate(milestone_history) if not str(m.get("tag", "")).startswith("S1_")]
            line_idx = s1_ms_idx if s1_ms_idx else list(range(len(milestone_history)))
            x_line = [milestone_history[i].get("samples_seen", i + 1) for i in line_idx]
            bacc_line = [float(milestone_history[i].get("bacc", 0.0)) * 100.0 for i in line_idx]
            nll_line = [float(milestone_history[i].get("nll", 0.0)) for i in line_idx]
            m1 = ax_ms.plot(x_line, bacc_line, marker="o", color=PALETTE[0], linewidth=2.0, label="S1 Bench BAcc (%)")
            ax_ms_r = ax_ms.twinx()
            m2 = ax_ms_r.plot(x_line, nll_line, marker="s", color=PALETTE[2], linestyle="--", linewidth=1.6, label="S1 Bench NLL")
            if s1_ms_idx and other_ms_idx:
                x_other = [milestone_history[i].get("samples_seen", i + 1) for i in other_ms_idx]
                bacc_other = [float(milestone_history[i].get("bacc", 0.0)) * 100.0 for i in other_ms_idx]
                nll_other = [float(milestone_history[i].get("nll", 0.0)) for i in other_ms_idx]
                m3 = ax_ms.scatter(x_other, bacc_other, marker="*", s=110, color=PALETTE[1], zorder=6, label="S2 Final BAcc (%)")
                ax_ms_r.scatter(x_other, nll_other, marker="D", s=40, color=PALETTE[3], zorder=6, label="S2 Final NLL")
                handles_d = m1 + m2 + [m3]
            else:
                handles_d = m1 + m2
            ax_ms_r.spines["top"].set_visible(False)
            ax_ms.set_title("(d) Milestone Scaling Curve", fontsize=10, fontweight="bold", color=TEXT_COLOR)
            ax_ms.set_xlabel("Samples Seen", fontsize=8.5)
            ax_ms.set_ylabel("BAcc (%)", fontsize=8.5, color=PALETTE[0])
            ax_ms_r.set_ylabel("NLL", fontsize=8.5, color=PALETTE[2])
            ax_ms.legend(handles_d, [l.get_label() for l in handles_d], fontsize=7.8, loc="best")
            _apply_ax_style(ax_ms)
        else:
            ax_ms.axis("off")
            ax_ms.set_title("(d) Milestone Scaling Curve", fontsize=10, fontweight="bold", color=TEXT_COLOR)
            ax_ms.text(0.5, 0.5, "No milestone evaluations recorded", ha="center", va="center", color=MUTED_COLOR, transform=ax_ms.transAxes)

        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def _plot_logits_calibration(out_path: Path, cal: dict[str, Any]) -> None:
    fig, (ax_rel, ax_mar) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    try:
        bins = cal["bins"]
        confs = [b["conf"] for b in bins if b["count"] > 0]
        accs = [b["acc"] for b in bins if b["count"] > 0]
        ax_rel.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color=MUTED_COLOR, linewidth=1.2, label="Perfect Calibration")
        if confs:
            ax_rel.plot(confs, accs, marker="o", color=PALETTE[0], linewidth=2.0, label="Empirical Accuracy")
        box_txt = (
            f"ECE = {cal['ece']:.4f}\n"
            f"Raw NLL = {cal['nll_raw']:.4f}\n"
            f"Temp NLL = {cal['nll_temp_scaled']:.4f} (T*={cal['t_opt']:.2f})"
        )
        ax_rel.text(0.05, 0.78, box_txt, fontsize=8.5, color=TEXT_COLOR, bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", boxstyle="round,pad=0.4"))
        ax_rel.set_xlim(0.0, 1.0)
        ax_rel.set_ylim(0.0, 1.0)
        ax_rel.set_xlabel("Mean Predicted Confidence", fontsize=9.5)
        ax_rel.set_ylabel("Empirical Accuracy", fontsize=9.5)
        ax_rel.set_title("(a) 10-Bin Reliability Diagram", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
        ax_rel.legend(loc="lower right", fontsize=8.5)
        _apply_ax_style(ax_rel)

        mc = cal["margins_correct_arr"]
        mw = cal["margins_wrong_arr"]
        if len(mc) > 0:
            ax_mar.hist(mc, bins=30, density=True, alpha=0.55, color=PALETTE[1], label=f"Correct (mean={cal['margin_correct']:.2f})")
            ax_mar.axvline(float(np.median(mc)), color=PALETTE[1], linestyle="--", linewidth=1.3)
        if len(mw) > 0:
            ax_mar.hist(mw, bins=30, density=True, alpha=0.55, color=PALETTE[3], label=f"Incorrect (mean={cal['margin_wrong']:.2f})")
            ax_mar.axvline(float(np.median(mw)), color=PALETTE[3], linestyle="--", linewidth=1.3)
        ax_mar.set_xlabel("Logit Margin (top1 - top2)", fontsize=9.5)
        ax_mar.set_ylabel("Density", fontsize=9.5)
        ax_mar.set_title("(b) Correct vs. Incorrect Logit Margin Distribution", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
        ax_mar.legend(fontsize=8.5)
        _apply_ax_style(ax_mar, grid_axis="y")

        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def _plot_per_class_metrics(out_path: Path, per_class_rows: list[dict[str, Any]]) -> None:
    rows_sorted = sorted(per_class_rows, key=lambda r: r["f1"])
    names = [r["model"] for r in rows_sorted]
    y_pos = np.arange(len(names))
    prec = [r["precision"] * 100.0 for r in rows_sorted]
    rec = [r["recall"] * 100.0 for r in rows_sorted]
    f1s = [r["f1"] * 100.0 for r in rows_sorted]
    preds = [r["preds"] for r in rows_sorted]
    trues = [r["true"] for r in rows_sorted]
    mean_true = float(np.mean(trues)) if trues else 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.8), sharey=True, gridspec_kw={"width_ratios": [1.5, 1.0]})
    try:
        h = 0.25
        ax1.barh(y_pos - h, prec, height=h, color=PALETTE[4], label="Precision %")
        ax1.barh(y_pos, rec, height=h, color=PALETTE[1], label="Recall %")
        ax1.barh(y_pos + h, f1s, height=h, color=PALETTE[0], label="F1 %")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(names, fontsize=8.5, color=TEXT_COLOR)
        ax1.set_xlim(0.0, 105.0)
        ax1.set_xlabel("Percentage (%)", fontsize=9.5)
        ax1.set_title("(a) Per-Class Precision, Recall & F1 (Sorted by F1)", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
        ax1.legend(loc="lower right", fontsize=8)
        _apply_ax_style(ax1, grid_axis="x")

        bar_c = [PALETTE[2] if p > t * 1.25 else (PALETTE[3] if p < t * 0.75 else PALETTE[0]) for p, t in zip(preds, trues)]
        ax2.barh(y_pos, preds, height=0.6, color=bar_c)
        ax2.axvline(mean_true, color=MUTED_COLOR, linestyle="--", linewidth=1.2, label=f"True Mean ({mean_true:.0f})")
        for i, p in enumerate(preds):
            ax2.text(p + max(1.0, mean_true * 0.02), y_pos[i], str(p), va="center", fontsize=8, color=TEXT_COLOR)
        ax2.set_xlabel("Predicted Count", fontsize=9.5)
        ax2.set_title("(b) Predicted Count vs. True Support", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
        ax2.legend(loc="lower right", fontsize=8)
        _apply_ax_style(ax2, grid_axis="x")

        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def _plot_confusion_matrix_full(out_path: Path, cm: np.ndarray, class_labels: list[str]) -> None:
    row_sums = np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    cm_norm = cm / row_sums
    n = len(class_labels)

    fig, ax = plt.subplots(figsize=(10.8, 9.2))
    try:
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ticks = np.arange(n)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(class_labels, rotation=45, ha="right", fontsize=8, color=TEXT_COLOR)
        ax.set_yticklabels(class_labels, fontsize=8, color=TEXT_COLOR)
        for b in _family_block_boundaries(class_labels):
            ax.axhline(b, color="#475569", linewidth=0.9)
            ax.axvline(b, color="#475569", linewidth=0.9)
        for i in range(n):
            for j in range(n):
                cnt = int(cm[i, j])
                if cnt > 0:
                    ax.text(j, i, str(cnt), ha="center", va="center", fontsize=6.8, color="#FFFFFF" if cm_norm[i, j] > 0.5 else TEXT_COLOR)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xlabel("Predicted Label", fontsize=9.5)
        ax.set_ylabel("True Label", fontsize=9.5)
        ax.set_title("Row-Normalized 18x18 Confusion Matrix (Counts Annotated)", fontsize=10.8, fontweight="bold", color=TEXT_COLOR)
        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def _plot_sister_confusion_zoom(out_path: Path, cm: np.ndarray, class_labels: list[str]) -> None:
    panels = [
        ("Gemini 4x4", [i for i in FAMILIES.get("gemini", []) if i < len(class_labels)]),
        ("GPT 5x5", [i for i in FAMILIES.get("gpt", []) if i < len(class_labels)]),
        ("Hard Cross-Family Cluster", _resolve_hard_cluster_indices(class_labels)),
    ]
    row_sums = np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    try:
        for ax, (title, idxs) in zip(axes, panels):
            if not idxs:
                ax.axis("off")
                continue
            sub_cm = cm[np.ix_(idxs, idxs)]
            sub_norm = sub_cm / row_sums[idxs]
            sub_names = [class_labels[i] for i in idxs]
            ax.imshow(sub_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            t = np.arange(len(idxs))
            ax.set_xticks(t)
            ax.set_yticks(t)
            ax.set_xticklabels(sub_names, rotation=32, ha="right", fontsize=8, color=TEXT_COLOR)
            ax.set_yticklabels(sub_names, fontsize=8, color=TEXT_COLOR)
            for r_i in range(len(idxs)):
                for c_j in range(len(idxs)):
                    cnt = int(sub_cm[r_i, c_j])
                    pct = float(sub_norm[r_i, c_j] * 100.0)
                    ax.text(
                        c_j,
                        r_i,
                        f"{cnt}\n({pct:.0f}%)",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="#FFFFFF" if sub_norm[r_i, c_j] > 0.45 else TEXT_COLOR,
                    )
            ax.set_title(title, fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
            ax.set_xlabel("Predicted", fontsize=8.5)
            ax.set_ylabel("True", fontsize=8.5)
        fig.suptitle("Focused Within-Family & Hard-Cluster Confusion Breakdown", fontsize=11.5, fontweight="bold", color=TEXT_COLOR, y=1.02)
        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def _format_lora_module_summary(lora_info: dict[str, Any]) -> str:
    if not lora_info or int(lora_info.get("num_pairs", 0)) == 0:
        return "* **LoRA Module Activity:** No PEFT LoRA module pairs recorded."
    per_mod = lora_info.get("per_module_type") or {}

    def _m_mean(cands: tuple[str, ...]) -> str:
        vals = [float(per_mod[c]["mean_frob"]) for c in cands if c in per_mod]
        return f"{float(np.mean(vals)):.3f}" if vals else "-"

    q_s = _m_mean(("q_proj", "query_proj", "query"))
    k_s = _m_mean(("k_proj", "key_proj", "key"))
    v_s = _m_mean(("v_proj", "value_proj", "value"))
    o_s = _m_mean(("o_proj", "out_proj", "c_proj"))
    g_s = _m_mean(("gate_proj", "w1"))
    u_s = _m_mean(("up_proj", "w3", "fc1", "intermediate"))
    d_s = _m_mean(("down_proj", "w2", "fc2"))
    return (
        f"* **LoRA Module Activity:** Attn (`q/k/v/o` = `{q_s}/{k_s}/{v_s}/{o_s}`, "
        f"mean `||dW||_F={float(lora_info.get('attn_mean_frob', 0.0)):.3f}`, "
        f"srank `{float(lora_info.get('attn_mean_srank', 0.0)):.2f}`) | "
        f"MLP (`gate/up/down` = `{g_s}/{u_s}/{d_s}`, "
        f"mean `||dW||_F={float(lora_info.get('mlp_mean_frob', 0.0)):.3f}`, "
        f"srank `{float(lora_info.get('mlp_mean_srank', 0.0)):.2f}`)"
    )


def _plot_weight_diagnostics(out_path: Path, weight_audit: dict[str, Any], class_labels: list[str]) -> None:
    lora_info = weight_audit.get("lora") or {}
    heads_info = weight_audit.get("heads") or {}
    per_layer = lora_info.get("per_layer") or []
    norms = list(heads_info.get("plain_row_norms") or [])
    biases = list(heads_info.get("plain_biases") or [])

    if not per_layer and not norms:
        _save_placeholder_chart(out_path, "Checkpoint & Fine-Tuned Weight Diagnostics", "No LoRA or head weight metrics available.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    try:
        # Left panel: Per-layer LoRA update norm (Attention vs MLP)
        if per_layer:
            xs = [int(r["layer"]) for r in per_layer]
            attn_xy = [(int(r["layer"]), float(r["attn_mean_frob"])) for r in per_layer if r.get("attn_mean_frob") is not None]
            mlp_xy = [(int(r["layer"]), float(r["mlp_mean_frob"])) for r in per_layer if r.get("mlp_mean_frob") is not None]
            if attn_xy:
                ax1.plot([p[0] for p in attn_xy], [p[1] for p in attn_xy], marker="o", linewidth=1.8, color=PALETTE[0], label="Attention mean")
            if mlp_xy:
                ax1.plot([p[0] for p in mlp_xy], [p[1] for p in mlp_xy], marker="s", linewidth=1.8, color=PALETTE[1], label="MLP mean")
            if not attn_xy and not mlp_xy:
                ax1.plot(xs, [float(r["all_mean_frob"]) for r in per_layer], marker="o", linewidth=1.8, color=PALETTE[0], label="LoRA mean")
            ax1.set_xlabel("Transformer Layer Index", fontsize=9, color=TEXT_COLOR)
            ax1.set_ylabel("Mean Update Norm ||dW||_F", fontsize=9, color=TEXT_COLOR)
            ax1.set_title("Per-Layer LoRA Effective Update Norm", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
            ax1.legend(loc="best", frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8.5)
            _apply_ax_style(ax1)
        else:
            ax1.set_facecolor(BG_COLOR)
            ax1.axis("off")
            ax1.set_title("Per-Layer LoRA Effective Update Norm", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
            ax1.text(0.5, 0.5, "No PEFT LoRA adapter pairs on disk", ha="center", va="center", fontsize=9.5, color=MUTED_COLOR, transform=ax1.transAxes)

        # Right panel: Per-class plain_head row L2 norm + bias markers
        if norms:
            lbls = (heads_info.get("class_labels") or class_labels)[:len(norms)]
            x_cls = np.arange(len(norms))
            b1 = ax2.bar(x_cls, norms, color=PALETTE[0], alpha=0.82, width=0.64, label="Plain Row L2 Norm")
            ax2.set_xticks(x_cls)
            ax2.set_xticklabels(lbls, rotation=38, ha="right", fontsize=7.5, color=TEXT_COLOR)
            ax2.set_ylabel("Row L2 Norm", fontsize=9, color=PALETTE[0])
            ax2_r = ax2.twinx()
            b_vals = biases[:len(norms)] if len(biases) >= len(norms) else [0.0] * len(norms)
            b2 = ax2_r.plot(x_cls, b_vals, marker="D", linestyle="none", color=PALETTE[2], markersize=4.8, label="Class Bias")
            ax2_r.axhline(0.0, color=MUTED_COLOR, linestyle=":", linewidth=0.9)
            ax2_r.set_ylabel("Class Bias", fontsize=9, color=PALETTE[2])
            ax2_r.spines["top"].set_visible(False)
            ax2.set_title("Per-Class Plain Head Norm & Bias Balance", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
            handles = [b1] + b2
            lbl_leg = ["Plain Row L2 Norm", "Class Bias"]
            ax2.legend(handles, lbl_leg, loc="upper right", frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8)
            _apply_ax_style(ax2, grid_axis="y")
        else:
            ax2.set_facecolor(BG_COLOR)
            ax2.axis("off")
            ax2.set_title("Per-Class Plain Head Norm & Bias Balance", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
            ax2.text(0.5, 0.5, "Plain head weights not available", ha="center", va="center", fontsize=9.5, color=MUTED_COLOR, transform=ax2.transAxes)

        fig.tight_layout()
        _save_fig(fig, out_path)
    finally:
        plt.close(fig)


def generate_run_reports(
    output_dir: Path | str,
    *,
    train_cfg: dict[str, Any] | None = None,
    data_audit_context: dict[str, Any] | None = None,
    model_context: dict[str, Any] | None = None,
    step_telemetry: list[dict[str, Any]] | None = None,
    milestone_history: list[dict[str, Any]] | None = None,
    eval_results: dict[str, Any] | None = None,
    oof_report: dict[str, Any] | None = None,
    eval_arrays: dict[str, Any] | None = None,
    y_true: np.ndarray | None = None,
    class_labels: list[str] | None = None,
    weight_audit: dict[str, Any] | None = None,
) -> Path:
    """Generates Markdown audit/model/evaluation reports, JSON summary, and 11 charts into `<output_dir>/reports/`."""
    out_p = Path(output_dir)
    reports_dir = out_p / "reports"
    charts_dir = reports_dir / "charts"
    reports_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = dict(train_cfg or {})
    data_ctx = dict(data_audit_context or {})
    mod_ctx = dict(model_context or {})
    telemetry = list(step_telemetry or [])
    milestones = list(milestone_history or [])
    eval_res = dict(eval_results or {})
    oof_rep = dict(oof_report or {})
    arrays = dict(eval_arrays or {})
    labels = list(class_labels) if class_labels else list(LABELS)
    run_name = str(train_cfg.get("name", out_p.name))

    if telemetry:
        jsonl_path = reports_dir / "training_telemetry.jsonl"
        jsonl_path.write_text("\n".join(json.dumps(r) for r in telemetry) + "\n", encoding="utf-8")

    # ---- Report 1: Data Audit & Charts 01-02 ----
    audit_rep = dict(data_ctx.get("audit_report", {}))
    pool_counts = {k: int(v) for k, v in (data_ctx.get("pool_class_counts") or audit_rep.get("class_distribution", {})).items()}
    sched_counts = {k: int(v) for k, v in (data_ctx.get("scheduled_class_counts") or pool_counts).items()}
    s2_counts = {k: int(v) for k, v in (data_ctx.get("stage2_class_counts") or {}).items()}
    raw_mw = {k: float(v) for k, v in (data_ctx.get("mean_raw_match_weight") or {}).items()}
    norm_sw = {k: float(v) for k, v in (data_ctx.get("mean_norm_sample_weight") or {}).items()}
    cls_w = {k: float(v) for k, v in (data_ctx.get("stage1_class_weights") or {}).items()}

    raw_tok_lens = np.asarray(data_ctx.get("raw_token_lengths", []), dtype=np.float64)
    max_len = int(data_ctx.get("max_len", mod_ctx.get("max_len", train_cfg.get("max_len", 384))))
    trunc_pct = float((raw_tok_lens > max_len).mean() * 100.0) if len(raw_tok_lens) > 0 else 0.0

    _plot_class_balance(charts_dir / "01_class_balance.png", labels, pool_counts, sched_counts)
    _plot_length_distribution(charts_dir / "02_length_distribution.png", raw_tok_lens, max_len)

    word_pcts = audit_rep.get("word_length_percentiles", {})
    if len(raw_tok_lens) > 0:
        tok_pcts = {k: float(np.percentile(raw_tok_lens, p)) for k, p in (("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90), ("p99", 99))}
    else:
        tok_pcts = audit_rep.get("token_length_percentiles", {})

    zero_leak_ok = bool(data_ctx.get("zero_leak_verified", True))
    src_map = audit_rep.get("source_files", {})
    src_desc = ", ".join(f"`{k}` ({int(v):,})" for k, v in src_map.items()) if src_map else "None"

    r1_lines = [
        f"# 01 Data Audit Report - `{run_name}`",
        "",
        "## 1. Data Integrity Funnel",
        "",
        "| Funnel Stage | Count | Notes |",
        "| :--- | ---: | :--- |",
        f"| Source Files | {len(src_map)} | {src_desc} |",
        f"| Raw Ingested Rows | {int(audit_rep.get('total_raw_rows', 0)):,} | Combined raw pool input |",
        f"| Min-Length Filtered (<40 chars) | {int(audit_rep.get('min_len_dropped', data_ctx.get('min_len_dropped', 0))):,} | Dropped too-short fragments |",
        f"| Cross-Label `_norm_hash` Conflicts Dropped | {int(audit_rep.get('conflict_rows', data_ctx.get('conflict_rows', 0))):,} | Dropped conflicting text labels |",
        f"| Deduplicated Unique Rows | {int(audit_rep.get('deduplicated_rows', 0)):,} | Deterministic `(priority asc, match_weight desc)` |",
        f"| Quarantined Overlap Rows | {int(audit_rep.get('quarantined_holdout_rows', 0)):,} | Bench-1800 / Unseen Holdout / `train.csv` overlap |",
        f"| Retained Clean Pool Rows | {int(audit_rep.get('retained_pool_rows', sum(pool_counts.values()))):,} | Clean Stage-1 pool |",
        f"| Stage 1 Scheduled Samples | {int(sum(sched_counts.values())):,} | Across configured epochs |",
        f"| Stage 2 Gold Samples | {int(data_ctx.get('stage2_samples', sum(s2_counts.values()))):,} | Prompt-grouped fine-tuning |",
        f"| **Zero-Leak Status** | **{'PASS' if zero_leak_ok else 'FAIL'}** | Verified strict exclusion against Bench-1800 & Stage-2 train |",
        "",
        "## 2. Per-Class Coverage & Sample Weights",
        "",
        "| # | Class | Clean Pool | S1 Scheduled | Quota/Pool Ratio | S2 Gold | Mean Clipped `match_weight` | Mean Norm `_sample_weight` | S1 `class_weight` |",
        "| ---: | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for idx_c, cname in enumerate(labels):
        av = pool_counts.get(cname, 0)
        sc = sched_counts.get(cname, 0)
        rat = (sc / av) if av > 0 else 0.0
        rat_str = f"{rat:.2f}x (OVERSAMPLED)" if rat > 1.5 else f"{rat:.2f}x"
        r1_lines.append(
            f"| {idx_c} | `{cname}` | {av:,} | {sc:,} | {rat_str} | {s2_counts.get(cname, 0):,} | "
            f"{raw_mw.get(cname, 1.0):.3f} | {norm_sw.get(cname, 1.0):.3f} | {cls_w.get(cname, 1.0):.3f} |"
        )
    r1_lines.extend([
        "",
        "## 3. Text & Token Quality",
        "",
        f"* **Stage-1 `max_len`:** `{max_len}` | **Truncation Rate (`> max_len`):** `{trunc_pct:.2f}%`",
        "",
        "| Length Metric | p10 | p25 | p50 | p75 | p90 | p99 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| Word Count | " + " | ".join(f"{float(word_pcts.get(p, 0.0)):.1f}" for p in ("p10", "p25", "p50", "p75", "p90", "p99")) + " |",
        "| Token Length (uncapped) | " + " | ".join(f"{float(tok_pcts.get(p, 0.0)):.1f}" for p in ("p10", "p25", "p50", "p75", "p90", "p99")) + " |",
        "",
        "## 4. Charts",
        "",
        "![Class Balance](charts/01_class_balance.png)",
        "",
        "![Token Length Distribution](charts/02_length_distribution.png)",
        "",
    ])
    (reports_dir / "01_data_audit_report.md").write_text("\n".join(r1_lines), encoding="utf-8")

    # ---- Report 2: Model & Feature Geometry + Charts 03-05 ----
    Z_eval = arrays.get("Z_eval")
    layers = [int(x) for x in mod_ctx.get("layers", train_cfg.get("layers", []))]
    if Z_eval is not None and y_true is not None and len(Z_eval) > 0 and len(y_true) == len(Z_eval):
        if not layers:
            layers = list(range(1, 9))
        feat_geo = _compute_feature_geometry(np.asarray(Z_eval), np.asarray(y_true), layers, labels)
        _plot_centroid_similarity(charts_dir / "03_centroid_similarity.png", feat_geo["centroid_sim_matrix"], labels)
        _plot_feature_separation(charts_dir / "04_feature_separation.png", feat_geo["separation_rows"])
        _plot_layer_target_signal(charts_dir / "05_layer_target_signal.png", feat_geo["layer_rows"])
    else:
        feat_geo = {"total_dim": int(mod_ctx.get("total_dim", 0)), "non_finite_count": 0, "dead_dims": 0, "mean_l2_norm": 0.0, "is_global_l2": False, "layer_rows": [], "separation_rows": [], "separation_method": "unavailable", "separation_n_splits": 0}
        _save_placeholder_chart(charts_dir / "03_centroid_similarity.png", "18x18 Class Centroid Cosine Similarity", "Z_eval embeddings not available.")
        _save_placeholder_chart(charts_dir / "04_feature_separation.png", "Per-Class Feature Separation", "Z_eval embeddings not available.")
        _save_placeholder_chart(charts_dir / "05_layer_target_signal.png", "Per-Layer Target Signal & Stability", "Z_eval embeddings not available.")

    s1_cfg = train_cfg.get("stage1", {})
    s2_cfg = train_cfg.get("stage2", {})
    tot_params = int(mod_ctx.get("total_params", 0))
    tr_params = int(mod_ctx.get("trainable_params", 0))
    tr_pct = (tr_params / tot_params * 100.0) if tot_params > 0 else 0.0
    s1_opt_cnt = sum(1 for r in telemetry if int(r.get("stage", 0)) == 1)
    s2_opt_cnt = sum(1 for r in telemetry if int(r.get("stage", 0)) == 2)
    s1_seen = max((int(r.get("samples_seen", 0)) for r in telemetry if int(r.get("stage", 0)) == 1), default=0)
    s2_seen = max((int(r.get("samples_seen", 0)) for r in telemetry if int(r.get("stage", 0)) == 2), default=0)
    s2_micro_bs = mod_ctx.get("s2_micro_batch", s2_cfg.get("batch_size", 2))
    s2_accum_g = mod_ctx.get("s2_accum_steps", s2_cfg.get("gradient_accumulation_steps", 1))
    if s2_opt_cnt > 0 and s2_seen > 0:
        s2_eff_str = f"~{round(s2_seen / float(s2_opt_cnt))} (accum={s2_accum_g} groups, micro_bs={s2_micro_bs})"
    else:
        s2_eff_str = f"{mod_ctx.get('s2_eff_batch', 'auto')} (accum={s2_accum_g} groups, micro_bs={s2_micro_bs})"
    s1_supcon = mod_ctx.get("s1_supcon_weight") if mod_ctx.get("s1_supcon_weight") is not None else s1_cfg.get("supcon_weight", 0.0)
    s2_supcon = mod_ctx.get("s2_supcon_weight") if mod_ctx.get("s2_supcon_weight") is not None else s2_cfg.get("supcon_weight", train_cfg.get("supcon_weight", 0.2))
    s1_logit_tau = mod_ctx.get("s1_logit_adjust_tau") if mod_ctx.get("s1_logit_adjust_tau") is not None else s1_cfg.get("logit_adjust_tau", 0.0)

    r2_lines = [
        f"# 02 Model & Feature Geometry Report - `{run_name}`",
        "",
        "## 1. Architecture & Hyperparameter Specification",
        "",
        "| Property | Value |",
        "| :--- | :--- |",
        f"| Backbone | `{mod_ctx.get('backbone_name', train_cfg.get('backbone', 'unknown'))}` (`{mod_ctx.get('backbone_family', train_cfg.get('backbone_family', 'unknown'))}`) |",
        f"| Keep Layers / Tapped Layers | `{mod_ctx.get('keep_layers', train_cfg.get('keep_layers', len(layers)))}` / `{layers}` |",
        f"| Hidden Size / Concat `total_dim` | `{mod_ctx.get('hidden_size', 0)}` / `{feat_geo['total_dim'] or mod_ctx.get('total_dim', 0)}` |",
        f"| Trainable / Total Params | `{tr_params:,}` / `{tot_params:,}` (`{tr_pct:.2f}%`) |",
        f"| LoRA Spec | `r={train_cfg.get('lora_r', 32)}`, `alpha={train_cfg.get('lora_alpha', 64)}`, `dropout={train_cfg.get('lora_dropout', 0.05)}`, targets=`{train_cfg.get('lora_target_modules', [])}` |",
        f"| Precision / Attention / Scaler | `{mod_ctx.get('compute_dtype', 'unknown')}` / FlashAttn-2=`{mod_ctx.get('flash_attn', False)}` / Scaler=`{mod_ctx.get('scaler_type', 'None')}` |",
        f"| Stage 1 Setup | `lr_lora={s1_cfg.get('lr_lora', 1.5e-4)}`, `lr_head={s1_cfg.get('lr_head', 8e-4)}`, `lora_plus={s1_cfg.get('lora_plus_ratio', 2.5)}`, `warmup={s1_cfg.get('warmup_steps', 65)}`, opt_steps=`{s1_opt_cnt}`, eff_bs=`{mod_ctx.get('s1_eff_batch', 'auto')}`, samples_seen=`{s1_seen:,}` |",
        f"| Stage 2 Setup | `lr_lora={s2_cfg.get('lr_lora', 1.2e-5)}`, `lr_head={s2_cfg.get('lr_head', 1.5e-4)}`, `lora_plus={s2_cfg.get('lora_plus_ratio', 2.5)}`, `warmup={s2_cfg.get('warmup_steps', 15)}`, opt_steps=`{s2_opt_cnt}`, eff_bs=`{s2_eff_str}`, samples_seen=`{s2_seen:,}` |",
        f"| Loss Spec | `family_margin={train_cfg.get('family_margin', 0.35)}`, `boost_hard_sisters={train_cfg.get('boost_hard_sisters', True)}`, `label_smoothing={s1_cfg.get('label_smoothing', 0.05)}/{s2_cfg.get('label_smoothing', 0.05)}`, `supcon={s1_supcon}/{s2_supcon}`, `logit_adjust_tau={s1_logit_tau}`, `centered_weight={s2_cfg.get('centered_weight', 0.5)}` |",
        f"| Heads & Post-SWA | `plain_head` + `centered_head`, `5-branch MSD`, `SWA={s2_cfg.get('swa', True)}`, Ridge weights=`plain:{s2_cfg.get('plain_ridge_weight', 0.0)} / centered:{s2_cfg.get('centered_ridge_weight', 0.0)}` |",
        "",
        "## 2. Feature & Normalization Audit (Bench-1800 `Z_eval`)",
        "",
        f"* **Per-Layer LayerNorm:** {'Yes' if mod_ctx.get('per_layer_layernorm', True) else 'No'}",
        f"* **Global L2-Normalized:** {'Yes' if feat_geo['is_global_l2'] else 'No'} (`mean L2 norm = {feat_geo['mean_l2_norm']:.4f}`)",
        f"* **Non-finite (`NaN`/`Inf`) count:** `{feat_geo['non_finite_count']}`",
        f"* **Dead feature dims (`std < 1e-6`):** `{feat_geo['dead_dims']} / {feat_geo['total_dim']}`",
        "",
        "| Layer | Mean | Std | L2 Norm Mean | Outlier % (`>3x IQR`) | Top-64 ANOVA F Mean | Single-Layer Ridge BAcc |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lr_row in feat_geo["layer_rows"]:
        r2_lines.append(
            f"| {lr_row['layer']} | {lr_row['mean']:.4f} | {lr_row['std']:.4f} | {lr_row['l2_norm_mean']:.2f} | "
            f"{lr_row['outlier_pct']:.2f}% | {lr_row['anova_top64_f']:.2f} | {lr_row['ridge_probe_bacc']*100:.2f}% |"
        )
    r2_lines.extend([
        "",
        "## 3. Checkpoint & Fine-Tuned Weight Audit",
        "",
    ])
    if weight_audit:
        wa_checks = weight_audit.get("checks") or {}
        check_rows = [
            ("On-Disk Tensor & Schema", wa_checks.get("tensor_integrity", {})),
            ("LoRA Update Activity (QR-SVD)", wa_checks.get("lora_activity", {})),
            ("Head & LayerNorm Balance", wa_checks.get("head_norm_balance", {})),
            ("Adapter On vs. Off Contribution", wa_checks.get("adapter_contribution", {})),
            ("Disk-Reload Parity", wa_checks.get("reload_parity", {})),
        ]
        r2_lines.extend([
            "| Check | Verdict | Observed Evidence |",
            "| :--- | :---: | :--- |",
        ])
        for label_c, info_c in check_rows:
            st_c = str(info_c.get("status", "WARN"))
            dt_c = str(info_c.get("detail", "-")).replace("|", "/")
            r2_lines.append(f"| **{label_c}** | **{st_c}** | {dt_c} |")
        r2_lines.extend([
            "",
            _format_lora_module_summary(weight_audit.get("lora") or {}),
            "",
            "![Checkpoint & Weight Diagnostics](charts/11_weight_diagnostics.png)",
            "",
        ])
        _plot_weight_diagnostics(charts_dir / "11_weight_diagnostics.png", weight_audit, labels)
    else:
        _save_placeholder_chart(charts_dir / "11_weight_diagnostics.png", "Checkpoint & Fine-Tuned Weight Diagnostics", "Weight audit was not run.")
        r2_lines.extend([
            "*Weight audit was not run for this export.*",
            "",
            "![Checkpoint & Weight Diagnostics](charts/11_weight_diagnostics.png)",
            "",
        ])
    r2_lines.extend([
        "## 4. Feature Geometry Charts",
        "",
        "![Centroid Cosine Similarity](charts/03_centroid_similarity.png)",
        "",
        "![Feature Separation Margin](charts/04_feature_separation.png)",
        "",
        "![Layer Target Signal](charts/05_layer_target_signal.png)",
        "",
    ])
    (reports_dir / "02_model_report.md").write_text("\n".join(r2_lines), encoding="utf-8")

    # ---- Report 3: Evaluations, Calibration & Health Verdicts + Charts 06-10 ----
    health = _evaluate_run_health(telemetry, milestones, mod_ctx)
    m_plain = eval_res.get("plain") or {}
    m_ps = eval_res.get("plain_sinkhorn") or {}
    m_bl = eval_res.get("blend_global_approx") or {}
    m_bs = eval_res.get("blend_global_approx_sinkhorn") or {}
    logits_plain = arrays.get("logits_plain")
    y_arr = np.asarray(y_true, dtype=np.int64) if y_true is not None else np.array([], dtype=np.int64)

    _plot_training_dynamics(charts_dir / "06_training_dynamics.png", telemetry, milestones)

    if logits_plain is not None and len(y_arr) > 0 and len(logits_plain) == len(y_arr):
        logits_arr = np.asarray(logits_plain, dtype=np.float64)
        cal = _fit_temperature_and_calibration(logits_arr, y_arr, n_bins=10)
        preds_plain = logits_arr.argmax(axis=1)
        macro_f1 = float(f1_score(y_arr, preds_plain, average="macro", zero_division=0))
        cm_arr = confusion_matrix(y_arr, preds_plain, labels=list(range(len(labels))))
        _plot_logits_calibration(charts_dir / "07_logits_calibration.png", cal)
        _plot_confusion_matrix_full(charts_dir / "09_confusion_matrix_18x18.png", cm_arr, labels)
        _plot_sister_confusion_zoom(charts_dir / "10_sister_confusion_zoom.png", cm_arr, labels)
    else:
        cal = {"logit_mean": 0.0, "logit_global_std": 0.0, "logit_sample_std": 0.0, "margin_correct": 0.0, "margin_wrong": 0.0, "nll_raw": float(m_plain.get("nll", 0.0)), "t_opt": 1.0, "nll_temp_scaled": float(m_plain.get("nll", 0.0)), "nll_reduction": 0.0, "brier_score": 0.0, "ece": 0.0, "conf_correct": 0.0, "conf_wrong": 0.0}
        cm_arr = np.asarray(m_plain.get("confusion_matrix", np.zeros((len(labels), len(labels)), dtype=np.int64)), dtype=np.int64)
        macro_f1 = 0.0
        _save_placeholder_chart(charts_dir / "07_logits_calibration.png", "Logit Calibration & Margin", "Logits not available.")
        _save_placeholder_chart(charts_dir / "09_confusion_matrix_18x18.png", "18x18 Confusion Matrix", "Predictions not available.")
        _save_placeholder_chart(charts_dir / "10_sister_confusion_zoom.png", "Sister Cluster Confusion", "Predictions not available.")

    per_class_rows: list[dict[str, Any]] = []
    if cm_arr.shape == (len(labels), len(labels)) and cm_arr.sum() > 0:
        for i, cname in enumerate(labels):
            true_n = int(cm_arr[i, :].sum())
            pred_n = int(cm_arr[:, i].sum())
            correct_n = int(cm_arr[i, i])
            prec_i = float(correct_n / pred_n) if pred_n > 0 else 0.0
            rec_i = float(correct_n / true_n) if true_n > 0 else 0.0
            f1_i = (2.0 * prec_i * rec_i / (prec_i + rec_i)) if (prec_i + rec_i) > 0 else 0.0
            top_sinks = sorted(((labels[j], int(cm_arr[i, j])) for j in range(len(labels)) if j != i and cm_arr[i, j] > 0), key=lambda x: -x[1])
            sink_str = f"{top_sinks[0][0]}: {top_sinks[0][1]}" if top_sinks else "None"
            per_class_rows.append({"idx": i, "model": cname, "true": true_n, "preds": pred_n, "correct": correct_n, "bias": float(pred_n / max(true_n, 1)), "precision": prec_i, "recall": rec_i, "f1": f1_i, "top_sink": sink_str})
        _plot_per_class_metrics(charts_dir / "08_per_class_metrics.png", per_class_rows)
        if not macro_f1:
            macro_f1 = float(np.mean([r["f1"] for r in per_class_rows]))
    else:
        _save_placeholder_chart(charts_dir / "08_per_class_metrics.png", "Per-Class Metrics", "Per-class confusion counts not available.")

    sc = health["speed_cost"]
    s1_sc, s2_sc = sc["stage1"], sc["stage2"]
    tot_w = max(sc["total_wall_sec"], 1e-6)
    s2_speed_row = (
        f"| Stage 2 (Grouped Calibration) | {s2_sc['samples_per_sec']:.1f} | {s2_sc['tokens_per_sec']:.0f} | "
        f"{s2_sc['step_sec']:.2f} | {s2_sc['wall_min']:.2f}m | {s2_sc['wall_sec']/tot_w*100:.1f}% |"
        if s2_sc["steps"] > 0
        else f"| Stage 2 (Grouped Calibration) | - | - | - | {s2_sc['wall_min']:.2f}m | {s2_sc['wall_sec']/tot_w*100:.1f}% |"
    )

    r3_lines = [
        f"# 03 Evaluations & Calibration Report - `{run_name}`",
        "",
        "## 1. Run Health Verdict",
        "",
        "| Check | Verdict | Observed Evidence |",
        "| :--- | :---: | :--- |",
        f"| **Convergence** | **{health['convergence']['status']}** | {health['convergence']['detail']} |",
        f"| **Learning Rate** | **{health['learning_rate']['status']}** | {health['learning_rate']['detail']} |",
        f"| **Data Sufficiency** | **{health['data_sufficiency']['status']}** | {health['data_sufficiency']['detail']} |",
        f"| **Training Speed & Cost** | **{sc['status']}** | {sc['detail']} ({sc['rate_label']}) |",
        "",
        "### Per-Stage Speed & Time Breakdown",
        "",
        "| Phase | Samples/sec | Tokens/sec | Sec/Opt Step | Wall Time | Share |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Stage 1 (Pool Training) | {s1_sc['samples_per_sec']:.1f} | {s1_sc['tokens_per_sec']:.0f} | {s1_sc['step_sec']:.2f} | {s1_sc['wall_min']:.2f}m | {s1_sc['wall_sec']/tot_w*100:.1f}% |",
        s2_speed_row,
        f"| Eval / Checkpoint I/O / Overhead | - | - | - | {sc['overhead_min']:.2f}m | {sc['overhead_sec']/tot_w*100:.1f}% |",
        f"| **Total Run** | {sc['mean_samples_per_sec']:.1f} | {sc['mean_tokens_per_sec']:.0f} | {sc['mean_step_sec']:.2f} | {sc['total_wall_min']:.2f}m | 100.0% |",
        "",
        f"*Cost note: Estimated cost (`${sc['est_cost_usd']:.2f}`) uses `{sc['rate_label']}`.*",
        "",
        "## 2. Headline Metrics & Calibration Diagnostics",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Bench Plain BAcc | {float(m_plain.get('bacc', 0.0))*100:.2f}% |",
        f"| Bench Plain + Sinkhorn BAcc | {float(m_ps.get('bacc', 0.0))*100:.2f}% |",
        f"| Bench Blend(GlobalApprox) BAcc | {float(m_bl.get('bacc', 0.0))*100:.2f}% |",
        f"| Bench Blend(GlobalApprox) + Sinkhorn BAcc | {float(m_bs.get('bacc', 0.0))*100:.2f}% |",
        f"| Macro F1 (Plain) | {macro_f1*100:.2f}% |",
        f"| Gemini 4-Class BAcc (Plain) | {float(m_plain.get('gem_within_bacc', 0.0))*100:.2f}% |",
        f"| 3.7 vs 3.8 Sister Acc (Plain) | {float(m_plain.get('sister_37_38_acc', 0.0))*100:.2f}% |",
        f"| Zero-Recall Classes | {len(m_plain.get('zero_recall_classes', []))} |",
        f"| Stage 2 OOF 5-Fold Ridge Sinkhorn BAcc / Ridge Fit Gap | {float(oof_rep.get('oof_sink_bacc', 0.0))*100:.2f}% / {float(oof_rep.get('overfit_gap', 0.0))*100:+.2f}% |",
        "",
    ]
    ms_by_tag = {str(m.get("tag", "")): m for m in milestones}
    s1_end_m = ms_by_tag.get("S1_End_Full")
    s2_fin_m = ms_by_tag.get("S2_Final_Plain")
    if s1_end_m is not None and s2_fin_m is not None:
        dbacc = (float(s2_fin_m.get("bacc", 0.0)) - float(s1_end_m.get("bacc", 0.0))) * 100.0
        dnll = float(s2_fin_m.get("nll", 0.0)) - float(s1_end_m.get("nll", 0.0))
        dgem = (float(s2_fin_m.get("gem_within_bacc", 0.0)) - float(s1_end_m.get("gem_within_bacc", 0.0))) * 100.0
        dsis = (float(s2_fin_m.get("sister_37_38_acc", 0.0)) - float(s1_end_m.get("sister_37_38_acc", 0.0))) * 100.0
        r3_lines.extend([
            (
                f"* **Stage 1 End vs. Stage 2 Final Delta (`S1_End_Full` -> `S2_Final_Plain`):** "
                f"BAcc `{float(s1_end_m.get('bacc', 0.0))*100:.2f}% -> {float(s2_fin_m.get('bacc', 0.0))*100:.2f}%` (`{dbacc:+.2f}%`), "
                f"NLL `{float(s1_end_m.get('nll', 0.0)):.4f} -> {float(s2_fin_m.get('nll', 0.0)):.4f}` (`{dnll:+.4f}`), "
                f"Gem4 `{float(s1_end_m.get('gem_within_bacc', 0.0))*100:.2f}% -> {float(s2_fin_m.get('gem_within_bacc', 0.0))*100:.2f}%` (`{dgem:+.2f}%`), "
                f"3.7v3.8 `{float(s1_end_m.get('sister_37_38_acc', 0.0))*100:.2f}% -> {float(s2_fin_m.get('sister_37_38_acc', 0.0))*100:.2f}%` (`{dsis:+.2f}%`)"
            ),
            "",
        ])
    r3_lines.extend([
        "### Logits & Probability Calibration",
        "",
        f"* **Logit Stats:** mean=`{cal['logit_mean']:.4f}`, global std=`{cal['logit_global_std']:.4f}`, per-sample std=`{cal['logit_sample_std']:.4f}`",
        f"* **Top1-Top2 Logit Margin:** correct=`{cal['margin_correct']:.4f}` vs. wrong=`{cal['margin_wrong']:.4f}`",
        f"* **Loss & Calibration:** Raw NLL=`{cal['nll_raw']:.4f}` -> Temp-Scaled NLL=`{cal['nll_temp_scaled']:.4f}` ($T^*={cal['t_opt']:.3f}$, reduction=`{cal['nll_reduction']:+.4f}`), Brier=`{cal['brier_score']:.4f}`, ECE(10-bin)=`{cal['ece']:.4f}`",
        f"* **Mean Confidence:** correct=`{cal['conf_correct']*100:.2f}%` vs. incorrect=`{cal['conf_wrong']*100:.2f}%`",
        "",
        "## 3. Complete 18-Class Evaluation Table (Plain Head)",
        "",
        "| # | Class | True N | Pred N | Pred Bias | Precision | Recall | F1 | Top Confusion Sink |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for r in per_class_rows:
        r3_lines.append(
            f"| {r['idx']} | `{r['model']}` | {r['true']} | {r['preds']} | {r['bias']:.2f}x | "
            f"{r['precision']*100:.1f}% | {r['recall']*100:.1f}% | {r['f1']*100:.1f}% | {r['top_sink']} |"
        )
    r3_lines.extend([
        "",
        "## 4. Diagnostic Charts",
        "",
        "![Training Dynamics](charts/06_training_dynamics.png)",
        "",
        "![Logits Calibration](charts/07_logits_calibration.png)",
        "",
        "![Per-Class Metrics](charts/08_per_class_metrics.png)",
        "",
        "![18x18 Confusion Matrix](charts/09_confusion_matrix_18x18.png)",
        "",
        "![Sister Cluster Confusion Zoom](charts/10_sister_confusion_zoom.png)",
        "",
    ])
    (reports_dir / "03_evaluations_report.md").write_text("\n".join(r3_lines), encoding="utf-8")

    summary_payload = {
        "run_name": run_name,
        "output_dir": str(out_p),
        "zero_leak_verified": zero_leak_ok,
        "retained_pool_rows": int(audit_rep.get("retained_pool_rows", sum(pool_counts.values()))),
        "scheduled_samples": int(sum(sched_counts.values())),
        "stage2_samples": int(data_ctx.get("stage2_samples", sum(s2_counts.values()))),
        "truncation_pct": trunc_pct,
        "feature_audit": {
            "total_dim": feat_geo["total_dim"],
            "mean_l2_norm": feat_geo["mean_l2_norm"],
            "is_global_l2": feat_geo["is_global_l2"],
            "non_finite_count": feat_geo["non_finite_count"],
            "dead_dims": feat_geo["dead_dims"],
            "layers": feat_geo["layer_rows"],
            "separation_rows": feat_geo["separation_rows"],
            "separation_n_splits": feat_geo.get("separation_n_splits", 0),
        },
        "health": health,
        "headline": {
            "plain_bacc": float(m_plain.get("bacc", 0.0)),
            "plain_sinkhorn_bacc": float(m_ps.get("bacc", 0.0)),
            "blend_bacc": float(m_bl.get("bacc", 0.0)),
            "blend_sinkhorn_bacc": float(m_bs.get("bacc", 0.0)),
            "macro_f1": macro_f1,
            "gem4_bacc": float(m_plain.get("gem_within_bacc", 0.0)),
            "sister_37_38_acc": float(m_plain.get("sister_37_38_acc", 0.0)),
            "zero_recall_count": len(m_plain.get("zero_recall_classes", [])),
            "oof_sinkhorn_bacc": float(oof_rep.get("oof_sink_bacc", 0.0)),
            "oof_overfit_gap": float(oof_rep.get("overfit_gap", 0.0)),
        },
        "calibration": {
            k: v
            for k, v in cal.items()
            if k not in ("margins_correct_arr", "margins_wrong_arr")
        },
        "per_class": per_class_rows,
        "milestones": milestones,
        "weight_audit": weight_audit,
    }
    (reports_dir / "report_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return reports_dir
