"""Unified profile-based config loader, CLI override parser, and snapshot utilities."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from ..config import LABELS

ATOMIC_REPLACE_KEYS: frozenset[str] = frozenset({"class_quotas", "class_weights"})
NON_SERIALIZABLE_KEYS: frozenset[str] = frozenset(
    {"mock_backbone", "mock_tokenizer", "checkpoints_volume", "step_callback"}
)
_GPU_ALIASES: dict[str, str] = {
    "h100": "H100",
    "h200": "H200",
    "b200": "B200",
    "a100": "A100-80GB",
    "a100-80gb": "A100-80GB",
    "a100-40gb": "A100-40GB",
    "a10g": "A10G",
    "a10": "A10G",
    "l40s": "L40S",
    "l4": "L4",
    "t4": "T4",
}
_MULTI_GPU_RE = re.compile(r"^(\d+)x([a-z0-9_-]+)$")


def _strip_replace_marker(obj: Any) -> Any:
    """Recursively deep-copies dicts/lists while stripping `_replace_` markers."""
    if isinstance(obj, dict):
        return {k: _strip_replace_marker(v) for k, v in obj.items() if k != "_replace_"}
    if isinstance(obj, list):
        return [_strip_replace_marker(v) for v in obj]
    return copy.deepcopy(obj)


def deep_merge_config(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Recursively merges `patch` onto a copy of `base`, honoring atomic map replacements."""
    if patch.get("_replace_") is True:
        return _strip_replace_marker(patch)

    merged = _strip_replace_marker(base)
    for key, val in patch.items():
        if key == "_replace_":
            continue
        if key in ATOMIC_REPLACE_KEYS and isinstance(val, dict):
            merged[key] = _strip_replace_marker(val)
        elif isinstance(val, dict) and val.get("_replace_") is True:
            merged[key] = _strip_replace_marker(val)
        elif isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_config(merged[key], val)
        else:
            merged[key] = _strip_replace_marker(val)
    return merged


def apply_dot_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Applies `key.subkey=val` CLI overrides parsed via JSON with raw-string fallback."""
    out = copy.deepcopy(cfg)
    if not overrides:
        return out

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Malformed override {item!r}: expected 'key=value' format.")
        raw_key, raw_val = item.split("=", 1)
        parts = [p.strip() for p in raw_key.split(".")]
        if not raw_key.strip() or any(not p for p in parts):
            raise ValueError(f"Malformed override key in {item!r}.")

        raw_val_s = raw_val.strip()
        try:
            parsed: Any = json.loads(raw_val_s)
        except json.JSONDecodeError:
            parsed = raw_val_s

        cursor = out
        assigned = False
        for idx, part in enumerate(parts[:-1]):
            existing = cursor.get(part)
            if existing is None:
                cursor[part] = {}
            elif not isinstance(existing, dict):
                raise ValueError(f"Cannot set override {raw_key!r}: {part!r} is not a mapping.")
            cursor = cursor[part]
            if part in ATOMIC_REPLACE_KEYS:
                cursor[".".join(parts[idx + 1 :])] = parsed
                assigned = True
                break
        if not assigned:
            cursor[parts[-1]] = parsed
    return out


def validate_training_config(cfg: dict[str, Any]) -> None:
    """Validates `stage1.class_quotas`/`max_samples` and `hardware` schema fail-fast."""
    stage1 = cfg.get("stage1")
    if isinstance(stage1, dict) and stage1.get("class_quotas") is not None:
        quotas = stage1["class_quotas"]
        if not isinstance(quotas, dict):
            raise ValueError("stage1.class_quotas must be a mapping.")
        unknown = [k for k in quotas if k not in LABELS]
        if unknown:
            raise ValueError(f"Unknown class labels in stage1.class_quotas: {unknown}")
        total_q = 0
        for cls_name, q_val in quotas.items():
            if isinstance(q_val, bool) or not isinstance(q_val, int) or q_val < 0:
                raise ValueError(f"Invalid quota for {cls_name!r}: expected non-negative int, got {q_val!r}")
            total_q += q_val
        if total_q <= 0:
            raise ValueError("stage1.class_quotas sum must be > 0.")
        if stage1.get("max_samples") is not None:
            max_samples = int(stage1["max_samples"])
            if total_q != max_samples:
                raise ValueError(
                    f"stage1.class_quotas sum ({total_q}) != stage1.max_samples ({max_samples})."
                )

    hw = cfg.get("hardware")
    if hw is not None:
        if not isinstance(hw, dict):
            raise ValueError("hardware must be a mapping.")
        if "gpu" in hw and hw["gpu"] is not None:
            if not isinstance(hw["gpu"], str) or not hw["gpu"].strip():
                raise ValueError(f"hardware.gpu must be a non-empty string when set, got {hw['gpu']!r}")
        for num_key in ("cpu", "memory_mb", "memory", "timeout_sec", "timeout"):
            if num_key in hw and hw[num_key] is not None:
                val = hw[num_key]
                if num_key in ("cpu", "memory_mb", "memory") and isinstance(val, (list, tuple)):
                    if len(val) != 2 or any(
                        isinstance(x, bool) or not isinstance(x, (int, float)) or float(x) <= 0.0 for x in val
                    ):
                        raise ValueError(f"hardware.{num_key} sequence must have 2 positive numbers, got {val!r}")
                elif isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) <= 0.0:
                    raise ValueError(f"hardware.{num_key} must be > 0 when set, got {val!r}")
        if "num_workers" in hw and hw["num_workers"] is not None:
            nw = hw["num_workers"]
            if isinstance(nw, bool) or not isinstance(nw, int) or nw < 0:
                raise ValueError(f"hardware.num_workers must be >= 0 int when set, got {nw!r}")
        if "gradient_checkpointing" in hw and hw["gradient_checkpointing"] is not None:
            if not isinstance(hw["gradient_checkpointing"], bool):
                raise ValueError(f"hardware.gradient_checkpointing must be a bool, got {hw['gradient_checkpointing']!r}")
        if "bf16" in hw and hw["bf16"] is not None:
            if not isinstance(hw["bf16"], bool) and hw["bf16"] != "auto":
                raise ValueError(f"hardware.bf16 must be bool or 'auto', got {hw['bf16']!r}")


def _resolve_config_file(config_path: str | Path) -> Path:
    """Resolves config path locally, under `/root` (Modal), or relative to repository root."""
    cand = Path(config_path)
    if cand.exists():
        return cand
    if not cand.is_absolute():
        for root in (Path("/root"), Path(__file__).resolve().parents[3]):
            alt = root / cand
            if alt.exists():
                return alt
    raise FileNotFoundError(f"Config file not found: {config_path}")


def load_training_config(
    config_path: str | Path,
    *,
    profile: str | None = None,
    overrides: list[str] | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Loads a flat or profiled JSON config, merges `profile` + `overrides`, and validates it."""
    resolved_path = _resolve_config_file(config_path)
    raw = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a JSON object: {resolved_path}")

    if "profiles" in raw and raw["profiles"] is not None:
        profiles = raw["profiles"]
        if not isinstance(profiles, dict):
            raise ValueError(f"'profiles' in {resolved_path} must be a mapping.")
        active_profile = profile or raw.get("default_profile")
        available = sorted(profiles.keys())
        if not active_profile or active_profile not in profiles:
            raise ValueError(
                f"Invalid or missing profile {active_profile!r} for {resolved_path}. "
                f"Available profiles: {available}"
            )
        base = {k: v for k, v in raw.items() if k not in ("profiles", "default_profile")}
        cfg = deep_merge_config(base, profiles[active_profile])
        cfg["active_profile"] = active_profile
    else:
        if profile is not None:
            raise ValueError(
                f"Profile {profile!r} requested, but {resolved_path} does not define 'profiles'."
            )
        cfg = copy.deepcopy(raw)

    override_keys = {item.split("=", 1)[0].strip() for item in (overrides or []) if "=" in item}
    cfg = apply_dot_overrides(cfg, overrides)
    hw_post = cfg.get("hardware")
    if isinstance(hw_post, dict):
        if hw_post.get("gradient_checkpointing") is not None and "gradient_checkpointing" not in override_keys:
            cfg["gradient_checkpointing"] = bool(hw_post["gradient_checkpointing"])
        if (
            hw_post.get("num_workers") is not None
            and isinstance(cfg.get("stage1"), dict)
            and "stage1.num_workers" not in override_keys
        ):
            cfg["stage1"]["num_workers"] = int(hw_post["num_workers"])
        if "bf16" not in override_keys and "bf16" in hw_post and hw_post["bf16"] is not None:
            if isinstance(hw_post["bf16"], bool):
                cfg["bf16"] = hw_post["bf16"]
            elif hw_post["bf16"] == "auto":
                cfg.pop("bf16", None)
    if validate:
        validate_training_config(cfg)
    return cfg


def extract_modal_hardware_options(cfg: dict[str, Any], cli_gpu: str | None = None) -> dict[str, Any]:
    """Maps `hardware` config fields and optional CLI GPU override to Modal `.with_options(...)` kwargs."""
    hw = cfg.get("hardware") or {}
    if not isinstance(hw, dict):
        raise ValueError("hardware must be a mapping.")
    opts: dict[str, Any] = {}

    if cli_gpu is not None:
        raw_gpu: Any = cli_gpu
    elif "gpu" in hw:
        raw_gpu = hw.get("gpu")
    else:
        raw_gpu = None

    if raw_gpu is not None:
        if not isinstance(raw_gpu, str) or not raw_gpu.strip():
            raise ValueError(f"hardware.gpu must be a non-empty string, got {raw_gpu!r}")
        gpu_s = raw_gpu.strip()
        gpu_l = gpu_s.lower()
        multi_m = _MULTI_GPU_RE.match(gpu_l)
        if gpu_l in _GPU_ALIASES:
            opts["gpu"] = _GPU_ALIASES[gpu_l]
        elif multi_m:
            base_g = _GPU_ALIASES.get(multi_m.group(2), multi_m.group(2).upper())
            opts["gpu"] = f"{base_g}:{multi_m.group(1)}"
        else:
            opts["gpu"] = gpu_s

    cpu_val = hw.get("cpu")
    if cpu_val is not None:
        if isinstance(cpu_val, (list, tuple)):
            if len(cpu_val) != 2:
                raise ValueError(f"hardware.cpu list must have 2 elements, got {cpu_val!r}")
            opts["cpu"] = (float(cpu_val[0]), float(cpu_val[1]))
        else:
            opts["cpu"] = float(cpu_val)

    mem_val = hw.get("memory_mb") if ("memory_mb" in hw and hw["memory_mb"] is not None) else hw.get("memory")
    if mem_val is not None:
        if isinstance(mem_val, (list, tuple)):
            if len(mem_val) != 2:
                raise ValueError(f"hardware.memory_mb/memory list must have 2 elements, got {mem_val!r}")
            opts["memory"] = (int(mem_val[0]), int(mem_val[1]))
        else:
            opts["memory"] = int(mem_val)

    to_val = hw.get("timeout_sec") if ("timeout_sec" in hw and hw["timeout_sec"] is not None) else hw.get("timeout")
    if to_val is not None:
        opts["timeout"] = int(to_val)

    if hw.get("region") is not None:
        opts["region"] = hw["region"]
    if hw.get("cloud") is not None:
        opts["cloud"] = hw["cloud"]
    return opts


def serialize_resolved_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Returns a JSON-serializable copy of `cfg`, stripping runtime objects and mocks."""
    def _clean(obj: Any) -> tuple[bool, Any]:
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return True, obj
        if isinstance(obj, Path):
            return True, str(obj)
        if isinstance(obj, dict):
            d_out: dict[str, Any] = {}
            for k, v in obj.items():
                if str(k) in NON_SERIALIZABLE_KEYS:
                    continue
                ok, cv = _clean(v)
                if ok:
                    d_out[str(k)] = cv
            return True, d_out
        if isinstance(obj, (list, tuple)):
            l_out: list[Any] = []
            for item in obj:
                ok, ci = _clean(item)
                if ok:
                    l_out.append(ci)
            return True, l_out
        try:
            json.dumps(obj)
            return True, obj
        except (TypeError, ValueError):
            return False, None

    _, cleaned = _clean(cfg)
    return cleaned if isinstance(cleaned, dict) else {}


def write_resolved_config(cfg: dict[str, Any], out_dir: Path | str) -> None:
    """Persists `resolved_config.json` to both `<out_dir>/` and `<out_dir>/reports/`."""
    payload = json.dumps(serialize_resolved_config(cfg), indent=2) + "\n"
    root = Path(out_dir)
    for target in (root / "resolved_config.json", root / "reports" / "resolved_config.json"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload, encoding="utf-8")
