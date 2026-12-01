"""Resolve deployment options for direct framework and launcher invocations."""
import os
from pathlib import Path
from typing import Any

from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value.strip().lower() in {"", "none", "null"}


def model_options(overrides, policy_dir):
    cfg = dict(overrides)
    if _is_none_like(cfg.get("ckpt_name")):
        cfg["ckpt_name"] = "Ego-lite"
    for key in ("checkpoint_path", "ckpt_setting", "video_checkpoint_path", "dataset_stats_path", "wan_model_dir"):
        if _is_none_like(cfg.get(key)):
            cfg.pop(key, None)
    weights = Path(os.environ.get("EGO_LITE_WEIGHTS_DIR") or policy_dir / "weights").expanduser().resolve()
    if not (cfg.get("checkpoint_path") or cfg.get("ckpt_setting")) and os.getenv("EGO_LITE_BUNDLE"):
        cfg["checkpoint_path"] = os.environ["EGO_LITE_BUNDLE"]
    for key in ("checkpoint_path", "ckpt_setting"):
        if key in cfg:
            path = policy_dir / Path(cfg[key]).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Explicit {key} does not exist: {path}")
    bundle = resolve_checkpoint_root(cfg, weights, policy_dir=policy_dir,
                                     explicit_keys=("checkpoint_path", "ckpt_setting"))
    if bundle.is_file():
        cfg["checkpoint_path"] = str(bundle)
        bundle = bundle.parent
    elif "checkpoint_path" in cfg:
        cfg["checkpoint_path"] = str(bundle / "action.pt")
    defaults = {"checkpoint_path": bundle / "action.pt", "video_checkpoint_path": bundle / "video.pt",
                "dataset_stats_path": bundle / "dataset_stats.json",
                "wan_model_dir": os.getenv("EGO_LITE_WAN_ROOT") or weights / "Wan2.1-I2V-14B-480P"}
    for key, default in defaults.items():
        cfg[key] = str((policy_dir / Path(cfg.get(key, default)).expanduser()).resolve())
    for key, expected in (("history_stride", 25), ("video_seed_offset", 1000003), ("action_horizon", 36)):
        if int(cfg.get(key, expected)) != expected:
            raise ValueError(f"Ego_lite requires {key}={expected}")
    if cfg.get("action_type") != "ee" or cfg.get("deployment_adapter", "robodojo_ee16") != "robodojo_ee16":
        raise ValueError("Ego_lite expects RoboDojo EE16 actions")
    if cfg.get("env_cfg_type") != "arx_x5" or cfg.get("eval_batch", False):
        raise ValueError("Ego_lite supports arx_x5 with eval_batch=false")
    return cfg
