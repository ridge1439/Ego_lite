"""Rebuild the checkpoint-defined network and EE16 processor on the requested devices."""
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from .checkpoint_compat import action_config, validate_video_checkpoint
from .datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

def _model_dtype(value: Any) -> torch.dtype:
    key = str(value or "bf16").strip().lower()
    if key == "bf16":
        return torch.bfloat16
    if key == "fp16":
        return torch.float16
    if key in {"no", "fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported mixed precision: {value!r}")


def _parse_inference_device_map(value: Any) -> Optional[dict[str, Any]]:
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return None
    if str(value).strip().lower() == "balanced":
        if torch.cuda.device_count() < 4:
            raise ValueError(
                "The balanced inference map requires four visible GPUs: "
                "auxiliary, two Video shards, and Action."
            )
        return {
            "auxiliary_device": "cuda:0",
            "video_devices": ["cuda:1", "cuda:2"],
            "action_device": "cuda:3",
        }
    if isinstance(value, Mapping):
        parsed = dict(value)
    else:
        parsed = {}
        for item in str(value).split(";"):
            if "=" not in item:
                raise ValueError(
                    "Inference device map must be 'balanced' or "
                    "'auxiliary=cuda:0;video=cuda:1,cuda:2;action=cuda:3'."
                )
            key, raw = item.split("=", 1)
            parsed[key.strip()] = raw.strip()
    auxiliary = parsed.get("auxiliary", parsed.get("auxiliary_device"))
    video = parsed.get("video", parsed.get("video_devices"))
    action = parsed.get("action", parsed.get("action_device"))
    if isinstance(video, str):
        video = [item.strip() for item in video.split(",") if item.strip()]
    elif video is not None:
        video = list(video)
    if not auxiliary or not video or not action:
        raise ValueError(
            "Inference device map requires auxiliary, video, and action devices."
        )
    return {
        "auxiliary_device": str(auxiliary),
        "video_devices": [str(item) for item in video],
        "action_device": str(action),
    }



def load_components(checkpoint_path, wan_model_dir, dataset_stats_path, video_checkpoint_path,
                    device, mixed_precision, inference_device_map):
    checkpoint_path = Path(checkpoint_path).resolve()
    payload = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True)
    cfg = OmegaConf.create(action_config(payload))
    data = cfg.data.train
    if (
        int(cfg.model.action_dit_config.hidden_dim),
        int(data.processor.action_output_dim),
        int(data.processor.proprio_output_dim),
    ) != (1024, 16, 16):
        raise ValueError("Expected Action2B / EE16 architecture")
    if list(data.video_size) != [240, 416] or data.video_resize_mode != "direct":
        raise ValueError("Expected direct 240x416 T-shape preprocessing")
    if (data.condition_history_frames, data.condition_history_stride) != (
        8,
        25,
    ):
        raise ValueError("Expected history8/stride25")
    action_horizon = data.action_horizon
    if type(action_horizon) is not int or action_horizon < 1:
        raise ValueError("Checkpoint action_horizon must be a positive integer")
    if not data.condition_include_episode_first or not data.condition_history_target_prefix:
        raise ValueError("Episode anchor and history prefix are required")
    video_path = Path(video_checkpoint_path or payload["video_checkpoint"]["path"])
    if not video_path.is_absolute():
        video_path = checkpoint_path.parent / video_path
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    video_meta = torch.load(video_path, map_location="cpu", mmap=True, weights_only=True)
    validate_video_checkpoint(payload, video_meta, video_path)
    del video_meta
    model_cfg = cfg.model
    model_cfg._target_ = "ego_lite.factory.build_world_action_model"
    model_cfg.model_id = str(Path(wan_model_dir).resolve())
    model_cfg.tokenizer_model_id = str(Path(model_cfg.model_id) / "google/umt5-xxl")
    model_cfg.dit_checkpoint_path = str(video_path.resolve())
    model_cfg.action_dit_pretrained_path = None
    # Training resume restores the full model later; deployment does not.
    model_cfg.skip_dit_load_from_pretrain = False
    model_cfg.load_text_encoder = True
    model_cfg.action_only_first_frame_fast_path = False
    model_cfg.video_dit_config.use_gradient_checkpointing = False
    model_cfg.action_dit_config.use_gradient_checkpointing = False
    parsed_device_map = _parse_inference_device_map(inference_device_map)
    load_device = "cpu" if parsed_device_map is not None else device
    model = instantiate(
        model_cfg,
        model_dtype=_model_dtype(mixed_precision),
        device=load_device,
    )
    model_paths = getattr(model, "model_paths", None)
    if isinstance(model_paths, dict):
        print(f"[Ego_lite] VIDEO_DIT_SOURCE={model_paths.get('video_dit')}", flush=True)
    model.action_expert.load_state_dict(payload["action_expert"], strict=True)
    model.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
    if parsed_device_map is not None:
        model.configure_inference_devices(**parsed_device_map)
    model = model.eval()
    processor = instantiate(data.processor).eval()
    stats = (
        Path(dataset_stats_path)
        if dataset_stats_path
        else checkpoint_path.parent / "dataset_stats.json"
    )
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats)))
    return model, processor, action_horizon
