"""Compose the three native-resolution views and store compact RGB history."""
from typing import Any, Optional

import numpy as np
import torch
import torchvision.transforms.functional as transforms_F

ROBODOJO_TSHAPE_VIDEO_SIZE = (240, 416)
ROBODOJO_HORIZONTAL_VIDEO_SIZE = (240, 960)
ROBODOJO_HORIZONTAL_PER_CAMERA_SIZE = (240, 320)


def _normalized_to_uint8(image: torch.Tensor) -> torch.Tensor:
    """Keep one composed RGB frame compactly in the CPU history buffer."""
    frame = image.detach().float().cpu()
    if frame.ndim == 4:
        if frame.shape[0] != 1:
            raise ValueError(f"Expected one image batch, got {tuple(image.shape)}")
        frame = frame[0]
    if frame.ndim != 3 or frame.shape[0] != 3:
        raise ValueError(f"Expected normalized [3,H,W], got {tuple(image.shape)}")
    return frame.clamp(-1, 1).add(1.0).mul(127.5).round().to(torch.uint8).contiguous()


def _uint8_to_normalized(frames: list[torch.Tensor]) -> torch.Tensor:
    """Stack compact CPU RGB frames into normalized ``[3,T,H,W]`` form."""
    if not frames:
        raise ValueError("Cannot build a history condition from no frames.")
    stacked = torch.stack(frames, dim=1).to(torch.float32)
    return stacked.div(255.0).mul(2.0).sub(1.0)


def _as_uint8_hwc(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f"RoboDojo RGB view must be HWC, got {array.shape}")
    if array.shape[0] in {1, 3} and array.shape[-1] not in {1, 3, 4}:
        array = np.transpose(array, (1, 2, 0))
    if array.shape[-1] < 3:
        raise ValueError(f"RoboDojo RGB view needs three channels, got {array.shape}")
    array = array[..., :3]
    if np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(array)) <= 1.5 else 1.0
        array = np.clip(array * scale, 0, 255).astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def compose_training_condition(
    head: Any,
    left_wrist: Any,
    right_wrist: Any,
    *,
    layout: str = "robodojo_tshape",
    video_size: tuple[int, int] = ROBODOJO_TSHAPE_VIDEO_SIZE,
    per_camera_video_size: Optional[tuple[int, int]] = None,
) -> torch.Tensor:
    """Reproduce the checkpoint's camera composition and normalization."""
    views = []
    for image in (head, left_wrist, right_wrist):
        tensor = torch.from_numpy(np.array(_as_uint8_hwc(image), copy=True))
        views.append(tensor.permute(2, 0, 1).to(torch.float32).div_(255.0))
    layout = str(layout).strip().lower()
    target_size = tuple((int(value) for value in video_size))
    if layout == "horizontal":
        camera_size = tuple(
            (int(value) for value in per_camera_video_size or ROBODOJO_HORIZONTAL_PER_CAMERA_SIZE)
        )
        resized_views = [
            transforms_F.resize(
                view,
                size=list(camera_size),
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            for view in views
        ]
        condition = torch.cat(resized_views, dim=2)
        if tuple(condition.shape[-2:]) != target_size:
            condition = transforms_F.resize(
                condition,
                size=list(target_size),
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
    elif layout == "robodojo_tshape":
        if target_size != ROBODOJO_TSHAPE_VIDEO_SIZE:
            raise ValueError(
                f"RoboDojo T-shape deployment requires video_size={ROBODOJO_TSHAPE_VIDEO_SIZE}, got {target_size}."
            )
        head_tensor = transforms_F.resize(
            views[0],
            size=[480, 640],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        left_tensor = transforms_F.resize(
            views[1],
            size=[240, 240],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        right_tensor = transforms_F.resize(
            views[2],
            size=[240, 240],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        raw_layout = torch.cat([head_tensor, torch.cat([left_tensor, right_tensor], dim=1)], dim=2)
        condition = transforms_F.resize(
            raw_layout,
            size=list(target_size),
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
    else:
        raise ValueError(f"Unsupported RoboDojo camera layout: {layout!r}.")
    return condition.mul(2.0).sub(1.0).unsqueeze(0).contiguous()
