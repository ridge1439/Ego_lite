"""Observation and RNG state for each independent simulator stream."""
from collections import deque
from dataclasses import dataclass

import torch

from .vision import _normalized_to_uint8, _uint8_to_normalized


@dataclass
class Episode:
    frames: deque
    anchor: torch.Tensor | None = None
    latest_image: torch.Tensor | None = None
    step: int = -1
    replans: int = 0

    def append(self, image):
        frame = _normalized_to_uint8(image)
        if self.anchor is None:
            self.anchor = frame
        self.step += 1
        self.frames.append((self.step, frame))

    def sample(self, offsets):
        # The anchor survives eviction of step zero from the rolling window.
        by_step = dict(self.frames)
        steps = [0]
        frames = [self.anchor]
        for offset in offsets:
            requested = self.step + offset
            if requested <= 0:
                selected = 0
            elif requested in by_step:
                selected = requested
            else:
                selected = next((n for n in reversed(by_step) if n <= requested), 0)
            steps.append(selected)
            frames.append(by_step[selected] if selected else self.anchor)
        return steps, frames


class EpisodeHistory:
    def __init__(self, capacity):
        self.capacity = capacity
        self.episodes: dict[int, Episode] = {}

    def _episode(self, env_idx):
        key = int(env_idx)
        if key not in self.episodes:
            self.episodes[key] = Episode(deque(maxlen=self.capacity))
        return self.episodes[key]

    def latest(self, env_idx):
        episode = self.episodes.get(int(env_idx))
        return episode.latest_image if episode else None

    def recorded_step(self, env_idx):
        episode = self.episodes.get(int(env_idx))
        return episode.step if episode and episode.step >= 0 else None

    def observe(self, env_idx, image, record):
        episode = self._episode(env_idx)
        episode.latest_image = image
        if record:
            episode.append(image)

    def record(self, env_idx, image):
        self._episode(env_idx).append(image)

    def condition(self, env_idx, image, count, stride):
        episode = self._episode(env_idx)
        if not episode.frames:
            episode.append(image)
        offsets = [-(count - 1 - i) * stride for i in range(count)]
        steps, frames = episode.sample(offsets)
        condition = _uint8_to_normalized(frames).unsqueeze(0)
        condition = condition.to(device=image.device, dtype=image.dtype)
        return condition.contiguous(), {
            "enabled": True, "env_idx": int(env_idx), "current_step": episode.step,
            "requested_offsets": offsets, "selected_steps": steps, "rgb_frames": len(frames),
            "latent_frames": (len(frames) - 1) // 4 + 1, "stride_native_steps": stride,
        }

    def next_seeds(self, env_idx, base, video_offset):
        episode = self._episode(env_idx)
        index = episode.replans
        episode.replans += 1
        if base is None:
            return None, None
        action = int(base + index)
        return action, int(action + video_offset)

    def clear(self):
        self.episodes.clear()

    def discard(self, env_idx):
        self.episodes.pop(int(env_idx), None)
