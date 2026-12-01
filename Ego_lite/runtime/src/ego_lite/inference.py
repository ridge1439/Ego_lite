"""Observation-conditioned rollout using a paired video and action checkpoint."""
from typing import Any, Dict

import numpy as np
import torch

from .data import DEFAULT_PROMPT
from .history import EpisodeHistory
from .loading import load_components
from .vision import compose_training_condition


class EgoLitePolicy:
    def __init__(
        self,
        checkpoint_path,
        wan_model_dir,
        dataset_stats_path=None,
        video_checkpoint_path=None,
        device="cuda",
        mixed_precision="bf16",
        num_inference_steps=10,
        sigma_shift=1.0,
        seed=1,
        replan_steps=24,
        inference_device_map=None,
    ):
        self.model, self.processor, action_horizon = load_components(
            checkpoint_path, wan_model_dir, dataset_stats_path, video_checkpoint_path,
            device, mixed_precision, inference_device_map,
        )
        self.action_dim = self.proprio_dim = self.output_action_dim = 16
        self.action_representation = "absolute_dual_arm_ee_pose_qwxyz_plus_gripper"
        self.action_horizon = action_horizon
        self.replan_steps = int(replan_steps)
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = float(sigma_shift)
        if (
            not 1 <= self.replan_steps <= self.action_horizon
            or self.num_inference_steps < 1
            or self.sigma_shift <= 0
        ):
            raise ValueError("Invalid inference horizon/steps/shift")
        self.base_seed = int(seed)
        self.video_seed_offset = 1000003
        self.text_cfg_scale = 1.0
        self.negative_prompt = ""
        self.rand_device = "cpu"
        self.tiled = False
        self.video_size = (240, 416)
        self.visual_layout = "robodojo_tshape"
        self.per_camera_video_size = None
        self.num_video_frames = 17
        self.history_condition_frames = 8
        self.history_stride = 25
        self.history_include_episode_first = True
        self.history_buffer_size = 177
        self.visual_planning_output_root = None
        self.visual_planning_full_steps = 10
        self.history = EpisodeHistory(self.history_buffer_size)
        self._request_context = {}

    def set_request_context(self, context: Dict[str, Any]) -> None:
        self._request_context = dict(context or {})

    def _compose_observation_image(self, observation: Dict[str, Any]) -> torch.Tensor:
        images = observation["observation"]
        return compose_training_condition(
            images["head_camera"]["rgb"],
            images["left_camera"]["rgb"],
            images["right_camera"]["rgb"],
            layout=self.visual_layout,
            video_size=self.video_size,
            per_camera_video_size=self.per_camera_video_size,
        ).to(device=self.model.device, dtype=self.model.torch_dtype)

    def observe(self, observation: Dict[str, Any]) -> None:
        """Consume one native simulator observation for history conditioning.

        The official RoboDojo client calls ``update_obs`` for every action
        inside a returned chunk.  Recording here, rather than only when a new
        chunk is requested, preserves the native 25-Hz history timeline.
        """
        env_idx = int(observation.get("env_idx", 0))
        image = self._compose_observation_image(observation)
        self.history.observe(env_idx, image, self.history_condition_frames > 0)

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.output_action_dim,):
            raise ValueError(
                f"Expected RoboDojo state [{self.output_action_dim}], got {state.shape}."
            )
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected one merged state key.")
        key = state_meta[0]["key"]
        batch = {"state": {key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
        batch = self.processor.action_state_transform(batch)
        batch = self.processor.normalizer.forward(batch)
        return batch["state"][key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        key = self.processor.shape_meta["action"][0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][key]
        return normalizer.backward(action.float().cpu()).numpy()

    def _infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        env_idx = int(observation.get("env_idx", 0))
        image = self.history.latest(env_idx)
        if image is None:
            image = self._compose_observation_image(observation)
            if self.history_condition_frames > 0:
                self.history.record(env_idx, image)
        history_condition = None
        if self.history_condition_frames > 0:
            (history_condition, _) = self.history.condition(
                env_idx, image, self.history_condition_frames, self.history_stride
            )
        proprio = self._normalize_state(state)
        (action_seed, video_seed) = self.history.next_seeds(env_idx, self.base_seed, self.video_seed_offset)
        capture_visual_plan = self.visual_planning_output_root is not None
        infer_kwargs = {
            "prompt": DEFAULT_PROMPT.format(task=instruction),
            "input_image": image,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": action_seed,
            "video_seed": video_seed,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
            "num_video_frames": self.num_video_frames,
            "return_one_step_video": capture_visual_plan,
            "return_full_video": capture_visual_plan,
            "full_video_num_inference_steps": self.visual_planning_full_steps
            if capture_visual_plan
            else None,
        }
        if history_condition is not None:
            infer_kwargs["condition_video"] = history_condition
        with torch.no_grad():
            prediction = self.model.infer_action(**infer_kwargs)
        action = self._denormalize_action(prediction["action"])[0]
        if action.shape != (self.action_horizon, self.output_action_dim):
            raise ValueError(
                f"Model returned an invalid RoboDojo action chunk: expected [{self.action_horizon},{self.output_action_dim}], got {action.shape}."
            )
        return action

    def recorded_step(self, env_idx):
        return self.history.recorded_step(env_idx)

    def reset(self):
        self.history.clear()

    def reset_env(self, env_idx):
        self.history.discard(env_idx)


def get_model(args):
    return EgoLitePolicy(
        checkpoint_path=args.get("checkpoint_path") or args.get("ckpt_setting"),
        wan_model_dir=args["wan_model_dir"],
        dataset_stats_path=args.get("dataset_stats_path"),
        video_checkpoint_path=args.get("video_checkpoint_path"),
        device=args.get("device") or "cuda",
        mixed_precision=args.get("mixed_precision") or "bf16",
        num_inference_steps=args.get("num_inference_steps") or 10,
        sigma_shift=args.get("sigma_shift") or 1,
        seed=args.get("seed", 1),
        replan_steps=args.get("replan_steps") or 24,
        inference_device_map=args.get("inference_device_map"),
    )
