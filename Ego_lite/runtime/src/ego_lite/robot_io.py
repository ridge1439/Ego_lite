"""Translate decoded XPolicyLab camera and robot fields at the policy boundary."""
import numpy as np

from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state, unpack_robot_state


def _standardize_rgb(image: np.ndarray) -> np.ndarray:
    """The server provides decoded RGB; retain native camera sizes for EgoLite."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected HWC image with 3 channels, got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def instruction_for(obs: dict, fallback: str) -> str:
    value = obs.get("task_instruction")
    if value is None:
        value = obs.get("instruction", obs.get("instructions"))
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else fallback
    if value is None:
        return fallback
    if hasattr(value, "item"):
        value = value.item()
    text = str(value).strip()
    return text if text else fallback



class RobotIO:
    def __init__(self, env_cfg_type, action_type):
        self.action_type = action_type
        self.robot_dims = get_robot_action_dim_info(env_cfg_type)
        if len(self.robot_dims["arm_dim"]) != 2 or self.robot_dims["ee_dim"] != [1, 1]:
            raise ValueError("Ego_lite requires two arms with one gripper value each")
        # XPolicyLab lists joint DOFs here. The EE packer needs xyz + wxyz per arm.
        self.pose_dims = dict(self.robot_dims, arm_dim=[7, 7])

    def observation(self, raw, stream):
        vision = raw["vision"]
        cameras = {
            name: {"rgb": _standardize_rgb(vision[source]["color"])}
            for name, source in (("head_camera", "cam_head"), ("left_camera", "cam_left_wrist"),
                                 ("right_camera", "cam_right_wrist"))
        }
        state = pack_robot_state(raw, self.action_type, self.pose_dims)
        return {"env_idx": stream, "observation": cameras,
                "joint_action": {"vector": np.asarray(state, dtype=np.float32)}}

    def actions(self, chunk, replan):
        values = np.asarray(chunk, dtype=np.float32)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2:
            raise ValueError(f"Expected an action matrix, got {values.shape}")
        return unpack_robot_state(values[:replan], self.action_type, self.pose_dims)
