"""XPolicyLab entry point for the Ego_lite RoboDojo policy."""
import sys
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(POLICY_DIR.parents[2]))
sys.path.insert(0, str(POLICY_DIR / "runtime" / "src"))

from XPolicyLab.model_template import ModelTemplate
from ego_lite.clients import ClientSessions
from ego_lite.deployment import model_options
from ego_lite.robot_io import RobotIO


class Model(ModelTemplate):
    CLIENT_ID_FIELD = ClientSessions.client_id_field

    def __init__(self, model_cfg):
        super().__init__()
        from ego_lite.inference import get_model

        self.model_cfg = cfg = model_options(model_cfg, POLICY_DIR)
        self.action_type = cfg["action_type"]
        self.env_cfg_type = cfg["env_cfg_type"]
        self.deployment_adapter = cfg.get("deployment_adapter", "robodojo_ee16")
        self.default_instruction = str(cfg.get("default_instruction") or cfg.get("prompt") or "follow the instruction")
        io = RobotIO(self.env_cfg_type, self.action_type)
        self.robot_action_dim_info = io.robot_dims
        self.pose_dim_info = io.pose_dims
        self.model = get_model(cfg)
        self.action_horizon = int(self.model.action_horizon)
        if self.action_horizon != 36:
            raise ValueError("Ego_lite requires a 36-step checkpoint")
        self.replan_steps = int(self.model.replan_steps)
        self.sessions = ClientSessions(self.model, io, self.default_instruction,
                                      int(cfg.get("max_retained_clients") or 64))

    def set_request_context(self, context):
        self.sessions.set_context(context)

    def update_obs(self, obs):
        self.sessions.observe(obs)

    def get_action(self, obs=None):
        return self.sessions.plan(obs)

    def reset_client(self, obs=None):
        self.sessions.reset_client(obs)

    def reset(self):
        self.sessions.reset()

    def update_obs_batch(self, obs_list):
        raise NotImplementedError("Use eval_batch=false for Ego_lite")

    def get_action_batch(self, env_idx_list=None):
        raise NotImplementedError("Use eval_batch=false for Ego_lite")

    @property
    def last_obs(self):
        return self.sessions.last_obs

    @property
    def last_instruction(self):
        return self.sessions.last_instruction

    @property
    def history_guard_duplicates(self):
        return self.sessions.duplicates

    @property
    def history_guard_mismatches(self):
        return self.sessions.mismatches
