"""Route interleaved RPCs to independent episode histories and action RNG streams."""
from dataclasses import dataclass, field

from .robot_io import instruction_for


@dataclass
class Stream:
    index: int
    inference_count: int = 0
    last_request_step: int | None = None


@dataclass
class Client:
    streams: dict[int, Stream] = field(default_factory=dict)
    latest: dict | None = None
    instruction: str | None = None
    last_stream: Stream | None = None
    last_use: int = 0


class ClientSessions:
    client_id_field = "_ego_lite_client_id"
    history_field = "_ego_lite_observation_history"

    def __init__(self, policy, io, default_instruction, capacity):
        self.policy = policy
        self.io = io
        self.default_instruction = default_instruction
        self.capacity = capacity
        self.clients = {}
        self.context = {}
        self.next_index = 0
        self.clock = 0
        self.tagged_clients_seen = False
        self.duplicates = self.mismatches = 0
        self.last_obs = None
        self.last_instruction = default_instruction

    def set_context(self, context):
        self.context = dict(context or {})
        self.policy.set_request_context(self.context)

    def _key(self, obs=None):
        tag = obs.get(self.client_id_field) if isinstance(obs, dict) else None
        if tag is not None:
            self.tagged_clients_seen = True
            return ("client", str(tag))
        return (self.context.get("evaluation_id"), self.context.get("trial_id"))

    def _discard(self, key):
        client = self.clients.pop(key, None)
        if client:
            for stream in client.streams.values():
                self.policy.reset_env(stream.index)

    def _stream(self, key, env_idx):
        client = self.clients.get(key)
        if client is None:
            client = self.clients[key] = Client()
        self.clock += 1
        client.last_use = self.clock
        env_idx = int(env_idx)
        if env_idx not in client.streams:
            client.streams[env_idx] = Stream(self.next_index)
            self.next_index += 1
            if len(self.clients) > self.capacity:
                older = sorted((k for k in self.clients if k != key), key=lambda k: self.clients[k].last_use)
                for stale in older[:len(self.clients) - self.capacity]:
                    self._discard(stale)
        return client, client.streams[env_idx]

    def _remember(self, key, raw):
        client, stream = self._stream(key, raw.get("env_idx", 0))
        self.last_obs = client.latest = self.io.observation(raw, stream.index)
        self.last_instruction = client.instruction = instruction_for(raw, self.default_instruction)
        client.last_stream = stream
        return client.latest

    def observe(self, obs):
        key = self._key(obs)
        history = obs.get(self.history_field)
        if not history:
            self.policy.observe(self._remember(key, obs))
            return
        _, stream = self._stream(key, obs.get("env_idx", 0))
        step = self.context.get("step")
        if step is not None:
            step = int(step)
            if stream.last_request_step is not None and step <= stream.last_request_step:
                self.duplicates += 1
                print(f"[Ego_lite] repeated step {step} for stream {stream.index}", flush=True)
                self._remember(key, history[-1])
                stream.inference_count = max(0, stream.inference_count - 1)
                return
            stream.last_request_step = step
        for frame in history:
            if isinstance(frame, dict):
                self.policy.observe(self._remember(key, frame))

    def plan(self, obs):
        client = self.clients.get(self._key(obs))
        if client is None or client.latest is None:
            raise ValueError("Call update_obs before requesting an action chunk")
        stream = client.last_stream
        expected = self.policy.replan_steps * stream.inference_count
        stream.inference_count += 1
        if self.policy.history_condition_frames and self.policy.recorded_step(stream.index) != expected:
            self.mismatches += 1
            print(f"[Ego_lite] stream {stream.index} expected observation step {expected}, "
                  f"recorded {self.policy.recorded_step(stream.index)}", flush=True)
        chunk = self.policy._infer_action_chunk(client.latest, client.instruction)
        return self.io.actions(chunk, self.policy.replan_steps)

    def reset_client(self, obs):
        self._discard(self._key(obs))
        self.last_obs = None
        self.last_instruction = self.default_instruction

    def reset(self):
        self.last_obs = None
        self.last_instruction = self.default_instruction
        key = self._key()
        if key != (None, None):
            self._discard(key)
        elif not self.tagged_clients_seen:
            self.clients.clear()
            self.policy.reset()
