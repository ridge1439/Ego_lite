"""RoboDojo episode driver for an Ego_lite policy server."""
import os
import socket
import uuid

_CLIENT_ID_FIELD = "_ego_lite_client_id"
_CLIENT_ID = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def eval_one_episode(TASK_ENV, model_client):
    identity = {_CLIENT_ID_FIELD: _CLIENT_ID}

    def send_observation():
        frame = dict(TASK_ENV.get_obs())
        frame.update(identity)
        model_client.call(func_name="update_obs", obs=frame)

    model_client.call(func_name="reset")
    model_client.call(func_name="reset_client", obs=dict(identity))
    while not TASK_ENV.is_episode_end():
        send_observation()
        actions = model_client.call(func_name="get_action", obs=dict(identity))
        for index, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or index + 1 == len(actions):
                break
            send_observation()
