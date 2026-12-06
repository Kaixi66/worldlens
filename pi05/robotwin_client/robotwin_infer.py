"""Drop-in `RobotWinInference` for WorldLens's RoboTwin bridge (`eval_vla_bridge.py --vla_root <this dir>`).

The pi0.5 checkpoint is served by openpi (`scripts/serve_policy.py`, openpi env); this client runs
inside the RoboTwin simulator env and only needs `openpi-client` (numpy, msgpack, websockets).
Using WorldLens's bridge gives pi0.5 / pi0.5+WorldLens / WorldLens identical episodes, seeds and success checks.

Observation -> policy input follows RoboTwin's official `policy/pi05/deploy_policy.py`:
    state = joint_action.vector (14), images CHW uint8: head -> cam_high,
    left_camera -> cam_left_wrist, right_camera -> cam_right_wrist, prompt = episode instruction.

Environment variables:
    PI05_SERVER_HOST (127.0.0.1), PI05_SERVER_PORT (8000),
    PI05_EXEC_STEPS  actions executed per predicted chunk (default 50 = RoboTwin pi05 `pi0_step`).
"""

from __future__ import annotations

from collections import deque
import logging
import os
import pathlib
import sys
import time

import numpy as np

_CLIENT_SRC = pathlib.Path(__file__).resolve().parents[1] / "packages" / "openpi-client" / "src"
if _CLIENT_SRC.exists() and str(_CLIENT_SRC) not in sys.path:
    sys.path.insert(0, str(_CLIENT_SRC))

import websockets.sync.client  # noqa: E402

from openpi_client import msgpack_numpy  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402

logger = logging.getLogger(__name__)


class _PatientClient(websocket_client_policy.WebsocketClientPolicy):
    """No client keepalive: the first server inference compiles the model (minutes) and the
    server handles requests synchronously, so a 20 s ping timeout would drop the connection."""

    def _wait_for_server(self):
        logger.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri, compression=None, max_size=None, additional_headers=headers,
                    ping_interval=None, open_timeout=None)
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                logger.info("Still waiting for server...")
                time.sleep(5)


class RobotWinInference:
    def __init__(self, config_path=None, checkpoint_path=None, norm_stats_path=None, **_):  # noqa: ARG002
        host = os.environ.get("PI05_SERVER_HOST", "127.0.0.1")
        port = int(os.environ.get("PI05_SERVER_PORT", "8000"))
        self.exec_steps = int(os.environ.get("PI05_EXEC_STEPS", "50"))
        self.client = _PatientClient(host=host, port=port)
        self.checkpoint_path = checkpoint_path
        self.action_queue: deque = deque()
        logger.info(f"pi0.5 client -> ws://{host}:{port}, exec_steps={self.exec_steps}, checkpoint={checkpoint_path}")

    def set_task(self, task_name: str):
        self.task_name = task_name

    def reset(self):
        self.action_queue.clear()

    @staticmethod
    def _chw(img: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.transpose(np.asarray(img, dtype=np.uint8), (2, 0, 1)))

    def step(self, observation, instruction: str = "") -> np.ndarray:
        if not self.action_queue:
            cams = observation["observation"]
            obs = {
                "state": np.asarray(observation["joint_action"]["vector"], dtype=np.float32),
                "images": {
                    "cam_high": self._chw(cams["head_camera"]["rgb"]),
                    "cam_left_wrist": self._chw(cams["left_camera"]["rgb"]),
                    "cam_right_wrist": self._chw(cams["right_camera"]["rgb"]),
                },
                "prompt": str(instruction),
            }
            actions = np.asarray(self.client.infer(obs)["actions"])
            self.action_queue.extend(actions[: self.exec_steps])
        return self.action_queue.popleft()
