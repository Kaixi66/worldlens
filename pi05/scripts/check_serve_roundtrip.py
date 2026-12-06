"""Round-trip test of the pi0.5 policy server + RoboTwin-side client (no simulator needed).

Sends one RoboTwin-format observation (real head/left/right frames + joint vector from an HDF5
episode) through `robotwin_client/robotwin_infer.RobotWinInference` and checks the returned
action chunk. Start `scripts/serve_policy.py` first (see scripts/eval.sh in the repo root).

    PI05_SERVER_PORT=8123 python check_serve_roundtrip.py [/path/to/episode.hdf5]
"""

import glob
import os
import sys
import time

import cv2
import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "robotwin_client"))
from robotwin_infer import RobotWinInference  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(
    os.path.join(os.environ.get("ROBOTWIN_DATA", "data/robotwin50"), "turn_switch/demo_clean/data/*.hdf5")))[0]
with h5py.File(path, "r") as f:
    t = 10
    joints = f["joint_action/vector"][:]
    obs = {"joint_action": {"vector": joints[t]}, "observation": {}}
    for cam in ("head_camera", "left_camera", "right_camera"):
        img = cv2.imdecode(np.frombuffer(f[f"observation/{cam}/rgb"][t], np.uint8), cv2.IMREAD_COLOR)
        obs["observation"][cam] = {"rgb": img}
    target = joints[t + 1 : t + 51]

model = RobotWinInference()
model.set_task("turn_switch")
n_calls = int(os.environ.get("N_CALLS", 3))
times = []
for _ in range(n_calls):  # each reset() empties the queue, so each first step() is one server inference
    model.reset()
    t0 = time.time()
    first = model.step(obs, "turn the switch on")
    times.append(time.time() - t0)
chunk = np.stack([first] + [model.step(obs, "turn the switch on") for _ in range(int(os.environ.get("PI05_EXEC_STEPS", 50)) - 1)])
print(f"episode={path} image={obs['observation']['head_camera']['rgb'].shape}")
print(f"chunk shape={chunk.shape} dtype={chunk.dtype} finite={np.isfinite(chunk).all()} "
      f"inference times={[round(t, 2) for t in times]}s")
print(f"state[t]      = {np.round(joints[t], 3)}")
print(f"pred action[0]= {np.round(chunk[0], 3)}")
print(f"true action[0]= {np.round(target[0], 3)}")
print(f"mean |pred - true| over chunk = {np.abs(chunk - target[: len(chunk)]).mean():.4f}  (untrained smoke ckpt: expect large)")
assert chunk.shape == (len(chunk), 14) and np.isfinite(chunk).all()
print("round trip OK")
