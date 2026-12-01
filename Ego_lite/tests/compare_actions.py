"""Replay the same camera/state sequence through two adapters in separate GPU processes."""
import argparse
import importlib.util
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np

POLICY = Path(__file__).resolve().parents[1]


def observation(rng, step):
    cameras = {}
    for name, height, width in (("cam_head", 96, 128), ("cam_left_wrist", 64, 80),
                                ("cam_right_wrist", 72, 96)):
        cameras[name] = {"color": rng.integers(0, 256, (height, width, 3), dtype=np.uint8)}
    state = {}
    for side, sign in (("left", 1), ("right", -1)):
        state[f"{side}_ee_pose"] = np.array([0.1 + step / 1000, sign * 0.2, 0.45, 1, 0, 0, 0], np.float32)
        state[f"{side}_ee_joint_state"] = np.array([0.25 + (step % 9) / 20], np.float32)
    return {"vision": cameras, "state": state, "task_instruction": "stack the bowls", "env_idx": 0}


def capture(args, adapter_path, output):
    import torch
    import yaml

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    sys.path.insert(0, str(args.xpl_root.resolve().parent))
    sys.path.insert(0, str(adapter_path))
    spec = importlib.util.spec_from_file_location("adapter_under_test", adapter_path / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = yaml.safe_load((adapter_path / "deploy.yml").read_text())
    cfg.update(ckpt_name=args.bundle.name, checkpoint_path=str(args.bundle / "action.pt"),
               video_checkpoint_path=str(args.bundle / "video.pt"),
               dataset_stats_path=str(args.bundle / "dataset_stats.json"), wan_model_dir=str(args.wan),
               seed=args.seed, inference_device_map=args.device_map)
    adapter = module.Model(cfg)
    full_chunks = []
    predict = adapter.model._infer_action_chunk

    def record(*values, **kwargs):
        chunk = predict(*values, **kwargs)
        full_chunks.append(np.array(chunk, copy=True))
        return chunk

    adapter.model._infer_action_chunk = record
    trace = {}
    for episode, length in enumerate((49, 1)):
        adapter.reset()
        generator = np.random.default_rng(73021)
        for step in range(length):
            adapter.update_obs(observation(generator, step))
            if step % 24:
                continue
            actions = adapter.get_action()
            if len(actions) != 24 or len(full_chunks) != 1:
                raise ValueError(f"Expected one chunk and 24 served actions at step {step}")
            raw = full_chunks.pop()
            if raw.shape != (36, 16) or not np.isfinite(raw).all():
                raise ValueError("Expected a finite 36 x 16 action chunk")
            prefix = f"ep{episode}_step{step}"
            trace[prefix + "_full"] = raw
            for key in actions[0]:
                trace[f"{prefix}_{key}"] = np.stack([a[key] for a in actions])
    np.savez(output, **trace)


def compare(left, right):
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError("The adapters returned different action fields")
        for key in sorted(a.files):
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"{key}: shape or dtype differs")
            if x.tobytes() != y.tobytes():
                error = float(np.max(np.abs(x.astype(np.float64) - y)))
                raise ValueError(f"{key}: action bytes differ (maximum absolute error {error:g})")
        print(f"Bitwise match on {len(a.files)} arrays from four replans, including episode reset.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="Directory of the pre-refactor XPolicyLab adapter")
    parser.add_argument("--bundle", required=True, type=Path, help="One Ego-lite checkpoint for both adapters")
    parser.add_argument("--wan", required=True, type=Path, help="One verified Wan asset directory for both adapters")
    parser.add_argument("--xpl-root", type=Path, default=POLICY.parents[1])
    parser.add_argument("--device-map", default=os.getenv("EGO_LITE_INFERENCE_DEVICE_MAP"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--capture", nargs=2, metavar=("ADAPTER", "OUTPUT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.bundle, args.wan = args.bundle.expanduser().resolve(), args.wan.expanduser().resolve()
    if args.capture:
        capture(args, Path(args.capture[0]), Path(args.capture[1]))
        return
    reference = args.reference.expanduser().resolve()
    if reference == POLICY or not (reference / "model.py").is_file():
        parser.error("--reference must identify a separate adapter with a model.py")
    with tempfile.TemporaryDirectory(prefix="ego-lite-replay-") as folder:
        outputs = []
        for index, adapter in enumerate((reference, POLICY)):
            out = Path(folder) / f"actions-{index}.npz"
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                            "--capture", str(adapter), str(out)],
                           env=dict(os.environ, PYTHONHASHSEED="0"), check=True)
            outputs.append(out)
        compare(*outputs)


if __name__ == "__main__":
    main()
