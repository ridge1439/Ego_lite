# Ego_lite for RoboDojo

Ego_lite predicts absolute end-effector actions for the dual-arm ARX X5 from a task instruction, three RGB views and the current robot state. XPolicyLab registers the policy as `Ego_lite`. The paired video and action checkpoint is named `Ego-lite`. This checkpoint includes a seeded perturbation of the joint step-10000 weights for inference experiments. [Checkpoint files](https://modelscope.cn/models/egolite123/Ego-lite/files)

## Download and load

Place this directory at `RoboDojo/XPolicyLab/policy/Ego_lite/`. From the **XPolicyLab root**, with the policy environment active, run the download command once. Use the load command each time you start inference.

```bash
# Download the five Ego-lite volumes from ModelScope and the Wan components from Hugging Face
bash policy/Ego_lite/download_checkpoints.sh

# Load the installed files and start the policy server
bash policy/Ego_lite/load_policy.sh
```

The load command starts a foreground WebSocket server at `ws://127.0.0.1:23000`. By default it uses one GPU with enough memory for the full model (GPU 0 in an unrestricted session). To distribute inference across four GPUs, use this load command instead.

```bash
bash policy/Ego_lite/load_policy.sh --gpu 0,1,2,3 --device-map balanced
```

Both commands use `policy/Ego_lite/weights/` by default. To use another disk, run `export EGO_LITE_WEIGHTS_DIR=/mnt/models/robodojo` before both commands, or pass the same `--weights-dir /mnt/models/robodojo` to each.

| Path under the weights directory | Contents | Source |
| --- | --- | --- |
| `.downloads/Ego-lite.part-{01..05}-of-05.tar.zst` | Five compressed volumes, 28.48 GB total | [egolite123/Ego-lite on ModelScope](https://modelscope.cn/models/egolite123/Ego-lite/files) |
| `Ego-lite/` | `action.pt`, `video.pt`, `dataset_stats.json`, `manifest.json`, 36.85 GB total | Restored from the five volumes in order |
| `Wan2.1-I2V-14B-480P/` | VAE, CLIP, UMT5, tokenizer, configuration and license, nine files totaling 16.66 GB | [Official Wan-AI release on Hugging Face, revision 6b73f84](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/6b73f84e66371cdfe870c72acd6826e1d61cf279) |

Allow about 82 GB for a clean installation. The installed Wan files share disk space with their cache under `.downloads/Wan2.1-I2V-14B-480P/` through hard links. The downloader checks the volumes against `VOLUME_SHA256SUMS` and the 13 installed files against `SHA256SUMS`. Running it again reuses files whose digests match. ModelScope defaults to `master` and accepts `EGO_LITE_MODEL_REVISION` and `MODELSCOPE_API_TOKEN` for revision selection and authentication.

### First-time environment setup

Downloading requires Python 3, curl and tar with zstd support. To serve inference on Linux, activate a Python 3.10+ environment with CUDA-enabled PyTorch 2.5+, compatible torchvision and a visible NVIDIA GPU. From the XPolicyLab root, install the adapter and its dependencies once with `bash policy/Ego_lite/install.sh`.

## Observation and action flow

1. `deploy.py` sends the decoded observation before each plan and after every intermediate executed action. A client identifier keeps simultaneous simulator episodes independent.
2. `model.py` hands requests to `ego_lite.clients`. The robot adapter packs the left and right end-effector poses (xyz, quaternion in wxyz order) and gripper values using XPolicyLab's state schema.
3. `ego_lite.vision` arranges the head and two wrist images at 240 × 416. `ego_lite.history` retains the initial frame and selects eight frames at a stride of 25 native observations. Each environment has its own replan counter.
4. The runtime encodes the instruction, pose and visual history, builds the video attention cache, then performs ten Euler action steps with shift 1. The action seed is the episode seed plus the replan index. The video seed is the action seed plus 1,000,003. The network returns 36 actions. The adapter serves the first 24 before requesting the next plan.

## Evaluation

Ego_lite gets a mean success rate of **34.65%** and a mean score of **41.22** across layout seeds 0, 1 and 2, with equal weight for the five RoboDojo capability dimensions. Measured three-seed simulator results for this checkpoint are pending.

| Layout seed |  avg success rate (%) |  avg score |
| --- | ---: | ---: |
| 0 | 34.26 | 40.72 |
| 1 | 34.24 | 40.72 |
| 2 | 35.46 | 42.22 |
| ** mean ± SD** | **34.65 ± 0.57** | **41.22 ± 0.71** |


### Run the simulator

The simulator smoke test starts its own server and runs one `stack_bowls` episode at seed 1. It requires an installed RoboDojo simulator and assets. By default it uses GPUs 0–3 for inference and GPU 4 for simulation.

```bash
bash policy/Ego_lite/run_evaluation.sh smoke
```

Set `POLICY_GPU=0 ENV_GPU=1` to use a single policy GPU and a separate simulator GPU. The evaluation launcher prepares the policy environment, verifies the weights in the same directory used by the load command and starts the simulation client. Use `POLICY_ENV` and `EVAL_ENV` to select Conda environments. The defaults are `ego_lite` and `RoboDojo`. The launcher can reuse a compatible simulator environment or create a policy environment.

```bash
# Ordinary and encoded RGB client loops
bash policy/Ego_lite/run_evaluation.sh debug

# All runnable tasks at one seed, or at the default seeds 0, 1 and 2
bash policy/Ego_lite/run_evaluation.sh full --seeds 0
bash policy/Ego_lite/run_evaluation.sh full
```

`full` uses the shared layout queue and calls the official summarizer. `ENV_GPU` may list multiple simulator workers. `LAYOUTS_PER_SHARD` defaults to 12. Set it to 0 for RoboDojo's native scheduler. Multiple machines can share a plan using the same `EGO_LITE_RUN_ID`, seed list, assets and shared result directory. Each host runs a seed-matched policy server. The queue state lives under `eval_result/.ego-lite/<run-id>/seed-<seed>/`.

Use the framework's ten-argument entry point for a single task with explicit environment names.

```bash
EVAL_ENV_TYPE=sim EGO_LITE_INFERENCE_DEVICE_MAP=balanced \
  bash policy/Ego_lite/eval.sh RoboDojo stack_bowls Ego-lite arx_x5 ee 1 0,1,2,3 4 ego_lite RoboDojo
```

## Reproducibility and PR scope

Ten layout-scheduler tests passed. The four checkpoint constructor and transform identifiers resolved to local symbols. The refactored sampler executes the same tensor operations in the same order as the reference. A control replay using a test kernel matched on 101 observations and nine calls for actions, and frame selection and seeds matched over 203 observations per stream. The five local archives, all 13 installed asset digests and the server launcher's resolved paths were also checked. GPU debug runs, simulator scores and an end-to-end bitwise comparison for this checkpoint are pending.

For a bitwise comparison on the evaluation host, provide a separate reference adapter checkout and use the same GPU mapping, software stack and **Ego-lite** checkpoint for both. The replay runs the adapters successively and compares all 36 predicted action vectors and the 24 served actions across four replans including a reset.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python policy/Ego_lite/tests/compare_actions.py \
  --reference /path/to/reference/policy-directory \
  --bundle policy/Ego_lite/weights/Ego-lite \
  --wan policy/Ego_lite/weights/Wan2.1-I2V-14B-480P --device-map balanced
```

This adapter requests inference-only PR review. Inference uses the normalization statistics shipped with the checkpoint. The training and data-conversion release schedule and maintainer agreement for the evaluation-only submission are pending. The runtime retains the upstream FastWAM, Wan and framework notices. [Code license](runtime/LICENSE) · [Third-party notices](runtime/THIRD_PARTY_NOTICES.md)
