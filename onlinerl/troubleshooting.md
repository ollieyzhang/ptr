# Optional: Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `--task is required and must be one of ...` | `--task` missing or not one of `place_small`, `place_middle_cam`, `place_large_cam`. |
| Gains check raises (`... = ... (tag: ...)`) | the mmt_zebase checkout differs from the tag. Check out the right tag, or set `PTR_ZEBASE_GAINS_TAG` / `--gains_tag`. On tzkm0004 use the tzkm0004 tag. Never skip it to "get going". |
| "cannot read ... at git tag ..." | the tag is not in your clone: `git fetch --tags --force`. |
| "mmt_zebase gains NOT verified: no checkout found" | set `ZEBASE_ROOT`. The run continues without the check, so fix it before training. |
| Connection refused, or hangs at start | `zzk_api_server` not running on the robot or in loopback, or wrong `--robot` / hostname / port / `zzk_api_client_path`. |
| `ImportError` for `zzk_api_client` or the `.so` | wrong `zzk_api_client_path`, or the Python client and the `.so` come from different builds. Rebuild both together. |
| The actor cannot reach the learner | wrong `--ip`, ports 5588/5589 blocked, or the learner was not started first. |
| `serl_launcher` / `agentlace` not found | submodule not initialized, or `uv sync` was run without `--extra cpu|gpu`. |
| JAX / `ptxas ... does not support CC 12.0` | Blackwell GPU (RTX 50xx) with JAX 0.4.35: its `ptxas` cannot target sm_120, so a newer JAX is needed (not applied to `pyproject.toml`). |
| Control loop jitters at 5 Hz on a single box | pin cores with `taskset`: actor 2 cores, learner the rest (see the docstring of `mmt_online_rl.py`). |
| Reward stays about 0 | in loopback this is expected (no contact physics). On the robot: tare the F/T sensor, check the model paths, watch the reward viewer. |
| Reset: "IK no solution" after a calibration in simulation | a cached calibration from loopback. Restart the task process on the robot side. |
| Reset refuses: mobile-base calibration invalid or stale | calibrate from the visualizer (camera tasks never recalibrate by themselves; `PTR_CALIBRATE_EVERY_EPISODE=1` does). |
| "The seated position is N mm from the configured target" | the seat calibration rejected the pose. Seat the part again; if it keeps failing the map annotation or demonstration is off (new map?). |
| Torchvision tries to download ResNet18 weights | no internet on the robot PC. Copy the torchvision cache (`~/.cache/torch/hub/checkpoints/resnet18-*.pth`) over. |
| Eval of a checkpoint behaves oddly with no error | the wrong eval script for the training script (residual vs plain). |
| Eval with `--norandom_reset` still starts from a random pose | only place_middle_cam honours it. |
| `rsync` errors in the learner window | the sync loop failed; training is not affected. Check `--remote_host/--remote_user/--remote_repo_root` and SSH keys. |
| SpaceMouse events dropped, garbage device ids | the system `spacenavd` 0.7.x is running; use the one bundled with mmt_zebase (1.2). |
| `bazel` build fails with toolchain errors | use `bazelisk`, and `conda deactivate` first. |

When unsure, read the module docstring of the script in question; most entry points document their flags and protocol.
