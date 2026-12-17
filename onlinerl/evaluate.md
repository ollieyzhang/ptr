# Main: Online RL Evaluation

Evaluation is a **single process on the robot PC**: no learner, no `--ip`, no replay buffer. It restores a checkpoint with
the same hyperparameters as training and runs deterministic episodes (use `--stochastic` to sample).

```sh
src/ptr/training/eval_actor.sh <checkpoint dir, e.g. src/ptr/training/outputs/<run>/best_checkpoint> \
    --task place_middle_cam --robot tzkmc0003 -- --episodes 10
```

- `eval_actor.sh` starts the two viewers, then `mmt_online_rl_eval.py`. `--no_viewers` skips them. `--gains_tag TAG` sets the tag for the gains
  check, as in training; `ZEBASE_ROOT` must point at the mmt_zebase checkout.
- Results go next to the checkpoint: a CSV and a `meta.json` named with a timestamp.
- **Match the eval script to the training script.** A checkpoint from `mmt_online_rl.py` or `mmt_online_rl_jumpstart.py`
  is evaluated with `mmt_online_rl_eval.py`. A checkpoint from `mmt_online_rl_residual.py` needs
  `mmt_online_rl_residual_eval.py` (`--eval_script`). The wrong one does not fail; it silently runs the wrong behavior.
- **Evaluation is a real-robot run.** The same preflight as in {doc}`run_training` applies, including the safety box.

Useful eval flags (after `--`): `--episodes N`, `--stochastic`, `--tag NAME`,
`--calibrate_base_each_reset` (recalibrate the base at each reset, place_middle_cam and place_small only),
`--norandom_reset` (fixed start; honoured by place_middle_cam only, the others still randomize).
