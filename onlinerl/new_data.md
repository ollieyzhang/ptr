# Main: Success Classifier

The success classifier is the reward of every task. You only need this page to **retrain** it or a contact encoder (a new jig, a new
object, a moved table, or a reward that shows false successes or does not fire when the part is seated). To reproduce the recorded
results, use the shipped models (`data/success_classifier/` and `data/contact_encoder/` in the release repository).

## The pipeline

```{mermaid}
flowchart LR
    A["1. Preprocess<br/>assembly_reward_demo_preprocessing.sh<br/>(show, download, rip, merge, label)"] --> B["2. Train and evaluate<br/>assembly_reward_train_eval.sh"]
    B --> C["3. Update the task config<br/>src/ptr/config/place_*_config.py"]
    C --> D["4. Deploy the code and scp the model<br/>to the robot PC"]
    D --> E["5. Test online<br/>1test_success_reward.py"]
    E --> F["6. Train the policy<br/>from an empty buffer"]
```

**Record first.** Collect teleop demonstrations with the mmt_zebase logger: tick `keyboard_labeling` in the Logger window and hold SPACE
while the part is seated. A logset (`.mmt.logset`, in `~/mmt_logs/logs/` on the robot PC) is about 1 GB per log; use a wired connection.

1. **Preprocess**: `src/ptr/utils/assembly_reward_demo_preprocessing.sh` is an interactive, seven-stage pipeline: show the logs on the robot,
   download them, rip them with the Bazel ripper (`//mmt/zebase/rippers:insertion_detection_behavior_npz_ripper`), merge them to episode npz,
   despike and segment to contact, optional labeling videos, and optional combined F/T and hole labeling. Every stage asks
   `[Enter]=run e=edit s=skip q=quit`. Wrist cameras are synchronized and merged with `USE_WRIST_CAMERAS=1`.
2. **Train and evaluate**: `src/ptr/utils/assembly_reward_train_eval.sh` drives `src/ptr/rewards/place/insertion_gru.py` (the F/T
   StatefulGRU, a leave-one-episode-out check, then "train final" for the deployment model). The vision, fused and contact-state models
   have their own scripts in `src/ptr/rewards/place/` (`image_head.py`, `image_tcn.py`, `vision_ft_gru.py`, `vision_ft_attn_gru.py`,
   `contact_state_tcn.py`, `vision_encoder_pretrain.py`); each has its usage in its module docstring.
3. **Update the config** (`checkpoint_path`, `run_dir`, `warmstart` or `joint_warmstart`) to the new model folder. Keep `use_pose` in the
   config equal to the checkpoint's own `config.json`; the config checks it.
4. **Deploy and copy**: `src/mmt/deploy_to_mmt_robot.sh --dry-run <robot>.local`, then without `--dry-run` (code only; `/data/` is excluded),
   and `scp -r` the model folder to the same path under `~/code/ptr/data/` on the robot PC.
5. **Test online** on the robot PC, without the actor (read-only, no commands are sent):
   `uv run python src/ptr/tests/1test_success_reward.py --robot <robot> --task <task>`. It asks you to tare the F/T sensor, then shows the live
   camera overlay with the success probability. Move the part by hand through seated and not-seated states.
6. **Train the policy** from an **empty** replay buffer.

## Practical notes

- Run the pipeline scripts in a **separate virtual environment**, not in the ptr uv environment: the learner trains the policy with JAX on
  the GPU, while the success-classifier code is PyTorch on the GPU, and keeping them apart avoids dependency conflicts and keeps the uv
  environment easy to maintain.
- Check `mobile_base_calibration_valid` in every new place_middle_cam recording before using pose features: a recording
  without a valid calibration cannot give the tip pose in the jig frame, and the code raises rather than guessing.
- A re-scanned map or a moved table changes every pose in the demonstration files: transform the annotations and the demonstration
  files together.
- The scripts default to the author's data paths (`~/nas-1/yan/...`); override them with the environment variables listed at the top of
  each script.
