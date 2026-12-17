# Optional: Imitation Learning

The release also holds an imitation-learning pipeline that is separate from the online-RL loop. It trains a diffusion
policy on **simulator demonstrations**, and is a research side line; the three place tasks above do not need it.

| File | Role |
|---|---|
| `src/ptr/training/mmt_online_il.py` | data loading, sample layout, the vision encoder (`ObsEncoder`), shared arguments |
| `src/ptr/training/mmt_online_il_dp.py` | **diffusion policy**: a `ConditionalUnet1D` head (from `libs/diffusion_policy`, FiLM conditioning), DDPM training with 100 steps, squared-cosine betas, epsilon prediction; DDIM sampling with 16 steps; EMA weights saved; `best.pt` has the lowest validation position error |
| `src/ptr/training/mmt_online_il_policy.py`, `_reg.py`, `_attention.py` | regression and attention variants and the policy wrapper |
| `src/ptr/training/mmt_online_il_sim_client.py` | evaluates a trained policy in the simulator |

Needs the `libs/diffusion_policy` submodule (public GitHub, pinned).

Example commands from the script docstring (run with the simulator's environment, not the ptr 3.10 one):

```sh
# A: from-scratch ResNet18 + attention, 400 demos
libs/genesis_gs_sim/.venv/bin/python src/ptr/training/mmt_online_il_dp.py --backbone scratch --n_train_eps 400 --out_dir data/il/runs/dp_scratch_400
# B: frozen ImageNet ResNet18, trained attention, 30 demos
libs/genesis_gs_sim/.venv/bin/python src/ptr/training/mmt_online_il_dp.py --backbone frozen --n_train_eps 30 --out_dir data/il/runs/dp_frozen_30
# state-only baseline: add --cameras with no value
# several GPUs: torchrun --nproc_per_node=8 src/ptr/training/mmt_online_il_dp.py ...   (--batch is then the GLOBAL batch; the learning rate is not scaled)
```

Limits to know:

- The commands use `libs/genesis_gs_sim`: a simulator project by another team member (original upstream:
  <https://github.com/yukinori-kurahashi-tri/genesis_gs_sim>). ptr includes TRI's copy of it as an **optional submodule**, pinned
  at the commit the IL code was developed against (it has extra changes on top of upstream, for example the part B place
  scenario and the external-policy hook of the sequence policy evaluation). Initialize it only if you need imitation learning
  (about 2 GB plus 117 Git LFS files; run `git lfs install` first):

  ```sh
  git submodule update --init libs/genesis_gs_sim
  cd libs/genesis_gs_sim && ./scripts/setup/sync_env.sh      # its own Python 3.12 + CUDA 12.8 uv environment, about 11 GB
  ```

  `mmt_online_il_sim_client.py` imports `mmt_sim.evaluation.remote_client` from it. The submodule is excluded from the robot
  deploy (`deploy_exclude.txt`).
- The IL scripts are excluded from the robot deploy.
- None of these scripts was run while writing this guide.
