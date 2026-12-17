# Online RL on TZKM

**ptr** trains manipulation policies **on the real robot** with online reinforcement learning (HIL-SERL: SAC/RLPD,
Jump-Start RL, human interventions) on the MMT_Zebase mobile manipulators. The maintained recipes are the three
car-part place tasks `place_small`, `place_middle_cam` and `place_large_cam` on the robots `tzkm0004` and `tzkmc0003`.

```{admonition} Start here
:class: important
New to ptr? Read the **{doc}`onlinerl/index`** guide. It takes you from a fresh clone to a training run on tzkm0004 or
tzkmc0003, in order: setup, the matching mmt_zebase stack, robot profiles, the files that are not in git, the three tasks
and their tags, running and evaluating, troubleshooting.
```

## Where things are

| You want to | Go to |
|---|---|
| install ptr, get the right mmt_zebase tag, run in loopback | {doc}`onlinerl/setup`, {doc}`onlinerl/mmt_zebase` |
| know which tag reproduces which result | {doc}`onlinerl/tasks` |
| start a learner and an actor | {doc}`onlinerl/run_training` |
| evaluate a checkpoint | {doc}`onlinerl/evaluate` |
| retrain a reward model with new demonstrations | {doc}`onlinerl/new_data` |
| install the JAX environment on a robot PC | {doc}`onlinerl/install_jax_env_on_robot` |

## Repositories

- `ptr` (this code): branch `main`, tags `place_small-v9`, `place_middle_cam_ftvisionfrozen_posenorm`, `place_large_cam_posenorm`.
- `mmt_zebase`: branch `onlinerl`, tags `ptr-*`.
- Submodules of ptr: `libs/hil-serl`, `libs/diffusion_policy`.

```{toctree}
:maxdepth: 2
:hidden:

onlinerl/index
```
