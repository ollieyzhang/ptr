# Online RL on TZKM

This guide takes a new team member from a fresh clone to a running online-RL training on the two robots
`tzkm0004` and `tzkmc0003`. It covers the three place tasks that were trained and kept:
`place_small`, `place_middle_cam` and `place_large_cam`.

```{admonition} Status of this guide
:class: important
Written on 2026-12-16 from the code in the ptr release (`main`, tags below) and the mmt_zebase `onlinerl` branch, plus
the author's notes. Every command was checked against the scripts' own usage text and flags. **Nothing in this guide
was re-run on a robot while writing it.** Places that need a decision or a check by the author are marked
**To confirm**.
```

## What ptr does, in one paragraph

`ptr` trains a policy **on the real robot**. An **actor** process on the robot PC runs the gym environment
(`src/ptr/envs/`), which talks to `mmt_zebase` through the ZZK API at 5 Hz. A **learner** process (a GPU PC, or the
robot PC itself) trains a SAC/RLPD agent from `libs/hil-serl` on what the actor sends. The reward is a learned
**success classifier** (force/torque, and for the `_cam` tasks also camera) in `src/ptr/rewards/place/`. A human can
take over at any time with the SpaceMouse; those steps go to the demo buffer. Between episodes the robot resets
itself (arm-only), driven by `mmt_zebase`'s `PtrTaskOnlineRl` task.

```{mermaid}
flowchart LR
    subgraph learnerpc["Learner PC (GPU)"]
        learner["run_learner.sh<br/>mmt_online_rl.py --learner"]
    end
    subgraph robotpc["Robot PC (tzkm0004 / tzkmc0003)"]
        actor["run_actor.sh<br/>mmt_online_rl.py --actor"]
        env["place_*_env.py<br/>+ reward classifier"]
        zzk["mmt_zebase<br/>zzk_api_server + PtrTaskOnlineRl"]
    end
    actor --- env
    env <-->|ZZK API 5 Hz| zzk
    actor <-->|agentlace: transitions up, weights down| learner
```

## The two codebases, and the rule that ties them together

| Repo | Branch / tags | What it is |
|---|---|---|
| `ptr` | `main`, tags `place_small-v9`, `place_middle_cam_ftvisionfrozen_posenorm`, `place_large_cam_posenorm` | training code, configs, reward models' code, launchers |
| `mmt_zebase` | branch `onlinerl`, tags `ptr-*` | the robot stack (ZZK API server, controllers, reset task) |

The controller **gains are part of the experiment**. A ptr tag only reproduces its result with the matching
`mmt_zebase` tag checked out (table in {doc}`tasks`). The `_cam` configs check this at start-up
(`check_zebase_gains`) and refuse to run on a mismatch.

## Read in this order

**Prerequisites**

1. {doc}`setup`: install ptr on the learner PC and the robot PC.
2. {doc}`mmt_zebase`: get the matching robot stack, check the gains, deploy.
3. {doc}`robots`: tell ptr which robot to talk to (`robots.yaml`).
4. {doc}`tasks`: what is different between the three tasks, and which tags go together.

**Main**

5. {doc}`new_data`: demonstrations and reward models (retrain the success classifier, then test it online).
6. {doc}`run_training`: a smoke test in loopback, then a real run, step by step, with what the operator must do.
7. {doc}`evaluate`: evaluate a checkpoint.

**Optional**

8. {doc}`imitation_learning`: the diffusion-policy pipeline.
9. {doc}`troubleshooting`.

**Notes**

10. {doc}`install_jax_env_on_robot`: a JAX virtual environment on a robot PC without internet.

If you use Claude Code, the repo also ships a skill (`.claude/skills/ptr-onlinerl/SKILL.md`) that walks through the
same material interactively.

## Safety rules (apply to every page)

- These commands **move real robots**. Start in loopback. Stay at the robot (e-stop in reach) for any real run.
- The F/T sensor must be tared and the gripper must hold the object before an actor starts. The environment asks.
- Do not silence the gains check to get past a mismatch. Fix the checkout.
- Do not deploy or restart robot processes without someone who owns that robot.

```{toctree}
:caption: Prerequisites
:maxdepth: 1

setup
mmt_zebase
robots
tasks
```

```{toctree}
:caption: Main
:maxdepth: 1

new_data
run_training
evaluate
```

```{toctree}
:caption: Optional
:maxdepth: 1

imitation_learning
troubleshooting
```

```{toctree}
:caption: Notes
:maxdepth: 1

install_jax_env_on_robot
```
