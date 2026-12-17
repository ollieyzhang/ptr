```{admonition} Imported note, not re-verified
:class: warning
Copied unchanged from `ptr/docs/install_jax_env_on_robot.md.md` (branch `yan`) on 2026-12-16. It was written during development; it may mention scripts, tasks (pick, reach), paths or branches that are not in the release, and relative links to the source tree do not resolve here. Prefer the pages in the Online RL guide where they disagree.
```

# Notes: Install JAX Env on Robot

This documents how to install a **new, standalone JAX-based** Python virtual
environment on an MMT robot, and records what was installed so others are aware.

- **Robot:** `tzkm0004` (IP `10.167.1.48`, group `tzk`)
- **Project path on robot:** `~/code/ptr` (`/home/user/code/ptr`)
- **Env manager:** `uv` (already installed on the robot)
- **Owner / contact:** Yan (yan.zhang@tri.global)

## Background: why this is not trivial

MMT robots sit on an isolated network with **no direct internet access**, so
`uv sync --frozen` fails on the robot — it cannot reach PyPI. The `mmt_ansible`
repo solves the same problem for `apt` by routing the robot's traffic **through
the operator's PC** using a reverse SSH tunnel + a local proxy (`tinyproxy`).
We reuse that exact tunnel to give `uv` internet access.

Path of the traffic:

```
robot: localhost:8443  --(reverse ssh)-->  your PC: localhost:443  -->  tinyproxy  -->  internet
```

There is **no package allow/block list** and **no approval process** — the proxy
is a dumb pipe. The only limitation is "no network," which the tunnel removes.

## Step 1 — Enable internet on the robot (from your PC)

Run these from the `mmt_ansible` checkout on your PC. Use **three terminals**.

**Terminal 1 — start the proxy on your PC** (listens on `127.0.0.1:443`):

```sh
cd /path/to/mmt_ansible
bazel run //proxy:run_proxy
# If binding port 443 fails (permission), run instead:
#   sudo tinyproxy -d -c proxy/tinyproxy.conf
```

**Terminal 2 — open the reverse tunnel to the robot** (robot :8443 -> your PC :443):

```sh
cd /path/to/mmt_ansible
bazel run //proxy:run_ssh_tunnel -- user@10.167.1.48
```

Leave both running. `Ctrl-C` them when finished (nothing persists on the robot).

## Step 2 — Install the environment (on the robot)

**Terminal 3 — ssh to the robot and sync:**

```sh
ssh user@10.167.1.48

# Point uv at the tunnel
export HTTPS_PROXY=http://localhost:8443
export HTTP_PROXY=http://localhost:8443

# Sanity-check the pipe BEFORE syncing (should return a header, not a timeout)
curl -I https://pypi.org

# Sync the JAX venv
cd ~/code/ptr
uv sync --frozen
```

- `--frozen` installs exactly what is pinned in `uv.lock`; it does **not** edit
  the lockfile. If it complains the lock is out of date, you changed
  `pyproject.toml` without re-locking — run `uv lock` (also needs the proxy) first.

## Step 3 — Tear down

`Ctrl-C` the proxy (Terminal 1) and the tunnel (Terminal 2). The installed venv
stays on the robot; only the internet path is removed.

## Port notes

The ports are network plumbing and are **unrelated to which venv you install** —
reuse `443` / `8443` every time. Only change them on a collision, keeping these
two pairs in sync:

- right side of `-R X:localhost:Y` must equal tinyproxy's listen port,
- `X` (left side) must equal the port in `HTTPS_PROXY` on the robot.

## Impact on other environments

- This is a **separate virtual environment** (its own `.venv` under
  `~/code/ptr`). It does **not** modify the existing torch / imitation-learning
  environments — venvs are isolated by design.
- It pins **`torch-cpu`** for now, so it will not compete with GPU torch at
  runtime. (JAX build determines GPU use: CPU JAX won't touch the GPU; GPU JAX
  will. If GPU JAX and GPU torch ever run together, set
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` so JAX doesn't grab all VRAM.)
- NVIDIA driver **580** on the robot matches the local PC — no driver change.
- The one genuinely shared resource is **disk space** (JAX + CUDA wheels are
  several GB). Check `df -h` before installing so a full disk doesn't affect
  other users.

**If your existing environment breaks after this install, contact Yan
(yan.zhang@tri.global).**
