# HIL-SERL on Blackwell GPU — context note (for resuming the discussion)

**Purpose:** self-contained context to paste back when picking up the "run HIL-SERL
on GPU" work later. Everything needed to resume without re-deriving is here.

**Status as of 2026-07-13:** Running the **CPU** JAX build to unblock. GPU is
deferred until CPU is validated on the robot. This note is the handoff for the GPU
effort.

---

## 1. Environment / hardware facts

- **Robot:** `tzkm0004` (MMT fleet, IP `10.167.1.48`, ansible group `tzk`).
- **Local PC:** `PUGET-266753-15`.
- **GPU (both robot and PC):** NVIDIA **Blackwell**, compute capability **sm_120**
  (consumer RTX 50-series class). Driver **580**.
- **Project:** `~/code/ptr` (`/home/user/code/ptr` on the robot). Online RL on
  `mmt_zebase` built on **HIL-SERL** (vendored under `libs/hil-serl/`).
- **Python:** 3.10. Package/env manager: **uv**.
- **Networking:** robots have **no direct internet**; installs go through the
  `mmt_ansible` SSH tunnel + tinyproxy on `localhost:8443`
  (see `docs/install_jax_env_on_robot.md`).

## 2. The core problem

- HIL-SERL pins **`jax==0.4.35`** (its README: GPU = `jax[cuda12_pip]==0.4.35`).
  jaxlib 0.4.35 bundles **CUDA 12.6**, whose `ptxas` **cannot target sm_120**.
- On the Blackwell GPU, `jax` fails: `ptxas ... does not support CC 12.0` →
  `XlaRuntimeError: UNIMPLEMENTED`. The driver (580) is fine; the **bundled CUDA
  toolchain is too old** for this GPU.
- **Blackwell (sm_120) needs CUDA 12.8+**, first available early 2025.
- The project also sets **`exclude-newer = "2024-11-01"`** in `[tool.uv]`, which
  makes every post-Nov-2024 package (incl. `nvidia-cuda-nvcc-cu12>=12.8`) invisible
  to the resolver. This is why `uv pip install "nvidia-cuda-nvcc-cu12>=12.8"` failed
  with "only <=12.6.77 is available".

## 3. Verified facts (don't re-litigate these)

- **`jax.tree_map`** (used ~14× in `serl_launcher`): **deprecated in JAX 0.4.26,
  removed only in JAX 0.6.0.** So it works (with a DeprecationWarning) in the whole
  0.4.x–0.5.x range. → Current `0.4.35` does NOT break HIL-SERL; the code runs fine
  on it. (An earlier assumption that "0.4.35 already breaks the code" was WRONG.)
- **Blackwell support** landed at **jaxlib 0.4.38** (NVIDIA JAX 25.01, CUDA 12.8,
  driver 570+).
- Therefore there is a usable window — **jax 0.4.38 through 0.5.x** — that is BOTH
  Blackwell-capable AND below the 0.6.0 `tree_map` removal. Inside it, HIL-SERL's
  API (`tree_map`, `distrax`, `flax.linen`, `jax.random.PRNGKey`,
  `PositionalSharding`) still works.
- **No JAX code hardcodes a `"gpu"` device** anywhere in `ptr` or `hil-serl`
  (`jax.devices("gpu")` grep is empty). Device placement is generic
  (`jax.device_put` default device; `jax.sharding.PositionalSharding(jax.local_devices())`).
- Torch is the **CPU-only** build; `mmt_online_rl.py:123` already coerces to CPU via
  `torch.cuda.is_available()`. Only GPU framework in play is JAX.

Sources: NVIDIA JAX Release 25.01 notes; JAX CHANGELOG (tree_map 0.4.26→0.6.0);
CUDA 12.8 sm_120 docs.

## 4. Current CPU setup (what is running now)

Single change made to `pyproject.toml`:
```diff
- "jax[cuda12]==0.4.35",   # pinned by HIL-SERL; CUDA 12
+ "jax[cpu]==0.4.35",      # HIL-SERL-supported version, CPU (no Blackwell/CUDA issue)
```
Then `uv lock && uv sync`. **No HIL-SERL code changes.** `exclude-newer` unchanged.
Verify: `uv run python -c "import jax; print(jax.__version__, jax.devices())"`
→ `0.4.35 [CpuDevice(id=0)]`. CPU RL works but is slow (fine for pipeline validation,
not for real training throughput).

### Current resolved stack (HIL-SERL-era, from uv.lock under exclude-newer 2024-11-01)
| pkg | ver | | pkg | ver |
|---|---|---|---|---|
| jax | 0.4.35 | | distrax | 0.1.5 |
| jaxlib | 0.4.34 | | chex | 0.1.87 |
| flax | 0.10.1 | | orbax-checkpoint | 0.8.0 |
| optax | 0.2.3 | | tensorflow-probability | 0.24.0 |
| numpy | 1.26.4 | | tensorflow | 2.18.0 |
| scipy | 1.11.4 | | | |

## 5. GPU path plan (for next time) — dependency change, NOT a code rewrite

To get GPU working on Blackwell, change **dependencies**, not HIL-SERL code:

1. `pyproject.toml`: `jax[cpu]==0.4.35` → Blackwell-capable `jax[cuda12]`
   (≥0.4.38, CUDA 12.8), **staying < 0.6.0**.
2. `exclude-newer`: `2024-11-01` → a 2025 date after that JAX + CUDA-12.8 `nvcc`
   were published.
3. **Pin the ecosystem** so relaxing the date doesn't drag it to API-breaking
   releases: `flax==0.10.1`, `optax==0.2.3`, `distrax==0.1.5`, `chex==0.1.87`
   (newer `optax` 0.2.6 requires `jax>=0.5.3` — pinning avoids the upward cascade).
4. `uv lock && uv sync` (proxy tunnel up on the robot), verify `jax.devices()` →
   `[CudaDevice(0)]` and re-run the matmul smoke test.

The real work here is dependency resolution (keeping flax/optax/distrax/tfp from
floating), NOT editing HIL-SERL.

### Only-if code change
Only if forced to **jax ≥ 0.6.0**: ~14 mechanical swaps
`jax.tree_map(` → `jax.tree_util.tree_map(` in `serl_launcher`. A ~10-min sed,
avoidable by staying in the 0.4.38–0.5.x window.

## 6. Open questions to resolve next time

- **Exact minimum jax version whose *PyPI* `jax[cuda12]` wheels bundle CUDA 12.8**
  (sm_120). NVIDIA's container used jaxlib 0.4.38 + CUDA 12.8, but PyPI 0.4.38 wheels
  may still bundle 12.6; CUDA-12.8 PyPI wheels may start at a later 0.5.x. Pick the
  lowest jax whose `cuda12` wheels ship CUDA 12.8; confirm empirically on the robot.
- Does `flax 0.10.1` / `optax 0.2.3` / `distrax 0.1.5` resolve cleanly against the
  chosen jax (0.4.38 or 0.5.x)? If not, find the minimal compatible bump.
- Whether to keep a GPU vs CPU split (extras / separate lock) so the shared `ptr`
  project doesn't force GPU on everyone. Changing `pyproject.toml`/`uv.lock` affects
  all users of the project — do the GPU work on a branch.

### Known Blackwell caveat
JAX RNG is **non-deterministic on consumer Blackwell (sm_120)** — a reproducibility
caveat for RL runs, not a blocker.

## 7. Key files
- `~/code/ptr/pyproject.toml` — the jax pin + `exclude-newer` + torch-cpu index.
- `~/code/ptr/uv.lock` — resolved stack.
- `~/code/ptr/src/ptr/training/mmt_online_rl.py` — main RL entry point (torch device
  defaults `"cuda"` at lines 93 & 374, but auto-fall back to CPU).
- `~/code/ptr/libs/hil-serl/` — vendored HIL-SERL (`serl_launcher`, `agentlace`);
  README pins jax 0.4.35; `serl_launcher` uses `jax.tree_map` (~14 sites).
- `docs/install_jax_env_on_robot.md` — how to give the offline robot internet via the
  mmt_ansible proxy tunnel (needed for any `uv lock/sync` on the robot).
