# Table 5: StBR vs SPOT on all six dataset sizes

Run these yourself. This session did not call Modal and did not start a GPU job.
Auth is `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, or `modal token set`.
No token values belong in this file or in the command line.

Run from this `repro/` directory. Training is one deployed app, `t5-sizes`:
`modal deploy modal_app.py`, then `spawn_deployed.py`, which spawns
`run-training-t4` for each (method, fraction, seed). The spawn returns as soon
as the call is registered, so the client does not have to stay up for the
1M-step job. The remote function downloads `launch.py` and `subset_loader.py`
from
`https://huggingface.co/datasets/ggigelmo1/hopper-medium-v2-subsets/resolve/main/code/`.
Those two files match this folder and accept any fraction below 1. The β flag
is in this folder's `modal_app.py`, which `modal deploy` uploads.

Paper: arXiv:2610.38238 v2 (2026-11-06), HTML at
https://arxiv.org/html/2610.38238 , Appendix C.3, "Dataset-size ablation".
One study, six dataset sizes: 100, 50, 25, 10, 5, and 1 percent. Seeds 0–4,
both methods, same subset and the same 1M-step protocol at every size.

## Commands

Deploy once, then spawn. Seed 0 first (12 runs: StBR and SPOT, six fractions).
`max_containers` on `run-training-t4` is 10.
`spawn_deployed.py` always passes `vae_source=subset`, `max_timesteps=0`
(authors' 1M-step default), and `vae_iters=100000`. The directory in the
script's output path has to exist before the spawn.

```bash
cd repro
modal deploy modal_app.py
mkdir -p /workspace/stbr-sizes-logs
python spawn_deployed.py 1.0,0.5,0.25,0.1,0.05,0.01 0
```

After those twelve runs have logs, spawn seeds 1–4 (48 runs):

```bash
python spawn_deployed.py 1.0,0.5,0.25,0.1,0.05,0.01 1,2,3,4
```

Call ids are printed and written to
`/workspace/stbr-sizes-logs/calls_0.json` and `calls_1234.json` (commas in the
seed list are removed from the filename). A single pair is the same script
with one fraction and one seed, for example
`python spawn_deployed.py 0.05 0`.

Artifacts land on volume `stbr-repro-out`. The deployed app name is
`t5-sizes`. Run ids look like `stbr_f0.25_s0_t4`, `spot_f0.1_s4_t4`, and
`stbr_f0.05_s0_t4` (method, fraction, seed, hardware tag) for every size.
Fetch with:

```bash
modal volume get stbr-repro-out stbr_f0.05_s0_t4 ./stbr_f0.05_s0_t4
```

## What each fraction does

Seeds are 0, 1, 2, 3, 4. `launch.py` sets the subset seed equal to the run
seed. `subset_loader.py` segments raw `hopper-medium-v2` at `terminal|timeout`
(2186 trajectories, 1,000,000 raw rows, 999,998 qlearning rows) and draws
`n_sub = max(1, int(round(fraction * n_trajs)))` with
`np.random.RandomState(seed).permutation`. Both methods see that subset.
SPOT's VAE is trained on it (`vae_source` default `subset`).

| fraction | n_sub | transitions in the loader recipe (seeds 0–4) | what training uses |
| --- | --- | --- | --- |
| 1.0 | 2186 | 999905 for every seed | full qlearning dataset, 999998 rows. `launch.py` patches only when `fraction < 1.0`, so the 1.0 recipe is not applied |
| 0.5 | 1093 | 500707, 495298, 499294, 499239, 506504 | that recipe |
| 0.25 | 546 | 247861, 246473, 251842, 251688, 254227 | that recipe |
| 0.1 | 219 | 101439, 100227, 99722, 98725, 102920 | that recipe |
| 0.05 | 109 | 50604, 50484, 49721, 48850, 48372 | that recipe. StBR also gets `--beta 0.003` |
| 0.01 | 22 | 9784, 10271, 9459, 9484, 9068 | that recipe. StBR also gets `--beta 0.003` |

`round(1.0 * 2186)` is 2186 (`1.0 * 2186` is 2186.0).
`round(0.5 * 2186)` is 1093 (`0.5 * 2186` is 1093.0).
`round(0.25 * 2186)` is 546 (`0.25 * 2186` is 546.5; Python 3 rounds ties to even).
`round(0.1 * 2186)` is 219 (`0.1 * 2186` is 218.60000000000002).
`round(0.05 * 2186)` is 109 (`0.05 * 2186` is 109.30000000000001).
`round(0.01 * 2186)` is 22 (`0.01 * 2186` is 21.86).

Recipes are in `subsets/`, written by `make_subset_recipes.py` calling
`subset_loader.patched_qlearning_dataset` (the loader's own `json.dump`, no
extra keys). Regenerate with the canonical file from d4rl commit `4aff6f8`:

```bash
python make_subset_recipes.py \
  --h5 hopper_medium-v2.hdf5 \
  --out subsets \
  --check-dir /path/to/published/subsets
```

URL: `http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/hopper_medium-v2.hdf5`
The file used for the check below was 152,756,557 bytes, sha256
`5bdf1bc4a713c82941de44633df669b36c89850b652a25985166796d25cf71a0`
(HTTP last-modified Fri, 02 Jul 2021 18:57:16 GMT).

### 100% training mask

The raw file's last `terminal|timeout` is index 999905. 94 raw rows follow it
(999906 through 999999) and are outside every trajectory. `qlearning_dataset`
drops raw index 999999 and the one timeout, leaving 999,998 rows, of which 93
are that tail. The loader's fraction-1.0 mask has 999,905 rows. The five
`subset_f1.0_seed*.json` files are identical apart from `subset_seed`.

Runtime for `--fractions 1.0` follows the existing `if a.fraction < 1.0` branch
in `launch.py`: both StBR and SPOT (policy and VAE) see the unpatched
qlearning dataset. A 100% log has no `[subset]` line, and `Dataset size:`
should be 999998. For 0.5, 0.25, 0.1, 0.05, and 0.01 the log's `Dataset size:`
should match the table above, and both methods' `subset_recipe/` JSON should
match the committed file for that fraction and seed. The 0.25 and 0.1 recipes
are the files in the Hugging Face `subsets/` directory; the byte-check above
regenerates them. The 1.0, 0.5, 0.05, and 0.01 recipes are in this folder.

Table 5's 100% cells (StBR 100.9±1.0, SPOT 86.0±8.7) are the same numbers as
Table 1 hopper-medium for those two methods, which is the full-data result.

### StBR β

Authors' `main.py` at `c47ebe2` defaults `--beta` to 0.001.
`configs/offline/hopper-medium.yml` does not set beta. The published 25% and
10% runs used that default. The paper says: "we used β=0.003 for dataset-size
below 10% and β=0.001 for the rest." `stbr_beta()` therefore appends
`--extra_args --beta 0.003` only when `round(fraction, 4) < 0.10` (the 5% and
1% StBR runs). 100%, 50%, 25%, and 10% stay at 0.001, with no extra flag.
SPOT's command is unchanged. `results.json` records `stbr_beta` (null for SPOT).

## Rollout videos

Function `render-from-volume-t4` on app `t5-sizes` (`render_from_volume` in
`modal_app.py`, body in `render_from_volume.py`) reads the final checkpoint
with `policy.load(..., 1000000)` from `/out/<model_dir>` on volume
`stbr-repro-out`. It writes only under `/out/videos_v5/`: one MP4 per spec
(`<out_name>.mp4`), `rollout_metrics_v5.json`, and
`render_from_volume_log.txt`. Run directories are left as they are.

Spawn it on the deployed app with a JSON list. Each object has `out_name`,
`run_id`, `model_dir` (path under `/out/` to the checkpoint directory),
`fraction`, `seed`, and `kind` (`stbr` or `spot`). `gl` defaults to `egl`.

The clip is 10 s of simulated time, at most 3 episodes and 2000 steps, from a
fresh env seeded with `seed + 100`. The metrics block is 10 episodes on that
same seed: D4RL normalized score, length, forward distance, speed, and
`fell` when the episode ends before 1000 steps. Observations are normalized
with the mean and std of the loader subset for that fraction and seed.
Fraction 1.0 goes through that loader mask (999,905 transitions) for this
normalization. Training at fraction 1.0 does not: it uses the unpatched
qlearning dataset (999,998 rows).

## Cost

From `RESULTS.md` on the dataset repo, list-rate, per-second billing, image
builds unbilled:

- seed-0 wave ≈ $5 for 4 runs → about $1.25 per run
- seeds 1–4 wave ≈ $15.6 for 16 runs → about $0.975 per run

The full grid is 12 runs at seed 0, then 48 runs at seeds 1–4: 60 calls
(six fractions × two methods × five seeds). Scaled the same way: about $15,
then about $47, about $62 together. That matches about $1 per run
(60 × $1 = $60). `RESULTS.md` records the 25% and 10% waves of this grid
(4 runs ≈ $5, then 16 runs ≈ $15.6). The policy is 1M steps and the VAE is
100k iterations at every fraction, so this estimate does not grow with the
subset. It is a list-rate estimate, not an invoice.

## Budget guard (`monitor.py`)

The guard is the phase-2 loop in `monitor.py`.

- Rates in the file: T4 `$0.59/h`, CPU `$0.047` per physical core per hour
  (it prices 4 vCPU as 2 cores), memory `$0.008/GiB/h`.
- It assumes 10 concurrent T4s (`CONCURRENCY`), 2 CPU containers (`N_CPU`),
  and 4 GiB, plus `PRIOR = 0.75`.
- Upper bound per hour = `10*0.59 + 2*2*0.047 + 4*0.008` = `$6.12`.
- Every 900 seconds, if `PRIOR + elapsed_hours * 6.12 > 60` (`BUDGET_STOP`),
  it runs `modal app list`, keeps lines whose first token starts with `ap-`
  from `grep stbr-rep`, and calls `modal app stop` on each. App `t5-sizes`
  does not match `stbr-rep`, so that stop does not select these runs.
- `$60` is about 9.68 hours after the monitor process starts
  (`(60 - 0.75) / 6.12`).

`RESULTS.md` describes the earlier campaign as "warn $60 / hard stop $80".
The code that is in this folder has a single stop at `$60`. There is no
separate warn threshold in `monitor.py`.

Phase 1 of that same file is not the launcher for this study. `WAVE1_LAUNCH_ISO`
is `2026-12-02T20:25:00Z`, and the health check reads
`/workspace/full_seed0.log`. On the healthy path it runs:

```bash
modal run --detach modal_app.py --stage full --seeds 1,2,3,4
```

That command omits `--fractions`, so the entrypoint default `0.25,0.1` would
run again. Launch seeds 1–4 with the command in this file. Do not send this
wave's client log to `/workspace/full_seed0.log` while `monitor.py` is running.

Starting `python monitor.py` still arms the `$60` stop. With that old
timestamp, phase 1's wait collapses to `max(60, 3600 - age)` = 60 seconds,
then the missing log skips the auto-launch, then the 15-minute guard runs.
