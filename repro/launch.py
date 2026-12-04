"""
launch.py — run an authors' training script UNMODIFIED on a trajectory-level subset.

The ONLY intervention anywhere in this reproduction: d4rl.qlearning_dataset is
monkey-patched to return the trajectory-level subset (see subset_loader.py).
StBR main.py, SPOT main.py and SPOT train_vae.py are executed verbatim via runpy
with their own --config files and defaults.

Examples
--------
# Full StBR run (repo defaults: 1M steps, eval every 10k):
python launch.py --repo /workspace/StBR --entry main.py \
  --config configs/offline/hopper-medium.yml --method stbr --fraction 0.25 \
  --seed 0 --out /out/stbr_f0.25_s0

# SPOT = train VAE on the SAME subset first, then the policy:
python launch.py --repo /workspace/SPOT --entry train_vae.py \
  --method spot --fraction 0.25 --seed 0 --out /out/spot_f0.25_s0_vae \
  --extra_args --env hopper --dataset medium
python launch.py --repo /workspace/SPOT --entry main.py \
  --config configs/offline/hopper-medium.yml --method spot --fraction 0.25 \
  --seed 0 --out /out/spot_f0.25_s0

--max_timesteps/--eval_freq are smoke-test conveniences ONLY; full runs omit them
and use the repo defaults.
NOTE: --extra_args uses argparse.REMAINDER and MUST be the last argument.
"""
import argparse
import json
import os
import runpy
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True)
    p.add_argument('--entry', default='main.py')
    p.add_argument('--config', default=None)
    p.add_argument('--method', required=True, choices=['stbr', 'spot'])
    p.add_argument('--fraction', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--subset_seed', type=int, default=None,
                   help='seed for the trajectory sampling; defaults to --seed')
    p.add_argument('--max_timesteps', type=int, default=None)
    p.add_argument('--eval_freq', type=int, default=None)
    p.add_argument('--extra_args', nargs=argparse.REMAINDER, default=[],
                   help='everything after this flag is forwarded verbatim to the '
                        "authors' script (e.g. --extra_args --env hopper --dataset medium)")
    p.add_argument('--out', required=True)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    import d4rl
    # d4rl's __init__.py wraps ALL domain imports (including d4rl.gym_mujoco,
    # which registers the MuJoCo envs) in a single try/except ImportError block.
    # Without dm_control/mjrl installed, that block silently aborts BEFORE
    # importing d4rl.gym_mujoco, so 'hopper-medium-v2' is never registered
    # (and D4RL_SUPPRESS_IMPORT_ERROR=1 hides the warning). The gym_mujoco
    # domain is self-contained (gym + mujoco-py only), so import it explicitly —
    # identical registration to the authors' full conda environment.
    import d4rl.gym_mujoco  # noqa: F401  (registers hopper-*-v2, walker2d-*-v2, ...)

    import subset_loader
    subset_loader.set_original(d4rl.qlearning_dataset)
    if a.fraction < 1.0:
        sseed = a.subset_seed if a.subset_seed is not None else a.seed
        subset_loader.configure(fraction=a.fraction, seed=sseed,
                                out_dir=os.path.join(a.out, 'subset_recipe'))
        d4rl.qlearning_dataset = subset_loader.patched_qlearning_dataset

    argv = [a.entry]
    if a.config:
        argv += ['--config', a.config]
    argv += ['--seed', str(a.seed)]
    if a.max_timesteps is not None:
        argv += ['--max_timesteps', str(int(a.max_timesteps))]
    if a.eval_freq is not None:
        argv += ['--eval_freq', str(int(a.eval_freq))]
    argv += list(a.extra_args)
    sys.argv = argv

    os.chdir(a.repo)
    # runpy.run_path does NOT put the run script's directory on sys.path
    # (sys.path[0] stays at launch.py's dir), so the authors' modules
    # (utils, StBR, SPOT, log, eval, vae, vib) would not be importable.
    sys.path.insert(0, a.repo)
    t0 = time.time()
    status = 'completed'
    try:
        runpy.run_path(a.entry, run_name='__main__')
    except SystemExit as e:
        status = f'exited code={e.code}'
    except BaseException as e:
        status = f'failed: {type(e).__name__}: {e}'
        raise
    finally:
        with open(os.path.join(a.out, 'meta.json'), 'w') as fh:
            json.dump({
                'method': a.method, 'entry': a.entry, 'config': a.config,
                'fraction': a.fraction, 'seed': a.seed,
                'subset_seed': a.subset_seed if a.subset_seed is not None else a.seed,
                'max_timesteps_override': a.max_timesteps,
                'eval_freq_override': a.eval_freq,
                'argv_after_config': argv,
                'wall_time_sec': round(time.time() - t0, 1),
                'status': status,
            }, fh, indent=2)
    print(f'[launch] {a.method} f={a.fraction} seed={a.seed} finished: {status} '
          f'in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
